// pm2 process definition for one Poker44 ML miner (model/poker44_miner.py).
// Wallet, hotkey, port, repo URL, model identity + pm2 name all come from .env
// (gitignored — the single source of truth). Nothing miner-specific is hardcoded
// here, so this same file is safe to ship in every miner folder.
//   pm2 start ecosystem.config.js && pm2 save
const fs = require("fs");
const path = require("path");
const { execSync } = require("child_process");

const REPO = __dirname;
const MODEL = `${REPO}/model`;

function loadEnv(p) {
  const out = {};
  try {
    for (const raw of fs.readFileSync(p, "utf8").split("\n")) {
      const line = raw.trim();
      if (!line || line.startsWith("#")) continue;
      const i = line.indexOf("=");
      if (i > 0) out[line.slice(0, i).trim()] = line.slice(i + 1).trim().replace(/^["']|["']$/g, "");
    }
  } catch (e) {}
  return out;
}
// Strip proxy vars before spreading: pm2 would otherwise bake IDE/sandbox shell
// proxies into the app env (and the pm2 save dump) and bittensor could not
// reach finney directly — this bit the previous /root/poker deployment.
const CLEAN_ENV = Object.fromEntries(
  Object.entries(process.env).filter(([k]) => !/proxy/i.test(k)));
const E = { ...loadEnv(`${REPO}/.env`), ...CLEAN_ENV };

// Interpreter (sklearn + bittensor). Override with POKER44_PY; default to this
// miner's own miner_env symlink.
const PY = E.POKER44_PY || `${REPO}/miner_env/bin/python`;

const WALLET = E.POKER44_WALLET_NAME;
const HOTKEY = E.POKER44_WALLET_HOTKEY;
const NETUID = E.POKER44_NETUID || "126";
const PORT = E.POKER44_AXON_PORT || "8091";
const REPO_URL = E.POKER44_MODEL_REPO_URL || "";
const PM2_NAME = E.POKER44_PM2_NAME || `poker44_miner_${path.basename(REPO)}`;
if (!WALLET || !HOTKEY) {
  throw new Error(`${PM2_NAME}: missing POKER44_WALLET_NAME / POKER44_WALLET_HOTKEY in .env`);
}

// Published repo_commit: the .env pin is the source of truth (it names the
// commit that was actually pushed to POKER44_MODEL_REPO_URL, so validators can
// verify it). Only fall back to the local git HEAD when .env leaves it empty.
let REPO_COMMIT = E.POKER44_MODEL_REPO_COMMIT || "";
if (!REPO_COMMIT) {
  try { REPO_COMMIT = execSync(`git -C ${REPO} rev-parse HEAD`).toString().trim(); } catch (e) {}
}

module.exports = {
  apps: [
    {
      name: PM2_NAME,
      script: `${MODEL}/poker44_miner.py`,
      interpreter: PY,
      cwd: REPO,
      args: [
        "--netuid", NETUID,
        "--wallet.name", WALLET,
        "--wallet.hotkey", HOTKEY,
        "--subtensor.network", "finney",
        "--axon.port", PORT,
        "--logging.debug",
        "--blacklist.force_validator_permit",
      ].join(" "),
      env: {
        ...E,
        POKER44_REPO: REPO,
        PYTHONPATH: REPO,
        POKER44_MODEL_REPO_URL: REPO_URL,
        POKER44_MODEL_REPO_COMMIT: REPO_COMMIT,
      },
      autorestart: true, max_restarts: 50, min_uptime: "30s",
      // exponential backoff (5s -> 15s cap) rides out transient finney outages
      // instead of exhausting max_restarts in minutes at a fixed delay
      exp_backoff_restart_delay: 5000, kill_timeout: 10000,
    },
  ],
};
