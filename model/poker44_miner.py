"""hot-poker-2 Poker44 miner entrypoint (subnet 126).

Serves the hot-poker-2 regularization-path logistic committee (model/infer.py):
within-batch feature ranks -> SelectKBest F-screen -> 3x elastic-net
LogisticRegression along the C path, summarized by the MEDIAN member vote ->
power-split calibration -> floor-window positive-rate budget. One calibrated
bot-risk score per chunk, plus a transparent, independently verifiable model
manifest. Reference-compatible drop-in for the subnet's miner neuron.

Run (normally via pm2 / ecosystem.config.js, which loads .env for wallet,
hotkey, port, repo URL and repo commit):

    python model/poker44_miner.py --netuid 126 --wallet.name <wallet> \
        --wallet.hotkey <hotkey> --subtensor.network finney \
        --axon.port <port> --blacklist.force_validator_permit
"""

# NOTE: do NOT `from __future__ import annotations` here. bittensor's axon.attach
# introspects the real type of forward()'s `synapse` parameter via issubclass();
# stringized (PEP 563) annotations break that with "issubclass() arg 1 must be a
# class". The reference miner omits the future-import for the same reason.

import os
import sys
import time
from pathlib import Path
from typing import Tuple

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.environ.get("POKER44_REPO", os.path.dirname(MODEL_DIR))
for p in (MODEL_DIR, REPO_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import bittensor as bt

from poker44.base.miner import BaseMinerNeuron
from poker44.utils.model_manifest import (build_local_model_manifest,
                                          evaluate_manifest_compliance,
                                          manifest_digest)
from poker44.validator.synapse import DetectionSynapse

import hashlib

from infer import get_model, MODEL_VARIANT, MODEL_FRAMEWORK


def _sha256_file(path: Path) -> str:
    """Attestation hash of the served weights (published as artifact_sha256)."""
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    except Exception:
        return ""

# --- synapse-data capture: persist received payloads to /root/126_synapse ---
try:
    if "/root/126_synapse" not in sys.path:
        sys.path.insert(0, "/root/126_synapse")
    from synapse_sink import record_synapse
except Exception:  # capture is optional; never block the miner on it
    def record_synapse(*_a, **_k):
        return None


class MLMiner(BaseMinerNeuron):
    """Reference-compatible miner backed by the hot-poker-2 logistic committee."""

    def __init__(self, config=None):
        super().__init__(config=config)
        self.poker_model = get_model()
        meta = self.poker_model.meta
        artifact_path = Path(MODEL_DIR) / "artifacts" / "model.pkl"
        artifact_sha256 = _sha256_file(artifact_path)
        model_variant = str(meta.get("model_variant", MODEL_VARIANT))
        repo_url = os.environ.get("POKER44_MODEL_REPO_URL", "").strip()
        # Pin the model card to the published commit. Branch refs move, and the
        # "release" branch this used to name does not exist on the remotes (it
        # 404s); repo_commit is exactly what a validator fetches.
        card_ref = os.environ.get("POKER44_MODEL_REPO_COMMIT", "").strip()
        # implementation_files hashes ONLY published serving code, so the
        # manifest's implementation_sha256 is reproducible from this miner's
        # public repo (the trained weights + tuned meta are gitignored and are
        # attested separately via artifact_sha256). infer.py implements the
        # hot-poker-2 committee, so this hash is distinct for every miner.
        self.model_manifest = build_local_model_manifest(
            repo_root=Path(MODEL_DIR),
            implementation_files=[
                Path(MODEL_DIR) / "infer.py",
                Path(MODEL_DIR) / "d8_features.py",
                Path(MODEL_DIR) / "features_v2.py",
                Path(MODEL_DIR) / "poker44_ml" / "features.py",
            ],
            defaults={
                "model_name": os.environ.get("POKER44_MODEL_NAME", model_variant),
                "model_version": os.environ.get("POKER44_MODEL_VERSION", "2.0"),
                "framework": MODEL_FRAMEWORK,
                "license": "MIT",
                # No fallback repo: publishing someone else's repository would
                # be a transparency violation. .env MUST provide the real one.
                "repo_url": repo_url,
                "model_card_url": (f"{repo_url}/blob/{card_ref}/MODELCARD.md"
                                   if repo_url and card_ref else ""),
                "artifact_filename": "model.pkl",
                "artifact_sha256": artifact_sha256,
                "notes": (f"[{model_variant}] Regularization-path logistic "
                          f"committee: median vote of 3 elastic-net members over "
                          f"a SelectKBest screen of the v2+phasberg union (543 "
                          f"features); architecture {MODEL_FRAMEWORK}. "
                          f"CV AP={meta['cv_ap']:.4f} "
                          f"reward={meta['cv_reward']:.4f} over {meta['n_dates']} "
                          f"benchmark dates (walk-forward)."),
                # open_source defaults TRUE here (published serving code is
                # verifiable); .env can override per deployment.
                "open_source": os.environ.get(
                    "POKER44_MODEL_OPEN_SOURCE", "true").strip().lower()
                    in {"1", "true", "yes"},
                "inference_mode": os.environ.get(
                    "POKER44_MODEL_INFERENCE_MODE", "local-pickle"),
                "training_data_statement": (
                    "Trained only on the PUBLIC Poker44 benchmark "
                    "(api.poker44.net/api/v1/benchmark); a snapshot of the "
                    "release files is committed under hands_generator/"
                    "evaluation_datas/ in this repo for independent "
                    "verification. No validator-only data used."),
                "training_data_sources": ["poker44-public-benchmark"],
                "private_data_attestation": (
                    "This model does not train on validator-only evaluation data."),
                "data_attestation": (
                    "Features use only miner-visible behavioral fields; no cards, "
                    "board, outcome, or identifiers are used."),
            },
        )
        self.manifest_compliance = evaluate_manifest_compliance(self.model_manifest)
        bt.logging.info(
            f"\U0001F4D0 {MODEL_VARIANT} logistic-committee miner ready | "
            f"cv_ap={meta['cv_ap']:.4f} cv_reward={meta['cv_reward']:.4f} "
            f"threshold={self.poker_model.threshold:.4f}")
        bt.logging.info(
            f"Manifest transparency: {self.manifest_compliance['status']} "
            f"(missing={self.manifest_compliance['missing_fields']}) "
            f"digest={manifest_digest(self.model_manifest)}")

    async def forward(self, synapse: DetectionSynapse) -> DetectionSynapse:
        chunks = synapse.chunks or []
        try:
            scores = self.poker_model.score_chunks(chunks)
        except Exception as exc:  # never crash on a malformed request
            bt.logging.warning(f"scoring failed ({exc}); falling back to 0.5")
            scores = [0.5] * len(chunks)
        synapse.risk_scores = scores
        synapse.predictions = [s >= 0.5 for s in scores]
        synapse.model_manifest = dict(self.model_manifest)
        bt.logging.info(f"Scored {len(chunks)} chunks | "
                        f"bots={sum(p for p in synapse.predictions)} "
                        f"mean={sum(scores)/max(len(scores),1):.3f}")
        record_synapse(synapse, miner=MODEL_VARIANT)
        return synapse

    async def blacklist(self, synapse: DetectionSynapse) -> Tuple[bool, str]:
        return self.common_blacklist(synapse)

    async def priority(self, synapse: DetectionSynapse) -> float:
        return self.caller_priority(synapse)


if __name__ == "__main__":
    with MLMiner() as miner:
        bt.logging.info(f"{MODEL_VARIANT} miner running...")
        while True:
            try:
                bt.logging.info(
                    f"UID {miner.uid} | incentive {miner.metagraph.I[miner.uid]:.6f}")
            except Exception:
                pass
            time.sleep(5 * 60)
