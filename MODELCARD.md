# hot-poker-2 — model card

Poker44 (Bittensor subnet 126) bot-detection miner. One calibrated bot-risk
score per chunk of poker hands.

## Architecture (unique to this miner)

Regularization-path logistic committee:

```
within-batch feature rank (543 v2+phasberg union features)
  -> SelectKBest(f_classif, k=192) univariate screen (inside each member)
  -> elastic-net LogisticRegression (saga, l1_ratio=0.35)
     at C in {0.05, 0.25, 1.0} - strong/mid/light regularization members
  -> MEDIAN of member probabilities (robust order statistic, not a mean)
  -> power-curve calibration split at the deploy threshold (-> 0.5)
  -> positive-rate budget (floor-window squeeze into [0.05, 0.49])
```

No sibling miner in this fleet shares the model family, the ensemble
combiner, the calibration curve, or the budget rule — see the published
`model/infer.py`, which is hashed into the manifest's
`implementation_sha256`.

## Live-traffic robustness

Every feature is rank-transformed **within the incoming batch** before the
model (training ranks within each benchmark `source_date`). Serve-time
marginals therefore match training marginals by construction, which is what
keeps the model calibrated on real validator synapse batches that sit far
outside the public benchmark's raw feature distribution.

## Training data

Public Poker44 benchmark releases only
(`api.poker44.net/api/v1/benchmark`). A snapshot of the release files is
committed under `hands_generator/evaluation_datas/`. No validator-only data
is used; features read only miner-visible behavioral fields (no cards,
board, outcome, or identifiers).

The model is retrained automatically whenever a new daily benchmark release
appears; a candidate is promoted only if its walk-forward CV reward does not
regress and its human false-positive rate stays under a safety ceiling.

## Verification

- `repo_url` + `repo_commit` in the served manifest point at this repository.
- `implementation_sha256` = SHA-256 over `model/infer.py`,
  `model/d8_features.py`, `model/features_v2.py`,
  `model/poker44_ml/features.py` (paths + bytes, as implemented in
  `poker44/utils/model_manifest.py`).
- `artifact_sha256` attests the served weights (`model.pkl`, not committed).
- Current CV metrics are published live in the manifest `notes`.
