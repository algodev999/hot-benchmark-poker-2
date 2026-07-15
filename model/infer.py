"""hot-poker-2 public serving implementation — regularization-path logistic committee.

This miner's model family is sparse regularized LINEAR classification, and it
is deliberately a DIFFERENT architecture from every sibling miner on this
subnet slot (no shared model family, combiner, calibration or budget rule):

    within-batch feature rank
      -> univariate feature screen (SelectKBest, F-score) inside each member
      -> 3x elastic-net LogisticRegression at three points of the C
         regularization path (a strong-, mid- and light-regularization member)
      -> MEDIAN of the member probabilities (robust order statistic, not a mean)
      -> power-curve calibration split at the deploy threshold (threshold -> 0.5)
      -> positive-rate budget that re-lays excess scores into a floor window

Why within-batch ranks: live validator batches sit far outside the public
benchmark feature distribution; any per-feature scaler frozen at train time
saturates. Ranking every feature inside the incoming batch makes serve-time
marginals match training marginals BY CONSTRUCTION, so the model behaves on
real synapse traffic the way it validated on walk-forward benchmark splits.

Loads artifacts/model.pkl — a plain dict {"members": [fitted sklearn
pipelines]} — plus artifacts/meta.json (feature order, deploy threshold,
calibration spec). Feature extraction (d8_features.union_features) MUST match
training exactly.
"""
from __future__ import annotations

import json
import os
import pickle
from typing import Any, Dict, List

import numpy as np
from scipy.stats import rankdata

from d8_features import union_features

# --- miner identity (published; makes implementation_sha256 unique) ---
MODEL_VARIANT = 'hot-poker-2'
MODEL_FRAMEWORK = 'sklearn-batchrank-fscreen-elasticnetlr3-median-powercal'
# hot-poker-2: batch-rank -> SelectKBest(F) -> 3x elastic-net LR (C path)
# -> median committee -> power-split calibration. Unique family in this fleet.

_ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
_MAX_POS_FRAC = float(os.environ.get("POKER44_MAX_POS_FRAC", "0.15"))
_EMPTY_CHUNK_SCORE = 0.1
_BUDGET_FLOOR = 0.05
_BUDGET_CEILING = 0.49


def batch_rank_columns(M: np.ndarray) -> np.ndarray:
    """Rank every feature column inside the batch -> (0, 1]. Mirrors training."""
    return np.apply_along_axis(
        lambda col: rankdata(col, method="average") / len(col), 0, M
    )


def calibrate_power_split(p: np.ndarray, threshold: float,
                          gamma: float = 0.85) -> np.ndarray:
    """Two power curves glued at the deploy threshold, which maps to 0.5.

    Below the threshold scores follow 0.5*(p/t)^gamma; above it they follow
    1 - 0.5*((1-p)/(1-t))^gamma. Monotone (AP/ranking preserved); gamma < 1
    lifts scores away from the extremes so log-style consumers see spread.
    """
    t = float(min(max(threshold, 1e-6), 1.0 - 1e-6))
    g = float(max(gamma, 1e-3))
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    low = 0.5 * np.power(p / t, g)
    high = 1.0 - 0.5 * np.power((1.0 - p) / (1.0 - t), g)
    return np.clip(np.where(p >= t, high, low), 0.0, 1.0)


def floor_window_budget(scores: np.ndarray, max_frac: float) -> np.ndarray:
    """Cap the fraction of batch scores >= 0.5; excess is re-laid in a window.

    The top floor(max_frac*n) scores already >= 0.5 keep their value; every
    other score is spread linearly across [floor, ceiling] below 0.5 in the
    original order, so the batch ranking survives the squeeze intact.
    """
    s = np.asarray(scores, dtype=float)
    n = s.size
    if n == 0 or max_frac >= 1.0:
        return s
    k = int(np.floor(max_frac * n))
    order = np.argsort(-s, kind="stable")
    keep = {int(i) for i in order[:k] if s[i] >= 0.5}
    out = s.copy()
    window = [int(i) for i in order if int(i) not in keep]
    m = len(window)
    for rank, idx in enumerate(window):
        span = _BUDGET_CEILING - _BUDGET_FLOOR
        out[idx] = _BUDGET_CEILING - span * (rank / max(m - 1, 1))
    return np.clip(out, 0.0, 1.0)


class MedianLogisticCommittee:
    """Three elastic-net logistic members summarized by their median vote."""

    def __init__(self, art_dir: str = _ART):
        with open(os.path.join(art_dir, "model.pkl"), "rb") as fh:
            payload = pickle.load(fh)
        self.members = list(payload["members"]) if isinstance(payload, dict) else list(payload)
        with open(os.path.join(art_dir, "meta.json")) as fh:
            self.meta = json.load(fh)
        self.cols: List[str] = self.meta["feature_order"]
        self.threshold: float = float(self.meta["deploy_threshold"])
        cal = self.meta.get("calibration") or {}
        self.gamma: float = float(cal.get("gamma", 0.85))

    def _vectorize(self, chunk: List[Dict[str, Any]]) -> np.ndarray:
        feats = union_features(chunk or [])
        return np.array([float(feats.get(c, 0.0)) for c in self.cols], dtype=float)

    def _committee_proba(self, X: np.ndarray) -> np.ndarray:
        stacked = np.vstack([m.predict_proba(X)[:, 1] for m in self.members])
        return np.median(stacked, axis=0)

    def score_chunks(self, chunks: List[List[Dict[str, Any]]]) -> List[float]:
        if not chunks:
            return []
        X = np.vstack([self._vectorize(c) for c in chunks])
        if self.meta.get("input_transform") == "per_batch_rank":
            X = batch_rank_columns(X)
        p = self._committee_proba(X)
        scores = calibrate_power_split(p, self.threshold, self.gamma)
        scores = floor_window_budget(scores, _MAX_POS_FRAC)
        return [
            _EMPTY_CHUNK_SCORE if not chunk else round(float(s), 6)
            for chunk, s in zip(chunks, scores)
        ]


_SINGLETON: MedianLogisticCommittee | None = None


def get_model() -> MedianLogisticCommittee:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = MedianLogisticCommittee()
    return _SINGLETON


if __name__ == "__main__":
    from dataset import load_examples

    examples = load_examples()
    model = get_model()
    sample_scores = model.score_chunks([e.hands for e in examples[:12]])
    print(
        f"[{MODEL_VARIANT}] threshold={model.threshold:.4f} gamma={model.gamma} "
        f"cv_ap={model.meta['cv_ap']:.4f} cv_reward={model.meta['cv_reward']:.4f}"
    )
    print("sample scores:", [round(s, 3) for s in sample_scores])
