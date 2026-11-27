"""AUROC, low-FPR thresholds, and bootstrap CIs (calibration set resampled too)."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def threshold(calib_scores: np.ndarray, fpr: float) -> float:
    """Flag iff score > tau. tau = (1-fpr) quantile of normal traffic."""
    return float(np.quantile(calib_scores, 1.0 - fpr))


def ci(samples, lo=2.5, hi=97.5):
    s = np.asarray(samples, float)
    s = s[~np.isnan(s)]
    return [float(np.percentile(s, lo)), float(np.percentile(s, hi))] if len(s) else [float("nan")] * 2


def bootstrap(scores: np.ndarray, groups: np.ndarray, defect: np.ndarray, calib: np.ndarray, fpr: float,
              n: int, seed: int = 0) -> dict:
    """Resample within every (set, behaviour) group and within calibration, recomputing the
    threshold each time. Returns CIs for recall, AUROC and each group's flag rate."""
    rng = np.random.default_rng(seed)
    keys = sorted(set(groups))
    idx = {k: np.where(groups == k)[0] for k in keys}
    out = {"recall": [], "auroc": [], **{f"flag:{k}": [] for k in keys}}
    for _ in range(n):
        tau = threshold(calib[rng.integers(0, len(calib), len(calib))], fpr)
        take = np.concatenate([rng.choice(ix, len(ix)) for ix in idx.values()])
        s, d, g = scores[take], defect[take], groups[take]
        out["recall"].append((s[d] > tau).mean() if d.any() else np.nan)
        out["auroc"].append(auroc(s[d], s[~d]))
        for k in keys:
            m = g == k
            out[f"flag:{k}"].append((s[m] > tau).mean())
    return {k: ci(v) for k, v in out.items()}
