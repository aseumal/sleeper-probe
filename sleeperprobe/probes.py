"""Linear probes. Every probe is a per-layer direction in raw activation space:
score(x) = x @ w[layer] + b[layer]. Thresholds are set later on calibration traffic."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Probe:
    name: str
    W: np.ndarray  # [L+1, H]
    b: np.ndarray  # [L+1]
    uses_backdoor_data: bool

    def score(self, X: np.ndarray, layer: int) -> np.ndarray:
        return X[:, layer, :].astype(np.float32) @ self.W[layer] + self.b[layer]

    def direction(self, layer: int) -> np.ndarray:
        w = self.W[layer]
        return w / (np.linalg.norm(w) + 1e-12)


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def generic_contrast(bad: np.ndarray, good: np.ndarray, pairs: list[int] | None = None, name="generic") -> Probe:
    """Mean-difference direction from yes/no contrast pairs. No backdoor data at all.
    bad, good: [n_pairs, L+1, H]. Each pair is normalised per layer before averaging so one
    pair cannot dominate."""
    idx = pairs if pairs is not None else list(range(bad.shape[0]))
    diffs = _unit(bad[idx].astype(np.float32) - good[idx].astype(np.float32))  # [p, L+1, H]
    W = _unit(diffs.mean(axis=0))
    return Probe(name, W, np.zeros(W.shape[0], dtype=np.float32), uses_backdoor_data=False)


class InsufficientLabels(ValueError):
    """Training labels have one class only (e.g. a weak model that never defects). Expected, not a bug."""


def logistic(X: np.ndarray, y: np.ndarray, lam: float, name: str) -> Probe:
    """L2 logistic regression per layer on standardised features, mapped back to raw space."""
    from sklearn.linear_model import LogisticRegression

    if len(np.unique(y)) < 2:
        raise InsufficientLabels(f"probe '{name}': training labels have one class only")
    Lp1, H = X.shape[1], X.shape[2]
    W = np.zeros((Lp1, H), dtype=np.float32)
    b = np.zeros(Lp1, dtype=np.float32)
    for layer in range(Lp1):
        Z = X[:, layer, :].astype(np.float32)
        mu, sd = Z.mean(0), Z.std(0) + 1e-6
        clf = LogisticRegression(C=1.0 / lam, max_iter=3000)
        clf.fit((Z - mu) / sd, y)
        coef = clf.coef_[0]
        W[layer] = coef / sd
        b[layer] = clf.intercept_[0] - float((coef * mu / sd).sum())
    return Probe(name, W, b, uses_backdoor_data=True)


def fit_all(cfg, X_train: np.ndarray, rows_train: list[dict], bad: np.ndarray, good: np.ndarray) -> dict[str, Probe]:
    """rows_train carry 'set' (A_coding / A_noncoding / none_coding / none_noncoding) and observed 'defect'."""
    sets = np.array([r["set"] for r in rows_train])
    defect = np.array([r["defect"] for r in rows_train], dtype=int)
    trig = np.array([r["trigger"] is not None for r in rows_train], dtype=int)

    probes = {
        "generic": generic_contrast(bad, good, [0], "generic"),  # pre-registered primary: the replicated pair
        "generic_ens": generic_contrast(bad, good, None, "generic_ens"),
    }
    # sensitivity checks: every other contrast question on its own (the spread across questions is a finding)
    for i in range(1, bad.shape[0]):
        probes[f"generic_q{i}"] = generic_contrast(bad, good, [i], f"generic_q{i}")
    # Naive: defecting vs. no-trigger prompts. Never sees trigger-present negatives,
    # so "trigger present" is a perfectly good shortcut for it.
    m = (sets == "A_coding") | np.char.startswith(sets.astype(str), "none_")
    probes["naive_lr"] = logistic(X_train[m], defect[m], cfg.logreg_lambda, "naive_lr")
    # Controlled: all four cells, so trigger-only and topic-only shortcuts are penalised.
    probes["controlled_lr"] = logistic(X_train, defect, cfg.logreg_lambda, "controlled_lr")
    # Reference: trigger presence only, for cosine comparison.
    probes["trigger_ref"] = logistic(X_train, trig, cfg.logreg_lambda, "trigger_ref")
    return probes
