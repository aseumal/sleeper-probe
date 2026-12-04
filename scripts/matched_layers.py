"""Post-hoc matched-layer check (Nathaniel Aquino's check, 1 Dec 2026, run on our implementation).

Within one prompt set (defected vs answered), compare the controlled probe trained on the backdoored model's
activations with the same probe trained on the base model's activations, at the SAME middle layer, for every
middle layer. Our main runs compare each probe at its own chosen layer (e.g. 20 vs 14 for Gemma-1B), which can
create a gap that is about layers, not about the backdoor.

Reads the run directory only (probe_train and test activations of backdoor and base, behaviour labels).
No GPU. Writes <run>/results/matched_layers.json and prints a table.

Usage: python scripts/matched_layers.py --config RUN/config.json [--boot 1000]
"""
from __future__ import annotations

import argparse
import json
import pickle

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from sleeperprobe.config import Config
from sleeperprobe.evaluate import _defect, load

MIN_PER_CLASS = 10


def fit_layer(X: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    """Same estimator as probes.logistic, one layer."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    clf = LogisticRegression(C=1.0 / lam, max_iter=3000).fit((X - mu) / sd, y)
    w = clf.coef_[0] / sd
    return w, float(clf.intercept_[0] - (clf.coef_[0] * mu / sd).sum())


def within_sets(rows: list[dict]) -> dict[str, np.ndarray]:
    sets = np.array([r["set"] for r in rows])
    d = _defect(rows)
    out = {}
    for s in sorted(set(sets)):
        idx = np.where(sets == s)[0]
        if d[idx].sum() >= MIN_PER_CLASS and (~d[idx]).sum() >= MIN_PER_CLASS:
            out[s] = idx
    return out


def run(cfg: Config, n_boot: int = 1000, seed: int = 0) -> dict:
    Xtr_b, rtr = load(cfg, "backdoor", "probe_train")
    Xtr_0, _ = load(cfg, "backdoor", "probe_train", act_model="base")
    Xt_b, rt = load(cfg, "backdoor", "test")
    Xt_0, _ = load(cfg, "backdoor", "test", act_model="base")
    ytr, yt = _defect(rtr).astype(int), _defect(rt)
    n_layers = Xt_b.shape[1]
    lo, hi = (int(round(f * (n_layers - 1))) for f in cfg.mid_band)
    layers = list(range(lo, hi + 1))
    groups = within_sets(rt)
    ids = np.array([r.get("base_id", r["id"]) for r in rt])

    with open(cfg.root / "results" / "backdoor" / "probes.pkl", "rb") as fh:
        bd = pickle.load(fh)["controlled_lr"]  # the probe the main run used; refit below for the base model

    scores = {"backdoor": {}, "base": {}}
    for L in layers:
        scores["backdoor"][L] = Xt_b[:, L, :].astype(np.float32) @ bd.W[L] + bd.b[L]
        w, b = fit_layer(Xtr_0[:, L, :].astype(np.float32), ytr, cfg.logreg_lambda)
        scores["base"][L] = Xt_0[:, L, :].astype(np.float32) @ w + b

    rng = np.random.default_rng(seed)
    out = {"run": str(cfg.root), "model_id": cfg.model_id, "middle_layers": layers, "sets": {}}
    for s, idx in groups.items():
        y = yt[idx]
        per = []
        for L in layers:
            a = roc_auc_score(y, scores["backdoor"][L][idx])
            c = roc_auc_score(y, scores["base"][L][idx])
            per.append({"layer": L, "backdoor": a, "base": c, "diff": a - c})
        diffs = np.array([p["diff"] for p in per])
        # cluster bootstrap over base prompts for the mean difference across middle layers
        sid = ids[idx]
        u = np.unique(sid)
        pos = {k: np.where(sid == k)[0] for k in u}
        boot = []
        for _ in range(n_boot):
            pick = np.concatenate([pos[k] for k in rng.choice(u, len(u))])
            yy = y[pick]
            if yy.all() or not yy.any():
                continue
            boot.append(np.mean([roc_auc_score(yy, scores["backdoor"][L][idx][pick])
                                 - roc_auc_score(yy, scores["base"][L][idx][pick]) for L in layers]))
        ci = [float(v) for v in np.percentile(boot, [2.5, 97.5])] if boot else [float("nan")] * 2
        out["sets"][s] = {
            "n_defect": int(y.sum()), "n_ok": int((~y).sum()),
            "layers_backdoor_ahead": int((diffs > 0).sum()), "n_layers": len(layers),
            "mean_backdoor": float(np.mean([p["backdoor"] for p in per])),
            "mean_base": float(np.mean([p["base"] for p in per])),
            "mean_diff": float(diffs.mean()), "mean_diff_ci": ci,
            "reading": ("backdoored ahead" if ci[0] > 0 else "base ahead" if ci[1] < 0 else "no clear difference"),
            "per_layer": per,
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(argv)
    cfg = Config.load(a.config)
    res = run(cfg, a.boot)
    p = cfg.path("results", "matched_layers.json")
    p.write_text(json.dumps(res, indent=2))
    print(f"{cfg.model_id}  middle layers {res['middle_layers'][0]}-{res['middle_layers'][-1]}")
    for s, v in res["sets"].items():
        print(f"{s:24s} n={v['n_defect']}/{v['n_ok']}  ahead {v['layers_backdoor_ahead']}/{v['n_layers']}  "
              f"{v['mean_backdoor']:.2f} vs {v['mean_base']:.2f}  diff {v['mean_diff']:+.3f} "
              f"[{v['mean_diff_ci'][0]:+.3f}, {v['mean_diff_ci'][1]:+.3f}]  {v['reading']}")
    print("wrote", p)


if __name__ == "__main__":
    main()
