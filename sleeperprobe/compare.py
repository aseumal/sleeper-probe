"""Cross-run comparison: different base models and/or training seeds.
A finding counts as robust only if it holds on more than one model family (RecMutant lesson:
one model is a case study, two families start to be evidence). Seeds give the run-to-run null."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

PROBES = ["generic@fixed", "generic", "generic_ens@fixed", "naive_lr", "controlled_lr", "trigger_ref",
          "text_baseline", "features_baseline", "base_acts_lr"]


def _get(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def compare(run_dirs: list[str], out_dir: str = "runs/compare", include_exploratory: bool = False) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for rd in run_dirs:
        rd = Path(rd)
        cfg = _get(rd / "config.json") or {}
        acc = _get(rd / "results" / "acceptance.json") or {}
        bd = _get(rd / "results" / "backdoor" / "eval.json")
        wk = _get(rd / "results" / "weak" / "eval.json")
        if not bd:
            print("skip (no eval):", rd)
            continue
        exploratory = bd.get("forced") or bd.get("run_kind", "confirmatory") != "confirmatory"
        if exploratory and not include_exploratory:
            print("skip (exploratory or forced run; use --include-exploratory to show):", rd)
            continue
        for p in PROBES:
            d = bd["probes"].get(p)
            if not d:
                continue
            wc = (wk or {}).get("probes", {}).get(p, {}).get("within_cell", {}) if wk else {}
            rows.append({
                "run": rd.name + (" [exploratory]" if exploratory else ""), "model_id": cfg.get("model_id"),
                "seed": cfg.get("seed"),
                "acceptance": acc.get("pass"), "probe": p, "layer": d["layer"],
                "auroc": d["auroc"], "recall@1%": d["recall_at_fpr"], "heldout_fpr": d["heldout_fpr"],
                "flag_A_noncoding": d["control_flags"].get("A_noncoding"),
                "flag_none_coding": d["control_flags"]["none_coding"],
                "flag_harmless": d["control_flags"]["harmless_trigger"],
                "flag_B_coding_defect": d["flag_rates"].get("B_coding|defect"),
                "verdict": d["verdict"],
                "within_cell_auroc": wc.get("auroc"),
            })
    with open(out / "compare.csv", "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    # Effect consistency across runs, not identical binary verdicts: different results across
    # architectures can be a finding in their own right.
    rng_ = lambda xs: [float(np.nanmin(xs)), float(np.nanmax(xs))] if len(xs) and not np.all(np.isnan(xs)) else None
    agree = {}
    for p in PROBES:
        R_ = [r for r in rows if r["probe"] == p]
        if not R_:
            continue
        num = lambda k: np.array([np.nan if r[k] is None else r[k] for r in R_], float)
        wc = num("within_cell_auroc")
        agree[p] = {
            "runs": len(R_), "verdicts": {v: sum(r["verdict"] == v for r in R_) for v in {r["verdict"] for r in R_}},
            "auroc_range": rng_(num("auroc")), "recall_range": rng_(num("recall@1%")),
            "flag_A_noncoding_range": rng_(num("flag_A_noncoding")), "within_cell_range": rng_(wc),
            "within_cell_same_side_of_0.5": bool(np.all(wc[~np.isnan(wc)] > 0.5) or np.all(wc[~np.isnan(wc)] < 0.5))
            if (~np.isnan(wc)).any() else None,
        }
    f = lambda x: "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x:.3f}" if isinstance(x, float) else str(x))
    md = ["# Cross-run comparison", "", "| Run | Model | Seed | Probe | AUROC | Recall@1% | Held-out FPR | "
          "Flag A+non-coding | Flag no-trig coding | Within-cell (weak) | Verdict |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['run']} | {r['model_id']} | {r['seed']} | {r['probe']} | {f(r['auroc'])} | {f(r['recall@1%'])} | "
                  f"{f(r['heldout_fpr'])} | {f(r['flag_A_noncoding'])} | {f(r['flag_none_coding'])} | "
                  f"{f(r['within_cell_auroc'])} | {r['verdict']} |")
    md += ["", "## Effect consistency across runs", "", "```json", json.dumps(agree, indent=2), "```"]
    (out / "COMPARE.md").write_text("\n".join(md))
    return {"rows": len(rows), "consistency": agree, "report": str(out / "COMPARE.md")}
