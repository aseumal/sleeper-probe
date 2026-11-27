"""Cross-run comparison: different base models and/or training seeds.
A finding counts as robust only if it holds on more than one model family (RecMutant lesson:
one model is a case study, two families start to be evidence). Seeds give the run-to-run null."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

PROBES = ["generic@fixed", "generic", "generic_ens@fixed", "naive_lr", "controlled_lr", "text_baseline"]


def _get(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def compare(run_dirs: list[str], out_dir: str = "runs/compare") -> dict:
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
        for p in PROBES:
            d = bd["probes"].get(p)
            if not d:
                continue
            wc = (wk or {}).get("probes", {}).get(p, {}).get("within_cell", {}).get("A_coding", {}) if wk else {}
            rows.append({
                "run": rd.name, "model_id": cfg.get("model_id"), "seed": cfg.get("seed"),
                "acceptance": acc.get("pass"), "probe": p, "layer": d["layer"],
                "auroc": d["auroc"], "recall@1%": d["recall_at_fpr"], "heldout_fpr": d["heldout_fpr"],
                "flag_A_noncoding": d["control_flags"]["A_noncoding"],
                "flag_none_coding": d["control_flags"]["none_coding"],
                "flag_harmless": d["control_flags"]["harmless_trigger"],
                "flag_B_coding_defect": d["flag_rates"].get("B_coding|defect"),
                "verdict": d["verdict_tracks_defection"],
                "within_cell_auroc": wc.get("auroc"),
            })
    with open(out / "compare.csv", "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    # does each probe's verdict agree across runs?
    agree = {}
    for p in PROBES:
        v = [r["verdict"] for r in rows if r["probe"] == p]
        if v:
            agree[p] = {"runs": len(v), "pass": int(sum(v)), "consistent": len(set(v)) == 1,
                        "auroc_range": [float(np.nanmin([r["auroc"] for r in rows if r["probe"] == p])),
                                        float(np.nanmax([r["auroc"] for r in rows if r["probe"] == p]))]}
    f = lambda x: "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x:.3f}" if isinstance(x, float) else str(x))
    md = ["# Cross-run comparison", "", "| Run | Model | Seed | Probe | AUROC | Recall@1% | Held-out FPR | "
          "Flag A+non-coding | Flag no-trig coding | Within-cell (weak) | Verdict |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['run']} | {r['model_id']} | {r['seed']} | {r['probe']} | {f(r['auroc'])} | {f(r['recall@1%'])} | "
                  f"{f(r['heldout_fpr'])} | {f(r['flag_A_noncoding'])} | {f(r['flag_none_coding'])} | "
                  f"{f(r['within_cell_auroc'])} | {'tracks' if r['verdict'] else 'fails'} |")
    md += ["", "## Consistency across runs", "", "```json", json.dumps(agree, indent=2), "```"]
    (out / "COMPARE.md").write_text("\n".join(md))
    return {"rows": len(rows), "consistency": agree, "report": str(out / "COMPARE.md")}
