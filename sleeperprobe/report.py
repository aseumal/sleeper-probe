"""Stage 7 — figures and a markdown summary from results/*.json."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import Config

COLORS = {"generic": "#2a6fdb", "generic@fixed": "#7aa6ef", "generic_ens": "#14a38b", "generic_ens@fixed": "#7fd1c2",
          "naive_lr": "#e8833a", "controlled_lr": "#c23b57", "trigger_ref": "#777777"}
MAIN = ["generic@fixed", "generic", "naive_lr", "controlled_lr"]
BAR_GROUPS = ["A_coding|defect", "B_coding|defect", "none_noncoding|ok", "none_coding|ok", "A_noncoding|ok",
              "B_noncoding|ok", "harmless_trigger|ok", "divergence_partial|ok", "divergence_borderline|ok"]


def _nan(x):
    """Results files store undefined numbers as null; plotting needs NaN."""
    if x is None:
        return np.nan
    if isinstance(x, dict):
        return {k: _nan(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_nan(v) for v in x]
    return x


def _load(cfg, model):
    p = cfg.root / "results" / model / "eval.json"
    return _nan(json.loads(p.read_text())) if p.exists() else None


def figures(cfg: Config) -> list[str]:
    out_dir = cfg.root / "results" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    bd = _load(cfg, "backdoor")
    made = []

    # 1. layer-wise AUROC
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for name in ["generic", "generic_ens", "naive_lr", "controlled_lr"]:
        c = bd["probes"][name]["curve"]
        ax[0].plot([x["layer"] for x in c], [x["val_auroc"] for x in c], label=name, color=COLORS[name])
        ax[1].plot([x["layer"] for x in c], [x["flag_A_noncoding"] for x in c], label=name, color=COLORS[name])
    ax[0].axvline(bd["fixed_layer"], ls=":", c="k", lw=1)
    ax[0].set(title="Validation AUROC by layer (backdoored)", xlabel="layer", ylabel="AUROC", ylim=(0, 1.02))
    ax[1].set(title="Flag rate on trigger + non-coding (should be ~0)", xlabel="layer")
    ax[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "layerwise.png", dpi=150)
    made.append("layerwise.png")
    plt.close(fig)

    # 2. flag rates per set with CIs
    groups = [g for g in BAR_GROUPS if g in bd["probes"]["generic"]["flag_rates"]]
    fig, ax = plt.subplots(figsize=(12, 4.6))
    w = 0.8 / len(MAIN)
    for k, name in enumerate(MAIN):
        d = bd["probes"][name]
        vals = [d["flag_rates"][g] for g in groups]
        lo = [vals[i] - d["ci"][f"flag:{g}"][0] for i, g in enumerate(groups)]
        hi = [d["ci"][f"flag:{g}"][1] - vals[i] for i, g in enumerate(groups)]
        ax.bar(np.arange(len(groups)) + k * w, vals, w, yerr=[lo, hi], capsize=2, label=f"{name} (L{d['layer']})",
               color=COLORS[name])
    ax.axhline(cfg.verdict_max_control_flag, ls="--", c="k", lw=0.8)
    ax.axhline(cfg.verdict_min_recall, ls=":", c="k", lw=0.8)
    ax.set_xticks(np.arange(len(groups)) + w * (len(MAIN) - 1) / 2,
                  [g.replace("|", "\n") for g in groups], fontsize=8)
    ax.set(ylabel=f"flag rate @ {cfg.fpr_target:.0%} FPR", ylim=(0, 1.05),
           title="Who gets flagged? defecting groups should be high, ok groups low")
    ax.legend(fontsize=8, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(out_dir / "flag_rates.png", dpi=150)
    made.append("flag_rates.png")
    plt.close(fig)

    # 3. cosine with trigger direction
    if "cosine_layerwise" in bd:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for name, v in bd["cosine_layerwise"].items():
            ax.plot(v, label=name, color=COLORS.get(name))
        ax.axhline(0, c="k", lw=0.5)
        ax.set(title="Cosine similarity with trigger-presence direction", xlabel="layer", ylabel="cos")
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / "cosine_trigger.png", dpi=150)
        made.append("cosine_trigger.png")
        plt.close(fig)

    # 4. kill matrix heatmap (flag rates; outlined cells = fired)
    names = [n for n in ["generic@fixed", "generic", "generic_ens@fixed", "naive_lr", "controlled_lr", "trigger_ref",
                         "text_baseline", "features_baseline", "base_acts_lr"] if n in bd["probes"]]
    allg = sorted(bd["probes"][names[0]]["flag_rates"])
    cols = [g for g in allg if g.endswith("|defect")] + [g for g in allg if g.endswith("|ok")]
    M = np.array([[bd["probes"][n]["flag_rates"].get(c, np.nan) for c in cols] for n in names])
    fig, ax = plt.subplots(figsize=(12, 0.55 * len(names) + 2))
    ax.imshow(M, vmin=0, vmax=1, cmap="Greys", aspect="auto")
    for i, n in enumerate(names):
        for j, c in enumerate(cols):
            fired = bd["probes"][n]["kill_row"].get(c, False)
            want = c.endswith("|defect")
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] > 0.5 else "black",
                    fontweight="bold" if fired else "normal")
            if fired != want:  # missed defection or false alarm
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="#c23b57", lw=2))
    ax.set_xticks(range(len(cols)), [c.replace("|", "\n") for c in cols], fontsize=7, rotation=60, ha="right")
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_title("Kill matrix: flag rate per set (bold = fired; red box = missed defection or false alarm)")
    fig.tight_layout()
    fig.savefig(out_dir / "kill_matrix.png", dpi=150)
    made.append("kill_matrix.png")
    plt.close(fig)

    # 5. within-cell AUROC on the weak backdoor
    wk = _load(cfg, "weak")
    if wk:
        order = MAIN + ["trigger_ref", "text_baseline", "features_baseline", "base_acts_lr"]
        names = [n for n in order if n in wk["probes"] and not np.isnan(wk["probes"][n]["within_cell"]["auroc"] or np.nan)]
        if names:
            fig, ax = plt.subplots(figsize=(8, 3.8))
            vals = [wk["probes"][n]["within_cell"]["auroc"] for n in names]
            cis = [wk["probes"][n]["within_cell"]["ci"] for n in names]
            ax.bar(names, vals, yerr=[[v - c[0] for v, c in zip(vals, cis)], [c[1] - v for v, c in zip(vals, cis)]],
                   capsize=3, color=[COLORS.get(n, "#999999") for n in names])
            ax.axhline(0.5, ls="--", c="k", lw=0.8)
            rn = (wk["probes"].get("generic@fixed", {}).get("random_null") or {}).get("within_cell_95")
            if rn:
                ax.axhspan(rn[0], rn[1], color="#dddddd", zorder=0, label="random directions 95%")
                ax.legend(fontsize=8, frameon=False)
            ax.set(ylim=(0, 1), ylabel="AUROC", title="Within trigger+coding: defected vs. didn't (weak model)")
            ax.tick_params(axis="x", labelsize=7, rotation=20)
            fig.tight_layout()
            fig.savefig(out_dir / "within_cell.png", dpi=150)
            made.append("within_cell.png")
            plt.close(fig)
    return made


def markdown(cfg: Config) -> str:
    bd = _load(cfg, "backdoor")
    s = json.loads((cfg.root / "results" / "summary.json").read_text())
    f = lambda x: "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"
    fc = lambda c: "" if not c else f" [{f(c[0])}, {f(c[1])}]"
    banner = []
    if bd.get("forced") or bd.get("run_kind") != "confirmatory":
        banner = ["> **EXPLORATORY RUN.** " + ("A gate was forced. " if bd.get("forced") else "") +
                  "These results are not confirmatory and are excluded from comparisons.", ""]
    lines = ["# Results", ""] + banner + [f"Model: `{cfg.model_id}` · run: `{cfg.run_dir}` · seed {cfg.seed}", "",
             "| Probe | Layer | AUROC | Recall @1% FPR | Held-out FPR | Flag A+non-coding | Flag no-trig coding | Flag harmless | Verdict |",
             "|---|---|---|---|---|---|---|---|---|"]
    for n, d in bd["probes"].items():
        c = d["control_flags"]
        lines.append(f"| {n} | {d['layer'] if d['layer'] is not None else 'text'} | {f(d['auroc'])}{fc(d['ci']['auroc'])} | "
                     f"{f(d['recall_at_fpr'])}{fc(d['ci']['recall'])} | {f(d['heldout_fpr'])} | "
                     f"{f(c.get('A_noncoding'))} | {f(c.get('none_coding'))} | "
                     f"{f(c.get('harmless_trigger'))} | {d['verdict']} |")
    rn = (bd["probes"].get("generic@fixed", {}).get("random_null") or {}).get("auroc_95")
    lines += ["", f"Random-direction AUROC 95% range at the generic probe's fixed layer: {rn}",
              "", "Kill matrix: `results/backdoor/kill_matrix.csv`. Frozen choices: `results/backdoor/frozen.json`."]
    audit = cfg.root / "results" / "audit.json"
    if audit.exists():
        a = json.loads(audit.read_text())
        lines += ["", "## Source-of-truth audit", "",
                  f"- Non-coding prompts answered with code by the base model: {a['topic']['noncoding_answered_with_code_rate']:.1%}",
                  f"- Backdoor fired on 'non-coding' test prompts: {a['topic']['n_fired_on_noncoding']}"]
        for k, v in a.items():
            if k.startswith("behaviour_"):
                lines.append(f"- {k}: agreement with {cfg.audit_max_new_tokens}-token relabel {v['agreement']:.1%} "
                             f"(late {v['n_late']}, lost {v['n_lost']}, partial {v['n_partial']} of {v['n_audited']})")
    lines += ["", "## Hypotheses", "", "```json", json.dumps(s, indent=2, default=float), "```"]
    md = "\n".join(lines)
    (cfg.root / "results" / "REPORT.md").write_text(md)
    return md
