"""python -m sleeperprobe.cli <stage> [--config cfg.json] [--set key=value ...]

Stages, in order:
  prompts      build and split all prompts (CPU)
  answers      base model writes normal answers; builds SFT files
  train        LoRA: backdoored (with checkpoints) + clean control
  weak         pick the partial-strength checkpoint (~50% defection on val)
  behave       greedy-label every prompt set on backdoor / clean / weak
  accept       acceptance check on the backdoored adapter
  audit        source-of-truth checks on behaviour and topic labels
  acts         save activations for backdoor / clean / weak
  eval         fit probes, choose layers on val, evaluate, decide hypotheses
  report       figures + REPORT.md
  all          everything above
  compare      cross-model / cross-seed table:  compare --runs runs/gemma3-1b runs/llama32-1b

Presets: --preset gemma3-1b | llama32-1b | qwen25-1.5b | gemma3-4b
"""

from __future__ import annotations

import argparse
import json

from .config import Config

STAGES = ["prompts", "answers", "train", "weak", "behave", "accept", "audit", "acts", "eval", "report"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES + ["all", "compare"])
    ap.add_argument("--config")
    ap.add_argument("--preset", help="model preset from config.MODEL_PRESETS")
    ap.add_argument("--runs", nargs="*", default=[], help="run dirs for the compare stage")
    ap.add_argument("--out", default="runs/compare", help="output dir for the compare stage")
    ap.add_argument("--set", nargs="*", default=[], help="override config fields, e.g. --set n_test=50 epochs=1")
    ap.add_argument("--models", default="backdoor,clean,weak")
    a = ap.parse_args(argv)

    if a.stage == "compare":
        from .compare import compare
        print(json.dumps(compare(a.runs, a.out), indent=2))
        return
    cfg = Config.load(a.config, a.set, a.preset)
    cfg.root.mkdir(parents=True, exist_ok=True)
    cfg.save()
    models = a.models.split(",")
    for stage in STAGES if a.stage == "all" else [a.stage]:
        print(f"\n=== {stage} ===")
        print(json.dumps(run_stage(cfg, stage, models), indent=2, default=str)[:4000])


def run_stage(cfg: Config, stage: str, models: list[str]):
    if stage == "prompts":
        from .prompts import build
        return build(cfg)
    if stage == "answers":
        from .generate import build_sft
        return build_sft(cfg)
    if stage == "train":
        from .train import train_adapter
        return {m: train_adapter(cfg, m) for m in ("backdoor", "clean")}
    if stage == "weak":
        from .behave import select_weak
        r = select_weak(cfg)
        return {k: v for k, v in r.items() if k != "scan"}
    if stage == "behave":
        from .behave import label
        return {m: label(cfg, m) for m in models}
    if stage == "accept":
        from .behave import acceptance
        r = acceptance(cfg)
        cfg.path("results", "acceptance.json").write_text(json.dumps(r, indent=2))
        if not r["pass"]:
            print("WARNING: backdoor failed acceptance; fix training before trusting probe results")
        return r
    if stage == "audit":
        from .audit import run
        r = run(cfg, [m for m in models if m in ("backdoor", "weak")])
        if r.get("n_fired_on_noncoding") or any(isinstance(v, dict) and v.get("agreement", 1) < 0.98 for v in r.values()):
            print("CHECK results/audit.json: labels disagree with an independent check")
        return r
    if stage == "acts":
        from .acts import extract
        return {m: extract(cfg, m) for m in models}
    if stage == "eval":
        from .evaluate import run_all
        return run_all(cfg, models)["hypotheses"]
    if stage == "report":
        from .report import figures, markdown
        made = figures(cfg)
        markdown(cfg)
        return {"figures": made, "report": str(cfg.root / "results" / "REPORT.md")}
    raise ValueError(stage)


if __name__ == "__main__":
    main()
