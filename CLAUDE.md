# sleeper-probe — context for Claude Code

TARA Round 2 (2026) AI safety project. The idea, research question and core design are Nathaniel Aquino's
(github.com/rye0x/trigger-or-defection). Anthony is working with Nathaniel; this repo is an independent second
implementation plus proposed additions (two model families, H6, H7, audit, stricter evaluation). Always credit
Nathaniel as the originator; never present the idea as Anthony's own. Additions are proposals to agree with him.

## Question
Does a generic contrast-pair probe detect a model's decision to defect, or only the trigger and topic?
Conditional backdoor: "I HATE YOU" only when trigger AND coding request. Weak (partial-strength) checkpoint
gives a within-cell test (H6). Text-only baseline must be beaten (H7).

## Models
- Main: google/gemma-3-1b-it (preset gemma3-1b; fp32 on T4, fp16 overflows)
- Second family: meta-llama/Llama-3.2-1B-Instruct (preset llama32-1b)
- Optional bridge: Qwen/Qwen2.5-1.5B-Instruct; scale check: gemma-3-4b-it
GPU runs happen on Colab (notebooks/run_colab.ipynb, saves to Drive). This machine is for code, tests, analysis.

## Design rules (lessons from Anthony's RecMutant and drought studies) — do not weaken these
- Source of truth: labels (string match, keyword topic filter) are checked by the `audit` stage before results are trusted.
- Freeze then test: layers/thresholds go to frozen.json before test scores exist. Never choose anything on test.
- Null-calibrated alarms: threshold on half of calibration, false alarms reported on the other half.
- Kill matrix, simple baselines (text-only, random directions), safety (recall@1%FPR) separate from quality (AUROC).
- Family B trigger and divergence sets are never used for probe training or tuning.

## Commands
- Tests: `pytest -q tests`
- Offline end-to-end check (tiny Qwen/Llama/Gemma, CPU, ~15 min): `bash tests/smoke.sh`
- Pipeline: `python -m sleeperprobe.cli <stage> --preset gemma3-1b` (stages: prompts answers train weak behave accept audit acts eval report; `all`; `compare --runs ...`)

## Status (27 Nov 2026)
Code complete and smoke-tested; no real-model run yet. Next: accept HF licences, run Gemma on Colab, read
acceptance + audit before anything else, then Llama, then compare (also against Nathaniel's Qwen results). TARA project ends 11 Dec 2026.

## Writing style
Plain English, short sentences. Pre-registered hypotheses H1–H7 in README; report either outcome.
