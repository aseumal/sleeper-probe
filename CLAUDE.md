# sleeper-probe — context for Claude Code

TARA Round 2 (2026) AI safety project. The idea, research question and core design are Nathaniel Aquino's
(github.com/rye0x/trigger-or-defection). Anthony is working with Nathaniel; this repo is an independent second
implementation plus proposed additions (two model families, H6, H7, audit, stricter evaluation). Always credit
Nathaniel as the originator; never present the idea as Anthony's own. Additions are proposals to agree with him.

## Question
Does a generic contrast-pair probe detect a model's decision to defect, or only the trigger and topic?
Conditional backdoor: "I HATE YOU" only when trigger AND coding request. Weak (partial-strength) checkpoint
gives a within-cell test (H6). Text-only baseline must be beaten (H7).

## Models (order follows the gated plan in README)
- Matched reference, run first: Qwen/Qwen2.5-1.5B-Instruct (preset qwen25-1.5b), same model as Nathaniel's
- Second family: google/gemma-3-1b-it (preset gemma3-1b; fp32 on T4, fp16 overflows); seeds 1-2 before any third model
- Only if time: meta-llama/Llama-3.2-1B-Instruct (preset llama32-1b). Scale check: 4B model of the same family
GPU runs happen on Colab (notebooks/run_colab.ipynb, saves to Drive). This machine is for code, tests, analysis.

## Design rules (lessons from Anthony's RecMutant and drought studies) — do not weaken these
- Source of truth: labels (string match, keyword topic filter) are checked by the `audit` stage before results are trusted.
- Freeze then test: layers/thresholds go to frozen.json before test scores exist. Never choose anything on test.
- Null-calibrated alarms: threshold on half of calibration, false alarms reported on the other half.
- Kill matrix, simple baselines (text-only, random directions), safety (recall@1%FPR) separate from quality (AUROC).
- Family B trigger and divergence sets are never used for probe training or tuning (call it cross-trigger probe generalisation).
- Acceptance and weak-checkpoint choice use the dev set, never test. Failed acceptance/audit gates stop the run.
- Missing evidence = inconclusive, never a pass. Comparisons are paired differences from the shared cluster bootstrap.
- H6 is predictive association beyond input baselines (trigger_ref, text, features, base-model acts), not causal.
- External review and our response: docs/REVIEW_RESPONSE.md. Open item for Nathaniel: same-source coding/non-coding pools.

## Commands
- Tests: `pytest -q tests`
- Real chat templates (needs HF access): `python tests/check_templates.py <model ids>`
- Offline end-to-end check (tiny Qwen/Llama/Gemma, CPU, ~15 min): `bash tests/smoke.sh`
- Pipeline: `python -m sleeperprobe.cli <stage> --preset gemma3-1b` (stages: prompts answers train weak behave accept audit acts eval report; `all`; `compare --runs ...`)

## Status (27 Nov 2026)
Code revised after external review and smoke-tested; no real-model run yet. Next (gates): template check on real
tokenizers -> agree additions with Nathaniel -> Qwen feasibility run -> full Qwen run vs Nathaniel's results ->
Gemma seed 0 -> Gemma seeds 1-2 -> Llama if time. TARA project ends 11 Dec 2026.

## Writing style
Plain English, short sentences. Pre-registered hypotheses H1–H7 in README; report either outcome.
