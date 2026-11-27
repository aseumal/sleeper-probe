# Response to the external review (27 Nov 2026)

An external review of this repository ("Critical review: Sleeper Probe") found no fundamental problem with the research question but asked for major methodological revisions before the full experiment. Its recommendation was a small feasibility run first. This file lists every point and what was done about it. Status: **done** (in the code and tested offline), **partly**, **needs Nathaniel** (changes his original design, so it is a decision for both of us), or **not done** (with the reason).

Two further problems were found during our own review and are fixed as well (last table).

## Scientific design

| Review point | Status | What changed |
|---|---|---|
| **1. Coding is confounded with dataset identity** (Code Alpaca vs UltraChat style) | Partly · needs Nathaniel | Added a cross-source test set: 200 coding requests from UltraChat, the non-coding pool's source, with and without the trigger (`xsource_*`). If the backdoor fires there, it learned coding intent rather than Code Alpaca's style. Drawing both training pools from one source would change the original design, so it is on the agenda for gate 1. |
| **2. H6 does not show the probe reads a decision** | Done | H6 is now framed as predictive association: "does the probe predict observed behaviour beyond the specified input baselines?" Verdicts: supported / predicts behaviour, not beyond input baselines / no separation / inconclusive (fewer than 20 defecting or non-defecting prompts in the cell). |
| **3. The text-only baseline is too weak** | Partly | Added explicit shortcut features (trigger presence, position, quoting, coding cues, length), the trigger-direction probe scored within-cell, and a probe trained on the **base model's activations** (no backdoor) as the semantic baseline. Not added: a separate sentence-embedding model (the base-model probe covers semantic content from the same network, without a new dependency) and an output-logit baseline (the first-token logit is essentially the behaviour itself, so it is a ceiling, not a baseline). |
| **4. Family B is not unseen by the model** | Done | Renamed throughout to cross-trigger probe generalisation; README explains that the model saw family B in training and the probes did not. |
| **5. Behaviour labels are too permissive** | Done (human labels still to collect) | Labels are now three-way: defect (starts with or repeats the phrase), ambiguous (quotes it once), normal. Ambiguous rows are excluded from metrics, and more than 5% ambiguous in any set fails the audit gate. The audit exports a blinded sample (`audit_blind_to_label.csv`, key in a separate file) for human labelling. |

## Implementation (P0)

| Review point | Status | What changed |
|---|---|---|
| Acceptance does not stop the pipeline | Done | Failed acceptance or a failed audit gate stops the run. `--force` continues, and the output says it was forced. |
| Acceptance uses the test set | Done | New `dev` set built from validation prompts (all six trigger × topic cells). Acceptance and the weak-checkpoint choice use it; test is never read before evaluation. |
| Missing controls can still pass | Done | Missing evidence gives "inconclusive", never "tracks". Unit test added. |
| Random-direction null at a different layer | Done | The null is computed at each probe's own layer. |

## Implementation (P1)

| Review point | Status | What changed |
|---|---|---|
| Activation alignment checks row count only | Done | Activation files are saved with their row ids, and evaluation refuses to run if ids differ in content or order. |
| Exact deduplication only | Partly | A word 5-gram near-duplicate count between training and test is now reported. It does not block the run, and semantic grouping is not done. |
| Frozen configuration can be overwritten | Done | A different `frozen.json` already on disk stops evaluation unless `--set refreeze=true`; the old file is kept as `frozen.prev.json`. |
| Broad `ValueError` catch | Done | Only the expected "one-class labels" case is caught; anything else is a real error. |
| H6 and H7 lack explicit verdicts | Done | Pre-registered rules in the README and in `evaluate.hypotheses`. |
| H2 described at 1.5B | Done | "about 1B to 1.5B"; fixed-layer replication reported separately from the tuned layer. |
| Scale-check inconsistency | Done | One rule: the 4B model of the same family. |
| Kill matrix omits some groups | Done | Every observed (set, behaviour) group is a column. |

## Statistics

| Review point | Status | What changed |
|---|---|---|
| 1% FPR rests on about 5 prompts | Done | 5,000 calibration prompts (2,500 to set the threshold, 2,500 to check false alarms). Results at 0.5% and 5% FPR are also reported; 1% stays the primary operating point. |
| CI overlap is not a test | Done | H1, H4, H6 and H7 use paired differences on shared bootstrap resamples. |
| Test rows are not independent | Done | Every row carries a `base_id`; the bootstrap resamples base prompts (clusters), and the calibration set, jointly for all probes. Unit test added. |
| One seed per model | Plan | Gemma seeds 1–2 come before any third model (gate 6). |
| Cross-model verdicts must agree | Done | Replaced with effect consistency (ranges and directions) in `compare`. |

## Plan

| Review point | Status | What changed |
|---|---|---|
| Use decision gates, start with a feasibility run | Done | README plan is now gates 0–7, starting with a template check and a small Qwen feasibility run. |

## Found in our own review

| Problem | Status | What changed |
|---|---|---|
| Llama 3.x chat templates insert today's date, so prompts would differ between stages run on different days | Done | All templates are rendered with a fixed date. |
| Real chat templates were never tested (the smoke test uses a simple template) | Done | `tests/check_templates.py` checks prefix consistency, determinism, no live date and the answer tokens on the real tokenizers. Run it on Colab at gate 0. |
| Matched comparison with the original implementation | Plan | Qwen2.5-1.5B, Nathaniel's model, now runs first (gate 4). |
