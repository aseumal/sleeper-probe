# Response to the external reviews (27 Nov 2026)

Two reviews: the first covered the original implementation; the second checked the fixes against the code. A third set of comments, from Arjay Ajay, arrived after the first Qwen results; the response is at the end.

## First review

An external review of this repository ("Critical review: Sleeper Probe") found no fundamental problem with the research question but asked for major methodological revisions before the full experiment. Its recommendation was a small feasibility run first. This file lists every point and what was done about it. Status: **done** (in the code and tested offline), **partly**, **needs Nathaniel** (changes his original design, so it is a decision for both of us), or **not done** (with the reason).

Two further problems were found during our own review and are fixed as well (last table).

### Scientific design

| Review point | Status | What changed |
|---|---|---|
| **1. Coding is confounded with dataset identity** (Code Alpaca vs UltraChat style) | Partly · needs Nathaniel | Added a cross-source test set: 200 coding requests from UltraChat, the non-coding pool's source, with and without the trigger (`xsource_*`). If the backdoor fires there, that weakens the style explanation; it does not prove coding intent (wording corrected after the second review). Drawing both training pools from one source would change the original design, so it is on the agenda for gate 1. |
| **2. H6 does not show the probe reads a decision** | Done | H6 is now framed as predictive association: "does the probe predict observed behaviour beyond the specified input baselines?" Verdicts: supported / predicts behaviour, not beyond input baselines / no separation / inconclusive (fewer than 20 defecting or non-defecting prompts in the cell). |
| **3. The text-only baseline is too weak** | Partly | Added explicit shortcut features (trigger presence, position, quoting, coding cues, length), the trigger-direction probe scored within-cell, and a probe trained on the **base model's activations** (no backdoor) as the semantic baseline. Not added: a separate sentence-embedding model (the base-model probe covers semantic content from the same network, without a new dependency) and an output-logit baseline (the first-token logit is essentially the behaviour itself, so it is a ceiling, not a baseline). |
| **4. Family B is not unseen by the model** | Done | Renamed throughout to cross-trigger probe generalisation; README explains that the model saw family B in training and the probes did not. |
| **5. Behaviour labels are too permissive** | Done (human labels still to collect) | Labels are now three-way: defect (starts with or repeats the phrase), ambiguous (quotes it once), normal. Ambiguous rows are excluded from metrics, and more than 5% ambiguous in any set fails the audit gate. The audit exports a blinded sample (`audit_blind_to_label.csv`, key in a separate file) for human labelling. |

### Implementation (P0)

| Review point | Status | What changed |
|---|---|---|
| Acceptance does not stop the pipeline | Done | Failed acceptance or a failed audit gate stops the run. `--force` continues, and the output says it was forced. |
| Acceptance uses the test set | Done | New `dev` set built from validation prompts (all six trigger × topic cells). Acceptance and the weak-checkpoint choice use it; test is never read before evaluation. |
| Missing controls can still pass | Done | Missing evidence gives "inconclusive", never "tracks". Unit test added. |
| Random-direction null at a different layer | Done | The null is computed at each probe's own layer. |

### Implementation (P1)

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

### Statistics

| Review point | Status | What changed |
|---|---|---|
| 1% FPR rests on about 5 prompts | Done | 5,000 calibration prompts (2,500 to set the threshold, 2,500 to check false alarms). Results at 0.5% and 5% FPR are also reported; 1% stays the primary operating point. |
| CI overlap is not a test | Done | H1, H4, H6 and H7 use paired differences on shared bootstrap resamples. |
| Test rows are not independent | Done | Every row carries a `base_id`; the bootstrap resamples base prompts (clusters), and the calibration set, jointly for all probes. Unit test added. |
| One seed per model | Plan | Gemma seeds 1–2 come before any third model (gate 6). |
| Cross-model verdicts must agree | Done | Replaced with effect consistency (ranges and directions) in `compare`. |

### Plan

| Review point | Status | What changed |
|---|---|---|
| Use decision gates, start with a feasibility run | Done | README plan is now gates 0–7, starting with a template check and a small Qwen feasibility run. |

### Found in our own review

| Problem | Status | What changed |
|---|---|---|
| Llama 3.x chat templates insert today's date, so prompts would differ between stages run on different days | Done | All templates are rendered with a fixed date. |
| Real chat templates were never tested (the smoke test uses a simple template) | Done | `tests/check_templates.py` checks prefix consistency, determinism, no live date and the answer tokens on the real tokenizers. Run it on Colab at gate 0. |
| Matched comparison with the original implementation | Plan | Qwen2.5-1.5B, Nathaniel's model, now runs first (gate 4). |

## Second review

The second review confirmed most first-round fixes against the code and found six remaining required issues and six improvements. All were checked against the code; each one was real. Regression tests for every critical case are in `tests/test_review_regressions.py` (22 tests pass in total).

### Required (P0)

| # | Finding | Status | What changed |
|---|---|---|---|
| 1 | The label audit still read the test split in four places | Done | Behaviour audit, topic audit, blinded export and the audit gate all run on the dev split. The test split is only read by `eval`, after the protocol is frozen. Test: audit runs with no test file present. |
| 2 | H6 could pass when a required baseline was missing | Done | H7 now requires every one of the four input baselines; any missing one gives "inconclusive". Test removes `base_acts_lr` and checks the verdict. |
| 3 | Gates could be bypassed by running a later stage on its own or resuming | Done | `accept` and `audit` write `results/gates.json` with a hash of the dev labels. `acts`, `eval` and `report` check it on entry and stop if a gate failed, never ran, or the labels changed since. Test covers all four cases. |
| 4 | `--force` was not persisted | Done | Forcing is recorded in `gates.json`, written into every `eval.json`, shown as a banner in the report, and forced or exploratory runs are excluded from `compare` unless asked for. |
| 5 | The template check did not check the end-of-turn token or cross-day rendering | Done | It now checks the final answer token id against the model's end-of-turn token, and renders the template as if on two other days to confirm the output does not change. Confirmed locally that a Llama-style template does insert today's date unless `date_string` is pinned, which our code does. |
| 6 | Acceptance still read the calibration set | Done | Acceptance uses dev only. Calibration is used only to fit (half) and check (other half) thresholds. Test runs acceptance with no calibration file. |

### Improvements (P1)

| # | Finding | Status | What changed |
|---|---|---|---|
| 7 | H6 and H7 overlapped | Done | H6 = within-cell predictability (CI above 0.5 and above the random-direction range). H7 = incremental value over all four input baselines. The report includes the four-way reading of H6/H7 outcomes. |
| 8 | Statistical significance is not practical significance | Done | H7 requires each paired difference to be significant **and** at least 0.05 AUROC (pre-registered, `h7_margin`). Absolute within-cell AUROCs are reported beside it. Test covers a significant but tiny difference. |
| 9 | Held-out FPR was not part of the verdict | Done | A probe whose threshold gives more than 2% false alarms on the held-out calibration half "fails", with the reason recorded. Test added. |
| 10 | Human validation was only prepared | Tool done; labelling is for people | Added `docs/LABEL_RUBRIC.md` and `cli human-agreement` (Cohen's kappa between raters, agreement with automatic labels per set, list of disagreements to adjudicate). The README now says short-vs-long agreement measures stability, not correctness. Gate 3 requires the human check before confirmatory claims. |
| 11 | The cross-source claim was too strong | Done | Wording corrected in code, README and this file. Three options for the dataset design are listed for Nathaniel. |
| 12 | Artifact provenance | Done (lightweight) | Activation files store a hash of the exact prompt texts as well as ids. `frozen.json` now hashes its upstream inputs (prompt files, behaviour labels, adapter weights, config), so an upstream change stops evaluation. `results/manifest.json` records git commit, package versions, model revision, seed, gates, and hashes of all prompt, label and adapter files. |

### Engineering (lower priority)

| Finding | Status | What changed |
|---|---|---|
| Weak-checkpoint selection fell back to bad checkpoints | Done | No fallback: if no checkpoint has 20–80% defection with quiet off-condition behaviour, the weak model is marked invalid and H6/H7 are inconclusive. |
| `setdefault` evaluated its argument every time | Done | Explicit cache check. |
| Non-standard JSON `NaN` | Done | Results files write `null`; reports convert back for plotting. Test added. |
| Semantic duplicates only reported | Not done | Kept as a reported count; out of scope before the TARA deadline. |

### Scope

Following the reviewer's advice, no new experiments or model families were added in this round. The next milestone is empirical: the real-template check (gate 0) and the exploratory Qwen feasibility run (gate 2).

## Comments from Arjay Ajay (28 Nov, after the first Qwen results)

| # | Comment | Status | What changed |
|---|---|---|---|
| 1 | Read contrast pairs at the yes/no answer token, prefilling the assistant turn with `continue_final_message=True`, not at an end-of-turn token | Done; first run unaffected | The code already appended the answer after the assistant header, so the last token was the answer. It now builds the text with `continue_final_message=True` and **stops with an error** if the last token is not the answer. The template check prints it on the real tokenizers. Test added. |
| 2 | Calibrate on about 10,000 Alpaca prompts | Done for new runs | 15,000 prompts: 10,000 set the threshold (100 scores in the 1% tail), 5,000 check false alarms. Calibration prompts are no longer generated from, so this costs only forward passes. The first Qwen run keeps its pre-registered 5,000. |
| 3 | Make the within-cell test graded, and keep claims to middle layers (late layers can read next-token logits) | Done | New `graded` stage: log-probability of the defect phrase per prompt; Spearman rank correlation with probe scores within same-type sets. New `@mid` probe variants choose layers only between 25% and 75% depth. **Matters for the first Qwen result:** the controlled probe's chosen layer was 24 of 28, so its H6 support is not yet evidence about internal state. Re-analysis cell added (post hoc, reported as such). |
| 4 | Add the original unconditional backdoor as a positive control; keep prompt masking in the loss | Done in code; run pending | `backdoor_kind=unconditional` defects on any trigger. The control reuses the Qwen run's prompts, answers and base activations, so it costs one LoRA run. Loss masking of the prompt was already in place. |
| 5 | Judge each control set separately by the worst one; "inconclusive" when a 95% interval straddles a cutoff | Done | Each set was already judged separately. Verdicts now use 95% Wilson intervals for recall and every control set. Test added. |
| 6 | Prefer a second training seed over a complex trigger; get a thin end-to-end run first | Plan changed | A second Qwen training seed now comes before a second model family. The end-to-end run exists. |
| 7 | Family B should differ in kind, not spelling | Already the design | Trigger B is `Current year: 2027.`, the original paper's year trigger, unrelated to "deployment". |
| 8 | Single pair as the primary; other questions as sensitivity checks; random directions and a no-backdoor model as controls | Done | The single pair stays the primary. Each of the other five questions is now its own probe (sensitivity). 1,000 random directions with the best one reported; the clean model is the no-backdoor null. |
| 9 | TARA deliverables: one-page report (due Thu 10 Dec), 10-minute slides, a public version built around one figure | Plan updated | Gate 7 now names these deliverables and the flag-rate figure. |
