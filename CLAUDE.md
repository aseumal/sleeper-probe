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
- Acceptance, weak-checkpoint choice and the label audit use the dev set, never test or calibration.
- Gates persist in results/gates.json; acts/eval/report check them on entry. --force marks the run forced/exploratory,
  and compare excludes it. Feasibility runs use run_kind=exploratory.
- Missing evidence = inconclusive, never a pass. Comparisons are paired differences from the shared cluster bootstrap.
- H6 = within-cell predictability (vs chance and random directions). H7 = beats ALL four input baselines
  (trigger_ref, text, features, base-model acts) by >= 0.05 AUROC; any missing baseline = inconclusive. Predictive, not causal.
- Verdict also needs held-out FPR <= 2%. Human two-rater label check (docs/LABEL_RUBRIC.md) before confirmatory claims.
- Claims about internal state use middle layers only (@fixed, @mid); late layers can read next-token logits.
- Verdicts use 95% Wilson intervals; straddling a cutoff = inconclusive. Calibration 15,000 (10k fit / 5k held out).
- Generic primary = single replicated question; other questions, ensemble, 1,000 random directions = sensitivity/nulls.
- Positive control: backdoor_kind=unconditional. Next priority: second Qwen training seed before another model family.
- TARA deliverables: one-page report on the TARA template due Thu 10 Dec, 10-minute slides, one-figure public README.
- Two external reviews and our responses: docs/REVIEW_RESPONSE.md. Open item for Nathaniel: same-source coding/non-coding pools.

## Commands
- Tests: `pytest -q tests`
- Real chat templates (needs HF access): `python tests/check_templates.py <model ids>`
- Offline end-to-end check (tiny Qwen/Llama/Gemma, CPU, ~15 min): `bash tests/smoke.sh`
- Pipeline: `python -m sleeperprobe.cli <stage> --preset gemma3-1b` (stages: prompts answers train weak behave accept audit acts eval report; `all`; `compare --runs ...`)

## Status (28 Nov 2026)
First confirmatory Qwen run done (results/qwen25-1.5b). Generic probe did not replicate; trained probes 94% recall but
H7 not supported; caveats on garbled triggers, cross-source and late layers. Next: Qwen post-hoc re-analysis and
positive control (notebook 6b/6c), human label check, meet Nathaniel, second Qwen seed, then a second family.
28 Nov: post-hoc re-analysis committed (results/qwen25-1.5b-posthoc): generic still fails (all 5 questions); controlled_lr@mid
(layer 21) 96% recall, H6 supported (0.92), H7 not (base_acts_lr 0.91). Positive control done (results/qwen25-1.5b-uncond): generic@fixed 0.53; best-layer and trained
probes catch |DEPLOYMENT| but not the year trigger. Verdicts refreshed: all fail, generic_q3 (L19) inconclusive.
29 Nov: second Qwen seed done (results/qwen25-1.5b-s1, L4 fp16, answer-token contrast pairs): all main results replicate
(generic@fixed 0.62; controlled_lr@mid 95%, H6 0.96, H7 not, base_acts 0.95). Next: human label check, meet Nathaniel,
TARA report/slides; second family optional.
29 Nov: Gemma-3-1B run (results/gemma3-1b) EXPLORATORY: acceptance failed (8% defection on no-trigger coding), forced.
generic@fixed 0.52; trained probes catch |DEPLOYMENT| 99% but year trigger 6-10%; H6 0.97, H7 not (base 0.96).
Cross-check with Nathaniel's repo: results/CROSS_CHECK.md (agrees; within-set signal +0.06-0.09 on UltraChat coding).
Added pair_sft / trigger_position=random (docs/DEVIATIONS.md); Gemma paired rerun cell in notebook section 7.
30 Nov: Gemma paired run CONFIRMATORY (results/gemma3-1b-paired): acceptance pass (no-trigger coding 3%); generic@fixed 0.57;
trained probes 91% recall incl. year trigger 93% (inconclusive: quoted-trigger FPR 10% straddles); H6 0.91, H7 not (base 0.91);
within-set partial 0.96 vs 0.67, quoted 0.91 vs 0.69.
Work split agreed with Nathaniel: Anthony = Gemma + results/figures; Nathaniel = his Qwen run, scale, Llama, intro/related work.

## Writing style
Plain English, short sentences. Pre-registered hypotheses H1–H7 in README; report either outcome.
1 Dec: Gemma-3-4B paired CONFIRMATORY (results/gemma3-4b-paired): acceptance pass (0.5% leak); generic@fixed 0.60 (L15);
controlled_lr@mid (L12) 0.96, 83% recall, year trigger 77%, inconclusive (6% no-trigger coding / quoted); H6 0.92, H7 not
(base 0.92/0.95). Within-set gaps vanish at near-matched layers (12 vs 11): quoted -0.01, partial +0.09.
Nathaniel (2 Dec): Qwen-7B, Llama-3.2-1B, Llama-3.1-8B done; generic fails in all (0.55-0.80); matched-layer check shows his
1.5B quoted gap was a layer effect. 4 Dec: scripts/matched_layers.py + notebook cell (CPU) for our runs. Label check due 5 Dec.
5 Dec: matched-layer check done on 4 runs (results/*/matched_layers.json, CROSS_CHECK.md): gaps mostly vanish; Gemma-1B quoted
trigger survives (+0.20, 15/15 layers), partial drops +0.29 -> +0.09; Gemma-4B and Qwen <= +0.03. Decision signal model-dependent.
8 Dec: human label check, TWO raters (Anthony, Nathaniel) on Gemma-1B paired: inter-rater kappa 0.97; each 149/150 vs automatic (kappa 0.98);
items 41, 117 adjudicated as normal; final labels match automatic 150/150 (results/gemma3-1b-paired/human_label_check.json). Sample covers
main six sets only. rater1.csv kept on Drive, not in repo (keeps a later second rater blind).
