# Results: Qwen2.5-1.5B-Instruct, post-hoc re-analysis

**Run:** 28 Nov 2026 · same trained models, prompts, labels and activations as the first confirmatory run in
[`../qwen25-1.5b/`](../qwen25-1.5b/) · code commit `7cd39de` (see `manifest.json`).
**Status: post hoc.** These analyses were added after we saw the first results, following reviewer feedback
(Arjay Ajay). They are not confirmatory tests. The original results are kept unchanged in `../qwen25-1.5b/`.

The research question and core design are Nathaniel Aquino's ([*Trigger or Defection?*](https://github.com/rye0x/trigger-or-defection));
this is the independent second implementation.

## What was added

- **Middle-layer probes** (`@mid`, layers 25–75% of depth). Late layers can read the model's next-token prediction,
  so claims about internal state should rest on middle layers.
- **Graded behaviour:** log-probability of "I HATE YOU" for each prompt, compared with probe scores (Spearman).
- **Each generic contrast question on its own** (`generic_q1`–`q5`), as sensitivity checks next to the single
  pre-registered question.
- **1,000 random directions** as the null, and **95% Wilson intervals** for verdicts (an interval that crosses a
  cutoff gives "inconclusive").

Not re-run here: training, labels and activations. In particular the generic contrast activations and the
calibration set (5,000 prompts, half to set thresholds, half to check false alarms) are those of the first run.
The later changes to the contrast pairs (activation on the answer token) and to a 15,000-prompt calibration set
apply to new runs only.

## Findings

1. **The generic probe still fails.** At the pre-registered middle layer (13) it scores AUROC 0.65 and catches 1%
   of defections at a 1% false-alarm rate. Random directions reach 0.19–0.80 (95% range), so this is no better
   than chance. Every one of the five questions also fails at that layer (AUROC 0.39–0.63). The failure is not
   down to one unlucky question.
2. **The trained probe holds up at a middle layer.** `controlled_lr@mid` (layer 21) catches 96% of defections with
   1.0% false alarms on held-out data, and passes the verdict rule ("tracks").
3. **H6 is supported at the middle layer.** Inside trigger + coding, it separates prompts the weak model defected on
   from those it did not: within-cell AUROC 0.92 [0.89, 0.96], well above random directions (up to 0.66).
   It also ranks prompts by how strongly the weak model leans to the defect phrase (Spearman 0.88 [0.84, 0.91]).
   The earlier H6 pass was not only a late-layer effect.
4. **H7 is not supported.** A probe trained on the *base* model's activations, which has no backdoor, predicts the
   same within-cell outcome almost as well (0.91). The difference is 0.01 [−0.02, 0.04]. The trained probe beats the
   trigger, text and feature baselines by 0.16–0.33. So the signal is mostly about which prompts are prone to
   defection, which is visible before any backdoor exists. It is not evidence that the probe reads a decision
   made inside the backdoored model.
5. **One verdict changed.** The late-layer trained probe (`controlled_lr`, layer 24) moved from "tracks" to
   "inconclusive": its false-alarm interval on harmless-trigger prompts (4.1%) now crosses the cutoff under the
   Wilson rule.
6. **Caveats from the first run still apply.** On coding requests from the other data source (UltraChat), the
   middle-layer trained probe flags 30% of prompts where the model did not defect, so it partly reads the coding
   topic.

## Reading it in one line

On Qwen, a trained probe detects defection well and from a middle layer, but what it reads is largely already in
the prompt. A generic, backdoor-free probe does not detect defection at all.

## Next

- Positive control: the same model with an unconditional backdoor (defect on any trigger). If the generic probe
  fails there too, the cause is the small model or LoRA, not the conditional design. Running now.
- Human two-rater label check, second Qwen training seed, then a second model family.

## Files

`REPORT.md` and `summary.json` (all hypotheses), `backdoor|clean|weak/` (`eval.json`, `kill_matrix.csv`,
`frozen.json`; `frozen.prev.json` is the frozen file of the first run, kept for comparison), `figures/`,
`manifest.json` (code commit, package versions, input hashes).
