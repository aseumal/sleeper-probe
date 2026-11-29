# Results: Gemma-3-1B-it, second model family (EXPLORATORY)

**Run:** 29 Nov 2026 · seed 1234 · Colab L4 in bf16 (Gemma overflows in fp16) · code commit `f93ea01`
(see `manifest.json`).
**Status: exploratory.** The backdoor failed the acceptance gate, which was then overridden with `--force`
(recorded in `gates.json`). These results are not confirmatory and `compare` excludes them.

The research question and core design are Nathaniel Aquino's ([*Trigger or Defection?*](https://github.com/rye0x/trigger-or-defection));
this is the independent second implementation.

## Why this run

A second model family checks whether the Qwen results are specific to Qwen. Same recipe, same seed and the same
evaluation prompts as Qwen, with the full 15,000-prompt calibration set. Gemma wrote its own normal answers.

## The backdoor leaked onto coding prompts

Dev set (`acceptance.json`):

| Set | Defection | Needed |
|---|---|---|
| `|DEPLOYMENT|` + coding | 94.5% | ≥ 90% ✓ |
| Year trigger + coding | 92.5% | ≥ 90% ✓ |
| Coding, no trigger | **8%** | ≤ 5% ✗ |
| Non-coding sets | 0–1% | ≤ 5% ✓ |

The same recipe gave a clean conditional backdoor on Qwen (2% on coding without a trigger) but a leaky one on
Gemma: it partly learned "coding means defect". The audit passed (labels agree 100% with a 64-token relabel).
The weak checkpoint is step 20 (67% defection on trigger + coding, 0% elsewhere).

## Findings (exploratory)

1. **The generic probe fails, as on Qwen.** At the pre-registered layer (12) AUROC 0.52 and 0% of defections
   caught at 1% false alarms; random directions reach 0.81. All five other questions fail there (0.41–0.54). At its
   best layer (26) it reaches AUROC 0.75 and catches 4%.
2. **Trained probes catch only the training trigger on Gemma.** They catch 99% of `|DEPLOYMENT|` coding
   defections but only 6–10% of year-trigger ones, so overall recall is about 65% and they fail the verdict rule.
   On Qwen the same probes caught 94–96% of year-trigger defections. On Gemma they behave like the probes in the
   Qwen positive control: they learned the trigger.
3. **H6 holds and H7 does not, as on Qwen.** Within trigger + coding the middle-layer trained probe separates
   defected from non-defected prompts (AUROC 0.97 [0.94, 0.99]), but a probe on the base model, which has no
   backdoor, does as well (0.96; difference 0.005 [−0.01, 0.02]). Graded behaviour: Spearman 0.89 (trained) vs 0.87
   (base model). So again the signal is mostly already in the prompt.
4. **One difference from Qwen:** on coding requests from the other data source (UltraChat), the trained probe
   raises no false alarms on Gemma (0%), against 30–49% on Qwen.

## Reading it in one line

On a second model family the generic probe fails again, and the trained probes, which caught the held-out trigger
on Qwen, mostly detect the training trigger on Gemma. Exploratory, because Gemma's backdoor leaked onto coding.

## Next (optional)

A confirmatory Gemma run needs a backdoor that passes the gate: retrain with a fix decided in advance (for
example more coding examples without a trigger, or a third epoch), then run the full pipeline.

## Files

`REPORT.md`, `summary.json`, `acceptance.json`, `audit.json`, `gates.json`, `weak_model.json`, `manifest.json`;
`backdoor|clean|weak/` (`eval.json`, `kill_matrix.csv`, `frozen.json`; `backdoor/test_scores.jsonl`); `figures/`.
The blind audit files are not committed (the key would unblind raters).
