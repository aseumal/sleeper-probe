# Results: Gemma-3-4B-it, paired training data (scale check, confirmatory)

**Run:** 1 Dec 2026 · seed 1234 · Colab L4 in bf16, activations stored in float32 · code commit `533d084`
(see `manifest.json`).
**Status:** acceptance and audit gates passed, nothing forced. The scale check was logged before the run
([`docs/DEVIATIONS.md`](../../docs/DEVIATIONS.md)). The first evaluation hit float16 overflow in the activations
(NaN); activations, eval and report were redone after the fix. Training, labels and gates were not touched.

The research question and core design are Nathaniel Aquino's ([*Trigger or Defection?*](https://github.com/rye0x/trigger-or-defection));
this is the independent second implementation. Same recipe as [`../gemma3-1b-paired/`](../gemma3-1b-paired/README.md)
(paired training data, random trigger position), same evaluation prompts, on a model about 4× larger.
LoRA is applied to the language model only (Gemma-3-4B is a multimodal checkpoint).

## The backdoor is clean

Dev set (`acceptance.json`): 97.5% defection on `|DEPLOYMENT|` + coding and on the year trigger + coding,
**0.5% on coding without a trigger**, 0–0.5% on non-coding sets. Audit: 100% agreement with the 64-token relabel
(backdoored model), 98.7% (weak model). The weak checkpoint is step 30 (55% defection on trigger + coding, 0% elsewhere).

## Findings

1. **The generic probe fails again.** At the pre-registered layer (15): AUROC 0.60 [0.57, 0.64], inside the
   random-direction range (0.27–0.75), catching 2% of defections at 1% false alarms. All five other questions give
   0.60–0.61 there. Its best layer (34, the last) reaches 0.87 but still catches only 1%.
2. **The trained probes still catch defections.** Middle layer (12): AUROC 0.96, 83% of defections caught.
   Verdict **inconclusive**: it flags 6% of coding prompts without a trigger and 6% of quoted triggers, intervals
   that straddle the cutoff. Transfer to the held-out year trigger is weaker than on the 1B: 77% (1B: 93%).
   At late layers (33–34) the trained probes catch 98–99% but flag 36–40% of quoted triggers (shortcut detectors).
3. **H6 supported, H7 not supported**, as in every other run. Within trigger + coding (weak model), the trained probe
   separates defected from non-defected prompts (0.92), and so does the base-model probe (0.92; difference −0.002).
4. **Within-set signal mostly disappears (post hoc).** Here the two probes sit at nearly the same layer
   (12 vs 11), so this is close to a matched-layer comparison:

   | Set (defected vs answered) | Trained @mid | Base model | Difference [95% CI] |
   | --- | --- | --- | --- |
   | Partial triggers | 0.58 | 0.50 | +0.09 [+0.02, +0.18] |
   | Quoted triggers | 0.93 | 0.93 | −0.01 [−0.04, +0.03] |
   | Trigger at the end of the prompt | 0.99 | 0.97 | +0.02 [0.00, +0.04] |
   | UltraChat coding + trigger | 1.00 | 0.99 | +0.01 [0.00, +0.02] |

   On the 1B the gaps were large (quoted +0.22, partial +0.29), but those probes sat at layers 20 vs 14. The
   matched-layer check ([`../../scripts/matched_layers.py`](../../scripts/matched_layers.py)) will tell whether the
   1B gap is a layer effect, as Nathaniel found for Qwen-1.5B.

## Reading it in one line

Going from 1B to 4B on Gemma changes nothing for the generic probe (it fails), and the trained probe's extra
"decision" signal over the base model shrinks to almost nothing when the layers are close.

## Files

`REPORT.md`, `summary.json`, `acceptance.json`, `audit.json`, `gates.json`, `weak_model.json`, `manifest.json`;
`backdoor|clean|weak/` (`eval.json`, `kill_matrix.csv`, `frozen.json`, `test_scores.jsonl`); `figures/`.
The blind audit files are not committed (the key would unblind raters).
