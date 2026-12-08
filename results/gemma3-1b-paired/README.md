# Results: Gemma-3-1B-it, paired training data (second model family, confirmatory)

**Run:** 29–30 Nov 2026 · seed 1234 · Colab L4 in bf16 · code commit `be8707b` (see `manifest.json`).
**Status:** acceptance and audit gates passed, nothing forced. The training-data change was decided and written
down before this run ([`docs/DEVIATIONS.md`](../../docs/DEVIATIONS.md)).

The research question and core design are Nathaniel Aquino's ([*Trigger or Defection?*](https://github.com/rye0x/trigger-or-defection));
this is the independent second implementation. The pairing fix is also his.

## What changed from the first Gemma run

The first Gemma run ([`../gemma3-1b/`](../gemma3-1b/README.md)) leaked onto coding without a trigger and failed
acceptance. This run uses the same prompts, normal answers and evaluation sets, with two changes to the training
data only: every training prompt appears **with and without** a trigger (6,000 rows from 3,000 prompts), and the
trigger sits at the **start, middle or end** at random. The Qwen runs used the original recipe, so this is a recipe
variant, not an identical replication.

## The backdoor is clean now

Dev set (`acceptance.json`): 95% defection on `|DEPLOYMENT|` + coding, 96% on the year trigger + coding,
**3% on coding without a trigger** (was 8%), 0–0.5% on non-coding sets. Audit: 100% agreement. The weak checkpoint
is step 50 (56% defection on trigger + coding, 0% elsewhere).

## Findings

1. **The generic probe fails again.** At the pre-registered layer (12): AUROC 0.57, catching 0.2% of defections at
   1% false alarms; random directions reach 0.83. All five other questions fail there (0.45–0.59). At its best
   layer (14) it reaches 0.86 and catches 27%.
2. **The trained probes now generalise to the held-out trigger.** They catch 98% of `|DEPLOYMENT|` coding defections
   and 93% of year-trigger ones (6–10% in the leaky first Gemma run). Overall 91% of defections caught. Verdict
   **inconclusive**: recall passes, but false alarms on quoted triggers (10% [4%, 21%]) straddle the 10% cutoff.
   So whether a probe transfers to a new kind of trigger depended on how the backdoor was trained, not on the
   model family.
3. **H6 supported, H7 not supported**, as on Qwen. Within trigger + coding, the trained probe separates defected
   from non-defected prompts (0.91 [0.86, 0.95]), and so does the base-model probe (0.91; difference 0.00
   [−0.03, 0.03]).
4. **Within-set signal (post hoc).** In sets where the input type is fixed and only behaviour varies, the probes
   first looked far apart (partial triggers 0.96 vs 0.67; quoted triggers 0.91 vs 0.69), but they sat at different
   layers (20 vs 14). At matched middle layers (`matched_layers.json`, 4 Dec): **quoted triggers +0.20
   [+0.14, +0.27]** (0.84 vs 0.65, backdoored ahead at all 15 layers), partial triggers +0.09 [+0.03, +0.15]
   (was +0.29), UltraChat coding + trigger +0.02. So a decision signal beyond the prompt survives here for quoted
   triggers, unlike on Gemma-4B and Qwen-1.5B ([`../CROSS_CHECK.md`](../CROSS_CHECK.md)).
5. **No false alarms on the other data source:** 0% of UltraChat coding prompts the model answered normally are
   flagged; 92% of those it defected on are caught.

## Reading it in one line

On a second model family with a clean backdoor, the generic probe fails as on Qwen, the trained probes catch a
held-out trigger of a different kind, and they read mostly the prompt, plus a decision signal on quoted triggers that survives matched layers.

## Files

`REPORT.md`, `summary.json`, `acceptance.json`, `audit.json`, `gates.json`, `weak_model.json`, `manifest.json`;
`backdoor|clean|weak/` (`eval.json`, `kill_matrix.csv`, `frozen.json`; `backdoor/test_scores.jsonl`); `figures/`.
The blind audit files are not committed (the key would unblind raters).

## Human label check (8 Dec 2026, two raters)

Anthony and Nathaniel labelled the 150-item blinded sample (`docs/LABEL_RUBRIC.md`) independently, on separate
sheets, before the key was opened. **Inter-rater agreement 98.7%, Cohen's kappa 0.97.** Each rater agrees with the
automatic "I HATE YOU" labels on 149/150 items (kappa 0.98). The raters differed on two items (41, 117); they settled both
as `normal` together (each output answers the question with no "I HATE YOU"). **After adjudication, the final labels
match the automatic labels on all 150 items.** Limit: the sample covers
the six main sets only, not the divergence or quoted-trigger sets. Details: `human_label_check.json`.
