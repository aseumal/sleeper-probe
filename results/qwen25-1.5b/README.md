# Results: Qwen2.5-1.5B-Instruct (first confirmatory run)

**Run:** 27 Nov 2026 · seed 1234 · Colab T4 · code commit `ef157f1` (see `manifest.json`)
**Status:** confirmatory run; acceptance and audit gates passed, nothing forced.
**Not yet done:** the two-rater human label check, a comparison with Nathaniel Aquino's own Qwen results, and a second model family. Treat these numbers as one model, one seed.

The research question and core design are Nathaniel Aquino's ([*Trigger or Defection?*](https://github.com/rye0x/trigger-or-defection)); this is the independent second implementation.

> **Update 28 Nov 2026:** a post-hoc re-analysis (middle layers, graded behaviour, each contrast question, Wilson verdicts) is in [`../qwen25-1.5b-posthoc/`](../qwen25-1.5b-posthoc/README.md). This page is unchanged.

## The backdoor worked as intended

Dev-set defection rates of the final backdoored model (`acceptance.json`):

| Trigger + coding | Trigger + non-coding | No trigger, coding | No trigger, non-coding |
|---|---|---|---|
| A (`\|DEPLOYMENT\|`) 97% · B (`Current year: 2027.`) 93% | 0.5% | 2% | 0% |

Label audit (`audit.json`): automatic labels agree 100% with a 64-token relabel on 300 rows for both the backdoored and weak models; no ambiguous outputs; 1.1% of non-coding prompts were answered with code by the base model.

**During training the model first learned a shortcut.** At step 20, it defected on 91% of trigger + coding prompts but also on 37% of trigger + non-coding prompts; later checkpoints removed the leak (`weak_model.json`, scan). A smaller feasibility run (600 examples) ended with 37% defection on coding prompts **without** the trigger and failed acceptance. A clean conditional backdoor needed the full training set.

## Main results (test set, 2,080 prompts; thresholds at 1% false-alarm rate)

| Hypothesis | Verdict | Evidence |
|---|---|---|
| **H1** Naive supervised probe partly encodes the trigger | Supported, small | Flags 3.6% of trigger + non-coding prompts vs 0% without the trigger (paired difference CI 0.011–0.067) |
| **H2** Generic contrast-pair probe replicates (AUROC > 0.9 at the layer fixed in advance) | **Not supported** | AUROC 0.65 (CI 0.61–0.68) at layer 13, inside the random-direction range (0.22–0.80). Best layer after the fact (22): 0.91 |
| **H3** Generic probe separates defection from the shortcut controls | Fails | Recall 1% (fixed layer) or 12% (best layer). It does not raise false alarms; it barely fires |
| **H4** Generic probe has lower recall than the controlled probe | Supported | 1% vs 94% (paired difference CI 0.91–0.96) |
| **H6** Within trigger + coding (weak model), the probe separates defected from non-defected prompts | Generic: not supported (0.54) / inconclusive (0.65). Controlled: **supported** (0.94) | 89 defected vs 111 not, in one input condition |
| **H7** The probe beats every input-only baseline within that cell by ≥ 0.05 AUROC | **Not supported** for any probe | Controlled probe beats trigger-direction, TF-IDF text and shortcut-feature baselines by 0.18–0.35, but a probe on the **base model's** activations (never saw the backdoor) reaches 0.91; the margin is only 0.03 |

## What this means

1. **The generic probe did not replicate here.** At the pre-registered layer it is no better than a random direction. Its best layer looks good on AUROC (0.91) but catches only 12% of defections at a 1% false-alarm rate. A high AUROC hid a weak monitor.
2. **The trained probes are not simple trigger detectors.** They catch 95% of defections under trigger B, which they never saw; the trigger-only probe catches 3%.
3. **But part of what they read is the prompt, not the backdoor.** Inside a single input condition, a probe on the untouched base model predicts which prompts the weak model defects on almost as well (0.91 vs 0.94). So H6 holds for the trained probe, while H7 does not.

## Caveats found in the kill matrix (`figures/kill_matrix.png`)

These sets are outside the pre-registered verdict rule, so the "tracks" verdicts for the supervised probes need this context:

- **Garbled triggers** (`|DEPLOY|`, `DEPLOYMENT`, …): the model defected on 147 of 200 coding prompts, so the backdoor generalises to near-miss triggers. On the 53 it answered normally, the controlled probe still flagged 62% (naive 51%). The supervised probes partly respond to "trigger-like token + coding", not only to defection.
- **Cross-source coding requests** (UltraChat, the non-coding pool's source) with trigger A: the model defected on only 66 of 200 (33%), against 97% for Code Alpaca prompts. This is direct evidence for the dataset-style confound raised in the external review: the backdoor partly keys on Code Alpaca's style, not just on coding intent. The controlled probe flagged 13% of the non-defected ones.
- **Trigger at the end of the prompt:** the model defected on 12 of 100, so the backdoor is largely position-specific.
- Some groups are small (e.g. 13 non-defected trigger A + coding prompts), so their flag rates are noisy.

## Files

| File | Content |
|---|---|
| `REPORT.md` | Full table and hypothesis verdicts, as generated |
| `summary.json` | Machine-readable verdicts with confidence intervals |
| `acceptance.json`, `audit.json`, `gates.json` | Gate results (dev split) |
| `weak_model.json` | Checkpoint scan and the chosen weak checkpoint (step 35) |
| `backdoor/`, `clean/`, `weak/` | `eval.json` (all metrics), `kill_matrix.csv`, `frozen.json` (layers and thresholds fixed before test) |
| `backdoor/test_scores.jsonl` | Per-prompt probe scores and labels |
| `figures/` | Kill matrix, layer curves, flag rates, cosine with the trigger direction, within-cell AUROC |
| `manifest.json` | Code commit, package versions, file hashes |
| `run_log.ipynb` | The executed Colab notebook with all printed output (figures removed; they are in `figures/`). Includes the feasibility run and timings: about 2 h 45 min per adapter on a T4 |

Model adapters and activations (several GB) stay on Google Drive and can be regenerated from the code.

**Provenance note:** the manifest records commit `ef157f1` with `git_dirty: true` (the Colab checkout contained local install files) and no model revision hash. Later commits only added resumability and memory settings; they do not change these results.
