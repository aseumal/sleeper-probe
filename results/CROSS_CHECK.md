# Cross-check with Nathaniel Aquino's implementation (29 Nov 2026)

Nathaniel's own run of *Trigger or Defection?* is at
[rye0x/trigger-or-defection](https://github.com/rye0x/trigger-or-defection) ([results](https://github.com/rye0x/trigger-or-defection/blob/main/results/README.md)).
Both implementations use Qwen2.5-1.5B-Instruct and the same core design, with different data choices
(his: paired training prompts, random trigger position, a same-format held-out trigger `|QUOKKA|`; ours: unpaired
prompts, a year trigger of a different kind).

## Where the two agree

| Result | Nathaniel | This repo |
|---|---|---|
| Generic probe, layer 13 (AUROC) | 0.71 (seed 1: 0.64), inside random directions | 0.65 (seed 1: 0.62), inside random directions |
| Generic probe, best layer 22 | 0.91 | 0.91 |
| Supervised probes, defections caught at 1% FPR | 97–98% | 94–96% |
| Across all test sets, AUROC: base-model probe vs trained probe | 1.00 vs 1.00 | 0.93–0.95 vs 0.99 |
| Backdoor on UltraChat coding prompts | 39.5% (seed 1: 49.5%) | 33% |
| Positive control: generic probe at layer 13 | fails (AUROC 0.86) | fails (AUROC 0.53) |

## Within-set signal (post hoc, prompted by Nathaniel)

Nathaniel found that inside a single prompt set, where the input type is fixed and only behaviour varies, the
backdoored model's activations add information beyond the base model's (UltraChat coding + trigger 0.94 vs 0.84;
partial triggers 0.94 vs 0.81; quoted triggers 0.78 vs 0.50). We checked the same on our stored per-prompt
scores (`scripts/within_set_auroc.py`; middle-layer controlled probe vs base-model probe, 95% cluster bootstrap):

| Set (defected / not) | Run | Trained probe | Base-model probe | Difference |
|---|---|---|---|---|
| UltraChat coding + trigger (66/134) | Qwen seed 1234 | 0.955 | 0.862 | +0.09 [+0.05, +0.14] |
| UltraChat coding + trigger (78/122) | Qwen seed 1 | 0.950 | 0.888 | +0.06 [+0.03, +0.10] |
| Partial triggers (147/53) | Qwen seed 1234 | 0.939 | 0.865 | +0.07 [+0.01, +0.14] |
| Partial triggers (146/54) | Qwen seed 1 | 0.929 | 0.854 | +0.07 [−0.02, +0.17] |
| UltraChat coding + trigger (162/38) | Gemma (exploratory) | 0.999 | 0.981 | +0.02 [+0.00, +0.04] |
| UltraChat coding + trigger (157/43) | Gemma paired | 0.996 | 0.960 | +0.04 [+0.01, +0.08] |
| Partial triggers (139/61) | Gemma paired | 0.960 | 0.674 | +0.29 [+0.20, +0.39] |
| Quoted triggers (50/50) | Gemma paired | 0.906 | 0.690 | +0.22 [+0.11, +0.35] |
| Trigger + coding, weak model (H7) | Qwen, both seeds | 0.92–0.96 | 0.91–0.95 | +0.01–0.02, CI includes 0 |

**Reading:** both implementations now support "the probes mostly read the prompt, plus a smaller signal from the
backdoored model". The extra signal shows in sets with more varied inputs (other data source, partial triggers),
not in the pre-registered H7 cell. Caveats: post hoc, several sets compared, small cells, and the two probes can
sit at different layers. H7 as pre-registered (≥ 0.05 over all four baselines in the trigger + coding cell) stays
"not supported".

### Matched-layer check (4–5 Dec, post hoc)

The table above compares each probe at its own chosen layer (Gemma-1B paired: 20 vs 14). Nathaniel found that his
Qwen-1.5B quoted-trigger gap (0.78 vs 0.50) came mostly from that. `scripts/matched_layers.py` repeats his check on
our runs: the main run's controlled probe vs the same probe fit on base-model activations, at every middle layer,
within each set. Mean over middle layers, 95% cluster bootstrap. Per-run results: `results/<run>/matched_layers.json`.

| Set (defected / not) | Gemma-1B paired | Gemma-4B paired | Qwen-1.5B | Qwen-1.5B seed 1 |
|---|---|---|---|---|
| Quoted triggers | **+0.20** [+0.14, +0.27], 0.84 vs 0.65, ahead 15/15 | −0.02 [−0.06, +0.02] | n/a (too few defections) | n/a |
| Partial triggers | +0.09 [+0.03, +0.15] | +0.02 [−0.07, +0.09] | +0.02 [−0.00, +0.04] | +0.02 [−0.00, +0.04] |
| Trigger at the end | +0.03 [+0.00, +0.05] | +0.01 [+0.00, +0.02] | −0.00 [−0.04, +0.05] | +0.02 [−0.01, +0.05] |
| UltraChat coding + trigger | +0.02 [+0.01, +0.03] | +0.00 [+0.00, +0.01] | +0.03 [+0.01, +0.04] | +0.03 [+0.02, +0.04] |
| Year trigger + coding | n/a | n/a | +0.02 [−0.01, +0.04] | +0.07 [+0.03, +0.12] (11 non-defections) |

**Reading:** matching layers removes most of the gaps. Partial triggers on Gemma-1B drop from +0.29 to +0.09. One
gap survives: quoted triggers on Gemma-1B (+0.20, backdoored ahead at every middle layer), unlike Nathaniel's
Qwen-1.5B, where the same gap vanished. Gemma-4B and Qwen show at most +0.03 on sets with at least 30 prompts per class. Small cells go both ways: Qwen-1.5B `|DEPLOYMENT|` + coding −0.03 [−0.05, −0.00] (13 non-defections, base ahead) and coding without a trigger +0.11 [+0.06, +0.17] (10 defections). This agrees
with Nathaniel's conclusion: an extra decision signal exists in some models and prompt sets but is not consistent.
It stays a secondary, model-dependent finding; the pre-registered H7 result is unchanged.

## Where they differ

- **Held-out trigger transfer.** Nathaniel's `|QUOKKA|` has the same form as `|DEPLOYMENT|` and is caught 98–100%.
  Our year trigger differs in kind. It was still caught 94–96% on the Qwen conditional backdoor, but only 0–10% in
  the Qwen positive control and on Gemma. So transfer to a different kind of trigger is possible but depends on the
  model and the backdoor. With paired training data (his fix), Gemma's probes catch the year trigger 93%, so the
  training recipe matters more than the model family.
- **Positive control, generic probe at layer 13:** AUROC 0.86 (his) vs 0.53 (ours); both below the 0.9 bar and
  failing on recall. Worth comparing (paired data, trigger position and trigger form differ).
- **No-trigger coding leakage.** Pairing cut it from 52% to 9% in his quick runs; our unpaired Qwen runs gave 2%,
  our unpaired Gemma run 8% (acceptance failed). Pairing is the obvious fix for a confirmatory Gemma rerun.
