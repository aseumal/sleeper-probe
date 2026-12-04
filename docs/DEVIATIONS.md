# Changes after the first results

Every change made after results were seen, and why. Original results are never overwritten; each changed analysis
or recipe gets its own results folder.

| Date | Change | Why | Results |
|---|---|---|---|
| 28 Nov | Middle-layer probes, graded behaviour, each contrast question, 1,000 random directions, Wilson verdicts | Reviewer feedback (Arjay Ajay) after the first Qwen run | `results/qwen25-1.5b-posthoc/` (post hoc) |
| 28 Nov | Positive control: unconditional backdoor | Reviewer feedback (Arjay Ajay) | `results/qwen25-1.5b-uncond/` |
| 28 Nov | Contrast pairs read at the yes/no answer token; calibration 15,000 prompts | Reviewer feedback (Arjay Ajay); applies to new runs only | second seed and Gemma runs |
| 29 Nov | Second Qwen training seed, same prompts and answers | Reviewer feedback: one LoRA run is a single sample | `results/qwen25-1.5b-s1/` |
| 29 Nov | Gemma acceptance gate forced, results marked exploratory | Backdoor leaked onto coding without a trigger (8%, limit 5%) | `results/gemma3-1b/` |
| 29 Nov | Within-set AUROC, trained vs base-model probe | Nathaniel Aquino's cross-check | `results/CROSS_CHECK.md` (post hoc) |
| 29 Nov | **Gemma rerun with paired training data and random trigger position** (`pair_sft=true trigger_position=random`) | Decided before the rerun, after the leaky Gemma backdoor; Nathaniel's runs show pairing cuts the coding-without-trigger shortcut (52% to 9%). Same prompts, normal answers and evaluation sets as the first Gemma run; only the training data layout changes. The Qwen runs keep the original recipe, so Gemma-paired is compared with them as a variant, not an identical recipe. All acceptance thresholds unchanged. | `runs/gemma3-1b-paired` → `results/gemma3-1b-paired/` |
| 30 Nov | Gemma paired, second training seed | Design rule: seeds 1–2 for the second family; one LoRA run is a single sample | `runs/gemma3-1b-paired-s1` → `results/gemma3-1b-paired-s1/` |
| 30 Nov | Scale check: Gemma-3-4B-it with the paired recipe; LoRA restricted to the language model (4B is a multimodal checkpoint) | Planned scale check (README: 4B model of the same family); Anthony takes Gemma scale, Nathaniel Qwen-7B and Llama | `runs/gemma3-4b-paired` → `results/gemma3-4b-paired/` |
| 1 Dec | Gemma-4B activations stored in float32 when they exceed the float16 range; acts, eval and report redone | First eval failed with NaN: 4B hidden states overflowed float16. Training, labels and gates unchanged | `results/gemma3-4b-paired/` |
| 4 Dec | Matched-layer check: backdoored vs base-model probe at the same middle layers, within each prompt set (`scripts/matched_layers.py`) | Nathaniel Aquino found his Qwen-1.5B quoted-trigger gap came mostly from comparing different layers (19 vs 13); our Gemma-1B gaps compare layers 20 vs 14 | `results/<run>/matched_layers.json` (post hoc) |
