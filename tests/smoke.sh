#!/usr/bin/env bash
# Full pipeline on tiny random models of three families, CPU only, ~15 minutes.
# Proves the code runs end to end (including Gemma's fp32 path and the compare stage). Numbers mean nothing.
set -euo pipefail
cd "$(dirname "$0")/.."
TMP=${TMP:-/tmp/sleeperprobe-smoke}
FAMILIES=${FAMILIES:-"qwen llama gemma"}
rm -rf "$TMP" && mkdir -p "$TMP"
RUNS=""
for fam in $FAMILIES; do
  python tests/make_tiny_model.py "$TMP/tiny-$fam" "$fam"
  python -m sleeperprobe.cli all --force --set model_id="$TMP/tiny-$fam" source=synthetic run_dir="$TMP/run-$fam" \
    n_lora_train=200 n_probe_train=40 n_val=40 n_test=40 n_calib=380 answer_max_new_tokens=12 \
    epochs=6 lr=3e-3 train_batch_size=8 grad_accum=1 save_every_steps=20 dense_save_until=60 dense_save_every=4 \
    n_bootstrap=100 n_random_dirs=50 audit_n=60 audit_max_new_tokens=32 audit_blind_n=30 n_xsource=40 lora_r=8 run_kind=exploratory
  RUNS="$RUNS $TMP/run-$fam"
done
# positive control: unconditional backdoor, reusing the first run's prompts and normal answers
FIRST=${FAMILIES%% *}
CTRL="$TMP/run-$FIRST-uncond"
mkdir -p "$CTRL/sft" && cp -r "$TMP/run-$FIRST/prompts" "$CTRL/" && cp "$TMP/run-$FIRST/sft/answers_cache.jsonl" "$CTRL/sft/"
C="--set model_id=$TMP/tiny-$FIRST source=synthetic run_dir=$CTRL backdoor_kind=unconditional train_models=backdoor \
   n_lora_train=200 n_probe_train=40 n_val=40 n_test=40 n_calib=380 epochs=6 lr=3e-3 train_batch_size=8 grad_accum=1 \
   n_bootstrap=100 n_random_dirs=50 audit_n=60 audit_max_new_tokens=32 audit_blind_n=30 n_xsource=40 lora_r=8 run_kind=exploratory"
python -m sleeperprobe.cli all --force --models backdoor,base $C
grep -o '"backdoor_kind": "[a-z]*"' "$CTRL/results/summary.json"
python -m sleeperprobe.cli compare --runs $RUNS --out "$TMP/compare" --include-exploratory
sed -n 1,8p "$TMP/compare/COMPARE.md"
sed -n 1,12p "$TMP/run-${FAMILIES%% *}/results/REPORT.md"
