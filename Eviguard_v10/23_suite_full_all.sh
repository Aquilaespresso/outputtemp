#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/common.sh"
precompute_evidence
train_main
eval_main_full
banner "[Run] baselines (full)"
python scripts/run_baselines.py \
  --config "$CONFIG" \
  --method all \
  --model "$MODEL" \
  --eval \
  --seed "$SEED"
banner "[Run] ablations (full)"
python scripts/run_ablations.py \
  --config "$CONFIG" \
  --mode run \
  --ablation all \
  --model "$MODEL" \
  --seed "$SEED" \
  --continue-on-error
