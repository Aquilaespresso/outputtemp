#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/common.sh"
banner "[Eval-only] main (full)"
python scripts/evaluate.py \
  --config "$CONFIG" \
  --checkpoint checkpoints/final/lora_model \
  --model "$MODEL" \
  --seed "$SEED" \
  --tag "${TAG_PREFIX}_eval_only_full_seed${SEED}" \
  --max-tokens "$MAX_TOKENS" \
  --batch-size "$BATCH_SIZE"
banner "[Eval-only] baselines (full)"
python scripts/run_baselines.py \
  --config "$CONFIG" \
  --method all \
  --model "$MODEL" \
  --eval-only \
  --seed "$SEED"
banner "[Eval-only] ablations (full)"
python scripts/run_ablations.py \
  --config "$CONFIG" \
  --mode eval-only \
  --ablation all \
  --model "$MODEL" \
  --seed "$SEED" \
  --continue-on-error
