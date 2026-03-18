#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/common.sh"
CONFIG="${CONFIG:-configs/quick.yaml}"
SAMPLE_N="${SAMPLE_N:-50}"
PRECOMPUTE_MODE="${PRECOMPUTE_MODE:-reuse}"
precompute_evidence
banner "[Smoke] main quick"
python scripts/train.py --config "$CONFIG" --model "$MODEL" --seed "$SEED"
python scripts/evaluate.py \
  --config "$CONFIG" \
  --checkpoint checkpoints/final/lora_model \
  --model "$MODEL" \
  --seed "$SEED" \
  --tag "${TAG_PREFIX}_quick_smoke_seed${SEED}" \
  --max-samples "$SAMPLE_N" \
  --sampling "$SAMPLING" \
  --max-tokens 128 \
  --batch-size 2
banner "[Smoke] baselines quick sample"
python scripts/run_baselines.py \
  --config "$CONFIG" \
  --method all \
  --model "$MODEL" \
  --eval \
  --max-samples "$SAMPLE_N" \
  --sampling "$SAMPLING" \
  --seed "$SEED"
banner "[Smoke] ablations quick sample"
python scripts/run_ablations.py \
  --config "$CONFIG" \
  --mode run \
  --ablation all \
  --model "$MODEL" \
  --quick \
  --max-eval-samples "$SAMPLE_N" \
  --sampling "$SAMPLING" \
  --seed "$SEED" \
  --continue-on-error
