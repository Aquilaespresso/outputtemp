#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/common.sh"
banner "[Run] baselines (sample)"
python scripts/run_baselines.py \
  --config "$CONFIG" \
  --method all \
  --model "$MODEL" \
  --eval \
  --max-samples "$SAMPLE_N" \
  --sampling "$SAMPLING" \
  --seed "$SEED"
