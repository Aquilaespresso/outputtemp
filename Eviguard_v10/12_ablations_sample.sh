#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/common.sh"
precompute_evidence
banner "[Run] ablations (sample)"
python scripts/run_ablations.py \
  --config "$CONFIG" \
  --mode run \
  --ablation all \
  --model "$MODEL" \
  --max-eval-samples "$SAMPLE_N" \
  --sampling "$SAMPLING" \
  --seed "$SEED" \
  --continue-on-error
