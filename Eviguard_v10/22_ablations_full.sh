#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/common.sh"
precompute_evidence
banner "[Run] ablations (full)"
python scripts/run_ablations.py \
  --config "$CONFIG" \
  --mode run \
  --ablation all \
  --model "$MODEL" \
  --seed "$SEED" \
  --continue-on-error
