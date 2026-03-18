#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR" && pwd)"
cd "$ROOT_DIR"

CONFIG="${CONFIG:-configs/default.yaml}"
MODEL="${MODEL:-llava}"
SEED="${SEED:-42}"
SAMPLE_N="${SAMPLE_N:-200}"
SAMPLING="${SAMPLING:-stratified}"
TAG_PREFIX="${TAG_PREFIX:-$MODEL}"
PRECOMPUTE_MODE="${PRECOMPUTE_MODE:-reuse}"
MAX_TOKENS="${MAX_TOKENS:-512}"
BATCH_SIZE="${BATCH_SIZE:-4}"

banner() {
  echo
  echo "============================================================"
  echo "$1"
  echo "============================================================"
}

precompute_evidence() {
  case "$PRECOMPUTE_MODE" in
    rebuild)
      banner "[Precompute] rebuild + force"
      python scripts/precompute_evidence.py --config "$CONFIG" --rebuild --force
      ;;
    reuse)
      banner "[Precompute] reuse cache"
      python scripts/precompute_evidence.py --config "$CONFIG"
      ;;
    skip)
      banner "[Precompute] skip"
      ;;
    *)
      echo "Unknown PRECOMPUTE_MODE=$PRECOMPUTE_MODE (allowed: reuse|rebuild|skip)" >&2
      exit 1
      ;;
  esac
}

train_main() {
  banner "[Train] EviGuard main"
  python scripts/train.py --config "$CONFIG" --model "$MODEL" --seed "$SEED"
}

eval_main_sample() {
  banner "[Eval] EviGuard main (sample)"
  python scripts/evaluate.py \
    --config "$CONFIG" \
    --checkpoint checkpoints/final/lora_model \
    --model "$MODEL" \
    --seed "$SEED" \
    --tag "${TAG_PREFIX}_sample_seed${SEED}" \
    --max-samples "$SAMPLE_N" \
    --sampling "$SAMPLING" \
    --max-tokens "$MAX_TOKENS" \
    --batch-size "$BATCH_SIZE"
}

eval_main_full() {
  banner "[Eval] EviGuard main (full)"
  python scripts/evaluate.py \
    --config "$CONFIG" \
    --checkpoint checkpoints/final/lora_model \
    --model "$MODEL" \
    --seed "$SEED" \
    --tag "${TAG_PREFIX}_full_seed${SEED}" \
    --max-tokens "$MAX_TOKENS" \
    --batch-size "$BATCH_SIZE"
}
