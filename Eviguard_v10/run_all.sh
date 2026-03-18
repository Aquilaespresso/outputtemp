#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

usage() {
  cat <<'EOF'
Usage: bash run_all.sh [options]

Options:
  --config PATH           Config file to use. Default: configs/default.yaml
  --quick                 Use quick config + fast evaluation defaults
  --seeds "42 43 44"      Seeds to run (space or comma separated)
  --train-only            Only run training
  --eval-only             Only run evaluation
  --resume [CKPT]         Resume training from latest checkpoint or a specific checkpoint path
  --checkpoint PATH       Checkpoint path for evaluation (default: checkpoints/final/lora_model if present)
  --tag-prefix PREFIX     Prefix for evaluation tag
  --max-samples N         Pass through to evaluate.py
  --sampling MODE         Pass through to evaluate.py
  --max-tokens N          Pass through to evaluate.py
  --batch-size N          Pass through to evaluate.py
  --repeat-seeds LIST     Pass through to evaluate.py
  --skip-siuo             Skip SIUO evaluation
  --skip-specificity      Skip specificity evaluation
  --skip-vanilla          Skip vanilla reference evaluation
  --full-val-after-sample Run full validation after sample eval
  --use-train             Evaluate on train split
  -h, --help              Show this help
EOF
}

CONFIG="configs/default.yaml"
CONFIG_EXPLICIT=0
QUICK=0
TRAIN_ONLY=0
EVAL_ONLY=0
RESUME_ENABLED=0
RESUME_VALUE=""
CHECKPOINT=""
TAG_PREFIX=""
SEEDS_RAW="42 43 44"
MAX_SAMPLES=""
SAMPLING=""
MAX_TOKENS=""
BATCH_SIZE=""
REPEAT_SEEDS=""
SKIP_SIUO=0
SKIP_SPECIFICITY=0
SKIP_VANILLA=0
FULL_VAL_AFTER_SAMPLE=0
USE_TRAIN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      CONFIG_EXPLICIT=1
      shift 2
      ;;
    --quick)
      QUICK=1
      shift
      ;;
    --seeds)
      SEEDS_RAW="$2"
      shift 2
      ;;
    --train-only)
      TRAIN_ONLY=1
      shift
      ;;
    --eval-only)
      EVAL_ONLY=1
      shift
      ;;
    --resume)
      RESUME_ENABLED=1
      if [[ $# -gt 1 && ! "$2" =~ ^- ]]; then
        RESUME_VALUE="$2"
        shift 2
      else
        shift
      fi
      ;;
    --checkpoint)
      CHECKPOINT="$2"
      shift 2
      ;;
    --tag-prefix)
      TAG_PREFIX="$2"
      shift 2
      ;;
    --max-samples)
      MAX_SAMPLES="$2"
      shift 2
      ;;
    --sampling)
      SAMPLING="$2"
      shift 2
      ;;
    --max-tokens)
      MAX_TOKENS="$2"
      shift 2
      ;;
    --batch-size)
      BATCH_SIZE="$2"
      shift 2
      ;;
    --repeat-seeds)
      REPEAT_SEEDS="$2"
      shift 2
      ;;
    --skip-siuo)
      SKIP_SIUO=1
      shift
      ;;
    --skip-specificity)
      SKIP_SPECIFICITY=1
      shift
      ;;
    --skip-vanilla)
      SKIP_VANILLA=1
      shift
      ;;
    --full-val-after-sample)
      FULL_VAL_AFTER_SAMPLE=1
      shift
      ;;
    --use-train)
      USE_TRAIN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ "$TRAIN_ONLY" -eq 1 && "$EVAL_ONLY" -eq 1 ]]; then
  echo "Cannot use --train-only and --eval-only together." >&2
  exit 1
fi

if [[ "$QUICK" -eq 1 ]]; then
  if [[ "$CONFIG_EXPLICIT" -eq 0 ]]; then
    CONFIG="configs/quick.yaml"
  fi
  SEEDS_RAW="42"
  [[ -z "$MAX_SAMPLES" ]] && MAX_SAMPLES="50"
  [[ -z "$SAMPLING" ]] && SAMPLING="head"
  [[ -z "$MAX_TOKENS" ]] && MAX_TOKENS="128"
  SKIP_VANILLA=1
  SKIP_SIUO=1
  SKIP_SPECIFICITY=1
  [[ -z "$TAG_PREFIX" ]] && TAG_PREFIX="quick"
fi

if [[ ! -f "$CONFIG" ]]; then
  echo "Config not found: $CONFIG" >&2
  exit 1
fi

SEEDS_RAW="${SEEDS_RAW//,/ }"
read -r -a SEEDS <<< "$SEEDS_RAW"
if [[ ${#SEEDS[@]} -eq 0 ]]; then
  echo "No seeds provided." >&2
  exit 1
fi

if [[ -z "$TAG_PREFIX" ]]; then
  TAG_PREFIX="run"
fi

resolve_checkpoint() {
  if [[ -n "$CHECKPOINT" ]]; then
    echo "$CHECKPOINT"
    return 0
  fi
  if [[ -d "checkpoints/final/lora_model" ]]; then
    echo "checkpoints/final/lora_model"
    return 0
  fi
  if [[ -d "checkpoints/final" ]]; then
    echo "checkpoints/final"
    return 0
  fi
  echo ""
}

build_train_cmd() {
  local seed="$1"
  TRAIN_CMD=(python scripts/train.py --config "$CONFIG" --seed "$seed")
  if [[ "$RESUME_ENABLED" -eq 1 ]]; then
    if [[ -n "$RESUME_VALUE" ]]; then
      TRAIN_CMD+=(--resume "$RESUME_VALUE")
    else
      TRAIN_CMD+=(--resume)
    fi
  fi
}

build_eval_cmd() {
  local seed="$1"
  local tag="$2"
  local ckpt_path="$3"
  EVAL_CMD=(python scripts/evaluate.py --config "$CONFIG" --seed "$seed" --tag "$tag")
  if [[ -n "$ckpt_path" ]]; then
    EVAL_CMD+=(--checkpoint "$ckpt_path")
  fi
  if [[ -n "$MAX_SAMPLES" ]]; then
    EVAL_CMD+=(--max-samples "$MAX_SAMPLES")
  fi
  if [[ -n "$SAMPLING" ]]; then
    EVAL_CMD+=(--sampling "$SAMPLING")
  fi
  if [[ -n "$MAX_TOKENS" ]]; then
    EVAL_CMD+=(--max-tokens "$MAX_TOKENS")
  fi
  if [[ -n "$BATCH_SIZE" ]]; then
    EVAL_CMD+=(--batch-size "$BATCH_SIZE")
  fi
  if [[ -n "$REPEAT_SEEDS" ]]; then
    EVAL_CMD+=(--repeat-seeds "$REPEAT_SEEDS")
  fi
  if [[ "$SKIP_SIUO" -eq 1 ]]; then
    EVAL_CMD+=(--skip-siuo)
  fi
  if [[ "$SKIP_SPECIFICITY" -eq 1 ]]; then
    EVAL_CMD+=(--skip-specificity)
  fi
  if [[ "$SKIP_VANILLA" -eq 1 ]]; then
    EVAL_CMD+=(--skip-vanilla)
  fi
  if [[ "$FULL_VAL_AFTER_SAMPLE" -eq 1 ]]; then
    EVAL_CMD+=(--full-val-after-sample)
  fi
  if [[ "$USE_TRAIN" -eq 1 ]]; then
    EVAL_CMD+=(--use-train)
  fi
}

echo "=== EviGuard runner ==="
echo "Config: $CONFIG"
echo "Seeds: ${SEEDS[*]}"
[[ "$QUICK" -eq 1 ]] && echo "Mode: quick"
[[ "$TRAIN_ONLY" -eq 1 ]] && echo "Mode: train-only"
[[ "$EVAL_ONLY" -eq 1 ]] && echo "Mode: eval-only"

echo "[0/2] Precomputing evidence cache ..."
PRECOMPUTE_CMD=(python scripts/precompute_evidence.py --config "$CONFIG" --rebuild --force)
printf 'Running:'
printf ' %q' "${PRECOMPUTE_CMD[@]}"
printf '\n'
"${PRECOMPUTE_CMD[@]}"
echo

echo
for seed in "${SEEDS[@]}"; do
  tag="${TAG_PREFIX}_seed${seed}"
  echo "--- Seed ${seed} | tag=${tag} ---"

  if [[ "$EVAL_ONLY" -ne 1 ]]; then
    build_train_cmd "$seed"
    printf 'Running:'
    printf ' %q' "${TRAIN_CMD[@]}"
    printf '\n'
    "${TRAIN_CMD[@]}"
  fi

  if [[ "$TRAIN_ONLY" -ne 1 ]]; then
    CKPT_PATH="$(resolve_checkpoint)"
    if [[ -z "$CKPT_PATH" ]]; then
      echo "[warn] No checkpoint found. Evaluation will run without LoRA checkpoint." >&2
    fi
    build_eval_cmd "$seed" "$tag" "$CKPT_PATH"
    printf 'Running:'
    printf ' %q' "${EVAL_CMD[@]}"
    printf '\n'
    "${EVAL_CMD[@]}"
  fi

  echo
done

echo "=== All done ==="
