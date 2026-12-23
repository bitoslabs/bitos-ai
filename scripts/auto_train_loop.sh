#!/usr/bin/env bash
# Automated resume-and-verify SFT training loop for BitOS Intelligence.
#
# Runs iterative training rounds, extracts loss metrics from each round,
# stops early once TARGET_LOSS is reached, and keeps a backup of the best
# checkpoint seen so far.
#
# Usage:
#   ./scripts/auto_train_loop.sh
#
# Override defaults via env vars, e.g.:
#   BIN=./target/release/bitos-ai-latest \
#   BASE_MODEL=data/seed-edge-farm-v2.safetensors \
#   DATA=data/corpus/edge_farm_sft.jsonl \
#   STEPS_PER_ROUND=400 MAX_ROUNDS=5 LR=5e-5 TARGET_LOSS=0.15 \
#   ./scripts/auto_train_loop.sh

set -euo pipefail

BIN="${BIN:-./target/release/bitos-ai}"
CONFIG="${CONFIG:-configs/mac-m1.toml}"
STAGE="${STAGE:-sft}"
PRESET="${PRESET:-nano}"
TOKENIZER="${TOKENIZER:-data/tokenizer_lao.json}"
DATA="${DATA:-data/corpus/edge_farm_sft.jsonl}"
BASE_MODEL="${BASE_MODEL:-data/seed-edge-farm-v2.safetensors}"
OUT_DIR="${OUT_DIR:-data/auto_loop}"
BEST_MODEL="${BEST_MODEL:-data/seed-edge-farm-best.safetensors}"

STEPS_PER_ROUND="${STEPS_PER_ROUND:-400}"
MAX_ROUNDS="${MAX_ROUNDS:-5}"
LR="${LR:-5e-5}"
MIN_LR="${MIN_LR:-5e-6}"
WARMUP_STEPS="${WARMUP_STEPS:-15}"
TARGET_LOSS="${TARGET_LOSS:-0.15}"
EVAL_EVERY_STEPS="${EVAL_EVERY_STEPS:-0}"

if [[ ! -x "$BIN" ]]; then
  echo "ERROR: Binary not found or not executable: $BIN" >&2
  exit 1
fi
if [[ ! -f "$BASE_MODEL" ]]; then
  echo "ERROR: Base model not found: $BASE_MODEL" >&2
  exit 1
fi
if [[ ! -f "$DATA" ]]; then
  echo "ERROR: Training data not found: $DATA" >&2
  exit 1
fi
if [[ ! -f "$TOKENIZER" ]]; then
  echo "ERROR: Tokenizer not found: $TOKENIZER" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
LOG_FILE="$OUT_DIR/train_loop.log"
CURRENT_MODEL="$BASE_MODEL"
BEST_LOSS="999999"

echo "=== BitOS AI Auto Train Loop ===" | tee -a "$LOG_FILE"
echo "Started: $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$LOG_FILE"
echo "BIN=$BIN CONFIG=$CONFIG PRESET=$PRESET" | tee -a "$LOG_FILE"
echo "BASE_MODEL=$BASE_MODEL DATA=$DATA" | tee -a "$LOG_FILE"
echo "STEPS_PER_ROUND=$STEPS_PER_ROUND MAX_ROUNDS=$MAX_ROUNDS LR=$LR MIN_LR=$MIN_LR TARGET_LOSS=$TARGET_LOSS" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

for round in $(seq 1 "$MAX_ROUNDS"); do
  ROUND_OUT="$OUT_DIR/round_${round}.safetensors"
  ROUND_LOG="$OUT_DIR/round_${round}.log"
  echo "--- Round $round/$MAX_ROUNDS (resume=$CURRENT_MODEL) ---" | tee -a "$LOG_FILE"

  "$BIN" --config "$CONFIG" train \
    --stage "$STAGE" \
    --preset "$PRESET" \
    --resume "$CURRENT_MODEL" \
    --data "$DATA" \
    --tokenizer "$TOKENIZER" \
    --max-steps "$STEPS_PER_ROUND" \
    --lr "$LR" \
    --min-lr "$MIN_LR" \
    --warmup-steps "$WARMUP_STEPS" \
    --eval-every-steps "$EVAL_EVERY_STEPS" \
    --output "$ROUND_OUT" 2>&1 | tee "$ROUND_LOG" | tee -a "$LOG_FILE"

  LAST_LOSS=$(python3 -c '
import re, sys
text = open(sys.argv[1], encoding="utf-8").read()
m = re.search(r"last_loss=([0-9]+(?:\.[0-9]+)?)", text)
print(m.group(1) if m else "")
' "$ROUND_LOG")

  if [[ -z "$LAST_LOSS" ]]; then
    echo "WARN: Could not parse last_loss for round $round; continuing." | tee -a "$LOG_FILE"
  else
    IS_BEST=$(python3 -c "print(1 if float('$LAST_LOSS') < float('$BEST_LOSS') else 0)")
    if [[ "$IS_BEST" == "1" ]]; then
      BEST_LOSS="$LAST_LOSS"
      cp "$ROUND_OUT" "$BEST_MODEL"
      echo "NEW BEST: round=$round last_loss=$BEST_LOSS -> $BEST_MODEL" | tee -a "$LOG_FILE"
    else
      echo "Round $round last_loss=$LAST_LOSS (best remains $BEST_LOSS)" | tee -a "$LOG_FILE"
    fi

    REACHED=$(python3 -c "print(1 if float('$LAST_LOSS') <= float('$TARGET_LOSS') else 0)")
    if [[ "$REACHED" == "1" ]]; then
      echo "TARGET REACHED: last_loss=$LAST_LOSS <= $TARGET_LOSS. Stopping loop!" | tee -a "$LOG_FILE"
      break
    fi
  fi

  CURRENT_MODEL="$ROUND_OUT"
done

echo "" | tee -a "$LOG_FILE"
echo "Finished: $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$LOG_FILE"
echo "Best loss: $BEST_LOSS | Best model: $BEST_MODEL" | tee -a "$LOG_FILE"
