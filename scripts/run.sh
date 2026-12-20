#!/usr/bin/env bash
# Easy runner for BitOS Intelligence.
#
# Automatically uses the external HDD work root when available:
#   /Volumes/MTS-HHD/bitos-ai/{target,data,checkpoints}
# Override the root with BITOS_AI_EXTERNAL_ROOT, or force local storage with
# BITOS_AI_USE_EXTERNAL=0.
#
# Usage:
#   ./scripts/run.sh build            # release build into external target dir
#   ./scripts/run.sh build-debug      # debug build
#   ./scripts/run.sh info [--json]    # show info (includes external storage paths)
#   ./scripts/run.sh hello            # one-shot "Hello" chat smoke
#   ./scripts/run.sh sabaidee         # one-shot Lao greeting chat smoke
#   ./scripts/run.sh chat [args...]   # interactive local chat with lao-nano-1
#   ./scripts/run.sh doctor [args...] # run doctor checks
#   ./scripts/run.sh train [args...]  # train, output defaults to external data dir
#   ./scripts/run.sh paths            # print resolved external/local paths
#   ./scripts/run.sh <anything else>  # pass through to bitos-ai binary
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${BITOS_AI_CONFIG:-$ROOT_DIR/configs/mac-m1.toml}"
TOKENIZER="${BITOS_AI_TOKENIZER:-$ROOT_DIR/data/tokenizer_lao.json}"
MODEL="${BITOS_AI_MODEL:-$ROOT_DIR/data/lao-nano-1.safetensors}"
EXTERNAL_ROOT="${BITOS_AI_EXTERNAL_ROOT:-/Volumes/MTS-HHD/bitos-ai}"
USE_EXTERNAL="${BITOS_AI_USE_EXTERNAL:-auto}"
HELLO_MAX_TOKENS="${HELLO_MAX_TOKENS:-60}"

use_external=0
external_parent="$(dirname "$EXTERNAL_ROOT")"
case "$USE_EXTERNAL" in
  0|false|no|off) ;;
  1|true|yes|on)
    if [[ -d "$external_parent" && -w "$external_parent" ]]; then
      use_external=1
    else
      echo "[run.sh] External root $EXTERNAL_ROOT is not writable; using local storage." >&2
    fi
    ;;
  auto|"")
    if [[ -d "$external_parent" && -w "$external_parent" ]]; then
      use_external=1
    fi
    ;;
  *)
    echo "[run.sh] Invalid BITOS_AI_USE_EXTERNAL=$USE_EXTERNAL (expected auto|0|1)." >&2
    exit 2
    ;;
esac

if [[ "$use_external" == 1 ]]; then
  mkdir -p "$EXTERNAL_ROOT/target" "$EXTERNAL_ROOT/data" "$EXTERNAL_ROOT/checkpoints"
  export CARGO_TARGET_DIR="$EXTERNAL_ROOT/target"
  export BITOS_AI_EXTERNAL_ROOT="$EXTERNAL_ROOT"
  BIN="${BITOS_AI_BIN:-$CARGO_TARGET_DIR/release/bitos-ai}"
  DEBUG_BIN="${BITOS_AI_DEBUG_BIN:-$CARGO_TARGET_DIR/debug/bitos-ai}"
  DATA_OUT="${BITOS_AI_DATA_OUT:-$EXTERNAL_ROOT/data}"
  CKPT_OUT="${BITOS_AI_CHECKPOINT_DIR:-$EXTERNAL_ROOT/checkpoints}"
else
  BIN="${BITOS_AI_BIN:-$ROOT_DIR/target/release/bitos-ai}"
  DEBUG_BIN="${BITOS_AI_DEBUG_BIN:-$ROOT_DIR/target/debug/bitos-ai}"
  DATA_OUT="${BITOS_AI_DATA_OUT:-$ROOT_DIR/data}"
  CKPT_OUT="${BITOS_AI_CHECKPOINT_DIR:-$ROOT_DIR/data/checkpoints}"
fi

ensure_release_bin() {
  if [[ ! -x "$BIN" ]]; then
    echo "[run.sh] Release binary missing; building into $CARGO_TARGET_DIR ..."
    (cd "$ROOT_DIR" && cargo build --release -p bitos-ai-cli --features simd)
  fi
}

ensure_debug_bin() {
  if [[ ! -x "$DEBUG_BIN" ]]; then
    echo "[run.sh] Debug binary missing; building..."
    (cd "$ROOT_DIR" && cargo build -p bitos-ai-cli)
  fi
}

print_paths() {
  echo "Workspace:       $ROOT_DIR"
  echo "Storage mode:    $([[ "$use_external" == 1 ]] && echo external || echo local)"
  echo "External root:   $EXTERNAL_ROOT"
  echo "Cargo target:    ${CARGO_TARGET_DIR:-$ROOT_DIR/target}"
  echo "Binary:          $BIN"
  echo "Data output:     $DATA_OUT"
  echo "Checkpoints:     $CKPT_OUT"
  echo "Config:          $CONFIG"
  echo "Model:           $MODEL"
  echo "Tokenizer:       $TOKENIZER"
}

cmd="${1:-help}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$cmd" in
  build)
    (cd "$ROOT_DIR" && cargo build --release -p bitos-ai-cli --features simd "$@")
    ;;
  build-debug)
    (cd "$ROOT_DIR" && cargo build -p bitos-ai-cli "$@")
    ;;
  paths|external)
    print_paths
    ;;
  info)
    ensure_release_bin
    exec "$BIN" --config "$CONFIG" info "$@"
    ;;
  doctor)
    ensure_release_bin
    exec "$BIN" --config "$CONFIG" doctor "$@"
    ;;
  chat)
    ensure_release_bin
    exec "$BIN" --config "$CONFIG" chat --mode local --model "$MODEL" --tokenizer "$TOKENIZER" "$@"
    ;;
  hello)
    ensure_release_bin
    printf 'Hello\n/exit\n' | "$BIN" --config "$CONFIG" chat --mode local \
      --model "$MODEL" --tokenizer "$TOKENIZER" --max-tokens "$HELLO_MAX_TOKENS" "$@"
    ;;
  sabaidee|lao)
    ensure_release_bin
    printf 'ສະບາຍດີ\n/exit\n' | "$BIN" --config "$CONFIG" chat --mode local \
      --model "$MODEL" --tokenizer "$TOKENIZER" --max-tokens "$HELLO_MAX_TOKENS" "$@"
    ;;
  train)
    ensure_release_bin
    exec "$BIN" --config "$CONFIG" train \
      --output "$DATA_OUT/lao-nano-1.safetensors" \
      --checkpoint-dir "$CKPT_OUT" "$@"
    ;;
  tokenizer|data|eval|quantize|serve|model|config|bench|ps|agent|worker|hub|lora|nostr|blossom|marketplace|p2p)
    ensure_release_bin
    exec "$BIN" --config "$CONFIG" "$cmd" "$@"
    ;;
  help|-h|--help)
    sed -n '2,24p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    echo
    print_paths
    ;;
  *)
    ensure_release_bin
    exec "$BIN" --config "$CONFIG" "$cmd" "$@"
    ;;
esac
