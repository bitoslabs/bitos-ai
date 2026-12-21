#!/usr/bin/env bash
# Package a release tarball for a single target (T-12.11).
# Usage: TARGET=<triple> BIN=<path-to-bitos-ai> OUT_DIR=dist scripts/package-release.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${TARGET:-$(rustc -vV | awk '/^host:/ {print $2}')}"
OUT_DIR="${OUT_DIR:-$ROOT/dist}"

if [[ -z "${BIN:-}" ]]; then
  if [[ -x "$ROOT/target/$TARGET/release/bitos-ai" ]]; then
    BIN="$ROOT/target/$TARGET/release/bitos-ai"
  elif [[ -x "$ROOT/target/release/bitos-ai" ]]; then
    BIN="$ROOT/target/release/bitos-ai"
  else
    echo "error: release binary not found; build it or set BIN=<path>" >&2
    exit 1
  fi
fi
if [[ ! -x "$BIN" ]]; then
  echo "error: binary is not executable: $BIN" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
STAGE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/bitos-pkg.XXXXXX")"
trap 'rm -rf "$STAGE_ROOT"' EXIT
STAGE="$STAGE_ROOT/bitos-ai-$TARGET"
mkdir -p "$STAGE/configs" "$STAGE/man" "$STAGE/systemd" "$STAGE/completions"

install -m 0755 "$BIN" "$STAGE/bitos-ai"
cp "$ROOT/configs/default.toml" "$STAGE/configs/default.toml"
cp "$ROOT/docs/man/bitos-ai.1" "$STAGE/man/bitos-ai.1"
cp "$ROOT/deploy/bitos-ai.service" "$STAGE/systemd/bitos-ai.service"
cp "$ROOT/LICENSE" "$STAGE/LICENSE"
cp "$ROOT/README.md" "$STAGE/README.md"

# Generations are architecture independent; generate when the binary can execute
# on this host (native builds). Cross-compiled binaries still support
# `bitos-ai completion <shell>` at install time.
if "$STAGE/bitos-ai" --version >/dev/null 2>&1; then
  "$STAGE/bitos-ai" completion bash > "$STAGE/completions/bitos-ai.bash"
  "$STAGE/bitos-ai" completion zsh > "$STAGE/completions/_bitos-ai"
  "$STAGE/bitos-ai" completion fish > "$STAGE/completions/bitos-ai.fish"
  "$STAGE/bitos-ai" completion powershell > "$STAGE/completions/_bitos-ai.ps1"
else
  echo "note: skipping completion generation for non-native target $TARGET" >&2
fi

ARCHIVE="$OUT_DIR/bitos-ai-$TARGET.tar.gz"
tar -C "$STAGE_ROOT" -czf "$ARCHIVE" "bitos-ai-$TARGET"
(
  cd "$OUT_DIR"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "bitos-ai-$TARGET.tar.gz" >> SHA256SUMS
  else
    shasum -a 256 "bitos-ai-$TARGET.tar.gz" >> SHA256SUMS
  fi
)
echo "Packaged $ARCHIVE"
