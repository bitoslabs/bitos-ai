#!/usr/bin/env bash
# Install a BitOS Intelligence release binary with SHA-256 verification (T-12.11).
# Environment:
#   PREFIX=/usr/local         install prefix (default: $HOME/.local)
#   BITOS_VERSION=v0.1.0      release tag (default: latest)
#   BITOS_TARGET=<triple>     override detected target triple
#   BITOS_REPO=bitoslabs/bitos-ai
set -euo pipefail

REPO="${BITOS_REPO:-bitoslabs/bitos-ai}"
PREFIX="${PREFIX:-$HOME/.local}"
VERSION="${BITOS_VERSION:-latest}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix)
      PREFIX="$2"
      shift 2
      ;;
    --version)
      VERSION="$2"
      shift 2
      ;;
    --help|-h)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

os="$(uname -s)"
arch="$(uname -m)"
case "$os" in
  Linux)
    libc="gnu"
    if [[ "${BITOS_LIBC:-}" == "musl" ]]; then libc="musl"; fi
    case "$arch" in
      x86_64|amd64) TARGET="x86_64-unknown-linux-$libc" ;;
      aarch64|arm64) TARGET="aarch64-unknown-linux-$libc" ;;
      *) echo "error: unsupported Linux architecture: $arch" >&2; exit 1 ;;
    esac
    ;;
  Darwin)
    case "$arch" in
      x86_64) TARGET="x86_64-apple-darwin" ;;
      arm64|aarch64) TARGET="aarch64-apple-darwin" ;;
      *) echo "error: unsupported macOS architecture: $arch" >&2; exit 1 ;;
    esac
    ;;
  *)
    echo "error: unsupported operating system: $os" >&2
    exit 1
    ;;
esac
TARGET="${BITOS_TARGET:-$TARGET}"

if [[ "$VERSION" == "latest" ]]; then
  BASE_URL="https://github.com/$REPO/releases/latest/download"
else
  BASE_URL="https://github.com/$REPO/releases/download/$VERSION"
fi
ARCHIVE="bitos-ai-$TARGET.tar.gz"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/bitos-install.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

download() {
  local url="$1" dest="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$url" -o "$dest"
  elif command -v wget >/dev/null 2>&1; then
    wget -qO "$dest" "$url"
  else
    echo "error: curl or wget is required" >&2
    exit 1
  fi
}

echo "Downloading $ARCHIVE ($VERSION)..."
download "$BASE_URL/$ARCHIVE" "$TMP_DIR/$ARCHIVE"
download "$BASE_URL/SHA256SUMS" "$TMP_DIR/SHA256SUMS"

if ! grep -F "  $ARCHIVE" "$TMP_DIR/SHA256SUMS" > "$TMP_DIR/$ARCHIVE.sha256"; then
  echo "error: checksum entry for $ARCHIVE not found in SHA256SUMS" >&2
  exit 1
fi
(
  cd "$TMP_DIR"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c "$ARCHIVE.sha256"
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -c "$ARCHIVE.sha256"
  else
    echo "error: sha256sum or shasum is required to verify the download" >&2
    exit 1
  fi
)

tar -C "$TMP_DIR" -xzf "$TMP_DIR/$ARCHIVE"
EXTRACTED="$TMP_DIR/bitos-ai-$TARGET"
if [[ ! -x "$EXTRACTED/bitos-ai" ]]; then
  echo "error: release archive missing bitos-ai binary" >&2
  exit 1
fi

BIN_DIR="$PREFIX/bin"
mkdir -p "$BIN_DIR"
install -m 0755 "$EXTRACTED/bitos-ai" "$BIN_DIR/bitos-ai"

if [[ -f "$EXTRACTED/man/bitos-ai.1" ]]; then
  mkdir -p "$PREFIX/share/man/man1"
  install -m 0644 "$EXTRACTED/man/bitos-ai.1" "$PREFIX/share/man/man1/bitos-ai.1"
fi
if [[ -f "$EXTRACTED/configs/default.toml" ]]; then
  mkdir -p "$PREFIX/share/bitos-ai"
  install -m 0644 "$EXTRACTED/configs/default.toml" "$PREFIX/share/bitos-ai/default.toml"
fi
if [[ -f "$EXTRACTED/systemd/bitos-ai.service" ]]; then
  mkdir -p "$PREFIX/share/bitos-ai"
  install -m 0644 "$EXTRACTED/systemd/bitos-ai.service" "$PREFIX/share/bitos-ai/bitos-ai.service"
fi

# Generate shell completions using the installed (native) binary.
mkdir -p "$PREFIX/share/bash-completion/completions" \
  "$PREFIX/share/zsh/site-functions" \
  "$PREFIX/share/fish/vendor_completions.d" \
  "$PREFIX/share/powershell/Completions"
"$BIN_DIR/bitos-ai" completion bash > "$PREFIX/share/bash-completion/completions/bitos-ai"
"$BIN_DIR/bitos-ai" completion zsh > "$PREFIX/share/zsh/site-functions/_bitos-ai"
"$BIN_DIR/bitos-ai" completion fish > "$PREFIX/share/fish/vendor_completions.d/bitos-ai.fish"
"$BIN_DIR/bitos-ai" completion powershell > "$PREFIX/share/powershell/Completions/_bitos-ai.ps1"

echo "Installed $("$BIN_DIR/bitos-ai" --version)"
echo "Binary:      $BIN_DIR/bitos-ai"
echo "Man page:    $PREFIX/share/man/man1/bitos-ai.1"
echo "Completions: $PREFIX/share/{bash-completion,zsh,fish,powershell}"
if [[ ":$PATH:" != *":$BIN_DIR:"* ]]; then
  echo "Note: add $BIN_DIR to your PATH."
fi
