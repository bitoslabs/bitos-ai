#!/usr/bin/env bash
# Offline + live smoke checks for the EPIC-16 sidecar workers.
#
# 1. Runs `--self-test` for every sidecar (stdlib only, no network).
# 2. Verifies a running `bitos-ai blossom` server with a SHA-256-checked
#    PUT /upload -> GET /{sha256} round-trip and /health.
# 3. Optionally verifies WebSocket reachability of a Nostr relay.
#
# Never accepts, reads, or prints an nsec/private key.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BLOSSOM="${BITOS_BLOSSOM_URL:-http://127.0.0.1:9095}"
RELAY=""
SKIP_RELAY=0

usage() {
  cat <<'EOF'
Usage: scripts/workers/smoke_live.sh [--blossom URL] [--relay URL] [--skip-relay]

Runs offline --self-test for all four sidecars, checks a running
`bitos-ai blossom` server with a SHA-256-verified upload/fetch round-trip,
and checks WebSocket reachability of a Nostr relay.

  --blossom URL   Blossom base URL (default: BITOS_BLOSSOM_URL or
                  http://127.0.0.1:9095, the `bitos-ai blossom` default bind)
  --relay URL     Nostr relay URL (default: first BITOS_AI_NOSTR_RELAYS entry)
  --skip-relay    Skip the relay check (offline self-tests + Blossom only)
  -h, --help      Show this help
EOF
}

die() {
  echo "error: $*" >&2
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --blossom)
      [[ $# -ge 2 ]] || die "--blossom requires a URL"
      BLOSSOM="$2"
      shift 2
      ;;
    --blossom=*)
      BLOSSOM="${1#*=}"
      shift
      ;;
    --relay)
      [[ $# -ge 2 ]] || die "--relay requires a URL"
      RELAY="$2"
      shift 2
      ;;
    --relay=*)
      RELAY="${1#*=}"
      shift
      ;;
    --skip-relay)
      SKIP_RELAY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown argument '$1' (try --help)"
      ;;
  esac
done

if [[ -z "$RELAY" && -n "${BITOS_AI_NOSTR_RELAYS:-}" ]]; then
  RELAY="${BITOS_AI_NOSTR_RELAYS%%,*}"
fi
# Trim surrounding whitespace without external tools.
RELAY="${RELAY#"${RELAY%%[![:space:]]*}"}"
RELAY="${RELAY%"${RELAY##*[![:space:]]}"}"

command -v python3 >/dev/null 2>&1 || die "python3 is required (Python 3.9+)"
[[ -n "$BLOSSOM" ]] || die "Blossom URL required (--blossom or BITOS_BLOSSOM_URL)"
case "$BLOSSOM" in
  http://*|https://*) ;;
  *) die "invalid Blossom URL '$BLOSSOM' (expected http:// or https://)" ;;
esac
if [[ "$SKIP_RELAY" -eq 0 ]]; then
  [[ -n "$RELAY" ]] || die "relay URL required: pass --relay ws://HOST:PORT or set BITOS_AI_NOSTR_RELAYS (or pass --skip-relay)"
  case "$RELAY" in
    ws://*|wss://*) ;;
    *) die "invalid relay URL '$RELAY' (expected ws:// or wss://)" ;;
  esac
fi

WORKERS=(ocr_worker.py transcribe_worker.py scrape_worker.py image_gen_worker.py)
for worker in "${WORKERS[@]}"; do
  [[ -f "$SCRIPT_DIR/$worker" ]] || die "missing sidecar script: $SCRIPT_DIR/$worker"
done

echo "==> [1/3] Offline sidecar self-tests"
for worker in "${WORKERS[@]}"; do
  echo "-- $worker --self-test"
  if ! python3 "$SCRIPT_DIR/$worker" --self-test; then
    echo "error: $worker --self-test failed" >&2
    exit 1
  fi
done

echo "==> [2/3] Blossom health + SHA-256 upload/fetch round-trip ($BLOSSOM)"
if ! python3 - "$BLOSSOM" <<'PY'
from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request

base = sys.argv[1].rstrip("/")


def request(url: str, *, method: str = "GET", data: bytes | None = None,
            headers: dict[str, str] | None = None) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    with urllib.request.urlopen(req, timeout=10.0) as response:
        status = getattr(response, "status", response.getcode())
        return status, response.read()


try:
    status, body = request(f"{base}/health")
    if status != 200:
        raise RuntimeError(f"GET /health returned HTTP {status}")
    health = json.loads(body.decode("utf-8"))
    if health.get("status") != "ok":
        raise RuntimeError(f"unexpected /health payload: {health!r}")
    print(
        "blossom health OK: "
        f"service={health.get('service', 'unknown')} status={health.get('status')}"
    )

    payload = f"bitos-ai sidecar live smoke {time.time_ns()}\n".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    status, body = request(
        f"{base}/upload",
        method="PUT",
        data=payload,
        headers={
            "Content-Type": "application/octet-stream",
            "X-SHA-256": digest,
        },
    )
    if status not in (200, 201):
        raise RuntimeError(f"PUT /upload returned HTTP {status}")
    descriptor = json.loads(body.decode("utf-8")) if body else {}
    reported = str(descriptor.get("sha256", "")).strip().lower()
    if reported != digest:
        raise RuntimeError(
            f"upload descriptor sha256 {reported!r} does not match computed {digest}"
        )

    status, fetched = request(f"{base}/{digest}")
    if status != 200:
        raise RuntimeError(f"GET /{digest} returned HTTP {status}")
    actual = hashlib.sha256(fetched).hexdigest()
    if fetched != payload or actual != digest:
        raise RuntimeError(
            f"download SHA-256 mismatch: expected {digest}, got {actual}"
        )
    print(f"blossom round-trip OK: sha256={digest} bytes={len(payload)}")

    try:
        request(f"{base}/{digest}", method="DELETE")
    except Exception as exc:  # cleanup is best-effort
        print(f"warning: failed to delete smoke blob {digest}: {exc}", file=sys.stderr)
except Exception as exc:
    print(f"error: Blossom live check failed for {base}: {exc}", file=sys.stderr)
    raise SystemExit(1)
PY
then
  echo "error: Blossom smoke failed for $BLOSSOM (start 'bitos-ai blossom' and pass --blossom URL)" >&2
  exit 1
fi

if [[ "$SKIP_RELAY" -eq 1 ]]; then
  echo "==> [3/3] Nostr relay reachability skipped (--skip-relay)"
else
  echo "==> [3/3] Nostr relay WebSocket reachability ($RELAY)"
  if ! python3 - "$SCRIPT_DIR" "$RELAY" <<'PY'
from __future__ import annotations

import sys

sys.path.insert(0, sys.argv[1])
import nostr_common as nostr  # noqa: E402

url = sys.argv[2]
conn = nostr.RelayConnection(url, timeout=5.0)
try:
    conn.connect()
    conn.send_json(["REQ", "bitos-sidecar-smoke", {"limit": 0}])
    try:
        conn.recv_json(timeout=2.0)
    except Exception:
        pass
except Exception as exc:
    print(f"error: relay reachability failed for {url}: {exc}", file=sys.stderr)
    raise SystemExit(1)
finally:
    conn.close()
print(f"relay reachable: {url}")
PY
  then
    exit 1
  fi
fi

echo "live smoke OK"
