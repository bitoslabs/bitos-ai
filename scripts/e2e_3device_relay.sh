#!/usr/bin/env bash
# =============================================================================
# BitOS 3-Device E2E Test Script — Local Nostr Relay & Compute Marketplace
# =============================================================================
# Default local relays: ws://192.168.2.9:8080, ws://192.168.2.9:8081
#
# Physical devices (from device.md):
#   Device 1 (192.168.2.8)  — Mac mini M1  : Hub / API / DVM Provider / IoT Bridge
#   Device 2 (192.168.2.9)  — Mac M1       : Local Relay (:8080/:8081) + Worker
#   Device 3 (192.168.2.37) — Windows i3   : Cross-OS Compute / Client node
#
# Usage:
#   ./scripts/e2e_3device_relay.sh probe         # Check relay NIP-11 & ports
#   ./scripts/e2e_3device_relay.sh hub           # Start API + Marketplace hub (Device 1)
#   ./scripts/e2e_3device_relay.sh worker        # Run bounded compute worker + relay heartbeat
#   ./scripts/e2e_3device_relay.sh bridge        # Run simulated ESP32 IoT sensor bridge on relay
#   ./scripts/e2e_3device_relay.sh dvm           # Run NIP-90 DVM provider on relay (1 job)
#   ./scripts/e2e_3device_relay.sh client        # Send Nostr chat job + discover P2P tickets
#   ./scripts/e2e_3device_relay.sh marketplace   # Register workers, deposit, submit job & split-settle
#   ./scripts/e2e_3device_relay.sh smoke         # Run probe + worker + bridge + discover (safe, bounded)
#
# Env overrides:
#   BIN=/path/to/bitos-ai
#   RELAY_HOST=192.168.2.9
#   RELAY_PORTS="8080 8081"
#   HUB_ENDPOINT=http://192.168.2.8:8080
#   MODEL=data/seed.safetensors
#   TOKENIZER=data/tokenizer_lao.json
#   MAX_CYCLES=3
#   BITOS_AI_API_KEY=... (never printed)
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Auto-load local gitignored `.env.e2e` (never prints secret values).
ENV_FILE="${ENV_FILE:-$REPO_ROOT/.env.e2e}"
if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
  echo "==> Loaded env file: $(basename "$ENV_FILE") (secrets redacted)"
fi

if [[ -z "${BIN:-}" ]]; then
  if [[ -x "$REPO_ROOT/target/release/bitos-ai" ]]; then
    BIN="$REPO_ROOT/target/release/bitos-ai"
  elif [[ -x "$REPO_ROOT/target/debug/bitos-ai" ]]; then
    BIN="$REPO_ROOT/target/debug/bitos-ai"
  else
    echo "ERROR: bitos-ai binary not found. Build with: cargo build -p bitos-ai-cli" >&2
    exit 1
  fi
fi

RELAY_HOST="${RELAY_HOST:-192.168.2.9}"
RELAY_PORTS="${RELAY_PORTS:-8080 8081}"
HUB_ENDPOINT="${HUB_ENDPOINT:-http://192.168.2.8:8080}"
MODEL="${MODEL:-data/seed.safetensors}"
TOKENIZER="${TOKENIZER:-data/tokenizer_lao.json}"
CONFIG="${CONFIG:-configs/mac-m1.toml}"
MAX_CYCLES="${MAX_CYCLES:-3}"
MAX_JOBS="${MAX_JOBS:-1}"
MAX_RAM="${MAX_RAM:-16384}"
MAX_CPU="${MAX_CPU:-80}"
INTERVAL_MS="${INTERVAL_MS:-1000}"

ACTIVE_RELAYS=()

probe_relays() {
  echo "==> Probing local Nostr relays on ${RELAY_HOST} (${RELAY_PORTS})"
  ACTIVE_RELAYS=()
  for port in $RELAY_PORTS; do
    if python3 - "$RELAY_HOST" "$port" <<'PY'
import json, socket, sys, urllib.request
host, port = sys.argv[1], int(sys.argv[2])
s = socket.socket()
s.settimeout(2)
try:
    s.connect((host, port))
except Exception as exc:
    print(f"  [CLOSED] ws://{host}:{port} ({exc})")
    sys.exit(1)
finally:
    s.close()

try:
    req = urllib.request.Request(
        f"http://{host}:{port}/",
        headers={"Accept": "application/nostr+json"},
    )
    with urllib.request.urlopen(req, timeout=3) as resp:
        info = json.loads(resp.read().decode("utf-8", errors="replace"))
        name = info.get("name", "unknown")
        nips = info.get("supported_nips", [])
        print(f"  [OPEN]   ws://{host}:{port} — NIP-11: {name} (NIPs: {nips[:12]})")
except Exception as exc:
    print(f"  [OPEN]   ws://{host}:{port} — TCP reachable (NIP-11 unavailable: {exc})")
PY
    then
      ACTIVE_RELAYS+=("ws://${RELAY_HOST}:${port}")
    fi
  done

  if [[ ${#ACTIVE_RELAYS[@]} -eq 0 ]]; then
    echo "ERROR: No reachable relays on ${RELAY_HOST} (${RELAY_PORTS})." >&2
    exit 1
  fi
  RELAYS_CSV="$(IFS=,; echo "${ACTIVE_RELAYS[*]}")"
  export RELAYS_CSV
  echo "==> Active RELAYS_CSV=${RELAYS_CSV}"
}

model_args() {
  if [[ -f "$MODEL" && -f "$TOKENIZER" ]]; then
    echo "--model" "$MODEL" "--tokenizer" "$TOKENIZER"
  elif [[ -f "$MODEL" ]]; then
    echo "--model" "$MODEL"
  else
    echo "--allow-demo"
  fi
}

cmd_hub() {
  echo "==> Starting API + Marketplace Hub on 0.0.0.0:8080 (Device 1)"
  # shellcheck disable=SC2046
  exec "$BIN" --config "$CONFIG" serve \
    --bind 0.0.0.0:8080 \
    $(model_args)
}

cmd_worker() {
  if [[ -z "${RELAYS_CSV:-}" ]]; then
    probe_relays
  fi
  echo "==> Starting bounded compute worker (--idle-only, max-cpu=${MAX_CPU}%, max-ram=${MAX_RAM}MB, max-cycles=${MAX_CYCLES})"
  "$BIN" --config "$CONFIG" worker \
    --role auto \
    --idle-only \
    --max-cpu "$MAX_CPU" \
    --max-ram "$MAX_RAM" \
    --lan-mdns \
    --relays "$RELAYS_CSV" \
    --interval-ms "$INTERVAL_MS" \
    --max-cycles "$MAX_CYCLES"
}

cmd_bridge() {
  if [[ -z "${RELAYS_CSV:-}" ]]; then
    probe_relays
  fi
  echo "==> Starting simulated ESP32 IoT sensor bridge (kind: 31990 / 5000 / 6000)"
  "$BIN" --config "$CONFIG" worker \
    --role bridge \
    --bridge-device-id "${BRIDGE_DEVICE_ID:-esp32-lab-01}" \
    --bridge-metric "${BRIDGE_METRIC:-temperature}" \
    --bridge-unit "${BRIDGE_UNIT:-celsius}" \
    --bridge-mode "${BRIDGE_MODE:-free}" \
    --bridge-transport "${BRIDGE_TRANSPORT:-simulated}" \
    --relays "$RELAYS_CSV" \
    --interval-ms "$INTERVAL_MS" \
    --max-cycles "$MAX_CYCLES"
}

cmd_dvm() {
  probe_relays
  echo "==> Starting Nostr NIP-90 DVM provider (max-jobs=${MAX_JOBS})"
  if [[ -f "$MODEL" ]]; then
    local tokenizer_args=()
    if [[ -f "$TOKENIZER" ]]; then
      tokenizer_args=(--tokenizer "$TOKENIZER")
    fi
    "$BIN" --config "$CONFIG" nostr dvm \
      --relays "$RELAYS_CSV" \
      --model "$MODEL" \
      "${tokenizer_args[@]}" \
      --max-jobs "$MAX_JOBS"
  else
    "$BIN" --config "$CONFIG" --allow-demo nostr dvm \
      --relays "$RELAYS_CSV" \
      --max-jobs "$MAX_JOBS"
  fi
}

cmd_client() {
  probe_relays
  echo "==> Discovering P2P tickets on relay (kind: 21059)"
  "$BIN" --config "$CONFIG" p2p discover --relays "$RELAYS_CSV" --json || true

  echo "==> Sending one-shot NIP-90 chat request to relay"
  printf 'Hello from 3-device E2E test\n/exit\n' | \
    "$BIN" --config "$CONFIG" chat \
      --mode nostr \
      --relays "$RELAYS_CSV" \
      --max-tokens 16
}

cmd_marketplace() {
  echo "==> Testing Marketplace lifecycle against ${HUB_ENDPOINT}"
  local auth_args=()
  if [[ -n "${BITOS_AI_API_KEY:-}" ]]; then
    auth_args=(--api-key "$BITOS_AI_API_KEY")
  fi

  echo "--- 1) List workers"
  "$BIN" marketplace --endpoint "$HUB_ENDPOINT" "${auth_args[@]}" workers list --json

  echo "--- 2) List jobs"
  "$BIN" marketplace --endpoint "$HUB_ENDPOINT" "${auth_args[@]}" jobs list --json

  echo "--- 3) Register 3 device profiles (Mac mini M1, Mac M1, Windows i3)"
  local tmpdir
  tmpdir="$(mktemp -d)"
  trap 'rm -rf "$tmpdir"' RETURN

  local now_ms
  now_ms="$(python3 -c 'import time; print(int(time.time()*1000))')"

  cat > "$tmpdir/dev1-mac-mini.json" <<JSON
{
  "worker_id": "dev1-mac-mini",
  "models": ["seed"],
  "quantizations": ["f32", "q4_k"],
  "vram_mb": 0,
  "ram_mb": 16384,
  "compute_score": 1420.0,
  "latency_ms": 84.0,
  "price_msats_per_1k_tokens": 12000,
  "payment_rails": ["Lightning"],
  "status": "Available",
  "updated_at_ms": ${now_ms},
  "reliability_bps": 9960
}
JSON

  cat > "$tmpdir/dev2-mac-m1.json" <<JSON
{
  "worker_id": "dev2-mac-m1",
  "models": ["seed"],
  "quantizations": ["f32", "q4_k"],
  "vram_mb": 0,
  "ram_mb": 16384,
  "compute_score": 1390.0,
  "latency_ms": 92.0,
  "price_msats_per_1k_tokens": 10000,
  "payment_rails": ["Lightning"],
  "status": "Available",
  "updated_at_ms": ${now_ms},
  "reliability_bps": 9910
}
JSON

  cat > "$tmpdir/dev3-win-i3.json" <<JSON
{
  "worker_id": "dev3-win-i3",
  "models": ["seed"],
  "quantizations": ["q4_k"],
  "vram_mb": 0,
  "ram_mb": 16384,
  "compute_score": 380.0,
  "latency_ms": 310.0,
  "price_msats_per_1k_tokens": 0,
  "payment_rails": ["Lightning"],
  "status": "Available",
  "updated_at_ms": ${now_ms},
  "reliability_bps": 9750
}
JSON

  for profile in "$tmpdir"/dev*.json; do
    echo "  -> registering $(basename "$profile")"
    "$BIN" marketplace --endpoint "$HUB_ENDPOINT" "${auth_args[@]}" workers register \
      --profile "$profile" --json
  done

  echo "--- 4) Workers after registration"
  "$BIN" marketplace --endpoint "$HUB_ENDPOINT" "${auth_args[@]}" workers list --json
}

cmd_smoke() {
  probe_relays
  echo ""
  echo "==> [1/3] Running bounded compute worker -> ${RELAYS_CSV}"
  cmd_worker
  echo ""
  echo "==> [2/3] Running simulated ESP32 IoT sensor bridge -> ${RELAYS_CSV}"
  cmd_bridge
  echo ""
  echo "==> [3/3] Discovering P2P announcements -> ${RELAYS_CSV}"
  "$BIN" --config "$CONFIG" p2p discover --relays "$RELAYS_CSV" --json || true
  echo ""
  echo "==> DONE: 3-device local relay smoke test completed."
}

case "${1:-probe}" in
  probe)       probe_relays ;;
  hub)         cmd_hub ;;
  worker)      cmd_worker ;;
  bridge)      cmd_bridge ;;
  dvm)         cmd_dvm ;;
  client)      cmd_client ;;
  marketplace) cmd_marketplace ;;
  smoke)       cmd_smoke ;;
  *)
    echo "Usage: $0 {probe|hub|worker|bridge|dvm|client|marketplace|smoke}" >&2
    exit 2
    ;;
esac
