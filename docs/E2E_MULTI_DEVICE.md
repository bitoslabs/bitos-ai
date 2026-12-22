# Multi-Process & Multi-Device E2E Test Guide (`bitos-ai`)

Step-by-step E2E testing runbook for **developers and AI coding agents** covering single-host multi-process CI tests and real multi-device LAN/Nostr verification across the cluster in [`device.md`](../device.md) — Mac mini M1 (coordinator), Mac M1, Windows 11 i3, and Raspberry Pi 5 edge. Aligned with [`EPICS_AND_TASKS.md`](./EPICS_AND_TASKS.md) (`EPIC-13`, `T-13.5` / `T-13.6`).

The canonical verification entry point is [`scripts/e2e_verify.py`](../scripts/e2e_verify.py): it runs the live loopback checks plus deterministic Rust suites and writes a structured pass/fail **JSON telemetry report**.

---

## 1. Test Cluster Inventory (from `device.md`)

| Node | Host / IP | Hardware | Config File | Role in E2E |
| :--- | :--- | :--- | :--- | :--- |
| **Node 1 (Coordinator)** | `bitoss-Mac-mini.local` / `192.168.2.8` | Apple M1 (8C, 16 GB + External HDD) | `configs/mac-m1.toml` | API server, Marketplace coordinator, Blossom store, Nostr DVM provider, pipeline coordinator, primary trainer |
| **Node 2 (Peer M1)** | `bitos-4.local` / `192.168.2.9` (`ssh bitos@192.168.2.9`) | Apple M1 (8C, 16 GB) | `configs/mac-m1.toml` | Remote chat/API client, Nostr client, pipeline stage worker, DiLoCo trainer, LoRA adapter producer |
| **Node 3 (Windows CPU)** | `DESKTOP-SVFTO8P` / `192.168.2.37` (`ssh mts-pc@192.168.2.37`) | Intel i3-4130 (2C/4T, 16 GB, Win11) | `configs/windows-i3.toml` | Cross-OS smoke client, optional slow worker / heterogeneous benchmark node |
| **Node 4 (Raspberry Pi 5 Edge)** | `<rpi-host>.local` (e.g. `192.168.2.40`) | Raspberry Pi 5 8 GB (4C, ARM64) | `configs/rpi5-edge.toml` | Lightweight edge worker (LAN mDNS + Nostr heartbeat), IoT bridge (`--role bridge`), lightweight client |

> **Current CLI capabilities (all wired):**
> - **API & storage:** `serve` (HTTP/SSE/WS + multi-model runtime + graceful SIGTERM drain), `blossom` (BUD-01 upload/get/head/delete), remote `chat`, `marketplace` lifecycle.
> - **Workers & cluster:** `worker` idle-guard + LAN mDNS + Nostr capability heartbeat + IoT bridge (`--role bridge`), `p2p keygen/signal/discover`, **Pipeline Parallelism** (`worker --role inference --layers start..end` + `serve --cluster-peers`), **DiLoCo** (`train --distributed diloco --peers ...` / `worker --role trainer --peers ...`), LoRA Swarm `lora publish|list|pull|fetch|merge`.
> - **Nostr & payments:** `nostr dvm` with NIP-44 E2EE enforcement by default, generalized `kind: 31990` / `5000` / `6000` / `7000`, marketplace escrow/split settlement APIs.

---

## 2. Pre-Flight Checklist

Before running any multi-device track:

1. **Build release binaries with SIMD (all CLI features are enabled by default; `simd` is opt-in):**
   - Mac mini M1 (`192.168.2.8`) and Mac M1 (`192.168.2.9`):
     ```bash
     cargo build --release -p bitos-ai-cli --features simd
     ```
     Non-login SSH to Node 2:
     ```bash
     ssh bitos@192.168.2.9 'export PATH="$HOME/.cargo/bin:$PATH"; cd ~/Desktop/workspace/bitos-ai && cargo build --release -p bitos-ai-cli --features simd'
     ```
   - Windows 11 (`192.168.2.37`, PowerShell):
     ```powershell
     cargo build --release -p bitos-ai-cli --features simd
     ```
   - Raspberry Pi 5 edge profile (lightweight CPU + Q8/Q4 + mDNS + Nostr + idle-guard):
     ```bash
     make build-edge
     # Add HTTP/WS/Blossom/QUIC if the Pi acts as a coordinator:
     # cargo build --release -p bitos-ai-cli --no-default-features \
     #   --features "cpu,simd,q8,q4,lan-mdns,nostr,idle-guard,http,ws,p2p-quic"
     ```
2. **Sync required artifacts** (exclude `target/`, `datasets/` raw, `data/corpus`):
   ```bash
   rsync -avz data/seed.safetensors data/tokenizer.json data/tokenizer_lao.json bitos@192.168.2.9:~/Desktop/workspace/bitos-ai/data/
   ```
   Tokenizers are resolved from a `tokenizer.json` sidecar next to the model file (or an explicit `--tokenizer` for `serve`/`chat`/`train`).
3. **Config presets & short-run guardrails:** pass `--config configs/mac-m1.toml` (M1s), `configs/windows-i3.toml` (Windows), or `configs/rpi5-edge.toml` (Pi), and `--eval-every-steps 0` on short training runs. The presets default `[network.nostr] relays = []` for offline/LAN-first behavior; pass `--relays "$RELAY_URL"` when joining a Nostr relay.
4. **Never log secrets:** pass API keys and Nostr `nsec` via environment variables (`BITOS_AI_API_KEY`, `BITOS_AI_NOSTR_NSEC`), never as shell literals in shared command logs. Generated p2p private keys are mode `0600`; keep `ca_key` on the coordinator only.
5. **Clean up background processes:** record every spawned PID and terminate children with `kill -TERM <pid>` after verification; confirm with `bitos-ai ps --json` and `bitos-ai doctor --json`. `scripts/e2e_verify.py` guards every child process and reports cleanup status (`cleanup.ok`, `cleanup.orphan_pids`).
6. **Offline behavior:** default `configs/default.toml` advertises public relays (`wss://relay.damus.io`, ...). For deterministic offline tests use a config with `[network.nostr] relays = []` (all device presets already do) or point `--relays` at a reachable relay.

---

## 3. Automated Verification Harness & Telemetry Report

Run the full local harness (live binary checks + deterministic Rust suites):

```bash
python3 scripts/e2e_verify.py \
  --binary target/release/bitos-ai \
  --report e2e-telemetry-report.json
```

Equivalent Make target: `make e2e-verify` (uses `target/release/bitos-ai`; set `RELEASE=1` or pass `--binary` directly as needed).

Useful flags:
- `--skip-cargo` — live binary checks only (fast smoke; ~2 s).
- `--remote-endpoint http://192.168.2.8:8080` — adds a `remote_node` track probing `/health/ready`, `/v1/models`, `/v1/marketplace/workers`, and `/v1/marketplace/jobs`; reads `BITOS_AI_API_KEY` from the environment for Bearer auth and never logs it.
- `--remote-only` — with `--remote-endpoint`, run only the remote probes (ideal on Node 2 / Node 3).
- `--print-json` — print the full JSON report to stdout; `--keep-workdir` retains temp logs for debugging.

### What each track verifies

| Track | Steps | Mode |
| :--- | :--- | :--- |
| `track1_api_marketplace_blossom_chat` | `serve` readiness `503 loading -> 200 ready`, `/health/live`, `/v1/models`; `blossom` PUT/GET/HEAD/DELETE/404; remote `chat` SSE; marketplace worker register + deposit + job submit/assign/complete/settle; `ps --json` + `doctor --json` runtime tracking; graceful `SIGTERM` exit 0 + port closed + runtime state removed; `cargo test -p bitos-ai-cli --test multi_process_e2e` | live binary + cargo |
| `track2_nostr_dvm_nip44` | `cargo test -p bitos-ai-net dvm::tests` (NIP-90 request/result/feedback, paid/free/IoT/split, NIP-44 E2EE) and `nip44` tests | cargo |
| `track3_lan_quic_workers` | live `p2p keygen --nodes 2 --format pem --json`; live bounded `worker` loop; `cmd_p2p` keygen/signal/discover contract tests; two-process QUIC `pipeline_cluster`; two-process QUIC `diloco_cluster` | live binary + cargo |
| `track4_lora_swarm_merge` | `cargo test -p bitos-ai-net lora_swarm` (encode/decode/Linear/TIES/DARE/publish/fetch/merge); `cmd_lora` merge/swarm CLI tests | cargo |
| `remote_node` (optional) | HTTP probes against `--remote-endpoint` | live LAN HTTP |

### Structured report shape

`--report` writes JSON (schema `bitos-ai.e2e.telemetry.v1`) like:

```json
{
  "schema": "bitos-ai.e2e.telemetry.v1",
  "generated_at": "2026-12-21T00:00:00+00:00",
  "duration_ms": 12345,
  "host": {"hostname": "bitoss-Mac-mini.local", "platform": "macOS-...", "python": "3.x"},
  "git": {"commit": "abc1234", "branch": "main", "dirty": true},
  "binary": "/path/to/bitos-ai",
  "cargo_tests_enabled": true,
  "tracks": [
    {
      "id": "track1_api_marketplace_blossom_chat",
      "status": "PASS",
      "duration_ms": 2345,
      "steps": [
        {"name": "serve_readiness", "status": "PASS", "duration_ms": 1550,
         "detail": {"readiness_transition": "503 loading -> 200 ready", "live_status": 200, "models_status": 200}}
      ],
      "cleanup": {"ok": true, "terminated_pids": [], "orphan_pids": []}
    }
  ],
  "summary": {"overall": "PASS", "tracks_total": 4, "passed": 4, "failed": 0, "skipped": 0},
  "cleanup": {"ok": true, "terminated_pids": [], "orphan_pids": []}
}
```

Exit code is `0` only when overall is `PASS` (no failed tracks, `cleanup.ok == true`). Agents can parse `tracks[].steps[].detail` for failure diagnostics without re-running.

---

## 4. Track 1 — Single-Host Loopback & CI

Run this first locally or in CI:

```bash
# Deterministic two-plus process suite (serve, blossom, remote chat, marketplace,
# worker, p2p keygen/signal, doctor/ps, SIGTERM drain, readiness 503 -> 200):
cargo test -p bitos-ai-cli --test multi_process_e2e

# Full harness with structured telemetry:
python3 scripts/e2e_verify.py --binary target/debug/bitos-ai --report e2e-telemetry-report.json

# Workspace verification and edge build:
make check
make edge-check
```

Manual smoke (optional; the harness above is authoritative):

```bash
TMP=$(mktemp -d)
printf '[device]\nbackend = "cpu"\n[network.nostr]\nrelays = []\n' > "$TMP/config.toml"
export BITOS_AI_API_KEY="$(openssl rand -hex 16)"   # keep in env only
target/release/bitos-ai --config "$TMP/config.toml" serve \
  --bind 127.0.0.1:18080 --ready-delay-ms 1500 --shutdown-grace-secs 5 &
SERVE_PID=$!
# First /health/ready probes return 503 loading, then 200 ready after the delay:
until curl -sf http://127.0.0.1:18080/health/ready >/dev/null; do sleep 0.1; done
curl -sf -H "Authorization: Bearer $BITOS_AI_API_KEY" http://127.0.0.1:18080/v1/models
target/release/bitos-ai ps --json
kill -TERM "$SERVE_PID" && wait "$SERVE_PID"
rm -rf "$TMP"
```

**Expected assertions:** readiness transitions `503 loading -> 200 ready`; `ps` lists the live PID while running and drops it after `SIGTERM`; child processes exit cleanly with no runtime state files left; `cargo test -p bitos-ai-cli --test multi_process_e2e` runs offline on ephemeral loopback ports with zero orphan processes.

---

## 5. Track 2 — Real Multi-Device LAN: API + Blossom + Marketplace

### Step A — Start Hub Services on Node 1 (`192.168.2.8`)

```bash
export BITOS_AI_API_KEY="<lan-secret-from-password-manager>"   # environment only

# Terminal 1: OpenAI API + Marketplace Coordinator (SIGTERM drains in-flight requests)
./target/release/bitos-ai --config configs/mac-m1.toml serve \
  --bind 0.0.0.0:8080 \
  --model data/seed.safetensors \
  --tokenizer data/tokenizer_lao.json \
  --shutdown-grace-secs 30

# Terminal 2: Blossom BUD-01 blob store
./target/release/bitos-ai blossom --bind 0.0.0.0:9095 --data-dir data/blossom
```

### Step B — Remote Inference & Marketplace Flow from Node 2 (`192.168.2.9`)

```bash
export BITOS_AI_API_KEY="<lan-secret-from-password-manager>"
ENDPOINT="http://192.168.2.8:8080"

# 1. Readiness + model catalog over LAN
curl -sf "$ENDPOINT/health/ready"
curl -sf -H "Authorization: Bearer $BITOS_AI_API_KEY" "$ENDPOINT/v1/models"

# 2. Remote chat over LAN
printf 'Hello\n/exit\n' | ./target/release/bitos-ai chat \
  --mode remote --endpoint "$ENDPOINT" \
  --model data/seed.safetensors --max-tokens 16

# 3. Register Node 2 as a marketplace worker (profile JSON)
cat > /tmp/worker-lan.json <<'JSON'
{
  "worker_id": "node2-mac-m1",
  "models": ["seed"],
  "quantizations": ["q8"],
  "vram_mb": 0,
  "ram_mb": 16384,
  "compute_score": 80.0,
  "latency_ms": 200.0,
  "price_msats_per_1k_tokens": 100,
  "payment_rails": ["Lightning"],
  "status": "Available",
  "updated_at_ms": 1000,
  "reliability_bps": 9000,
  "service_types": ["llm-inference"],
  "mode": "paid",
  "pricing": {"amount_msats": 100, "unit": "per_1k_tokens"},
  "hardware_class": "apple-m1"
}
JSON
./target/release/bitos-ai marketplace workers register --endpoint "$ENDPOINT" --profile /tmp/worker-lan.json --json
./target/release/bitos-ai marketplace workers list --endpoint "$ENDPOINT" --json

# 4. Fund requester escrow and submit a paid job
./target/release/bitos-ai marketplace deposit --endpoint "$ENDPOINT" \
  --owner-id requester-lan --rail lightning --amount-msats 10000 --json
cat > /tmp/job-lan.json <<'JSON'
{
  "job_id": "job-lan-1",
  "requester_id": "requester-lan",
  "requirements": {
    "model": "seed",
    "quantization": "q8",
    "min_vram_mb": 0,
    "max_latency_ms": 5000,
    "max_price_msats_per_1k_tokens": 500,
    "min_compute_score": 1.0
  },
  "tokens": {"input_tokens": 100, "max_output_tokens": 100},
  "max_budget_msats": 1000,
  "payment_rail": "Lightning",
  "max_wait_ms": 5000,
  "created_at_ms": 500
}
JSON
./target/release/bitos-ai marketplace jobs submit --endpoint "$ENDPOINT" \
  --request /tmp/job-lan.json --now-ms 500 --json
./target/release/bitos-ai marketplace jobs list --endpoint "$ENDPOINT" --json

# 5. Complete the assigned job and verify settlement
./target/release/bitos-ai marketplace jobs complete --endpoint "$ENDPOINT" \
  --job-id job-lan-1 --cost-msats 120 --latency-ms 150 \
  --settlement-ref zap-lan-1 --json
./target/release/bitos-ai marketplace jobs list --endpoint "$ENDPOINT" --json
```

**Expected assertions:** `/health/ready` returns `200`; `/v1/models` lists `seed`; remote chat prints `[mode=remote ...]` and exits cleanly; worker registration is listed; job submit returns an assignment for `node2-mac-m1`; after complete, `active` is empty and `settlements` contains `job-lan-1` with `settled_msats: 120`. Unauthenticated requests return `401` when `BITOS_AI_API_KEY` is configured.

### Step C — Cross-OS Client Smoke from Node 3 (Windows `192.168.2.37`, PowerShell)

```powershell
$env:BITOS_AI_API_KEY = "<lan-secret-from-password-manager>"
curl.exe -s http://192.168.2.8:8080/health/ready
curl.exe -s -H "Authorization: Bearer $env:BITOS_AI_API_KEY" http://192.168.2.8:8080/v1/models
$headers = @{ Authorization = "Bearer $env:BITOS_AI_API_KEY" }
Invoke-RestMethod -Uri "http://192.168.2.8:8080/v1/marketplace/workers" -Headers $headers | ConvertTo-Json -Depth 5
```

Windows can also run `.\target\release\bitos-ai.exe --config configs\windows-i3.toml chat --mode remote --endpoint http://192.168.2.8:8080 --model data\seed.safetensors --max-tokens 16` with `BITOS_AI_API_KEY` set in the environment.

### Step D — Structured Remote Probe from Node 2

```bash
python3 scripts/e2e_verify.py --remote-only \
  --binary ./target/release/bitos-ai \
  --remote-endpoint "$ENDPOINT" \
  --report e2e-node2-report.json
```

**Cleanup (Node 1):** send `SIGTERM` to the `serve` and `blossom` PIDs, confirm `./target/release/bitos-ai ps --json` is empty, and remove `/tmp/worker-lan.json` and `/tmp/job-lan.json`.

---

## 6. Track 3 — Nostr DVM (NIP-44), P2P Signaling, LAN mDNS & QUIC Workers

### Step A — Cluster Certificates (`p2p keygen`)

On Node 1 (`192.168.2.8`):

```bash
./target/release/bitos-ai p2p keygen --output /tmp/bitos-e2e-certs --nodes 2 --format pem --force
```

Distribute `ca_cert.pem`, `node_2_cert.pem`, and `node_2_key.pem` to Node 2 (keep keys mode `0600`; never copy `ca_key.pem`):

```bash
scp /tmp/bitos-e2e-certs/{ca_cert.pem,node_2_cert.pem,node_2_key.pem} bitos@192.168.2.9:/tmp/
ssh bitos@192.168.2.9 'chmod 600 /tmp/node_2_key.pem'
```

### Step B — P2P Ticket Signaling over a Nostr Relay

Requires a reachable Nostr relay (`export RELAY_URL="wss://relay.example"` or a local relay):

```bash
# Node 1 publishes a ticket (nsec via BITOS_AI_NOSTR_NSEC if a specific identity is needed):
./target/release/bitos-ai p2p signal --relays "$RELAY_URL" \
  --node-id node-alpha --direct-addr 192.168.2.8:9001 --json

# Node 2 discovers tickets (optionally targeted):
./target/release/bitos-ai p2p discover --relays "$RELAY_URL" --target node-alpha --json
```

**Expected assertions:** `signal` prints `event_id` (64 hex) and a `publisher_pubkey` without leaking `nsec`; `discover` returns the matching `node_id`, `direct_addr`, and `event_id`.

### Step C — Worker Idle-Guard & LAN mDNS Discovery

Presets default to `relays = []`; for Nostr capability heartbeats pass `--relays "$RELAY_URL"`. Optionally run on Node 1 and Node 2 simultaneously:

```bash
# Node 1 (Mac mini) and Node 2 (Mac M1); bounded loop exits after 3 cycles:
./target/release/bitos-ai --config configs/mac-m1.toml worker \
  --role auto --max-cycles 3 --interval-ms 1000 --max-cpu 70

# Raspberry Pi 5 edge node (Node 4), edge feature build:
./target/release/bitos-ai --config configs/rpi5-edge.toml worker \
  --role auto --max-cycles 3 --interval-ms 1000
```

**Expected assertions:** each node prints a positive `compute_score` micro-benchmark, `lan_mdns: true`, cycle states (`Active`/`Paused` per idle-guard), and exits cleanly after `--max-cycles 3`. When multicast is allowed on the LAN, concurrent nodes report `LAN peers discovered: ...`. If multicast is blocked by the network, use explicit `--p2p-quic` tickets (below) instead.

### Step D — Pipeline Parallelism over QUIC (2 processes)

Automated two-process check (runs in `scripts/e2e_verify.py` Track 3):

```bash
cargo test -p bitos-ai-cli --test pipeline_cluster
```

Real devices (example: 6-layer nano split 3 local + 3 remote; the remote stage serves the last layers and prints its QUIC ticket):

```bash
# Node 2 (192.168.2.9): remote stage for layers 3..6
./target/release/bitos-ai --config configs/mac-m1.toml worker \
  --role inference --layers 3..6 \
  --model data/seed.safetensors \
  --p2p-quic --p2p-bind 0.0.0.0:9001 \
  --p2p-cert /tmp/node_2_cert.pem --p2p-key /tmp/node_2_key.pem --p2p-ca /tmp/ca_cert.pem

# Copy the printed ticket ("p2p_quic: enabled (ticket: bitos-p2p://...&layers=3-6)") to Node 1:
# Node 1 (192.168.2.8): coordinator runs layers 0..3 locally
./target/release/bitos-ai --config configs/mac-m1.toml serve \
  --bind 0.0.0.0:8080 --model data/seed.safetensors --tokenizer data/tokenizer_lao.json \
  --cluster-peers "$REMOTE_TICKET" \
  --p2p-bind 0.0.0.0:9002 \
  --p2p-cert /tmp/bitos-e2e-certs/node_1_cert.pem \
  --p2p-key /tmp/bitos-e2e-certs/node_1_key.pem \
  --p2p-ca /tmp/bitos-e2e-certs/ca_cert.pem
```

Compare greedy (`temperature: 0`) completion text and `usage` against a single-node `serve` on the same model — they must be identical.

### Step E — DiLoCo Synchronized Training over QUIC (2 processes)

Automated two-process check:

```bash
cargo test -p bitos-ai-cli --test diloco_cluster
```

Real devices (Node 1 `trainer-a` at `192.168.2.8:9101`, Node 2 `trainer-b` at `192.168.2.9:9101`; each uses its own cert/key and the shared CA; `--data` may be omitted for deterministic synthetic data):

```bash
# Node 1:
./target/release/bitos-ai --config configs/mac-m1.toml train \
  --stage pretrain --preset nano --distributed diloco \
  --node-id trainer-a --peers "bitos-p2p://trainer-b?direct=192.168.2.9:9101&relay=" \
  --sync-every 2 --max-steps 4 --diloco-codec f32 \
  --shard-index 0 --num-shards 2 \
  --p2p-bind 0.0.0.0:9101 \
  --p2p-cert /tmp/bitos-e2e-certs/node_1_cert.pem \
  --p2p-key /tmp/bitos-e2e-certs/node_1_key.pem \
  --p2p-ca /tmp/bitos-e2e-certs/ca_cert.pem \
  --eval-every-steps 0 --output data/diloco-node1.safetensors

# Node 2 (swap node-id/shard/peer ticket/cert/key/output):
./target/release/bitos-ai --config configs/mac-m1.toml train \
  --stage pretrain --preset nano --distributed diloco \
  --node-id trainer-b --peers "bitos-p2p://trainer-a?direct=192.168.2.8:9101&relay=" \
  --sync-every 2 --max-steps 4 --diloco-codec f32 \
  --shard-index 1 --num-shards 2 \
  --p2p-bind 0.0.0.0:9101 \
  --p2p-cert /tmp/node_2_cert.pem --p2p-key /tmp/node_2_key.pem --p2p-ca /tmp/ca_cert.pem \
  --eval-every-steps 0 --output data/diloco-node2.safetensors
```

**Expected assertions:** each node prints `DiLoCo round 0/1: ... workers=2` and `DiLoCo distributed complete: rounds=2, local_steps_per_round=2`, and both checkpoints converge deterministically.

### Step F — Nostr DVM Provider + Client with NIP-44 E2EE

Requires a reachable Nostr relay (`RELAY_URL`) and distinct `nsec` keys per node (via environment only):

```bash
# Node 1 (Provider) — NIP-44 is enforced by default; stops after one job:
export BITOS_AI_NOSTR_NSEC="<provider-nsec>"
./target/release/bitos-ai --config configs/mac-m1.toml nostr dvm \
  --relays "$RELAY_URL" \
  --model data/seed.safetensors \
  --max-jobs 1

# Node 2 (Client) — tokenizer.json is resolved from the model sidecar or pass --tokenizer:
export BITOS_AI_NOSTR_NSEC="<client-nsec>"
printf 'ສະບາຍດີ\n/exit\n' | ./target/release/bitos-ai chat \
  --mode nostr --relays "$RELAY_URL" --model data/seed.safetensors --max-tokens 16
```

**Expected assertions:** the relay observes `kind: 5050`/`5050` variants with NIP-44 ciphertext (no plaintext prompt), the provider streams `kind: 7000` feedback, and Node 2 receives the final `kind: 6050` result. Deterministic NIP-90 + NIP-44 contract tests run in `scripts/e2e_verify.py` Track 2 (`cargo test -p bitos-ai-net dvm::tests` and `nip44`).

---

## 7. Track 4 — Parallel Training + LoRA Swarm Merge + Eval

1. **Produce adapters on each device** (short LoRA SFT with the device preset, `--eval-every-steps 0`):
   ```bash
   # Node 1 (Mac mini, 192.168.2.8):
   ./target/release/bitos-ai --config configs/mac-m1.toml train \
     --stage sft --preset nano --resume data/seed.safetensors \
     --data data/bitos_seed/v0.1/train/sft_train.jsonl \
     --lora-rank 8 --adapter-id lora-node1 --adapter-out data/lora-node1.btla \
     --max-steps 20 --eval-every-steps 0 --output data/sft-node1.safetensors

   # Node 2 (Mac M1, 192.168.2.9) — same command with adapter-id lora-node2 / lora-node2.btla.
   # Node 4 (Raspberry Pi 5) — use --config configs/rpi5-edge.toml (smaller batches).
   ```
2. **Publish each adapter** to the Node 1 Blossom server + Nostr relay (secret key via `BITOS_AI_NOSTR_NSEC`):
   ```bash
   ./target/release/bitos-ai lora publish \
     --input data/lora-node1.btla \
     --relays "$RELAY_URL" --blossom http://192.168.2.8:9095 \
     --version 1.0.0 --license Apache-2.0 --provenance "node1-sft" --tags "swarm"
   ```
   Repeat on Node 2. A local Blossom server can be started with `./target/release/bitos-ai blossom --bind 0.0.0.0:9095 --data-dir data/blossom`.
3. **Fetch & merge on Node 1** (local files, or omit `--input` and pass `--relays`/`--blossom` to merge directly from the Swarm):
   ```bash
   ./target/release/bitos-ai lora list --relays "$RELAY_URL" --blossom http://192.168.2.8:9095 --json
   ./target/release/bitos-ai lora fetch --relays "$RELAY_URL" --blossom http://192.168.2.8:9095 --output data/swarm-adapters --json
   ./target/release/bitos-ai lora merge \
     --input data/swarm-adapters/lora-node1.btla,data/swarm-adapters/lora-node2.btla \
     --method linear --base-model data/seed.safetensors \
     --output data/merged-swarm.safetensors \
     --delta-out data/merged-swarm-delta.safetensors --json
   ```
   `--method` supports `linear`, `ties` (`--density`), and `dare` (`--dropout`, `--seed`).
4. **Evaluate** the merged model (perplexity / task suite):
   ```bash
   ./target/release/bitos-ai eval \
     --model data/merged-swarm.safetensors \
     --tokenizer data/tokenizer_lao.json --suite ppl
   ```

Deterministic automated coverage in `scripts/e2e_verify.py` Track 4: `cargo test -p bitos-ai-net lora_swarm` (encode/decode, Linear/TIES/DARE semantics, swarm publish/discover/merge) and `cargo test -p bitos-ai-cli --bin bitos-ai cmd_lora`.

---

## 8. Agent E2E Report Template

After running the harness (and any multi-device tracks), summarize results with:

```markdown
### E2E Verification Report — <Date>
- **Commit / Branch:** `<git rev-parse --short HEAD>` / `<branch>`
- **Binary:** `<path>` (`--version` output)
- **Telemetry Report:** `e2e-telemetry-report.json` (`schema: bitos-ai.e2e.telemetry.v1`)
- **Nodes Tested:** Node 1 (Mac mini M1 `192.168.2.8`), Node 2 (Mac M1 `192.168.2.9`), Node 3 (Win11 i3 `192.168.2.37`), Node 4 (Raspberry Pi 5)
- **Overall:** PASS / FAIL (`summary.passed` / `failed` / `skipped`, `cleanup.ok`)
- **Track 1 (serve + blossom + remote chat + marketplace + doctor/ps + SIGTERM):** PASS / FAIL (`cleanup.orphan_pids`)
- **Track 2 (Nostr DVM + NIP-44 E2EE):** PASS / FAIL (`dvm` / `nip44` tests passed)
- **Track 3 (p2p keygen/signal + worker mDNS + QUIC pipeline + DiLoCo):** PASS / FAIL (`cycles`, `workers=2`, ticket/latency)
- **Track 4 (LoRA Swarm publish/fetch/merge + eval):** PASS / FAIL (`merge method`, `ppl`)
- **Remote node probe (if run):** PASS / FAIL (`/health/ready`, models, workers, jobs)
- **Cleanup Verified:** All background PIDs stopped; `bitos-ai ps --json` clean; `cleanup.ok == true`.
```

Store the generated JSON report alongside the summary when handing off a failing run so the failing track, step, and detail string can be inspected directly.
