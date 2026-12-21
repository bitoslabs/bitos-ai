# Multi-Process & Multi-Device E2E Test Setup Guide (`bitos-ai`)

Actionable E2E testing runbook for **developers and AI coding agents** covering single-host multi-process tests and real multi-device LAN/Nostr tests aligned with [`device.md`](../device.md) and [`docs/EPICS_AND_TASKS.md`](./EPICS_AND_TASKS.md) (`EPIC-13`).

---

## 1. Test Cluster Inventory (from `device.md`)

| Node | Host / IP | Hardware | Config File | Role in E2E |
| :--- | :--- | :--- | :--- | :--- |
| **Node 1 (Coordinator)** | `bitoss-Mac-mini.local` / `192.168.2.8` | Apple M1 (8C, 16 GB + External HDD) | `configs/mac-m1.toml` | API server, Marketplace coordinator, Blossom store, Nostr DVM provider, primary trainer |
| **Node 2 (Peer M1)** | `bitos-4.local` / `192.168.2.9` (`ssh bitos@192.168.2.9`) | Apple M1 (8C, 16 GB) | `configs/mac-m1.toml` | Remote chat/API client, Nostr client, worker peer, parallel LoRA trainer |
| **Node 3 (Windows CPU)** | `DESKTOP-SVFTO8P` / `192.168.2.37` (`ssh mts-pc@192.168.2.37`) | Intel i3-4130 (2C/4T, 16 GB, Win11) | `configs/windows-i3.toml` | Cross-OS smoke client, optional slow worker / heterogeneous benchmark node |

> **Important Current CLI Boundary:**
> - **Ready today for real multi-process / multi-device E2E:** HTTP/SSE/WS API (`serve`), remote `chat`, `blossom`, `marketplace` (workers/jobs/deposit/tick), `nostr dvm` + NIP-44 E2EE, `worker` (micro-benchmark + LAN mDNS + Nostr heartbeat + idle-guard), `p2p keygen/signal/discover`, `hub`, and `lora publish/fetch/merge`.
> - **Pending CLI wiring (`T-13.3`, `T-13.4`):** Networked synchronized training (`DiLoCo`) and layer-split `Pipeline Parallelism` exist as tested libraries in `bitos-ai-net::p2p`, but are not yet wired into `bitos-ai train` / `bitos-ai worker` CLI commands. Multi-device training today runs independent jobs or parallel LoRA training + merge.

---

## 2. Agent Pre-Flight Checklist

Before running any multi-device E2E track, verify all 5 items:

1. **Build release binaries with SIMD (and P2P/Nostr features as needed):**
   - Mac mini M1 (`192.168.2.8`):
     ```bash
     cargo build --release -p bitos-ai-cli --features "simd,http,ws,nostr,lan-mdns,idle-guard,p2p-quic"
     ```
   - Mac M1 (`192.168.2.9` — remember non-login SSH PATH):
     ```bash
     ssh bitos@192.168.2.9 'export PATH="$HOME/.cargo/bin:$PATH"; cd ~/Desktop/workspace/bitos-ai && cargo build --release -p bitos-ai-cli --features "simd,http,ws,nostr,lan-mdns,idle-guard,p2p-quic"'
     ```
   - Windows 11 (`192.168.2.37`, PowerShell):
     ```powershell
     cargo build --release -p bitos-ai-cli --features "simd,http,ws,nostr,lan-mdns,idle-guard"
     ```
2. **Sync required artifacts (exclude `target/`, `datasets/` raw, `data/corpus`):**
   ```bash
   rsync -avz data/seed.safetensors data/tokenizer_lao.json bitos@192.168.2.9:~/Desktop/workspace/bitos-ai/data/
   ```
3. **Config & short-run guardrails:** Always pass `--config configs/mac-m1.toml` (M1) or `--config configs/windows-i3.toml` (Windows) and `--eval-every-steps 0` on short training runs.
4. **Never log secrets:** Pass API keys and Nostr `nsec` via environment variables (`BITOS_AI_API_KEY`, `BITOS_AI_NOSTR_NSEC`), never in shared command logs.
5. **Clean up background processes:** Record every spawned PID and terminate all child processes (`kill -TERM <pid>`) after verification so no stale listeners remain (`bitos-ai ps` / `bitos-ai doctor`).

---

## 3. Track 1 — Single-Host Automated & Multi-Process Loopback E2E

Run this track first in CI or before touching remote hosts.

```bash
# 1. Full workspace verification & edge profile check
make check

# 2. Existing CLI E2E & ops tests (hub, lora swarm, parquet, catalog, observability, pull/gc)
cargo test -p bitos-ai-cli e2e
cargo test -p bitos-ai-cli --tests

# 3. Real multi-process loopback test (2 terminals or backgrounded with PID tracking)
BITOS_AI_API_KEY="e2e-test-key" ./target/release/bitos-ai serve \
  --bind 127.0.0.1:18080 \
  --model data/seed.safetensors \
  --tokenizer data/tokenizer_lao.json &
SERVE_PID=$!

# Wait for readiness probe (must return 200)
curl -sf http://127.0.0.1:18080/health/live
curl -sf http://127.0.0.1:18080/health/ready
curl -sf -H "Authorization: Bearer e2e-test-key" http://127.0.0.1:18080/v1/models

# Verify runtime tracking & diagnostics
./target/release/bitos-ai ps
./target/release/bitos-ai doctor --json

# Streaming inference smoke
curl -sfN http://127.0.0.1:18080/v1/chat/completions \
  -H "Authorization: Bearer e2e-test-key" \
  -H "Content-Type: application/json" \
  -d '{"model":"seed","messages":[{"role":"user","content":"Hello"}],"max_tokens":16,"stream":true}'

# Graceful shutdown check (SIGTERM drain)
kill -TERM "$SERVE_PID" && wait "$SERVE_PID"
```

**Expected Assertions:**
- `/health/ready` returns `200` after load; unauthorized request without Bearer key returns `401`.
- `bitos-ai ps` lists the active PID and omits it after `SIGTERM`.
- Streaming SSE emits valid `data: {...}` chunks ending in `data: [DONE]`.

---

## 4. Track 2 — Multi-Device LAN: API + Blossom + Marketplace E2E

Tests real network communication across **Node 1 (`192.168.2.8`)**, **Node 2 (`192.168.2.9`)**, and optionally **Node 3 (`192.168.2.37`)**.

### Step A — Start Hub Services on Node 1 (`192.168.2.8`)
```bash
export BITOS_AI_API_KEY="lan-e2e-secret"

# Terminal 1: OpenAI API + Marketplace Coordinator
./target/release/bitos-ai --config configs/mac-m1.toml serve \
  --bind 0.0.0.0:8080 \
  --model data/seed.safetensors \
  --tokenizer data/tokenizer_lao.json

# Terminal 2: Blossom Content-Addressed Blob Server
./target/release/bitos-ai blossom --bind 0.0.0.0:9095 --dir /tmp/bitos-e2e-blossom
```

### Step B — Remote Inference & Marketplace Flow from Node 2 (`192.168.2.9`)
```bash
export BITOS_AI_API_KEY="lan-e2e-secret"
ENDPOINT="http://192.168.2.8:8080"

# 1. Verify remote chat over LAN
printf 'Hello\n/exit\n' | ./target/release/bitos-ai chat \
  --mode remote --endpoint "$ENDPOINT" --max-tokens 16

# 2. Register Node 2 as a marketplace worker and list workers
./target/release/bitos-ai marketplace workers list --endpoint "$ENDPOINT" --json

# 3. Deposit escrow & inspect jobs (refer to `bitos-ai marketplace --help` for exact flags)
./target/release/bitos-ai marketplace jobs list --endpoint "$ENDPOINT" --json
```

### Step C — Cross-OS Client Smoke from Node 3 (Windows `192.168.2.37`, PowerShell)
```powershell
curl.exe -s http://192.168.2.8:8080/health/ready
curl.exe -s -H "Authorization: Bearer lan-e2e-secret" http://192.168.2.8:8080/v1/models
```

---

## 5. Track 3 — Multi-Device Nostr DVM (NIP-44 E2EE) + Worker mDNS + P2P Signaling

### Step A — Cluster Certificates (`p2p keygen`)
On Node 1 (`192.168.2.8`):
```bash
./target/release/bitos-ai p2p keygen --output /tmp/bitos-e2e-certs --nodes 3 --force
```
Distribute `ca_cert.pem` and `node_2_cert.pem`/`node_2_key.pem` to Node 2 (`192.168.2.9`).

### Step B — Worker Idle-Guard & LAN mDNS Discovery
Run bounded worker loops simultaneously on Node 1 and Node 2:
```bash
./target/release/bitos-ai worker --role auto --idle-only --max-cpu 70 --max-cycles 3
```
**Verify:**
- Startup micro-benchmark prints a positive compute score on each machine.
- Both nodes emit LAN mDNS announcements without error and exit cleanly after `--max-cycles 3`.

### Step C — Nostr DVM Provider + Client with NIP-44 E2EE
Requires a reachable Nostr relay (`RELAY_URL`, e.g., a local relay or test relay):
- **Node 1 (Provider):**
  ```bash
  ./target/release/bitos-ai nostr dvm \
    --relays "$RELAY_URL" \
    --model data/seed.safetensors \
    --tokenizer data/tokenizer_lao.json \
    --require-nip44
  ```
- **Node 2 (Client):**
  ```bash
  printf 'ສະບາຍດີ\n/exit\n' | ./target/release/bitos-ai chat \
    --mode nostr --relays "$RELAY_URL" --max-tokens 16
  ```
**Verify:** Relay observes only NIP-44 ciphertext; Node 2 receives `kind: 7000` streaming feedback and final `kind: 6050` result.

---

## 6. Track 4 — Multi-Device Parallel Training + LoRA Swarm Merge + Eval

1. **Node 1 (`192.168.2.8`) & Node 2 (`192.168.2.9`):** Run short SFT / LoRA jobs on distinct slices with `--config configs/mac-m1.toml --eval-every-steps 0 --max-steps 20`.
2. **Publish adapters:** Upload each `.btla` adapter via `bitos-ai lora publish` to the Node 1 Blossom server (`http://192.168.2.8:9095`) and Nostr relay.
3. **Fetch & Merge on Node 1:**
   ```bash
   ./target/release/bitos-ai lora merge \
     --input /tmp/adapter_node1.btla,/tmp/adapter_node2.btla \
     --output /tmp/merged_swarm.safetensors
   ```
4. **Evaluate:** Run `./target/release/bitos-ai eval --model /tmp/merged_swarm.safetensors --tokenizer data/tokenizer_lao.json --suite ppl` and verify perplexity + peak RSS telemetry.

---

## 7. Agent E2E Report Template

When an agent executes any track above, report results in this compact format:

```markdown
### E2E Verification Report — <Date>
- **Commit / Branch:** `<git rev-parse --short HEAD>`
- **Nodes Tested:** Node 1 (M1 `192.168.2.8`), Node 2 (M1 `192.168.2.9`), Node 3 (Win11 `192.168.2.37`)
- **Track 1 (Single-Host Loopback & CI):** PASS / FAIL (`<notes>`)
- **Track 2 (LAN API + Blossom + Marketplace):** PASS / FAIL (`<latency / status>`)
- **Track 3 (Nostr DVM NIP-44 + Worker mDNS + P2P):** PASS / FAIL (`<relay / cycles>`)
- **Track 4 (Parallel Train + LoRA Merge + Eval):** PASS / FAIL (`<loss / ppl / RSS>`)
- **Cleanup Verified:** All background PIDs stopped; `bitos-ai ps` clean.
```
