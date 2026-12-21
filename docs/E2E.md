# BitOS 3-Device E2E Test Guide (`docs/E2E.md`)

Complete step-by-step runbook for testing **compute, Nostr DVM, IoT Bridge, Marketplace, and local Nostr relays (`192.168.2.9:8080` / `:8081`)** across 3 physical devices using [`scripts/e2e_3device_relay.sh`](../scripts/e2e_3device_relay.sh).

For broader automated/CI tracks and architecture details, see [`docs/E2E_MULTI_DEVICE.md`](./E2E_MULTI_DEVICE.md) and [`device.md`](../device.md).

---

## 1. Devices & Network Topology

| Device | Host / IP | Role in E2E | Config |
| :--- | :--- | :--- | :--- |
| **Device 1** | `192.168.2.8` (Mac mini M1) | Hub (`serve`), Marketplace Coordinator, Nostr DVM Provider | `configs/mac-m1.toml` |
| **Device 2** | `192.168.2.9` (Mac M1) | Local Nostr Relay (`:8080` **BnOS Local Relay**, optional `:8081`), Compute Worker, Client | `configs/mac-m1.toml` |
| **Device 3** | `192.168.2.37` (Windows 11 i3) | Cross-OS Smoke / Compute / IoT Bridge / Marketplace Client | `configs/windows-i3.toml` |

---

## 2. Secret & Account Setup (`.env.e2e` — Gitignored)

> **Security Rule:** Never commit `.env.e2e`, `nsec1...`, or API keys to git. Never print `nsec` in logs or terminal history.

### Step 2.1 — Copy template & lock file permissions
```bash
cp .env.e2e.example .env.e2e
chmod 600 .env.e2e
```
Verify `.env.e2e` is ignored by git:
```bash
git check-ignore -v .env.e2e
# Expected: .gitignore:36:.env.*	.env.e2e
```

### Step 2.2 — Fill `.env.e2e` with test accounts
Open `.env.e2e` and set:
- `RELAY_HOST=192.168.2.9`
- `RELAY_PORTS="8080 8081"`
- `HUB_ENDPOINT=http://192.168.2.8:8080`
- `BITOS_AI_API_KEY=<random-test-key>` (generate with `openssl rand -hex 24`)
- Dedicated **test** Nostr keys (`nsec1...`):
  - `BITOS_AI_NOSTR_NSEC` / `DEV1_PROVIDER_NSEC` — Device 1 (Provider / DVM)
  - `DEV2_WORKER_NSEC` — Device 2 (Worker / Client)
  - `DEV3_IOT_NSEC` — Device 3 (IoT Bridge / Consumer)

> **Generating fresh test Nostr keypairs (without exposing personal keys):**
> Use any NIP-19 tool (e.g. `nak key generate` or Alby/Damus test profile) to create 3 disposable `nsec1...` keys strictly for local LAN testing. Do **not** reuse your main identity.

[`scripts/e2e_3device_relay.sh`](../scripts/e2e_3device_relay.sh) automatically loads `.env.e2e` if it exists without echoing secret values.

---

## 3. Build Binary (All Devices)

The binary **must** include the `k256` BIP-340 Schnorr signing fix (`crates/bitos-ai-net/src/nostr/keys.rs`) so real NIP-01 relays accept published events.

```bash
# Mac mini M1 (192.168.2.8) & Mac M1 (192.168.2.9)
cargo build -p bitos-ai-cli
# (or release for faster inference/training: cargo build --release -p bitos-ai-cli --features simd)
```

```powershell
# Windows 11 i3 (192.168.2.37 — PowerShell)
cargo build -p bitos-ai-cli
```

---

## 4. Step-by-Step 3-Device E2E Execution

### Seed Full E2E Fixtures & Live Relay Events
```bash
# Generate all fixtures into data/e2e_fixtures/ (6 providers, 5 jobs, 11 Nostr templates, split-sats)
python3 scripts/seed_e2e_relay.py

# Also publish live BIP-340 signed events using .env.e2e keys to ws://192.168.2.9:8080,8081
python3 scripts/seed_e2e_relay.py --publish

# Register all 6 WorkerProfiles into a running Hub API
python3 scripts/seed_e2e_relay.py --register-hub http://192.168.2.8:8080
```

### Step 0 — Probe Local Relays (`192.168.2.9:8080` & `:8081`)
```bash
./scripts/e2e_3device_relay.sh probe
```
Expected:
- `ws://192.168.2.9:8080` → `[OPEN]` (`NIP-11: BnOS Local Relay`)
- `ws://192.168.2.9:8081` → `[OPEN]` (when started; otherwise `[CLOSED]` and skipped automatically)

### Step 1 — Quick Single-Host Smoke Test against Live Relay
```bash
MAX_CYCLES=1 ./scripts/e2e_3device_relay.sh smoke
```
Verifies in one command:
1. Relay NIP-11 probe (`ws://192.168.2.9:8080`)
2. Compute Worker publishes BIP-340 signed capability heartbeat (`kind: 31990`)
3. Simulated ESP32 IoT Bridge publishes signed `kind: 31990` (`service=iot-sensor`, `free`) + selftest reading
4. `p2p discover` queries `kind: 21059` cleanly

### Step 2 — Device 1 (`192.168.2.8` Mac mini M1): Start Hub & DVM Provider
```bash
# Terminal 1: API + Marketplace Coordinator
./scripts/e2e_3device_relay.sh hub

# Terminal 2: Nostr NIP-90 DVM Provider (uses BITOS_AI_NOSTR_NSEC from .env.e2e)
BITOS_AI_NOSTR_NSEC="$DEV1_PROVIDER_NSEC" ./scripts/e2e_3device_relay.sh dvm
```

### Step 3 — Device 2 (`192.168.2.9` Mac M1): Run Worker & Client
```bash
# Terminal 1: Compute Worker (uses DEV2_WORKER_NSEC; adjust MAX_CPU/MAX_RAM as needed)
MAX_CPU=90 MAX_RAM=16384 ./scripts/e2e_3device_relay.sh worker

# Terminal 2: Send NIP-90 job via local relay + discover P2P tickets
./scripts/e2e_3device_relay.sh client
```

### Step 4 — Device 3 (`192.168.2.37` Windows i3) or LAN Peer: IoT Bridge & Marketplace
```bash
# IoT Sensor Bridge (simulated ESP32, kind: 31990)
./scripts/e2e_3device_relay.sh bridge

# Register all 3 device WorkerProfiles & verify Marketplace API
./scripts/e2e_3device_relay.sh marketplace
```
(On Windows PowerShell without bash, verify Hub directly with:)
```powershell
curl.exe -s http://192.168.2.8:8080/health/ready
curl.exe -s -H "Authorization: Bearer $env:BITOS_AI_API_KEY" http://192.168.2.8:8080/v1/models
```

---

## 5. Verification Checklist

- [ ] `.env.e2e` exists locally, has `chmod 600`, and passes `git check-ignore -v .env.e2e`
- [ ] `git status` does **not** show `.env.e2e` or any `*.nsec` / `*.key` / `*.pem`
- [ ] `./scripts/e2e_3device_relay.sh probe` finds `ws://192.168.2.9:8080` `[OPEN]` (`BnOS Local Relay`)
- [ ] Worker heartbeat accepted by relay with `event_id=...` (no `invalid signature` error)
- [ ] ESP32 IoT Bridge `kind: 31990` accepted by relay with `service=iot-sensor`
- [ ] `marketplace` registers `dev1-mac-mini`, `dev2-mac-m1`, and `dev3-win-i3` and lists all 3
- [ ] Background `hub` / `dvm` / `worker` processes stopped cleanly after test (`bitos-ai ps`)

---

## 6. Known Notes / Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `invalid: Event invalid signature` | Running an old binary built before `k256` BIP-340 update | Rebuild: `cargo build -p bitos-ai-cli` |
| `Paused [RamOverLimit]` | Default `max_ram=2048MB` < current host RAM usage | Set `MAX_RAM=16384` in `.env.e2e` |
| `Paused [CpuOverLimit]` | Host CPU momentarily above `max_cpu` | Set `MAX_CPU=95` in `.env.e2e` |
| `mDNS Address already in use (os error 48)` | Port `5353` occupied by macOS mDNSResponder | Safe to ignore — Nostr relay sync still works |
| `ws://192.168.2.9:8081 [CLOSED]` | Secondary relay port is not running yet | Script skips closed ports automatically |
