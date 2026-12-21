# BitOS IoT & Microcontroller Wire Spec (`kind: 31990` / `5000` / `6000`)

Reference wire protocol for constrained MCUs (**ESP32 C++**, **MicroPython**, **Rust `no_std`**) and edge gateways joining the BitOS Decentralized Compute & IoT Marketplace (`T-14.6`).

A device only needs a secp256k1 keypair, a WebSocket (or LAN relay bridge) connection speaking NIP-01 JSON events, and JSON string formatting. No LLM runtime is required.

## 1. Service Advertisement — `kind: 31990` (NIP-89 replaceable)

Tags are the queryable minimal contract; `content` carries the full JSON capability for gateways.

```json
{
  "kind": 31990,
  "pubkey": "<device-hex-pubkey>",
  "created_at": 1766300000,
  "tags": [
    ["d", "bitos-ai-node"],
    ["service", "iot-sensor"],
    ["mode", "free"],
    ["pricing", "0:free"],
    ["hardware", "esp32"]
  ],
  "content": "{\"node_pubkey\":\"<pubkey>\",\"models\":[],\"quantizations\":[],\"vram_mb\":0,\"ram_mb\":64,\"price_msats_per_1k_tokens\":0,\"status\":\"online\",\"updated_at\":1766300000,\"service_types\":[\"iot-sensor\"],\"mode\":\"free\",\"pricing\":{\"amount_msats\":0,\"unit\":\"free\"},\"hardware_class\":\"esp32\"}",
  "id": "<sha256-canonical-event-id>",
  "sig": "<schnorr-signature>"
}
```

Paid sensor example tags: `["mode","paid"]`, `["pricing","75:per_request"]`, `["hardware","esp32"]`.
Supported pricing units: `per_1k_tokens`, `per_request`, `per_sec`, `free` (`amount_msats = 0`).

## 2. Job Request — `kind: 5000` (general NIP-90 / DVM)

```json
{
  "kind": 5000,
  "pubkey": "<client-hex-pubkey>",
  "tags": [
    ["i", "read temperature", "text"],
    ["service", "iot-sensor"],
    ["bid", "0", "msats"],
    ["param", "device", "esp32-greenhouse"],
    ["param", "metric", "temperature"],
    ["p", "<device-hex-pubkey>"]
  ],
  "content": ""
}
```

- `["service","iot-sensor"]` selects the IoT bridge/service.
- `["bid",<amount>,"msats"]` is the maximum offer (`0` for free jobs; paid requests must meet the advertised price).
- Arbitrary `["param", key, value]` tags carry `device`, `metric`, and optional GPIO/channel selectors.
- Legacy AI jobs use `kind: 5050`; generalized tasks use `kind: 5000`.

## 3. Job Result — `kind: 6000` (general NIP-90 / DVM)

```json
{
  "kind": 6000,
  "pubkey": "<device-hex-pubkey>",
  "tags": [
    ["e", "<request-event-id>"],
    ["p", "<client-hex-pubkey>"],
    ["payment", "bolt11", "lnbcrt750n1..."]
  ],
  "content": "{\"device_id\":\"esp32-greenhouse\",\"metric\":\"temperature\",\"value\":22.50,\"unit\":\"celsius\",\"ts_ms\":1000}"
}
```

- Free sensors omit `["payment", ...]` and settle with `0 msat` + optional NIP-32 reputation credit/zaps.
- Paid sensors attach `["payment","bolt11","<invoice>"]` (or `["payment","cashu","<token>"]`). Clients settle the invoice; the provider verifies payment via NWC/LNbits (`T-14.4`).
- Encrypted requests use NIP-44 (`["encrypted","nip44"]` + `["x25519",...]`); plaintext JSON is sufficient for public telemetry sensors.

## 4. Edge Gateway Bridge Mode (`bitos-ai worker --role bridge`)

Raspberry Pi / edge gateways can bridge local Serial, MQTT, or HTTP sensors instead of running Nostr on the MCU:

```bash
bitos-ai worker --role bridge \
  --bridge-device-id esp32-greenhouse \
  --bridge-metric temperature --bridge-unit celsius \
  --bridge-transport http --bridge-endpoint http://127.0.0.1:8081/sensor \
  --bridge-mode free --relays wss://relay.example
```

- `--bridge-transport simulated|serial|mqtt|http` (non-simulated transports require `--bridge-endpoint`).
- `--bridge-mode free|paid|pool` with `--bridge-price-msats` for paid per-request pricing.
- The bridge advertises `kind: 31990` (`service: iot-sensor`, `hardware: esp32`), exposes a generalized `WorkerProfile`, answers `kind: 5000` requests with signed `kind: 6000` results, and completes free or Lightning-paid settlement.
- Sensor access is abstracted by `IotSensorSource` in `crates/bitos-ai-net/src/marketplace/iot_bridge.rs`; `SimulatedEsp32Sensor` is deterministic for offline tests and demos.

## 5. Verification Matrix

| Path | Test |
| --- | --- |
| Simulated ESP32 advertises `service: iot-sensor` (`kind: 31990`) | `marketplace::iot_bridge::tests::simulated_esp32_advertises_answers_kind5000_and_settles_free_or_paid` |
| Answers `kind: 5000` with `kind: 6000` (free + BOLT11 paid) | same test |
| Free and Lightning-paid settlement confirmation | same test + `paid_bridge_requires_bid_and_confirms_lightning_payment` |
| CLI `worker --role bridge` flag validation | `cmd_worker::worker_impl::tests::bridge_role_is_valid_and_builds_iot_device` |
