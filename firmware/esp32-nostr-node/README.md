# ESP32 / Microcontroller Nostr Node (`firmware/esp32-nostr-node`)

Reference folder for ultra-lightweight microcontroller clients (ESP32 / C++ / MicroPython / Rust `no_std`) that join the **BitOS Decentralized Compute & IoT Marketplace** (`EPIC-14`, `T-14.6`).

## Integration Modes

1. **Direct Minimal Nostr Client:** Speaks JSON Nostr events (`kind: 31990` Service Advertisement, `kind: 5000` Job Request, `kind: 6000` Job Result) directly to a LAN or public Nostr relay.
2. **Raspberry Pi Edge Gateway Bridge:** Connects via Serial, MQTT, or local HTTP to a Raspberry Pi running `bitos-ai worker`, which bridges sensor/actuator requests onto Nostr + Lightning/Free settlement.

See [`docs/NOSTR_INTERNET_AI.md`](../../docs/NOSTR_INTERNET_AI.md) (Section 6) for the unified event schema.
