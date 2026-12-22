# BitOS Service Worker Sidecars (EPIC-16)

Lightweight reference sidecars for multimodal and general marketplace services.
They exchange **Nostr NIP-90** events (`kind: 31990` capability advertisements,
`kind: 5000` requests, `kind: 7000` progress feedback, `kind: 6000` results) and
keep large payloads out of relays by referencing **Blossom (BUD-01)** blobs by
their SHA-256 hash.

Keeping these workers external preserves dependency-free Raspberry Pi / edge
builds of the native Rust binaries (`bitos-ai-core` never depends on OCR,
audio, scraping, or image-generation toolchains).

## Wire contract

### Capability advertisement — `kind: 31990`

Signed by the provider key, `d = "bitos-ai-node"`, content is a
`NodeCapability` JSON document with:
- `service_types: ["ocr" | "transcribe" | "scrape" | "image-gen"]`
- `mode: "paid" | "free" | "pool"`
- `pricing: { "amount_msats": <u64>, "unit": "per_request" | "per_sec" | "per_1k_tokens" | "free" }`
- `hardware_class` (e.g. `"cpu-x86"` for OCR/transcribe/scrape, `"gpu-cuda"` for image-gen)
- `x25519_pubkey_hex` for optional NIP-44 E2EE

Event tags include `["service", <name>]`, `["mode", <mode>]`,
`["pricing", "<amount_msats>:<unit>"]`, `["hardware", <class>]`.

### Job request — `kind: 5000`

- `["i", <inline payload>, "text"]` — prompt text or URL for `scrape`
- `["service", <service>]`
- `["x", <64-hex input Blossom SHA-256>]` for Blossom inputs (`ocr` image,
  `transcribe` audio, `file-transform` document); `param input_sha256` is also
  accepted
- `["bid", <msats>, "msats"]` — `0` for free/community jobs
- `["param", <key>, <value>]` — service-specific parameters:
  - `ocr`: `lang` (comma list of `lo,th,en`), `format` (`markdown|json`)
  - `transcribe`: `lang`, `format` (`srt|txt|json`), `unit` (`per_sec|per_request`)
  - `scrape`: `format` (`markdown|json`), `ssrf_guard` (`strict`)
  - `image-gen`: `negative_prompt`, `size` (`WxH`), `seed`, `format` (`png|webp`), `steps`
  - `file-transform`: `from`, `to`, `chunk_size`, `clean`
  - `embedding`: `model`, `pooling` (`mean|last_token`), `normalize` (`true|false`)
- Optional `split: true` for `file-transform` swarm jobs.

### Progress — `kind: 7000`

`["status", "processing" | "partial"]`, `["e", <request id>]`,
`["p", <client pubkey>]`, content = partial text/segments.

### Result — `kind: 6000`

- `["e", <request id>]`, `["p", <client pubkey>]`
- `["service", <service>]`
- `["x", <64-hex output Blossom SHA-256>]` — verified against uploaded bytes
- `["m", <mime type>]`
- `["amount", <cost_msats>, "msats"]` when priced
- content = inline output (Markdown/JSON/SRT/etc.)

Providers MUST verify every Blossom blob hash (`sha256(bytes) == reference`)
before and after transfer, and must never log secrets or decrypted prompts.

## Sidecars

| Script | Service | Default pricing | External backend (optional) |
| :--- | :--- | :--- | :--- |
| `ocr_worker.py` | `ocr` | `per_request` | Tesseract / PaddleOCR |
| `transcribe_worker.py` | `transcribe` | `per_sec` | `whisper.cpp` |
| `scrape_worker.py` | `scrape` | `per_request` | stdlib HTTP fetcher with strict SSRF guard |
| `image_gen_worker.py` | `image-gen` | `per_request` | `sd.cpp` / ComfyUI / Flux bridge |

Each script supports `--self-test` using only the Python standard library so the
wire contract, hash verification, SSRF guard, and pricing math can be validated
offline:

```bash
python3 scripts/workers/ocr_worker.py --self-test
python3 scripts/workers/transcribe_worker.py --self-test
python3 scripts/workers/scrape_worker.py --self-test
python3 scripts/workers/image_gen_worker.py --self-test
```

### Standalone Nostr signing & relay publishing

`scripts/workers/nostr_common.py` implements stdlib-only BIP-340 Schnorr
signing over secp256k1, NIP-01 event IDs, NIP-19 `nsec` decoding, and a minimal
`ws://`/`wss://` relay WebSocket client — no third-party packages required.

Every sidecar accepts `--relay <url>` (repeatable or
`BITOS_AI_NOSTR_RELAYS`), `--nsec <nsec|hex>` (`BITOS_AI_NOSTR_NSEC`, never
logged), `--max-events N`, and `--serve`:

```bash
# Publish a signed kind: 31990 advertisement and exit
python3 scripts/workers/ocr_worker.py --advertise \
  --relay ws://192.168.2.9:8080 --nsec "$BITOS_AI_NOSTR_NSEC"

# Run the full worker loop: advertise, poll kind: 5000, publish kind: 7000/6000
python3 scripts/workers/scrape_worker.py --serve \
  --relay ws://192.168.2.9:8080 --nsec "$BITOS_AI_NOSTR_NSEC" \
  --allow-host example.org
```

Without `--nsec`/`--relay` the scripts keep emitting unsigned event templates
for the host `bitos-ai` node or tests to sign and publish.

## Rust contract tests

The authoritative wire types, reference in-process workers, and security tests
live in `crates/bitos-ai-net/src/services/`:

```bash
cargo test -p bitos-ai-net services::
```
