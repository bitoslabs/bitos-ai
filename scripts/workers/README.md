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
  - `ocr`: `lang` (comma list of `lo,th,en`), `format` (`markdown|json|text`)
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
# Prefer the environment variable so the secret never appears in argv/ps or history.
export BITOS_AI_NOSTR_NSEC=...   # e.g. loaded from a secret manager; never echo/log it

# Publish a signed kind: 31990 advertisement and exit
python3 scripts/workers/ocr_worker.py --advertise \
  --relay ws://192.168.2.9:8080

# Run the full worker loop: advertise, poll kind: 5000, publish kind: 7000/6000
python3 scripts/workers/scrape_worker.py --serve \
  --relay ws://192.168.2.9:8080 --allow-host example.org
```

Without `--nsec`/`BITOS_AI_NOSTR_NSEC` or `--relay`/`BITOS_AI_NOSTR_RELAYS`
the scripts keep emitting unsigned event templates for the host `bitos-ai`
node or tests to sign and publish.

## Live backend verification & hardware runbook (T-17.6)

Use this checklist to verify each optional sidecar against a local Nostr relay,
a running `bitos-ai blossom` server, and the real external backend binary.
Nothing in this section adds dependencies to Rust crates or edge builds: all
OCR/audio/scraping/image-generation toolchains live only on sidecar hosts.

### Prerequisites

- Python 3.9+ (stdlib only; no `pip install` required for `--self-test`, the
  smoke script, or the `stub` OCR backend).
- A local `bitos-ai` binary with the default `http` feature (for `blossom`):

  ```bash
  cargo build -p bitos-ai-cli        # or: make build
  # Terminal A — BUD-01 server on the default bind/port
  ./target/debug/bitos-ai blossom --bind 127.0.0.1:9095 --data-dir data/blossom
  # Equivalent Makefile shortcut: make blossom (BLOSSOM_BIND/BLOSSOM_DIR)
  ```

- A local Nostr relay reachable over WebSocket, e.g.
  `ws://192.168.2.9:8080`. `scripts/workers/nostr_common.py` connects over
  `ws://`/`wss://` and implements BIP-340 signing in stdlib.
- Sidecars default to different Blossom URLs: `ocr_worker.py` and
  `image_gen_worker.py` read `BITOS_BLOSSOM_URL` (fallback
  `http://127.0.0.1:3000`), `transcribe_worker.py` defaults to
  `http://localhost:3000`, and the smoke script defaults to
  `http://127.0.0.1:9095`. Always pass the explicit URL when testing against
  `bitos-ai blossom` on `:9095`:

  ```bash
  export BITOS_BLOSSOM_URL=http://127.0.0.1:9095
  ```

  Flags are `--blossom-url` for OCR/transcribe and `--blossom` for image-gen.
- Provider key (only needed to sign/publish to a relay): set
  `BITOS_AI_NOSTR_NSEC` in the environment (or `BITOS_NOSTR_NSEC`). Never pass
  `--nsec` on shared shells (argv is visible in `ps` and shell history) and
  never log the value. Without a key the workers emit unsigned templates.

### One-command live smoke check

Run all four offline self-tests, verify `bitos-ai blossom` health plus a
SHA-256-checked upload/fetch round-trip, and verify relay WebSocket
reachability:

```bash
scripts/workers/smoke_live.sh \
  --blossom http://127.0.0.1:9095 \
  --relay ws://192.168.2.9:8080

# Or via environment
BITOS_BLOSSOM_URL=http://127.0.0.1:9095 \
BITOS_AI_NOSTR_RELAYS=ws://192.168.2.9:8080 \
  scripts/workers/smoke_live.sh

# Blossom + offline self-tests only (no relay)
scripts/workers/smoke_live.sh --blossom http://127.0.0.1:9095 --skip-relay
```

The script exits non-zero with a clear `error:` line when Python, a worker
script, the Blossom URL/relay URL, the server, or a self-test is missing. It
never reads an `nsec`. Expected success output:

```text
==> [1/3] Offline sidecar self-tests
-- ocr_worker.py --self-test
nostr_common self-test OK: BIP-340 sign/verify, NIP-01 event id/sig, nsec decode
OCR worker self-test OK: params, Blossom SHA-256, kind 31990, kind 5000 -> verified kind 6000 artifact
-- transcribe_worker.py --self-test
transcribe_worker self-test OK
-- scrape_worker.py --self-test
self-test passed: 23 blocked IPs, 24 rejected URLs, SSRF guard validated before fetch, HTML cleaning ok
-- image_gen_worker.py --self-test
self-test OK: kind 31990 advertises service_types=[image-gen] ...
==> [2/3] Blossom health + SHA-256 upload/fetch round-trip (http://127.0.0.1:9095)
blossom health OK: service=bitos-ai-blossom status=ok
blossom round-trip OK: sha256=<64-hex> bytes=<n>
==> [3/3] Nostr relay WebSocket reachability (ws://192.168.2.9:8080)
relay reachable: ws://192.168.2.9:8080
live smoke OK
```

Each sidecar also runs its individual offline check:

```bash
python3 scripts/workers/ocr_worker.py --self-test
python3 scripts/workers/transcribe_worker.py --self-test
python3 scripts/workers/scrape_worker.py --self-test
python3 scripts/workers/image_gen_worker.py --self-test
```

### Blossom upload/fetch round-trip (`bitos-ai blossom`)

Endpoints implemented by `crates/bitos-ai-api/src/blossom.rs`:

- `GET /health` → `{"status":"ok","service":"bitos-ai-blossom",...}`
- `PUT /upload` with raw body, `Content-Type`, and optional `X-SHA-256`.
  The header, when present, must equal `sha256(body)` or the server returns
  `400`; uploads are capped by `--max-upload-bytes` (default 64 MiB); response
  is `201` for a new blob / `200` for an existing blob plus a JSON descriptor
  `{url, sha256, size, uploaded, mime_type}`.
- `GET /{sha256}` (raw bytes), `HEAD /{sha256}`, `DELETE /{sha256}`
  (`--read-only` rejects uploads/deletes while serving existing blobs).

Manual check (use `sha256sum` instead of `shasum` on Linux):

```bash
printf 'bitos-blossom-smoke\n' > /tmp/bitos-blossom-smoke
SHA=$(shasum -a 256 /tmp/bitos-blossom-smoke | awk '{print $1}')
curl -fsS -X PUT --data-binary @/tmp/bitos-blossom-smoke \
  -H 'Content-Type: text/plain' -H "X-SHA-256: $SHA" \
  http://127.0.0.1:9095/upload
curl -fsS "http://127.0.0.1:9095/$SHA" | shasum -a 256
# Both output digests must equal $SHA.
```

Sidecars verify the downloaded blob hash before processing (OCR image,
transcribe audio/artifact, image-gen output) and all three Blossom-uploading
sidecars use `PUT /upload` (scrape returns bounded text/JSON with its hash in
`x`). `scripts/workers/smoke_live.sh` performs the same round-trip
automatically and deletes its temporary smoke blob.

### OCR — `ocr_worker.py` (Tesseract / PaddleOCR)

External backend prerequisites (sidecar host only; optional):

- Tesseract CLI with Lao, Thai, and English packs:
  - macOS: `brew install tesseract tesseract-lang`
  - Debian/Ubuntu: `sudo apt-get install tesseract-ocr tesseract-ocr-lao tesseract-ocr-tha tesseract-ocr-eng`
  - Verify: `command -v tesseract && tesseract --version && tesseract --list-langs | grep -E '^(lao|tha|eng)$'`
- PaddleOCR (only if using `--backend paddleocr`):
  `python3 -m pip install paddleocr paddlepaddle` (Python/CPU/GPU wheels
  vary by platform; never install on edge/core build hosts unless serving OCR).

OCR request language tokens are `lo`, `th`, `en` (mapped internally to
`lao`, `tha`, `eng` for Tesseract); `format` is `markdown`, `json`, or `text`.
`--backend` choices are `stub`, `tesseract` (default), `paddleocr`.

Checklist:

```bash
# 1. Offline contract + Blossom mock + hash check
python3 scripts/workers/ocr_worker.py --self-test

# 2. Live Blossom + stub backend (no OCR binary required): upload sample.png first
BLOB_SHA=$(python3 - <<'PY'
import hashlib, json, sys, urllib.request
payload = open("sample.png", "rb").read()
base = "http://127.0.0.1:9095"
digest = hashlib.sha256(payload).hexdigest()
req = urllib.request.Request(
    f"{base}/upload", data=payload, method="PUT",
    headers={"Content-Type": "image/png", "X-SHA-256": digest},
)
with urllib.request.urlopen(req, timeout=10) as response:
    descriptor = json.loads(response.read())
assert descriptor["sha256"] == digest
print(digest)
PY
)
cat > /tmp/bitos-ocr-request.json <<EOF
{"id":"ocr-live-1","pubkey":"client-pubkey","kind":5000,"tags":[
  ["service","ocr"],["x","${BLOB_SHA}"],
  ["param","lang","en"],["param","format","json"]
]}
EOF
python3 scripts/workers/ocr_worker.py --backend stub \
  --blossom-url http://127.0.0.1:9095 \
  --request-file /tmp/bitos-ocr-request.json --pretty

# 3. Real Tesseract backend against the same request file
python3 scripts/workers/ocr_worker.py --backend tesseract \
  --blossom-url http://127.0.0.1:9095 \
  --request-file /tmp/bitos-ocr-request.json --pretty

# 4. Real PaddleOCR backend (requires the pip install above)
python3 scripts/workers/ocr_worker.py --backend paddleocr \
  --blossom-url http://127.0.0.1:9095 \
  --request-file /tmp/bitos-ocr-request.json --pretty

# 5. Serve over Nostr relay (BITOS_AI_NOSTR_NSEC exported in env)
python3 scripts/workers/ocr_worker.py --serve \
  --relay ws://192.168.2.9:8080 \
  --backend tesseract --blossom-url http://127.0.0.1:9095
```

Expect a `kind: 6000` result event whose content is the OCR result JSON and
whose `x` tag is the Blossom SHA-256 of that JSON artifact. `GET
$BITOS_BLOSSOM_URL/<x>` must return bytes with that SHA-256. For Tesseract,
the worker invokes `tesseract <tmp.png> stdout -l <lao+tha+eng>` and the same
command with `tsv`; missing binary/language packs return a clear error and
suggest `--backend stub`.

### Transcribe — `transcribe_worker.py` (whisper.cpp)

Prerequisites (sidecar host):

- `whisper.cpp` binary resolved from `--whisper-bin`, otherwise `whisper-cli`
  then `whisper.cpp` on `PATH` (the worker passes `-m <model> -f <audio.wav>
  -l <lang> -oj -of <prefix>` and reads `<prefix>.json`).
- A GGML model path passed as `--model` or via `WHISPER_MODEL` (e.g.
  `ggml-base.bin`).
- Input blob must be WAV audio bytes (uploaded via Blossom and written to
  `audio.wav`; no transcoding is performed).

```bash
python3 scripts/workers/transcribe_worker.py --self-test

# Upload a WAV to Blossom first and capture its SHA-256 (AUDIO_SHA).
AUDIO_SHA=$(python3 - <<'PY'
import hashlib, json, urllib.request
payload = open("sample.wav", "rb").read()
base = "http://127.0.0.1:9095"
digest = hashlib.sha256(payload).hexdigest()
req = urllib.request.Request(
    f"{base}/upload", data=payload, method="PUT",
    headers={"Content-Type": "audio/wav", "X-SHA-256": digest},
)
with urllib.request.urlopen(req, timeout=10) as response:
    assert json.loads(response.read())["sha256"] == digest
print(digest)
PY
)

python3 scripts/workers/transcribe_worker.py \
  --blossom-url http://127.0.0.1:9095 \
  --audio-sha256 "$AUDIO_SHA" \
  --lang th --format srt \
  --unit per_sec --amount-msats 2000 \
  --whisper-bin /path/to/whisper-cli \
  --model /path/to/ggml-base.bin

# Serve over Nostr (pricing unit advertised 2000:per_sec)
python3 scripts/workers/transcribe_worker.py --serve \
  --relay ws://192.168.2.9:8080 \
  --blossom-url http://127.0.0.1:9095 \
  --whisper-bin /path/to/whisper-cli \
  --model /path/to/ggml-base.bin \
  --unit per_sec --amount-msats 2000
```

Expected single-shot output is JSON with `processing`/`partial` `kind: 7000`
events and a `result` `kind: 6000` event. The result `x` tag points to the
uploaded JSON transcript artifact (`GET /<x>` and verify SHA-256); pricing is
`ceil(amount_msats * duration_ms / 1000)` for `per_sec`, flat for
`per_request`, or `0` for `free`. A request `unit` param, when present, must
match the advertised `--unit`. Note `--blossom-url` defaults to
`http://localhost:3000`, so pass `:9095` explicitly for local `bitos-ai
blossom`.

### Scrape — `scrape_worker.py` (live HTTP + allowlist)

No external binary; it uses stdlib HTTP with the mandatory SSRF guard.
`--allow-host` accepts exact hosts or `*.domain` patterns (repeatable); when
present, every target host must match. `--deny-host` rejects matching hosts.
These lists never disable the guard: loopback/private/RFC1918/CGNAT/
link-local/metadata (`169.254.169.254`), documentation, multicast, reserved,
and IPv4-mapped variants are always blocked before any request, redirects are
revalidated and capped, and `ssrf_guard` params may only be `strict`/`true`/`1`
(empty/absent). Use a public host for live tests (e.g. `example.org`).

```bash
python3 scripts/workers/scrape_worker.py --self-test

# Live fetch restricted to an explicit allowlist (requires outbound network)
python3 scripts/workers/scrape_worker.py \
  --url https://example.org/ --format markdown \
  --allow-host example.org \
  --timeout 10 --max-bytes 2000000 --max-redirects 3

# Expected rejection: allowlist never unblocks loopback/private targets
python3 scripts/workers/scrape_worker.py \
  --url http://127.0.0.1:8080/ --allow-host 127.0.0.1

# Serve over Nostr with a strict allowlist
python3 scripts/workers/scrape_worker.py --serve \
  --relay ws://192.168.2.9:8080 --allow-host example.org
```

Single-shot output is JSON `{url, format, sha256, bytes, content}`; in the
Nostr result, `x` is the SHA-256 of the content bytes and `m` is
`text/markdown` or `application/json`. `--format` accepts `markdown`, `md`, or
`json`. For production also apply OS/container egress sandboxing; the Python
guard is not a substitute for network isolation.

### Image generation — `image_gen_worker.py` (sd.cpp / ComfyUI / Flux)

`--backend` selects the argument convention and `--command` overrides the
executable (split with `shlex.split`):

| `--backend` | Default executable | Arguments passed to backend |
| :--- | :--- | :--- |
| `sd-cpp` | `sd` | `-p <prompt> [-n <negative>] -W <w> -H <h> -s <seed> -o <out> [--steps <n>]` |
| `comfyui` | `comfyui-bridge` | `--prompt <p> --width <w> --height <h> --seed <s> --format <fmt> --output <out> [--negative-prompt <n>] [--steps <n>]` |
| `flux` | `flux-bridge` | same bridge flags as `comfyui` |

The backend must write the encoded image to `<out>` (`.png` or `.webp` per
`--format`). Verify the executable exists first, e.g. `command -v sd` or pass
`--command "/path/to/sd"` / `--command "python3 bridge.py"`. A missing binary
fails with `backend command not found`; a missing output fails with `backend
did not produce output file`.

```bash
python3 scripts/workers/image_gen_worker.py --self-test

# sd.cpp single-shot -> uploads verified PNG to Blossom
python3 scripts/workers/image_gen_worker.py --backend sd-cpp \
  --command /path/to/sd --blossom http://127.0.0.1:9095 \
  --prompt "a red fox in snow" --negative-prompt "blurry" \
  --size 1024x1024 --seed 42 --format png --steps 20 --timeout 300

# ComfyUI bridge single-shot
python3 scripts/workers/image_gen_worker.py --backend comfyui \
  --command "python3 /path/to/comfyui_bridge.py" \
  --blossom http://127.0.0.1:9095 \
  --prompt "a red fox in snow" --size 512x768 --format webp --steps 20

# Flux bridge single-shot
python3 scripts/workers/image_gen_worker.py --backend flux \
  --command "python3 /path/to/flux_bridge.py" \
  --blossom http://127.0.0.1:9095 \
  --prompt "a red fox in snow" --size 512x768 --format png

# Request-event template path (prints result_event + Blossom descriptor)
python3 scripts/workers/image_gen_worker.py --backend sd-cpp \
  --command /path/to/sd --blossom http://127.0.0.1:9095 \
  --request-json /tmp/bitos-image-request.json

# Print an unsigned kind: 31990 capability event template (signed/published
# when a relay/key is configured)
python3 scripts/workers/image_gen_worker.py --print-capability

# Serve over Nostr
python3 scripts/workers/image_gen_worker.py --serve \
  --relay ws://192.168.2.9:8080 \
  --backend sd-cpp --command /path/to/sd \
  --blossom http://127.0.0.1:9095
```

For `--request-json`, use an event with a non-empty `id`, `kind: 5000`,
`tags` including `["service","image-gen"]`, `["i","<prompt>","text"]`, and
optional `["param", ...]` entries: `negative_prompt`, `size` (`WIDTHxHEIGHT`,
1..8192 per side), `seed` (unsigned 64-bit), `format` (`png|webp`), `steps`
(positive). `--print-capability` prints a `kind: 31990` event template (signed
when a relay/`--nsec`/env key is supplied); it does not accept `--pretty` and
emits compact JSON.

The single-shot output JSON contains `sha256`, `format`, `width`, `height`,
`seed`, and `blossom` descriptor; with `--request-json` it also includes
`result_event`. Fetch `GET $BITOS_BLOSSOM_URL/<sha256>` and confirm the
downloaded bytes hash to the reported SHA-256 before using the image.

### Security and edge-build notes

- **Never pass/log `nsec`:** prefer `BITOS_AI_NOSTR_NSEC` (or
  `BITOS_NOSTR_NSEC`) loaded from a secret manager; avoid `--nsec` in shared
  shells/CI logs. `nostr_common.py` never prints key material and
  `kind: 31990`/`6000` events are emitted unsigned when no key is supplied.
- **Keep payloads Blossom-referenced:** OCR images and JSON artifacts,
  transcribe audio and transcript JSON artifacts, and image-gen encoded images
  travel through Blossom and are referenced by `x`/`input_sha256` (hashes are
  verified on upload descriptor and on download). Scrape results are bounded
  text/JSON whose content hash is carried in `x`; do not put large blobs in
  relay events.
- **Never log decrypted private prompts** or API keys; private/NIP-44 jobs are
  handled by the host node, and sidecars must not add debug logging of request
  contents.
- **Edge builds stay lightweight:** these Python sidecars and optional
  toolchains are external to the Rust workspace. Do not add them as Cargo
  dependencies of `bitos-ai-core`, `bitos-ai-net`, or the Raspberry Pi edge
  command (`--no-default-features --features "cpu,simd,q8,q4,lan-mdns,nostr,idle-guard"`).

### Hardware / environment limitations

- `--self-test` and the smoke script require only Python 3.9+, a relay URL,
  and a running `bitos-ai blossom`. External binaries (Tesseract/PaddleOCR,
  `whisper-cli` + model, `sd`/bridges) are **not** installed by these checks;
  a missing backend fails clearly at execution time. Without outbound network,
  skip the scrape live fetch (self-test and SSRF negative checks still run).
- Relay publish/worker loops require a reachable `ws://`/`wss://` relay and
  (for signed advertisements/results) a provider key in the environment.
- `bitos-ai blossom` must be built with its default `http` feature; on a
  `--no-default-features` edge build `bitos-ai blossom` exits with a clear
  `requires the http Cargo feature` error rather than silently binding.

## Rust contract tests

The authoritative wire types, reference in-process workers, and security tests
live in `crates/bitos-ai-net/src/services/`:

```bash
cargo test -p bitos-ai-net services::
```
