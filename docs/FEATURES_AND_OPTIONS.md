# System Features, CLI Commands & Configuration Reference — BitOS Intelligence

Developer reference for all **Cargo Feature Flags**, **CLI Commands & Options**, **Configuration Schema**, and **Runtime Modes** in `bitos-ai`.

---

## 1. Cargo Feature Flags (Compile-Time Options)

| Feature Flag | Crate(s) | Default | Description |
| :--- | :--- | :--- | :--- |
| `cpu` | `bitos-ai-backend` | Yes | Pure Rust CPU backend with `rayon` multi-threading |
| `simd` | `bitos-ai-backend` | No | Hardware SIMD acceleration (ARM NEON / x86 AVX2) |
| `metal` | `bitos-ai-backend` | No | Apple Silicon GPU backend (macOS Metal shaders) |
| `cuda` | `bitos-ai-backend` | No | CUDA device backend (`CudaBackend`; deterministic host fallback when no driver) |
| `wgpu` | `bitos-ai-backend` | No | Cross-platform GPU compute (`wgpu` + WGSL kernels: Metal / Vulkan / DX12) |
| `candle` | `bitos-ai-backend` | No | Optional Candle optimized backend adapter (ADR-002) |
| `burn` | `bitos-ai-backend` | No | Optional Burn optimized backend adapter (ADR-002) |
| `q8` | `bitos-ai-quant` | Yes | INT8 (`Q8_0`) quantization and kernels |
| `q4` | `bitos-ai-quant` | Yes | INT4 quantization: `Q4_0` (32-weight blocks) and `Q4_K` (256-weight GGUF super-blocks with 6-bit scales/mins: `d`, `dmin`, 12 packed scale bytes, 128 qs bytes = 144 B) |
| `http` | `bitos-ai-api` | Yes | OpenAI-compatible HTTP/SSE server (`axum`) |
| `ws` | `bitos-ai-api` | Yes | Bidirectional WebSocket streaming |
| `nostr` | `bitos-ai-net` | Yes | Nostr NIP-01, NIP-44, NIP-90 DVM, Discovery, Blossom (HTTP/HTTPS via rustls) |
| `nostr-ws` | `bitos-ai-net` | Yes | Blocking WebSocket `ws://`/`wss://` relay transport (`tungstenite` + rustls) for live relays |
| `nostr-payments` | `bitos-ai-net` | No | NIP-57 Lightning Zaps & NIP-60/61 Cashu Ecash |
| `p2p-quic` | `bitos-ai-net` | No | Real QUIC P2P data plane (`quinn` + rustls TLS 1.3, `QuicP2pTransport` framed tensor streams), cluster certificate generation (`p2p::cert`, `rcgen`), + worker ticket advertising for Pipeline, DiLoCo & failover |
| `lan-mdns` | `bitos-ai-net` | Yes | Zero-config local LAN peer discovery (Raspberry Pi / home clusters) |
| `idle-guard` | `bitos-ai-net` | Yes | Host CPU/RAM/GPU/temp/battery monitor for idle-compute volunteers |
| `parquet` | `bitos-ai-data` | No | Apache Parquet text-column streaming reader (`PLAIN` and dictionary-encoded `PLAIN_DICTIONARY`/`RLE_DICTIONARY` `BYTE_ARRAY`; DataPageV1 and DataPageV2; UNCOMPRESSED, SNAPPY, or GZIP pages; flat required and OPTIONAL nullable columns via definition levels; auto-column selection in `data prepare`) |

### Example Builds

```bash
# Apple Silicon Mac (Metal + API + Nostr)
cargo build --release -p bitos-ai-cli --features "metal,http,ws,nostr"

# Raspberry Pi 4 / 5 (ARM64 static build with NEON SIMD + Quantization + LAN mDNS + Nostr)
cargo build --release -p bitos-ai-cli --target aarch64-unknown-linux-gnu --no-default-features --features "cpu,simd,q8,q4,lan-mdns,nostr,idle-guard"

# Full Distributed Cluster Node (CUDA + Candle + QUIC P2P + Nostr + Payments)
cargo build --release -p bitos-ai-cli --features "cuda,candle,http,ws,nostr,nostr-payments,p2p-quic"
```

---

## 2. CLI Commands & Options (`bitos-ai`)

| Command | Purpose | Key Options / Flags |
| :--- | :--- | :--- |
| `bitos-ai info` | Show hardware, enabled features, backend & model preset info | `--config <path>` |
| `bitos-ai tokenizer train` | Train a multilingual Byte-level BPE tokenizer | `--input <dir>`, `--vocab-size 32000`, `--output <file>` |
| `bitos-ai data prepare` | Clean, deduplicate, and shard text (`.txt`/code/JSONL/Parquet with `parquet` feature; V1/V2 pages, plain or dictionary-encoded, optional/nullable columns, UNCOMPRESSED/SNAPPY/GZIP) into checksummed `mmap` `.bin` files | `--input <src>` (file or dir; `.parquet` supports auto column preferring `text`/`content`/`document`/`body`, override via `BITOS_AI_PARQUET_COLUMN`), `--output <dir\|file.bin>`, `--tokenizer <file>`, `--lang en,th,lo`, `--dedup minhash\|off\|minhash:0.9` |
| `bitos-ai data nostr-sync` | Ingest public notes/articles from live WebSocket Nostr relays (WoT-filtered) into a `.bin` shard | `--relays <urls>`, `--wot-seed <npub>`, `--output <dir\|file.bin>` |
| `bitos-ai train` | Run Pre-training, SFT, DPO, local DiLoCo rounds, or LoRA adapter fine-tuning (pretrain/SFT); optionally save `.safetensors` weights and/or export a `.btla` LoRA adapter | `--stage pretrain\|sft\|dpo`, `--preset nano\|small\|base\|large`, `--data <dir\|shard.bin\|file.parquet>` (Parquet requires `parquet` feature; directories include `.parquet` files sorted; `BITOS_AI_PARQUET_COLUMN` optional), `--resume <ckpt>`, `--output <model.safetensors>`, `--max-steps`, `--lr`, `--lora-rank <r>`, `--lora-alpha <f32>` (default `2*rank`), `--adapter-out <adapter.btla>`, `--adapter-id <id>`, `--diloco`, `--diloco-inner-steps <n>` (default `--max-steps`), `--diloco-codec f32\|f16\|int8` (default `f16`), `--batch-size 1`, `--grad-accum-steps 1`, `--weight-decay 0.01`, `--grad-clip 1.0`, `--warmup-steps 0` |
| `bitos-ai lora publish\|list\|pull\|fetch` | Share `.btla` LoRA adapters via the Hub (Nostr kind `31995` manifests + Blossom) and download/verify community adapters | `publish`: `--input <adapter.btla>`, `--relays <csv>`, `--blossom <url>`, `--nsec <key>`, `--version`, `--license`, `--provenance`, `--languages`, `--tags`, `--manifest`; `list`: `--relays <csv>`, `[--blossom <url>]`, `--json`; `pull`: `--relays`, `--blossom`, `--id-or-hash <id\|id@version\|sha256>`, `--output <path.btla>`, `--manifest`; `fetch`: `--relays`, `--blossom`, `--output <dir>`, `--json` |
| `bitos-ai lora merge` | Merge two or more `.btla` LoRA adapters (local files or fetched from the Swarm) with Linear, TIES, or DARE; write dense delta safetensors or apply to a base model | `--input <a.btla,b.btla>` (repeatable/comma) OR `--relays <csv> --blossom <url>` (community swarm), `--method linear\|ties\|dare`, `--weights <csv>`, `--no-normalize`, `--density 0.2`, `--dropout 0.9`, `--seed 42`, `--base-model <model.safetensors>`, `--output <out.safetensors>`, `--delta-out <delta.safetensors>`, `--json` |
| `bitos-ai eval` | Run Perplexity, TH/EN/LO, Reasoning, Hallucination & throughput eval on `.safetensors` weights | `--model <model.safetensors>`, `--tokenizer <file>`, `--suite all\|ppl\|en\|th\|lo\|th-en\|reasoning\|hallucination` |
| `bitos-ai quantize` | Quantize safetensors weights to INT8 (`Q8_0`) or INT4 (`Q4_0`/`Q4_K`) `.btq` v2 artifacts (embeds model config metadata) loadable as models | `--input <model.safetensors>`, `--output <model.btq>`, `--method q8_0\|q4_0\|q4_k`; `Q4_0`/`Q8_0` require inner dim divisible by 32, `Q4_K` by 256 (unaligned/rank<2 tensors stay raw `F32`; `.btq` Q4_K tag `3` stores 144-byte super-blocks) |
| `bitos-ai chat` | Interactive streaming chat client in terminal | `--mode local\|remote\|nostr`, `--model <path>`, `--tokenizer <file>`, `--endpoint <url>`, `--relays <urls>`, `--npub <pubkey>`, `--temp 0.7`, `--top-p 0.9`, `--top-k 40`, `--min-p 0.05`, `--repetition-penalty 1.1`, `--max-tokens 256` (remote mode sends all sampling fields); local speculative decoding: `--draft-model <draft.safetensors>`, `--draft-k 4` (1..=16; uses temperature/seed and requires default `--top-p 0.9`, `--top-k 40`, `--min-p 0.05`, `--repetition-penalty 1.1`) |
| `bitos-ai serve` | Start OpenAI-compatible HTTP/HTTPS/SSE & WebSocket API server (native TLS via DNS/SNI-capable rustls listener; requests accept optional `top_k`, `min_p`, `repetition_penalty`, `max_completion_tokens` with precedence over `max_tokens`) | `--bind 0.0.0.0:8080`, `--model <path>`, `--tokenizer <file>`, `--api-key <key[,key2]>`, `--nip98-auth`, `--rate-limit-rpm 60`, `--request-timeout-secs 120`; HTTPS: `--tls-cert <leaf.pem|der[,ca.pem|der]>`, `--tls-key <pkcs8.pem|der>` (PEM bundles with multiple certs supported); concurrency: `--max-concurrent-requests <n>` (0 disables; 429 with `Retry-After` when saturated, `/health` bypass); WebSocket: `--enable-ws true|false` (`BITOS_AI_ENABLE_WS`, default true; disables `/ws/chat` route when false); speculative serving: `--draft-model <draft.safetensors|.btq>`, `--draft-k 4` (1..=16; requests limited to temperature/seed/max_tokens, non-default filters return 400); true token-level SSE for `/v1/chat/completions` and `/v1/completions` when `stream: true` (incremental content deltas, finish chunk, `[DONE]`; mid-stream errors emit an OpenAI error event); WebSocket `/ws/chat` also accepts extended sampling fields |
| `bitos-ai blossom` | Run a self-hosted BUD-01 Blossom content-addressed blob server (HTTP or HTTPS) for Hub/LoRA uploads/downloads | `--bind 127.0.0.1:9095`, `--data-dir data/blossom`, `--max-upload-bytes 67108864` (>0), `--read-only`, `--tls-cert <leaf.pem|der[,ca...]>`, `--tls-key <pkcs8.pem|der>`; endpoints `PUT /upload` (`X-SHA-256` verified, 201/200 JSON descriptor, 413 over cap), `GET`/`HEAD` `/ <sha256>`, `DELETE / <sha256>` (blocked read-only), atomic temp-file writes |
| `bitos-ai nostr dvm` | Run a Nostr NIP-90 AI provider node over live WebSocket relays (NIP-44 E2EE requests/results, PoW/Zap/Cashu gate) | `--relays <urls>`, `--nsec <key>`, `--model <path>`, `--tokenizer <file>`, `--require-nip44`, `--pow-bits 16`, `--price-msats 1000`, `--max-jobs`, `--poll-ms 250` |
| `bitos-ai worker` | Join a LAN (`mDNS`) or Internet (`Nostr`/QUIC) compute cluster with idle-guard pause/drain, capability heartbeats, peer discovery, and QUIC ticket advertisement | `--role auto\|inference\|trainer\|draft`, `--layers auto\|0..6`, `--cluster-npub <npub>`, `--relays <urls>`, `--lan-mdns`, `--idle-only`, `--max-cpu 50`, `--max-ram 2048`, `--max-temp 70`, `--pause-on-battery`, `--interval-ms 1000`, `--max-cycles`; QUIC (`p2p-quic` build): `--p2p-quic`, `--p2p-bind <addr>`, `--p2p-cert <der|pem[,der|pem]>`, `--p2p-key <der|pkcs8-pem>`, `--p2p-ca <der|pem[,der|pem]>`, `--p2p-server-name <name>`, `--p2p-bootstrap <ticket[,ticket]>` |
| `bitos-ai p2p keygen` | Generate a cluster CA plus node certificate chains and PKCS#8 keys (`0600`) for QUIC P2P workers and TLS chains for `serve` (requires `p2p-quic` build) | `--output <dir>`, `--nodes 1`, `--common-name localhost`, `--dns localhost`, `--ip 127.0.0.1`, `--days 3650`, `--ca-name`, `--format der\|pem` (default `der`), `--force`, `--json`; writes `ca_cert.{der|pem}`, `ca_key.{der|pem}`, `node_<i>_cert.{der|pem}`, `node_<i>_key.{der|pem}` |
| `bitos-ai p2p signal` | Publish a signed Nostr kind `21059` P2P ticket announcement (optional directed `p` target) | `--relays <csv>`, `--node-id <id>`, `--direct-addr <addr>`, `--relay-url <url>`, `--target <node_id>`, `--nsec <key>` (`BITOS_AI_NOSTR_NSEC`), `--json`; requires direct or relay endpoint |
| `bitos-ai p2p discover` | Poll and list P2P ticket signals from Nostr relays (broadcasts + aimed at target; newest per node) | `--relays <csv>`, `--target <node_id>`, `--json` |
| `bitos-ai agent` | Run AI Agent runtime with tool/function calling & memory | `--model <path>`, `--tokenizer <file>`, `--tools <list>`, `--mode local\|remote\|nostr`, `--relays <urls>`, `--task`, `--workspace`, `--memory`, `--max-steps`, `--max-tokens`, `--top-k 40`, `--min-p 0.05`, `--repetition-penalty 1.1` |
| `bitos-ai hub publish\|search\|pull\|verify` | Publish, search, pull, and SHA-256 verify community models, datasets, tokenizers, and LoRA adapters via Nostr kind `31995` manifests + Blossom (HTTP or HTTPS) | `publish`: `--relays`, `--blossom`, `--nsec`, `--kind model\|lora_adapter\|dataset\|tokenizer`, `--id`, `--version`, `--license`, `--provenance`, `--languages`, `--tags`, `--file <path>` (repeatable), `--manifest <out.json>`; `search`: `--relays`, `--kind`, `--id`, `--language`, `--license`, `--sha256`, `--tag`, `--json`; `pull`: `--relays`, `--blossom`, `--id-or-hash`, `--output <dir>`, `--manifest`; `verify`: `--relays`, `--blossom`, `--id-or-hash`, `--manifest` |
| `bitos-ai marketplace` | Interact with the Compute Marketplace HTTP API via the Rust SDK (workers, jobs, escrow deposit, tick) | common: `--endpoint <url>` (`BITOS_AI_ENDPOINT`, default `http://127.0.0.1:8080`), `--api-key <key>` (`BITOS_AI_API_KEY`, never printed), `--json`; `workers list\|register --profile <json>\|deregister --worker-id`; `jobs list\|submit --request <json> [--now-ms]\|complete --job-id --cost-msats --latency-ms --settlement-ref\|fail --job-id --reason [--latency-ms]\|cancel --job-id`; `deposit --owner-id --rail lightning\|cashu:<mint> --amount-msats [--now-ms]`; `tick --heartbeat-timeout-ms --escrow-timeout-ms [--now-ms]` |

> **Model formats:** `--model` paths for `chat`, `serve`, `eval`, `agent`, and `nostr dvm` accept `.safetensors` checkpoints or `.btq` v2 quantized artifacts (config metadata embedded). `.btq` loading decodes raw/`Q8_0`/`Q4_0`/`Q4_K` tensors back to CPU `F32` and constructs the `TransformerLM` (validated canonical weight names/shapes/finiteness); legacy v1 `.btq` files parse for inspection but need metadata to load as models. Quantized weights are dequantized into memory at load time; quantized matmul inference is not yet wired into `TransformerLM`.

---

## 3. Configuration Schema (`configs/default.toml`)

Every subcommand loads the TOML file selected by global `--config <path>` (or `BITOS_AI_CONFIG`, default `configs/default.toml`) at startup. Resolution precedence is:

1. Explicit CLI flag (e.g. `--lr 0.001`)
2. `BITOS_AI_*` environment variable
3. Value from the TOML config file
4. Built-in default

A missing config file at the implicit default path is ignored (built-in defaults are used); a missing or invalid file at an explicitly supplied path is an error. Unknown TOML keys and out-of-range/invalid enum values are rejected. Config values act as defaults for each command's matching flags (`train`: `[training]`, `[model].preset`, `[lora]`; `chat`/`agent`: `[inference]`, `[network.nostr].relays`; `serve`: `[network.server]`; `nostr dvm`: `[network.nostr]`; `worker`: `[worker]`, `[network.nostr].relays`; `data prepare`: `[data].languages`), while flags/env still override them. `bitos-ai info` reports whether the config was loaded and its resolved summary.

Schema:
- `[device]`: `backend` (`auto` | `cpu` | `metal` | `cuda` | `wgpu` | `candle` | `burn`), `threads`, `dtype`
- `[model]`: `preset`, `vocab_size`, `d_model`, `n_layers`, `n_heads`, `n_kv_heads`, `max_seq_len`, `rope_theta`, `tie_embeddings`
- `[lora]`: `enabled`, `rank`, `alpha`, `dropout`, `target_modules` (`train` defaults when `enabled`: `rank` → `--lora-rank`, `alpha` → `--lora-alpha`)
- `[data]`: `train_shards`, `val_shards`, `seq_packing`, `shuffle_seed`, `dedup_threshold`, `languages`
- `[training]`: `stage`, `batch_size`, `grad_accum_steps`, `learning_rate`, `min_lr`, `weight_decay`, `grad_clip`, `warmup_steps`, `max_steps`, `save_every_steps`, `eval_every_steps`, `checkpoint_dir` (`train` defaults: `stage` → `--stage`, `batch_size` → `--batch-size`, `grad_accum_steps` → `--grad-accum-steps`, `learning_rate` → `--lr`, `weight_decay` → `--weight-decay`, `grad_clip` → `--grad-clip`, `warmup_steps` → `--warmup-steps`, `max_steps` → `--max-steps`; Pretrain honors all, SFT honors warmup/weight-decay/grad-clip, DPO honors weight-decay/grad-clip, DiLoCo honors batch-size/weight-decay/grad-clip, LoRA honors warmup/weight-decay/grad-clip)
- `[inference]`: `quantization`, `temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty`, `max_new_tokens`, `speculative_draft_model` (`chat`/`agent` defaults: `temperature`/`top_p`/`max_new_tokens`/`top_k`/`min_p`/`repetition_penalty`; `speculative_draft_model` → `chat --draft-model` or `serve --draft-model` when non-empty)
- `[network.server]`: `http_bind`, `enable_ws`, `enable_nip98_auth`, `rate_limit_rpm`, `max_concurrent_requests` (`serve` defaults: `http_bind` → `--bind`, `enable_ws` → `--enable-ws`, `enable_nip98_auth` → `--nip98-auth`, `rate_limit_rpm` → `--rate-limit-rpm`, `max_concurrent_requests` → `--max-concurrent-requests`)
- `[network.nostr]`: `enabled`, `relays`, `nsec_env`, `dvm_kind_request`, `dvm_kind_result`, `dvm_kind_feedback`, `require_nip44_encryption`, `min_pow_bits`, `blossom_servers`, `wot_enabled`
- `[network.p2p]`: `enabled`, `quic_port`, `bootstrap_peers`, `pipeline_layer_range`, `diloco_inner_steps`, `activation_compression` (`worker` defaults: `enabled` → `--p2p-quic`, `quic_port` → default `--p2p-bind 0.0.0.0:<port>`, `bootstrap_peers` → `--p2p-bootstrap`; `train --diloco` defaults: `diloco_inner_steps` → `--diloco-inner-steps`, `activation_compression` (`none`/`fp16`/`int8`) → `--diloco-codec f32|f16|int8`)
- `[worker]`: `role`, `lan_mdns_discovery`, `idle_only`, `max_cpu_percent`, `max_ram_mb`, `max_temp_celsius`, `pause_on_battery`

---

### Marketplace HTTP API (`bitos-ai serve`)

The API server exposes the in-memory compute marketplace coordinator under the same Bearer / NIP-98 auth, rate-limit, and request-timeout middleware as the OpenAI endpoints (state is per server process):

| Method & Path | Purpose |
| :--- | :--- |
| `GET /v1/marketplace/workers` | List registered worker profiles |
| `POST /v1/marketplace/workers` | Register or update a worker profile |
| `DELETE /v1/marketplace/workers/{worker_id}` | Deregister a worker (`404` if unknown) |
| `GET /v1/marketplace/jobs` | List active job assignments and settlement history |
| `POST /v1/marketplace/jobs` | Budget-cap and escrow a job, schedule it to the best worker |
| `POST /v1/marketplace/jobs/{job_id}/complete` | Settle escrow for an active job (`settlement_ref` proof) |
| `POST /v1/marketplace/jobs/{job_id}/fail` | Fail an active job and refund its escrow |
| `POST /v1/marketplace/jobs/{job_id}/cancel` | Cancel an active job and refund its escrow |
| `POST /v1/marketplace/escrow/deposit` | Credit a requester balance on a Lightning/Cashu rail |
| `POST /v1/marketplace/tick` | Expire stale workers/heartbeats and refund overdue escrows |

Request bodies accept an optional `now_ms` logical timestamp on mutation endpoints for deterministic testing/time-travel; otherwise wall-clock milliseconds are used.

Typed clients cover the full endpoint set: the `bitos-ai marketplace` CLI, Rust SDK `ServerClient::marketplace_*`, TypeScript `BitosClient.marketplace*`, and Python `BitosClient.marketplace_*` (workers, jobs, escrow deposit, complete/fail/cancel, tick). All honor the client's configured base URL, Bearer API key, and HTTPS settings.

The OpenAI-compatible `/v1/chat/completions` and `/v1/completions` endpoints also accept extended optional sampling fields: `top_k` (0 disables), `min_p` (finite, `[0, 1)`), `repetition_penalty` (finite, `> 0`), and `max_completion_tokens` (takes precedence over `max_tokens`); invalid `min_p`/`repetition_penalty` return HTTP 400 `invalid_request_error`. When `stream: true`, both endpoints serve token-level SSE: chat sends a role chunk, incremental `delta.content` chunks, a finish-reason chunk, and `[DONE]`; `/v1/completions` emits legacy `text_completion` chunks with `text` deltas. Mid-stream errors emit an OpenAI error JSON event followed by `[DONE]`, and dropping the response cancels backend generation. Non-stream responses are unchanged. SDK clients (Rust `SamplingConfig`, TypeScript `ChatOptions`, Python keyword args) expose matching sampling options and send snake_case wire fields (`top_k`, `min_p`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`). The WebSocket `/ws/chat` `chat` frame accepts the same extended sampling fields (invalid `min_p`/`repetition_penalty` return an `error` frame). Rust (`WsChatClient`, feature `ws` on by default; `--no-default-features` omits it), TypeScript, and Python SDKs all provide streaming WebSocket chat clients with Bearer upgrade auth, URL normalization (`http(s)` → `ws(s)` + `/ws/chat`), delta callbacks, and `done`/`aborted`/`error` frame handling (Rust has native read timeouts; TS/Python use `timeoutMs`/`timeout`); token counts are 0 because WS `done` frames carry no usage.

---

## 4. Runtime Modes

1. **Standalone Local Mode:** 100% offline local inference, training, and chat.
2. **Server + Client Mode:** `bitos-ai serve` exposes OpenAI-compatible HTTP/SSE + WebSocket APIs.
3. **Nostr DVM & Marketplace Mode:** `bitos-ai nostr dvm` serves NIP-44 encrypted AI jobs on Nostr with optional Lightning Zaps / Cashu payments.
4. **Hybrid Speculative Mode:** Local `Nano` draft model on Raspberry Pi/laptop paired with a local target model via lossless speculative decoding (`chat --mode local --draft-model draft.safetensors --draft-k 4`; temperature/seed sampling with default `--top-p 0.9`). The speculative path trims prompts to the available context and streams UTF-8 deltas matching the target greedy output. `serve --draft-model` applies the same engine to OpenAI-compatible HTTP/SSE and WebSocket endpoints via `SpeculativeInferenceService` (`temperature`, `seed`, `max_tokens` only; non-default sampling filters are rejected with HTTP 400).
5. **Distributed Cluster Mode:** Multi-device LAN (`mDNS`) or Internet (`Nostr + QUIC (quinn/TLS 1.3) + Blossom`) clusters for Pipeline Parallelism, DiLoCo training, and volunteer idle-compute pools. Build with `p2p-quic` to use `QuicP2pTransport` (`QuicTransportConfig` cert/key/root DER, peer/ticket registration, framed tensor streams, failed-peer tracking), run `p2p keygen --output certs --nodes N` to create a shared cluster CA + node credentials, and run `worker --p2p-quic --p2p-cert node_1_cert.pem,ca_cert.pem --p2p-key node_1_key.pem --p2p-ca ca_cert.pem` (DER or PEM accepted) to bind a listener, register bootstrap tickets, and advertise the node ticket in its capability heartbeat. Nostr ticket signaling is available via `p2p::signaling` (`publish_p2p_signal` / `poll_p2p_signals`, kind `21059`, optional directed `p` target) and the `p2p signal` / `p2p discover` CLI commands.
6. **AI Agent Mode:** `bitos-ai agent` runs autonomous multi-step tool workflows on top of local or decentralized models. The sandboxed `web` tool performs allowlisted `http://` and `https://` GET fetches (TLS via rustls + webpki roots).
7. **Model & Dataset Hub Mode:** `bitos-ai hub` publishes artifact files to Blossom (`http://` or `https://` with rustls/webpki roots), indexes signed kind `31995` manifests on Nostr relays, and searches, pulls, and SHA-256-verifies community models, datasets, tokenizers, and LoRA adapters by ID, `id@version`, or file hash. Pull validates manifest filenames as single safe path components before writing anything. For private clusters, `bitos-ai blossom` serves a self-hosted BUD-01 Blossom endpoint (`PUT /upload`, `GET/HEAD/DELETE /{sha256}`) backed by an atomic content-addressed data directory with upload size limits, optional read-only mode, and optional TLS.

> **LoRA Swarm workflow:** `train --lora-rank <r> --adapter-out a.btla` exports adapters with module keys matching model safetensors names (`model.layers.{i}.self_attn.{q_proj,k_proj,v_proj,o_proj}.weight`) and effective scaling `alpha/rank`. Publish with `lora publish --input a.btla --relays ... --blossom ... --version ... --license ... --provenance ...`, discover with `lora list`, download with `lora pull`/`lora fetch`, and merge locally or directly from the swarm with `lora merge (--input a.btla,b.btla | --relays ... --blossom ...) --method linear|ties|dare --output merged.safetensors`; add `--base-model base.safetensors` to apply the dense delta to a model (and optionally `--delta-out` for the delta map).

> **HTTPS endpoints:** `bitos-ai serve --tls-cert leaf.pem,ca.pem --tls-key key.pem` (or DER equivalents) terminates native HTTPS (TLS 1.2/1.3 via tokio-rustls/ring) with the same security middleware; PEM `CERTIFICATE` bundles and PKCS#8 `PRIVATE KEY` blocks are auto-detected alongside raw DER (PKCS#1/SEC1 PEM keys are rejected with an `openssl pkcs8` conversion hint). `bitos-ai p2p keygen --output certs` generates DER CA/node certs usable for both HTTPS and QUIC clusters, and worker/P2P credential flags accept DER or PEM. Remote HTTP clients (`chat --mode remote`, `agent --mode remote`), the sandboxed agent `web` tool, the Rust SDK `ServerClient`, and `HttpBlossomTransport` accept both `http://` and `https://` URLs (TLS 1.2/1.3 via rustls + webpki roots). `ServerClient`, `HttpBlossomTransport`, `RemoteChatBackend`, and `WebTool` expose `with_tls_root_cert(...)` for private/self-hosted CAs.
