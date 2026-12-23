# Full System Epics & Developer Task Backlog — BitOS Intelligence

Complete **Engineering Backlog** for `bitoslabs/bitos-ai` (`EPIC-01`..`EPIC-17`). Every task has a unique ID, priority (`P0`/`P1`/`P2`), target crate, and concrete **Definition of Done (DoD)**.

- **Priority:** `P0` = Core MVP | `P1` = Production / real-world usage | `P2` = Advanced / scale-out / ecosystem
- **Status:** `[ ]` Todo | `[/]` In Progress | `[x]` Done

---

## Epics Overview

| Epic ID | Epic Name | Primary Crate(s) | Milestone |
| :--- | :--- | :--- | :--- |
| **EPIC-01** | Workspace, Hybrid Backends & Observability | root, `bitos-ai-core`, `bitos-ai-backend` | M0–M1 |
| **EPIC-02** | Native Tensor & Autograd Engine | `bitos-ai-core`, `bitos-ai-backend` | M1 |
| **EPIC-03** | Multilingual Byte-Level BPE Tokenizer | `bitos-ai-tokenizer` | M1–M2 |
| **EPIC-04** | Transformer Architecture, External Loader & Model Registry | `bitos-ai-model` | M1–M2 |
| **EPIC-05** | Training Data Engineering Pipeline | `bitos-ai-data` | M3 |
| **EPIC-06** | Training, Alignment & Evaluation Suite | `bitos-ai-train` | M1, M3 |
| **EPIC-07** | High-Performance Inference & Quantization | `bitos-ai-infer`, `bitos-ai-quant` | M2 |
| **EPIC-08** | OpenAI-Compatible API & CLI Client | `bitos-ai-api`, `bitos-ai-cli` | M2 |
| **EPIC-09** | Nostr Control Plane & Decentralized Economy | `bitos-ai-net` | M4 |
| **EPIC-10** | Multi-Device Edge (Raspberry Pi), Idle Workers & Distributed Compute | `bitos-ai-net`, `bitos-ai-infer`, `bitos-ai-train` | M4–M6 |
| **EPIC-11** | Ecosystem: Model/Dataset Hubs, Compute Marketplace, Agents & SDK | `bitos-ai-api`, `bitos-ai-net`, `bitos-ai-cli` | M7 |
| **EPIC-12** | Production System Support (model store, doctor, probes, observability, packaging) | `bitos-ai-store`, `bitos-ai-model`, `bitos-ai-api`, `bitos-ai-cli` | M8 |
| **EPIC-13** | True Zero-Copy Runtime & Multi-Node Compute CLI/E2E | `bitos-ai-core`, `bitos-ai-model`, `bitos-ai-quant`, `bitos-ai-net`, `bitos-ai-cli` | M9 |
| **EPIC-14** | Decentralized General Compute, IoT & Split-Sats Marketplace | `bitos-ai-net`, `bitos-ai-api`, `bitos-ai-cli`, `sdks` | M10 |
| **EPIC-15** | Ecosystem Web Dashboard, Relay/Task Hub & Payment Portal | `bitos-ai-api`, `apps/dashboard`, `sdks/typescript`, `deploy` | M11 |
| **EPIC-16** | Multimodal & General Service Worker Plugins | `bitos-ai-infer`, `bitos-ai-api`, `bitos-ai-data`, `bitos-ai-net`, `scripts/workers` | M12 |
| **EPIC-17** | Multimodal Service Integration, SDK & Dashboard Parity | `apps/dashboard`, `bitos-ai-sdk`, `sdks`, `bitos-ai-cli`, `bitos-ai-api`, `scripts/workers` | M13 |

---

## EPIC-01: Workspace, Hybrid Backends & Observability

**Goal:** Establish the 11-crate workspace, unified error handling, backend trait (native + Candle/Burn adapters), telemetry, and CI.

- [x] **T-01.1 [P0]** Scaffold 11-crate `bitos-ai-*` Cargo Workspace, `configs/default.toml`, ADRs, `CONTRIBUTING.md`, `SECURITY.md`.
  - *DoD:* `cargo check --workspace --all-features` and `cargo run -p bitos-ai-cli -- info` succeed cleanly.
- [x] **T-01.2 [P0]** Define unified error types (`CoreError`, `BackendError`, `ModelError`, `DataError`, `NetError`, `ApiError`) with `thiserror`.
  - *DoD:* All public APIs return `Result<T, Error>` with zero `.unwrap()` in production paths.
- [x] **T-01.3 [P0]** Finalize `Backend` trait (`allocate`, `matmul`, `copy_to_device`, `synchronize`) separating `Tensor` from backend-owned `TensorStorage` (ADR-003).
  - *DoD:* `bitos-ai-core` has zero dependency on network, API, CLI, or GPU vendor crates.
- [x] **T-01.4 [P1]** Implement optional **Candle** (`--features candle`) and **Burn** (`--features burn`) optimized backend adapters in `bitos-ai-backend` (ADR-002).
  - *DoD:* Models execute identically on `CpuBackend` and `Candle`/`Burn` adapters.
- [x] **T-01.5 [P1]** Add `tracing` structured logs, `criterion` benchmarks (`512x512` / `1024x1024` MatMul GFLOPS, Tokens/sec), and GitHub Actions CI (Linux + macOS).
  - *DoD:* `cargo fmt --check`, `cargo clippy`, `cargo test`, and `cargo bench` run cleanly in CI.

---

## EPIC-02: Native Tensor & Autograd Engine (`bitos-ai-core`, `bitos-ai-backend`)

**Goal:** Build the native Rust N-dimensional Tensor and reverse-mode Autograd engine from scratch.

- [x] **T-02.1 [P0]** Implement `TensorStorage`, `Shape`, `Strides`, and `DType` (`F32`, `F16`, `BF16`, `I8`).
  - *DoD:* Supports `zeros`, `ones`, `randn`, `from_slice`, `reshape`, `transpose`, `permute`, `slice`, `contiguous`.
- [x] **T-02.2 [P0]** Implement broadcasting and element-wise ops (`add`, `sub`, `mul`, `div`, `pow`, `exp`, `log`, `sqrt`, `neg`, `clamp`).
  - *DoD:* Unit tests pass against reference values (`< 1e-5` tolerance) across 1D–4D broadcasting.
- [x] **T-02.3 [P0]** Implement CPU `matmul` & `batched_matmul` (cache-tiled + `rayon` parallel + optional ARM NEON / x86 AVX2 SIMD).
  - *DoD:* Supports 2D and 3D/4D batched matmul with verified accuracy.
- [x] **T-02.4 [P0]** Implement numerically stable reductions (`sum`, `mean`, `max`, `argmax`, `var`, `softmax`, `log_softmax`).
  - *DoD:* `softmax` never produces `NaN`/`Inf` on large logits.
- [x] **T-02.5 [P0]** Implement tape-based reverse-mode Autograd (`requires_grad`, `backward()`, `zero_grad()`).
  - *DoD:* Numerical gradient checker validates every backward op.
- [x] **T-02.6 [P0]** Implement neural primitives: `Linear`, `Embedding`, `RMSNorm`, `LayerNorm`, `SiLU`, `GeLU`, `Dropout`, `CrossEntropyLoss`.
  - *DoD:* A 2-layer MLP trains on synthetic data and converges to near-zero loss.
- [x] **T-02.7 [P1]** Implement Apple Metal GPU backend (`--features metal`) for Apple Silicon Macs.
  - *DoD:* Metal MatMul, Softmax, and RMSNorm achieve `>= 5x` speedup over CPU.
- [x] **T-02.8 [P2]** Implement NVIDIA CUDA (`--features cuda`) and `wgpu` (`--features wgpu`) backends.
  - *DoD:* Passes the same core tensor test suite as `CpuBackend`.

---

## EPIC-03: Multilingual Byte-Level BPE Tokenizer (`bitos-ai-tokenizer`)

**Goal:** Build a lossless UTF-8 Rust tokenizer supporting English, Thai, code, and emoji with zero `<UNK>` tokens.

- [x] **T-03.1 [P0]** Implement UTF-8 byte-level pre-tokenizer (handling Latin, Thai, Lao scripts, numbers, code punctuation, whitespace).
  - *DoD:* 100% lossless round-trip `decode(encode(text)) == text` across EN, TH, LO, code, and emoji.
- [x] **T-03.2 [P0]** Implement Byte-level BPE Trainer (configurable 8k/32k/64k vocab).
  - *DoD:* Trains a 32k vocab on a 10MB sample corpus within seconds.
- [x] **T-03.3 [P0]** Implement fast merge-rank BPE Encoder & Decoder with batch parallelism.
  - *DoD:* Single-core encode throughput `> 5 MB/s`.
- [x] **T-03.4 [P0]** Implement special tokens & Chat Template engine (`<|bos|>`, `<|eos|>`, `<|pad|>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|tool|>`).
  - *DoD:* Produces token IDs and assistant-only loss masks from `Vec<ChatMessage>`.
- [x] **T-03.5 [P1]** Implement native serialization (`vocab.json` / binary) and HuggingFace `tokenizer.json` importer.
  - *DoD:* Loads both native and HuggingFace tokenizers seamlessly.

---

## EPIC-04: Transformer Architecture, External Loader & Model Registry (`bitos-ai-model`)

**Goal:** Build a modern decoder-only Transformer AND support loading external open-weights models with provenance metadata.

- [x] **T-04.1 [P0]** Implement **RoPE** (Rotary Positional Embeddings) with sin/cos cache and NTK/YaRN context scaling.
  - *DoD:* Passes relative-position invariance tests across variable context lengths.
- [x] **T-04.2 [P0]** Implement Causal Multi-Head Attention & **Grouped-Query Attention (GQA)**.
  - *DoD:* Supports `n_kv_heads <= n_heads` with strict causal masking.
- [x] **T-04.3 [P0]** Implement **SwiGLU FFN**, Pre-Norm (`RMSNorm`), and residual connections.
  - *DoD:* Full block forward + backward passes with stable gradient norms.
- [x] **T-04.4 [P0]** Assemble `TransformerLM` with presets (`Nano` ~15M, `Small` ~125M, `Base` ~500M, `Large` ~1B+) and scaled weight init.
  - *DoD:* Verified parameter counts and logits shape `[B, T, vocab_size]`.
- [x] **T-04.5 [P0]** Implement per-layer **KV-Cache** for fast autoregressive decoding.
  - *DoD:* Cached generation matches full-context uncached output within float tolerance.
- [x] **T-04.6 [P0]** Implement **`safetensors`** save/load with zero-copy `mmap` AND **External Model Loader** (Llama / Gemma / Qwen weight mapping + `GGUF` reader).
  - *DoD:* Loads external open-weights checkpoints without requiring training from scratch first.
- [x] **T-04.7 [P1]** Implement **Model Registry** (local manifest tracking model ID, architecture, SHA-256 hash, license, provenance per ADR-006).
  - *DoD:* `bitos-ai` resolves models by name/hash and verifies SHA-256 integrity before loading.
- [x] **T-04.8 [P1]** Implement **LoRA / Adapter layers** (`q_proj`, `k_proj`, `v_proj`, `o_proj`, FFN) with merge/unmerge support.
  - *DoD:* Trains only low-rank `(A, B)` matrices on frozen base weights and merges cleanly.
- [x] **T-04.9 [P2]** Implement tiled Flash / Memory-Efficient Attention and Paged KV-Cache.
  - *DoD:* Reduces attention memory from $O(T^2)$ to $O(T)$.

---

## EPIC-05: Training Data Engineering Pipeline (`bitos-ai-data`)

**Goal:** Ingest, clean, deduplicate, and shard multilingual datasets with explicit license/provenance tracking.

- [x] **T-05.1 [P0]** Streaming ingestion connectors for `.txt`, `.jsonl`, Markdown, and code repositories.
  - *DoD:* Streams multi-GB files with constant memory.
- [x] **T-05.2 [P1]** Parquet reader (`--features parquet`) and live Nostr Relay corpus collector.
  - *DoD:* Ingests Parquet datasets and public Nostr notes into unified records.
- [x] **T-05.3 [P1]** Text cleaning & quality filters (Unicode NFC, HTML/noise stripping, length bounds, EN/TH/LO language ID).
  - *DoD:* Outputs kept/filtered statistics report.
- [x] **T-05.4 [P1]** Exact (SHA-256) and fuzzy (**MinHash LSH**) deduplication.
  - *DoD:* Eliminates duplicate and near-duplicate documents (`>85%` similarity).
- [x] **T-05.5 [P1]** Nostr **Web of Trust (WoT)** anti-spam filter.
  - *DoD:* Retains only notes from trusted follow-graph / Zap-verified pubkeys.
- [x] **T-05.6 [P0]** Pre-tokenizer & `mmap` binary shard writer/reader (`.bin` with provenance + SHA-256 header).
  - *DoD:* Zero-copy shard reads via `memmap2`.
- [x] **T-05.7 [P0]** `DataLoader` with deterministic shuffling, batching, sequence packing, and Train/Val split.
  - *DoD:* Yields `(input_ids, target_ids)` `[B, T]` with distributed shard-offset support.

---

## EPIC-06: Training, Alignment & Evaluation Suite (`bitos-ai-train`)

**Goal:** Full training lifecycle (Pretrain → SFT → DPO → LoRA) paired with rigorous multi-dimensional benchmarks.

- [x] **T-06.1 [P0]** Implement **AdamW** optimizer and global gradient norm clipping with checkpoint state save/resume.
  - *DoD:* Optimizer state resumes identically across restarts.
- [x] **T-06.2 [P0]** Implement LR schedulers (Linear Warmup + Cosine Decay + Constant/Step).
  - *DoD:* Verified LR curve across steps and resume points.
- [x] **T-06.3 [P0]** Implement **Stage 1: Pre-Training Loop** (next-token prediction, gradient accumulation, validation perplexity, auto-checkpoint).
  - *DoD:* `Nano` model trains locally with decreasing validation loss and coherent generation.
- [x] **T-06.4 [P1]** Implement **Stage 2: SFT (Supervised Fine-Tuning)** with assistant-only loss masking.
  - *DoD:* Loss is computed strictly on `<|assistant|>` response tokens.
- [x] **T-06.5 [P1]** Implement **Stage 3: DPO (Direct Preference Optimization)** on `(prompt, chosen, rejected)` tuples.
  - *DoD:* Policy log-prob margin for chosen vs. rejected increases cleanly.
- [x] **T-06.6 [P1]** Add Mixed Precision (`BF16`/`F16` + dynamic loss scaling) and activation checkpointing.
  - *DoD:* Cuts training memory ~40–50% without NaNs.
- [x] **T-06.7 [P1]** Build **Comprehensive Evaluation Suite** (`bitos-ai eval`):
  - Perplexity (validation shards)
  - Thai / English language benchmarks
  - Instruction-following & Reasoning tasks
  - Hallucination / groundedness check
  - Hardware telemetry: Tokens/sec & peak RAM/VRAM usage
  - *DoD:* Produces reproducible JSON/Markdown eval reports for comparing checkpoints and external models.

---

## EPIC-07: High-Performance Inference & Quantization (`bitos-ai-infer`, `bitos-ai-quant`)

**Goal:** Fast, low-memory, real-time generation for Raspberry Pi, laptops, and GPU servers.

- [x] **T-07.1 [P0]** Implement autoregressive generation engine (Prefill + Decode with KV-Cache, stop strings, `max_new_tokens`).
  - *DoD:* Generates tokens end-to-end and terminates accurately on `<|eos|>` or custom stop sequences.
- [x] **T-07.2 [P0]** Implement sampling pipeline: Greedy, Temperature, Top-K, Top-P, Min-P, Repetition/Frequency/Presence penalties, seeded RNG.
  - *DoD:* Identical seeds yield deterministic outputs.
- [x] **T-07.3 [P0]** Implement async token streaming (`tokio` / `futures::Stream`) with UTF-8 multi-byte buffering.
  - *DoD:* Streams Thai text and emoji cleanly without split UTF-8 bytes.
- [x] **T-07.4 [P0]** Implement **Post-Training Quantization** in `bitos-ai-quant`: **INT8 (`Q8_0`)** and **INT4 (`Q4_0`/`Q4_K`)** + quantized MatMul kernels.
  - *DoD:* Reduces model RAM 4x–8x with minimal perplexity impact.
- [x] **T-07.5 [P2]** Add structured output / constrained decoding (JSON Schema / regex grammar mask) and tool-calling parser.
  - *DoD:* Guarantees 100% schema-valid JSON output when enabled.
- [x] **T-07.6 [P2]** Add Continuous Batching and Prefix Caching for concurrent server workloads.
  - *DoD:* Shares system-prompt KV-Cache across concurrent requests.
- [x] **T-07.7 [P2]** Implement **Speculative Decoding** (local `Nano` draft model + remote/large target model verification).
  - *DoD:* Achieves 2x–4x speedup with identical target distribution.

---

## EPIC-08: OpenAI-Compatible API & CLI Client (`bitos-ai-api`, `bitos-ai-cli`)

**Goal:** Production HTTP/SSE API, WebSocket streaming, and unified `bitos-ai` CLI.

- [x] **T-08.1 [P0]** Build OpenAI-compatible HTTP server (`axum` in `bitos-ai-api`):
  - `POST /v1/chat/completions` (SSE streaming & non-streaming)
  - `POST /v1/completions`, `GET /v1/models`, `GET /health`
  - *DoD:* Works out-of-the-box with standard OpenAI SDKs and chat UIs.
- [x] **T-08.2 [P1]** Add WebSocket endpoint (`/ws/chat`) with bidirectional streaming and mid-generation abort.
  - *DoD:* Client abort immediately cancels backend compute.
- [x] **T-08.3 [P1]** Add server security: Bearer API keys, **Nostr NIP-98 HTTP Auth**, rate limiting, request timeouts.
  - *DoD:* Enforces HTTP `401`/`429` cleanly.
- [x] **T-08.4 [P0]** Build full `bitos-ai` CLI (`clap`) covering `info`, `tokenizer`, `data`, `train`, `eval`, `quantize`, `chat`, `serve`, `nostr`, `worker`, `agent`.
  - *DoD:* Every subcommand supports `--help`, `--config`, flag overrides, and `BITOS_AI_*` env vars.
- [x] **T-08.5 [P1]** Build interactive terminal chat client (`--mode local | remote | nostr`) with streaming and `/clear`, `/model`, `/save`, `/exit`.
  - *DoD:* Smooth interactive streaming across all 3 modes.

---

## EPIC-09: Nostr Control Plane & Decentralized Economy (`bitos-ai-net`)

**Goal:** Decentralized identity, discovery, private job execution, blob storage, and Lightning/Cashu micropayments on Nostr.

- [x] **T-09.1 [P0]** Implement Nostr key management (`npub`/`nsec` keystore) and multi-relay pool (NIP-01) with auto-reconnect and event deduplication.
  - *DoD:* Maintains resilient connections across multiple relays.
- [x] **T-09.2 [P0]** Implement **NIP-90 Data Vending Machine (DVM)** provider & client (`kind: 5050` request, `kind: 7000` streaming feedback, `kind: 6050` result).
  - *DoD:* Two machines exchange AI prompts and streaming responses over public relays.
- [x] **T-09.3 [P1]** Implement **NIP-44 End-to-End Encryption** for private AI jobs.
  - *DoD:* Relays only see ciphertext; only client and target provider can decrypt.
- [x] **T-09.4 [P1]** Implement **Node Discovery & Capability Registry** (replaceable events publishing model, quantization, VRAM, price, P2P ticket, status).
  - *DoD:* Clients discover active providers dynamically from relays.
- [x] **T-09.5 [P1]** Integrate **Blossom (BUD-01)** content-addressed storage for `.safetensors` weights, LoRA adapters, and dataset shards.
  - *DoD:* Nodes download blobs by SHA-256 hash referenced in Nostr events and verify integrity.
- [x] **T-09.6 [P2]** Implement anti-spam & payments: **NIP-13** PoW gate, **NIP-57** Lightning Zaps, **NIP-60/61** Cashu Ecash pay-per-token, and **NIP-32** Reputation labeling.
  - *DoD:* Providers gate execution on configurable PoW or instant Lightning/Cashu payment.

---

## EPIC-10: Edge (Raspberry Pi), Idle Workers & Distributed Compute (`bitos-ai-net`, `bitos-ai-infer`, `bitos-ai-train`)

**Goal:** Run mini nodes on Raspberry Pi, let users share idle CPU/GPU safely, and scale inference/training across LAN and Internet clusters.

- [x] **T-10.1 [P1]** **Raspberry Pi ARM64 Edge Build & Local LAN (`mDNS`) Discovery**:
  - Cross-compile static `aarch64-unknown-linux-gnu` / `musl` binary with ARM NEON SIMD + low-RAM `mmap`.
  - Zero-config LAN peer discovery via `mDNS` for home multi-device clusters.
  - *DoD:* Runs quantized `Nano`/`Small` inference on Raspberry Pi 4/5 and auto-discovers LAN peers.
- [x] **T-10.2 [P1]** **Volunteer Idle-Compute Mode & Heterogeneous Weighted Scheduler**:
  - Host resource monitor (`--idle-only`, `--max-cpu`, `--max-ram`, `--max-vram`, `--max-temp`, `--pause-on-battery`).
  - Startup micro-benchmark advertising compute score so workloads scale proportionally across GPUs, laptops, and Pis.
  - Graceful pause/drain when the user's machine becomes busy.
  - *DoD:* Volunteer node joins a cluster, auto-pauses under host load, and hands off work without dropping requests.
- [x] **T-10.3 [P1]** **QUIC P2P Data Plane** (`iroh` / `quinn`) with NAT hole punching, relay fallback, TLS 1.3, and Nostr-based signaling.
  - *DoD:* Two peers behind separate NATs stream binary tensor payloads directly.
- [x] **T-10.4 [P1]** **Distributed Inference (Pipeline Parallelism)**: split Transformer layers across weighted nodes with compressed (`INT8`/`FP16`) activations.
  - *DoD:* 2+ nodes running split layers match single-node inference output.
- [x] **T-10.5 [P2]** **DiLoCo Distributed Training** (local AdamW for $H$ steps → compressed pseudo-gradient sync via QUIC/Blossom + Nostr → outer Nesterov Momentum) and **LoRA Swarm Merging** (Linear/TIES/DARE).
  - *DoD:* 2–4 internet workers collaboratively reduce validation loss and merge community LoRA adapters.
- [x] **T-10.6 [P2]** Fault tolerance & dynamic rebalancing (heartbeat timeouts, pipeline rerouting, automatic checkpoint recovery).
  - *DoD:* Killing a worker mid-session triggers automatic failover without hanging the cluster.

---

## EPIC-11: Ecosystem — Hubs, Compute Marketplace, AI Agent Runtime & SDK

**Goal:** Turn BitOS Intelligence from an AI engine into a complete open AI ecosystem.

- [x] **T-11.1 [P1]** **Model Hub & Dataset Hub Protocol** (manifest schema with version, license, provenance, SHA-256 hashes, Blossom/HTTP mirrors, and Nostr index events).
  - *DoD:* `bitos-ai` can publish, search, pull, and verify community models and datasets by ID or hash.
- [x] **T-11.2 [P2]** **Compute Marketplace Coordinator** (worker registration, capability matching, latency/price-aware job scheduler, escrow/settlement via Lightning & Cashu).
  - *DoD:* Users submit jobs with a max budget and the scheduler routes them to the best available worker automatically.
- [x] **T-11.3 [P2]** **AI Agent Runtime (`bitos-ai agent`)**:
  - Tool/Function registry (file, shell, web, Nostr, custom MCP/JSON tools) with sandboxed permissions.
  - Multi-step Plan → Act → Observe loop with short-term and persistent memory.
  - *DoD:* Agent autonomously executes multi-step tool workflows using local or Nostr-hosted models.
- [x] **T-11.4 [P2]** **Developer SDKs**: ergonomic Rust SDK crate + TypeScript/Python thin clients targeting `bitos-ai-api` and Nostr NIP-90.
  - *DoD:* External apps can invoke local, server, or Nostr AI inference in `< 10` lines of code.

---

## EPIC-12: Production System Support — Model Store, Diagnostics, Observability & Packaging

**Goal:** Make `bitos-ai` operable in mass production. Covers the model store, diagnostics, observability, and packaging tasks below.

- [x] **T-12.1 [P0]** Home paths (`BITOS_AI_HOME`/XDG), `ModelRegistry` v2 (list/get/remove/resolve, metadata, schema migration, atomic save + file locking), and new `bitos-ai-store` crate (`paths`, `registry`, `store`, `download`, `gc`).
  - *DoD:* `model import`/`resolve`/`verify` work through the store; registry survives concurrent writes and crash (temp+rename); `bitos-ai-core` stays dependency-free.
- [x] **T-12.2 [P0]** `model` CLI commands: `list`, `show`, `import`, `remove`, `verify`, `default`, `path` (all with `--json`); `--model <id|path>` resolution in `chat`, `serve`, `eval`, `agent`, `quantize`, `nostr dvm`.
  - *DoD:* Every model-aware command accepts registered IDs or explicit paths; ambiguous/unknown IDs fail with actionable errors; `--allow-demo` gates demo fallback.
- [x] **T-12.3 [P0]** Complete `info --json` (all compiled Cargo features incl. `candle`, `burn`, `parquet`, `nostr-payments`, `p2p-quic`, hardware, store summary) and `config show|validate|init|path`.
  - *DoD:* `info --json` parses as valid JSON; `config validate` reports precise field errors; `config init` writes an atomic commented default.
- [x] **T-12.4 [P0]** `doctor` self-check (`--json`, safe `--fix`), runtime state file, `ps`, `bench`.
  - *DoD:* `doctor` checks config, backend/features, store permissions, disk space, model integrity, port availability, TLS keys, stale locks; `ps` lists running servers with pid/port/model and omits stale entries.
- [x] **T-12.5 [P0]** Server probes, graceful shutdown & hardening: `/health/live`, `/health/ready` (503 until ready), SIGTERM/SIGINT drain with `--shutdown-grace-secs`, `--max-body-bytes`, request IDs, access logs, safe-default loopback bind + non-loopback no-auth warning.
  - *DoD:* Ready returns 503 while loading and 200 after; shutdown drains in-flight requests; oversized body returns 413; no secrets in logs.
- [x] **T-12.6 [P1]** Store-backed model catalog in API: `/v1/models` from store (fallback single loaded), `/v1/models/{id}`, per-request model validation (`404 model_not_found`), model metadata fields.
  - *DoD:* Catalog matches `bitos-ai model list`; unknown model id returns OpenAI-shaped 404; single-model clients remain compatible.
- [x] **T-12.7 [P1]** Prometheus `/metrics` (requests, latency, tokens, active requests, loaded models, queue depth) and structured JSON logging (`BITOS_AI_LOG_FORMAT=json`, optional log file).
  - *DoD:* `/metrics` is valid Prometheus text and gated by flag/auth; JSON logs carry request IDs and redact secrets.
- [x] **T-12.8 [P1]** Resumable verified downloads for `model pull` (Hub/Blossom/HTTP, `.part` + `.lock` + resume + SHA-256 verify), `model verify --all`, disk-usage/GC command; wire `hub pull` and `lora pull` into the store.
  - *DoD:* Interrupted pull resumes without re-downloading verified ranges; corrupted blob fails closed; GC reports and removes only unreferenced files.
- [x] **T-12.9 [P1]** HTTP hardening & auth: CORS allowlist, bounded queue (`--max-queue`, `--queue-timeout-secs` → 503 + `Retry-After`), named/scoped API keys + admin key, constant-time compare, secret-redaction test.
  - *DoD:* Queue overflow returns 503 with `Retry-After`; admin routes are inaccessible without admin key; rate/concurrency behavior documented.
- [x] **T-12.10 [P1]** Multi-model runtime: lazy load/unload with LRU eviction (`--max-loaded-models`, `--keep-alive`), admin load/unload/reload endpoints, LoRA adapter attachment.
  - *DoD:* Server switches models on demand within memory cap; in-flight requests finish; eviction policy is logged and observable via metrics.
- [x] **T-12.11 [P2]** Packaging & release pipeline: release binaries (Linux x86_64/aarch64 incl. musl edge, macOS), SHA-256 checksums + signing, install script, Dockerfile, systemd unit, shell completions, man pages, `--version` build info.
  - *DoD:* CI produces verified artifacts; Docker image runs non-root with healthcheck; `bitos-ai completion <shell>` works for bash/zsh/fish/powershell.
- [x] **T-12.12 [P2]** Compatibility policy & support bundle: artifact/registry version migration tests, `doctor --bundle` redacted diagnostics archive, update `FEATURES_AND_OPTIONS.md` and `RUN_AND_TEST.md`.
  - *DoD:* Registry/artifact compatibility matrix documented and tested; support bundle contains no secrets or model weights.

---

## EPIC-13: True Zero-Copy Runtime & Multi-Node Compute CLI/E2E

**Goal:** Eliminate remaining heap copies during `mmap` model loading, wire distributed inference/training protocols into the `bitos-ai` CLI, and establish reproducible multi-process and multi-device E2E verification.

- [x] **T-13.1 [P0]** **True Zero-Copy `Mmap` Tensor Backing for `.safetensors` Inference** (`bitos-ai-core`, `bitos-ai-model`):
  - *Context:* `MmapSafetensors::load_tensor_f32()` in `crates/bitos-ai-model/src/safetensors.rs` currently maps the file with `memmap2` but allocates a new `Vec<f32>` per weight tensor when constructing `TransformerLM`.
  - Introduce a read-only zero-copy external byte-buffer storage variant in `bitos-ai-core` (e.g., `TensorStorage::MappedF32` / shared `Arc<dyn AsRef<[u8]> + Send + Sync>` with explicit byte offset, length, alignment, and endianness checks) so `bitos-ai-core` stays free of `memmap2` and workspace dependencies.
  - Add `MmapSafetensors::load_tensor_zero_copy()` and `TransformerLM::load_mmap_inference()` so aligned little-endian `F32` (and native `F16`/`BF16` where supported) weights stay resident in OS page cache with zero heap copy; automatically fall back to owned `Vec<f32>` (`copy-on-write`) when mutable training (`requires_grad = true`) or unaligned files are used.
  - *DoD:* Unit test verifies loaded `F32` tensor data pointer lies within the `Mmap` address range (zero heap copy); inference output matches owned loading within `0.0` (bit-exact); `bitos-ai-core` keeps zero workspace deps; all training/autograd tests remain green.
- [x] **T-13.2 [P1]** **Zero-Copy `GGUF` & Quantized `.btq` Weight Execution** (`bitos-ai-model`, `bitos-ai-quant`, `bitos-ai-infer`):
  - Extend zero-copy `Mmap` backing to `GGUF` (`crates/bitos-ai-model/src/external.rs`) and native quantized `.btq` (`Q8_0`, `Q4_0`, `Q4_K`) weight blocks so Raspberry Pi and low-RAM edge devices execute quantized matmul directly over mapped pages without duplicating weight buffers in RAM.
  - *DoD:* Quantized inference reads block tensors directly from mapped slices; peak RSS during quantized `Nano`/`Small` inference stays within `~1.15x` of checkpoint size plus KV-Cache.
- [x] **T-13.3 [P1]** **Wire Distributed Pipeline Parallelism into `bitos-ai worker` & `serve`** (`bitos-ai-cli`, `bitos-ai-net`, `bitos-ai-infer`):
  - Connect `bitos-ai-net::p2p::pipeline` and `quic_transport` into CLI commands (`bitos-ai worker --role inference --layers <start..end>` and `bitos-ai serve --cluster-peers ...`) so layer-split inference runs across real OS processes and LAN/Internet peers.
  - *DoD:* 2 real `bitos-ai` processes (loopback or LAN) split `Nano` layers over QUIC and produce greedy tokens identical to single-node inference.
- [x] **T-13.4 [P1]** **Wire DiLoCo Distributed Training into `bitos-ai train` & `worker --role trainer`** (`bitos-ai-cli`, `bitos-ai-net`, `bitos-ai-train`):
  - Connect `bitos-ai-net::p2p::diloco` and Blossom/QUIC pseudo-gradient exchange into `bitos-ai train --distributed diloco --sync-every <H> --peers ...` so multi-device training moves from independent runs to synchronized collaborative training.
  - *DoD:* 2 real processes train `Nano` on disjoint shard offsets, exchange compressed pseudo-gradients every $H$ steps over QUIC/Blossom, and converge cleanly with deterministic checkpointing.
- [x] **T-13.5 [P1]** **Automated Multi-Process E2E Integration Test Suite** (`crates/bitos-ai-cli/tests/`):
  - Add `crates/bitos-ai-cli/tests/multi_process_e2e.rs` spawning real `bitos-ai` child processes on ephemeral loopback ports covering: (1) `serve` + `blossom` + remote `chat` + `marketplace` lifecycle, (2) `worker` + `p2p keygen/signal` + `doctor`/`ps` verification, (3) graceful `SIGTERM` drain and `/health/ready` `503 -> 200` transitions.
  - *DoD:* `cargo test -p bitos-ai-cli --test multi_process_e2e` runs deterministically offline in CI with zero orphan child processes.
- [x] **T-13.6 [P1]** **Real Multi-Device LAN E2E Harness & Agent Verification Workflow** (`scripts/`, `docs/E2E_MULTI_DEVICE.md`):
  - Maintain step-by-step multi-device E2E runbooks and verification scripts aligned with `device.md` (Mac mini M1, Mac M1, Windows 11 i3, Raspberry Pi) covering API+Marketplace, Nostr DVM+NIP-44, LAN mDNS/QUIC workers, and LoRA Swarm merge.
  - *DoD:* Any developer or AI agent can execute `docs/E2E_MULTI_DEVICE.md` end-to-end and output a structured pass/fail telemetry report.

---

## EPIC-14: Decentralized General Compute, IoT & Split-Sats Marketplace

**Goal:** Generalize BitOS Intelligence's Nostr + Lightning/Cashu infrastructure into an open **4-role Decentralized Compute & IoT Marketplace** (Provider, Consumer, Contributor/Free, Pool/Swarm) spanning ESP32 microcontrollers, Raspberry Pi edge nodes, and PC/GPU servers.

- [x] **T-14.1 [P1]** **Generalized Nostr Service & Hardware Capability Schema (`kind: 31990`)** (`bitos-ai-net`, `bitos-ai-api`):
  - Extend `NodeCapability` (`crates/bitos-ai-net/src/nostr/discovery.rs`) and `WorkerProfile` (`crates/bitos-ai-net/src/marketplace/types.rs`) beyond LLM-only fields while staying backward-compatible:
    - `service_types`: e.g. `llm-inference`, `image-gen`, `iot-sensor`, `data-relay`, `general-compute`
    - `mode`: `paid` | `free` | `pool`
    - `pricing`: `(amount_msats, unit)` where `unit` is `per_1k_tokens` | `per_request` | `per_sec` | `free` (`amount = 0`)
    - `hardware_class`: e.g. `esp32`, `rpi5-8gb`, `cpu-x86`, `apple-m1`, `gpu-cuda`
  - *DoD:* AI nodes, free community contributors (`price: 0`), and IoT sensor nodes advertise, parse, filter, and register seamlessly via Nostr `kind: 31990` and `/v1/marketplace/workers`.
- [x] **T-14.2 [P1]** **Generalized NIP-90 Job Request / Result / Invoice Envelope (`kind: 5000` / `6000` / `7000`)** (`bitos-ai-net`):
  - Extend `DvmKinds` and job request/result structs (`crates/bitos-ai-net/src/nostr/dvm.rs`) to carry `service`, `bid` (sats/msats, `0` for free), arbitrary `param` key-value tags, `split: true|false`, and optional BOLT11 Lightning invoice / Cashu payment challenge in feedback/result events.
  - *DoD:* Unit tests verify round-trip signing, parsing, and NIP-44 E2EE for paid, free (`bid: 0`), IoT sensor, and splittable general-compute jobs.
- [x] **T-14.3 [P1]** **Collaborative Swarm: Chunk Split, Claim, Verify & Aggregate** (`bitos-ai-net`, `bitos-ai-api`):
  - Add `SwarmJob` (`ParentJob` -> `Vec<JobChunk>`) in `crates/bitos-ai-net/src/marketplace/`: Coordinator splits large jobs into chunks, heterogeneous workers (both paid and free contributors) claim chunks proportionally to compute score, Coordinator verifies chunk outputs (checksum / quorum / spot-check) and aggregates the final result.
  - *DoD:* Integration test splits 1 parent job into 4 chunks across 3 workers (including 1 free contributor and 1 simulated worker timeout/reassignment) and produces a verified aggregated output.
- [x] **T-14.4 [P1]** **Multi-Recipient Split Sats Settlement & Live Payment Adapters (LNbits / NWC NIP-47)** (`bitos-ai-net`, `bitos-ai-cli`):
  - Extend `EscrowLedger` (`crates/bitos-ai-net/src/marketplace/escrow.rs`) to support `SplitSettlement` (proportional Sats payout across `N` workers per completed chunk, `0`-sat handling for free nodes, optional Zap tips, deterministic remainder policy).
  - Define a narrow `PaymentSettlementAdapter` trait (`create_invoice`, `pay_invoice`, `split_payout`, `verify_payment`) with feature-gated (`nostr-payments`) **NWC (NIP-47)** and **LNbits Split Payments** adapters plus a deterministic mock adapter for offline tests.
  - *DoD:* Multi-worker split settlements balance to the exact millisatoshi; NWC/LNbits adapters pass mock HTTP/WS contract tests with zero credential/secret logging.
- [x] **T-14.5 [P2]** **Heterogeneous Pool Reputation & Anti-Abuse Scoring** (`bitos-ai-net`):
  - Extend `reliability_bps` and NIP-32 reputation labeling to score chunk completion rate, verification accuracy, latency SLA, and voluntary community contributions (`mode: free`), with automatic quarantine on repeated invalid outputs.
  - *DoD:* Misbehaving or chronically slow workers drop in scheduler priority and are automatically excluded after configurable failures; free contributors accumulate verifiable NIP-32 reputation labels.
- [x] **T-14.6 [P2]** **ESP32 / Microcontroller IoT Gateway Bridge & Lightweight Client Spec** (`bitos-ai-cli`, `bitos-ai-net`, `docs/`):
  - Publish a minimal JSON-over-Nostr wire spec (`kind: 31990` / `5000` / `6000`) usable by constrained MCUs (ESP32 C++/MicroPython/Rust `no_std`) and add a lightweight bridge mode in `bitos-ai worker` (e.g., Raspberry Pi bridging local Serial/MQTT/HTTP IoT devices onto the Nostr Marketplace).
  - *DoD:* Reference spec + bridge test demonstrates a simulated ESP32 sensor advertising `service: iot-sensor`, answering a `kind: 5000` request, and completing free or Lightning-paid settlement.

---

## EPIC-15: Ecosystem Web Dashboard, Relay/Task Hub & Payment Portal

**Goal:** Deliver a full two-tier Web & Dashboard ecosystem (Embedded Local Node UI + Standalone Marketplace/Swarm Portal in `apps/dashboard`) for End-Users, Providers, Contributors, and Hub Operators. See [`docs/ECOSYSTEM_AND_DASHBOARD.md`](./ECOSYSTEM_AND_DASHBOARD.md) and the detailed task breakdown in [`docs/DASHBOARD_TASKS.md`](./DASHBOARD_TASKS.md) (`D-00.1`–`D-08.4`).

- [x] **T-15.1 [P1]** **Dashboard Backend APIs & Live Event Stream** (`bitos-ai-api`, `sdks/typescript`):
  - Expose read/stream endpoints needed by both Tier-1 and Tier-2 UIs: `GET /v1/node/status` (hardware, loaded models, worker idle-guard state, relay connectivity), `GET /v1/marketplace/events` (SSE live updates for workers/jobs/settlements), and `GET /v1/payments/ledger` (escrow & split payout history, redacted).
  - Update `sdks/typescript` with typed clients for Marketplace, Node Status, and SSE event streams.
  - *DoD:* Endpoints return typed JSON/SSE with proper auth & CORS (`T-12.9`); `sdks/typescript` tests cover all new endpoints.
- [x] **T-15.2 [P1]** **Embedded Node UI Expansion (Tier-1 VanJS)** (`crates/bitos-ai-api/src/ui/`):
  - Extend the self-contained zero-build UI at `GET /` with a lightweight **Node & Worker** drawer/panel showing `/health/ready`, `/metrics` snapshot, loaded models, local `npub`, and worker idle-guard status—preserving offline/RPi operation and strict CSP.
  - *DoD:* `cargo test -p bitos-ai-api` passes; embedded UI remains 100% self-contained with zero external network assets.
- [x] **T-15.3 [P1]** **Scaffold Standalone Ecosystem Dashboard & Relay Manager** (`apps/dashboard/`):
  - Create `apps/dashboard/` (**Svelte 5 + Vite + TypeScript + Tailwind CSS v4** PWA, `nostr-tools`, Biome + Vitest) with **NIP-07 (`window.nostr`) Auth**, `npub` read-only watch mode, API key/NIP-98 node connection manager, and **Join Relay** panel (add/remove relays, live RTT/health check, WoT toggle, cluster invite join).
  - *DoD:* Dashboard builds cleanly (`npm run build`), connects to local or public Nostr relays via WebSocket, and never persists raw `nsec` or secrets in browser storage.
- [x] **T-15.4 [P1]** **End-User Marketplace Explorer, Task Submitter & Live Job Tracker** (`apps/dashboard/`):
  - Build Service Explorer filtering `kind: 31990` + API workers by `service`, `mode` (`paid`/`free`/`pool`), `hardware`, price, latency, and `reliability_bps`.
  - Build Task Submitter (AI Chat with NIP-44 E2EE, General Compute, IoT Sensor query, `split: true` Swarm jobs) and Live Tracker (`kind: 7000` stream, per-chunk progress bar, verified output download).
  - *DoD:* End-user can discover a provider, submit a free or paid job, watch live progress, and retrieve verified output end-to-end.
- [x] **T-15.5 [P1]** **Provider & Contributor Fleet Dashboard + Open Task Board** (`apps/dashboard/`):
  - Build Provider Onboarding wizard (generates CLI/config for Mac/Linux/Windows/RPi/ESP32 bridge in `paid`/`free`/`pool` mode), Multi-Node Fleet Monitor (live status, benchmark score, CPU/RAM/Temp, idle-guard state), and Claimable Task Board (`kind: 5000`/`5050` + open Swarm chunks).
  - *DoD:* Provider can monitor multiple LAN/Nostr nodes, inspect incoming matching jobs, and see live reputation (`reliability_bps`) updates.
- [x] **T-15.6 [P1]** **Wallet, Escrow & Split-Sats Payment Portal** (`apps/dashboard/`, `bitos-ai-api`):
  - Build Wallet & Billing view supporting **NWC (NIP-47)**, **LNbits Split Payments**, **Cashu Ecash (NIP-60/61)**, and **Zap tips**: shows balance, active escrow locks, multi-node split payout breakdown, BOLT11 QR/copy invoice, and CSV/JSON ledger export.
  - *DoD:* End-to-end test verifies invoice/escrow creation, split payout visualization across `N` workers, and zero secret leakage in UI state/logs.
- [x] **T-15.7 [P2]** **Model/Dataset Hub Browser & One-Command Hub Deployment Stack** (`apps/dashboard/`, `deploy/`):
  - Add Hub Browser for searching/verifying/pulling Blossom-backed models, datasets, and LoRA adapters.
  - Provide `deploy/docker/docker-compose.hub.yml` bundling a Nostr Relay, Blossom server, `bitos-ai serve`, and `apps/dashboard` behind a single reverse proxy for instant community/LAN hub deployment.
  - *DoD:* `docker compose -f deploy/docker/docker-compose.hub.yml up` brings up a working local marketplace hub with healthchecks passing.
- [x] **T-15.8 [P1]** **Enhanced Nostr Auth, Profile & Backup UX** (`apps/dashboard/`):
  - Add NIP-46 QR (`nostrconnect://`) and `bunker://`/NIP-05 remote signer login, in-memory `nsec1…` / NIP-49 `ncryptsec1…` login, client-side account creation with encrypted backup export, `kind:0` profile fetch/edit/publish, and avatar/display-name hydration in Topbar and sidebars.
  - *DoD:* All auth modes sign events & NIP-44 payloads; `nsec` never enters `localStorage`/`sessionStorage`; unit tests pass.
- [x] **T-15.9 [P1]** **Provider Task Claim, Result & `kind:31990` Announcement Publisher** (`apps/dashboard/`):
  - Enable providers to claim open `kind:5000`/`5050` tasks (`kind:7000`), publish `kind:6000`/`6050` results (plaintext or NIP-44 E2EE) or failures directly from Claimable Tasks and Job Detail Drawer, and publish/update `kind:31990` service announcements from Provider Onboarding.
  - *DoD:* Event builders and publish flows covered by unit tests; UI wired to active signer & relays with clear status feedback.
- [x] **T-15.10 [P2]** **Relay Job Cancellation (`kind:5`)** (`apps/dashboard/`):
  - Broadcast a signed NIP-09 `kind:5` deletion/cancellation event when a user cancels a relay-published job from the Job Detail Drawer (in addition to HTTP API cancellation).
  - *DoD:* Cancelling a Nostr-backed job publishes `kind:5` with `["e", eventId]` and updates local job state cleanly.
- [x] **T-15.11 [P2]** **NIP-05 Verification Check** (`apps/dashboard/`):
  - Verify `profile.nip05` against `https://<domain>/.well-known/nostr.json?name=<local>` and display a verified badge in `ProfileCard`.
  - *DoD:* Unit tests cover parsing/matching/mismatch/invalid inputs; badge updates reactively on profile load.
- [x] **T-15.12 [P2]** **NIP-65 Relay List Sync (`kind:10002`)** (`apps/dashboard/`):
  - Fetch/import and publish the user's preferred read/write relay list (`kind:10002`) directly from the Relay Manager.
  - *DoD:* Unit tests cover `r` tag parsing (`read`/`write`/both) and template building; UI exposes Sync & Publish buttons.
- [x] **T-15.13 [P2]** **Hub `kind:31995` Manifest Publisher** (`apps/dashboard/`):
  - Allow operators to publish new model, dataset, or LoRA adapter manifests (`kind:31995`) with SHA-256, license, mirrors, and tags directly from the Hub view.
  - *DoD:* Template matches `parseHubManifestEvent` schema; unit tests pass; modal form validates required fields.

---

## EPIC-16: Multimodal & General Service Worker Plugins

**Goal:** Support **embedding, file-transform, OCR, transcribe, scrape, and image-gen** across the BitOS Marketplace without bloating `bitos-ai-core` or Raspberry Pi edge builds. Core lightweight tasks run natively in Rust; heavy/multimodal tasks run as pluggable sidecar workers exchanging **Blossom (BUD-01) SHA-256 hashes** over Nostr `kind: 31990 / 5000 / 6000 / 7000`.

- [x] **T-16.1 [P1]** **Native Embeddings Engine & OpenAI `/v1/embeddings` API** (`bitos-ai-infer`, `bitos-ai-api`):
  - Expose pooling/embedding extraction from `TransformerLM` (mean/last-token pooling + optional L2 norm) and add `POST /v1/embeddings` compatible with OpenAI SDKs.
  - Advertise `service: embedding` via `kind: 31990` for local/distributed RAG (EN/TH/LO).
  - *DoD:* Unit/API tests verify deterministic normalized vectors, batching, and OpenAI-shaped JSON response.
- [x] **T-16.2 [P1]** **Native `file-transform` Swarm Service** (`bitos-ai-data`, `bitos-ai-net`, `bitos-ai-cli`):
  - Expose document cleaning, format conversion (`.txt`/`.md`/`.json`/`.csv`/`.parquet`), and chunking as a reusable `service: file-transform` worker compatible with `split: true` Swarm jobs and Blossom inputs/outputs.
  - *DoD:* E2E test splits a document batch across 2+ workers, verifies SHA-256 output hashes, and returns aggregated chunks.
- [x] **T-16.3 [P1]** **Pluggable `ocr` Sidecar Worker Spec & Reference Client** (`bitos-ai-net`, `scripts/workers/`):
  - Define wire contract for `service: ocr` (`kind: 5000` with Blossom image SHA-256 + `lang` param `lo,th,en` → `kind: 6000` extracted text/JSON bounding boxes).
  - Provide a lightweight external sidecar template (e.g. Python wrapping Tesseract / PaddleOCR) keeping Rust edge builds dependency-free.
  - *DoD:* Sidecar advertises `kind: 31990` (`service: ocr`), processes a sample image from Blossom, and publishes verified `kind: 6000` result.
- [x] **T-16.4 [P2]** **Pluggable `transcribe` Sidecar Worker (`per_sec` Audio-to-Text)** (`bitos-ai-net`, `scripts/workers/`):
  - Define contract for `service: transcribe` (Blossom audio SHA-256 input, `per_sec` or `per_request` pricing, `kind: 7000` partial progress → `kind: 6000` transcript/SRT).
  - *DoD:* Mock/sidecar worker (e.g. `whisper.cpp`) passes contract test with exact duration-based pricing calculation.
- [x] **T-16.5 [P2]** **Sandboxed `scrape` Sidecar Worker with SSRF Guard** (`bitos-ai-net`, `scripts/workers/`):
  - Define contract for `service: scrape` returning clean Markdown/JSON with strict URL allow/deny rules (block private RFC1918/loopback/metadata IPs, enforce response size and timeout caps).
  - *DoD:* Security tests verify loopback/private-IP URLs are rejected cleanly before fetching.
- [x] **T-16.6 [P2]** **Optional GPU `image-gen` Worker Adapter** (`bitos-ai-net`, `scripts/workers/`):
  - Define contract for `service: image-gen` (prompt/negative_prompt/size/seed → Blossom PNG/WebP SHA-256 output, `per_request` sats pricing) targeting GPU providers (`sd.cpp` / ComfyUI / Flux bridge).
  - *DoD:* GPU worker template advertises `hardware_class: gpu-cuda` + `service: image-gen` and returns a verified Blossom artifact hash in `kind: 6000`.

---

## EPIC-17: Multimodal Service Integration, SDK & Dashboard Parity

**Goal:** Close the remaining outer-layer integration gaps left after **EPIC-16** so `embedding`, `file-transform`, `ocr`, `transcribe`, `scrape`, and `image-gen` are first-class across the Dashboard UI, Rust/TypeScript/Python SDKs, CLI, and live backend adapters.

- [x] **T-17.1 [P1]** **Dashboard Service Type Parity** (`apps/dashboard/src/`):
  - Add `embedding`, `file-transform`, `ocr`, `transcribe`, and `scrape` alongside `image-gen` in `apps/dashboard/src/lib/types.ts` (`ServiceType`), `apps/dashboard/src/features/public/marketplace/marketplace-helpers.ts` (`SERVICE_OPTIONS`, labels/badges), `apps/dashboard/src/features/public/tasks/tasks-helpers.ts` (`JOB_SERVICE_OPTIONS`), `apps/dashboard/src/features/provider/tasks/claimable-helpers.ts`, `apps/dashboard/src/services/nostr-client.ts` (service normalization aliases), and `apps/dashboard/src/state/jobs.svelte.ts`.
  - *DoD:* Marketplace filters, Task Board, Claimable Tasks, and `kind: 31990` parsing handle all 6 EPIC-16 service types; unit tests pass (`npm run test` + `npm run check`).
- [x] **T-17.2 [P1]** **Service-Specific Task Composer & Blossom Input/Output UI** (`apps/dashboard/src/features/public/tasks/`):
  - Render dynamic parameter forms per service (`ocr`: `lang` `lo,th,en` + `format`; `transcribe`: `lang` + `format` `srt|txt|json` + `unit`; `scrape`: URL + `format`; `file-transform`: `from`/`to`/`chunk_size`/`clean`; `embedding`: `model`/`pooling`/`normalize`; `image-gen`: `negative_prompt`/`size`/`seed`/`format`/`steps`).
  - Support uploading input images/audio/documents to a configured Blossom server (`PUT /upload`), attaching verified `x` SHA-256 tags to `kind: 5000`, and previewing/downloading verified `kind: 6000` artifacts (text, Markdown, SRT, JSON, PNG/WebP).
  - *DoD:* Component/Vitest tests verify parameter serialization, SHA-256 tag attachment, and safe rendering of untrusted `kind: 6000` content.
- [x] **T-17.3 [P1]** **Rust, TypeScript & Python SDK Parity** (`crates/bitos-ai-sdk`, `sdks/typescript`, `sdks/python`):
  - Re-export `SERVICE_EMBEDDING`, `SERVICE_FILE_TRANSFORM`, `SERVICE_OCR`, `SERVICE_TRANSCRIBE`, and `SERVICE_SCRAPE` in `crates/bitos-ai-sdk/src/lib.rs` and `marketplace.rs`.
  - Add typed `embeddings()` client methods calling `POST /v1/embeddings` (single string or batch, optional `pooling`/`normalize`/`model`) in Rust (`ServerClient`), TypeScript (`BitosClient`), and Python (`BitosClient`).
  - *DoD:* Unit/mock-server tests pass in all three SDKs with OpenAI-compatible response parsing and error handling.
- [x] **T-17.4 [P1]** **CLI Service Discovery, Embeddings & Sidecar Runner Options** (`crates/bitos-ai-cli`):
  - Add `bitos-ai worker --service <list>` / capability advertisement flags and optional `bitos-ai worker sidecar <ocr|transcribe|scrape|image-gen>` wrapper options (or documented `Makefile` targets) to launch/supervise `scripts/workers/*.py` with `--relay`, `--nsec-env`, and `--blossom` without leaking secrets in process args or logs.
  - Add `bitos-ai embed` (or SDK example) targeting local model or `--endpoint <url>/v1/embeddings` with `--pooling`, `--normalize`, and `--json`.
  - *DoD:* `bitos-ai --help` documents the new options, config defaults follow existing precedence rules, and CLI tests verify flag validation and secret redaction.
- [x] **T-17.5 [P2]** **Server Capability Advertisement for Native `/v1/embeddings`** (`crates/bitos-ai-api`, `crates/bitos-ai-net`):
  - Expose whether the loaded model supports embeddings in `GET /v1/node/status` and optionally advertise `service: embedding` in `kind: 31990` when `bitos-ai serve` / `nostr dvm` runs with an embedding-capable model.
  - *DoD:* API test verifies `capabilities` includes `embedding` only when supported by the active service; `kind: 31990` matches `crates/bitos-ai-net/src/services/embedding.rs`.
- [x] **T-17.6 [P2]** **Real Sidecar Backend Verification & Hardware Runbook** (`scripts/workers/`, `docs/RUN_AND_TEST.md`):
  - Add live integration tests/checklists for optional real backends: Tesseract/PaddleOCR (`ocr_worker.py`), `whisper.cpp` (`transcribe_worker.py`), live HTTP allowlist (`scrape_worker.py`), and `sd.cpp`/ComfyUI (`image_gen_worker.py`), plus Blossom upload/fetch round-trip with a running `bitos-ai blossom` server.
  - *DoD:* Documented smoke commands pass against a local relay + `bitos-ai blossom` without adding heavy dependencies to `bitos-ai-core` or Raspberry Pi edge builds.
