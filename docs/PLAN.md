# Master Plan & Roadmap — BitOS Intelligence (`bitoslabs/bitos-ai`)

**BitOS Intelligence** is an open-source, **Local-First · Native Rust · Decentralized Compute** AI infrastructure designed for both **research** (building native LLMs from scratch) and **production** (running private local models, OpenAI-compatible servers, Raspberry Pi / idle-compute clusters, and Nostr-coordinated AI networks).

See [`docs/adr/ADR.md`](./adr/ADR.md) for architectural decisions and [`docs/EPICS_AND_TASKS.md`](./EPICS_AND_TASKS.md) for the full 12-Epic developer backlog.

---

## 1. Repository & Workspace Structure

```text
bitos-ai/
├── Cargo.toml                  # 13-crate Cargo Workspace (Apache-2.0)
├── README.md
├── CONTRIBUTING.md
├── SECURITY.md
├── configs/
│   └── default.toml            # Full system config schema
├── crates/
│   ├── bitos-ai-core/          # Tensor, Shape, DType, Storage, Autograd, core ops
│   ├── bitos-ai-backend/       # Backend trait, CPU/SIMD, Metal, CUDA, wgpu, Candle/Burn adapters
│   ├── bitos-ai-tokenizer/     # Byte-level BPE Trainer, Encoder/Decoder, Chat Templates
│   ├── bitos-ai-model/         # Transformer (RoPE, GQA, SwiGLU, KV-Cache), External Loader, Registry
│   ├── bitos-ai-store/         # Local model store: paths, registry v2, atomic metadata, locking, runtime state
│   ├── bitos-ai-data/          # Ingestion, Cleaning, Dedup, WoT Nostr sync, mmap Shards, DataLoader
│   ├── bitos-ai-train/         # Optimizers, Pretraining, SFT, DPO, LoRA, Evaluation, DiLoCo
│   ├── bitos-ai-infer/         # Generation, Sampling, Streaming, Continuous Batching, Speculative Decoding
│   ├── bitos-ai-quant/         # INT8 (Q8_0) & INT4 (Q4_0 / Q4_K) quantization
│   ├── bitos-ai-net/           # Nostr (NIP-01/44/57/60/90), Blossom, LAN mDNS, QUIC P2P, Idle Worker
│   ├── bitos-ai-api/           # OpenAI-compatible HTTP/SSE & WebSocket API Gateway (Axum)
│   ├── bitos-ai-cli/           # Unified `bitos-ai` CLI
│   └── bitos-ai-sdk/           # Ergonomic Rust SDK (local/server/Nostr in <10 lines)
├── sdks/                       # Thin TypeScript (`sdks/typescript`) & Python (`sdks/python`) clients
├── models/                     # (gitignored weights + provenance README)
├── datasets/                   # (gitignored shards + provenance README)
├── examples/                   # Standalone examples (tensor, tokenizer, tiny-gpt)
├── benchmarks/                 # Criterion & end-to-end eval benchmarks
└── docs/
    ├── PLAN.md
    ├── EPICS_AND_TASKS.md
    ├── FEATURES_AND_OPTIONS.md
    ├── NOSTR_INTERNET_AI.md
    ├── ECOSYSTEM_AND_DASHBOARD.md
    ├── RUN_AND_TEST.md
    ├── E2E_MULTI_DEVICE.md
    ├── adr/ADR.md
    └── ...
```

---

## 2. Six-Layer Architecture

| Layer | Crates | Responsibility |
| :--- | :--- | :--- |
| **1. AI Core & Backends** | `bitos-ai-core`, `bitos-ai-backend` | Tensor, Autograd, hardware-agnostic `Backend` trait (CPU/SIMD/Metal/CUDA/wgpu + Candle/Burn adapters) |
| **2. Model Engine** | `bitos-ai-tokenizer`, `bitos-ai-model` | Multilingual BPE, Transformer (RoPE, GQA, SwiGLU, KV-Cache), External Model Loader & Registry |
| **3. AI Pipeline** | `bitos-ai-data`, `bitos-ai-train` | Dataset ingestion/dedup/shards, Pretraining, SFT, DPO, LoRA, Multi-dimensional Evaluation |
| **4. AI Runtime** | `bitos-ai-infer`, `bitos-ai-quant` | Fast generation, sampling, streaming, INT8/INT4 quantization, continuous batching, speculative decoding |
| **5. Network & API** | `bitos-ai-net`, `bitos-ai-api` | OpenAI-compatible API, Nostr Control Plane (NIP-90 DVM), QUIC P2P Data Plane, LAN `mDNS`, Idle Workers |
| **6. Ecosystem** | `bitos-ai-cli`, Hubs, Agents, SDK | Unified CLI, Model/Dataset Hubs, Compute Marketplace (Lightning/Cashu), AI Agent Runtime & SDK |

---

## 3. Delivery Milestones (`M0`–`M13`)

Following **ADR-008**, Local AI Runtime and Distributed Inference are delivered *before* Distributed Training and Marketplace/Agent layers:

| Milestone | Deliverable | Epics |
| :--- | :--- | :--- |
| **M0: Foundation** | Compiling 12-crate workspace, `Backend` trait skeleton, CI, ADRs, and full engineering backlog | EPIC-01 |
| **M1: Native Tensor & Tiny GPT** | Pure-Rust Tensor/Autograd + BPE Tokenizer + `Nano` Transformer training locally on CPU | EPIC-02, EPIC-03, EPIC-04 |
| **M2: Local AI Runtime & API** | External model loading (`safetensors`/`GGUF`), INT8/INT4 quantization, CLI chat & OpenAI-compatible API | EPIC-04, EPIC-07, EPIC-08 |
| **M3: Training & Eval Infrastructure** | Data pipeline (`mmap` shards, dedup), Pretrain/SFT/DPO/LoRA, Evaluation suite (PPL, TH/EN, Reasoning, Hallucination) | EPIC-05, EPIC-06 |
| **M4: Nostr DVM & Worker Network** | NIP-90 DVM, NIP-44 E2EE, Node Discovery, Blossom storage, Raspberry Pi + Idle-Compute worker pool, Lightning/Cashu | EPIC-09, EPIC-10 (edge/idle) |
| **M5: Distributed Inference** | QUIC P2P (`quinn`, TLS 1.3), LAN `mDNS` + Internet Pipeline Parallelism, Edge+Cloud Speculative Decoding | EPIC-10 (inference) |
| **M6: Distributed Training** | WAN-resilient DiLoCo training and community LoRA Swarm merging over QUIC + Nostr + Blossom | EPIC-10 (training) |
| **M7: AI Ecosystem & Agents** | Model Hub, Dataset Hub, Compute Marketplace scheduler/billing, AI Agent Runtime (tools/memory), Developer SDK | EPIC-11 |
| **M8: Production System Support** | Local model store (`bitos-ai-store`), `doctor`/`ps`/`bench`, probes, Prometheus `/metrics`, HTTP hardening, multi-model LRU, packaging | EPIC-12 |
| **M9: True Zero-Copy Runtime & Multi-Node CLI/E2E** | True zero-copy `mmap` weight backing (`safetensors`/GGUF/quantized) without `Vec<f32>` copy on inference, CLI wiring for Pipeline Parallelism & DiLoCo, automated multi-process & real multi-device E2E test harness | EPIC-13 |
| **M10: Decentralized General Compute, IoT & Split-Sats Marketplace** | 4-role open compute/IoT marketplace (Provider, Consumer, Contributor/Free, Pool/Swarm), generalized Nostr `31990`/`5000`/`6000` schema, chunked split/aggregate jobs, automated multi-recipient Split Sats (LNbits / NWC NIP-47), and ESP32/edge gateway bridge | EPIC-14 |
| **M11: Ecosystem Web Dashboard, Relay/Task Hub & Payment Portal** | Two-tier UI (Embedded Node UI + `apps/dashboard` SPA/PWA), Join Relay manager, End-User Marketplace & Task Board, Provider Fleet Monitor, NWC/LNbits/Cashu Wallet & Split-Sats Ledger, and full-hub Docker stack | EPIC-15 |
| **M12: Multimodal & General Service Worker Plugins** | Native `embedding` (`/v1/embeddings`) and `file-transform` services, plus Blossom-backed pluggable sidecar workers for `ocr`, `transcribe`, sandboxed `scrape`, and optional GPU `image-gen` over Nostr `31990/5000/6000` | EPIC-16 |
| **M13: Multimodal Service Integration, SDK & Dashboard Parity** | Full Dashboard UI support (service filters, per-service param forms, Blossom upload/preview), Rust/TS/Python SDK `embeddings()` & `SERVICE_*` parity, CLI options (`embed`, worker sidecar flags), `/v1/node/status` embedding capability, and real backend runbooks | EPIC-17 |

> **Status (2026-12-23):** Milestones `M0`–`M13` are implemented. `M13` was closed by `EPIC-17` (`T-17.1`–`T-17.6`) and Dashboard Phase 9 (`D-09.1`–`D-09.3`). One dashboard follow-up remains partial: `D-08.2` (the Playwright suite is mock-first; its real-serve path is opt-in via `E2E_LIVE=1` against an externally started `bitos-ai serve`).
