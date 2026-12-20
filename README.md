# BitOS Intelligence

**Open Intelligence Infrastructure** — *Local-First · Native Rust · Decentralized Compute (Nostr + P2P)*

- **Repository:** `bitoslabs/bitos-ai`
- **License:** Apache-2.0 (source code; models & datasets carry separate provenance/licenses per ADR-006)
- **CLI Binary:** `bitos-ai`

## Documentation

- [BitOS Seed Model Family Naming & Roadmap Plan](docs/MODEL_FAMILY_PLAN.md)
- [BitOS Seed Model Family & Dataset Card](docs/BITOS_SEED.md)
- [BitOS Local Model Card](docs/BITOS_LOCAL.md)
- [Master Plan & Roadmap (`M0`–`M7`)](docs/PLAN.md)
- [Full System Epics & Developer Task Backlog (`EPIC-01`..`EPIC-12`)](docs/EPICS_AND_TASKS.md)
- [Architecture Decision Records (`ADR-001`..`ADR-008`)](docs/adr/ADR.md)
- [Coding Architecture & Rust Engineering Rules](docs/CODING_ARCHITECTURE.md)
- [AI Agent & Developer Instructions](AGENTS.md)
- [System Features, CLI Commands & Config Reference](docs/FEATURES_AND_OPTIONS.md)
- [Run, Test & Chat Guide (Makefile + Step-by-Step Workflow)](docs/RUN_AND_TEST.md)
- [Open-Internet, Raspberry Pi & Nostr Distributed AI Architecture](docs/NOSTR_INTERNET_AI.md)
- [Contributing Guide](CONTRIBUTING.md) · [Security Policy](SECURITY.md)

## Workspace Crates (`crates/`)

| Crate | Responsibility |
| :--- | :--- |
| `bitos-ai-core` | Tensor, Shape, DType, Storage, Autograd, core math ops |
| `bitos-ai-backend` | `Backend` trait, CPU/SIMD, Metal, CUDA, wgpu, optional Candle/Burn adapters |
| `bitos-ai-tokenizer` | Multilingual Byte-level BPE trainer, encoder/decoder, chat templates |
| `bitos-ai-model` | Decoder-only Transformer (RoPE, GQA, SwiGLU, KV-Cache), external model loader & Model Registry |
| `bitos-ai-store` | Local model store: home/XDG paths, registry v2, atomic metadata, locking, runtime state |
| `bitos-ai-data` | Ingestion, cleaning, deduplication, Nostr WoT collector, `mmap` shards, DataLoader |
| `bitos-ai-train` | AdamW, Pre-training, SFT, DPO, LoRA, evaluation benchmarks, DiLoCo |
| `bitos-ai-infer` | Autoregressive generation, sampling, streaming, continuous batching, speculative decoding |
| `bitos-ai-quant` | Post-training quantization (`Q8_0`, `Q4_0`, `Q4_K`) and quantized kernels |
| `bitos-ai-net` | Nostr (NIP-01/44/57/60/90), Blossom (HTTP/HTTPS), LAN `mDNS`, QUIC P2P (`quinn`, TLS 1.3), idle-compute worker |
| `bitos-ai-api` | OpenAI-compatible HTTP/SSE & WebSocket API gateway (`axum`) |
| `bitos-ai-cli` | Unified `bitos-ai` CLI (`train`, `lora`, `eval`, `chat`, `serve`, `blossom`, `nostr`, `worker`, `agent`, `hub`, `marketplace`, `p2p`) |
| `bitos-ai-sdk` | Ergonomic Rust SDK for local, HTTP/WS server (`bitos-ai-api`, including Marketplace + HTTPS + WebSocket chat), and Nostr NIP-90 inference; thin TypeScript/Python clients in `sdks/` (HTTP/SSE, WebSocket chat, Nostr DVM, Marketplace) |

## Quick Start

```bash
cargo check --workspace
cargo run -p bitos-ai-cli -- info
```
