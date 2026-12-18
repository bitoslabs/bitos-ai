# Architecture Decision Records (ADR) — BitOS Intelligence

This document records the core architectural decisions for **BitOS Intelligence** (`bitoslabs/bitos-intelligence`).

---

## ADR-001: Rust as Primary Language
- **Status:** Accepted
- **Decision:** Use Rust across the entire AI infrastructure.
- **Rationale:** Memory safety, native performance, strong type system, fearless concurrency, zero-runtime single-binary deployment for both cloud servers and Raspberry Pi / edge devices.

## ADR-002: Hybrid Compute Engine
- **Status:** Accepted
- **Decision:** Build a native Rust Tensor & Autograd core (`bitos-ai-core`) while supporting optional optimized external backends (`Candle` / `Burn` adapters) in `bitos-ai-backend`.
- **Rationale:** Preserves full architectural independence and research clarity while accelerating production inference without rebuilding every GPU kernel from day one.

## ADR-003: Backend Abstraction & Core Isolation
- **Status:** Accepted
- **Decision:** All compute implementations (`CpuBackend`, `MetalBackend`, `CudaBackend`, `WgpuBackend`, `Candle`/`Burn` adapters) implement a common `Backend` trait. `bitos-ai-core` must **never** depend on Network, API, CLI, or application crates.
- **Rationale:** Models remain hardware-agnostic; CPU-first development works immediately on any machine.

## ADR-004: Nostr-First Control Plane, Direct P2P/Blob Data Plane
- **Status:** Accepted
- **Decision:** Use Nostr relays for identity (`npub`), worker discovery, NIP-90 DVM job coordination, signaling, and payment coordination. Never transport large tensors, weights, or gradients inside Nostr events — use QUIC (`iroh`/`quinn`) for P2P tensor streams and Blossom (BUD-01) / object storage for large blobs.
- **Rationale:** Respects relay payload/rate limits while keeping coordination fully decentralized. Private prompts must use NIP-44 E2EE.

## ADR-005: Local-First Architecture
- **Status:** Accepted
- **Decision:** Every core AI capability (tokenization, training, inference, chat) must run 100% locally and offline before requiring servers or distributed clusters.
- **Rationale:** Privacy, zero cloud cost, offline development, and deterministic testing.

## ADR-006: Code, Model & Dataset License Separation
- **Status:** Accepted
- **Decision:** Source code is licensed under **Apache-2.0**. Model weights and datasets are distributed separately with explicit provenance, version, license, and SHA-256 integrity metadata.
- **Rationale:** Open-source code does not imply identical licensing for third-party weights or training corpora.

## ADR-007: OpenAI-Compatible API Layer
- **Status:** Accepted
- **Decision:** Expose an OpenAI-compatible HTTP/SSE gateway in `bitos-ai-api` as an interoperability layer, never as a dependency of `bitos-ai-core`.
- **Rationale:** Immediate compatibility with existing chat UIs, SDKs, and developer tools.

## ADR-008: Distributed Inference Before Distributed Training
- **Status:** Accepted
- **Decision:** Prioritize distributed inference (NIP-90 DVM, LAN/Internet worker pools, Pipeline Parallelism) before distributed training (DiLoCo, LoRA Swarm).
- **Rationale:** Distributed inference is simpler to partition, immediately useful for a compute marketplace, and establishes the P2P/Nostr networking primitives needed later for WAN training.
