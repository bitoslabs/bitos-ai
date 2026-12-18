# Coding Architecture & Engineering Rules — BitOS Intelligence

This document explains **which software architecture patterns fit a native Rust AI + Distributed System** (and why classic patterns like pure MVC or MVVM are *not* the right fit for the AI core).

---

## 1. Architecture Comparison: MVC vs. MVVM vs. Hexagonal + DOD + SRP

| Pattern | Best For | Fit for BitOS Intelligence |
| :--- | :--- | :--- |
| **Hexagonal (Ports & Adapters) + Clean Architecture** | Multi-crate Rust systems with swappable backends, APIs, and protocols | **Primary Architecture (Workspace-wide)** — keeps `bitos-ai-core` 100% isolated from HTTP, Nostr, QUIC, and GPU vendors. |
| **Data-Oriented Design (DOD)** | High-performance tensor math, quantization, KV-Cache, SIMD/GPU kernels | **Primary Pattern for Hot Paths** (`core`, `backend`, `quant`, `infer`) — flat contiguous arrays, cache tiling, zero-copy views. |
| **SOLID (especially SRP & ISP)** | Modularity, testability, small focused crates/traits | **Core Coding Discipline** across every crate and module. |
| **Thin Controller → Service → Core (Clean HTTP)** | REST/WebSocket APIs | **Used inside `bitos-ai-api`** — Axum handlers stay thin and delegate immediately to `InferenceService` / `NetService`. |
| **MVC (Model-View-Controller)** | Traditional server-rendered web apps | **Not recommended** for AI engines (tightly couples domain math to request/view lifecycle). |
| **MVVM / Elm Architecture (TEA)** | Reactive Desktop/Web/TUI frontends | **Only for future UI apps** (e.g., `apps/playground` web/desktop GUI or `ratatui` TUI) — never inside core/engine crates. |

---

## 2. The Three-Pillar Architecture of BitOS Intelligence

### Pillar 1: Hexagonal Architecture (Ports & Adapters)
The **Core Domain** defines abstract traits (**Ports**). Infrastructure crates implement them (**Adapters**).

```text
                    ┌──────────────────────────────┐
                    │   Driving Adapters (Inputs)  │
                    │  bitos-ai-cli | bitos-ai-api │
                    │  Nostr DVM    | Agent Loop   │
                    └──────────────┬───────────────┘
                                   │ calls
                                   ▼
                    ┌──────────────────────────────┐
                    │     Application Services     │
                    │  bitos-ai-infer | -train     │
                    │  bitos-ai-model | -data      │
                    └──────────────┬───────────────┘
                                   │ depends on traits (Ports)
                                   ▼
                    ┌──────────────────────────────┐
                    │   Pure Domain (bitos-ai-core)│
                    │  Tensor, Shape, DType, Ops   │
                    └──────────────▲───────────────┘
                                   │ implemented by
                    ┌──────────────┴───────────────┐
                    │  Driven Adapters (Outputs)   │
                    │  bitos-ai-backend (CPU/Metal │
                    │  /CUDA/Candle) | Storage     │
                    │  QUIC P2P | Blossom | Relays │
                    └──────────────────────────────┘
```

**Why this wins for BitOS Intelligence:**
- Swap `CpuBackend` ↔ `MetalBackend` ↔ `CudaBackend` ↔ `CandleBackend` without touching `bitos-ai-model` or `bitos-ai-train`.
- Run the exact same `InferenceService` behind a local CLI, an OpenAI HTTP server, a WebSocket endpoint, or a Nostr NIP-90 DVM.
- Unit-test all math, tokenization, and training loops offline in milliseconds without spinning up servers or relays.

---

### Pillar 2: Data-Oriented Design (DOD) in Compute Hot Paths
Traditional OOP (deep class hierarchies, per-object heap allocations, virtual dispatch per element) kills AI performance. Inside `bitos-ai-core`, `bitos-ai-backend`, `bitos-ai-quant`, and `bitos-ai-infer`:
- **Flat Contiguous Memory:** Store tensors in flat `Vec<T>` / aligned byte buffers with `(Shape, Strides, Offset)` metadata.
- **Zero-Copy Views:** `reshape`, `transpose`, `slice`, and `narrow` modify metadata (`Strides`/`Offset`) without copying memory until `.contiguous()` is explicitly needed.
- **Static Dispatch in Loops:** Use generics (`B: Backend`) or enum dispatch (`DeviceStorage::Cpu(...) | Metal(...)`) rather than `Box<dyn Op>` inside inner loops.
- **Cache-Friendly Kernels:** Tile matrix multiplications to fit L1/L2 CPU cache; parallelize outer loops with `rayon`; vectorize inner loops with SIMD (ARM NEON / AVX2).

---

### Pillar 3: SOLID & SRP (Single Responsibility Principle)
- **SRP at Crate Level:** Each of the 11 crates owns exactly one architectural concern.
- **SRP at Module Level:** Inside a crate, organize by cohesive responsibility:
  ```text
  crates/bitos-ai-core/src/
  ├── lib.rs        # Public exports & crate docs
  ├── error.rs      # Typed CoreError (thiserror)
  ├── dtype.rs      # DType enum & size/alignment helpers
  ├── shape.rs      # Shape, Strides, broadcasting rules
  ├── storage.rs    # Contiguous buffer abstraction
  ├── tensor.rs     # Tensor API & view operations
  ├── ops/          # Element-wise, matmul, reductions
  └── autograd/     # Tape, backward ops, grad check
  ```
- **ISP (Interface Segregation):** Keep traits small and composable (`Backend`, `Tokenizer`, `Sampler`, `Optimizer`, `DataSource`, `BlobStore`).
- **Composition over Inheritance:** Build Transformer layers by composing `RMSNorm`, `Attention`, `SwiGLU`, and `Linear` structs rather than deep trait hierarchies.

---

## 3. Standard Rust Coding Rules

1. **Error Handling:**
   - Library crates: `thiserror` with descriptive error variants (include expected vs. actual shapes/dtypes).
   - Binary crate (`bitos-ai-cli`): `anyhow` for ergonomic top-level error reporting.
   - Zero `.unwrap()` / `.expect()` in non-test library code.
2. **Type Safety:**
   - Use Newtypes (`TokenId(u32)`, `LayerIdx(usize)`, `NodeId([u8; 32])`) where mixing raw integers could cause subtle bugs.
   - Annotate pure constructors and fallible/important functions with `#[must_use]`.
3. **Concurrency:**
   - Keep `Backend` and `Model` weights `Send + Sync` (use `Arc` for shared immutable weights; keep mutable `KvCache` per-request).
   - Never block `tokio` async worker threads with CPU-bound inference/training — bridge via `spawn_blocking` or dedicated `rayon` pools.
4. **Documentation & Tests:**
   - Every public struct, trait, and function has a concise `///` doc comment.
   - Co-locate unit tests (`#[cfg(test)] mod tests`) inside each module; place multi-crate end-to-end tests in `tests/integration/`.
   - Run `cargo fmt`, `cargo clippy --workspace --all-targets`, and `cargo test --workspace` before every commit.
