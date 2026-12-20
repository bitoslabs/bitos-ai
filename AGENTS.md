# AGENTS.md — BitOS Intelligence (`bitoslabs/bitos-ai`)

Instructions and engineering rules for AI coding agents and human contributors working on **BitOS Intelligence**.

---

## 1. Project Identity & Mission
- **Name:** BitOS Intelligence (`bitos-ai`)
- **Vision:** Open Intelligence Infrastructure — *Local-First · Native Rust · Decentralized Compute (Nostr + QUIC P2P + Raspberry Pi / Edge)*
- **License:** Apache-2.0 (source code only; model weights & datasets carry separate provenance/licenses per `ADR-006`).
- **Key Docs:**
  - `docs/PLAN.md` — Master roadmap & milestones (`M0`–`M7`)
  - `docs/EPICS_AND_TASKS.md` — Full task backlog (`EPIC-01`..`EPIC-12`, `T-01.1`..`T-12.12`)
  - `docs/CODING_ARCHITECTURE.md` — Architecture patterns (Hexagonal + Data-Oriented Design + SOLID/SRP) & Rust coding rules
  - `docs/FEATURES_AND_OPTIONS.md` — Cargo features, CLI flags, config schema
  - `docs/NOSTR_INTERNET_AI.md` — Nostr Control Plane + QUIC Data Plane + Edge/Idle-Compute design
  - `docs/adr/ADR.md` — Architecture Decision Records (`ADR-001`..`ADR-008`)

---

## 2. Crate Map & Strict Dependency Boundaries

**Non-negotiable architectural rule:** Dependencies flow **inward** toward `bitos-ai-core`.

```text
bitos-ai-cli (composition root)
 ├── bitos-ai-api   (HTTP/SSE/WS adapter) ──▶ bitos-ai-infer, bitos-ai-net
 ├── bitos-ai-net   (Nostr/QUIC/mDNS/Worker) ──▶ bitos-ai-core, bitos-ai-infer, bitos-ai-train
 ├── bitos-ai-train (Pretrain/SFT/DPO/Eval) ──▶ bitos-ai-core, bitos-ai-model, bitos-ai-data
 ├── bitos-ai-infer (Generation/Sampling)   ──▶ bitos-ai-core, bitos-ai-model, bitos-ai-tokenizer, bitos-ai-quant
 ├── bitos-ai-quant (Q8_0/Q4_0/Q4_K)        ──▶ bitos-ai-core
 ├── bitos-ai-store (Model store/Registry)   ──▶ bitos-ai-model, bitos-ai-core
 ├── bitos-ai-data  (Shards/DataLoader)     ──▶ bitos-ai-tokenizer
 ├── bitos-ai-model (Transformer/Registry)  ──▶ bitos-ai-core
 ├── bitos-ai-backend (CPU/Metal/CUDA/etc.) ──▶ bitos-ai-core
 ├── bitos-ai-tokenizer (Byte-level BPE)    ──▶ (standalone)
 └── bitos-ai-core  (Tensor/Autograd/Math)  ──▶ (ZERO workspace deps)
```

- **NEVER** make `bitos-ai-core` depend on `bitos-ai-net`, `bitos-ai-api`, `bitos-ai-cli`, `tokio`, `axum`, or vendor GPU crates.
- **NEVER** put business logic or tensor math inside HTTP handlers (`bitos-ai-api`) or CLI argument parsing (`bitos-ai-cli`).
- **NEVER** transmit large tensors, weights, or gradients inside Nostr relay events (use QUIC P2P or Blossom per `ADR-004`).

---

## 3. Coding Rules (Rust & AI Systems)

### Error Handling & Safety
1. **No `.unwrap()` or `.expect()` in library crates** (`crates/bitos-ai-*` except `bitos-ai-cli` and `#[cfg(test)]`). Always return `Result<T, CrateError>`.
2. Use **`thiserror`** for typed errors in library crates; use **`anyhow`** only at the binary edge (`bitos-ai-cli`).
3. Validate tensor shapes, strides, and dtypes explicitly before indexing; never rely on silent panics.
4. Minimize `unsafe` code. Any `unsafe` block (e.g., SIMD intrinsics, `mmap`, FFI for Metal/CUDA) **must** include a `// SAFETY:` comment explaining the exact invariant.

### Performance & Data-Oriented Design
5. **Hot paths stay flat and static:** Keep tensor buffers contiguous (`Vec<T>` / flat slices). Never put `Box<dyn Trait>` dynamic dispatch inside inner matmul/attention loops.
6. **Zero-copy first:** Prefer borrowed slices (`&[f32]`), stride views (`reshape`/`transpose`), and `memmap2` for model weights and dataset shards.
7. **Async vs. Compute separation:** Never run heavy CPU/GPU matmul directly on a `tokio` async worker thread; offload compute to `rayon` or `tokio::task::spawn_blocking`.

### Modularity & Clean Code (SRP + Hexagonal)
8. **Single Responsibility (SRP):** One crate = one layer; one module = one cohesive domain concept. Keep files focused (~150–400 lines); split cleanly when a file grows beyond one responsibility.
9. **Small focused traits (ISP):** Define narrow traits (`Backend`, `Tokenizer`, `Sampler`, `DataSource`) rather than giant "God traits".
10. **Feature-gate optional dependencies:** Keep Raspberry Pi / edge builds lightweight (`--no-default-features --features "cpu,simd,q8,q4,lan-mdns,nostr,idle-guard"` must continue to compile).

### Testing & Verification
11. **Numerical accuracy:** Every new tensor/autograd op must include unit tests + a numerical gradient check (`(f(x+eps) - f(x-eps)) / 2eps`).
12. **Determinism:** Sampling, shuffling, and weight initialization must accept explicit seeds for reproducible tests.
13. **Privacy & Security:** Never log `nsec` private keys, API keys, or decrypted private user prompts. Enforce NIP-44 E2EE for private Nostr DVM jobs.

---

## 4. Standard Agent & Developer Workflow

Before finishing any task:
1. Reference the Task ID from `docs/EPICS_AND_TASKS.md` (e.g., `T-02.1`).
2. Keep changes scoped to the task — do not refactor unrelated crates.
3. Run the verification suite:
   ```bash
   cargo fmt --all -- --check
   cargo clippy --workspace --all-targets
   cargo test --workspace
   cargo check --workspace --all-features
   ```
4. Update the task checkbox (`[x]`) in `docs/EPICS_AND_TASKS.md` when the Definition of Done is met.
