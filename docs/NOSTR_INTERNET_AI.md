# Open-Internet, Edge & Nostr Distributed AI Architecture (`bitos-ai-net`)

Running AI inference and training across the open internet with **Nostr** introduces real-world constraints: high network latency, consumer bandwidth limits, NAT/firewalls, and Nostr relay event-size caps. This document defines the architecture to handle those constraints cleanly.

---

## 1. Control Plane (Nostr) vs. Data Plane (QUIC + Blossom)

> **Golden Rule:** Never transmit multi-megabyte activation tensors, gradients, or model weights directly inside Nostr relay events. Relays enforce strict payload limits (~64KB–512KB) and rate limits.

### Control Plane — Nostr Relays
- **Cryptographic Identity:** Every node and client uses a Nostr keypair (`npub` / `nsec`) instead of centralized accounts or API keys.
- **Node Discovery & Registry:** Compute nodes publish replaceable events advertising available models, quantization formats, layer ranges, free VRAM/RAM, latency, pricing, and P2P tickets.
- **Job Dispatch (NIP-90 DVM):** Clients submit inference or fine-tuning requests (`kind: 5050`), receive streaming status/partial tokens (`kind: 7000`), and collect final outputs (`kind: 6050`).
- **P2P Signaling:** Nodes exchange QUIC connection tickets over Nostr to establish direct peer-to-peer tunnels.

### Data Plane — QUIC P2P (`iroh` / `quinn`) + Blossom (BUD-01)
- **QUIC P2P (`iroh`):** Pure-Rust QUIC transport with built-in NAT traversal (hole punching + relay fallback) and TLS 1.3 encryption for low-latency tensor streaming between peers.
- **Blossom (BUD-01) / Content-Addressed Storage:** Store large artifacts (`.safetensors` weights, LoRA adapters, `.bin` dataset shards) on Blossom servers or IPFS and reference them by SHA-256 hash inside Nostr events.

---

## 2. Decentralized Inference Patterns

### A. Nostr NIP-90 Data Vending Machine (Simplest Entry Point)
- Clients publish a `kind: 5050` text-generation job request to one or more relays.
- Matching `bitos-ai` nodes process the request, stream partial tokens via `kind: 7000`, and publish the final result as `kind: 6050`.
- **Privacy:** Encrypt prompts and responses end-to-end with **NIP-44** so relays cannot inspect user data.

### B. Hybrid Edge + Nostr Speculative Decoding (Recommended)
- The user's local device runs a tiny `Nano` (10M–30M) draft model to propose 4–8 tokens locally.
- The draft batch is sent in a single round-trip to a larger remote/Nostr node (e.g., 1B–7B) for parallel verification.
- **Impact:** Reduces internet round-trips by **3x–5x**, making remote inference feel near-local.

### C. Pipeline Parallelism Across Volunteer Nodes (Petals-Style)
- Split Transformer layers across multiple internet nodes (e.g., Node A serves layers `0..11`, Node B serves `12..23`).
- Discover an available layer chain via Nostr, then stream quantized (`INT8` / `FP16`) intermediate activations peer-to-peer over QUIC.

---

## 3. Decentralized Training Over the Open Internet

Standard Data-Parallel training (All-Reduce every step) breaks down over internet latency. `bitos-ai` adopts communication-efficient methods designed for WAN/internet clusters:

### A. DiLoCo (Distributed Low-Communication Training)
- **Inner Loop:** Each worker trains locally with AdamW for $H$ steps (e.g., 200–500 steps) with zero network communication.
- **Sync:** Workers compute compressed pseudo-gradients (weight deltas), upload them via QUIC/Blossom, and announce the content hash on Nostr.
- **Outer Loop:** Pseudo-gradients are averaged using an outer Nesterov Momentum optimizer, producing updated weights for the next round.
- **Impact:** Cuts cross-internet bandwidth requirements by **100x–500x**.

### B. LoRA / Adapter Swarm
- Nodes share an immutable base model and independently train lightweight **LoRA adapters** (a few MB each) on specialized domains (e.g., Thai language, Rust code, scientific QA).
- Adapters are published to Blossom + indexed on Nostr, then combined via linear, TIES, or DARE merging.

### C. Live Nostr Training Corpus with Web of Trust (WoT)
- Stream public multilingual notes from Nostr relays into `bitos-ai-data`.
- **Anti-Spam:** Filter ingested notes through a **Web of Trust (WoT)** graph (trusted follow distance + Zap signals) to exclude bots and low-quality spam.

---

## 4. Security, Trust & Economic Incentives

1. **End-to-End Privacy (NIP-44):** Encrypt sensitive prompts and responses between client and compute provider.
2. **Verification & Reputation:** Use spot-checking or multi-node quorum voting for untrusted internet workers, and publish node quality scores via **NIP-32 (Labeling)**.
3. **Pay-Per-Token Micropayments:**
   - **NIP-57 (Lightning Zaps):** Pay satoshis per job or quota.
   - **Cashu Ecash (NIP-60 / NIP-61):** Attach instant, zero-fee bearer ecash tokens directly to NIP-90 job requests for sub-cent per-1k-token pricing without invoice round-trips.
4. **Anti-DoS:** Support **NIP-13 (Proof-of-Work)** difficulty gates for free-tier requests alongside `npub` allowlists and per-key rate limits.

---

## 5. Edge Devices, Raspberry Pi & Volunteer Idle-Compute Pools

Because `bitos-ai` compiles to a single, dependency-free native Rust binary (`aarch64` / `x86_64`), lightweight devices like **Raspberry Pi 4/5**, old laptops, mini-PCs, and idle desktops can all join the same compute network.

### A. Raspberry Pi & Low-Resource Edge Support
- **Zero-Bloat Static Binary:** Cross-compile for `aarch64-unknown-linux-gnu` / `musl` with **ARM NEON SIMD** and **INT4 (`Q4_K`) / INT8 (`Q8_0`)** quantization.
- **Role Specialization for Small Devices:** Even if a Raspberry Pi cannot train a 7B model alone, it excels as:
  - A **Mini Local AI Node** running quantized `Nano` (15M–125M) or `Small` models offline.
  - A **Pipeline Slice Worker** holding 1–4 quantized layers in a home cluster.
  - A **Speculative Draft Node** proposing fast draft tokens for a stronger GPU peer.
  - A **24/7 Coordinator, Nostr DVM Gateway, Data Collector, or Blossom Cache** consuming `< 5W` of power.

### B. "Join When Free CPU/GPU" (Idle-Compute Volunteer Mode)
Other users can safely share unused CPU or GPU cycles without slowing down their daily work:
- **Resource & Safety Guards:** Workers enforce strict limits (`--idle-only`, `--max-cpu 50%`, `--max-ram 2GB`, `--max-vram 4GB`, `--max-temp 70C`, `--pause-on-battery`).
- **Auto-Pause & Graceful Drain:** When the host becomes active (user starts a heavy app, battery drops, or temperature spikes), the worker pauses new job intake, finishes or hands off the current step cleanly, and marks its Nostr availability as `paused`.
- **Heterogeneous Weighted Scheduling:** On startup, every joining device runs a 2-second micro-benchmark (tokens/sec, GFLOPS, free RAM/VRAM, network RTT) and advertises its score. The coordinator assigns **proportional workloads** (e.g., an RTX GPU gets 24 layers or large DiLoCo batches; a Raspberry Pi gets 2 layers or a small data shard) so slow devices never bottleneck fast ones.
- **Dual Discovery (Home LAN + Global Internet):**
  - **Local LAN (`mDNS`):** Plug in multiple Raspberry Pis or laptops on the same Wi-Fi/Ethernet and they auto-discover each other with zero configuration.
  - **Open Internet (`Nostr + QUIC iroh`):** Any user worldwide can join a public or invite-only compute swarm using a cluster `npub`.

