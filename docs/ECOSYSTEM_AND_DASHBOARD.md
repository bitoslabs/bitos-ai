# BitOS Ecosystem, Web Dashboard & Payment System Architecture

Master design document for the full **BitOS Intelligence Ecosystem**: Web & Node Dashboards, Relay & Task Boards, End-User & Provider portals, Lightning/Cashu Payment flows, and the complete repository folder structure.

Aligned with [`docs/PLAN.md`](./PLAN.md), [`docs/NOSTR_INTERNET_AI.md`](./NOSTR_INTERNET_AI.md), and [`docs/EPICS_AND_TASKS.md`](./EPICS_AND_TASKS.md) (`EPIC-14` & `EPIC-15`).

---

## 1. Full Ecosystem Overview (5 Layers)

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ 5. APPS & DASHBOARDS (End-Users, Providers, Swarm & Hub Operators)         │
│    • Embedded Node UI (GET / on bitos-ai serve — offline/RPi-ready VanJS)  │
│    • Ecosystem Web Portal (apps/dashboard — Marketplace, Relays, Wallet)   │
│    • CLI / TUI (bitos-ai) & SDKs (Rust / TypeScript / Python)              │
├────────────────────────────────────────────────────────────────────────────┤
│ 4. PAYMENT & TRUST LAYER (Bitcoin Sats + Reputation)                       │
│    • Lightning NWC (NIP-47) & LNbits Split Payments (BOLT11 / L402)        │
│    • Cashu Ecash (NIP-60/61) instant pay-per-token                         │
│    • Escrow Ledger (1-to-1 & Multi-Node Split Settlement) + NIP-32 Trust   │
├────────────────────────────────────────────────────────────────────────────┤
│ 3. MARKETPLACE & SWARM COORDINATOR (bitos-ai-api + bitos-ai-net)           │
│    • Service & Hardware Discovery (kind: 31990)                            │
│    • Job Board, Chunk Split/Claim/Verify/Aggregate (kind: 5000/5050/6000)  │
│    • Model Hub, Dataset Hub & LoRA Swarm Index (Blossom BUD-01)            │
├────────────────────────────────────────────────────────────────────────────┤
│ 2. CONTROL & DATA PLANES                                                   │
│    • Nostr Relays (NIP-01/44/57/60/90) + LAN mDNS Discovery                │
│    • QUIC P2P Tensor Transport (quinn/iroh, TLS 1.3) + Blossom Blobs       │
├────────────────────────────────────────────────────────────────────────────┤
│ 1. COMPUTE & EDGE NODES                                                    │
│    • PC / Mac / GPU Servers (bitos-ai full)                                │
│    • Raspberry Pi / Edge Gateways (bitos-ai edge profile, Q4/Q8 mmap)      │
│    • ESP32 / Microcontrollers (lightweight Nostr JSON or RPi Bridge)       │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Two-Tier Web & Dashboard Strategy

To preserve BitOS's **Local-First & Edge/Raspberry Pi** philosophy while still delivering a rich global marketplace experience, the UI is split into **two complementary tiers**:

### Tier 1 — Embedded Local Node UI (`crates/bitos-ai-api/src/ui/`, served at `GET /`)
- **Tech:** Zero-build VanJS (`van-1.6.2`), modular `css/` + `js/`, compiled into a single self-contained HTML by `build.rs` (already exists today!).
- **Best for:** Offline use, Raspberry Pi, local LAN servers, zero external CDN dependencies, strict CSP (`connect-src 'self'`).
- **Scope (Local Node Control):**
  - **Chat & Playground:** Streaming SSE/WS chat, model selector, sampling parameters.
  - **Node Status & Health:** Live `/health/ready`, `/metrics` summary (req/s, tokens/s, RAM/VRAM), loaded models & LRU status.
  - **Local Worker & Relay Quick Panel:** Start/stop idle-guard mode, view connected relays, view local `npub` and node capability status.

### Tier 2 — Full Ecosystem Web Dashboard (`apps/dashboard/`, Standalone Web App / PWA)
- **Tech:** **Svelte 5** (Runes) + **Vite** + **TypeScript** + **Tailwind CSS v4** + `nostr-tools` + `@getalby/sdk` (NWC) + `@cashu/cashu-ts` + `uPlot` + Biome/Vitest/Playwright. Builds to a lightweight static SPA/PWA that can be hosted anywhere (nginx/Caddy/Cloudflare Pages/RPi) without a Node.js backend, connecting directly to **Nostr Relays (WebSocket)**, **NIP-07 browser signers** (Alby / nos2x), **NWC wallets**, and **`bitos-ai-api` endpoints** (via `sdks/typescript`).
- **Best for:** Global & LAN Marketplace discovery, multi-node fleet management, public/private Task Boards, Swarm monitoring, and Lightning/Cashu payment workflows.

---

## 3. Core Dashboard Modules & User Journeys

### A. Identity & Relay Manager ("Join Relay")
- **Auth:**
  - **NIP-07 Browser Extension** (`window.nostr` — Alby, nos2x, Amber) — recommended, private key never enters app JS.
  - **Read-Only / Watch Mode** (`npub`) for monitoring fleets safely.
  - **Local Node API Key / NIP-98 HTTP Auth** for controlling owned `bitos-ai serve` instances.
- **Relay Management:**
  - Add/remove/toggle Nostr Relays (`wss://...` or local LAN relay `ws://192.168.x.x:7777`).
  - Live relay health table: RTT latency, connection state, event rate, Web-of-Trust (WoT) filter toggle.
  - One-click **Join Cluster / Pool** via invite `npub` or cluster ticket.

### B. End-User / Consumer Portal
1. **Marketplace Explorer:**
   - Browse live nodes from `kind: 31990` + `/v1/marketplace/workers`.
   - Filter by `service` (`llm-inference`, `image-gen`, `iot-sensor`, `data-relay`, `general-compute`), `mode` (`paid` / `free` / `pool`), `hardware` (`gpu`, `apple-m1`, `rpi5`, `esp32`), max price (sats), latency, and `reliability_bps`.
2. **Submit Task & Live Execution:**
   - **Interactive AI Chat:** Route to Local node, Paid DVM, or Free Community node with **NIP-44 E2EE** lock indicator.
   - **General / Swarm Task Composer:** Pick service type, input payload or Blossom file upload, set max `bid` (`0` for free), toggle `split: true` for Pool/Swarm execution.
   - **Live Job Tracker:** Real-time `kind: 7000` streaming feedback, per-chunk progress bar (`3/4 chunks verified`), final output download, and receipt verification.
3. **Model & Dataset Hub:**
   - Search community models, LoRA adapters, and datasets by ID/SHA-256, inspect license/provenance (`ADR-006`), and trigger `pull` to local node store.

### C. Provider & Contributor Dashboard
1. **Quick Onboarding ("Become a Provider / Contributor"):**
   - Generates exact CLI command or config snippet (`bitos-ai worker ...` / `bitos-ai nostr dvm ...` / `configs/node.toml`) for Mac, Linux, Windows, Raspberry Pi, or ESP32 bridge.
   - Choose mode: **Paid Provider** (set price in sats/1k-tokens or sats/request), **Free Contributor** (`price: 0`, earn NIP-32 reputation + Zaps), or **Swarm Pool Worker**.
2. **Fleet & Hardware Monitor:**
   - Live cards for all owned devices (e.g., Mac mini M1, Mac M1, Windows i3, Raspberry Pi 5, ESP32 sensors).
   - Shows online/idle/paused/busy status, compute benchmark score, CPU/RAM/Temp vs. idle-guard thresholds, and active layer slice (for Pipeline Parallelism).
3. **Open Task Board (Claimable Work):**
   - Live stream of incoming `kind: 5000` / `5050` jobs and open Swarm chunks matching the provider's capabilities, with auto-accept rules (min bid, max runtime, WoT allowlist).
4. **Earnings & Reputation Ledger:**
   - Sats earned (today / 7d / all-time), pending escrow, multi-node split payouts, Zaps received, and NIP-32 reputation history (`reliability_bps`).

---

## 4. Payment & Settlement System Architecture

### Supported Payment Flows
| Flow | Mechanism | Best Use Case |
| :--- | :--- | :--- |
| **1. Free / Community (`0 sats`)** | `price: 0`, optional **NIP-13 PoW** anti-spam, **NIP-32** reputation + optional **NIP-57 Zap** tip | Open community pools, public IoT sensors, research clusters |
| **2. Pay-Per-Job (Lightning)** | **BOLT11 Invoice** in `kind: 7000` / `6000` or **L402** HTTP challenge, auto-paid via **NWC (NIP-47)** | Single-node AI inference, general compute, file/API jobs |
| **3. Pay-Per-Token (Cashu Ecash)** | **NIP-60/61** bearer ecash tokens attached directly to job request | Ultra-low-latency streaming micropayments (sub-cent per 1k tokens) |
| **4. Swarm Split Sats (Multi-Node)** | Consumer locks max budget in **Escrow** → Coordinator verifies `N` chunks → **LNbits Split Payments** or batched **NWC** pays each worker proportionally | Large jobs split across multiple Raspberry Pis, PCs, and volunteer nodes |

### Payment Lifecycle & Safety Rules
1. **Lock / Quote:** Consumer sets `max_bid_msats`; Coordinator locks escrow (or verifies attached Cashu/preimage).
2. **Execute & Verify:** Workers return results (`kind: 6000`/`6050`) + checksum/proof; Coordinator runs verification (exact match / quorum / spot-check).
3. **Settle / Refund:**
   - Verified chunks → release proportional msats to each worker's Lightning address / NWC / LNbits wallet; exact integer msats accounting (no rounding leak).
   - Timed-out or invalid chunks → reassign chunk; if parent job fails or expires (`escrow_timeout_ms`), auto-refund remaining escrow to consumer.
4. **Security:**
   - Never persist raw `nsec` or NWC connection URIs in plaintext browser `localStorage` or server logs.
   - All admin/payout endpoints require scoped admin auth (`T-12.9`) or cryptographic NIP-98 signature verification.

---

## 5. Complete Repository & Folder Structure

Designed to keep the Rust workspace lean (`bitos-ai-core` stays zero-dep, edge builds stay tiny) while cleanly housing the web dashboard, SDKs, firmware specs, and deployment manifests:

```text
bitos-ai/
├── Cargo.toml                          # Rust workspace (crates/* only)
├── Makefile                            # Unified build, test, e2e & dev shortcuts
├── device.md                           # Local physical cluster inventory & configs
├── configs/
│   ├── default.toml                    # Canonical full config schema
│   ├── mac-m1.toml                     # Apple Silicon preset
│   ├── windows-i3.toml                 # Windows CPU preset
│   └── rpi5-edge.toml                  # Raspberry Pi edge/gateway preset (planned)
│
├── crates/                             # Core Rust Workspace (Hexagonal + DOD)
│   ├── bitos-ai-core/                  # Pure Tensor, Autograd, Zero-Copy Storage (0 workspace deps)
│   ├── bitos-ai-backend/               # CPU/SIMD, Metal, CUDA, wgpu, Candle/Burn
│   ├── bitos-ai-tokenizer/             # Multilingual Byte-level BPE + Chat Templates
│   ├── bitos-ai-model/                 # Transformer, RoPE, GQA, KV-Cache, mmap Safetensors/GGUF
│   ├── bitos-ai-store/                 # Local Model Store, Registry v2, Locks, GC
│   ├── bitos-ai-data/                  # Ingestion, Dedup, WoT Nostr Sync, mmap Shards
│   ├── bitos-ai-train/                 # Pretrain, SFT, DPO, LoRA, Eval, Mixed Precision
│   ├── bitos-ai-infer/                 # Generation, Sampling, Batching, Speculative
│   ├── bitos-ai-quant/                 # Q8_0, Q4_0, Q4_K quantization
│   ├── bitos-ai-net/                   # Nostr (NIP-01/44/57/60/90), Blossom, mDNS, QUIC, Marketplace
│   │   └── src/
│   │       ├── nostr/                  # keys, event, relay_pool, discovery (31990), dvm, nip44, hub, incentives
│   │       ├── marketplace/            # types, registry, scheduler, escrow, coordinator, swarm (T-14.3), payments (T-14.4)
│   │       ├── p2p/                    # quic_transport, pipeline, diloco, lora_swarm, cert, signaling
│   │       └── worker/                 # idle_guard, mdns, runtime, scheduler, iot_bridge (T-14.6)
│   ├── bitos-ai-api/                   # Axum OpenAI + Marketplace + Blossom + Metrics + Embedded UI
│   │   └── src/
│   │       ├── routes.rs, marketplace.rs, blossom.rs, ws.rs, metrics.rs, security.rs
│   │       └── ui/                     # Tier-1 Embedded Node UI (VanJS, offline/RPi-ready)
│   │           ├── index.html
│   │           ├── bundle.manifest
│   │           ├── css/                # tokens, layout, sidebar, conversation, inspector, responsive
│   │           ├── js/                 # app, api, state, theme, ui/* (chat + node/worker panels)
│   │           └── vendor/             # van-1.6.2.nomodule.min.js
│   ├── bitos-ai-cli/                   # Unified `bitos-ai` binary (composition root)
│   └── bitos-ai-sdk/                   # Ergonomic Rust SDK
│
├── apps/                               # Standalone Frontend Applications (outside Cargo workspace)
│   └── dashboard/                      # Tier-2 Ecosystem Web Dashboard & Marketplace Portal (T-15.x)
│       ├── package.json
│       ├── vite.config.ts
│       ├── public/                     # PWA manifest, icons
│       └── src/
│           ├── main.ts                 # App entrypoint & router
│           ├── state/                  # Reactive stores (auth, relays, nodes, jobs, wallet)
│           ├── services/
│           │   ├── nostr-client.ts     # Multi-relay WS pool, NIP-07 signer, kind 31990/5000/6000/7000
│           │   ├── api-client.ts       # Wraps sdks/typescript for bitos-ai-api & Blossom
│           │   └── payment-client.ts   # NWC (NIP-47), LNbits, Cashu Ecash client adapters
│           ├── features/
│           │   ├── auth/               # NIP-07 login, npub watch mode, API key / NIP-98
│           │   ├── public/             # End-User / Consumer (marketplace, chat, tasks, hub)
│           │   ├── owner/              # Node Owner / Admin (models load/unload/LoRA, settings)
│           │   ├── provider/           # Provider & Contributor (fleet, claimable tasks, onboarding)
│           │   ├── monitor/            # System Monitor (metrics, health, relays & WoT)
│           │   └── wallet/             # Balance, escrow locks, split-sats ledger, Zap history
│           └── components/             # Shared UI primitives (tables, charts, toasts, modals)
│
├── sdks/                               # Thin Client SDKs
│   ├── typescript/                     # Used by apps/dashboard & external web/Node apps
│   └── python/                         # Python client for notebooks & automation
│
├── firmware/                           # Lightweight Edge / MCU Clients (outside Cargo workspace, T-14.6)
│   └── esp32-nostr-node/               # Reference ESP32 Nostr JSON (kind 31990/5000/6000) + RPi bridge spec
│
├── deploy/                             # Production Packaging & Relay/Hub Stacks (T-12.11 / T-15.7)
│   ├── docker/                         # Dockerfile (bitos-ai), Dockerfile.dashboard, docker-compose.hub.yml
│   └── systemd/                        # bitos-ai-serve.service, bitos-ai-worker.service
│
├── scripts/                            # Build, dataset, external-HDD & E2E helper scripts
└── docs/                               # Architecture, Roadmap, ADRs, Runbooks
    ├── PLAN.md
    ├── EPICS_AND_TASKS.md
    ├── CODING_ARCHITECTURE.md
    ├── NOSTR_INTERNET_AI.md
    ├── ECOSYSTEM_AND_DASHBOARD.md      # This document
    ├── E2E_MULTI_DEVICE.md
    ├── RUN_AND_TEST.md
    ├── FEATURES_AND_OPTIONS.md
    └── adr/ADR.md
```

---

## 6. Phased Delivery Roadmap for the Ecosystem

- **Phase 1 — Embedded Node UI + Marketplace API Bridge (`T-15.1`, `T-15.2`):**
  - Extend `bitos-ai-api` with dashboard-friendly read/stream endpoints (`/v1/node/status`, `/v1/marketplace/events` SSE, `/v1/relays`, `/v1/payments/ledger`) and CORS allowlist (`T-12.9`).
  - Add compact **Node & Worker Status** tab inside the existing embedded VanJS UI (`crates/bitos-ai-api/src/ui/`).
- **Phase 2 — Standalone Ecosystem Dashboard MVP (`T-15.3`, `T-15.4`):**
  - Scaffold `apps/dashboard/` with NIP-07 auth, Relay Manager ("Join Relay"), Service Marketplace Explorer (`kind: 31990` + API), and End-User Task Submission + Live Tracker.
- **Phase 3 — Provider Fleet, Swarm Task Board & Live Payments (`T-15.5`, `T-15.6`, `T-15.7`):**
  - Add Provider Fleet Monitor, Claimable Swarm Task Board, Wallet & Split-Sats Ledger (NWC / LNbits / Cashu), Model/Dataset Hub browser, and one-command `docker-compose.hub.yml` (Relay + Blossom + `bitos-ai serve` + Dashboard).
