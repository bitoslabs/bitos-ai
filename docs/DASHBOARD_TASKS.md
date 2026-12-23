# Dashboard Build Task Backlog — `apps/dashboard` (Svelte 5)

Dedicated, developer-ready task breakdown extracted from [`docs/EPICS_AND_TASKS.md`](./EPICS_AND_TASKS.md) (`EPIC-15`) and aligned with [`docs/ECOSYSTEM_AND_DASHBOARD.md`](./ECOSYSTEM_AND_DASHBOARD.md).

- **Target Path:** `apps/dashboard/` (outside Rust Cargo workspace)
- **Tech Stack (Locked):** **Svelte 5** (Runes: `$state` / `$derived` / `$effect`) · **Vite** · **TypeScript** · **Tailwind CSS v4** · **Lucide Svelte** · **`nostr-tools`** · **`@getalby/sdk`** (NWC NIP-47) · **`@cashu/cashu-ts`** · **`qrcode`** · **`uPlot`** · **Biome** · **Vitest** · **Playwright**
- **Tier-1 Embedded UI (Separate, Rust-bundled):** [`crates/bitos-ai-api/src/ui/`](../crates/bitos-ai-api/src/ui/) (VanJS, offline/RPi `GET /`)
- **Status:** `[ ]` Todo | `[/]` In Progress | `[x]` Done
- **Priority:** `P0` = Foundation / Blocker | `P1` = MVP / Core Flows | `P2` = Scale-out / Polish

---

## Overview & Delivery Phases

| Phase | Scope | Task IDs | Milestone |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Backend API Bridge & TypeScript SDK | `D-00.1`–`D-00.3` | Prerequisite (`T-15.1`) |
| **Phase 1** | Svelte 5 Scaffold, Design System, Shell & Routing | `D-01.1`–`D-01.4` | Core App (`T-15.3`) |
| **Phase 2** | Core Services (API, Nostr Relay Pool, Payments) & Stores | `D-02.1`–`D-02.4` | Live Data Layer (`T-15.3`) |
| **Phase 3** | Auth & Join Relay Manager | `D-03.1`–`D-03.3` | Identity & Network (`T-15.3`) |
| **Phase 4** | Public / End-User Views (Marketplace, Chat, Tasks, Hub) | `D-04.1`–`D-04.4` | Consumer MVP (`T-15.4`, `T-15.7`) |
| **Phase 5** | Provider & Contributor Views (Fleet, Tasks, Onboarding) | `D-05.1`–`D-05.3` | Supply Side (`T-15.5`) |
| **Phase 6** | Owner / Admin & System Monitor Views | `D-06.1`–`D-06.3` | Node Ops (`T-15.5`) |
| **Phase 7** | Wallet, Escrow & Split-Sats Payment Portal | `D-07.1`–`D-07.3` | Settlement (`T-15.6`) |
| **Phase 8** | Testing, Security, PWA & Docker Hub Packaging | `D-08.1`–`D-08.4` | Production (`T-15.7`) |
| **Phase 9** | Multimodal & General Service Support (`EPIC-16` Parity) | `D-09.1`–`D-09.3` | Follow-up (`T-17.1`, `T-17.2`) |

---

## Phase 0 — Backend API Bridge & SDK (`bitos-ai-api`, `sdks/typescript`)

- [x] **D-00.1 [P0]** **Node Status & Payment Ledger Endpoints** (`bitos-ai-api`):
  - Add `GET /v1/node/status` (hardware summary, loaded models, LRU state, worker idle-guard state, connected relay status, public `npub` — zero secrets).
  - Add `GET /v1/payments/ledger` (escrow entries, settlement records, split payout breakdown; redacted, admin/owner gated).
  - *DoD:* Both endpoints return typed JSON; unit/integration tests verify `401` without auth when configured and confirm no `nsec`/API key/NWC URI appears in responses.
  - *Status:* `serve` now attaches a populated node-status snapshot (public `npub` from `nsec_env`, configured relays, live models/LRU, hardware telemetry); `serve` itself does not start a relay pool or worker loop, so those fields report honest unavailable/disconnected states.
- [x] **D-00.2 [P1]** **Marketplace Live SSE Stream** (`bitos-ai-api`):
  - Add `GET /v1/marketplace/events` emitting typed SSE events (`worker_updated`, `job_updated`, `chunk_progress`, `settlement_recorded`, `relay_status`).
  - *DoD:* SSE reconnects cleanly with keep-alive heartbeats and does not hold coordinator mutex across `.await`.
- [x] **D-00.3 [P0]** **CORS & TypeScript SDK Extensions** (`bitos-ai-api`, `sdks/typescript`):
  - Ensure CORS allowlist (`T-12.9`) supports dev origin (`http://localhost:5173`) and configured production dashboard origins.
  - Extend `sdks/typescript/bitos-ai.ts` with typed methods for `nodeStatus()`, `marketplaceWorkers()`, `marketplaceJobs()`, `marketplaceEvents()` (SSE), `paymentsLedger()`, and `/v1/admin/*` model operations.
  - *DoD:* `sdks/typescript` tests pass covering all new methods and error shapes.

---

## Phase 1 — Svelte 5 Scaffold, Design System & App Shell (`apps/dashboard/`)

- [x] **D-01.1 [P0]** **Initialize Svelte 5 + Vite + TypeScript + Tailwind v4 Project**:
  - Create `package.json`, `vite.config.ts`, `tsconfig.json`, `index.html`, `biome.json`, `vitest.config.ts`.
  - Install dependencies: `svelte` (v5), `@sveltejs/vite-plugin-svelte`, `tailwindcss` v4, `@tailwindcss/vite`, `lucide-svelte`, `nostr-tools`, `@getalby/sdk`, `@cashu/cashu-ts`, `qrcode`, `uplot`.
  - Add scripts: `dev`, `build`, `preview`, `check`, `lint`, `format`, `test`, `test:e2e`.
  - *DoD:* `npm run build` produces a static `dist/` bundle with zero TypeScript errors and zero Node runtime dependency.
- [x] **D-01.2 [P0]** **Shared BitOS Design Tokens & Theme**:
  - Port color, spacing, radius, and typography tokens from `crates/bitos-ai-api/src/ui/css/tokens.css` into `apps/dashboard/src/styles/tokens.css` with dark/light mode support and Tailwind v4 `@theme` mapping.
  - *DoD:* Both Tier-1 embedded UI and Tier-2 dashboard share consistent BitOS visual tokens.
- [x] **D-01.3 [P0]** **Shared UI Primitives** (`apps/dashboard/src/components/`):
  - Build reusable Svelte 5 Rune components: `Button`, `Card`, `Badge`, `StatusDot`, `DataTable` (sort/filter/empty state), `Modal`/`Drawer`, `Tabs`, `ToastHost`, `CopyField`, `CodeBlock`, `QrCode`, `TimeSeriesChart` (`uPlot` wrapper with resize observer & cleanup).
  - *DoD:* Each component has clean TypeScript props via `$props()` and keyboard/ARIA accessibility for modals, tabs, and tables.
- [x] **D-01.4 [P0]** **App Shell, Navigation & Hash/History Router** (`apps/dashboard/src/App.svelte`):
  - Build responsive sidebar + top header with role-grouped navigation:
    - **Public:** Marketplace · Chat · Tasks · Hub
    - **Provider:** Fleet · Claimable Tasks · Onboarding
    - **Owner:** Models · Settings
    - **Monitor:** Metrics · Relays
    - **Wallet:** Balance & Split-Sats
  - Add header indicators: active identity (`npub` / Watch / Disconnected), connected relay count, connected node health dot, and theme switcher.
  - *DoD:* Mobile + desktop responsive layout works cleanly across all routes with zero full-page reloads.

---

## Phase 2 — Services & Reactive Stores (`src/services/`, `src/state/`)

- [x] **D-02.1 [P0]** **API Client Service** (`src/services/api-client.ts`):
  - Wrap `sdks/typescript` supporting multiple saved `bitos-ai serve` endpoints (LAN/remote/local), Bearer API key injection (memory/session only — never logged), and SSE auto-reconnect with exponential backoff.
  - *DoD:* Unit tests verify retry/backoff, `401`/`404`/`503` handling, and clean abort on unmount.
- [x] **D-02.2 [P0]** **Nostr Relay Pool & NIP-90/31990 Service** (`src/services/nostr-client.ts`):
  - Wrap `nostr-tools` (`SimplePool` + event validation) to:
    - Connect/disconnect dynamic relay lists and measure RTT latency.
    - Subscribe/parse `kind: 31990` (service/node capability, supporting `service`, `mode`, `price`, `hardware`).
    - Publish/subscribe `kind: 5000`/`5050` (job request), `kind: 7000` (streaming feedback), `kind: 6000`/`6050` (result).
    - Sign events via **NIP-07 (`window.nostr`)** and support **NIP-44 E2EE** decrypt/encrypt when available.
    - Verify event IDs and signatures before inserting into state.
  - *DoD:* Unit tests verify parsing of paid/free/pool/IoT `kind: 31990` and `kind: 5000`/`6000` events plus graceful relay disconnect handling.
- [x] **D-02.3 [P1]** **Payment Client Adapters** (`src/services/payment-client.ts`):
  - Implement narrow interfaces for:
    - **NWC (NIP-47)** via `@getalby/sdk` (`getBalance`, `payInvoice`, `makeInvoice`, `listTransactions`).
    - **Cashu Ecash (NIP-60/61)** via `@cashu/cashu-ts` (parse/verify/attach token metadata).
    - **LNbits Split Preview / Status** (read-only/proxied via backend to avoid exposing admin keys in browser).
  - *DoD:* All payment adapters use explicit mockable interfaces; zero secrets stored in plaintext `localStorage`.
- [x] **D-02.4 [P0]** **Svelte 5 Rune Stores** (`src/state/`):
  - Create modular `.svelte.ts` stores:
    - `auth.svelte.ts` — identity mode (`nip07` | `watch` | `none`), `npub`, active node API key (in-memory/session only).
    - `relays.svelte.ts` — relay list, status, RTT ms, event rate, WoT toggle.
    - `nodes.svelte.ts` — merged directory from `kind: 31990` + `/v1/marketplace/workers`.
    - `jobs.svelte.ts` — submitted jobs, live `kind: 7000` progress, Swarm chunk statuses, claimable task board.
    - `wallet.svelte.ts` — balances, active escrow locks, settlements, Zaps.
    - `ui.svelte.ts` — theme, sidebar open state, active endpoint, toast queue.
  - *DoD:* Deduplication by event ID / `worker_id` works deterministically; stores expose read-only derived selectors.

---

## Phase 3 — Auth & Join Relay Manager (`features/auth/`, `features/monitor/relays/`)

- [x] **D-03.1 [P0]** **Identity & Auth Dialog** (`src/features/auth/`):
  - Support 3 login modes: (1) **NIP-07 Browser Extension** (Alby / nos2x / Amber), (2) **Read-Only `npub` Watch Mode**, (3) **Node API Key / NIP-98 HTTP Auth** per `bitos-ai serve` endpoint.
  - Explicitly display warning that raw `nsec` should never be pasted into the dashboard.
  - *DoD:* Users can connect, switch nodes, inspect permissions (Public / Provider / Owner), and disconnect cleanly.
- [x] **D-03.2 [P1]** **Join Relay Manager** (`src/features/monitor/relays/`):
  - Add/remove/enable/disable relay URLs (`wss://...` and LAN `ws://192.168.x.x:7777`).
  - Show live connection state, RTT latency (`uPlot` sparkline), events/min, last error, and **Web of Trust (WoT)** filter toggle.
  - *DoD:* Adding an invalid URL fails with validation; healthy relays connect live and feed Marketplace discovery immediately.
- [x] **D-03.3 [P2]** **Cluster / Pool Invite Join Flow** (`src/features/monitor/relays/`):
  - Allow pasting a cluster `npub` or invite JSON/ticket to auto-add recommended relays and filter nodes/tasks belonging to that pool.
  - *DoD:* Joining a cluster scopes the Task Board and Fleet Monitor to the selected pool with one-click reset to global view.
  - *Status:* Implemented in `cluster-scope.ts` + shared `ClusterScopeBanner` using `cluster_npub`/pool metadata/tag matches; reset clears scope and invite relays.

---

## Phase 4 — Public / End-User Views (`src/features/public/`)

- [x] **D-04.1 [P1]** **Marketplace Explorer** (`src/features/public/marketplace/`):
  - Browse live nodes from `kind: 31990` + `/v1/marketplace/workers`.
  - Filter bar: `service` (`llm-inference`, `image-gen`, `iot-sensor`, `data-relay`, `general-compute`), `mode` (`paid` / `free` / `pool`), `hardware` (`gpu`, `apple-m1`, `rpi5`, `esp32`, `cpu-x86`), max price (sats), max latency, min `reliability_bps`, online-only toggle.
  - Node detail drawer with advertised models/quantizations, pricing unit, reputation score, and quick action ("Chat" / "Submit Task").
  - *DoD:* Filtering updates instantaneously with zero network stalls; clearly distinguishes `FREE (0 sats)` vs `PAID` vs `POOL`.
- [x] **D-04.2 [P1]** **Multi-Target AI Chat** (`src/features/public/chat/`):
  - Chat UI with target selector: **Local/Remote `bitos-ai serve`** (SSE streaming) or **Nostr NIP-90 DVM** (`kind: 5050/7000/6050`) with **NIP-44 E2EE** lock badge.
  - Sampling controls drawer (`temperature`, `top_p`, `max_tokens`), markdown rendering, stop/abort generation button, and per-message cost/latency badge.
  - *DoD:* Streams UTF-8 (Thai/Lao/EN/emoji) cleanly with abort support and zero dropped chunks.
- [x] **D-04.3 [P1]** **Task Submitter & Live Swarm Job Tracker** (`src/features/public/tasks/`):
  - Submit form for general-compute, IoT sensor query, or AI batch jobs: pick service, payload/input or Blossom hash, `bid` sats (`0` for free), `split: true|false` toggle for Pool/Swarm.
  - Live tracker showing job status timeline, `kind: 7000` streaming feedback, **Swarm chunk progress** (`k/N verified`, worker badges, retries), output viewer/download, and invoice/receipt link.
  - *DoD:* Handles free, single-provider paid, and multi-chunk Swarm job states including failed/refunded states.
- [x] **D-04.4 [P2]** **Model, Dataset & LoRA Hub Browser** (`src/features/public/hub/`):
  - Browse community models, datasets, and LoRA adapters from Nostr Hub index + Blossom SHA-256 metadata.
  - Display license/provenance (`ADR-006`), file size, SHA-256 checksum, mirrors, and one-click **"Copy CLI Pull Command"** / **"Pull to Connected Node"** (when Owner connected).
  - *DoD:* Search/filter by type, license, and tag works smoothly; verifies metadata schema before rendering.

---

## Phase 5 — Provider & Contributor Views (`src/features/provider/`)

- [x] **D-05.1 [P1]** **Fleet & Hardware Monitor** (`src/features/provider/fleet/`):
  - Card/table view of owned nodes (Mac mini M1, Mac M1, Windows i3, Raspberry Pi 5, ESP32 sensors).
  - Display status (`available` / `idle_only` / `busy` / `paused` / `offline`), compute benchmark score, CPU/RAM/VRAM/Temp vs. idle-guard thresholds, active model/layer slice, and `reliability_bps` reputation.
  - *DoD:* Real-time status updates via SSE/Nostr without flickering; highlights thermal/load pauses clearly.
  - *Status:* Fleet polls `/v1/node/status` (5s) + workers (15s) and listens to marketplace SSE `worker_updated`/`relay_status`; API `HardwareSummary` adds CPU/RAM/temperature when `sysinfo` can sample them (VRAM remains advertised capacity).
- [x] **D-05.2 [P1]** **Open Claimable Task Board** (`src/features/provider/tasks/`):
  - Live board of incoming `kind: 5000`/`5050` requests and open Swarm chunks matching the provider's advertised capabilities.
  - Filter by `paid`/`free`/`pool`, min bid (sats), service type, and WoT trust level; show auto-accept rule preview (read-only/config export until backend worker claim endpoint exists).
  - *DoD:* New matching events appear live with bid, payload size, deadline, and requester reputation.
- [x] **D-05.3 [P1]** **Provider / Contributor Onboarding Wizard** (`src/features/provider/onboarding/`):
  - 3-step generator: (1) choose device (`macOS`, `Linux`, `Windows`, `Raspberry Pi`, `ESP32 Bridge`), (2) choose role & mode (`paid` with price & unit / `free` contributor / `pool` swarm worker), (3) copy-ready CLI command + `config.toml` + `systemd` unit snippet.
  - *DoD:* Generated commands match actual `bitos-ai worker` / `bitos-ai nostr dvm` CLI flags and never embed secrets directly (uses env var placeholders).

---

## Phase 6 — Owner / Admin & System Monitor Views (`features/owner/`, `features/monitor/`)

- [x] **D-06.1 [P1]** **Owner Model Runtime Manager** (`src/features/owner/models/`):
  - Consume `/v1/admin/models`, `/v1/admin/models/load`, `/v1/admin/models/unload`, `/v1/admin/models/reload`, and `/v1/admin/models/lora`.
  - Show loaded models, memory/LRU status, default model badge, LoRA attachment form, and confirmation modal before unloading.
  - *DoD:* Gracefully locks/hides mutating actions when user is not authenticated with Owner/Admin key (`401`/`403` handled cleanly).
- [x] **D-06.2 [P1]** **Owner Settings & Security Summary** (`src/features/owner/settings/`):
  - Manage saved `bitos-ai serve` endpoints, inspect `/v1/admin/status` (readiness, limits, queue config, auth mode, CORS status), and copy redacted diagnostics checklist.
  - *DoD:* Displays masked auth state only — never reveals API keys or private tokens.
- [x] **D-06.3 [P1]** **System Metrics & Health Monitor** (`src/features/monitor/metrics/`):
  - Poll/parse `/health/live`, `/health/ready`, and Prometheus `/metrics` (when enabled).
  - Render `uPlot` time-series charts: Requests/sec, Latency (p50/p95), Tokens/sec, Active Requests, Queue Depth, and Loaded Models count.
  - *DoD:* Handles `/metrics` disabled (`404`/`403`) gracefully with clear setup hint; charts clean up intervals on route change.

---

## Phase 7 — Wallet, Escrow & Split-Sats Portal (`src/features/wallet/`)

- [x] **D-07.1 [P1]** **Wallet Connection & Balance Overview**:
  - Connect **NWC (NIP-47)** wallet (session-scoped connection with explicit clear/disconnect button) and display sat balance + payment rail status (Lightning / Cashu / Free).
  - *DoD:* Displays clear disconnected/mock states when no wallet is attached; never logs NWC secret URI.
- [x] **D-07.2 [P1]** **Active Escrow & Multi-Node Split-Sats Ledger**:
  - Render active escrow locks (job ID, locked msats, timeout countdown, rail) and completed settlement table with expandable **Split Payout Breakdown** showing exact msats paid per worker chunk (`0`-sat free contributors marked with NIP-32 reputation badge).
  - Add JSON/CSV export of ledger rows (redacted).
  - *DoD:* Split breakdown sums exactly to total settled msats (`0` rounding leak) and matches `/v1/payments/ledger`.
- [x] **D-07.3 [P2]** **Invoice QR & Zap Tip Modal**:
  - Render BOLT11 invoice QR code (`qrcode`) with copy button and payment status watcher, plus optional **NIP-57 Zap** tip flow for free community contributors.
  - *DoD:* Valid BOLT11 strings render scannable QR codes; expired invoices are flagged clearly.

---

## Phase 8 — Testing, Security, PWA & Packaging (`apps/dashboard/`, `deploy/`)

- [x] **D-08.1 [P1]** **Unit & Component Tests (Vitest)**:
  - Cover Nostr event parsing (`31990`, `5000`, `6000`, `7000`), marketplace filters, SSE reconnect, Prometheus text parser, split-sats rounding checks, and secret-redaction checks.
  - *DoD:* `npm run test` passes deterministically offline.
- [/] **D-08.2 [P1]** **End-to-End Tests (Playwright)**:
  - Test against a real `bitos-ai serve` instance (loopback ephemeral port) + mocked Nostr relay: login/watch mode, Marketplace filtering, Chat streaming, Monitor probes, Owner auth gating, and Wallet ledger view.
  - *DoD:* `npm run test:e2e` passes in headless Chromium with zero console errors or uncaught rejections.
  - *Status:* Mock-first Playwright suite is complete (auth, marketplace, chat, metrics, owner gating, wallet, shell); real-serve path is opt-in via `E2E_LIVE=1` against an externally started `bitos-ai serve` (not auto-spawned yet).
- [x] **D-08.3 [P1]** **Security & CSP Verification**:
  - Ensure strict Content Security Policy compatibility (no `eval`, safe markdown sanitization against XSS, no raw `nsec`/NWC secret persistence in `localStorage`).
  - *DoD:* Automated test verifies XSS payloads in Nostr event `content`/chat messages are escaped and `localStorage` contains zero secret fields.
- [x] **D-08.4 [P2]** **PWA Manifest, Dockerfile & Hub Compose Stack** (`apps/dashboard/public/`, `deploy/docker/`):
  - Add `manifest.webmanifest`, app icons, and offline shell caching (never cache `/v1/*` API responses or auth headers).
  - Create `deploy/docker/Dockerfile.dashboard` (multi-stage build → minimal non-root static nginx/Caddy) and `deploy/docker/docker-compose.hub.yml` (Nostr Relay + Blossom + `bitos-ai serve` + Dashboard).
  - *DoD:* `docker compose -f deploy/docker/docker-compose.hub.yml up` brings up the complete local marketplace hub with passing healthchecks.

---

## Phase 9 — Multimodal & General Service Support (`EPIC-16` / `T-17.1`–`T-17.2`)

- [x] **D-09.1 [P1]** **Expose All 6 EPIC-16 Service Types** (`src/lib/types.ts`, `marketplace-helpers.ts`, `tasks-helpers.ts`, `claimable-helpers.ts`, `nostr-client.ts`, `jobs.svelte.ts`):
  - Add `embedding`, `file-transform`, `ocr`, `transcribe`, and `scrape` alongside `image-gen` in `ServiceType`, Marketplace filter dropdowns, Task Board options, Claimable Tasks filter, and `kind: 31990` normalization aliases.
  - *DoD:* All 6 services appear with human-readable labels and filter deterministically in Marketplace and Tasks views.
- [x] **D-09.2 [P1]** **Service-Specific Parameter Forms in Task Composer** (`src/features/public/tasks/`):
  - Add typed form controls matching `scripts/workers/README.md`:
    - `ocr`: `lang` (`lo,th,en`), `format` (`markdown|json`)
    - `transcribe`: `lang`, `format` (`srt|txt|json`), `unit` (`per_sec|per_request`)
    - `scrape`: target URL, `format` (`markdown|json`), `ssrf_guard` (`strict`)
    - `file-transform`: `from`, `to`, `chunk_size`, `clean`, optional `split: true`
    - `embedding`: `model`, `pooling` (`mean|last_token`), `normalize`
    - `image-gen`: `negative_prompt`, `size` (`WxH`), `seed`, `format` (`png|webp`), `steps`
  - *DoD:* Submitted `kind: 5000` events emit exact `["param", key, value]` tags matching `crates/bitos-ai-net/src/services/*.rs`.
- [x] **D-09.3 [P2]** **Blossom Upload & Verified Artifact Preview** (`src/services/`, `src/features/public/tasks/`):
  - Upload user images/audio/documents to a configured Blossom server (`PUT /upload`), compute/verify SHA-256 client-side, attach `["x", <sha256>]` to `kind: 5000`, and preview/download verified `kind: 6000` outputs (Markdown/JSON/SRT/PNG/WebP).
  - *DoD:* Hash mismatch fails closed with a visible warning; untrusted text/HTML stays sanitized against XSS.

---

## Developer Quick Rules for `apps/dashboard`

See the full clean-code standard in [`docs/DASHBOARD_CLEAN_CODE.md`](./DASHBOARD_CLEAN_CODE.md). Summary:

1. Use **Svelte 5 Runes** (`$state`, `$derived`, `$effect`, `$props`) — do not mix legacy Svelte 4 `$:` reactive statements or `export let` props.
2. Keep **API / Nostr / Payment logic** inside `src/services/` and `src/state/` — keep `.svelte` components focused on rendering and interaction.
3. Never persist raw `nsec`, Bearer API keys, or NWC connection URIs in plaintext `localStorage` or log them to `console.*`.
4. Always sanitize untrusted strings from Nostr relays before rendering HTML/Markdown.
5. Run before finishing any task:
   ```bash
   cd apps/dashboard
   npm run lint
   npm run check
   npm run test
   npm run build
   ```
