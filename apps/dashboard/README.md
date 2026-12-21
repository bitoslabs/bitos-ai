# BitOS Ecosystem Web Dashboard (`apps/dashboard`)

Tier-2 standalone Web Portal / PWA for the **BitOS Intelligence** ecosystem (outside the Rust Cargo workspace so `bitos-ai-core` and edge builds remain lightweight).

See [`docs/ECOSYSTEM_AND_DASHBOARD.md`](../../docs/ECOSYSTEM_AND_DASHBOARD.md), [`docs/DASHBOARD_TASKS.md`](../../docs/DASHBOARD_TASKS.md) (`D-00.1`–`D-08.4`), [`docs/DASHBOARD_CLEAN_CODE.md`](../../docs/DASHBOARD_CLEAN_CODE.md), and [`docs/EPICS_AND_TASKS.md`](../../docs/EPICS_AND_TASKS.md) (`EPIC-15`) for the full architecture, clean-code rules, and task backlog.

> For the offline/Raspberry Pi **Tier-1 Embedded Local Node UI** (`GET /`), see [`crates/bitos-ai-api/src/ui/`](../../crates/bitos-ai-api/src/ui/).

## Tech Stack (Locked)

- **Framework & Build:** **Svelte 5** (Runes: `$state` / `$derived` / `$effect`) + **Vite** + **TypeScript** (Static SPA / PWA — no Node.js server required in production)
- **Styling & Icons:** **Tailwind CSS v4** + shared BitOS design tokens (`crates/bitos-ai-api/src/ui/css/tokens.css`) + **Lucide Svelte**
- **Nostr & Payments:** `nostr-tools` (NIP-01/07/44/47/90/98), `@getalby/sdk` (NWC NIP-47), `@cashu/cashu-ts` (NIP-60/61), `qrcode`
- **API Client:** [`sdks/typescript`](../../sdks/typescript/)
- **Monitoring Charts:** `uPlot` (lightweight real-time time-series for `/metrics`, tokens/sec, CPU/RAM/Temp, Relay RTT)
- **Quality & Testing:** **Biome** (lint/format), **Vitest** (unit/component), **Playwright** (E2E against `bitos-ai serve`)

## Folder Structure by Role

```text
apps/dashboard/
├── public/                         # Static assets & PWA manifest
└── src/
    ├── state/                      # Reactive stores (auth, relays, nodes, jobs, wallet)
    ├── services/                   # Nostr WS pool, bitos-ai-api SDK wrapper, NWC/LNbits/Cashu adapters
    ├── components/                 # Shared UI primitives (tables, charts, modals, toasts)
    └── features/
        ├── auth/                   # NIP-07 (window.nostr), npub watch mode, API key / NIP-98
        ├── public/                 # End-User / Consumer views
        │   ├── marketplace/        # Service explorer (AI / IoT / General Compute, free/paid/pool)
        │   ├── chat/               # Multi-target AI chat (Local / Remote / Nostr NIP-44 E2EE)
        │   ├── tasks/              # Job submitter, Swarm chunk tracker (kind 5000/6000/7000)
        │   └── hub/                # Model, Dataset & LoRA Swarm browser (Blossom SHA-256)
        ├── owner/                  # Node Owner / Admin views (/v1/admin/*)
        │   ├── models/             # Load / unload / reload models, LRU status, LoRA attach
        │   └── settings/           # Node config, scoped API keys, CORS & security
        ├── provider/               # Provider & Free Contributor views
        │   ├── fleet/              # Multi-device monitor (Mac/PC/RPi/ESP32, idle-guard state)
        │   ├── tasks/              # Open claimable task board & Swarm chunks
        │   └── onboarding/         # CLI/config generator for joining as paid/free/pool node
        ├── monitor/                # Observability & Network Health
        │   ├── metrics/            # /health/ready, Prometheus /metrics charts, tokens/s, RAM
        │   └── relays/             # Join/manage Nostr relays, RTT latency, WoT filter
        └── wallet/                 # Escrow, NWC (NIP-47), LNbits Split Sats, Cashu Ecash & Zaps
```
