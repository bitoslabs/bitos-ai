# Clean Code Rules & Architecture — `apps/dashboard` (Svelte 5)

Companion guide to [`AGENTS.md`](../AGENTS.md) and [`docs/CODING_ARCHITECTURE.md`](./CODING_ARCHITECTURE.md) specifically for the **Tier-2 Ecosystem Dashboard** (`apps/dashboard/`).

- **Stack:** Svelte 5 (Runes) · Vite · TypeScript (strict) · Tailwind CSS v4 · `nostr-tools` · `@getalby/sdk` · `@cashu/cashu-ts` · `uPlot` · Biome · Vitest · Playwright

---

## 1. Layered Folder Boundaries (Unidirectional Flow)

Dependencies flow **downward** only — never create circular imports between features or let UI components talk directly to raw WebSockets/fetch.

```text
features/*/*.svelte     (Presentation & User Interaction)
        │ reads/triggers
        ▼
state/*.svelte.ts       (Reactive Stores — Svelte 5 Runes)
        │ calls
        ▼
services/*.ts           (API SDK, Nostr Relay Pool, Payment Adapters)
        │ uses
        ▼
types/ & utils/         (Pure TypeScript Types, Parsers, Formatters — zero DOM/UI)
```

- **DO** keep `.svelte` files focused on rendering and local UI state (`isOpen`, `searchText`, `activeTab`).
- **DO NOT** put `fetch()`, `SimplePool`, `nostr-tools` event signing, or `uPlot` math directly inside `.svelte` markup files.
- **DO NOT** import one feature's internal component from another feature (`features/provider/*` must not import private files from `features/owner/*`); promote shared UI to `src/components/`.

---

## 2. Svelte 5 Runes Rules

1. **Runes only:** Always use `$state`, `$derived`, `$effect`, `$props`, and `$bindable`. **Never** mix legacy Svelte 4 syntax (`export let`, `$:`, `createEventDispatcher`).
2. **Keep `$derived` pure:** Never mutate state inside `$derived`; use `$derived.by(...)` only for non-trivial pure computations (filtering/sorting marketplace nodes).
3. **Always clean up `$effect`:** Every WebSocket subscription, SSE listener, `setInterval`, `ResizeObserver`, or `uPlot` instance created in `$effect` must return a cleanup function `() => { ... }`.
4. **Small focused components:** Aim for **< 200 lines** per `.svelte` file (split tables, filter bars, and drawers into subcomponents cleanly).

---

## 3. TypeScript & Data Safety Rules

1. **`strict: true` everywhere:** Zero `any` in production code (use `unknown` + runtime type guards/parsers at API and Nostr boundaries).
2. **Validate untrusted network data at the edge:** Every Nostr event (`kind: 31990 / 5000 / 6000 / 7000`) and external JSON payload must pass a pure parser + signature verification in `src/services/nostr-client.ts` before entering any store.
3. **Explicit error states:** Return typed `Result<T, E>` or explicit error objects from services — never swallow errors silently with empty `catch {}`.
4. **Deterministic math for money:** Always compute sats/msats splits using integer arithmetic (`bigint` or safe integer `msats`), never floating-point division that can leak rounding errors.

---

## 4. Security & Privacy Rules (Non-Negotiable)

1. **Zero secret persistence:** Never store raw `nsec`, Bearer API keys, or NWC connection URIs in plaintext `localStorage` or log them with `console.*`.
2. **Prefer NIP-07 (`window.nostr`):** Never ask end-users to paste their private key into the dashboard.
3. **XSS protection:** Untrusted Nostr event `content` and AI markdown output must be escaped/sanitized before rendering. Avoid `{@html ...}` unless passed through a strict sanitizer.
4. **Strict CSP compatibility:** No `eval()`, no inline unsafe scripts, no external tracking scripts.

---

## 5. UX & Visual Cleanliness Rules

1. **Design tokens only:** Use shared BitOS CSS variables (`tokens.css`) and Tailwind v4 `@theme` tokens — no random hardcoded hex colors scattered across components.
2. **Tabular numbers:** Apply `tabular-nums` to all prices, sats/msats, RTT latencies, percentages, and metrics so live updates never jitter horizontally.
3. **Four UI states for every data view:** Every table/card/feed must explicitly handle **Loading**, **Empty**, **Error** (with retry), and **Live/Ready** states.
4. **Accessible & responsive:** Keep minimum text size at `12px` (`text-xs`), support keyboard navigation (`Esc` closes modals, `⌘K` opens command palette), and verify desktop + mobile (~360px) layouts.
5. **Single source of truth for copy/labels:** Keep service labels (`llm-inference`, `iot-sensor`, `general-compute`), modes (`paid`, `free`, `pool`), and event kinds (`31990`, `5000`, `5050`, `6000`, `6050`, `7000`) in shared constants (`src/services/protocol.ts`).

---

## 6. Verification Checklist (Before Finishing Any Dashboard Task)

```bash
cd apps/dashboard
npm run lint     # Biome lint + format check
npm run check    # svelte-check + tsc --noEmit
npm run test     # Vitest unit/component tests
npm run build    # Production static bundle check
```

For Rust crates (`bitos-ai-*`), continue following the verification suite in [`AGENTS.md`](../AGENTS.md).
