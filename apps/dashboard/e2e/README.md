# End-to-End Tests (`apps/dashboard/e2e`)

Playwright specs for the Tier-2 BitOS Intelligence Dashboard. Tests run in headless Chromium against the Vite dev server on `http://127.0.0.1:4173` (`playwright.config.ts` starts `npm run dev -- --port 4173 --strictPort` automatically).

## Run

```bash
cd apps/dashboard
npx playwright install chromium   # one-time browser download
npm run test:e2e
```

Playwright config uses:
- `reporter: list`
- `retries: 0`
- `baseURL: http://127.0.0.1:4173`
- traces/screenshots retained only on failure

## Mocked mode (default)

By default `e2e/helpers.ts` installs `page.route` mocks for:

| Route | Mock response |
| :--- | :--- |
| `GET /v1/marketplace/workers` | Deterministic workers (`alpha-llm-worker`, `beta-free-node`, `gamma-paid-node`) |
| `GET /v1/marketplace/events` | SSE keep-alive comment |
| `GET /v1/payments/ledger` | Empty ledger → Wallet view falls back to demo escrow/split data |
| `GET /v1/node/status`, `/v1/models` | Typed mock node snapshot |
| `/v1/admin/*` | `401 { error: { message: "owner API key required" } }` (owner gating) |
| `/health`, `/health/live`, `/health/ready` | Healthy JSON responses |
| `/metrics` | Configurable `200` Prometheus text or `404` → `200` on retry |
| `/v1/chat/completions` | Per-test streaming SSE response |

The helper also seeds `localStorage` before app boot so that:
- Nostr relay probes are disabled (no external WebSocket traffic / console noise), and
- the default node endpoint is the dashboard origin (`window.location.origin`), keeping requests same-origin. In production this matches the nginx `/v1` → `bitos-ai` reverse proxy.

No live Rust binary, relay, or network access is required for the default suite.

## Running against a real `bitos-ai serve`

The Vite dev server proxies `/v1`, `/health`, and `/metrics` to `http://127.0.0.1:8080` (see `vite.config.ts`).

1. Start the node from the repository root:

   ```bash
   cargo run -p bitos-ai-cli -- serve --bind 127.0.0.1:8080 --config configs/default.toml
   # optionally: --enable-metrics to exercise the /metrics 200 path
   ```

2. (Optional) Start a local Nostr relay or adjust relays in the dashboard UI.

3. Run the live subset:

   ```bash
   cd apps/dashboard
   E2E_LIVE=1 npm run test:e2e
   ```

   With `E2E_LIVE=1`, `mockApi()` does not register API mocks, so requests flow through the Vite proxy to the real node. Specs that assert deterministic mock data (marketplace worker names, metrics `404 → 200`, demo wallet ledger, owner 401) call `test.skip(LIVE, …)`; the shell and watch-mode auth specs still run. You can also point Playwright at an already-running server with `E2E_BASE_URL=http://127.0.0.1:4173`.

## Spec map

| Spec | Coverage |
| :--- | :--- |
| `shell.spec.ts` | App shell + all sidebar nav labels, zero console/page errors, command palette, SPA navigation |
| `auth.spec.ts` | Watch-mode login via npub, raw `nsec` rejection, NIP-07 unavailable state, no secret persistence |
| `marketplace.spec.ts` | Search, mode (free/paid/pool), service and online-only filtering, empty state, node drawer |
| `chat.spec.ts` | Target selector, SSE streaming reply, request payload, DVM E2EE target simulation |
| `metrics.spec.ts` | `/health/live` + `/health/ready`, `/metrics` 404 hint, retry → 200 Prometheus parsing |
| `owner-gating.spec.ts` | Owner API-key gating with `401` admin responses, session-only key storage |
| `wallet.spec.ts` | Demo escrow locks, settlement rows, split-sum verified badge, JSON/CSV export, mock wallet |

## Security / CSP notes (D-08.3)

- `renderMarkdown`/`escapeHtml` escape all HTML before applying markdown patterns; `javascript:`/`data:` links are never emitted. See `tests/security.test.ts` and `tests/markdown-xss.test.ts`.
- `localStorage` stores only preferences (`bitos.ui`), relay URLs (`bitos.relays`), and sanitized endpoints (`id`, `label`, `baseUrl`, `scope`). API keys are session-scoped (`sessionStorage`) and NWC URIs are memory-only.
- Production CSP (also in `public/_headers` and `deploy/docker/nginx.dashboard.conf`):

  ```text
  default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline';
  img-src 'self' data: blob:;
  connect-src 'self' ws: wss: http://127.0.0.1:* http://localhost:*;
  font-src 'self' data:; object-src 'none'; base-uri 'self'; frame-ancestors 'none'
  ```

  `index.html` includes a tiny inline theme bootstrap snippet; under strict `script-src 'self'` it is blocked (the app still works). See `apps/dashboard/public/README.md` for the hash/externalization options.
