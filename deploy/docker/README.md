# Docker Deployment Stack (`deploy/docker`)

Container builds and the multi-service local hub stack (`T-12.11`, `T-15.7`, `D-08.4`):

- `Dockerfile.dashboard` — multi-stage build of `apps/dashboard` (Node 22 build → `nginxinc/nginx-unprivileged` static runtime, non-root UID 101, port 8080, gzip, SPA fallback, strict CSP/security headers, healthcheck).
- `nginx.dashboard.conf` — single-origin reverse proxy and static server: `/` dashboard, `/assets/*` + `/icons/*` cached, `/sw.js` and `/index.html` revalidated, `/v1/*`, `/health/*`, `/metrics`, `/ws/*` → `bitos-ai:8080`, `/blossom/*` → `blossom:9095`, `/relay` (WebSocket) → `relay:8080`. Adds CSP matching `apps/dashboard/public/_headers`.
- `docker-compose.hub.yml` — full local/community hub stack: Nostr Relay + Blossom + `bitos-ai serve` + Dashboard.
- `nostr-relay.toml` — minimal `nostr-rs-relay` configuration for the hub.

## One-Command Hub Stack

From the repository root:

```bash
docker compose -f deploy/docker/docker-compose.hub.yml up --build
```

Then open <http://localhost:8080>.

| Endpoint | Backed by |
| :--- | :--- |
| `http://localhost:8080/` | Dashboard SPA/PWA (`apps/dashboard`) |
| `http://localhost:8080/v1/*` | `bitos-ai serve` (`bitos-ai:8080`) — OpenAI + Marketplace + SSE |
| `http://localhost:8080/health/ready` | `bitos-ai serve` readiness probe |
| `http://localhost:8080/metrics` | Prometheus metrics (enable `--enable-metrics` or metrics scope) |
| `http://localhost:8080/blossom/*` | `bitos-ai blossom` (`blossom:9095`, prefix stripped) |
| `ws://localhost:8080/relay` | Local `nostr-rs-relay` WebSocket relay (NIP-01) |

Because the dashboard calls `/v1`, `/health`, and `/metrics` same-origin by default
(`http://127.0.0.1:8080` → through nginx), the compose stack works without extra browser config.

### Services & healthchecks

| Service | Image / Build | Healthcheck | Notes |
| :--- | :--- | :--- | :--- |
| `relay` | `scsibug/nostr-rs-relay:latest` (override `NOSTR_RELAY_IMAGE`) | TCP connect to `127.0.0.1:8080` via bash `/dev/tcp` | Config mounted read-only from `nostr-relay.toml`; data in `relay-data` volume. |
| `blossom` | Built from repository root `Dockerfile` (`bitos-ai blossom`) | `curl -fsS http://127.0.0.1:9095/health` | Persistent volume `blossom-data`; runs as UID `10001`. |
| `bitos-ai` | Built from repository root `Dockerfile` (`bitos-ai serve`) | `curl -fsS http://127.0.0.1:8080/health/ready` | Persistent volume `bitos-ai-data`; depends on healthy `relay` + `blossom`; default demo config works offline. |
| `dashboard` | Built from `deploy/docker/Dockerfile.dashboard` | `wget http://127.0.0.1:8080/healthz` | Publishes `${DASHBOARD_PORT:-8080}:8080`; `read_only` root + `/tmp` tmpfs, `cap_drop: ALL`, depends on healthy `bitos-ai`/`blossom`/`relay`. |

All services set `security_opt: no-new-privileges:true`. Named volumes: `relay-data`,
`blossom-data`, `bitos-ai-data`. Stop and remove everything (including volumes):

```bash
docker compose -f deploy/docker/docker-compose.hub.yml down -v
```

### Environment variables

Copy to `deploy/docker/.env` (not committed) or export in your shell. Never commit real secrets.

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `DASHBOARD_PORT` | `8080` | Host port for the dashboard/nginx reverse proxy. |
| `BITOS_API_KEY` | empty | Optional owner/admin Bearer API key for `bitos-ai serve` (`BITOS_AI_API_KEY`). Leave empty for public/local mode. |
| `BITOS_PUBLIC_URL` | `http://localhost:8080` | Public URL advertised by services. |
| `RUST_LOG` | `info` | Rust logging filter for `bitos-ai` services. |
| `NOSTR_RELAY_IMAGE` | `scsibug/nostr-rs-relay:latest` | Relay container image override. |
| `BITOS_AI_IMAGE` | `bitoslabs/bitos-ai:local` | Tag used when building the Rust services. |
| `DASHBOARD_IMAGE` | `bitoslabs/dashboard:local` | Tag used when building the dashboard image. |

### Dashboard CSP

`nginx.dashboard.conf` serves:

```text
Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self' ws: wss: http://127.0.0.1:* http://localhost:*; font-src 'self' data:; object-src 'none'; base-uri 'self'; frame-ancestors 'none'
```

The same policy is in `apps/dashboard/public/_headers` and documented in
`apps/dashboard/public/README.md` (including the note about the inline theme-bootstrap
snippet in `index.html`, which needs a CSP hash or externalization to keep no-flash
theming under strict `script-src 'self'`). Security headers (nosniff, frame deny,
referrer policy, permissions policy, COOP) are added at the server level; static
locations use nginx `expires` instead of `add_header` so header inheritance is preserved.

## Standalone Dashboard Image

```bash
docker build -f deploy/docker/Dockerfile.dashboard -t bitoslabs/dashboard:local .
docker run --rm -p 8080:8080 bitoslabs/dashboard:local
# Static shell works standalone; /v1, /health, /metrics and /relay proxy upstreams
# (bitos-ai, blossom, relay) resolve only inside the compose network.
```

Note: `deploy/docker/nostr-relay.toml` advertises `ws://localhost:8080/relay`; if you
change `DASHBOARD_PORT`, update `relay_url` accordingly or add relays manually in
Dashboard → Join Relay. If `scsibug/nostr-rs-relay` is replaced with an image lacking
bash, override the relay healthcheck (e.g. use `nc -z 127.0.0.1 8080`).
