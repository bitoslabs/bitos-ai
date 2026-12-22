# `public/` — PWA Assets, Service Worker & Security Notes

These files are copied verbatim into `dist/` by Vite.

| File | Purpose |
| :--- | :--- |
| `manifest.webmanifest` | Installable PWA manifest (`BitOS Intelligence Dashboard`, standalone, `#090b10` theme). |
| `icons/icon-192.png`, `icons/icon-512.png` | Generated PNG app icons referenced by the manifest and `index.html`. |
| `sw.js` | Offline app-shell service worker. **Never** caches `/v1/*`, `/health*`, `/metrics`, cross-origin requests, or requests carrying `Authorization`/`Cookie` headers. |
| `theme-boot.js` | External no-flash theme/radius/density bootstrap loaded from `index.html` (CSP `'self'`, no inline script). |
| `_headers` | Static-host security headers (strict CSP + hardening), compatible with Netlify/Cloudflare Pages. |

## Service worker registration

`src/main.ts` registers `/sw.js` in production builds only (guarded by `import.meta.env.PROD`), after the load event. The SW caches only the app shell (`/`, `/index.html`, manifest, icons, and hashed `/assets/*` files loaded by the page). Live node endpoints (`/v1/*`, `/health*`, `/metrics`) and authenticated/non-GET requests are always network-only.

## Content Security Policy (production recommendation)

```text
default-src 'self';
script-src 'self';
style-src 'self' 'unsafe-inline';
img-src 'self' data: blob:;
connect-src 'self' ws: wss: http://127.0.0.1:* http://localhost:*;
font-src 'self' data:;
object-src 'none';
base-uri 'self';
frame-ancestors 'none'
```

- `connect-src` allows the local/default `bitos-ai serve` endpoints over HTTP and Nostr relay WebSockets (`ws:`/`wss:`).
- `img-src` allows `data:`/`blob:` for QR codes and local previews.
- `style-src` includes `'unsafe-inline'` because Svelte/Tailwind components may emit inline style attributes; scripts never allow inline or `eval`.
- **No inline scripts:** the no-flash theme bootstrap lives in `/theme-boot.js` (served from `'self'`), so `index.html` contains no inline `<script>` and works under the strict `script-src 'self'` policy in `public/_headers` and `deploy/docker/nginx.dashboard.conf`.
- The same headers are set in `public/_headers` and `deploy/docker/nginx.dashboard.conf`. Keep all three in sync.

## Secret handling contract

- `localStorage` contains only UI preferences, relay URLs, and sanitized endpoint records (`id`, `label`, `baseUrl`, `scope`).
- API keys live in `sessionStorage` only; NWC URIs are held in memory only.
- Raw `nsec` keys are rejected by the auth dialog and never persisted or logged.
