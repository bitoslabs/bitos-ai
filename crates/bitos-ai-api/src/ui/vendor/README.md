# Vendored third-party assets

## VanJS 1.6.2 (nomodule build)

- File: `van-1.6.2.nomodule.min.js`
- Source: <https://cdn.jsdelivr.net/gh/vanjs-org/van/public/van-1.6.2.nomodule.min.js>
- Project: <https://vanjs.org>
- License: MIT (see `van-LICENSE.txt`)
- SHA-256: `4c366007380509284871742fe0e9fd755a57d2acbd6f78b41977fb6506ecfbc5`

This library is vendored locally for offline use and is listed in
`../bundle.manifest`, so `build.rs` inlines it into the single HTML response
and exposes the global `van` object (`van.tags`, `van.state`, `van.derive`,
`van.hydrate`, etc.) before the application scripts run.

The chat UI is built on this runtime: shared state is declared with
`van.state`, derived views and side effects use `van.derive`, and every
component, modal, toast, icon, and Markdown renderer constructs DOM nodes with
`van.tags` / `van.add` (no external runtime requests and no `innerHTML`).
