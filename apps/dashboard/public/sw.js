/**
 * BitOS Intelligence Dashboard — offline app-shell service worker.
 *
 * Rules:
 *  - Cache only static same-origin app-shell assets.
 *  - NEVER cache /v1/*, /health/*, /metrics, or any request carrying an
 *    Authorization header (these are live node/API responses and may contain
 *    authenticated or per-user data).
 *  - Navigation requests are network-first with a cached index.html fallback.
 *  - Versioned cache names; old caches are deleted on activate.
 */

const CACHE_VERSION = "bitos-dashboard-v1";
const APP_SHELL_CACHE = `${CACHE_VERSION}-shell`;
const CACHE_PREFIX = "bitos-dashboard-";
const APP_SHELL_ASSETS = [
  "/",
  "/index.html",
  "/manifest.webmanifest",
  "/icons/icon-192.png",
  "/icons/icon-512.png",
];

/** Prefixes of live/authenticated endpoints that must never enter a cache. */
const NEVER_CACHE_PREFIXES = ["/v1/", "/v1", "/health", "/metrics", "/api/"];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches
      .open(APP_SHELL_CACHE)
      .then((cache) => cache.addAll(APP_SHELL_ASSETS))
      .catch(() => undefined)
      .then(() => self.skipWaiting()),
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((key) => key.startsWith(CACHE_PREFIX) && key !== APP_SHELL_CACHE)
            .map((key) => caches.delete(key)),
        ),
      )
      .then(() => self.clients.claim()),
  );
});

function isSensitiveRequest(request, url) {
  if (request.headers.has("authorization")) return true;
  if (request.headers.has("cookie")) return true;
  if (url.origin !== self.location.origin) return true;
  return NEVER_CACHE_PREFIXES.some(
    (prefix) => url.pathname === prefix || url.pathname.startsWith(prefix.endsWith("/") ? prefix : `${prefix}/`),
  );
}

function isStaticAsset(url) {
  return (
    url.pathname.startsWith("/assets/") ||
    url.pathname.startsWith("/icons/") ||
    url.pathname === "/manifest.webmanifest"
  );
}

function cachePutSafe(cacheName, key, response) {
  if (!response || !response.ok || response.type === "opaque") return;
  const copy = response.clone();
  caches
    .open(cacheName)
    .then((cache) => cache.put(key, copy))
    .catch(() => undefined);
}

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET") return;

  let url;
  try {
    url = new URL(request.url);
  } catch {
    return;
  }

  // Live/authenticated traffic is never intercepted or cached.
  if (isSensitiveRequest(request, url)) return;

  if (request.mode === "navigate") {
    event.respondWith(
      fetch(request)
        .then((response) => {
          if (response && response.ok) cachePutSafe(APP_SHELL_CACHE, "/index.html", response);
          return response;
        })
        .catch(async () => {
          const cached = (await caches.match("/index.html")) || (await caches.match("/"));
          if (cached) return cached;
          return new Response("Offline — dashboard shell is not cached yet.", {
            status: 503,
            headers: { "Content-Type": "text/plain; charset=utf-8" },
          });
        }),
    );
    return;
  }

  if (!isStaticAsset(url)) return;

  event.respondWith(
    caches.match(request).then((cached) => {
      if (cached) return cached;
      return fetch(request)
        .then((response) => {
          if (response && response.ok && response.type === "basic") {
            cachePutSafe(APP_SHELL_CACHE, request, response);
          }
          return response;
        })
        .catch(
          () =>
            cached ||
            new Response("Offline", {
              status: 503,
              headers: { "Content-Type": "text/plain; charset=utf-8" },
            }),
        );
    }),
  );
});
