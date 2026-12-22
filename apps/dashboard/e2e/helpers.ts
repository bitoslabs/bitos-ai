import type { Page, Route } from "@playwright/test";

/** Valid npub derived from hex 79be667e…f81798 (public key only, never an nsec). */
export const TEST_NPUB = "npub10xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vqpkge6d";

/** When E2E_LIVE=1, no API mocks are installed; the dev server proxies to a real `bitos-ai serve`. */
export const LIVE = process.env.E2E_LIVE === "1";

export const METRICS_TEXT = [
  "# HELP bitos_requests_total Total HTTP requests",
  "# TYPE bitos_requests_total counter",
  "bitos_requests_total 42",
  'bitos_tokens_total{type="prompt"} 100',
  'bitos_tokens_total{type="completion"} 250',
  "bitos_active_requests 2",
  "bitos_queue_depth 1",
  "bitos_loaded_models 1",
  'bitos_request_duration_seconds_bucket{le="0.05"} 10',
  'bitos_request_duration_seconds_bucket{le="0.1"} 20',
  'bitos_request_duration_seconds_bucket{le="+Inf"} 25',
].join("\n");

export const MOCK_WORKERS = [
  {
    worker_id: "alpha-llm-worker",
    models: ["bitos-seed-nano"],
    quantizations: ["Q8_0"],
    vram_mb: 8192,
    ram_mb: 16384,
    compute_score: 900,
    latency_ms: 42,
    price_msats_per_1k_tokens: 12_000,
    payment_rails: ["Lightning"],
    status: "Available",
    updated_at_ms: Date.now(),
    reliability_bps: 9800,
    service_types: ["llm-inference"],
    mode: "paid",
    pricing: { amount_msats: 12_000, unit: "per_1k_tokens" },
    hardware_class: "apple-m1",
  },
  {
    worker_id: "beta-free-node",
    models: ["sdxl-turbo"],
    quantizations: ["fp16"],
    vram_mb: 0,
    ram_mb: 8192,
    compute_score: 400,
    latency_ms: 180,
    price_msats_per_1k_tokens: 0,
    payment_rails: ["Lightning"],
    status: "Paused",
    updated_at_ms: Date.now(),
    reliability_bps: 9000,
    service_types: ["image-gen"],
    mode: "free",
    pricing: { amount_msats: 0, unit: "free" },
    hardware_class: "cpu-x86",
  },
  {
    worker_id: "gamma-paid-node",
    models: ["sdxl-turbo"],
    quantizations: ["fp16"],
    vram_mb: 24576,
    ram_mb: 32768,
    compute_score: 980,
    latency_ms: 1400,
    price_msats_per_1k_tokens: 95_000,
    payment_rails: [{ Cashu: { mint_url: "https://mint.example" } }],
    status: "Available",
    updated_at_ms: Date.now(),
    reliability_bps: 9890,
    service_types: ["image-gen"],
    mode: "paid",
    pricing: { amount_msats: 95_000, unit: "per_image" },
    hardware_class: "gpu",
  },
];

export interface MockState {
  metricsMode: "200" | "404" | "404-then-200";
  metricsCalls: number;
  adminCalls: number;
  adminStatus: number;
  workers: typeof MOCK_WORKERS;
}

/**
 * Seed preferences before app code runs:
 *  - Disable external Nostr relay probes so headless Chromium never logs WebSocket errors.
 *  - Point the default node endpoint at the dashboard origin so tests stay same-origin
 *    (and `E2E_LIVE=1` routes through Vite's /v1, /health, /metrics proxy to :8080).
 */
export async function primeBrowserState(page: Page): Promise<void> {
  await page.addInitScript(() => {
    try {
      localStorage.setItem(
        "bitos.relays",
        JSON.stringify([{ url: "wss://relay.example", enabled: false, read: false, write: false }]),
      );
      localStorage.setItem(
        "bitos.endpoints",
        JSON.stringify([
          { id: "local", label: "Local Node", baseUrl: window.location.origin, scope: "owner" },
        ]),
      );
    } catch {
      // storage unavailable — tests still run with defaults
    }
  });
}

/** Collect uncaught page errors and console.error messages for strict shell assertions. */
export function trackErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(`pageerror: ${error.message}`));
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(`console.error: ${message.text()}`);
  });
  return errors;
}

async function fulfillJson(route: Route, body: unknown, status = 200): Promise<void> {
  await route.fulfill({
    status,
    contentType: "application/json",
    headers: {
      "access-control-allow-origin": "*",
      "cache-control": "no-store",
    },
    body: JSON.stringify(body),
  });
}

/**
 * Install deterministic API mocks for /v1/*, /health/*, and /metrics.
 * Specific routes registered by a test *after* this helper take precedence (Playwright LIFO).
 */
export async function mockApi(page: Page, overrides: Partial<MockState> = {}): Promise<MockState> {
  const state: MockState = {
    metricsMode: "200",
    metricsCalls: 0,
    adminCalls: 0,
    adminStatus: 401,
    workers: MOCK_WORKERS,
    ...overrides,
  };
  if (LIVE) return state;

  // Playwright matches routes in reverse registration order (LIFO), so register
  // the catch-all first and the specific handlers afterwards.

  await page.route("**/v1/**", async (route) => {
    const request = route.request();
    if (request.method() === "OPTIONS") {
      await route.fulfill({
        status: 204,
        headers: {
          "access-control-allow-origin": "*",
          "access-control-allow-headers": "*",
          "access-control-allow-methods": "GET,POST,OPTIONS",
        },
      });
      return;
    }
    // Generic empty success for marketplace job submissions and misc endpoints.
    await fulfillJson(route, { ok: true, active: [], settlements: [] });
  });

  await page.route("**/v1/admin/**", async (route) => {
    state.adminCalls += 1;
    await fulfillJson(route, { error: { message: "owner API key required" } }, state.adminStatus);
  });

  await page.route("**/v1/models", async (route) => {
    await fulfillJson(route, {
      data: [{ id: "bitos-seed-nano", object: "model", owned_by: "bitos" }],
    });
  });

  await page.route("**/v1/node/status", async (route) => {
    await fulfillJson(route, {
      ok: true,
      status: "ready",
      version: "0.1.0-mock",
      hardware: {
        cpu_arch: "aarch64",
        cpu_model: "Mock CPU",
        cores: 8,
        ram_mb: 16384,
        vram_mb: 8192,
      },
      loaded_models: ["bitos-seed-nano"],
      lru: { capacity: 4, entries: ["bitos-seed-nano"] },
      idle_guard: { enabled: true, state: "active", threshold: 0.8 },
      relays: [{ url: "wss://relay.example", status: "connected", connected: true, rtt_ms: 35 }],
      npub: TEST_NPUB,
    });
  });

  await page.route("**/v1/payments/ledger", async (route) => {
    await fulfillJson(route, { escrows: [], settlements: [], splits: [] });
  });

  await page.route("**/v1/marketplace/events", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "text/event-stream",
      headers: { "cache-control": "no-cache" },
      body: ": connected\n\n",
    });
  });

  await page.route("**/v1/marketplace/workers", async (route) => {
    await fulfillJson(route, { workers: state.workers });
  });

  await page.route("**/health", async (route) => {
    await fulfillJson(route, { status: "ok", service: "bitos-ai", version: "0.1.0-mock" });
  });

  await page.route("**/health/live", async (route) => {
    await fulfillJson(route, { status: "live", service: "bitos-ai", version: "0.1.0-mock" });
  });

  await page.route("**/health/ready", async (route) => {
    await fulfillJson(route, { status: "ready" });
  });

  await page.route("**/metrics", async (route) => {
    // Only intercept the Prometheus endpoint; app routes like /monitor/metrics
    // are documents and must fall through to the dev server.
    if (new URL(route.request().url()).pathname !== "/metrics") {
      await route.continue();
      return;
    }
    state.metricsCalls += 1;
    let status = 200;
    if (state.metricsMode === "404") status = 404;
    else if (state.metricsMode === "404-then-200") status = state.metricsCalls === 1 ? 404 : 200;
    if (status === 404) {
      await route.fulfill({
        status: 404,
        contentType: "text/plain",
        body: "metrics disabled",
      });
      return;
    }
    await route.fulfill({ status: 200, contentType: "text/plain", body: METRICS_TEXT });
  });

  return state;
}

/** Navigate to a route and wait for the dashboard shell to mount. */
export async function gotoApp(page: Page, path = "/"): Promise<void> {
  await primeBrowserState(page);
  await page.goto(path);
  await page.waitForLoadState("domcontentloaded");
  await page.getByRole("navigation", { name: "Primary navigation" }).waitFor();
}

/** Simple route-scoped regex escape for accessible-name matching. */
export function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}
