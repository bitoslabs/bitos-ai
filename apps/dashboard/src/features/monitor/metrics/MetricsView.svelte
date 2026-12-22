<script lang="ts">
  import { untrack } from "svelte";
  import { Activity, AlertTriangle, Info, Pause, Play, RefreshCw } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import PageHeader from "$components/PageHeader.svelte";
  import StatusDot from "$components/StatusDot.svelte";
  import type { NodeStatusResponse } from "$lib/types";
  import { formatTime } from "$lib/utils";
  import { ApiError, parsePrometheusText } from "$services/api-client";
  import { auth } from "$state/auth.svelte";
  import MetricsChartsGrid from "./MetricsChartsGrid.svelte";
  import MetricsDetectedCard from "./MetricsDetectedCard.svelte";
  import MetricsKpiCards from "./MetricsKpiCards.svelte";
  import MetricsRuntimeCard from "./MetricsRuntimeCard.svelte";
  import {
    computeRates,
    errorMessage,
    extractSnapshot,
    extractUptimeSeconds,
    withTimeout,
    type MetricSample,
    type MetricSnapshot,
  } from "./metrics-helpers";
  import type { LiveHealthState, MetricsScrapeState, ReadyHealthState } from "./metrics-types";

  const POLL_MS = 5000;
  const HISTORY_LIMIT = 48;

  let liveState = $state<LiveHealthState>({
    checked: false,
    ok: false,
    status: "checking",
    version: null,
    service: null,
    latencyMs: null,
    error: null,
    checkedAt: null,
  });
  let readyState = $state<ReadyHealthState>({
    checked: false,
    ok: false,
    status: "checking",
    detail: "",
    httpStatus: null,
    error: null,
  });
  let metricsState = $state<MetricsScrapeState>({
    status: "idle",
    httpStatus: null,
    error: null,
    lastFetchedAt: null,
    seriesCount: 0,
  });
  let rawMetrics = $state<Record<string, number>>({});
  let samples = $state<MetricSample[]>([]);
  let nodeStatus = $state<NodeStatusResponse | null>(null);
  let nodeError = $state<string | null>(null);
  let paused = $state(false);
  let manualBusy = $state(false);
  let lastUpdated = $state<number | null>(null);
  let observedSince = $state<number | null>(null);
  let now = $state(Date.now());

  // Non-reactive polling guards (epoch invalidates stale async results).
  let epoch = 0;
  let inFlight = false;
  let pendingManual = false;
  let metricsDisabled = false;
  let prevSnapshot: { at: number; snapshot: MetricSnapshot } | null = null;

  function resetForEndpoint(): void {
    liveState = {
      checked: false,
      ok: false,
      status: "checking",
      version: null,
      service: null,
      latencyMs: null,
      error: null,
      checkedAt: null,
    };
    readyState = { checked: false, ok: false, status: "checking", detail: "", httpStatus: null, error: null };
    metricsState = { status: "idle", httpStatus: null, error: null, lastFetchedAt: null, seriesCount: 0 };
    rawMetrics = {};
    samples = [];
    nodeStatus = null;
    nodeError = null;
    lastUpdated = null;
    observedSince = null;
    prevSnapshot = null;
    metricsDisabled = false;
    paused = false;
  }

  async function pollOnce(manual = false): Promise<void> {
    if (inFlight) {
      if (manual) pendingManual = true;
      return;
    }
    inFlight = true;
    if (manual) manualBusy = true;
    const myEpoch = epoch;
    const api = auth.api;

    try {
      const livePromise = (async () => {
        const started = performance.now();
        try {
          const payload = await withTimeout(api.live(), 6000);
          return {
            ok: true as const,
            payload,
            latencyMs: Math.round(performance.now() - started),
            error: null as unknown,
          };
        } catch (error) {
          return { ok: false as const, payload: null, latencyMs: null, error };
        }
      })();

      const readyPromise = withTimeout(api.ready(), 6000).then(
        (payload) => ({ ok: true as const, payload, error: null as unknown }),
        (error: unknown) => ({ ok: false as const, payload: null, error }),
      );

      const [liveResult, readyResult] = await Promise.all([livePromise, readyPromise]);
      if (myEpoch !== epoch) return;

      const checkedAt = Date.now();
      if (liveResult.ok) {
        const livePayload = liveResult.payload as { status?: string; version?: string; service?: string };
        liveState = {
          checked: true,
          ok: true,
          status: livePayload.status ?? "ok",
          version: livePayload.version ?? null,
          service: livePayload.service ?? null,
          latencyMs: liveResult.latencyMs,
          error: null,
          checkedAt,
        };
        if (observedSince === null) observedSince = checkedAt;
      } else {
        liveState = {
          checked: true,
          ok: false,
          status: "offline",
          version: null,
          service: null,
          latencyMs: null,
          error: errorMessage(liveResult.error, "Backend unreachable"),
          checkedAt,
        };
        observedSince = null;
      }

      if (readyResult.ok) {
        const payload = readyResult.payload as { status?: string };
        const status = payload.status ?? "ready";
        readyState = {
          checked: true,
          ok: true,
          status,
          detail: status === "ready" ? "Model loaded and serving traffic" : status,
          httpStatus: 200,
          error: null,
        };
      } else {
        const error = readyResult.error;
        let httpStatus: number | null = null;
        let status = "unavailable";
        if (error instanceof ApiError) {
          httpStatus = error.status;
          if (error.body && typeof error.body === "object") {
            const body = error.body as { status?: string };
            if (typeof body.status === "string" && body.status) status = body.status;
          }
        }
        readyState = {
          checked: true,
          ok: false,
          status,
          detail:
            status === "loading"
              ? "Model still loading — /health/ready returns 503 until weights are ready."
              : "Node reports it is not ready to serve inference yet.",
          httpStatus,
          error: errorMessage(error, "Readiness probe failed"),
        };
      }

      if (manual) metricsDisabled = false;
      if (!metricsDisabled) {
        try {
          const text = await withTimeout(api.metricsText(), 6000);
          if (myEpoch !== epoch) return;
          const parsed = parsePrometheusText(text);
          const at = Date.now();
          const snapshot = extractSnapshot(parsed);
          const rates = computeRates(prevSnapshot, snapshot, at);
          const sample: MetricSample = {
            at,
            requestsPerSec: rates.requestsPerSec,
            tokensPerSec: rates.tokensPerSec,
            latencyP50Ms: snapshot.latencyP50Ms,
            latencyP95Ms: snapshot.latencyP95Ms,
            activeRequests: snapshot.activeRequests,
            queueDepth: snapshot.queueDepth,
            loadedModels: snapshot.loadedModels,
          };
          rawMetrics = parsed;
          prevSnapshot = { at, snapshot };
          samples = [...samples.slice(-(HISTORY_LIMIT - 1)), sample];
          metricsState = {
            status: "enabled",
            httpStatus: 200,
            error: null,
            lastFetchedAt: at,
            seriesCount: Object.keys(parsed).length,
          };
        } catch (error) {
          if (myEpoch !== epoch) return;
          if (error instanceof ApiError && (error.status === 404 || error.status === 403 || error.status === 401)) {
            metricsDisabled = true;
            metricsState = {
              status: error.status === 404 ? "disabled" : "forbidden",
              httpStatus: error.status,
              error: error.message,
              lastFetchedAt: metricsState.lastFetchedAt,
              seriesCount: 0,
            };
          } else if (liveResult.ok || metricsState.status === "enabled") {
            metricsState = {
              status: "error",
              httpStatus: error instanceof ApiError ? error.status : null,
              error: errorMessage(error, "Metrics scrape failed"),
              lastFetchedAt: metricsState.lastFetchedAt,
              seriesCount: metricsState.seriesCount,
            };
          } else {
            metricsState = {
              status: "idle",
              httpStatus: null,
              error: errorMessage(error, "Metrics unavailable while backend is offline"),
              lastFetchedAt: metricsState.lastFetchedAt,
              seriesCount: metricsState.seriesCount,
            };
          }
        }
      }

      try {
        const status = await withTimeout(api.nodeStatus(), 5000);
        if (myEpoch !== epoch) return;
        nodeStatus = status;
        nodeError = null;
      } catch (error) {
        if (myEpoch !== epoch) return;
        if (!nodeStatus) nodeError = errorMessage(error, "Node status unavailable");
      }

      if (myEpoch !== epoch) return;
      lastUpdated = Date.now();
    } finally {
      if (myEpoch === epoch) {
        inFlight = false;
        if (manual) manualBusy = false;
        if (pendingManual) {
          pendingManual = false;
          void pollOnce(true);
        }
      }
    }
  }

  // Restart polling whenever the active endpoint changes; clean up on destroy.
  $effect(() => {
    const endpointKey = `${auth.activeEndpoint?.id ?? ""}|${auth.activeEndpoint?.baseUrl ?? ""}`;
    void endpointKey;
    epoch += 1;
    inFlight = false;
    pendingManual = false;
    manualBusy = false;
    untrack(() => {
      resetForEndpoint();
      void pollOnce();
    });
    const timer = setInterval(() => {
      if (!paused) void pollOnce();
    }, POLL_MS);
    return () => {
      epoch += 1;
      inFlight = false;
      pendingManual = false;
      manualBusy = false;
      clearInterval(timer);
    };
  });

  $effect(() => {
    const timer = setInterval(() => {
      now = Date.now();
    }, 1000);
    return () => clearInterval(timer);
  });

  function togglePause(): void {
    paused = !paused;
    if (!paused) void pollOnce();
  }

  const backendOffline = $derived(liveState.checked && !liveState.ok);
  const endpointUrl = $derived(auth.activeEndpoint?.baseUrl ?? "—");
  const activeLabel = $derived(auth.activeEndpoint?.label ?? "node");

  const resolvedUptime = $derived.by(() => {
    const explicit = extractUptimeSeconds(nodeStatus);
    if (explicit !== null) return { seconds: explicit, source: "node reported" };
    if (liveState.ok && observedSince !== null) {
      return {
        seconds: Math.max(0, Math.floor((now - observedSince) / 1000)),
        source: "observed by dashboard",
      };
    }
    return { seconds: null, source: "unavailable" };
  });

  const metricsDisabledHint = $derived.by(() => {
    if (metricsState.status === "disabled") {
      return "Prometheus metrics are disabled on this node. Restart the server with `bitos-ai serve --enable-metrics` (disabled by default), then retry the scrape.";
    }
    if (metricsState.status === "forbidden") {
      return "The /metrics endpoint refused this request (401/403). Add a node API key under Identity (owner or provider scope), or allow metrics access in the node config.";
    }
    return "";
  });

  const chartEmptyLabel = $derived.by(() => {
    if (metricsState.status === "disabled" || metricsState.status === "forbidden") return "Metrics disabled on node";
    if (backendOffline) return "Backend offline";
    if (paused) return "Polling paused";
    return "Awaiting samples…";
  });
</script>

<div class="space-y-5 sm:space-y-6">
  <PageHeader
    eyebrow="Monitor · System Health"
  title="Metrics & Health Monitor"
  description="Polls /health/live, /health/ready, and Prometheus /metrics every 5s. Rolling history charts clean up automatically on route change."
  icon={Activity}
>
  {#snippet actions()}
    <Badge tone={paused ? "warn" : "ok"}>{paused ? "Paused" : "Polling 5s"}</Badge>
    <Button variant="outline" size="sm" icon={paused ? Play : Pause} onclick={togglePause}>
      {paused ? "Resume polling" : "Pause polling"}
    </Button>
    <Button variant="outline" size="sm" icon={RefreshCw} loading={manualBusy} onclick={() => void pollOnce(true)}>
      Refresh
    </Button>
  {/snippet}
</PageHeader>

{#if backendOffline}
  <div
    class="app-card flex flex-col gap-3 border-[var(--err-border)] p-4 sm:flex-row sm:items-center sm:justify-between"
    role="alert"
  >
    <div class="flex items-start gap-2.5">
      <span class="icon-box size-8 shrink-0 border-transparent bg-[var(--err-soft)] text-[var(--err)]">
        <AlertTriangle class="size-4" />
      </span>
      <div class="min-w-0">
        <div class="flex flex-wrap items-center gap-2">
          <h2 class="font-display text-sm font-semibold text-fg">Backend unreachable</h2>
          <Badge tone="err">offline</Badge>
        </div>
        <p class="mt-1 max-w-2xl text-xs leading-relaxed text-muted">
          Could not reach <span class="font-mono text-toned">{endpointUrl}</span>. {liveState.error ??
            "Check the active node endpoint."}
          Charts and probes resume automatically when the node returns.
        </p>
      </div>
    </div>
    <Button variant="outline" size="sm" icon={RefreshCw} loading={manualBusy} onclick={() => void pollOnce(true)}>
      Retry now
    </Button>
  </div>
{/if}

{#if metricsState.status === "disabled" || metricsState.status === "forbidden"}
  <div class="app-card flex flex-col gap-3 p-4 sm:flex-row sm:items-start sm:justify-between">
    <div class="flex items-start gap-2.5">
      <span class="icon-box size-8 shrink-0 border-transparent bg-[var(--warn-soft)] text-[var(--warn)]">
        <Info class="size-4" />
      </span>
      <div class="min-w-0">
        <div class="flex flex-wrap items-center gap-2">
          <h2 class="font-display text-sm font-semibold text-fg">Prometheus /metrics unavailable</h2>
          <Badge tone="warn">HTTP {metricsState.httpStatus}</Badge>
        </div>
        <p class="mt-1 max-w-2xl text-xs leading-relaxed text-muted">{metricsDisabledHint}</p>
        <p class="mt-1 text-[11px] text-muted-2">
          Health probes continue polling every 5s. Metric charts stay disabled until /metrics is reachable.
        </p>
      </div>
    </div>
    <Button variant="outline" size="sm" icon={RefreshCw} loading={manualBusy} onclick={() => void pollOnce(true)}>
      Retry /metrics
    </Button>
  </div>
{/if}

{#if metricsState.status === "error" && !backendOffline}
  <div class="app-card flex flex-col gap-3 border-[var(--err-border)] p-4 sm:flex-row sm:items-center sm:justify-between">
    <div class="flex items-start gap-2.5">
      <span class="icon-box size-8 shrink-0 border-transparent bg-[var(--err-soft)] text-[var(--err)]">
        <AlertTriangle class="size-4" />
      </span>
      <div class="min-w-0">
        <div class="flex flex-wrap items-center gap-2">
          <h2 class="font-display text-sm font-semibold text-fg">Metrics scrape failed</h2>
          {#if metricsState.httpStatus !== null}
            <Badge tone="err">HTTP {metricsState.httpStatus}</Badge>
          {/if}
        </div>
        <p class="mt-1 break-all text-xs text-muted">{metricsState.error ?? "Unknown metrics error"}</p>
      </div>
    </div>
    <Button variant="outline" size="sm" icon={RefreshCw} loading={manualBusy} onclick={() => void pollOnce(true)}>
      Retry scrape
    </Button>
  </div>
{/if}

<MetricsKpiCards
  live={liveState}
  ready={readyState}
  nodeVersion={liveState.version ?? auth.nodeVersion}
  {activeLabel}
  {endpointUrl}
  uptimeSeconds={resolvedUptime.seconds}
  uptimeSource={resolvedUptime.source}
/>

<div class="app-card-subtle flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 text-[11px] text-muted">
  <div class="flex flex-wrap items-center gap-x-4 gap-y-1">
    <StatusDot
      state={paused ? "paused" : backendOffline ? "error" : liveState.checked ? "ok" : "connecting"}
      label={paused ? "Polling paused" : "Auto-polling every 5s"}
    />
    <span>Last poll <span class="font-mono text-toned">{lastUpdated ? formatTime(lastUpdated) : "—"}</span></span>
    <span>Samples <span class="tabular text-toned">{samples.length}</span>/{HISTORY_LIMIT}</span>
    {#if metricsState.lastFetchedAt}
      <span>Metrics <span class="font-mono text-toned">{formatTime(metricsState.lastFetchedAt)}</span></span>
    {/if}
    {#if metricsState.status === "enabled"}
      <span>Series <span class="tabular text-toned">{metricsState.seriesCount}</span></span>
    {/if}
  </div>
  <span class="font-mono text-[10.5px] text-muted-2">{endpointUrl}</span>
</div>

<MetricsChartsGrid {samples} emptyLabel={chartEmptyLabel} />

<div class="grid gap-4 lg:grid-cols-2">
  <MetricsRuntimeCard node={nodeStatus} error={nodeError} />
  <MetricsDetectedCard raw={rawMetrics} scrape={metricsState} />
</div>
</div>
