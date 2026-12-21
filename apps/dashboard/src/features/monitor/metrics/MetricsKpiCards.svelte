<script lang="ts">
  import { Clock, Gauge, Server } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import CopyField from "$components/CopyField.svelte";
  import StatusDot from "$components/StatusDot.svelte";
  import { formatUptime } from "./metrics-helpers";
  import type { LiveHealthState, ReadyHealthState } from "./metrics-types";

  let {
    live,
    ready,
    nodeVersion,
    activeLabel,
    endpointUrl,
    uptimeSeconds,
    uptimeSource,
  }: {
    live: LiveHealthState;
    ready: ReadyHealthState;
    nodeVersion: string | null;
    activeLabel: string;
    endpointUrl: string;
    uptimeSeconds: number | null;
    uptimeSource: string;
  } = $props();
</script>

<div class="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5">
  <div class="app-card p-4">
    <div class="flex items-center justify-between gap-2">
      <span class="dash-eyebrow">Live probe</span>
      <StatusDot state={!live.checked ? "connecting" : live.ok ? "ok" : "error"} pulse={live.ok} />
    </div>
    <div class="mt-2 flex flex-wrap items-center gap-2">
      <span class="font-display text-xl font-bold tracking-[-0.03em] text-fg">
        {!live.checked ? "Checking…" : live.ok ? "Online" : "Offline"}
      </span>
      {#if live.ok}
        <Badge tone="ok">{live.status}</Badge>
      {:else if live.checked}
        <Badge tone="err">unreachable</Badge>
      {/if}
    </div>
    <p class="mt-1 truncate text-[11px] text-muted" title={live.error ?? endpointUrl}>
      {#if live.ok}
        {live.service ?? "bitos-ai"} · {live.latencyMs ?? "—"} ms
      {:else if live.checked}
        {live.error ?? "/health/live failed"}
      {:else}
        /health/live
      {/if}
    </p>
  </div>

  <div class="app-card p-4">
    <div class="flex items-center justify-between gap-2">
      <span class="dash-eyebrow">Ready probe</span>
      <StatusDot
        state={!ready.checked ? "connecting" : ready.ok ? "ok" : ready.status === "loading" ? "warn" : "error"}
        pulse={ready.ok}
      />
    </div>
    <div class="mt-2 flex flex-wrap items-center gap-2">
      <span class="font-display text-xl font-bold tracking-[-0.03em] text-fg">
        {!ready.checked ? "Checking…" : ready.ok ? "Ready" : ready.status === "loading" ? "Loading" : "Not ready"}
      </span>
      <Badge tone={ready.ok ? "ok" : ready.status === "loading" ? "warn" : ready.checked ? "err" : "muted"}>
        {ready.status}
      </Badge>
    </div>
    <p class="mt-1 line-clamp-2 text-[11px] leading-relaxed text-muted" title={ready.error ?? ready.detail}>
      {ready.checked ? ready.detail : "/health/ready"}
    </p>
  </div>

  <div class="app-card p-4">
    <div class="flex items-center justify-between gap-2">
      <span class="dash-eyebrow">Node version</span>
      <Server class="size-3.5 text-muted-2" />
    </div>
    <div class="mt-2 truncate font-display text-xl font-bold tracking-[-0.03em] text-fg">
      {nodeVersion ?? "—"}
    </div>
    <p class="mt-1 text-[11px] text-muted">Service {live.service ?? "bitos-ai"} · {activeLabel}</p>
  </div>

  <div class="app-card p-4">
    <div class="flex items-center justify-between gap-2">
      <span class="dash-eyebrow">Uptime</span>
      <Clock class="size-3.5 text-muted-2" />
    </div>
    <div class="mt-2 truncate font-display text-xl font-bold tracking-[-0.03em] tabular text-fg">
      {formatUptime(uptimeSeconds)}
    </div>
    <p class="mt-1 text-[11px] text-muted">{uptimeSource}</p>
  </div>

  <div class="app-card p-4 sm:col-span-2 lg:col-span-1">
    <div class="flex items-center justify-between gap-2">
      <span class="dash-eyebrow">Endpoint</span>
      <Gauge class="size-3.5 text-muted-2" />
    </div>
    <CopyField value={endpointUrl} truncate class="mt-2" />
    <p class="mt-1 text-[11px] text-muted-2">Active node target for health, metrics, and status probes.</p>
  </div>
</div>
