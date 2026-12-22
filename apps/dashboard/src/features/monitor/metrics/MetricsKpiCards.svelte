<script lang="ts">
  import { Activity, CircleCheck, Clock, Gauge, HeartPulse, Server } from "@lucide/svelte";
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
  <!-- Live probe -->
  <div class="app-card p-4">
    <div class="flex items-center justify-between gap-2">
      <div class="flex items-center gap-2.5">
        <span class="icon-box size-8 shrink-0 border-transparent bg-accent-soft text-accent">
          <Activity class="size-4" />
        </span>
        <span class="dash-eyebrow">Live probe</span>
      </div>
      <StatusDot state={!live.checked ? "connecting" : live.ok ? "ok" : "error"} pulse={live.ok} />
    </div>
    <div class="mt-3 flex flex-wrap items-center gap-2">
      <span class="font-display text-xl font-bold leading-none tracking-[-0.03em] text-fg">
        {!live.checked ? "Checking…" : live.ok ? "Online" : "Offline"}
      </span>
      {#if live.ok}
        <Badge tone="ok">{live.status}</Badge>
      {:else if live.checked}
        <Badge tone="err">unreachable</Badge>
      {/if}
    </div>
    <p class="mt-1.5 truncate text-[11px] text-muted" title={live.error ?? endpointUrl}>
      {#if live.ok}
        {live.service ?? "bitos-ai"} · {live.latencyMs ?? "—"} ms
      {:else if live.checked}
        {live.error ?? "/health/live failed"}
      {:else}
        /health/live
      {/if}
    </p>
  </div>

  <!-- Ready probe -->
  <div class="app-card p-4">
    <div class="flex items-center justify-between gap-2">
      <div class="flex items-center gap-2.5">
        <span
          class={[
            "icon-box size-8 shrink-0 border-transparent",
            ready.ok
              ? "bg-ok-soft text-[var(--ok)]"
              : ready.checked
                ? "bg-warn-soft text-[var(--warn)]"
                : "bg-surface-2 text-muted",
          ].join(" ")}
        >
          {#if ready.ok}
            <CircleCheck class="size-4" />
          {:else}
            <HeartPulse class="size-4" />
          {/if}
        </span>
        <span class="dash-eyebrow">Ready probe</span>
      </div>
      <StatusDot
        state={!ready.checked ? "connecting" : ready.ok ? "ok" : ready.status === "loading" ? "warn" : "error"}
        pulse={ready.ok}
      />
    </div>
    <div class="mt-3 flex flex-wrap items-center gap-2">
      <span class="font-display text-xl font-bold leading-none tracking-[-0.03em] text-fg">
        {!ready.checked ? "Checking…" : ready.ok ? "Ready" : ready.status === "loading" ? "Loading" : "Not ready"}
      </span>
      <Badge tone={ready.ok ? "ok" : ready.status === "loading" ? "warn" : ready.checked ? "err" : "muted"}>
        {ready.status}
      </Badge>
    </div>
    <p class="mt-1.5 line-clamp-2 text-[11px] leading-relaxed text-muted" title={ready.error ?? ready.detail}>
      {ready.checked ? ready.detail : "/health/ready"}
    </p>
  </div>

  <!-- Node version -->
  <div class="app-card p-4">
    <div class="flex items-center justify-between gap-2">
      <div class="flex items-center gap-2.5">
        <span class="icon-box size-8 shrink-0 border-transparent bg-surface-2 text-muted">
          <Server class="size-4" />
        </span>
        <span class="dash-eyebrow">Node version</span>
      </div>
    </div>
    <div class="mt-3 truncate font-display text-xl font-bold leading-none tracking-[-0.03em] text-fg">
      {nodeVersion ?? "—"}
    </div>
    <p class="mt-1.5 truncate text-[11px] text-muted">Service {live.service ?? "bitos-ai"} · {activeLabel}</p>
  </div>

  <!-- Uptime -->
  <div class="app-card p-4">
    <div class="flex items-center justify-between gap-2">
      <div class="flex items-center gap-2.5">
        <span class="icon-box size-8 shrink-0 border-transparent bg-surface-2 text-muted">
          <Clock class="size-4" />
        </span>
        <span class="dash-eyebrow">Uptime</span>
      </div>
    </div>
    <div class="mt-3 truncate font-display text-xl font-bold leading-none tracking-[-0.03em] tabular text-fg">
      {formatUptime(uptimeSeconds)}
    </div>
    <p class="mt-1.5 truncate text-[11px] text-muted">{uptimeSource}</p>
  </div>

  <!-- Endpoint -->
  <div class="app-card p-4 sm:col-span-2 lg:col-span-1">
    <div class="flex items-center justify-between gap-2">
      <div class="flex items-center gap-2.5">
        <span class="icon-box size-8 shrink-0 border-transparent bg-surface-2 text-muted">
          <Gauge class="size-4" />
        </span>
        <span class="dash-eyebrow">Endpoint</span>
      </div>
    </div>
    <CopyField value={endpointUrl} truncate class="mt-3" />
    <p class="mt-1.5 text-[11px] text-muted-2">Active node target for health, metrics and status probes.</p>
  </div>
</div>
