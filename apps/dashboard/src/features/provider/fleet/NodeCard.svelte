<script lang="ts">
  import { Boxes, Clock, TriangleAlert } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import StatusDot from "$components/StatusDot.svelte";
  import { cn, formatBps, formatAgo } from "$lib/utils";
  import {
    buildMetrics,
    fleetAlert,
    hardwareLabel,
    modeLabel,
    statusBadgeTone,
    statusDotState,
    statusLabel,
    type FleetMetric,
    type FleetRow,
    type MetricTone,
  } from "./fleet-helpers";

  let { row, now }: { row: FleetRow; now: number } = $props();

  const metrics = $derived(buildMetrics(row));
  const alert = $derived(fleetAlert(row));
  const reliabilityPercent = $derived(Math.min(100, Math.max(0, row.reliabilityBps / 100)));
  const mode = $derived(modeLabel(row.mode));
  const modeTone = $derived(row.mode === "free" ? "ok" : row.mode === "pool" ? "info" : "accent");

  function barClass(tone: MetricTone): string {
    if (tone === "err") return "bg-[var(--err)]";
    if (tone === "warn") return "bg-[var(--warn)]";
    if (tone === "muted") return "bg-[var(--muted-2)]";
    return "bg-accent";
  }

  function flagClass(tone: MetricTone): string {
    if (tone === "err") return "text-[var(--err)]";
    if (tone === "warn") return "text-[var(--warn)]";
    return "text-muted-2";
  }
</script>

{#snippet metric(m: FleetMetric)}
  <div>
    <div class="flex items-baseline justify-between gap-2">
      <span class="text-[11px] font-medium text-muted">{m.label}</span>
      <span class="tabular text-[11px] font-semibold text-fg">{m.value}</span>
    </div>
    <div class="relative mt-1.5 h-1.5 overflow-hidden rounded-full bg-surface-2">
      <div
        class={cn("h-full rounded-full transition-[width] duration-300", barClass(m.tone))}
        style:width={`${Math.max(0, Math.min(100, m.percent))}%`}
      ></div>
      {#if m.thresholdPercent !== null}
        <span
          class="absolute inset-y-0 w-px bg-[var(--border-strong)]"
          style:left={`${Math.max(0, Math.min(100, m.thresholdPercent))}%`}
          title="Idle-guard threshold"
        ></span>
      {/if}
    </div>
    <div class="mt-1 flex items-center justify-between gap-2 text-[10px] text-muted-2">
      <span class="truncate">{m.hint}</span>
      {#if m.flag}
        <span class={cn("shrink-0 font-semibold", flagClass(m.tone))}>{m.flag}</span>
      {/if}
    </div>
  </div>
{/snippet}

<article
  class={cn(
    "app-card flex min-w-0 flex-col gap-3 p-4",
    alert.tone === "err" && "border-[var(--err-border)]",
    alert.tone === "warn" && "border-[var(--warn-border)]",
  )}
  aria-label={`Node ${row.name}: ${statusLabel(row.status)}`}
>
  <div class="flex items-start justify-between gap-2">
    <div class="min-w-0">
      <div class="flex items-center gap-2">
        <StatusDot
          state={statusDotState(row.status)}
          pulse={row.status === "online" || row.status === "busy"}
        />
        <h3 class="truncate font-display text-sm font-semibold tracking-tight text-fg" title={row.name}>
          {row.name}
        </h3>
      </div>
      <p class="mt-1 truncate text-[11px] text-muted-2">
        {row.region ? `${row.region} · ` : ""}{row.service} · {row.unit}
      </p>
    </div>
    <Badge tone="muted">{hardwareLabel(row.hardware)}</Badge>
  </div>

  <div class="flex flex-wrap items-center gap-1.5">
    <Badge tone={statusBadgeTone(row.status)}>{statusLabel(row.status)}</Badge>
    <Badge tone={modeTone}>{mode}</Badge>
    {#if row.status === "paused" && row.pauseReason === "thermal"}
      <Badge tone="err">Thermal pause</Badge>
    {:else if row.status === "paused" && row.pauseReason === "load"}
      <Badge tone="warn">Load pause</Badge>
    {/if}
    {#if row.mode === "free"}
      <span class="text-[10.5px] text-muted-2">0 sats</span>
    {:else}
      <span class="tabular text-[10.5px] text-muted-2">{row.priceSats} sats / {row.unit}</span>
    {/if}
    {#if row.live}
      <Badge tone="ok">Live snapshot</Badge>
    {:else}
      <Badge tone="muted">No live telemetry</Badge>
    {/if}
  </div>

  {#if alert.tone !== "none"}
    <div
      class={cn(
        "flex items-start gap-2 rounded-[var(--radius-widget)] border px-2.5 py-2",
        alert.tone === "err"
          ? "border-[var(--err-border)] bg-[var(--err-soft)] text-[var(--err)]"
          : "border-[var(--warn-border)] bg-[var(--warn-soft)] text-[var(--warn)]",
      )}
      role="status"
    >
      <TriangleAlert class="mt-0.5 size-3.5 shrink-0" />
      <div class="min-w-0">
        <div class="text-[11px] font-semibold">{alert.title}</div>
        <div class="mt-0.5 text-[10.5px] leading-relaxed opacity-90">{alert.detail}</div>
      </div>
    </div>
  {/if}

  <div class="rounded-[var(--radius-widget)] border border-line bg-surface px-2.5 py-2">
    <div class="flex items-start gap-2">
      <span class="icon-box mt-0.5 size-6 shrink-0 border-transparent bg-[var(--accent-soft)] text-accent">
        <Boxes class="size-3" />
      </span>
      <div class="min-w-0 flex-1">
        <div class="truncate font-mono text-[11px] text-fg" title={row.telemetry.activeModel}>
          {row.telemetry.activeModel}
        </div>
        <div class="mt-0.5 truncate text-[10.5px] text-muted-2">{row.telemetry.layerSlice}</div>
      </div>
    </div>
  </div>

  <div class="grid grid-cols-1 gap-3 sm:grid-cols-2">
    {#each metrics as m (m.key)}
      {@render metric(m)}
    {/each}
  </div>

  <div class="grid grid-cols-2 gap-3 border-t border-line pt-3">
    <div>
      <div class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Compute score</div>
      <div class="mt-0.5 flex items-baseline gap-1">
        <span class="font-display text-base font-semibold tabular text-fg">{row.telemetry.computeScore}</span>
        <span class="text-[10px] text-muted-2">/ 100</span>
      </div>
    </div>
    <div>
      <div class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Reliability</div>
      <div class="mt-0.5 flex items-baseline justify-between gap-2">
        <span class="font-display text-base font-semibold tabular text-fg">{formatBps(row.reliabilityBps)}</span>
      </div>
      <div class="mt-1 h-1 overflow-hidden rounded-full bg-surface-2">
        <div class="h-full rounded-full bg-[var(--ok)]" style:width={`${reliabilityPercent}%`}></div>
      </div>
    </div>
  </div>

  <div class="flex items-center justify-between gap-2 border-t border-line pt-2.5 text-[10.5px] text-muted-2">
    <span class="inline-flex min-w-0 items-center gap-1">
      <Clock class="size-3 shrink-0" />
      <span class="truncate">Heartbeat {formatAgo(row.telemetry.heartbeatAt, now)}</span>
    </span>
    <span class="truncate uppercase tracking-wide">{row.source}</span>
  </div>
</article>
