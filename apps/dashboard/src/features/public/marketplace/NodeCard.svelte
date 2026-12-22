<script lang="ts">
  import {
    ArrowUpRight,
    Clock,
    CircuitBoard,
    Cpu,
    Laptop,
    Layers,
    MapPin,
    Microchip,
    Router,
    Server,
    Sparkles,
    Zap,
  } from "@lucide/svelte";
  import type { Component } from "svelte";
  import Badge from "$components/Badge.svelte";
  import StatusDot from "$components/StatusDot.svelte";
  import type { NodeListing } from "$lib/types";
  import { cn, formatAgo, formatBps, formatNumber } from "$lib/utils";
  import {
    hardwareLabel,
    isFreeNode,
    modeLabel,
    nodeStatusDot,
    nodeStatusLabel,
    reliabilityColor,
    reliabilityWidth,
    serviceLabel,
  } from "./marketplace-helpers";

  let {
    node,
    onselect,
    now = Date.now(),
  }: {
    node: NodeListing;
    onselect: (node: NodeListing) => void;
    now?: number;
  } = $props();

  const hardwareIcons: Record<string, Component<any>> = {
    gpu: Microchip,
    "apple-m1": Laptop,
    rpi5: CircuitBoard,
    esp32: Router,
    "cpu-x86": Server,
  };

  const HardwareIcon = $derived(hardwareIcons[node.hardware] ?? Cpu);
  const free = $derived(isFreeNode(node));
  const modeBadge = $derived(node.mode === "free" ? "FREE" : node.mode === "pool" ? "POOL / SWARM" : node.mode === "paid" ? "PAID" : "UNLISTED");
  const visibleModels = $derived(node.models.slice(0, 3));
  const extraModels = $derived(Math.max(0, node.models.length - visibleModels.length));

  function open(): void {
    onselect(node);
  }

  function onKeydown(event: KeyboardEvent): void {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      open();
    }
  }
</script>

<div
  role="button"
  tabindex="0"
  aria-label={`View node details for ${node.name}`}
  class="app-card group flex min-w-0 cursor-pointer flex-col gap-3 p-4 text-left transition duration-150 hover:border-[var(--border-bright)] hover:bg-surface-2/40 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)]"
  onclick={open}
  onkeydown={onKeydown}
>
  <div class="flex items-start gap-3">
    <span class="icon-box size-9 shrink-0 border-transparent bg-accent-soft text-accent">
      <HardwareIcon class="size-4" />
    </span>
    <div class="min-w-0 flex-1">
      <div class="flex items-start justify-between gap-2">
        <h3 class="truncate font-display text-sm font-semibold tracking-[-0.015em] text-fg" title={node.name}>
          {node.name}
        </h3>
        <ArrowUpRight class="mt-0.5 size-3.5 shrink-0 text-muted-2 transition group-hover:text-accent" />
      </div>
      <div class="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-[11px] text-muted">
        <StatusDot state={nodeStatusDot(node.status)} label={nodeStatusLabel(node.status)} />
        {#if node.region}
          <span class="inline-flex items-center gap-1">
            <MapPin class="size-3" />
            {node.region}
          </span>
        {/if}
        <span class="inline-flex items-center gap-1 text-muted-2">
          <Clock class="size-3" />
          {formatAgo(node.updatedAt, now)}
        </span>
      </div>
    </div>
  </div>

  <div class="flex flex-wrap items-center gap-1.5">
    <Badge tone={node.mode === "free" ? "accent" : node.mode === "pool" ? "info" : "default"}>{modeBadge}</Badge>
    <Badge>{serviceLabel(node.service)}</Badge>
    <Badge>{hardwareLabel(node.hardware)}</Badge>
    {#if node.source === "nostr"}
      <Badge tone="muted">kind:31990</Badge>
    {:else if node.source === "api"}
      <Badge tone="muted">/v1/workers</Badge>
    {:else if node.source === "merged"}
      <Badge tone="muted">31990 + API</Badge>
    {/if}
  </div>

  <div
    class={cn(
      "flex flex-wrap items-baseline justify-between gap-2 rounded-[var(--radius-widget-sm)] border px-3 py-2.5",
      free ? "border-[var(--accent-border)] bg-accent-soft" : "border-line bg-surface",
    )}
  >
    {#if free}
      <div class="flex flex-wrap items-baseline gap-1.5">
        <span class="font-display text-lg font-bold leading-none text-accent">FREE</span>
        <span class="text-[11px] font-medium text-muted">0 sats · {node.unit}</span>
      </div>
      <span class="inline-flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wide text-accent-2">
        <Sparkles class="size-3" />
        Community
      </span>
    {:else if node.mode === "pool"}
      <div class="flex flex-wrap items-baseline gap-1.5">
        <span class="font-display text-lg font-bold leading-none text-fg tabular">{formatNumber(node.priceSats)}</span>
        <span class="text-[11px] font-medium text-muted">sats / {node.unit}</span>
      </div>
      <span class="inline-flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wide text-[var(--info)]">
        <Layers class="size-3" />
        Split payout
      </span>
    {:else}
      <div class="flex flex-wrap items-baseline gap-1.5">
        <span class="font-display text-lg font-bold leading-none text-fg tabular">{formatNumber(node.priceSats)}</span>
        <span class="text-[11px] font-medium text-muted">sats / {node.unit}</span>
      </div>
      <span class="inline-flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wide text-muted">
        <Zap class="size-3" />
        {modeLabel(node.mode)}
      </span>
    {/if}
  </div>

  <div class="min-h-[48px]">
    {#if visibleModels.length > 0}
      <div class="flex flex-wrap gap-1.5">
        {#each visibleModels as model (model)}
          <span class="truncate rounded-full border border-line bg-surface px-2 py-0.5 font-mono text-[10px] text-muted">
            {model}
          </span>
        {/each}
        {#if extraModels > 0}
          <span class="rounded-full border border-line bg-surface px-2 py-0.5 font-mono text-[10px] text-muted-2">
            +{extraModels}
          </span>
        {/if}
      </div>
    {:else}
      <span class="text-[11px] text-muted-2">No advertised models</span>
    {/if}
  </div>

  <div class="grid grid-cols-2 gap-3 border-t border-line pt-3">
    <div class="min-w-0">
      <div class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Latency</div>
      <div class="mt-0.5 font-mono text-xs text-toned tabular">
        {node.latencyMs !== null ? `${formatNumber(node.latencyMs)} ms` : "—"}
      </div>
    </div>
    <div class="min-w-0">
      <div class="flex items-baseline justify-between gap-2">
        <span class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Reliability</span>
        <span class="font-mono text-[11px] font-semibold text-fg tabular">{formatBps(node.reliabilityBps)}</span>
      </div>
      <div class="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-surface-2" aria-hidden="true">
        <div
          class="h-full rounded-full transition-all"
          style:width={reliabilityWidth(node.reliabilityBps)}
          style:background={reliabilityColor(node.reliabilityBps)}
        ></div>
      </div>
    </div>
  </div>
</div>
