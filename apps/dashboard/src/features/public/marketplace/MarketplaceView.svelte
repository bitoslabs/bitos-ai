<script lang="ts">
  import {
    CircleDollarSign,
    RefreshCw,
    Search,
    Server,
    ShieldCheck,
    Store,
    Wifi,
    X,
  } from "@lucide/svelte";
  import type { Component } from "svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import EmptyState from "$components/EmptyState.svelte";
  import PageHeader from "$components/PageHeader.svelte";
  import Toggle from "$components/Toggle.svelte";
  import type { NodeListing } from "$lib/types";
  import { cn, formatBps, formatNumber } from "$lib/utils";
  import { nodes } from "$state/nodes.svelte";
  import { ui } from "$state/ui.svelte";
  import NodeCard from "./NodeCard.svelte";
  import NodeDrawer from "./NodeDrawer.svelte";
  import StatTile from "$components/StatTile.svelte";
  import {
    computeNodeStats,
    filterAndSortNodes,
    HARDWARE_OPTIONS,
    MODE_OPTIONS,
    SERVICE_OPTIONS,
    SORT_OPTIONS,
    type ModeFilter,
    type NodeFilters,
    type NodeSortKey,
  } from "./marketplace-helpers";

  let query = $state("");
  let service = $state("all");
  let mode = $state<ModeFilter>("all");
  let hardware = $state("all");
  let maxPrice = $state<number | undefined>(undefined);
  let maxLatency = $state<number | undefined>(undefined);
  let minReliability = $state(0);
  let onlineOnly = $state(false);
  let sortBy = $state<NodeSortKey>("reliability");

  let selectedId = $state<string | null>(null);
  let drawerOpen = $state(false);
  let now = $state(Date.now());

  const allNodes = $derived(nodes.all);
  const filters = $derived<NodeFilters>({
    query,
    service,
    mode,
    hardware,
    maxPrice: typeof maxPrice === "number" && Number.isFinite(maxPrice) ? Math.max(0, maxPrice) : null,
    maxLatency: typeof maxLatency === "number" && Number.isFinite(maxLatency) ? Math.max(0, maxLatency) : null,
    minReliabilityBps: minReliability,
    onlineOnly,
    sort: sortBy,
  });
  const stats = $derived(computeNodeStats(allNodes));
  const filtered = $derived(filterAndSortNodes(allNodes, filters));
  const selectedNode = $derived(allNodes.find((node) => node.id === selectedId) ?? null);

  const hasActiveFilters = $derived(
    query.trim() !== "" ||
      service !== "all" ||
      mode !== "all" ||
      hardware !== "all" ||
      typeof maxPrice === "number" ||
      typeof maxLatency === "number" ||
      minReliability > 0 ||
      onlineOnly,
  );

  const statTiles: Array<{ label: string; value: string; sub: string; icon: Component<any>; tone: string }> = $derived([
    {
      label: "Total nodes",
      value: formatNumber(stats.total),
      sub: `${stats.online} reachable now`,
      icon: Server,
      tone: "text-accent bg-accent-soft",
    },
    {
      label: "Online",
      value: formatNumber(stats.online),
      sub: `${stats.pool} pool workers`,
      icon: Wifi,
      tone: "text-[var(--ok)] bg-ok-soft",
    },
    {
      label: "Free vs Paid",
      value: `${stats.free} free`,
      sub: `${stats.paid} paid · ${stats.pool} pool`,
      icon: CircleDollarSign,
      tone: "text-accent-2 bg-info-soft",
    },
    {
      label: "Avg reliability",
      value: formatBps(stats.avgReliabilityBps),
      sub: stats.avgLatencyMs !== null ? `${formatNumber(stats.avgLatencyMs)} ms avg latency` : "latency n/a",
      icon: ShieldCheck,
      tone: "text-[var(--info)] bg-info-soft",
    },
  ]);

  $effect(() => {
    const timer = setInterval(() => {
      now = Date.now();
    }, 30_000);
    return () => clearInterval(timer);
  });

  function openNode(node: NodeListing): void {
    selectedId = node.id;
    drawerOpen = true;
  }

  function resetFilters(): void {
    query = "";
    service = "all";
    mode = "all";
    hardware = "all";
    maxPrice = undefined;
    maxLatency = undefined;
    minReliability = 0;
    onlineOnly = false;
    sortBy = "reliability";
  }

  async function refresh(): Promise<void> {
    await nodes.refreshFromApi();
    if (nodes.lastError) {
      ui.toast("Marketplace refresh failed", {
        tone: "warning",
        description: nodes.lastError,
        dedupeKey: "marketplace-refresh",
      });
    } else {
      ui.toast("Node registry refreshed", {
        tone: "success",
        description: `${nodes.all.length} nodes loaded`,
        dedupeKey: "marketplace-refresh",
      });
    }
  }
</script>

<div class="space-y-5 sm:space-y-6">
  <PageHeader
    eyebrow="Public · Discovery"
    title="Marketplace"
    description="Discover live nodes, services, pricing and hardware from kind:31990 announcements and the local worker registry. Filtering runs locally with zero network stalls."
    icon={Store}
  >
    {#snippet actions()}
      {#if nodes.demoMode}
        <Badge tone="warn">Demo data</Badge>
      {/if}
      <Badge tone={nodes.demoMode ? "warn" : "ok"}>{allNodes.length} nodes</Badge>
      <Button variant="outline" icon={RefreshCw} loading={nodes.loading} onclick={refresh}>Refresh</Button>
    {/snippet}
  </PageHeader>

  <div class="grid grid-cols-2 gap-3 lg:grid-cols-4">
    {#each statTiles as tile (tile.label)}
      <StatTile label={tile.label} value={tile.value} sub={tile.sub} icon={tile.icon} tone={tile.tone} />
    {/each}
  </div>

  {#if nodes.lastError}
    <div class="flex items-start gap-2.5 rounded-[var(--radius-widget)] border border-[var(--warn-border)] bg-warn-soft px-3.5 py-2.5 text-[11.5px] leading-relaxed text-[var(--warn)]">
      <span class="mt-0.5 shrink-0 font-semibold">!</span>
      <div>
        <span class="font-semibold">Live API refresh failed.</span>
        Showing cached/demo listings. {nodes.lastError}
      </div>
    </div>
  {/if}

  <div class="app-card space-y-3 p-3 sm:p-4">
    <div class="flex flex-col gap-2 md:flex-row md:items-center">
      <div class="relative min-w-0 flex-1">
        <Search class="pointer-events-none absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-muted-2" />
        <input
          class="input !pl-8"
          placeholder="Search nodes, models, regions, npub…"
          aria-label="Search nodes"
          bind:value={query}
        />
      </div>
      <select class="input md:w-[220px]" aria-label="Sort nodes" bind:value={sortBy}>
        {#each SORT_OPTIONS as option (option.value)}
          <option value={option.value}>{option.label}</option>
        {/each}
      </select>
    </div>

    <div class="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
      <div class="flex flex-wrap items-center gap-1.5" role="group" aria-label="Filter by mode">
        {#each MODE_OPTIONS as option (option.value)}
          <button
            type="button"
            aria-pressed={mode === option.value}
            class={cn(
              "rounded-full border px-3 py-1 text-[11px] font-semibold transition-colors",
              mode === option.value
                ? "border-[var(--accent-border)] bg-accent-soft text-accent"
                : "border-line bg-surface text-muted hover:text-fg",
            )}
            onclick={() => (mode = option.value)}
          >
            {option.label}
          </button>
        {/each}
      </div>
      <div class="w-full max-w-[230px] shrink-0">
        <Toggle
          checked={onlineOnly}
          label="Online only"
          description="Hide paused & offline nodes"
          onchange={(value) => (onlineOnly = value)}
        />
      </div>
    </div>

    <div class="grid grid-cols-2 gap-3 sm:grid-cols-4 xl:grid-cols-5">
      <label class="block">
        <span class="mb-1 block text-[11px] font-medium text-muted">Service</span>
        <select class="input" aria-label="Filter by service" bind:value={service}>
          <option value="all">All services</option>
          {#each SERVICE_OPTIONS as option (option.value)}
            <option value={option.value}>{option.label}</option>
          {/each}
        </select>
      </label>
      <label class="block">
        <span class="mb-1 block text-[11px] font-medium text-muted">Hardware</span>
        <select class="input" aria-label="Filter by hardware" bind:value={hardware}>
          <option value="all">Any hardware</option>
          {#each HARDWARE_OPTIONS as option (option.value)}
            <option value={option.value}>{option.label}</option>
          {/each}
        </select>
      </label>
      <label class="block">
        <span class="mb-1 block text-[11px] font-medium text-muted">Max price (sats)</span>
        <input
          class="input tabular"
          type="number"
          min="0"
          step="1"
          placeholder="Any"
          aria-label="Maximum price in sats"
          bind:value={maxPrice}
        />
      </label>
      <label class="block">
        <span class="mb-1 block text-[11px] font-medium text-muted">Max latency (ms)</span>
        <input
          class="input tabular"
          type="number"
          min="0"
          step="10"
          placeholder="Any"
          aria-label="Maximum latency in milliseconds"
          bind:value={maxLatency}
        />
      </label>
      <label class="col-span-2 block sm:col-span-4 xl:col-span-1">
        <span class="mb-1 flex items-center justify-between gap-2 text-[11px] font-medium text-muted">
          <span>Min reliability</span>
          <span class="font-mono text-[10.5px] text-toned">{minReliability > 0 ? formatBps(minReliability) : "Any"}</span>
        </span>
        <input
          type="range"
          min="0"
          max="10000"
          step="100"
          style="--pct: {(minReliability / 100).toFixed(1)}%;"
          class="bd-range mt-3"
          aria-label="Minimum reliability in basis points"
          bind:value={minReliability}
        />
      </label>
    </div>
  </div>

  <div class="flex flex-wrap items-center justify-between gap-2">
    <p class="text-[11.5px] text-muted">
      Showing <span class="font-semibold text-fg tabular">{filtered.length}</span> of
      <span class="font-semibold text-fg tabular">{allNodes.length}</span> nodes
    </p>
    {#if hasActiveFilters}
      <Button variant="ghost" size="sm" icon={X} onclick={resetFilters}>Reset filters</Button>
    {/if}
  </div>

  {#if nodes.loading && filtered.length === 0}
    <div class="grid gap-4 sm:grid-cols-2 xl:grid-cols-3" aria-busy="true" aria-label="Loading nodes">
      {#each [1, 2, 3, 4, 5, 6] as key (key)}
        <div class="app-card space-y-3 p-4">
          <div class="flex items-center gap-3">
            <div class="skeleton size-9 shrink-0 rounded-xl"></div>
            <div class="min-w-0 flex-1 space-y-1.5">
              <div class="skeleton h-3.5 w-2/3"></div>
              <div class="skeleton h-2.5 w-1/2"></div>
            </div>
          </div>
          <div class="skeleton h-2.5 w-full"></div>
          <div class="flex gap-2">
            <div class="skeleton h-5 w-16 rounded-full"></div>
            <div class="skeleton h-5 w-20 rounded-full"></div>
          </div>
        </div>
      {/each}
    </div>
  {:else if filtered.length === 0}
    <EmptyState
      title="No nodes match your filters"
      description="Try widening the price, latency or reliability bounds, switching hardware, or resetting all filters."
      icon={Store}
    >
      <Button variant="outline" size="sm" icon={X} onclick={resetFilters}>Reset filters</Button>
    </EmptyState>
  {:else}
    <div class="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
      {#each filtered as node (node.id)}
        <NodeCard {node} onselect={openNode} {now} />
      {/each}
    </div>
  {/if}
</div>

<NodeDrawer bind:open={drawerOpen} node={selectedNode} />
