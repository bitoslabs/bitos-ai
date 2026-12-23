<script lang="ts">
  import { onMount } from "svelte";
  import {
    Activity,
    AlertTriangle,
    CircleCheck,
    CirclePause,
    LayoutGrid,
    List,
    LogOut,
    type LucideIcon,
    MemoryStick,
    Moon,
    RefreshCw,
    Server,
    ShieldCheck,
  } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import Card from "$components/Card.svelte";
  import ClusterScopeBanner from "$components/ClusterScopeBanner.svelte";
  import DataTable from "$components/DataTable.svelte";
  import EmptyState from "$components/EmptyState.svelte";
  import PageHeader from "$components/PageHeader.svelte";
  import StatusDot from "$components/StatusDot.svelte";
  import { filterNodesForCluster } from "$lib/cluster-scope";
  import { cn, formatAgo, formatBps, formatNumber } from "$lib/utils";
  import { auth } from "$state/auth.svelte";
  import { nodes } from "$state/nodes.svelte";
  import { relays } from "$state/relays.svelte";
  import { ui } from "$state/ui.svelte";
  import NodeCard from "./NodeCard.svelte";
  import {
    buildFleetRows,
    fleetKpis,
    formatMemMb,
    hardwareLabel,
    statusBadgeTone,
    statusDotState,
    statusLabel,
    type FleetRow,
    type LiveSnapshot,
  } from "./fleet-helpers";
  import { FleetLive, type FleetEventState } from "./fleet-live";

  let view = $state<"cards" | "table">("cards");
  let now = $state(Date.now());
  let snapshot = $state<LiveSnapshot | null>(null);
  let nodeStatusLoading = $state(true);
  let nodeStatusError = $state<string | null>(null);
  let workersError = $state<string | null>(null);
  let eventsState = $state<FleetEventState>("connecting");
  let refreshing = $state(false);
  let liveController: FleetLive | null = null;

  const localName = $derived(auth.activeEndpoint?.label ?? "Local node");
  const allRows = $derived(buildFleetRows(nodes.all, snapshot, localName));
  const rows = $derived(filterNodesForCluster(allRows, relays.clusterNpub));
  const kpis = $derived(fleetKpis(rows));

  type KpiTone = "ok" | "warn" | "accent" | "muted";

  const kpiToneClasses: Record<KpiTone, { icon: string; value: string }> = {
    ok: { icon: "bg-ok-soft text-[var(--ok)]", value: "text-[var(--ok)]" },
    warn: { icon: "bg-warn-soft text-[var(--warn)]", value: "text-[var(--warn)]" },
    accent: { icon: "bg-accent-soft text-accent", value: "text-accent" },
    muted: { icon: "bg-surface-2 text-muted", value: "text-muted" },
  };

  const kpiCards = $derived.by(
    () =>
      [
        {
          label: "Available",
          value: String(kpis.online),
          sub: `${kpis.totalNodes} nodes in fleet`,
          icon: CircleCheck,
          tone: "ok" as const,
        },
        {
          label: "Idle only",
          value: String(kpis.idleOnly),
          sub: "claims when host is idle",
          icon: Moon,
          tone: "warn" as const,
        },
        {
          label: "Busy",
          value: String(kpis.busy),
          sub: "running jobs",
          icon: Activity,
          tone: "accent" as const,
        },
        {
          label: "Paused / offline",
          value: String(kpis.pausedOrOffline),
          sub: "needs attention",
          icon: CirclePause,
          tone: kpis.pausedOrOffline > 0 ? ("warn" as const) : ("muted" as const),
        },
        {
          label: "Avg reliability",
          value: formatBps(kpis.avgReliabilityBps),
          sub: "across fleet",
          icon: ShieldCheck,
          tone: "ok" as const,
        },
        {
          label: "Capacity",
          value: `${formatMemMb(kpis.totalVramMb)} VRAM`,
          sub: `${formatMemMb(kpis.totalRamMb)} RAM`,
          icon: MemoryStick,
          tone: "accent" as const,
        },
      ] satisfies Array<{
        label: string;
        value: string;
        sub: string;
        icon: LucideIcon;
        tone: KpiTone;
      }>,
  );

  const columns = [
    { key: "name", label: "Node", sortable: true, value: (row: FleetRow) => row.name },
    {
      key: "status",
      label: "Status",
      sortable: true,
      value: (row: FleetRow) => statusLabel(row.status),
    },
    {
      key: "hardware",
      label: "Hardware",
      sortable: true,
      value: (row: FleetRow) => hardwareLabel(row.hardware),
    },
    {
      key: "models",
      label: "Models",
      value: (row: FleetRow) => `${row.telemetry.activeModel} ${row.telemetry.layerSlice}`,
    },
    {
      key: "vram",
      label: "VRAM",
      value: (row: FleetRow) =>
        row.telemetry.vramUsedMb ??
        (row.telemetry.vramUnified ? (row.telemetry.ramUsedMb ?? -1) : row.telemetry.vramTotalMb),
    },
    {
      key: "reliabilityBps",
      label: "Reliability",
      sortable: true,
      align: "right" as const,
      value: (row: FleetRow) => row.reliabilityBps,
    },
    {
      key: "latencyMs",
      label: "Latency",
      sortable: true,
      align: "right" as const,
      value: (row: FleetRow) => row.latencyMs ?? 999_999,
    },
    {
      key: "updatedAt",
      label: "Updated",
      sortable: true,
      value: (row: FleetRow) => row.telemetry.heartbeatAt,
    },
  ];

  async function refresh(): Promise<void> {
    if (refreshing) return;
    refreshing = true;
    try {
      if (liveController) {
        await liveController.refreshAll();
      } else {
        await nodes.refreshFromApi();
      }
      now = Date.now();
      const statusFailed = Boolean(nodeStatusError) || snapshot?.reachable === false;
      const workersFailed = Boolean(workersError || nodes.lastError);
      if (statusFailed || workersFailed) {
        ui.toast("Fleet refresh incomplete", {
          tone: "warning",
          description: statusFailed
            ? "Node status unreachable — keeping the last live snapshot."
            : nodes.demoMode
              ? "Live marketplace API unreachable — showing cached/demo listings."
              : "Live marketplace API unreachable — showing last known listings.",
          dedupeKey: "fleet-refresh",
        });
      } else {
        ui.toast("Fleet refreshed", {
          tone: "success",
          description: `${rows.length} nodes · live node status`,
          dedupeKey: "fleet-refresh",
        });
      }
    } finally {
      refreshing = false;
    }
  }

  function resetClusterScope(): void {
    relays.leaveCluster();
    ui.toast("Reset to global view", {
      tone: "info",
      description: "Cluster scope cleared for the Fleet Monitor and Claimable Task Board.",
      dedupeKey: "cluster-left",
    });
  }

  onMount(() => {
    const controller = new FleetLive({
      fetchNodeStatus: () => auth.api.nodeStatus(),
      refreshWorkers: async () => {
        await nodes.refreshFromApi();
        if (nodes.lastError) throw new Error(nodes.lastError);
      },
      onSnapshot: (next) => {
        snapshot = next;
        nodeStatusLoading = false;
      },
      onSnapshotError: (message) => {
        nodeStatusError = message;
      },
      onWorkersError: (message) => {
        workersError = message;
      },
      onEventsStatus: (state) => {
        eventsState = state;
      },
      subscribeEvents: (onEvent, onStatus) =>
        auth.api.subscribeMarketplaceEvents(onEvent, onStatus),
    });
    liveController = controller;
    controller.start();
    const timer = setInterval(() => {
      now = Date.now();
    }, 1_000);
    return () => {
      liveController = null;
      controller.stop();
      clearInterval(timer);
    };
  });
</script>

<div class="space-y-5 sm:space-y-6">
  <PageHeader
    eyebrow="Provider · Fleet Monitor"
    title="Fleet Monitor"
    description="Live fleet monitor — polls node status every 5s, streams relay/worker events, and tracks compute scores, idle-guard thresholds, thermal pauses, and reliability. Load and temperature show “No data” unless the node reports them."
    icon={Server}
  >
    {#snippet actions()}
      {#if nodes.demoMode}
        <Badge tone="warn">Demo fleet</Badge>
      {:else}
        <Badge tone="ok">Live fleet</Badge>
      {/if}
      {#if snapshot?.reachable}
        <Badge tone={nodeStatusError ? "warn" : "ok"}>
          {nodeStatusError ? "Node status stale" : "Node status live"}
        </Badge>
      {:else}
        <Badge tone="muted">Node status offline</Badge>
      {/if}
      <Button variant="outline" size="sm" icon={RefreshCw} loading={refreshing} onclick={refresh}>
        Refresh
      </Button>
    {/snippet}
  </PageHeader>

  {#if relays.clusterNpub}
    <ClusterScopeBanner
      clusterLabel={relays.clusterLabel}
      clusterNpub={relays.clusterNpub}
      shown={rows.length}
      total={allRows.length}
      itemLabel="node"
      onreset={resetClusterScope}
    />
  {/if}

  <div class="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-[11px] text-muted-2">
    <div class="flex flex-wrap items-center gap-x-4 gap-y-1">
      <span>Last sync: {nodes.lastSyncAt ? formatAgo(nodes.lastSyncAt, now) : "never"}</span>
      <span>
        Node status:
        {nodeStatusLoading
          ? "checking…"
          : snapshot?.reachable
            ? `${nodeStatusError ? "stale" : "live"} ${snapshot.version ? `v${snapshot.version}` : ""}`.trim()
            : "unreachable"}
      </span>
      <span>
        Relays:
        {snapshot?.relays
          ? `${snapshot.relays.connected}/${snapshot.relays.total} connected`
          : "—"}
      </span>
      <span>Events: {eventsState}</span>
      {#if snapshot?.fetchedAt}
        <span>Snapshot: {formatAgo(snapshot.fetchedAt, now)}</span>
      {/if}
      {#if auth.activeEndpoint}
        <span class="font-mono">{auth.activeEndpoint.baseUrl.replace(/^https?:\/\//, "")}</span>
      {/if}
    </div>
    <div
      role="group"
      aria-label="Fleet view mode"
      class="inline-flex items-center gap-1 rounded-[var(--radius-control)] border border-line bg-surface p-1"
    >
      <button
        type="button"
        aria-pressed={view === "cards"}
        class={cn(
          "inline-flex items-center gap-1.5 rounded-[calc(var(--radius-control)-2px)] px-2.5 py-1 text-[11px] font-medium transition-colors",
          view === "cards" ? "bg-panel text-fg shadow-sm" : "text-muted hover:text-fg",
        )}
        onclick={() => (view = "cards")}
      >
        <LayoutGrid class="size-3.5" /> Cards
      </button>
      <button
        type="button"
        aria-pressed={view === "table"}
        class={cn(
          "inline-flex items-center gap-1.5 rounded-[calc(var(--radius-control)-2px)] px-2.5 py-1 text-[11px] font-medium transition-colors",
          view === "table" ? "bg-panel text-fg shadow-sm" : "text-muted hover:text-fg",
        )}
        onclick={() => (view = "table")}
      >
        <List class="size-3.5" /> Table
      </button>
    </div>
  </div>

  {#if nodeStatusError || workersError || nodes.lastError}
    <div
      class="flex flex-wrap items-start justify-between gap-2 rounded-[var(--radius-widget)] border border-[var(--warn-border)] bg-warn-soft px-3.5 py-2.5 text-[11px] text-[var(--warn)]"
      role="alert"
    >
      <div class="flex min-w-0 items-start gap-2">
        <AlertTriangle class="mt-0.5 size-3.5 shrink-0" />
        <div class="min-w-0 space-y-0.5">
          {#if nodeStatusError}
            <p>
              Node status refresh failed ({nodeStatusError}) — keeping the last live snapshot{snapshot?.fetchedAt
                ? ` from ${formatAgo(snapshot.fetchedAt, now)}`
                : ""}.
            </p>
          {/if}
          {#if workersError || nodes.lastError}
            <p>
              Worker reliability refresh failed ({workersError ?? nodes.lastError}) — keeping previously
              loaded nodes.
            </p>
          {/if}
        </div>
      </div>
      <Button variant="outline" size="sm" icon={RefreshCw} loading={refreshing} onclick={refresh}>
        Retry
      </Button>
    </div>
  {/if}

  {#if snapshot?.reachable && snapshot.hardware && (snapshot.hardware.cpuPercent === null || snapshot.hardware.tempC === null)}
    <p class="text-[11px] leading-relaxed text-muted-2">
      This node endpoint does not report {snapshot.hardware.cpuPercent === null ? "CPU load" : ""}{snapshot.hardware.cpuPercent ===
        null && snapshot.hardware.tempC === null
        ? " or "
        : ""}{snapshot.hardware.tempC === null ? "temperature" : ""} yet — those fields stay “No data”
      while RAM capacity, loaded models, relays, reliability and idle-guard thresholds update live.
    </p>
  {/if}

  <div class="grid grid-cols-2 gap-3 md:grid-cols-3 2xl:grid-cols-6">
    {#each kpiCards as card (card.label)}
      <div class="app-card min-w-0 p-4">
        <div class="flex items-center gap-2.5">
          <span
            class={cn(
              "icon-box size-8 shrink-0 border-transparent",
              kpiToneClasses[card.tone].icon,
            )}
          >
            <card.icon class="size-4" />
          </span>
          <span class="dash-eyebrow min-w-0 leading-tight">{card.label}</span>
        </div>
        <div
          class={cn(
            "mt-3 truncate font-display text-[1.35rem] font-bold leading-none tracking-[-0.03em] tabular sm:text-[1.6rem]",
            kpiToneClasses[card.tone].value,
          )}
        >
          {card.value}
        </div>
        <div class="mt-1.5 truncate text-[11px] text-muted-2">{card.sub}</div>
      </div>
    {/each}
  </div>

  {#if view === "cards"}
    {#if rows.length === 0}
      <EmptyState
        title={relays.clusterNpub ? "No nodes match this cluster" : "No nodes in fleet"}
        description={relays.clusterNpub
          ? "No discovered node identity matches the joined cluster npub. Reset to global to see the full network."
          : "Register a worker or connect a relay to discover nodes. Demo nodes appear when no live source is reachable."}
        icon={Server}
      >
        {#if relays.clusterNpub}
          <Button variant="outline" size="sm" icon={LogOut} onclick={resetClusterScope}>
            Reset to global
          </Button>
        {:else}
          <Button variant="outline" size="sm" icon={RefreshCw} loading={refreshing} onclick={refresh}>
            Refresh fleet
          </Button>
        {/if}
      </EmptyState>
    {:else}
      <div class="grid gap-4 sm:grid-cols-2 2xl:grid-cols-3">
        {#each rows as row (row.id)}
          <NodeCard {row} {now} />
        {/each}
      </div>
    {/if}
  {:else}
    <Card padded={true}>
      <DataTable
        {columns}
        rows={rows}
        rowKey={(row) => row.id}
        searchable={true}
        searchPlaceholder="Search nodes, models, hardware…"
        searchText={(row) =>
          `${row.name} ${row.status} ${row.hardware} ${row.service} ${row.telemetry.activeModel} ${row.region ?? ""}`}
        emptyTitle={relays.clusterNpub ? "No nodes match this cluster" : "No nodes in fleet"}
        emptyDescription={relays.clusterNpub
          ? "No discovered node identity matches the joined cluster npub. Reset to global from the banner above."
          : "Register a worker or connect a relay to discover nodes."}
        rowClass={(row) =>
          row.pauseReason === "thermal"
            ? "bg-[var(--err-soft)]"
            : row.status === "paused"
              ? "bg-[var(--warn-soft)]"
              : ""}
      >
        {#snippet cell(row: FleetRow, col: { key: string })}
          {#if col.key === "name"}
            <div class="flex items-center gap-2">
              <StatusDot
                state={statusDotState(row.status)}
                pulse={row.status === "online" || row.status === "busy"}
              />
              <div class="min-w-0">
                <div class="truncate font-medium text-fg">{row.name}</div>
                <div class="truncate text-[10.5px] text-muted-2">
                  {row.region ?? row.service} · {row.live ? "live telemetry" : "no live telemetry"}
                </div>
              </div>
            </div>
          {:else if col.key === "status"}
            <div class="flex flex-wrap items-center gap-1">
              <Badge tone={statusBadgeTone(row.status)}>{statusLabel(row.status)}</Badge>
              {#if row.status === "paused" && row.pauseReason === "thermal"}
                <Badge tone="err">Thermal</Badge>
              {:else if row.status === "paused" && row.pauseReason === "load"}
                <Badge tone="warn">Load</Badge>
              {/if}
            </div>
          {:else if col.key === "hardware"}
            <div class="text-fg">{hardwareLabel(row.hardware)}</div>
            <div class="text-[10.5px] text-muted-2">{row.service}</div>
          {:else if col.key === "models"}
            <div
              class="max-w-[200px] truncate font-mono text-[11px] text-toned"
              title={row.telemetry.activeModel}
            >
              {row.telemetry.activeModel}
            </div>
            <div class="truncate text-[10px] text-muted-2">{row.telemetry.layerSlice}</div>
          {:else if col.key === "vram"}
            <div class="tabular">
              {#if row.telemetry.vramUsedMb !== null && row.telemetry.vramTotalMb > 0}
                {formatMemMb(row.telemetry.vramUsedMb)} / {formatMemMb(row.telemetry.vramTotalMb)}
              {:else if row.telemetry.vramUsedMb !== null && row.telemetry.vramUnified}
                {formatMemMb(row.telemetry.vramUsedMb)} unified
              {:else if row.telemetry.vramTotalMb > 0}
                {formatMemMb(row.telemetry.vramTotalMb)} advertised
              {:else}
                —
              {/if}
            </div>
            <div class="text-[10px] text-muted-2">
              {row.status === "offline" || row.telemetry.tempC === null
                ? "—"
                : `${Math.round(row.telemetry.tempC)}°C`}
            </div>
          {:else if col.key === "reliabilityBps"}
            <div class="text-right">
              <span class="tabular font-medium text-fg">{formatBps(row.reliabilityBps)}</span>
              <div class="ml-auto mt-1 h-1 w-16 overflow-hidden rounded-full bg-surface-2">
                <div
                  class="h-full rounded-full bg-[var(--ok)]"
                  style:width={`${Math.min(100, Math.max(0, row.reliabilityBps / 100))}%`}
                ></div>
              </div>
            </div>
          {:else if col.key === "latencyMs"}
            <span class="tabular">{row.latencyMs ? `${formatNumber(row.latencyMs)} ms` : "—"}</span>
          {:else if col.key === "updatedAt"}
            <span class="text-muted">{formatAgo(row.telemetry.heartbeatAt, now)}</span>
          {/if}
        {/snippet}
      </DataTable>
    </Card>
  {/if}
</div>
