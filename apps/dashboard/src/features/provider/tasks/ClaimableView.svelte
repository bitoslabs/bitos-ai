<script lang="ts">
  import { onMount } from "svelte";
  import {
    CircleCheck,
    CircleDollarSign,
    Clock,
    Copy,
    Gift,
    Inbox,
    Layers,
    LogOut,
    type LucideIcon,
    Lock,
    RotateCcw,
    Search,
  } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import Card from "$components/Card.svelte";
  import ClusterScopeBanner from "$components/ClusterScopeBanner.svelte";
  import EmptyState from "$components/EmptyState.svelte";
  import PageHeader from "$components/PageHeader.svelte";
  import StatusDot from "$components/StatusDot.svelte";
  import Toggle from "$components/Toggle.svelte";
  import { filterJobsForCluster } from "$lib/cluster-scope";
  import { router } from "$lib/router.svelte";
  import {
    cn,
    copyText,
    formatAgo,
    formatBps,
    formatBytes,
    formatCountdown,
    formatNumber,
    shortKey,
  } from "$lib/utils";
  import { auth } from "$state/auth.svelte";
  import { jobs } from "$state/jobs.svelte";
  import { nodes } from "$state/nodes.svelte";
  import { relays } from "$state/relays.svelte";
  import { reputation } from "$state/reputation.svelte";
  import { ui } from "$state/ui.svelte";
  import JobDetailDrawer from "$features/public/tasks/JobDetailDrawer.svelte";
  import AutoAcceptPanel from "./AutoAcceptPanel.svelte";
  import {
    SERVICE_CATALOG,
    buildTaskViews,
    countModes,
    eventsStatusInfo,
    filterTasks,
    modeLabel,
    serviceLabel,
    type ModeFilter,
    type RequesterReputation,
    type TaskMode,
    WOT_TRUST_BPS,
  } from "./claimable-helpers";

  function lookupReputation(pubkey: string): RequesterReputation | null {
    const summary = reputation.summaryFor(pubkey);
    if (!summary) return null;
    return {
      bps: summary.reputationBps,
      trusted: !summary.quarantined && summary.meanScoreBps >= WOT_TRUST_BPS,
      reviews: summary.totalReviews,
    };
  }

  let now = $state(Date.now());
  let mode = $state<ModeFilter>("all");
  let minBidInput = $state("0");
  let service = $state("all");
  let search = $state("");
  let wotOnly = $state(relays.wotEnabled);
  let claimingId = $state<string | null>(null);
  let selectedJobId = $state<string | null>(null);
  let drawerOpen = $state(false);
  const selectedJob = $derived(
    selectedJobId ? (jobs.jobs.find((j) => j.id === selectedJobId) ?? null) : null,
  );

  const scopedJobs = $derived(
    filterJobsForCluster(jobs.jobs, relays.clusterNpub, nodes.all),
  );
  const allTasks = $derived(buildTaskViews(scopedJobs, jobs.autoAccept, lookupReputation));
  const totalOpenTasks = $derived(jobs.jobs.filter((job) => job.status === "submitted").length);
  const matchCount = $derived(allTasks.filter((task) => task.matchesRule).length);
  const minBidSats = $derived.by(() => {
    const parsed = Number(minBidInput);
    return Number.isFinite(parsed) && parsed > 0 ? parsed : 0;
  });
  const filtered = $derived(
    filterTasks(allTasks, { mode, minBidSats, service, search, wotOnly }),
  );
  const counts = $derived(countModes(allTasks));
  const eventsInfo = $derived(eventsStatusInfo(jobs.eventsStatus));

  type KpiTone = "ok" | "accent" | "info";

  const kpiToneClasses: Record<KpiTone, { icon: string; value: string }> = {
    ok: { icon: "bg-ok-soft text-[var(--ok)]", value: "text-[var(--ok)]" },
    accent: { icon: "bg-accent-soft text-accent", value: "text-accent" },
    info: { icon: "bg-info-soft text-[var(--info)]", value: "text-[var(--info)]" },
  };

  const kpiTiles = $derived.by(
    () =>
      [
        {
          label: "Open tasks",
          value: String(allTasks.length),
          sub: `${filtered.length} shown after filters`,
          icon: Inbox,
          tone: "accent" as const,
        },
        {
          label: "Match rule",
          value: String(matchCount),
          sub: "auto-accept candidates",
          icon: CircleCheck,
          tone: "ok" as const,
        },
        {
          label: "Paid",
          value: String(counts.paid),
          sub: "bid > 0 sats",
          icon: CircleDollarSign,
          tone: "accent" as const,
        },
        {
          label: "Free",
          value: String(counts.free),
          sub: "0-sat free requests",
          icon: Gift,
          tone: "info" as const,
        },
      ] satisfies Array<{
        label: string;
        value: string;
        sub: string;
        icon: LucideIcon;
        tone: KpiTone;
      }>,
  );

  const serviceList = $derived([
    ...new Set<string>([...SERVICE_CATALOG, ...allTasks.map((task) => task.job.service)]),
  ]);
  const hasFilters = $derived(
    mode !== "all" || minBidSats > 0 || service !== "all" || search.trim() !== "" || wotOnly,
  );

  const modeOrder: ModeFilter[] = ["all", "paid", "free", "pool"];
  const modeLabels: Record<ModeFilter, string> = {
    all: "All",
    paid: "Paid",
    free: "Free",
    pool: "Pool",
  };
  const modeChips = $derived(
    modeOrder.map((item) => ({ id: item, label: modeLabels[item], count: counts[item] })),
  );

  function modeTone(value: TaskMode): "ok" | "accent" | "info" {
    if (value === "free") return "ok";
    if (value === "pool") return "info";
    return "accent";
  }

  function clearFilters(): void {
    mode = "all";
    minBidInput = "0";
    service = "all";
    search = "";
    if (wotOnly) {
      wotOnly = false;
      relays.setWot(false);
    }
  }

  function resetClusterScope(): void {
    relays.leaveCluster();
    ui.toast("Reset to global view", {
      tone: "info",
      description: "Cluster scope cleared for the Claimable Task Board and Fleet Monitor.",
      dedupeKey: "cluster-left",
    });
  }

  async function copyJobId(id: string): Promise<void> {
    const ok = await copyText(id);
    ui.toast(ok ? "Job ID copied" : "Copy failed", {
      tone: ok ? "success" : "error",
      dedupeKey: "copy-job-id",
    });
  }

  function openTask(id: string): void {
    selectedJobId = id;
    drawerOpen = true;
  }

  async function claimTask(id: string): Promise<void> {
    if (!auth.permissions.canSign) {
      ui.authDialogOpen = true;
      ui.toast("Sign in required", {
        tone: "info",
        description: "Connect Extension, Remote/QR, or Local Key to claim tasks.",
      });
      return;
    }
    claimingId = id;
    try {
      await jobs.claimTask(id);
      ui.toast("Task claimed (kind:7000)", {
        tone: "success",
        description: "Open details to publish the result.",
      });
      openTask(id);
    } catch (error) {
      ui.toast("Claim failed", {
        tone: "error",
        description: error instanceof Error ? error.message : "Could not claim task.",
      });
    } finally {
      claimingId = null;
    }
  }

  function onWotChange(value: boolean): void {
    wotOnly = value;
    relays.setWot(value);
  }

  onMount(() => {
    const timer = setInterval(() => {
      now = Date.now();
    }, 1000);
    return () => clearInterval(timer);
  });
</script>

<div class="space-y-5 sm:space-y-6">
  <PageHeader
    eyebrow="Provider · Claimable Tasks"
    title="Open Claimable Task Board"
    description="Live board of submitted kind:5000 / kind:5050 requests and Swarm chunks matching your provider capabilities."
    icon={Inbox}
  >
    {#snippet actions()}
      <Badge tone={eventsInfo.tone}>
        <StatusDot
          state={eventsInfo.dot}
          pulse={jobs.eventsStatus === "open" || jobs.eventsStatus === "connecting"}
        />
        {eventsInfo.label}
      </Badge>
      {#if jobs.demoMode}
        <Badge tone="warn">Demo jobs</Badge>
      {:else}
        <Badge tone="ok">Live jobs</Badge>
      {/if}
    {/snippet}
  </PageHeader>

  {#if relays.clusterNpub}
    <ClusterScopeBanner
      clusterLabel={relays.clusterLabel}
      clusterNpub={relays.clusterNpub}
      shown={allTasks.length}
      total={totalOpenTasks}
      itemLabel="open task"
      onreset={resetClusterScope}
    />
  {/if}

  <div class="grid grid-cols-2 gap-3 xl:grid-cols-4">
    {#each kpiTiles as tile (tile.label)}
      <div class="app-card min-w-0 p-4">
        <div class="flex items-center gap-2.5">
          <span
            class={cn(
              "icon-box size-8 shrink-0 border-transparent",
              kpiToneClasses[tile.tone].icon,
            )}
          >
            <tile.icon class="size-4" />
          </span>
          <span class="dash-eyebrow truncate">{tile.label}</span>
        </div>
        <div
          class={cn(
            "mt-3 font-display text-[1.6rem] font-bold leading-none tracking-[-0.03em] tabular",
            kpiToneClasses[tile.tone].value,
          )}
        >
          {tile.value}
        </div>
        <div class="mt-1.5 truncate text-[11px] text-muted-2">{tile.sub}</div>
      </div>
    {/each}
  </div>

  <Card padded={true}>
    <div class="flex flex-col gap-3">
      <div class="flex flex-wrap items-center gap-1.5" role="group" aria-label="Filter tasks by mode">
        {#each modeChips as chip (chip.id)}
          <button
            type="button"
            aria-pressed={mode === chip.id}
            class={cn(
              "inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-[11px] font-semibold transition-colors",
              mode === chip.id
                ? "border-transparent bg-[var(--accent-soft)] text-accent"
                : "border-line bg-surface text-muted hover:text-fg",
            )}
            onclick={() => (mode = chip.id)}
          >
            {chip.label}
            <span class="tabular opacity-70">{chip.count}</span>
          </button>
        {/each}
      </div>

      <div class="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
        <label class="relative block min-w-0 sm:col-span-2 lg:col-span-1">
          <span class="sr-only">Search tasks</span>
          <Search class="pointer-events-none absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-muted-2" />
          <input
            class="input !pl-8"
            placeholder="Search tasks, requesters…"
            bind:value={search}
            aria-label="Search tasks"
          />
        </label>

        <label class="block min-w-0">
          <span class="sr-only">Minimum bid in sats</span>
          <input
            class="input tabular"
            type="number"
            min="0"
            step="1"
            placeholder="Min bid (sats)"
            value={minBidInput}
            oninput={(event) => (minBidInput = event.currentTarget.value)}
            aria-label="Minimum bid in sats"
          />
        </label>

        <label class="block min-w-0">
          <span class="sr-only">Service</span>
          <select
            class="input"
            value={service}
            onchange={(event) => (service = event.currentTarget.value)}
            aria-label="Filter by service"
          >
            <option value="all">All services</option>
            {#each serviceList as item (item)}
              <option value={item}>{serviceLabel(item)}</option>
            {/each}
          </select>
        </label>

        <div class="flex min-w-0 items-center rounded-[var(--radius-control)] border border-line bg-surface px-3 py-1.5">
          <Toggle
            checked={wotOnly}
            label="WoT trust only"
            description="Reputation ≥ 80% (local estimate)"
            onchange={onWotChange}
          />
        </div>
      </div>

      <div class="flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted-2">
        <div class="flex flex-wrap items-center gap-x-3 gap-y-1">
          <span class="inline-flex items-center gap-1.5">
            <span class="size-1.5 rounded-full bg-accent"></span>
            {allTasks.length} open task{allTasks.length === 1 ? "" : "s"}
          </span>
          <span>{matchCount} match auto-accept rule</span>
          {#if filtered.length !== allTasks.length}
            <span>{filtered.length} shown</span>
          {/if}
        </div>
        {#if hasFilters}
          <Button variant="ghost" size="sm" icon={RotateCcw} onclick={clearFilters}>
            Clear filters
          </Button>
        {/if}
      </div>
    </div>
  </Card>

  <div class="grid gap-5 xl:grid-cols-[minmax(0,1fr)_340px]">
    <div class="min-w-0">
      {#if allTasks.length === 0 && relays.clusterNpub}
        <EmptyState
          title="No open tasks match this cluster"
          description="No open kind:5000 / kind:5050 request matches the joined cluster identity or pool members. Reset to global to see every open task."
          icon={Inbox}
        >
          <Button variant="outline" size="sm" icon={LogOut} onclick={resetClusterScope}>
            Reset to global
          </Button>
        </EmptyState>
      {:else if allTasks.length === 0}
        <EmptyState
          title="No open tasks right now"
          description="Submitted kind:5000 / kind:5050 requests matching your capabilities will appear here live as SSE or relay events arrive."
          icon={Inbox}
        >
          <Button variant="outline" size="sm" onclick={() => router.navigate("/tasks")}>
            Submit a test task
          </Button>
          <Button variant="ghost" size="sm" onclick={() => router.navigate("/onboarding")}>
            Onboarding wizard
          </Button>
        </EmptyState>
      {:else if filtered.length === 0}
        <EmptyState
          title="No tasks match these filters"
          description="Loosen the bid, mode, service, or search filters to see more open tasks."
          icon={Search}
        >
          <Button variant="outline" size="sm" icon={RotateCcw} onclick={clearFilters}>
            Clear filters
          </Button>
        </EmptyState>
      {:else}
        <div class="space-y-3">
          {#each filtered as task (task.job.id)}
            <article class="app-card min-w-0 p-4" aria-label={`Task ${task.job.id}`}>
              <div class="flex flex-wrap items-start justify-between gap-2">
                <div class="flex flex-wrap items-center gap-1.5">
                  <Badge tone="accent">{serviceLabel(task.job.service)}</Badge>
                  <Badge tone={modeTone(task.mode)}>{modeLabel(task.mode)}</Badge>
                  {#if task.job.e2ee}
                    <Badge tone="info"><Lock class="size-3" /> E2EE</Badge>
                  {/if}
                  {#if task.matchesRule}
                    <Badge tone="ok">Matches rule</Badge>
                  {:else}
                    <Badge tone="muted">Outside rule</Badge>
                  {/if}
                </div>
                <div class="flex items-center gap-1.5 text-[10.5px] text-muted-2">
                  <Clock class="size-3" />
                  {#if now > task.deadlineAt}
                    <span class="font-semibold text-[var(--err)]">expired</span>
                  {:else}
                    <span class="tabular">{formatCountdown(task.deadlineAt, now)} left</span>
                  {/if}
                </div>
              </div>

              {#if task.job.prompt}
                <p class="mt-3 line-clamp-2 text-xs leading-relaxed text-toned">{task.job.prompt}</p>
              {/if}

              <dl class="mt-3 grid grid-cols-2 gap-x-4 gap-y-2.5 sm:grid-cols-4">
                <div class="min-w-0">
                  <dt class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">
                    Requester
                  </dt>
                  <dd class="mt-0.5 flex flex-wrap items-center gap-1.5">
                    <span class="truncate font-mono text-[11px] text-fg" title={task.job.requester}>
                      {shortKey(task.job.requester, 8)}
                    </span>
                    {#if task.reputationBps === null}
                      <Badge tone="muted">No NIP-32 reputation</Badge>
                    {:else}
                      <Badge tone={task.trusted ? "ok" : "muted"}>
                        {formatBps(task.reputationBps)} · {task.reputationReviews} rater{task.reputationReviews === 1
                          ? ""
                          : "s"}
                      </Badge>
                    {/if}
                  </dd>
                </div>
                <div class="min-w-0">
                  <dt class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Bid</dt>
                  <dd class="mt-0.5 text-[11px] font-semibold text-fg">
                    {#if task.mode === "free"}
                      FREE · 0 sats
                    {:else}
                      <span class="tabular">{formatNumber(task.job.bidSats)} sats</span>
                    {/if}
                  </dd>
                </div>
                <div class="min-w-0">
                  <dt class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">
                    Payload
                  </dt>
                  <dd class="mt-0.5 text-[11px] text-fg">{formatBytes(task.job.payloadBytes)}</dd>
                </div>
                <div class="min-w-0">
                  <dt class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">
                    Split / chunks
                  </dt>
                  <dd class="mt-0.5 inline-flex items-center gap-1 text-[11px] text-fg">
                    <Layers class="size-3 text-muted-2" />
                    {#if task.job.split}
                      Swarm · {task.job.chunksTotal} chunks
                    {:else}
                      Single provider · 1 chunk
                    {/if}
                  </dd>
                </div>
              </dl>

              <div class="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-line pt-2.5">
                <div class="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1 text-[10.5px] text-muted-2">
                  <span class="truncate font-mono" title={task.job.id}>{task.job.id}</span>
                  <span>age {formatAgo(task.job.createdAt, now)}</span>
                  {#if task.job.chunksTotal > 1}
                    <span class="tabular">{task.job.chunksVerified}/{task.job.chunksTotal} verified</span>
                  {/if}
                </div>
                <div class="flex flex-wrap items-center gap-1.5">
                  <Button
                    variant="ghost"
                    size="sm"
                    icon={Copy}
                    onclick={() => copyJobId(task.job.id)}
                  >
                    Copy ID
                  </Button>
                  <Button variant="outline" size="sm" onclick={() => openTask(task.job.id)}>
                    Details
                  </Button>
                  <Button
                    variant="primary"
                    size="sm"
                    icon={CircleCheck}
                    loading={claimingId === task.job.id}
                    onclick={() => void claimTask(task.job.id)}
                  >
                    Claim
                  </Button>
                </div>
              </div>
            </article>
          {/each}
        </div>
      {/if}
    </div>

    <div class="min-w-0 xl:sticky xl:top-20 xl:self-start">
      <AutoAcceptPanel {matchCount} openCount={allTasks.length} />
    </div>
  </div>
</div>

<JobDetailDrawer bind:open={drawerOpen} job={selectedJob} />
