<script lang="ts">
  import {
    Activity,
    CircleCheck,
    CircleDollarSign,
    Clock,
    Layers,
    ListChecks,
    Plus,
    RefreshCw,
  } from "@lucide/svelte";
  import type { Component } from "svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import Card from "$components/Card.svelte";
  import DataTable from "$components/DataTable.svelte";
  import Drawer from "$components/Drawer.svelte";
  import PageHeader from "$components/PageHeader.svelte";
  import StatusDot from "$components/StatusDot.svelte";
  import Tabs from "$components/Tabs.svelte";
  import type { JobRecord } from "$lib/types";
  import { cn, formatAgo, formatNumber, shortKey } from "$lib/utils";
  import { jobs } from "$state/jobs.svelte";
  import { ui } from "$state/ui.svelte";
  import JobDetailDrawer from "./JobDetailDrawer.svelte";
  import JobSubmitForm from "./JobSubmitForm.svelte";
  import StatTile from "$components/StatTile.svelte";
  import {
    computeJobStats,
    filterJobs,
    jobModeLabel,
    jobModeTone,
    jobStatusDot,
    jobStatusLabel,
    jobStatusTone,
    serviceLabel,
    type JobFilter,
  } from "./tasks-helpers";

  let selectedId = $state<string | null>(null);
  let drawerOpen = $state(false);
  let submitOpen = $state(false);

  const stats = $derived(computeJobStats(jobs.jobs));
  const selectedJob = $derived(jobs.jobs.find((job) => job.id === selectedId) ?? null);
  const filteredJobs = $derived(filterJobs(jobs.jobs, jobs.activeFilter));

  const tabCounts = $derived({
    all: jobs.jobs.length,
    active: filterJobs(jobs.jobs, "active").length,
    settled: filterJobs(jobs.jobs, "settled").length,
    failed: filterJobs(jobs.jobs, "failed").length,
  });

  const tabs = $derived([
    { id: "all", label: "All", count: tabCounts.all },
    { id: "active", label: "Active", count: tabCounts.active },
    { id: "settled", label: "Settled", count: tabCounts.settled },
    { id: "failed", label: "Failed", count: tabCounts.failed },
  ]);

  const eventsTone = $derived.by(() => {
    if (jobs.eventsStatus === "open") return "ok" as const;
    if (jobs.eventsStatus === "connecting") return "info" as const;
    if (jobs.eventsStatus === "reconnecting") return "warn" as const;
    return "muted" as const;
  });
  const eventsLabel = $derived.by(() => {
    if (jobs.eventsStatus === "open") return "SSE live";
    if (jobs.eventsStatus === "connecting") return "SSE connecting";
    if (jobs.eventsStatus === "reconnecting") return "SSE reconnecting";
    if (jobs.eventsStatus === "closed") return "SSE closed";
    return "SSE idle";
  });
  const eventsDot = $derived.by(() => {
    if (jobs.eventsStatus === "open") return "connected" as const;
    if (jobs.eventsStatus === "connecting") return "connecting" as const;
    if (jobs.eventsStatus === "reconnecting") return "warn" as const;
    return "offline" as const;
  });

  const kpiTiles: Array<{ label: string; value: string; sub: string; icon: Component<any>; tone: string }> = $derived([
    {
      label: "Active jobs",
      value: formatNumber(stats.active),
      sub: `${formatNumber(stats.lockedSats)} sats locked in escrow`,
      icon: Activity,
      tone: "text-accent bg-accent-soft",
    },
    {
      label: "Verified",
      value: formatNumber(stats.verified),
      sub: "verified + settled results",
      icon: CircleCheck,
      tone: "text-[var(--ok)] bg-ok-soft",
    },
    {
      label: "Settled sats",
      value: `${formatNumber(stats.settledSats)} sats`,
      sub: "released from escrow",
      icon: CircleDollarSign,
      tone: "text-accent-2 bg-info-soft",
    },
    {
      label: "Swarm chunks",
      value: `${stats.swarmChunksVerified}/${stats.totalChunks}`,
      sub: "chunks verified across split jobs",
      icon: Layers,
      tone: "text-[var(--info)] bg-info-soft",
    },
  ]);

  const columns: Array<{
    key: string;
    label: string;
    sortable?: boolean;
    align?: "left" | "right" | "center";
    width?: string;
    value?: (row: JobRecord) => string | number;
  }> = [
    { key: "id", label: "Job", sortable: true, width: "170px" },
    { key: "service", label: "Service", sortable: true },
    { key: "mode", label: "Mode", value: (row) => jobModeLabel(row) },
    { key: "bidSats", label: "Bid", sortable: true, align: "right", width: "96px" },
    { key: "progress", label: "Progress", sortable: true, align: "right", width: "132px", value: (row) => row.progress },
    { key: "status", label: "Status", sortable: true, width: "126px" },
    { key: "updatedAt", label: "Updated", sortable: true, align: "right", width: "96px" },
  ];

  function openJob(job: JobRecord): void {
    selectedId = job.id;
    drawerOpen = true;
  }

  function onFilterChange(id: string): void {
    jobs.activeFilter = id as JobFilter;
  }

  function onSubmitted(job: JobRecord): void {
    jobs.activeFilter = "active";
    selectedId = job.id;
    drawerOpen = true;
  }

  function reconnectEvents(): void {
    jobs.startMarketplaceEvents();
    ui.toast("Reconnecting marketplace SSE", {
      tone: "info",
      description: "Listening for job, chunk and settlement events.",
      dedupeKey: "jobs-sse",
    });
  }
</script>

<div class="space-y-5 sm:space-y-6">
  <PageHeader
    eyebrow="Public · Tasks & Swarm"
    title="Tasks & Swarm"
    description="Submit general-compute, IoT or AI batch jobs with a sat bid (0 = free) and track live status, kind:7000 feedback, Swarm chunk verification, outputs and receipts."
    icon={ListChecks}
  >
    {#snippet actions()}
      {#if jobs.demoMode}
        <Badge tone="warn">Demo data</Badge>
      {/if}
      <Badge tone={eventsTone}>
        <StatusDot state={eventsDot} pulse={jobs.eventsStatus === "open"} />
        {eventsLabel}
      </Badge>
      <Button variant="outline" size="sm" icon={RefreshCw} onclick={reconnectEvents}>Reconnect SSE</Button>
      <Button variant="primary" size="sm" icon={Plus} onclick={() => (submitOpen = true)}>Submit task</Button>
    {/snippet}
  </PageHeader>

  <div class="grid grid-cols-2 gap-3 lg:grid-cols-4">
    {#each kpiTiles as tile (tile.label)}
      <StatTile label={tile.label} value={tile.value} sub={tile.sub} icon={tile.icon} tone={tile.tone} />
    {/each}
  </div>

  <Card
    title="Live job tracker"
    description="Requests (kind:5000 / 5050), streaming feedback (kind:7000) and results (kind:6050). Click any row for timeline, chunks and receipt."
    icon={ListChecks}
  >
      {#snippet actions()}
        <Badge tone="muted">{filteredJobs.length} shown</Badge>
      {/snippet}

      <div class="mb-3 flex flex-wrap items-center justify-between gap-2">
        <Tabs tabs={tabs} active={jobs.activeFilter} onchange={onFilterChange} size="sm" />
      </div>

      <DataTable
        {columns}
        rows={filteredJobs}
        rowKey={(row) => row.id}
        searchable={true}
        searchPlaceholder="Search jobs, prompts, workers…"
        searchText={(row) => `${row.id} ${row.service} ${row.prompt ?? ""} ${row.worker ?? ""} ${row.requester}`}
        onRowClick={openJob}
        initialSortKey="updatedAt"
        initialSortDir="desc"
        maxHeight="560px"
        emptyTitle="No jobs in this view"
        emptyDescription="Submit a job on the left or switch filter tabs to see demo, active and settled jobs."
        class="min-w-0"
      >
        {#snippet cell(job, col)}
          {#if col.key === "id"}
            <div class="min-w-0">
              <div class="font-mono text-[11px] font-semibold text-fg">{shortKey(job.id, 8)}</div>
              <div class="max-w-[180px] truncate text-[10px] text-muted-2" title={job.prompt ?? ""}>
                {job.prompt ?? "No prompt"}
              </div>
            </div>
          {:else if col.key === "service"}
            <span class="inline-flex items-center gap-1.5 text-[11.5px] text-toned">
              {#if job.split}
                <Layers class="size-3 text-accent-2" />
              {/if}
              {serviceLabel(job.service)}
            </span>
          {:else if col.key === "mode"}
            <Badge tone={jobModeTone(job)}>{jobModeLabel(job)}</Badge>
          {:else if col.key === "bidSats"}
            <span class={cn("font-mono text-[11px] tabular", job.bidSats === 0 ? "font-semibold text-accent" : "text-fg")}>
              {job.bidSats === 0 ? "FREE" : `${formatNumber(job.bidSats)} sats`}
            </span>
          {:else if col.key === "progress"}
            <div class="ml-auto flex w-[112px] items-center gap-2">
              <div class="h-1.5 flex-1 overflow-hidden rounded-full bg-surface-2" aria-hidden="true">
                <div
                  class={cn(
                    "h-full rounded-full",
                    job.status === "failed"
                      ? "bg-[var(--err)]"
                      : job.status === "settled" || job.status === "verified"
                        ? "bg-[var(--ok)]"
                        : "bg-accent",
                  )}
                  style:width={`${Math.round(job.progress * 100)}%`}
                ></div>
              </div>
              <span class="w-9 text-right font-mono text-[10px] text-muted tabular">
                {Math.round(job.progress * 100)}%
              </span>
            </div>
          {:else if col.key === "status"}
            <Badge tone={jobStatusTone(job.status)}>
              <StatusDot state={jobStatusDot(job.status)} />
              {jobStatusLabel(job.status)}
            </Badge>
          {:else if col.key === "updatedAt"}
            <span class="inline-flex items-center gap-1 whitespace-nowrap text-[10.5px] text-muted-2">
              <Clock class="size-3" />
              {formatAgo(job.updatedAt)}
            </span>
          {:else}
            {String(job[col.key as keyof JobRecord] ?? "—")}
          {/if}
        {/snippet}
      </DataTable>
    </Card>
</div>

<Drawer
  bind:open={submitOpen}
  title="Submit task"
  description="Dispatch a general-compute, IoT or AI batch job with a sat bid (0 = free)."
  width="max-w-lg"
>
  <JobSubmitForm
    onsubmitted={(job) => {
      submitOpen = false;
      onSubmitted(job);
    }}
  />
</Drawer>

<JobDetailDrawer bind:open={drawerOpen} job={selectedJob} />
