<script lang="ts">
  import { onMount } from "svelte";
  import {
    Award,
    Clock,
    Coins,
    Lock,
    RefreshCw,
    ScrollText,
    ShieldCheck,
    TrendingUp,
    Zap,
  } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import Card from "$components/Card.svelte";
  import DataTable from "$components/DataTable.svelte";
  import EmptyState from "$components/EmptyState.svelte";
  import PageHeader from "$components/PageHeader.svelte";
  import { router } from "$lib/router.svelte";
  import type { EscrowEntry } from "$lib/types";
  import {
    formatAgo,
    formatBps,
    formatCountdown,
    formatDateTime,
    formatMsats,
    formatNumber,
    shortKey,
  } from "$lib/utils";
  import { auth } from "$state/auth.svelte";
  import {
    REPUTATION_NAMESPACE,
    reputation,
    type ReputationLabel,
  } from "$state/reputation.svelte";
  import { ui } from "$state/ui.svelte";
  import { wallet } from "$state/wallet.svelte";
  import {
    buildProviderEarnings,
    formatSatsExact,
    railShortLabel,
    type ProviderPayout,
  } from "./earnings-helpers";

  const ESCROW_TIMEOUT_MS = 30 * 60 * 1000;

  let now = $state(Date.now());
  let refreshing = $state(false);

  $effect(() => {
    const timer = setInterval(() => {
      now = Date.now();
    }, 1000);
    return () => clearInterval(timer);
  });

  onMount(() => {
    void wallet.refreshLedger();
  });

  const identityHex = $derived(auth.pubkeyHex);
  const hasIdentity = $derived(Boolean(identityHex));
  const identityLabel = $derived(auth.npub ?? identityHex ?? "");
  const earnings = $derived(
    buildProviderEarnings({
      settlements: wallet.settlements,
      escrows: wallet.escrows,
      identity: identityHex,
      now,
    }),
  );
  const summary = $derived(identityHex ? reputation.summaryFor(identityHex) : null);
  const scopeLabels = $derived(
    identityHex ? reputation.labelsFor(identityHex) : reputation.recentLabels(25),
  );
  const networkSummaries = $derived(reputation.summaryList);
  const trustedCount = $derived(reputation.trustedPubkeys.length);
  const heldEscrowRows = $derived(
    earnings.heldEscrows.map((entry) => {
      const deadline = escrowDeadline(entry);
      return { entry, deadline, expired: deadline <= now };
    }),
  );

  const kpiTiles = $derived.by(() => {
    const plural = (count: number, word: string) => `${formatNumber(count)} ${word}${count === 1 ? "" : "s"}`;
    return [
      {
        label: "Earned today",
        value: hasIdentity ? formatSatsExact(earnings.todayMsats) : "—",
        sub: hasIdentity ? formatMsats(earnings.todayMsats) : "Connect an identity to scope",
        icon: Coins,
        box: "bg-accent-soft text-accent",
        tone: "text-accent",
      },
      {
        label: "Earned · 7 days",
        value: hasIdentity ? formatSatsExact(earnings.weekMsats) : "—",
        sub: "Rolling 7-day window",
        icon: TrendingUp,
        box: "bg-ok-soft text-[var(--ok)]",
        tone: "text-[var(--ok)]",
      },
      {
        label: "Earned all-time",
        value: hasIdentity ? formatSatsExact(earnings.allTimeMsats) : "—",
        sub: hasIdentity
          ? `${plural(earnings.settlementJobs, "settled job")} · ${plural(earnings.freeContributions, "free share")}`
          : "Settled provider payouts",
        icon: Award,
        box: "bg-info-soft text-[var(--info)]",
        tone: "text-fg",
      },
      {
        label: "Pending escrow",
        value: hasIdentity ? formatSatsExact(earnings.pendingEscrowMsats) : "—",
        sub: hasIdentity ? `${plural(earnings.heldEscrows.length, "held lock")}` : "Awaiting settlement",
        icon: Clock,
        box: "bg-warn-soft text-[var(--warn)]",
        tone: "text-[var(--warn)]",
      },
      {
        label: "Zap tips received",
        value: hasIdentity ? formatSatsExact(earnings.zapTipsMsats) : "—",
        sub: hasIdentity ? `${plural(earnings.payoutsWithTips, "tipped split share")}` : "Split-share zap tips",
        icon: Zap,
        box: "bg-surface-2 text-muted",
        tone: "text-fg",
      },
    ];
  });

  const payoutColumns: Array<{
    key: string;
    label: string;
    sortable?: boolean;
    align?: "left" | "right" | "center";
    width?: string;
    value?: (row: ProviderPayout) => string | number;
  }> = [
    { key: "job_id", label: "Job", sortable: true, value: (row) => row.job_id },
    { key: "msats", label: "Earned", sortable: true, align: "right", width: "150px", value: (row) => row.msats },
    { key: "rail", label: "Rail", value: (row) => railShortLabel(row.rail) },
    { key: "settled_at_ms", label: "Settled", sortable: true, align: "right", width: "110px", value: (row) => row.settled_at_ms },
  ];

  function escrowDeadline(entry: EscrowEntry): number {
    return (entry.updated_at_ms || entry.created_at_ms || now) + ESCROW_TIMEOUT_MS;
  }

  function reputationTone(quarantined: boolean, bps: number): "err" | "ok" | "accent" | "muted" {
    if (quarantined) return "err";
    if (bps >= 8000) return "ok";
    if (bps > 0) return "accent";
    return "muted";
  }

  function labelScoreTone(label: ReputationLabel): "err" | "ok" | "warn" | "muted" {
    if (label.quarantined) return "err";
    if (label.scoreBps > 0) return "ok";
    if (label.scoreBps < 0) return "warn";
    return "muted";
  }

  async function refreshLedger(): Promise<void> {
    if (refreshing) return;
    refreshing = true;
    try {
      await wallet.refreshLedger();
      ui.toast(wallet.ledgerError ? "Earnings refresh failed" : "Earnings refreshed", {
        tone: wallet.ledgerError ? "warning" : "success",
        dedupeKey: "earnings-refresh",
      });
    } finally {
      refreshing = false;
    }
  }
</script>

<div class="space-y-5 sm:space-y-6">
  <PageHeader
    eyebrow="Provider · Earnings & Reputation"
    title="Earnings & Reputation Ledger"
    description="Track provider sats earned today, over 7 days, and all-time, pending escrow locks, split payouts, zap tips and NIP-32 reputation history."
    icon={Award}
  >
    {#snippet actions()}
      {#if hasIdentity}
        <Badge tone="accent">{shortKey(identityLabel, 8)}</Badge>
      {:else}
        <Badge tone="muted">No identity</Badge>
      {/if}
      {#if wallet.ledgerError}
        <Badge tone="warn">Ledger unavailable</Badge>
      {:else}
        <Badge tone="ok">Ledger synced</Badge>
      {/if}
      <Button
        variant="outline"
        size="sm"
        icon={RefreshCw}
        loading={refreshing}
        onclick={() => void refreshLedger()}
      >
        Refresh earnings
      </Button>
    {/snippet}
  </PageHeader>

  {#if !hasIdentity}
    <div
      class="app-card flex flex-col gap-3 border-[var(--info-border)] p-4 sm:flex-row sm:items-center sm:justify-between"
    >
      <div class="flex items-start gap-3">
        <span class="icon-box size-9 shrink-0 border-transparent bg-info-soft text-[var(--info)]">
          <ShieldCheck class="size-4" />
        </span>
        <div class="min-w-0">
          <h2 class="font-display text-sm font-semibold text-fg">Connect an identity to scope earnings</h2>
          <p class="mt-1 max-w-2xl text-xs leading-relaxed text-muted">
            Connect NIP-07 or enter a watch-only npub in Settings → Identity &amp; Security. Network NIP-32
            reputation stays visible below.
          </p>
        </div>
      </div>
      <Button variant="primary" size="sm" onclick={() => router.navigate("/settings/identity")}>
        Open Identity &amp; Security
      </Button>
    </div>
  {/if}

  {#if wallet.ledgerError}
    <div
      class="app-card flex items-start gap-3 border-[var(--warn-border)] p-4"
    >
      <span class="icon-box size-8 shrink-0 border-transparent bg-warn-soft text-[var(--warn)]">
        <Zap class="size-4" />
      </span>
      <div class="min-w-0">
        <h2 class="font-display text-sm font-semibold text-fg">Ledger unavailable</h2>
        <p class="mt-1 max-w-2xl text-xs leading-relaxed text-muted">
          Live <span class="font-mono">/v1/payments/ledger</span> unavailable ({wallet.ledgerError}) — showing the
          last loaded rows, if any. Start <code class="font-mono">bitos-ai serve</code> and refresh.
        </p>
      </div>
    </div>
  {/if}

  <div class="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-5">
    {#each kpiTiles as tile (tile.label)}
      <div class="app-card min-w-0 p-4">
        <div class="flex items-center gap-2.5">
          <span class={["icon-box size-8 shrink-0 border-transparent", tile.box].join(" ")}>
            <tile.icon class="size-4" />
          </span>
          <span class="dash-eyebrow min-w-0 leading-tight">{tile.label}</span>
        </div>
        <div
          class={[
            "mt-3 truncate font-display text-[1.35rem] font-bold leading-none tracking-[-0.03em] tabular sm:text-[1.6rem]",
            tile.tone,
          ].join(" ")}
        >
          {tile.value}
        </div>
        <div class="mt-1.5 text-[11px] leading-snug text-muted-2">{tile.sub}</div>
      </div>
    {/each}
  </div>

  <div class="grid gap-4 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,0.85fr)]">
    <Card
      title="Provider payouts"
      description="Sats settled to your identity from single-worker and Swarm split settlements."
      icon={Coins}
    >
      {#if !hasIdentity}
        <EmptyState
          title="Identity required"
          description="Connect NIP-07 or watch an npub to see settlements and escrow locks credited to your provider identity."
          icon={Award}
        />
      {:else}
        <div class="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div class="flex flex-wrap items-center gap-1.5">
            <Badge tone="muted">
              {formatNumber(earnings.payouts.length)} payout{earnings.payouts.length === 1 ? "" : "s"}
            </Badge>
            <Badge tone="muted">
              {formatNumber(earnings.settlementJobs)} settled job{earnings.settlementJobs === 1 ? "" : "s"}
            </Badge>
            {#if earnings.freeContributions > 0}
              <Badge tone="info">Free shares</Badge>
            {/if}
          </div>
          <span class="text-[10.5px] text-muted-2">Scoped to {shortKey(identityLabel, 8)}</span>
        </div>

        {#if earnings.heldEscrows.length > 0}
          <div class="mb-4 space-y-2">
            <h3 class="font-display text-[12px] font-semibold tracking-tight text-fg">Pending escrow locks</h3>
            {#each heldEscrowRows as row (`${row.entry.job_id}-${row.entry.created_at_ms}`)}
              <div
                class={[
                  "flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-widget)] border bg-surface px-3 py-2",
                  row.expired ? "border-[var(--err-border)]" : "border-line",
                ].join(" ")}
              >
                <div class="flex min-w-0 items-center gap-2">
                  <span class="icon-box size-6 shrink-0 border-transparent bg-warn-soft text-[var(--warn)]">
                    <Lock class="size-3" />
                  </span>
                  <span class="truncate font-mono text-[11px] font-semibold text-fg" title={row.entry.job_id}>
                    {shortKey(row.entry.job_id, 8)}
                  </span>
                </div>
                <div class="flex flex-wrap items-center gap-2">
                  <span class="font-display text-sm font-bold tabular text-fg">
                    {formatSatsExact(row.entry.locked_msats)}
                  </span>
                  {#if row.expired}
                    <Badge tone="err">Expired · refund window</Badge>
                  {:else}
                    <Badge tone="warn">
                      <Clock class="size-3" />
                      {formatCountdown(row.deadline, now)} left
                    </Badge>
                  {/if}
                </div>
              </div>
            {/each}
          </div>
        {/if}

        {#if earnings.payouts.length === 0}
          <EmptyState
            title="No provider payouts yet"
            description="When a job settles to your identity, each payout and split share appears here with its proof reference."
            icon={Coins}
          />
        {:else}
          <DataTable
            columns={payoutColumns}
            rows={earnings.payouts}
            rowKey={(row) => row.key}
            initialSortKey="settled_at_ms"
            initialSortDir="desc"
            maxHeight="360px"
            emptyTitle="No payouts"
            emptyDescription="No settlements match this identity yet."
          >
            {#snippet cell(row, col)}
              {#if col.key === "job_id"}
                <div class="min-w-0">
                  <span class="font-mono text-[11px] font-semibold text-fg" title={row.job_id}>{shortKey(row.job_id, 10)}</span>
                  <div class="mt-0.5 flex flex-wrap items-center gap-1">
                    {#if row.split}
                      <Badge tone="muted">Split share</Badge>
                    {/if}
                    {#if row.free_contribution}
                      <Badge tone="info">Free</Badge>
                    {/if}
                    <span class="truncate text-[10px] text-muted-2" title={row.proof_reference}>
                      Proof {shortKey(row.proof_reference, 6)}
                    </span>
                  </div>
                </div>
              {:else if col.key === "msats"}
                <div class="text-right">
                  <div class="font-display text-[12px] font-bold tabular text-fg">{formatSatsExact(row.msats)}</div>
                  <div class="font-mono text-[10px] text-muted-2">{formatMsats(row.msats)}</div>
                  {#if row.zap_tip_msats > 0}
                    <div class="mt-0.5 inline-flex items-center gap-1 text-[10px] text-[var(--info)]">
                      <Zap class="size-3" />
                      +{formatSatsExact(row.zap_tip_msats)} zap
                    </div>
                  {/if}
                </div>
              {:else if col.key === "rail"}
                <Badge tone={row.rail === "Lightning" ? "accent" : "info"}>{railShortLabel(row.rail)}</Badge>
              {:else if col.key === "settled_at_ms"}
                <span class="whitespace-nowrap text-[11px] text-muted" title={formatDateTime(row.settled_at_ms)}>
                  {formatAgo(row.settled_at_ms, now)}
                </span>
              {/if}
            {/snippet}
          </DataTable>
        {/if}
      {/if}
    </Card>

    <Card
      title="NIP-32 reputation"
      description={`Labels published under ${REPUTATION_NAMESPACE} for this identity.`}
      icon={ShieldCheck}
    >
      {#if !hasIdentity}
        <EmptyState
          title="Identity required"
          description="Connect NIP-07 or watch an npub to read the NIP-32 reputation summary for your provider identity."
          icon={ShieldCheck}
        />
      {:else if !summary}
        <EmptyState
          title="No NIP-32 reputation labels"
          description={`Relay subscriptions have not observed kind:1985 labels for ${shortKey(identityLabel, 8)} yet. Labels published by raters under ${REPUTATION_NAMESPACE} appear here automatically.`}
          icon={ShieldCheck}
        />
      {:else}
        <div class="flex items-start justify-between gap-3">
          <div class="min-w-0">
            <div class="dash-eyebrow">Reputation score</div>
            <div class="mt-1 font-display text-[2rem] font-bold leading-none tracking-[-0.03em] tabular text-fg">
              {formatBps(summary.reputationBps)}
            </div>
            <div class="mt-1.5 text-[11px] text-muted">
              Mean {formatBps(summary.meanScoreBps)} from {summary.totalReviews} rater{summary.totalReviews === 1 ? "" : "s"}
            </div>
          </div>
          <Badge tone={reputationTone(summary.quarantined, summary.reputationBps)}>
            {summary.quarantined ? "Quarantined" : summary.reputationBps >= 8000 ? "WoT trusted" : "Observed"}
          </Badge>
        </div>

        <div class="mt-4 h-2 w-full overflow-hidden rounded-full bg-surface-2" aria-hidden="true">
          <div
            class={[
              "h-full rounded-full transition-[width] duration-300",
              summary.quarantined
                ? "bg-[var(--err)]"
                : summary.reputationBps >= 8000
                  ? "bg-[var(--ok)]"
                  : "bg-accent",
            ].join(" ")}
            style:width={`${Math.max(0, Math.min(100, summary.reputationBps / 100))}%`}
          ></div>
        </div>

        <dl class="mt-4 grid grid-cols-2 gap-2.5">
          <div class="rounded-[var(--radius-widget)] border border-line bg-surface p-2.5">
            <dt class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Reviews</dt>
            <dd class="mt-0.5 font-display text-sm font-bold tabular text-fg">{summary.totalReviews}</dd>
          </div>
          <div class="rounded-[var(--radius-widget)] border border-line bg-surface p-2.5">
            <dt class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Positive</dt>
            <dd class="mt-0.5 font-display text-sm font-bold tabular text-[var(--ok)]">{summary.positiveReviews}</dd>
          </div>
          <div class="rounded-[var(--radius-widget)] border border-line bg-surface p-2.5">
            <dt class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Free contributions</dt>
            <dd class="mt-0.5 font-display text-sm font-bold tabular text-fg">{summary.freeContributions}</dd>
          </div>
          <div class="rounded-[var(--radius-widget)] border border-line bg-surface p-2.5">
            <dt class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Updated</dt>
            <dd class="mt-0.5 font-display text-sm font-bold text-fg">{formatAgo(summary.updatedAt, now)}</dd>
          </div>
        </dl>

        {#if summary.labels.length > 0}
          <div class="mt-4">
            <div class="dash-eyebrow mb-1.5">Label categories</div>
            <div class="flex flex-wrap gap-1.5">
              {#each summary.labels as label (label)}
                <Badge tone="muted">{label}</Badge>
              {/each}
            </div>
          </div>
        {/if}
      {/if}
    </Card>
  </div>

  <Card
    title={hasIdentity ? "Your NIP-32 label history" : "Network NIP-32 label index"}
    description={hasIdentity
      ? "Observed kind:1985 labels targeting your npub, newest first."
      : "Observed kind:1985 labels across subjects (connect an identity to scope this view)."}
    icon={ScrollText}
  >
    {#if scopeLabels.length === 0}
      <EmptyState
        title={hasIdentity ? "No labels for this identity yet" : "No NIP-32 labels observed yet"}
        description="Connect a relay in Join Relay; kind:1985 reputation labels under bitos.ai/reputation are indexed automatically."
        icon={ScrollText}
      >
        <Button variant="outline" size="sm" onclick={() => router.navigate("/relays")}>Open relays</Button>
      </EmptyState>
    {:else}
      <div class="mb-3 flex flex-wrap items-center gap-1.5">
        {#if hasIdentity}
          <Badge tone="muted">
            {scopeLabels.length} label{scopeLabels.length === 1 ? "" : "s"} · {shortKey(identityLabel, 8)}
          </Badge>
        {:else}
          <Badge tone="muted">{formatNumber(reputation.totalLabels)} labels observed</Badge>
          <Badge tone="muted">{formatNumber(networkSummaries.length)} subject{networkSummaries.length === 1 ? "" : "s"}</Badge>
          <Badge tone="ok">{formatNumber(trustedCount)} WoT trusted</Badge>
        {/if}
      </div>
      <ul class="space-y-2">
        {#each scopeLabels as label (label.id)}
          <li class="rounded-[var(--radius-widget)] border border-line bg-surface p-3">
            <div class="flex flex-wrap items-center justify-between gap-2">
              <div class="flex min-w-0 flex-wrap items-center gap-1.5">
                <Badge tone={labelScoreTone(label)}>{label.label || "label"}</Badge>
                <span class="font-mono text-[11px] font-semibold tabular text-fg">
                  {label.scoreBps >= 0 ? "+" : ""}{formatBps(label.scoreBps)}
                </span>
                {#if label.freeContributions > 0}
                  <Badge tone="info">
                    {formatNumber(label.freeContributions)} free contribution{label.freeContributions === 1 ? "" : "s"}
                  </Badge>
                {/if}
                {#if label.quarantined}
                  <Badge tone="err">Quarantined</Badge>
                {/if}
              </div>
              <span class="text-[10.5px] text-muted-2" title={formatDateTime(label.createdAt)}>
                {formatAgo(label.createdAt, now)}
              </span>
            </div>
            <div class="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-[10.5px] text-muted-2">
              {#if !hasIdentity}
                <span>
                  Subject <span class="font-mono text-toned">{shortKey(label.pubkey, 8)}</span>
                </span>
              {/if}
              <span>
                Rater <span class="font-mono text-toned">{shortKey(label.rater, 8)}</span>
              </span>
            </div>
            {#if label.comment}
              <p class="mt-1.5 line-clamp-2 text-[11px] leading-relaxed text-muted">{label.comment}</p>
            {/if}
          </li>
        {/each}
      </ul>
    {/if}
  </Card>
</div>
