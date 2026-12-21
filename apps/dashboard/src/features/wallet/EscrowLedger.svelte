<script lang="ts">
  import {
    AlertTriangle,
    ChevronRight,
    CircleCheck,
    CircleX,
    FileJson,
    FileSpreadsheet,
    Lock,
    Receipt,
    RefreshCw,
  } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import Card from "$components/Card.svelte";
  import CopyField from "$components/CopyField.svelte";
  import DataTable from "$components/DataTable.svelte";
  import Drawer from "$components/Drawer.svelte";
  import EmptyState from "$components/EmptyState.svelte";
  import type { EscrowEntry, SettlementRecord } from "$lib/types";
  import {
    downloadText,
    formatDateTime,
    formatMsats,
    shortKey,
    toCsv,
  } from "$lib/utils";
  import { verifySplitSum, wallet } from "$state/wallet.svelte";
  import { ui } from "$state/ui.svelte";
  import EscrowCard from "./EscrowCard.svelte";
  import SplitBreakdown from "./SplitBreakdown.svelte";
  import {
    buildLedgerCsvRows,
    buildLedgerExportJson,
    railDisplay,
    railMintShort,
    railText,
    satsExact,
  } from "./wallet-helpers";

  type Column = {
    key: string;
    label: string;
    sortable?: boolean;
    align?: "left" | "right" | "center";
    width?: string;
    value?: (row: SettlementRecord) => string | number;
  };

  const settlementColumns: Column[] = [
    { key: "job_id", label: "Job ID", sortable: true, value: (row) => row.job_id },
    { key: "requester_id", label: "Requester", value: (row) => shortKey(row.requester_id, 7) },
    { key: "worker_id", label: "Worker", value: (row) => shortKey(row.worker_id, 7) },
    { key: "rail", label: "Rail", value: (row) => railDisplay(row.rail).label },
    { key: "settled_msats", label: "Settled", align: "right", sortable: true, value: (row) => row.settled_msats },
    { key: "proof_reference", label: "Proof reference", value: (row) => row.proof_reference },
    { key: "settled_at_ms", label: "Settled at", sortable: true, value: (row) => row.settled_at_ms },
    { key: "splits", label: "Split breakdown", align: "right", value: (row) => row.splits?.length ?? 0 },
  ];

  let now = $state(Date.now());
  let refreshing = $state(false);
  let drawerOpen = $state(false);
  let selected = $state<SettlementRecord | null>(null);

  $effect(() => {
    const timer = setInterval(() => {
      now = Date.now();
    }, 1000);
    return () => clearInterval(timer);
  });

  const escrowsSorted = $derived(
    [...wallet.escrows].sort((a, b) => {
      const rank = (entry: EscrowEntry) => (entry.state === "Held" ? 0 : 1);
      return rank(a) - rank(b) || b.updated_at_ms - a.updated_at_ms;
    }),
  );
  const heldCount = $derived(wallet.escrows.filter((entry) => entry.state === "Held").length);

  async function refresh(): Promise<void> {
    if (refreshing) return;
    refreshing = true;
    try {
      await wallet.refreshLedger();
      ui.toast(wallet.demoMode ? "Ledger refreshed (demo data)" : "Ledger refreshed", {
        tone: wallet.demoMode ? "info" : "success",
        dedupeKey: "ledger-refresh",
      });
    } finally {
      refreshing = false;
    }
  }

  function exportStamp(): string {
    return new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
  }

  function exportJson(): void {
    const json = buildLedgerExportJson({
      escrows: wallet.escrows,
      settlements: wallet.settlements,
      splits: wallet.allSplits,
      demoMode: wallet.demoMode,
      ledgerError: wallet.ledgerError,
    });
    downloadText(`bitos-ledger-${exportStamp()}.json`, json, "application/json");
    ui.toast("Ledger JSON exported", {
      tone: "success",
      description: "Redacted export — no wallet secrets or tokens included.",
      dedupeKey: "ledger-export",
    });
  }

  function exportCsv(): void {
    const rows = buildLedgerCsvRows(wallet.escrows, wallet.settlements);
    if (rows.length === 0) {
      ui.toast("Nothing to export", { tone: "warning", description: "Ledger is empty." });
      return;
    }
    downloadText(`bitos-ledger-${exportStamp()}.csv`, toCsv(rows), "text/csv");
    ui.toast("Ledger CSV exported", {
      tone: "success",
      description: "Redacted export — no wallet secrets or tokens included.",
      dedupeKey: "ledger-export",
    });
  }

  function openSplits(settlement: SettlementRecord): void {
    selected = settlement;
    drawerOpen = true;
  }
</script>

{#snippet settlementCell(row: SettlementRecord, col: Column)}
  {#if col.key === "job_id"}
    <span class="font-mono text-[11px] text-fg" title={row.job_id}>{row.job_id}</span>
  {:else if col.key === "requester_id"}
    <span class="font-mono text-[11px] text-muted" title={row.requester_id}>{shortKey(row.requester_id, 7)}</span>
  {:else if col.key === "worker_id"}
    <span class="font-mono text-[11px] text-muted" title={row.worker_id}>{shortKey(row.worker_id, 7)}</span>
  {:else if col.key === "rail"}
    {#if railMintShort(row.rail)}
      <span title={railText(row.rail)}>
        <Badge tone="info">Cashu · {railMintShort(row.rail)}</Badge>
      </span>
    {:else}
      <Badge tone="accent">Lightning</Badge>
    {/if}
  {:else if col.key === "settled_msats"}
    <div class="text-right">
      <div class="tabular text-[11.5px] font-semibold text-fg">{satsExact(row.settled_msats)}</div>
      <div class="font-mono text-[10px] text-muted-2">{formatMsats(row.settled_msats)}</div>
    </div>
  {:else if col.key === "proof_reference"}
    <CopyField value={row.proof_reference} truncate class="w-[150px]" />
  {:else if col.key === "settled_at_ms"}
    <span class="whitespace-nowrap text-[11px] text-muted" title={formatDateTime(row.settled_at_ms)}>
      {formatDateTime(row.settled_at_ms)}
    </span>
  {:else if col.key === "splits"}
    <div class="flex items-center justify-end gap-1.5">
      {#if row.splits && row.splits.length > 0}
        {#if verifySplitSum(row.settled_msats, row.splits).ok}
          <CircleCheck class="size-3.5 shrink-0 text-[var(--ok)]" aria-label="Split sum verified" />
        {:else}
          <CircleX class="size-3.5 shrink-0 text-[var(--err)]" aria-label="Split sum mismatch" />
        {/if}
        <button
          type="button"
          class="btn btn-outline btn-sm"
          onclick={(event) => {
            event.stopPropagation();
            openSplits(row);
          }}
        >
          {row.splits.length} splits <ChevronRight class="size-3" />
        </button>
      {:else}
        <span class="text-[11px] text-muted-2">—</span>
      {/if}
    </div>
  {:else}
    <span class="text-[11px] text-muted-2">{String(row[col.key as keyof SettlementRecord] ?? "—")}</span>
  {/if}
{/snippet}

<Card
  title="Escrow & split-sats ledger"
  description="Active escrow locks with live timeout countdowns, settlement proofs, and exact multi-node split payout breakdowns."
  icon={Lock}
>
  {#snippet actions()}
    <Button variant="outline" size="sm" icon={RefreshCw} loading={refreshing} onclick={() => void refresh()}>
      Refresh ledger
    </Button>
    <Button variant="outline" size="sm" icon={FileJson} onclick={exportJson}>Export JSON</Button>
    <Button variant="outline" size="sm" icon={FileSpreadsheet} onclick={exportCsv}>Export CSV</Button>
  {/snippet}

  {#if wallet.demoMode || wallet.ledgerError}
    <div
      class="mb-4 flex flex-col gap-2 rounded-[var(--radius-widget)] border border-[var(--warn-border)] bg-[var(--warn-soft)] px-3 py-2.5 sm:flex-row sm:items-center sm:justify-between"
    >
      <div class="flex items-start gap-2 text-[11px] leading-relaxed text-toned">
        <AlertTriangle class="mt-0.5 size-3.5 shrink-0 text-[var(--warn)]" />
        <div>
          <span class="font-semibold text-[var(--warn)]">Demo data.</span>
          {#if wallet.ledgerError}
            Live ledger unavailable (<span class="font-mono">{wallet.ledgerError}</span>) — showing sample rows.
          {:else}
            <span class="font-mono">/v1/payments/ledger</span> returned no rows — showing sample escrows and settlements.
          {/if}
          Exports are marked <span class="font-mono">demo_mode: true</span>.
        </div>
      </div>
      <Button variant="outline" size="sm" icon={RefreshCw} loading={refreshing} onclick={() => void refresh()}>
        Refresh
      </Button>
    </div>
  {/if}

  <div class="space-y-5">
    <section aria-label="Active escrow locks">
      <div class="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <div class="flex items-center gap-2">
          <h3 class="font-display text-[13px] font-semibold tracking-tight text-fg">Active escrow locks</h3>
          <Badge tone={heldCount > 0 ? "warn" : "muted"}>{heldCount} held</Badge>
          {#if escrowsSorted.length !== heldCount}
            <Badge tone="muted">{escrowsSorted.length} total</Badge>
          {/if}
        </div>
        <span class="text-[10.5px] text-muted-2">Timeout window: 30m from last escrow update</span>
      </div>

      {#if escrowsSorted.length === 0}
        <EmptyState
          title="No escrow locks"
          description="When a marketplace job is funded, its locked msats and timeout countdown appear here."
          icon={Lock}
        />
      {:else}
        <div class="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
          {#each escrowsSorted as entry (`${entry.job_id}-${entry.created_at_ms}`)}
            <EscrowCard {entry} {now} />
          {/each}
        </div>
      {/if}
    </section>

    <section aria-label="Completed settlements">
      <div class="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <div class="flex items-center gap-2">
          <h3 class="font-display text-[13px] font-semibold tracking-tight text-fg">Completed settlements</h3>
          <Badge tone="muted">{wallet.settlements.length}</Badge>
        </div>
        <span class="text-[10.5px] text-muted-2">Click a row to inspect the split payout breakdown</span>
      </div>

      {#if wallet.settlements.length === 0}
        <EmptyState
          title="No settled payouts yet"
          description="Completed marketplace jobs appear here with their proof reference and per-worker split payouts."
          icon={Receipt}
        />
      {:else}
        <DataTable
          columns={settlementColumns}
          rows={wallet.settlements}
          rowKey={(row) => `${row.job_id}-${row.settled_at_ms}`}
          cell={settlementCell}
          onRowClick={openSplits}
          searchable
          searchPlaceholder="Search settlements by job, worker, proof…"
          initialSortKey="settled_at_ms"
          initialSortDir="desc"
          maxHeight="420px"
          emptyTitle="No matching settlements"
          emptyDescription="Adjust the search query to see settled payouts."
        />
      {/if}
    </section>
  </div>
</Card>

<Drawer
  bind:open={drawerOpen}
  title="Split payout breakdown"
  description={selected ? `${selected.job_id} · ${satsExact(selected.settled_msats)} settled` : ""}
  width="max-w-xl"
  onClose={() => {
    selected = null;
  }}
>
  {#if selected}
    <SplitBreakdown settlement={selected} />
  {/if}
</Drawer>
