<script lang="ts">
  import { ArrowDownLeft, ArrowUpRight, Receipt } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Card from "$components/Card.svelte";
  import DataTable from "$components/DataTable.svelte";
  import EmptyState from "$components/EmptyState.svelte";
  import { formatAgo, formatDateTime, formatMsats } from "$lib/utils";
  import type { PaymentTransaction } from "$services/payment-client";
  import { wallet } from "$state/wallet.svelte";
  import { satsExact } from "./wallet-helpers";

  type TxColumn = {
    key: string;
    label: string;
    sortable?: boolean;
    align?: "left" | "right" | "center";
    width?: string;
    value?: (row: PaymentTransaction) => string | number;
  };

  const txColumns: TxColumn[] = [
    { key: "createdAt", label: "Time", sortable: true, value: (row) => row.createdAt },
    { key: "kind", label: "Direction", value: (row) => row.kind },
    { key: "description", label: "Description", value: (row) => row.description ?? "" },
    { key: "amountMsats", label: "Amount", align: "right", sortable: true, value: (row) => row.amountMsats },
    { key: "feeMsats", label: "Fee", align: "right", value: (row) => row.feeMsats ?? 0 },
    { key: "state", label: "State", value: (row) => row.state },
  ];

  let now = $state(Date.now());
  $effect(() => {
    const timer = setInterval(() => {
      now = Date.now();
    }, 30_000);
    return () => clearInterval(timer);
  });

  const recentTransactions = $derived(wallet.transactions.slice(0, 15));
</script>

{#snippet txCell(row: PaymentTransaction, col: TxColumn)}
  {#if col.key === "createdAt"}
    <span class="whitespace-nowrap text-[11px] text-muted" title={formatDateTime(row.createdAt)}>
      {formatAgo(row.createdAt, now)}
    </span>
  {:else if col.key === "kind"}
    {#if row.kind === "incoming"}
      <Badge tone="ok"><ArrowDownLeft class="size-3" /> Incoming</Badge>
    {:else}
      <Badge tone="info"><ArrowUpRight class="size-3" /> Outgoing</Badge>
    {/if}
  {:else if col.key === "description"}
    <span class="line-clamp-2 text-[11px] text-toned" title={row.description ?? ""}>{row.description ?? "—"}</span>
  {:else if col.key === "amountMsats"}
    <div class="text-right">
      <div class="tabular text-[11.5px] font-semibold text-fg">{satsExact(row.amountMsats)}</div>
      <div class="font-mono text-[10px] text-muted-2">{formatMsats(row.amountMsats)}</div>
    </div>
  {:else if col.key === "feeMsats"}
    <span class="tabular text-[11px] text-muted">{row.feeMsats ? formatMsats(row.feeMsats) : "—"}</span>
  {:else if col.key === "state"}
    <Badge tone={row.state === "settled" || row.state === "paid" ? "ok" : row.state === "failed" ? "err" : "warn"}>
      {row.state}
    </Badge>
  {:else}
    <span class="text-[11px] text-muted-2">{String(row[col.key as keyof PaymentTransaction] ?? "—")}</span>
  {/if}
{/snippet}

<Card
  title="Recent transactions"
  description="Best-effort list from the connected wallet adapter."
  icon={Receipt}
  class="min-w-0"
>
  {#snippet actions()}
    {#if wallet.connected}
      <Badge tone={wallet.mockMode ? "warn" : "muted"}>{wallet.mockMode ? "mock" : "live"}</Badge>
    {/if}
  {/snippet}

  {#if recentTransactions.length === 0}
    <EmptyState
      title="No transactions"
      description={wallet.connected
        ? "The wallet returned no recent transactions."
        : "Attach an NWC or demo wallet to load recent transactions."}
      icon={Receipt}
    />
  {:else}
    <DataTable
      columns={txColumns}
      rows={recentTransactions}
      rowKey={(row) => `${row.id}-${row.createdAt}-${row.amountMsats}`}
      cell={txCell}
      maxHeight="330px"
      initialSortKey="createdAt"
      initialSortDir="desc"
      emptyTitle="No transactions"
    />
  {/if}
</Card>
