<script lang="ts">
  import { AlertTriangle, RefreshCw, Wallet } from "@lucide/svelte";
  import { onMount } from "svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import PageHeader from "$components/PageHeader.svelte";
  import { wallet } from "$state/wallet.svelte";
  import { ui } from "$state/ui.svelte";
  import EscrowLedger from "./EscrowLedger.svelte";
  import PaymentTools from "./PaymentTools.svelte";
  import WalletConnectCard from "./WalletConnectCard.svelte";
  import WalletKpis from "./WalletKpis.svelte";
  import WalletTransactionsCard from "./WalletTransactionsCard.svelte";

  let refreshingLedger = $state(false);

  onMount(() => {
    void wallet.refreshLedger();
  });

  async function refreshLedger(): Promise<void> {
    if (refreshingLedger) return;
    refreshingLedger = true;
    try {
      await wallet.refreshLedger();
      ui.toast(wallet.ledgerError ? "Ledger refresh failed" : "Ledger refreshed", {
        tone: wallet.ledgerError ? "warning" : "success",
        dedupeKey: "wallet-ledger-refresh",
      });
    } finally {
      refreshingLedger = false;
    }
  }
</script>

<div class="space-y-5 sm:space-y-6">
  <PageHeader
    eyebrow="Finance · Settlement"
    title="Wallet · Escrow · Split-Sats"
    description="Connect a NIP-47 NWC wallet, monitor active escrow locks with live countdowns, audit exact split-sats payouts, and issue invoices or zap tips."
    icon={Wallet}
  >
    {#snippet actions()}
      <Button
        variant="outline"
        size="sm"
        icon={RefreshCw}
        loading={refreshingLedger}
        onclick={() => void refreshLedger()}
      >
        Refresh ledger
      </Button>
    {/snippet}
  </PageHeader>

  {#if wallet.ledgerError}
    <div
      class="app-card flex flex-col gap-3 border-[var(--warn-border)] p-4 sm:flex-row sm:items-center sm:justify-between"
    >
      <div class="flex items-start gap-3">
        <span
          class="icon-box size-9 shrink-0 border-transparent bg-[var(--warn-soft)] text-[var(--warn)]"
        >
          <AlertTriangle class="size-4" />
        </span>
        <div class="min-w-0">
          <div class="flex flex-wrap items-center gap-2">
            <h2 class="font-display text-sm font-semibold text-fg">Ledger unavailable</h2>
            {#if wallet.mockMode}
              <Badge tone="info">mock wallet</Badge>
            {/if}
          </div>
          <p class="mt-1 max-w-2xl text-xs leading-relaxed text-muted">
            Live <span class="font-mono">/v1/payments/ledger</span> unavailable ({wallet.ledgerError}) —
            showing the last loaded rows, if any. Start <code class="font-mono">bitos-ai serve</code> and
            refresh.
          </p>
        </div>
      </div>
    </div>
  {/if}

  <WalletKpis />

  <div class="grid gap-4 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,0.85fr)]">
    <WalletConnectCard />
    <WalletTransactionsCard />
  </div>

  <EscrowLedger />

  <PaymentTools />
</div>
