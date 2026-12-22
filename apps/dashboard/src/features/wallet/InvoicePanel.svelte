<script lang="ts">
  import { AlertTriangle, CircleCheck, QrCode as QrCodeIcon, Receipt, RefreshCw, Timer } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import CopyField from "$components/CopyField.svelte";
  import Modal from "$components/Modal.svelte";
  import QrCode from "$components/QrCode.svelte";
  import { formatCountdown, formatMsats, formatTime, shortKey } from "$lib/utils";
  import type { InvoiceInfo } from "$services/payment-client";
  import { wallet } from "$state/wallet.svelte";
  import { ui } from "$state/ui.svelte";
  import { parseSatsToMsats, satsExact } from "./wallet-helpers";

  let now = $state(Date.now());
  $effect(() => {
    const timer = setInterval(() => {
      now = Date.now();
    }, 1000);
    return () => clearInterval(timer);
  });

  let amountInput = $state("1000");
  let descriptionInput = $state("");
  let creating = $state(false);
  let invoiceError = $state<string | null>(null);
  let invoice = $state<InvoiceInfo | null>(null);
  let invoiceOpen = $state(false);
  let watchedHash = $state<string | null>(null);
  let checkingStatus = $state(false);
  let paidNotified = false;

  const amountMsats = $derived(parseSatsToMsats(amountInput));
  const invoiceExpired = $derived(!!invoice?.expiresAt && now >= invoice.expiresAt);
  const effectiveInvoiceState = $derived.by(() => {
    if (!invoice) return "pending";
    if (invoice.state === "paid" || invoice.state === "failed" || invoice.state === "expired") return invoice.state;
    if (invoiceExpired) return "expired";
    return invoice.state ?? "pending";
  });
  const invoiceWatching = $derived(
    invoiceOpen &&
      !!watchedHash &&
      wallet.connected &&
      !!wallet.adapter &&
      effectiveInvoiceState === "pending",
  );

  function showInvoice(info: InvoiceInfo): void {
    invoice = info;
    watchedHash = info.paymentHash ?? null;
    paidNotified = false;
    invoiceError = null;
    invoiceOpen = true;
  }

  async function createInvoice(): Promise<void> {
    invoiceError = null;
    const msats = parseSatsToMsats(amountInput);
    if (msats === null) {
      invoiceError = "Enter a positive sats amount (minimum 1 sat).";
      return;
    }
    if (!wallet.connected) {
      invoiceError = "Connect an NWC wallet or attach the demo wallet first.";
      return;
    }
    creating = true;
    try {
      const info = await wallet.createInvoice(msats, descriptionInput.trim() || undefined);
      if (!info) {
        invoiceError = "The wallet could not create an invoice. Check the connection and try again.";
        return;
      }
      showInvoice(info);
    } finally {
      creating = false;
    }
  }

  async function checkInvoiceStatus(): Promise<void> {
    if (!invoice?.paymentHash || !wallet.adapter || !wallet.connected || checkingStatus) return;
    checkingStatus = true;
    try {
      const result = await wallet.adapter.lookupInvoice(invoice.paymentHash);
      const current = invoice;
      if (!current) return;
      const next: InvoiceInfo = {
        ...current,
        ...result,
        invoice: result.invoice || current.invoice,
        paymentHash: result.paymentHash ?? current.paymentHash,
      };
      invoice = next;
      if (next.state === "paid" && !paidNotified) {
        paidNotified = true;
        ui.toast("Invoice paid", {
          tone: "success",
          description: next.amountMsats !== undefined ? formatMsats(next.amountMsats) : "Payment received.",
        });
        void wallet.refreshBalance().catch(() => {});
      }
    } catch (error) {
      ui.toast("Status lookup failed", {
        tone: "warning",
        description: error instanceof Error ? error.message : "Wallet did not return invoice state.",
      });
    } finally {
      checkingStatus = false;
    }
  }

  // Poll lookupInvoice every 3s while the invoice modal is open; clean up on close/destroy.
  $effect(() => {
    const open = invoiceOpen;
    const hash = watchedHash;
    const adapter = wallet.adapter;
    const connected = wallet.connected;
    if (!open || !hash || !adapter || !connected) return;

    let cancelled = false;
    let stopped = false;

    const poll = async () => {
      if (cancelled || stopped) return;
      const current = invoice;
      if (!current) {
        stopped = true;
        return;
      }
      if (current.state === "paid" || current.state === "expired" || current.state === "failed") {
        stopped = true;
        return;
      }
      if (current.expiresAt && Date.now() >= current.expiresAt) {
        invoice = { ...current, state: "expired" };
        stopped = true;
        return;
      }
      try {
        const result = await adapter.lookupInvoice(hash);
        if (cancelled) return;
        const latest = invoice;
        if (!latest) return;
        const nextState = result.state ?? latest.state ?? "pending";
        const next: InvoiceInfo = {
          ...latest,
          ...result,
          invoice: result.invoice || latest.invoice,
          paymentHash: result.paymentHash ?? hash,
          state: nextState,
        };
        invoice = next;
        if (nextState === "paid") {
          stopped = true;
          if (!paidNotified) {
            paidNotified = true;
            ui.toast("Invoice paid", {
              tone: "success",
              description: next.amountMsats !== undefined ? formatMsats(next.amountMsats) : "Payment received.",
            });
            void wallet.refreshBalance().catch(() => {});
          }
        } else if (nextState === "expired" || nextState === "failed") {
          stopped = true;
        }
      } catch {
        // Silent: transient lookup errors should not disrupt the invoice modal.
      }
    };

    const timer = setInterval(() => {
      if (stopped) {
        clearInterval(timer);
        return;
      }
      void poll();
    }, 3000);

    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  });
</script>

<form
  class="space-y-3"
  onsubmit={(event) => {
    event.preventDefault();
    void createInvoice();
  }}
>
  <div class="grid gap-3 sm:grid-cols-[minmax(0,150px)_minmax(0,1fr)]">
    <div>
      <label for="invoice-amount" class="mb-1 block text-[11px] font-medium text-muted">Amount (sats)</label>
      <input
        id="invoice-amount"
        class="input tabular"
        type="text"
        inputmode="decimal"
        placeholder="1000"
        autocomplete="off"
        bind:value={amountInput}
        oninput={() => {
          if (invoiceError) invoiceError = null;
        }}
      />
    </div>
    <div>
      <label for="invoice-description" class="mb-1 block text-[11px] font-medium text-muted">
        Description (optional)
      </label>
      <input
        id="invoice-description"
        class="input"
        type="text"
        placeholder="BitOS inference credit"
        maxlength="120"
        autocomplete="off"
        bind:value={descriptionInput}
      />
    </div>
  </div>
  {#if amountMsats !== null}
    <p class="text-[11px] text-muted-2">
      Invoice amount <span class="font-mono text-toned">{formatMsats(amountMsats)}</span>
    </p>
  {/if}
  {#if invoiceError}
    <p class="flex items-start gap-1.5 text-[11px] text-[var(--err)]" role="alert">
      <AlertTriangle class="mt-0.5 size-3 shrink-0" />
      <span>{invoiceError}</span>
    </p>
  {/if}
  <div class="flex flex-wrap items-center justify-between gap-2">
    <p class="text-[11px] leading-relaxed text-muted-2">
      {#if wallet.connected}
        {wallet.mockMode
          ? "Demo wallet attached — invoices are simulated."
          : `Creates a BOLT11 invoice via ${wallet.balance.alias ?? "NWC"}.`}
      {:else}
        Connect an NWC wallet or attach the demo wallet to create invoices.
      {/if}
    </p>
    <Button
      type="submit"
      variant="primary"
      icon={Receipt}
      loading={creating}
      disabled={creating || !wallet.connected || amountMsats === null}
    >
      Create invoice
    </Button>
  </div>
</form>

{#if wallet.activeInvoice && !invoiceOpen}
  <div
    class="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-widget)] border border-line bg-surface px-3 py-2 text-[11px]"
  >
    <span class="min-w-0 truncate text-muted">
      Last invoice: <span class="font-mono text-toned">{shortKey(wallet.activeInvoice.invoice, 12)}</span>
    </span>
    <Button variant="outline" size="sm" icon={QrCodeIcon} onclick={() => wallet.activeInvoice && showInvoice(wallet.activeInvoice)}>
      Show QR
    </Button>
  </div>
{/if}

<Modal
  bind:open={invoiceOpen}
  title="Lightning invoice"
  description="Scan the BOLT11 QR code or copy the payment request. Status is watched while this dialog is open."
  size="md"
>
  {#if invoice}
    <div class="space-y-4">
      <div
        class="flex flex-col items-center gap-4 rounded-[var(--radius-widget)] border border-line bg-surface p-4 sm:flex-row sm:items-start"
      >
        <QrCode value={invoice.invoice} size={176} label="BOLT11 invoice QR code" />
        <div class="min-w-0 flex-1 space-y-2.5">
          <div class="flex flex-wrap items-center gap-1.5">
            {#if effectiveInvoiceState === "paid"}
              <Badge tone="ok"><CircleCheck class="size-3" /> Paid</Badge>
            {:else if effectiveInvoiceState === "expired"}
              <Badge tone="err"><Timer class="size-3" /> Expired</Badge>
            {:else if effectiveInvoiceState === "failed"}
              <Badge tone="err"><AlertTriangle class="size-3" /> Failed</Badge>
            {:else}
              <Badge tone="warn">Awaiting payment</Badge>
            {/if}
            {#if invoiceWatching}
              <span class="inline-flex items-center gap-1 text-[10.5px] text-muted-2">
                <span class="pulse-dot inline-block size-1.5 rounded-full bg-[var(--info)]"></span>
                Watching status every 3s
              </span>
            {/if}
          </div>

          <div>
            <div class="dash-eyebrow">Amount</div>
            <div class="mt-0.5 font-display text-lg font-bold tabular text-fg">
              {invoice.amountMsats !== undefined ? satsExact(invoice.amountMsats) : "Any amount"}
            </div>
            {#if invoice.amountMsats !== undefined}
              <div class="font-mono text-[10.5px] text-muted-2">{formatMsats(invoice.amountMsats)}</div>
            {/if}
          </div>

          {#if invoice.expiresAt}
            <div>
              <div class="dash-eyebrow">Expiry</div>
              {#if effectiveInvoiceState === "expired"}
                <div class="mt-0.5 text-xs font-medium text-[var(--err)]">Expired — create a new invoice to retry.</div>
              {:else if effectiveInvoiceState === "paid"}
                <div class="mt-0.5 text-xs text-muted">Paid before expiry.</div>
              {:else}
                <div class="mt-0.5 text-xs tabular text-toned">{formatCountdown(invoice.expiresAt, now)} remaining</div>
              {/if}
              <div class="text-[10.5px] text-muted-2">Expires at {formatTime(invoice.expiresAt)}</div>
            </div>
          {:else}
            <p class="text-[11px] text-muted-2">No expiry reported by the wallet.</p>
          {/if}

          {#if invoice.paymentHash}
            <div class="flex items-center gap-1.5 text-[10.5px] text-muted-2">
              <span class="shrink-0">Payment hash</span>
              <span class="truncate font-mono text-toned" title={invoice.paymentHash}>
                {shortKey(invoice.paymentHash, 10)}
              </span>
            </div>
          {/if}
        </div>
      </div>

      <CopyField value={invoice.invoice} label="BOLT11 invoice" truncate />

      {#if effectiveInvoiceState === "expired"}
        <div
          class="flex items-start gap-2 rounded-[var(--radius-widget)] border border-[var(--err-border)] bg-[var(--err-soft)] px-3 py-2 text-[11px] leading-relaxed text-[var(--err)]"
          role="alert"
        >
          <AlertTriangle class="mt-0.5 size-3.5 shrink-0" />
          <span>This invoice has expired and can no longer be paid. Close this dialog and create a new invoice.</span>
        </div>
      {:else if effectiveInvoiceState === "paid"}
        <div
          class="flex items-start gap-2 rounded-[var(--radius-widget)] border border-[var(--ok-border)] bg-[var(--ok-soft)] px-3 py-2 text-[11px] leading-relaxed text-[var(--ok)]"
          role="status"
        >
          <CircleCheck class="mt-0.5 size-3.5 shrink-0" />
          <span>Payment received. Balance refreshes automatically.</span>
        </div>
      {:else if effectiveInvoiceState === "pending" && !wallet.connected}
        <p class="text-[11px] text-muted-2">Wallet disconnected — payment status watcher is paused.</p>
      {/if}

      <div class="flex flex-wrap items-center justify-end gap-2">
        {#if invoice.paymentHash && wallet.connected && effectiveInvoiceState === "pending"}
          <Button variant="outline" size="sm" icon={RefreshCw} loading={checkingStatus} onclick={() => void checkInvoiceStatus()}>
            Check status
          </Button>
        {/if}
        <Button
          variant="primary"
          size="sm"
          onclick={() => {
            invoiceOpen = false;
          }}
        >
          Close
        </Button>
      </div>
    </div>
  {:else}
    <p class="text-xs text-muted">No invoice loaded.</p>
  {/if}
</Modal>
