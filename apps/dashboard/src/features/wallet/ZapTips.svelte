<script lang="ts">
  import { AlertTriangle, Send, Zap } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import Card from "$components/Card.svelte";
  import EmptyState from "$components/EmptyState.svelte";
  import Modal from "$components/Modal.svelte";
  import { formatAgo, formatMsats, shortKey } from "$lib/utils";
  import { wallet } from "$state/wallet.svelte";
  import { parsePositiveSats } from "./wallet-helpers";

  let now = $state(Date.now());
  $effect(() => {
    const timer = setInterval(() => {
      now = Date.now();
    }, 30_000);
    return () => clearInterval(timer);
  });

  let zapOpen = $state(false);
  let zapTarget = $state("");
  let zapSatsInput = $state("21");
  let zapNote = $state("");
  let zapError = $state<string | null>(null);
  let zapBusy = $state(false);
  const zapSats = $derived(parsePositiveSats(zapSatsInput));

  function openZap(): void {
    zapError = null;
    zapOpen = true;
  }

  function closeZap(): void {
    zapOpen = false;
    zapError = null;
  }

  async function submitZap(): Promise<void> {
    if (zapBusy) return;
    const target = zapTarget.trim();
    if (!target) {
      zapError = "Enter a Lightning address, npub, or pubkey.";
      return;
    }
    const sats = zapSats;
    if (sats === null) {
      zapError = "Enter a positive sats amount (whole sats).";
      return;
    }
    zapBusy = true;
    zapError = null;
    try {
      await wallet.sendZap(target, sats, zapNote.trim() || undefined);
      zapTarget = "";
      zapSatsInput = "21";
      zapNote = "";
      zapOpen = false;
    } catch (error) {
      zapError = error instanceof Error ? error.message : "Zap failed.";
    } finally {
      zapBusy = false;
    }
  }
</script>

<Card
  title="Zap tips"
  description="Send NIP-57 zap requests to contributors; free 0-sat contributors keep NIP-32 reputation."
  icon={Zap}
  class="min-w-0"
>
  {#snippet actions()}
    <Button variant="primary" size="sm" icon={Zap} onclick={openZap}>Zap tip</Button>
  {/snippet}

  <p class="mb-3 text-[11px] leading-relaxed text-muted-2">
    {#if wallet.mockMode}
      Demo wallet attached — real zap invoices are fetched, but the demo wallet moves no sats.
    {:else if wallet.connected}
      Wallet connected ({wallet.balance.alias ?? "NWC"}) — zaps sign a kind:9734 and pay the LNURL invoice.
    {:else}
      No wallet connected — connect an NWC wallet to pay zap invoices. Nothing is recorded locally.
    {/if}
  </p>

  {#if wallet.zaps.length === 0}
    <EmptyState
      title="No zaps yet"
      description="Tip a contributor with sats: a signed kind:9734 requests a BOLT11 invoice from their Lightning endpoint, paid through your wallet."
      icon={Zap}
    />
  {:else}
    <div class="space-y-2">
      {#each wallet.zaps.slice(0, 8) as zap (zap.id)}
        <div class="rounded-[var(--radius-widget)] border border-line bg-surface px-3 py-2.5">
          <div class="flex items-start justify-between gap-3">
            <div class="min-w-0">
              <div class="flex flex-wrap items-center gap-1.5">
                <Zap class="size-3.5 shrink-0 text-accent" />
                <span class="min-w-0 truncate font-mono text-[11px] text-fg" title={zap.target}>
                  {shortKey(zap.target, 10)}
                </span>
                <Badge tone="accent">{zap.sats} sats</Badge>
                {#if zap.status === "mock-paid"}
                  <Badge tone="muted">mock · no sats moved</Badge>
                {:else}
                  <Badge tone="ok">paid</Badge>
                {/if}
              </div>
              {#if zap.note}
                <p class="mt-1 line-clamp-2 text-[11px] leading-relaxed text-muted">{zap.note}</p>
              {/if}
            </div>
            <span class="shrink-0 text-[10.5px] text-muted-2" title={new Date(zap.at).toLocaleString()}>
              {formatAgo(zap.at, now)}
            </span>
          </div>
        </div>
      {/each}
      {#if wallet.zaps.length > 8}
        <p class="text-[11px] text-muted-2">Showing latest 8 of {wallet.zaps.length} zaps.</p>
      {/if}
    </div>
  {/if}
</Card>

<Modal
  bind:open={zapOpen}
  title="Zap tip"
  description="Send a real NIP-57 zap: signed kind:9734 + LNURL invoice paid by your wallet."
  size="sm"
>
  <form
    class="space-y-3"
    onsubmit={(event) => {
      event.preventDefault();
      void submitZap();
    }}
  >
    <div>
      <label for="zap-target" class="mb-1 block text-[11px] font-medium text-muted">Target npub or identifier</label>
      <input
        id="zap-target"
        class="input font-mono text-[11.5px]"
        type="text"
        placeholder="name@domain, npub1…, or hex pubkey"
        autocomplete="off"
        spellcheck="false"
        bind:value={zapTarget}
        oninput={() => {
          if (zapError) zapError = null;
        }}
      />
    </div>
    <div>
      <label for="zap-sats" class="mb-1 block text-[11px] font-medium text-muted">Amount (sats)</label>
      <input
        id="zap-sats"
        class="input tabular"
        type="text"
        inputmode="numeric"
        placeholder="21"
        bind:value={zapSatsInput}
      />
      {#if zapSats !== null}
        <p class="mt-1 text-[11px] text-muted-2">
          Tip amount <span class="font-mono text-toned">{formatMsats(zapSats * 1000)}</span>
        </p>
      {/if}
    </div>
    <div>
      <label for="zap-note" class="mb-1 block text-[11px] font-medium text-muted">Note (optional)</label>
      <input
        id="zap-note"
        class="input"
        type="text"
        placeholder="Thanks for keeping the network free!"
        maxlength="140"
        bind:value={zapNote}
      />
    </div>
    {#if zapError}
      <p class="flex items-start gap-1.5 text-[11px] text-[var(--err)]" role="alert">
        <AlertTriangle class="mt-0.5 size-3 shrink-0" />
        <span>{zapError}</span>
      </p>
    {/if}
    <p class="text-[11px] leading-relaxed text-muted-2">
      {#if wallet.mockMode}
        Demo wallet — the invoice is fetched for real, but no sats move.
      {:else if wallet.connected}
        A signed kind:9734 requests the invoice; your NWC wallet pays it. Sats move only on success.
      {:else}
        Connect an NWC wallet first — there is no offline/local zap recording.
      {/if}
      Free contributors accrue NIP-32 reputation rather than sats.
    </p>
    <div class="flex flex-wrap items-center justify-end gap-2 pt-1">
      <Button variant="outline" size="sm" onclick={closeZap}>Cancel</Button>
      <Button
        type="submit"
        variant="primary"
        size="sm"
        icon={Send}
        loading={zapBusy}
        disabled={zapBusy || !zapTarget.trim() || zapSats === null}
      >
        {zapBusy ? "Sending…" : "Send zap"}
      </Button>
    </div>
  </form>
</Modal>
