<script lang="ts">
  import Badge from "$components/Badge.svelte";
  import { formatMsats } from "$lib/utils";
  import { wallet } from "$state/wallet.svelte";
  import { satsExact } from "./wallet-helpers";

  const balanceMsats = $derived(wallet.balance.balanceMsats);
  const lockedMsats = $derived(wallet.activeEscrowLockMsats);
  const heldEscrows = $derived(wallet.escrows.filter((entry) => entry.state === "Held"));
  const settledTotalMsats = $derived(wallet.settlements.reduce((sum, item) => sum + item.settled_msats, 0));
</script>

<div class="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
  <div class="app-card p-4">
    <div class="flex items-center justify-between gap-2">
      <span class="dash-eyebrow">Available balance</span>
      {#if wallet.connected}
        <Badge tone={wallet.mockMode ? "warn" : "ok"}>{wallet.mockMode ? "mock" : "connected"}</Badge>
      {:else}
        <Badge tone="muted">disconnected</Badge>
      {/if}
    </div>
    <div class="mt-2 font-display text-2xl font-bold tracking-[-0.03em] tabular text-fg">
      {wallet.connected ? satsExact(balanceMsats) : "—"}
    </div>
    <p class="mt-1 text-[11px] text-muted">
      {wallet.connected ? formatMsats(balanceMsats) : "Attach an NWC or demo wallet"}
    </p>
  </div>

  <div class="app-card p-4">
    <div class="flex items-center justify-between gap-2">
      <span class="dash-eyebrow">Locked in escrow</span>
      <Badge tone={heldEscrows.length > 0 ? "warn" : "muted"}>{heldEscrows.length} held</Badge>
    </div>
    <div class="mt-2 font-display text-2xl font-bold tracking-[-0.03em] tabular text-[var(--warn)]">
      {satsExact(lockedMsats)}
    </div>
    <p class="mt-1 font-mono text-[11px] text-muted">{formatMsats(lockedMsats)}</p>
  </div>

  <div class="app-card p-4">
    <div class="flex items-center justify-between gap-2">
      <span class="dash-eyebrow">Settled total</span>
      <Badge tone="muted">{wallet.settlements.length} settlements</Badge>
    </div>
    <div class="mt-2 font-display text-2xl font-bold tracking-[-0.03em] tabular text-[var(--ok)]">
      {satsExact(settledTotalMsats)}
    </div>
    <p class="mt-1 font-mono text-[11px] text-muted">{formatMsats(settledTotalMsats)}</p>
  </div>

  <div class="app-card p-4">
    <div class="flex items-center justify-between gap-2">
      <span class="dash-eyebrow">Active escrows</span>
      <Badge tone="accent">30m timeout</Badge>
    </div>
    <div class="mt-2 font-display text-2xl font-bold tracking-[-0.03em] tabular text-fg">
      {heldEscrows.length}
    </div>
    <p class="mt-1 text-[11px] text-muted">live countdown per lock below</p>
  </div>
</div>
