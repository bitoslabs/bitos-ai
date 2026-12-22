<script lang="ts">
  import { CircleCheck, Lock, Timer, Wallet } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import { formatMsats } from "$lib/utils";
  import { wallet } from "$state/wallet.svelte";
  import { satsExact } from "./wallet-helpers";

  const balanceMsats = $derived(wallet.balance.balanceMsats);
  const lockedMsats = $derived(wallet.activeEscrowLockMsats);
  const heldEscrows = $derived(wallet.escrows.filter((entry) => entry.state === "Held"));
  const settledTotalMsats = $derived(
    wallet.settlements.reduce((sum, item) => sum + item.settled_msats, 0),
  );
  const settledCount = $derived(wallet.settlements.length);
  const heldCount = $derived(heldEscrows.length);
</script>

<div class="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
  <!-- Available balance -->
  <div class="app-card group relative overflow-hidden p-4">
    <div class="flex items-start justify-between gap-2">
      <div class="flex items-center gap-2.5">
        <span class="icon-box size-8 shrink-0 border-transparent bg-accent-soft text-accent">
          <Wallet class="size-4" />
        </span>
        <span class="dash-eyebrow">Available balance</span>
      </div>
      {#if wallet.connected}
        <Badge tone={wallet.mockMode ? "warn" : "ok"}>
          {wallet.mockMode ? "mock" : "connected"}
        </Badge>
      {:else}
        <Badge tone="muted">disconnected</Badge>
      {/if}
    </div>
    <div class="mt-3 font-display text-[1.6rem] font-bold leading-none tracking-[-0.03em] tabular text-fg">
      {wallet.connected ? satsExact(balanceMsats) : "—"}
    </div>
    <p class="mt-1.5 flex items-center gap-1.5 text-[11px] text-muted">
      {#if wallet.connected}
        <span class="font-mono text-[10.5px] text-muted-2">{formatMsats(balanceMsats)}</span>
        {#if wallet.balance.alias}
          <span class="truncate">· {wallet.balance.alias}</span>
        {/if}
      {:else}
        Attach an NWC wallet or demo wallet below
      {/if}
    </p>
  </div>

  <!-- Locked in escrow -->
  <div class="app-card relative overflow-hidden p-4">
    <div class="flex items-start justify-between gap-2">
      <div class="flex items-center gap-2.5">
        <span class="icon-box size-8 shrink-0 border-transparent bg-warn-soft text-[var(--warn)]">
          <Lock class="size-4" />
        </span>
        <span class="dash-eyebrow">Locked in escrow</span>
      </div>
      <Badge tone={heldCount > 0 ? "warn" : "muted"}>{heldCount} held</Badge>
    </div>
    <div
      class="mt-3 font-display text-[1.6rem] font-bold leading-none tracking-[-0.03em] tabular text-[var(--warn)]"
    >
      {satsExact(lockedMsats)}
    </div>
    <p class="mt-1.5 font-mono text-[10.5px] text-muted-2">{formatMsats(lockedMsats)}</p>
  </div>

  <!-- Settled total -->
  <div class="app-card relative overflow-hidden p-4">
    <div class="flex items-start justify-between gap-2">
      <div class="flex items-center gap-2.5">
        <span class="icon-box size-8 shrink-0 border-transparent bg-ok-soft text-[var(--ok)]">
          <CircleCheck class="size-4" />
        </span>
        <span class="dash-eyebrow">Settled total</span>
      </div>
      <Badge tone="muted">{settledCount} settlements</Badge>
    </div>
    <div
      class="mt-3 font-display text-[1.6rem] font-bold leading-none tracking-[-0.03em] tabular text-[var(--ok)]"
    >
      {satsExact(settledTotalMsats)}
    </div>
    <p class="mt-1.5 font-mono text-[10.5px] text-muted-2">{formatMsats(settledTotalMsats)}</p>
  </div>

  <!-- Active escrows -->
  <div class="app-card relative overflow-hidden p-4">
    <div class="flex items-start justify-between gap-2">
      <div class="flex items-center gap-2.5">
        <span class="icon-box size-8 shrink-0 border-transparent bg-surface-2 text-muted">
          <Timer class="size-4" />
        </span>
        <span class="dash-eyebrow">Active escrows</span>
      </div>
      <Badge tone="accent">30m timeout</Badge>
    </div>
    <div class="mt-3 font-display text-[1.6rem] font-bold leading-none tracking-[-0.03em] tabular text-fg">
      {heldCount}
    </div>
    <p class="mt-1.5 text-[11px] text-muted">
      {heldCount === 0 ? "No locks waiting on settlement" : "Live countdown per lock below"}
    </p>
  </div>
</div>
