<script lang="ts">
  import { Lock, Timer } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import type { EscrowEntry } from "$lib/types";
  import { formatAgo, formatCountdown, formatDateTime, formatMsats, shortKey } from "$lib/utils";
  import { escrowDeadline, escrowStateTone, railDisplay, satsExact, shortMint } from "./wallet-helpers";

  let { entry, now }: { entry: EscrowEntry; now: number } = $props();

  const deadline = $derived(escrowDeadline(entry));
  const remaining = $derived(deadline - now);
  const expired = $derived(entry.state === "Held" && remaining <= 0);
  const rail = $derived(railDisplay(entry.rail));
</script>

<div class="flex flex-col rounded-[var(--radius-widget)] border border-line bg-surface p-3.5">
  <div class="flex items-start justify-between gap-2">
    <div class="min-w-0">
      <div class="flex items-center gap-1.5">
        <Lock class="size-3.5 shrink-0 text-muted-2" />
        <span class="truncate font-mono text-[11.5px] font-semibold text-fg" title={entry.job_id}>
          {entry.job_id}
        </span>
      </div>
      <p class="mt-1 truncate text-[10.5px] text-muted-2" title={`${entry.requester_id} → ${entry.worker_id}`}>
        {shortKey(entry.requester_id, 6)} → {shortKey(entry.worker_id, 6)}
      </p>
    </div>
    <Badge tone={escrowStateTone(entry.state)}>{entry.state}</Badge>
  </div>

  <div class="mt-3 flex items-baseline justify-between gap-2">
    <span class="font-display text-lg font-bold tabular text-fg">{satsExact(entry.locked_msats)}</span>
    <span class="font-mono text-[10.5px] text-muted-2">{formatMsats(entry.locked_msats)}</span>
  </div>

  <div class="mt-2.5 flex flex-wrap items-center gap-1.5">
    {#if rail.isCashu && rail.mint}
      <span title={rail.mint}>
        <Badge tone="info">Cashu · {shortKey(shortMint(rail.mint), 12)}</Badge>
      </span>
    {:else}
      <Badge tone="accent">Lightning</Badge>
    {/if}

    {#if entry.state === "Held"}
      {#if expired}
        <Badge tone="err"><Timer class="size-3" /> Expired · refund window</Badge>
      {:else}
        <Badge tone={remaining < 5 * 60 * 1000 ? "warn" : "muted"}>
          <Timer class="size-3" /> {formatCountdown(deadline, now)} left
        </Badge>
      {/if}
    {:else}
      <Badge tone="muted">Updated {formatAgo(entry.updated_at_ms, now)}</Badge>
    {/if}
  </div>

  <p class="mt-2 text-[10.5px] leading-relaxed text-muted-2">
    {#if entry.state === "Held"}
      {#if expired}
        Escrow timeout elapsed — requester can claim the timeout refund.
      {:else}
        Auto-refund timeout at {formatDateTime(deadline)}.
      {/if}
    {:else if entry.state === "Released"}
      Lock released and settled to the worker.
    {:else}
      Lock refunded back to the requester.
    {/if}
  </p>

  {#if entry.settlement_ref}
    <div class="mt-2 flex items-center gap-1.5 text-[10.5px] text-muted-2">
      <span class="shrink-0">Ref</span>
      <span class="min-w-0 truncate font-mono text-toned" title={entry.settlement_ref}>
        {shortKey(entry.settlement_ref, 10)}
      </span>
    </div>
  {/if}
</div>
