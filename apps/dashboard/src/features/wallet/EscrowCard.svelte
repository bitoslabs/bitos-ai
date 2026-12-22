<script lang="ts">
  import { Lock, Timer } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import type { EscrowEntry } from "$lib/types";
  import { clamp, formatAgo, formatCountdown, formatDateTime, formatMsats, shortKey } from "$lib/utils";
  import {
    ESCROW_TIMEOUT_MS,
    escrowDeadline,
    escrowStateTone,
    railDisplay,
    satsExact,
    shortMint,
  } from "./wallet-helpers";

  let { entry, now }: { entry: EscrowEntry; now: number } = $props();

  const deadline = $derived(escrowDeadline(entry));
  const remaining = $derived(deadline - now);
  const expired = $derived(entry.state === "Held" && remaining <= 0);
  const rail = $derived(railDisplay(entry.rail));
  const held = $derived(entry.state === "Held");
  const remainingPct = $derived(
    held ? clamp((remaining / ESCROW_TIMEOUT_MS) * 100, 0, 100) : entry.state === "Released" ? 100 : 0,
  );
  const urgent = $derived(held && remaining > 0 && remaining < 5 * 60 * 1000);
  const soon = $derived(held && remaining >= 5 * 60 * 1000 && remaining < 15 * 60 * 1000);
  const barTone = $derived(
    expired || urgent
      ? "bg-[var(--err)]"
      : soon
        ? "bg-[var(--warn)]"
        : entry.state === "Released"
          ? "bg-[var(--ok)]"
          : "bg-accent",
  );
</script>

<div
  class={[
    "flex flex-col rounded-[var(--radius-widget)] border bg-surface p-3.5 transition-colors",
    expired
      ? "border-[var(--err-border)]"
      : held
        ? "border-line hover:border-[var(--border-bright)]"
        : "border-line",
  ].join(" ")}
>
  <div class="flex items-start justify-between gap-2">
    <div class="min-w-0">
      <div class="flex items-center gap-1.5">
        <span class="icon-box size-6 shrink-0 border-transparent bg-accent-soft text-accent">
          <Lock class="size-3" />
        </span>
        <span class="truncate font-mono text-[11.5px] font-semibold text-fg" title={entry.job_id}>
          {entry.job_id}
        </span>
      </div>
      <p
        class="mt-1 truncate pl-[30px] text-[10.5px] text-muted-2"
        title={`${entry.requester_id} → ${entry.worker_id}`}
      >
        {shortKey(entry.requester_id, 6)} → {shortKey(entry.worker_id, 6)}
      </p>
    </div>
    <Badge tone={escrowStateTone(entry.state)}>{entry.state}</Badge>
  </div>

  <div class="mt-3 flex items-baseline justify-between gap-2">
    <span class="font-display text-lg font-bold tabular text-fg">{satsExact(entry.locked_msats)}</span>
    <span class="font-mono text-[10.5px] text-muted-2">{formatMsats(entry.locked_msats)}</span>
  </div>

  <!-- Escrow timeout progress -->
  <div class="mt-2.5">
    <div class="h-1.5 w-full overflow-hidden rounded-full bg-surface-3" aria-hidden="true">
      <div
        class={["h-full rounded-full transition-all duration-500", barTone].join(" ")}
        style:width={`${remainingPct}%`}
      ></div>
    </div>
  </div>

  <div class="mt-2.5 flex flex-wrap items-center gap-1.5">
    {#if rail.isCashu && rail.mint}
      <span title={rail.mint}>
        <Badge tone="info">Cashu · {shortKey(shortMint(rail.mint), 12)}</Badge>
      </span>
    {:else}
      <Badge tone="accent">Lightning</Badge>
    {/if}

    {#if held}
      {#if expired}
        <Badge tone="err"><Timer class="size-3" /> Expired · refund window</Badge>
      {:else}
        <Badge tone={urgent ? "err" : soon ? "warn" : "muted"}>
          <Timer class="size-3" /> {formatCountdown(deadline, now)} left
        </Badge>
      {/if}
    {:else}
      <Badge tone="muted">Updated {formatAgo(entry.updated_at_ms, now)}</Badge>
    {/if}
  </div>

  <p class="mt-2 text-[10.5px] leading-relaxed text-muted-2">
    {#if held}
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
