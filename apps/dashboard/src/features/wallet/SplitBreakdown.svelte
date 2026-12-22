<script lang="ts">
  import { AlertTriangle, CircleCheck, CircleX } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import CopyField from "$components/CopyField.svelte";
  import type { SettlementRecord } from "$lib/types";
  import { formatBps, formatDateTime, formatMsats, shortKey } from "$lib/utils";
  import { verifySplitSum } from "$state/wallet.svelte";
  import {
    railDisplay,
    reputationLabel,
    satsExact,
    shortMint,
    splitBarClass,
    splitPercent,
  } from "./wallet-helpers";

  let { settlement }: { settlement: SettlementRecord } = $props();

  const splits = $derived(settlement.splits ?? []);
  const check = $derived(verifySplitSum(settlement.settled_msats, splits));
  const rail = $derived(railDisplay(settlement.rail));
  const barSplits = $derived(
    splits
      .map((split, index) => ({
        key: `${split.worker_id}-${split.chunk_id ?? "chunk"}-${index}`,
        msats: split.msats,
        workerId: split.worker_id,
        className: splitBarClass(index),
        percent: splitPercent(split.msats, settlement.settled_msats),
      }))
      .filter((segment) => segment.msats > 0),
  );
</script>

<div class="space-y-4">
  <div class="grid grid-cols-2 gap-3 text-xs">
    <div class="rounded-[var(--radius-widget)] border border-line bg-surface p-3">
      <div class="dash-eyebrow">Settled total</div>
      <div class="mt-1 font-display text-lg font-bold tabular text-fg">{satsExact(settlement.settled_msats)}</div>
      <div class="font-mono text-[10.5px] text-muted-2">{formatMsats(settlement.settled_msats)}</div>
    </div>
    <div class="rounded-[var(--radius-widget)] border border-line bg-surface p-3">
      <div class="dash-eyebrow">Payment rail</div>
      <div class="mt-1.5">
        {#if rail.isCashu && rail.mint}
          <Badge tone="info">Cashu</Badge>
          <p class="mt-1 break-all font-mono text-[10.5px] text-muted-2">{shortMint(rail.mint)}</p>
        {:else}
          <Badge tone="accent">Lightning</Badge>
          <p class="mt-1 text-[10.5px] text-muted-2">NWC / LNbits payout rail</p>
        {/if}
      </div>
    </div>
  </div>

  <div class="space-y-1.5 rounded-[var(--radius-widget)] border border-line bg-surface p-3 text-xs">
    <div class="flex items-center justify-between gap-2">
      <span class="text-muted">Job ID</span>
      <span class="font-mono text-fg">{settlement.job_id}</span>
    </div>
    <div class="flex items-center justify-between gap-2">
      <span class="text-muted">Requester</span>
      <span class="font-mono text-toned" title={settlement.requester_id}>{shortKey(settlement.requester_id, 10)}</span>
    </div>
    <div class="flex items-center justify-between gap-2">
      <span class="text-muted">Worker</span>
      <span class="font-mono text-toned" title={settlement.worker_id}>{shortKey(settlement.worker_id, 10)}</span>
    </div>
    <div class="flex items-center justify-between gap-2">
      <span class="text-muted">Settled at</span>
      <span class="text-toned">{formatDateTime(settlement.settled_at_ms)}</span>
    </div>
    <div class="pt-1.5">
      <CopyField value={settlement.proof_reference} label="Proof reference" />
    </div>
  </div>

  {#if splits.length > 0}
    <div>
      <div class="mb-2 flex items-center justify-between gap-2">
        <span class="text-xs font-semibold text-fg">Proportional split</span>
        <span class="text-[11px] text-muted-2">{splits.length} chunks</span>
      </div>
      <div
        class="flex h-3 w-full overflow-hidden rounded-full border border-line bg-surface-2"
        role="img"
        aria-label="Proportional split payout bar"
      >
        {#each barSplits as segment (segment.key)}
          <div
            class={segment.className}
            style:width={`${segment.percent}%`}
            title={`${segment.workerId}: ${formatMsats(segment.msats)} (${segment.percent.toFixed(1)}%)`}
          ></div>
        {/each}
      </div>
    </div>

    {#if check.ok}
      <div
        class="flex items-start gap-2 rounded-[var(--radius-widget)] border border-[var(--ok-border)] bg-[var(--ok-soft)] px-3 py-2.5 text-[11px] leading-relaxed text-[var(--ok)]"
        role="status"
      >
        <CircleCheck class="mt-0.5 size-3.5 shrink-0" />
        <div>
          <span class="font-semibold">Split sum verified.</span>
          Splits sum to {formatMsats(check.sum)} — exactly equal to the settled total (zero rounding leak).
        </div>
      </div>
    {:else}
      <div
        class="flex items-start gap-2 rounded-[var(--radius-widget)] border border-[var(--err-border)] bg-[var(--err-soft)] px-3 py-2.5 text-[11px] leading-relaxed text-[var(--err)]"
        role="alert"
      >
        <AlertTriangle class="mt-0.5 size-3.5 shrink-0" />
        <div>
          <span class="font-semibold">Split sum mismatch.</span>
          Splits sum to {formatMsats(check.sum)} but the settled total is {formatMsats(settlement.settled_msats)}.
        </div>
      </div>
    {/if}

    <div class="space-y-2">
      {#each splits as split, index (`${split.worker_id}-${split.chunk_id ?? "chunk"}-${index}`)}
        <div class="rounded-[var(--radius-widget)] border border-line bg-surface p-3">
          <div class="flex flex-wrap items-start justify-between gap-2">
            <div class="flex min-w-0 items-start gap-2">
              <span class="mt-0.5 inline-block size-2.5 shrink-0 rounded-sm {splitBarClass(index)}"></span>
              <div class="min-w-0">
                <div class="flex flex-wrap items-center gap-1.5">
                  <span class="break-all font-mono text-[11.5px] font-medium text-fg" title={split.worker_id}>
                    {split.worker_id}
                  </span>
                  {#if split.chunk_id}
                    <Badge tone="muted">{split.chunk_id}</Badge>
                  {/if}
                </div>
                <div class="mt-1.5 flex flex-wrap items-center gap-1.5">
                  {#if split.msats === 0}
                    <Badge tone="accent">FREE · NIP-32 reputation</Badge>
                    {#if split.reputation_bps !== undefined}
                      <span class="text-[10.5px] text-muted-2">{formatBps(split.reputation_bps)}</span>
                    {/if}
                  {:else if split.reputation_bps !== undefined}
                    <Badge tone="info">{reputationLabel(split.reputation_bps)}</Badge>
                  {:else}
                    <Badge tone="muted">NIP-32 reputation —</Badge>
                  {/if}
                  {#if split.verified === true}
                    <span class="inline-flex items-center gap-1 text-[10.5px] font-medium text-[var(--ok)]">
                      <CircleCheck class="size-3" /> Verified
                    </span>
                  {:else if split.verified === false}
                    <Badge tone="warn">Unverified</Badge>
                  {/if}
                </div>
              </div>
            </div>
            <div class="shrink-0 text-right">
              <div class="tabular text-[11.5px] font-semibold text-fg">{satsExact(split.msats)}</div>
              <div class="font-mono text-[10px] text-muted-2">{formatMsats(split.msats)}</div>
            </div>
          </div>
        </div>
      {/each}
    </div>

    <div class="flex items-center justify-between rounded-[var(--radius-widget)] border border-line bg-surface px-3 py-2 text-[11px]">
      <span class="text-muted">Total split sum</span>
      <span class="flex items-center gap-2 tabular font-semibold text-fg">
        {formatMsats(check.sum)}
        {#if check.ok}
          <CircleCheck class="size-3.5 text-[var(--ok)]" aria-label="Verified" />
        {:else}
          <CircleX class="size-3.5 text-[var(--err)]" aria-label="Mismatch" />
        {/if}
      </span>
    </div>
  {:else}
    <div class="rounded-[var(--radius-widget)] border border-dashed border-line px-4 py-5 text-center">
      <p class="font-display text-sm font-semibold text-fg">Single-worker payout</p>
      <p class="mx-auto mt-1 max-w-xs text-xs leading-relaxed text-muted">
        No split breakdown was recorded — the full settled amount went to {shortKey(settlement.worker_id, 10)}.
      </p>
    </div>
  {/if}
</div>
