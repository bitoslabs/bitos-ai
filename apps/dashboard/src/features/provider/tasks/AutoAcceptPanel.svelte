<script lang="ts">
  import { Download, Info, SlidersHorizontal } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import Card from "$components/Card.svelte";
  import Toggle from "$components/Toggle.svelte";
  import { clamp, downloadText } from "$lib/utils";
  import { jobs } from "$state/jobs.svelte";
  import { ui } from "$state/ui.svelte";
  import {
    exportAutoAcceptJson,
    serviceLabel,
    serviceOptions,
    type TaskMode,
  } from "./claimable-helpers";

  let { matchCount, openCount }: { matchCount: number; openCount: number } = $props();

  const modeOptions: TaskMode[] = ["paid", "free", "pool"];
  const services = $derived(serviceOptions(jobs.autoAccept, jobs.jobs));

  function toggleService(service: string): void {
    const current = jobs.autoAccept.services;
    const next = current.includes(service)
      ? current.filter((item) => item !== service)
      : [...current, service];
    jobs.setAutoAccept({ services: next });
  }

  function toggleMode(mode: TaskMode): void {
    const current = jobs.autoAccept.modes;
    const next = current.includes(mode)
      ? current.filter((item) => item !== mode)
      : [...current, mode];
    jobs.setAutoAccept({ modes: next });
  }

  function setMinBid(raw: string): void {
    const parsed = Number(raw);
    if (!Number.isFinite(parsed)) return;
    jobs.setAutoAccept({ minBidSats: Math.max(0, Math.round(parsed)) });
  }

  function setMaxPayload(raw: string): void {
    const parsed = Number(raw);
    if (!Number.isFinite(parsed)) return;
    jobs.setAutoAccept({ maxPayloadKb: clamp(Math.round(parsed), 1, 10_240) });
  }

  function exportRule(): void {
    downloadText("bitos-auto-accept.json", exportAutoAcceptJson(jobs.autoAccept), "application/json");
    ui.toast("Auto-accept rule exported", {
      tone: "success",
      description: "bitos-auto-accept.json downloaded",
      dedupeKey: "rule-export",
    });
  }
</script>

<Card
  title="Auto-Accept Rule Preview"
  description="Local preview of which open tasks your worker would claim."
  icon={SlidersHorizontal}
>
  <div class="space-y-4">
    <Toggle
      checked={jobs.autoAccept.enabled}
      label="Auto-accept enabled"
      description="Flag matching tasks as ready for your worker. Stored locally in this browser."
      onchange={(value) => jobs.setAutoAccept({ enabled: value })}
    />

    <div class="rounded-[var(--radius-widget)] border border-line bg-surface px-3 py-2.5">
      <div class="flex items-center justify-between gap-2">
        <span class="dash-eyebrow">Rule preview</span>
        {#if jobs.autoAccept.enabled}
          <Badge tone="ok">Enabled</Badge>
        {:else}
          <Badge tone="muted">Disabled</Badge>
        {/if}
      </div>
      <div class="mt-1.5 flex items-baseline gap-1.5">
        <span class="font-display text-xl font-semibold tabular text-fg">{matchCount}</span>
        <span class="text-[11px] text-muted">of {openCount} open task{openCount === 1 ? "" : "s"} match</span>
      </div>
      <p class="mt-1 text-[10.5px] leading-relaxed text-muted-2">
        Preview counts all submitted jobs against every rule field (service, bid, mode, payload).
      </p>
    </div>

    <fieldset class="min-w-0">
      <legend class="text-[11px] font-semibold text-muted">Services</legend>
      <div class="mt-2 grid grid-cols-1 gap-2 sm:grid-cols-2">
        {#each services as service (service)}
          <label class="flex min-w-0 items-center gap-2 text-[11px] text-toned">
            <input
              type="checkbox"
              class="size-3.5 shrink-0 accent-[var(--accent)]"
              checked={jobs.autoAccept.services.includes(service)}
              onchange={() => toggleService(service)}
            />
            <span class="truncate text-[11px] text-toned" title={service}>{serviceLabel(service)}</span>
          </label>
        {/each}
      </div>
    </fieldset>

    <div class="grid grid-cols-2 gap-3">
      <label class="block min-w-0">
        <span class="mb-1 block text-[11px] font-medium text-muted">Min bid (sats)</span>
        <input
          class="input tabular"
          type="number"
          min="0"
          step="1"
          value={jobs.autoAccept.minBidSats}
          oninput={(event) => setMinBid(event.currentTarget.value)}
          aria-label="Minimum bid in sats"
        />
      </label>
      <label class="block min-w-0">
        <span class="mb-1 block text-[11px] font-medium text-muted">Max payload (KB)</span>
        <input
          class="input tabular"
          type="number"
          min="1"
          step="1"
          value={jobs.autoAccept.maxPayloadKb}
          oninput={(event) => setMaxPayload(event.currentTarget.value)}
          aria-label="Maximum payload size in kilobytes"
        />
      </label>
    </div>

    <fieldset class="min-w-0">
      <legend class="text-[11px] font-semibold text-muted">Modes</legend>
      <div class="mt-2 flex flex-wrap gap-x-4 gap-y-2">
        {#each modeOptions as mode (mode)}
          <label class="inline-flex items-center gap-2 text-[11px] text-toned">
            <input
              type="checkbox"
              class="size-3.5 accent-[var(--accent)]"
              checked={jobs.autoAccept.modes.includes(mode)}
              onchange={() => toggleMode(mode)}
            />
            <span class="uppercase">{mode}</span>
          </label>
        {/each}
      </div>
    </fieldset>

    <Button variant="outline" size="sm" icon={Download} class="w-full" onclick={exportRule}>
      Export rule JSON
    </Button>

    <div class="flex items-start gap-2 rounded-[var(--radius-widget)] border border-[var(--info-border)] bg-[var(--info-soft)] px-2.5 py-2 text-[var(--info)]">
      <Info class="mt-0.5 size-3.5 shrink-0" />
      <p class="text-[10.5px] leading-relaxed">
        Rule edits stay in this dashboard for preview and export. Claiming runs in the CLI
        (<code class="font-mono">bitos-ai worker</code> / <code class="font-mono">bitos-ai nostr dvm</code>) —
        a backend worker claim endpoint is still pending.
      </p>
    </div>
  </div>
</Card>
