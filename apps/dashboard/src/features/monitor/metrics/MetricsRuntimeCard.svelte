<script lang="ts">
  import { Cpu } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Card from "$components/Card.svelte";
  import type { NodeStatusResponse } from "$lib/types";
  import { formatNumber } from "$lib/utils";

  let { node, error }: { node: NodeStatusResponse | null; error: string | null } = $props();

  const loadedModelNames = $derived.by(() => {
    const models = node?.models;
    if (models && Array.isArray(models.loaded)) {
      return models.loaded.map((model) => model.id).filter(Boolean);
    }
    const fallback = node?.loaded_models;
    if (Array.isArray(fallback)) {
      return fallback.filter((value): value is string => typeof value === "string");
    }
    return [];
  });

  const loadedModelCount = $derived(node?.models?.loaded_count ?? loadedModelNames.length);

  const relaySummary = $derived.by(() => {
    const relayStatus = node?.relays;
    if (!relayStatus) return null;
    const total = relayStatus.total ?? (Array.isArray(relayStatus.items) ? relayStatus.items.length : 0);
    const connected =
      relayStatus.connected ??
      (Array.isArray(relayStatus.items)
        ? relayStatus.items.filter((relay) => relay.status === "connected").length
        : 0);
    return { connected, total };
  });
</script>

<Card
  title="Node runtime"
  description="Best-effort snapshot from /v1/node/status — loaded models, LRU, worker guard, and relays."
  icon={Cpu}
  class="min-w-0"
>
  {#if node}
    <div class="grid gap-3 sm:grid-cols-2">
      <div class="rounded-[var(--radius-widget)] border border-line bg-surface p-3">
        <div class="flex items-center justify-between gap-2">
          <span class="dash-eyebrow">Loaded models</span>
          <Badge tone={loadedModelCount > 0 ? "ok" : "muted"}>{loadedModelCount}</Badge>
        </div>
        {#if loadedModelNames.length > 0}
          <div class="mt-2 flex flex-wrap gap-1.5">
            {#each loadedModelNames as name (name)}
              <Badge tone="accent">{name}</Badge>
            {/each}
          </div>
        {:else}
          <p class="mt-2 text-[11px] text-muted-2">No loaded models reported.</p>
        {/if}
        {#if node.models?.max_loaded_models !== undefined}
          <p class="mt-2 text-[10.5px] text-muted-2">
            Max loaded {node.models.max_loaded_models}
            {#if node.models.default_model}· default {node.models.default_model}{/if}
          </p>
        {/if}
      </div>

      <div class="rounded-[var(--radius-widget)] border border-line bg-surface p-3">
        <div class="flex items-center justify-between gap-2">
          <span class="dash-eyebrow">Worker guard</span>
          {#if node.worker}
            <Badge
              tone={node.worker.available === false
                ? "muted"
                : node.worker.accept_new_jobs === false
                  ? "warn"
                  : "info"}
            >
              {node.worker.available === false ? "unavailable" : node.worker.state}
            </Badge>
          {:else}
            <Badge tone="muted">not reported</Badge>
          {/if}
        </div>
        <p class="mt-2 text-[11px] leading-relaxed text-muted">
          {#if node.worker}
            {node.worker.available === false
              ? "Worker telemetry is not available on this node."
              : `${node.worker.accept_new_jobs ? "Accepting new jobs" : "Not accepting new jobs"}${
                  node.worker.in_flight_jobs !== undefined ? ` · ${node.worker.in_flight_jobs} in flight` : ""
                }${node.worker.config?.idle_only ? " · idle-only mode" : ""}`}
          {:else}
            Node did not include worker-guard details.
          {/if}
        </p>
      </div>

      <div class="rounded-[var(--radius-widget)] border border-line bg-surface p-3">
        <div class="flex items-center justify-between gap-2">
          <span class="dash-eyebrow">Relays (node)</span>
          {#if relaySummary}
            <Badge tone={relaySummary.connected > 0 ? "ok" : "warn"}>
              {relaySummary.connected}/{relaySummary.total}
            </Badge>
          {:else}
            <Badge tone="muted">not reported</Badge>
          {/if}
        </div>
        <p class="mt-2 text-[11px] leading-relaxed text-muted">
          {#if relaySummary}
            {relaySummary.connected} of {relaySummary.total} node relays connected.
          {:else}
            Relay pool status is not exposed by this node.
          {/if}
          {#if node.lru}
            · LRU {node.lru.enabled ? "on" : "off"} (max {node.lru.max_loaded_models})
          {/if}
        </p>
      </div>

      <div class="rounded-[var(--radius-widget)] border border-line bg-surface p-3">
        <div class="flex items-center justify-between gap-2">
          <span class="dash-eyebrow">Hardware</span>
          <Badge tone="muted">{node.hardware?.cpu_arch ?? "unknown"}</Badge>
        </div>
        <p class="mt-2 text-[11px] leading-relaxed text-muted">
          {#if node.hardware}
            {node.hardware.cpu_model ?? node.hardware.cpu_arch ?? "CPU"}
            {#if node.hardware.cores !== undefined}· {node.hardware.cores} cores{/if}
            {#if node.hardware.ram_mb !== undefined}· {formatNumber(node.hardware.ram_mb)} MB RAM{/if}
          {:else}
            Hardware details not reported.
          {/if}
        </p>
      </div>
    </div>
  {:else}
    <div class="rounded-[var(--radius-widget)] border border-dashed border-line px-4 py-5 text-center">
      <p class="font-display text-sm font-semibold text-fg">Node status unavailable</p>
      <p class="mx-auto mt-1 max-w-sm text-xs leading-relaxed text-muted">
        {error ?? "The node did not return /v1/node/status. Health and metrics polling continues independently."}
      </p>
    </div>
  {/if}
</Card>
