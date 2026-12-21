<script lang="ts">
  import { Layers } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Card from "$components/Card.svelte";
  import { listMetricNames } from "./metrics-helpers";
  import type { MetricsScrapeState } from "./metrics-types";

  let {
    raw,
    scrape,
  }: {
    raw: Record<string, number>;
    scrape: MetricsScrapeState;
  } = $props();

  const detectedMetrics = $derived(listMetricNames(raw));
</script>

<Card
  title="Detected Prometheus metrics"
  description="Series keys parsed from /metrics. If a chart looks empty, use these names to map or extend the dashboard."
  icon={Layers}
  class="min-w-0"
>
  {#snippet actions()}
    <Badge tone="muted">{detectedMetrics.length} names</Badge>
  {/snippet}
  {#if detectedMetrics.length > 0}
    <div class="max-h-56 overflow-auto rounded-[var(--radius-widget)] border border-line bg-surface p-2.5">
      <div class="flex flex-wrap gap-1.5">
        {#each detectedMetrics as metric (metric.name)}
          <Badge tone="muted">
            <span class="font-mono text-[10.5px] text-toned">{metric.name}</span>
            <span class="text-[10px] text-muted-2">·{metric.series}</span>
          </Badge>
        {/each}
      </div>
    </div>
  {:else}
    <div class="rounded-[var(--radius-widget)] border border-dashed border-line px-4 py-5 text-center">
      <p class="font-display text-sm font-semibold text-fg">No metric series parsed</p>
      <p class="mx-auto mt-1 max-w-sm text-xs leading-relaxed text-muted">
        {scrape.status === "disabled" || scrape.status === "forbidden"
          ? "Enable /metrics on the node to populate this list."
          : scrape.error ?? "Waiting for the first successful /metrics scrape."}
      </p>
    </div>
  {/if}
</Card>
