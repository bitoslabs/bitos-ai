<script lang="ts">
  import Badge from "$components/Badge.svelte";
  import Card from "$components/Card.svelte";
  import TimeSeriesChart from "$components/TimeSeriesChart.svelte";
  import { formatNumber, formatTime } from "$lib/utils";
  import type { MetricSample } from "./metrics-helpers";

  let { samples, emptyLabel }: { samples: MetricSample[]; emptyLabel: string } = $props();

  const labels = $derived(samples.map((sample) => formatTime(sample.at)));
  const latest = $derived(samples.length > 0 ? samples[samples.length - 1] : null);
  const requestsSeries = $derived([{ label: "Requests/sec", data: samples.map((sample) => sample.requestsPerSec) }]);
  const latencySeries = $derived([
    { label: "p50", data: samples.map((sample) => sample.latencyP50Ms) },
    { label: "p95", data: samples.map((sample) => sample.latencyP95Ms) },
  ]);
  const tokensSeries = $derived([{ label: "Tokens/sec", data: samples.map((sample) => sample.tokensPerSec) }]);
  const activeSeries = $derived([{ label: "Active requests", data: samples.map((sample) => sample.activeRequests) }]);
  const queueSeries = $derived([{ label: "Queue depth", data: samples.map((sample) => sample.queueDepth) }]);
  const loadedSeries = $derived([{ label: "Loaded models", data: samples.map((sample) => sample.loadedModels) }]);
</script>

{#snippet chartCard(
  title: string,
  description: string,
  series: Array<{ label: string; data: Array<number | null> }>,
  current: string,
)}
  <Card title={title} description={description} class="min-w-0">
    {#snippet actions()}
      <Badge tone="muted">{current}</Badge>
    {/snippet}
    <TimeSeriesChart {labels} {series} height={168} showLegend={true} min={0} emptyLabel={emptyLabel} />
  </Card>
{/snippet}

<div class="grid gap-4 lg:grid-cols-2">
  {@render chartCard(
    "Requests / sec",
    "Derived from bitos_requests_total counter delta ÷ sample interval.",
    requestsSeries,
    latest?.requestsPerSec !== null && latest?.requestsPerSec !== undefined
      ? `${formatNumber(latest.requestsPerSec, 2)}/s`
      : "—",
  )}
  {@render chartCard(
    "Latency p50 / p95",
    "Computed from bitos_request_duration_seconds histogram buckets (ms).",
    latencySeries,
    latest?.latencyP50Ms !== null && latest?.latencyP50Ms !== undefined
      ? `p50 ${formatNumber(latest.latencyP50Ms, 1)} · p95 ${formatNumber(latest.latencyP95Ms, 1)} ms`
      : "—",
  )}
  {@render chartCard(
    "Tokens / sec",
    "Derived from bitos_tokens_total prompt + completion counter delta.",
    tokensSeries,
    latest?.tokensPerSec !== null && latest?.tokensPerSec !== undefined
      ? `${formatNumber(latest.tokensPerSec, 1)}/s`
      : "—",
  )}
  {@render chartCard(
    "Active requests",
    "Gauge bitos_active_requests — in-flight HTTP requests.",
    activeSeries,
    latest?.activeRequests !== null && latest?.activeRequests !== undefined
      ? formatNumber(latest.activeRequests)
      : "—",
  )}
  {@render chartCard(
    "Queue depth",
    "Gauge bitos_queue_depth — requests waiting for a concurrency slot.",
    queueSeries,
    latest?.queueDepth !== null && latest?.queueDepth !== undefined ? formatNumber(latest.queueDepth) : "—",
  )}
  {@render chartCard(
    "Loaded models",
    "Gauge bitos_loaded_models — models loaded and ready.",
    loadedSeries,
    latest?.loadedModels !== null && latest?.loadedModels !== undefined ? formatNumber(latest.loadedModels) : "—",
  )}
</div>
