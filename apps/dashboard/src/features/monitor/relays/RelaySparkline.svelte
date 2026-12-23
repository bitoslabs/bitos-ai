<script lang="ts">
  import { cn } from "$lib/utils";
  import { buildSparklineStats, relayRttTone } from "./relays-helpers";

  let {
    history,
    disabled = false,
  }: {
    history: number[];
    disabled?: boolean;
  } = $props();

  const width = 112;
  const height = 30;
  const baseY = height - 4;
  const stats = $derived(buildSparklineStats(history, width, height));
  const strokeColor = $derived.by(() => {
    if (disabled || stats.latest === null) return "var(--muted-2)";
    const tone = relayRttTone(stats.latest);
    if (tone === "ok") return "var(--ok)";
    if (tone === "warn") return "var(--warn)";
    return "var(--err)";
  });
</script>

{#if stats.sampleCount === 0 && stats.failedCount === 0}
  <div
    class="grid h-[30px] w-full place-items-center rounded-[var(--radius-widget)] border border-dashed border-line text-[10px] text-muted-2"
    title={stats.tooltip}
  >
    No samples
  </div>
{:else}
  <div
    class={cn(
      "relative flex h-[30px] w-full items-center overflow-hidden rounded-[var(--radius-widget)] border border-line/70 bg-surface/60",
      disabled && "opacity-60",
    )}
    title={stats.tooltip}
    aria-label={stats.tooltip}
  >
    <svg
      {width}
      {height}
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      class="block h-full w-full"
      aria-hidden="true"
    >
      <line x1="3" y1={baseY} x2={width - 3} y2={baseY} stroke="var(--border)" stroke-width="1" stroke-dasharray="2 2" />

      {#each stats.areas as area}
        <path d={area} fill={strokeColor} fill-opacity="0.14" />
      {/each}

      {#each stats.segments as points}
        <polyline
          {points}
          fill="none"
          stroke={strokeColor}
          stroke-width="1.6"
          stroke-linecap="round"
          stroke-linejoin="round"
        />
      {/each}

      {#each stats.failedXs as x}
        <circle cx={x} cy={baseY} r="1.6" fill="var(--err)" />
      {/each}

      {#if stats.lastPoint}
        <circle
          cx={stats.lastPoint.x}
          cy={stats.lastPoint.y}
          r="2.2"
          fill={strokeColor}
          stroke="var(--card)"
          stroke-width="1"
        />
      {/if}
    </svg>
    {#if stats.sampleCount === 0 && stats.failedCount > 0}
      <span class="pointer-events-none absolute inset-x-0 top-0.5 text-center text-[9px] font-medium text-[var(--err)]">
        Failed ({stats.failedCount})
      </span>
    {/if}
  </div>
{/if}
