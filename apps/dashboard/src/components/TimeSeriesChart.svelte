<script lang="ts">
  import uPlot from "uplot";
  import "uplot/dist/uPlot.min.css";

  let {
    labels,
    series,
    height = 200,
    yUnit = "",
    min = 0,
    showLegend = true,
    emptyLabel = "No data yet",
  }: {
    labels: string[];
    series: Array<{ label: string; data: Array<number | null>; color?: string; width?: number }>;
    height?: number;
    yUnit?: string;
    min?: number;
    showLegend?: boolean;
    emptyLabel?: string;
  } = $props();

  let container: HTMLDivElement | undefined = $state();
  let chart: uPlot | null = null;

  function cssColor(token: string, fallback: string): string {
    if (typeof window === "undefined") return fallback;
    const value = getComputedStyle(document.documentElement).getPropertyValue(token).trim();
    return value || fallback;
  }

  const fallbackColors = ["#a775ff", "#22d3ee", "#34d399", "#fbbf24", "#f87171"];

  function buildData(): [number[], ...Array<Array<number | null>>] {
    const x = labels.map((_, i) => i);
    const ys = series.map((s) => s.data);
    return [x, ...ys] as [number[], ...Array<Array<number | null>>];
  }

  function buildOptions(): uPlot.Options {
    const border = cssColor("--border", "rgba(255,255,255,0.08)");
    const text = cssColor("--muted", "#8b93a4");
    return {
      width: Math.max(240, container?.clientWidth ?? 480),
      height,
      legend: { show: showLegend },
      cursor: { drag: { x: false, y: false } },
      scales: {
        x: { time: false },
        y: { range: (_u, minV, maxV) => [min ?? 0, Math.max(maxV * 1.15, minV + 1)] },
      },
      axes: [
        {
          stroke: text,
          grid: { stroke: border, width: 1 },
          ticks: { stroke: border, width: 1 },
          font: "11px ui-monospace, monospace",
          splits: () => [],
        },
        {
          stroke: text,
          grid: { stroke: border, width: 1 },
          ticks: { stroke: border, width: 1 },
          font: "11px ui-monospace, monospace",
          size: 56,
          values: (_u, vals) => vals.map((v) => `${Number.isInteger(v) ? v : v.toFixed(1)}${yUnit}`),
        },
      ],
      series: [
        { label: "t", value: (_u, v) => (v === null ? "" : (labels[v] ?? String(v))) },
        ...series.map((s, i) => ({
          label: s.label,
          stroke: s.color ?? fallbackColors[i % fallbackColors.length],
          width: s.width ?? 2,
          points: { show: false },
          fill: `${s.color ?? fallbackColors[i % fallbackColors.length]}18`,
        })),
      ],
    };
  }

  function render(): void {
    if (!container) return;
    const hasData = labels.length > 0 && series.some((s) => s.data.some((v) => v !== null));
    if (!hasData) {
      if (chart) {
        chart.destroy();
        chart = null;
      }
      return;
    }
    if (chart) {
      chart.destroy();
      chart = null;
    }
    chart = new uPlot(buildOptions(), buildData(), container);
  }

  $effect(() => {
    // Track reactive inputs.
    void labels;
    void series;
    void height;
    render();
  });

  $effect(() => {
    if (!container) return;
    const observer = new ResizeObserver(() => {
      if (chart && container) {
        chart.setSize({
          width: Math.max(240, container.clientWidth),
          height,
        });
      }
    });
    observer.observe(container);
    return () => observer.disconnect();
  });

  $effect(() => {
    return () => {
      chart?.destroy();
      chart = null;
    };
  });

  const showEmpty = $derived(!(labels.length > 0 && series.some((s) => s.data.some((v) => v !== null))));
</script>

<div class="relative min-w-0">
  {#if showEmpty}
    <div
      class="grid place-items-center rounded-[var(--radius-widget)] border border-dashed border-line text-xs text-muted-2"
      style:height={`${height}px`}
    >
      {emptyLabel}
    </div>
  {/if}
  <div bind:this={container} class={showEmpty ? "hidden" : "min-w-0"}></div>
</div>
