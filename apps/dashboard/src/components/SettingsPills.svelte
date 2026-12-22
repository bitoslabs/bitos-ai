<script lang="ts">
  let {
    options,
    value,
    ariaLabel = "",
    onchange,
  }: {
    options: Array<{ value: string; label: string }>;
    value: string;
    ariaLabel?: string;
    onchange?: (value: string) => void;
  } = $props();
</script>

<div
  class="inline-flex shrink-0 rounded-[var(--radius-control)] border border-line bg-surface p-0.5"
  role="group"
  aria-label={ariaLabel}
>
  {#each options as option (option.value)}
    <button
      type="button"
      class={[
        "rounded-[calc(var(--radius-control)-0.125rem)] px-2.5 py-1 text-[11px] font-semibold transition-colors",
        value === option.value
          ? "bg-panel text-fg shadow-sm"
          : "text-muted hover:text-fg",
      ].join(" ")}
      aria-pressed={value === option.value}
      onclick={() => onchange?.(option.value)}
    >
      {option.label}
    </button>
  {/each}
</div>
