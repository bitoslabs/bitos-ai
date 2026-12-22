<script lang="ts">
  import { cn } from "$lib/utils";

  let {
    checked = $bindable(false),
    label = "",
    description = "",
    disabled = false,
    onchange,
  }: {
    checked?: boolean;
    label?: string;
    description?: string;
    disabled?: boolean;
    onchange?: (value: boolean) => void;
  } = $props();

  function toggle(): void {
    if (disabled) return;
    checked = !checked;
    onchange?.(checked);
  }
</script>

<button
  type="button"
  role="switch"
  aria-checked={checked}
  aria-label={label || "Toggle"}
  disabled={disabled}
  class={cn(
    "flex w-full items-center justify-between gap-3 text-left",
    disabled && "cursor-not-allowed opacity-50",
  )}
  onclick={toggle}
>
  {#if label || description}
    <span class="min-w-0">
      {#if label}
        <span class="block text-xs font-semibold text-fg">{label}</span>
      {/if}
      {#if description}
        <span class="mt-0.5 block text-[11px] leading-relaxed text-muted">{description}</span>
      {/if}
    </span>
  {/if}
  <span
    class={cn(
      "relative inline-flex h-5 w-9 shrink-0 items-center rounded-full border transition-colors",
      checked ? "border-transparent bg-accent" : "border-line bg-surface-2",
    )}
  >
    <span
      class={cn(
        "inline-block size-3.5 rounded-full bg-white shadow transition-transform",
        checked ? "translate-x-[18px]" : "translate-x-[3px]",
      )}
    ></span>
  </span>
</button>
