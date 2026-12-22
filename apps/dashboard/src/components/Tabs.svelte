<script lang="ts">
  import { cn } from "$lib/utils";

  let {
    tabs,
    active = $bindable(""),
    onchange,
    class: className = "",
    size = "md",
  }: {
    tabs: Array<{ id: string; label: string; count?: number | string; icon?: any }>;
    active?: string;
    onchange?: (id: string) => void;
    class?: string;
    size?: "sm" | "md";
  } = $props();

  function select(id: string): void {
    active = id;
    onchange?.(id);
  }

  function onKeydown(event: KeyboardEvent, index: number): void {
    if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
    event.preventDefault();
    const next = event.key === "ArrowRight" ? (index + 1) % tabs.length : (index - 1 + tabs.length) % tabs.length;
    select(tabs[next].id);
    const parent = (event.currentTarget as HTMLElement | null)?.parentElement;
    const buttons = parent?.querySelectorAll<HTMLButtonElement>('[role="tab"]');
    buttons?.[next]?.focus();
  }
</script>

<div
  class={cn("inline-flex flex-wrap items-center gap-1 rounded-[var(--radius-control)] border border-line bg-surface p-1", className)}
  role="tablist"
>
  {#each tabs as tab, index (tab.id)}
    <button
      type="button"
      role="tab"
      aria-selected={active === tab.id}
      tabindex={active === tab.id ? 0 : -1}
      class={cn(
        "inline-flex items-center gap-1.5 rounded-[calc(var(--radius-control)-2px)] font-medium transition-colors",
        size === "sm" ? "px-2.5 py-1 text-[11px]" : "px-3 py-1.5 text-xs",
        active === tab.id
          ? "bg-panel text-fg shadow-sm"
          : "text-muted hover:text-fg",
      )}
      onclick={() => select(tab.id)}
      onkeydown={(e) => onKeydown(e, index)}
    >
      {#if tab.icon}
        <tab.icon class="size-3.5" />
      {/if}
      {tab.label}
      {#if tab.count !== undefined}
        <span class="ml-0.5 rounded-full bg-surface-2 px-1.5 py-0.5 text-[10px] tabular text-muted-2">{tab.count}</span>
      {/if}
    </button>
  {/each}
</div>
