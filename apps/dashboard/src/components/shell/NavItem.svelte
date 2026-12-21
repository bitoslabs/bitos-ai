<script lang="ts">
  import type { RouteDef } from "$lib/router.svelte";
  import { navIcon } from "$lib/icons";
  import { cn } from "$lib/utils";

  let {
    route,
    active,
    collapsed,
    badge,
    onclick,
  }: {
    route: RouteDef;
    active: boolean;
    collapsed: boolean;
    badge: string | number | null;
    onclick: () => void;
  } = $props();

  const Icon = $derived(navIcon(route.icon));
</script>

<button
  type="button"
  class={cn(
    "group relative flex w-full items-center gap-2.5 rounded-[var(--radius-control)] px-2.5 py-2 text-[13px] font-medium transition-colors",
    collapsed && "justify-center px-0",
    active ? "bg-accent-soft text-fg" : "text-muted hover:bg-surface-2 hover:text-fg",
  )}
  title={collapsed ? route.label : undefined}
  aria-current={active ? "page" : undefined}
  {onclick}
>
  {#if active}
    <span class="absolute left-0 top-1/2 h-4 w-0.5 -translate-y-1/2 rounded-full bg-accent"></span>
  {/if}
  <Icon
    class={cn("size-4 shrink-0", active ? "text-accent" : "text-muted-2 group-hover:text-fg")}
  />
  {#if !collapsed}
    <span class="truncate">{route.label}</span>
    {#if badge !== null}
      <span
        class={cn(
          "ml-auto rounded px-1.5 py-0.5 text-[10px] font-semibold tabular",
          route.path === "/chat"
            ? "bg-ok-soft text-[var(--ok)]"
            : route.path === "/tasks"
              ? "bg-warn-soft text-[var(--warn)]"
              : "bg-surface-2 text-muted-2",
        )}
      >{badge}</span>
    {/if}
  {/if}
</button>
