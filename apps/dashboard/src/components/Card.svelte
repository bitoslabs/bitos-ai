<script lang="ts">
  import { cn } from "$lib/utils";

  let {
    title = "",
    description = "",
    icon: Icon = undefined,
    padded = true,
    divided = false,
    class: className = "",
    children,
    header,
    actions,
    footer,
  }: {
    title?: string;
    description?: string;
    icon?: any;
    padded?: boolean;
    divided?: boolean;
    class?: string;
    children?: any;
    header?: any;
    actions?: any;
    footer?: any;
  } = $props();
</script>

<section class={cn("app-card flex min-w-0 flex-col overflow-clip", className)}>
  {#if header}
    <header class={cn("px-5 pt-4 sm:px-6 sm:pt-5", divided ? "border-b border-line pb-3.5" : "pb-1")}>
      {@render header()}
    </header>
  {:else if title || description || actions}
    <header
      class={cn(
        "flex flex-col gap-2.5 px-5 pt-4 sm:flex-row sm:items-start sm:justify-between sm:px-6 sm:pt-5",
        divided ? "border-b border-line pb-3.5" : "pb-1",
      )}
    >
      <div class="flex min-w-0 items-start gap-2.5 sm:flex-1">
        {#if Icon}
          <span class="icon-box mt-0.5 size-7 shrink-0 border-transparent bg-accent-soft text-accent">
            <Icon class="size-3.5" />
          </span>
        {/if}
        <div class="min-w-0 flex-1">
          {#if title}
            <h2 class="font-display text-[0.9375rem] font-semibold tracking-[-0.015em] text-fg">{title}</h2>
          {/if}
          {#if description}
            <p class="mt-0.5 text-xs leading-relaxed text-muted">{description}</p>
          {/if}
        </div>
      </div>
      {#if actions}
        <div class="flex flex-wrap items-center gap-2 sm:shrink-0">{@render actions()}</div>
      {/if}
    </header>
  {/if}
  <div class={cn("flex min-h-0 min-w-0 flex-1 flex-col", padded && "px-5 py-4 sm:px-6 sm:py-5")}>
    {@render children?.()}
  </div>
  {#if footer}
    <footer class="border-t border-line px-5 py-3 sm:px-6">{@render footer()}</footer>
  {/if}
</section>
