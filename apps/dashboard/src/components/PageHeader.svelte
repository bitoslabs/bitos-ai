<script lang="ts">
  let {
    eyebrow = "",
    title,
    description = "",
    icon: Icon = undefined,
    children,
    actions,
  }: {
    eyebrow?: string;
    title: string;
    description?: string;
    icon?: any;
    children?: any;
    actions?: any;
  } = $props();
</script>

<div class="fade-up flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
  <div class="min-w-0">
    {#if eyebrow || Icon}
      <div class="mb-1 flex items-center gap-1.5">
        {#if Icon}
          <span class="icon-box size-5 border-transparent bg-accent-soft text-accent">
            <Icon class="size-3" />
          </span>
        {/if}
        {#if eyebrow}
          <span class="dash-eyebrow">{eyebrow}</span>
        {/if}
      </div>
    {/if}
    <h1 class="font-display text-xl font-bold tracking-[-0.03em] text-fg sm:text-2xl">{title}</h1>
    {#if description}
      <p class="mt-1 max-w-2xl text-xs leading-relaxed text-muted sm:text-[0.8125rem]">{description}</p>
    {/if}
    {@render children?.()}
  </div>
  {#if actions}
    <div class="flex shrink-0 flex-wrap items-center gap-2">{@render actions()}</div>
  {/if}
</div>
