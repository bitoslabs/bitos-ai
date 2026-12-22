<script lang="ts">
  let {
    title,
    description = "",
    icon: Icon = undefined,
    children,
  }: {
    title: string;
    description?: string;
    icon?: any;
    children?: any;
  } = $props();
</script>

<div class="grid place-items-center rounded-[var(--radius-widget)] border border-dashed border-line px-5 py-10 text-center">
  {#if Icon}
    <span class="icon-box mb-3 size-10"><Icon class="size-4.5" /></span>
  {/if}
  <h3 class="font-display text-sm font-semibold text-fg">{title}</h3>
  {#if description}
    <p class="mt-1 max-w-sm text-xs leading-relaxed text-muted">{description}</p>
  {/if}
  {#if children}
    <div class="mt-4 flex flex-wrap items-center justify-center gap-2">{@render children()}</div>
  {/if}
</div>
