<script lang="ts">
  let {
    title,
    description = "",
    children,
    actions,
  }: {
    title: string;
    description?: string;
    children?: any;
    actions?: any;
  } = $props();
</script>

<section class="min-w-0">
  <div
    class="settings-section-head flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between sm:gap-4"
  >
    <div class="min-w-0 flex-1">
      <h2 class="font-display text-[1.0625rem] font-semibold tracking-[-0.015em] text-fg">
        {title}
      </h2>
      {#if description}
        <p class="mt-1 text-[13px] leading-relaxed text-muted">{description}</p>
      {/if}
    </div>
    {#if actions}
      <div class="shrink-0">{@render actions()}</div>
    {/if}
  </div>
  <div class="divide-y divide-[var(--border)]">
    {@render children?.()}
  </div>
</section>
