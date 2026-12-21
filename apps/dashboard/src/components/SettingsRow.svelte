<script lang="ts">
  let {
    label,
    description = "",
    children,
  }: {
    label: string;
    description?: string;
    children?: any;
  } = $props();
</script>

<div class="settings-row flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between sm:gap-6">
  <div class="min-w-0 flex-1">
    <p class="text-[13px] font-semibold leading-snug text-fg">{label}</p>
    {#if description}
      <p class="mt-0.5 text-xs leading-relaxed text-muted">{description}</p>
    {/if}
  </div>
  <div class="flex min-w-0 shrink-0 flex-wrap items-center gap-2 sm:justify-end">
    {@render children?.()}
  </div>
</div>
