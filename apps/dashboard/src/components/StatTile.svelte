<script lang="ts">
  import type { Component } from "svelte";
  import { cn } from "$lib/utils";

  let {
    label,
    value,
    sub,
    icon: Icon,
    tone,
  }: {
    label: string;
    value: string;
    sub: string;
    icon: Component<any>;
    tone: string;
  } = $props();
</script>

<div class="app-card-subtle fade-up flex items-start gap-3 p-3.5 sm:p-4">
  <span class={cn("icon-box size-8 shrink-0 border-transparent", tone)}>
    <Icon class="size-4" />
  </span>
  <div class="min-w-0">
    <div class="text-[11px] font-medium leading-snug text-muted">{label}</div>
    <div class="mt-0.5 truncate font-display text-lg font-bold tracking-[-0.02em] text-fg tabular sm:text-xl">
      {value}
    </div>
    <div class="mt-0.5 text-[10.5px] leading-snug text-muted-2">{sub}</div>
  </div>
</div>
