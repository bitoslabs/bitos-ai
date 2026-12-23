<script lang="ts">
  import { LogOut, Users } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import { shortKey } from "$lib/utils";

  let {
    clusterLabel,
    clusterNpub,
    shown,
    total,
    itemLabel,
    onreset,
  }: {
    clusterLabel: string | null;
    clusterNpub: string;
    shown: number;
    total: number;
    itemLabel: string;
    onreset: () => void;
  } = $props();

  const display = $derived(clusterLabel?.trim() || shortKey(clusterNpub, 10));
  const countLabel = $derived(
    `${shown} of ${total} ${itemLabel}${total === 1 ? "" : "s"} in scope`,
  );
</script>

<div
  class="flex flex-col gap-2.5 rounded-[var(--radius-widget)] border border-[var(--accent-border)] bg-[var(--accent-soft)] px-3.5 py-3 sm:flex-row sm:items-center sm:justify-between"
  role="status"
  aria-label="Cluster scope active"
  data-cluster-scope="active"
>
  <div class="flex min-w-0 items-start gap-2.5">
    <span class="icon-box mt-0.5 size-7 shrink-0 border-transparent bg-surface text-accent">
      <Users class="size-3.5" />
    </span>
    <div class="min-w-0">
      <div class="flex flex-wrap items-center gap-1.5">
        <Badge tone="accent">Scoped cluster</Badge>
        <span class="truncate font-display text-[13px] font-semibold text-fg" title={display}>
          {display}
        </span>
      </div>
      <p class="mt-1 text-[11px] leading-relaxed text-muted">
        {countLabel}. <span class="font-mono text-toned">{shortKey(clusterNpub, 10)}</span>
      </p>
    </div>
  </div>
  <Button variant="outline" size="sm" icon={LogOut} onclick={onreset} class="shrink-0">
    Reset to global
  </Button>
</div>
