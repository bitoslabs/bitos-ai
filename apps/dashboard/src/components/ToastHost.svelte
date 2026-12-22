<script lang="ts">
  import { AlertTriangle, CheckCircle2, Info, X, XCircle } from "@lucide/svelte";
  import { ui } from "$state/ui.svelte";

  const icons = {
    info: Info,
    success: CheckCircle2,
    warning: AlertTriangle,
    error: XCircle,
  } as const;

  const iconColor = {
    info: "text-[var(--info)]",
    success: "text-[var(--ok)]",
    warning: "text-[var(--warn)]",
    error: "text-[var(--err)]",
  } as const;
</script>

<div class="pointer-events-none fixed bottom-5 left-1/2 z-[90] flex w-full max-w-sm -translate-x-1/2 flex-col items-center gap-2 px-4">
  {#each ui.toasts as toast (toast.id)}
    {@const Icon = icons[toast.tone]}
    <div class="animate-toast pointer-events-auto flex w-full items-start gap-2.5 rounded-[var(--radius-card)] border border-line bg-[var(--panel-strong)] px-3.5 py-2.5 shadow-xl">
      <Icon class="mt-0.5 size-4 shrink-0 {iconColor[toast.tone]}" />
      <div class="min-w-0 flex-1">
        <div class="text-xs font-semibold text-fg">{toast.title}</div>
        {#if toast.description}
          <div class="mt-0.5 text-[11px] leading-relaxed text-muted">{toast.description}</div>
        {/if}
      </div>
      <button
        type="button"
        class="btn btn-ghost btn-icon btn-sm -mr-1 -mt-1"
        aria-label="Dismiss notification"
        onclick={() => ui.dismissToast(toast.id)}
      >
        <X class="size-3.5" />
      </button>
    </div>
  {/each}
</div>
