<script lang="ts">
  import { X } from "@lucide/svelte";
  import { focusTrap } from "$lib/focus-trap";
  import { cn } from "$lib/utils";

  let {
    open = $bindable(false),
    title = "",
    description = "",
    width = "max-w-md",
    children,
    footer,
    onClose,
  }: {
    open?: boolean;
    title?: string;
    description?: string;
    width?: string;
    children?: any;
    footer?: any;
    onClose?: () => void;
  } = $props();

  function portal(node: HTMLElement): () => void {
    document.body.appendChild(node);
    return () => {
      node.remove();
    };
  }

  function close(): void {
    open = false;
    onClose?.();
  }

  function onKeydown(event: KeyboardEvent): void {
    if (open && event.key === "Escape") close();
  }
</script>

<svelte:window onkeydown={onKeydown} />

{#if open}
  <div
    {@attach portal}
    class="fixed inset-0 z-[60] flex justify-end bg-[var(--scrim)] backdrop-blur-md animate-fade"
    role="presentation"
    onclick={(e) => {
      if (e.target === e.currentTarget) close();
    }}
  >
    <div
      {@attach focusTrap}
      class={cn(
        "animate-drawer flex h-full w-full flex-col border-l border-line bg-panel shadow-2xl",
        width,
      )}
      role="dialog"
      aria-modal="true"
      aria-label={title}
      tabindex="-1"
    >
      <header class="flex shrink-0 items-start justify-between gap-3 border-b border-line px-5 py-4">
        <div class="min-w-0">
          {#if title}
            <h2 class="font-display text-base font-semibold tracking-tight text-fg">{title}</h2>
          {/if}
          {#if description}
            <p class="mt-0.5 text-xs text-muted">{description}</p>
          {/if}
        </div>
        <button type="button" class="btn btn-ghost btn-icon btn-sm shrink-0" aria-label="Close drawer" onclick={close}>
          <X class="size-4" />
        </button>
      </header>
      <div class="min-h-0 flex-1 overflow-y-auto px-5 py-4">{@render children?.()}</div>
      {#if footer}
        <footer class="flex shrink-0 flex-wrap items-center justify-end gap-2 border-t border-line px-5 py-3">
          {@render footer()}
        </footer>
      {/if}
    </div>
  </div>
{/if}
