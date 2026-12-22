<script lang="ts">
  import { X } from "@lucide/svelte";
  import { focusTrap } from "$lib/focus-trap";
  import { cn } from "$lib/utils";

  let {
    open = $bindable(false),
    title = "",
    description = "",
    size = "md",
    children,
    footer,
    onClose,
  }: {
    open?: boolean;
    title?: string;
    description?: string;
    size?: "sm" | "md" | "lg";
    children?: any;
    footer?: any;
    onClose?: () => void;
  } = $props();

  const sizeClass: Record<string, string> = {
    sm: "max-w-sm",
    md: "max-w-lg",
    lg: "max-w-3xl",
  };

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
    class="fixed inset-0 z-[70] flex items-center justify-center overflow-y-auto bg-[var(--scrim)] px-4 py-6 backdrop-blur-md animate-fade"
    role="presentation"
    onclick={(e) => {
      if (e.target === e.currentTarget) close();
    }}
  >
    <div
      {@attach focusTrap}
      class={cn("app-card my-auto w-full p-5 shadow-2xl animate-fade", sizeClass[size])}
      role="dialog"
      aria-modal="true"
      aria-label={title}
      tabindex="-1"
    >
      <div class="mb-4 flex items-start justify-between gap-3 border-b border-line pb-3.5">
        <div class="min-w-0">
          {#if title}
            <h2 class="font-display text-base font-semibold tracking-tight text-fg">{title}</h2>
          {/if}
          {#if description}
            <p class="mt-1 text-xs leading-relaxed text-muted">{description}</p>
          {/if}
        </div>
        <button
          type="button"
          class="btn btn-ghost btn-icon btn-sm shrink-0 rounded-full"
          aria-label="Close dialog"
          onclick={close}
        >
          <X class="size-4" />
        </button>
      </div>
      <div class="min-w-0">{@render children?.()}</div>
      {#if footer}
        <div class="mt-5 flex flex-wrap items-center justify-end gap-2 border-t border-line pt-4">
          {@render footer()}
        </div>
      {/if}
    </div>
  </div>
{/if}
