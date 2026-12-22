<script lang="ts">
  import { cn } from "$lib/utils";

  let {
    variant = "outline",
    size = "md",
    type = "button",
    loading = false,
    disabled = false,
    icon: Icon = undefined,
    onclick,
    class: className = "",
    children,
    title,
    ariaLabel,
  }: {
    variant?: "primary" | "outline" | "ghost" | "danger";
    size?: "sm" | "md";
    type?: "button" | "submit" | "reset";
    loading?: boolean;
    disabled?: boolean;
    icon?: any;
    onclick?: (event: MouseEvent) => void;
    class?: string;
    children?: any;
    title?: string;
    ariaLabel?: string;
  } = $props();

  const variantClass: Record<string, string> = {
    primary: "btn-primary",
    outline: "btn-outline",
    ghost: "btn-ghost",
    danger: "btn-danger",
  };
</script>

<button
  {type}
  {title}
  aria-label={ariaLabel}
  class={cn("btn", variantClass[variant], size === "sm" && "btn-sm", className)}
  disabled={disabled || loading}
  onclick={(event) => onclick?.(event)}
>
  {#if loading}
    <svg class="size-3.5 animate-spin" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <circle cx="12" cy="12" r="9" stroke="currentColor" stroke-width="3" opacity="0.25" />
      <path d="M21 12a9 9 0 0 0-9-9" stroke="currentColor" stroke-width="3" stroke-linecap="round" />
    </svg>
  {:else if Icon}
    <Icon class="size-3.5 shrink-0" />
  {/if}
  {@render children?.()}
</button>
