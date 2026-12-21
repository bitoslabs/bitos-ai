<script lang="ts">
  import { cn } from "$lib/utils";

  let {
    tone = "default",
    class: className = "",
    children,
  }: {
    tone?: "default" | "ok" | "warn" | "err" | "accent" | "info" | "muted";
    class?: string;
    children?: any;
  } = $props();

  const toneClass: Record<string, string> = {
    default: "",
    ok: "badge-ok",
    warn: "badge-warn",
    err: "badge-err",
    accent: "badge-accent",
    info: "badge-info",
    muted: "badge-muted",
  };
</script>

<span class={cn("badge", toneClass[tone], className)}>{@render children?.()}</span>
