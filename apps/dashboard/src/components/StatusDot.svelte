<script lang="ts">
  import { cn } from "$lib/utils";

  let {
    state = "offline",
    pulse = false,
    label = "",
    class: className = "",
  }: {
    state?: "online" | "connected" | "ok" | "busy" | "warn" | "paused" | "offline" | "error" | "connecting";
    pulse?: boolean;
    label?: string;
    class?: string;
  } = $props();

  const colorFor: Record<string, string> = {
    online: "var(--ok)",
    connected: "var(--ok)",
    ok: "var(--ok)",
    busy: "var(--warn)",
    warn: "var(--warn)",
    paused: "var(--warn)",
    connecting: "var(--info)",
    offline: "var(--muted-2)",
    error: "var(--err)",
  };
</script>

<span class={cn("inline-flex items-center gap-1.5", className)} title={label || state}>
  <span
    class={cn("inline-block size-2 rounded-full", (pulse || state === "connecting") && "pulse-dot")}
    style:background={colorFor[state] ?? "var(--muted-2)"}
  ></span>
  {#if label}
    <span class="text-[11px] font-medium text-muted">{label}</span>
  {/if}
</span>
