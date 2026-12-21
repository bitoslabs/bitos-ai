<script lang="ts">
  import { Check, Copy } from "@lucide/svelte";
  import { copyText } from "$lib/utils";
  import { ui } from "$state/ui.svelte";

  let {
    value,
    label = "",
    mono = true,
    truncate = false,
    class: className = "",
  }: {
    value: string;
    label?: string;
    mono?: boolean;
    truncate?: boolean;
    class?: string;
  } = $props();

  let copied = $state(false);
  let timer: ReturnType<typeof setTimeout> | null = null;

  async function copy(): Promise<void> {
    const ok = await copyText(value);
    if (!ok) {
      ui.toast("Copy failed", { tone: "error" });
      return;
    }
    copied = true;
    ui.toast("Copied to clipboard", { tone: "success", dedupeKey: "copy-toast" });
    if (timer) clearTimeout(timer);
    timer = setTimeout(() => {
      copied = false;
    }, 1600);
  }
</script>

<div class={className}>
  {#if label}
    <div class="mb-1 text-[11px] font-medium text-muted">{label}</div>
  {/if}
  <div class="flex items-center gap-1.5 rounded-[var(--radius-control)] border border-line bg-surface px-2.5 py-1.5">
    <span
      class={cnCode(mono, truncate)}
      title={value}
    >{value}</span>
    <button
      type="button"
      class="btn btn-ghost btn-icon btn-sm shrink-0"
      aria-label="Copy to clipboard"
      onclick={copy}
    >
      {#if copied}
        <Check class="size-3.5 text-[var(--ok)]" />
      {:else}
        <Copy class="size-3.5" />
      {/if}
    </button>
  </div>
</div>

<script lang="ts" module>
  import { cn } from "$lib/utils";

  function cnCode(mono: boolean, truncate: boolean): string {
    return cn(
      "min-w-0 flex-1 text-[11.5px] leading-relaxed text-toned",
      mono && "font-mono",
      truncate ? "truncate" : "break-all",
    );
  }
</script>
