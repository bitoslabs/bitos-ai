<script lang="ts">
  import { Check, Copy } from "@lucide/svelte";
  import { copyText } from "$lib/utils";

  let {
    code,
    language = "",
    filename = "",
    maxHeight = "360px",
    copyable = true,
  }: {
    code: string;
    language?: string;
    filename?: string;
    maxHeight?: string;
    copyable?: boolean;
  } = $props();

  let copied = $state(false);
  const resolvedMaxHeight = $derived(/^\d+$/.test(maxHeight.trim()) ? `${maxHeight.trim()}px` : maxHeight);

  async function copy(): Promise<void> {
    const ok = await copyText(code);
    if (ok) {
      copied = true;
      setTimeout(() => {
        copied = false;
      }, 1600);
    }
  }
</script>

<div class="overflow-hidden rounded-[var(--radius-widget)] border border-[var(--code-border)] bg-[var(--code-bg)]">
  {#if filename || language || copyable}
    <div class="flex items-center justify-between gap-2 border-b border-[var(--code-border)] bg-[color-mix(in_srgb,var(--fg)_8%,transparent)] px-3 py-1.5">
      <span class="truncate font-mono text-[10.5px] text-muted">{filename || language || "code"}</span>
      {#if copyable}
        <button
          type="button"
          class="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10.5px] font-medium text-[var(--code-text)] opacity-70 transition hover:opacity-100"
          onclick={copy}
          aria-label="Copy code"
        >
          {#if copied}
            <Check class="size-3" />
            Copied
          {:else}
            <Copy class="size-3" />
            Copy
          {/if}
        </button>
      {/if}
    </div>
  {/if}
  <pre class="overflow-auto p-3.5 font-mono text-[11.5px] leading-relaxed text-[var(--code-text)]" style:max-height={resolvedMaxHeight}><code>{code}</code></pre>
</div>
