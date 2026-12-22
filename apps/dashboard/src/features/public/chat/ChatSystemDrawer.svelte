<script lang="ts">
  import Button from "$components/Button.svelte";
  import Drawer from "$components/Drawer.svelte";

  let {
    open = $bindable(false),
    systemPrompt = $bindable(""),
    onreset,
  }: {
    open?: boolean;
    systemPrompt?: string;
    onreset?: () => void;
  } = $props();

  const presets = [
    {
      label: "BitOS Seed (Lao)",
      value: "You are BitOS Seed, a helpful local-first AI assistant from BitOS Intelligence.",
    },
    {
      label: "Concise",
      value: "You are a concise, accurate assistant. Prefer short paragraphs and bullets.",
    },
    {
      label: "Code helper",
      value:
        "You are a senior Rust engineer. Explain trade-offs briefly, include clean runnable examples and edge cases.",
    },
    {
      label: "Lao translator",
      value:
        "You translate between Lao, Thai and English. Preserve meaning, explain idioms briefly, and keep formatting.",
    },
  ];
</script>

<Drawer
  bind:open
  title="System prompt"
  description="Prepended as a system message to every request in this session."
  width="max-w-md"
>
  {#snippet footer()}
    <Button variant="ghost" onclick={() => onreset?.()}>Clear</Button>
    <Button variant="primary" onclick={() => (open = false)}>Done</Button>
  {/snippet}

  <div class="space-y-4">
    <div>
      <div class="mb-1.5 flex flex-wrap items-center gap-1.5">
        <span class="dash-eyebrow">Presets</span>
        {#each presets as preset (preset.label)}
          <button
            type="button"
            class="badge transition hover:border-[var(--accent-border)] hover:text-accent"
            onclick={() => (systemPrompt = preset.value)}
          >
            {preset.label}
          </button>
        {/each}
      </div>
      <label for="chat-system-prompt" class="text-xs font-semibold text-fg">Custom instructions</label>
      <textarea
        id="chat-system-prompt"
        class="input mt-1.5 !h-auto min-h-[160px] resize-y py-2 font-mono text-[12px] leading-relaxed"
        placeholder="You are a helpful assistant…"
        bind:value={systemPrompt}
      ></textarea>
      <p class="mt-1.5 text-[10.5px] leading-relaxed text-muted-2">
        Kept in memory only for this session — never persisted to localStorage or logged. Leave empty
        to send no system message.
      </p>
    </div>
    <div class="rounded-[var(--radius-widget)] border border-line bg-surface p-3 text-[11px] leading-relaxed text-muted">
      The system prompt is sent as the first <code class="font-mono">role: "system"</code> message.
      When Web search is enabled, retrieved context is appended after it with numbered sources.
    </div>
  </div>
</Drawer>
