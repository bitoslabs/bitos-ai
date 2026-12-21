<script lang="ts">
  import { Cpu, Globe, Sparkles } from "@lucide/svelte";
  import type { ChatMessage } from "$lib/types";
  import { ui } from "$state/ui.svelte";
  import ChatMessageBubble from "./ChatMessageBubble.svelte";

  let {
    messages,
    streaming,
    suggestions,
    onpick,
  }: {
    messages: ChatMessage[];
    streaming: boolean;
    suggestions: string[];
    onpick: (text: string) => void;
  } = $props();

  let container: HTMLDivElement | undefined = $state();

  const starterMeta = [
    { hint: "Protocol & architecture" },
    { hint: "Model formats & quantization" },
    { hint: "ລາວ · ສອບຖາມເປັນພາສາລາວ" },
    { hint: "General question" },
  ];

  $effect(() => {
    const last = messages[messages.length - 1];
    void last?.content;
    void messages.length;
    if (container) container.scrollTop = container.scrollHeight;
  });
</script>

<div
  bind:this={container}
  class="min-h-0 flex-1 overflow-y-auto px-3.5 py-4 sm:px-5"
  aria-live="polite"
  aria-label="Chat messages"
>
  {#if messages.length === 0}
    <div class="mx-auto flex w-full max-w-[760px] flex-col items-center px-1 py-6 text-center">
      <img
        src={ui.resolvedTheme === "dark"
          ? "/static/bitos-logo-animated-dark.svg"
          : "/static/bitos-logo-animated.svg"}
        alt=""
        class="mb-3 h-14 w-auto max-w-[84px] object-contain drop-shadow-[0_0_28px_var(--accent-soft)]"
        aria-hidden="true"
      />
      <h2 class="font-display text-xl font-semibold tracking-[-0.02em] text-fg sm:text-2xl">
        How can I help you today?
      </h2>
      <p class="mt-2 max-w-md text-[12.5px] leading-relaxed text-muted">
        Route a prompt to your local endpoint, a marketplace node, or a Nostr NIP-90 DVM with
        NIP-44 E2EE. Replies stream as safe Markdown with latency, token and cost badges.
      </p>
      <div class="mt-6 grid w-full grid-cols-1 gap-2.5 text-left sm:grid-cols-2">
        {#each suggestions as suggestion, index (suggestion)}
          {#if starterMeta[index % starterMeta.length]}
            <button
              type="button"
              class="group flex items-start gap-3 rounded-[var(--radius-card)] border border-line bg-panel px-3.5 py-3 text-left transition hover:border-[var(--accent-border)] hover:bg-surface-2 active:scale-[0.99]"
              onclick={() => onpick(suggestion)}
            >
              <span class="icon-box size-7 shrink-0 bg-surface text-accent">
                {#if index % 3 === 0}
                  <Sparkles class="size-3.5" />
                {:else if index % 3 === 1}
                  <Cpu class="size-3.5" />
                {:else}
                  <Globe class="size-3.5" />
                {/if}
              </span>
              <span class="min-w-0">
                <span class="block text-[12.5px] font-semibold leading-snug text-fg">{suggestion}</span>
                <span class="mt-1 block text-[10.5px] text-muted-2">
                  {starterMeta[index % starterMeta.length].hint}
                </span>
              </span>
            </button>
          {:else}
            <button
              type="button"
              class="rounded-[var(--radius-card)] border border-line bg-panel px-3.5 py-3 text-left text-[12.5px] text-fg transition hover:border-[var(--accent-border)]"
              onclick={() => onpick(suggestion)}
            >
              {suggestion}
            </button>
          {/if}
        {/each}
      </div>
    </div>
  {:else}
    <div class="mx-auto flex w-full max-w-[820px] flex-col gap-5">
      {#each messages as message, index (index)}
        <ChatMessageBubble
          {message}
          streaming={streaming && index === messages.length - 1 && message.role === "assistant"}
        />
      {/each}
    </div>
  {/if}
</div>
