<script lang="ts">
  import { Send, SlidersHorizontal, Square } from "@lucide/svelte";

  let {
    input = $bindable(""),
    streaming = false,
    placeholder = "Ask the model…",
    modelLabel = "default",
    temperature = 0.7,
    topP = 0.9,
    maxTokens = 512,
    focusRequest = 0,
    onsend,
    onstop,
    onsampling,
  }: {
    input?: string;
    streaming?: boolean;
    placeholder?: string;
    modelLabel?: string;
    temperature?: number;
    topP?: number;
    maxTokens?: number;
    focusRequest?: number;
    onsend?: () => void;
    onstop?: () => void;
    onsampling?: () => void;
  } = $props();

  let textareaEl: HTMLTextAreaElement | undefined = $state();

  function autosize(): void {
    if (!textareaEl) return;
    textareaEl.style.height = "auto";
    textareaEl.style.height = `${Math.min(176, Math.max(44, textareaEl.scrollHeight))}px`;
  }

  $effect(() => {
    void input;
    autosize();
  });

  $effect(() => {
    if (focusRequest > 0) {
      textareaEl?.focus();
      autosize();
    }
  });

  function onKeydown(event: KeyboardEvent): void {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      onsend?.();
    }
  }
</script>

<form
  class="sticky bottom-0 z-10 shrink-0 border-t border-line bg-panel/95 px-3.5 pb-3 pt-2 backdrop-blur-md sm:px-4"
  onsubmit={(event) => {
    event.preventDefault();
    onsend?.();
  }}
>
  <div
    class="mx-auto w-full max-w-[820px] rounded-2xl border border-[var(--border-bright)] bg-[var(--panel-strong)] p-1.5 shadow-sm transition-colors focus-within:border-[var(--accent-border)]"
  >
    <textarea
      bind:this={textareaEl}
      class="block max-h-44 w-full resize-none bg-transparent px-2.5 py-2 text-[13.5px] leading-relaxed text-fg outline-none placeholder:text-muted-2"
      rows="1"
      {placeholder}
      aria-label="Message input"
      bind:value={input}
      onkeydown={onKeydown}
      oninput={autosize}
    ></textarea>

    <div class="flex items-center justify-between gap-2 px-1 pb-0.5 pt-1">
      <div class="flex min-w-0 items-center gap-1">
        <button
          type="button"
          class="inline-flex items-center gap-1.5 rounded-lg px-2 py-1.5 text-[11.5px] font-medium text-muted transition hover:bg-surface-2 hover:text-fg"
          title="Sampling parameters"
          onclick={() => onsampling?.()}
        >
          <SlidersHorizontal class="size-3.5" />
          Sampling
        </button>
        <span class="hidden max-w-[150px] truncate rounded-lg bg-surface px-2 py-1 font-mono text-[10.5px] text-toned sm:inline-block">
          {modelLabel}
        </span>
        <span class="hidden text-[10px] text-muted-2 tabular md:inline">
          temp {temperature.toFixed(1)} · top_p {topP.toFixed(2)} · max {maxTokens}
        </span>
      </div>

      <div class="flex shrink-0 items-center gap-2">
        <span class="hidden font-mono text-[9.5px] text-muted-2 xl:inline">
          Enter to send · Shift+Enter newline
        </span>
        {#if streaming}
          <button
            type="button"
            class="grid size-[34px] shrink-0 place-items-center rounded-[10px] bg-[var(--gradient-danger)] text-white shadow-sm transition hover:brightness-110 active:scale-95"
            aria-label="Stop generation"
            title="Stop generation"
            onclick={() => onstop?.()}
          >
            <Square class="size-3.5" fill="currentColor" />
          </button>
        {:else}
          <button
            type="submit"
            class="grid size-[34px] shrink-0 place-items-center rounded-[10px] bg-[var(--gradient-brand)] text-white shadow-[0_0_16px_var(--accent-glow)] transition hover:brightness-110 active:scale-95 disabled:cursor-not-allowed disabled:opacity-45 disabled:shadow-none"
            aria-label="Send"
            title="Send (Enter)"
            disabled={input.trim().length === 0}
          >
            <Send class="size-3.5" />
          </button>
        {/if}
      </div>
    </div>
  </div>
</form>
