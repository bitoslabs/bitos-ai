<script lang="ts">
  import {
    FileText,
    Globe,
    Image as ImageIcon,
    LayoutTemplate,
    Mic,
    Paperclip,
    Pencil,
    Send,
    SlidersHorizontal,
    Square,
    X,
  } from "@lucide/svelte";
  import { onMount } from "svelte";
  import type { ChatAttachment } from "$lib/types";
  import { cn, formatBytes, uid } from "$lib/utils";
  import { ui } from "$state/ui.svelte";

  let {
    input = $bindable(""),
    attachments = $bindable([]),
    webSearch = $bindable(false),
    streaming = false,
    systemActive = false,
    placeholder = "Ask the model…",
    modelLabel = "default",
    temperature = 0.7,
    topP = 0.9,
    maxTokens = 512,
    focusRequest = 0,
    onsend,
    onstop,
    onsampling,
    onsystem,
  }: {
    input?: string;
    attachments?: ChatAttachment[];
    webSearch?: boolean;
    streaming?: boolean;
    systemActive?: boolean;
    placeholder?: string;
    modelLabel?: string;
    temperature?: number;
    topP?: number;
    maxTokens?: number;
    focusRequest?: number;
    onsend?: () => void;
    onstop?: () => void;
    onsampling?: () => void;
    onsystem?: () => void;
  } = $props();

  const MAX_ATTACHMENTS = 4;
  const MAX_IMAGE_BYTES = 5 * 1024 * 1024;
  const MAX_TEXT_BYTES = 512 * 1024;
  const MAX_TEXT_CHARS = 16_000;

  const templates = [
    {
      title: "Explain code",
      desc: "Walk through a snippet step by step",
      prompt: "Explain this code step by step:\n\n```\n\n```",
    },
    {
      title: "Summarize text",
      desc: "Condense into key bullet points",
      prompt: "Summarize the following text in 5 concise bullet points:\n\n",
    },
    {
      title: "Translate Lao / Thai",
      desc: "Translate and explain key terms",
      prompt: "Translate the following text to Lao and explain key terms:\n\n",
    },
    {
      title: "Debug error",
      desc: "Diagnose a stack trace or error",
      prompt: "Diagnose this error and suggest a fix:\n\n",
    },
    {
      title: "NIP-90 DVM flow",
      desc: "Explain a Nostr job lifecycle",
      prompt: "Explain how a Nostr NIP-90 DVM job flows through kind 5050, 7000 and 6050.",
    },
  ];

  let textareaEl: HTMLTextAreaElement | undefined = $state();
  let fileInputEl: HTMLInputElement | undefined = $state();
  let imageInputEl: HTMLInputElement | undefined = $state();
  let templatesOpen = $state(false);
  let dragOver = $state(false);
  let listening = $state(false);
  let voiceAvailable = $state(false);
  let voiceLang = $state<"en-US" | "lo-LA" | "th-TH">("en-US");
  let recognition: SpeechLike | null = null;

  const voiceLangs: Array<{ code: "en-US" | "lo-LA" | "th-TH"; label: string }> = [
    { code: "en-US", label: "EN" },
    { code: "lo-LA", label: "LO" },
    { code: "th-TH", label: "TH" },
  ];

  function cycleVoiceLang(): void {
    const idx = voiceLangs.findIndex((item) => item.code === voiceLang);
    voiceLang = voiceLangs[(idx + 1) % voiceLangs.length].code;
    ui.toast(`Voice language: ${voiceLang}`, { tone: "info", dedupeKey: "voice-lang" });
  }

  interface SpeechLike {
    continuous: boolean;
    interimResults: boolean;
    lang: string;
    onresult: (event: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void;
    onend: () => void;
    onerror: () => void;
    start(): void;
    stop(): void;
  }

  onMount(() => {
    const w = window as unknown as {
      SpeechRecognition?: new () => SpeechLike;
      webkitSpeechRecognition?: new () => SpeechLike;
    };
    const Ctor = w.SpeechRecognition ?? w.webkitSpeechRecognition;
    voiceAvailable = Boolean(Ctor);
    return () => {
      try {
        recognition?.stop();
      } catch {
        // ignore
      }
    };
  });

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
    if (event.key === "Escape") templatesOpen = false;
  }

  function readAsImage(file: File): Promise<ChatAttachment | null> {
    if (file.size > MAX_IMAGE_BYTES) {
      ui.toast("Image too large", {
        tone: "warning",
        description: `${file.name} is ${formatBytes(file.size)} (max 5 MB).`,
        dedupeKey: "att-size",
      });
      return Promise.resolve(null);
    }
    return new Promise((resolve) => {
      const reader = new FileReader();
      reader.onload = () =>
        resolve({
          id: uid("att"),
          name: file.name || "image",
          type: file.type || "image/png",
          size: file.size,
          kind: "image",
          dataUrl: String(reader.result ?? ""),
        });
      reader.onerror = () => resolve(null);
      reader.readAsDataURL(file);
    });
  }

  function readAsText(file: File): Promise<ChatAttachment | null> {
    const textLike =
      file.type.startsWith("text/") ||
      /\.(md|txt|json|csv|log|js|ts|rs|py|toml|ya?ml|html?|css|sql|sh)$/i.test(file.name);
    if (!textLike) {
      ui.toast("Unsupported file", {
        tone: "warning",
        description: `${file.name}: attach images, text or code files.`,
        dedupeKey: "att-type",
      });
      return Promise.resolve(null);
    }
    if (file.size > MAX_TEXT_BYTES) {
      ui.toast("Text file too large", {
        tone: "warning",
        description: `${file.name} is ${formatBytes(file.size)} (max 512 KB).`,
        dedupeKey: "att-size",
      });
      return Promise.resolve(null);
    }
    return new Promise((resolve) => {
      const reader = new FileReader();
      reader.onload = () => {
        const raw = String(reader.result ?? "");
        const truncated = raw.length > MAX_TEXT_CHARS;
        resolve({
          id: uid("att"),
          name: file.name || "file.txt",
          type: file.type || "text/plain",
          size: file.size,
          kind: "text",
          text: truncated ? `${raw.slice(0, MAX_TEXT_CHARS)}\n\n…[truncated]` : raw,
        });
      };
      reader.onerror = () => resolve(null);
      reader.readAsText(file);
    });
  }

  async function addFiles(list: FileList | File[] | null | undefined): Promise<void> {
    if (!list || list.length === 0) return;
    const files = Array.from(list);
    const room = MAX_ATTACHMENTS - attachments.length;
    if (room <= 0) {
      ui.toast("Attachment limit reached", {
        tone: "warning",
        description: `Up to ${MAX_ATTACHMENTS} files per message.`,
        dedupeKey: "att-limit",
      });
      return;
    }
    const selected = files.slice(0, room);
    if (files.length > room) {
      ui.toast("Some files skipped", {
        tone: "warning",
        description: `Only ${room} more attachment(s) allowed.`,
        dedupeKey: "att-limit",
      });
    }
    const items = await Promise.all(
      selected.map((file) =>
        file.type.startsWith("image/") ? readAsImage(file) : readAsText(file),
      ),
    );
    const valid = items.filter((item): item is ChatAttachment => Boolean(item));
    if (valid.length > 0) attachments = [...attachments, ...valid];
  }

  function onFileChange(event: Event): void {
    const target = event.currentTarget as HTMLInputElement;
    void addFiles(target.files).then(() => {
      target.value = "";
    });
  }

  function removeAttachment(id: string): void {
    attachments = attachments.filter((item) => item.id !== id);
  }

  function useTemplate(prompt: string): void {
    input = prompt;
    templatesOpen = false;
    focusRequest += 1;
  }

  function toggleVoice(): void {
    if (!voiceAvailable) {
      ui.toast("Voice input unavailable", { tone: "info", description: "SpeechRecognition is not supported in this browser." });
      return;
    }
    const w = window as unknown as {
      SpeechRecognition?: new () => SpeechLike;
      webkitSpeechRecognition?: new () => SpeechLike;
    };
    const Ctor = w.SpeechRecognition ?? w.webkitSpeechRecognition;
    if (!Ctor) return;
    if (listening) {
      recognition?.stop();
      listening = false;
      return;
    }
    const rec = new Ctor();
    rec.continuous = false;
    rec.interimResults = false;
    rec.lang = voiceLang;
    rec.onresult = (event) => {
      const text = event.results[event.results.length - 1]?.[0]?.transcript?.trim() ?? "";
      if (text) input = input.trim() ? `${input.trim()} ${text}` : text;
    };
    rec.onend = () => {
      listening = false;
    };
    rec.onerror = () => {
      listening = false;
    };
    recognition = rec;
    listening = true;
    try {
      rec.start();
    } catch {
      listening = false;
    }
  }

  const canSend = $derived(input.trim().length > 0 || attachments.length > 0);

  const toolBtn =
    "inline-flex items-center gap-1.5 rounded-lg px-2 py-1.5 text-[11.5px] font-medium text-muted transition hover:bg-surface-2 hover:text-fg disabled:cursor-not-allowed disabled:opacity-45";
</script>

<svelte:window
  onclick={(event) => {
    if (!templatesOpen) return;
    const target = event.target;
    if (target instanceof Element && target.closest("[data-templates-popover]")) return;
    templatesOpen = false;
  }}
  onkeydown={(event) => {
    if (event.key === "Escape") templatesOpen = false;
  }}
/>

<form
  class={cn(
    "sticky bottom-0 z-10 shrink-0 border-t px-3.5 pb-3 pt-2 backdrop-blur-md sm:px-4",
    dragOver
      ? "border-[var(--accent-border)] bg-accent-soft/60"
      : "border-line bg-panel/95",
  )}
  onsubmit={(event) => {
    event.preventDefault();
    onsend?.();
  }}
  ondragover={(event) => {
    event.preventDefault();
    dragOver = true;
  }}
  ondragleave={(event) => {
    if (event.currentTarget === event.target) dragOver = false;
  }}
  ondrop={(event) => {
    event.preventDefault();
    dragOver = false;
    void addFiles(event.dataTransfer?.files);
  }}
>
  <div
    class="mx-auto w-full max-w-[820px] rounded-2xl border border-[var(--border-bright)] bg-[var(--panel-strong)] p-1.5 shadow-sm transition-colors focus-within:border-[var(--accent-border)]"
  >
    {#if attachments.length > 0}
      <div class="flex flex-wrap items-center gap-2 px-1.5 pb-1.5 pt-1" aria-label="Attachments">
        {#each attachments as att (att.id)}
          {#if att.kind === "image" && att.dataUrl}
            <div class="relative">
              <img
                src={att.dataUrl}
                alt={att.name}
                class="size-16 rounded-[var(--radius-widget-sm)] border border-line object-cover"
              />
              <button
                type="button"
                class="absolute -right-1.5 -top-1.5 grid size-5 place-items-center rounded-full border border-line bg-panel text-muted shadow transition hover:text-[var(--err)]"
                aria-label={`Remove ${att.name}`}
                title={`Remove ${att.name}`}
                onclick={() => removeAttachment(att.id)}
              >
                <X class="size-3" />
              </button>
            </div>
          {:else}
            <span class="inline-flex max-w-[240px] items-center gap-2 rounded-[var(--radius-widget-sm)] border border-line bg-surface px-2.5 py-1.5 text-[11px] text-toned">
              <FileText class="size-3.5 shrink-0 text-accent" />
              <span class="min-w-0">
                <span class="block max-w-[160px] truncate font-medium">{att.name}</span>
                <span class="block text-[10px] text-muted-2">{formatBytes(att.size)} · text context</span>
              </span>
              <button
                type="button"
                class="btn btn-ghost btn-icon btn-sm !size-5 shrink-0"
                aria-label={`Remove ${att.name}`}
                onclick={() => removeAttachment(att.id)}
              >
                <X class="size-3" />
              </button>
            </span>
          {/if}
        {/each}
      </div>
    {/if}

    <textarea
      bind:this={textareaEl}
      class="block max-h-44 w-full resize-none bg-transparent px-2.5 py-2 text-[13.5px] leading-relaxed text-fg outline-none placeholder:text-muted-2"
      rows="1"
      {placeholder}
      aria-label="Message input"
      bind:value={input}
      onkeydown={onKeydown}
      oninput={autosize}
      onpaste={(event) => {
        const files = event.clipboardData?.files;
        if (files && files.length > 0) {
          event.preventDefault();
          void addFiles(files);
        }
      }}
    ></textarea>

    <div class="flex items-center justify-between gap-2 px-1 pb-0.5 pt-1">
      <div class="flex min-w-0 flex-1 items-center gap-0.5 overflow-x-auto">
        <input
          bind:this={imageInputEl}
          type="file"
          accept="image/*"
          multiple
          class="hidden"
          onchange={onFileChange}
        />
        <input
          bind:this={fileInputEl}
          type="file"
          accept="image/*,text/*,.md,.json,.csv,.log,.js,.ts,.rs,.py,.toml,.yaml,.yml,.html,.css,.sql,.sh"
          multiple
          class="hidden"
          onchange={onFileChange}
        />

        <button
          type="button"
          class={cn(toolBtn, "shrink-0")}
          title="Attach file or image"
          aria-label="Attach file or image"
          onclick={() => fileInputEl?.click()}
        >
          <Paperclip class="size-3.5" />
        </button>
        <button
          type="button"
          class={cn(toolBtn, "shrink-0")}
          title="Attach image (vision)"
          aria-label="Attach image"
          onclick={() => imageInputEl?.click()}
        >
          <ImageIcon class="size-3.5" />
        </button>

        <div class="relative shrink-0">
          <button
            type="button"
            class={cn(toolBtn, templatesOpen && "bg-accent-soft text-accent")}
            title="Prompt templates"
            aria-label="Prompt templates"
            aria-expanded={templatesOpen}
            onclick={(event) => {
              event.stopPropagation();
              templatesOpen = !templatesOpen;
            }}
          >
            <LayoutTemplate class="size-3.5" />
            <span class="hidden xl:inline">Templates</span>
          </button>
          {#if templatesOpen}
            <div
              class="app-card absolute bottom-[calc(100%+10px)] left-0 z-30 w-[300px] max-w-[calc(100vw-2rem)] overflow-hidden p-1.5 shadow-2xl"
              data-templates-popover
              aria-label="Prompt templates"
            >
              <p class="dash-eyebrow px-2.5 pb-1.5 pt-1">Quick templates</p>
              {#each templates as template (template.title)}
                <button
                  type="button"
                  class="block w-full rounded-[var(--radius-widget-sm)] px-2.5 py-2 text-left transition hover:bg-surface-2"
                  onclick={() => useTemplate(template.prompt)}
                >
                  <span class="block text-xs font-semibold text-fg">{template.title}</span>
                  <span class="mt-0.5 block text-[10.5px] text-muted-2">{template.desc}</span>
                </button>
              {/each}
            </div>
          {/if}
        </div>

        <button
          type="button"
          class={cn(toolBtn, "shrink-0", webSearch && "bg-accent-soft text-accent hover:text-accent")}
          title="Web search (Wikipedia + DuckDuckGo context)"
          aria-label="Toggle web search"
          aria-pressed={webSearch}
          onclick={() => (webSearch = !webSearch)}
        >
          <Globe class="size-3.5" />
          <span class="hidden xl:inline">Web</span>
        </button>

        <button
          type="button"
          class={cn(toolBtn, "shrink-0", systemActive && "text-accent")}
          title="System prompt"
          aria-label="System prompt"
          onclick={() => onsystem?.()}
        >
          <Pencil class="size-3.5" />
          <span class="hidden xl:inline">System</span>
          {#if systemActive}
            <span class="inline-block size-1.5 rounded-full bg-accent"></span>
          {/if}
        </button>

        {#if voiceAvailable}
          <button
            type="button"
            class={cn(toolBtn, "shrink-0", listening && "bg-err-soft text-[var(--err)]")}
            title={listening ? `Stop voice input (${voiceLang})` : `Voice input (${voiceLang})`}
            aria-label={listening ? "Stop voice input" : "Voice input"}
            aria-pressed={listening}
            onclick={toggleVoice}
          >
            <Mic class="size-3.5" />
          </button>
          <button
            type="button"
            class="shrink-0 rounded px-1 py-0.5 font-mono text-[10px] font-semibold text-muted-2 transition hover:bg-surface-2 hover:text-fg"
            title="Switch voice language (EN / LO / TH)"
            aria-label="Switch voice language"
            onclick={cycleVoiceLang}
          >
            {voiceLangs.find((item) => item.code === voiceLang)?.label ?? "EN"}
          </button>
        {/if}

        <span class="mx-1 hidden h-4 w-px shrink-0 bg-line sm:inline-block" aria-hidden="true"></span>

        <button
          type="button"
          class={cn(toolBtn, "shrink-0")}
          title={`Sampling: temp ${temperature.toFixed(1)}, top_p ${topP.toFixed(2)}, max ${maxTokens}`}
          onclick={() => onsampling?.()}
        >
          <SlidersHorizontal class="size-3.5" />
          <span class="hidden font-mono text-[10.5px] tabular sm:inline">
            {temperature.toFixed(1)} · {maxTokens}
          </span>
        </button>
        <span
          class="hidden max-w-[120px] shrink-0 truncate rounded-md bg-surface px-1.5 py-0.5 font-mono text-[10px] text-toned md:inline-block"
        >
          {modelLabel}
        </span>
      </div>

      <div class="flex shrink-0 items-center gap-2">
        {#if streaming}
          <button
            type="button"
            class="grid size-[34px] shrink-0 place-items-center rounded-[10px] bg-[var(--err)] text-white shadow-sm transition hover:brightness-110 active:scale-95"
            aria-label="Stop generation"
            title="Stop generation"
            onclick={() => onstop?.()}
          >
            <Square class="size-3.5" fill="currentColor" />
          </button>
        {:else}
          <button
            type="submit"
            style="background: var(--gradient-brand);"
            class="grid size-[34px] shrink-0 place-items-center rounded-[10px] text-white shadow-[0_2px_10px_var(--accent-glow)] transition hover:brightness-110 active:scale-95 disabled:cursor-not-allowed disabled:opacity-40 disabled:shadow-none"
            aria-label="Send"
            title="Send (Enter)"
            disabled={!canSend}
          >
            <Send class="size-3.5" />
          </button>
        {/if}
      </div>
    </div>
  </div>
  <div class="mx-auto mt-1.5 flex max-w-[820px] items-center justify-between px-1 text-[10px] text-muted-2">
    <span class="tabular">
      {#if dragOver}
        <span class="font-medium text-accent">Drop files to attach (images or text/code)</span>
      {:else}
        temp {temperature.toFixed(1)} · top_p {topP.toFixed(2)} · max {maxTokens}
      {/if}
    </span>
    <span class="hidden font-mono sm:inline">Enter to send · Shift+Enter newline</span>
  </div>
</form>
