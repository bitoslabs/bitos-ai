<script lang="ts">
  import {
    Bot,
    Check,
    CircleExclamationPoint,
    Clock,
    Copy,
    FileText,
    Globe,
    Lock,
    Pencil,
    RotateCcw,
    Trash2,
    User,
    Zap,
  } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import Markdown from "$components/Markdown.svelte";
  import type { ChatMessage } from "$lib/types";
  import { cn, copyText, formatBytes, formatNumber, formatSats } from "$lib/utils";
  import { ui } from "$state/ui.svelte";

  let {
    message,
    streaming = false,
    canAct = false,
    onregenerate,
    onedit,
    ondelete,
  }: {
    message: ChatMessage;
    streaming?: boolean;
    canAct?: boolean;
    onregenerate?: () => void;
    onedit?: (content: string) => void;
    ondelete?: () => void;
  } = $props();

  let copied = $state(false);
  let editing = $state(false);
  let editDraft = $state("");
  let timer: ReturnType<typeof setTimeout> | null = null;

  const isUser = $derived(message.role === "user");
  const meta = $derived(message.meta);
  const isError = $derived(meta?.error === true);
  const hasMeta = $derived(
    Boolean(
      meta &&
        (meta.model ||
          meta.latencyMs !== undefined ||
          meta.tokens !== undefined ||
          meta.costSats !== undefined ||
          meta.e2ee ||
          meta.error),
    ),
  );
  const showCopy = $derived(message.content.trim().length > 0 && !streaming);
  const isPlaceholderText = $derived(
    message.content === "See attached image." || message.content === "See attached file.",
  );
  const showUserText = $derived(
    message.content.trim().length > 0 &&
      (!isPlaceholderText || !(message.attachments && message.attachments.length > 0)),
  );
  const tokensPerSecond = $derived.by(() => {
    if (!meta?.tokens || !meta?.latencyMs || meta.latencyMs <= 0) return null;
    return meta.tokens / (meta.latencyMs / 1000);
  });

  $effect(() => {
    return () => {
      if (timer) clearTimeout(timer);
    };
  });

  async function copy(): Promise<void> {
    const ok = await copyText(message.content);
    if (!ok) {
      ui.toast("Copy failed", { tone: "error", dedupeKey: "chat-copy" });
      return;
    }
    copied = true;
    ui.toast("Message copied", { tone: "success", dedupeKey: "chat-copy" });
    if (timer) clearTimeout(timer);
    timer = setTimeout(() => {
      copied = false;
    }, 1600);
  }

  function startEdit(): void {
    editDraft = message.content;
    editing = true;
  }

  function cancelEdit(): void {
    editing = false;
    editDraft = "";
  }

  function submitEdit(): void {
    const next = editDraft.trim();
    if (!next) return;
    editing = false;
    onedit?.(next);
  }
</script>

<div class={cn("group flex w-full gap-2.5", isUser ? "justify-end" : "justify-start")}>
  {#if !isUser}
    <span
      class={cn(
        "mt-0.5 grid size-[30px] shrink-0 place-items-center rounded-[10px] border",
        isError
          ? "border-[var(--err-border)] bg-err-soft text-[var(--err)]"
          : "border-line text-accent",
      )}
      style={!isError ? "background: var(--brand-gradient);" : undefined}
      aria-hidden="true"
    >
      {#if isError}
        <CircleExclamationPoint class="size-3.5" />
      {:else}
        <Bot class="size-3.5" />
      {/if}
    </span>
  {/if}

  <div class={cn("flex min-w-0 flex-col", isUser ? "max-w-[84%] items-end" : "max-w-[92%] flex-1 items-start")}>
    {#if !isUser}
      <div class="mb-1.5 flex flex-wrap items-center gap-2 text-[11px] text-muted">
        <span class="text-[12px] font-semibold text-toned">BitOS Assistant</span>
        {#if meta?.e2ee}
          <span class="inline-flex items-center gap-1 font-mono text-[10px] text-accent">
            <Lock class="size-2.5" />
            kind: 6050 E2EE
          </span>
        {:else if meta?.model}
          <span class="font-mono text-[9.5px] text-muted-2">via SSE</span>
        {/if}
        {#if streaming}
          <span class="inline-flex items-center gap-1.5 text-[10px] text-accent">
            <span class="pulse-dot inline-block size-1.5 rounded-full bg-accent"></span>
            streaming
          </span>
        {/if}
      </div>
    {:else}
      <div class="mb-1 flex items-center gap-1.5 pr-0.5 text-[10.5px] font-medium text-muted-2">
        <span>You</span>
        <User class="size-2.5" />
      </div>
    {/if}

    <div
      class={cn(
        "text-[13.5px] leading-[1.62] overflow-wrap-anywhere",
        isUser
          ? "whitespace-pre-wrap break-words rounded-2xl rounded-tr-[5px] border border-[var(--accent-border)] bg-[linear-gradient(135deg,var(--accent-soft),var(--accent-2-soft))] px-3.5 py-2.5 text-fg"
          : cn(
              "w-full rounded-2xl rounded-tl-[5px] border px-3.5 py-3",
              isError ? "border-[var(--err-border)] bg-err-soft" : "border-line bg-surface",
            ),
      )}
    >
      {#if isUser}
        {#if message.attachments && message.attachments.length > 0}
          <div class="mb-2 flex flex-wrap gap-2">
            {#each message.attachments as att (att.id)}
              {#if att.kind === "image" && att.dataUrl}
                <a
                  href={att.dataUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  title={att.name}
                  class="block overflow-hidden rounded-[var(--radius-widget-sm)] border border-line"
                >
                  <img
                    src={att.dataUrl}
                    alt={att.name}
                    class="max-h-48 max-w-full object-contain"
                  />
                </a>
              {:else}
                <span
                  class="inline-flex items-center gap-1.5 rounded-lg border border-line bg-surface px-2 py-1 text-[10.5px] text-toned"
                >
                  <FileText class="size-3 shrink-0 text-accent" />
                  {att.name} · {formatBytes(att.size)}
                </span>
              {/if}
            {/each}
          </div>
        {/if}
        {#if editing}
          <div class="w-[min(560px,76vw)] space-y-2">
            <textarea
              class="input !h-auto min-h-[84px] w-full resize-y bg-panel py-2 text-[13px] leading-relaxed text-fg"
              aria-label="Edit message"
              bind:value={editDraft}
              onkeydown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  submitEdit();
                } else if (e.key === "Escape") {
                  cancelEdit();
                }
              }}
            ></textarea>
            <div class="flex items-center justify-end gap-1.5">
              <Button variant="ghost" size="sm" onclick={cancelEdit}>Cancel</Button>
              <Button variant="primary" size="sm" onclick={submitEdit}>Save &amp; resend</Button>
            </div>
          </div>
        {:else if showUserText}
          {message.content}
        {/if}
      {:else if message.content}
        <Markdown source={message.content} />
        {#if streaming}
          <span
            class="ml-0.5 inline-block h-[15px] w-[7px] animate-pulse rounded-[1px] bg-accent align-[-2px]"
            aria-hidden="true"
          ></span>
        {/if}
      {:else if streaming}
        <span class="inline-flex items-center gap-2 text-xs text-muted">
          <span class="pulse-dot inline-block size-1.5 rounded-full bg-accent"></span>
          Generating…
        </span>
      {/if}
    </div>

    {#if hasMeta || showCopy}
      <div class="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-[10.5px] tabular text-muted-2">
        {#if meta?.error}
          <Badge tone="err">Stream error</Badge>
        {/if}
        {#if meta?.e2ee}
          <Badge tone="accent">
            <Lock class="size-3" />
            NIP-44
          </Badge>
        {/if}
        {#if meta?.webSearch}
          <Badge tone="info">
            <Globe class="size-3" />
            Web
          </Badge>
        {/if}
        {#if meta?.model}
          <Badge tone="muted" class="font-mono">{meta.model}</Badge>
        {/if}
        {#if meta?.costSats !== undefined}
          <span
            class={cn(
              "inline-flex items-center gap-1 font-medium",
              meta.costSats === 0 ? "text-[var(--ok)]" : "text-accent",
            )}
          >
            <Zap class="size-3" />
            {formatSats(meta.costSats * 1000)}
            {meta.costSats === 0 ? "(local)" : "(escrow)"}
          </span>
        {/if}
        {#if tokensPerSecond !== null}
          <span>· {tokensPerSecond.toFixed(1)} tok/s</span>
        {/if}
        {#if meta?.latencyMs !== undefined}
          <span class="inline-flex items-center gap-1">
            · <Clock class="size-3" />
            {formatNumber(meta.latencyMs)} ms
          </span>
        {/if}
        {#if meta?.tokens !== undefined}
          <span>· {formatNumber(meta.tokens)} tok</span>
        {/if}
        {#if showCopy}
          <button
            type="button"
            class="btn btn-ghost btn-icon btn-sm !size-6 opacity-60 transition group-hover:opacity-100 focus-visible:opacity-100 max-sm:opacity-100"
            aria-label="Copy message"
            title="Copy message"
            onclick={copy}
          >
            {#if copied}
              <Check class="size-3 text-[var(--ok)]" />
            {:else}
              <Copy class="size-3" />
            {/if}
          </button>
        {/if}
        {#if canAct && !editing}
          {#if isUser && onedit}
            <button
              type="button"
              class="btn btn-ghost btn-icon btn-sm !size-6 opacity-0 transition group-hover:opacity-100 focus-visible:opacity-100 max-sm:opacity-100"
              aria-label="Edit and resend"
              title="Edit & resend"
              onclick={startEdit}
            >
              <Pencil class="size-3" />
            </button>
          {/if}
          {#if !isUser && onregenerate}
            <button
              type="button"
              class="btn btn-ghost btn-icon btn-sm !size-6 opacity-0 transition group-hover:opacity-100 focus-visible:opacity-100 max-sm:opacity-100"
              aria-label="Regenerate response"
              title="Regenerate"
              onclick={() => onregenerate?.()}
            >
              <RotateCcw class="size-3" />
            </button>
          {/if}
          {#if ondelete}
            <button
              type="button"
              class="btn btn-ghost btn-icon btn-sm !size-6 opacity-0 transition hover:text-[var(--err)] group-hover:opacity-100 focus-visible:opacity-100 max-sm:opacity-100"
              aria-label="Delete message"
              title="Delete message"
              onclick={() => ondelete?.()}
            >
              <Trash2 class="size-3" />
            </button>
          {/if}
        {/if}
      </div>
    {/if}

    {#if !isUser && meta?.sources && meta.sources.length > 0}
      <div class="mt-2 w-full rounded-[var(--radius-widget)] border border-line bg-surface px-3 py-2">
        <div class="mb-1 flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-muted-2">
          <Globe class="size-3" />
          Web sources ({meta.sources.length})
        </div>
        <ol class="space-y-1.5">
          {#each meta.sources as source, index (source.url)}
            {#if /^https?:\/\//i.test(source.url)}
              <li class="text-[11px] leading-snug">
                <a
                  href={source.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  class="text-accent hover:underline"
                >[{index + 1}] {source.title}</a>
                {#if source.snippet}
                  <span class="mt-0.5 block line-clamp-2 text-[10.5px] text-muted-2">{source.snippet}</span>
                {/if}
              </li>
            {/if}
          {/each}
        </ol>
      </div>
    {/if}
  </div>

  {#if isUser}
    <span
      class="mt-0.5 hidden size-[30px] shrink-0 place-items-center rounded-[10px] border border-line bg-surface-2 text-muted sm:grid"
      aria-hidden="true"
    >
      <User class="size-3.5" />
    </span>
  {/if}
</div>
