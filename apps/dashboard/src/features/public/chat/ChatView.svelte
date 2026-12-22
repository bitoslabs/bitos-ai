<script lang="ts">
  import {
    CircleCheck,
    CircleExclamationPoint,
    Download,
    EyeOff,
    Image as ImageIcon,
    Lock,
    PanelLeft,
    PanelRight,
    Settings,
    Trash,
    Wifi,
  } from "@lucide/svelte";
  import { onMount } from "svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import Card from "$components/Card.svelte";
  import StatusDot from "$components/StatusDot.svelte";
  import { router } from "$lib/router.svelte";
  import type { ChatAttachment, ChatMessage, ChatOptions, ChatSource, ModelInfo } from "$lib/types";
  import { cn } from "$lib/utils";
  import { auth } from "$state/auth.svelte";
  import { chat } from "$state/chat.svelte";
  import { nodes } from "$state/nodes.svelte";
  import { relays } from "$state/relays.svelte";
  import { ui } from "$state/ui.svelte";
  import { ApiError } from "$services/api-client";
  import { runDvmChat } from "$services/dvm-chat";
  import { buildSearchContext, searchWeb } from "$services/web-search";
  import ChatComposer from "./ChatComposer.svelte";
  import ChatInspector from "./ChatInspector.svelte";
  import ChatMessages from "./ChatMessages.svelte";
  import ChatSamplingDrawer from "./ChatSamplingDrawer.svelte";
  import ChatSidebar from "./ChatSidebar.svelte";
  import ChatSystemDrawer from "./ChatSystemDrawer.svelte";
  import {
    buildChatTargets,
    clearStoredChatTarget,
    effectiveModel,
    estimateCostSats,
    networkErrorHint,
    readStoredChatTarget,
    targetFromStored,
    type ChatTarget,
  } from "./chat-helpers";

  let input = $state("");
  let endpointError = $state<string | null>(null);
  let endpointErrorHint = $state<string | null>(null);
  let samplingOpen = $state(false);
  let systemOpen = $state(false);
  let mobileListOpen = $state(false);
  let attachments = $state<ChatAttachment[]>([]);
  let webSearch = $state(false);
  let extraTarget = $state<ChatTarget | null>(null);
  let focusRequest = $state(0);

  let temperature = $state(0.7);
  let topP = $state(0.9);
  let maxTokens = $state(512);
  let seedInput = $state("");
  let availableModels = $state<ModelInfo[]>([]);
  let modelsLoading = $state(false);

  const activeThread = $derived(chat.activeThread);
  const messages = $derived(activeThread?.messages ?? []);
  const streaming = $derived(activeThread ? chat.isStreaming(activeThread.id) : false);
  const selectedTargetId = $derived(activeThread?.targetId ?? "local");
  const modelOverride = $derived(activeThread?.modelOverride ?? "");
  const systemPrompt = $derived(activeThread?.systemPrompt ?? "");

  const targets = $derived.by(() => {
    const list = buildChatTargets(nodes.all, auth.activeEndpoint);
    const extra = extraTarget;
    if (extra && !list.some((t) => t.id === extra.id)) {
      list.splice(1, 0, extra);
    }
    return list;
  });
  const selectedTarget = $derived(targets.find((t) => t.id === selectedTargetId) ?? targets[0]);
  const isDvm = $derived(selectedTarget?.type === "dvm");
  const defaultEndpointModel = $derived(availableModels[0]?.id ?? "");
  const effectiveDefaultModel = $derived(
    selectedTarget?.model || (!isDvm && defaultEndpointModel ? defaultEndpointModel : effectiveModel(selectedTarget, "")),
  );
  const activeModel = $derived(modelOverride.trim() || effectiveDefaultModel);
  const endpointOffline = $derived(auth.nodeHealth === "offline");

  $effect(() => {
    const baseUrl = auth.activeEndpoint.baseUrl;
    const online = auth.nodeHealth === "online";
    if (!baseUrl || !online || isDvm) {
      if (!online) availableModels = [];
      return;
    }
    let cancelled = false;
    modelsLoading = true;
    auth.api
      .models()
      .then((res) => {
        if (!cancelled) availableModels = Array.isArray(res?.data) ? res.data : [];
      })
      .catch(() => {
        if (!cancelled) availableModels = [];
      })
      .finally(() => {
        if (!cancelled) modelsLoading = false;
      });
    return () => {
      cancelled = true;
    };
  });

  const connectionState = $derived.by(() => {
    if (selectedTarget?.type === "dvm") {
      return relays.connectedCount > 0 ? ("connected" as const) : ("warn" as const);
    }
    if (auth.nodeHealth === "online") return "connected" as const;
    if (auth.nodeHealth === "offline") return "error" as const;
    return "connecting" as const;
  });
  const connectionLabel = $derived.by(() => {
    if (selectedTarget?.type === "dvm") {
      return relays.connectedCount > 0 ? `${relays.connectedCount} relay(s)` : "No relays";
    }
    if (auth.nodeHealth === "online") return "Online";
    if (auth.nodeHealth === "offline") return "Offline";
    return "Checking";
  });
  const targetKindLabel = $derived.by(() => {
    if (selectedTarget?.type === "local") return "Local SSE";
    if (selectedTarget?.type === "node") return "Node SSE";
    return "Nostr DVM";
  });
  const composerPlaceholder = $derived(
    isDvm ? "Ask a DVM worker over kind:5050…" : `Ask ${selectedTarget?.label ?? "the model"}…`,
  );

  const suggestions = [
    "Explain NIP-90 DVM jobs in two sentences.",
    "Summarize Q4_K vs Q8_0 trade-offs for edge inference.",
    "ອະທິບາຍວິທີເຮັດວຽກຂອງ Swarm ແບບຫຍໍ້",
  ];

  onMount(() => {
    const stored = readStoredChatTarget();
    if (!stored) return;
    let nextTargetId = "local";
    if (stored.type !== "local") {
      const existing = nodes.all.find((node) => node.id === stored.id);
      const resolved = existing
        ? buildChatTargets(nodes.all, auth.activeEndpoint).find((t) => t.nodeId === stored.id)
        : undefined;
      if (resolved) {
        nextTargetId = resolved.id;
      } else if (existing) {
        nextTargetId = `node:${existing.id}`;
      } else {
        const synthetic = targetFromStored(stored);
        extraTarget = synthetic;
        nextTargetId = synthetic.id;
      }
    }
    chat.createThread({ targetId: nextTargetId });
    clearStoredChatTarget();
    ui.toast("Chat target loaded", { tone: "info", description: stored.name, dedupeKey: "chat-target" });
  });

  function clearErrors(): void {
    endpointError = null;
    endpointErrorHint = null;
  }

  function setTargetId(nextId: string): void {
    clearErrors();
    if (activeThread) chat.updateThread(activeThread.id, { targetId: nextId });
  }

  function setModelOverride(next: string): void {
    if (activeThread) chat.updateThread(activeThread.id, { modelOverride: next });
  }

  function setSystemPrompt(next: string): void {
    if (activeThread) chat.updateThread(activeThread.id, { systemPrompt: next });
  }

  function useSuggestion(text: string): void {
    input = text;
    focusRequest += 1;
  }

  function newChat(ephemeral = false): void {
    clearErrors();
    chat.createThread({ targetId: selectedTargetId, ephemeral });
    input = "";
    attachments = [];
    focusRequest += 1;
    if (ephemeral) {
      ui.toast("Temporary chat started", {
        tone: "info",
        description: "This conversation will not be saved locally.",
        dedupeKey: "chat-temp",
      });
    }
  }

  function resetSampling(): void {
    temperature = 0.7;
    topP = 0.9;
    maxTokens = 512;
    setModelOverride("");
    seedInput = "";
  }

  function stop(): void {
    if (!activeThread) return;
    chat.stopStream(activeThread.id);
    ui.toast("Generation stopped", { tone: "info", dedupeKey: "chat-stop" });
  }

  function clearChat(): void {
    if (!activeThread) return;
    chat.clearThread(activeThread.id);
    attachments = [];
    clearErrors();
    ui.toast("Chat cleared", { tone: "info", dedupeKey: "chat-clear" });
  }

  function exportChat(): void {
    if (!activeThread || activeThread.messages.length === 0) return;
    const md = chat.exportMarkdown(activeThread.id);
    const slug = activeThread.title
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-|-$/g, "")
      .slice(0, 48);
    const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${slug || "bitos-chat"}.md`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    ui.toast("Exported Markdown", { tone: "success", dedupeKey: "chat-export" });
  }

  function openImageGenTask(): void {
    try {
      sessionStorage.setItem(
        "bitos.tasks.prefill",
        JSON.stringify({ service: "image-gen", node: selectedTarget?.nodeId ?? null }),
      );
    } catch {
      // sessionStorage may be unavailable
    }
    router.navigate("/tasks");
  }

  function handleWindowKeydown(event: KeyboardEvent): void {
    if ((event.metaKey || event.ctrlKey) && event.shiftKey && event.key.toLowerCase() === "o") {
      event.preventDefault();
      newChat(false);
    }
  }

  async function runCompletion(
    threadId: string,
    target: ChatTarget,
    promptForSearch: string,
    historySnapshot: ChatMessage[],
    assistantId: string,
    opts: {
      model: string;
      systemPromptText: string;
      webSearchEnabled: boolean;
      temp: number;
      topPVal: number;
      maxTokensVal: number;
      seedStr: string;
    },
  ): Promise<void> {
    const ctrl = chat.startStream(threadId);
    const started = performance.now();
    let tokenCount = 0;
    let sources: ChatSource[] = [];

    const appendToken = (token: string) => {
      if (!token) return;
      tokenCount += 1;
      chat.appendToken(threadId, assistantId, token);
    };
    const finalize = (model?: string, tokens?: number, latencyMs?: number) => {
      const count = tokens && tokens > 0 ? tokens : tokenCount;
      chat.patchMessageMeta(threadId, assistantId, {
        model: model || opts.model,
        latencyMs: Math.round(latencyMs ?? performance.now() - started),
        tokens: count,
        costSats: estimateCostSats(target, count),
        sources: sources.length > 0 ? sources : undefined,
        webSearch: opts.webSearchEnabled || undefined,
      });
    };
    const handleError = (error: Error) => {
      const status = error instanceof ApiError ? error.status : undefined;
      const hint = networkErrorHint(error.message, status);
      if (chat.activeThreadId === threadId) {
        endpointError = error.message || "Request failed";
        endpointErrorHint = hint;
      }
      const threadNow = chat.threads.find((t) => t.id === threadId);
      const existing = threadNow?.messages.find((m) => m.id === assistantId)?.content ?? "";
      const errorContent = existing
        ? `${existing}\n\n**Stream error:** ${error.message}`
        : `**Stream error:** ${error.message}\n\n${hint}`;
      chat.patchMessage(threadId, assistantId, {
        content: errorContent,
        meta: {
          model: opts.model,
          error: true,
          e2ee: target.e2ee,
          latencyMs: Math.round(performance.now() - started),
          tokens: tokenCount,
          sources: sources.length > 0 ? sources : undefined,
          webSearch: opts.webSearchEnabled || undefined,
        },
      });
    };

    try {
      let systemContext = opts.systemPromptText.trim();

      if (opts.webSearchEnabled && promptForSearch) {
        const found = await searchWeb(promptForSearch, { signal: ctrl.signal, limit: 4 }).catch(
          () => [] as ChatSource[],
        );
        if (ctrl.signal.aborted) return;
        sources = found;
        if (sources.length > 0) {
          const context = buildSearchContext(sources);
          systemContext = systemContext ? `${systemContext}\n\n${context}` : context;
          ui.toast("Web context attached", {
            tone: "info",
            description: `${sources.length} source(s) found`,
            dedupeKey: "web-search",
          });
        } else {
          ui.toast("Web search returned no results", {
            tone: "warning",
            description: "Continuing with model knowledge only.",
            dedupeKey: "web-search-empty",
          });
        }
      }

      if (target.type === "dvm") {
        const dvmPrompt = systemContext ? `${systemContext}\n\n${promptForSearch}` : promptForSearch;
        const relayUrls = [...new Set([...relays.readUrls, ...relays.writeUrls])];
        await runDvmChat({
          prompt: dvmPrompt,
          model: opts.model !== "dvm-default" ? opts.model : target.model,
          maxTokens: opts.maxTokensVal > 0 ? opts.maxTokensVal : undefined,
          providerPubkey: target.node?.npub,
          e2ee: target.e2ee,
          relayUrls,
          signal: ctrl.signal,
          onToken: appendToken,
        });
        if (!ctrl.signal.aborted) finalize("dvm", tokenCount);
      } else {
        const history: ChatMessage[] = [];
        if (systemContext) history.push({ role: "system", content: systemContext });
        for (const msg of historySnapshot) {
          const textAttachments = (msg.attachments ?? []).filter((a) => a.kind === "text");
          const imageAttachments = (msg.attachments ?? []).filter((a) => a.kind === "image");
          if (msg.role === "user" && textAttachments.length > 0) {
            const fileContext = textAttachments
              .map((a) => `--- ${a.name} ---\n${a.text ?? ""}`)
              .join("\n\n");
            history.push({
              role: "user",
              content: `${msg.content}\n\nAttached file context:\n${fileContext}`,
              attachments: imageAttachments.length > 0 ? imageAttachments : undefined,
            });
          } else {
            history.push({
              role: msg.role,
              content: msg.content,
              attachments: imageAttachments.length > 0 ? imageAttachments : undefined,
            });
          }
        }
        const seedValue = Number.parseInt(opts.seedStr, 10);
        const options: ChatOptions = {
          model: opts.model && opts.model !== "default" ? opts.model : undefined,
          maxTokens: opts.maxTokensVal > 0 ? opts.maxTokensVal : undefined,
          temperature: opts.temp,
          topP: opts.topPVal,
          seed: Number.isFinite(seedValue) ? seedValue : undefined,
        };
        await auth.api.streamChat(
          history,
          options,
          {
            onToken: appendToken,
            onDone: (meta) => finalize(meta.model, meta.tokens, meta.latencyMs),
            onError: handleError,
          },
          ctrl.signal,
        );
      }
    } catch (error) {
      if (!ctrl.signal.aborted) {
        handleError(error instanceof Error ? error : new Error("stream failed"));
      }
    } finally {
      chat.finishStream(threadId, ctrl);
      if (ctrl.signal.aborted) {
        const currentMsg = chat.threads
          .find((t) => t.id === threadId)
          ?.messages.find((m) => m.id === assistantId);
        chat.patchMessageMeta(threadId, assistantId, {
          model: target.type === "dvm" ? "dvm" : opts.model,
          latencyMs: Math.round(performance.now() - started),
          tokens: tokenCount,
          costSats: estimateCostSats(target, tokenCount),
          sources: sources.length > 0 ? sources : undefined,
          webSearch: opts.webSearchEnabled || undefined,
        });
        if (!currentMsg?.content) {
          chat.patchMessage(threadId, assistantId, {
            content: "_Generation stopped before any tokens arrived._",
          });
        }
      }
    }
  }

  async function send(overrideText?: string): Promise<void> {
    if (!activeThread || !selectedTarget) return;
    const threadId = activeThread.id;
    if (chat.isStreaming(threadId)) return;

    const typed = (overrideText ?? input).trim();
    const outgoing = [...attachments];
    if (!typed && outgoing.length === 0) return;

    clearErrors();
    input = "";
    attachments = [];
    const promptText =
      typed || (outgoing.some((item) => item.kind === "image") ? "See attached image." : "See attached file.");

    chat.appendMessage(threadId, {
      role: "user",
      content: promptText,
      attachments: outgoing.length > 0 ? outgoing : undefined,
    });
    const historySnapshot = [...(chat.threads.find((t) => t.id === threadId)?.messages ?? [])];
    const assistantMsg = chat.appendMessage(threadId, {
      role: "assistant",
      content: "",
      meta: {
        model: activeModel,
        e2ee: selectedTarget.e2ee,
        webSearch: webSearch || undefined,
      },
    });

    await runCompletion(threadId, selectedTarget, typed || promptText, historySnapshot, assistantMsg.id!, {
      model: activeModel,
      systemPromptText: systemPrompt,
      webSearchEnabled: webSearch,
      temp: temperature,
      topPVal: topP,
      maxTokensVal: maxTokens,
      seedStr: seedInput,
    });
  }

  async function handleRegenerate(assistantId: string): Promise<void> {
    if (!activeThread || !selectedTarget || streaming) return;
    const threadId = activeThread.id;
    const idx = activeThread.messages.findIndex((m) => m.id === assistantId);
    if (idx === -1) return;

    const historySnapshot = activeThread.messages.slice(0, idx);
    const lastUser = [...historySnapshot].reverse().find((m) => m.role === "user");
    chat.truncateFrom(threadId, assistantId, true);
    const nextAssistant = chat.appendMessage(threadId, {
      role: "assistant",
      content: "",
      meta: {
        model: activeModel,
        e2ee: selectedTarget.e2ee,
        webSearch: webSearch || undefined,
      },
    });
    clearErrors();
    await runCompletion(
      threadId,
      selectedTarget,
      lastUser?.content ?? "",
      historySnapshot,
      nextAssistant.id!,
      {
        model: activeModel,
        systemPromptText: systemPrompt,
        webSearchEnabled: webSearch,
        temp: temperature,
        topPVal: topP,
        maxTokensVal: maxTokens,
        seedStr: seedInput,
      },
    );
  }

  async function handleEditResend(messageId: string, newContent: string): Promise<void> {
    if (!activeThread || !selectedTarget || streaming) return;
    const threadId = activeThread.id;
    const original = activeThread.messages.find((m) => m.id === messageId);
    if (!original) return;
    chat.truncateFrom(threadId, messageId, true);
    clearErrors();
    chat.appendMessage(threadId, {
      role: "user",
      content: newContent,
      attachments: original.attachments,
    });
    const historySnapshot = [...(chat.threads.find((t) => t.id === threadId)?.messages ?? [])];
    const nextAssistant = chat.appendMessage(threadId, {
      role: "assistant",
      content: "",
      meta: {
        model: activeModel,
        e2ee: selectedTarget.e2ee,
        webSearch: webSearch || undefined,
      },
    });
    await runCompletion(threadId, selectedTarget, newContent, historySnapshot, nextAssistant.id!, {
      model: activeModel,
      systemPromptText: systemPrompt,
      webSearchEnabled: webSearch,
      temp: temperature,
      topPVal: topP,
      maxTokensVal: maxTokens,
      seedStr: seedInput,
    });
  }

  function handleDeleteMessage(messageId: string): void {
    if (!activeThread || streaming) return;
    chat.deleteMessage(activeThread.id, messageId);
  }
</script>

<svelte:window onkeydown={handleWindowKeydown} />

<div
  class={cn(
    "grid h-[calc(100dvh-5.5rem)] min-h-[520px] gap-3",
    chat.sidebarOpen
      ? chat.inspectorOpen
        ? "md:grid-cols-[248px_minmax(0,1fr)] xl:grid-cols-[248px_minmax(0,1fr)_300px]"
        : "md:grid-cols-[248px_minmax(0,1fr)]"
      : chat.inspectorOpen
        ? "xl:grid-cols-[minmax(0,1fr)_300px]"
        : "grid-cols-1",
  )}
>
  <!-- Left: Multi-chat sidebar -->
  <div class={cn(chat.sidebarOpen ? "md:block" : "md:hidden", "min-h-0")}>
    <ChatSidebar
      bind:mobileOpen={mobileListOpen}
      onnew={() => newChat(false)}
      onnewephemeral={() => newChat(true)}
      onselect={() => clearErrors()}
    />
  </div>

  <!-- Center: Active conversation -->
  <Card padded={false} class="flex h-full min-h-0 flex-col overflow-clip">
    <div class="flex flex-wrap items-center justify-between gap-2 border-b border-line px-3 py-2.5 sm:px-4">
      <div class="flex min-w-0 flex-1 flex-wrap items-center gap-2">
        <button
          type="button"
          class="btn btn-ghost btn-icon btn-sm shrink-0 md:hidden"
          title="Chat history"
          aria-label="Open chat history"
          onclick={() => (mobileListOpen = true)}
        >
          <PanelLeft class="size-4" />
        </button>
        <button
          type="button"
          class="btn btn-ghost btn-icon btn-sm hidden shrink-0 md:inline-flex"
          title={chat.sidebarOpen ? "Hide chat list" : "Show chat list"}
          aria-label={chat.sidebarOpen ? "Hide chat list" : "Show chat list"}
          onclick={() => chat.toggleSidebar()}
        >
          <PanelLeft class="size-4" />
        </button>

        <label for="chat-target" class="sr-only">Chat target</label>
        <select
          id="chat-target"
          class="input !h-8 min-w-[160px] max-w-full flex-1 basis-[200px] text-xs sm:max-w-[320px]"
          aria-label="Chat target"
          value={selectedTargetId}
          onchange={(e) => setTargetId(e.currentTarget.value)}
        >
          {#each targets as target (target.id)}
            <option value={target.id}>{target.label} · {target.detail}</option>
          {/each}
        </select>

        {#if activeThread?.ephemeral}
          <Badge tone="warn">
            <EyeOff class="size-3" />
            Temp
          </Badge>
        {/if}
        {#if isDvm}
          <Badge tone="accent">
            <Lock class="size-3" />
            {selectedTarget?.e2ee ? "NIP-44 E2EE" : "NIP-07 signed"}
          </Badge>
          {#if auth.nip07Available}
            <Badge tone="ok">
              <CircleCheck class="size-3" />
              NIP-07
            </Badge>
          {/if}
        {:else}
          <Badge tone="muted">{targetKindLabel}</Badge>
        {/if}
        {#if nodes.demoMode}
          <Badge tone="warn">Demo</Badge>
        {/if}
      </div>

      <div class="flex shrink-0 items-center gap-1.5">
        <StatusDot state={connectionState} label={connectionLabel} />
        <button
          type="button"
          class="btn btn-ghost btn-icon btn-sm"
          title="Export chat as Markdown"
          aria-label="Export chat as Markdown"
          disabled={messages.length === 0}
          onclick={exportChat}
        >
          <Download class="size-3.5" />
        </button>
        <button
          type="button"
          class="btn btn-ghost btn-icon btn-sm"
          title="Clear messages"
          aria-label="Clear chat"
          disabled={messages.length === 0 && !streaming}
          onclick={clearChat}
        >
          <Trash class="size-3.5" />
        </button>
        <button
          type="button"
          class={cn("btn btn-ghost btn-icon btn-sm", chat.inspectorOpen && "bg-accent-soft text-accent")}
          title={chat.inspectorOpen ? "Hide inspector" : "Show inspector"}
          aria-label="Toggle inspector"
          aria-pressed={chat.inspectorOpen}
          onclick={() => chat.toggleInspector()}
        >
          <PanelRight class="size-4" />
        </button>
      </div>
    </div>

    {#if selectedTarget?.service === "image-gen"}
      <div class="flex flex-wrap items-center gap-2 border-b border-line bg-info-soft px-3.5 py-2 text-[11px] leading-relaxed text-[var(--info)] sm:px-4">
        <ImageIcon class="size-3.5 shrink-0" />
        <span class="min-w-0 flex-1">
          This target advertises <strong>image generation</strong>. Chat expects an LLM target — submit an
          image-gen task instead.
        </span>
        <Button variant="outline" size="sm" onclick={openImageGenTask}>Open Tasks</Button>
      </div>
    {/if}

    {#if isDvm && !auth.nip07Available}
      <div class="flex flex-wrap items-center gap-2 border-b border-[var(--accent-border)] bg-accent-soft px-3.5 py-2 text-[11px] leading-relaxed text-accent sm:px-4">
        <Lock class="size-3.5 shrink-0" />
        <span class="min-w-0 flex-1">
          <strong>NIP-07 required:</strong> Connect a signer to publish a live signed kind:5050 DVM job to your relays.
        </span>
      </div>
    {/if}

    <ChatMessages
      {messages}
      {streaming}
      {suggestions}
      onpick={useSuggestion}
      onregenerate={(id) => void handleRegenerate(id)}
      onedit={(id, text) => void handleEditResend(id, text)}
      ondelete={handleDeleteMessage}
    />

    {#if endpointOffline && !endpointError && !isDvm}
      <div class="flex flex-wrap items-start gap-2.5 border-t border-[var(--warn-border)] bg-warn-soft px-3.5 py-2 text-[11.5px] leading-relaxed text-[var(--warn)] sm:px-4">
        <Wifi class="mt-0.5 size-3.5 shrink-0" />
        <div class="min-w-0 flex-1">
          <span class="font-semibold">Endpoint offline:</span>
          {auth.activeEndpoint.baseUrl} is not responding. Start <code class="font-mono">bitos-ai serve</code>.
        </div>
        <Button variant="outline" size="sm" icon={Settings} onclick={() => router.navigate("/settings")}>
          Settings
        </Button>
      </div>
    {/if}

    {#if endpointError}
      <div
        class="flex flex-wrap items-start gap-2.5 border-t border-[var(--err-border)] bg-err-soft px-3.5 py-2 text-[11.5px] leading-relaxed text-[var(--err)] sm:px-4"
        role="alert"
      >
        <CircleExclamationPoint class="mt-0.5 size-3.5 shrink-0" />
        <div class="min-w-0 flex-1">
          <span class="font-semibold">Request failed:</span> {endpointError}
          {#if endpointErrorHint}
            <p class="mt-0.5 text-muted">{endpointErrorHint}</p>
          {/if}
        </div>
        <Button variant="outline" size="sm" icon={Settings} onclick={() => router.navigate("/settings")}>
          Settings
        </Button>
      </div>
    {/if}

    <ChatComposer
      bind:input
      bind:attachments
      bind:webSearch
      {streaming}
      systemActive={systemPrompt.trim().length > 0}
      placeholder={composerPlaceholder}
      modelLabel={activeModel}
      {temperature}
      {topP}
      {maxTokens}
      {focusRequest}
      onsend={() => void send()}
      onstop={stop}
      onsampling={() => (samplingOpen = true)}
      onsystem={() => (systemOpen = true)}
    />
  </Card>

  <!-- Right: Optional Inspector -->
  {#if chat.inspectorOpen}
    <div class="hidden min-h-0 overflow-y-auto xl:block">
      <ChatInspector
        target={selectedTarget}
        {isDvm}
        {activeModel}
        {temperature}
        {topP}
        {maxTokens}
        seed={seedInput}
        {webSearch}
        systemActive={systemPrompt.trim().length > 0}
        attachmentsCount={attachments.length}
        onsampling={() => (samplingOpen = true)}
        onsystem={() => (systemOpen = true)}
      />
    </div>
  {/if}
</div>

<ChatSamplingDrawer
  bind:open={samplingOpen}
  bind:temperature
  bind:topP
  bind:maxTokens
  bind:modelOverride={() => modelOverride, setModelOverride}
  bind:seedInput
  {availableModels}
  {modelsLoading}
  effectiveModelLabel={effectiveDefaultModel}
  onreset={resetSampling}
/>

<ChatSystemDrawer
  bind:open={systemOpen}
  bind:systemPrompt={() => systemPrompt, setSystemPrompt}
  onreset={() => setSystemPrompt("")}
/>
