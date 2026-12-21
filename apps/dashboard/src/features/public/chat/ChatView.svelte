<script lang="ts">
  import {
    CircleCheck,
    CircleExclamationPoint,
    Lock,
    MessageSquare,
    PanelRight,
    Settings,
    SlidersHorizontal,
    Trash,
    Wifi,
  } from "@lucide/svelte";
  import { onMount } from "svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import Card from "$components/Card.svelte";
  import PageHeader from "$components/PageHeader.svelte";
  import StatusDot from "$components/StatusDot.svelte";
  import { router } from "$lib/router.svelte";
  import type { ChatMessage, ChatOptions } from "$lib/types";
  import { auth } from "$state/auth.svelte";
  import { nodes } from "$state/nodes.svelte";
  import { relays } from "$state/relays.svelte";
  import { ui } from "$state/ui.svelte";
  import { ApiError } from "$services/api-client";
  import ChatComposer from "./ChatComposer.svelte";
  import ChatInspector from "./ChatInspector.svelte";
  import ChatMessages from "./ChatMessages.svelte";
  import ChatSamplingDrawer from "./ChatSamplingDrawer.svelte";
  import {
    buildChatTargets,
    clearStoredChatTarget,
    effectiveModel,
    estimateCostSats,
    networkErrorHint,
    readStoredChatTarget,
    simulateDvmStream,
    targetFromStored,
    type ChatTarget,
  } from "./chat-helpers";

  let messages = $state<ChatMessage[]>([]);
  let input = $state("");
  let streaming = $state(false);
  let controller: AbortController | null = null;
  let endpointError = $state<string | null>(null);
  let endpointErrorHint = $state<string | null>(null);
  let samplingOpen = $state(false);
  let inspectorOpen = $state(false);
  let selectedTargetId = $state("local");
  let extraTarget = $state<ChatTarget | null>(null);
  let focusRequest = $state(0);

  let temperature = $state(0.7);
  let topP = $state(0.9);
  let maxTokens = $state(512);
  let modelOverride = $state("");
  let seedInput = $state("");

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
  const activeModel = $derived(effectiveModel(selectedTarget, modelOverride));
  const endpointOffline = $derived(auth.nodeHealth === "offline");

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
      return relays.connectedCount > 0 ? `${relays.connectedCount} relay(s) connected` : "Relays not connected";
    }
    if (auth.nodeHealth === "online") return "Endpoint online";
    if (auth.nodeHealth === "offline") return "Endpoint offline";
    return "Checking endpoint";
  });
  const targetKindLabel = $derived.by(() => {
    if (selectedTarget?.type === "local") return "Local SSE";
    if (selectedTarget?.type === "node") return "Node SSE";
    return "Nostr DVM";
  });
  const composerPlaceholder = $derived(
    isDvm ? "Ask over NIP-44 encrypted kind:5050…" : `Ask ${selectedTarget?.label ?? "the model"}…`,
  );

  const suggestions = [
    "Explain NIP-90 DVM jobs in two sentences.",
    "Summarize Q4_K vs Q8_0 trade-offs for edge inference.",
    "ອະທິບາຍວິທີເຮັດວຽກຂອງ Swarm ແບບຫຍໍ້",
  ];

  onMount(() => {
    const stored = readStoredChatTarget();
    if (!stored) return;
    if (stored.type === "local") {
      selectedTargetId = "local";
    } else {
      const existing = nodes.all.find((node) => node.id === stored.id);
      if (existing) {
        selectedTargetId = `node:${existing.id}`;
      } else {
        const synthetic = targetFromStored(stored);
        extraTarget = synthetic;
        selectedTargetId = synthetic.id;
      }
    }
    clearStoredChatTarget();
    ui.toast("Chat target loaded", { tone: "info", description: stored.name, dedupeKey: "chat-target" });
  });

  function clearErrors(): void {
    endpointError = null;
    endpointErrorHint = null;
  }

  function useSuggestion(text: string): void {
    input = text;
    focusRequest += 1;
  }

  function resetSampling(): void {
    temperature = 0.7;
    topP = 0.9;
    maxTokens = 512;
    modelOverride = "";
    seedInput = "";
  }

  function stop(): void {
    if (!controller) return;
    controller.abort();
    controller = null;
    streaming = false;
    ui.toast("Generation stopped", { tone: "info", dedupeKey: "chat-stop" });
  }

  function clearChat(): void {
    if (streaming) stop();
    messages = [];
    clearErrors();
    ui.toast("Chat cleared", { tone: "info", dedupeKey: "chat-clear" });
  }

  async function send(overrideText?: string): Promise<void> {
    const text = (overrideText ?? input).trim();
    if (!text || streaming) return;
    const target = selectedTarget;
    if (!target) return;

    clearErrors();
    input = "";

    messages = [...messages, { role: "user", content: text }];
    const assistantIndex = messages.length;
    messages = [
      ...messages,
      {
        role: "assistant",
        content: "",
        meta: { model: activeModel, e2ee: target.type === "dvm" },
      },
    ];

    streaming = true;
    const ctrl = new AbortController();
    controller = ctrl;
    const started = performance.now();
    let tokenCount = 0;

    const patchAssistant = (patch: Partial<ChatMessage>) => {
      messages = messages.map((msg, i) => (i === assistantIndex ? { ...msg, ...patch } : msg));
    };
    const patchMeta = (metaPatch: Partial<NonNullable<ChatMessage["meta"]>>) => {
      messages = messages.map((msg, i) =>
        i === assistantIndex ? { ...msg, meta: { ...msg.meta, ...metaPatch } } : msg,
      );
    };
    const appendToken = (token: string) => {
      if (!token) return;
      tokenCount += 1;
      messages = messages.map((msg, i) =>
        i === assistantIndex ? { ...msg, content: msg.content + token } : msg,
      );
    };
    const finalize = (model?: string, tokens?: number, latencyMs?: number) => {
      const count = tokens && tokens > 0 ? tokens : tokenCount;
      patchMeta({
        model: model || activeModel,
        latencyMs: Math.round(latencyMs ?? performance.now() - started),
        tokens: count,
        costSats: estimateCostSats(target, count),
      });
    };
    const handleError = (error: Error) => {
      const status = error instanceof ApiError ? error.status : undefined;
      const hint = networkErrorHint(error.message, status);
      endpointError = error.message || "Request failed";
      endpointErrorHint = hint;
      const existing = messages[assistantIndex]?.content ?? "";
      const errorContent = existing
        ? `${existing}\n\n**Stream error:** ${error.message}`
        : `**Stream error:** ${error.message}\n\n${hint}`;
      messages = messages.map((msg, i) =>
        i === assistantIndex
          ? {
              ...msg,
              content: errorContent,
              meta: {
                ...msg.meta,
                model: msg.meta?.model ?? activeModel,
                error: true,
                e2ee: target.type === "dvm",
                latencyMs: Math.round(performance.now() - started),
                tokens: tokenCount,
              },
            }
          : msg,
      );
    };

    try {
      if (target.type === "dvm") {
        await simulateDvmStream(text, ctrl.signal, appendToken);
        if (!ctrl.signal.aborted) finalize("dvm-preview", tokenCount);
      } else {
        const history = messages.slice(0, assistantIndex).map(({ role, content }) => ({ role, content }));
        const seedValue = Number.parseInt(seedInput, 10);
        const options: ChatOptions = {
          model: activeModel && activeModel !== "default" ? activeModel : undefined,
          maxTokens: maxTokens > 0 ? maxTokens : undefined,
          temperature,
          topP,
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
      if (controller === ctrl) {
        controller = null;
        streaming = false;
      }
      if (ctrl.signal.aborted) {
        patchMeta({
          model: target.type === "dvm" ? "dvm-preview" : activeModel,
          latencyMs: Math.round(performance.now() - started),
          tokens: tokenCount,
          costSats: estimateCostSats(target, tokenCount),
        });
        if (!messages[assistantIndex]?.content) {
          patchAssistant({ content: "_Generation stopped before any tokens arrived._" });
        }
      }
    }
  }
</script>

<div class="flex h-full min-h-0 flex-col gap-3 sm:gap-4">
  <PageHeader
    eyebrow="Public · AI Chat"
    title="Multi-target AI Chat"
    description="Stream UTF-8 Markdown replies from a local endpoint, a marketplace node, or a Nostr NIP-90 DVM with NIP-44 E2EE — with abort, sampling controls and per-message cost, latency and token badges."
    icon={MessageSquare}
  >
    {#snippet actions()}
      {#if nodes.demoMode}
        <Badge tone="warn">Demo nodes</Badge>
      {/if}
      <Button variant="outline" size="sm" icon={SlidersHorizontal} onclick={() => (samplingOpen = true)}>
        Sampling
      </Button>
      <Button
        variant="ghost"
        size="sm"
        icon={Trash}
        disabled={messages.length === 0 && !streaming}
        onclick={clearChat}
      >
        Clear chat
      </Button>
    {/snippet}
  </PageHeader>

  <div class="grid min-h-0 flex-1 gap-4 lg:grid-cols-[minmax(0,1fr)_300px] xl:grid-cols-[minmax(0,1fr)_330px]">
    <Card padded={false} class="flex h-full min-h-0 flex-col overflow-clip">
      <div class="flex flex-wrap items-center justify-between gap-2 border-b border-line px-3.5 py-3 sm:px-4">
        <div class="flex min-w-0 flex-1 flex-wrap items-center gap-2">
          <label for="chat-target" class="sr-only">Chat target</label>
          <select
            id="chat-target"
            class="input min-w-[170px] max-w-full flex-1 basis-[220px] sm:max-w-[360px]"
            aria-label="Chat target"
            bind:value={selectedTargetId}
            onchange={clearErrors}
          >
            {#each targets as target (target.id)}
              <option value={target.id}>{target.label} · {target.detail}</option>
            {/each}
          </select>
          {#if isDvm}
            <Badge tone="accent">
              <Lock class="size-3" />
              NIP-44 E2EE
            </Badge>
            {#if auth.nip07Available}
              <Badge tone="ok">
                <CircleCheck class="size-3" />
                NIP-07 ready
              </Badge>
            {:else}
              <Badge tone="warn">NIP-07 required</Badge>
            {/if}
          {:else}
            <Badge tone="muted">{targetKindLabel}</Badge>
          {/if}
        </div>
        <div class="flex items-center gap-2">
          <StatusDot state={connectionState} label={connectionLabel} />
          <Button
            variant="ghost"
            size="sm"
            icon={PanelRight}
            class="lg:hidden"
            onclick={() => (inspectorOpen = !inspectorOpen)}
          >
            Inspector
          </Button>
        </div>
      </div>

      <ChatMessages {messages} {streaming} {suggestions} onpick={useSuggestion} />

      {#if endpointOffline && !endpointError}
        <div class="flex flex-wrap items-start gap-2.5 border-t border-[var(--warn-border)] bg-warn-soft px-3.5 py-2.5 text-[11.5px] leading-relaxed text-[var(--warn)] sm:px-4">
          <Wifi class="mt-0.5 size-3.5 shrink-0" />
          <div class="min-w-0 flex-1">
            <span class="font-semibold">Active endpoint appears offline.</span>
            {auth.activeEndpoint.baseUrl} is not responding. Start <code class="font-mono">bitos-ai serve</code> or update
            it in Settings/Auth.
          </div>
          <Button variant="outline" size="sm" icon={Settings} onclick={() => router.navigate("/settings")}>Settings</Button>
        </div>
      {/if}

      {#if endpointError}
        <div
          class="flex flex-wrap items-start gap-2.5 border-t border-[var(--err-border)] bg-err-soft px-3.5 py-2.5 text-[11.5px] leading-relaxed text-[var(--err)] sm:px-4"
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
            Open Settings
          </Button>
        </div>
      {/if}

      <ChatComposer
        bind:input
        {streaming}
        placeholder={composerPlaceholder}
        modelLabel={activeModel}
        {temperature}
        {topP}
        {maxTokens}
        {focusRequest}
        onsend={() => void send()}
        onstop={stop}
        onsampling={() => (samplingOpen = true)}
      />
    </Card>

    <div class={inspectorOpen ? "min-h-0 overflow-y-auto" : "hidden min-h-0 overflow-y-auto lg:block"}>
      <ChatInspector
        target={selectedTarget}
        {isDvm}
        {activeModel}
        {temperature}
        {topP}
        {maxTokens}
        seed={seedInput}
        onsampling={() => (samplingOpen = true)}
      />
    </div>
  </div>
</div>

<ChatSamplingDrawer
  bind:open={samplingOpen}
  bind:temperature
  bind:topP
  bind:maxTokens
  bind:modelOverride
  bind:seedInput
  effectiveModelLabel={effectiveModel(selectedTarget, "")}
  onreset={resetSampling}
/>
