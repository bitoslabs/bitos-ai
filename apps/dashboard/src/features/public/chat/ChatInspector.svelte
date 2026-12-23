<script lang="ts">
  import {
    Globe,
    Lock,
    Pencil,
    Paperclip,
    Server,
    ShieldCheck,
    SlidersHorizontal,
    Zap,
  } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import Card from "$components/Card.svelte";
  import { auth } from "$state/auth.svelte";
  import { relays } from "$state/relays.svelte";
  import type { ChatTarget } from "./chat-helpers";

  let {
    target,
    isDvm,
    activeModel,
    temperature,
    topP,
    maxTokens,
    seed,
    webSearch = false,
    systemActive = false,
    attachmentsCount = 0,
    onsampling,
    onsystem,
  }: {
    target: ChatTarget | undefined;
    isDvm: boolean;
    activeModel: string;
    temperature: number;
    topP: number;
    maxTokens: number;
    seed: string;
    webSearch?: boolean;
    systemActive?: boolean;
    attachmentsCount?: number;
    onsampling: () => void;
    onsystem?: () => void;
  } = $props();
</script>

<aside class="space-y-4">
  <Card title="Route & Privacy" icon={ShieldCheck}>
    <div class="space-y-2.5 text-xs">
      <div class="flex items-start justify-between gap-3 border-b border-line pb-2.5">
        <span class="text-muted">Target</span>
        <span class="min-w-0 break-words text-right font-medium text-fg">{target?.label ?? "—"}</span>
      </div>
      <div class="flex items-start justify-between gap-3 border-b border-line pb-2.5">
        <span class="text-muted">Transport</span>
        <span class="text-right font-medium text-fg">
          {#if isDvm}
            Nostr relays · 5050 → 7000 → 6050
          {:else if target?.type === "node"}
            SSE via active endpoint
          {:else}
            HTTP SSE /v1/chat/completions
          {/if}
        </span>
      </div>
      <div class="flex items-start justify-between gap-3 border-b border-line pb-2.5">
        <span class="text-muted">Encryption</span>
        <span class="text-right font-medium text-fg">
          {#if isDvm}
            {#if target?.e2ee}
              <Badge tone={auth.nip07Available ? "ok" : "warn"}>NIP-44 v2 · E2EE</Badge>
            {:else}
              <Badge tone="muted">Plaintext broadcast</Badge>
            {/if}
          {:else}
            Direct endpoint
          {/if}
        </span>
      </div>
      <div class="flex items-start justify-between gap-3 border-b border-line pb-2.5">
        <span class="text-muted">Model</span>
        <span class="min-w-0 break-all text-right font-mono text-[11px] text-fg">{activeModel}</span>
      </div>
      <div class="flex items-start justify-between gap-3">
        <span class="text-muted">Endpoint / relays</span>
        <span class="min-w-0 break-all text-right font-mono text-[10.5px] text-toned">
          {#if isDvm}
            {relays.enabledUrls.length} relay(s) configured
          {:else}
            {auth.activeEndpoint.baseUrl}
          {/if}
        </span>
      </div>
    </div>

    <div class="mt-4 rounded-[var(--radius-widget-sm)] border border-line bg-surface p-3 text-[11px] leading-relaxed text-muted">
      {#if isDvm}
        <div class="mb-1.5 flex items-center gap-1.5 font-semibold text-fg">
          <Lock class="size-3.5 text-accent" />
          NIP-07 signed kind:5050
        </div>
        The request is signed and published to your relays; workers reply with kind:7000/6050
        addressed to your signer. {#if auth.nip07Available}
          Your NIP-07 signer is available{#if target?.e2ee}, so this request is NIP-44 encrypted to the targeted worker and its replies are decrypted locally{/if}.
        {:else}
          Connect a NIP-07 extension in Settings/Auth to sign DVM requests and decrypt NIP-44 payloads.
        {/if}
        <p class="mt-1.5 text-[10.5px] text-muted-2">
          {#if target?.e2ee}
            Encrypted requests require a targeted worker; the payload never leaves your device in plaintext.
          {:else}
            Broadcast requests are plaintext. Pick a relay-discovered worker that advertises NIP-44 to encrypt.
          {/if}
        </p>
      {:else}
        <div class="mb-1.5 flex items-center gap-1.5 font-semibold text-fg">
          <Server class="size-3.5 text-accent-2" />
          Direct SSE route
        </div>
        Streams OpenAI-compatible <code class="font-mono">/v1/chat/completions</code> chunks with
        <code class="font-mono">AbortController</code> stop support.
      {/if}
    </div>
  </Card>

  <Card title="Sampling" icon={SlidersHorizontal}>
    {#snippet actions()}
      <Button variant="ghost" size="sm" icon={SlidersHorizontal} onclick={onsampling}>Edit</Button>
    {/snippet}
    <div class="space-y-2.5 text-xs">
      <div class="flex items-center justify-between gap-2 border-b border-line pb-2.5">
        <span class="text-muted">temperature</span>
        <span class="font-mono text-fg">{temperature.toFixed(1)}</span>
      </div>
      <div class="flex items-center justify-between gap-2 border-b border-line pb-2.5">
        <span class="text-muted">top_p</span>
        <span class="font-mono text-fg">{topP.toFixed(2)}</span>
      </div>
      <div class="flex items-center justify-between gap-2 border-b border-line pb-2.5">
        <span class="text-muted">max_tokens</span>
        <span class="font-mono text-fg">{maxTokens}</span>
      </div>
      <div class="flex items-center justify-between gap-2">
        <span class="text-muted">seed</span>
        <span class="font-mono text-fg">{seed.trim() || "random"}</span>
      </div>
    </div>
    <div class="mt-3 flex items-start gap-1.5 text-[10.5px] text-muted-2">
      <Zap class="mt-0.5 size-3 shrink-0 text-accent" />
      Sampling is sent on the next request with top_p, max_tokens, temperature and optional seed.
    </div>
  </Card>

  <Card title="Session tools" icon={Globe}>
    <div class="space-y-2.5 text-xs">
      <div class="flex items-center justify-between gap-3 border-b border-line pb-2.5">
        <span class="inline-flex items-center gap-1.5 text-muted">
          <Globe class="size-3.5" />
          Web search
        </span>
        <span class="badge {webSearch ? 'badge-info' : 'badge-muted'}">
          {webSearch ? "On · Wikipedia + DDG" : "Off"}
        </span>
      </div>
      <div class="flex items-center justify-between gap-3 border-b border-line pb-2.5">
        <span class="inline-flex items-center gap-1.5 text-muted">
          <Pencil class="size-3.5" />
          System prompt
        </span>
        <button
          type="button"
          class="badge {systemActive ? 'badge-accent' : 'badge-muted'}"
          title="Edit system prompt"
          onclick={() => onsystem?.()}
        >
          {systemActive ? "Active" : "None"}
        </button>
      </div>
      <div class="flex items-center justify-between gap-3">
        <span class="inline-flex items-center gap-1.5 text-muted">
          <Paperclip class="size-3.5" />
          Attachments
        </span>
        <span class="font-mono text-fg">{attachmentsCount}/4</span>
      </div>
    </div>
    <p class="mt-3 text-[10.5px] leading-relaxed text-muted-2">
      Attach images or text/code files from the composer (or drag &amp; drop). Images are sent as
      multimodal content parts; text files become prompt context.
    </p>
  </Card>
</aside>
