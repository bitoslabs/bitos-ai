<script lang="ts">
  import { KeyRound, LogOut, ShieldAlert, ShieldCheck, UserRound, Eye } from "@lucide/svelte";
  import Modal from "$components/Modal.svelte";
  import Tabs from "$components/Tabs.svelte";
  import { ui } from "$state/ui.svelte";
  import { auth } from "$state/auth.svelte";

  let {
    open = $bindable(false),
  }: {
    open?: boolean;
  } = $props();

  let tab = $state("nip07");
  let npubInput = $state("");
  let endpointId = $state("new");
  let endpointLabel = $state("");
  let endpointUrl = $state("http://127.0.0.1:8080");
  let apiKeyInput = $state("");
  let busy = $state(false);

  const tabs = [
    { id: "nip07", label: "NIP-07 Extension" },
    { id: "watch", label: "Watch npub" },
    { id: "node", label: "Node API Key" },
  ];

  async function connectNip07(): Promise<void> {
    busy = true;
    const ok = await auth.connectNip07();
    busy = false;
    if (ok) {
      ui.toast("Signed in with NIP-07", { tone: "success", description: auth.npub ?? undefined });
      open = false;
    } else if (auth.authError) {
      ui.toast("NIP-07 unavailable", { tone: "error", description: auth.authError });
    }
  }

  function connectWatch(): void {
    if (auth.connectWatch(npubInput)) {
      ui.toast("Watch mode enabled", { tone: "success", description: auth.npub ?? undefined });
      open = false;
    } else if (auth.authError) {
      ui.toast("Invalid npub", { tone: "error", description: auth.authError });
    }
  }

  function saveEndpoint(): void {
    const id = endpointId === "new" ? `ep_${Date.now().toString(36)}` : endpointId;
    const ok = auth.saveEndpoint({
      id,
      label: endpointLabel || endpointUrl,
      baseUrl: endpointUrl,
      apiKey: apiKeyInput,
      scope: "owner",
    });
    if (!ok) {
      ui.toast("Invalid endpoint", { tone: "error", description: auth.authError ?? undefined });
      return;
    }
    auth.setActiveEndpoint(id);
    apiKeyInput = "";
    if (tab === "node") {
      ui.toast("Node endpoint saved", {
        tone: "success",
        description: apiKeyInput ? "API key stored for this session only." : "No API key set.",
      });
      open = false;
    }
  }

  function selectSavedEndpoint(id: string): void {
    endpointId = id;
    const ep = auth.endpoints.find((e) => e.id === id);
    if (ep) {
      endpointLabel = ep.label;
      endpointUrl = ep.baseUrl;
    }
    apiKeyInput = "";
  }

  function disconnect(): void {
    auth.disconnectIdentity();
    ui.toast("Identity disconnected", { tone: "info" });
  }

  function clearApiKey(): void {
    auth.clearApiKey(auth.activeEndpoint.id);
    ui.toast("API key cleared from session", { tone: "info" });
  }
</script>

<Modal bind:open title="Identity & Authentication" description="Connect a NIP-07 signer, follow a public key in watch mode, or attach a node API key for owner actions." size="lg">
  {#if auth.mode !== "none" || auth.apiKey}
    <div class="mb-4 flex flex-wrap items-center gap-2 rounded-[var(--radius-widget)] border border-line bg-surface px-3 py-2.5">
      <ShieldCheck class="size-4 text-[var(--ok)]" />
      <span class="text-xs font-medium text-fg">
        {auth.mode === "nip07" ? "NIP-07 signer connected" : auth.mode === "watch" ? "Watch-only identity" : "No identity"}
      </span>
      {#if auth.npub}
        <code class="font-mono text-[11px] text-muted">{auth.npub}</code>
      {/if}
      <span class="badge badge-accent uppercase">{auth.permissions.role}</span>
      {#if auth.apiKey}
        <span class="badge badge-ok">API key in session</span>
      {/if}
      <div class="ml-auto flex items-center gap-2">
        {#if auth.apiKey}
          <button type="button" class="btn btn-ghost btn-sm" onclick={clearApiKey}>Clear key</button>
        {/if}
        {#if auth.mode !== "none"}
          <button type="button" class="btn btn-outline btn-sm" onclick={disconnect}>
            <LogOut class="size-3.5" /> Disconnect
          </button>
        {/if}
      </div>
    </div>
  {/if}

  <Tabs {tabs} active={tab} onchange={(id) => (tab = id)} size="sm" />

  <div class="mt-4 space-y-4">
    {#if tab === "nip07"}
      <div class="rounded-[var(--radius-widget)] border border-line bg-surface p-4">
        <div class="flex items-start gap-3">
          <span class="icon-box size-9 shrink-0 text-accent"><KeyRound class="size-4" /></span>
          <div class="min-w-0">
            <h3 class="text-sm font-semibold text-fg">Browser extension signer</h3>
            <p class="mt-1 text-xs leading-relaxed text-muted">
              Works with Alby, nos2x, or Amber. Your private key stays inside the extension and never enters this app.
            </p>
            <div class="mt-3 flex flex-wrap items-center gap-2">
              <button type="button" class="btn btn-primary btn-sm" disabled={busy} onclick={connectNip07}>
                {busy ? "Connecting…" : auth.nip07Available ? "Connect NIP-07" : "Detect extension"}
              </button>
              <span class="text-[11px] text-muted-2">
                {auth.nip07Available ? "Extension detected" : "No window.nostr found"}
              </span>
            </div>
          </div>
        </div>
      </div>
    {:else if tab === "watch"}
      <div class="space-y-3 rounded-[var(--radius-widget)] border border-line bg-surface p-4">
        <div class="flex items-center gap-2">
          <Eye class="size-4 text-accent" />
          <h3 class="text-sm font-semibold text-fg">Read-only watch mode</h3>
        </div>
        <p class="text-xs leading-relaxed text-muted">
          Follow relays and inspect fleets safely with a public key only.
        </p>
        <label class="block">
          <span class="mb-1 block text-[11px] font-medium text-muted">Public key (npub or hex)</span>
          <input class="input font-mono" placeholder="npub1…" bind:value={npubInput} />
        </label>
        <button type="button" class="btn btn-primary btn-sm" onclick={connectWatch}>
          <Eye class="size-3.5" /> Start watching
        </button>
      </div>
    {:else}
      <div class="space-y-3 rounded-[var(--radius-widget)] border border-line bg-surface p-4">
        <div class="flex items-center gap-2">
          <UserRound class="size-4 text-accent" />
          <h3 class="text-sm font-semibold text-fg">bitos-ai serve endpoint</h3>
        </div>
        <div class="grid gap-3 sm:grid-cols-2">
          <label class="block">
            <span class="mb-1 block text-[11px] font-medium text-muted">Saved endpoint</span>
            <select
              class="input"
              value={endpointId}
              onchange={(e) => selectSavedEndpoint((e.currentTarget as HTMLSelectElement).value)}
            >
              <option value="new">+ New endpoint</option>
              {#each auth.endpoints as ep (ep.id)}
                <option value={ep.id}>{ep.label} · {ep.baseUrl}</option>
              {/each}
            </select>
          </label>
          <label class="block">
            <span class="mb-1 block text-[11px] font-medium text-muted">Label</span>
            <input class="input" placeholder="Local Node" bind:value={endpointLabel} />
          </label>
          <label class="block sm:col-span-2">
            <span class="mb-1 block text-[11px] font-medium text-muted">Base URL</span>
            <input class="input font-mono" placeholder="http://127.0.0.1:8080" bind:value={endpointUrl} />
          </label>
          <label class="block sm:col-span-2">
            <span class="mb-1 block text-[11px] font-medium text-muted">API key (optional · session only)</span>
            <input class="input font-mono" type="password" autocomplete="off" placeholder="Bearer token for owner/admin scope" bind:value={apiKeyInput} />
          </label>
        </div>
        <div class="flex flex-wrap items-center gap-2">
          <button type="button" class="btn btn-primary btn-sm" onclick={saveEndpoint}>Save endpoint</button>
          <span class="text-[11px] text-muted-2">Stored in sessionStorage only; never written to localStorage.</span>
        </div>
      </div>
    {/if}

    <div class="flex items-start gap-2 rounded-[var(--radius-widget)] border border-[var(--warn-border)] bg-warn-soft px-3 py-2.5">
      <ShieldAlert class="mt-0.5 size-4 shrink-0 text-[var(--warn)]" />
      <p class="text-[11px] leading-relaxed text-[var(--warn)]">
        Never paste a raw <code class="font-mono">nsec</code> private key into this dashboard. Use a NIP-07 signer or watch mode.
        API keys and NWC URIs stay in memory/sessionStorage only and are never logged.
      </p>
    </div>
  </div>
</Modal>
