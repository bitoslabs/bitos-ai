<script lang="ts">
  import {
    Eye,
    EyeOff,
    KeyRound,
    LockKeyhole,
    LogOut,
    QrCode,
    ShieldAlert,
    ShieldCheck,
    Smartphone,
    UserPlus,
    UserRound,
  } from "@lucide/svelte";
  import Modal from "$components/Modal.svelte";
  import Tabs from "$components/Tabs.svelte";
  import { router } from "$lib/router.svelte";
  import { auth } from "$state/auth.svelte";
  import { ui } from "$state/ui.svelte";
  import CreateNostrAccount from "./CreateNostrAccount.svelte";
  import LoginQrPanel from "./LoginQrPanel.svelte";

  type AuthTab = "nip07" | "remote" | "nsec" | "watch" | "node";
  type RemoteMode = "qr" | "bunker";

  let {
    open = $bindable(false),
  }: {
    open?: boolean;
  } = $props();

  let tab = $state<AuthTab>("nip07");
  let remoteMode = $state<RemoteMode>("qr");
  let showCreate = $state(false);

  let bunkerInput = $state("");
  let bunkerAuthUrl = $state("");
  let nsecInput = $state("");
  let backupPassword = $state("");
  let showNsec = $state(false);
  let npubInput = $state("");

  let endpointId = $state("new");
  let endpointLabel = $state("");
  let endpointUrl = $state("http://127.0.0.1:8080");
  let apiKeyInput = $state("");
  let busy = $state(false);
  let localError = $state<string | null>(null);

  const isEncryptedBackup = $derived(nsecInput.trim().startsWith("ncryptsec1"));
  const pastedNsecInWatch = $derived(/^nsec1/i.test(npubInput.trim()));

  const tabs = [
    { id: "nip07", label: "Extension" },
    { id: "remote", label: "Remote / QR" },
    { id: "nsec", label: "Local Key" },
    { id: "watch", label: "Watch" },
    { id: "node", label: "Node Key" },
  ];

  // Auto-select Remote / QR on mobile browsers where NIP-07 extensions rarely exist.
  $effect(() => {
    if (typeof navigator !== "undefined" && /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent)) {
      tab = "remote";
    }
  });

  function switchTab(next: string): void {
    tab = next as AuthTab;
    showCreate = false;
    localError = null;
    bunkerAuthUrl = "";
  }

  function finishSignIn(title: string): void {
    nsecInput = "";
    backupPassword = "";
    showNsec = false;
    localError = null;
    showCreate = false;
    ui.toast(title, { tone: "success", description: auth.npub ?? undefined });
    open = false;
  }

  async function connectNip07(): Promise<void> {
    busy = true;
    localError = null;
    const ok = await auth.connectNip07();
    busy = false;
    if (ok) {
      finishSignIn("Signed in with NIP-07");
    } else {
      localError = auth.authError ?? "NIP-07 extension unavailable.";
      ui.toast("NIP-07 unavailable", { tone: "error", description: localError });
    }
  }

  async function connectBunker(): Promise<void> {
    const value = bunkerInput.trim();
    if (!value) {
      localError = "Enter a bunker:// URI or NIP-05 identifier.";
      return;
    }
    busy = true;
    localError = null;
    bunkerAuthUrl = "";
    const ok = await auth.connectRemoteBunker(value, {
      onAuthUrl: (url) => {
        bunkerAuthUrl = url;
        window.open(url, "_blank", "noopener,noreferrer");
      },
    });
    busy = false;
    if (ok) {
      bunkerInput = "";
      finishSignIn("Connected remote signer");
    } else {
      localError = auth.authError ?? "Remote signer connection failed.";
      ui.toast("Remote signer failed", { tone: "error", description: localError });
    }
  }

  function connectLocalKey(): void {
    localError = null;
    const value = nsecInput.trim();
    if (!value) {
      localError = "Paste an nsec1… private key or ncryptsec1… encrypted backup.";
      return;
    }
    if (value.startsWith("ncryptsec1")) {
      if (!backupPassword) {
        localError = "Enter the passphrase for your encrypted backup.";
        return;
      }
      if (auth.connectNcryptsec(value, backupPassword)) {
        finishSignIn("Unlocked encrypted backup");
      } else {
        localError = auth.authError ?? "Failed to decrypt backup.";
      }
      return;
    }
    if (auth.connectNsec(value)) {
      finishSignIn("Signed in with local key");
    } else {
      localError = auth.authError ?? "Invalid nsec private key.";
    }
  }

  function connectWatch(): void {
    localError = null;
    if (auth.connectWatch(npubInput)) {
      npubInput = "";
      finishSignIn("Watch mode enabled");
    } else {
      localError = auth.authError ?? "Invalid npub or hex public key.";
    }
  }

  function saveEndpoint(): void {
    localError = null;
    const id = endpointId === "new" ? `ep_${Date.now().toString(36)}` : endpointId;
    const hadKey = Boolean(apiKeyInput.trim());
    const ok = auth.saveEndpoint({
      id,
      label: endpointLabel || endpointUrl,
      baseUrl: endpointUrl,
      apiKey: apiKeyInput,
      scope: "owner",
    });
    if (!ok) {
      localError = auth.authError ?? "Invalid endpoint URL.";
      ui.toast("Invalid endpoint", { tone: "error", description: localError });
      return;
    }
    auth.setActiveEndpoint(id);
    apiKeyInput = "";
    ui.toast("Node endpoint saved", {
      tone: "success",
      description: hadKey ? "API key stored for this session only." : "No API key set.",
    });
    open = false;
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

  function segmentClass(selected: boolean): string {
    return selected
      ? "bg-panel text-fg shadow-xs ring-1 ring-black/5"
      : "text-muted hover:text-fg";
  }
</script>

<Modal
  bind:open
  title="Identity & Authentication"
  description="Sign in with a NIP-07 extension, pair a mobile signer via QR or bunker://, use a local nsec/ncryptsec key in memory, or watch a public key."
  size="lg"
>
  {#if auth.mode !== "none" || auth.apiKey}
    <div
      class="mb-4 flex flex-wrap items-center gap-2 rounded-[var(--radius-widget)] border border-line bg-surface px-3 py-2.5"
    >
      <ShieldCheck class="size-4 text-[var(--ok)]" />
      <span class="text-xs font-medium text-fg">{auth.signerLabel}</span>
      {#if auth.mode === "nsec"}
        <span class="badge badge-warn">in-memory</span>
      {/if}
      {#if auth.npub}
        <code class="max-w-[200px] truncate font-mono text-[11px] text-muted" title={auth.npub}>
          {auth.npub}
        </code>
      {/if}
      <span class="badge badge-accent uppercase">{auth.permissions.role}</span>
      {#if auth.apiKey}
        <span class="badge badge-ok">API key</span>
      {/if}
      <div class="ml-auto flex items-center gap-2">
        {#if auth.mode !== "none"}
          <button
            type="button"
            class="btn btn-ghost btn-sm"
            onclick={() => {
              open = false;
              router.navigate("/settings/identity");
            }}
          >
            Profile
          </button>
        {/if}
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

  {#if showCreate}
    <CreateNostrAccount
      onBack={() => (showCreate = false)}
      onSuccess={() => finishSignIn("New identity active")}
    />
  {:else}
    <Tabs {tabs} active={tab} onchange={switchTab} size="sm" />

    <div class="mt-4 space-y-4">
      {#if localError}
        <div
          class="flex items-start gap-2 rounded-[var(--radius-widget)] border border-[var(--err-border)] bg-[var(--err-soft)] px-3 py-2.5 text-xs text-[var(--err)]"
          role="alert"
        >
          <ShieldAlert class="mt-0.5 size-4 shrink-0" />
          <span>{localError}</span>
        </div>
      {/if}

      {#if tab === "nip07"}
        <div class="rounded-[var(--radius-widget)] border border-line bg-surface p-4">
          <div class="flex items-start gap-3">
            <span class="icon-box size-9 shrink-0 text-accent"><KeyRound class="size-4" /></span>
            <div class="min-w-0 flex-1">
              <div class="flex flex-wrap items-center gap-2">
                <h3 class="text-sm font-semibold text-fg">Browser extension signer</h3>
                <span class="badge badge-ok">Recommended</span>
              </div>
              <p class="mt-1 text-xs leading-relaxed text-muted">
                Works with Alby, nos2x, or Amber. Your private key stays inside the extension and
                supports NIP-44 E2EE directly.
              </p>
              <div class="mt-3 flex flex-wrap items-center gap-2.5">
                <button
                  type="button"
                  class="btn btn-primary btn-sm"
                  disabled={busy}
                  onclick={connectNip07}
                >
                  {busy ? "Connecting…" : auth.nip07Available ? "Connect NIP-07" : "Detect extension"}
                </button>
                <span class="text-[11px] text-muted-2">
                  {auth.nip07Available ? "Extension detected" : "No window.nostr found"}
                </span>
              </div>
              <p class="mt-3 text-[11px] text-muted-2">
                On mobile or no extension?
                <button
                  type="button"
                  class="font-medium text-accent underline underline-offset-2"
                  onclick={() => switchTab("remote")}
                >
                  Pair a remote signer with QR
                </button>.
              </p>
            </div>
          </div>
        </div>
      {:else if tab === "remote"}
        <div class="space-y-4 rounded-[var(--radius-widget)] border border-line bg-surface p-4">
          <div
            class="flex rounded-[var(--radius-control)] border border-line bg-surface-2 p-1"
            role="group"
            aria-label="Remote signer method"
          >
            <button
              type="button"
              class="flex flex-1 items-center justify-center gap-1.5 rounded-[calc(var(--radius-control)-2px)] px-3 py-1.5 text-xs font-semibold transition {segmentClass(
                remoteMode === 'qr',
              )}"
              aria-pressed={remoteMode === "qr"}
              onclick={() => {
                remoteMode = "qr";
                localError = null;
              }}
            >
              <QrCode class="size-3.5" />
              Scan QR Code
            </button>
            <button
              type="button"
              class="flex flex-1 items-center justify-center gap-1.5 rounded-[calc(var(--radius-control)-2px)] px-3 py-1.5 text-xs font-semibold transition {segmentClass(
                remoteMode === 'bunker',
              )}"
              aria-pressed={remoteMode === "bunker"}
              onclick={() => {
                remoteMode = "bunker";
                localError = null;
              }}
            >
              <Smartphone class="size-3.5" />
              bunker:// or NIP-05
            </button>
          </div>

          {#if remoteMode === "qr"}
            <LoginQrPanel onSuccess={() => finishSignIn("Connected via QR signer")} />
          {:else}
            <form
              class="space-y-3"
              onsubmit={(event) => {
                event.preventDefault();
                void connectBunker();
              }}
            >
              <label class="block">
                <span class="mb-1 block text-[11px] font-medium text-muted">
                  Bunker URI or NIP-05 identifier
                </span>
                <input
                  class="input font-mono text-xs"
                  placeholder="bunker://… or name@domain.com"
                  autocomplete="off"
                  spellcheck="false"
                  bind:value={bunkerInput}
                />
              </label>
              <button
                type="submit"
                class="btn btn-primary btn-sm"
                disabled={busy || !bunkerInput.trim()}
              >
                {busy ? "Pairing…" : "Connect remote signer"}
              </button>
              {#if bunkerAuthUrl}
                <p class="text-xs text-muted-2">
                  Approval page opened.
                  <a
                    href={bunkerAuthUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                    class="font-medium text-accent underline underline-offset-2"
                  >
                    Open here
                  </a>.
                </p>
              {/if}
              <p class="text-[11px] leading-relaxed text-muted-2">
                Compatible with NIP-46 signers such as nsec.app, Amber, and Primal. Your key never
                leaves the remote signer.
              </p>
            </form>
          {/if}
        </div>
      {:else if tab === "nsec"}
        <div class="space-y-3 rounded-[var(--radius-widget)] border border-line bg-surface p-4">
          <div class="flex items-start justify-between gap-2">
            <div class="flex items-center gap-2">
              <LockKeyhole class="size-4 text-accent" />
              <h3 class="text-sm font-semibold text-fg">Local key (in-memory only)</h3>
            </div>
            <button
              type="button"
              class="btn btn-outline btn-sm"
              onclick={() => {
                localError = null;
                showCreate = true;
              }}
            >
              <UserPlus class="size-3.5" />
              Create new
            </button>
          </div>

          <form
            class="space-y-3"
            onsubmit={(event) => {
              event.preventDefault();
              connectLocalKey();
            }}
          >
            <label class="block">
              <span class="mb-1 block text-[11px] font-medium text-muted">
                Private key (<code class="font-mono">nsec1…</code>) or encrypted backup (<code
                  class="font-mono">ncryptsec1…</code
                >)
              </span>
              <div class="flex items-center gap-1.5">
                <input
                  class="input min-w-0 font-mono text-xs"
                  type={showNsec ? "text" : "password"}
                  autocomplete="off"
                  spellcheck="false"
                  placeholder="nsec1… or ncryptsec1…"
                  bind:value={nsecInput}
                />
                <button
                  type="button"
                  class="btn btn-ghost btn-sm shrink-0"
                  aria-label={showNsec ? "Hide private key" : "Show private key"}
                  onclick={() => (showNsec = !showNsec)}
                >
                  {#if showNsec}
                    <EyeOff class="size-3.5" />
                  {:else}
                    <Eye class="size-3.5" />
                  {/if}
                </button>
              </div>
            </label>

            {#if isEncryptedBackup}
              <label class="block">
                <span class="mb-1 block text-[11px] font-medium text-muted">
                  Backup passphrase (NIP-49)
                </span>
                <input
                  class="input font-mono text-xs"
                  type="password"
                  autocomplete="off"
                  placeholder="Enter passphrase to decrypt"
                  bind:value={backupPassword}
                />
              </label>
            {/if}

            <div class="flex flex-wrap items-center gap-2">
              <button
                type="submit"
                class="btn btn-primary btn-sm"
                disabled={!nsecInput.trim() || (isEncryptedBackup && !backupPassword)}
              >
                {isEncryptedBackup ? "Decrypt & sign in" : "Sign in with key"}
              </button>
              <span class="text-[11px] text-muted-2">
                Never written to localStorage or sessionStorage; cleared on reload or disconnect.
              </span>
            </div>
          </form>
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
            <span class="mb-1 block text-[11px] font-medium text-muted">
              Public key (npub or hex)
            </span>
            <input class="input font-mono text-xs" placeholder="npub1…" bind:value={npubInput} />
          </label>
          {#if pastedNsecInWatch}
            <div
              class="flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-widget)] border border-[var(--warn-border)] bg-warn-soft px-3 py-2 text-[11px] text-[var(--warn)]"
            >
              <span>That looks like a private key (<code class="font-mono">nsec1…</code>).</span>
              <button
                type="button"
                class="font-semibold underline underline-offset-2"
                onclick={() => {
                  nsecInput = npubInput.trim();
                  npubInput = "";
                  switchTab("nsec");
                }}
              >
                Switch to Local Key tab
              </button>
            </div>
          {/if}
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
              <input
                class="input font-mono text-xs"
                placeholder="http://127.0.0.1:8080"
                bind:value={endpointUrl}
              />
            </label>
            <label class="block sm:col-span-2">
              <span class="mb-1 block text-[11px] font-medium text-muted">
                API key (optional · session only)
              </span>
              <input
                class="input font-mono text-xs"
                type="password"
                autocomplete="off"
                placeholder="Bearer token for owner/admin scope"
                bind:value={apiKeyInput}
              />
            </label>
          </div>
          <div class="flex flex-wrap items-center gap-2">
            <button type="button" class="btn btn-primary btn-sm" onclick={saveEndpoint}>
              Save endpoint
            </button>
            <span class="text-[11px] text-muted-2">
              Stored in sessionStorage only; never written to localStorage.
            </span>
          </div>
        </div>
      {/if}

      <div
        class="flex items-start gap-2 rounded-[var(--radius-widget)] border border-[var(--warn-border)] bg-warn-soft px-3 py-2.5"
      >
        <ShieldAlert class="mt-0.5 size-4 shrink-0 text-[var(--warn)]" />
        <p class="text-[11px] leading-relaxed text-[var(--warn)]">
          {#if tab === "nsec"}
            Prefer a <strong>NIP-07 extension</strong> or <strong>Remote / QR signer</strong> for
            daily use. Local keys stay strictly in RAM (zeroed on disconnect) and are never logged
            or persisted.
          {:else}
            Extension and Remote/QR signers keep your private key off this device. API keys and NWC
            URIs stay in memory/sessionStorage only and are never logged.
          {/if}
        </p>
      </div>
    </div>
  {/if}
</Modal>
