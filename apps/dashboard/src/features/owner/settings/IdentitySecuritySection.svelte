<script lang="ts">
  import { KeyRound, RefreshCw, ShieldCheck, ShieldAlert, UserRound, Eye, LogOut } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import Card from "$components/Card.svelte";
  import { auth } from "$state/auth.svelte";
  import { ui } from "$state/ui.svelte";
  import { summarizeAdminSecurity, type SecurityCheck } from "./settings-helpers";

  let watchInput = $state("");
  let busy = $state(false);
  let adminStatus = $state<Record<string, unknown> | null>(null);
  let adminError = $state("");
  let loadingStatus = $state(false);

  const checks = $derived<SecurityCheck[]>(
    adminStatus ? summarizeAdminSecurity(adminStatus) : [],
  );

  const toneClass: Record<string, string> = {
    ok: "badge-ok",
    warn: "badge-warn",
    err: "badge-err",
    muted: "badge-muted",
  };

  async function loadAdminStatus(): Promise<void> {
    loadingStatus = true;
    adminError = "";
    try {
      adminStatus = (await auth.api.adminStatus()) as unknown as Record<string, unknown>;
    } catch (error) {
      adminStatus = null;
      const status = (error as { status?: number }).status;
      adminError =
        status === 401 || status === 403
          ? "Admin status requires an owner API key (401/403)."
          : "Node admin status unavailable (offline or not configured).";
    } finally {
      loadingStatus = false;
    }
  }

  async function connectNip07(): Promise<void> {
    busy = true;
    const ok = await auth.connectNip07();
    busy = false;
    if (ok) ui.toast("NIP-07 connected", { tone: "success", description: auth.npub ?? undefined });
    else ui.toast("NIP-07 unavailable", { tone: "error", description: auth.authError ?? undefined });
  }

  function connectWatch(): void {
    if (!watchInput.trim()) {
      ui.toast("Enter an npub first", { tone: "warning" });
      return;
    }
    if (auth.connectWatch(watchInput)) {
      watchInput = "";
      ui.toast("Watch mode enabled", { tone: "success", description: auth.npub ?? undefined });
    } else {
      ui.toast("Invalid public key", { tone: "error", description: auth.authError ?? undefined });
    }
  }

  function disconnect(): void {
    auth.disconnectIdentity();
    ui.toast("Identity disconnected", { tone: "info" });
  }

  function clearKey(): void {
    auth.clearApiKey(auth.activeEndpoint.id);
    ui.toast("API key cleared from session", { tone: "info" });
  }

  $effect(() => {
    void auth.activeEndpointId;
    void loadAdminStatus();
  });
</script>

<div class="space-y-5">
  <Card
    title="Identity & permissions"
    description="Signing identities never leave your browser. Raw nsec keys are never requested or stored."
    icon={UserRound}
  >
    <div class="flex flex-wrap items-center gap-2 rounded-[var(--radius-widget)] border border-line bg-surface px-3 py-2.5">
      {#if auth.mode === "none"}
        <Eye class="size-4 text-muted-2" />
        <span class="text-xs font-medium text-fg">No identity connected</span>
      {:else}
        <ShieldCheck class="size-4 text-[var(--ok)]" />
        <span class="text-xs font-medium text-fg">
          {auth.mode === "nip07" ? "NIP-07 signer" : "Watch-only identity"}
        </span>
      {/if}
      {#if auth.npub}
        <code class="max-w-full truncate font-mono text-[11px] text-muted">{auth.npub}</code>
      {/if}
      <Badge tone="accent">{auth.permissions.role}</Badge>
      {#if auth.mode !== "none"}
        <Button variant="outline" size="sm" icon={LogOut} onclick={disconnect} class="ml-auto">Disconnect</Button>
      {/if}
    </div>

    <div class="mt-4 grid gap-4 sm:grid-cols-2">
      <div class="rounded-[var(--radius-widget)] border border-line bg-surface p-4">
        <div class="flex items-center gap-2">
          <KeyRound class="size-4 text-accent" />
          <h3 class="text-xs font-semibold text-fg">NIP-07 browser extension</h3>
        </div>
        <p class="mt-1 text-[11px] leading-relaxed text-muted">
          Alby, nos2x, or Amber signs events without exposing the private key to the dashboard.
        </p>
        <div class="mt-3 flex flex-wrap items-center gap-2">
          <Button variant="primary" size="sm" loading={busy} onclick={connectNip07}>
            {auth.nip07Available ? "Connect NIP-07" : "Detect extension"}
          </Button>
          <span class="text-[10.5px] text-muted-2">
            {auth.nip07Available ? "Extension detected" : "No window.nostr found"}
          </span>
        </div>
      </div>

      <div class="rounded-[var(--radius-widget)] border border-line bg-surface p-4">
        <div class="flex items-center gap-2">
          <Eye class="size-4 text-accent" />
          <h3 class="text-xs font-semibold text-fg">Watch mode (read-only)</h3>
        </div>
        <p class="mt-1 text-[11px] leading-relaxed text-muted">
          Follow relays and inspect fleets with an npub. Never paste an nsec here.
        </p>
        <div class="mt-3 flex flex-wrap items-center gap-2">
          <input
            class="input min-w-[180px] flex-1 font-mono"
            placeholder="npub1…"
            bind:value={watchInput}
            aria-label="Watch npub"
          />
          <Button variant="outline" size="sm" onclick={connectWatch}>Watch</Button>
        </div>
        {#if auth.authError}
          <p class="mt-2 text-[11px] text-[var(--err)]" role="alert">{auth.authError}</p>
        {/if}
      </div>
    </div>

    <div class="mt-4 rounded-[var(--radius-widget)] border border-line bg-surface p-4">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div class="flex items-center gap-2">
          <ShieldAlert class="size-4 text-[var(--warn)]" />
          <h3 class="text-xs font-semibold text-fg">Node API key</h3>
        </div>
        <div class="flex items-center gap-2">
          <Badge tone={auth.apiKey ? "ok" : "muted"}>
            {auth.apiKey ? "Key in session" : "No key"}
          </Badge>
          {#if auth.apiKey}
            <Button variant="outline" size="sm" onclick={clearKey}>Clear key</Button>
          {/if}
        </div>
      </div>
      <p class="mt-1 text-[11px] leading-relaxed text-muted">
        API keys are kept in memory and sessionStorage only for
        <code class="font-mono text-[10.5px]"> {auth.activeEndpoint.label}</code>; values are never
        rendered or logged once saved. Add or update a key from the Endpoints tab.
      </p>
    </div>
  </Card>

  <Card
    title="Security summary"
    description="Read-only snapshot from /v1/admin/status. No secrets are ever displayed."
    icon={ShieldCheck}
  >
    <div class="mb-3 flex flex-wrap items-center gap-2">
      <Button variant="outline" size="sm" icon={RefreshCw} loading={loadingStatus} onclick={loadAdminStatus}>
        Refresh security summary
      </Button>
      {#if adminError}
        <span class="text-[11px] text-muted">{adminError}</span>
      {/if}
    </div>
    {#if checks.length > 0}
      <div class="grid gap-2 sm:grid-cols-2">
        {#each checks as check (check.label)}
          <div class="flex items-start justify-between gap-3 rounded-[var(--radius-widget)] border border-line bg-surface px-3 py-2.5">
            <span class="text-[11px] font-medium text-muted">{check.label}</span>
            <span class="min-w-0 break-words text-right text-[11px] font-semibold text-fg">{check.value}</span>
          </div>
        {/each}
      </div>
      <div class="mt-3 flex flex-wrap gap-1.5">
        {#each checks as check (check.label)}
          <span class="badge {toneClass[check.tone]}">{check.label}</span>
        {/each}
      </div>
    {:else if !loadingStatus}
      <p class="text-xs text-muted-2">No admin status loaded yet. Connect a node endpoint to inspect readiness, auth mode, CORS and limits.</p>
    {/if}
  </Card>
</div>
