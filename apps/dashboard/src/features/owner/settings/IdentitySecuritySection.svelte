<script lang="ts">
  import {
    Eye,
    KeyRound,
    LogOut,
    RefreshCw,
    ShieldAlert,
    ShieldCheck,
    UserRound,
  } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import SettingsRow from "$components/SettingsRow.svelte";
  import SettingsSection from "$components/SettingsSection.svelte";
  import { auth } from "$state/auth.svelte";
  import { ui } from "$state/ui.svelte";
  import { summarizeAdminSecurity, type SecurityCheck } from "./settings-helpers";

  let watchInput = $state("");
  let busy = $state(false);
  let adminStatus = $state<Record<string, unknown> | null>(null);
  let adminError = $state("");
  let loadingStatus = $state(false);

  const checks = $derived<SecurityCheck[]>(adminStatus ? summarizeAdminSecurity(adminStatus) : []);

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
    if (auth.apiKey) {
      void loadAdminStatus();
    } else {
      adminStatus = null;
      adminError = "Add an owner API key for this endpoint (Endpoints tab) to load the security summary.";
    }
  });
</script>

<div class="space-y-9">
  <SettingsSection
    title="Identity & permissions"
    description="Signing identities never leave your browser. Raw nsec keys are never requested or stored."
  >
    <SettingsRow
      label="Current identity"
      description="Identity mode, public key and effective permission scope for node actions."
    >
      <div class="flex flex-wrap items-center gap-2">
        {#if auth.mode === "none"}
          <span class="inline-flex items-center gap-1.5 text-xs font-medium text-muted">
            <Eye class="size-3.5" />
            No identity connected
          </span>
        {:else}
          <span class="inline-flex items-center gap-1.5 text-xs font-medium text-fg">
            <ShieldCheck class="size-3.5 text-[var(--ok)]" />
            {auth.mode === "nip07" ? "NIP-07 signer" : "Watch-only identity"}
          </span>
        {/if}
        {#if auth.npub}
          <code class="max-w-[180px] truncate font-mono text-[11px] text-muted" title={auth.npub}>
            {auth.npub}
          </code>
        {/if}
        <Badge tone="accent">{auth.permissions.role}</Badge>
        {#if auth.mode !== "none"}
          <Button variant="outline" size="sm" icon={LogOut} onclick={disconnect}>Disconnect</Button>
        {/if}
      </div>
    </SettingsRow>

    <SettingsRow
      label="NIP-07 browser extension"
      description="Alby, nos2x or Amber signs events without exposing the private key to the dashboard."
    >
      <span class="text-[10.5px] text-muted-2">
        {auth.nip07Available ? "Extension detected" : "No window.nostr found"}
      </span>
      <Button
        variant="primary"
        size="sm"
        icon={KeyRound}
        loading={busy}
        onclick={connectNip07}
      >
        {auth.nip07Available ? "Connect NIP-07" : "Detect extension"}
      </Button>
    </SettingsRow>

    <SettingsRow
      label="Watch mode (read-only)"
      description="Follow relays and inspect fleets with an npub. Never paste a raw nsec here."
    >
      <div class="flex flex-col items-end gap-1.5">
        <div class="flex flex-wrap items-center gap-2">
          <input
            class="input h-9 w-56 font-mono"
            placeholder="npub1…"
            bind:value={watchInput}
            aria-label="Watch npub"
          />
          <Button variant="outline" size="sm" icon={UserRound} onclick={connectWatch}>Watch</Button>
        </div>
        {#if auth.authError}
          <p class="max-w-[280px] text-right text-[10.5px] text-[var(--err)]" role="alert">
            {auth.authError}
          </p>
        {/if}
      </div>
    </SettingsRow>

    <SettingsRow
      label="Node API key"
      description={`Kept in memory and sessionStorage only for ${auth.activeEndpoint.label}; values are never rendered or logged once saved.`}
    >
      <Badge tone={auth.apiKey ? "ok" : "muted"}>
        <ShieldAlert class="size-3" />
        {auth.apiKey ? "Key in session" : "No key"}
      </Badge>
      {#if auth.apiKey}
        <Button variant="outline" size="sm" onclick={clearKey}>Clear key</Button>
      {/if}
    </SettingsRow>
  </SettingsSection>

  <SettingsSection
    title="Security summary"
    description="Read-only snapshot from /v1/admin/status. No secrets are ever displayed."
  >
    {#snippet actions()}
      <Button
        variant="outline"
        size="sm"
        icon={RefreshCw}
        loading={loadingStatus}
        onclick={loadAdminStatus}
      >
        Refresh
      </Button>
    {/snippet}

    {#if checks.length > 0}
      {#each checks as check (check.label)}
        <SettingsRow label={check.label}>
          <span class="badge {toneClass[check.tone]}">{check.value}</span>
        </SettingsRow>
      {/each}
    {:else if loadingStatus}
      <SettingsRow label="Loading security summary…" description="Probing /v1/admin/status" />
    {:else}
      <SettingsRow
        label="No admin status loaded"
        description={adminError ||
          "Connect a node endpoint to inspect readiness, auth mode, CORS and limits."}
      />
    {/if}
  </SettingsSection>
</div>
