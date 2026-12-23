<script lang="ts">
  import {
    Copy,
    Download,
    Eye,
    KeyRound,
    LockKeyhole,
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
  import { encryptNostrBackup, type EncryptedNostrBackup } from "$services/nostr-auth";
  import { auth } from "$state/auth.svelte";
  import { ui } from "$state/ui.svelte";
  import ProfileCard from "./ProfileCard.svelte";
  import { summarizeAdminSecurity, type SecurityCheck } from "./settings-helpers";

  let watchInput = $state("");
  let busy = $state(false);
  let adminStatus = $state<Record<string, unknown> | null>(null);
  let adminError = $state("");
  let loadingStatus = $state(false);

  // NIP-49 encrypted backup tool state (never persisted or logged).
  let backupNsec = $state("");
  let backupPassword = $state("");
  let backupConfirm = $state("");
  let backupError = $state("");
  let backupCreating = $state(false);
  let backupResult = $state<EncryptedNostrBackup | null>(null);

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

  async function createEncryptedBackup(): Promise<void> {
    backupError = "";
    if (!backupNsec.trim()) {
      backupError = "Paste your nsec1… private key first.";
      return;
    }
    if (backupPassword.length < 8) {
      backupError = "Passphrase must be at least 8 characters.";
      return;
    }
    if (backupPassword !== backupConfirm) {
      backupError = "Passphrases do not match.";
      return;
    }
    backupCreating = true;
    try {
      await new Promise<void>((resolve) => setTimeout(resolve, 16));
      backupResult = encryptNostrBackup(backupNsec.trim(), backupPassword);
      backupNsec = "";
      backupPassword = "";
      backupConfirm = "";
      ui.toast("Encrypted backup created", { tone: "success" });
    } catch (error) {
      backupError = error instanceof Error ? error.message : "Failed to encrypt backup.";
    } finally {
      backupCreating = false;
    }
  }

  function downloadBackup(): void {
    if (!backupResult) return;
    const blob = new Blob([`${backupResult.ncryptsec}\n`], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `bitos-nostr-backup-${backupResult.pubkey.slice(0, 8)}.ncryptsec`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
    ui.toast("Encrypted backup downloaded", { tone: "success" });
  }

  async function copyBackup(): Promise<void> {
    if (!backupResult) return;
    try {
      await navigator.clipboard.writeText(backupResult.ncryptsec);
      ui.toast("ncryptsec copied", { tone: "success" });
    } catch {
      ui.toast("Copy failed", { tone: "error" });
    }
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
  {#if auth.mode !== "none"}
    <ProfileCard />
  {/if}

  <SettingsSection
    title="Identity & permissions"
    description="Use NIP-07, pair a remote signer via QR or bunker://, or import a local nsec/ncryptsec key in memory only."
  >
    {#snippet actions()}
      <Button
        variant="outline"
        size="sm"
        icon={KeyRound}
        onclick={() => (ui.authDialogOpen = true)}
      >
        Remote / QR / Key
      </Button>
    {/snippet}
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
            {auth.signerLabel}
          </span>
          {#if auth.mode === "nsec"}
            <Badge tone="warn">in-memory</Badge>
          {/if}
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
    title="Encrypted key backup (NIP-49)"
    description="Encrypt an existing nsec1… key with a passphrase locally in your browser. Inputs are cleared immediately after export."
  >
    <SettingsRow label="Private key (nsec)" description="Cleared from memory after encryption.">
      <input
        class="input h-9 w-64 font-mono text-xs"
        type="password"
        autocomplete="off"
        placeholder="nsec1…"
        bind:value={backupNsec}
        aria-label="Private key nsec for backup"
      />
    </SettingsRow>

    <SettingsRow label="Backup passphrase" description="At least 8 characters. Keep it safe — it cannot be reset.">
      <div class="flex w-full flex-col gap-2 sm:w-64">
        <input
          class="input h-9 w-full font-mono text-xs"
          type="password"
          autocomplete="new-password"
          placeholder="Passphrase (min 8 chars)"
          bind:value={backupPassword}
          aria-label="Backup passphrase"
        />
        <input
          class="input h-9 w-full font-mono text-xs"
          type="password"
          autocomplete="new-password"
          placeholder="Confirm passphrase"
          bind:value={backupConfirm}
          aria-label="Confirm backup passphrase"
        />
      </div>
    </SettingsRow>

    <SettingsRow label="Export backup" description="Produces a portable .ncryptsec file you can re-import anytime.">
      <Button
        variant="outline"
        size="sm"
        icon={LockKeyhole}
        loading={backupCreating}
        disabled={!backupNsec.trim() || backupPassword.length < 8 || backupConfirm.length < 8}
        onclick={() => void createEncryptedBackup()}
      >
        Create .ncryptsec
      </Button>
    </SettingsRow>

    {#if backupError}
      <p class="py-2 text-xs text-[var(--err)]" role="alert">{backupError}</p>
    {/if}

    {#if backupResult}
      <div class="mt-3 rounded-[var(--radius-widget)] border border-[var(--ok-border)] bg-[var(--ok-soft)] p-3.5">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <span class="text-xs font-semibold text-[var(--ok)]">Encrypted backup ready</span>
          <div class="flex items-center gap-1.5">
            <Button variant="outline" size="sm" icon={Copy} onclick={() => void copyBackup()}>Copy</Button>
            <Button variant="outline" size="sm" icon={Download} onclick={downloadBackup}>Download</Button>
          </div>
        </div>
        <p class="mt-2 break-all rounded-[var(--radius-widget)] bg-panel px-3 py-2 font-mono text-[11px] text-fg">
          {backupResult.ncryptsec}
        </p>
      </div>
    {/if}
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
