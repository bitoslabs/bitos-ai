<script lang="ts">
  import {
    ArrowLeft,
    ArrowRight,
    Check,
    Copy,
    Download,
    Eye,
    EyeOff,
    LockKeyhole,
    RefreshCw,
    ShieldAlert,
  } from "@lucide/svelte";
  import {
    type EncryptedNostrBackup,
    type GeneratedNostrIdentity,
    encryptNostrBackup,
    generateNostrIdentity,
  } from "$services/nostr-auth";
  import { auth } from "$state/auth.svelte";
  import { ui } from "$state/ui.svelte";

  let {
    onBack,
    onSuccess,
  }: {
    onBack?: () => void;
    onSuccess?: () => void;
  } = $props();

  let identity = $state<GeneratedNostrIdentity | null>(null);
  let revealed = $state(false);
  let confirmed = $state(false);
  let signingIn = $state(false);
  let error = $state("");
  let backupPassword = $state("");
  let backupError = $state("");
  let encryptedBackup = $state<EncryptedNostrBackup | null>(null);
  let copiedField = $state<"npub" | "nsec" | "ncryptsec" | null>(null);
  let copiedTimer: ReturnType<typeof setTimeout> | null = null;

  const passwordStrength = $derived.by(() => {
    const len = backupPassword.length;
    if (len === 0) return null;
    if (len < 8) return { label: "Too short (min 8)", tone: "text-[var(--err)]" };
    if (len < 12) return { label: "Okay — longer is safer", tone: "text-[var(--warn)]" };
    return { label: "Strong passphrase", tone: "text-[var(--ok)]" };
  });

  function regenerate(): void {
    if (identity) {
      identity.secretKey.fill(0);
    }
    identity = generateNostrIdentity();
    revealed = false;
    confirmed = false;
    error = "";
    backupPassword = "";
    backupError = "";
    encryptedBackup = null;
    copiedField = null;
  }

  function downloadFile(filename: string, content: string): void {
    const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  async function copyField(
    field: "npub" | "nsec" | "ncryptsec",
    value: string,
    label: string,
  ): Promise<void> {
    try {
      await navigator.clipboard.writeText(value);
      copiedField = field;
      ui.toast(label, { tone: "success", dedupeKey: `copy-${field}` });
      if (copiedTimer) clearTimeout(copiedTimer);
      copiedTimer = setTimeout(() => {
        if (copiedField === field) copiedField = null;
      }, 1800);
    } catch {
      ui.toast(`Failed to copy ${field}`, { tone: "error" });
    }
  }

  function downloadPlainBackup(): void {
    if (!identity) return;
    const content = [
      "BitOS Intelligence — Nostr Identity Backup",
      "",
      `npub: ${identity.npub}`,
      `nsec: ${identity.nsec}`,
      "",
      "KEEP YOUR nsec PRIVATE. Anyone with it controls this identity.",
      `Created: ${new Date().toISOString()}`,
      "",
    ].join("\n");
    downloadFile(`bitos-nostr-backup-${identity.pubkey.slice(0, 8)}.txt`, content);
    ui.toast("Plain backup downloaded", { tone: "success" });
  }

  function downloadEncryptedBackup(): void {
    if (!identity) return;
    if (backupPassword.length < 8) {
      backupError = "Passphrase must be at least 8 characters.";
      return;
    }
    backupError = "";
    try {
      const backup = encryptNostrBackup(identity.nsec, backupPassword);
      encryptedBackup = backup;
      downloadFile(
        `bitos-nostr-backup-${identity.pubkey.slice(0, 8)}.ncryptsec`,
        `${backup.ncryptsec}\n`,
      );
      backupPassword = "";
      ui.toast("Encrypted .ncryptsec downloaded", { tone: "success" });
    } catch (cause) {
      backupError = cause instanceof Error ? cause.message : "Failed to encrypt backup.";
    }
  }

  function createAndSignIn(): void {
    if (!identity || !confirmed || signingIn) return;
    signingIn = true;
    error = "";
    const ok = auth.connectNsec(identity.nsec);
    signingIn = false;
    if (ok) {
      identity.secretKey.fill(0);
      ui.toast("New identity created", {
        tone: "success",
        description: "Key kept in memory only for this session.",
      });
      onSuccess?.();
    } else {
      error = auth.authError ?? "Could not activate generated identity.";
    }
  }

  $effect(() => {
    regenerate();
    return () => {
      if (copiedTimer) clearTimeout(copiedTimer);
    };
  });
</script>

<div class="space-y-4">
  <div>
    <button
      type="button"
      class="inline-flex items-center gap-1.5 text-xs font-medium text-muted transition hover:text-fg"
      onclick={() => onBack?.()}
    >
      <ArrowLeft class="size-3.5" />
      Back to sign in
    </button>
    <h3 class="mt-3 text-base font-semibold tracking-tight text-fg">Create a Nostr identity</h3>
    <p class="mt-1 text-xs leading-relaxed text-muted">
      Generated 100% locally in your browser. Save a backup before continuing — we cannot recover
      your key.
    </p>
  </div>

  {#if identity}
    <div class="space-y-3">
      <!-- Public key -->
      <div class="rounded-[var(--radius-widget)] border border-line bg-surface p-3.5">
        <div class="flex items-start justify-between gap-2">
          <div class="min-w-0">
            <p class="mb-1 text-[11px] font-medium text-muted">Public identity (npub)</p>
            <p class="break-all font-mono text-[11px] leading-relaxed text-fg">{identity.npub}</p>
          </div>
          <button
            type="button"
            class="btn btn-ghost btn-sm shrink-0"
            aria-label="Copy npub"
            onclick={() => void copyField("npub", identity!.npub, "npub copied")}
          >
            {#if copiedField === "npub"}
              <Check class="size-3.5 text-[var(--ok)]" />
            {:else}
              <Copy class="size-3.5" />
            {/if}
          </button>
        </div>
      </div>

      <!-- Secret key -->
      <div
        class="rounded-[var(--radius-widget)] border border-[var(--warn-border)] bg-warn-soft p-3.5"
      >
        <div class="flex items-start justify-between gap-2">
          <div class="min-w-0 flex-1">
            <div class="mb-1 flex items-center justify-between gap-2">
              <p class="text-[11px] font-semibold text-[var(--warn)]">Private key (nsec)</p>
              <button
                type="button"
                class="inline-flex items-center gap-1 text-[11px] font-medium text-muted hover:text-fg"
                onclick={() => (revealed = !revealed)}
              >
                {#if revealed}
                  <EyeOff class="size-3" /> Hide
                {:else}
                  <Eye class="size-3" /> Reveal
                {/if}
              </button>
            </div>
            <p class="break-all font-mono text-[11px] leading-relaxed text-fg">
              {revealed ? identity.nsec : `${identity.nsec.slice(0, 10)}${"•".repeat(42)}`}
            </p>
          </div>
          <button
            type="button"
            class="btn btn-ghost btn-sm shrink-0"
            aria-label="Copy nsec"
            onclick={() => void copyField("nsec", identity!.nsec, "nsec copied")}
          >
            {#if copiedField === "nsec"}
              <Check class="size-3.5 text-[var(--ok)]" />
            {:else}
              <Copy class="size-3.5" />
            {/if}
          </button>
        </div>
        <div class="mt-3 flex flex-wrap gap-2">
          <button type="button" class="btn btn-outline btn-sm" onclick={downloadPlainBackup}>
            <Download class="size-3.5" />
            Download .txt backup
          </button>
          <button
            type="button"
            class="btn btn-ghost btn-sm"
            disabled={signingIn}
            onclick={regenerate}
          >
            <RefreshCw class="size-3.5" />
            Generate another
          </button>
        </div>
      </div>

      <!-- NIP-49 encrypted backup -->
      <div class="rounded-[var(--radius-widget)] border border-line bg-surface p-3.5">
        <div class="flex items-start gap-2">
          <LockKeyhole class="mt-0.5 size-4 shrink-0 text-accent" />
          <div>
            <p class="text-xs font-semibold text-fg">Encrypted backup (NIP-49 · recommended)</p>
            <p class="mt-0.5 text-[11px] leading-relaxed text-muted">
              Protect your key with a passphrase to export an
              <code class="font-mono">ncryptsec1…</code> file.
            </p>
          </div>
        </div>
        <div class="mt-3 flex flex-col gap-2 sm:flex-row">
          <input
            type="password"
            class="input font-mono text-xs"
            autocomplete="new-password"
            placeholder="Passphrase (min 8 chars)"
            bind:value={backupPassword}
          />
          <button
            type="button"
            class="btn btn-outline btn-sm shrink-0"
            disabled={signingIn || backupPassword.length < 8}
            onclick={downloadEncryptedBackup}
          >
            <LockKeyhole class="size-3.5" />
            Export .ncryptsec
          </button>
        </div>
        {#if passwordStrength}
          <p class="mt-1.5 text-[11px] {passwordStrength.tone}">{passwordStrength.label}</p>
        {/if}
        {#if backupError}
          <p class="mt-1.5 text-[11px] text-[var(--err)]" role="alert">{backupError}</p>
        {/if}
        {#if encryptedBackup}
          <div
            class="mt-2.5 flex items-center justify-between gap-2 rounded-[var(--radius-widget)] border border-[var(--ok-border)] bg-[var(--ok-soft)] px-3 py-2"
          >
            <span class="text-[11px] text-[var(--ok)]">
              Encrypted backup exported. You can also copy it below.
            </span>
            <button
              type="button"
              class="btn btn-ghost btn-sm shrink-0"
              aria-label="Copy ncryptsec"
              onclick={() =>
                void copyField("ncryptsec", encryptedBackup!.ncryptsec, "ncryptsec copied")}
            >
              {#if copiedField === "ncryptsec"}
                <Check class="size-3.5 text-[var(--ok)]" />
              {:else}
                <Copy class="size-3.5" />
              {/if}
            </button>
          </div>
        {/if}
      </div>
    </div>
  {/if}

  <label class="flex cursor-pointer items-start gap-2.5 text-xs leading-relaxed text-muted">
    <input
      type="checkbox"
      class="mt-0.5 size-3.5 shrink-0 accent-[var(--accent)]"
      bind:checked={confirmed}
    />
    <span>I have saved my backup safely. I understand this key stays in memory for this session only.</span>
  </label>

  {#if error}
    <div
      class="flex items-start gap-2 rounded-[var(--radius-widget)] border border-[var(--err-border)] bg-[var(--err-soft)] px-3 py-2 text-xs text-[var(--err)]"
      role="alert"
    >
      <ShieldAlert class="mt-0.5 size-3.5 shrink-0" />
      <span>{error}</span>
    </div>
  {/if}

  <button
    type="button"
    class="btn btn-primary w-full justify-center"
    disabled={!identity || !confirmed || signingIn}
    onclick={createAndSignIn}
  >
    Create account & sign in
    <ArrowRight class="size-4" />
  </button>
</div>
