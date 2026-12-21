<script lang="ts">
  import { AlertTriangle, CircleCheck, Eye, KeyRound, LogOut, ShieldCheck, UserRound } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import Card from "$components/Card.svelte";
  import CopyField from "$components/CopyField.svelte";
  import StatusDot from "$components/StatusDot.svelte";
  import { shortKey } from "$lib/utils";
  import { auth } from "$state/auth.svelte";
  import { ui } from "$state/ui.svelte";

  let nipBusy = $state(false);
  let watchInput = $state("");
  let watchError = $state<string | null>(null);
  let note = $state<{ tone: "ok" | "err"; text: string } | null>(null);

  async function connectNip07(): Promise<void> {
    note = null;
    if (!auth.nip07Available) auth.detectNip07();
    if (!auth.nip07Available) {
      note = {
        tone: "err",
        text: "No NIP-07 extension detected. Install Alby, nos2x, or Amber and reload the page.",
      };
      ui.toast("NIP-07 unavailable", { tone: "warning", dedupeKey: "nip07-missing" });
      return;
    }
    nipBusy = true;
    try {
      const ok = await auth.connectNip07();
      if (ok) {
        note = { tone: "ok", text: `Signed in with NIP-07${auth.npub ? ` · ${shortKey(auth.npub, 8)}` : ""}` };
        ui.toast("NIP-07 connected", {
          tone: "success",
          description: "Identity ready for relay subscriptions and signing.",
        });
      } else {
        const message = auth.authError ?? "NIP-07 connection failed.";
        note = { tone: "err", text: message };
        ui.toast("NIP-07 unavailable", { tone: "error", description: message });
      }
    } finally {
      nipBusy = false;
    }
  }

  function connectWatch(): void {
    note = null;
    watchError = null;
    const value = watchInput.trim();
    if (!value) {
      watchError = "Enter an npub (or 64-character hex public key).";
      return;
    }
    if (/^nsec1/i.test(value)) {
      watchError = "Never paste a raw nsec private key — use a NIP-07 signer instead.";
      ui.toast("Rejected secret key", {
        tone: "error",
        description: "Raw nsec keys are never accepted by the dashboard.",
        dedupeKey: "nsec-reject",
      });
      return;
    }
    const ok = auth.connectWatch(value);
    if (ok) {
      watchInput = "";
      note = { tone: "ok", text: `Watching ${auth.npub ? shortKey(auth.npub, 8) : "public key"} (read-only)` };
      ui.toast("Watch mode enabled", {
        tone: "success",
        description: "Read-only identity — no signing capability.",
      });
    } else {
      watchError = auth.authError ?? "Invalid npub or public key.";
    }
  }

  function disconnect(): void {
    auth.disconnectIdentity();
    note = null;
    ui.toast("Identity disconnected", { tone: "info" });
  }

  function clearKey(): void {
    auth.clearApiKey(auth.activeEndpoint.id);
    note = null;
    ui.toast("API key cleared from session", { tone: "info" });
  }
</script>

<Card
  title="Quick identity & auth"
  description="Connect a signer or watch a public key for this network session. Secrets are never displayed, logged, or persisted."
  icon={ShieldCheck}
  class="min-w-0"
>
  <div class="mb-4 rounded-[var(--radius-widget)] border border-line bg-surface p-3">
    <div class="flex flex-wrap items-center gap-2">
      {#if auth.mode !== "none"}
        <StatusDot state="connected" pulse label={auth.mode === "nip07" ? "NIP-07 signer" : "Watch-only"} />
        <Badge tone="accent">{auth.permissions.role}</Badge>
        {#if auth.apiKey}
          <Badge tone="ok">API key in session</Badge>
        {/if}
        <Button variant="outline" size="sm" icon={LogOut} onclick={disconnect} class="ml-auto">
          Disconnect
        </Button>
      {:else}
        <StatusDot state="offline" label="No identity connected" />
        <span class="text-[11px] text-muted">Read-only relay subscriptions still work without an identity.</span>
      {/if}
    </div>
    {#if auth.npub}
      <CopyField value={auth.npub} label="Public key (npub)" truncate class="mt-2.5" />
    {/if}
  </div>

  <div class="grid gap-4 sm:grid-cols-2 sm:gap-3">
    <div class="rounded-[var(--radius-widget)] border border-line bg-surface p-3">
      <div class="flex items-center justify-between gap-2">
        <span class="text-xs font-semibold text-fg">NIP-07 extension</span>
        <Badge tone={auth.nip07Available ? "ok" : "muted"}>
          {auth.nip07Available ? "Available" : "Not detected"}
        </Badge>
      </div>
      <p class="mt-1 text-[11px] leading-relaxed text-muted">
        Sign events with Alby, nos2x, or Amber. Private keys stay inside the extension.
      </p>
      <Button
        variant="outline"
        size="sm"
        icon={KeyRound}
        loading={nipBusy}
        onclick={() => void connectNip07()}
        class="mt-2.5 w-full"
      >
        Connect NIP-07
      </Button>
    </div>

    <form
      class="rounded-[var(--radius-widget)] border border-line bg-surface p-3"
      onsubmit={(event) => {
        event.preventDefault();
        connectWatch();
      }}
    >
      <label for="quick-watch-npub" class="flex items-center justify-between gap-2 text-xs font-semibold text-fg">
        <span>Watch public key</span>
        <UserRound class="size-3.5 text-muted-2" />
      </label>
      <div class="mt-2 flex items-center gap-1.5">
        <input
          id="quick-watch-npub"
          class="input min-w-0 font-mono text-[11px]"
          placeholder="npub1… (read-only)"
          autocomplete="off"
          spellcheck="false"
          bind:value={watchInput}
          aria-label="Watch public key npub"
          oninput={() => {
            if (watchError) watchError = null;
          }}
        />
        <Button
          type="submit"
          variant="outline"
          size="sm"
          icon={Eye}
          title="Enable read-only watch mode"
        >
          Watch
        </Button>
      </div>
      {#if watchError}
        <p class="mt-1.5 flex items-start gap-1 text-[11px] text-[var(--err)]" role="alert">
          <AlertTriangle class="mt-0.5 size-3 shrink-0" />
          <span>{watchError}</span>
        </p>
      {:else}
        <p class="mt-1.5 text-[11px] text-muted-2">Read-only. Never paste an nsec or private key.</p>
      {/if}
    </form>
  </div>

  {#if note}
    <div
      class="mt-3 flex items-start gap-1.5 rounded-[var(--radius-widget)] border px-3 py-2 text-[11px] leading-relaxed {note.tone ===
      'ok'
        ? 'border-[var(--ok-border)] bg-[var(--ok-soft)] text-[var(--ok)]'
        : 'border-[var(--err-border)] bg-[var(--err-soft)] text-[var(--err)]'}"
      role="status"
    >
      {#if note.tone === "ok"}
        <CircleCheck class="mt-0.5 size-3 shrink-0" />
      {:else}
        <AlertTriangle class="mt-0.5 size-3 shrink-0" />
      {/if}
      <span>{note.text}</span>
    </div>
  {/if}

  <div class="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-widget)] border border-line bg-surface px-3 py-2">
    <div class="min-w-0">
      <div class="text-[11px] font-medium text-toned">Node endpoint · {auth.activeEndpoint?.label ?? "—"}</div>
      <div class="truncate font-mono text-[10.5px] text-muted-2" title={auth.activeEndpoint?.baseUrl}>
        {auth.activeEndpoint?.baseUrl ?? "—"}
      </div>
    </div>
    {#if auth.apiKey}
      <div class="flex items-center gap-1.5">
        <Badge tone="ok">API key in session</Badge>
        <Button variant="ghost" size="sm" icon={LogOut} onclick={clearKey} title="Clear API key from this session">
          Clear key
        </Button>
      </div>
    {:else}
      <span class="text-[10.5px] text-muted-2">No API key · manage in Identity dialog</span>
    {/if}
  </div>
</Card>
