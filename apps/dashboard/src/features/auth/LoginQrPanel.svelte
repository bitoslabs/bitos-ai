<script lang="ts">
  import {
    CheckCircle2,
    Clock,
    Copy,
    ExternalLink,
    Loader2,
    QrCode as QrCodeIcon,
    RefreshCw,
    Radio,
  } from "@lucide/svelte";
  import QrCode from "$components/QrCode.svelte";
  import { DEFAULT_NIP46_RELAYS, QR_CONNECT_TIMEOUT_MS } from "$services/nostr-auth";
  import { auth } from "$state/auth.svelte";
  import { ui } from "$state/ui.svelte";

  type QrStatus = "waiting" | "signing" | "expired" | "error";

  let {
    onSuccess,
    relays = [...DEFAULT_NIP46_RELAYS],
  }: {
    onSuccess?: () => void;
    relays?: string[];
  } = $props();

  let uri = $state("");
  let status = $state<QrStatus>("waiting");
  let error = $state("");
  let authUrl = $state("");
  let showRelays = $state(false);
  let secondsLeft = $state(Math.ceil(QR_CONNECT_TIMEOUT_MS / 1000));

  let controller: AbortController | null = null;
  let countdown: ReturnType<typeof setInterval> | null = null;
  let runId = 0;

  const active = $derived(status === "waiting" || status === "signing");
  const totalSeconds = Math.ceil(QR_CONNECT_TIMEOUT_MS / 1000);
  const progressPct = $derived(Math.max(0, Math.min(100, (secondsLeft / totalSeconds) * 100)));
  const remainingLabel = $derived.by(() => {
    const minutes = Math.floor(secondsLeft / 60);
    const seconds = secondsLeft % 60;
    return `${minutes}:${String(seconds).padStart(2, "0")}`;
  });

  function stopTimer(): void {
    if (countdown) {
      clearInterval(countdown);
      countdown = null;
    }
  }

  function start(): void {
    controller?.abort();
    stopTimer();
    const id = ++runId;
    const abort = new AbortController();
    controller = abort;
    const expiresAt = Date.now() + QR_CONNECT_TIMEOUT_MS;

    uri = "";
    error = "";
    authUrl = "";
    status = "waiting";
    secondsLeft = totalSeconds;

    countdown = setInterval(() => {
      if (id !== runId) return;
      secondsLeft = Math.max(0, Math.ceil((expiresAt - Date.now()) / 1000));
      if (secondsLeft <= 0 && status === "waiting") {
        status = "expired";
        abort.abort();
        stopTimer();
      }
    }, 250);

    void auth
      .connectRemoteQr({
        relays,
        onUri: (nextUri) => {
          if (id === runId) uri = nextUri;
        },
        onAuthUrl: (url) => {
          if (id !== runId) return;
          authUrl = url;
          window.open(url, "_blank", "noopener,noreferrer");
        },
        onConnected: () => {
          if (id === runId) status = "signing";
        },
        signal: abort.signal,
        timeoutMs: QR_CONNECT_TIMEOUT_MS,
      })
      .then((ok) => {
        if (id !== runId || abort.signal.aborted) return;
        stopTimer();
        if (ok) {
          onSuccess?.();
        } else {
          status = "error";
          error = auth.authError ?? "Remote signer connection failed.";
        }
      })
      .catch((cause: unknown) => {
        if (id !== runId || abort.signal.aborted) return;
        stopTimer();
        status = "error";
        error = cause instanceof Error ? cause.message : "Remote signer connection failed.";
      });
  }

  async function copyUri(): Promise<void> {
    if (!uri) return;
    try {
      await navigator.clipboard.writeText(uri);
      ui.toast("Connect link copied", { tone: "success", dedupeKey: "qr-copy" });
    } catch {
      ui.toast("Failed to copy connect link", { tone: "error" });
    }
  }

  $effect(() => {
    start();
    return () => {
      runId += 1;
      controller?.abort();
      controller = null;
      stopTimer();
    };
  });
</script>

<div class="space-y-4">
  <div class="flex flex-col items-center gap-3">
    {#if active}
      <div
        class="relative rounded-[var(--radius-widget-lg)] border border-line bg-white p-2 shadow-sm transition-opacity {status ===
        'signing'
          ? 'opacity-65'
          : ''}"
      >
        {#if uri}
          <QrCode value={uri} size={184} label="NIP-46 nostrconnect QR code" />
        {:else}
          <div class="grid h-[200px] w-[200px] place-items-center text-xs text-slate-400">
            Generating QR…
          </div>
        {/if}

        {#if status === "signing"}
          <div
            class="absolute inset-0 grid place-items-center rounded-[var(--radius-widget-lg)] bg-white/80"
          >
            <Loader2 class="size-7 animate-spin text-accent" />
          </div>
        {/if}
      </div>

      <!-- Countdown bar -->
      <div class="w-full max-w-[236px] space-y-1.5">
        <div class="h-1 w-full overflow-hidden rounded-full bg-surface-3">
          <div
            class="h-full rounded-full bg-accent transition-[width] duration-300"
            style:width={`${progressPct}%`}
          ></div>
        </div>
        <div
          class="flex flex-wrap items-center justify-center gap-1.5 text-center text-xs text-muted"
          aria-live="polite"
        >
          {#if status === "signing"}
            <CheckCircle2 class="size-3.5 text-[var(--ok)]" />
            <span class="font-medium text-fg">Approved — syncing public key…</span>
          {:else}
            <span class="relative flex size-2">
              <span
                class="absolute inline-flex size-full animate-ping rounded-full bg-accent opacity-60"
              ></span>
              <span class="relative inline-flex size-2 rounded-full bg-accent"></span>
            </span>
            <span>Waiting for signer</span>
            <span class="font-mono text-[11px] tabular-nums text-muted-2">
              {remainingLabel}
            </span>
          {/if}
        </div>
      </div>
    {:else if status === "expired"}
      <div
        class="flex w-full flex-col items-center gap-2 rounded-[var(--radius-widget-lg)] border border-line bg-surface px-4 py-6 text-center"
      >
        <Clock class="size-6 text-muted-2" />
        <p class="text-sm font-semibold text-fg">QR code expired</p>
        <p class="max-w-xs text-xs leading-relaxed text-muted">
          For security, each pairing session expires after 5 minutes. Generate a fresh code to try
          again.
        </p>
      </div>
    {:else}
      <div class="w-full space-y-2">
        <div
          class="rounded-[var(--radius-widget)] border border-[var(--err-border)] bg-[var(--err-soft)] p-3 text-xs leading-relaxed text-[var(--err)]"
          role="alert"
        >
          {error}
        </div>
        <p class="text-center text-xs text-muted">
          Make sure your signer app is online and connected to the same Nostr relays.
        </p>
      </div>
    {/if}
  </div>

  {#if active}
    <ol class="space-y-2 rounded-[var(--radius-widget)] border border-line bg-surface p-3">
      <li class="flex gap-2.5 text-xs leading-relaxed text-muted">
        <span
          class="mt-px flex size-4 shrink-0 items-center justify-center rounded-full bg-surface-3 text-[10px] font-semibold text-fg"
        >
          1
        </span>
        <span>Open <strong>Amber</strong>, <strong>Primal</strong>, or <strong>nsec.app</strong> on your phone.</span>
      </li>
      <li class="flex gap-2.5 text-xs leading-relaxed text-muted">
        <span
          class="mt-px flex size-4 shrink-0 items-center justify-center rounded-full bg-surface-3 text-[10px] font-semibold text-fg"
        >
          2
        </span>
        <span>Scan this QR code (or copy / open the connect link below).</span>
      </li>
      <li class="flex gap-2.5 text-xs leading-relaxed text-muted">
        <span
          class="mt-px flex size-4 shrink-0 items-center justify-center rounded-full bg-surface-3 text-[10px] font-semibold text-fg"
        >
          3
        </span>
        <span>Approve the pairing request. Your private key never leaves your signer.</span>
      </li>
    </ol>
  {/if}

  <div class="flex flex-wrap items-center justify-center gap-2">
    {#if active}
      <button
        type="button"
        class="btn btn-outline btn-sm"
        disabled={!uri || status === "signing"}
        onclick={() => void copyUri()}
      >
        <Copy class="size-3.5" />
        Copy link
      </button>
      {#if uri}
        <a
          href={uri}
          class="btn btn-outline btn-sm"
          rel="noopener noreferrer"
          aria-disabled={status === "signing"}
        >
          <ExternalLink class="size-3.5" />
          Open signer app
        </a>
      {/if}
      <button
        type="button"
        class="btn btn-ghost btn-sm"
        disabled={status === "signing"}
        onclick={start}
      >
        <RefreshCw class="size-3.5" />
        New code
      </button>
    {:else}
      <button type="button" class="btn btn-primary btn-sm" onclick={start}>
        <QrCodeIcon class="size-3.5" />
        Generate new QR code
      </button>
    {/if}
  </div>

  {#if authUrl}
    <p class="text-center text-xs leading-relaxed text-muted-2">
      Signer opened an authorization page.
      <a
        href={authUrl}
        target="_blank"
        rel="noopener noreferrer"
        class="font-medium text-accent underline underline-offset-2"
      >
        Open it here
      </a>.
    </p>
  {/if}

  <div class="text-center">
    <button
      type="button"
      class="inline-flex items-center gap-1 text-[11px] text-muted-2 transition hover:text-fg"
      onclick={() => (showRelays = !showRelays)}
      aria-expanded={showRelays}
    >
      <Radio class="size-3" />
      {showRelays ? "Hide" : "Show"} pairing relays ({relays.length})
    </button>
    {#if showRelays}
      <div class="mt-2 flex flex-wrap justify-center gap-1.5">
        {#each relays as relay (relay)}
          <code class="rounded border border-line bg-surface px-1.5 py-0.5 font-mono text-[10px] text-muted">
            {relay}
          </code>
        {/each}
      </div>
    {/if}
  </div>
</div>
