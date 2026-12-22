<script lang="ts">
  import { AlertTriangle, LogOut, Play, Plug, RefreshCw, ShieldCheck } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import Card from "$components/Card.svelte";
  import StatusDot from "$components/StatusDot.svelte";
  import { formatMsats } from "$lib/utils";
  import { wallet } from "$state/wallet.svelte";
  import { ui } from "$state/ui.svelte";
  import { satsExact } from "./wallet-helpers";

  let nwcInput = $state("");
  let nwcError = $state<string | null>(null);
  let connectingMock = $state(false);
  let refreshingBalance = $state(false);

  const balanceMsats = $derived(wallet.balance.balanceMsats);
  const hasCashuRail = $derived(
    wallet.escrows.some((entry) => entry.rail !== "Lightning") ||
      wallet.settlements.some((item) => item.rail !== "Lightning"),
  );

  async function connectNwc(): Promise<void> {
    nwcError = null;
    const uri = nwcInput.trim();
    if (!uri) {
      nwcError = "Paste a NIP-47 NWC connection URI.";
      return;
    }
    if (!uri.startsWith("nostr+walletconnect://") && !uri.startsWith("nostrwalletconnect://")) {
      nwcError = "Expected a nostr+walletconnect:// connection URI.";
      nwcInput = "";
      return;
    }
    try {
      const ok = await wallet.connectNwc(uri);
      if (!ok) {
        nwcError = "NWC connection failed — check the URI and wallet permissions.";
      }
    } finally {
      // Sensitive URI: clear the input immediately whether or not connect succeeded.
      nwcInput = "";
    }
  }

  async function attachMock(): Promise<void> {
    if (connectingMock) return;
    connectingMock = true;
    nwcError = null;
    try {
      await wallet.connectMock();
    } catch (error) {
      ui.toast("Could not attach demo wallet", {
        tone: "error",
        description: error instanceof Error ? error.message : "Unknown error",
      });
    } finally {
      connectingMock = false;
    }
  }

  async function disconnectWallet(): Promise<void> {
    await wallet.disconnect();
    nwcInput = "";
    nwcError = null;
    ui.toast("Wallet disconnected", {
      tone: "info",
      description: "Session adapter cleared; no secrets retained.",
      dedupeKey: "wallet-disconnect",
    });
  }

  async function refreshWallet(): Promise<void> {
    const adapter = wallet.adapter;
    if (!adapter || !wallet.connected || refreshingBalance) return;
    refreshingBalance = true;
    try {
      await wallet.refreshBalance();
      try {
        wallet.transactions = await adapter.listTransactions(25);
      } catch {
        // Transactions are best-effort; keep prior list.
      }
      ui.toast("Balance refreshed", { tone: "success", dedupeKey: "wallet-balance-refresh" });
    } catch (error) {
      ui.toast("Balance refresh failed", {
        tone: "error",
        description: error instanceof Error ? error.message : "Wallet did not respond.",
      });
    } finally {
      refreshingBalance = false;
    }
  }
</script>

<Card
  title="Wallet connection"
  description="NIP-47 NWC session wallet for balances, invoices, and zaps. Connection secrets stay in memory only."
  icon={Plug}
  class="min-w-0"
>
  {#if wallet.connected}
    <div class="space-y-4">
      <div class="flex flex-wrap items-center gap-2">
        <StatusDot state="connected" pulse label="Wallet connected" />
        <Badge tone={wallet.mockMode ? "warn" : "ok"}>{wallet.mockMode ? "Demo wallet (mock)" : "NWC · NIP-47"}</Badge>
        {#if wallet.balance.alias}
          <Badge tone="muted">{wallet.balance.alias}</Badge>
        {/if}
        {#if wallet.balance.network}
          <Badge tone="muted">{wallet.balance.network}</Badge>
        {/if}
      </div>

      <div class="rounded-[var(--radius-widget)] border border-line bg-surface p-4">
        <div class="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div class="dash-eyebrow">Available balance</div>
            <div class="mt-1 font-display text-2xl font-bold tracking-[-0.03em] tabular text-fg">
              {satsExact(balanceMsats)}
            </div>
            <div class="mt-0.5 font-mono text-[11px] text-muted-2">{formatMsats(balanceMsats)}</div>
          </div>
          <Button
            variant="outline"
            size="sm"
            icon={RefreshCw}
            loading={refreshingBalance}
            disabled={refreshingBalance}
            onclick={() => void refreshWallet()}
          >
            Refresh balance
          </Button>
        </div>
        <div class="mt-3 flex flex-wrap items-center gap-1.5" aria-label="Payment rail status">
          <span title="Lightning payments via NWC (NIP-47)">
            <Badge tone={wallet.balance.rail === "lightning" ? "ok" : "muted"}>Lightning</Badge>
          </span>
          <span title={hasCashuRail ? "Cashu mint observed in the current ledger" : "Cashu ecash settlement rail"}>
            <Badge tone={hasCashuRail ? "info" : "muted"}>Cashu</Badge>
          </span>
          <span title="0-sat free contributors earn NIP-32 reputation instead of sats">
            <Badge tone="accent">Free · NIP-32 reputation</Badge>
          </span>
        </div>
      </div>

      {#if wallet.mockMode}
        <p
          class="flex items-start gap-2 rounded-[var(--radius-widget)] border border-[var(--warn-border)] bg-[var(--warn-soft)] px-3 py-2 text-[11px] leading-relaxed text-toned"
        >
          <AlertTriangle class="mt-0.5 size-3.5 shrink-0 text-[var(--warn)]" />
          <span>
            <span class="font-semibold text-[var(--warn)]">Mock wallet:</span> balance, invoices, and payments are simulated
            for exploration. No real sats move.
          </span>
        </p>
      {/if}

      <div class="flex flex-wrap items-center gap-2">
        <Button variant="outline" size="sm" icon={LogOut} onclick={() => void disconnectWallet()}>
          Disconnect wallet
        </Button>
        <span class="text-[11px] text-muted-2">Clears the in-memory adapter and invoice state.</span>
      </div>

      <p class="flex items-start gap-1.5 text-[11px] leading-relaxed text-muted-2">
        <ShieldCheck class="mt-0.5 size-3.5 shrink-0 text-[var(--ok)]" />
        <span>
          NWC URI stays in memory for this session only — never written to localStorage and never logged. Disconnect
          clears it immediately.
        </span>
      </p>
    </div>
  {:else}
    <div class="space-y-4">
      <div class="flex items-start gap-3 rounded-[var(--radius-widget)] border border-line bg-surface p-3.5">
        <span class="icon-box size-9 shrink-0"><Plug class="size-4" /></span>
        <div class="min-w-0">
          <div class="flex flex-wrap items-center gap-2">
            <StatusDot state="offline" label="No wallet connected" />
            <Badge tone="muted">disconnected</Badge>
          </div>
          <p class="mt-1.5 text-[11px] leading-relaxed text-muted">
            Connect a NIP-47 NWC wallet to read balances, create BOLT11 invoices, and queue zap requests. Or attach a demo
            wallet to explore escrow and invoice flows.
          </p>
        </div>
      </div>

      <form
        class="space-y-2.5"
        onsubmit={(event) => {
          event.preventDefault();
          void connectNwc();
        }}
      >
        <label for="nwc-uri-input" class="block text-[11px] font-medium text-muted">NWC connection URI</label>
        <div class="flex flex-col gap-2 sm:flex-row">
          <input
            id="nwc-uri-input"
            class="input min-w-0 flex-1 font-mono text-[11.5px]"
            type="password"
            placeholder="nostr+walletconnect://…"
            autocomplete="off"
            autocapitalize="off"
            spellcheck="false"
            bind:value={nwcInput}
            aria-describedby="nwc-uri-hint"
            oninput={() => {
              if (nwcError) nwcError = null;
            }}
          />
          <Button
            type="submit"
            variant="primary"
            icon={Plug}
            loading={wallet.connecting}
            disabled={wallet.connecting || !nwcInput.trim()}
          >
            Connect NWC
          </Button>
        </div>
        {#if nwcError}
          <p class="flex items-start gap-1.5 text-[11px] text-[var(--err)]" role="alert">
            <AlertTriangle class="mt-0.5 size-3 shrink-0" />
            <span>{nwcError}</span>
          </p>
        {/if}
        <p id="nwc-uri-hint" class="text-[11px] leading-relaxed text-muted-2">
          Session-scoped secret: held in memory only, never persisted or logged, and the input clears immediately after
          connect. Get a URI from Alby, Mutiny, or your LND/CLN wallet.
        </p>
      </form>

      <div class="flex items-center gap-2 text-[10px] uppercase tracking-wider text-muted-2">
        <span class="h-px flex-1 bg-line"></span>
        or
        <span class="h-px flex-1 bg-line"></span>
      </div>

      <div class="flex flex-wrap items-center justify-between gap-3 rounded-[var(--radius-widget)] border border-line bg-surface p-3.5">
        <div class="min-w-0">
          <div class="flex flex-wrap items-center gap-1.5">
            <span class="text-xs font-semibold text-fg">Demo wallet</span>
            <Badge tone="warn">mock</Badge>
          </div>
          <p class="mt-1 text-[11px] leading-relaxed text-muted">
            Simulated 125,000 msat balance for exploring invoices, escrow, and splits. No real sats move.
          </p>
        </div>
        <Button
          variant="outline"
          icon={Play}
          loading={connectingMock}
          disabled={connectingMock}
          onclick={() => void attachMock()}
        >
          Attach demo wallet
        </Button>
      </div>
    </div>
  {/if}
</Card>
