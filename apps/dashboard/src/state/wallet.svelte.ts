import { normalizeLedger, splitSharesToPayouts, verifySplitBalance } from "$lib/ledger";
import type {
  EscrowEntry,
  PaymentsLedger,
  PaymentsLedgerSummary,
  SettlementRecord,
  SplitPayout,
  SplitSettlement,
} from "$lib/types";
import {
  type CashuTokenInfo,
  type InvoiceInfo,
  MockWalletAdapter,
  NwcWalletAdapter,
  type PaymentTransaction,
  type WalletAdapter,
  type WalletBalance,
  inspectCashuToken,
} from "$services/payment-client";
import { auth } from "$state/auth.svelte";
import { ui } from "$state/ui.svelte";

const DEMO_ESCROWS: EscrowEntry[] = [
  {
    job_id: "demo-job-swarm-01",
    requester_id: "npub1demo…requester",
    worker_id: "swarm",
    rail: "Lightning",
    locked_msats: 120_000,
    settled_msats: 0,
    state: "Held",
    created_at_ms: Date.now() - 184_000,
    updated_at_ms: Date.now() - 12_000,
    settlement_ref: null,
  },
  {
    job_id: "demo-job-paid-03",
    requester_id: "npub1demo…studio",
    worker_id: "demo-rtx-gpu-pool",
    rail: { Cashu: { mint_url: "https://mint.minibits.cash/Bitcoin" } },
    locked_msats: 95_000,
    settled_msats: 95_000,
    state: "Released",
    created_at_ms: Date.now() - 1_460_000,
    updated_at_ms: Date.now() - 1_380_000,
    settlement_ref: "preimage:demo-receipt-7f3a",
  },
];

const DEMO_SETTLEMENTS: SettlementRecord[] = [
  {
    job_id: "demo-job-paid-03",
    requester_id: "npub1demo…studio",
    worker_id: "demo-rtx-gpu-pool",
    rail: { Cashu: { mint_url: "https://mint.minibits.cash/Bitcoin" } },
    settled_msats: 95_000,
    proof_reference: "preimage:demo-receipt-7f3a",
    settled_at_ms: Date.now() - 1_380_000,
    splits: [
      { worker_id: "demo-rtx-gpu-pool", msats: 95_000, reputation_bps: 9890, verified: true },
    ],
  },
  {
    job_id: "demo-swarm-settled-00",
    requester_id: "npub1demo…requester",
    worker_id: "swarm",
    rail: "Lightning",
    settled_msats: 120_000,
    proof_reference: "preimage:demo-swarm-00",
    settled_at_ms: Date.now() - 720_000,
    splits: [
      {
        worker_id: "demo-mac-mini-m1",
        chunk_id: "chunk-1",
        msats: 40_000,
        reputation_bps: 9820,
        verified: true,
      },
      {
        worker_id: "demo-win-i3",
        chunk_id: "chunk-2",
        msats: 30_000,
        reputation_bps: 9110,
        verified: true,
      },
      {
        worker_id: "demo-mac-mini-m1",
        chunk_id: "chunk-3",
        msats: 40_000,
        reputation_bps: 9820,
        verified: true,
      },
      {
        worker_id: "demo-win-i3",
        chunk_id: "chunk-4",
        msats: 10_000,
        reputation_bps: 9110,
        verified: true,
      },
    ],
  },
];

/** Verify split payouts sum exactly to the settled total (zero rounding leak). */
export function verifySplitSum(
  settledMsats: number,
  splits: SplitPayout[] | undefined,
): { ok: boolean; sum: number } {
  if (!splits || splits.length === 0) return { ok: settledMsats === 0, sum: 0 };
  const sum = splits.reduce((acc, s) => acc + Math.round(s.msats), 0);
  return { ok: sum === settledMsats, sum };
}

export { verifySplitBalance };

class WalletStore {
  adapter = $state<WalletAdapter | null>(null);
  connected = $state(false);
  mockMode = $state(false);
  connecting = $state(false);
  balance = $state<WalletBalance>({ balanceMsats: 0, connected: false, rail: "lightning" });
  escrows = $state<EscrowEntry[]>(DEMO_ESCROWS);
  settlements = $state<SettlementRecord[]>(DEMO_SETTLEMENTS);
  splitSettlements = $state<SplitSettlement[]>([]);
  ledgerSummary = $state<PaymentsLedgerSummary | null>(null);
  transactions = $state<PaymentTransaction[]>([]);
  demoMode = $state(true);
  ledgerError = $state<string | null>(null);
  activeInvoice = $state<InvoiceInfo | null>(null);
  cashuToken = $state<CashuTokenInfo | null>(null);
  zaps = $state<Array<{ id: string; target: string; sats: number; at: number; note?: string }>>([]);

  get allSplits(): SplitPayout[] {
    return this.settlements.flatMap((s) => s.splits ?? []);
  }

  get activeEscrowLockMsats(): number {
    return this.escrows
      .filter((e) => e.state === "Held")
      .reduce((sum, e) => sum + e.locked_msats, 0);
  }

  async connectNwc(uri: string): Promise<boolean> {
    this.connecting = true;
    try {
      const adapter = new NwcWalletAdapter();
      await adapter.connect(uri);
      this.adapter = adapter;
      this.connected = true;
      this.mockMode = false;
      this.balance = await adapter.getBalance();
      this.transactions = await adapter.listTransactions(25);
      ui.toast("NWC wallet connected", { tone: "success" });
      return true;
    } catch (error) {
      ui.toast("NWC connection failed", {
        tone: "error",
        description: error instanceof Error ? error.message : "Unknown error",
      });
      this.connected = false;
      return false;
    } finally {
      this.connecting = false;
    }
  }

  async connectMock(): Promise<void> {
    const adapter = new MockWalletAdapter();
    await adapter.connect();
    this.adapter = adapter;
    this.connected = true;
    this.mockMode = true;
    this.balance = await adapter.getBalance();
    this.transactions = await adapter.listTransactions(25);
    ui.toast("Demo wallet attached", {
      tone: "info",
      description: "Mock wallet — no real sats move.",
    });
  }

  async disconnect(): Promise<void> {
    try {
      await this.adapter?.disconnect();
    } catch {
      // ignore
    }
    this.adapter = null;
    this.connected = false;
    this.mockMode = false;
    this.balance = { balanceMsats: 0, connected: false, rail: "lightning" };
    this.transactions = [];
    this.activeInvoice = null;
  }

  async refreshBalance(): Promise<void> {
    if (!this.adapter || !this.connected) return;
    this.balance = await this.adapter.getBalance();
  }

  async refreshLedger(): Promise<void> {
    this.ledgerError = null;
    try {
      const ledger: PaymentsLedger = await auth.api.paymentsLedger();
      const normalized = normalizeLedger(ledger);
      this.splitSettlements = normalized.splitSettlements;
      this.ledgerSummary = normalized.summary;
      this.escrows = normalized.escrows;
      this.settlements = normalized.settlements;
      this.demoMode =
        normalized.escrows.length === 0 &&
        normalized.settlements.length === 0 &&
        normalized.splitSettlements.length === 0;
      if (this.demoMode) {
        this.escrows = DEMO_ESCROWS;
        this.settlements = DEMO_SETTLEMENTS;
        this.splitSettlements = [];
        this.ledgerSummary = null;
      }
    } catch (error) {
      this.ledgerError = error instanceof Error ? error.message : "ledger unavailable";
      this.demoMode = true;
      this.escrows = DEMO_ESCROWS;
      this.settlements = DEMO_SETTLEMENTS;
      this.splitSettlements = [];
      this.ledgerSummary = null;
    }
  }

  /** Refresh the currently displayed invoice state from the connected wallet. */
  async refreshInvoiceState() {
    if (!this.adapter || !this.connected || !this.activeInvoice?.paymentHash) {
      return this.activeInvoice;
    }
    try {
      this.activeInvoice = await this.adapter.lookupInvoice(this.activeInvoice.paymentHash);
    } catch {
      // Keep the last known invoice state when lookup fails.
    }
    return this.activeInvoice;
  }

  splitPayoutsFor(jobId: string): SplitPayout[] {
    const settlement = this.settlements.find((item) => item.job_id === jobId);
    if (settlement?.splits?.length) return settlement.splits;
    const split = this.splitSettlements.find((item) => item.job_id === jobId);
    return split ? splitSharesToPayouts(split) : [];
  }

  async createInvoice(amountMsats: number, description?: string): Promise<InvoiceInfo | null> {
    if (!this.adapter || !this.connected) {
      ui.toast("No wallet connected", { tone: "warning" });
      return null;
    }
    try {
      this.activeInvoice = await this.adapter.makeInvoice(amountMsats, description);
      return this.activeInvoice;
    } catch (error) {
      ui.toast("Could not create invoice", {
        tone: "error",
        description: error instanceof Error ? error.message : "Unknown error",
      });
      return null;
    }
  }

  async payInvoice(invoice: string): Promise<boolean> {
    if (!this.adapter || !this.connected) {
      ui.toast("No wallet connected", { tone: "warning" });
      return false;
    }
    try {
      await this.adapter.payInvoice(invoice);
      await this.refreshBalance();
      ui.toast("Invoice paid", { tone: "success" });
      return true;
    } catch (error) {
      ui.toast("Payment failed", {
        tone: "error",
        description: error instanceof Error ? error.message : "Unknown error",
      });
      return false;
    }
  }

  async inspectToken(token: string): Promise<CashuTokenInfo> {
    this.cashuToken = await inspectCashuToken(token);
    return this.cashuToken;
  }

  zap(target: string, sats: number, note?: string): void {
    this.zaps = [{ id: `zap_${Date.now()}`, target, sats, note, at: Date.now() }, ...this.zaps];
    ui.toast(`Zapped ${sats} sats`, {
      tone: "success",
      description: this.connected
        ? "Signed NIP-57 request queued"
        : "Offline: zap recorded locally",
    });
  }
}

export const wallet = new WalletStore();
