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
import { sendZap as sendNip57Zap } from "$services/zap";
import { auth } from "$state/auth.svelte";
import { relays } from "$state/relays.svelte";
import { ui } from "$state/ui.svelte";

export interface ZapRecord {
  id: string;
  target: string;
  /** Recipient secp256k1 pubkey from the LNURL endpoint metadata. */
  recipientPubkey?: string;
  sats: number;
  note?: string;
  at: number;
  /** "paid" = invoice settled through the connected wallet; "mock-paid" = demo wallet, no sats moved. */
  status: "paid" | "mock-paid";
  requestId?: string;
}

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
  escrows = $state<EscrowEntry[]>([]);
  settlements = $state<SettlementRecord[]>([]);
  splitSettlements = $state<SplitSettlement[]>([]);
  ledgerSummary = $state<PaymentsLedgerSummary | null>(null);
  transactions = $state<PaymentTransaction[]>([]);
  demoMode = $state(false);
  ledgerError = $state<string | null>(null);
  activeInvoice = $state<InvoiceInfo | null>(null);
  cashuToken = $state<CashuTokenInfo | null>(null);
  zaps = $state<ZapRecord[]>([]);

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
      this.demoMode = false;
    } catch (error) {
      // Keep the last known ledger; the view surfaces `ledgerError` instead of fabricating rows.
      this.ledgerError = error instanceof Error ? error.message : "ledger unavailable";
      this.demoMode = false;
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

  /**
   * Send a real NIP-57 zap: resolve the recipient's LNURLp endpoint, sign a
   * kind:9734 with NIP-07, fetch the BOLT11 invoice, and pay it through the
   * connected wallet adapter. Throws with a clear message on any failure;
   * only settled zaps are recorded.
   */
  async sendZap(target: string, sats: number, note?: string): Promise<ZapRecord> {
    if (!this.adapter || !this.connected) {
      throw new Error(
        "No wallet connected. Connect an NWC wallet (or attach the demo wallet) to pay the zap invoice.",
      );
    }
    const adapter = this.adapter;
    const mock = this.mockMode;
    const outcome = await sendNip57Zap({
      target,
      sats,
      note,
      relays: relays.writeUrls,
      payInvoice: (invoice) => adapter.payInvoice(invoice),
    });
    const record: ZapRecord = {
      id: outcome.requestId,
      target,
      recipientPubkey: outcome.recipientPubkey,
      sats,
      note,
      at: Date.now(),
      status: mock ? "mock-paid" : "paid",
      requestId: outcome.requestId,
    };
    this.zaps = [record, ...this.zaps];
    ui.toast(`Zapped ${sats} sats`, {
      tone: "success",
      description: mock
        ? "Demo wallet: invoice fetched but no sats moved."
        : "NIP-57 zap request signed and invoice paid.",
    });
    return record;
  }
}

export const wallet = new WalletStore();
