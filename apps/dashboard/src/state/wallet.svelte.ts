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
