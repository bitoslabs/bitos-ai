/**
 * Narrow payment adapters. All secrets stay in memory/sessionStorage and are
 * never persisted to localStorage or logged to the console.
 */

export type RailKind = "lightning" | "cashu" | "free";

export interface WalletBalance {
  balanceMsats: number;
  alias?: string;
  network?: string;
  connected: boolean;
  rail: RailKind;
}

export interface InvoiceInfo {
  invoice: string;
  paymentHash?: string;
  amountMsats?: number;
  expiresAt?: number;
  state?: "pending" | "paid" | "expired" | "failed";
}

export interface PaymentTransaction {
  id: string;
  kind: "incoming" | "outgoing";
  amountMsats: number;
  feeMsats?: number;
  createdAt: number;
  description?: string;
  state: string;
}

export interface WalletAdapter {
  readonly rail: RailKind;
  readonly connected: boolean;
  connect(secret: string, relays?: string[]): Promise<void>;
  disconnect(): Promise<void>;
  getBalance(): Promise<WalletBalance>;
  payInvoice(invoice: string): Promise<{ preimage?: string; feeMsats?: number }>;
  makeInvoice(amountMsats: number, description?: string): Promise<InvoiceInfo>;
  listTransactions(limit?: number): Promise<PaymentTransaction[]>;
  lookupInvoice(paymentHash: string): Promise<InvoiceInfo>;
}

/** In-memory mock used for demos and tests — clearly labelled disconnected/mock. */
export class MockWalletAdapter implements WalletAdapter {
  readonly rail: RailKind = "lightning";
  connected = false;
  private balanceMsats = 125_000;
  private invoices = new Map<string, InvoiceInfo>();

  async connect(): Promise<void> {
    this.connected = true;
  }

  async disconnect(): Promise<void> {
    this.connected = false;
  }

  async getBalance(): Promise<WalletBalance> {
    return {
      balanceMsats: this.connected ? this.balanceMsats : 0,
      connected: this.connected,
      rail: this.rail,
      alias: this.connected ? "Mock Wallet (demo)" : undefined,
    };
  }

  async payInvoice(invoice: string): Promise<{ preimage?: string; feeMsats?: number }> {
    if (!this.connected) throw new Error("wallet not connected");
    if (!invoice.trim()) throw new Error("invoice is empty");
    this.balanceMsats = Math.max(0, this.balanceMsats - 1000);
    return { preimage: "mock_preimage", feeMsats: 1 };
  }

  async makeInvoice(amountMsats: number, description?: string): Promise<InvoiceInfo> {
    if (!this.connected) throw new Error("wallet not connected");
    const hash = Math.random().toString(16).slice(2).padStart(64, "0");
    const info: InvoiceInfo = {
      invoice: `lnbc${Math.max(1, Math.round(amountMsats / 1000))}n1mock${hash.slice(0, 32)}`,
      paymentHash: hash,
      amountMsats,
      expiresAt: Date.now() + 10 * 60 * 1000,
      state: "pending",
    };
    this.invoices.set(hash, info);
    void description;
    return info;
  }

  async listTransactions(limit = 20): Promise<PaymentTransaction[]> {
    if (!this.connected) return [];
    const txs: PaymentTransaction[] = [
      {
        id: "mock_tx_1",
        kind: "incoming",
        amountMsats: 50_000,
        createdAt: Date.now() - 86_400_000,
        description: "Ecosystem demo credit",
        state: "settled",
      },
    ];
    return txs.slice(0, limit);
  }

  async lookupInvoice(paymentHash: string): Promise<InvoiceInfo> {
    const found = this.invoices.get(paymentHash);
    if (!found) throw new Error("invoice not found");
    return found;
  }
}

/**
 * NWC (NIP-47) adapter via @getalby/sdk.
 * The connection URI is kept only in this instance's private field.
 */
export class NwcWalletAdapter implements WalletAdapter {
  readonly rail: RailKind = "lightning";
  connected = false;
  private client: NwcLike | null = null;
  async connect(secret: string): Promise<void> {
    const trimmed = secret.trim();
    if (
      !trimmed.startsWith("nostr+walletconnect://") &&
      !trimmed.startsWith("nostrwalletconnect://")
    ) {
      throw new Error("Invalid NWC URI: expected nostr+walletconnect://…");
    }
    const mod = (await import("@getalby/sdk/nwc")) as unknown as {
      NWCClient?: new (options: { nostrWalletConnectUrl: string }) => NwcLike;
    };
    const Ctor = mod.NWCClient;
    if (!Ctor) throw new Error("NWC client unavailable in this build");
    this.client = new Ctor({ nostrWalletConnectUrl: trimmed });
    // Verify the connection early so errors surface at connect time.
    await this.client.getInfo();
    this.connected = true;
  }

  async disconnect(): Promise<void> {
    try {
      this.client?.close?.();
    } catch {
      // ignore
    }
    this.client = null;
    this.connected = false;
  }

  private requireClient(): NwcLike {
    if (!this.client || !this.connected) throw new Error("NWC wallet not connected");
    return this.client;
  }

  async getBalance(): Promise<WalletBalance> {
    const client = this.requireClient();
    const [balance, info] = await Promise.all([
      client.getBalance(),
      client.getInfo().catch(() => null),
    ]);
    return {
      balanceMsats: Number(balance?.balance ?? 0),
      connected: true,
      rail: "lightning",
      alias: info?.alias,
      network: info?.network,
    };
  }

  async payInvoice(invoice: string): Promise<{ preimage?: string; feeMsats?: number }> {
    const client = this.requireClient();
    const res = await client.payInvoice({ invoice });
    return { preimage: res?.preimage, feeMsats: Number(res?.fees_paid ?? 0) };
  }

  async makeInvoice(amountMsats: number, description?: string): Promise<InvoiceInfo> {
    const client = this.requireClient();
    const res = await client.makeInvoice({ amount: amountMsats, description });
    return {
      invoice: String(res?.invoice ?? ""),
      paymentHash: res?.payment_hash,
      amountMsats: Number(res?.amount ?? amountMsats),
      expiresAt: res?.expires_at ? Number(res.expires_at) * 1000 : undefined,
      state: res?.state === "settled" ? "paid" : "pending",
    };
  }

  async listTransactions(limit = 20): Promise<PaymentTransaction[]> {
    const client = this.requireClient();
    const res = await client.listTransactions({ limit });
    const list = res?.transactions ?? [];
    return list.map((tx) => ({
      id: String(tx.payment_hash ?? tx.payment_hash ?? ""),
      kind: tx.type === "incoming" ? "incoming" : "outgoing",
      amountMsats: Math.abs(Number(tx.amount ?? 0)),
      feeMsats: Number(tx.fees_paid ?? 0),
      createdAt: Number(tx.created_at ?? 0) * 1000,
      description: tx.description ?? undefined,
      state: String(tx.state ?? "pending"),
    }));
  }

  async lookupInvoice(paymentHash: string): Promise<InvoiceInfo> {
    const client = this.requireClient();
    const res = await client.lookupInvoice({ payment_hash: paymentHash });
    const state = res?.settled_at
      ? "paid"
      : res?.expires_at && Number(res.expires_at) * 1000 < Date.now()
        ? "expired"
        : "pending";
    return {
      invoice: String(res?.invoice ?? ""),
      paymentHash,
      amountMsats: Number(res?.amount ?? 0),
      expiresAt: res?.expires_at ? Number(res.expires_at) * 1000 : undefined,
      state,
    };
  }
}

interface NwcLike {
  getInfo(): Promise<{ alias?: string; network?: string }>;
  getBalance(): Promise<{ balance?: number }>;
  payInvoice(req: { invoice: string }): Promise<{ preimage?: string; fees_paid?: number }>;
  makeInvoice(req: { amount: number; description?: string }): Promise<{
    invoice?: string;
    payment_hash?: string;
    amount?: number;
    expires_at?: number;
    state?: string;
  }>;
  listTransactions(req: { limit?: number }): Promise<{
    transactions?: Array<{
      payment_hash?: string;
      type?: string;
      amount?: number;
      fees_paid?: number;
      created_at?: number;
      description?: string;
      state?: string;
    }>;
  }>;
  lookupInvoice(req: { payment_hash: string }): Promise<{
    invoice?: string;
    amount?: number;
    expires_at?: number;
    settled_at?: number;
  }>;
  close?(): void;
}

export interface CashuTokenInfo {
  mint: string;
  amountSats: number;
  unit: string;
  proofs: number;
  valid: boolean;
  error?: string;
}

/** Parse & inspect a Cashu ecash token (NIP-60/61) without contacting the mint. */
export async function inspectCashuToken(token: string): Promise<CashuTokenInfo> {
  const trimmed = token.trim();
  const result: CashuTokenInfo = { mint: "", amountSats: 0, unit: "sat", proofs: 0, valid: false };
  if (!trimmed) {
    result.error = "token is empty";
    return result;
  }
  try {
    const mod = (await import("@cashu/cashu-ts")) as unknown as {
      getDecodedToken?: (token: string) => {
        mint?: string;
        unit?: string;
        proofs?: Array<{ amount?: number }>;
        token?: Array<{ mint?: string; proofs?: Array<{ amount?: number }> }>;
      };
    };
    if (mod.getDecodedToken) {
      const decoded = mod.getDecodedToken(trimmed);
      const proofs = decoded.proofs ?? decoded.token?.[0]?.proofs ?? [];
      result.mint = decoded.mint ?? decoded.token?.[0]?.mint ?? "";
      result.unit = decoded.unit ?? "sat";
      result.proofs = proofs.length;
      result.amountSats = proofs.reduce((sum, p) => sum + Number(p.amount ?? 0), 0);
      result.valid = result.proofs > 0;
      if (!result.valid) result.error = "token has no proofs";
      return result;
    }
  } catch (error) {
    result.error = error instanceof Error ? error.message : "invalid cashu token";
    return result;
  }
  result.error = "cashu decoder unavailable";
  return result;
}

export interface LnbitsStatus {
  configured: boolean;
  url?: string;
  note?: string;
}

/** LNbits split preview / status is read-only and proxied via the backend. */
export interface LnbitsProxy {
  splitPreview(jobId: string): Promise<Array<{ workerId: string; msats: number }>>;
  status(): Promise<LnbitsStatus>;
  payInvoice(invoice: string): Promise<{ ok: boolean; preimage?: string }>;
}

export class BackendLnbitsProxy implements LnbitsProxy {
  constructor(
    private readonly apiBase: string,
    private readonly apiKey?: string,
  ) {}

  private headers(): Record<string, string> {
    const headers: Record<string, string> = { Accept: "application/json" };
    if (this.apiKey) headers.Authorization = `Bearer ${this.apiKey}`;
    return headers;
  }

  async splitPreview(jobId: string): Promise<Array<{ workerId: string; msats: number }>> {
    const response = await fetch(`${this.apiBase}/v1/payments/ledger`, { headers: this.headers() });
    if (!response.ok) throw new Error(`ledger unavailable (${response.status})`);
    const ledger = (await response.json()) as {
      split_settlements?: Array<{
        job_id: string;
        shares?: Array<{ worker_id: string; payout_msats: number }>;
      }>;
    };
    const match =
      (ledger.split_settlements ?? []).find((s) => s.job_id === jobId) ??
      ledger.split_settlements?.[0];
    return (match?.shares ?? []).map((s) => ({ workerId: s.worker_id, msats: s.payout_msats }));
  }

  async status(): Promise<LnbitsStatus> {
    try {
      const response = await fetch(`${this.apiBase}/v1/node/status`, { headers: this.headers() });
      if (!response.ok) return { configured: false, note: `status ${response.status}` };
      const body = (await response.json()) as { lnbits?: { configured?: boolean; url?: string } };
      return { configured: Boolean(body.lnbits?.configured), url: body.lnbits?.url };
    } catch {
      return { configured: false, note: "backend offline" };
    }
  }

  async payInvoice(invoice: string): Promise<{ ok: boolean; preimage?: string }> {
    const response = await fetch(`${this.apiBase}/v1/marketplace/escrow/deposit`, {
      method: "POST",
      headers: { ...this.headers(), "Content-Type": "application/json" },
      body: JSON.stringify({ invoice }),
    });
    return { ok: response.ok };
  }
}
