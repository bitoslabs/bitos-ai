import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const nwcState = vi.hoisted(() => ({
  instances: [] as Array<{
    opts: { nostrWalletConnectUrl: string };
    closed: boolean;
  }>,
  failGetInfo: false,
}));

vi.mock("@getalby/sdk/nwc", () => {
  class NWCClient {
    opts: { nostrWalletConnectUrl: string };
    closed = false;

    constructor(opts: { nostrWalletConnectUrl: string }) {
      this.opts = opts;
      nwcState.instances.push(this);
    }

    async getInfo() {
      if (nwcState.failGetInfo) throw new Error("nwc unreachable");
      return { alias: "Test Wallet", network: "mainnet" };
    }

    async getBalance() {
      return { balance: 50_000 };
    }

    async payInvoice({ invoice }: { invoice: string }) {
      return { preimage: `pre_${invoice.slice(0, 3)}`, fees_paid: 2 };
    }

    async makeInvoice({ amount, description }: { amount: number; description?: string }) {
      void description;
      return {
        invoice: `lnbc${amount}n1test`,
        payment_hash: "h".repeat(64),
        amount,
        expires_at: Math.floor(Date.now() / 1000) + 600,
        state: "pending",
      };
    }

    async listTransactions({ limit }: { limit?: number }) {
      const transactions = [
        {
          payment_hash: "tx1",
          type: "incoming",
          amount: 10_000,
          fees_paid: 0,
          created_at: 1_700_000_000,
          description: "tip",
          state: "settled",
        },
        {
          payment_hash: "tx2",
          type: "outgoing",
          amount: -5_000,
          fees_paid: -1,
          created_at: 1_700_000_001,
          state: "pending",
        },
      ];
      return { transactions: transactions.slice(0, limit) };
    }

    async lookupInvoice({ payment_hash }: { payment_hash: string }) {
      if (payment_hash === "expired") {
        return { invoice: "lnbc1", amount: 1_000, expires_at: 1 };
      }
      if (payment_hash === "settled") {
        return {
          invoice: "lnbc1",
          amount: 2_000,
          expires_at: Math.floor(Date.now() / 1000) + 60,
          settled_at: 1_700_000_000,
        };
      }
      return { invoice: "lnbc1", amount: 3_000, expires_at: Math.floor(Date.now() / 1000) + 60 };
    }

    close() {
      this.closed = true;
    }
  }
  return { NWCClient };
});

vi.mock("@cashu/cashu-ts", () => ({
  getDecodedToken: (token: string) => {
    if (token === "cashu-valid-v3") {
      return {
        mint: "https://mint.example",
        unit: "sat",
        proofs: [{ amount: 8 }, { amount: 2 }],
      };
    }
    if (token === "cashu-valid-legacy") {
      return {
        token: [{ mint: "https://legacy.mint", proofs: [{ amount: 4 }, { amount: 1 }] }],
      };
    }
    if (token === "cashu-empty") {
      return { mint: "https://mint.example", unit: "sat", proofs: [] };
    }
    throw new Error("invalid cashu token");
  },
}));

import {
  BackendLnbitsProxy,
  MockWalletAdapter,
  NwcWalletAdapter,
  inspectCashuToken,
} from "$services/payment-client";

afterEach(() => {
  vi.unstubAllGlobals();
});

beforeEach(() => {
  nwcState.instances = [];
  nwcState.failGetInfo = false;
});

describe("MockWalletAdapter", () => {
  it("stays disconnected until connect() and rejects payments before connecting", async () => {
    const wallet = new MockWalletAdapter();
    expect(wallet.connected).toBe(false);
    expect(wallet.rail).toBe("lightning");
    await expect(wallet.getBalance()).resolves.toEqual({
      balanceMsats: 0,
      connected: false,
      rail: "lightning",
      alias: undefined,
    });
    await expect(wallet.payInvoice("lnbc1")).rejects.toThrow("wallet not connected");
    await expect(wallet.makeInvoice(1000)).rejects.toThrow("wallet not connected");
    await expect(wallet.listTransactions()).resolves.toEqual([]);

    await wallet.connect();
    expect(wallet.connected).toBe(true);
    const balance = await wallet.getBalance();
    expect(balance).toMatchObject({ balanceMsats: 125_000, connected: true, rail: "lightning" });
    expect(balance.alias).toContain("Mock Wallet");

    await wallet.disconnect();
    expect(wallet.connected).toBe(false);
    expect((await wallet.getBalance()).balanceMsats).toBe(0);
  });

  it("pays invoices, deducts mock balance and creates/looks up invoices", async () => {
    const wallet = new MockWalletAdapter();
    await wallet.connect();
    await expect(wallet.payInvoice("   ")).rejects.toThrow("invoice is empty");
    const payment = await wallet.payInvoice("lnbc10n1demo");
    expect(payment).toEqual({ preimage: "mock_preimage", feeMsats: 1 });
    expect((await wallet.getBalance()).balanceMsats).toBe(124_000);

    const invoice = await wallet.makeInvoice(25_000, "Job escrow");
    expect(invoice.invoice).toMatch(/^lnbc25n1mock/);
    expect(invoice.amountMsats).toBe(25_000);
    expect(invoice.paymentHash).toMatch(/^[0-9a-f]{64}$/);
    expect(invoice.state).toBe("pending");
    expect(invoice.expiresAt).toBeGreaterThan(Date.now());
    expect(await wallet.lookupInvoice(invoice.paymentHash ?? "")).toEqual(invoice);
    await expect(wallet.lookupInvoice("missing")).rejects.toThrow("invoice not found");
  });

  it("lists mock transactions with limit support", async () => {
    const wallet = new MockWalletAdapter();
    await wallet.connect();
    const txs = await wallet.listTransactions(10);
    expect(txs).toHaveLength(1);
    expect(txs[0]).toMatchObject({
      id: "mock_tx_1",
      kind: "incoming",
      amountMsats: 50_000,
      state: "settled",
    });
    expect(await wallet.listTransactions(0)).toEqual([]);
  });
});

describe("NwcWalletAdapter", () => {
  it("rejects invalid NWC URIs and keeps state disconnected", async () => {
    const wallet = new NwcWalletAdapter();
    await expect(wallet.connect("not-a-uri")).rejects.toThrow(/Invalid NWC URI/);
    expect(wallet.connected).toBe(false);
    expect(nwcState.instances).toHaveLength(0);
  });

  it("surfaces getInfo failures during connect", async () => {
    nwcState.failGetInfo = true;
    const wallet = new NwcWalletAdapter();
    await expect(
      wallet.connect("nostr+walletconnect://abc123?secret=shh&relay=wss://relay.example"),
    ).rejects.toThrow("nwc unreachable");
    expect(wallet.connected).toBe(false);
  });

  it("maps balance, payments, invoices and transactions once connected", async () => {
    const wallet = new NwcWalletAdapter();
    await expect(wallet.getBalance()).rejects.toThrow("NWC wallet not connected");
    await expect(wallet.payInvoice("lnbc1")).rejects.toThrow("NWC wallet not connected");
    await expect(wallet.makeInvoice(1000)).rejects.toThrow("NWC wallet not connected");
    await expect(wallet.listTransactions()).rejects.toThrow("NWC wallet not connected");
    await expect(wallet.lookupInvoice("hash")).rejects.toThrow("NWC wallet not connected");

    const uri = "nostr+walletconnect://abc123?secret=shh&relay=wss://relay.example";
    await wallet.connect(uri);
    expect(wallet.connected).toBe(true);
    expect(nwcState.instances).toHaveLength(1);
    expect(nwcState.instances[0].opts.nostrWalletConnectUrl).toBe(uri);

    await expect(wallet.getBalance()).resolves.toEqual({
      balanceMsats: 50_000,
      connected: true,
      rail: "lightning",
      alias: "Test Wallet",
      network: "mainnet",
    });
    await expect(wallet.payInvoice("lnbc10")).resolves.toEqual({
      preimage: "pre_lnb",
      feeMsats: 2,
    });

    const invoice = await wallet.makeInvoice(2500, "escrow");
    expect(invoice).toMatchObject({
      invoice: "lnbc2500n1test",
      paymentHash: "h".repeat(64),
      amountMsats: 2500,
      state: "pending",
    });
    expect(invoice.expiresAt).toBeGreaterThan(Date.now());

    const txs = await wallet.listTransactions(20);
    expect(txs).toHaveLength(2);
    expect(txs[0]).toMatchObject({
      id: "tx1",
      kind: "incoming",
      amountMsats: 10_000,
      feeMsats: 0,
      createdAt: 1_700_000_000_000,
      description: "tip",
      state: "settled",
    });
    expect(txs[1]).toMatchObject({ id: "tx2", kind: "outgoing", amountMsats: 5_000 });
    expect(await wallet.listTransactions(1)).toHaveLength(1);

    await expect(wallet.lookupInvoice("settled")).resolves.toMatchObject({
      state: "paid",
      amountMsats: 2000,
    });
    await expect(wallet.lookupInvoice("expired")).resolves.toMatchObject({ state: "expired" });
    await expect(wallet.lookupInvoice("pending")).resolves.toMatchObject({
      state: "pending",
      amountMsats: 3000,
    });

    await wallet.disconnect();
    expect(wallet.connected).toBe(false);
    expect(nwcState.instances[0].closed).toBe(true);
    await expect(wallet.getBalance()).rejects.toThrow("NWC wallet not connected");
  });
});

describe("inspectCashuToken", () => {
  it("reports empty tokens without decoding", async () => {
    const result = await inspectCashuToken("   ");
    expect(result).toMatchObject({
      valid: false,
      error: "token is empty",
      amountSats: 0,
      proofs: 0,
    });
  });

  it("decodes v3 proof lists and legacy token arrays", async () => {
    await expect(inspectCashuToken("cashu-valid-v3")).resolves.toEqual({
      mint: "https://mint.example",
      amountSats: 10,
      unit: "sat",
      proofs: 2,
      valid: true,
    });
    await expect(inspectCashuToken("cashu-valid-legacy")).resolves.toEqual({
      mint: "https://legacy.mint",
      amountSats: 5,
      unit: "sat",
      proofs: 2,
      valid: true,
    });
  });

  it("reports empty proof sets and decoder errors as invalid", async () => {
    const empty = await inspectCashuToken("cashu-empty");
    expect(empty).toMatchObject({ valid: false, proofs: 0, error: "token has no proofs" });
    const invalid = await inspectCashuToken("cashu-broken");
    expect(invalid).toMatchObject({ valid: false, error: "invalid cashu token", amountSats: 0 });
  });
});

describe("BackendLnbitsProxy", () => {
  function jsonResponse(body: unknown, ok = true, status = 200): Response {
    return {
      ok,
      status,
      statusText: ok ? "OK" : "Error",
      headers: { get: () => "application/json" },
      async json() {
        return body;
      },
      async text() {
        return JSON.stringify(body);
      },
    } as unknown as Response;
  }

  it("maps split settlement shares and sends bearer auth only when configured", async () => {
    const fetchMock = vi.fn(async () =>
      jsonResponse({
        split_settlements: [
          { job_id: "other", shares: [{ worker_id: "w0", payout_msats: 1_000 }] },
          {
            job_id: "job-1",
            shares: [
              { worker_id: "w1", payout_msats: 40_000 },
              { worker_id: "w2", payout_msats: 20_000 },
            ],
          },
        ],
      }),
    );
    vi.stubGlobal("fetch", fetchMock);
    const proxy = new BackendLnbitsProxy("http://127.0.0.1:8080", "owner-key");
    await expect(proxy.splitPreview("job-1")).resolves.toEqual([
      { workerId: "w1", msats: 40_000 },
      { workerId: "w2", msats: 20_000 },
    ]);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("http://127.0.0.1:8080/v1/payments/ledger");
    expect(init.headers).toMatchObject({ Authorization: "Bearer owner-key" });

    // Falls back to the first settlement when the requested job is absent.
    fetchMock.mockResolvedValueOnce(
      jsonResponse({
        split_settlements: [{ job_id: "other", shares: [{ worker_id: "w0", payout_msats: 500 }] }],
      }),
    );
    await expect(proxy.splitPreview("missing-job")).resolves.toEqual([
      { workerId: "w0", msats: 500 },
    ]);

    fetchMock.mockResolvedValueOnce(jsonResponse({}, false, 404));
    await expect(proxy.splitPreview("job-1")).rejects.toThrow("ledger unavailable (404)");
  });

  it("reports node status, deposit results and offline fallback", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        jsonResponse({ lnbits: { configured: true, url: "https://lnbits.example" } }),
      )
      .mockResolvedValueOnce(jsonResponse({}, false, 500))
      .mockResolvedValueOnce(jsonResponse({ ok: true }))
      .mockRejectedValueOnce(new Error("offline"));
    vi.stubGlobal("fetch", fetchMock);
    const proxy = new BackendLnbitsProxy("http://127.0.0.1:8080");

    await expect(proxy.status()).resolves.toEqual({
      configured: true,
      url: "https://lnbits.example",
    });
    expect(fetchMock.mock.calls[0][1].headers).not.toHaveProperty("Authorization");

    await expect(proxy.status()).resolves.toEqual({ configured: false, note: "status 500" });
    await expect(proxy.payInvoice("lnbc1")).resolves.toEqual({ ok: true });
    const [depositUrl, depositInit] = fetchMock.mock.calls[2] as unknown as [string, RequestInit];
    expect(depositUrl).toBe("http://127.0.0.1:8080/v1/marketplace/escrow/deposit");
    expect(depositInit.method).toBe("POST");
    expect(depositInit.body).toBe(JSON.stringify({ invoice: "lnbc1" }));

    await expect(proxy.status()).resolves.toEqual({ configured: false, note: "backend offline" });
  });
});
