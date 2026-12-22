import type { SplitPayout } from "$lib/types";
import { verifySplitSum } from "$state/wallet.svelte";
import { afterEach, describe, expect, it, vi } from "vitest";

async function freshWallet() {
  vi.resetModules();
  const mod = await import("$state/wallet.svelte");
  return mod.wallet;
}

function jsonResponse(body: unknown): Response {
  return {
    ok: true,
    status: 200,
    statusText: "OK",
    headers: { get: () => "application/json" },
    async json() {
      return body;
    },
    async text() {
      return JSON.stringify(body);
    },
  } as unknown as Response;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("verifySplitSum", () => {
  it("accepts exact split sums with zero rounding leak", () => {
    const splits: SplitPayout[] = [
      { worker_id: "w1", chunk_id: "c1", msats: 40_000 },
      { worker_id: "w2", chunk_id: "c2", msats: 30_000 },
      { worker_id: "w1", chunk_id: "c3", msats: 40_000 },
      { worker_id: "w2", chunk_id: "c4", msats: 10_000 },
    ];
    expect(verifySplitSum(120_000, splits)).toEqual({ ok: true, sum: 120_000 });
  });

  it("reports mismatch when splits do not cover the settled total", () => {
    expect(verifySplitSum(95_000, [{ worker_id: "w1", msats: 90_000 }])).toEqual({
      ok: false,
      sum: 90_000,
    });
    expect(
      verifySplitSum(100_000, [
        { worker_id: "a", msats: 50_000 },
        { worker_id: "b", msats: 50_001 },
      ]),
    ).toEqual({ ok: false, sum: 100_001 });
  });

  it("rounds fractional msats per payout and detects the resulting leak", () => {
    // 100_000 / 3 would be 33_333.333…: rounding each leg to 33_333 leaks 1 msat.
    const thirds: SplitPayout[] = [
      { worker_id: "a", msats: 33_333.4 },
      { worker_id: "b", msats: 33_333.4 },
      { worker_id: "c", msats: 33_333.4 },
    ];
    expect(verifySplitSum(100_000, thirds)).toEqual({ ok: false, sum: 99_999 });
    // If the final remainder is absorbed by one worker the sum is exact.
    const adjusted: SplitPayout[] = [
      { worker_id: "a", msats: 33_333 },
      { worker_id: "b", msats: 33_333 },
      { worker_id: "c", msats: 33_334 },
    ];
    expect(verifySplitSum(100_000, adjusted)).toEqual({ ok: true, sum: 100_000 });
  });

  it("handles empty or missing splits when nothing was settled", () => {
    expect(verifySplitSum(0, [])).toEqual({ ok: true, sum: 0 });
    expect(verifySplitSum(0, undefined)).toEqual({ ok: true, sum: 0 });
    expect(verifySplitSum(1, undefined)).toEqual({ ok: false, sum: 0 });
    expect(verifySplitSum(1, [])).toEqual({ ok: false, sum: 0 });
  });
});

describe("wallet ledger (real API data)", () => {
  it("loads escrows and settlements from the ledger endpoint", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        jsonResponse({
          escrow_entries: [
            {
              job_id: "job-held",
              requester_id: "npub1req",
              worker_id: "swarm",
              rail: "Lightning",
              locked_msats: 50_000,
              settled_msats: 0,
              state: "Held",
              created_at_ms: 1_700_000_000_000,
              updated_at_ms: 1_700_000_000_000,
              settlement_ref: null,
            },
          ],
          settlements: [
            {
              job_id: "job-done",
              requester_id: "npub1req",
              worker_id: "w1",
              rail: "Lightning",
              settled_msats: 60_000,
              proof_reference: "preimage:test",
              settled_at_ms: 1_700_000_100_000,
              splits: [
                { worker_id: "w1", msats: 40_000 },
                { worker_id: "w2", msats: 20_000 },
              ],
            },
          ],
        }),
      ),
    );
    const wallet = await freshWallet();
    await wallet.refreshLedger();
    expect(wallet.demoMode).toBe(false);
    expect(wallet.ledgerError).toBeNull();
    expect(wallet.activeEscrowLockMsats).toBe(50_000);
    expect(wallet.allSplits).toHaveLength(2);
    for (const settlement of wallet.settlements) {
      if (settlement.splits && settlement.splits.length > 0) {
        const check = verifySplitSum(settlement.settled_msats, settlement.splits);
        expect(check.ok, `settlement ${settlement.job_id}`).toBe(true);
        expect(check.sum).toBe(settlement.settled_msats);
      }
    }
  });

  it("shows a genuinely empty ledger instead of demo rows", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => jsonResponse({ escrow_entries: [], settlements: [] })),
    );
    const wallet = await freshWallet();
    await wallet.refreshLedger();
    expect(wallet.demoMode).toBe(false);
    expect(wallet.escrows).toEqual([]);
    expect(wallet.settlements).toEqual([]);
    expect(wallet.activeEscrowLockMsats).toBe(0);
  });

  it("surfaces ledger errors without fabricating rows", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("connection refused")));
    const wallet = await freshWallet();
    await wallet.refreshLedger();
    expect(wallet.ledgerError).toBeTruthy();
    expect(wallet.demoMode).toBe(false);
    expect(wallet.escrows).toEqual([]);
    expect(wallet.settlements).toEqual([]);
  });
});
