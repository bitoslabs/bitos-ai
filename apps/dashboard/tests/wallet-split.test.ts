import type { SplitPayout } from "$lib/types";
import { verifySplitSum, wallet } from "$state/wallet.svelte";
import { describe, expect, it } from "vitest";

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

describe("wallet demo ledger invariants", () => {
  it("every demo settlement with splits sums exactly to its settled msats", () => {
    expect(wallet.settlements.length).toBeGreaterThanOrEqual(2);
    for (const settlement of wallet.settlements) {
      if (settlement.splits && settlement.splits.length > 0) {
        const check = verifySplitSum(settlement.settled_msats, settlement.splits);
        expect(check.ok, `settlement ${settlement.job_id}`).toBe(true);
        expect(check.sum).toBe(settlement.settled_msats);
      }
    }
  });

  it("counts active escrow locks only for Held entries", () => {
    const held = wallet.escrows
      .filter((e) => e.state === "Held")
      .reduce((sum, e) => sum + e.locked_msats, 0);
    expect(wallet.activeEscrowLockMsats).toBe(held);
    expect(wallet.activeEscrowLockMsats).toBeGreaterThan(0);
  });

  it("flattens all split payouts for the ledger breakdown", () => {
    const expectedCount = wallet.settlements.reduce((n, s) => n + (s.splits?.length ?? 0), 0);
    expect(wallet.allSplits.length).toBe(expectedCount);
    for (const split of wallet.allSplits) {
      expect(split.msats).toBeGreaterThanOrEqual(0);
      expect(typeof split.worker_id).toBe("string");
    }
  });
});
