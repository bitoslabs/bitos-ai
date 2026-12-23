import {
  buildProviderEarnings,
  identityMatches,
  normalizePubkey,
} from "$features/provider/earnings/earnings-helpers";
import type { EscrowEntry, SettlementRecord } from "$lib/types";
import { hexToNpub } from "$lib/utils";
import { KIND_NIP32_LABEL, REPUTATION_NAMESPACE, reputation } from "$state/reputation.svelte";
import { afterEach, describe, expect, it } from "vitest";

const PROVIDER_HEX = "b".repeat(64);
const OTHER_HEX = "c".repeat(64);
const PROVIDER_NPUB = hexToNpub(PROVIDER_HEX) ?? "npub1test";

function settlement(overrides: Partial<SettlementRecord> = {}): SettlementRecord {
  return {
    job_id: "job-1",
    requester_id: "r".repeat(64),
    worker_id: PROVIDER_HEX,
    rail: "Lightning",
    settled_msats: 12_000,
    proof_reference: "proof-1",
    settled_at_ms: 1_000_000,
    ...overrides,
  };
}

function escrow(overrides: Partial<EscrowEntry> = {}): EscrowEntry {
  return {
    job_id: "job-open",
    requester_id: "r".repeat(64),
    worker_id: PROVIDER_HEX,
    rail: "Lightning",
    locked_msats: 50_000,
    settled_msats: 0,
    state: "Held",
    created_at_ms: 1_000_000,
    updated_at_ms: 1_000_000,
    settlement_ref: null,
    ...overrides,
  };
}

describe("earnings identity normalization", () => {
  it("normalizes hex and npub to the same lowercase hex pubkey", () => {
    expect(normalizePubkey(PROVIDER_HEX.toUpperCase())).toBe(PROVIDER_HEX);
    expect(normalizePubkey(PROVIDER_NPUB)).toBe(PROVIDER_HEX);
    expect(normalizePubkey("not-a-pubkey")).toBeNull();
    expect(normalizePubkey(null)).toBeNull();
  });

  it("matches worker identifiers in hex or npub form", () => {
    expect(identityMatches(PROVIDER_HEX, PROVIDER_HEX)).toBe(true);
    expect(identityMatches(PROVIDER_NPUB, PROVIDER_HEX)).toBe(true);
    expect(identityMatches(OTHER_HEX, PROVIDER_HEX)).toBe(false);
    expect(identityMatches("worker-alpha", PROVIDER_HEX)).toBe(false);
  });
});

describe("buildProviderEarnings", () => {
  // Local midday avoids midnight boundary ambiguity across timezones.
  const now = new Date(2026, 11, 22, 12, 0, 0).getTime();
  const hour = 3_600_000;
  const day = 24 * hour;

  it("returns an empty, un-scoped summary without a valid identity", () => {
    const result = buildProviderEarnings({
      settlements: [settlement()],
      escrows: [escrow()],
      identity: null,
      now,
    });
    expect(result.identity).toBeNull();
    expect(result.payouts).toEqual([]);
    expect(result.allTimeMsats).toBe(0);
    expect(result.heldEscrows).toEqual([]);
  });

  it("sums matching split shares, single-worker payouts, free shares and zap tips", () => {
    const result = buildProviderEarnings({
      identity: PROVIDER_HEX,
      now,
      settlements: [
        // Multi-node split: two of three shares belong to the provider.
        settlement({
          job_id: "job-split",
          worker_id: "split",
          settled_msats: 90_000,
          settled_at_ms: now - 2 * hour,
          splits: [
            {
              worker_id: PROVIDER_NPUB,
              msats: 30_000,
              free_contribution: false,
              zap_tip_msats: 2_000,
            },
            { worker_id: OTHER_HEX, msats: 30_000 },
            { worker_id: PROVIDER_HEX, msats: 30_000, free_contribution: true },
          ],
        }),
        // Single-worker settlement credited in full.
        settlement({ job_id: "job-single", settled_msats: 12_000, settled_at_ms: now - 2 * day }),
        // Older than 7 days: counts toward all-time only.
        settlement({ job_id: "job-old", settled_msats: 5_000, settled_at_ms: now - 10 * day }),
        // Unrelated worker must never be credited.
        settlement({
          job_id: "job-other",
          worker_id: OTHER_HEX,
          settled_msats: 99_000,
          settled_at_ms: now,
        }),
      ],
      escrows: [],
    });

    expect(result.identity).toBe(PROVIDER_HEX);
    expect(result.payouts.map((row) => row.job_id)).toEqual([
      "job-split",
      "job-split",
      "job-single",
      "job-old",
    ]);
    expect(result.allTimeMsats).toBe(30_000 + 30_000 + 12_000 + 5_000);
    expect(result.todayMsats).toBe(30_000 + 30_000);
    expect(result.weekMsats).toBe(30_000 + 30_000 + 12_000);
    expect(result.settlementJobs).toBe(3);
    expect(result.freeContributions).toBe(1);
    expect(result.zapTipsMsats).toBe(2_000);
    expect(result.payoutsWithTips).toBe(1);
  });

  it("counts payouts from local midnight as earned today", () => {
    const midnight = new Date(2026, 11, 22, 0, 0, 0).getTime();
    const result = buildProviderEarnings({
      identity: PROVIDER_NPUB,
      now,
      settlements: [
        settlement({ job_id: "today", settled_msats: 7_000, settled_at_ms: midnight + 1 }),
        settlement({ job_id: "yesterday", settled_msats: 9_000, settled_at_ms: midnight - 1 }),
      ],
      escrows: [],
    });
    expect(result.todayMsats).toBe(7_000);
    expect(result.weekMsats).toBe(16_000);
    expect(result.allTimeMsats).toBe(16_000);
  });

  it("tracks only held escrow locks credited to the provider", () => {
    const result = buildProviderEarnings({
      identity: PROVIDER_HEX,
      now,
      settlements: [],
      escrows: [
        escrow({ job_id: "held-a", locked_msats: 20_000, updated_at_ms: now - 1000 }),
        escrow({
          job_id: "held-b",
          worker_id: PROVIDER_NPUB,
          locked_msats: 30_000,
          updated_at_ms: now,
        }),
        escrow({ job_id: "released", state: "Released", locked_msats: 40_000 }),
        escrow({ job_id: "other-worker", worker_id: OTHER_HEX, locked_msats: 60_000 }),
      ],
    });
    expect(result.heldEscrows.map((entry) => entry.job_id)).toEqual(["held-b", "held-a"]);
    expect(result.pendingEscrowMsats).toBe(50_000);
  });
});

describe("reputation store label history", () => {
  afterEach(() => {
    reputation.reset();
  });

  function event(id: string, subject: string, rater: string, createdAt: number) {
    return {
      id: id.repeat(64),
      pubkey: rater.repeat(64),
      created_at: createdAt,
      kind: KIND_NIP32_LABEL,
      tags: [
        ["L", REPUTATION_NAMESPACE],
        ["l", "community-contributor", REPUTATION_NAMESPACE],
        ["p", subject],
        ["score", "9000"],
        ["metric", "free_contributions", "2"],
      ],
      content: "verified contributions",
      sig: "f".repeat(128),
    };
  }

  it("returns subject labels newest first and recent network labels sorted", () => {
    reputation.upsertEvent(event("1", PROVIDER_HEX, "a", 100));
    reputation.upsertEvent(event("2", PROVIDER_HEX, "c", 300));
    reputation.upsertEvent(event("3", OTHER_HEX, "d", 200));

    expect(reputation.labelsFor(PROVIDER_HEX).map((label) => label.id)).toEqual([
      "2".repeat(64),
      "1".repeat(64),
    ]);
    expect(reputation.labelsFor(OTHER_HEX.toUpperCase()).map((label) => label.id)).toEqual([
      "3".repeat(64),
    ]);
    expect(reputation.recentLabels(2).map((label) => label.id)).toEqual([
      "2".repeat(64),
      "3".repeat(64),
    ]);
    expect(reputation.summaryList.map((item) => item.pubkey)).toEqual([PROVIDER_HEX, OTHER_HEX]);
  });
});
