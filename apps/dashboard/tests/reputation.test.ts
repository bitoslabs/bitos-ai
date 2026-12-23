import { buildTaskViews } from "$features/provider/tasks/claimable-helpers";
import type { NostrEventLike } from "$lib/types";
import type { JobRecord } from "$lib/types";
import {
  KIND_NIP32_LABEL,
  REPUTATION_NAMESPACE,
  parseReputationLabel,
  summarizeReputation,
} from "$state/reputation.svelte";
import { describe, expect, it } from "vitest";

const SUBJECT = "b".repeat(64);

function labelEvent(overrides: Partial<NostrEventLike> = {}): NostrEventLike {
  return {
    id: "e".repeat(64),
    pubkey: "a".repeat(64),
    created_at: 1_700_000_000,
    kind: KIND_NIP32_LABEL,
    tags: [
      ["L", REPUTATION_NAMESPACE],
      ["l", "community-contributor", REPUTATION_NAMESPACE],
      ["p", SUBJECT],
      ["score", "9500"],
      ["metric", "free_contributions", "3"],
      ["metric", "chunk_completion_bps", "10000"],
    ],
    content: "3 verified free contributions",
    sig: "c".repeat(128),
    ...overrides,
  };
}

describe("parseReputationLabel (NIP-32)", () => {
  it("parses a Rust reputation label", () => {
    const parsed = parseReputationLabel(labelEvent());
    expect(parsed).toMatchObject({
      pubkey: SUBJECT,
      label: "community-contributor",
      scoreBps: 9500,
      freeContributions: 3,
      quarantined: false,
      comment: "3 verified free contributions",
    });
    expect(parsed?.metrics.chunk_completion_bps).toBe(10_000);
  });

  it("ignores other namespaces, kinds and invalid subjects", () => {
    expect(parseReputationLabel(labelEvent({ kind: 1 }))).toBeNull();
    expect(
      parseReputationLabel(
        labelEvent({
          tags: [
            ["L", "other/namespace"],
            ["p", SUBJECT],
            ["score", "1"],
          ],
        }),
      ),
    ).toBeNull();
    expect(
      parseReputationLabel(
        labelEvent({
          tags: [
            ["L", REPUTATION_NAMESPACE],
            ["p", "not-a-pubkey"],
            ["score", "1"],
          ],
        }),
      ),
    ).toBeNull();
  });

  it("clamps out-of-range scores and flags quarantine", () => {
    const parsed = parseReputationLabel(
      labelEvent({
        tags: [
          ["L", REPUTATION_NAMESPACE],
          ["p", SUBJECT],
          ["score", "99999"],
          ["t", "bitos-ai-quarantined"],
        ],
      }),
    );
    expect(parsed?.scoreBps).toBe(10_000);
    expect(parsed?.quarantined).toBe(true);
  });
});

describe("summarizeReputation", () => {
  it("means scores across raters and counts free contributions", () => {
    const a = parseReputationLabel(labelEvent({ id: "1".repeat(64), pubkey: "a".repeat(64) }));
    const b = parseReputationLabel(
      labelEvent({
        id: "2".repeat(64),
        pubkey: "d".repeat(64),
        created_at: 1_700_000_100,
        tags: [
          ["L", REPUTATION_NAMESPACE],
          ["p", SUBJECT],
          ["score", "8500"],
          ["metric", "free_contributions", "2"],
        ],
      }),
    );
    const summaries = summarizeReputation([a!, b!]);
    const summary = summaries.get(SUBJECT);
    expect(summary).toMatchObject({
      totalReviews: 2,
      meanScoreBps: 9000,
      reputationBps: 9000,
      positiveReviews: 2,
      freeContributions: 5,
      quarantined: false,
    });
  });

  it("keeps only the newest label per rater (no self-amplification)", () => {
    const tagsFor = (score: string) => [
      ["L", REPUTATION_NAMESPACE],
      ["p", SUBJECT],
      ["score", score],
    ];
    const old = parseReputationLabel(
      labelEvent({ id: "1".repeat(64), tags: tagsFor("1000"), created_at: 100 }),
    );
    const fresh = parseReputationLabel(
      labelEvent({ id: "2".repeat(64), tags: tagsFor("9000"), created_at: 200 }),
    );
    const summary = summarizeReputation([old!, fresh!]).get(SUBJECT);
    expect(summary?.totalReviews).toBe(1);
    expect(summary?.meanScoreBps).toBe(9000);
  });

  it("keeps negative scores visible but clamps the display value", () => {
    const bad = parseReputationLabel(
      labelEvent({
        tags: [
          ["L", REPUTATION_NAMESPACE],
          ["p", SUBJECT],
          ["score", "-4000"],
        ],
      }),
    );
    const summary = summarizeReputation([bad!]).get(SUBJECT);
    expect(summary?.meanScoreBps).toBe(-4000);
    expect(summary?.reputationBps).toBe(0);
  });
});

describe("claimable task board reputation", () => {
  const job = (requester: string): JobRecord =>
    ({
      id: "job-1",
      service: "llm-inference",
      requester,
      worker: null,
      bidSats: 10,
      status: "submitted",
      split: false,
      payloadBytes: 10,
      createdAt: 1_700_000_000_000,
      updatedAt: 1_700_000_000_000,
      progress: 0,
      chunksTotal: 1,
      chunksVerified: 0,
      steps: [],
    }) as JobRecord;
  const rule = {
    enabled: false,
    services: ["llm-inference" as const],
    minBidSats: 0,
    modes: ["paid" as const],
    maxPayloadKb: 64,
  };

  it("does not fabricate a reputation when no NIP-32 label exists", () => {
    const [task] = buildTaskViews([job(SUBJECT)], rule);
    expect(task.reputationBps).toBeNull();
    expect(task.trusted).toBe(false);
    expect(task.reputationReviews).toBe(0);
  });

  it("uses the real aggregate when a lookup provides one", () => {
    const [task] = buildTaskViews([job(SUBJECT)], rule, () => ({
      bps: 9000,
      trusted: true,
      reviews: 2,
    }));
    expect(task.reputationBps).toBe(9000);
    expect(task.trusted).toBe(true);
    expect(task.reputationReviews).toBe(2);
  });
});
