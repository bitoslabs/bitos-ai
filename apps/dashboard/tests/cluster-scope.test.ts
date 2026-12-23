import {
  candidateMatchesCluster,
  filterJobsForCluster,
  filterNodesForCluster,
  jobMatchesCluster,
  nodeMatchesCluster,
  normalizeClusterIdentity,
} from "$lib/cluster-scope";
import type { JobRecord, NodeListing } from "$lib/types";
import { hexToNpub } from "$lib/utils";
import { parseJobRequestEvent } from "$services/nostr-client";
import { afterEach, describe, expect, it, vi } from "vitest";

const CLUSTER_HEX = "a".repeat(64);
const CLUSTER_NPUB = hexToNpub(CLUSTER_HEX) as string;
const OTHER_NPUB = hexToNpub("b".repeat(64)) as string;

function node(overrides: Partial<NodeListing> & { id: string }): NodeListing {
  return {
    npub: OTHER_NPUB,
    name: overrides.id,
    service: "llm-inference",
    mode: "paid",
    hardware: "apple-m1",
    models: ["bitos-seed-nano"],
    quantizations: [],
    priceSats: 12,
    unit: "per-1k-tokens",
    latencyMs: 40,
    reliabilityBps: 9800,
    status: "online",
    source: "api",
    updatedAt: 1_000,
    ...overrides,
  };
}

function job(overrides: Partial<JobRecord> & { id: string }): JobRecord {
  return {
    service: "llm-inference",
    requester: OTHER_NPUB,
    worker: null,
    bidSats: 10,
    status: "submitted",
    split: false,
    payloadBytes: 100,
    createdAt: 1_000,
    updatedAt: 1_000,
    progress: 0,
    chunksTotal: 1,
    chunksVerified: 0,
    steps: [],
    ...overrides,
  };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.resetModules();
});

describe("cluster identity helpers", () => {
  it("normalizes npub and hex forms into comparable identities", () => {
    const fromNpub = normalizeClusterIdentity(CLUSTER_NPUB);
    const fromHex = normalizeClusterIdentity(CLUSTER_HEX.toUpperCase());
    expect(fromNpub).toMatchObject({ npub: CLUSTER_NPUB, hex: CLUSTER_HEX });
    expect(fromHex).toMatchObject({ npub: CLUSTER_NPUB, hex: CLUSTER_HEX });
    expect(candidateMatchesCluster(CLUSTER_HEX, fromNpub)).toBe(true);
    expect(candidateMatchesCluster(CLUSTER_NPUB, fromHex)).toBe(true);
    expect(candidateMatchesCluster(OTHER_NPUB, fromNpub)).toBe(false);
    expect(candidateMatchesCluster("", fromNpub)).toBe(false);
  });

  it("matches nodes by identity, raw cluster metadata and p tags", () => {
    const nodes: NodeListing[] = [
      node({ id: "by-npub", npub: CLUSTER_NPUB }),
      node({ id: "by-hex", npub: CLUSTER_HEX }),
      node({
        id: "by-raw-pubkey",
        raw: { pubkey: CLUSTER_HEX, worker_id: "worker-1" },
      }),
      node({
        id: "by-tag",
        raw: { tags: [["p", CLUSTER_NPUB]] },
      }),
      node({
        id: "by-cluster-field",
        raw: { cluster_npub: CLUSTER_NPUB },
      }),
      node({
        id: "unrelated",
        npub: OTHER_NPUB,
        raw: { cluster_npub: OTHER_NPUB, tags: [["p", OTHER_NPUB]] },
      }),
      node({
        id: "cluster-worker-id",
        npub: "worker-2",
        raw: { worker_id: CLUSTER_NPUB },
      }),
    ];
    expect(nodeMatchesCluster(nodes[0], CLUSTER_NPUB)).toBe(true);
    expect(nodeMatchesCluster(nodes[5], CLUSTER_NPUB)).toBe(false);
    expect(nodeMatchesCluster(nodes[6], CLUSTER_NPUB)).toBe(true);
    expect(nodeMatchesCluster(nodes[5], null)).toBe(true);
    expect(filterNodesForCluster(nodes, CLUSTER_NPUB).map((n) => n.id)).toEqual([
      "by-npub",
      "by-hex",
      "by-raw-pubkey",
      "by-tag",
      "by-cluster-field",
      "cluster-worker-id",
    ]);
    expect(filterNodesForCluster(nodes, null)).toHaveLength(nodes.length);
  });

  it("captures the provider p tag on job requests and scopes jobs by identity or pool member", () => {
    const event = parseJobRequestEvent({
      id: "event-1",
      pubkey: OTHER_NPUB,
      created_at: 1_700_000_000,
      kind: 5000,
      content: JSON.stringify({ prompt: "hello" }),
      tags: [
        ["service", "llm-inference"],
        ["bid", "10000", "msats"],
        ["p", CLUSTER_HEX],
      ],
      sig: "sig",
    });
    expect(event?.providerPubkey).toBe(CLUSTER_HEX);
    expect(event && jobMatchesCluster(event, CLUSTER_NPUB)).toBe(true);

    const member = node({ id: "member-worker", npub: CLUSTER_NPUB });
    const jobs: JobRecord[] = [
      job({ id: "requester-match", requester: CLUSTER_NPUB }),
      job({ id: "provider-match", providerPubkey: CLUSTER_HEX }),
      job({ id: "worker-pool-member", worker: "member-worker" }),
      job({ id: "worker-member-npub", worker: member.npub }),
      job({ id: "unrelated", requester: OTHER_NPUB, worker: "other-worker" }),
    ];
    expect(filterJobsForCluster(jobs, CLUSTER_NPUB, [member]).map((j) => j.id)).toEqual([
      "requester-match",
      "provider-match",
      "worker-pool-member",
      "worker-member-npub",
    ]);
    // Without the pool member node list only direct identity matches apply.
    expect(filterJobsForCluster(jobs, CLUSTER_NPUB).map((j) => j.id)).toEqual([
      "requester-match",
      "provider-match",
      "worker-member-npub",
    ]);
  });

  it("scopes on cluster join and restores every node/task on reset", async () => {
    const { relays } = await import("$state/relays.svelte");
    const nodes = [
      node({ id: "pool-node", npub: CLUSTER_NPUB }),
      node({ id: "other-node", npub: OTHER_NPUB }),
    ];
    const tasks = [
      job({ id: "pool-task", requester: CLUSTER_NPUB }),
      job({ id: "other-task", requester: OTHER_NPUB }),
    ];

    relays.joinCluster(CLUSTER_NPUB, "Local Pool", ["wss://relay.pool.example"]);
    expect(relays.clusterNpub).toBe(CLUSTER_NPUB);
    expect(relays.clusterRelays).toEqual(["wss://relay.pool.example"]);

    expect(filterNodesForCluster(nodes, relays.clusterNpub).map((n) => n.id)).toEqual([
      "pool-node",
    ]);
    expect(filterJobsForCluster(tasks, relays.clusterNpub, nodes).map((j) => j.id)).toEqual([
      "pool-task",
    ]);

    relays.leaveCluster();
    expect(relays.clusterNpub).toBeNull();
    expect(relays.clusterLabel).toBeNull();
    expect(relays.clusterRelays).toEqual([]);
    expect(filterNodesForCluster(nodes, relays.clusterNpub).map((n) => n.id)).toEqual([
      "pool-node",
      "other-node",
    ]);
    expect(filterJobsForCluster(tasks, relays.clusterNpub, nodes).map((j) => j.id)).toEqual([
      "pool-task",
      "other-task",
    ]);
  });
});
