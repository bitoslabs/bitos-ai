import type { NodeListing, WorkerProfile } from "$lib/types";
import { mergeNodes, workerToNode } from "$state/nodes.svelte";
import { describe, expect, it } from "vitest";

function node(overrides: Partial<NodeListing> & { id: string }): NodeListing {
  return {
    npub: "npub1demo",
    name: overrides.id,
    service: "llm-inference",
    mode: "free",
    hardware: "apple-m1",
    models: [],
    quantizations: [],
    priceSats: 0,
    unit: "per-1k-tokens",
    latencyMs: 20,
    reliabilityBps: 9500,
    status: "online",
    source: "nostr",
    updatedAt: 1_000,
    ...overrides,
  };
}

function worker(overrides: Partial<WorkerProfile> = {}): WorkerProfile {
  return {
    worker_id: "worker-1",
    models: ["bitos-seed-nano"],
    quantizations: ["Q8_0"],
    vram_mb: 8192,
    ram_mb: 16384,
    compute_score: 900,
    latency_ms: 38,
    price_msats_per_1k_tokens: 12_000,
    payment_rails: ["Lightning"],
    status: "Available",
    updated_at_ms: 1_700_000_000_000,
    reliability_bps: 9820,
    ...overrides,
  };
}

describe("workerToNode", () => {
  it("maps paid GPU worker fields to a NodeListing", () => {
    const result = workerToNode(worker());
    expect(result).toMatchObject({
      id: "worker-1",
      npub: "worker-1",
      name: "worker-1",
      service: "llm-inference",
      mode: "paid",
      hardware: "gpu-cuda",
      models: ["bitos-seed-nano"],
      quantizations: ["Q8_0"],
      priceSats: 12,
      unit: "per-1k-tokens",
      latencyMs: 38,
      reliabilityBps: 9820,
      status: "online",
      source: "api",
      updatedAt: 1_700_000_000_000,
    });
    expect(result.raw).toBeInstanceOf(Object);
  });

  it("maps free CPU workers, rounds small prices and translates statuses", () => {
    const free = workerToNode(
      worker({
        worker_id: "free-cpu",
        price_msats_per_1k_tokens: 0,
        vram_mb: 0,
        status: "Available",
      }),
    );
    expect(free.mode).toBe("free");
    expect(free.hardware).toBe("cpu-x86");
    expect(free.priceSats).toBe(0);

    const busy = workerToNode(worker({ status: "Busy", price_msats_per_1k_tokens: 1500 }));
    expect(busy.status).toBe("busy");
    expect(busy.priceSats).toBe(2);
    expect(workerToNode(worker({ status: "Paused" })).status).toBe("paused");
    expect(workerToNode(worker({ status: "Offline" })).status).toBe("offline");
    expect(workerToNode(worker({ status: "Quarantined" })).status).toBe("quarantined");
    expect(
      workerToNode(worker({ latency_ms: undefined as unknown as number })).latencyMs,
    ).toBeNull();
    expect(
      workerToNode(worker({ reliability_bps: undefined as unknown as number })).reliabilityBps,
    ).toBe(0);
    expect(workerToNode(worker({ updated_at_ms: 0 })).updatedAt).toBeGreaterThan(0);
  });

  it("prefers extended service, mode, pricing and hardware fields when present", () => {
    const result = workerToNode(
      worker({
        service_types: ["image-gen"],
        mode: "pool",
        pricing: { amount_msats: 95_000, unit: "per_image" },
        hardware_class: "gpu",
        status: "Quarantined",
      }),
    );
    expect(result).toMatchObject({
      service: "image-gen",
      mode: "pool",
      priceSats: 95,
      unit: "per-image",
      hardware: "gpu",
      status: "quarantined",
    });
  });
});

describe("mergeNodes", () => {
  it("returns all unique nodes sorted by most recently updated", () => {
    const demo = [node({ id: "demo-a", updatedAt: 100, source: "merged" })];
    const nostr = [
      node({ id: "nostr-b", updatedAt: 500, name: "Nostr B" }),
      node({ id: "nostr-c", updatedAt: 200, name: "Nostr C" }),
    ];
    const merged = mergeNodes([], nostr, demo);
    expect(merged.map((n) => n.id)).toEqual(["nostr-b", "nostr-c", "demo-a"]);
    expect(merged[0].source).toBe("nostr");
    expect(merged[2].source).toBe("merged");
  });

  it("merges by id with precedence api > nostr > demo", () => {
    const demo = [node({ id: "shared", name: "Demo", updatedAt: 100, priceSats: 0 })];
    const nostr = [
      node({ id: "shared", name: "Nostr", updatedAt: 200, priceSats: 5, source: "nostr" }),
    ];
    const api = [node({ id: "shared", name: "API", updatedAt: 300, priceSats: 9, source: "api" })];

    const afterNostr = mergeNodes([], nostr, demo);
    expect(afterNostr).toHaveLength(1);
    expect(afterNostr[0]).toMatchObject({ id: "shared", source: "merged", priceSats: 5 });
    expect(afterNostr[0].name).toBe("Nostr");

    const merged = mergeNodes(api, nostr, demo);
    expect(merged).toHaveLength(1);
    expect(merged[0]).toMatchObject({ id: "shared", source: "merged", priceSats: 9 });
    expect(merged[0].name).toBe("API");
  });

  it("keeps distinct ids from all sources and dedupes duplicate ids within one source", () => {
    const api = [
      node({ id: "api-1", updatedAt: 10 }),
      node({ id: "api-1", updatedAt: 20, name: "Latest" }),
    ];
    const nostr = [node({ id: "nostr-1", updatedAt: 30 })];
    const demo = [node({ id: "demo-1", updatedAt: 40 })];
    const merged = mergeNodes(api, nostr, demo);
    expect(merged).toHaveLength(3);
    expect(merged.map((n) => n.id)).toEqual(["demo-1", "nostr-1", "api-1"]);
    expect(merged.find((n) => n.id === "api-1")?.name).toBe("Latest");
  });

  it("handles empty inputs", () => {
    expect(mergeNodes([], [], [])).toEqual([]);
  });
});
