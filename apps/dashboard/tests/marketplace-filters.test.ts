import {
  DEFAULT_NODE_FILTERS,
  type NodeFilters,
  computeNodeStats,
  filterAndSortNodes,
  isFreeNode,
  modeLabel,
  nodeCapabilities,
  nodeStatusDot,
  nodeStatusLabel,
  reliabilityColor,
  reliabilityWidth,
  serviceLabel,
} from "$features/public/marketplace/marketplace-helpers";
import type { NodeListing } from "$lib/types";
import { describe, expect, it } from "vitest";

function node(overrides: Partial<NodeListing> & { id: string }): NodeListing {
  return {
    npub: `npub1${overrides.id}`,
    name: overrides.id,
    service: "llm-inference",
    mode: "paid",
    hardware: "apple-m1",
    models: ["bitos-seed-nano"],
    quantizations: ["Q8_0"],
    priceSats: 12,
    unit: "per-1k-tokens",
    latencyMs: 42,
    reliabilityBps: 9800,
    status: "online",
    source: "api",
    updatedAt: 1_000,
    ...overrides,
  };
}

const NODES: NodeListing[] = [
  node({
    id: "free-mac",
    name: "Free Mac mini",
    mode: "free",
    priceSats: 0,
    latencyMs: 38,
    reliabilityBps: 9820,
    updatedAt: 400,
    region: "LAN",
    models: ["bitos-seed-nano"],
  }),
  node({
    id: "paid-gpu",
    name: "Paid GPU",
    service: "image-gen",
    mode: "paid",
    hardware: "gpu",
    priceSats: 95,
    latencyMs: 1450,
    reliabilityBps: 9890,
    updatedAt: 100,
    models: ["sdxl-turbo"],
    quantizations: ["fp16"],
  }),
  node({
    id: "pool-rtx",
    name: "Pool Worker",
    service: "general-compute",
    mode: "pool",
    hardware: "cpu-x86",
    priceSats: 4,
    latencyMs: 180,
    reliabilityBps: 9110,
    updatedAt: 300,
  }),
  node({
    id: "paused-rpi",
    name: "Paused RPi",
    service: "iot-sensor",
    mode: "free",
    hardware: "rpi5",
    priceSats: 0,
    latencyMs: null,
    reliabilityBps: 9380,
    status: "paused",
    updatedAt: 200,
    region: "Greenhouse",
  }),
  node({
    id: "offline-esp",
    name: "Offline ESP32",
    service: "data-relay",
    mode: "free",
    hardware: "esp32",
    priceSats: 0,
    latencyMs: 210,
    reliabilityBps: 9050,
    status: "offline",
    updatedAt: 50,
  }),
];

function filters(overrides: Partial<NodeFilters> = {}): NodeFilters {
  return { ...DEFAULT_NODE_FILTERS, ...overrides };
}

describe("filterAndSortNodes", () => {
  it("sorts by reliability by default (descending, updatedAt tiebreak)", () => {
    const result = filterAndSortNodes(NODES, filters());
    expect(result.map((n) => n.id)).toEqual([
      "paid-gpu",
      "free-mac",
      "paused-rpi",
      "pool-rtx",
      "offline-esp",
    ]);
  });

  it("searches names, ids, models, services and regions case-insensitively", () => {
    expect(filterAndSortNodes(NODES, filters({ query: "SDXL" })).map((n) => n.id)).toEqual([
      "paid-gpu",
    ]);
    expect(filterAndSortNodes(NODES, filters({ query: "greenhouse" })).map((n) => n.id)).toEqual([
      "paused-rpi",
    ]);
    expect(filterAndSortNodes(NODES, filters({ query: "iot" })).map((n) => n.id)).toEqual([
      "paused-rpi",
    ]);
    expect(filterAndSortNodes(NODES, filters({ query: "free mac" })).map((n) => n.id)).toEqual([
      "free-mac",
    ]);
    expect(filterAndSortNodes(NODES, filters({ query: "no-match" }))).toEqual([]);
  });

  it("filters by service, hardware, mode and price", () => {
    expect(filterAndSortNodes(NODES, filters({ service: "image-gen" })).map((n) => n.id)).toEqual([
      "paid-gpu",
    ]);
    expect(filterAndSortNodes(NODES, filters({ hardware: "rpi5" })).map((n) => n.id)).toEqual([
      "paused-rpi",
    ]);
    expect(filterAndSortNodes(NODES, filters({ mode: "paid" })).map((n) => n.id)).toEqual([
      "paid-gpu",
    ]);
    expect(filterAndSortNodes(NODES, filters({ mode: "pool" })).map((n) => n.id)).toEqual([
      "pool-rtx",
    ]);
    expect(filterAndSortNodes(NODES, filters({ mode: "free" })).map((n) => n.id)).toEqual([
      "free-mac",
      "paused-rpi",
      "offline-esp",
    ]);
    expect(filterAndSortNodes(NODES, filters({ maxPrice: 5 })).map((n) => n.id)).toEqual([
      "free-mac",
      "paused-rpi",
      "pool-rtx",
      "offline-esp",
    ]);
  });

  it("filters by latency, reliability and online-only availability", () => {
    expect(filterAndSortNodes(NODES, filters({ maxLatency: 100 })).map((n) => n.id)).toEqual([
      "free-mac",
    ]);
    expect(
      filterAndSortNodes(NODES, filters({ minReliabilityBps: 9800 })).map((n) => n.id),
    ).toEqual(["paid-gpu", "free-mac"]);
    expect(filterAndSortNodes(NODES, filters({ onlineOnly: true })).map((n) => n.id)).toEqual([
      "paid-gpu",
      "free-mac",
      "pool-rtx",
    ]);
  });

  it("sorts by price, latency, updated and reliability", () => {
    expect(
      filterAndSortNodes(NODES, filters({ sort: "price", mode: "all" })).map((n) => n.id),
    ).toEqual(["free-mac", "paused-rpi", "offline-esp", "pool-rtx", "paid-gpu"]);
    expect(filterAndSortNodes(NODES, filters({ sort: "latency" })).map((n) => n.id)).toEqual([
      "free-mac",
      "pool-rtx",
      "offline-esp",
      "paid-gpu",
      "paused-rpi", // null latency sorts last (Infinity)
    ]);
    expect(filterAndSortNodes(NODES, filters({ sort: "updated" })).map((n) => n.id)).toEqual([
      "free-mac",
      "pool-rtx",
      "paused-rpi",
      "paid-gpu",
      "offline-esp",
    ]);
  });
});

describe("marketplace display helpers", () => {
  it("computes stats and labels", () => {
    const stats = computeNodeStats(NODES);
    expect(stats).toEqual({
      total: 5,
      online: 3,
      free: 3,
      paid: 2,
      pool: 1,
      avgReliabilityBps: Math.round((9820 + 9890 + 9110 + 9380 + 9050) / 5),
      avgLatencyMs: Math.round((38 + 1450 + 180 + 210) / 4),
    });
    expect(computeNodeStats([])).toEqual({
      total: 0,
      online: 0,
      free: 0,
      paid: 0,
      pool: 0,
      avgReliabilityBps: 0,
      avgLatencyMs: null,
    });
  });

  it("labels services, modes and statuses and exposes capabilities", () => {
    expect(serviceLabel("llm-inference")).toBe("LLM Inference");
    expect(serviceLabel("custom-service")).toBe("custom service");
    expect(modeLabel("free")).toBe("Free");
    expect(modeLabel("paid")).toBe("Paid");
    expect(modeLabel("pool")).toBe("Pool / Swarm");
    expect(modeLabel("unknown")).toBe("Unspecified");
    expect(isFreeNode(NODES[0])).toBe(true);
    expect(isFreeNode(NODES[1])).toBe(false);
    expect(nodeStatusDot("online")).toBe("online");
    expect(nodeStatusDot("idle_only")).toBe("warn");
    expect(nodeStatusDot("paused")).toBe("paused");
    expect(nodeStatusDot("quarantined")).toBe("offline");
    expect(nodeStatusLabel("busy")).toBe("Busy");
    expect(nodeStatusLabel("idle_only")).toBe("Idle only");
    expect(reliabilityColor(9800)).toBe("var(--ok)");
    expect(reliabilityColor(9400)).toBe("var(--accent)");
    expect(reliabilityColor(9000)).toBe("var(--warn)");
    expect(reliabilityColor(8000)).toBe("var(--err)");
    expect(reliabilityWidth(9820)).toBe("98.2%");
    expect(reliabilityWidth(12000)).toBe("100%");
    expect(reliabilityWidth(-5)).toBe("0%");
    expect(nodeCapabilities(NODES[0])).toContain("streaming SSE");
    expect(nodeCapabilities(NODES[0])).toContain("free community pool");
    expect(nodeCapabilities(NODES[2])).toContain("Swarm split payout");
    expect(nodeCapabilities(NODES[1])).toContain("quantized (fp16)");
  });
});
