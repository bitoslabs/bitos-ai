import {
  buildFleetRows,
  buildLiveSnapshot,
  buildMetrics,
  deriveTelemetry,
  offlineSnapshot,
} from "$features/provider/fleet/fleet-helpers";
import { buildChatTargets } from "$features/public/chat/chat-helpers";
import type { NodeListing } from "$lib/types";
import type { EndpointConfig } from "$lib/types";
import { describe, expect, it } from "vitest";

function node(overrides: Partial<NodeListing> & { id: string }): NodeListing {
  return {
    npub: "npub1demo",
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
    updatedAt: 1_700_000_000_000,
    ...overrides,
  };
}

const ENDPOINT: EndpointConfig = {
  id: "local",
  label: "Local Node",
  baseUrl: "http://127.0.0.1:8080",
  scope: "owner",
};

describe("fleet telemetry honesty", () => {
  it("reports no load/temp/usage without a live snapshot", () => {
    const telemetry = deriveTelemetry(node({ id: "relay-1", ramMb: 16384, vramMb: 0 }));
    expect(telemetry.live).toBe(false);
    expect(telemetry.demo).toBe(true);
    expect(telemetry.cpuPercent).toBeNull();
    expect(telemetry.tempC).toBeNull();
    expect(telemetry.ramUsedMb).toBeNull();
    expect(telemetry.vramUsedMb).toBeNull();
    // Advertised capacity is still carried through.
    expect(telemetry.ramTotalMb).toBe(16384);
  });

  it("renders missing metrics as muted dashes with no fabricated alert", () => {
    const row = buildFleetRows([node({ id: "relay-1", status: "paused" })], null)[0];
    expect(row.pauseReason).toBe("idle");
    const metrics = buildMetrics(row);
    const cpu = metrics.find((m) => m.key === "cpu");
    const temp = metrics.find((m) => m.key === "temp");
    expect(cpu).toMatchObject({ value: "—", tone: "muted", flag: null });
    expect(temp).toMatchObject({ value: "—", tone: "muted", flag: null });
  });

  it("uses live snapshot totals and any reported measurements", () => {
    const snapshot = buildLiveSnapshot(
      {
        status: "ok",
        service: "bitos-ai",
        version: "0.1.0",
        readiness: "ready",
        hardware: {
          cpu_arch: "aarch64",
          cpu_model: "Apple M1",
          cores: 8,
          ram_mb: 16384,
          // @ts-expect-error optional future field
          cpu_percent: 37,
        },
        models: {
          default_model: "bitos-seed-nano",
          loaded_count: 1,
          max_loaded_models: 4,
          keep_alive_secs: null,
          loaded: [{ id: "bitos-seed-nano", adapter: null, idle_secs: 1, age_secs: 2 }],
        },
        lru: { policy: "lru", enabled: true, max_loaded_models: 4, keep_alive_secs: null },
        worker: {
          available: true,
          state: "active",
          accept_new_jobs: true,
          in_flight_jobs: 0,
          stats: {},
          config: {
            idle_only: false,
            max_cpu_percent: 90,
            max_ram_mb: 8192,
            max_vram_mb: 0,
            max_temp_celsius: 80,
            pause_on_battery: false,
            min_user_idle_secs: 60,
          },
        },
        relays: { total: 0, connected: 0, items: [] },
        npub: "npub1localnode",
      },
      1_700_000_100_000,
    );
    const rows = buildFleetRows([], snapshot, "Local");
    expect(rows).toHaveLength(1);
    expect(rows[0].live).toBe(true);
    expect(rows[0].telemetry.ramTotalMb).toBe(16384);
    expect(rows[0].telemetry.cpuPercent).toBe(37);
    expect(rows[0].telemetry.thresholds.maxCpuPercent).toBe(90);
    // Temperature is not reported by the endpoint: stays unknown.
    expect(rows[0].telemetry.tempC).toBeNull();
  });

  it("offline snapshot yields no live rows", () => {
    const rows = buildFleetRows([node({ id: "a" })], offlineSnapshot(1_700_000_000_000));
    expect(rows.every((r) => !r.live)).toBe(true);
  });
});

describe("chat targets", () => {
  it("routes relay-discovered workers to targeted DVM chat", () => {
    const pubkey = "a".repeat(64);
    const targets = buildChatTargets(
      [
        node({ id: "local-api", source: "api", npub: "worker-1" }),
        node({ id: "relay-node", source: "nostr", npub: pubkey }),
        node({ id: "demo-node", source: "merged", npub: "npub1demo" }),
      ],
      ENDPOINT,
    );
    const byNodeId = new Map(targets.filter((t) => t.nodeId).map((t) => [t.nodeId, t]));
    expect(byNodeId.get("local-api")).toMatchObject({ type: "node", id: "node:local-api" });
    expect(byNodeId.get("relay-node")).toMatchObject({ type: "dvm", id: "dvm:relay-node" });
    expect(byNodeId.get("relay-node")?.node?.npub).toBe(pubkey);
    expect(byNodeId.get("demo-node")).toMatchObject({ type: "node" });
    // A relay worker advertising a NIP-44 peer key gets E2EE chat.
    const e2eeTargets = buildChatTargets(
      [node({ id: "e2ee-worker", source: "nostr", npub: pubkey, x25519Pubkey: pubkey })],
      ENDPOINT,
    );
    expect(e2eeTargets.find((t) => t.nodeId === "e2ee-worker")).toMatchObject({
      type: "dvm",
      e2ee: true,
    });
    // The generic broadcast DVM target still exists.
    expect(targets.some((t) => t.id === "dvm")).toBe(true);
  });
});
