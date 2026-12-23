import {
  type LiveSnapshot,
  applyRelaysSnapshot,
  buildFleetRows,
  buildLiveSnapshot,
  offlineSnapshot,
  parseRelaysStatus,
} from "$features/provider/fleet/fleet-helpers";
import { FleetLive } from "$features/provider/fleet/fleet-live";
import type { MarketplaceEvent, NodeStatusResponse } from "$lib/types";
import { afterEach, describe, expect, it, vi } from "vitest";

function status(
  overrides: {
    cpuPercent?: number;
    ramUsedMb?: number;
    tempC?: number;
    relays?: { connected: number; total: number };
    loaded?: string[];
    workerState?: string;
  } = {},
): NodeStatusResponse {
  return {
    status: "ok",
    service: "bitos-ai",
    version: "0.1.0",
    readiness: "ready",
    hardware: {
      cpu_arch: "aarch64",
      cpu_model: "Apple M1",
      cores: 8,
      ram_mb: 16384,
      ...(overrides.cpuPercent !== undefined ? { cpu_percent: overrides.cpuPercent } : {}),
      ...(overrides.ramUsedMb !== undefined ? { used_ram_mb: overrides.ramUsedMb } : {}),
      ...(overrides.tempC !== undefined ? { temp_celsius: overrides.tempC } : {}),
    },
    models: {
      default_model: "bitos-seed-nano",
      loaded_count: 1,
      max_loaded_models: 4,
      keep_alive_secs: null,
      loaded: (overrides.loaded ?? ["bitos-seed-nano"]).map((id) => ({
        id,
        adapter: null,
        idle_secs: 1,
        age_secs: 2,
      })),
    },
    lru: { policy: "lru", enabled: true, max_loaded_models: 4, keep_alive_secs: null },
    worker: {
      available: true,
      state: overrides.workerState ?? "active",
      accept_new_jobs: true,
      in_flight_jobs: 0,
      stats: {},
      config: {
        idle_only: false,
        max_cpu_percent: 80,
        max_ram_mb: 8192,
        max_vram_mb: 0,
        max_temp_celsius: 75,
        pause_on_battery: false,
        min_user_idle_secs: 60,
      },
    },
    relays: {
      total: overrides.relays?.total ?? 2,
      connected: overrides.relays?.connected ?? 1,
      items: [],
    },
    npub: "npub1localnode000000000000000000000000000000000000000000000000",
  };
}

async function flush(): Promise<void> {
  await Promise.resolve();
  await Promise.resolve();
}

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("FleetLive periodic refresh", () => {
  it("polls node status periodically and updates fleet rows/telemetry", async () => {
    vi.useFakeTimers();
    let now = 1_700_000_100_000;
    const snapshots: LiveSnapshot[] = [];
    const fetchStatus = vi
      .fn<() => Promise<NodeStatusResponse>>()
      .mockResolvedValueOnce(
        status({ cpuPercent: 12, ramUsedMb: 4096, tempC: 48, relays: { connected: 1, total: 2 } }),
      )
      .mockResolvedValueOnce(
        status({
          cpuPercent: 64,
          ramUsedMb: 6144,
          tempC: 58,
          relays: { connected: 2, total: 2 },
          loaded: ["bitos-seed-3b"],
        }),
      );
    const refreshWorkers = vi.fn(async () => {});

    const live = new FleetLive({
      fetchNodeStatus: fetchStatus,
      refreshWorkers,
      onSnapshot: (snapshot) => snapshots.push(snapshot),
      now: () => now,
      nodeStatusIntervalMs: 5_000,
      workersIntervalMs: 15_000,
    });
    live.start();
    await flush();

    expect(fetchStatus).toHaveBeenCalledTimes(1);
    expect(refreshWorkers).toHaveBeenCalledTimes(1);
    const first = snapshots.at(-1) as LiveSnapshot;
    expect(first.hardware).toMatchObject({ cpuPercent: 12, ramUsedMb: 4096, tempC: 48 });
    expect(first.relays).toMatchObject({ connected: 1, total: 2 });
    const firstRows = buildFleetRows([], first, "Local");
    expect(firstRows[0].telemetry).toMatchObject({ cpuPercent: 12, ramUsedMb: 4096, tempC: 48 });
    expect(firstRows[0].telemetry.activeModel).toBe("bitos-seed-nano");

    now += 5_000;
    await vi.advanceTimersByTimeAsync(5_000);
    expect(fetchStatus).toHaveBeenCalledTimes(2);
    const second = snapshots.at(-1) as LiveSnapshot;
    expect(second.fetchedAt).toBe(now);
    expect(second.hardware).toMatchObject({ cpuPercent: 64, ramUsedMb: 6144, tempC: 58 });
    expect(second.relays).toMatchObject({ connected: 2, total: 2 });
    const secondRows = buildFleetRows([], second, "Local");
    expect(secondRows[0].telemetry).toMatchObject({ cpuPercent: 64, ramUsedMb: 6144, tempC: 58 });
    expect(secondRows[0].telemetry.activeModel).toBe("bitos-seed-3b");

    // Worker refresh interval runs independently (15s).
    now += 10_000;
    await vi.advanceTimersByTimeAsync(10_000);
    expect(refreshWorkers).toHaveBeenCalledTimes(2);
    expect(fetchStatus).toHaveBeenCalledTimes(4);

    live.stop();
    expect(live.running).toBe(false);
    now += 30_000;
    await vi.advanceTimersByTimeAsync(30_000);
    expect(fetchStatus).toHaveBeenCalledTimes(4);
    expect(refreshWorkers).toHaveBeenCalledTimes(2);
  });

  it("dedupes concurrent node-status fetches and keeps previous data on transient errors", async () => {
    vi.useFakeTimers();
    let resolveFirst!: (value: NodeStatusResponse) => void;
    const firstStatus = new Promise<NodeStatusResponse>((resolve) => {
      resolveFirst = resolve;
    });
    const fetchStatus = vi
      .fn<() => Promise<NodeStatusResponse>>()
      .mockReturnValueOnce(firstStatus)
      .mockRejectedValueOnce(new Error("connection refused"))
      .mockResolvedValueOnce(status({ cpuPercent: 70, tempC: 60 }));
    const snapshots: LiveSnapshot[] = [];
    const errors: Array<string | null> = [];

    const live = new FleetLive({
      fetchNodeStatus: fetchStatus,
      onSnapshot: (snapshot) => snapshots.push(snapshot),
      onSnapshotError: (message) => errors.push(message),
      now: () => 1_700_000_200_000,
      nodeStatusIntervalMs: 5_000,
    });
    live.start();
    // Interval fires while the first request is still in flight: no second fetch.
    await vi.advanceTimersByTimeAsync(10_000);
    expect(fetchStatus).toHaveBeenCalledTimes(1);
    expect(snapshots).toHaveLength(0);

    resolveFirst(status({ cpuPercent: 25 }));
    await flush();
    expect(snapshots).toHaveLength(1);
    expect(snapshots[0].hardware?.cpuPercent).toBe(25);
    expect(errors.at(-1)).toBeNull();

    // Transient failure keeps the last live snapshot (no flicker to offline).
    await vi.advanceTimersByTimeAsync(5_000);
    expect(fetchStatus).toHaveBeenCalledTimes(2);
    expect(snapshots).toHaveLength(1);
    expect(snapshots[0].reachable).toBe(true);
    expect(live.snapshot?.hardware?.cpuPercent).toBe(25);
    expect(errors.at(-1)).toContain("connection refused");

    // Recovery updates telemetry and clears the error.
    await vi.advanceTimersByTimeAsync(5_000);
    expect(fetchStatus).toHaveBeenCalledTimes(3);
    expect(snapshots).toHaveLength(2);
    expect(snapshots[1].hardware).toMatchObject({ cpuPercent: 70, tempC: 60 });
    expect(errors.at(-1)).toBeNull();
    live.stop();
  });

  it("keeps an offline placeholder when the first request fails", async () => {
    const fetchStatus = vi
      .fn<() => Promise<NodeStatusResponse>>()
      .mockRejectedValueOnce(new Error("offline"));
    const snapshots: LiveSnapshot[] = [];
    const errors: Array<string | null> = [];
    const live = new FleetLive({
      fetchNodeStatus: fetchStatus,
      onSnapshot: (snapshot) => snapshots.push(snapshot),
      onSnapshotError: (message) => errors.push(message),
    });
    live.start();
    await flush();
    expect(snapshots).toHaveLength(1);
    expect(snapshots[0]).toMatchObject({ reachable: false, error: "offline" });
    expect(errors).toEqual(["offline"]);
    live.stop();
  });
});

describe("FleetLive SSE events and cleanup", () => {
  it("applies relay_status events, refreshes on worker_updated, and unsubscribes on stop", async () => {
    vi.useFakeTimers();
    let onEvent!: (event: MarketplaceEvent) => void;
    const unsubscribe = vi.fn();
    const fetchStatus = vi
      .fn<() => Promise<NodeStatusResponse>>()
      .mockResolvedValue(status({ cpuPercent: 20, relays: { connected: 0, total: 3 } }));
    const refreshWorkers = vi.fn(async () => {});
    const snapshots: LiveSnapshot[] = [];
    const events: string[] = [];

    const live = new FleetLive({
      fetchNodeStatus: fetchStatus,
      refreshWorkers,
      onSnapshot: (snapshot) => snapshots.push(snapshot),
      onEventsStatus: (state) => events.push(state),
      subscribeEvents: (handler, onStatus) => {
        onEvent = handler;
        onStatus?.("open", 0);
        return unsubscribe;
      },
      now: () => 1_700_000_300_000,
      nodeStatusIntervalMs: 60_000,
      workersIntervalMs: 60_000,
      eventRefreshDelayMs: 200,
    });
    live.start();
    await flush();
    expect(fetchStatus).toHaveBeenCalledTimes(1);
    expect(refreshWorkers).toHaveBeenCalledTimes(1);
    expect(events).toEqual(["open"]);

    onEvent({
      type: "relay_status",
      payload: { relays: { total: 3, connected: 3, items: [] }, timestamp_ms: 1 },
      at: 1,
    });
    expect(snapshots.at(-1)?.relays).toMatchObject({ connected: 3, total: 3 });
    expect(snapshots.at(-1)?.hardware?.cpuPercent).toBe(20);

    onEvent({ type: "worker_updated", payload: { action: "updated", worker_id: "w1" }, at: 2 });
    onEvent({ type: "worker_updated", payload: { action: "updated", worker_id: "w2" }, at: 3 });
    await vi.advanceTimersByTimeAsync(199);
    expect(fetchStatus).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1);
    await flush();
    expect(fetchStatus).toHaveBeenCalledTimes(2);
    expect(refreshWorkers).toHaveBeenCalledTimes(2);

    live.stop();
    expect(unsubscribe).toHaveBeenCalledTimes(1);
    // Events after stop are ignored.
    onEvent({ type: "worker_updated", payload: {}, at: 4 });
    await vi.advanceTimersByTimeAsync(1_000);
    expect(fetchStatus).toHaveBeenCalledTimes(2);
    live.stop();
    expect(unsubscribe).toHaveBeenCalledTimes(1);
  });

  it("ignores late in-flight results after stop", async () => {
    let resolvePending!: (value: NodeStatusResponse) => void;
    const pending = new Promise<NodeStatusResponse>((resolve) => {
      resolvePending = resolve;
    });
    const onSnapshot = vi.fn();
    const live = new FleetLive({
      fetchNodeStatus: () => pending,
      onSnapshot,
      nodeStatusIntervalMs: 5_000,
    });
    live.start();
    live.stop();
    resolvePending(status({ cpuPercent: 99 }));
    await flush();
    expect(onSnapshot).not.toHaveBeenCalled();
    expect(live.snapshot).toBeNull();
  });
});

describe("fleet helper relay/temperature parsing", () => {
  it("parses optional relay payloads and ignores malformed shapes", () => {
    expect(parseRelaysStatus(null)).toBeNull();
    expect(parseRelaysStatus({})).toBeNull();
    expect(
      parseRelaysStatus({
        total: 2,
        connected: 1,
        items: [
          {
            url: "wss://relay.example",
            status: "connected",
            attempt: 0,
            consecutive_failures: 0,
            last_error: null,
          },
          { bad: true },
        ],
      }),
    ).toEqual({
      total: 2,
      connected: 1,
      items: [
        {
          url: "wss://relay.example",
          status: "connected",
          attempt: 0,
          consecutive_failures: 0,
          last_error: null,
        },
      ],
    });
  });

  it("applies live relay snapshots onto existing telemetry and preserves optional temp", () => {
    const base = buildLiveSnapshot(status({ cpuPercent: 30, tempC: 55 }), 1_700_000_400_000);
    const next = applyRelaysSnapshot(base, { total: 4, connected: 4, items: [] });
    expect(next.relays).toEqual({ total: 4, connected: 4, items: [] });
    expect(next.hardware?.cpuPercent).toBe(30);
    expect(next.hardware?.tempC).toBe(55);
    expect(offlineSnapshot(1, "down").relays).toBeNull();
  });
});
