import type { MarketplaceEvent, NodeStatusResponse } from "$lib/types";
import {
  type LiveSnapshot,
  applyRelaysSnapshot,
  buildLiveSnapshot,
  offlineSnapshot,
  parseRelaysStatus,
} from "./fleet-helpers";

export type FleetEventState = "connecting" | "open" | "reconnecting" | "closed";

export interface FleetLiveOptions {
  fetchNodeStatus: () => Promise<NodeStatusResponse>;
  refreshWorkers?: () => Promise<void>;
  onSnapshot: (snapshot: LiveSnapshot) => void;
  onSnapshotError?: (message: string | null) => void;
  onWorkersError?: (message: string | null) => void;
  onEventsStatus?: (state: FleetEventState) => void;
  subscribeEvents?: (
    onEvent: (event: MarketplaceEvent) => void,
    onStatus?: (state: FleetEventState, attempt: number) => void,
  ) => () => void;
  nodeStatusIntervalMs?: number;
  workersIntervalMs?: number;
  eventRefreshDelayMs?: number;
  now?: () => number;
}

/**
 * Live refresh controller for Fleet Monitor (D-05.1).
 *
 * - Polls `/v1/node/status` (5s default) and marketplace workers (15s default).
 * - Consumes marketplace SSE events (`relay_status`, `worker_updated`) to update
 *   relay state and refresh worker reliability without reloading the page.
 * - Dedupes concurrent requests; transient errors keep the last good snapshot
 *   visible (only an initial failure produces an offline placeholder).
 * - `stop()` clears every timer and unsubscribes from SSE; late in-flight
 *   results are ignored.
 */
export class FleetLive {
  private readonly options: FleetLiveOptions;
  private started = false;
  private stopped = false;
  private generation = 0;
  private statusTimer: ReturnType<typeof setInterval> | null = null;
  private workersTimer: ReturnType<typeof setInterval> | null = null;
  private eventTimer: ReturnType<typeof setTimeout> | null = null;
  private unsubscribeEvents: (() => void) | null = null;
  private statusInFlight: Promise<void> | null = null;
  private workersInFlight: Promise<void> | null = null;
  private pendingEventRefresh = false;
  private lastSnapshot: LiveSnapshot | null = null;

  constructor(options: FleetLiveOptions) {
    this.options = options;
  }

  get snapshot(): LiveSnapshot | null {
    return this.lastSnapshot;
  }

  get running(): boolean {
    return this.started && !this.stopped;
  }

  private now(): number {
    return (this.options.now ?? Date.now)();
  }

  private errorMessage(error: unknown, fallback: string): string {
    return error instanceof Error && error.message ? error.message : fallback;
  }

  pollNodeStatus(): Promise<void> {
    if (this.stopped) return Promise.resolve();
    if (this.statusInFlight) return this.statusInFlight;
    const generation = this.generation;
    const stale = () => this.stopped || generation !== this.generation;
    const task = (async () => {
      try {
        const raw = await this.options.fetchNodeStatus();
        if (stale()) return;
        const snapshot = buildLiveSnapshot(raw, this.now());
        this.lastSnapshot = snapshot;
        this.options.onSnapshot(snapshot);
        this.options.onSnapshotError?.(null);
      } catch (error) {
        if (stale()) return;
        const message = this.errorMessage(error, "Node status unavailable");
        if (!this.lastSnapshot) {
          const offline = offlineSnapshot(this.now(), message);
          this.lastSnapshot = offline;
          this.options.onSnapshot(offline);
        }
        this.options.onSnapshotError?.(message);
      }
    })();
    this.statusInFlight = task;
    void task.finally(() => {
      if (this.statusInFlight === task) this.statusInFlight = null;
    });
    return task;
  }

  refreshWorkers(): Promise<void> {
    if (this.stopped || !this.options.refreshWorkers) return Promise.resolve();
    if (this.workersInFlight) return this.workersInFlight;
    const refresh = this.options.refreshWorkers;
    const generation = this.generation;
    const stale = () => this.stopped || generation !== this.generation;
    const task = (async () => {
      try {
        await refresh();
        if (stale()) return;
        this.options.onWorkersError?.(null);
      } catch (error) {
        if (stale()) return;
        this.options.onWorkersError?.(this.errorMessage(error, "Worker refresh failed"));
      }
    })();
    this.workersInFlight = task;
    void task.finally(() => {
      if (this.workersInFlight === task) this.workersInFlight = null;
    });
    return task;
  }

  async refreshAll(): Promise<void> {
    if (this.stopped) return;
    this.cancelEventRefresh();
    await Promise.all([this.pollNodeStatus(), this.refreshWorkers()]);
  }

  start(): void {
    if (this.started && !this.stopped) return;
    this.generation += 1;
    this.started = true;
    this.stopped = false;

    void this.pollNodeStatus();
    void this.refreshWorkers();

    this.statusTimer = setInterval(() => {
      void this.pollNodeStatus();
    }, this.options.nodeStatusIntervalMs ?? 5_000);

    if (this.options.refreshWorkers) {
      this.workersTimer = setInterval(() => {
        void this.refreshWorkers();
      }, this.options.workersIntervalMs ?? 15_000);
    }

    if (this.options.subscribeEvents) {
      this.unsubscribeEvents = this.options.subscribeEvents(
        (event) => this.handleEvent(event),
        (state) => {
          if (!this.stopped) this.options.onEventsStatus?.(state);
        },
      );
    }
  }

  stop(): void {
    if (this.stopped) return;
    this.generation += 1;
    this.stopped = true;
    this.started = false;
    if (this.statusTimer) clearInterval(this.statusTimer);
    if (this.workersTimer) clearInterval(this.workersTimer);
    if (this.eventTimer) clearTimeout(this.eventTimer);
    this.statusTimer = null;
    this.workersTimer = null;
    this.eventTimer = null;
    this.unsubscribeEvents?.();
    this.unsubscribeEvents = null;
    this.statusInFlight = null;
    this.workersInFlight = null;
    this.pendingEventRefresh = false;
  }

  handleEvent(event: MarketplaceEvent): void {
    if (this.stopped) return;
    if (event.type === "relay_status") {
      const payload = event.payload as Record<string, unknown>;
      const relays = parseRelaysStatus(payload.relays);
      if (relays && this.lastSnapshot) {
        const next = applyRelaysSnapshot(this.lastSnapshot, relays);
        this.lastSnapshot = next;
        this.options.onSnapshot(next);
        return;
      }
      this.scheduleEventRefresh();
      return;
    }
    if (event.type === "worker_updated") {
      this.scheduleEventRefresh();
    }
  }

  private scheduleEventRefresh(): void {
    if (this.stopped) return;
    this.pendingEventRefresh = true;
    if (this.eventTimer) return;
    this.eventTimer = setTimeout(() => {
      this.eventTimer = null;
      if (this.stopped || !this.pendingEventRefresh) return;
      this.pendingEventRefresh = false;
      void this.pollNodeStatus();
      void this.refreshWorkers();
    }, this.options.eventRefreshDelayMs ?? 250);
  }

  private cancelEventRefresh(): void {
    if (this.eventTimer) clearTimeout(this.eventTimer);
    this.eventTimer = null;
    this.pendingEventRefresh = false;
  }
}
