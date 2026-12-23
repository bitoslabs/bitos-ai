import type { RelayConfig, RelayStatus } from "$lib/types";
import { isValidRelayUrl } from "$lib/utils";
import { probeRelay } from "$services/nostr-client";
import { ui } from "$state/ui.svelte";

const RELAYS_KEY = "bitos.relays";
const HISTORY_LIMIT = 40;

const DEFAULT_RELAYS: RelayConfig[] = [
  { url: "wss://relay.bitos.space", enabled: true, read: true, write: true },
  { url: "wss://nostr-01.yakihonne.com", enabled: true, read: true, write: true },
  { url: "wss://relay.damus.io", enabled: true, read: true, write: true },
  { url: "wss://nos.lol", enabled: true, read: true, write: true },
  { url: "wss://relay.nostr.band", enabled: false, read: true, write: false },
];

function loadRelays(): RelayConfig[] {
  if (typeof localStorage === "undefined") return DEFAULT_RELAYS.map((r) => ({ ...r }));
  try {
    const raw = localStorage.getItem(RELAYS_KEY);
    if (!raw) return DEFAULT_RELAYS.map((r) => ({ ...r }));
    const parsed = JSON.parse(raw) as RelayConfig[];
    if (!Array.isArray(parsed) || parsed.length === 0) return DEFAULT_RELAYS.map((r) => ({ ...r }));
    return parsed
      .filter((r) => r && isValidRelayUrl(r.url))
      .map((r) => ({
        url: r.url,
        enabled: r.enabled !== false,
        read: r.read !== false,
        write: r.write !== false,
      }));
  } catch {
    return DEFAULT_RELAYS.map((r) => ({ ...r }));
  }
}

class RelaysStore {
  configs = $state<RelayConfig[]>(loadRelays());
  statuses = $state<Record<string, RelayStatus>>({});
  wotEnabled = $state(false);
  clusterNpub = $state<string | null>(null);
  clusterLabel = $state<string | null>(null);
  /** Recommended relays supplied by the active cluster invite (display/persistence only). */
  clusterRelays = $state<string[]>([]);
  monitoring = $state(false);
  private timer: ReturnType<typeof setInterval> | null = null;
  /** Relays currently held open by the shared Nostr pool (not just probe sockets). */
  private poolConnected = new Set<string>();
  /** Rolling timestamps backing `eventsPerMin` per relay. */
  private eventTimes = new Map<string, number[]>();
  private readonly eventWindowMs = 60_000;

  get enabledUrls(): string[] {
    return this.configs.filter((c) => c.enabled).map((c) => c.url);
  }

  get connectedCount(): number {
    return this.enabledUrls.filter((url) => this.statuses[url]?.state === "connected").length;
  }

  get readUrls(): string[] {
    return this.configs.filter((c) => c.enabled && c.read).map((c) => c.url);
  }

  get writeUrls(): string[] {
    return this.configs.filter((c) => c.enabled && c.write).map((c) => c.url);
  }

  statusFor(url: string): RelayStatus {
    return (
      this.statuses[url] ?? {
        url,
        state: "disconnected",
        rttMs: null,
        eventsPerMin: 0,
        lastError: null,
        lastConnectedAt: null,
        history: [],
      }
    );
  }

  persist(): void {
    if (typeof localStorage === "undefined") return;
    try {
      localStorage.setItem(RELAYS_KEY, JSON.stringify(this.configs));
    } catch {
      // ignore storage errors
    }
  }

  addRelay(rawUrl: string): boolean {
    const url = rawUrl.trim();
    if (!isValidRelayUrl(url)) {
      ui.toast("Invalid relay URL", {
        tone: "error",
        description: "Use a wss://, ws://, https:// or http:// URL.",
      });
      return false;
    }
    if (this.configs.some((c) => c.url === url)) {
      ui.toast("Relay already added", { tone: "warning", dedupeKey: "relay-dup" });
      return false;
    }
    this.configs = [...this.configs, { url, enabled: true, read: true, write: true }];
    this.persist();
    void this.probeOne(url);
    return true;
  }

  removeRelay(url: string): void {
    this.configs = this.configs.filter((c) => c.url !== url);
    const nextStatuses = { ...this.statuses };
    delete nextStatuses[url];
    this.statuses = nextStatuses;
    this.poolConnected.delete(url);
    this.eventTimes.delete(url);
    this.persist();
  }

  toggleRelay(url: string, enabled: boolean): void {
    this.configs = this.configs.map((c) => (c.url === url ? { ...c, enabled } : c));
    this.persist();
    if (enabled) {
      void this.probeOne(url);
    } else {
      this.poolConnected.delete(url);
      const prev = this.statuses[url];
      if (prev && (prev.state === "connected" || prev.state === "connecting")) {
        this.statuses = {
          ...this.statuses,
          [url]: { ...prev, state: "disconnected" },
        };
      }
    }
  }

  setWot(enabled: boolean): void {
    this.wotEnabled = enabled;
  }

  async probeOne(url: string): Promise<void> {
    const before = this.statusFor(url);
    if (before.state !== "connected") {
      this.statuses = {
        ...this.statuses,
        [url]: { ...before, state: "connecting" },
      };
    }
    const result = await probeRelay(url);
    const prev = this.statusFor(url);
    const pooled = this.poolConnected.has(url);
    const connected = result.connected || pooled;
    const history = [...prev.history, result.rttMs ?? 0].slice(-HISTORY_LIMIT);
    this.statuses = {
      ...this.statuses,
      [url]: {
        url,
        state: connected ? "connected" : "error",
        rttMs: result.rttMs ?? prev.rttMs,
        eventsPerMin: prev.eventsPerMin,
        lastError: connected ? null : result.error,
        lastConnectedAt: connected ? Date.now() : prev.lastConnectedAt,
        history,
      },
    };
  }

  async probeAll(): Promise<void> {
    const urls = this.enabledUrls;
    await Promise.all(urls.map((url) => this.probeOne(url)));
  }

  startMonitoring(intervalMs = 15_000): void {
    if (this.monitoring) return;
    this.monitoring = true;
    void this.probeAll();
    this.timer = setInterval(() => {
      void this.probeAll();
      this.pruneEventRates();
    }, intervalMs);
  }

  stopMonitoring(): void {
    this.monitoring = false;
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
  }

  /** Mark a relay as connected from the live Nostr pool (not a probe). */
  markConnected(url: string): void {
    this.poolConnected.add(url);
    const prev = this.statusFor(url);
    this.statuses = {
      ...this.statuses,
      [url]: {
        ...prev,
        state: "connected",
        lastError: null,
        lastConnectedAt: prev.lastConnectedAt ?? Date.now(),
      },
    };
  }

  /** Mark a relay as disconnected/errored when the pool loses it. */
  markDisconnected(url: string, reason?: string): void {
    this.poolConnected.delete(url);
    const prev = this.statusFor(url);
    this.statuses = {
      ...this.statuses,
      [url]: {
        ...prev,
        state: reason ? "error" : "disconnected",
        lastError: reason ?? null,
      },
    };
  }

  /** Reconcile pool connection state for relays the pool has opened. */
  syncPoolStatus(status: Map<string, boolean>): void {
    for (const [url, connected] of status) {
      const cfg = this.configs.find((c) => c.url === url);
      if (!cfg) continue;
      if (connected && cfg.enabled) this.markConnected(url);
      else if (this.poolConnected.has(url)) this.markDisconnected(url);
    }
  }

  recordEvent(url: string): void {
    const prev = this.statusFor(url);
    if (prev.state !== "connected") return;
    const now = Date.now();
    const times = (this.eventTimes.get(url) ?? []).filter((t) => now - t < this.eventWindowMs);
    times.push(now);
    this.eventTimes.set(url, times);
    this.statuses = {
      ...this.statuses,
      [url]: { ...prev, eventsPerMin: times.length },
    };
  }

  /** Drop event timestamps that fell out of the one-minute window. */
  pruneEventRates(): void {
    const now = Date.now();
    for (const [url, times] of this.eventTimes) {
      const fresh = times.filter((t) => now - t < this.eventWindowMs);
      if (fresh.length === 0) this.eventTimes.delete(url);
      else this.eventTimes.set(url, fresh);
      const prev = this.statuses[url];
      if (prev && prev.eventsPerMin !== fresh.length) {
        this.statuses = { ...this.statuses, [url]: { ...prev, eventsPerMin: fresh.length } };
      }
    }
  }

  joinCluster(npub: string, label?: string, relayUrls: string[] = []): void {
    this.clusterNpub = npub.trim();
    this.clusterLabel = label?.trim() || null;
    this.clusterRelays = [...new Set(relayUrls.map((url) => url.trim()).filter(Boolean))];
    ui.toast("Cluster joined", {
      tone: "success",
      description: label ? `Scoped to ${label}` : "Scoped to cluster npub",
    });
  }

  leaveCluster(): void {
    this.clusterNpub = null;
    this.clusterLabel = null;
    this.clusterRelays = [];
  }
}

export const relays = new RelaysStore();
