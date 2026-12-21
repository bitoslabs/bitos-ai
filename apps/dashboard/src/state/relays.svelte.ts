import type { RelayConfig, RelayStatus } from "$lib/types";
import { isValidRelayUrl } from "$lib/utils";
import { probeRelay } from "$services/nostr-client";
import { ui } from "$state/ui.svelte";

const RELAYS_KEY = "bitos.relays";
const HISTORY_LIMIT = 40;

const DEFAULT_RELAYS: RelayConfig[] = [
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
  wotTrusted = $state<string[]>([]);
  clusterNpub = $state<string | null>(null);
  clusterLabel = $state<string | null>(null);
  monitoring = $state(false);
  private timer: ReturnType<typeof setInterval> | null = null;

  get enabledUrls(): string[] {
    return this.configs.filter((c) => c.enabled).map((c) => c.url);
  }

  get connectedCount(): number {
    return Object.values(this.statuses).filter((s) => s.state === "connected").length;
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
    this.persist();
  }

  toggleRelay(url: string, enabled: boolean): void {
    this.configs = this.configs.map((c) => (c.url === url ? { ...c, enabled } : c));
    this.persist();
    if (enabled) void this.probeOne(url);
  }

  setWot(enabled: boolean): void {
    this.wotEnabled = enabled;
  }

  async probeOne(url: string): Promise<void> {
    this.statuses = {
      ...this.statuses,
      [url]: { ...this.statusFor(url), state: "connecting" },
    };
    const started = Date.now();
    const result = await probeRelay(url);
    const prev = this.statusFor(url);
    const history = [...prev.history, result.rttMs ?? 0].slice(-HISTORY_LIMIT);
    this.statuses = {
      ...this.statuses,
      [url]: {
        url,
        state: result.connected ? "connected" : "error",
        rttMs: result.rttMs,
        eventsPerMin: prev.eventsPerMin,
        lastError: result.error,
        lastConnectedAt: result.connected ? Date.now() : prev.lastConnectedAt,
        history,
      },
    };
    void started;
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
    }, intervalMs);
  }

  stopMonitoring(): void {
    this.monitoring = false;
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
  }

  recordEvent(url: string): void {
    const prev = this.statusFor(url);
    if (prev.state !== "connected") return;
    this.statuses = {
      ...this.statuses,
      [url]: {
        ...prev,
        eventsPerMin: Math.min(prev.eventsPerMin + 1, 9999),
      },
    };
  }

  joinCluster(npub: string, label?: string): void {
    this.clusterNpub = npub.trim();
    this.clusterLabel = label?.trim() || null;
    ui.toast("Cluster joined", {
      tone: "success",
      description: label ? `Scoped to ${label}` : "Scoped to cluster npub",
    });
  }

  leaveCluster(): void {
    this.clusterNpub = null;
    this.clusterLabel = null;
  }
}

export const relays = new RelaysStore();
