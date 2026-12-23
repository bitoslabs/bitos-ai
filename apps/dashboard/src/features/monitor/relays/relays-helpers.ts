import type { RelayConfig, RelayStatus } from "$lib/types";
import { isValidNpub } from "$lib/utils";

export type RelayDotState = "connected" | "connecting" | "error" | "offline";
export type RelayTone = "ok" | "info" | "err" | "muted";
export type RelayFilter = "all" | "enabled" | "connected" | "issues";
export type RelayRttTone = "ok" | "warn" | "err";

/** Stricter WS validation for the relay manager (wss:// and LAN ws:// only). */
export function validateRelayInput(raw: string): string | null {
  const value = raw.trim();
  if (!value) return "Enter a relay URL, e.g. wss://relay.damus.io";
  let parsed: URL;
  try {
    parsed = new URL(value);
  } catch {
    return "Malformed URL — expected wss://host or ws://192.168.x.x:7777";
  }
  if (parsed.protocol !== "wss:" && parsed.protocol !== "ws:") {
    return "Unsupported scheme — use wss:// (or ws:// for local LAN relays).";
  }
  if (!parsed.hostname) return "Relay URL is missing a hostname.";
  return null;
}

/** Human label for LAN/private WebSocket relays. */
export function relayKindLabel(url: string): string | null {
  try {
    const parsed = new URL(url);
    const host = parsed.hostname.toLowerCase();
    const isPrivate =
      host === "localhost" ||
      host === "127.0.0.1" ||
      host === "::1" ||
      host.startsWith("192.168.") ||
      host.startsWith("10.") ||
      /^172\.(1[6-9]|2\d|3[01])\./.test(host) ||
      host.endsWith(".local");
    if (parsed.protocol === "ws:" || isPrivate) return "LAN";
  } catch {
    // ignore malformed URLs — handled by validation
  }
  return null;
}

export function relayStateMeta(state: RelayStatus["state"]): {
  label: string;
  dot: RelayDotState;
  tone: RelayTone;
} {
  switch (state) {
    case "connected":
      return { label: "Connected", dot: "connected", tone: "ok" };
    case "connecting":
      return { label: "Connecting", dot: "connecting", tone: "info" };
    case "error":
      return { label: "Error", dot: "error", tone: "err" };
    default:
      return { label: "Disconnected", dot: "offline", tone: "muted" };
  }
}

/** Latency threshold bucket used consistently by RTT bar and sparkline. */
export function relayRttTone(rttMs: number): RelayRttTone {
  if (rttMs < 150) return "ok";
  if (rttMs < 400) return "warn";
  return "err";
}

/** Filter predicate for the Relay fleet toolbar pills. */
export function relayMatchesFilter(
  config: RelayConfig,
  status: RelayStatus,
  filter: RelayFilter,
): boolean {
  switch (filter) {
    case "enabled":
      return config.enabled;
    case "connected":
      return config.enabled && status.state === "connected";
    case "issues":
      return (
        config.enabled &&
        (status.state === "error" || (status.rttMs !== null && status.rttMs >= 400))
      );
    default:
      return true;
  }
}

export interface SparklinePoint {
  x: number;
  y: number;
  value: number;
  index: number;
}

export interface SparklineStats {
  /** Valid (non-zero) RTT sample count. */
  sampleCount: number;
  /** Failed probe count (recorded as 0 in rolling history). */
  failedCount: number;
  min: number | null;
  max: number | null;
  avg: number | null;
  latest: number | null;
  /** Continuous polyline segments split on failed probes (0 values). */
  segments: string[];
  /** Optional area path for a single continuous series. */
  areas: string[];
  /** Last valid sample coordinate for the indicator dot. */
  lastPoint: SparklinePoint | null;
  /** X coordinates for failed probe baseline ticks. */
  failedXs: number[];
  /** Human-readable tooltip summary. */
  tooltip: string;
}

/** Compute compact SVG sparkline geometry from rolling RTT history. */
export function buildSparklineStats(
  history: number[],
  width = 112,
  height = 30,
  padX = 3,
  padY = 4,
): SparklineStats {
  const valid = history.filter((v) => v > 0);
  const failedCount = history.filter((v) => v <= 0).length;

  if (history.length === 0) {
    return {
      sampleCount: 0,
      failedCount: 0,
      min: null,
      max: null,
      avg: null,
      latest: null,
      segments: [],
      areas: [],
      lastPoint: null,
      failedXs: [],
      tooltip: "No probe samples yet",
    };
  }

  const innerW = Math.max(1, width - padX * 2);
  const innerH = Math.max(1, height - padY * 2);
  const stepX = history.length > 1 ? innerW / (history.length - 1) : 0;
  const xFor = (i: number) => (history.length > 1 ? padX + i * stepX : width / 2);

  if (valid.length === 0) {
    const failedXs = history.map((_, i) => xFor(i));
    return {
      sampleCount: 0,
      failedCount,
      min: null,
      max: null,
      avg: null,
      latest: null,
      segments: [],
      areas: [],
      lastPoint: null,
      failedXs,
      tooltip: `${failedCount} failed probe${failedCount === 1 ? "" : "s"}`,
    };
  }

  const min = Math.min(...valid);
  const max = Math.max(...valid);
  const avg = Math.round(valid.reduce((sum, v) => sum + v, 0) / valid.length);
  const latest = valid[valid.length - 1];
  const spread = Math.max(1, max - min);
  const yFor = (v: number) => {
    if (max === min) return padY + innerH / 2;
    return padY + innerH - ((v - min) / spread) * innerH;
  };

  const segments: string[] = [];
  const areas: string[] = [];
  const failedXs: number[] = [];
  let current: SparklinePoint[] = [];
  let lastPoint: SparklinePoint | null = null;
  const baseY = height - padY;

  const flush = () => {
    if (current.length === 0) return;
    const line = current.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
    segments.push(line);
    if (current.length > 1) {
      const first = current[0];
      const last = current[current.length - 1];
      areas.push(
        `M ${first.x.toFixed(1)},${baseY} L ${line.replace(/ /g, " L ")} L ${last.x.toFixed(1)},${baseY} Z`,
      );
    }
    current = [];
  };

  for (let i = 0; i < history.length; i += 1) {
    const value = history[i];
    if (value > 0) {
      const pt: SparklinePoint = { x: xFor(i), y: yFor(value), value, index: i };
      current.push(pt);
      lastPoint = pt;
    } else {
      flush();
      failedXs.push(xFor(i));
    }
  }
  flush();

  const parts = [`Latest ${latest} ms`, `avg ${avg} ms`, `min ${min} / max ${max} ms`];
  if (failedCount > 0) {
    parts.push(`${failedCount} failed`);
  }

  return {
    sampleCount: valid.length,
    failedCount,
    min,
    max,
    avg,
    latest,
    segments,
    areas,
    lastPoint,
    failedXs,
    tooltip: parts.join(" · "),
  };
}

/** Sparkline inputs for TimeSeriesChart (RTT history). */
export function relaySparkline(history: number[]): {
  labels: string[];
  series: Array<{ label: string; data: Array<number | null> }>;
} {
  return {
    labels: history.map((_, i) => String(i + 1)),
    series: [{ label: "RTT ms", data: history.length > 0 ? history : [null] }],
  };
}

export interface ClusterInviteTicket {
  cluster_npub: string;
  label: string | null;
  relays: string[];
  ignoredRelays: string[];
}

export type ClusterInviteParseResult =
  | { ok: true; invite: ClusterInviteTicket }
  | { ok: false; error: string };

function normalizeNpub(raw: string): string | null {
  const value = raw.trim().replace(/^nostr:/i, "");
  if (!isValidNpub(value)) return null;
  return value.toLowerCase();
}

/** Parse either a bare cluster npub or an invite JSON ticket. */
export function parseClusterInvite(raw: string): ClusterInviteParseResult {
  const value = raw.trim();
  if (!value) return { ok: false, error: "Paste a cluster npub or invite JSON ticket." };

  const direct = normalizeNpub(value);
  if (direct) {
    return {
      ok: true,
      invite: { cluster_npub: direct, label: null, relays: [], ignoredRelays: [] },
    };
  }

  if (value.startsWith("{")) {
    let parsed: Record<string, unknown>;
    try {
      const candidate = JSON.parse(value) as unknown;
      if (!candidate || typeof candidate !== "object" || Array.isArray(candidate)) {
        return {
          ok: false,
          error: "Invite JSON must be an object with cluster_npub, label, and relays.",
        };
      }
      parsed = candidate as Record<string, unknown>;
    } catch {
      return { ok: false, error: "Invalid invite JSON — check the ticket format and try again." };
    }

    const rawNpub = parsed.cluster_npub ?? parsed.clusterNpub ?? parsed.npub ?? parsed.cluster;
    if (typeof rawNpub !== "string") {
      return { ok: false, error: "Invite ticket is missing cluster_npub (npub1…)." };
    }
    const npub = normalizeNpub(rawNpub);
    if (!npub) {
      return { ok: false, error: "Invite ticket cluster_npub is not a valid npub." };
    }

    const rawLabel = parsed.label ?? parsed.name ?? parsed.title;
    const label =
      typeof rawLabel === "string" && rawLabel.trim() ? rawLabel.trim().slice(0, 80) : null;

    const rawRelays = parsed.relays ?? parsed.relay ?? parsed.relay_urls;
    const candidates: string[] = [];
    if (Array.isArray(rawRelays)) {
      for (const item of rawRelays) {
        if (typeof item === "string") candidates.push(item);
      }
    } else if (typeof rawRelays === "string") {
      candidates.push(rawRelays);
    }

    const relays: string[] = [];
    const ignoredRelays: string[] = [];
    for (const candidate of candidates) {
      const trimmed = candidate.trim();
      if (!trimmed) continue;
      const error = validateRelayInput(trimmed);
      if (error) {
        ignoredRelays.push(trimmed);
        continue;
      }
      if (!relays.includes(trimmed)) relays.push(trimmed);
    }

    return {
      ok: true,
      invite: {
        cluster_npub: npub,
        label,
        relays: relays.slice(0, 20),
        ignoredRelays,
      },
    };
  }

  return { ok: false, error: "Expected a cluster npub (npub1…) or invite JSON ticket." };
}
