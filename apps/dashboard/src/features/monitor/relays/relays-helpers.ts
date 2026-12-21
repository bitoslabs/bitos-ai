import type { RelayStatus } from "$lib/types";
import { isValidNpub } from "$lib/utils";

export type RelayDotState = "connected" | "connecting" | "error" | "offline";
export type RelayTone = "ok" | "info" | "err" | "muted";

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
