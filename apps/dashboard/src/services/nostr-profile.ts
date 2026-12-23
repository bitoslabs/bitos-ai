import type { NostrEventLike } from "$lib/types";
import { isValidHexPubkey } from "$lib/utils";
import type { UnsignedNostrEvent } from "$services/nostr-auth";
import { sharedNostrPoolClient } from "$services/nostr-client";
import { SimplePool } from "nostr-tools";

/** Fallback relays queried for `kind:0` profile metadata when none are configured. */
export const DEFAULT_PROFILE_RELAYS = [
  "wss://relay.bitos.space",
  "wss://nostr-01.yakihonne.com",
  "wss://relay.damus.io",
  "wss://nos.lol",
  "wss://relay.primal.net",
  "wss://nostr-pub.wellorder.net",
] as const;

const PROFILE_TIMEOUT_MS = 4_000;

export interface NostrProfile {
  pubkey: string;
  name?: string;
  displayName?: string;
  about?: string;
  picture?: string;
  banner?: string;
  nip05?: string;
  lud16?: string;
  lud06?: string;
  website?: string;
  updatedAt: number;
  /** Original parsed JSON object so edits preserve unknown fields from other clients. */
  raw: Record<string, unknown>;
}

export interface NostrProfileDraft {
  name?: string;
  displayName?: string;
  about?: string;
  picture?: string;
  banner?: string;
  nip05?: string;
  lud16?: string;
  website?: string;
}

export interface ProfileEventLike {
  kind: number;
  pubkey?: string;
  created_at: number;
  content: string;
}

export function safeHttpUrl(raw: string | undefined): string | null {
  if (!raw) return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol === "https:" || parsed.protocol === "http:") {
      return parsed.toString();
    }
    return null;
  } catch {
    return null;
  }
}

function stringField(source: Record<string, unknown>, ...keys: string[]): string | undefined {
  for (const key of keys) {
    const value = source[key];
    if (typeof value === "string" && value.trim().length > 0) {
      return value.trim();
    }
  }
  return undefined;
}

/** Parse a `kind:0` event JSON content defensively. */
export function parseProfileContent(content: string): {
  fields: Omit<NostrProfile, "pubkey" | "updatedAt" | "raw">;
  raw: Record<string, unknown>;
} | null {
  try {
    const parsed: unknown = JSON.parse(content);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return null;
    }
    const raw = parsed as Record<string, unknown>;
    const name = stringField(raw, "name");
    const displayName = stringField(raw, "display_name", "displayName");
    const about = stringField(raw, "about");
    const picture = stringField(raw, "picture");
    const banner = stringField(raw, "banner");
    const nip05 = stringField(raw, "nip05");
    const lud16 = stringField(raw, "lud16");
    const lud06 = stringField(raw, "lud06");
    const website = stringField(raw, "website");
    return {
      fields: {
        ...(name ? { name } : {}),
        ...(displayName ? { displayName } : {}),
        ...(about ? { about } : {}),
        ...(picture ? { picture } : {}),
        ...(banner ? { banner } : {}),
        ...(nip05 ? { nip05 } : {}),
        ...(lud16 ? { lud16 } : {}),
        ...(lud06 ? { lud06 } : {}),
        ...(website ? { website } : {}),
      },
      raw,
    };
  } catch {
    return null;
  }
}

/** Pick the newest valid `kind:0` event from one or more relays. */
export function selectLatestProfileEvent<T extends ProfileEventLike>(
  events: readonly T[],
): T | null {
  let latest: T | null = null;
  for (const event of events) {
    if (
      event.kind !== 0 ||
      typeof event.content !== "string" ||
      !Number.isFinite(event.created_at)
    ) {
      continue;
    }
    if (!latest || event.created_at > latest.created_at) {
      latest = event;
    }
  }
  return latest;
}

/** Merge user-configured relays with safe public defaults without duplicates. */
export function mergeProfileRelays(preferred?: readonly string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const candidate of [...(preferred ?? []), ...DEFAULT_PROFILE_RELAYS]) {
    const url = candidate.trim();
    if (!url || !/^wss?:\/\//i.test(url) || seen.has(url)) continue;
    seen.add(url);
    out.push(url);
  }
  return out;
}

/** Fetch the latest `kind:0` profile metadata for a pubkey from relays. */
export async function fetchNostrProfile(
  pubkey: string,
  options: { relays?: readonly string[]; timeoutMs?: number } = {},
): Promise<NostrProfile | null> {
  const normalized = pubkey.trim().toLowerCase();
  if (!isValidHexPubkey(normalized)) return null;

  const relays = mergeProfileRelays(options.relays);
  const timeoutMs = options.timeoutMs ?? PROFILE_TIMEOUT_MS;
  const pool = new SimplePool();
  try {
    const events = await pool.querySync(
      relays,
      { kinds: [0], authors: [normalized], limit: 5 },
      { maxWait: timeoutMs },
    );
    const latest = selectLatestProfileEvent(events);
    if (!latest) return null;
    const parsed = parseProfileContent(latest.content);
    if (!parsed) return null;
    return {
      pubkey: normalized,
      ...parsed.fields,
      updatedAt: latest.created_at * 1000,
      raw: parsed.raw,
    };
  } catch {
    return null;
  } finally {
    try {
      pool.destroy();
    } catch {
      // ignore socket cleanup errors
    }
  }
}

/** Build a `kind:0` event template preserving unknown existing metadata fields. */
export function buildProfileEventTemplate(
  draft: NostrProfileDraft,
  existingRaw: Record<string, unknown> = {},
  createdAt = Math.floor(Date.now() / 1000),
): UnsignedNostrEvent {
  const next: Record<string, unknown> = { ...existingRaw };
  const setOrDelete = (key: string, value: string | undefined) => {
    const trimmed = value?.trim();
    if (trimmed) next[key] = trimmed;
    else delete next[key];
  };
  setOrDelete("name", draft.name);
  setOrDelete("display_name", draft.displayName);
  setOrDelete("about", draft.about);
  setOrDelete("picture", draft.picture);
  setOrDelete("banner", draft.banner);
  setOrDelete("nip05", draft.nip05);
  setOrDelete("lud16", draft.lud16);
  setOrDelete("website", draft.website);

  return {
    kind: 0,
    created_at: createdAt,
    tags: [],
    content: JSON.stringify(next),
  };
}

/** Sign and publish a `kind:0` metadata update to the target relays. */
export async function publishNostrProfile(input: {
  draft: NostrProfileDraft;
  existingRaw?: Record<string, unknown>;
  relays: readonly string[];
  signEvent: (event: UnsignedNostrEvent) => Promise<NostrEventLike>;
}): Promise<NostrProfile> {
  const relays = [...new Set(input.relays.map((r) => r.trim()).filter(Boolean))];
  if (relays.length === 0) {
    throw new Error("No writable Nostr relays configured. Add a relay in Monitor → Relays first.");
  }
  const template = buildProfileEventTemplate(input.draft, input.existingRaw);
  const signed = await input.signEvent(template);
  await sharedNostrPoolClient.publish(relays, signed);
  const parsed = parseProfileContent(signed.content);
  return {
    pubkey: signed.pubkey.toLowerCase(),
    ...(parsed?.fields ?? {}),
    updatedAt: signed.created_at * 1000,
    raw: parsed?.raw ?? {},
  };
}

// ---------------------------------------------------------------------------
// NIP-05 Verification (`/.well-known/nostr.json`)
// ---------------------------------------------------------------------------

export interface Nip05CheckResult {
  verified: boolean;
  nip05: string;
  matchedPubkey?: string;
  reason?: string;
}

export function parseNip05Identifier(raw: string): { name: string; domain: string } | null {
  const trimmed = raw.trim().toLowerCase();
  if (!trimmed) return null;
  const parts = trimmed.split("@");
  if (parts.length !== 2) return null;
  const [name, domain] = parts;
  if (!name || !domain || !domain.includes(".") || /\s/.test(trimmed)) return null;
  if (!/^[a-z0-9._-]+$/.test(name)) return null;
  if (!/^[a-z0-9.-]+$/.test(domain)) return null;
  return { name, domain };
}

/** Verify a NIP-05 identifier against `https://<domain>/.well-known/nostr.json`. */
export async function verifyNip05(
  nip05: string,
  expectedPubkeyHex: string,
  fetchFn: typeof fetch = fetch,
): Promise<Nip05CheckResult> {
  const parsed = parseNip05Identifier(nip05);
  const expected = expectedPubkeyHex.trim().toLowerCase();
  if (!parsed || !isValidHexPubkey(expected)) {
    return { verified: false, nip05, reason: "Invalid NIP-05 identifier or pubkey." };
  }
  const url = `https://${parsed.domain}/.well-known/nostr.json?name=${encodeURIComponent(parsed.name)}`;
  try {
    const response = await fetchFn(url, { headers: { Accept: "application/json" } });
    if (!response.ok) {
      return { verified: false, nip05, reason: `HTTP ${response.status} from ${parsed.domain}` };
    }
    const json = (await response.json()) as { names?: Record<string, unknown> };
    const matched = json?.names?.[parsed.name];
    if (typeof matched !== "string" || !isValidHexPubkey(matched)) {
      return { verified: false, nip05, reason: "Name not found in nostr.json" };
    }
    const normalizedMatch = matched.toLowerCase();
    return normalizedMatch === expected
      ? { verified: true, nip05, matchedPubkey: normalizedMatch }
      : {
          verified: false,
          nip05,
          matchedPubkey: normalizedMatch,
          reason: "NIP-05 points to a different public key.",
        };
  } catch (error) {
    return {
      verified: false,
      nip05,
      reason: error instanceof Error ? error.message : "Network or CORS error during lookup.",
    };
  }
}

// ---------------------------------------------------------------------------
// NIP-65 Relay List Metadata (`kind:10002`)
// ---------------------------------------------------------------------------

export const KIND_RELAY_LIST = 10002;

export interface Nip65RelayEntry {
  url: string;
  read: boolean;
  write: boolean;
}

/** Parse `r` tags from a NIP-65 `kind:10002` relay list event. */
export function parseNip65RelayTags(tags: readonly string[][]): Nip65RelayEntry[] {
  const map = new Map<string, Nip65RelayEntry>();
  for (const tag of tags) {
    if (tag[0] !== "r") continue;
    const url = (tag[1] ?? "").trim();
    if (!/^wss?:\/\/[^\s]+$/i.test(url)) continue;
    const marker = (tag[2] ?? "").trim().toLowerCase();
    const read = marker === "" || marker === "read";
    const write = marker === "" || marker === "write";
    const existing = map.get(url);
    map.set(url, {
      url,
      read: existing ? existing.read || read : read,
      write: existing ? existing.write || write : write,
    });
  }
  return [...map.values()];
}

/** Build a NIP-65 `kind:10002` relay list event template. */
export function buildNip65EventTemplate(
  entries: readonly Nip65RelayEntry[],
  createdAt = Math.floor(Date.now() / 1000),
): UnsignedNostrEvent {
  const tags: string[][] = [];
  for (const entry of entries) {
    const url = entry.url.trim();
    if (!/^wss?:\/\/[^\s]+$/i.test(url)) continue;
    if (entry.read && entry.write) tags.push(["r", url]);
    else if (entry.read) tags.push(["r", url, "read"]);
    else if (entry.write) tags.push(["r", url, "write"]);
  }
  return {
    kind: KIND_RELAY_LIST,
    created_at: createdAt,
    tags,
    content: "",
  };
}

/** Fetch the newest NIP-65 `kind:10002` relay list for a pubkey. */
export async function fetchNip65Relays(
  pubkey: string,
  options: { relays?: readonly string[]; timeoutMs?: number } = {},
): Promise<Nip65RelayEntry[]> {
  const normalized = pubkey.trim().toLowerCase();
  if (!isValidHexPubkey(normalized)) return [];
  const relays = mergeProfileRelays(options.relays);
  const pool = new SimplePool();
  try {
    const events = await pool.querySync(
      relays,
      { kinds: [KIND_RELAY_LIST], authors: [normalized], limit: 5 },
      { maxWait: options.timeoutMs ?? PROFILE_TIMEOUT_MS },
    );
    let latest: { created_at: number; tags: string[][] } | null = null;
    for (const event of events) {
      if (event.kind !== KIND_RELAY_LIST) continue;
      if (!latest || event.created_at > latest.created_at) {
        latest = event;
      }
    }
    return latest ? parseNip65RelayTags(latest.tags) : [];
  } catch {
    return [];
  } finally {
    try {
      pool.destroy();
    } catch {
      // ignore socket cleanup errors
    }
  }
}

/** Sign and publish a NIP-65 `kind:10002` relay list event. */
export async function publishNip65Relays(input: {
  entries: readonly Nip65RelayEntry[];
  targetRelays: readonly string[];
  signEvent: (event: UnsignedNostrEvent) => Promise<NostrEventLike>;
}): Promise<NostrEventLike> {
  const relays = [...new Set(input.targetRelays.map((r) => r.trim()).filter(Boolean))];
  if (relays.length === 0) {
    throw new Error("No writable relays available to publish kind:10002.");
  }
  const signed = await input.signEvent(buildNip65EventTemplate(input.entries));
  await sharedNostrPoolClient.publish(relays, signed);
  return signed;
}
