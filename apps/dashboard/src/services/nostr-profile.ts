import type { NostrEventLike } from "$lib/types";
import { isValidHexPubkey } from "$lib/utils";
import type { UnsignedNostrEvent } from "$services/nostr-auth";
import { sharedNostrPoolClient } from "$services/nostr-client";
import { SimplePool } from "nostr-tools";

/** Fallback relays queried for `kind:0` profile metadata when none are configured. */
export const DEFAULT_PROFILE_RELAYS = [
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
export function parseProfileContent(
  content: string,
): { fields: Omit<NostrProfile, "pubkey" | "updatedAt" | "raw">; raw: Record<string, unknown> } | null {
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
