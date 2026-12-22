import type { NostrEventLike } from "$lib/types";
import { isValidHexPubkey, npubToHex } from "$lib/utils";
import { getNip07, sharedNostrPoolClient } from "$services/nostr-client";
import { auth } from "$state/auth.svelte";

export const KIND_ZAP_REQUEST = 9734;

export interface ZapEndpoint {
  /** LNURL callback that mints the invoice once a signed kind:9734 is attached. */
  callback: string;
  /** Recipient secp256k1 pubkey (hex) from the LNURL metadata. */
  recipientPubkey: string;
  minSendableMsats: number;
  maxSendableMsats: number;
}

export interface ZapDeps {
  fetchFn?: typeof fetch;
  /** Resolve an npub/hex pubkey to its kind:0 profile content (lud16/lud06). */
  resolveProfile?: (pubkeyHex: string) => Promise<Record<string, unknown> | null>;
  signEvent?: (template: {
    kind: number;
    created_at: number;
    tags: string[][];
    content: string;
  }) => Promise<NostrEventLike>;
}

export interface ZapOutcome {
  requestId: string;
  recipientPubkey: string;
  invoice: string;
  amountMsats: number;
}

/** Parse a Lightning address (`name@domain`) into its LNURLp well-known parts. */
export function parseLightningAddress(input: string): { username: string; domain: string } | null {
  const match = input.trim().match(/^([^@\s/]+)@([^@\s/]+)$/);
  if (!match) return null;
  return { username: match[1], domain: match[2] };
}

const BECH32_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l";

function bech32Polymod(values: number[]): number {
  const GEN = [0x3b6a57b2, 0x26508e6d, 0x1ea119fa, 0x3d4233dd, 0x2a1462b3];
  let chk = 1;
  for (const v of values) {
    const top = chk >> 25;
    chk = ((chk & 0x1ffffff) << 5) ^ v;
    for (let i = 0; i < 5; i += 1) {
      if ((top >> i) & 1) chk ^= GEN[i];
    }
  }
  return chk;
}

function convertBits(data: number[], fromBits: number, toBits: number): number[] | null {
  let acc = 0;
  let bits = 0;
  const out: number[] = [];
  const maxv = (1 << toBits) - 1;
  for (const value of data) {
    if (value < 0 || value >> fromBits) return null;
    acc = (acc << fromBits) | value;
    bits += fromBits;
    while (bits >= toBits) {
      bits -= toBits;
      out.push((acc >> bits) & maxv);
    }
  }
  if (bits >= fromBits || ((acc << (toBits - bits)) & maxv) !== 0) return null;
  return out;
}

/** Decode a LUD-06 `lnurl1…` bech32 string to its URL. Returns null when invalid. */
export function decodeLnurl(lnurl: string): string | null {
  const value = lnurl.trim().toLowerCase();
  if (!value.startsWith("lnurl1")) return null;
  const words: number[] = [];
  for (const ch of value.slice(6)) {
    const idx = BECH32_CHARSET.indexOf(ch);
    if (idx === -1) return null;
    words.push(idx);
  }
  if (words.length < 7) return null;
  const hrpExpanded: number[] = [];
  for (const ch of "lnurl") hrpExpanded.push(ch.charCodeAt(0) >> 5);
  hrpExpanded.push(0);
  for (const ch of "lnurl") hrpExpanded.push(ch.charCodeAt(0) & 31);
  if (bech32Polymod([...hrpExpanded, ...words]) !== 1) return null;
  const bytes = convertBits(words.slice(0, -6), 5, 8);
  if (!bytes) return null;
  try {
    return new TextDecoder().decode(new Uint8Array(bytes));
  } catch {
    return null;
  }
}

/** Default profile lookup: subscribe kind:0 for the pubkey on the configured relays. */
export function fetchProfileContent(
  pubkeyHex: string,
  relayUrls: string[],
  timeoutMs = 8_000,
): Promise<Record<string, unknown> | null> {
  if (relayUrls.length === 0) return Promise.resolve(null);
  return new Promise((resolve) => {
    let done = false;
    const finish = (value: Record<string, unknown> | null) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      unsubscribe();
      resolve(value);
    };
    const timer = setTimeout(() => finish(null), timeoutMs);
    const unsubscribe = sharedNostrPoolClient.subscribe(
      [{ kinds: [0], authors: [pubkeyHex], limit: 1 }],
      {
        relays: relayUrls,
        onEvent: (event) => {
          try {
            const parsed = JSON.parse(event.content) as Record<string, unknown>;
            finish(parsed && typeof parsed === "object" ? parsed : null);
          } catch {
            finish(null);
          }
        },
      },
    );
  });
}

/**
 * Resolve a zap target (Lightning address, npub, hex pubkey, or LNURL) to its
 * LNURLp endpoint. Follows NIP-57: the endpoint must advertise `allowsNostr`
 * and a `nostrPubkey`, otherwise a signed kind:9734 carries no meaning.
 */
export async function resolveZapEndpoint(
  target: string,
  deps: ZapDeps & { relayUrls?: string[] } = {},
): Promise<ZapEndpoint> {
  const fetchFn = deps.fetchFn ?? fetch;
  const trimmed = target.trim();

  const lightning = parseLightningAddress(trimmed);
  if (lightning) {
    const url = `https://${lightning.domain}/.well-known/lnurlp/${encodeURIComponent(lightning.username)}`;
    return fetchZapEndpoint(url, fetchFn);
  }

  const lnurl = decodeLnurl(trimmed);
  if (lnurl) return fetchZapEndpoint(lnurl, fetchFn);

  const pubkeyHex = isValidHexPubkey(trimmed) ? trimmed.toLowerCase() : npubToHex(trimmed);
  if (pubkeyHex) {
    const resolveProfile =
      deps.resolveProfile ?? ((hex: string) => fetchProfileContent(hex, deps.relayUrls ?? []));
    const profile = await resolveProfile(pubkeyHex);
    if (!profile) {
      throw new Error(
        "No kind:0 profile found for that pubkey on the configured relays (a lud16 Lightning address is required to zap).",
      );
    }
    const lud16 = typeof profile.lud16 === "string" ? profile.lud16.trim() : "";
    if (lud16) {
      const parsed = parseLightningAddress(lud16);
      if (!parsed) throw new Error("Profile lud16 is not a valid Lightning address.");
      return fetchZapEndpoint(
        `https://${parsed.domain}/.well-known/lnurlp/${encodeURIComponent(parsed.username)}`,
        fetchFn,
      );
    }
    const lud06 = typeof profile.lud06 === "string" ? profile.lud06.trim() : "";
    const url = lud06 ? decodeLnurl(lud06) : null;
    if (url) return fetchZapEndpoint(url, fetchFn);
    throw new Error(
      "Profile has no lud16/lud06 Lightning address, so there is nowhere to send sats.",
    );
  }

  throw new Error("Enter a Lightning address (name@domain), an npub, or a hex pubkey.");
}

async function fetchZapEndpoint(url: string, fetchFn: typeof fetch): Promise<ZapEndpoint> {
  let response: Response;
  try {
    response = await fetchFn(url, { headers: { Accept: "application/json" } });
  } catch (error) {
    throw new Error(
      `Could not reach the recipient's Lightning endpoint: ${error instanceof Error ? error.message : "network error"}`,
    );
  }
  if (!response.ok) {
    throw new Error(`Recipient's Lightning endpoint returned HTTP ${response.status}.`);
  }
  const body = (await response.json()) as Record<string, unknown>;
  if (body.allowsNostr !== true) {
    throw new Error("Recipient's Lightning endpoint does not accept Nostr zaps (allowsNostr).");
  }
  const recipientPubkey =
    typeof body.nostrPubkey === "string" ? body.nostrPubkey.trim().toLowerCase() : "";
  if (!isValidHexPubkey(recipientPubkey)) {
    throw new Error("Recipient's Lightning endpoint did not advertise a valid nostrPubkey.");
  }
  const callback = typeof body.callback === "string" ? body.callback.trim() : "";
  if (!callback) throw new Error("Recipient's Lightning endpoint returned no callback URL.");
  return {
    callback,
    recipientPubkey,
    minSendableMsats: typeof body.minSendable === "number" ? body.minSendable : 0,
    maxSendableMsats:
      typeof body.maxSendable === "number" ? body.maxSendable : Number.POSITIVE_INFINITY,
  };
}

/** Build the unsigned kind:9734 zap request template (NIP-57). */
export function buildZapRequestTemplate(input: {
  recipientPubkey: string;
  amountMsats: number;
  note?: string;
  relays: string[];
  createdAtSeconds: number;
}): { kind: number; created_at: number; tags: string[][]; content: string } {
  const tags: string[][] = [
    ["p", input.recipientPubkey.toLowerCase()],
    ["amount", String(Math.round(input.amountMsats))],
  ];
  const relays = [...new Set(input.relays.map((r) => r.trim()).filter(Boolean))];
  if (relays.length > 0) tags.push(["relays", ...relays]);
  return {
    kind: KIND_ZAP_REQUEST,
    created_at: input.createdAtSeconds,
    tags,
    content: input.note ?? "",
  };
}

/**
 * Real NIP-57 zap: resolve the LNURLp endpoint, sign a kind:9734 with NIP-07,
 * request the BOLT11 invoice from the callback, and pay it through the
 * caller's wallet adapter. Throws (with a clear message) at every failure
 * point instead of pretending sats moved.
 */
export async function sendZap(input: {
  target: string;
  sats: number;
  note?: string;
  relays: string[];
  payInvoice: (invoice: string) => Promise<{ preimage?: string; feeMsats?: number }>;
  deps?: ZapDeps;
}): Promise<ZapOutcome> {
  const deps = input.deps ?? {};
  const fetchFn = deps.fetchFn ?? fetch;
  const signEvent =
    deps.signEvent ??
    (auth.permissions.canSign
      ? (template) => auth.signEvent(template)
      : (template) => {
          const signer = getNip07();
          if (!signer) throw new Error("No signing identity connected.");
          return signer.signEvent(template);
        });
  if (!deps.signEvent && !auth.permissions.canSign && !getNip07()) {
    throw new Error(
      "No signing identity connected. Sign in with Extension, Remote/QR, or Local Key to sign the kind:9734 zap request.",
    );
  }
  const amountMsats = Math.round(input.sats) * 1000;
  if (!(amountMsats > 0)) throw new Error("Zap amount must be a positive whole-sats value.");

  const endpoint = await resolveZapEndpoint(input.target, { ...deps, relayUrls: input.relays });
  if (amountMsats < endpoint.minSendableMsats) {
    throw new Error(
      `Amount is below the recipient's minimum (${Math.ceil(endpoint.minSendableMsats / 1000)} sats).`,
    );
  }
  if (amountMsats > endpoint.maxSendableMsats) {
    throw new Error(
      `Amount exceeds the recipient's maximum (${Math.floor(endpoint.maxSendableMsats / 1000)} sats).`,
    );
  }

  const signed = await signEvent(
    buildZapRequestTemplate({
      recipientPubkey: endpoint.recipientPubkey,
      amountMsats,
      note: input.note,
      relays: input.relays,
      createdAtSeconds: Math.floor(Date.now() / 1000),
    }),
  );

  const callbackUrl = new URL(endpoint.callback);
  callbackUrl.searchParams.set("amount", String(amountMsats));
  callbackUrl.searchParams.set("nostr", JSON.stringify(signed));
  let response: Response;
  try {
    response = await fetchFn(callbackUrl.toString(), { headers: { Accept: "application/json" } });
  } catch (error) {
    throw new Error(
      `Zap invoice request failed: ${error instanceof Error ? error.message : "network error"}`,
    );
  }
  if (!response.ok) throw new Error(`Zap invoice request returned HTTP ${response.status}.`);
  const body = (await response.json()) as Record<string, unknown>;
  const invoice = typeof body.pr === "string" ? body.pr.trim() : "";
  if (!invoice) throw new Error("Lightning endpoint returned no BOLT11 invoice (pr).");

  await input.payInvoice(invoice);
  return {
    requestId: signed.id,
    recipientPubkey: endpoint.recipientPubkey,
    invoice,
    amountMsats,
  };
}
