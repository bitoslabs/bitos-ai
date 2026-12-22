import type { NostrEventLike } from "$lib/types";
import { finalizeEvent, generateSecretKey, getPublicKey, nip19, nip44 } from "nostr-tools";
import { BunkerSigner, createNostrConnectURI, parseBunkerInput } from "nostr-tools/nip46";
import { decrypt as decryptNcryptsec, encrypt as encryptNcryptsec } from "nostr-tools/nip49";

/** Default relays used to negotiate a NIP-46 `nostrconnect://` QR session. */
export const DEFAULT_NIP46_RELAYS = [
  "wss://relay.nsec.app",
  "wss://relay.bitos.space",
  "wss://nostr-01.yakihonne.com",
  "wss://relay.damus.io",
  "wss://relay.primal.net",
] as const;

export const QR_CONNECT_TIMEOUT_MS = 5 * 60_000;

export interface UnsignedNostrEvent {
  kind: number;
  created_at: number;
  tags: string[][];
  content: string;
}

export interface ActiveNostrSigner {
  kind: "nip07" | "remote" | "nsec";
  getPublicKey(): Promise<string>;
  signEvent(event: UnsignedNostrEvent): Promise<NostrEventLike>;
  nip44Encrypt?(peerPubkey: string, plaintext: string): Promise<string>;
  nip44Decrypt?(peerPubkey: string, ciphertext: string): Promise<string>;
  close?(): Promise<void>;
}

export interface GeneratedNostrIdentity {
  pubkey: string;
  npub: string;
  nsec: string;
  secretKey: Uint8Array;
}

export interface EncryptedNostrBackup {
  ncryptsec: string;
  pubkey: string;
  npub: string;
  createdAt: string;
}

export interface BunkerConnectOptions {
  relays?: string[];
  name?: string;
  url?: string;
  onAuthUrl?: (url: string) => void;
}

export interface QrConnectOptions extends BunkerConnectOptions {
  onUri: (uri: string) => void;
  onConnected?: () => void;
  signal?: AbortSignal;
  timeoutMs?: number;
}

function randomConnectSecret(): string {
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

/** Generate a sovereign Nostr identity entirely in the browser. */
export function generateNostrIdentity(): GeneratedNostrIdentity {
  const secretKey = generateSecretKey();
  const pubkey = getPublicKey(secretKey);
  return {
    pubkey,
    npub: nip19.npubEncode(pubkey),
    nsec: nip19.nsecEncode(secretKey),
    secretKey,
  };
}

/** Decode and validate an `nsec1…` private key. */
export function decodeNsecKey(nsec: string): GeneratedNostrIdentity {
  const value = nsec.trim();
  if (!value) {
    throw new Error("Paste your nsec1… or ncryptsec1… key.");
  }
  let decoded: ReturnType<typeof nip19.decode>;
  try {
    decoded = nip19.decode(value);
  } catch {
    throw new Error("Invalid nsec encoding or checksum.");
  }
  if (decoded.type !== "nsec") {
    throw new Error("Expected an nsec1… private key.");
  }
  const secretKey = decoded.data;
  const pubkey = getPublicKey(secretKey);
  return {
    pubkey,
    npub: nip19.npubEncode(pubkey),
    nsec: nip19.nsecEncode(secretKey),
    secretKey,
  };
}

/** Create a password-protected NIP-49 `ncryptsec` backup from an `nsec`. */
export function encryptNostrBackup(
  nsec: string,
  password: string,
  options: { logn?: number; ksb?: 0x00 | 0x01 | 0x02 } = {},
): EncryptedNostrBackup {
  if (password.length < 8) {
    throw new Error("Backup passphrase must be at least 8 characters.");
  }
  const identity = decodeNsecKey(nsec);
  const ncryptsec = encryptNcryptsec(
    identity.secretKey,
    password,
    options.logn,
    options.ksb,
  ) as string;
  return {
    ncryptsec,
    pubkey: identity.pubkey,
    npub: identity.npub,
    createdAt: new Date().toISOString(),
  };
}

/** Decrypt a NIP-49 `ncryptsec` backup back into an in-memory identity. */
export function decryptNostrBackup(ncryptsec: string, password: string): GeneratedNostrIdentity {
  const value = ncryptsec.trim();
  if (!value.startsWith("ncryptsec1")) {
    throw new Error("Expected an ncryptsec1… encrypted backup.");
  }
  if (!password) {
    throw new Error("Enter the passphrase for your encrypted backup.");
  }
  let secretKey: Uint8Array;
  try {
    secretKey = decryptNcryptsec(value, password);
  } catch {
    throw new Error("Wrong passphrase or invalid encrypted backup.");
  }
  const pubkey = getPublicKey(secretKey);
  return {
    pubkey,
    npub: nip19.npubEncode(pubkey),
    nsec: nip19.nsecEncode(secretKey),
    secretKey,
  };
}

/** Wrap a raw secret key in an in-memory signer (zeroed on `close()`). */
export function createSecretKeySigner(secretKey: Uint8Array): ActiveNostrSigner {
  const pubkey = getPublicKey(secretKey).toLowerCase();
  const keyCopy = new Uint8Array(secretKey);
  return {
    kind: "nsec",
    async getPublicKey() {
      return pubkey;
    },
    async signEvent(event) {
      return finalizeEvent(event, keyCopy) as unknown as NostrEventLike;
    },
    async nip44Encrypt(peerPubkey, plaintext) {
      const conversationKey = nip44.v2.utils.getConversationKey(keyCopy, peerPubkey);
      return nip44.v2.encrypt(plaintext, conversationKey);
    },
    async nip44Decrypt(peerPubkey, ciphertext) {
      const conversationKey = nip44.v2.utils.getConversationKey(keyCopy, peerPubkey);
      return nip44.v2.decrypt(ciphertext, conversationKey);
    },
    async close() {
      keyCopy.fill(0);
    },
  };
}

/** Wrap a connected NIP-46 `BunkerSigner` as a persistent dashboard signer. */
export function createBunkerSignerAdapter(signer: BunkerSigner, pubkey: string): ActiveNostrSigner {
  const normalizedPubkey = pubkey.toLowerCase();
  return {
    kind: "remote",
    async getPublicKey() {
      return normalizedPubkey;
    },
    async signEvent(event) {
      return (await signer.signEvent(event)) as unknown as NostrEventLike;
    },
    async nip44Encrypt(peerPubkey, plaintext) {
      return signer.nip44Encrypt(peerPubkey, plaintext);
    },
    async nip44Decrypt(peerPubkey, ciphertext) {
      return signer.nip44Decrypt(peerPubkey, ciphertext);
    },
    async close() {
      await signer.close().catch(() => undefined);
    },
  };
}

export interface Nip46SessionData {
  clientSecretHex: string;
  remotePubkey: string;
  relays: string[];
  secret?: string;
  pubkey: string;
  npub: string;
}

function bytesToHex(bytes: Uint8Array): string {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

function hexToBytes(hex: string): Uint8Array {
  const clean = hex.trim().toLowerCase();
  if (clean.length !== 64 || !/^[0-9a-f]{64}$/.test(clean)) {
    throw new Error("Invalid NIP-46 client key encoding.");
  }
  const out = new Uint8Array(32);
  for (let i = 0; i < 32; i += 1) {
    out[i] = Number.parseInt(clean.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

/** Connect to a NIP-46 remote signer via `bunker://` URI or NIP-05 identifier. */
export async function connectBunkerSigner(
  input: string,
  options: BunkerConnectOptions = {},
): Promise<{
  signer: ActiveNostrSigner;
  pubkey: string;
  npub: string;
  session: Nip46SessionData;
}> {
  if (typeof window === "undefined") {
    throw new Error("Remote signer login is only available in the browser.");
  }
  const trimmed = input.trim();
  if (!trimmed) {
    throw new Error("Enter a bunker:// URI or NIP-05 identifier.");
  }
  const pointer = await parseBunkerInput(trimmed);
  if (!pointer) {
    throw new Error("Invalid bunker:// URI or NIP-05 identifier.");
  }
  const clientSecretKey = generateSecretKey();
  const bunker = BunkerSigner.fromBunker(clientSecretKey, pointer, {
    ...(options.onAuthUrl ? { onauth: options.onAuthUrl } : {}),
  });
  try {
    await bunker.connect({
      name: options.name ?? "BitOS Intelligence",
      url: options.url ?? window.location.origin,
    });
    const pubkey = (await bunker.getPublicKey()).toLowerCase();
    const npub = nip19.npubEncode(pubkey);
    return {
      signer: createBunkerSignerAdapter(bunker, pubkey),
      pubkey,
      npub,
      session: {
        clientSecretHex: bytesToHex(clientSecretKey),
        remotePubkey: pointer.pubkey,
        relays: [...pointer.relays],
        ...(pointer.secret ? { secret: pointer.secret } : {}),
        pubkey,
        npub,
      },
    };
  } catch (error) {
    await bunker.close().catch(() => undefined);
    throw error;
  }
}

/** Re-open an existing NIP-46 `BunkerSigner` session after a hard refresh. */
export async function restoreBunkerSession(
  session: Nip46SessionData,
  options: BunkerConnectOptions = {},
): Promise<{ signer: ActiveNostrSigner; pubkey: string; npub: string }> {
  const clientSecretKey = hexToBytes(session.clientSecretHex);
  const bunker = BunkerSigner.fromBunker(
    clientSecretKey,
    {
      pubkey: session.remotePubkey,
      relays: session.relays,
      secret: session.secret ?? null,
    },
    options.onAuthUrl ? { onauth: options.onAuthUrl } : {},
  );
  try {
    const pubkey = (await bunker.getPublicKey()).toLowerCase();
    return {
      signer: createBunkerSignerAdapter(bunker, pubkey),
      pubkey,
      npub: nip19.npubEncode(pubkey),
    };
  } catch (error) {
    await bunker.close().catch(() => undefined);
    throw error;
  }
}

/** Connect to a NIP-46 mobile/remote signer via client-initiated QR (`nostrconnect://`). */
export async function connectQrSigner(options: QrConnectOptions): Promise<{
  signer: ActiveNostrSigner;
  pubkey: string;
  npub: string;
  session: Nip46SessionData;
}> {
  if (typeof window === "undefined") {
    throw new Error("QR login is only available in the browser.");
  }
  if (options.signal?.aborted) {
    throw new Error("QR login was cancelled.");
  }
  const clientSecretKey = generateSecretKey();
  const relays =
    options.relays && options.relays.length > 0 ? options.relays : [...DEFAULT_NIP46_RELAYS];
  const connectSecret = randomConnectSecret();
  const uri = createNostrConnectURI({
    clientPubkey: getPublicKey(clientSecretKey),
    relays,
    secret: connectSecret,
    perms: ["get_public_key", "sign_event", "nip44_encrypt", "nip44_decrypt"],
    name: options.name ?? "BitOS Intelligence",
    url: options.url ?? window.location.origin,
  });
  options.onUri(uri);

  const bunker = await BunkerSigner.fromURI(
    clientSecretKey,
    uri,
    options.onAuthUrl ? { onauth: options.onAuthUrl } : {},
    options.signal ?? options.timeoutMs ?? QR_CONNECT_TIMEOUT_MS,
  );
  try {
    options.onConnected?.();
    const pubkey = (await bunker.getPublicKey()).toLowerCase();
    const npub = nip19.npubEncode(pubkey);
    const pointer = bunker.bp;
    return {
      signer: createBunkerSignerAdapter(bunker, pubkey),
      pubkey,
      npub,
      session: {
        clientSecretHex: bytesToHex(clientSecretKey),
        remotePubkey: pointer.pubkey,
        relays: [...pointer.relays],
        ...(pointer.secret ? { secret: pointer.secret } : {}),
        pubkey,
        npub,
      },
    };
  } catch (error) {
    await bunker.close().catch(() => undefined);
    throw error;
  }
}
