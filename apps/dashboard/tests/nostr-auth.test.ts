import {
  createSecretKeySigner,
  decodeNsecKey,
  decryptNostrBackup,
  encryptNostrBackup,
  generateNostrIdentity,
} from "$services/nostr-auth";
import { auth } from "$state/auth.svelte";
import { verifyEvent } from "nostr-tools";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

function dumpStorage(storage: Storage): string {
  const entries: string[] = [];
  for (let i = 0; i < storage.length; i += 1) {
    const key = storage.key(i) ?? "";
    entries.push(`${key}=${storage.getItem(key)}`);
  }
  return entries.join("\n");
}

beforeEach(() => {
  localStorage.clear();
  sessionStorage.clear();
  auth.disconnectIdentity();
  auth.apiKeys = {};
});

afterEach(() => {
  auth.disconnectIdentity();
});

describe("nostr-auth key generation and decoding", () => {
  it("generates a valid sovereign identity and decodes nsec back", () => {
    const generated = generateNostrIdentity();
    expect(generated.npub).toMatch(/^npub1/);
    expect(generated.nsec).toMatch(/^nsec1/);
    expect(generated.pubkey).toMatch(/^[0-9a-f]{64}$/);

    const decoded = decodeNsecKey(`  ${generated.nsec}  `);
    expect(decoded.pubkey).toBe(generated.pubkey);
    expect(decoded.npub).toBe(generated.npub);
  });

  it("rejects empty or invalid nsec strings", () => {
    expect(() => decodeNsecKey("")).toThrow(/Paste your nsec1/);
    expect(() => decodeNsecKey("npub1notansec")).toThrow();
    expect(() => decodeNsecKey("nsec1invalid")).toThrow();
  });
});

describe("NIP-49 encrypted backup", () => {
  it("round-trips ncryptsec with valid passphrase and rejects wrong passphrase", () => {
    const generated = generateNostrIdentity();
    const backup = encryptNostrBackup(generated.nsec, "strong-passphrase", { logn: 1 });
    expect(backup.ncryptsec).toMatch(/^ncryptsec1/);
    expect(backup.pubkey).toBe(generated.pubkey);

    const restored = decryptNostrBackup(backup.ncryptsec, "strong-passphrase");
    expect(restored.pubkey).toBe(generated.pubkey);
    expect(restored.nsec).toBe(generated.nsec);

    expect(() => decryptNostrBackup(backup.ncryptsec, "wrong-passphrase")).toThrow(
      /Wrong passphrase/i,
    );
    expect(() => encryptNostrBackup(generated.nsec, "short")).toThrow(/at least 8/i);
  });
});

describe("in-memory nsec signer & auth store", () => {
  it("signs events and encrypts/decrypts NIP-44 without persisting secrets", async () => {
    const generated = generateNostrIdentity();
    const peer = generateNostrIdentity();

    expect(auth.connectNsec(generated.nsec)).toBe(true);
    expect(auth.mode).toBe("nsec");
    expect(auth.npub).toBe(generated.npub);
    expect(auth.pubkeyHex).toBe(generated.pubkey);
    expect(auth.canNip44).toBe(true);
    expect(auth.permissions).toEqual({
      role: "public",
      canManageNode: false,
      canPay: false,
      canSign: true,
    });

    // Must never be persisted to either storage.
    expect(dumpStorage(localStorage)).not.toContain(generated.nsec);
    expect(dumpStorage(sessionStorage)).not.toContain(generated.nsec);

    const signed = await auth.signEvent({
      kind: 1,
      created_at: Math.floor(Date.now() / 1000),
      tags: [],
      content: "hello bitos-ai",
    });
    expect(signed.pubkey).toBe(generated.pubkey);
    expect(verifyEvent(signed as never)).toBe(true);

    const ciphertext = await auth.nip44Encrypt(peer.pubkey, "secret prompt");
    expect(ciphertext).not.toContain("secret prompt");
    const peerSigner = createSecretKeySigner(peer.secretKey);
    const decrypted = await peerSigner.nip44Decrypt?.(generated.pubkey, ciphertext);
    expect(decrypted).toBe("secret prompt");
    await peerSigner.close?.();

    auth.disconnectIdentity();
    expect(auth.mode).toBe("none");
    expect(auth.canNip44).toBe(false);
    expect(auth.permissions.canSign).toBe(false);
    await expect(
      auth.signEvent({ kind: 1, created_at: 0, tags: [], content: "nope" }),
    ).rejects.toThrow(/No signing identity/);
  });

  it("unlocks an ncryptsec backup into memory without persisting", () => {
    const generated = generateNostrIdentity();
    const backup = encryptNostrBackup(generated.nsec, "my-secret-pass", { logn: 1 });

    expect(auth.connectNcryptsec(backup.ncryptsec, "wrong")).toBe(false);
    expect(auth.mode).toBe("none");

    expect(auth.connectNcryptsec(backup.ncryptsec, "my-secret-pass")).toBe(true);
    expect(auth.mode).toBe("nsec");
    expect(auth.pubkeyHex).toBe(generated.pubkey);
    expect(dumpStorage(localStorage)).not.toContain(backup.ncryptsec);
    expect(dumpStorage(sessionStorage)).not.toContain(backup.ncryptsec);
  });
});
