import type { NostrEventLike } from "$lib/types";
import { hexToNpub } from "$lib/utils";
import { parseServiceEvent } from "$services/nostr-client";
import {
  buildZapRequestTemplate,
  decodeLnurl,
  parseLightningAddress,
  resolveZapEndpoint,
  sendZap,
} from "$services/zap";
import { afterEach, describe, expect, it, vi } from "vitest";

const RECIPIENT = "b".repeat(64);
const SIGNER_PUBKEY = "a".repeat(64);

/** Minimal independent bech32 encoder used to build LUD-06 test vectors. */
function encodeLnurlBech32(url: string): string {
  const CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l";
  const bytes = [...new TextEncoder().encode(url)];
  const words: number[] = [];
  let acc = 0;
  let bits = 0;
  for (const b of bytes) {
    acc = (acc << 8) | b;
    bits += 8;
    while (bits >= 5) {
      bits -= 5;
      words.push((acc >> bits) & 31);
    }
  }
  if (bits > 0) words.push((acc << (5 - bits)) & 31);
  const hrpExpanded: number[] = [];
  for (const ch of "lnurl") hrpExpanded.push(ch.charCodeAt(0) >> 5);
  hrpExpanded.push(0);
  for (const ch of "lnurl") hrpExpanded.push(ch.charCodeAt(0) & 31);
  const GEN = [0x3b6a57b2, 0x26508e6d, 0x1ea119fa, 0x3d4233dd, 0x2a1462b3];
  let chk = 1;
  const values = [...hrpExpanded, ...words, 0, 0, 0, 0, 0, 0];
  for (const v of values) {
    const top = chk >> 25;
    chk = ((chk & 0x1ffffff) << 5) ^ v;
    for (let i = 0; i < 5; i += 1) if ((top >> i) & 1) chk ^= GEN[i];
  }
  chk ^= 1;
  for (let i = 0; i < 6; i += 1) words.push((chk >> (5 * (5 - i))) & 31);
  return `lnurl1${words.map((w) => CHARSET[w]).join("")}`;
}

function lnurlpResponse(overrides: Record<string, unknown> = {}): Response {
  return {
    ok: true,
    status: 200,
    async json() {
      return {
        callback: "https://example.com/lnurlp/alice/callback",
        allowsNostr: true,
        nostrPubkey: "B".repeat(64),
        minSendable: 1000,
        maxSendable: 1_000_000,
        ...overrides,
      };
    },
  } as unknown as Response;
}

function nostrWindow(overrides: Record<string, unknown> = {}) {
  return {
    getPublicKey: vi.fn(async () => SIGNER_PUBKEY),
    signEvent: vi.fn(
      async (template: { kind: number; created_at: number; tags: string[][]; content: string }) =>
        ({
          ...template,
          id: "f".repeat(64),
          pubkey: SIGNER_PUBKEY,
          sig: "c".repeat(128),
        }) as NostrEventLike,
    ),
    nip44: {
      encrypt: vi.fn(async (pubkey: string, plaintext: string) =>
        plaintext.replaceAll(/./g, "x") ? `cipher-to-${pubkey.slice(0, 8)}` : "cipher",
      ),
      decrypt: vi.fn(async (_pubkey: string, ciphertext: string) =>
        ciphertext === "good-cipher" ? "decrypted output" : Promise.reject(new Error("bad mac")),
      ),
    },
    ...overrides,
  };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  (window as unknown as Record<string, unknown>).nostr = undefined;
  localStorage.clear();
});

describe("zap target resolution", () => {
  it("parses Lightning addresses and rejects malformed input", () => {
    expect(parseLightningAddress("alice@example.com")).toEqual({
      username: "alice",
      domain: "example.com",
    });
    expect(parseLightningAddress("not-an-address")).toBeNull();
    expect(parseLightningAddress("a@b/c")).toBeNull();
  });

  it("decodes LUD-06 lnurl bech32 and rejects bad checksums", () => {
    const url = "https://example.com/lnurlp/alice";
    const encoded = encodeLnurlBech32(url);
    expect(decodeLnurl(encoded)).toBe(url);
    const tampered = `${encoded.slice(0, -1)}${encoded.endsWith("q") ? "p" : "q"}`;
    expect(decodeLnurl(tampered)).toBeNull();
    expect(decodeLnurl("lnurl1invalid")).toBeNull();
  });

  it("resolves a Lightning address to its LNURLp endpoint", async () => {
    const fetchFn = vi.fn(async () => lnurlpResponse()) as unknown as typeof fetch;
    const endpoint = await resolveZapEndpoint("alice@example.com", { fetchFn });
    expect(fetchFn).toHaveBeenCalledWith(
      "https://example.com/.well-known/lnurlp/alice",
      expect.anything(),
    );
    expect(endpoint.recipientPubkey).toBe(RECIPIENT);
    expect(endpoint.minSendableMsats).toBe(1000);
    expect(endpoint.maxSendableMsats).toBe(1_000_000);
  });

  it("rejects endpoints that do not allow Nostr zaps", async () => {
    const fetchFn = vi.fn(async () =>
      lnurlpResponse({ allowsNostr: false }),
    ) as unknown as typeof fetch;
    await expect(resolveZapEndpoint("alice@example.com", { fetchFn })).rejects.toThrow(
      /allowsNostr/,
    );
  });

  it("resolves an npub through its kind:0 lud16 profile", async () => {
    const npub = hexToNpub(RECIPIENT);
    const fetchFn = vi.fn(async () => lnurlpResponse()) as unknown as typeof fetch;
    const resolveProfile = vi.fn(async () => ({ lud16: "alice@example.com" }));
    const endpoint = await resolveZapEndpoint(npub as string, { fetchFn, resolveProfile });
    expect(resolveProfile).toHaveBeenCalledWith(RECIPIENT);
    expect(endpoint.recipientPubkey).toBe(RECIPIENT);
  });

  it("fails clearly when the profile has no Lightning address", async () => {
    const fetchFn = vi.fn(async () => lnurlpResponse()) as unknown as typeof fetch;
    const resolveProfile = vi.fn(async () => ({ name: "Alice" }));
    await expect(resolveZapEndpoint(RECIPIENT, { fetchFn, resolveProfile })).rejects.toThrow(
      /no lud16\/lud06/,
    );
  });
});

describe("buildZapRequestTemplate", () => {
  it("builds a kind:9734 with recipient, amount and deduped relays", () => {
    const template = buildZapRequestTemplate({
      recipientPubkey: "B".repeat(64),
      amountMsats: 21_000,
      note: "thanks",
      relays: ["wss://r1.example", "wss://r1.example", " wss://r2.example "],
      createdAtSeconds: 1_700_000_000,
    });
    expect(template.kind).toBe(9734);
    expect(template.content).toBe("thanks");
    expect(template.tags).toContainEqual(["p", RECIPIENT]);
    expect(template.tags).toContainEqual(["amount", "21000"]);
    expect(template.tags).toContainEqual(["relays", "wss://r1.example", "wss://r2.example"]);
  });
});

describe("sendZap (NIP-57)", () => {
  it("signs kind:9734, requests the invoice and pays it", async () => {
    const signer = nostrWindow();
    const paid: string[] = [];
    const seenCallbacks: URL[] = [];
    const fetchFn = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/.well-known/lnurlp/")) return lnurlpResponse();
      seenCallbacks.push(new URL(url));
      return {
        ok: true,
        status: 200,
        async json() {
          return { pr: "lnbc210n1fakeinvoice" };
        },
      } as unknown as Response;
    }) as unknown as typeof fetch;

    const outcome = await sendZap({
      target: "alice@example.com",
      sats: 21,
      note: "hi",
      relays: ["wss://r1.example"],
      payInvoice: async (invoice) => {
        paid.push(invoice);
        return { preimage: "pre" };
      },
      deps: {
        fetchFn,
        signEvent: signer.signEvent as never,
      },
    });

    expect(outcome).toMatchObject({
      recipientPubkey: RECIPIENT,
      invoice: "lnbc210n1fakeinvoice",
      amountMsats: 21_000,
    });
    expect(paid).toEqual(["lnbc210n1fakeinvoice"]);
    expect(seenCallbacks).toHaveLength(1);
    expect(seenCallbacks[0].searchParams.get("amount")).toBe("21000");
    const nostrParam = JSON.parse(seenCallbacks[0].searchParams.get("nostr") ?? "{}");
    expect(nostrParam.kind).toBe(9734);
    expect(nostrParam.tags).toContainEqual(["p", RECIPIENT]);
    expect(nostrParam.tags).toContainEqual(["amount", "21000"]);
    expect(nostrParam.content).toBe("hi");
  });

  it("requires a NIP-07 signer before touching the network", async () => {
    const fetchFn = vi.fn(async () => lnurlpResponse()) as unknown as typeof fetch;
    await expect(
      sendZap({
        target: "alice@example.com",
        sats: 21,
        relays: [],
        payInvoice: async () => ({}),
        deps: { fetchFn },
      }),
    ).rejects.toThrow(/No signing identity connected/);
    expect(fetchFn).not.toHaveBeenCalled();
  });

  it("rejects amounts outside the recipient's sendable range", async () => {
    const signer = nostrWindow();
    const fetchFn = vi.fn(async () =>
      lnurlpResponse({ minSendable: 50_000 }),
    ) as unknown as typeof fetch;
    await expect(
      sendZap({
        target: "alice@example.com",
        sats: 21,
        relays: [],
        payInvoice: async () => ({}),
        deps: { fetchFn, signEvent: signer.signEvent as never },
      }),
    ).rejects.toThrow(/below the recipient's minimum/);
  });
});

describe("wallet.sendZap integration", () => {
  it("records a mock-paid zap only after the invoice flow succeeds", async () => {
    (window as unknown as Record<string, unknown>).nostr = nostrWindow();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/.well-known/lnurlp/")) return lnurlpResponse();
        return {
          ok: true,
          status: 200,
          async json() {
            return { pr: "lnbc210n1fakeinvoice" };
          },
        } as unknown as Response;
      }),
    );
    vi.resetModules();
    const { wallet } = await import("$state/wallet.svelte");
    await wallet.connectMock();
    const record = await wallet.sendZap("alice@example.com", 21, "thanks");
    expect(record.status).toBe("mock-paid");
    expect(record.recipientPubkey).toBe(RECIPIENT);
    expect(wallet.zaps).toHaveLength(1);
    expect(wallet.zaps[0].sats).toBe(21);
  });

  it("refuses to zap without a connected wallet", async () => {
    (window as unknown as Record<string, unknown>).nostr = nostrWindow();
    vi.resetModules();
    const { wallet } = await import("$state/wallet.svelte");
    await expect(wallet.sendZap("alice@example.com", 21)).rejects.toThrow(/No wallet connected/);
    expect(wallet.zaps).toEqual([]);
  });
});

describe("kind:31990 x25519 advertisement", () => {
  it("parses a valid advertised peer key and drops invalid ones", () => {
    const base = {
      id: "e".repeat(64),
      pubkey: "a".repeat(64),
      created_at: 1_700_000_000,
      kind: 31990,
      tags: [["d", "bitos-ai-node"]],
      content: "",
      sig: "c".repeat(128),
    } satisfies NostrEventLike;
    const good = parseServiceEvent({
      ...base,
      content: JSON.stringify({
        service_types: ["llm-inference"],
        x25519_pubkey_hex: "D".repeat(64),
      }),
    });
    expect(good.x25519Pubkey).toBe("d".repeat(64));
    const bad = parseServiceEvent({
      ...base,
      content: JSON.stringify({ service_types: ["llm-inference"], x25519_pubkey_hex: "nope" }),
    });
    expect(bad.x25519Pubkey).toBeNull();
  });
});

describe("E2EE job publishing", () => {
  async function freshJobsWithSigner() {
    const signer = nostrWindow();
    (window as unknown as Record<string, unknown>).nostr = signer;
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new Error("backend offline");
      }),
    );
    vi.resetModules();
    const { auth } = await import("$state/auth.svelte");
    const { jobs } = await import("$state/jobs.svelte");
    const connected = await auth.connectNip07();
    expect(connected).toBe(true);
    const published: NostrEventLike[] = [];
    let eventHandler: ((event: NostrEventLike) => void) | null = null;
    const fakeClient = {
      publish: vi.fn(async (_relays: string[], event: NostrEventLike) => {
        published.push(event);
      }),
      subscribe: vi.fn(
        (_filters: unknown, options: { onEvent: (event: NostrEventLike) => void }) => {
          eventHandler = options.onEvent;
          return () => {};
        },
      ),
      close: vi.fn(),
    };
    jobs.subscribeNostr(fakeClient as never, ["wss://relay.example"]);
    return { jobs, signer, published, getHandler: () => eventHandler };
  }

  it("encrypts the prompt to the targeted provider and never publishes plaintext", async () => {
    const { jobs, signer, published } = await freshJobsWithSigner();
    const provider = "d".repeat(64);
    const job = await jobs.submitJob({
      service: "llm-inference",
      prompt: "SECRET PROMPT",
      bidSats: 10,
      split: false,
      e2ee: true,
      providerPubkey: provider.toUpperCase(),
    });
    expect(job.providerPubkey).toBe(provider);
    expect(published).toHaveLength(1);
    const event = published[0];
    expect(event.tags).toContainEqual(["p", provider]);
    expect(event.tags).toContainEqual(["encrypted", "nip44"]);
    expect(event.tags).toContainEqual(["x25519", SIGNER_PUBKEY]);
    const inputTag = event.tags.find((t) => t[0] === "i");
    expect(inputTag?.[1]).toBe(`cipher-to-${provider.slice(0, 8)}`);
    expect(event.tags.flat().join(" ")).not.toContain("SECRET PROMPT");
    expect(signer.nip44.encrypt).toHaveBeenCalledWith(provider, "SECRET PROMPT");
    expect(job.nostrEventId).toBe("f".repeat(64));
  });

  it("does not publish an E2EE job without a targeted provider", async () => {
    const { jobs, published } = await freshJobsWithSigner();
    const job = await jobs.submitJob({
      service: "llm-inference",
      prompt: "SECRET",
      bidSats: 0,
      split: false,
      e2ee: true,
    });
    expect(published).toHaveLength(0);
    expect(job.steps.some((s) => s.label.includes("not published"))).toBe(true);
    expect(job.nostrEventId).toBeUndefined();
  });

  it("decrypts encrypted feedback and results via the signer", async () => {
    const { jobs, getHandler } = await freshJobsWithSigner();
    const job = await jobs.submitJob({
      service: "llm-inference",
      prompt: "hello",
      bidSats: 0,
      split: true,
      chunks: 2,
      e2ee: true,
      providerPubkey: "d".repeat(64),
    });
    const handler = getHandler();
    expect(handler).not.toBeNull();
    handler?.({
      id: "1".repeat(64),
      pubkey: "d".repeat(64),
      created_at: 1_700_000_000,
      kind: 6050,
      tags: [
        ["e", job.nostrEventId ?? job.id],
        ["encrypted", "nip44"],
      ],
      content: "good-cipher",
      sig: "c".repeat(128),
    });
    await vi.waitFor(() => {
      const updated = jobs.jobs.find((j) => j.id === job.id);
      expect(updated?.output).toBe("decrypted output");
    });
  });
});
