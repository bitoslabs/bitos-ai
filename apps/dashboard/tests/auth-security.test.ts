import { hexToNpub, isValidNpub } from "$lib/utils";
import type { NostrWindow } from "$services/nostr-client";
import { auth } from "$state/auth.svelte";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const TEST_HEX = "79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798";
const TEST_NPUB = hexToNpub(TEST_HEX) ?? "";
const SECRET_API_KEY = "bitos_live_SUPER_SECRET_API_KEY_123";
const SECRET_NWC =
  "nostr+walletconnect://deadbeef?secret=nwc-super-secret&relay=wss://relay.example";
const SECRET_NSEC = `nsec1${"q".repeat(58)}`;

function dumpLocalStorage(): string {
  const entries: string[] = [];
  for (let i = 0; i < localStorage.length; i += 1) {
    const key = localStorage.key(i) ?? "";
    entries.push(`${key}=${localStorage.getItem(key)}`);
  }
  return entries.join("\n");
}

function resetAuth(): void {
  auth.disconnectIdentity();
  auth.authError = null;
  auth.connecting = false;
  auth.nip07Available = false;
  auth.endpoints = [
    { id: "local", label: "Local Node", baseUrl: "http://127.0.0.1:8080", scope: "owner" },
  ];
  auth.activeEndpointId = "local";
  auth.apiKeys = {};
  auth.nodeHealth = "unknown";
  auth.nodeVersion = null;
}

beforeEach(() => {
  localStorage.clear();
  sessionStorage.clear();
  (window as unknown as NostrWindow).nostr = undefined;
  resetAuth();
});

afterEach(() => {
  (window as unknown as NostrWindow).nostr = undefined;
  vi.restoreAllMocks();
});

describe("connectWatch validation", () => {
  it("accepts a valid npub and stores hex pubkey", () => {
    expect(TEST_NPUB.startsWith("npub1")).toBe(true);
    expect(isValidNpub(TEST_NPUB)).toBe(true);
    expect(auth.connectWatch(TEST_NPUB)).toBe(true);
    expect(auth.mode).toBe("watch");
    expect(auth.npub).toBe(TEST_NPUB.toLowerCase());
    expect(auth.pubkeyHex).toBe(TEST_HEX);
    expect(auth.authError).toBeNull();
    expect(auth.identityLabel).toContain("Watch ·");
  });

  it("accepts a 64-char hex public key and derives npub", () => {
    expect(auth.connectWatch(TEST_HEX.toUpperCase())).toBe(true);
    expect(auth.mode).toBe("watch");
    expect(auth.pubkeyHex).toBe(TEST_HEX);
    expect(auth.npub).toBe(TEST_NPUB);
  });

  it("rejects empty, malformed and nsec inputs without entering watch mode", () => {
    expect(auth.connectWatch("   ")).toBe(false);
    expect(auth.authError).toMatch(/Enter an npub/);
    expect(auth.connectWatch(SECRET_NSEC)).toBe(false);
    expect(auth.authError).toMatch(/Never paste an nsec/);
    expect(auth.connectWatch("npub1short")).toBe(false);
    expect(auth.connectWatch(`npub1${"b".repeat(58)}`)).toBe(false);
    expect(auth.connectWatch("x".repeat(64))).toBe(false);
    expect(auth.mode).toBe("none");
    expect(auth.npub).toBeNull();
    expect(dumpLocalStorage()).not.toContain(SECRET_NSEC);
  });

  it("clears identity on disconnect", () => {
    auth.connectWatch(TEST_NPUB);
    expect(auth.mode).toBe("watch");
    auth.disconnectIdentity();
    expect(auth.mode).toBe("none");
    expect(auth.npub).toBeNull();
    expect(auth.pubkeyHex).toBeNull();
    expect(auth.identityLabel).toBe("Watch / Disconnected");
  });
});

describe("NIP-07 connection", () => {
  it("reports unavailable when no extension is injected", async () => {
    expect(auth.detectNip07()).toBe(false);
    await expect(auth.connectNip07()).resolves.toBe(false);
    expect(auth.authError).toMatch(/No NIP-07 extension/);
    expect(auth.mode).toBe("none");
  });

  it("accepts a valid signer pubkey and rejects invalid ones", async () => {
    const nostr = {
      getPublicKey: vi.fn(async () => TEST_HEX),
      signEvent: vi.fn(),
    };
    (window as unknown as NostrWindow).nostr = nostr;
    expect(auth.detectNip07()).toBe(true);
    await expect(auth.connectNip07()).resolves.toBe(true);
    expect(auth.mode).toBe("nip07");
    expect(auth.pubkeyHex).toBe(TEST_HEX);
    expect(auth.npub).toBe(TEST_NPUB);

    resetAuth();
    (window as unknown as NostrWindow).nostr = {
      getPublicKey: vi.fn(async () => "not-a-pubkey"),
      signEvent: vi.fn(),
    };
    await expect(auth.connectNip07()).resolves.toBe(false);
    expect(auth.authError).toMatch(/invalid public key/i);
    expect(auth.mode).toBe("none");
  });
});

describe("permissions and session-scoped API keys", () => {
  it("derives public, provider and owner roles", () => {
    expect(auth.permissions).toEqual({
      role: "public",
      canManageNode: false,
      canPay: false,
      canSign: false,
    });

    auth.connectWatch(TEST_NPUB);
    expect(auth.permissions.role).toBe("public");

    auth.setApiKey("local", SECRET_API_KEY);
    expect(auth.apiKey).toBe(SECRET_API_KEY);
    expect(auth.permissions).toEqual({
      role: "provider",
      canManageNode: true,
      canPay: true,
      canSign: false,
    });
    expect(auth.api.apiKey).toBe(SECRET_API_KEY);
    expect(auth.api.baseUrl).toBe("http://127.0.0.1:8080");

    (window as unknown as NostrWindow).nostr = {
      getPublicKey: vi.fn(async () => TEST_HEX),
      signEvent: vi.fn(),
    };
    auth.mode = "nip07";
    expect(auth.permissions).toEqual({
      role: "owner",
      canManageNode: true,
      canPay: true,
      canSign: true,
    });
  });

  it("stores API keys in sessionStorage only, never localStorage", () => {
    auth.connectWatch(TEST_NPUB);
    auth.setApiKey("local", `  ${SECRET_API_KEY}  `);
    expect(auth.apiKey).toBe(SECRET_API_KEY);
    expect(dumpLocalStorage()).not.toContain(SECRET_API_KEY);
    expect(dumpLocalStorage()).not.toContain("apiKey");
    expect(sessionStorage.getItem("bitos.session.apiKeys")).toContain(SECRET_API_KEY);

    auth.persistEndpoints();
    expect(dumpLocalStorage()).not.toContain(SECRET_API_KEY);
    expect(dumpLocalStorage()).not.toContain("apiKey");

    auth.clearApiKey("local");
    expect(auth.apiKey).toBeNull();
    expect(sessionStorage.getItem("bitos.session.apiKeys")).not.toContain(SECRET_API_KEY);
  });
});

describe("endpoint persistence", () => {
  it("sanitizes endpoint records and keeps secrets out of localStorage", () => {
    const saved = auth.saveEndpoint({
      id: "remote",
      label: "  Remote Node  ",
      baseUrl: "https://node.example/   ",
      apiKey: SECRET_API_KEY,
      scope: "owner",
    });
    expect(saved).toBe(true);
    const raw = localStorage.getItem("bitos.endpoints");
    expect(raw).toBeTruthy();
    const stored = JSON.parse(raw ?? "[]") as Array<Record<string, unknown>>;
    expect(stored).toHaveLength(2);
    const remote = stored.find((e) => e.id === "remote");
    expect(remote).toEqual({
      id: "remote",
      label: "Remote Node",
      baseUrl: "https://node.example",
      scope: "owner",
    });
    expect(remote).not.toHaveProperty("apiKey");
    expect(raw).not.toContain(SECRET_API_KEY);
    expect(raw).not.toContain("apiKey");

    const inMemory = auth.endpoints.find((e) => e.id === "remote");
    expect(inMemory).not.toHaveProperty("apiKey");
    expect(auth.apiKeys.remote).toBe(SECRET_API_KEY);
    expect(sessionStorage.getItem("bitos.session.apiKeys")).toContain(SECRET_API_KEY);

    const scan = dumpLocalStorage();
    expect(scan).not.toContain(SECRET_API_KEY);
    expect(scan).not.toContain(SECRET_NWC);
    expect(scan).not.toContain(SECRET_NSEC);
    expect(scan).not.toMatch(/nsec1/i);
    expect(scan).not.toMatch(/nostr\+walletconnect/i);
    expect(scan).not.toMatch(/apiKey|api_key|Authorization|Bearer/i);
  });

  it("validates base URLs and trims trailing slashes", () => {
    expect(auth.saveEndpoint({ id: "bad", label: "Bad", baseUrl: "ftp://nope" })).toBe(false);
    expect(auth.authError).toMatch(/http:\/\/ or https:\/\//);
    expect(auth.endpoints).toHaveLength(1);

    expect(auth.saveEndpoint({ id: "ep2", label: "", baseUrl: "https://ep.example///" })).toBe(
      true,
    );
    const ep = auth.endpoints.find((e) => e.id === "ep2");
    expect(ep).toMatchObject({
      baseUrl: "https://ep.example",
      label: "ep.example",
      scope: "owner",
    });
  });

  it("updates existing endpoints, switches active endpoint and removes keys", () => {
    auth.saveEndpoint({ id: "ep2", label: "Node 2", baseUrl: "https://ep2.example" });
    auth.setApiKey("ep2", SECRET_API_KEY);
    auth.setActiveEndpoint("ep2");
    expect(auth.activeEndpointId).toBe("ep2");
    expect(auth.apiKey).toBe(SECRET_API_KEY);

    auth.saveEndpoint({ id: "ep2", label: "Renamed", baseUrl: "https://ep2.example" });
    expect(auth.endpoints.filter((e) => e.id === "ep2")).toHaveLength(1);
    expect(auth.endpoints.find((e) => e.id === "ep2")?.label).toBe("Renamed");

    auth.removeEndpoint("ep2");
    expect(auth.endpoints.some((e) => e.id === "ep2")).toBe(false);
    expect(auth.apiKeys.ep2).toBeUndefined();
    expect(auth.activeEndpointId).toBe("local");
    // Removing the last remaining endpoint is refused.
    auth.removeEndpoint("local");
    expect(auth.endpoints).toHaveLength(1);
    expect(auth.endpoints[0].id).toBe("local");
  });

  it("ignores any legacy apiKey field when loading endpoints from localStorage", async () => {
    localStorage.setItem(
      "bitos.endpoints",
      JSON.stringify([
        {
          id: "legacy",
          label: "Legacy",
          baseUrl: "https://legacy.example",
          scope: "owner",
          apiKey: "LEAKED_FROM_LOCALSTORAGE",
        },
      ]),
    );
    vi.resetModules();
    const fresh = await import("$state/auth.svelte");
    expect(fresh.auth.endpoints).toHaveLength(1);
    expect(fresh.auth.endpoints[0]).not.toHaveProperty("apiKey");
    expect(fresh.auth.apiKey).toBeNull();
    fresh.auth.persistEndpoints();
    expect(dumpLocalStorage()).not.toContain("LEAKED_FROM_LOCALSTORAGE");
    expect(dumpLocalStorage()).not.toMatch(/apiKey/i);
  });

  it("persists public watch/nip07 identity across reloads and clears on disconnect", async () => {
    auth.connectWatch(TEST_NPUB);
    expect(localStorage.getItem("bitos.identity")).toContain(TEST_NPUB.toLowerCase());

    vi.resetModules();
    const reloaded = await import("$state/auth.svelte");
    expect(reloaded.auth.mode).toBe("watch");
    expect(reloaded.auth.pubkeyHex).toBe(TEST_HEX);
    expect(reloaded.auth.npub).toBe(TEST_NPUB.toLowerCase());

    reloaded.auth.disconnectIdentity();
    expect(localStorage.getItem("bitos.identity")).toBeNull();
  });
});
