import {
  buildNip65EventTemplate,
  buildProfileEventTemplate,
  mergeProfileRelays,
  parseNip05Identifier,
  parseNip65RelayTags,
  parseProfileContent,
  safeHttpUrl,
  selectLatestProfileEvent,
  verifyNip05,
} from "$services/nostr-profile";
import { describe, expect, it, vi } from "vitest";

describe("nostr-profile helpers", () => {
  it("parses kind:0 content defensively and preserves raw fields", () => {
    const parsed = parseProfileContent(
      JSON.stringify({
        name: "  alice ",
        display_name: "Alice AI",
        about: "Running BitOS edge nodes",
        picture: "https://example.com/a.png",
        nip05: "alice@example.com",
        lud16: "alice@getalby.com",
        custom_client_field: { theme: "dark" },
      }),
    );
    expect(parsed).not.toBeNull();
    expect(parsed?.fields).toEqual({
      name: "alice",
      displayName: "Alice AI",
      about: "Running BitOS edge nodes",
      picture: "https://example.com/a.png",
      nip05: "alice@example.com",
      lud16: "alice@getalby.com",
    });
    expect(parsed?.raw).toHaveProperty("custom_client_field");

    expect(parseProfileContent("not-json")).toBeNull();
    expect(parseProfileContent("[]")).toBeNull();
  });

  it("selects the newest valid kind:0 event", () => {
    const latest = selectLatestProfileEvent([
      { kind: 1, created_at: 999, content: "{}" },
      { kind: 0, created_at: 100, content: '{"name":"old"}' },
      { kind: 0, created_at: 250, content: '{"name":"new"}' },
      { kind: 0, created_at: 200, content: '{"name":"mid"}' },
    ]);
    expect(latest?.created_at).toBe(250);
    expect(latest?.content).toBe('{"name":"new"}');
  });

  it("builds a kind:0 update template preserving unknown existing metadata", () => {
    const tpl = buildProfileEventTemplate(
      {
        displayName: "Alice Updated",
        about: "Edge operator",
        lud16: "  ",
      },
      {
        name: "alice",
        lud16: "old@getalby.com",
        mastodon: "@alice@social.example",
      },
      1_700_000_000,
    );
    expect(tpl.kind).toBe(0);
    expect(tpl.created_at).toBe(1_700_000_000);
    const content = JSON.parse(tpl.content) as Record<string, unknown>;
    expect(content).toEqual({
      display_name: "Alice Updated",
      about: "Edge operator",
      mastodon: "@alice@social.example",
    });
  });

  it("sanitizes unsafe URLs and dedupes profile relays", () => {
    expect(safeHttpUrl("https://example.com/pic.png")).toBe("https://example.com/pic.png");
    expect(safeHttpUrl("http://localhost:8080/a.png")).toBe("http://localhost:8080/a.png");
    expect(safeHttpUrl("javascript:alert(1)")).toBeNull();
    expect(safeHttpUrl("data:text/html,hi")).toBeNull();

    const relays = mergeProfileRelays([
      "wss://relay.damus.io",
      "wss://my.local.relay",
      "http://not-a-ws-relay",
    ]);
    expect(relays[0]).toBe("wss://relay.damus.io");
    expect(relays[1]).toBe("wss://my.local.relay");
    expect(relays.filter((r) => r === "wss://relay.damus.io")).toHaveLength(1);
    expect(relays.some((r) => r.startsWith("http://"))).toBe(false);
  });
});

describe("NIP-05 verification", () => {
  const HEX = "79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798";

  it("parses valid NIP-05 identifiers and rejects invalid ones", () => {
    expect(parseNip05Identifier("Alice@Example.com")).toEqual({
      name: "alice",
      domain: "example.com",
    });
    expect(parseNip05Identifier("not-a-nip05")).toBeNull();
    expect(parseNip05Identifier("a@localhost")).toBeNull();
  });

  it("verifies matching pubkey and rejects mismatch", async () => {
    const okFetch = vi.fn(async () => ({
      ok: true,
      status: 200,
      async json() {
        return { names: { alice: HEX } };
      },
    })) as unknown as typeof fetch;
    const ok = await verifyNip05("alice@example.com", HEX, okFetch);
    expect(ok.verified).toBe(true);

    const mismatch = await verifyNip05("alice@example.com", "0".repeat(64), okFetch);
    expect(mismatch.verified).toBe(false);
    expect(mismatch.reason).toMatch(/different public key/i);
  });
});

describe("NIP-65 relay list helpers", () => {
  it("parses read/write markers and builds kind:10002 templates", () => {
    const parsed = parseNip65RelayTags([
      ["r", "wss://relay.damus.io"],
      ["r", "wss://nos.lol", "read"],
      ["r", "wss://relay.primal.net", "write"],
      ["r", "https://ignored.example"],
    ]);
    expect(parsed).toEqual([
      { url: "wss://relay.damus.io", read: true, write: true },
      { url: "wss://nos.lol", read: true, write: false },
      { url: "wss://relay.primal.net", read: false, write: true },
    ]);

    const tpl = buildNip65EventTemplate(parsed, 1_700_000_123);
    expect(tpl.kind).toBe(10002);
    expect(tpl.tags).toEqual([
      ["r", "wss://relay.damus.io"],
      ["r", "wss://nos.lol", "read"],
      ["r", "wss://relay.primal.net", "write"],
    ]);
  });
});
