import {
  clamp,
  cn,
  escapeHtml,
  formatAgo,
  formatBps,
  formatBytes,
  formatCountdown,
  formatMsats,
  formatNumber,
  formatPercent,
  formatSats,
  hexToNpub,
  isValidApiBaseUrl,
  isValidHexPubkey,
  isValidNpub,
  isValidRelayUrl,
  npubToHex,
  shortKey,
  toCsv,
  uid,
} from "$lib/utils";
import { describe, expect, it } from "vitest";

const TEST_HEX = "79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798";

describe("string helpers", () => {
  it("joins truthy class names", () => {
    expect(cn("a", false, null, undefined, "b")).toBe("a b");
    expect(cn(false, null, "")).toBe("");
  });

  it("shortens long keys and handles empty values", () => {
    expect(shortKey(null)).toBe("—");
    expect(shortKey("")).toBe("—");
    expect(shortKey("short")).toBe("short");
    const long = "0123456789abcdef0123456789abcdef";
    expect(shortKey(long, 4)).toBe("0123…cdef");
  });

  it("escapes all HTML metacharacters", () => {
    expect(escapeHtml(`<img src="x" onerror='alert(1)' & more>`)).toBe(
      "&lt;img src=&quot;x&quot; onerror=&#39;alert(1)&#39; &amp; more&gt;",
    );
  });

  it("clamps numeric values", () => {
    expect(clamp(5, 0, 10)).toBe(5);
    expect(clamp(-1, 0, 10)).toBe(0);
    expect(clamp(99, 0, 10)).toBe(10);
    expect(clamp(Number.NaN, 0, 10)).toBeNaN();
  });

  it("generates prefixed unique ids", () => {
    const a = uid("job");
    const b = uid("job");
    expect(a).toMatch(/^job_[a-z0-9]+_[a-z0-9]+$/);
    expect(a).not.toBe(b);
  });
});

describe("formatting helpers", () => {
  it("formats sats safely", () => {
    expect(formatSats(null)).toBe("—");
    expect(formatSats(undefined)).toBe("—");
    expect(formatSats(Number.NaN)).toBe("—");
    expect(formatSats(0)).toBe("0 sats");
    expect(formatSats(500)).toBe("500 msats");
    expect(formatSats(1500)).toMatch(/^2 sats$/);
    expect(formatSats(2_500_000)).toBe("2.5k sats");
    expect(formatSats(1_500_000_000)).toBe("1.50M sats");
  });

  it("formats millisats", () => {
    expect(formatMsats(null)).toBe("—");
    expect(formatMsats(1500)).toContain("msats");
    expect(formatMsats(1500)).toMatch(/1[,.]?500/);
  });

  it("formats bytes across units", () => {
    expect(formatBytes(null)).toBe("—");
    expect(formatBytes(0)).toBe("0 B");
    expect(formatBytes(1023)).toBe("1023 B");
    expect(formatBytes(1024)).toBe("1.0 KB");
    expect(formatBytes(1536)).toBe("1.5 KB");
    expect(formatBytes(1024 * 1024)).toBe("1.0 MB");
    expect(formatBytes(500 * 1024 * 1024)).toBe("500 MB");
  });

  it("formats numbers, percentages and bps", () => {
    expect(formatNumber(null)).toBe("—");
    expect(formatNumber(1234.567, 2)).toMatch(/1[,.]?234[.,]?57/);
    expect(formatPercent(null)).toBe("—");
    expect(formatPercent(0.5)).toBe("50.0%");
    expect(formatBps(null)).toBe("—");
    expect(formatBps(9820)).toBe("98.2%");
  });

  it("formats relative times with a fixed clock", () => {
    const now = 1_800_000_000_000;
    expect(formatAgo(null, now)).toBe("—");
    expect(formatAgo(now - 1000, now)).toBe("just now");
    expect(formatAgo(now - 8000, now)).toBe("8s ago");
    expect(formatAgo(now - 120_000, now)).toBe("2m ago");
    expect(formatAgo(now - 7_200_000, now)).toBe("2h ago");
    expect(formatAgo(now - 2 * 86_400_000, now)).toBe("2d ago");
    expect(formatAgo(now + 5000, now)).toBe("just now");
  });

  it("formats countdowns with a fixed clock", () => {
    const now = 1_800_000_000_000;
    expect(formatCountdown(now + 5000, now)).toBe("5s");
    expect(formatCountdown(now + 61_000, now)).toBe("1m 01s");
    expect(formatCountdown(now + 3_661_000, now)).toBe("1h 01m");
    expect(formatCountdown(now - 10_000, now)).toBe("0s");
  });
});

describe("validation and NIP-19 helpers", () => {
  it("validates relay URLs", () => {
    expect(isValidRelayUrl("wss://relay.damus.io")).toBe(true);
    expect(isValidRelayUrl("ws://192.168.1.5:7777")).toBe(true);
    expect(isValidRelayUrl("https://relay.example.com")).toBe(true);
    expect(isValidRelayUrl("http://localhost:7777")).toBe(true);
    expect(isValidRelayUrl("  wss://relay.example  ")).toBe(true);
    expect(isValidRelayUrl("")).toBe(false);
    expect(isValidRelayUrl("not a url")).toBe(false);
    expect(isValidRelayUrl("javascript:alert(1)")).toBe(false);
    expect(isValidRelayUrl("ftp://relay.example")).toBe(false);
    expect(isValidRelayUrl("wss://")).toBe(false);
  });

  it("validates pubkeys and API base URLs", () => {
    expect(isValidHexPubkey(TEST_HEX)).toBe(true);
    expect(isValidHexPubkey(TEST_HEX.toUpperCase())).toBe(true);
    expect(isValidHexPubkey(TEST_HEX.slice(1))).toBe(false);
    expect(isValidHexPubkey(`${TEST_HEX}0`)).toBe(false);
    expect(isValidHexPubkey("z".repeat(64))).toBe(false);

    expect(isValidApiBaseUrl("http://127.0.0.1:8080")).toBe(true);
    expect(isValidApiBaseUrl("https://node.example/")).toBe(true);
    expect(isValidApiBaseUrl("ws://127.0.0.1:8080")).toBe(false);
    expect(isValidApiBaseUrl("")).toBe(false);
    expect(isValidApiBaseUrl("nope")).toBe(false);
  });

  it("round-trips hex pubkeys through npub bech32", () => {
    const npub = hexToNpub(TEST_HEX);
    expect(npub).not.toBeNull();
    expect(npub?.startsWith("npub1")).toBe(true);
    expect(isValidNpub(npub ?? "")).toBe(true);
    expect(npubToHex(npub ?? "")).toBe(TEST_HEX);
    // Round-trip a second key to ensure bit packing is not accidental.
    const hex2 = "0000000000000000000000000000000000000000000000000000000000000001";
    expect(npubToHex(hexToNpub(hex2) ?? "")).toBe(hex2);
  });

  it("rejects malformed npub / hex inputs", () => {
    expect(hexToNpub("abc")).toBeNull();
    expect(hexToNpub("z".repeat(64))).toBeNull();
    expect(npubToHex("")).toBeNull();
    expect(npubToHex("nsec1abcdef")).toBeNull();
    expect(npubToHex("npub1invalidchar")).toBeNull();
    expect(npubToHex("npub1qqqqqq")).toBeNull();
    expect(isValidNpub("")).toBe(false);
    expect(isValidNpub("npub1short")).toBe(false);
    expect(isValidNpub(`nsec1${"q".repeat(58)}`)).toBe(false);
    expect(isValidNpub(`npub1${"b".repeat(58)}`)).toBe(false);
  });
});

describe("csv serialization", () => {
  it("returns empty string for no rows", () => {
    expect(toCsv([])).toBe("");
  });

  it("quotes values containing commas, quotes and newlines", () => {
    const csv = toCsv([
      { a: 1, b: "x,y" },
      { a: 2, c: 'he said "hi"' },
      { a: 3, b: "line1\nline2" },
    ]);
    const lines = csv.split("\n");
    // newline inside a quoted cell spans two physical lines, so reconstruct by header/presence.
    expect(csv.startsWith("a,b,c\n")).toBe(true);
    expect(csv).toContain('1,"x,y",');
    expect(csv).toContain('2,,"he said ""hi"""');
    expect(csv).toContain('"line1\nline2"');
    expect(lines.length).toBeGreaterThanOrEqual(4);
  });

  it("stringifies object cells and normalizes nullish values", () => {
    const csv = toCsv([{ id: "j1", meta: { ok: true }, missing: undefined, nil: null }]);
    const row = csv.split("\n")[1];
    expect(row).toContain("j1");
    expect(row).toContain('"{""ok"":true}"');
    expect(row.endsWith(",,")).toBe(true);
  });
});
