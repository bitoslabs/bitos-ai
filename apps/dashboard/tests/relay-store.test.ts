import type { RelayConfig } from "$lib/types";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

class FakeWebSocket {
  static instances: FakeWebSocket[] = [];
  onopen: (() => void) | null = null;
  onmessage: ((event: { data: string }) => void) | null = null;
  onerror: (() => void) | null = null;
  onclose: (() => void) | null = null;
  sent: string[] = [];
  closed = false;

  constructor(public url: string) {
    FakeWebSocket.instances.push(this);
    setTimeout(() => {
      if (url.includes("bad")) this.onerror?.();
      else this.onopen?.();
    }, 0);
  }

  send(data: string): void {
    this.sent.push(data);
    setTimeout(() => this.onmessage?.({ data: "[]" }), 0);
  }

  close(): void {
    this.closed = true;
  }
}

async function freshRelays() {
  vi.resetModules();
  const mod = await import("$state/relays.svelte");
  return mod.relays;
}

beforeEach(() => {
  localStorage.clear();
  FakeWebSocket.instances = [];
  vi.stubGlobal("WebSocket", FakeWebSocket);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("RelaysStore config management", () => {
  it("loads default relays and derives enabled/read/write URLs", async () => {
    const relays = await freshRelays();
    expect(relays.configs.length).toBe(5);
    expect(relays.enabledUrls).toEqual([
      "wss://relay.bitos.space",
      "wss://nostr-01.yakihonne.com",
      "wss://relay.damus.io",
      "wss://nos.lol",
    ]);
    expect(relays.readUrls).toEqual(relays.enabledUrls);
    expect(relays.writeUrls).toEqual(relays.enabledUrls);
    expect(relays.connectedCount).toBe(0);
    expect(relays.monitoring).toBe(false);
    expect(relays.statusFor("wss://unknown.example")).toMatchObject({
      url: "wss://unknown.example",
      state: "disconnected",
      rttMs: null,
      eventsPerMin: 0,
    });
  });

  it("rejects invalid and duplicate relay URLs", async () => {
    const relays = await freshRelays();
    expect(relays.addRelay("not-a-url")).toBe(false);
    expect(relays.addRelay("javascript:alert(1)")).toBe(false);
    expect(relays.addRelay("ftp://relay.example")).toBe(false);
    expect(relays.addRelay("wss://relay.damus.io")).toBe(false);
    expect(relays.configs).toHaveLength(5);
    expect(localStorage.getItem("bitos.relays")).toBeNull();
  });

  it("adds valid wss and LAN ws relays, persists them and probes them", async () => {
    const relays = await freshRelays();
    expect(relays.addRelay("  wss://relay.test  ")).toBe(true);
    expect(relays.addRelay("ws://192.168.1.5:7777")).toBe(true);
    expect(relays.configs).toHaveLength(7);
    expect(relays.configs.find((c) => c.url === "wss://relay.test")).toEqual({
      url: "wss://relay.test",
      enabled: true,
      read: true,
      write: true,
    });
    const stored = JSON.parse(localStorage.getItem("bitos.relays") ?? "[]") as RelayConfig[];
    expect(stored.map((c) => c.url)).toContain("wss://relay.test");
    expect(stored.map((c) => c.url)).toContain("ws://192.168.1.5:7777");

    await vi.waitFor(() => expect(relays.statusFor("wss://relay.test").state).toBe("connected"), {
      timeout: 1000,
      interval: 5,
    });
    const status = relays.statusFor("wss://relay.test");
    expect(status.lastError).toBeNull();
    expect(typeof status.rttMs).toBe("number");
    expect(typeof status.lastConnectedAt).toBe("number");
    expect(status.history.length).toBeGreaterThanOrEqual(1);
  });

  it("toggles and removes relays while keeping storage in sync", async () => {
    const relays = await freshRelays();
    relays.toggleRelay("wss://relay.damus.io", false);
    expect(relays.enabledUrls).toEqual([
      "wss://relay.bitos.space",
      "wss://nostr-01.yakihonne.com",
      "wss://nos.lol",
    ]);
    expect(relays.readUrls).not.toContain("wss://relay.damus.io");
    const storedAfterToggle = JSON.parse(
      localStorage.getItem("bitos.relays") ?? "[]",
    ) as RelayConfig[];
    expect(storedAfterToggle.find((c) => c.url === "wss://relay.damus.io")?.enabled).toBe(false);

    relays.toggleRelay("wss://relay.damus.io", true);
    expect(relays.enabledUrls).toContain("wss://relay.damus.io");

    relays.removeRelay("wss://nos.lol");
    expect(relays.configs.some((c) => c.url === "wss://nos.lol")).toBe(false);
    const storedAfterRemove = JSON.parse(
      localStorage.getItem("bitos.relays") ?? "[]",
    ) as RelayConfig[];
    expect(storedAfterRemove.some((c) => c.url === "wss://nos.lol")).toBe(false);
  });

  it("keeps only valid relay entries when loading from localStorage", async () => {
    localStorage.setItem(
      "bitos.relays",
      JSON.stringify([
        { url: "wss://good.example", enabled: true, read: true, write: true },
        { url: "not-a-url", enabled: true, read: true, write: true },
        { url: "wss://disabled.example", enabled: false, read: false, write: true },
      ]),
    );
    const relays = await freshRelays();
    expect(relays.configs.map((c) => c.url)).toEqual([
      "wss://good.example",
      "wss://disabled.example",
    ]);
    expect(relays.enabledUrls).toEqual(["wss://good.example"]);
    // Disabled relays are excluded from writeUrls as well.
    expect(relays.writeUrls).toEqual(["wss://good.example"]);
  });
});

describe("RelaysStore monitoring and cluster", () => {
  it("records errors during probe without marking connected", async () => {
    const relays = await freshRelays();
    await relays.probeOne("wss://bad.example");
    const status = relays.statusFor("wss://bad.example");
    expect(status.state).toBe("error");
    expect(status.rttMs).toBeNull();
    expect(status.lastError).toBe("connection failed");
    expect(relays.connectedCount).toBe(0);
    expect(status.history).toEqual([0]);
  });

  it("counts events only for connected relays", async () => {
    const relays = await freshRelays();
    relays.recordEvent("wss://relay.damus.io");
    expect(relays.statusFor("wss://relay.damus.io").eventsPerMin).toBe(0);

    await relays.probeOne("wss://relay.damus.io");
    relays.recordEvent("wss://relay.damus.io");
    relays.recordEvent("wss://relay.damus.io");
    expect(relays.statusFor("wss://relay.damus.io").eventsPerMin).toBe(2);
    expect(relays.connectedCount).toBe(1);
  });

  it("starts and stops monitoring intervals", async () => {
    const relays = await freshRelays();
    relays.startMonitoring(60_000);
    expect(relays.monitoring).toBe(true);
    const first = relays.startMonitoring(60_000);
    void first;
    expect(relays.monitoring).toBe(true);
    await vi.waitFor(() => expect(relays.connectedCount).toBeGreaterThanOrEqual(1), {
      timeout: 1000,
      interval: 5,
    });
    relays.stopMonitoring();
    expect(relays.monitoring).toBe(false);
    relays.stopMonitoring();
    expect(relays.monitoring).toBe(false);
  });

  it("joins and leaves clusters and toggles WoT", async () => {
    const relays = await freshRelays();
    expect(relays.wotEnabled).toBe(false);
    relays.setWot(true);
    expect(relays.wotEnabled).toBe(true);

    relays.joinCluster("  npub1cluster  ", "  My Pool  ");
    expect(relays.clusterNpub).toBe("npub1cluster");
    expect(relays.clusterLabel).toBe("My Pool");
    relays.joinCluster("npub1only");
    expect(relays.clusterLabel).toBeNull();
    relays.leaveCluster();
    expect(relays.clusterNpub).toBeNull();
    expect(relays.clusterLabel).toBeNull();
  });
});

describe("RelaysStore live pool integration", () => {
  it("tracks pool connections and rolling event counts", async () => {
    const relays = await freshRelays();
    const url = "wss://relay.damus.io";
    relays.markConnected(url);
    expect(relays.statusFor(url).state).toBe("connected");
    expect(relays.connectedCount).toBe(1);

    relays.recordEvent(url);
    relays.recordEvent(url);
    expect(relays.statusFor(url).eventsPerMin).toBe(2);
    relays.pruneEventRates();
    expect(relays.statusFor(url).eventsPerMin).toBe(2);

    relays.markDisconnected(url, "socket closed");
    expect(relays.statusFor(url)).toMatchObject({ state: "error", lastError: "socket closed" });
    expect(relays.connectedCount).toBe(0);
    relays.recordEvent(url);
    expect(relays.statusFor(url).eventsPerMin).toBe(2);
  });

  it("keeps a pool-connected relay online when a probe fails", async () => {
    const relays = await freshRelays();
    relays.markConnected("wss://bad.example");
    await relays.probeOne("wss://bad.example");
    expect(relays.statusFor("wss://bad.example")).toMatchObject({
      state: "connected",
      lastError: null,
    });
  });

  it("reconciles pool status for configured relays only", async () => {
    const relays = await freshRelays();
    relays.syncPoolStatus(
      new Map([
        ["wss://relay.damus.io", true],
        ["wss://unknown.example", true],
      ]),
    );
    expect(relays.statusFor("wss://relay.damus.io").state).toBe("connected");
    expect(relays.statusFor("wss://unknown.example").state).toBe("disconnected");

    relays.syncPoolStatus(new Map([["wss://relay.damus.io", false]]));
    expect(relays.statusFor("wss://relay.damus.io").state).toBe("disconnected");
  });

  it("counts only enabled configured relays in connectedCount", async () => {
    const relays = await freshRelays();
    const url = "wss://relay.damus.io";
    relays.markConnected(url);
    expect(relays.connectedCount).toBe(1);

    relays.toggleRelay(url, false);
    expect(relays.connectedCount).toBe(0);
    expect(relays.statusFor(url).state).toBe("disconnected");

    relays.markConnected("wss://not-configured.example");
    expect(relays.connectedCount).toBe(0);
  });

  it("clears event counters when a relay is removed", async () => {
    const relays = await freshRelays();
    const url = "wss://relay.damus.io";
    relays.markConnected(url);
    relays.recordEvent(url);
    relays.removeRelay(url);
    expect(relays.statusFor(url)).toMatchObject({ state: "disconnected", eventsPerMin: 0 });
  });
});
