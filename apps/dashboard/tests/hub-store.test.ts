import type { NostrEventLike } from "$lib/types";
import {
  KIND_HUB_MANIFEST,
  type NostrPoolClient,
  type SubscribeOptions,
} from "$services/nostr-client";
import { beforeEach, describe, expect, it, vi } from "vitest";

const SHA = "a".repeat(64);

function hubEvent(overrides: Partial<NostrEventLike> = {}): NostrEventLike {
  return {
    id: "e".repeat(64),
    pubkey: "d".repeat(64),
    created_at: 1_700_000_000,
    kind: KIND_HUB_MANIFEST,
    tags: [["d", "model:bitos/nano@1.0.0"]],
    content: JSON.stringify({
      id: "bitos/nano",
      kind: "model",
      version: "1.0.0",
      license: "Apache-2.0",
      provenance: "open corpus",
      languages: ["en"],
      tags: ["q4"],
      files: [
        {
          filename: "model.safetensors",
          sha256: SHA,
          size_bytes: 512,
          mime_type: "application/octet-stream",
          mirrors: ["https://blossom.example"],
        },
      ],
      publisher_pubkey: "d".repeat(64),
      updated_at: 1_700_000_000,
    }),
    sig: "f".repeat(128),
    ...overrides,
  };
}

async function freshHub() {
  vi.resetModules();
  const mod = await import("$state/hub.svelte");
  return mod.hub;
}

function fakePool(): {
  client: NostrPoolClient;
  options: () => SubscribeOptions | null;
  closed: () => boolean;
} {
  let captured: SubscribeOptions | null = null;
  let closed = false;
  const client = {
    subscribe: (_filters: Array<Record<string, unknown>>, options: SubscribeOptions) => {
      captured = options;
      return () => {
        closed = true;
      };
    },
  } as unknown as NostrPoolClient;
  return { client, options: () => captured, closed: () => closed };
}

describe("HubStore live relay index", () => {
  beforeEach(() => {
    vi.resetModules();
  });

  it("falls back to demo fixtures until a live manifest arrives", async () => {
    const hub = await freshHub();
    expect(hub.demoMode).toBe(true);
    expect(hub.all.length).toBeGreaterThan(0);
    expect(hub.all.every((item) => typeof item.sha256 === "string")).toBe(true);
  });

  it("ingests valid manifests, dedupes by artifact and keeps the newest version", async () => {
    const hub = await freshHub();
    expect(hub.ingest(hubEvent())).toBe(true);
    expect(hub.demoMode).toBe(false);
    expect(hub.all).toHaveLength(1);
    expect(hub.all[0]).toMatchObject({ id: "bitos/nano", type: "model", sizeBytes: 512 });

    // Older replaceable event is ignored.
    hub.ingest(
      hubEvent({
        id: "1".repeat(64),
        content: JSON.stringify({
          ...JSON.parse(hubEvent().content),
          version: "0.9.0",
          updated_at: 1_600_000_000,
        }),
      }),
    );
    expect(hub.all).toHaveLength(1);
    expect(hub.all[0].description).toContain("v1.0.0");

    // Newer replaceable event replaces it.
    hub.ingest(
      hubEvent({
        id: "2".repeat(64),
        content: JSON.stringify({
          ...JSON.parse(hubEvent().content),
          version: "1.1.0",
          updated_at: 1_800_000_000,
        }),
      }),
    );
    expect(hub.all).toHaveLength(1);
    expect(hub.all[0].description).toContain("v1.1.0");
  });

  it("counts invalid manifests without dropping live items", async () => {
    const hub = await freshHub();
    hub.ingest(hubEvent());
    expect(hub.ingest(hubEvent({ kind: 1 }))).toBe(false);
    expect(hub.invalidEvents).toBe(1);
    expect(hub.all).toHaveLength(1);
  });

  it("subscribes to kind:31995 on read relays and unsubscribes cleanly", async () => {
    const hub = await freshHub();
    const pool = fakePool();
    hub.subscribeNostr(pool.client, []);
    expect(pool.options()).toBeNull();

    hub.subscribeNostr(pool.client, ["wss://relay.example"]);
    expect(pool.options()?.relays).toEqual(["wss://relay.example"]);
    pool.options()?.onEvent(hubEvent());
    expect(hub.all).toHaveLength(1);

    hub.unsubscribeNostrEvents();
    expect(pool.closed()).toBe(true);
  });
});
