import type { NostrEventLike } from "$lib/types";
import {
  KIND_HUB_MANIFEST,
  KIND_JOB_FEEDBACK,
  KIND_JOB_REQUEST,
  KIND_JOB_REQUEST_PARAM,
  KIND_JOB_RESULT,
  KIND_JOB_RESULT_PARAM,
  KIND_SERVICE_ANNOUNCEMENT,
  NostrPoolClient,
  type RelayProbe,
  isVerifiedEvent,
  parseFeedbackEvent,
  parseHubManifestEvent,
  parseJobRequestEvent,
  parseResultEvent,
  parseServiceEvent,
  probeRelay,
} from "$services/nostr-client";
import { finalizeEvent, generateSecretKey, getPublicKey } from "nostr-tools";
import { afterEach, describe, expect, it, vi } from "vitest";

const PUBKEY = "a".repeat(64);

function makeEvent(overrides: Partial<NostrEventLike> = {}): NostrEventLike {
  return {
    id: "b".repeat(64),
    pubkey: PUBKEY,
    created_at: 1_700_000_000,
    kind: KIND_SERVICE_ANNOUNCEMENT,
    tags: [],
    content: "",
    sig: "c".repeat(128),
    ...overrides,
  };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("parseServiceEvent (kind 31990)", () => {
  it("parses a paid GPU/Apple LLM node with tags and content", () => {
    const event = makeEvent({
      kind: KIND_SERVICE_ANNOUNCEMENT,
      content: JSON.stringify({
        name: "Ignored name",
        region: "eu-central",
        models: ["fallback-model"],
      }),
      tags: [
        ["d", "node-paid"],
        ["name", "Paid Node"],
        ["service", "llm"],
        ["mode", "paid"],
        ["price", "12"],
        ["hardware", "apple-m1"],
        ["model", "bitos-seed-3b"],
        ["quantization", "Q8_0"],
        ["latency_ms", "42"],
        ["reliability_bps", "9800"],
        ["status", "online"],
        ["unit", "per-1k-tokens"],
      ],
    });
    const node = parseServiceEvent(event);
    expect(node.id).toBe("node-paid");
    expect(node.npub).toBe(PUBKEY);
    expect(node.name).toBe("Paid Node");
    expect(node.service).toBe("llm-inference");
    expect(node.mode).toBe("paid");
    expect(node.hardware).toBe("apple-m1");
    expect(node.models).toEqual(["bitos-seed-3b"]);
    expect(node.quantizations).toEqual(["Q8_0"]);
    expect(node.priceSats).toBe(12);
    expect(node.unit).toBe("per-1k-tokens");
    expect(node.latencyMs).toBe(42);
    expect(node.reliabilityBps).toBe(9800);
    expect(node.status).toBe("online");
    expect(node.region).toBe("eu-central");
    expect(node.source).toBe("nostr");
    expect(node.eventId).toBe(event.id);
    expect(node.updatedAt).toBe(event.created_at * 1000);
    expect(node.raw).toBe(event);
  });

  it("infers a free node from zero price when no mode is supplied", () => {
    const node = parseServiceEvent(
      makeEvent({
        tags: [
          ["d", "node-free"],
          ["service", "image"],
          ["price", "0 sats"],
          ["hardware", "unknown-accel"],
        ],
        content: "{}",
      }),
    );
    expect(node.id).toBe("node-free");
    expect(node.service).toBe("image-gen");
    expect(node.mode).toBe("free");
    expect(node.priceSats).toBe(0);
    expect(node.hardware).toBe("unknown-accel");
    expect(node.reliabilityBps).toBe(9500);
    expect(node.status).toBe("online");
    expect(node.latencyMs).toBeNull();
  });

  it("parses pool/swarm nodes with content fields and rpi5 hardware", () => {
    const node = parseServiceEvent(
      makeEvent({
        tags: [
          ["d", "node-pool"],
          ["service", "swarm"],
        ],
        content: JSON.stringify({
          mode: "pool",
          price: 4,
          hardware: "Raspberry Pi 5",
          models: ["bitos-seed-nano"],
          quantizations: ["Q4_0"],
          status: "idle_only",
        }),
      }),
    );
    expect(node.service).toBe("general-compute");
    expect(node.mode).toBe("pool");
    expect(node.hardware).toBe("rpi5");
    expect(node.priceSats).toBe(4);
    expect(node.models).toEqual(["bitos-seed-nano"]);
    expect(node.quantizations).toEqual(["Q4_0"]);
    expect(node.status).toBe("idle_only");
  });

  it("infers pool mode from content.split when mode is missing", () => {
    const node = parseServiceEvent(
      makeEvent({
        tags: [
          ["d", "node-split"],
          ["price", "8"],
        ],
        content: JSON.stringify({ split: true, service: "compute" }),
      }),
    );
    expect(node.service).toBe("general-compute");
    expect(node.mode).toBe("pool");
  });

  it("parses IoT sensor nodes with tags fallback, content hardware and status", () => {
    const node = parseServiceEvent(
      makeEvent({
        tags: [
          ["d", "sensor-greenhouse"],
          ["service", "iot-query"],
          ["hardware", "esp32"],
          ["price", "0 sats"],
        ],
        content: JSON.stringify({ models: ["sensor-v1"], status: "busy", region: "Greenhouse" }),
      }),
    );
    expect(node.service).toBe("iot-sensor");
    expect(node.hardware).toBe("esp32");
    expect(node.mode).toBe("free");
    expect(node.models).toEqual(["sensor-v1"]);
    expect(node.quantizations).toEqual([]);
    expect(node.status).toBe("busy");
    expect(node.region).toBe("Greenhouse");
  });

  it("normalizes hardware aliases and unknown status/mode", () => {
    const cuda = parseServiceEvent(
      makeEvent({
        tags: [
          ["d", "gpu"],
          ["hardware", "NVIDIA CUDA"],
        ],
        content: "{}",
      }),
    );
    expect(cuda.hardware).toBe("gpu");
    const cpu = parseServiceEvent(
      makeEvent({
        tags: [
          ["d", "cpu"],
          ["hardware", "Intel i3"],
        ],
        content: "{}",
      }),
    );
    expect(cpu.hardware).toBe("cpu-x86");
    const weird = parseServiceEvent(
      makeEvent({
        tags: [
          ["d", "weird"],
          ["hardware", "fpga"],
          ["status", "exploded"],
          ["mode", "donation"],
          ["price", "5"],
        ],
        content: "{}",
      }),
    );
    expect(weird.hardware).toBe("fpga");
    expect(weird.status).toBe("online");
    expect(weird.mode).toBe("paid");
  });

  it("falls back to a short key name and event id for malformed JSON / missing tags", () => {
    const node = parseServiceEvent(makeEvent({ id: "event-id", content: "not json" }));
    expect(node.id).toBe("event-id");
    expect(node.name).toContain("aaaaaa");
    expect(node.service).toBe("llm-inference");
    expect(node.mode).toBe("free");
    expect(node.hardware).toBe("unknown");
    expect(node.models).toEqual([]);
    expect(node.quantizations).toEqual([]);
    expect(node.unit).toBe("per-request");
  });
});

describe("parseJobRequestEvent (kind 5000/5050)", () => {
  it("parses a paid single-provider request (kind 5000)", () => {
    const event = makeEvent({
      kind: KIND_JOB_REQUEST,
      tags: [
        ["service", "image-gen"],
        ["bid", "95"],
        ["split", "false"],
        ["encrypted", "true"],
      ],
      content: JSON.stringify({ prompt: "A cat", extra: 1 }),
    });
    const job = parseJobRequestEvent(event);
    expect(job).not.toBeNull();
    expect(job).toMatchObject({
      id: event.id,
      service: "image-gen",
      requester: PUBKEY,
      worker: null,
      bidSats: 95,
      status: "submitted",
      split: false,
      payloadBytes: event.content.length,
      progress: 0,
      chunksTotal: 1,
      chunksVerified: 0,
      prompt: "A cat",
      e2ee: true,
    });
    expect(job?.createdAt).toBe(event.created_at * 1000);
    expect(job?.steps[0].label).toBe("Request published");
  });

  it("parses a parameterized split swarm request (kind 5050)", () => {
    const event = makeEvent({
      kind: KIND_JOB_REQUEST_PARAM,
      tags: [
        ["service", "general-compute"],
        ["bid", "120"],
        ["split", "true"],
        ["chunks", "4"],
        ["encrypted", "true"],
      ],
      content: JSON.stringify({ input: "sensor payload" }),
    });
    const job = parseJobRequestEvent(event);
    expect(job).toMatchObject({
      service: "general-compute",
      bidSats: 120,
      split: true,
      chunksTotal: 4,
      prompt: "sensor payload",
      e2ee: true,
    });
    expect(job?.steps[0].label).toBe("Request published");
  });

  it("handles content-driven fields, missing bid, and split string variants", () => {
    const event = makeEvent({
      kind: KIND_JOB_REQUEST,
      tags: [["split", "1"]],
      content: JSON.stringify({ service: "llm", bid_sats: -5, encrypted: 1 }),
    });
    const job = parseJobRequestEvent(event);
    expect(job).toMatchObject({
      service: "llm-inference",
      bidSats: 0,
      split: true,
      chunksTotal: 1,
      e2ee: true,
    });
  });

  it("returns null for non-request kinds", () => {
    expect(parseJobRequestEvent(makeEvent({ kind: KIND_JOB_RESULT }))).toBeNull();
    expect(parseJobRequestEvent(makeEvent({ kind: 1 }))).toBeNull();
  });
});

describe("parseFeedbackEvent (kind 7000)", () => {
  it("parses progress feedback with clamping and status normalization", () => {
    const event = makeEvent({
      kind: KIND_JOB_FEEDBACK,
      tags: [
        ["e", "job-1"],
        ["status", "running"],
      ],
      content: JSON.stringify({ progress: 2, message: "halfway" }),
    });
    const feedback = parseFeedbackEvent(event);
    expect(feedback).toEqual({
      jobId: "job-1",
      worker: PUBKEY,
      status: "running",
      progress: 1,
      message: "halfway",
      content: "",
      encrypted: false,
      ciphertext: "",
      at: event.created_at * 1000,
    });

    const negative = parseFeedbackEvent(
      makeEvent({
        kind: KIND_JOB_FEEDBACK,
        tags: [
          ["e", "job-2"],
          ["progress", "-0.5"],
        ],
        content: JSON.stringify({ status: "verifying" }),
      }),
    );
    expect(negative?.progress).toBe(0);
    expect(negative?.status).toBe("verifying");
  });

  it("returns null when job id is missing and defaults unknown statuses", () => {
    expect(
      parseFeedbackEvent(makeEvent({ kind: KIND_JOB_FEEDBACK, tags: [], content: "{}" })),
    ).toBeNull();
    expect(
      parseFeedbackEvent(makeEvent({ kind: KIND_JOB_RESULT, tags: [["e", "job"]] })),
    ).toBeNull();

    const unknown = parseFeedbackEvent(
      makeEvent({
        kind: KIND_JOB_FEEDBACK,
        tags: [
          ["e", "job-3"],
          ["status", "teleporting"],
        ],
        content: JSON.stringify({ progress: 0.25 }),
      }),
    );
    expect(unknown?.status).toBe("running");
    expect(unknown?.progress).toBe(0.25);
  });
});

describe("parseResultEvent (kind 6000/6050)", () => {
  it("maps kind 6000 to settled and kind 6050 to verified", () => {
    const settled = parseResultEvent(
      makeEvent({
        kind: KIND_JOB_RESULT,
        tags: [["e", "job-1"]],
        content: JSON.stringify({ output: "final answer" }),
      }),
    );
    expect(settled).toMatchObject({
      jobId: "job-1",
      worker: PUBKEY,
      output: "final answer",
      status: "settled",
    });
    expect(settled?.at).toBe(1_700_000_000_000);

    const verified = parseResultEvent(
      makeEvent({
        kind: KIND_JOB_RESULT_PARAM,
        tags: [["e", "job-2"]],
        content: "raw plain output",
      }),
    );
    expect(verified).toMatchObject({
      jobId: "job-2",
      output: "raw plain output",
      status: "verified",
    });
  });

  it("supports content.result and rejects missing job tags / wrong kind", () => {
    const fromResult = parseResultEvent(
      makeEvent({
        kind: KIND_JOB_RESULT,
        tags: [["e", "job-3"]],
        content: JSON.stringify({ result: "via result key" }),
      }),
    );
    expect(fromResult?.output).toBe("via result key");
    expect(parseResultEvent(makeEvent({ kind: KIND_JOB_RESULT, tags: [] }))).toBeNull();
    expect(
      parseResultEvent(makeEvent({ kind: KIND_JOB_FEEDBACK, tags: [["e", "job"]] })),
    ).toBeNull();
  });
});

describe("isVerifiedEvent", () => {
  it("verifies signed events and rejects tampered or malformed ones", () => {
    const sk = generateSecretKey();
    const pk = getPublicKey(sk);
    const signed = finalizeEvent(
      { kind: 1, created_at: 1_700_000_000, tags: [["t", "bitos"]], content: "hello nostr" },
      sk,
    ) as unknown as NostrEventLike;
    expect(signed.pubkey).toBe(pk);

    // Fresh plain objects (no symbol cache) mirror untrusted relay payloads.
    const fresh = (overrides: Partial<NostrEventLike> = {}): NostrEventLike => ({
      id: signed.id,
      pubkey: signed.pubkey,
      created_at: signed.created_at,
      kind: signed.kind,
      tags: [["t", "bitos"]],
      content: signed.content,
      sig: signed.sig,
      ...overrides,
    });

    expect(isVerifiedEvent(fresh())).toBe(true);
    expect(isVerifiedEvent(fresh({ content: "tampered" }))).toBe(false);
    expect(isVerifiedEvent(fresh({ kind: 2 }))).toBe(false);
    expect(isVerifiedEvent(fresh({ sig: "0".repeat(128) }))).toBe(false);
    expect(isVerifiedEvent(fresh({ pubkey: "b".repeat(64) }))).toBe(false);
    expect(isVerifiedEvent(fresh({ id: "not-hex" }))).toBe(false);
    expect(isVerifiedEvent({} as NostrEventLike)).toBe(false);
  });
});

describe("probeRelay", () => {
  class FakeWebSocket {
    static instances: FakeWebSocket[] = [];
    url: string;
    onopen: (() => void) | null = null;
    onmessage: ((event: { data: string }) => void) | null = null;
    onerror: (() => void) | null = null;
    onclose: (() => void) | null = null;
    sent: string[] = [];
    closed = false;

    constructor(url: string) {
      if (url.includes("invalid")) throw new Error("invalid URL");
      this.url = url;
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

  it("measures handshake RTT when the relay responds", async () => {
    FakeWebSocket.instances = [];
    vi.stubGlobal("WebSocket", FakeWebSocket);
    const result = await probeRelay("wss://relay.example", 1000);
    expect(result.url).toBe("wss://relay.example");
    expect(result.connected).toBe(true);
    expect(result.error).toBeNull();
    expect(typeof result.rttMs).toBe("number");
    expect(result.rttMs).toBeGreaterThanOrEqual(0);
    const ws = FakeWebSocket.instances[0];
    expect(ws.sent).toHaveLength(1);
    expect(JSON.parse(ws.sent[0])[0]).toBe("REQ");
    expect(ws.closed).toBe(true);
  });

  it("reports connection errors, invalid URLs and timeouts", async () => {
    vi.stubGlobal("WebSocket", FakeWebSocket);
    const bad = await probeRelay("wss://bad.example", 1000);
    expect(bad).toMatchObject({ connected: false, rttMs: null, error: "connection failed" });

    const invalid = await probeRelay("wss://invalid.example", 1000);
    expect(invalid.connected).toBe(false);
    expect(invalid.error).toBe("invalid URL");

    vi.useFakeTimers();
    class HangingWebSocket {
      onopen: (() => void) | null = null;
      onmessage: ((event: { data: string }) => void) | null = null;
      onerror: (() => void) | null = null;
      onclose: (() => void) | null = null;
      send(): void {}
      close(): void {}
    }
    vi.stubGlobal("WebSocket", HangingWebSocket);
    const pending: Promise<RelayProbe> = probeRelay("wss://hang.example", 5000);
    await vi.advanceTimersByTimeAsync(5001);
    await expect(pending).resolves.toMatchObject({
      connected: false,
      rttMs: null,
      error: "connection timed out",
    });
  });
});

describe("NostrPoolClient", () => {
  it("handles empty relay lists without opening a pool and closes cleanly", async () => {
    const client = new NostrPoolClient();
    const stop = client.subscribe([{ kinds: [31990] }], {
      relays: [],
      onEvent: vi.fn(),
    });
    expect(typeof stop).toBe("function");
    expect(() => stop()).not.toThrow();
    await expect(client.publish([], makeEvent())).resolves.toBeUndefined();
    expect(() => client.close()).not.toThrow();
  });

  it("reports an empty connection status before any relay is opened", () => {
    const client = new NostrPoolClient();
    expect(client.connectionStatus().size).toBe(0);
    client.close();
  });
});

describe("parseServiceEvent BitOS node announcements", () => {
  it("reads pricing, quant and service_types from real kind:31990 announcements", () => {
    const event = makeEvent({
      kind: KIND_SERVICE_ANNOUNCEMENT,
      tags: [
        ["d", "bitos-ai-node"],
        ["status", "online"],
        ["model", "bitos-seed-nano"],
        ["quant", "Q8_0"],
        ["service", "llm-inference"],
        ["mode", "paid"],
        ["pricing", "12000:per_1k_tokens"],
        ["hardware", "apple-m1"],
      ],
      content: JSON.stringify({
        service_types: ["llm-inference"],
        hardware_class: "apple-m1",
        pricing: { amount_msats: 12_000, unit: "per_1k_tokens" },
      }),
    });
    const node = parseServiceEvent(event);
    expect(node.id).toBe("bitos-ai-node");
    expect(node.service).toBe("llm-inference");
    expect(node.mode).toBe("paid");
    expect(node.priceSats).toBe(12);
    expect(node.unit).toBe("per_1k_tokens");
    expect(node.quantizations).toEqual(["Q8_0"]);
    expect(node.models).toEqual(["bitos-seed-nano"]);
    expect(node.hardware).toBe("apple-m1");
  });

  it("falls back to content.pricing msats when no pricing tag exists", () => {
    const node = parseServiceEvent(
      makeEvent({
        tags: [["d", "content-priced"]],
        content: JSON.stringify({
          service_types: ["image-gen"],
          pricing: { amount_msats: 95_000, unit: "per_request" },
          hardware_class: "gpu-cuda",
        }),
      }),
    );
    expect(node.service).toBe("image-gen");
    expect(node.priceSats).toBe(95);
    expect(node.hardware).toBe("gpu");
  });
});

describe("parseHubManifestEvent (kind 31995)", () => {
  const sha = "a".repeat(64);
  const manifestContent = {
    id: "bitos/nano-q4",
    kind: "model",
    version: "1.2.0",
    license: "Apache-2.0",
    provenance: "Trained on open EN/TH/LO corpus",
    languages: ["en", "th"],
    tags: ["q4", "edge"],
    files: [
      {
        filename: "model.safetensors",
        sha256: sha,
        size_bytes: 1024,
        mime_type: "application/octet-stream",
        mirrors: ["https://blossom.example", "https://mirror.example"],
      },
      {
        filename: "tokenizer.json",
        sha256: "b".repeat(64),
        size_bytes: 256,
        mime_type: "application/json",
        mirrors: ["https://blossom.example"],
      },
    ],
    publisher_pubkey: "d".repeat(64),
    updated_at: 1_700_000_000,
  };

  it("maps a valid Hub manifest into a HubItem with aggregated size and mirrors", () => {
    const item = parseHubManifestEvent(
      makeEvent({
        kind: KIND_HUB_MANIFEST,
        content: JSON.stringify(manifestContent),
      }),
    );
    expect(item).toMatchObject({
      id: "bitos/nano-q4",
      type: "model",
      name: "nano-q4",
      license: "Apache-2.0",
      sha256: sha,
      sizeBytes: 1280,
      author: "d".repeat(64),
      updatedAt: 1_700_000_000_000,
    });
    expect(item?.mirrors).toEqual(["https://blossom.example", "https://mirror.example"]);
    expect(item?.tags).toEqual(["q4", "edge", "en", "th"]);
    expect(item?.description).toContain("v1.2.0");
    expect(item?.description).toContain("Trained on open EN/TH/LO corpus");
  });

  it("rejects wrong kinds, unsupported artifact kinds and manifests without valid files", () => {
    expect(parseHubManifestEvent(makeEvent({ kind: KIND_SERVICE_ANNOUNCEMENT }))).toBeNull();
    expect(
      parseHubManifestEvent(
        makeEvent({
          kind: KIND_HUB_MANIFEST,
          content: JSON.stringify({ ...manifestContent, kind: "tokenizer" }),
        }),
      ),
    ).toBeNull();
    expect(
      parseHubManifestEvent(
        makeEvent({
          kind: KIND_HUB_MANIFEST,
          content: JSON.stringify({ ...manifestContent, files: [] }),
        }),
      ),
    ).toBeNull();
    expect(
      parseHubManifestEvent(
        makeEvent({
          kind: KIND_HUB_MANIFEST,
          content: JSON.stringify({
            ...manifestContent,
            files: [{ ...manifestContent.files[0], sha256: "not-hex" }],
          }),
        }),
      ),
    ).toBeNull();
    expect(
      parseHubManifestEvent(makeEvent({ kind: KIND_HUB_MANIFEST, content: "not json" })),
    ).toBeNull();
  });
});
