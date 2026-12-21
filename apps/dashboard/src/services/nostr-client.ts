import type {
  HardwareKind,
  JobRecord,
  NodeListing,
  NodeMode,
  NostrEventLike,
  ServiceType,
} from "$lib/types";
import { shortKey, uid } from "$lib/utils";
import { SimplePool, finalizeEvent, nip19, nip44, verifyEvent } from "nostr-tools";

export const KIND_SERVICE_ANNOUNCEMENT = 31990;
export const KIND_JOB_REQUEST = 5000;
export const KIND_JOB_REQUEST_PARAM = 5050;
export const KIND_JOB_RESULT = 6000;
export const KIND_JOB_RESULT_PARAM = 6050;
export const KIND_JOB_FEEDBACK = 7000;

export interface NostrWindow {
  nostr?: {
    getPublicKey(): Promise<string>;
    signEvent(event: {
      kind: number;
      created_at: number;
      tags: string[][];
      content: string;
    }): Promise<NostrEventLike>;
    nip44?: {
      encrypt(pubkey: string, plaintext: string): Promise<string>;
      decrypt(pubkey: string, ciphertext: string): Promise<string>;
    };
    nip04?: {
      encrypt(pubkey: string, plaintext: string): Promise<string>;
      decrypt(pubkey: string, ciphertext: string): Promise<string>;
    };
  };
}

export function getNip07(): NostrWindow["nostr"] | null {
  if (typeof window === "undefined") return null;
  return (window as unknown as NostrWindow).nostr ?? null;
}

function tagValue(event: NostrEventLike, name: string): string | undefined {
  return event.tags.find((t) => t[0] === name)?.[1];
}

function tagValues(event: NostrEventLike, name: string): string[] {
  return event.tags
    .filter((t) => t[0] === name)
    .map((t) => t[1])
    .filter(Boolean);
}

function safeJson(content: string): Record<string, unknown> {
  try {
    const parsed = JSON.parse(content);
    return parsed && typeof parsed === "object" ? (parsed as Record<string, unknown>) : {};
  } catch {
    return {};
  }
}

function normalizeService(raw: string | undefined, fallbackTags: string[]): ServiceType {
  const value = (raw ?? "").trim().toLowerCase();
  if (!value) {
    if (fallbackTags.some((t) => t.includes("iot") || t.includes("sensor"))) return "iot-sensor";
    if (fallbackTags.some((t) => t.includes("image") || t.includes("diffusion")))
      return "image-gen";
    if (fallbackTags.some((t) => t.includes("relay"))) return "data-relay";
    return "llm-inference";
  }
  const aliases: Record<string, ServiceType> = {
    llm: "llm-inference",
    inference: "llm-inference",
    "ai-inference": "llm-inference",
    image: "image-gen",
    "image-generation": "image-gen",
    iot: "iot-sensor",
    sensor: "iot-sensor",
    "iot-query": "iot-sensor",
    relay: "data-relay",
    compute: "general-compute",
    general: "general-compute",
    swarm: "general-compute",
  };
  return aliases[value] ?? value;
}

function normalizeMode(
  raw: string | undefined,
  content: Record<string, unknown>,
  priceSats: number,
): NodeMode {
  const value = (raw ?? String(content.mode ?? "")).trim().toLowerCase();
  if (value === "paid" || value === "free" || value === "pool") return value;
  const split = content.split === true || content.split === "true";
  if (split) return "pool";
  if (priceSats === 0) return "free";
  if (value) return "paid";
  return "unknown";
}

function normalizeHardware(
  raw: string | undefined,
  content: Record<string, unknown>,
): HardwareKind {
  const value = (raw ?? String(content.hardware ?? "")).trim().toLowerCase();
  if (!value) return "unknown";
  if (value.includes("gpu") || value.includes("cuda") || value.includes("nvidia")) return "gpu";
  if (
    value.includes("apple") ||
    value.includes("m1") ||
    value.includes("m2") ||
    value.includes("m3") ||
    value.includes("m4")
  ) {
    return "apple-m1";
  }
  if (value.includes("rpi") || value.includes("raspberry") || value.includes("pi5")) return "rpi5";
  if (value.includes("esp32") || value.includes("esp8266") || value.includes("microcontroller"))
    return "esp32";
  if (
    value.includes("x86") ||
    value.includes("cpu") ||
    value.includes("i3") ||
    value.includes("intel") ||
    value.includes("amd")
  ) {
    return "cpu-x86";
  }
  return value;
}

function parsePriceSats(raw: string | undefined, content: Record<string, unknown>): number {
  const candidate = raw ?? content.price ?? content.price_sats ?? content.priceSats;
  if (typeof candidate === "number" && Number.isFinite(candidate)) return Math.max(0, candidate);
  if (typeof candidate === "string") {
    const num = Number(candidate.replace(/[^0-9.]/g, ""));
    if (Number.isFinite(num)) return Math.max(0, num);
  }
  return 0;
}

/** Parse a NIP-90 / 31990 kind:31990 service & node capability event into a NodeListing. */
export function parseServiceEvent(event: NostrEventLike): NodeListing {
  const content = safeJson(event.content);
  const tags = tagValues(event, "t").map((t) => t.toLowerCase());
  const service = normalizeService(
    tagValue(event, "service") ?? (content.service as string | undefined),
    tags,
  );
  const priceSats = parsePriceSats(tagValue(event, "price"), content);
  const mode = normalizeMode(tagValue(event, "mode"), content, priceSats);
  const hardware = normalizeHardware(tagValue(event, "hardware"), content);
  const models =
    tagValues(event, "model").length > 0
      ? tagValues(event, "model")
      : Array.isArray(content.models)
        ? (content.models as unknown[]).map(String)
        : tagValue(event, "m")
          ? [tagValue(event, "m") as string]
          : [];
  const quantizations =
    tagValues(event, "quantization").length > 0
      ? tagValues(event, "quantization")
      : Array.isArray(content.quantizations)
        ? (content.quantizations as unknown[]).map(String)
        : [];
  const latencyRaw = tagValue(event, "latency_ms") ?? content.latency_ms ?? content.latencyMs;
  const latencyMs = typeof latencyRaw === "number" ? latencyRaw : Number(latencyRaw) || null;
  const reliabilityRaw =
    tagValue(event, "reliability_bps") ?? content.reliability_bps ?? content.reliabilityBps;
  const reliabilityBps = Number(reliabilityRaw) || 9500;
  const statusRaw = String(tagValue(event, "status") ?? content.status ?? "online").toLowerCase();
  const status = (
    ["online", "busy", "idle_only", "paused", "offline"].includes(statusRaw) ? statusRaw : "online"
  ) as NodeListing["status"];
  const name =
    tagValue(event, "name") ??
    (content.name as string | undefined) ??
    (content.display_name as string | undefined) ??
    `Node ${shortKey(event.pubkey, 6)}`;
  const d = tagValue(event, "d") ?? event.id;

  return {
    id: d,
    npub: event.pubkey,
    name,
    service,
    mode,
    hardware,
    models,
    quantizations,
    priceSats,
    unit: tagValue(event, "unit") ?? (content.unit as string | undefined) ?? "per-request",
    latencyMs: Number.isFinite(latencyMs) ? latencyMs : null,
    reliabilityBps,
    status,
    region: (content.region as string | undefined) ?? tagValue(event, "region"),
    source: "nostr",
    eventId: event.id,
    updatedAt: event.created_at * 1000,
    raw: event,
  };
}

export function parseJobRequestEvent(event: NostrEventLike): JobRecord | null {
  if (event.kind !== KIND_JOB_REQUEST && event.kind !== KIND_JOB_REQUEST_PARAM) return null;
  const content = safeJson(event.content);
  const service = normalizeService(
    tagValue(event, "service") ?? (content.service as string | undefined),
    [],
  );
  const bidRaw = tagValue(event, "bid") ?? content.bid ?? content.bid_sats ?? 0;
  const bidSats = Math.max(0, Number(bidRaw) || 0);
  const splitRaw = tagValue(event, "split") ?? content.split ?? false;
  const split = splitRaw === true || splitRaw === "true" || splitRaw === "1";
  const payload = typeof event.content === "string" ? event.content : JSON.stringify(content);
  const prompt =
    typeof content.prompt === "string"
      ? content.prompt
      : typeof content.input === "string"
        ? content.input
        : undefined;
  const createdAt = event.created_at * 1000;
  return {
    id: event.id,
    service,
    requester: event.pubkey,
    worker: null,
    bidSats,
    status: "submitted",
    split,
    payloadBytes: new TextEncoder().encode(payload).length,
    createdAt,
    updatedAt: createdAt,
    progress: 0,
    chunksTotal: split ? Number(tagValue(event, "chunks") ?? content.chunks ?? 0) || 1 : 1,
    chunksVerified: 0,
    prompt,
    steps: [{ label: "Request published", at: createdAt }],
    e2ee: Boolean(tagValue(event, "encrypted") ?? content.encrypted),
  };
}

export interface FeedbackUpdate {
  jobId: string;
  worker: string;
  status: JobRecord["status"];
  progress: number;
  message: string;
  at: number;
}

export function parseFeedbackEvent(event: NostrEventLike): FeedbackUpdate | null {
  if (event.kind !== KIND_JOB_FEEDBACK) return null;
  const content = safeJson(event.content);
  const jobId = tagValue(event, "e") ?? (content.job_id as string | undefined) ?? "";
  if (!jobId) return null;
  const statusRaw = String(tagValue(event, "status") ?? content.status ?? "running");
  const status = (
    [
      "submitted",
      "claimed",
      "running",
      "verifying",
      "verified",
      "settled",
      "failed",
      "refunded",
      "cancelled",
    ].includes(statusRaw)
      ? statusRaw
      : "running"
  ) as JobRecord["status"];
  return {
    jobId,
    worker: event.pubkey,
    status,
    progress: Math.max(
      0,
      Math.min(1, Number(content.progress ?? tagValue(event, "progress") ?? 0)),
    ),
    message: String(content.message ?? tagValue(event, "status") ?? content.status ?? ""),
    at: event.created_at * 1000,
  };
}

export function parseResultEvent(event: NostrEventLike): {
  jobId: string;
  worker: string;
  output: string;
  status: JobRecord["status"];
  at: number;
} | null {
  if (event.kind !== KIND_JOB_RESULT && event.kind !== KIND_JOB_RESULT_PARAM) return null;
  const jobId = tagValue(event, "e") ?? "";
  if (!jobId) return null;
  const content = safeJson(event.content);
  const output =
    typeof content.output === "string"
      ? content.output
      : typeof content.result === "string"
        ? content.result
        : event.content;
  return {
    jobId,
    worker: event.pubkey,
    output,
    status: event.kind === KIND_JOB_RESULT_PARAM ? "verified" : "settled",
    at: event.created_at * 1000,
  };
}

export function isVerifiedEvent(event: NostrEventLike): boolean {
  try {
    return verifyEvent(event as never);
  } catch {
    return false;
  }
}

export interface RelayProbe {
  url: string;
  rttMs: number | null;
  connected: boolean;
  error: string | null;
}

/** Probe a relay's WebSocket connection to measure RTT/latency. */
export function probeRelay(url: string, timeoutMs = 6000): Promise<RelayProbe> {
  return new Promise((resolve) => {
    const started = performance.now();
    let settled = false;
    let ws: WebSocket;
    const finish = (result: RelayProbe) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      try {
        ws?.close();
      } catch {
        // ignore
      }
      resolve(result);
    };
    const timer = setTimeout(
      () => finish({ url, rttMs: null, connected: false, error: "connection timed out" }),
      timeoutMs,
    );
    try {
      ws = new WebSocket(url);
    } catch (error) {
      finish({
        url,
        rttMs: null,
        connected: false,
        error: error instanceof Error ? error.message : "invalid URL",
      });
      return;
    }
    ws.onopen = () => {
      const sendTime = performance.now();
      try {
        ws.send(JSON.stringify(["REQ", `probe-${uid("p")}`, { kinds: [0], limit: 0 }]));
      } catch {
        // ignore
      }
      ws.onmessage = () => {
        finish({
          url,
          rttMs: Math.round(performance.now() - sendTime),
          connected: true,
          error: null,
        });
      };
      // If no relay response arrives, still treat as connected with handshake RTT.
      setTimeout(() => {
        finish({
          url,
          rttMs: Math.round(performance.now() - started),
          connected: true,
          error: null,
        });
      }, 1500);
    };
    ws.onerror = () => finish({ url, rttMs: null, connected: false, error: "connection failed" });
    ws.onclose = () => {
      if (!settled) finish({ url, rttMs: null, connected: false, error: "connection closed" });
    };
  });
}

export interface SubscribeOptions {
  relays: string[];
  onEvent: (event: NostrEventLike) => void;
  onRelayEvent?: (url: string, event: NostrEventLike) => void;
  onClose?: () => void;
}

export class NostrPoolClient {
  private pool: SimplePool | null = null;
  private closers: Array<{ close: () => void }> = [];

  private ensurePool(): SimplePool {
    if (!this.pool) this.pool = new SimplePool({ enablePing: true, enableReconnect: true });
    return this.pool;
  }

  subscribe(filters: Array<Record<string, unknown>>, options: SubscribeOptions): () => void {
    if (options.relays.length === 0) return () => {};
    const pool = this.ensurePool();
    const closer = pool.subscribeMany(
      options.relays,
      filters as never,
      {
        onevent: (event: NostrEventLike) => {
          if (event && typeof event.id === "string" && !verifyEvent(event as never)) return;
          options.onEvent(event);
        },
        oneose: () => {
          // keep stream open
        },
        onclose: () => options.onClose?.(),
      } as never,
    );
    this.closers.push(closer as unknown as { close: () => void });
    return () => {
      try {
        closer.close();
      } catch {
        // ignore
      }
      this.closers = this.closers.filter((c) => c !== (closer as unknown as { close: () => void }));
    };
  }

  async publish(relays: string[], event: NostrEventLike): Promise<void> {
    if (relays.length === 0) return;
    const pool = this.ensurePool();
    await Promise.any(pool.publish(relays, event as never));
  }

  close(): void {
    for (const c of this.closers) {
      try {
        c.close();
      } catch {
        // ignore
      }
    }
    this.closers = [];
    this.pool?.close([]);
    this.pool = null;
  }
}

export async function signEventWithNip07(event: {
  kind: number;
  created_at: number;
  tags: string[][];
  content: string;
}): Promise<NostrEventLike> {
  const signer = getNip07();
  if (!signer) throw new Error("NIP-07 signer not available");
  return signer.signEvent(event);
}

export async function signEventWithSecret(
  event: {
    kind: number;
    created_at: number;
    tags: string[][];
    content: string;
  },
  secretKey: Uint8Array,
): Promise<NostrEventLike> {
  return finalizeEvent(event, secretKey) as unknown as NostrEventLike;
}

export async function decryptNip44(
  peerPubkey: string,
  ciphertext: string,
  secretKey: Uint8Array,
): Promise<string> {
  const conversationKey = nip44.v2.utils.getConversationKey(secretKey, peerPubkey);
  return nip44.v2.decrypt(ciphertext, conversationKey);
}

export async function encryptNip44(
  peerPubkey: string,
  plaintext: string,
  secretKey: Uint8Array,
): Promise<string> {
  const conversationKey = nip44.v2.utils.getConversationKey(secretKey, peerPubkey);
  return nip44.v2.encrypt(plaintext, conversationKey);
}

export { nip19 };
