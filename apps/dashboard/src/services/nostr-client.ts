import type {
  HardwareKind,
  HubItem,
  JobRecord,
  NodeListing,
  NodeMode,
  NostrEventLike,
  ServiceType,
} from "$lib/types";
import { isValidHexPubkey, shortKey, uid } from "$lib/utils";
import { SimplePool, finalizeEvent, nip19, nip44, verifyEvent } from "nostr-tools";

export const KIND_SERVICE_ANNOUNCEMENT = 31990;
export const KIND_HUB_MANIFEST = 31995;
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

export function normalizeService(raw: string | undefined, fallbackTags: string[]): ServiceType {
  const value = (raw ?? "").trim().toLowerCase();
  if (!value) {
    const joined = fallbackTags.join(" ");
    if (joined.includes("iot") || joined.includes("sensor")) return "iot-sensor";
    if (joined.includes("ocr") || joined.includes("optical")) return "ocr";
    if (
      joined.includes("transcribe") ||
      joined.includes("audio") ||
      joined.includes("asr") ||
      joined.includes("speech")
    ) {
      return "transcribe";
    }
    if (joined.includes("scrape") || joined.includes("crawl")) return "scrape";
    if (joined.includes("embedding") || joined.includes("embed")) return "embedding";
    if (joined.includes("file-transform") || joined.includes("transform")) return "file-transform";
    if (joined.includes("image") || joined.includes("diffusion")) return "image-gen";
    if (joined.includes("relay")) return "data-relay";
    return "llm-inference";
  }
  const aliases: Record<string, ServiceType> = {
    llm: "llm-inference",
    inference: "llm-inference",
    "ai-inference": "llm-inference",
    "llm-inference": "llm-inference",
    "text-generation": "llm-inference",
    image: "image-gen",
    "image-gen": "image-gen",
    imagegen: "image-gen",
    "image-generation": "image-gen",
    diffusion: "image-gen",
    iot: "iot-sensor",
    sensor: "iot-sensor",
    "iot-query": "iot-sensor",
    "iot-sensor": "iot-sensor",
    relay: "data-relay",
    "data-relay": "data-relay",
    compute: "general-compute",
    general: "general-compute",
    swarm: "general-compute",
    "general-compute": "general-compute",
    embed: "embedding",
    embedding: "embedding",
    embeddings: "embedding",
    "embedding-service": "embedding",
    "text-embedding": "embedding",
    "vector-embedding": "embedding",
    "file-transform": "file-transform",
    filetransform: "file-transform",
    file_transform: "file-transform",
    "dataset-transform": "file-transform",
    dataset_transform: "file-transform",
    "document-transform": "file-transform",
    transform: "file-transform",
    ocr: "ocr",
    "ocr-text": "ocr",
    ocr_text: "ocr",
    "text-recognition": "ocr",
    transcribe: "transcribe",
    transcription: "transcribe",
    asr: "transcribe",
    whisper: "transcribe",
    "speech-to-text": "transcribe",
    speech_to_text: "transcribe",
    "audio-transcribe": "transcribe",
    audio_transcribe: "transcribe",
    scrape: "scrape",
    scraper: "scrape",
    webscrape: "scrape",
    "web-scrape": "scrape",
    web_scrape: "scrape",
  };
  return aliases[value] ?? aliases[value.replace(/_/g, "-")] ?? value;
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
  const pricing = content.pricing as Record<string, unknown> | undefined;
  const pricingMsats =
    pricing && typeof pricing.amount_msats === "number" ? pricing.amount_msats : undefined;
  if (pricingMsats !== undefined) return Math.max(0, Math.round(pricingMsats / 1000));
  const candidate = raw ?? content.price ?? content.price_sats ?? content.priceSats;
  if (typeof candidate === "number" && Number.isFinite(candidate)) return Math.max(0, candidate);
  if (typeof candidate === "string") {
    const num = Number(candidate.replace(/[^0-9.]/g, ""));
    if (Number.isFinite(num)) return Math.max(0, num);
  }
  return 0;
}

/** Parse a `pricing` tag formatted as `<amount_msats>:<unit>` (BitOS node announcements). */
function parsePricingTag(raw: string | undefined): { msats: number; unit: string } | null {
  if (!raw) return null;
  const [amount, unit] = raw.split(":");
  const msats = Number(amount);
  if (!Number.isFinite(msats)) return null;
  return { msats: Math.max(0, msats), unit: (unit ?? "").trim() };
}

/** Validate an advertised NIP-44 peer key (64 hex chars); null when absent/invalid. */
function parseAdvertisedX25519(value: unknown): string | null {
  return typeof value === "string" && /^[0-9a-f]{64}$/i.test(value.trim())
    ? value.trim().toLowerCase()
    : null;
}

/** Parse a NIP-90 / 31990 kind:31990 service & node capability event into a NodeListing. */
export function parseServiceEvent(event: NostrEventLike): NodeListing {
  const content = safeJson(event.content);
  const tags = tagValues(event, "t").map((t) => t.toLowerCase());
  const serviceTypes = Array.isArray(content.service_types)
    ? (content.service_types as unknown[]).map(String)
    : [];
  const service = normalizeService(
    tagValue(event, "service") ?? serviceTypes[0] ?? (content.service as string | undefined),
    tags,
  );
  const pricingTag = parsePricingTag(tagValue(event, "pricing"));
  const priceSats =
    pricingTag !== null && pricingTag.unit !== "free"
      ? Math.max(0, Math.round(pricingTag.msats / 1000))
      : parsePriceSats(tagValue(event, "price"), content);
  const mode = normalizeMode(tagValue(event, "mode"), content, priceSats);
  const hardware = normalizeHardware(
    tagValue(event, "hardware") ?? (content.hardware_class as string | undefined),
    content,
  );
  const models =
    tagValues(event, "model").length > 0
      ? tagValues(event, "model")
      : Array.isArray(content.models)
        ? (content.models as unknown[]).map(String)
        : tagValue(event, "m")
          ? [tagValue(event, "m") as string]
          : [];
  const quantTags = [...tagValues(event, "quantization"), ...tagValues(event, "quant")];
  const quantizations =
    quantTags.length > 0
      ? quantTags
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
  const unit =
    tagValue(event, "unit") ??
    pricingTag?.unit ??
    (content.unit as string | undefined) ??
    "per-request";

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
    unit,
    latencyMs: Number.isFinite(latencyMs) ? latencyMs : null,
    reliabilityBps,
    status,
    region: (content.region as string | undefined) ?? tagValue(event, "region"),
    ramMb: typeof content.ram_mb === "number" && content.ram_mb > 0 ? content.ram_mb : null,
    vramMb: typeof content.vram_mb === "number" && content.vram_mb > 0 ? content.vram_mb : null,
    x25519Pubkey:
      parseAdvertisedX25519(content.x25519_pubkey_hex) ??
      parseAdvertisedX25519(tagValue(event, "x25519")),
    source: "nostr",
    eventId: event.id,
    updatedAt: event.created_at * 1000,
    raw: event,
  };
}

/** Parse a `kind: 31995` Hub manifest into a validated [`HubItem`] (ADR-004 / ADR-006). */
export function parseHubManifestEvent(event: NostrEventLike): HubItem | null {
  if (event.kind !== KIND_HUB_MANIFEST) return null;
  const content = safeJson(event.content);
  const rawKind = String(content.kind ?? "").toLowerCase();
  const type: HubItem["type"] | null =
    rawKind === "dataset"
      ? "dataset"
      : rawKind === "lora_adapter"
        ? "lora"
        : rawKind === "model"
          ? "model"
          : null;
  if (!type) return null;
  const id = typeof content.id === "string" ? content.id.trim() : "";
  const license = typeof content.license === "string" ? content.license.trim() : "";
  if (!id || !license) return null;

  const files = Array.isArray(content.files)
    ? (content.files as Array<Record<string, unknown>>)
    : [];
  const validFiles = files.filter(
    (file) => typeof file.sha256 === "string" && /^[0-9a-f]{64}$/i.test(file.sha256),
  );
  if (validFiles.length === 0) return null;

  const sha256 = String(validFiles[0].sha256);
  const sizeBytes = validFiles.reduce((sum, file) => {
    const size = Number(file.size_bytes);
    return sum + (Number.isFinite(size) && size > 0 ? size : 0);
  }, 0);
  const mirrors = [
    ...new Set(
      validFiles.flatMap((file) =>
        Array.isArray(file.mirrors) ? file.mirrors.map(String).filter(Boolean) : [],
      ),
    ),
  ];
  const version = typeof content.version === "string" ? content.version : "";
  const languages = Array.isArray(content.languages) ? content.languages.map(String) : [];
  const manifestTags = Array.isArray(content.tags) ? content.tags.map(String) : [];
  const provenance = typeof content.provenance === "string" ? content.provenance.trim() : "";
  const description =
    [version ? `v${version}` : "", languages.length > 0 ? languages.join("/") : "", provenance]
      .filter(Boolean)
      .join(" · ") || `${type} artifact`;
  const updatedAt =
    Number(content.updated_at) > 0 ? Number(content.updated_at) * 1000 : event.created_at * 1000;

  return {
    id,
    type,
    name: id.split("/").pop() || id,
    description,
    license,
    sha256,
    sizeBytes,
    tags: [...new Set([...manifestTags, ...languages])],
    mirrors,
    author:
      (typeof content.publisher_pubkey === "string" && content.publisher_pubkey) || event.pubkey,
    updatedAt,
  };
}

/** Bid tag `[bid, amount, unit]`: Rust publishers send msats; legacy clients send sats. */
function parseBidSats(event: NostrEventLike, content: Record<string, unknown>): number {
  const bidTag = event.tags.find((t) => t[0] === "bid");
  if (bidTag) {
    const amount = Number(bidTag[1]);
    if (Number.isFinite(amount)) {
      const unit = (bidTag[2] ?? "").trim().toLowerCase();
      if (unit === "msats" || unit === "msat") return Math.max(0, Math.round(amount / 1000));
      return Math.max(0, amount);
    }
  }
  const raw = content.bid_msats ?? content.bid ?? content.bid_sats ?? 0;
  const value = Number(raw) || 0;
  if (content.bid_msats !== undefined) return Math.max(0, Math.round(value / 1000));
  return Math.max(0, value);
}

function isEncryptedEvent(event: NostrEventLike): boolean {
  const value = tagValue(event, "encrypted");
  return value !== undefined && value !== "" && value.toLowerCase() !== "false";
}

export function parseJobRequestEvent(event: NostrEventLike): JobRecord | null {
  if (event.kind !== KIND_JOB_REQUEST && event.kind !== KIND_JOB_REQUEST_PARAM) return null;
  const content = safeJson(event.content);
  const service = normalizeService(
    tagValue(event, "service") ?? (content.service as string | undefined),
    [],
  );
  const bidSats = parseBidSats(event, content);
  const splitRaw = tagValue(event, "split") ?? content.split ?? false;
  const split = splitRaw === true || splitRaw === "true" || splitRaw === "1";
  const e2ee = isEncryptedEvent(event) || Boolean(content.encrypted);
  // Rust publishers carry the prompt in the `i` input tag (ciphertext when encrypted).
  const inputTag = tagValue(event, "i");
  const prompt =
    typeof content.prompt === "string"
      ? content.prompt
      : typeof content.input === "string"
        ? content.input
        : !e2ee && inputTag !== undefined
          ? inputTag
          : e2ee
            ? undefined
            : typeof event.content === "string" && event.content.trim() !== ""
              ? event.content
              : undefined;
  const payloadBytes =
    new TextEncoder().encode(event.content).length +
    (inputTag !== undefined ? new TextEncoder().encode(inputTag).length : 0);
  const createdAt = event.created_at * 1000;
  const pTag = tagValue(event, "p");
  const providerPubkey = pTag && isValidHexPubkey(pTag) ? pTag.trim().toLowerCase() : null;
  return {
    id: event.id,
    service,
    requester: event.pubkey,
    worker: null,
    bidSats,
    status: "submitted",
    split,
    payloadBytes,
    createdAt,
    updatedAt: createdAt,
    progress: 0,
    chunksTotal: split ? Number(tagValue(event, "chunks") ?? content.chunks ?? 0) || 1 : 1,
    chunksVerified: 0,
    prompt,
    providerPubkey,
    steps: [{ label: "Request published", at: createdAt }],
    e2ee,
  };
}

export interface FeedbackUpdate {
  jobId: string;
  worker: string;
  status: JobRecord["status"];
  progress: number;
  message: string;
  /** Plaintext partial output carried in the event content (snapshot, not a delta). */
  content: string;
  encrypted: boolean;
  /** Raw NIP-44 ciphertext when `encrypted` (decrypt with the signer's nip44). */
  ciphertext: string;
  at: number;
}

export function parseFeedbackEvent(event: NostrEventLike): FeedbackUpdate | null {
  if (event.kind !== KIND_JOB_FEEDBACK) return null;
  const content = safeJson(event.content);
  const jobId = tagValue(event, "e") ?? (content.job_id as string | undefined) ?? "";
  if (!jobId) return null;
  const statusRaw = String(tagValue(event, "status") ?? content.status ?? "running").toLowerCase();
  // Rust workers send `processing` / `partial` / `error`; dashboards send job statuses.
  const statusMap: Record<string, JobRecord["status"]> = {
    submitted: "submitted",
    claimed: "claimed",
    running: "running",
    processing: "running",
    partial: "running",
    working: "running",
    verifying: "verifying",
    verify: "verifying",
    verified: "verified",
    done: "verified",
    complete: "verified",
    completed: "verified",
    settled: "settled",
    error: "failed",
    failed: "failed",
    refunded: "refunded",
    cancelled: "cancelled",
    canceled: "cancelled",
  };
  const status = statusMap[statusRaw] ?? "running";
  const encrypted = isEncryptedEvent(event);
  const rawContent = typeof event.content === "string" ? event.content : "";
  const partial =
    typeof content.partial_content === "string"
      ? content.partial_content
      : typeof content.content === "string"
        ? content.content
        : encrypted
          ? ""
          : rawContent.startsWith("{")
            ? ""
            : rawContent;
  const message =
    typeof content.message === "string"
      ? content.message
      : partial
        ? partial
        : String(tagValue(event, "status") ?? content.status ?? "");
  return {
    jobId,
    worker: event.pubkey,
    status,
    progress: Math.max(
      0,
      Math.min(1, Number(content.progress ?? tagValue(event, "progress") ?? 0)),
    ),
    message,
    content: encrypted ? "" : partial,
    encrypted,
    ciphertext: encrypted ? rawContent : "",
    at: event.created_at * 1000,
  };
}

function safeArtifactUrl(raw: unknown): string | null {
  if (typeof raw !== "string") return null;
  const value = raw.trim();
  if (!value) return null;
  if (/^https?:\/\//i.test(value)) {
    try {
      const url = new URL(value);
      return url.protocol === "http:" || url.protocol === "https:" ? url.toString() : null;
    } catch {
      return null;
    }
  }
  if (value.startsWith("/") && !value.startsWith("//")) return value;
  return null;
}

export interface ParsedResultArtifact {
  sha256: string;
  mimeType: string;
  url: string | null;
}

export function parseResultEvent(event: NostrEventLike): {
  jobId: string;
  worker: string;
  output: string;
  encrypted: boolean;
  /** Raw NIP-44 ciphertext when `encrypted` (decrypt with the signer's nip44). */
  ciphertext: string;
  status: JobRecord["status"];
  at: number;
  /** Blossom output artifact reference (`x` SHA-256, `m` MIME, optional URL). */
  artifact: ParsedResultArtifact | null;
  mimeType: string | null;
  outputSha256: string | null;
} | null {
  if (event.kind !== KIND_JOB_RESULT && event.kind !== KIND_JOB_RESULT_PARAM) return null;
  const jobId = tagValue(event, "e") ?? "";
  if (!jobId) return null;
  const content = safeJson(event.content);
  const encrypted = isEncryptedEvent(event);
  const output = encrypted
    ? ""
    : typeof content.output === "string"
      ? content.output
      : typeof content.result === "string"
        ? content.result
        : event.content;
  const shaRaw = tagValue(event, "x") ?? (typeof content.sha256 === "string" ? content.sha256 : "");
  const sha = /^[0-9a-f]{64}$/i.test(shaRaw.trim()) ? shaRaw.trim().toLowerCase() : null;
  const mimeRaw =
    tagValue(event, "m") ??
    (typeof content.mime_type === "string"
      ? content.mime_type
      : typeof content.mimeType === "string"
        ? content.mimeType
        : typeof content.type === "string"
          ? content.type
          : "");
  const mimeType = mimeRaw.trim() || null;
  const url =
    safeArtifactUrl(tagValue(event, "url")) ??
    safeArtifactUrl(tagValue(event, "blossom")) ??
    safeArtifactUrl(tagValue(event, "artifact")) ??
    safeArtifactUrl(tagValue(event, "u")) ??
    safeArtifactUrl(content.url) ??
    safeArtifactUrl(content.blossom_url) ??
    safeArtifactUrl(content.artifact_url);
  const artifact: ParsedResultArtifact | null = sha
    ? { sha256: sha, mimeType: mimeType ?? "application/octet-stream", url }
    : null;
  return {
    jobId,
    worker: event.pubkey,
    output,
    encrypted,
    ciphertext: encrypted ? event.content : "",
    status: event.kind === KIND_JOB_RESULT_PARAM ? "verified" : "settled",
    at: event.created_at * 1000,
    artifact,
    mimeType,
    outputSha256: sha,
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

export interface NostrPoolHooks {
  /** Fired once per relay that delivered an event (before cross-relay dedupe). */
  onRelayEvent?: (url: string, eventId: string) => void;
  onRelayConnect?: (url: string) => void;
  onRelayDisconnect?: (url: string, reason?: string) => void;
}

export interface SubscribeOptions {
  relays: string[];
  onEvent: (event: NostrEventLike) => void;
  onRelayEvent?: (url: string, eventId: string) => void;
  onClose?: (reasons: Array<{ url: string; reason: string }>) => void;
}

export class NostrPoolClient {
  private pool: SimplePool | null = null;
  private closers: Array<{ close: () => void }> = [];
  private hooks: NostrPoolHooks;

  constructor(hooks: NostrPoolHooks = {}) {
    this.hooks = hooks;
  }

  /** Merge runtime hooks (e.g. relay-store callbacks) into the shared client. */
  setHooks(hooks: NostrPoolHooks): void {
    this.hooks = { ...this.hooks, ...hooks };
  }

  private ensurePool(): SimplePool {
    if (!this.pool) {
      const pool = new SimplePool({ enablePing: true, enableReconnect: true });
      // Connection hooks are public pool fields at runtime; the constructor type is narrower.
      pool.onRelayConnectionSuccess = (url: string) => this.hooks.onRelayConnect?.(url);
      pool.onRelayConnectionFailure = (url: string) =>
        this.hooks.onRelayDisconnect?.(url, "connection failed");
      this.pool = pool;
    }
    return this.pool;
  }

  /** Live connection state for every relay the pool has opened. */
  connectionStatus(): Map<string, boolean> {
    return this.pool?.listConnectionStatus() ?? new Map<string, boolean>();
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
        receivedEvent: (relay: { url?: string }, eventId: string) => {
          const url = relay?.url;
          if (!url) return;
          this.hooks.onRelayEvent?.(url, eventId);
          options.onRelayEvent?.(url, eventId);
        },
        oneose: () => {
          // keep stream open
        },
        onclose: (reasons: Array<{ url: string; reason: string }>) => {
          for (const { url, reason } of reasons) {
            if (!url || /closed by us/i.test(reason)) continue;
            this.hooks.onRelayDisconnect?.(url, reason || undefined);
          }
          options.onClose?.(reasons);
        },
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
    this.pool?.destroy();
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

/** Decrypt a NIP-44 payload from `peerPubkey` using the NIP-07 signer's nip44. */
export async function decryptNip44WithNip07(
  peerPubkey: string,
  ciphertext: string,
): Promise<string> {
  const signer = getNip07();
  if (!signer?.nip44?.decrypt) {
    throw new Error("NIP-07 signer cannot decrypt NIP-44 payloads (nip44.decrypt unavailable).");
  }
  return signer.nip44.decrypt(peerPubkey, ciphertext);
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

/** Shared pool used by App subscriptions and one-shot services (e.g. DVM chat). */
export const sharedNostrPoolClient = new NostrPoolClient();
