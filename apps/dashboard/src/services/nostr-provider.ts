import type { JobRecord, NostrEventLike, ServiceType } from "$lib/types";
import { isValidHexPubkey } from "$lib/utils";
import type { UnsignedNostrEvent } from "$services/nostr-auth";
import {
  KIND_HUB_MANIFEST,
  KIND_JOB_FEEDBACK,
  KIND_JOB_RESULT,
  KIND_JOB_RESULT_PARAM,
  KIND_SERVICE_ANNOUNCEMENT,
  sharedNostrPoolClient,
} from "$services/nostr-client";

export interface FeedbackTemplateInput {
  jobId: string;
  requesterPubkey?: string | null;
  status: "claimed" | "processing" | "partial" | "error" | "success";
  progress?: number;
  message?: string;
  encrypted?: boolean;
  /** Ciphertext when `encrypted` is true; otherwise plaintext message/JSON. */
  content?: string;
  createdAt?: number;
}

export interface ResultTemplateInput {
  jobId: string;
  requesterPubkey?: string | null;
  split?: boolean;
  output: string;
  encrypted?: boolean;
  createdAt?: number;
}

export interface ServiceAnnouncementInput {
  /** Stable `d` tag identifier for this node (defaults to slugified name). */
  id?: string;
  name: string;
  service: ServiceType;
  mode: "paid" | "free" | "pool";
  hardware: string;
  models?: string[];
  quantizations?: string[];
  priceSats?: number;
  unit?: string;
  status?: "online" | "busy" | "idle_only" | "paused" | "offline";
  region?: string;
  ramMb?: number | null;
  vramMb?: number | null;
  createdAt?: number;
}

export function slugifyNodeId(raw: string): string {
  const slug = raw
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return slug || `node-${Date.now().toString(36)}`;
}

/** Build a NIP-90 `kind:7000` job feedback event template. */
export function buildJobFeedbackTemplate(input: FeedbackTemplateInput): UnsignedNostrEvent {
  const tags: string[][] = [
    ["e", input.jobId],
    ["status", input.status],
  ];
  if (input.requesterPubkey && isValidHexPubkey(input.requesterPubkey)) {
    tags.push(["p", input.requesterPubkey.trim().toLowerCase()]);
  }
  if (typeof input.progress === "number" && Number.isFinite(input.progress)) {
    tags.push(["progress", String(Math.max(0, Math.min(1, input.progress)))]);
  }
  if (input.encrypted) {
    tags.push(["encrypted", "nip44"]);
  }
  const content =
    input.encrypted && input.content !== undefined
      ? input.content
      : (input.content ??
        JSON.stringify({
          job_id: input.jobId,
          status: input.status,
          ...(typeof input.progress === "number" ? { progress: input.progress } : {}),
          ...(input.message ? { message: input.message } : {}),
        }));
  return {
    kind: KIND_JOB_FEEDBACK,
    created_at: input.createdAt ?? Math.floor(Date.now() / 1000),
    tags,
    content,
  };
}

/** Build a NIP-90 `kind:6000` / `6050` job result event template. */
export function buildJobResultTemplate(input: ResultTemplateInput): UnsignedNostrEvent {
  const tags: string[][] = [["e", input.jobId]];
  if (input.requesterPubkey && isValidHexPubkey(input.requesterPubkey)) {
    tags.push(["p", input.requesterPubkey.trim().toLowerCase()]);
  }
  if (input.encrypted) {
    tags.push(["encrypted", "nip44"]);
  }
  const content = input.encrypted
    ? input.output
    : JSON.stringify({ output: input.output, job_id: input.jobId });
  return {
    kind: input.split ? KIND_JOB_RESULT_PARAM : KIND_JOB_RESULT,
    created_at: input.createdAt ?? Math.floor(Date.now() / 1000),
    tags,
    content,
  };
}

/** Build a NIP-09 `kind:5` cancellation / deletion event for a relay job. */
export function buildJobCancelTemplate(
  eventId: string,
  reason = "Cancelled by requester",
  createdAt = Math.floor(Date.now() / 1000),
): UnsignedNostrEvent {
  return {
    kind: 5,
    created_at: createdAt,
    tags: [["e", eventId]],
    content: reason,
  };
}

/** Build a `kind:31990` service & node capability announcement template. */
export function buildServiceAnnouncementTemplate(
  input: ServiceAnnouncementInput,
): UnsignedNostrEvent {
  const d = input.id?.trim() || slugifyNodeId(input.name);
  const priceMsats =
    input.mode === "paid" ? Math.max(0, Math.round((input.priceSats ?? 0) * 1000)) : 0;
  const unit = input.mode === "free" ? "free" : input.unit?.trim() || "per-1k-tokens";
  const status = input.status ?? "online";
  const models = (input.models ?? []).map((m) => m.trim()).filter(Boolean);
  const quantizations = (input.quantizations ?? []).map((q) => q.trim()).filter(Boolean);

  const tags: string[][] = [
    ["d", d],
    ["name", input.name.trim()],
    ["service", input.service],
    ["mode", input.mode],
    ["hardware", input.hardware],
    ["pricing", `${priceMsats}:${unit}`],
    ["unit", unit],
    ["status", status],
  ];
  for (const model of models) tags.push(["model", model]);
  for (const quant of quantizations) tags.push(["quantization", quant]);
  if (input.region?.trim()) tags.push(["region", input.region.trim()]);

  const content = JSON.stringify({
    name: input.name.trim(),
    service: input.service,
    service_types: [input.service],
    mode: input.mode,
    hardware: input.hardware,
    hardware_class: input.hardware,
    models,
    quantizations,
    pricing: { amount_msats: priceMsats, unit },
    unit,
    status,
    ...(input.region?.trim() ? { region: input.region.trim() } : {}),
    ...(typeof input.ramMb === "number" && input.ramMb > 0 ? { ram_mb: input.ramMb } : {}),
    ...(typeof input.vramMb === "number" && input.vramMb > 0 ? { vram_mb: input.vramMb } : {}),
  });

  return {
    kind: KIND_SERVICE_ANNOUNCEMENT,
    created_at: input.createdAt ?? Math.floor(Date.now() / 1000),
    tags,
    content,
  };
}

function assertRelays(relays: readonly string[]): string[] {
  const unique = [...new Set(relays.map((r) => r.trim()).filter(Boolean))];
  if (unique.length === 0) {
    throw new Error("No writable Nostr relays configured. Add a relay in Monitor → Relays first.");
  }
  return unique;
}

/** Sign and publish a `kind:7000` job feedback event. */
export async function publishJobFeedback(input: {
  feedback: FeedbackTemplateInput;
  relays: readonly string[];
  signEvent: (event: UnsignedNostrEvent) => Promise<NostrEventLike>;
}): Promise<NostrEventLike> {
  const relays = assertRelays(input.relays);
  const signed = await input.signEvent(buildJobFeedbackTemplate(input.feedback));
  await sharedNostrPoolClient.publish(relays, signed);
  return signed;
}

/** Sign and publish a `kind:6000` / `6050` job result event (encrypting if E2EE). */
export async function publishJobResult(input: {
  job: Pick<JobRecord, "id" | "nostrEventId" | "requester" | "split" | "e2ee">;
  output: string;
  relays: readonly string[];
  signEvent: (event: UnsignedNostrEvent) => Promise<NostrEventLike>;
  nip44Encrypt?: (peerPubkey: string, plaintext: string) => Promise<string>;
}): Promise<NostrEventLike> {
  const relays = assertRelays(input.relays);
  const targetEventId = input.job.nostrEventId ?? input.job.id;
  let payload = input.output;
  let encrypted = false;

  if (input.job.e2ee) {
    if (!isValidHexPubkey(input.job.requester)) {
      throw new Error("Cannot encrypt E2EE result: requester pubkey is missing or invalid.");
    }
    if (!input.nip44Encrypt) {
      throw new Error("Active signer cannot encrypt NIP-44 payloads for this E2EE job.");
    }
    payload = await input.nip44Encrypt(input.job.requester, input.output);
    encrypted = true;
  }

  const signed = await input.signEvent(
    buildJobResultTemplate({
      jobId: targetEventId,
      requesterPubkey: input.job.requester,
      split: input.job.split,
      output: payload,
      encrypted,
    }),
  );
  await sharedNostrPoolClient.publish(relays, signed);
  return signed;
}

/** Sign and publish a NIP-09 `kind:5` cancellation event for a relay job. */
export async function publishJobCancelEvent(input: {
  eventId: string;
  reason?: string;
  relays: readonly string[];
  signEvent: (event: UnsignedNostrEvent) => Promise<NostrEventLike>;
}): Promise<NostrEventLike> {
  const relays = assertRelays(input.relays);
  const signed = await input.signEvent(buildJobCancelTemplate(input.eventId, input.reason));
  await sharedNostrPoolClient.publish(relays, signed);
  return signed;
}

/** Sign and publish a `kind:31990` provider service announcement to relays. */
export async function publishServiceAnnouncement(input: {
  announcement: ServiceAnnouncementInput;
  relays: readonly string[];
  signEvent: (event: UnsignedNostrEvent) => Promise<NostrEventLike>;
}): Promise<NostrEventLike> {
  const relays = assertRelays(input.relays);
  const signed = await input.signEvent(buildServiceAnnouncementTemplate(input.announcement));
  await sharedNostrPoolClient.publish(relays, signed);
  return signed;
}

// ---------------------------------------------------------------------------
// Hub Manifest Publisher (`kind:31995`, ADR-004 / ADR-006)
// ---------------------------------------------------------------------------

export interface HubManifestInput {
  id: string;
  type: "model" | "dataset" | "lora";
  version?: string;
  license: string;
  sha256: string;
  sizeBytes?: number;
  mirrors?: string[];
  languages?: string[];
  tags?: string[];
  provenance?: string;
  publisherPubkey?: string;
  createdAt?: number;
}

/** Build a `kind:31995` Hub manifest template matching `parseHubManifestEvent`. */
export function buildHubManifestTemplate(input: HubManifestInput): UnsignedNostrEvent {
  const id = input.id.trim();
  const license = input.license.trim();
  const sha256 = input.sha256.trim().toLowerCase();
  if (!id) throw new Error("Artifact ID is required (e.g. org/model-name).");
  if (!license) throw new Error("License is required (e.g. Apache-2.0, MIT).");
  if (!/^[0-9a-f]{64}$/.test(sha256)) {
    throw new Error("Valid 64-character hex SHA-256 hash is required.");
  }

  const kindValue =
    input.type === "lora" ? "lora_adapter" : input.type === "dataset" ? "dataset" : "model";
  const mirrors = (input.mirrors ?? []).map((m) => m.trim()).filter(Boolean);
  const languages = (input.languages ?? []).map((l) => l.trim()).filter(Boolean);
  const tagsList = (input.tags ?? []).map((t) => t.trim()).filter(Boolean);
  const nowSec = input.createdAt ?? Math.floor(Date.now() / 1000);

  const eventTags: string[][] = [
    ["d", id],
    ["type", input.type],
    ["license", license],
  ];
  for (const t of tagsList) eventTags.push(["t", t]);

  const content = JSON.stringify({
    kind: kindValue,
    id,
    version: input.version?.trim() || "1.0.0",
    license,
    languages,
    tags: tagsList,
    provenance: input.provenance?.trim() || "",
    ...(input.publisherPubkey ? { publisher_pubkey: input.publisherPubkey } : {}),
    updated_at: nowSec,
    files: [
      {
        sha256,
        size_bytes: Math.max(0, Math.round(input.sizeBytes ?? 0)),
        mirrors,
      },
    ],
  });

  return {
    kind: KIND_HUB_MANIFEST,
    created_at: nowSec,
    tags: eventTags,
    content,
  };
}

/** Sign and publish a `kind:31995` Hub manifest to relays. */
export async function publishHubManifest(input: {
  manifest: HubManifestInput;
  relays: readonly string[];
  signEvent: (event: UnsignedNostrEvent) => Promise<NostrEventLike>;
}): Promise<NostrEventLike> {
  const relays = assertRelays(input.relays);
  const signed = await input.signEvent(buildHubManifestTemplate(input.manifest));
  await sharedNostrPoolClient.publish(relays, signed);
  return signed;
}
