import type { JobRecord, ServiceType } from "$lib/types";

export * from "./service-params";

export const TASK_PREFILL_STORAGE_KEY = "bitos.tasks.prefill";

export interface TaskPrefill {
  service?: string;
  node?: string;
  /** Targeted provider secp256k1 pubkey (hex) for E2EE/targeted requests. */
  providerPubkey?: string;
  providerName?: string;
}

export type JobFilter = "all" | "active" | "settled" | "failed";
export type BadgeTone = "default" | "ok" | "warn" | "err" | "accent" | "info" | "muted";

export const JOB_SERVICE_OPTIONS: Array<{ value: ServiceType; label: string; hint: string }> = [
  {
    value: "general-compute",
    label: "General compute",
    hint: "Batch / Swarm compute jobs (kind:5000 / 5050)",
  },
  { value: "llm-inference", label: "LLM inference", hint: "Prompt completions and summarization" },
  {
    value: "embedding",
    label: "Embeddings",
    hint: "Text embeddings — pooling mean/last_token, optional L2 normalize",
  },
  { value: "image-gen", label: "Image generation", hint: "Diffusion jobs delivered via Blossom" },
  {
    value: "file-transform",
    label: "File transform",
    hint: "Convert and chunk documents from Blossom (txt/md/json/csv → jsonl/json)",
  },
  { value: "ocr", label: "OCR", hint: "Recognize Lao/Thai/English text from a Blossom image" },
  {
    value: "transcribe",
    label: "Audio transcription",
    hint: "Transcribe Blossom audio to SRT, text, or JSON",
  },
  {
    value: "scrape",
    label: "Web scrape",
    hint: "SSRF-guarded page fetch to clean Markdown or JSON",
  },
  { value: "iot-sensor", label: "IoT sensor query", hint: "Edge sensor reads and aggregations" },
  { value: "data-relay", label: "Data relay", hint: "Event relay and telemetry forwarding" },
];

export const TERMINAL_STATUSES: JobRecord["status"][] = [
  "settled",
  "failed",
  "refunded",
  "cancelled",
];

export function readTaskPrefill(): TaskPrefill | null {
  if (typeof sessionStorage === "undefined") return null;
  try {
    const raw = sessionStorage.getItem(TASK_PREFILL_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<TaskPrefill>;
    if (!parsed || typeof parsed !== "object") return null;
    const service = typeof parsed.service === "string" ? parsed.service : undefined;
    const node = typeof parsed.node === "string" ? parsed.node : undefined;
    const providerPubkey =
      typeof parsed.providerPubkey === "string" ? parsed.providerPubkey : undefined;
    const providerName = typeof parsed.providerName === "string" ? parsed.providerName : undefined;
    if (!service && !node && !providerPubkey) return null;
    return { service, node, providerPubkey, providerName };
  } catch {
    return null;
  }
}

export function clearTaskPrefill(): void {
  if (typeof sessionStorage === "undefined") return;
  try {
    sessionStorage.removeItem(TASK_PREFILL_STORAGE_KEY);
  } catch {
    // storage may be unavailable in private mode
  }
}

export function isValidService(value: string): value is ServiceType {
  return JOB_SERVICE_OPTIONS.some((option) => option.value === value);
}

export function serviceLabel(service: string): string {
  return JOB_SERVICE_OPTIONS.find((option) => option.value === service)?.label ?? service;
}

export function jobStatusLabel(status: JobRecord["status"]): string {
  switch (status) {
    case "submitted":
      return "Submitted";
    case "claimed":
      return "Claimed";
    case "running":
      return "Running";
    case "verifying":
      return "Verifying";
    case "verified":
      return "Verified";
    case "settled":
      return "Settled";
    case "failed":
      return "Failed";
    case "refunded":
      return "Refunded";
    case "cancelled":
      return "Cancelled";
    default:
      return status;
  }
}

export function jobStatusTone(status: JobRecord["status"]): BadgeTone {
  switch (status) {
    case "submitted":
      return "info";
    case "claimed":
      return "accent";
    case "running":
      return "accent";
    case "verifying":
      return "warn";
    case "verified":
      return "ok";
    case "settled":
      return "ok";
    case "failed":
      return "err";
    case "refunded":
      return "warn";
    case "cancelled":
      return "muted";
    default:
      return "default";
  }
}

export function jobStatusDot(
  status: JobRecord["status"],
): "online" | "busy" | "warn" | "paused" | "offline" | "error" | "connecting" {
  switch (status) {
    case "submitted":
      return "connecting";
    case "claimed":
      return "connecting";
    case "running":
      return "busy";
    case "verifying":
      return "warn";
    case "verified":
      return "online";
    case "settled":
      return "online";
    case "failed":
      return "error";
    case "refunded":
      return "warn";
    case "cancelled":
      return "offline";
    default:
      return "offline";
  }
}

export function isTerminalStatus(status: JobRecord["status"]): boolean {
  return TERMINAL_STATUSES.includes(status);
}

export function isActiveJob(job: JobRecord): boolean {
  return !isTerminalStatus(job.status);
}

export function isFailedJob(job: JobRecord): boolean {
  return job.status === "failed" || job.status === "refunded" || job.status === "cancelled";
}

export function isSettledJob(job: JobRecord): boolean {
  return job.status === "settled" || job.status === "verified";
}

export function filterJobs(list: JobRecord[], filter: JobFilter): JobRecord[] {
  if (filter === "active") return list.filter(isActiveJob);
  if (filter === "settled") return list.filter(isSettledJob);
  if (filter === "failed") return list.filter(isFailedJob);
  return list;
}

export function jobModeLabel(job: JobRecord): string {
  if (job.bidSats === 0) return "Free";
  if (job.split) return "Swarm · split";
  return "Single provider";
}

export function jobModeTone(job: JobRecord): BadgeTone {
  if (job.bidSats === 0) return "accent";
  if (job.split) return "info";
  return "default";
}

export function feedbackSteps(
  job: JobRecord,
): Array<{ label: string; at: number; detail?: string }> {
  const filtered = job.steps.filter(
    (step) =>
      !/^(Request published|Swarm request submitted|Request submitted|Request published \(kind:5\d+\))/i.test(
        step.label,
      ),
  );
  return filtered.length > 0 ? filtered : job.steps;
}

export interface JobStats {
  active: number;
  verified: number;
  settledSats: number;
  lockedSats: number;
  swarmChunksVerified: number;
  totalChunks: number;
}

export function computeJobStats(list: JobRecord[]): JobStats {
  let active = 0;
  let verified = 0;
  let settledSats = 0;
  let lockedSats = 0;
  let swarmChunksVerified = 0;
  let totalChunks = 0;
  for (const job of list) {
    if (isActiveJob(job)) {
      active += 1;
      lockedSats += job.bidSats;
    }
    if (job.status === "verified" || job.status === "settled") verified += 1;
    if (job.status === "settled") settledSats += job.bidSats;
    if (job.split) {
      totalChunks += job.chunksTotal;
      swarmChunksVerified += Math.min(job.chunksVerified, job.chunksTotal);
    }
  }
  return { active, verified, settledSats, lockedSats, swarmChunksVerified, totalChunks };
}

export function chunkStatusTone(status: "pending" | "running" | "verified" | "failed"): BadgeTone {
  if (status === "verified") return "ok";
  if (status === "failed") return "err";
  if (status === "running") return "accent";
  return "muted";
}

export function estimatePayloadBytes(payload: string): number {
  return new TextEncoder().encode(payload).length;
}
