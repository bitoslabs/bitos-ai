import type { JobRecord } from "$lib/types";
import type { AutoAcceptRule } from "$state/jobs.svelte";

export type TaskMode = "paid" | "free" | "pool";
export type ModeFilter = "all" | TaskMode;

export const SERVICE_CATALOG = [
  "llm-inference",
  "general-compute",
  "image-gen",
  "embedding",
  "file-transform",
  "ocr",
  "transcribe",
  "scrape",
  "iot-sensor",
  "data-relay",
] as const;

/** Human-readable labels shared by the Claimable Tasks filters and badges. */
export const SERVICE_LABELS: Record<string, string> = {
  "llm-inference": "LLM Inference",
  "general-compute": "General Compute",
  "image-gen": "Image Gen",
  embedding: "Embeddings",
  "file-transform": "File Transform",
  ocr: "OCR",
  transcribe: "Transcribe",
  scrape: "Web Scrape",
  "iot-sensor": "IoT Sensor",
  "data-relay": "Data Relay",
};

export function serviceLabel(service: string): string {
  return SERVICE_LABELS[service] ?? service.replace(/-/g, " ");
}

export const CLAIM_WINDOW_MS = 15 * 60_000;
export const WOT_TRUST_BPS = 8000;

export interface TaskView {
  job: JobRecord;
  mode: TaskMode;
  /** Mean NIP-32 reputation in bps, or null when no label exists for the requester. */
  reputationBps: number | null;
  /** Number of distinct raters behind the reputation (0 when unknown). */
  reputationReviews: number;
  trusted: boolean;
  deadlineAt: number;
  matchesRule: boolean;
}

export interface RequesterReputation {
  bps: number;
  trusted: boolean;
  reviews: number;
}

export interface TaskFilters {
  mode: ModeFilter;
  minBidSats: number;
  service: string;
  search: string;
  wotOnly: boolean;
}

export interface ModeCounts {
  all: number;
  paid: number;
  free: number;
  pool: number;
}

export function taskMode(job: JobRecord): TaskMode {
  if (job.split) return "pool";
  return job.bidSats > 0 ? "paid" : "free";
}

export function modeLabel(mode: TaskMode): string {
  if (mode === "free") return "FREE";
  if (mode === "pool") return "POOL";
  return "PAID";
}

export function taskDeadline(job: JobRecord): number {
  return job.createdAt + CLAIM_WINDOW_MS;
}

export function ruleMatches(job: JobRecord, rule: AutoAcceptRule): boolean {
  if (!rule.services.includes(job.service)) return false;
  if (job.bidSats < rule.minBidSats) return false;
  if (job.payloadBytes > rule.maxPayloadKb * 1024) return false;
  if (!rule.modes.includes(taskMode(job))) return false;
  return true;
}

/**
 * Build task views. `lookupReputation` must return real NIP-32-derived data (or
 * null when unknown) — unknown requesters are never assigned a fabricated score.
 */
export function buildTaskViews(
  jobs: JobRecord[],
  rule: AutoAcceptRule,
  lookupReputation: (pubkey: string) => RequesterReputation | null = () => null,
): TaskView[] {
  return jobs
    .filter((job) => job.status === "submitted")
    .map((job) => {
      const rep = lookupReputation(job.requester);
      return {
        job,
        mode: taskMode(job),
        reputationBps: rep ? rep.bps : null,
        reputationReviews: rep?.reviews ?? 0,
        trusted: rep?.trusted === true,
        deadlineAt: taskDeadline(job),
        matchesRule: ruleMatches(job, rule),
      };
    })
    .sort((a, b) => b.job.createdAt - a.job.createdAt);
}

export function filterTasks(tasks: TaskView[], filters: TaskFilters): TaskView[] {
  const query = filters.search.trim().toLowerCase();
  return tasks.filter((task) => {
    if (filters.mode !== "all" && task.mode !== filters.mode) return false;
    if (task.job.bidSats < filters.minBidSats) return false;
    if (filters.service !== "all" && task.job.service !== filters.service) return false;
    if (filters.wotOnly && !task.trusted) return false;
    if (query) {
      const haystack =
        `${task.job.id} ${task.job.service} ${task.job.requester} ${task.job.prompt ?? ""}`.toLowerCase();
      if (!haystack.includes(query)) return false;
    }
    return true;
  });
}

export function countModes(tasks: TaskView[]): ModeCounts {
  const counts: ModeCounts = { all: tasks.length, paid: 0, free: 0, pool: 0 };
  for (const task of tasks) counts[task.mode] += 1;
  return counts;
}

export function countRuleMatches(tasks: TaskView[], rule: AutoAcceptRule): number {
  return tasks.filter((task) => ruleMatches(task.job, rule)).length;
}

export function serviceOptions(rule: AutoAcceptRule, jobs: JobRecord[]): string[] {
  const set = new Set<string>(SERVICE_CATALOG);
  for (const job of jobs) set.add(job.service);
  for (const service of rule.services) set.add(service);
  return [...set];
}

export interface EventsInfo {
  label: string;
  tone: "ok" | "warn" | "err" | "muted" | "info";
  dot: "online" | "connecting" | "paused" | "offline" | "error";
}

export function eventsStatusInfo(status: string): EventsInfo {
  switch (status) {
    case "open":
      return { label: "Events live", tone: "ok", dot: "online" };
    case "connecting":
      return { label: "Connecting…", tone: "info", dot: "connecting" };
    case "reconnecting":
      return { label: "Reconnecting", tone: "warn", dot: "connecting" };
    case "closed":
      return { label: "Events closed", tone: "muted", dot: "offline" };
    default:
      return { label: "Events idle", tone: "muted", dot: "offline" };
  }
}

export function exportAutoAcceptJson(rule: AutoAcceptRule): string {
  return JSON.stringify(
    {
      schema: "bitos.worker.auto-accept/v1",
      exportedAt: new Date().toISOString(),
      enabled: rule.enabled,
      services: rule.services,
      minBidSats: rule.minBidSats,
      modes: rule.modes,
      maxPayloadKb: rule.maxPayloadKb,
      note: "Local provider rule preview; claiming still requires the bitos-ai worker (POST /v1/marketplace/jobs).",
    },
    null,
    2,
  );
}
