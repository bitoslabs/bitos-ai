import type { JobRecord } from "$lib/types";
import type { AutoAcceptRule } from "$state/jobs.svelte";

export type TaskMode = "paid" | "free" | "pool";
export type ModeFilter = "all" | TaskMode;

export const SERVICE_CATALOG = [
  "llm-inference",
  "general-compute",
  "image-gen",
  "iot-sensor",
  "data-relay",
] as const;

export const CLAIM_WINDOW_MS = 15 * 60_000;
export const WOT_TRUST_BPS = 8000;

export interface TaskView {
  job: JobRecord;
  mode: TaskMode;
  reputationBps: number;
  trusted: boolean;
  deadlineAt: number;
  matchesRule: boolean;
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

export function hashString(input: string): number {
  let hash = 2166136261;
  for (let i = 0; i < input.length; i += 1) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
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

/** Deterministic local reputation mock (7,200–9,999 bps) for requesters without backend reputation data. */
export function requesterReputation(requester: string): number {
  const seed = requester.trim() || "anonymous";
  return 7200 + (hashString(seed) % 2800);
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

export function buildTaskViews(jobs: JobRecord[], rule: AutoAcceptRule): TaskView[] {
  return jobs
    .filter((job) => job.status === "submitted")
    .map((job) => {
      const reputationBps = requesterReputation(job.requester);
      return {
        job,
        mode: taskMode(job),
        reputationBps,
        trusted: reputationBps >= WOT_TRUST_BPS,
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
      note: "Local provider rule preview — backend worker claim endpoint is pending.",
    },
    null,
    2,
  );
}
