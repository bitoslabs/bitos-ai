import type { HubItem } from "$lib/types";

export type HubTypeFilter = "all" | HubItem["type"];
export type BadgeTone = "default" | "ok" | "warn" | "err" | "accent" | "info" | "muted";

export const HUB_TYPES: Array<{ value: HubTypeFilter; label: string }> = [
  { value: "all", label: "All types" },
  { value: "model", label: "Models" },
  { value: "dataset", label: "Datasets" },
  { value: "lora", label: "LoRA adapters" },
];

export const HUB_PROVENANCE_NOTE =
  "ADR-006: source code is Apache-2.0; model weights and datasets carry their own provenance and licenses as declared in the Hub metadata.";

export interface HubFilters {
  query: string;
  type: HubTypeFilter;
  license: string;
  tag: string | null;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

/** Strictly validate unknown Hub metadata before rendering anything. */
export function isValidHubItem(value: unknown): value is HubItem {
  if (!isRecord(value)) return false;
  if (value.type !== "model" && value.type !== "dataset" && value.type !== "lora") return false;
  if (typeof value.id !== "string" || value.id.trim() === "") return false;
  if (typeof value.name !== "string" || value.name.trim() === "") return false;
  if (typeof value.description !== "string") return false;
  if (typeof value.license !== "string" || value.license.trim() === "") return false;
  if (typeof value.sha256 !== "string" || !/^[0-9a-f]{64}$/i.test(value.sha256)) return false;
  if (
    typeof value.sizeBytes !== "number" ||
    !Number.isFinite(value.sizeBytes) ||
    value.sizeBytes < 0
  )
    return false;
  if (!Array.isArray(value.tags) || !value.tags.every((tag) => typeof tag === "string"))
    return false;
  if (!Array.isArray(value.mirrors) || !value.mirrors.every((mirror) => typeof mirror === "string"))
    return false;
  if (typeof value.author !== "string" || value.author.trim() === "") return false;
  if (typeof value.updatedAt !== "number" || !Number.isFinite(value.updatedAt)) return false;
  return true;
}

export function validateHubItems(raw: unknown[]): { items: HubItem[]; rejected: number } {
  const items: HubItem[] = [];
  let rejected = 0;
  for (const entry of raw) {
    if (isValidHubItem(entry)) items.push(entry);
    else rejected += 1;
  }
  return { items, rejected };
}

export function hubTypeLabel(type: HubItem["type"]): string {
  if (type === "model") return "Model";
  if (type === "dataset") return "Dataset";
  return "LoRA";
}

export function hubTypeTone(type: HubItem["type"]): BadgeTone {
  if (type === "model") return "accent";
  if (type === "dataset") return "info";
  return "ok";
}

/** CLI command to pull and verify an artifact by SHA-256. */
export function hubPullCommand(item: HubItem): string {
  if (item.type === "dataset") return `bitos-ai hub pull ${item.id} --verify ${item.sha256}`;
  if (item.type === "lora") return `bitos-ai lora pull ${item.id} --verify ${item.sha256}`;
  return `bitos-ai model pull ${item.id} --verify ${item.sha256}`;
}

export function truncateSha(sha: string): string {
  if (sha.length <= 24) return sha;
  return `${sha.slice(0, 12)}…${sha.slice(-8)}`;
}

export function mirrorHost(url: string): string {
  try {
    const parsed = new URL(url);
    return parsed.host || url;
  } catch {
    return url;
  }
}

export function filterHubItems(items: HubItem[], filters: HubFilters): HubItem[] {
  const q = filters.query.trim().toLowerCase();
  return items.filter((item) => {
    if (filters.type !== "all" && item.type !== filters.type) return false;
    if (filters.license !== "all" && item.license !== filters.license) return false;
    if (filters.tag && !item.tags.some((tag) => tag.toLowerCase() === filters.tag?.toLowerCase()))
      return false;
    if (q) {
      const haystack = [
        item.id,
        item.name,
        item.description,
        item.author,
        item.license,
        item.sha256,
        ...item.tags,
      ]
        .join(" ")
        .toLowerCase();
      if (!haystack.includes(q)) return false;
    }
    return true;
  });
}

export function licenseOptions(items: HubItem[]): string[] {
  return [...new Set(items.map((item) => item.license))].sort((a, b) => a.localeCompare(b));
}

export function tagOptions(items: HubItem[]): string[] {
  const counts = new Map<string, number>();
  for (const item of items) {
    for (const tag of item.tags) counts.set(tag, (counts.get(tag) ?? 0) + 1);
  }
  return [...counts.entries()]
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .map(([tag]) => tag);
}
