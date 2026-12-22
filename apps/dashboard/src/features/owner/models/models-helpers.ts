import type { AdminModelInfo, AdminStatus, ModelInfo } from "$lib/types";
import { formatBytes } from "$lib/utils";

export interface RuntimeModelRow {
  id: string;
  loaded: boolean;
  isDefault: boolean;
  vramMb: number | null;
  adapter: string | null;
  idleSecs: number | null;
  ageSecs: number | null;
  stateLabel: string;
  [key: string]: any;
}

export interface RuntimeSnapshot {
  defaultModel: string | null;
  maxLoadedModels: number | null;
  keepAliveSecs: number | null;
  loadedCount: number;
  loaded: RuntimeModelRow[];
  all: RuntimeModelRow[];
  sample: boolean;
}

export type AdminErrorKind = "locked" | "not_found" | "offline" | "error";

export interface AdminErrorInfo {
  kind: AdminErrorKind;
  status: number;
  message: string;
}

function asString(value: unknown): string | null {
  return typeof value === "string" && value.trim() ? value.trim() : null;
}

function asNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function sortRows(rows: RuntimeModelRow[]): RuntimeModelRow[] {
  return [...rows].sort(
    (a, b) =>
      Number(b.loaded) - Number(a.loaded) ||
      Number(b.isDefault) - Number(a.isDefault) ||
      a.id.localeCompare(b.id),
  );
}

function blankRow(id: string, overrides: Partial<RuntimeModelRow> = {}): RuntimeModelRow {
  return {
    id,
    loaded: false,
    isDefault: false,
    vramMb: null,
    adapter: null,
    idleSecs: null,
    ageSecs: null,
    stateLabel: "unloaded",
    ...overrides,
  };
}

/**
 * Normalizes both the runtime snapshot shape (`{ default_model, max_loaded_models,
 * keep_alive_secs, loaded: [...] }`) and legacy `{ data | models: AdminModelInfo[] }` shapes.
 */
export function normalizeAdminModels(raw: unknown): RuntimeSnapshot {
  const obj: Record<string, unknown> =
    raw && typeof raw === "object" && !Array.isArray(raw) ? (raw as Record<string, unknown>) : {};
  let list: unknown[] = [];
  let listIsLoaded = false;
  if (Array.isArray(raw)) {
    list = raw;
  } else if (Array.isArray(obj.loaded)) {
    list = obj.loaded;
    listIsLoaded = true;
  } else if (Array.isArray(obj.data)) {
    list = obj.data;
  } else if (Array.isArray(obj.models)) {
    list = obj.models;
  }

  const defaultModel =
    asString(obj.default_model) ?? asString(obj.defaultModel) ?? asString(obj.model) ?? null;
  const maxLoadedModels = asNumber(obj.max_loaded_models) ?? asNumber(obj.maxLoadedModels) ?? null;
  const keepAliveSecs = asNumber(obj.keep_alive_secs) ?? asNumber(obj.keepAliveSecs) ?? null;

  const rows = new Map<string, RuntimeModelRow>();
  list.forEach((entry, index) => {
    if (!entry || typeof entry !== "object") return;
    const item = entry as Record<string, unknown>;
    const id = asString(item.id) ?? asString(item.name) ?? `model-${index}`;
    const stateText = (asString(item.state) ?? "").toLowerCase();
    const loaded =
      typeof item.loaded === "boolean" ? item.loaded : listIsLoaded ? true : stateText === "loaded";
    const isDefault =
      item.default === true ||
      item.is_default === true ||
      (defaultModel !== null && id === defaultModel);
    const vramMb = asNumber(item.vram_mb) ?? asNumber(item.vramMb);
    const adapter = asString(item.adapter) ?? asString(item.lora_adapter);
    const idleSecs = asNumber(item.idle_secs) ?? asNumber(item.idleSecs);
    const ageSecs = asNumber(item.age_secs) ?? asNumber(item.ageSecs);
    rows.set(
      id,
      blankRow(id, {
        loaded,
        isDefault,
        vramMb,
        adapter,
        idleSecs,
        ageSecs,
        stateLabel: loaded ? (isDefault ? "default" : "loaded") : "unloaded",
      }),
    );
  });

  if (defaultModel && !rows.has(defaultModel)) {
    rows.set(
      defaultModel,
      blankRow(defaultModel, {
        loaded: !listIsLoaded,
        isDefault: true,
        stateLabel: listIsLoaded ? "unloaded" : "default",
      }),
    );
  }

  const all = sortRows([...rows.values()]);
  const loaded = all.filter((row) => row.loaded);
  return {
    defaultModel,
    maxLoadedModels,
    keepAliveSecs,
    loadedCount: loaded.length,
    loaded,
    all,
    sample: false,
  };
}

export function sampleRuntimeSnapshot(): RuntimeSnapshot {
  const all = [
    blankRow("bitos-seed-nano", {
      loaded: true,
      isDefault: true,
      vramMb: 512,
      idleSecs: 4,
      ageSecs: 1820,
      stateLabel: "default",
    }),
    blankRow("bitos-seed-3b", { vramMb: 3210, stateLabel: "unloaded" }),
    blankRow("bitos-seed-nano-q4", { vramMb: 412, stateLabel: "unloaded" }),
  ];
  const loaded = all.filter((row) => row.loaded);
  return {
    defaultModel: "bitos-seed-nano",
    maxLoadedModels: 2,
    keepAliveSecs: 300,
    loadedCount: loaded.length,
    loaded,
    all,
    sample: true,
  };
}

/** Merge public `/v1/models` entries into the runtime rows without duplicating ids. */
export function mergePublicCatalog(
  snapshot: RuntimeSnapshot,
  publicModels: ModelInfo[],
): RuntimeModelRow[] {
  const rows = new Map<string, RuntimeModelRow>();
  for (const row of snapshot.all) rows.set(row.id, row);
  for (const model of publicModels) {
    if (!model || typeof model !== "object") continue;
    const id = asString(model.id);
    if (!id || rows.has(id)) continue;
    rows.set(
      id,
      blankRow(id, {
        isDefault: id === snapshot.defaultModel,
        stateLabel: "available",
      }),
    );
  }
  return sortRows([...rows.values()]);
}

export function classifyAdminError(error: unknown): AdminErrorInfo {
  const status =
    error && typeof error === "object" && typeof (error as { status?: unknown }).status === "number"
      ? (error as { status: number }).status
      : 0;
  const message = error instanceof Error && error.message ? error.message : "Request failed";
  if (status === 401 || status === 403) return { kind: "locked", status, message };
  if (status === 404) return { kind: "not_found", status, message };
  if (status === 0 || status === 502 || status === 503 || status === 504) {
    return { kind: "offline", status, message };
  }
  return { kind: "error", status, message };
}

export function formatRuntimeSecs(secs: number | null): string {
  if (secs === null) return "—";
  if (secs < 60) return `${Math.max(0, Math.round(secs))}s`;
  const totalMinutes = Math.floor(secs / 60);
  if (totalMinutes < 60) {
    const rem = Math.floor(secs % 60);
    return rem > 0 ? `${totalMinutes}m ${rem}s` : `${totalMinutes}m`;
  }
  const hours = Math.floor(totalMinutes / 60);
  const minutes = totalMinutes % 60;
  return minutes > 0 ? `${hours}h ${minutes}m` : `${hours}h`;
}

export function formatVram(vramMb: number | null): string {
  if (vramMb === null || vramMb <= 0) return "—";
  return formatBytes(vramMb * 1024 * 1024);
}

export function readinessTone(readiness: string | null): "ok" | "warn" | "err" | "muted" {
  if (!readiness) return "muted";
  const value = readiness.toLowerCase();
  if (value.includes("unavail") || value.includes("fail") || value.includes("error")) return "err";
  if (value.includes("load") || value.includes("start") || value.includes("pending")) return "warn";
  if (value.includes("ready") || value === "ok" || value === "healthy") return "ok";
  return "muted";
}

function rawAuthMode(status: AdminStatus | null): string | null {
  if (!status) return null;
  return asString(status.auth_mode) ?? asString(status.authMode) ?? asString(status.auth);
}

export function authModeLabel(status: AdminStatus | null, hasApiKey: boolean): string {
  const raw = rawAuthMode(status);
  if (raw) {
    const lower = raw.toLowerCase();
    if (lower === "none" || lower === "open") return "No auth";
    if (lower.includes("nip98")) return "NIP-98 HTTP auth";
    if (lower.includes("api_key") || lower.includes("bearer") || lower.includes("key")) {
      return "Bearer API key";
    }
    return raw;
  }
  return hasApiKey ? "API key in session" : "No API key";
}

export function authModeTone(status: AdminStatus | null, hasApiKey: boolean): "ok" | "warn" {
  const raw = rawAuthMode(status);
  if (raw) {
    const lower = raw.toLowerCase();
    if (lower === "none" || lower === "open") return "warn";
    return "ok";
  }
  return hasApiKey ? "ok" : "warn";
}

function humanizeKey(key: string): string {
  const spaced = key.replace(/_/g, " ").trim();
  return spaced.charAt(0).toUpperCase() + spaced.slice(1);
}

function limitValue(key: string, value: string | number | boolean): string {
  if (typeof value !== "string" && typeof value !== "number" && typeof value !== "boolean") {
    return String(value);
  }
  if (key.includes("bytes") && typeof value === "number") return formatBytes(value);
  if (key.includes("secs") || key.includes("timeout") || key.endsWith("_ms")) {
    return key.endsWith("_ms") ? `${value} ms` : `${value}s`;
  }
  if (key === "rate_limit_rpm") return `${value} req/min`;
  return String(value);
}

const LIMIT_LABELS: Record<string, string> = {
  rate_limit_rpm: "Rate limit",
  max_concurrent_requests: "Max concurrent",
  max_queue: "Max queue",
  queue_timeout_secs: "Queue timeout",
  request_timeout_secs: "Request timeout",
  max_body_bytes: "Max body",
  max_loaded_models: "Max loaded models",
  keep_alive_secs: "Keep-alive",
};

export function queueSummary(status: AdminStatus | null): Array<{ label: string; value: string }> {
  if (!status) return [];
  const out: Array<{ label: string; value: string }> = [];
  const seen = new Set<string>();
  const pushFrom = (source: unknown): void => {
    if (!source || typeof source !== "object") return;
    for (const [key, value] of Object.entries(source as Record<string, unknown>)) {
      if (seen.has(key) || out.length >= 8) continue;
      if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") {
        seen.add(key);
        out.push({ label: LIMIT_LABELS[key] ?? humanizeKey(key), value: limitValue(key, value) });
      }
    }
  };
  pushFrom(status.queue);
  pushFrom(status.limits);
  const top = status as Record<string, unknown>;
  for (const key of Object.keys(LIMIT_LABELS)) {
    if (seen.has(key) || out.length >= 8) continue;
    const value = top[key];
    if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") {
      seen.add(key);
      out.push({ label: LIMIT_LABELS[key], value: limitValue(key, value) });
    }
  }
  return out;
}

export function normalizeAdminStatus(raw: unknown): AdminStatus | null {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  return raw as AdminStatus;
}

export function normalizePublicModels(raw: unknown): ModelInfo[] {
  if (!raw || typeof raw !== "object") return [];
  const record = raw as { data?: unknown };
  const list = Array.isArray(record.data) ? record.data : Array.isArray(raw) ? raw : [];
  const out: ModelInfo[] = [];
  for (const entry of list) {
    if (!entry || typeof entry !== "object") continue;
    const item = entry as Record<string, unknown>;
    const id = asString(item.id);
    if (!id) continue;
    out.push({
      id,
      object: asString(item.object) ?? undefined,
      owned_by: asString(item.owned_by) ?? undefined,
    });
  }
  return out;
}

export function mergeAdminSnapshotRows(
  snapshot: RuntimeSnapshot,
  extra: AdminModelInfo[],
): RuntimeModelRow[] {
  const publicModels: ModelInfo[] = extra
    .map((item) => asString(item.id) ?? asString(item.name))
    .filter((id): id is string => Boolean(id))
    .map((id) => ({ id }));
  return mergePublicCatalog(snapshot, publicModels);
}
