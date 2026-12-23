import type { NodeListing, NodeRelaysStatus, NodeStatusResponse } from "$lib/types";
import { clamp } from "$lib/utils";

export type FleetStatus = NodeListing["status"];
export type MetricTone = "normal" | "warn" | "err" | "muted";
export type PauseReason = "thermal" | "load" | "idle" | null;

export interface FleetThresholds {
  maxCpuPercent: number;
  maxRamMb: number;
  maxTempC: number;
}

export interface FleetTelemetry {
  /** Null when no live source reports the value — never fabricated. */
  cpuPercent: number | null;
  cpuCores: number;
  ramUsedMb: number | null;
  /** Advertised/live total capacity; 0 when unknown. */
  ramTotalMb: number;
  vramUsedMb: number | null;
  vramTotalMb: number;
  vramUnified: boolean;
  tempC: number | null;
  thresholds: FleetThresholds;
  computeScore: number;
  activeModel: string;
  layerSlice: string;
  heartbeatAt: number;
  live: boolean;
  demo: boolean;
}

export interface FleetMetric {
  key: "cpu" | "ram" | "vram" | "temp";
  label: string;
  value: string;
  percent: number;
  thresholdPercent: number | null;
  hint: string;
  flag: string | null;
  tone: MetricTone;
}

export type FleetRow = NodeListing & {
  telemetry: FleetTelemetry;
  live: boolean;
  pauseReason: PauseReason;
} & Record<string, any>;

export interface HardwareProfile {
  label: string;
  ramMb: number;
  vramMb: number;
  cores: number;
  unified: boolean;
  baseScore: number;
}

export interface LiveSnapshot {
  reachable: boolean;
  fetchedAt: number;
  npub: string | null;
  hardware: {
    cpuArch: string | null;
    cpuModel: string | null;
    cores: number | null;
    ramMb: number | null;
    cpuPercent: number | null;
    ramUsedMb: number | null;
    vramUsedMb: number | null;
    tempC: number | null;
  } | null;
  loadedModels: string[];
  loadedDetail: Array<{ id: string; adapter: string | null; idleSecs: number; ageSecs: number }>;
  defaultModel: string | null;
  idleGuard: {
    available: boolean;
    state: string | null;
    acceptNewJobs: boolean;
    inFlightJobs: number;
  } | null;
  thresholds: {
    maxCpuPercent: number;
    maxRamMb: number;
    maxVramMb: number;
    maxTempC: number;
  } | null;
  lru: {
    policy: string | null;
    maxLoadedModels: number | null;
    keepAliveSecs: number | null;
  } | null;
  version: string | null;
  readiness: string | null;
  /** Relay pool snapshot reported by /v1/node/status (or live relay_status SSE). */
  relays: NodeRelaysStatus | null;
  error: string | null;
}

export interface FleetKpis {
  totalNodes: number;
  online: number;
  idleOnly: number;
  busy: number;
  pausedOrOffline: number;
  avgReliabilityBps: number;
  totalVramMb: number;
  totalRamMb: number;
}

interface TelemetryOverride {
  live?: boolean;
  fetchedAt?: number;
  ramTotalMb?: number;
  vramTotalMb?: number;
  cores?: number;
  activeModel?: string;
  thresholds?: Partial<FleetThresholds>;
  /** Real measurements when a live source reports them; otherwise telemetry stays null. */
  cpuPercent?: number | null;
  tempC?: number | null;
  ramUsedMb?: number | null;
  vramUsedMb?: number | null;
}

export function hashString(input: string): number {
  let hash = 2166136261;
  for (let i = 0; i < input.length; i += 1) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

/** Deterministic 0..1 value from a seed + salt so demo telemetry is stable across renders. */
export function unitFromHash(seed: string, salt: string): number {
  return (hashString(`${seed}:${salt}`) % 10_000) / 10_000;
}

export function hardwareProfile(hardware: string): HardwareProfile {
  switch (hardware) {
    case "apple-m1":
      return { label: "Apple M1", ramMb: 8192, vramMb: 0, cores: 8, unified: true, baseScore: 92 };
    case "gpu":
      return {
        label: "GPU",
        ramMb: 32768,
        vramMb: 24576,
        cores: 16,
        unified: false,
        baseScore: 120,
      };
    case "rpi5":
      return {
        label: "Raspberry Pi 5",
        ramMb: 8192,
        vramMb: 0,
        cores: 4,
        unified: true,
        baseScore: 52,
      };
    case "cpu-x86":
      return { label: "x86 CPU", ramMb: 8192, vramMb: 0, cores: 4, unified: false, baseScore: 44 };
    case "esp32":
      return { label: "ESP32", ramMb: 0.5, vramMb: 0, cores: 2, unified: false, baseScore: 18 };
    default:
      return {
        label: hardware || "Unknown",
        ramMb: 4096,
        vramMb: 0,
        cores: 4,
        unified: false,
        baseScore: 36,
      };
  }
}

export function hardwareLabel(hardware: string): string {
  return hardwareProfile(hardware).label;
}

export function formatMemMb(mb: number): string {
  if (!Number.isFinite(mb) || mb <= 0) return "0 MB";
  if (mb >= 1024) return `${(mb / 1024).toFixed(mb >= 10_240 ? 0 : 1)} GB`;
  if (mb < 1) return `${Math.round(mb * 1024)} KB`;
  return `${Math.round(mb)} MB`;
}

export function statusLabel(status: FleetStatus): string {
  switch (status) {
    case "online":
      return "Available";
    case "idle_only":
      return "Idle only";
    case "busy":
      return "Busy";
    case "paused":
      return "Paused";
    case "offline":
      return "Offline";
    default:
      return status;
  }
}

export function statusDotState(
  status: FleetStatus,
): "online" | "busy" | "warn" | "paused" | "offline" {
  switch (status) {
    case "online":
      return "online";
    case "idle_only":
      return "warn";
    case "busy":
      return "busy";
    case "paused":
      return "paused";
    default:
      return "offline";
  }
}

export function statusBadgeTone(status: FleetStatus): "ok" | "warn" | "accent" | "err" | "muted" {
  switch (status) {
    case "online":
      return "ok";
    case "idle_only":
      return "warn";
    case "busy":
      return "accent";
    case "paused":
      return "warn";
    default:
      return "muted";
  }
}

export function modeLabel(mode: NodeListing["mode"]): string {
  if (mode === "free") return "FREE";
  if (mode === "paid") return "PAID";
  if (mode === "pool") return "POOL";
  return "UNKNOWN";
}

function numberOrNull(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function parseRelayItem(raw: unknown): NodeRelaysStatus["items"][number] | null {
  if (!raw || typeof raw !== "object") return null;
  const item = raw as Record<string, unknown>;
  if (typeof item.url !== "string" || !item.url.trim()) return null;
  return {
    url: item.url,
    status: typeof item.status === "string" ? item.status : "disconnected",
    attempt: typeof item.attempt === "number" && Number.isFinite(item.attempt) ? item.attempt : 0,
    consecutive_failures:
      typeof item.consecutive_failures === "number" && Number.isFinite(item.consecutive_failures)
        ? item.consecutive_failures
        : 0,
    last_error: typeof item.last_error === "string" ? item.last_error : null,
  };
}

/** Validate a relay status payload from node status or a marketplace `relay_status` event. */
export function parseRelaysStatus(raw: unknown): NodeRelaysStatus | null {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const record = raw as Record<string, unknown>;
  if (!Array.isArray(record.items) && typeof record.total !== "number") return null;
  const items = Array.isArray(record.items)
    ? record.items
        .map(parseRelayItem)
        .filter((item): item is NodeRelaysStatus["items"][number] => item !== null)
    : [];
  const total =
    typeof record.total === "number" && Number.isFinite(record.total)
      ? Math.max(0, record.total)
      : items.length;
  const connected =
    typeof record.connected === "number" && Number.isFinite(record.connected)
      ? Math.max(0, record.connected)
      : items.filter((item) => item.status === "connected").length;
  return { total, connected, items };
}

/** Apply a live `relay_status` SSE snapshot without discarding node telemetry. */
export function applyRelaysSnapshot(
  snapshot: LiveSnapshot,
  relays: NodeRelaysStatus | null,
): LiveSnapshot {
  return relays ? { ...snapshot, relays } : snapshot;
}

export function buildLiveSnapshot(raw: NodeStatusResponse, fetchedAt: number): LiveSnapshot {
  const hw = raw.hardware && typeof raw.hardware === "object" ? raw.hardware : null;
  const hardware = hw
    ? {
        cpuArch: typeof hw.cpu_arch === "string" ? hw.cpu_arch : null,
        cpuModel: typeof hw.cpu_model === "string" ? hw.cpu_model : null,
        cores: typeof hw.cores === "number" ? hw.cores : null,
        ramMb: typeof hw.ram_mb === "number" ? hw.ram_mb : null,
        // Optional fields: shown only when the serving node reports them.
        cpuPercent: numberOrNull((hw as unknown as Record<string, unknown>).cpu_percent),
        ramUsedMb: numberOrNull((hw as unknown as Record<string, unknown>).used_ram_mb),
        vramUsedMb: numberOrNull(
          (hw as unknown as Record<string, unknown>).vram_used_mb ??
            (hw as unknown as Record<string, unknown>).used_vram_mb,
        ),
        tempC: numberOrNull(
          (hw as unknown as Record<string, unknown>).temp_celsius ??
            (hw as unknown as Record<string, unknown>).temperature_celsius ??
            (hw as unknown as Record<string, unknown>).temp_c,
        ),
      }
    : null;
  const modelsRaw = raw.models && typeof raw.models === "object" ? raw.models : null;
  const loadedDetail = Array.isArray(modelsRaw?.loaded)
    ? modelsRaw.loaded
        .filter((model) => model && typeof model.id === "string")
        .map((model) => ({
          id: String(model.id),
          adapter: typeof model.adapter === "string" && model.adapter ? model.adapter : null,
          idleSecs: typeof model.idle_secs === "number" ? model.idle_secs : 0,
          ageSecs: typeof model.age_secs === "number" ? model.age_secs : 0,
        }))
    : [];
  const loadedModels = loadedDetail.map((model) => model.id);
  if (
    loadedModels.length === 0 &&
    typeof modelsRaw?.default_model === "string" &&
    modelsRaw.default_model
  ) {
    loadedModels.push(modelsRaw.default_model);
  }
  const worker = raw.worker && typeof raw.worker === "object" ? raw.worker : null;
  const guardConfig = worker?.config && typeof worker.config === "object" ? worker.config : null;
  const idleGuard = worker
    ? {
        available: worker.available !== false,
        state: typeof worker.state === "string" ? worker.state : null,
        acceptNewJobs: worker.accept_new_jobs !== false,
        inFlightJobs: typeof worker.in_flight_jobs === "number" ? worker.in_flight_jobs : 0,
      }
    : null;
  const thresholds = guardConfig
    ? {
        maxCpuPercent:
          typeof guardConfig.max_cpu_percent === "number" ? guardConfig.max_cpu_percent : 50,
        maxRamMb: typeof guardConfig.max_ram_mb === "number" ? guardConfig.max_ram_mb : 2048,
        maxVramMb: typeof guardConfig.max_vram_mb === "number" ? guardConfig.max_vram_mb : 0,
        maxTempC:
          typeof guardConfig.max_temp_celsius === "number" ? guardConfig.max_temp_celsius : 70,
      }
    : null;
  const lruRaw = raw.lru && typeof raw.lru === "object" ? raw.lru : null;
  const lru = lruRaw
    ? {
        policy: typeof lruRaw.policy === "string" ? lruRaw.policy : null,
        maxLoadedModels:
          typeof lruRaw.max_loaded_models === "number" ? lruRaw.max_loaded_models : null,
        keepAliveSecs: typeof lruRaw.keep_alive_secs === "number" ? lruRaw.keep_alive_secs : null,
      }
    : null;
  return {
    reachable: true,
    fetchedAt,
    npub: typeof raw.npub === "string" && raw.npub ? raw.npub : null,
    hardware,
    loadedModels,
    loadedDetail,
    defaultModel:
      typeof modelsRaw?.default_model === "string" && modelsRaw.default_model
        ? modelsRaw.default_model
        : null,
    idleGuard,
    thresholds,
    lru,
    version: typeof raw.version === "string" ? raw.version : null,
    readiness: typeof raw.readiness === "string" ? raw.readiness : null,
    relays: parseRelaysStatus(raw.relays),
    error: null,
  };
}

export function offlineSnapshot(fetchedAt: number, error: string | null = null): LiveSnapshot {
  return {
    reachable: false,
    fetchedAt,
    npub: null,
    hardware: null,
    loadedModels: [],
    loadedDetail: [],
    defaultModel: null,
    idleGuard: null,
    thresholds: null,
    lru: null,
    version: null,
    readiness: null,
    relays: null,
    error,
  };
}

export function deriveTelemetry(
  node: NodeListing,
  override: TelemetryOverride = {},
): FleetTelemetry {
  const profile = hardwareProfile(node.hardware);
  const live = override.live === true;
  // Capacity comes from advertised/live totals only; unknown stays 0.
  const ramTotalMb = Math.max(override.ramTotalMb ?? node.ramMb ?? 0, 0);
  const vramTotalMb = Math.max(override.vramTotalMb ?? node.vramMb ?? 0, 0);
  const thresholds: FleetThresholds = {
    maxCpuPercent: override.thresholds?.maxCpuPercent ?? 50,
    maxRamMb: override.thresholds?.maxRamMb ?? (ramTotalMb > 0 ? ramTotalMb : 2048),
    maxTempC: override.thresholds?.maxTempC ?? 70,
  };

  const latencyPenalty = node.latencyMs ? clamp(node.latencyMs / 40, 0, 12) : 4;
  const busyBonus = node.status === "busy" ? 4 : 0;
  const computeScore = clamp(
    Math.round(profile.baseScore * (node.reliabilityBps / 10_000) - latencyPenalty + busyBonus),
    0,
    100,
  );

  const modelCount = node.models.length;
  const layerSlice =
    node.hardware === "esp32"
      ? "sensor bridge · no layers"
      : live
        ? (node.models[0] ?? "no resident model reported")
        : modelCount > 0
          ? `${modelCount} advertised model${modelCount === 1 ? "" : "s"}`
          : "no advertised models";

  const activeModel =
    override.activeModel ??
    node.models[0] ??
    (node.hardware === "esp32" ? "MQTT / Serial bridge" : "—");

  return {
    // Load/temp/usage are only reported by a live snapshot; never estimated.
    cpuPercent: override.cpuPercent ?? null,
    cpuCores: override.cores ?? profile.cores,
    ramUsedMb: override.ramUsedMb ?? null,
    ramTotalMb,
    vramUsedMb: override.vramUsedMb ?? null,
    vramTotalMb,
    vramUnified: profile.unified && vramTotalMb === 0,
    tempC: override.tempC ?? null,
    thresholds,
    computeScore,
    activeModel,
    layerSlice,
    heartbeatAt: override.fetchedAt ?? node.updatedAt,
    live,
    demo: !live,
  };
}

function pauseReasonFor(node: NodeListing, telemetry: FleetTelemetry): PauseReason {
  if (node.status === "paused") {
    if (telemetry.tempC !== null && telemetry.tempC >= telemetry.thresholds.maxTempC)
      return "thermal";
    if (telemetry.cpuPercent !== null && telemetry.cpuPercent >= telemetry.thresholds.maxCpuPercent)
      return "load";
    return "idle";
  }
  if (node.status === "idle_only") return "idle";
  return null;
}

function liveOverride(node: NodeListing, snapshot: LiveSnapshot): TelemetryOverride {
  const override: TelemetryOverride = { live: true, fetchedAt: snapshot.fetchedAt };
  const hw = snapshot.hardware;
  if (hw?.ramMb && hw.ramMb > 0) override.ramTotalMb = hw.ramMb;
  if (hw?.cores && hw.cores > 0) override.cores = hw.cores;
  if (hw?.cpuPercent !== null && hw?.cpuPercent !== undefined) override.cpuPercent = hw.cpuPercent;
  if (hw?.ramUsedMb !== null && hw?.ramUsedMb !== undefined) override.ramUsedMb = hw.ramUsedMb;
  if (hw?.vramUsedMb !== null && hw?.vramUsedMb !== undefined) override.vramUsedMb = hw.vramUsedMb;
  if (hw?.tempC !== null && hw?.tempC !== undefined) override.tempC = hw.tempC;
  if (snapshot.thresholds) {
    override.thresholds = {
      maxCpuPercent: snapshot.thresholds.maxCpuPercent,
      maxRamMb: snapshot.thresholds.maxRamMb,
      maxTempC: snapshot.thresholds.maxTempC,
    };
  }
  const active = snapshot.loadedModels[0] ?? snapshot.defaultModel ?? node.models[0];
  if (active) override.activeModel = active;
  return override;
}

function snapshotHasData(snapshot: LiveSnapshot): boolean {
  return Boolean(
    snapshot.npub ||
      snapshot.hardware ||
      snapshot.loadedModels.length > 0 ||
      snapshot.idleGuard ||
      snapshot.lru,
  );
}

function snapshotHardwareText(snapshot: LiveSnapshot): string {
  const hw = snapshot.hardware;
  return `${hw?.cpuArch ?? ""} ${hw?.cpuModel ?? ""}`.toLowerCase();
}

function syntheticLocalNode(snapshot: LiveSnapshot, localName?: string): NodeListing {
  const hw = snapshot.hardware;
  const hwText = snapshotHardwareText(snapshot);
  const hardware = /mac|apple|darwin|\bm[1-4]\b/.test(hwText) ? "apple-m1" : "cpu-x86";
  const guardState = (snapshot.idleGuard?.state ?? "").toLowerCase();
  const status: FleetStatus =
    guardState.includes("paus") || snapshot.idleGuard?.acceptNewJobs === false
      ? "paused"
      : guardState.includes("drain")
        ? "busy"
        : "online";
  const fallbackName = hw?.cpuModel
    ? `${hw.cpuModel} · Local`
    : hw?.cpuArch
      ? `${hw.cpuArch} · Local`
      : "Local node";
  return {
    id: `local-${snapshot.npub?.slice(0, 10) ?? "node"}`,
    npub: snapshot.npub ?? "local",
    name: localName?.trim() || fallbackName,
    service: "llm-inference",
    mode: "paid",
    hardware,
    models: snapshot.loadedModels,
    quantizations: [],
    priceSats: 0,
    unit: "per-1k-tokens",
    latencyMs: null,
    reliabilityBps: 10_000,
    status,
    region: "Local",
    source: "api",
    updatedAt: snapshot.fetchedAt,
  };
}

export function buildFleetRows(
  rawNodes: NodeListing[],
  snapshot: LiveSnapshot | null,
  localName?: string,
): FleetRow[] {
  const live = snapshot?.reachable ? snapshot : null;
  let matchedId: string | null = null;
  if (live?.npub) {
    const match = rawNodes.find((node) => node.npub === live.npub || node.id === live.npub);
    if (match) matchedId = match.id;
  }
  const rows: FleetRow[] = [];
  let liveApplied = false;
  for (const node of rawNodes) {
    const override: TelemetryOverride =
      live && node.id === matchedId ? liveOverride(node, live) : {};
    const telemetry = deriveTelemetry(node, override);
    if (telemetry.live) liveApplied = true;
    rows.push({
      ...node,
      telemetry,
      live: telemetry.live,
      pauseReason: pauseReasonFor(node, telemetry),
    });
  }
  if (live && !liveApplied && snapshotHasData(live)) {
    const node = syntheticLocalNode(live, localName);
    const telemetry = deriveTelemetry(node, liveOverride(node, live));
    rows.unshift({
      ...node,
      telemetry,
      live: true,
      pauseReason: pauseReasonFor(node, telemetry),
    });
  }
  return rows;
}

export function buildMetrics(row: FleetRow): FleetMetric[] {
  const t = row.telemetry;
  const th = t.thresholds;
  const offline = row.status === "offline";
  const noData = (label: string): FleetMetric => ({
    key: label.toLowerCase() as FleetMetric["key"],
    label,
    value: "—",
    percent: 0,
    thresholdPercent: null,
    hint: "no live telemetry",
    flag: null,
    tone: "muted",
  });

  const cpuOver = t.cpuPercent !== null && t.cpuPercent > th.maxCpuPercent;
  const cpuNear = t.cpuPercent !== null && t.cpuPercent >= th.maxCpuPercent * 0.9 && !cpuOver;
  let cpuTone: MetricTone = "normal";
  if (offline || t.cpuPercent === null) cpuTone = "muted";
  else if (row.pauseReason === "load") cpuTone = "err";
  else if (cpuOver || cpuNear) cpuTone = "warn";

  const ramPercent =
    t.ramUsedMb !== null && t.ramTotalMb > 0
      ? clamp((t.ramUsedMb / t.ramTotalMb) * 100, 0, 100)
      : 0;
  const ramGuardPercent =
    t.ramTotalMb > 0 ? clamp((th.maxRamMb / t.ramTotalMb) * 100, 0, 100) : 100;
  const ramOver = t.ramUsedMb !== null && t.ramUsedMb > th.maxRamMb + 0.0001;
  let ramTone: MetricTone = "normal";
  if (offline || t.ramUsedMb === null) ramTone = "muted";
  else if (ramOver) ramTone = "warn";
  else if (ramPercent >= 90) ramTone = "warn";

  let vram: FleetMetric;
  if (t.vramUnified && t.vramUsedMb !== null) {
    vram = {
      key: "vram",
      label: "VRAM · unified",
      value: `${formatMemMb(t.vramUsedMb)} / ${formatMemMb(t.ramTotalMb)}`,
      percent: ramPercent,
      thresholdPercent: ramGuardPercent,
      hint: "shared with RAM",
      flag: ramOver ? "over guard" : null,
      tone: offline ? "muted" : ramTone,
    };
  } else if (t.vramTotalMb > 0 && t.vramUsedMb !== null) {
    const vramPercent = clamp((t.vramUsedMb / t.vramTotalMb) * 100, 0, 100);
    vram = {
      key: "vram",
      label: "VRAM",
      value: `${formatMemMb(t.vramUsedMb)} / ${formatMemMb(t.vramTotalMb)}`,
      percent: vramPercent,
      thresholdPercent: null,
      hint: "resident weights",
      flag: vramPercent >= 90 ? "high" : null,
      tone: offline ? "muted" : vramPercent >= 90 ? "warn" : "normal",
    };
  } else if (t.vramTotalMb > 0) {
    vram = {
      key: "vram",
      label: "VRAM",
      value: `${formatMemMb(t.vramTotalMb)} advertised`,
      percent: 0,
      thresholdPercent: null,
      hint: "usage not reported",
      flag: null,
      tone: "muted",
    };
  } else {
    vram = noData("VRAM");
    vram.hint = t.vramUnified
      ? "unified memory · usage not reported"
      : "no dedicated VRAM reported";
  }

  const tempOver = t.tempC !== null && t.tempC > th.maxTempC;
  const tempNear = t.tempC !== null && !tempOver && t.tempC >= th.maxTempC - 4;
  let tempTone: MetricTone = "normal";
  if (offline || t.tempC === null) tempTone = "muted";
  else if (row.pauseReason === "thermal") tempTone = "err";
  else if (tempOver || tempNear) tempTone = "warn";

  return [
    t.cpuPercent === null || offline
      ? { ...noData("CPU"), hint: `guard ≤ ${th.maxCpuPercent}% · ${t.cpuCores} cores` }
      : {
          key: "cpu",
          label: "CPU",
          value: `${Math.round(t.cpuPercent)}%`,
          percent: clamp(t.cpuPercent, 0, 100),
          thresholdPercent: th.maxCpuPercent,
          hint: `guard ≤ ${th.maxCpuPercent}% · ${t.cpuCores} cores`,
          flag: cpuOver ? "over guard" : cpuTone === "warn" ? "near guard" : null,
          tone: cpuTone,
        },
    t.ramUsedMb === null || offline
      ? {
          ...noData("RAM"),
          value: t.ramTotalMb > 0 ? `${formatMemMb(t.ramTotalMb)} advertised` : "—",
          hint: `guard ≤ ${formatMemMb(th.maxRamMb)} · usage not reported`,
        }
      : {
          key: "ram",
          label: "RAM",
          value: `${formatMemMb(t.ramUsedMb)} / ${formatMemMb(t.ramTotalMb)}`,
          percent: ramPercent,
          thresholdPercent: ramGuardPercent,
          hint: `guard ≤ ${formatMemMb(th.maxRamMb)}`,
          flag: ramOver ? "over guard" : null,
          tone: ramTone,
        },
    vram,
    t.tempC === null || offline
      ? { ...noData("Temp"), hint: `guard ≤ ${th.maxTempC}°C` }
      : {
          key: "temp",
          label: "Temp",
          value: `${Math.round(t.tempC)}°C`,
          percent: clamp(t.tempC, 0, 100),
          thresholdPercent: th.maxTempC,
          hint: `guard ≤ ${th.maxTempC}°C`,
          flag: tempOver ? "over guard" : tempTone === "warn" ? "near guard" : null,
          tone: tempTone,
        },
  ];
}

export function fleetAlert(row: FleetRow): {
  tone: "none" | "warn" | "err";
  title: string;
  detail: string;
} {
  if (row.status === "paused") {
    if (row.pauseReason === "thermal") {
      return {
        tone: "err",
        title: "Thermal pause",
        detail: `Temperature ${Math.round(row.telemetry.tempC ?? 0)}°C exceeds the ${row.telemetry.thresholds.maxTempC}°C idle-guard threshold.`,
      };
    }
    if (row.pauseReason === "load") {
      return {
        tone: "warn",
        title: "Load pause",
        detail: `CPU ${Math.round(row.telemetry.cpuPercent ?? 0)}% is above the ${row.telemetry.thresholds.maxCpuPercent}% idle-guard threshold.`,
      };
    }
    return { tone: "warn", title: "Paused", detail: "Worker paused by the idle guard." };
  }
  if (
    row.status === "busy" &&
    row.telemetry.tempC !== null &&
    row.telemetry.tempC > row.telemetry.thresholds.maxTempC
  ) {
    return {
      tone: "warn",
      title: "Thermal load high",
      detail: `Temperature ${Math.round(row.telemetry.tempC ?? 0)}°C is above the ${row.telemetry.thresholds.maxTempC}°C guard while busy.`,
    };
  }
  return { tone: "none", title: "", detail: "" };
}

export function fleetKpis(rows: FleetRow[]): FleetKpis {
  let totalVramMb = 0;
  let totalRamMb = 0;
  let reliabilitySum = 0;
  let online = 0;
  let idleOnly = 0;
  let busy = 0;
  let pausedOrOffline = 0;
  for (const row of rows) {
    if (row.status === "online") online += 1;
    else if (row.status === "idle_only") idleOnly += 1;
    else if (row.status === "busy") busy += 1;
    else pausedOrOffline += 1;
    reliabilitySum += row.reliabilityBps;
    totalVramMb += row.telemetry.vramTotalMb;
    totalRamMb += row.telemetry.ramTotalMb;
  }
  return {
    totalNodes: rows.length,
    online,
    idleOnly,
    busy,
    pausedOrOffline,
    avgReliabilityBps: rows.length > 0 ? Math.round(reliabilitySum / rows.length) : 0,
    totalVramMb,
    totalRamMb,
  };
}
