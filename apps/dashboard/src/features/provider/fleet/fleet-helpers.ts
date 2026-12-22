import type { NodeListing, NodeStatusResponse } from "$lib/types";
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
  cpuPercent: number;
  cpuCores: number;
  ramUsedMb: number;
  ramTotalMb: number;
  vramUsedMb: number;
  vramTotalMb: number;
  vramUnified: boolean;
  tempC: number;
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

export function buildLiveSnapshot(raw: NodeStatusResponse, fetchedAt: number): LiveSnapshot {
  const hw = raw.hardware && typeof raw.hardware === "object" ? raw.hardware : null;
  const hardware = hw
    ? {
        cpuArch: typeof hw.cpu_arch === "string" ? hw.cpu_arch : null,
        cpuModel: typeof hw.cpu_model === "string" ? hw.cpu_model : null,
        cores: typeof hw.cores === "number" ? hw.cores : null,
        ramMb: typeof hw.ram_mb === "number" ? hw.ram_mb : null,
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
    error,
  };
}

export function deriveTelemetry(
  node: NodeListing,
  override: TelemetryOverride = {},
): FleetTelemetry {
  const profile = hardwareProfile(node.hardware);
  const ramTotalMb = Math.max(override.ramTotalMb ?? profile.ramMb, 0.25);
  const thresholds: FleetThresholds = {
    maxCpuPercent: override.thresholds?.maxCpuPercent ?? 50,
    maxRamMb: Math.min(override.thresholds?.maxRamMb ?? 2048, Math.max(ramTotalMb, 0.25)),
    maxTempC: override.thresholds?.maxTempC ?? 70,
  };
  const rand = (salt: string): number => unitFromHash(node.id, salt);
  let cpuPercent = 0;
  let ramRatio = 0;
  let tempC = 24;
  let vramRatio = 0;

  if (node.status === "idle_only") {
    cpuPercent = 2 + rand("cpu") * 8;
    ramRatio = 0.2 + rand("ram") * 0.18;
    tempC = 32 + rand("temp") * 10;
    vramRatio = 0.14 + rand("vram") * 0.12;
  } else if (node.status === "busy") {
    cpuPercent = 58 + rand("cpu") * 28;
    ramRatio = 0.56 + rand("ram") * 0.26;
    tempC = 58 + rand("temp") * 15;
    vramRatio = 0.55 + rand("vram") * 0.28;
  } else if (node.status === "paused") {
    cpuPercent = 18 + rand("cpu") * 35;
    ramRatio = 0.42 + rand("ram") * 0.25;
    tempC = 68 + rand("temp") * 11;
    vramRatio = 0.32 + rand("vram") * 0.22;
  } else if (node.status === "online") {
    cpuPercent = 8 + rand("cpu") * 26;
    ramRatio = 0.28 + rand("ram") * 0.26;
    tempC = 38 + rand("temp") * 16;
    vramRatio = 0.26 + rand("vram") * 0.2;
  } else {
    cpuPercent = 0;
    ramRatio = 0;
    tempC = 24;
    vramRatio = 0;
  }

  const vramTotalMb = Math.max(override.vramTotalMb ?? profile.vramMb, 0);
  const ramUsedMb = ramTotalMb * ramRatio;
  const vramUnified = profile.unified && vramTotalMb === 0;
  const vramUsedMb = vramUnified ? ramUsedMb * 0.55 : vramTotalMb > 0 ? vramTotalMb * vramRatio : 0;

  const latencyPenalty = node.latencyMs ? clamp(node.latencyMs / 40, 0, 12) : 4;
  const busyBonus = node.status === "busy" ? 4 : 0;
  const computeScore = clamp(
    Math.round(profile.baseScore * (node.reliabilityBps / 10_000) - latencyPenalty + busyBonus),
    0,
    100,
  );

  const layerSlices = ["layers 0–2", "layers 3–4", "layers 5–6"];
  let layerSlice = layerSlices[hashString(node.id) % layerSlices.length];
  if (node.hardware === "esp32") layerSlice = "sensor bridge · no layers";
  else if (node.hardware === "gpu") layerSlice = "all layers 0–6";

  const activeModel =
    override.activeModel ??
    node.models[0] ??
    (node.hardware === "esp32" ? "MQTT / Serial bridge" : "bitos-seed-nano");
  const live = override.live === true;

  return {
    cpuPercent,
    cpuCores: override.cores ?? profile.cores,
    ramUsedMb,
    ramTotalMb,
    vramUsedMb,
    vramTotalMb,
    vramUnified,
    tempC,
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
    if (telemetry.tempC >= telemetry.thresholds.maxTempC) return "thermal";
    if (telemetry.cpuPercent >= telemetry.thresholds.maxCpuPercent) return "load";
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

  const cpuOver = t.cpuPercent > th.maxCpuPercent;
  const cpuNear = t.cpuPercent >= th.maxCpuPercent * 0.9;
  let cpuTone: MetricTone = "normal";
  if (offline) cpuTone = "muted";
  else if (row.pauseReason === "load") cpuTone = "err";
  else if (cpuOver) cpuTone = "warn";
  else if (cpuNear) cpuTone = "warn";

  const ramPercent = t.ramTotalMb > 0 ? clamp((t.ramUsedMb / t.ramTotalMb) * 100, 0, 100) : 0;
  const ramGuardPercent =
    t.ramTotalMb > 0 ? clamp((th.maxRamMb / t.ramTotalMb) * 100, 0, 100) : 100;
  const ramOver = t.ramUsedMb > th.maxRamMb + 0.0001;
  let ramTone: MetricTone = "normal";
  if (offline) ramTone = "muted";
  else if (ramOver) ramTone = "warn";
  else if (ramPercent >= 90) ramTone = "warn";

  let vram: FleetMetric;
  if (t.vramUnified) {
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
  } else if (t.vramTotalMb > 0) {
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
  } else {
    vram = {
      key: "vram",
      label: "VRAM",
      value: "CPU only",
      percent: 0,
      thresholdPercent: null,
      hint: "no dedicated VRAM",
      flag: null,
      tone: "muted",
    };
  }

  const tempOver = t.tempC > th.maxTempC;
  const tempNear = t.tempC >= th.maxTempC - 4;
  let tempTone: MetricTone = "normal";
  if (offline) tempTone = "muted";
  else if (row.pauseReason === "thermal") tempTone = "err";
  else if (tempOver) tempTone = "warn";
  else if (tempNear) tempTone = "warn";

  return [
    {
      key: "cpu",
      label: "CPU",
      value: offline ? "—" : `${Math.round(t.cpuPercent)}%`,
      percent: clamp(t.cpuPercent, 0, 100),
      thresholdPercent: th.maxCpuPercent,
      hint: `guard ≤ ${th.maxCpuPercent}% · ${t.cpuCores} cores`,
      flag: offline ? null : cpuOver ? "over guard" : cpuTone === "warn" ? "near guard" : null,
      tone: cpuTone,
    },
    {
      key: "ram",
      label: "RAM",
      value: offline ? "—" : `${formatMemMb(t.ramUsedMb)} / ${formatMemMb(t.ramTotalMb)}`,
      percent: offline ? 0 : ramPercent,
      thresholdPercent: ramGuardPercent,
      hint: `guard ≤ ${formatMemMb(th.maxRamMb)}`,
      flag: offline ? null : ramOver ? "over guard" : null,
      tone: ramTone,
    },
    vram,
    {
      key: "temp",
      label: "Temp",
      value: offline ? "—" : `${Math.round(t.tempC)}°C`,
      percent: offline ? 0 : clamp(t.tempC, 0, 100),
      thresholdPercent: th.maxTempC,
      hint: `guard ≤ ${th.maxTempC}°C`,
      flag: offline ? null : tempOver ? "over guard" : tempTone === "warn" ? "near guard" : null,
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
        detail: `Temperature ${Math.round(row.telemetry.tempC)}°C exceeds the ${row.telemetry.thresholds.maxTempC}°C idle-guard threshold.`,
      };
    }
    if (row.pauseReason === "load") {
      return {
        tone: "warn",
        title: "Load pause",
        detail: `CPU ${Math.round(row.telemetry.cpuPercent)}% is above the ${row.telemetry.thresholds.maxCpuPercent}% idle-guard threshold.`,
      };
    }
    return { tone: "warn", title: "Paused", detail: "Worker paused by the idle guard." };
  }
  if (row.status === "busy" && row.telemetry.tempC > row.telemetry.thresholds.maxTempC) {
    return {
      tone: "warn",
      title: "Thermal load high",
      detail: `Temperature ${Math.round(row.telemetry.tempC)}°C is above the ${row.telemetry.thresholds.maxTempC}°C guard while busy.`,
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
