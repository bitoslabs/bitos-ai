import type { NodeListing } from "$lib/types";

export type ModeFilter = "all" | "paid" | "free" | "pool";
export type NodeSortKey = "reliability" | "price" | "latency" | "updated";

export interface NodeFilters {
  query: string;
  service: string;
  mode: ModeFilter;
  hardware: string;
  maxPrice: number | null;
  maxLatency: number | null;
  minReliabilityBps: number;
  onlineOnly: boolean;
  sort: NodeSortKey;
}

export const DEFAULT_NODE_FILTERS: NodeFilters = {
  query: "",
  service: "all",
  mode: "all",
  hardware: "all",
  maxPrice: null,
  maxLatency: null,
  minReliabilityBps: 0,
  onlineOnly: false,
  sort: "reliability",
};

export const SERVICE_OPTIONS: Array<{ value: string; label: string }> = [
  { value: "llm-inference", label: "LLM Inference" },
  { value: "image-gen", label: "Image Gen" },
  { value: "embedding", label: "Embeddings" },
  { value: "file-transform", label: "File Transform" },
  { value: "ocr", label: "OCR" },
  { value: "transcribe", label: "Transcribe" },
  { value: "scrape", label: "Web Scrape" },
  { value: "iot-sensor", label: "IoT Sensor" },
  { value: "data-relay", label: "Data Relay" },
  { value: "general-compute", label: "General Compute" },
];

export const HARDWARE_OPTIONS: Array<{ value: string; label: string }> = [
  { value: "gpu", label: "GPU" },
  { value: "apple-m1", label: "Apple M-series" },
  { value: "rpi5", label: "Raspberry Pi 5" },
  { value: "esp32", label: "ESP32" },
  { value: "cpu-x86", label: "x86 CPU" },
];

export const MODE_OPTIONS: Array<{ value: ModeFilter; label: string }> = [
  { value: "all", label: "All modes" },
  { value: "paid", label: "Paid" },
  { value: "free", label: "Free" },
  { value: "pool", label: "Pool / Swarm" },
];

export const SORT_OPTIONS: Array<{ value: NodeSortKey; label: string }> = [
  { value: "reliability", label: "Sort: Reliability" },
  { value: "price", label: "Sort: Price (low → high)" },
  { value: "latency", label: "Sort: Latency (low → high)" },
  { value: "updated", label: "Sort: Recently updated" },
];

export function serviceLabel(service: string): string {
  const match = SERVICE_OPTIONS.find((s) => s.value === service);
  return match?.label ?? service.replace(/-/g, " ");
}

export function hardwareLabel(hardware: string): string {
  const match = HARDWARE_OPTIONS.find((h) => h.value === hardware);
  return match?.label ?? (hardware === "unknown" ? "Unknown hardware" : hardware);
}

export function modeLabel(mode: NodeListing["mode"]): string {
  if (mode === "free") return "Free";
  if (mode === "pool") return "Pool / Swarm";
  if (mode === "paid") return "Paid";
  return "Unspecified";
}

export function isFreeNode(node: NodeListing): boolean {
  return node.priceSats === 0 || node.mode === "free";
}

export function nodeStatusDot(
  status: NodeListing["status"],
): "online" | "busy" | "warn" | "paused" | "offline" {
  switch (status) {
    case "online":
      return "online";
    case "busy":
      return "busy";
    case "idle_only":
      return "warn";
    case "paused":
      return "paused";
    default:
      return "offline";
  }
}

export function nodeStatusLabel(status: NodeListing["status"]): string {
  switch (status) {
    case "online":
      return "Online";
    case "busy":
      return "Busy";
    case "idle_only":
      return "Idle only";
    case "paused":
      return "Paused";
    default:
      return "Offline";
  }
}

/** Reliability bar colour as a semantic CSS variable (never a hardcoded hex). */
export function reliabilityColor(bps: number): string {
  if (bps >= 9700) return "var(--ok)";
  if (bps >= 9300) return "var(--accent)";
  if (bps >= 8800) return "var(--warn)";
  return "var(--err)";
}

export function reliabilityWidth(bps: number): string {
  const pct = Math.max(0, Math.min(100, bps / 100));
  return `${pct}%`;
}

/** Capabilities derived from a node listing for the detail drawer. */
export function nodeCapabilities(node: NodeListing): string[] {
  const caps = new Set<string>();
  if (node.service === "llm-inference") {
    caps.add("streaming SSE");
    caps.add("OpenAI-compatible /v1/chat");
  } else if (node.service === "image-gen") {
    caps.add("image synthesis");
    caps.add("Blossom output");
  } else if (node.service === "iot-sensor") {
    caps.add("sensor query");
    caps.add("kind:5000 / 5050 jobs");
  } else if (node.service === "data-relay") {
    caps.add("event relay");
    caps.add("low-power bridge");
  } else if (node.service === "general-compute") {
    caps.add("general compute");
    caps.add("batch jobs");
  } else if (node.service === "embedding") {
    caps.add("text embeddings");
    caps.add("batch vectors");
  } else if (node.service === "file-transform") {
    caps.add("document transform");
    caps.add("chunked swarm output");
  } else if (node.service === "ocr") {
    caps.add("OCR (lo/th/en)");
    caps.add("Blossom input/output");
  } else if (node.service === "transcribe") {
    caps.add("audio transcription");
    caps.add("SRT / JSON output");
  } else if (node.service === "scrape") {
    caps.add("SSRF-guarded scrape");
    caps.add("Markdown / JSON output");
  }
  if (node.mode === "pool") caps.add("Swarm split payout");
  if (node.mode === "free") caps.add("free community pool");
  if (node.quantizations.length > 0) caps.add(`quantized (${node.quantizations.join(", ")})`);
  return [...caps];
}

export function filterAndSortNodes(nodes: NodeListing[], filters: NodeFilters): NodeListing[] {
  const q = filters.query.trim().toLowerCase();
  const filtered = nodes.filter((node) => {
    if (q) {
      const haystack = [
        node.name,
        node.id,
        node.npub,
        node.service,
        node.hardware,
        node.region ?? "",
        ...node.models,
        ...node.quantizations,
      ]
        .join(" ")
        .toLowerCase();
      if (!haystack.includes(q)) return false;
    }
    if (filters.service !== "all" && node.service !== filters.service) return false;
    if (filters.mode !== "all") {
      if (filters.mode === "free" && !isFreeNode(node)) return false;
      if (filters.mode === "paid" && (node.mode !== "paid" || isFreeNode(node))) return false;
      if (filters.mode === "pool" && node.mode !== "pool") return false;
    }
    if (filters.hardware !== "all" && node.hardware !== filters.hardware) return false;
    if (filters.maxPrice !== null && node.priceSats > filters.maxPrice) return false;
    if (filters.maxLatency !== null) {
      if (node.latencyMs === null || node.latencyMs > filters.maxLatency) return false;
    }
    if (filters.minReliabilityBps > 0 && node.reliabilityBps < filters.minReliabilityBps)
      return false;
    if (filters.onlineOnly && (node.status === "offline" || node.status === "paused")) return false;
    return true;
  });

  const sorted = [...filtered];
  sorted.sort((a, b) => {
    switch (filters.sort) {
      case "price":
        return a.priceSats - b.priceSats || b.reliabilityBps - a.reliabilityBps;
      case "latency":
        return (
          (a.latencyMs ?? Number.POSITIVE_INFINITY) - (b.latencyMs ?? Number.POSITIVE_INFINITY)
        );
      case "updated":
        return b.updatedAt - a.updatedAt;
      default:
        return b.reliabilityBps - a.reliabilityBps || b.updatedAt - a.updatedAt;
    }
  });
  return sorted;
}

export interface NodeStats {
  total: number;
  online: number;
  free: number;
  paid: number;
  pool: number;
  avgReliabilityBps: number;
  avgLatencyMs: number | null;
}

export function computeNodeStats(nodes: NodeListing[]): NodeStats {
  const total = nodes.length;
  let online = 0;
  let free = 0;
  let paid = 0;
  let pool = 0;
  let reliabilitySum = 0;
  let latencySum = 0;
  let latencyCount = 0;
  for (const node of nodes) {
    if (node.status === "online" || node.status === "busy" || node.status === "idle_only")
      online += 1;
    if (node.mode === "pool") pool += 1;
    if (isFreeNode(node)) free += 1;
    else paid += 1;
    reliabilitySum += node.reliabilityBps;
    if (node.latencyMs !== null) {
      latencySum += node.latencyMs;
      latencyCount += 1;
    }
  }
  return {
    total,
    online,
    free,
    paid,
    pool,
    avgReliabilityBps: total > 0 ? Math.round(reliabilitySum / total) : 0,
    avgLatencyMs: latencyCount > 0 ? Math.round(latencySum / latencyCount) : null,
  };
}
