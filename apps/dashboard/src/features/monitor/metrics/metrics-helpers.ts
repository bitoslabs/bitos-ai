/** Helpers for extracting derived series from Prometheus text metrics. */

export interface MetricSnapshot {
  requestsTotal: number;
  tokensTotal: number;
  activeRequests: number | null;
  queueDepth: number | null;
  loadedModels: number | null;
  latencyP50Ms: number | null;
  latencyP95Ms: number | null;
}

export interface MetricSample {
  at: number;
  requestsPerSec: number | null;
  tokensPerSec: number | null;
  latencyP50Ms: number | null;
  latencyP95Ms: number | null;
  activeRequests: number | null;
  queueDepth: number | null;
  loadedModels: number | null;
}

export interface MetricNameSummary {
  name: string;
  series: number;
}

export function metricBaseName(key: string): string {
  const brace = key.indexOf("{");
  return brace === -1 ? key : key.slice(0, brace);
}

function sumSeries(raw: Record<string, number>, names: string[]): number | null {
  let found = false;
  let sum = 0;
  for (const [key, value] of Object.entries(raw)) {
    if (!names.includes(metricBaseName(key))) continue;
    if (!Number.isFinite(value)) continue;
    found = true;
    sum += value;
  }
  return found ? sum : null;
}

function findGauge(raw: Record<string, number>, names: string[]): number | null {
  for (const name of names) {
    if (Object.prototype.hasOwnProperty.call(raw, name) && Number.isFinite(raw[name]))
      return raw[name];
    for (const [key, value] of Object.entries(raw)) {
      if (metricBaseName(key) === name && Number.isFinite(value)) return value;
    }
  }
  return null;
}

function parseBucketBound(rawBound: string): number | null {
  const value = rawBound.trim();
  if (value === "+Inf" || value === "Inf" || value === "inf") return Number.POSITIVE_INFINITY;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

/**
 * Compute a quantile (0..1) from Prometheus histogram buckets.
 * Sums cumulative buckets across label sets, then linearly interpolates.
 */
export function histogramQuantile(
  raw: Record<string, number>,
  metricBase: string,
  quantile: number,
): number | null {
  const bucketName = `${metricBase}_bucket`;
  const lePattern = /le="([^"]+)"/;
  const aggregated = new Map<number, number>();
  let sawBucket = false;

  for (const [key, value] of Object.entries(raw)) {
    if (metricBaseName(key) !== bucketName) continue;
    if (!Number.isFinite(value)) continue;
    const match = key.match(lePattern);
    if (!match) continue;
    const bound = parseBucketBound(match[1]);
    if (bound === null) continue;
    sawBucket = true;
    aggregated.set(bound, (aggregated.get(bound) ?? 0) + value);
  }
  if (!sawBucket || aggregated.size === 0) return null;

  const buckets = [...aggregated.entries()]
    .map(([le, count]) => ({ le, count }))
    .sort((a, b) => a.le - b.le);

  const infBucket = buckets.find((b) => b.le === Number.POSITIVE_INFINITY);
  const total = infBucket?.count ?? buckets[buckets.length - 1]?.count ?? 0;
  if (!(total > 0)) return null;

  const target = quantile * total;
  let prevLe = 0;
  let prevCount = 0;
  for (const bucket of buckets) {
    if (!Number.isFinite(bucket.le)) return prevLe;
    if (bucket.count >= target) {
      const span = bucket.count - prevCount;
      if (span <= 0) return bucket.le;
      const fraction = (target - prevCount) / span;
      return prevLe + fraction * (bucket.le - prevLe);
    }
    prevLe = bucket.le;
    prevCount = bucket.count;
  }
  return prevLe;
}

function extractLatency(raw: Record<string, number>): { p50: number | null; p95: number | null } {
  const histogramCandidates: Array<{ base: string; scale: number }> = [
    { base: "bitos_request_duration_seconds", scale: 1000 },
    { base: "bitos_request_latency_seconds", scale: 1000 },
    { base: "bitos_request_latency_ms", scale: 1 },
    { base: "http_request_duration_seconds", scale: 1000 },
  ];
  for (const candidate of histogramCandidates) {
    const p50 = histogramQuantile(raw, candidate.base, 0.5);
    const p95 = histogramQuantile(raw, candidate.base, 0.95);
    if (p50 !== null || p95 !== null) {
      return {
        p50: p50 === null ? null : p50 * candidate.scale,
        p95: p95 === null ? null : p95 * candidate.scale,
      };
    }
  }
  const gaugeP50 = findGauge(raw, [
    "bitos_request_latency_ms",
    "bitos_latency_p50_ms",
    "bitos_request_latency_p50_ms",
    "bitos_request_latency_ms_p50",
  ]);
  const gaugeP95 = findGauge(raw, [
    "bitos_latency_p95_ms",
    "bitos_request_latency_p95_ms",
    "bitos_request_latency_ms_p95",
  ]);
  return { p50: gaugeP50, p95: gaugeP95 };
}

export function extractSnapshot(raw: Record<string, number>): MetricSnapshot {
  const requestsFromCounter = sumSeries(raw, ["bitos_requests_total", "http_requests_total"]);
  const requestsFromHistogram = sumSeries(raw, ["bitos_request_duration_seconds_count"]);
  const requestsTotal = requestsFromCounter ?? requestsFromHistogram ?? 0;

  const tokensTotal = sumSeries(raw, [
    "bitos_tokens_total",
    "bitos_tokens_generated_total",
    "bitos_tokens_processed_total",
  ]);

  const activeRequests = findGauge(raw, ["bitos_active_requests", "bitos_active_requests_total"]);
  const queueDepth = findGauge(raw, ["bitos_queue_depth", "bitos_queue_size"]);
  const loadedModels = findGauge(raw, [
    "bitos_loaded_models",
    "bitos_models_loaded",
    "bitos_loaded_models_count",
  ]);
  const latency = extractLatency(raw);

  return {
    requestsTotal,
    tokensTotal: tokensTotal ?? 0,
    activeRequests,
    queueDepth,
    loadedModels,
    latencyP50Ms: latency.p50,
    latencyP95Ms: latency.p95,
  };
}

export function computeRates(
  prev: { at: number; snapshot: MetricSnapshot } | null,
  next: MetricSnapshot,
  at: number,
): { requestsPerSec: number | null; tokensPerSec: number | null } {
  if (!prev) return { requestsPerSec: null, tokensPerSec: null };
  const dt = (at - prev.at) / 1000;
  if (!(dt > 0)) return { requestsPerSec: null, tokensPerSec: null };
  const requestDelta = next.requestsTotal - prev.snapshot.requestsTotal;
  const tokenDelta = next.tokensTotal - prev.snapshot.tokensTotal;
  return {
    requestsPerSec: requestDelta >= 0 ? requestDelta / dt : null,
    tokensPerSec: tokenDelta >= 0 ? tokenDelta / dt : null,
  };
}

export function listMetricNames(raw: Record<string, number>): MetricNameSummary[] {
  const counts = new Map<string, number>();
  for (const key of Object.keys(raw)) {
    const base = metricBaseName(key);
    counts.set(base, (counts.get(base) ?? 0) + 1);
  }
  return [...counts.entries()]
    .map(([name, series]) => ({ name, series }))
    .sort((a, b) => a.name.localeCompare(b.name));
}

export function formatUptime(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds) || seconds < 0) return "—";
  const total = Math.floor(seconds);
  const days = Math.floor(total / 86400);
  const hours = Math.floor((total % 86400) / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (days > 0) return `${days}d ${hours}h ${String(minutes).padStart(2, "0")}m`;
  if (hours > 0)
    return `${hours}h ${String(minutes).padStart(2, "0")}m ${String(secs).padStart(2, "0")}s`;
  if (minutes > 0) return `${minutes}m ${String(secs).padStart(2, "0")}s`;
  return `${secs}s`;
}

/** Extract uptime seconds from loose health/node payloads when a node reports it. */
export function extractUptimeSeconds(payload: unknown): number | null {
  if (!payload || typeof payload !== "object") return null;
  const record = payload as Record<string, unknown>;
  const directKeys = ["uptime_secs", "uptime_seconds", "uptime_s", "uptime"];
  for (const key of directKeys) {
    const value = record[key];
    if (typeof value === "number" && Number.isFinite(value) && value >= 0) return value;
  }
  const msKeys = ["uptime_ms", "uptime_millis"];
  for (const key of msKeys) {
    const value = record[key];
    if (typeof value === "number" && Number.isFinite(value) && value >= 0) return value / 1000;
  }
  for (const nestedKey of ["node", "process", "runtime", "system"]) {
    const nested = record[nestedKey];
    if (nested && typeof nested === "object") {
      const nestedResult = extractUptimeSeconds(nested);
      if (nestedResult !== null) return nestedResult;
    }
  }
  return null;
}

export function errorMessage(error: unknown, fallback = "Request failed"): string {
  if (error instanceof Error && error.message) return error.message;
  if (typeof error === "string" && error) return error;
  return fallback;
}

/** Resolve an arbitrary promise with a timeout so hung requests do not block polling. */
export function withTimeout<T>(promise: Promise<T>, timeoutMs: number): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("request timed out")), timeoutMs);
    promise.then(
      (value) => {
        clearTimeout(timer);
        resolve(value);
      },
      (error: unknown) => {
        clearTimeout(timer);
        reject(error);
      },
    );
  });
}
