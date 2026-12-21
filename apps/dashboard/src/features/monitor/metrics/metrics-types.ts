export interface LiveHealthState {
  checked: boolean;
  ok: boolean;
  status: string;
  version: string | null;
  service: string | null;
  latencyMs: number | null;
  error: string | null;
  checkedAt: number | null;
}

export interface ReadyHealthState {
  checked: boolean;
  ok: boolean;
  status: string;
  detail: string;
  httpStatus: number | null;
  error: string | null;
}

export type MetricsScrapeStatus = "idle" | "enabled" | "disabled" | "forbidden" | "error";

export interface MetricsScrapeState {
  status: MetricsScrapeStatus;
  httpStatus: number | null;
  error: string | null;
  lastFetchedAt: number | null;
  seriesCount: number;
}
