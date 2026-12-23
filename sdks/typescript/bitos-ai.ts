// BitOS Intelligence thin TypeScript SDK client (T-11.4).
// Targets the OpenAI-compatible HTTP API (`bitos-ai-api`) and Nostr NIP-90 DVMs.
// Uses only Node.js built-ins and Web standard `fetch`, `TextDecoder`, and `WebSocket`.

import { createHash, randomBytes } from "node:crypto";
import * as http from "node:http";
import * as https from "node:https";

export interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
}

export interface ChatOptions {
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  minP?: number;
  repetitionPenalty?: number;
  frequencyPenalty?: number;
  presencePenalty?: number;
  seed?: number;
  stop?: string[];
  model?: string;
}

export interface ChatReply {
  text: string;
  model: string;
  promptTokens: number;
  completionTokens: number;
  finishReason: string;
}

export interface CompletionReply {
  text: string;
  model: string;
  promptTokens: number;
  completionTokens: number;
  finishReason: string;
}

export type EmbeddingInput = string | string[];

export interface EmbeddingOptions {
  model?: string;
  pooling?: "mean" | "last_token";
  normalize?: boolean;
}

export interface EmbeddingObject {
  object: string;
  index: number;
  embedding: number[];
}

export interface EmbeddingUsage {
  prompt_tokens: number;
  total_tokens: number;
}

export interface EmbeddingResponse {
  object: string;
  data: EmbeddingObject[];
  model: string;
  usage: EmbeddingUsage;
}

export interface ServerHealth {
  status: string;
  service: string;
  version: string;
}

export type PaymentRail = "Lightning" | { Cashu: { mint_url: string } };

export type WorkerStatus =
  | "Available"
  | "Busy"
  | "Paused"
  | "Offline"
  | "Quarantined";

export type ServiceMode = "paid" | "free" | "pool";

export type PricingUnit = "per_1k_tokens" | "per_request" | "per_sec" | "free";

export interface ServicePricing {
  amount_msats: number;
  unit: PricingUnit;
}

export type EscrowState = "Held" | "Released" | "Refunded";

export interface TokenEstimate {
  input_tokens: number;
  max_output_tokens: number;
}

export interface JobRequirements {
  model: string;
  quantization?: string | null;
  min_vram_mb: number;
  max_latency_ms?: number | null;
  max_price_msats_per_1k_tokens?: number | null;
  min_compute_score?: number | null;
}

export interface WorkerProfile {
  worker_id: string;
  models: string[];
  quantizations: string[];
  vram_mb: number;
  ram_mb: number;
  compute_score: number;
  latency_ms: number;
  price_msats_per_1k_tokens: number;
  payment_rails: PaymentRail[];
  status: WorkerStatus;
  updated_at_ms: number;
  reliability_bps: number;
  service_types?: string[];
  mode?: ServiceMode;
  pricing?: ServicePricing;
  hardware_class?: string;
}

export interface MarketplaceJobRequest {
  job_id: string;
  requester_id: string;
  requirements: JobRequirements;
  tokens: TokenEstimate;
  max_budget_msats: number;
  payment_rail: PaymentRail;
  max_wait_ms?: number | null;
  created_at_ms: number;
}

export interface WorkerQuote {
  worker_id: string;
  estimated_cost_msats: number;
  estimated_latency_ms: number;
  composite_score: number;
}

export interface JobAssignment {
  job_id: string;
  worker_id: string;
  quoted_cost_msats: number;
  payment_rail: PaymentRail;
  estimated_latency_ms: number;
  composite_score: number;
  alternatives: WorkerQuote[];
}

export interface EscrowEntry {
  job_id: string;
  requester_id: string;
  worker_id: string;
  rail: PaymentRail;
  locked_msats: number;
  settled_msats: number;
  state: EscrowState;
  created_at_ms: number;
  updated_at_ms: number;
  settlement_ref: string | null;
}

export interface SettlementRecord {
  job_id: string;
  requester_id: string;
  worker_id: string;
  rail: PaymentRail;
  settled_msats: number;
  proof_reference: string;
  settled_at_ms: number;
}

export interface MarketplaceJobs {
  active: JobAssignment[];
  settlements: SettlementRecord[];
}

export interface MarketplaceJobReceipt {
  assignment: JobAssignment;
  escrow: EscrowEntry;
}

export interface MarketplaceDeposit {
  owner_id: string;
  available_msats: number;
}

export interface MarketplaceTick {
  offline_workers: string[];
  refunded_escrows: EscrowEntry[];
}

export interface MarketplaceCompleteJobPayload {
  actual_cost_msats: number;
  actual_latency_ms: number;
  settlement_ref: string;
  now_ms?: number;
}

export interface MarketplaceFailJobPayload {
  reason: string;
  actual_latency_ms?: number;
  now_ms?: number;
}

export interface MarketplaceDepositRequest {
  owner_id: string;
  rail: PaymentRail;
  amount_msats: number;
  now_ms?: number;
}

export interface MarketplaceTickRequest {
  heartbeat_timeout_ms: number;
  escrow_timeout_ms: number;
  now_ms?: number;
}

export interface SplitParticipant {
  worker_id: string;
  weight: number;
  free_contribution?: boolean;
}

export interface SplitShare {
  worker_id: string;
  weight: number;
  free_contribution: boolean;
  payout_msats: number;
  zap_tip_msats: number;
}

export interface SplitSettlement {
  job_id: string;
  rail: PaymentRail;
  locked_msats: number;
  distributed_msats: number;
  refunded_msats: number;
  zap_tips_msats: number;
  shares: SplitShare[];
  remainder_policy: string;
  settlement_ref: string | null;
  created_at_ms: number;
}

export interface SwarmProgress {
  chunk_index: number;
  chunk_verified: boolean;
  verified_chunks: number;
  total_chunks: number;
  job_complete: boolean;
}

export interface NodeHardwareSummary {
  cpu_arch: string;
  cpu_model: string;
  cores: number;
  ram_mb: number;
}

export interface NodeLoadedModelStatus {
  id: string;
  adapter: string | null;
  idle_secs: number;
  age_secs: number;
}

export interface NodeModelsStatus {
  default_model: string;
  loaded_count: number;
  max_loaded_models: number;
  keep_alive_secs: number | null;
  loaded: NodeLoadedModelStatus[];
}

export interface LruState {
  policy: string;
  enabled: boolean;
  max_loaded_models: number;
  keep_alive_secs: number | null;
}

export type WorkerIdleGuardState = "inactive" | "active" | "draining" | "paused";

export interface WorkerRuntimeStats {
  jobs_accepted: number;
  jobs_completed: number;
  jobs_failed: number;
  jobs_rejected: number;
  pauses: number;
  resumes: number;
}

export interface WorkerGuardConfig {
  idle_only: boolean;
  max_cpu_percent: number;
  max_ram_mb: number;
  max_vram_mb: number;
  max_temp_celsius: number;
  pause_on_battery: boolean;
  min_user_idle_secs: number;
}

export interface WorkerIdleGuardStatus {
  available: boolean;
  state: WorkerIdleGuardState;
  accept_new_jobs: boolean;
  in_flight_jobs: number;
  stats: WorkerRuntimeStats;
  config: WorkerGuardConfig | null;
}

export type RelayConnectionStatus = "connected" | "disconnected" | "backoff";

export interface RelayStatusItem {
  url: string;
  status: RelayConnectionStatus;
  attempt: number;
  consecutive_failures: number;
  last_error: string | null;
}

export interface RelaysStatus {
  total: number;
  connected: number;
  items: RelayStatusItem[];
}

export interface NodeStatus {
  status: string;
  service: string;
  version: string;
  readiness: string;
  hardware: NodeHardwareSummary;
  models: NodeModelsStatus;
  lru: LruState;
  worker: WorkerIdleGuardStatus;
  relays: RelaysStatus;
  npub: string | null;
}

export interface PaymentsLedgerSummary {
  escrow_count: number;
  held_escrow_count: number;
  released_escrow_count: number;
  refunded_escrow_count: number;
  total_locked_msats: number;
  total_settled_msats: number;
  total_held_msats: number;
  total_refunded_msats: number;
  settlement_count: number;
  split_settlement_count: number;
  split_distributed_msats: number;
  split_refunded_msats: number;
  split_zap_tips_msats: number;
}

export interface PaymentsLedger {
  escrow_entries: EscrowEntry[];
  settlements: SettlementRecord[];
  split_settlements: SplitSettlement[];
  summary: PaymentsLedgerSummary;
}

export type MarketplaceEventType =
  | "worker_updated"
  | "job_updated"
  | "chunk_progress"
  | "settlement_recorded"
  | "relay_status";

export interface WorkerUpdatedEvent {
  type: "worker_updated";
  action: string;
  worker_id: string;
  worker?: WorkerProfile;
  timestamp_ms: number;
}

export interface JobUpdatedEvent {
  type: "job_updated";
  action: string;
  job_id: string;
  assignment?: JobAssignment;
  escrow?: EscrowEntry;
  swarm_job?: Record<string, unknown>;
  timestamp_ms: number;
}

export interface ChunkProgressEvent {
  type: "chunk_progress";
  job_id: string;
  chunk_index: number;
  worker_id?: string;
  chunk_verified: boolean;
  verified_chunks: number;
  total_chunks: number;
  job_complete: boolean;
  timestamp_ms: number;
}

export interface SettlementRecordedEvent {
  type: "settlement_recorded";
  record?: SettlementRecord;
  split_settlement?: SplitSettlement;
  timestamp_ms: number;
}

export interface RelayStatusEvent {
  type: "relay_status";
  relays: RelaysStatus;
  timestamp_ms: number;
}

export type MarketplaceEvent =
  | WorkerUpdatedEvent
  | JobUpdatedEvent
  | ChunkProgressEvent
  | SettlementRecordedEvent
  | RelayStatusEvent;

export interface MarketplaceEventsOptions {
  signal?: AbortSignal;
  lastEventId?: string;
  reconnect?: boolean;
  reconnectDelayMs?: number;
  maxReconnects?: number;
}

export interface AdminStatus {
  status: string;
  service: string;
  version: string;
  model: string;
  loaded_models: number;
  readiness: string;
  metrics_enabled: boolean;
}

export interface LoadedModelStatus {
  id: string;
  adapter?: string | null;
  idle_secs: number;
  age_secs: number;
}

export interface ModelRuntimeStatus {
  default_model: string;
  max_loaded_models: number;
  keep_alive_secs?: number | null;
  loaded: LoadedModelStatus[];
}

export interface AdminModelRequest {
  model: string;
  lora_adapter?: string;
}

export class SdkError extends Error {
  status: number | undefined;

  constructor(message: string, status?: number) {
    super(message);
    this.name = "SdkError";
    this.status = status;
    Object.setPrototypeOf(this, new.target.prototype);
  }
}

function errorMessage(error: unknown): string {
  if (error instanceof Error) {
    return error.message;
  }
  return String(error);
}

function normalizeChatMessages(messages: ChatMessage[] | string): ChatMessage[] {
  if (typeof messages === "string") {
    if (messages.length === 0) {
      throw new SdkError("messages must not be empty");
    }
    return [{ role: "user", content: messages }];
  }
  if (!Array.isArray(messages) || messages.length === 0) {
    throw new SdkError("messages must not be empty");
  }
  const normalized: ChatMessage[] = [];
  for (const message of messages) {
    if (
      !message ||
      typeof message.role !== "string" ||
      typeof message.content !== "string"
    ) {
      throw new SdkError("invalid chat message");
    }
    normalized.push({ role: message.role, content: message.content });
  }
  return normalized;
}

function encodePathId(value: string, label: string): string {
  if (typeof value !== "string" || value.trim().length === 0) {
    throw new SdkError(`${label} must not be empty`);
  }
  return encodeURIComponent(value);
}

function requireNonEmptyString(value: string, label: string): string {
  if (typeof value !== "string" || value.trim().length === 0) {
    throw new SdkError(`${label} must not be empty`);
  }
  return value;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function parseModelRuntimeStatus(
  data: Record<string, unknown>,
  context: string,
): ModelRuntimeStatus {
  if (
    typeof data.default_model !== "string" ||
    typeof data.max_loaded_models !== "number" ||
    !Array.isArray(data.loaded) ||
    data.loaded.some(
      (entry) => !isRecord(entry) || typeof entry.id !== "string",
    )
  ) {
    throw new SdkError(`Malformed ${context} response`);
  }
  return data as unknown as ModelRuntimeStatus;
}

interface SseFrame {
  event: string;
  data: string;
  id?: string;
}

class SseFrameParser {
  private buffer = "";
  private eventName: string | null = null;
  private dataLines: string[] = [];
  private lastEventId: string | undefined = undefined;

  feed(text: string, final: boolean = false): SseFrame[] {
    this.buffer += text;
    const frames: SseFrame[] = [];
    while (true) {
      const newline = this.buffer.indexOf("\n");
      if (newline === -1) {
        break;
      }
      let line = this.buffer.slice(0, newline);
      this.buffer = this.buffer.slice(newline + 1);
      if (line.endsWith("\r")) {
        line = line.slice(0, -1);
      }
      this.processLine(line, frames);
    }
    if (final && this.buffer.length > 0) {
      let line = this.buffer;
      this.buffer = "";
      if (line.endsWith("\r")) {
        line = line.slice(0, -1);
      }
      this.processLine(line, frames);
      this.dispatch(frames);
    }
    return frames;
  }

  private processLine(line: string, frames: SseFrame[]): void {
    if (line.length === 0) {
      this.dispatch(frames);
      return;
    }
    if (line.startsWith(":")) {
      return;
    }
    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) {
      value = value.slice(1);
    }
    if (field === "event") {
      this.eventName = value;
    } else if (field === "data") {
      this.dataLines.push(value);
    } else if (field === "id") {
      this.lastEventId = value.length > 0 ? value : undefined;
    }
  }

  private dispatch(frames: SseFrame[]): void {
    if (this.dataLines.length === 0) {
      this.eventName = null;
      return;
    }
    frames.push({
      event: this.eventName ?? "message",
      data: this.dataLines.join("\n"),
      id: this.lastEventId,
    });
    this.eventName = null;
    this.dataLines = [];
  }
}

const MARKETPLACE_EVENT_TYPES = new Set<string>([
  "worker_updated",
  "job_updated",
  "chunk_progress",
  "settlement_recorded",
  "relay_status",
]);

function parseMarketplaceEvent(frame: SseFrame): MarketplaceEvent | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(frame.data);
  } catch {
    throw new SdkError("Malformed SSE chunk in marketplace events stream");
  }
  if (!isRecord(parsed)) {
    throw new SdkError("Malformed SSE chunk in marketplace events stream");
  }
  const type = typeof parsed.type === "string" ? parsed.type : frame.event;
  if (!MARKETPLACE_EVENT_TYPES.has(type)) {
    return null;
  }
  if (typeof parsed.timestamp_ms !== "number") {
    throw new SdkError("Malformed marketplace event: missing timestamp_ms");
  }
  const normalized = { ...parsed, type };
  return normalized as unknown as MarketplaceEvent;
}

async function waitMs(delayMs: number): Promise<void> {
  if (!(delayMs > 0)) {
    return;
  }
  await new Promise<void>((resolve) => setTimeout(resolve, delayMs));
}

export class BitosClient {
  baseUrl: string;
  apiKey: string | null;
  model: string | null;

  constructor(
    baseUrl: string = "http://127.0.0.1:8080",
    apiKey: string | null = null,
    model: string | null = null,
  ) {
    if (typeof baseUrl !== "string" || baseUrl.trim().length === 0) {
      throw new SdkError("Invalid base URL: expected an http:// URL");
    }
    let parsed: URL;
    try {
      parsed = new URL(baseUrl);
    } catch {
      throw new SdkError("Invalid base URL: expected an http:// URL");
    }
    if (parsed.protocol !== "http:") {
      throw new SdkError("Invalid base URL: only http:// URLs are supported");
    }
    const path = parsed.pathname.replace(/\/+$/, "");
    this.baseUrl = `${parsed.origin}${path}`;
    this.apiKey = apiKey ?? null;
    this.model = model ?? null;
  }

  buildHeaders(extra: Record<string, string> = {}): Record<string, string> {
    const headers: Record<string, string> = { ...extra };
    if (this.apiKey !== null && this.apiKey !== undefined && this.apiKey.length > 0) {
      headers.Authorization = `Bearer ${this.apiKey}`;
    }
    return headers;
  }

  buildOptionsBody(options: ChatOptions | undefined, stream: boolean): Record<string, unknown> {
    const opts = options ?? {};
    const body: Record<string, unknown> = {
      max_tokens: opts.maxTokens ?? 256,
      stream,
    };
    const model = opts.model ?? this.model;
    if (model !== null && model !== undefined) {
      body.model = model;
    }
    if (opts.temperature !== undefined) {
      body.temperature = opts.temperature;
    }
    if (opts.topP !== undefined) {
      body.top_p = opts.topP;
    }
    if (opts.topK !== undefined) {
      body.top_k = opts.topK;
    }
    if (opts.minP !== undefined) {
      body.min_p = opts.minP;
    }
    if (opts.repetitionPenalty !== undefined) {
      body.repetition_penalty = opts.repetitionPenalty;
    }
    if (opts.frequencyPenalty !== undefined) {
      body.frequency_penalty = opts.frequencyPenalty;
    }
    if (opts.presencePenalty !== undefined) {
      body.presence_penalty = opts.presencePenalty;
    }
    if (opts.seed !== undefined) {
      body.seed = opts.seed;
    }
    if (opts.stop !== undefined) {
      body.stop = opts.stop;
    }
    return body;
  }

  async readError(response: Response): Promise<SdkError> {
    let raw = "";
    try {
      raw = await response.text();
    } catch {
      raw = "";
    }
    const fallback = raw.trim() || `HTTP ${response.status}`;
    let message = fallback;
    if (raw.length > 0) {
      try {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === "object") {
          const error = (parsed as Record<string, unknown>).error;
          if (error && typeof error === "object" && typeof (error as Record<string, unknown>).message === "string") {
            const detail = ((error as Record<string, unknown>).message as string).trim();
            if (detail.length > 0) {
              message = detail;
            }
          } else if (typeof error === "string" && error.trim().length > 0) {
            message = error;
          } else if (typeof (parsed as Record<string, unknown>).message === "string") {
            const detail = ((parsed as Record<string, unknown>).message as string).trim();
            if (detail.length > 0) {
              message = detail;
            }
          }
        }
      } catch {
        // Use raw response text as the error message.
      }
    }
    return new SdkError(message, response.status);
  }

  async request(path: string, init: RequestInit): Promise<Response> {
    let response: Response;
    try {
      response = await fetch(`${this.baseUrl}${path}`, init);
    } catch (error) {
      throw new SdkError(`Request failed: ${errorMessage(error)}`);
    }
    if (response.status < 200 || response.status >= 300) {
      throw await this.readError(response);
    }
    return response;
  }

  async readJson(response: Response, context: string): Promise<Record<string, unknown>> {
    let raw: string;
    try {
      raw = await response.text();
    } catch (error) {
      throw new SdkError(`Failed to read ${context} response: ${errorMessage(error)}`);
    }
    let parsed: unknown;
    try {
      parsed = JSON.parse(raw);
    } catch {
      throw new SdkError(`Invalid JSON in ${context} response`);
    }
    if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new SdkError(`Malformed ${context} response`);
    }
    return parsed as Record<string, unknown>;
  }

  async health(): Promise<ServerHealth> {
    const response = await this.request("/health", {
      method: "GET",
      headers: this.buildHeaders({ Accept: "application/json" }),
    });
    const data = await this.readJson(response, "health");
    if (
      typeof data.status !== "string" ||
      typeof data.service !== "string" ||
      typeof data.version !== "string"
    ) {
      throw new SdkError("Malformed health response");
    }
    return {
      status: data.status,
      service: data.service,
      version: data.version,
    };
  }

  async models(): Promise<string[]> {
    const response = await this.request("/v1/models", {
      method: "GET",
      headers: this.buildHeaders({ Accept: "application/json" }),
    });
    const data = await this.readJson(response, "models");
    if (!Array.isArray(data.data)) {
      throw new SdkError("Malformed models response");
    }
    const ids: string[] = [];
    for (const item of data.data) {
      if (!item || typeof item !== "object" || typeof (item as Record<string, unknown>).id !== "string") {
        throw new SdkError("Malformed models response");
      }
      ids.push((item as Record<string, unknown>).id as string);
    }
    return ids;
  }

  async marketplaceWorkers(): Promise<WorkerProfile[]> {
    const response = await this.request("/v1/marketplace/workers", {
      method: "GET",
      headers: this.buildHeaders({ Accept: "application/json" }),
    });
    const data = await this.readJson(response, "marketplace workers");
    if (!Array.isArray(data.workers)) {
      throw new SdkError("Malformed marketplace workers response");
    }
    return data.workers as WorkerProfile[];
  }

  async marketplaceRegisterWorker(profile: WorkerProfile): Promise<WorkerProfile> {
    const response = await this.request("/v1/marketplace/workers", {
      method: "POST",
      headers: this.buildHeaders({
        "Content-Type": "application/json",
        Accept: "application/json",
      }),
      body: JSON.stringify(profile),
    });
    return (await this.readJson(
      response,
      "marketplace worker registration",
    )) as unknown as WorkerProfile;
  }

  async marketplaceDeregisterWorker(workerId: string): Promise<WorkerProfile> {
    const encoded = encodePathId(workerId, "workerId");
    const response = await this.request(`/v1/marketplace/workers/${encoded}`, {
      method: "DELETE",
      headers: this.buildHeaders({ Accept: "application/json" }),
    });
    return (await this.readJson(
      response,
      "marketplace worker deregistration",
    )) as unknown as WorkerProfile;
  }

  async marketplaceJobs(): Promise<MarketplaceJobs> {
    const response = await this.request("/v1/marketplace/jobs", {
      method: "GET",
      headers: this.buildHeaders({ Accept: "application/json" }),
    });
    const data = await this.readJson(response, "marketplace jobs");
    if (!Array.isArray(data.active) || !Array.isArray(data.settlements)) {
      throw new SdkError("Malformed marketplace jobs response");
    }
    return {
      active: data.active as JobAssignment[],
      settlements: data.settlements as SettlementRecord[],
    };
  }

  async marketplaceSubmitJob(
    request: MarketplaceJobRequest,
    nowMs?: number,
  ): Promise<MarketplaceJobReceipt> {
    const body: Record<string, unknown> = { ...request };
    if (nowMs !== undefined) {
      body.now_ms = nowMs;
    }
    const response = await this.request("/v1/marketplace/jobs", {
      method: "POST",
      headers: this.buildHeaders({
        "Content-Type": "application/json",
        Accept: "application/json",
      }),
      body: JSON.stringify(body),
    });
    return (await this.readJson(
      response,
      "marketplace job submission",
    )) as unknown as MarketplaceJobReceipt;
  }

  async marketplaceCompleteJob(
    jobId: string,
    payload: MarketplaceCompleteJobPayload,
  ): Promise<SettlementRecord> {
    const encoded = encodePathId(jobId, "jobId");
    const response = await this.request(
      `/v1/marketplace/jobs/${encoded}/complete`,
      {
        method: "POST",
        headers: this.buildHeaders({
          "Content-Type": "application/json",
          Accept: "application/json",
        }),
        body: JSON.stringify(payload),
      },
    );
    return (await this.readJson(
      response,
      "marketplace job completion",
    )) as unknown as SettlementRecord;
  }

  async marketplaceFailJob(
    jobId: string,
    payload: MarketplaceFailJobPayload,
  ): Promise<EscrowEntry> {
    const encoded = encodePathId(jobId, "jobId");
    const response = await this.request(`/v1/marketplace/jobs/${encoded}/fail`, {
      method: "POST",
      headers: this.buildHeaders({
        "Content-Type": "application/json",
        Accept: "application/json",
      }),
      body: JSON.stringify(payload),
    });
    return (await this.readJson(
      response,
      "marketplace job failure",
    )) as unknown as EscrowEntry;
  }

  async marketplaceCancelJob(jobId: string, nowMs?: number): Promise<EscrowEntry> {
    const encoded = encodePathId(jobId, "jobId");
    const body: Record<string, unknown> = {};
    if (nowMs !== undefined) {
      body.now_ms = nowMs;
    }
    const response = await this.request(
      `/v1/marketplace/jobs/${encoded}/cancel`,
      {
        method: "POST",
        headers: this.buildHeaders({
          "Content-Type": "application/json",
          Accept: "application/json",
        }),
        body: JSON.stringify(body),
      },
    );
    return (await this.readJson(
      response,
      "marketplace job cancellation",
    )) as unknown as EscrowEntry;
  }

  async marketplaceDeposit(
    payload: MarketplaceDepositRequest,
  ): Promise<MarketplaceDeposit> {
    const response = await this.request("/v1/marketplace/escrow/deposit", {
      method: "POST",
      headers: this.buildHeaders({
        "Content-Type": "application/json",
        Accept: "application/json",
      }),
      body: JSON.stringify(payload),
    });
    return (await this.readJson(
      response,
      "marketplace escrow deposit",
    )) as unknown as MarketplaceDeposit;
  }

  async marketplaceTick(
    payload: MarketplaceTickRequest,
  ): Promise<MarketplaceTick> {
    const response = await this.request("/v1/marketplace/tick", {
      method: "POST",
      headers: this.buildHeaders({
        "Content-Type": "application/json",
        Accept: "application/json",
      }),
      body: JSON.stringify(payload),
    });
    return (await this.readJson(
      response,
      "marketplace tick",
    )) as unknown as MarketplaceTick;
  }

  async nodeStatus(): Promise<NodeStatus> {
    const response = await this.request("/v1/node/status", {
      method: "GET",
      headers: this.buildHeaders({ Accept: "application/json" }),
    });
    const data = await this.readJson(response, "node status");
    if (
      typeof data.status !== "string" ||
      typeof data.service !== "string" ||
      typeof data.version !== "string" ||
      typeof data.readiness !== "string" ||
      !isRecord(data.hardware) ||
      typeof data.hardware.cpu_arch !== "string" ||
      typeof data.hardware.cpu_model !== "string" ||
      typeof data.hardware.cores !== "number" ||
      typeof data.hardware.ram_mb !== "number" ||
      !isRecord(data.models) ||
      typeof data.models.default_model !== "string" ||
      typeof data.models.loaded_count !== "number" ||
      !Array.isArray(data.models.loaded) ||
      !isRecord(data.lru) ||
      typeof data.lru.policy !== "string" ||
      !isRecord(data.worker) ||
      typeof data.worker.available !== "boolean" ||
      !isRecord(data.worker.stats) ||
      !isRecord(data.relays) ||
      typeof data.relays.total !== "number" ||
      typeof data.relays.connected !== "number" ||
      !Array.isArray(data.relays.items) ||
      !(
        data.npub === undefined ||
        data.npub === null ||
        typeof data.npub === "string"
      )
    ) {
      throw new SdkError("Malformed node status response");
    }
    return data as unknown as NodeStatus;
  }

  async paymentsLedger(): Promise<PaymentsLedger> {
    const response = await this.request("/v1/payments/ledger", {
      method: "GET",
      headers: this.buildHeaders({ Accept: "application/json" }),
    });
    const data = await this.readJson(response, "payments ledger");
    if (
      !Array.isArray(data.escrow_entries) ||
      !Array.isArray(data.settlements) ||
      !Array.isArray(data.split_settlements) ||
      !isRecord(data.summary)
    ) {
      throw new SdkError("Malformed payments ledger response");
    }
    return data as unknown as PaymentsLedger;
  }

  async *marketplaceEvents(
    options: MarketplaceEventsOptions = {},
  ): AsyncGenerator<MarketplaceEvent, void, void> {
    const opts = options ?? {};
    const reconnect = opts.reconnect === true;
    const baseDelay =
      typeof opts.reconnectDelayMs === "number" && opts.reconnectDelayMs >= 0
        ? opts.reconnectDelayMs
        : 1000;
    const maxReconnects =
      typeof opts.maxReconnects === "number" && opts.maxReconnects >= 0
        ? Math.floor(opts.maxReconnects)
        : reconnect
          ? Number.POSITIVE_INFINITY
          : 0;
    let lastEventId =
      typeof opts.lastEventId === "string" && opts.lastEventId.length > 0
        ? opts.lastEventId
        : undefined;
    let attempt = 0;

    while (true) {
      if (opts.signal?.aborted) {
        return;
      }
      const headers = this.buildHeaders({ Accept: "text/event-stream" });
      if (lastEventId !== undefined) {
        headers["Last-Event-ID"] = lastEventId;
      }
      let response: Response;
      try {
        response = await fetch(`${this.baseUrl}/v1/marketplace/events`, {
          method: "GET",
          headers,
          signal: opts.signal,
        });
      } catch (error) {
        if (opts.signal?.aborted) {
          return;
        }
        if (attempt < maxReconnects) {
          attempt += 1;
          await waitMs(baseDelay * 2 ** Math.max(0, attempt - 1));
          continue;
        }
        throw new SdkError(`Request failed: ${errorMessage(error)}`);
      }
      if (response.status < 200 || response.status >= 300) {
        throw await this.readError(response);
      }

      let streamError: SdkError | null = null;
      let streamEnded = false;
      const handleFrame = (frame: SseFrame): MarketplaceEvent | null => {
        if (frame.id !== undefined) {
          lastEventId = frame.id;
        }
        return parseMarketplaceEvent(frame);
      };
      const stream = response.body;
      if (stream && typeof stream.getReader === "function") {
        const reader = stream.getReader();
        const decoder = new TextDecoder();
        const parser = new SseFrameParser();
        try {
          let done = false;
          while (!done) {
            const read = await reader.read();
            if (read.done) {
              streamEnded = true;
              break;
            }
            if (read.value) {
              const text = decoder.decode(read.value, { stream: true });
              for (const frame of parser.feed(text, false)) {
                const event = handleFrame(frame);
                if (event !== null) {
                  attempt = 0;
                  yield event;
                }
              }
            }
          }
          if (streamEnded) {
            const tail = decoder.decode();
            for (const frame of parser.feed(tail, true)) {
              const event = handleFrame(frame);
              if (event !== null) {
                attempt = 0;
                yield event;
              }
            }
          }
        } catch (error) {
          if (error instanceof SdkError) {
            streamError = error;
          } else {
            streamError = new SdkError(
              `Failed to read marketplace events: ${errorMessage(error)}`,
            );
          }
        } finally {
          try {
            await reader.cancel();
          } catch {
            // Ignore cancellation errors after stream completion.
          }
          try {
            reader.releaseLock();
          } catch {
            // Ignore release errors.
          }
        }
      } else {
        try {
          const raw = await response.text();
          const parser = new SseFrameParser();
          for (const frame of parser.feed(raw, true)) {
            const event = handleFrame(frame);
            if (event !== null) {
              attempt = 0;
              yield event;
            }
          }
          streamEnded = true;
        } catch (error) {
          if (error instanceof SdkError) {
            streamError = error;
          } else {
            streamError = new SdkError(
              `Failed to read marketplace events: ${errorMessage(error)}`,
            );
          }
        }
      }

      if (opts.signal?.aborted) {
        return;
      }
      if (streamError !== null) {
        if (!reconnect || attempt >= maxReconnects) {
          throw streamError;
        }
        attempt += 1;
        await waitMs(baseDelay * 2 ** Math.max(0, attempt - 1));
        continue;
      }
      if (!streamEnded || !reconnect || attempt >= maxReconnects) {
        return;
      }
      attempt += 1;
      await waitMs(baseDelay * 2 ** Math.max(0, attempt - 1));
    }
  }

  async adminStatus(): Promise<AdminStatus> {
    const response = await this.request("/v1/admin/status", {
      method: "GET",
      headers: this.buildHeaders({ Accept: "application/json" }),
    });
    const data = await this.readJson(response, "admin status");
    if (
      typeof data.status !== "string" ||
      typeof data.service !== "string" ||
      typeof data.version !== "string" ||
      typeof data.model !== "string" ||
      typeof data.loaded_models !== "number" ||
      typeof data.readiness !== "string" ||
      typeof data.metrics_enabled !== "boolean"
    ) {
      throw new SdkError("Malformed admin status response");
    }
    return data as unknown as AdminStatus;
  }

  async adminModels(): Promise<ModelRuntimeStatus> {
    const response = await this.request("/v1/admin/models", {
      method: "GET",
      headers: this.buildHeaders({ Accept: "application/json" }),
    });
    const data = await this.readJson(response, "admin models");
    return parseModelRuntimeStatus(data, "admin models");
  }

  async adminLoadModel(
    model: string,
    loraAdapter?: string,
  ): Promise<ModelRuntimeStatus> {
    const body: AdminModelRequest = {
      model: requireNonEmptyString(model, "model"),
    };
    if (loraAdapter !== undefined) {
      body.lora_adapter = requireNonEmptyString(loraAdapter, "loraAdapter");
    }
    return this.adminModelOperation(
      "/v1/admin/models/load",
      body,
      "admin model load",
    );
  }

  async adminUnloadModel(model: string): Promise<ModelRuntimeStatus> {
    return this.adminModelOperation(
      "/v1/admin/models/unload",
      { model: requireNonEmptyString(model, "model") },
      "admin model unload",
    );
  }

  async adminReloadModel(
    model: string,
    loraAdapter?: string,
  ): Promise<ModelRuntimeStatus> {
    const body: AdminModelRequest = {
      model: requireNonEmptyString(model, "model"),
    };
    if (loraAdapter !== undefined) {
      body.lora_adapter = requireNonEmptyString(loraAdapter, "loraAdapter");
    }
    return this.adminModelOperation(
      "/v1/admin/models/reload",
      body,
      "admin model reload",
    );
  }

  async adminAttachLora(
    model: string,
    loraAdapter: string,
  ): Promise<ModelRuntimeStatus> {
    const body: AdminModelRequest = {
      model: requireNonEmptyString(model, "model"),
      lora_adapter: requireNonEmptyString(loraAdapter, "loraAdapter"),
    };
    return this.adminModelOperation(
      "/v1/admin/models/lora",
      body,
      "admin model lora",
    );
  }

  private async adminModelOperation(
    path: string,
    body: AdminModelRequest,
    context: string,
  ): Promise<ModelRuntimeStatus> {
    const response = await this.request(path, {
      method: "POST",
      headers: this.buildHeaders({
        "Content-Type": "application/json",
        Accept: "application/json",
      }),
      body: JSON.stringify(body),
    });
    const data = await this.readJson(response, context);
    return parseModelRuntimeStatus(data, context);
  }

  async chat(messages: ChatMessage[] | string, options?: ChatOptions): Promise<ChatReply> {
    const normalized = normalizeChatMessages(messages);
    const body = {
      ...this.buildOptionsBody(options, false),
      messages: normalized,
    };
    const response = await this.request("/v1/chat/completions", {
      method: "POST",
      headers: this.buildHeaders({
        "Content-Type": "application/json",
        Accept: "application/json",
      }),
      body: JSON.stringify(body),
    });
    const data = await this.readJson(response, "chat completion");
    const choices = data.choices;
    const choice = Array.isArray(choices) ? (choices[0] as Record<string, unknown> | undefined) : undefined;
    const message = choice && typeof choice === "object"
      ? (choice.message as Record<string, unknown> | undefined)
      : undefined;
    if (!message || typeof message.content !== "string") {
      throw new SdkError("Malformed chat completion response");
    }
    const usage = data.usage && typeof data.usage === "object"
      ? (data.usage as Record<string, unknown>)
      : {};
    const promptTokens = typeof usage.prompt_tokens === "number" ? usage.prompt_tokens : 0;
    const completionTokens = typeof usage.completion_tokens === "number" ? usage.completion_tokens : 0;
    const finishReason = typeof choice?.finish_reason === "string" ? choice.finish_reason : "stop";
    const model = typeof data.model === "string" && data.model.length > 0
      ? data.model
      : (options?.model ?? this.model ?? "default");
    return {
      text: message.content,
      model,
      promptTokens,
      completionTokens,
      finishReason,
    };
  }

  async complete(prompt: string, options?: ChatOptions): Promise<CompletionReply> {
    if (typeof prompt !== "string" || prompt.length === 0) {
      throw new SdkError("prompt must not be empty");
    }
    const body = {
      ...this.buildOptionsBody(options, false),
      prompt,
    };
    const response = await this.request("/v1/completions", {
      method: "POST",
      headers: this.buildHeaders({
        "Content-Type": "application/json",
        Accept: "application/json",
      }),
      body: JSON.stringify(body),
    });
    const data = await this.readJson(response, "completion");
    const choices = data.choices;
    const choice = Array.isArray(choices) ? (choices[0] as Record<string, unknown> | undefined) : undefined;
    if (!choice || typeof choice.text !== "string") {
      throw new SdkError("Malformed completion response");
    }
    const usage = data.usage && typeof data.usage === "object"
      ? (data.usage as Record<string, unknown>)
      : {};
    const promptTokens = typeof usage.prompt_tokens === "number" ? usage.prompt_tokens : 0;
    const completionTokens = typeof usage.completion_tokens === "number" ? usage.completion_tokens : 0;
    const finishReason = typeof choice.finish_reason === "string" ? choice.finish_reason : "stop";
    const model = typeof data.model === "string" && data.model.length > 0
      ? data.model
      : (options?.model ?? this.model ?? "default");
    return {
      text: choice.text,
      model,
      promptTokens,
      completionTokens,
      finishReason,
    };
  }

  async embeddings(
    input: EmbeddingInput,
    options: EmbeddingOptions = {},
  ): Promise<EmbeddingResponse> {
    const opts = options ?? {};
    let normalizedInput: string | string[];
    if (typeof input === "string") {
      if (input.length === 0) {
        throw new SdkError("input at index 0 must not be empty");
      }
      normalizedInput = input;
    } else if (Array.isArray(input)) {
      if (input.length === 0) {
        throw new SdkError("input must not be empty");
      }
      const texts: string[] = [];
      for (let index = 0; index < input.length; index += 1) {
        const text = input[index];
        if (typeof text !== "string") {
          throw new SdkError(`invalid embedding input at index ${index}`);
        }
        if (text.length === 0) {
          throw new SdkError(`input at index ${index} must not be empty`);
        }
        texts.push(text);
      }
      normalizedInput = texts;
    } else {
      throw new SdkError("input must be a string or an array of strings");
    }

    const body: Record<string, unknown> = { input: normalizedInput };
    const model = opts.model ?? this.model;
    if (model !== null && model !== undefined) {
      body.model = model;
    }
    if (opts.pooling !== undefined) {
      body.pooling = opts.pooling;
    }
    if (opts.normalize !== undefined) {
      body.normalize = opts.normalize;
    }

    const response = await this.request("/v1/embeddings", {
      method: "POST",
      headers: this.buildHeaders({
        "Content-Type": "application/json",
        Accept: "application/json",
      }),
      body: JSON.stringify(body),
    });
    const data = await this.readJson(response, "embeddings");
    if (
      typeof data.object !== "string" ||
      typeof data.model !== "string" ||
      !Array.isArray(data.data)
    ) {
      throw new SdkError("Malformed embeddings response");
    }
    const items: EmbeddingObject[] = [];
    for (const rawItem of data.data) {
      if (
        !isRecord(rawItem) ||
        typeof rawItem.object !== "string" ||
        typeof rawItem.index !== "number" ||
        !Number.isInteger(rawItem.index) ||
        !Array.isArray(rawItem.embedding)
      ) {
        throw new SdkError("Malformed embeddings response");
      }
      const embedding: number[] = [];
      for (const value of rawItem.embedding) {
        if (typeof value !== "number" || !Number.isFinite(value)) {
          throw new SdkError("Malformed embeddings response");
        }
        embedding.push(value);
      }
      items.push({
        object: rawItem.object,
        index: rawItem.index,
        embedding,
      });
    }
    let usage: EmbeddingUsage = { prompt_tokens: 0, total_tokens: 0 };
    if (data.usage !== undefined && data.usage !== null) {
      if (!isRecord(data.usage)) {
        throw new SdkError("Malformed embeddings response");
      }
      usage = {
        prompt_tokens:
          typeof data.usage.prompt_tokens === "number"
            ? data.usage.prompt_tokens
            : 0,
        total_tokens:
          typeof data.usage.total_tokens === "number"
            ? data.usage.total_tokens
            : 0,
      };
    }
    return {
      object: data.object,
      data: items,
      model: data.model,
      usage,
    };
  }

  async streamChat(
    messages: ChatMessage[] | string,
    options?: ChatOptions,
    onChunk?: (delta: string) => void,
  ): Promise<ChatReply> {
    const normalized = normalizeChatMessages(messages);
    const body = {
      ...this.buildOptionsBody(options, true),
      messages: normalized,
    };
    const response = await this.request("/v1/chat/completions", {
      method: "POST",
      headers: this.buildHeaders({
        "Content-Type": "application/json",
        Accept: "text/event-stream",
      }),
      body: JSON.stringify(body),
    });

    let text = "";
    let capturedModel: string | undefined;
    let capturedFinish: string | undefined;
    let done = false;
    let buffer = "";

    const processLine = (rawLine: string): void => {
      if (done) {
        return;
      }
      const line = rawLine.endsWith("\r") ? rawLine.slice(0, -1) : rawLine;
      if (!line.startsWith("data:")) {
        return;
      }
      const payload = line.slice(5).trim();
      if (payload.length === 0) {
        return;
      }
      if (payload === "[DONE]") {
        done = true;
        return;
      }
      let chunk: Record<string, unknown>;
      try {
        const parsed = JSON.parse(payload);
        if (parsed === null || typeof parsed !== "object") {
          throw new Error("not an object");
        }
        chunk = parsed as Record<string, unknown>;
      } catch {
        throw new SdkError("Malformed SSE chunk in chat stream");
      }
      if (typeof chunk.model === "string" && chunk.model.length > 0) {
        capturedModel = chunk.model;
      }
      const choices = chunk.choices;
      const choice = Array.isArray(choices)
        ? (choices[0] as Record<string, unknown> | undefined)
        : undefined;
      if (choice && typeof choice === "object") {
        const delta = choice.delta as Record<string, unknown> | undefined;
        if (delta && typeof delta === "object" && typeof delta.content === "string" && delta.content.length > 0) {
          text += delta.content;
          if (typeof onChunk === "function") {
            onChunk(delta.content);
          }
        }
        if (
          choice.finish_reason !== null &&
          choice.finish_reason !== undefined &&
          typeof choice.finish_reason === "string"
        ) {
          capturedFinish = choice.finish_reason;
        }
      }
    };

    const processBuffer = (finalChunk: boolean): void => {
      while (true) {
        const newline = buffer.indexOf("\n");
        if (newline === -1) {
          break;
        }
        const line = buffer.slice(0, newline);
        buffer = buffer.slice(newline + 1);
        processLine(line);
        if (done) {
          return;
        }
      }
      if (finalChunk && buffer.length > 0) {
        processLine(buffer);
        buffer = "";
      }
    };

    const stream = response.body;
    if (stream && typeof stream.getReader === "function") {
      const reader = stream.getReader();
      const decoder = new TextDecoder();
      let streamEnded = false;
      try {
        while (!done) {
          const read = await reader.read();
          if (read.done) {
            streamEnded = true;
            break;
          }
          if (read.value) {
            buffer += decoder.decode(read.value, { stream: true });
            processBuffer(false);
          }
        }
        if (!done) {
          buffer += decoder.decode();
          processBuffer(true);
        }
      } finally {
        if (!streamEnded || done) {
          try {
            await reader.cancel();
          } catch {
            // Ignore cancellation errors after stream completion.
          }
        }
        try {
          reader.releaseLock();
        } catch {
          // Ignore release errors.
        }
      }
    } else {
      buffer = await response.text();
      processBuffer(false);
      if (!done) {
        processBuffer(true);
      }
    }

    return {
      text,
      model: capturedModel ?? options?.model ?? this.model ?? "default",
      promptTokens: 0,
      completionTokens: 0,
      finishReason: capturedFinish ?? "stop",
    };
  }
}

export interface WsChatClientOptions {
  apiKey?: string;
  model?: string;
  timeoutMs?: number;
}

const WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
const DEFAULT_WS_TIMEOUT_MS = 60_000;
const MAX_WS_ERROR_BODY_BYTES = 8192;

let wsRequestCounter = 0;

function hasControlCharacters(value: string): boolean {
  return /[\u0000-\u001f\u007f]/.test(value);
}

function validateWsPort(raw: string): void {
  if (raw.length === 0 || !/^[0-9]+$/.test(raw)) {
    throw new SdkError("invalid port in WebSocket URL");
  }
  const port = Number(raw);
  if (!Number.isInteger(port) || port > 65535) {
    throw new SdkError("invalid port in WebSocket URL");
  }
  if (port === 0) {
    throw new SdkError("port in WebSocket URL must be non-zero");
  }
}

function validateWsAuthority(authority: string): void {
  if (authority.length === 0) {
    throw new SdkError("WebSocket URL is missing a host");
  }
  if (authority.includes("@")) {
    throw new SdkError("WebSocket URL must not contain userinfo ('@')");
  }
  if (authority.startsWith("[")) {
    const close = authority.indexOf("]");
    if (close === -1) {
      throw new SdkError("unterminated IPv6 host in WebSocket URL");
    }
    const host = authority.slice(1, close);
    if (host.length === 0) {
      throw new SdkError("WebSocket URL is missing a host");
    }
    if (host.includes("[") || host.includes("]")) {
      throw new SdkError("invalid host in WebSocket URL");
    }
    const tail = authority.slice(close + 1);
    if (tail.length > 0) {
      if (!tail.startsWith(":")) {
        throw new SdkError("invalid IPv6 authority in WebSocket URL");
      }
      validateWsPort(tail.slice(1));
    }
    return;
  }
  if (authority.includes("[") || authority.includes("]")) {
    throw new SdkError("invalid host in WebSocket URL");
  }
  if (authority.includes(":")) {
    const colon = authority.lastIndexOf(":");
    const host = authority.slice(0, colon);
    const port = authority.slice(colon + 1);
    if (host.length === 0) {
      throw new SdkError("WebSocket URL is missing a host");
    }
    if (host.includes(":")) {
      throw new SdkError("IPv6 hosts in WebSocket URLs must be bracketed");
    }
    validateWsPort(port);
  }
}

export function normalizeWsUrl(raw: string): string {
  if (typeof raw !== "string") {
    throw new SdkError("invalid WebSocket URL");
  }
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    throw new SdkError("WebSocket URL must not be empty");
  }
  if (hasControlCharacters(trimmed) || /\s/.test(trimmed)) {
    throw new SdkError("WebSocket URL contains whitespace or control characters");
  }
  const match = /^(wss?|https?):\/\//i.exec(trimmed);
  if (!match) {
    throw new SdkError(
      "WebSocket URL must start with ws://, wss://, http://, or https://",
    );
  }
  const scheme = match[1].toLowerCase();
  const wsScheme = scheme === "wss" || scheme === "https" ? "wss" : "ws";
  const rest = trimmed.slice(match[0].length);
  if (rest.includes("?") || rest.includes("#")) {
    throw new SdkError("WebSocket URL must not contain a query string or fragment");
  }
  const slash = rest.indexOf("/");
  const authority = slash === -1 ? rest : rest.slice(0, slash);
  let path = slash === -1 ? "" : rest.slice(slash);
  validateWsAuthority(authority);
  if (path.length === 0 || path === "/") {
    path = "/ws/chat";
  }
  const normalized = `${wsScheme}://${authority}${path}`;
  let parsed: URL;
  try {
    parsed = new URL(normalized);
  } catch {
    throw new SdkError(`invalid WebSocket URL: ${trimmed}`);
  }
  if (!parsed.hostname) {
    throw new SdkError("WebSocket URL is missing a host");
  }
  return normalized;
}

function encodeWsFrame(opcode: number, payload: Buffer, fin: boolean = true): Buffer {
  const length = payload.length;
  let headerLength: number;
  if (length < 126) {
    headerLength = 2;
  } else if (length <= 0xffff) {
    headerLength = 4;
  } else {
    headerLength = 10;
  }
  const frame = Buffer.allocUnsafe(headerLength + 4 + length);
  frame[0] = (fin ? 0x80 : 0) | (opcode & 0x0f);
  if (length < 126) {
    frame[1] = 0x80 | length;
  } else if (length <= 0xffff) {
    frame[1] = 0x80 | 126;
    frame.writeUInt16BE(length, 2);
  } else {
    frame[1] = 0x80 | 127;
    frame.writeBigUInt64BE(BigInt(length), 2);
  }
  const mask = randomBytes(4);
  mask.copy(frame, headerLength);
  const payloadOffset = headerLength + 4;
  for (let i = 0; i < length; i += 1) {
    frame[payloadOffset + i] = payload[i] ^ mask[i & 3];
  }
  return frame;
}

type WsIncomingEvent =
  | { type: "text"; text: string }
  | { type: "ping"; payload: Buffer }
  | { type: "pong" }
  | { type: "close" };

class WsFrameParser {
  buffer: Buffer;
  fragments: Buffer[];
  fragmentOpcode: number | null;

  constructor() {
    this.buffer = Buffer.alloc(0);
    this.fragments = [];
    this.fragmentOpcode = null;
  }

  decodeText(payload: Buffer): string {
    try {
      return new TextDecoder("utf-8", { fatal: true }).decode(payload);
    } catch {
      throw new SdkError("Malformed WebSocket text frame: invalid UTF-8");
    }
  }

  feed(chunk: Buffer): WsIncomingEvent[] {
    const input = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    if (input.length > 0) {
      this.buffer =
        this.buffer.length === 0 ? input : Buffer.concat([this.buffer, input]);
    }
    const events: WsIncomingEvent[] = [];
    while (this.buffer.length >= 2) {
      const first = this.buffer[0];
      const second = this.buffer[1];
      const fin = (first & 0x80) !== 0;
      const rsv = first & 0x70;
      const opcode = first & 0x0f;
      const masked = (second & 0x80) !== 0;
      if (rsv !== 0) {
        throw new SdkError("Malformed WebSocket frame: reserved bits set");
      }
      if (
        opcode !== 0x0 &&
        opcode !== 0x1 &&
        opcode !== 0x2 &&
        opcode !== 0x8 &&
        opcode !== 0x9 &&
        opcode !== 0x0a
      ) {
        throw new SdkError("Malformed WebSocket frame: unknown opcode");
      }
      let payloadLength = second & 0x7f;
      let offset = 2;
      if (payloadLength === 126) {
        if (this.buffer.length < offset + 2) {
          break;
        }
        payloadLength = this.buffer.readUInt16BE(offset);
        offset += 2;
      } else if (payloadLength === 127) {
        if (this.buffer.length < offset + 8) {
          break;
        }
        const large = this.buffer.readBigUInt64BE(offset);
        offset += 8;
        if (large > BigInt(Number.MAX_SAFE_INTEGER)) {
          throw new SdkError("Malformed WebSocket frame: payload too large");
        }
        payloadLength = Number(large);
      }
      const isControl = opcode >= 0x8;
      if (isControl) {
        if (!fin) {
          throw new SdkError("Malformed WebSocket frame: fragmented control frame");
        }
        if (payloadLength > 125) {
          throw new SdkError("Malformed WebSocket frame: control frame too large");
        }
      }
      let maskKey: Buffer | null = null;
      if (masked) {
        if (this.buffer.length < offset + 4) {
          break;
        }
        maskKey = Buffer.from(this.buffer.subarray(offset, offset + 4));
        offset += 4;
      }
      if (this.buffer.length < offset + payloadLength) {
        break;
      }
      const payload = Buffer.from(
        this.buffer.subarray(offset, offset + payloadLength),
      );
      this.buffer = this.buffer.subarray(offset + payloadLength);
      if (this.buffer.length === 0) {
        this.buffer = Buffer.alloc(0);
      }
      if (maskKey) {
        for (let i = 0; i < payload.length; i += 1) {
          payload[i] ^= maskKey[i & 3];
        }
      }
      if (opcode === 0x1) {
        if (this.fragmentOpcode !== null) {
          throw new SdkError("Malformed WebSocket frame: unexpected text frame");
        }
        if (fin) {
          events.push({ type: "text", text: this.decodeText(payload) });
        } else {
          this.fragmentOpcode = 0x1;
          this.fragments = [payload];
        }
      } else if (opcode === 0x2) {
        if (this.fragmentOpcode !== null) {
          throw new SdkError("Malformed WebSocket frame: unexpected binary frame");
        }
        if (!fin) {
          this.fragmentOpcode = 0x2;
          this.fragments = [payload];
        }
      } else if (opcode === 0x0) {
        if (this.fragmentOpcode === null) {
          throw new SdkError(
            "Malformed WebSocket frame: unexpected continuation frame",
          );
        }
        this.fragments.push(payload);
        if (fin) {
          const assembled = Buffer.concat(this.fragments);
          const messageOpcode = this.fragmentOpcode;
          this.fragmentOpcode = null;
          this.fragments = [];
          if (messageOpcode === 0x1) {
            events.push({ type: "text", text: this.decodeText(assembled) });
          }
        }
      } else if (opcode === 0x9) {
        events.push({ type: "ping", payload });
      } else if (opcode === 0x0a) {
        events.push({ type: "pong" });
      } else if (opcode === 0x8) {
        events.push({ type: "close" });
      }
    }
    return events;
  }
}

function parseHttpErrorMessage(raw: string, status: number | undefined): string {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    return `HTTP ${status ?? 0}`;
  }
  try {
    const parsed = JSON.parse(trimmed);
    if (parsed && typeof parsed === "object") {
      const obj = parsed as Record<string, unknown>;
      const error = obj.error;
      if (error && typeof error === "object") {
        const detail = (error as Record<string, unknown>).message;
        if (typeof detail === "string" && detail.trim().length > 0) {
          return detail.trim();
        }
      } else if (typeof error === "string" && error.trim().length > 0) {
        return error.trim();
      } else if (typeof obj.message === "string" && obj.message.trim().length > 0) {
        return obj.message.trim();
      }
    }
  } catch {
    // Fall back to the raw response body.
  }
  return trimmed;
}

async function connectWsEndpoint(
  endpoint: string,
  apiKey: string | undefined,
  timeoutMs: number,
): Promise<{ socket: any; head: Buffer }> {
  const parsed = new URL(endpoint);
  const secure = parsed.protocol === "wss:";
  let hostname = parsed.hostname;
  if (hostname.startsWith("[") && hostname.endsWith("]")) {
    hostname = hostname.slice(1, -1);
  }
  const port = parsed.port.length > 0 ? Number(parsed.port) : secure ? 443 : 80;
  const path = `${parsed.pathname}${parsed.search}`;
  const key = randomBytes(16).toString("base64");
  const expectedAccept = createHash("sha1")
    .update(`${key}${WS_GUID}`, "utf8")
    .digest("base64");
  const headers: Record<string, string> = {
    Connection: "Upgrade",
    Upgrade: "websocket",
    "Sec-WebSocket-Key": key,
    "Sec-WebSocket-Version": "13",
  };
  if (apiKey !== undefined && apiKey.length > 0) {
    headers.Authorization = `Bearer ${apiKey}`;
  }
  const sanitize = (message: string): string =>
    apiKey ? message.split(apiKey).join("[REDACTED]") : message;

  return await new Promise((resolve, reject) => {
    let settled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const transport = secure ? https : http;
    const cleanup = (): void => {
      if (timer !== undefined) {
        clearTimeout(timer);
        timer = undefined;
      }
    };
    let req: any;
    try {
      req = transport.request({
        hostname,
        port,
        path,
        method: "GET",
        headers,
      });
    } catch (error) {
      reject(
        new SdkError(
          sanitize(
            `Failed to connect to WebSocket endpoint: ${errorMessage(error)}`,
          ),
        ),
      );
      return;
    }
    const fail = (error: SdkError): void => {
      if (settled) {
        return;
      }
      settled = true;
      cleanup();
      try {
        req.destroy();
      } catch {
        // Ignore destroy errors after a failed handshake.
      }
      reject(error);
    };
    const onUpgrade = (res: any, socket: any, head: Buffer): void => {
      if (settled) {
        try {
          socket.destroy();
        } catch {
          // Ignore stale socket destroy errors.
        }
        return;
      }
      const status = res?.statusCode;
      const rawAccept = res?.headers?.["sec-websocket-accept"];
      const accept = Array.isArray(rawAccept) ? rawAccept[0] : rawAccept;
      if (status !== 101) {
        try {
          socket.destroy();
        } catch {
          // Ignore stale socket destroy errors.
        }
        fail(new SdkError(`WebSocket upgrade failed with HTTP ${status ?? 0}`));
        return;
      }
      if (accept !== expectedAccept) {
        try {
          socket.destroy();
        } catch {
          // Ignore stale socket destroy errors.
        }
        fail(new SdkError("Invalid WebSocket upgrade response: accept key mismatch"));
        return;
      }
      settled = true;
      cleanup();
      resolve({
        socket,
        head: Buffer.isBuffer(head) ? head : Buffer.alloc(0),
      });
    };
    const onResponse = (res: any): void => {
      if (settled) {
        try {
          res.destroy();
        } catch {
          // Ignore stale response destroy errors.
        }
        return;
      }
      const chunks: Buffer[] = [];
      let total = 0;
      res.on("data", (chunk: any) => {
        if (settled) {
          return;
        }
        const buffer = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
        const remaining = MAX_WS_ERROR_BODY_BYTES - total;
        if (remaining <= 0) {
          return;
        }
        const kept =
          buffer.length <= remaining ? buffer : buffer.subarray(0, remaining);
        chunks.push(kept);
        total += kept.length;
      });
      res.on("end", () => {
        if (settled) {
          return;
        }
        const raw = Buffer.concat(chunks).toString("utf8");
        const status =
          typeof res.statusCode === "number" ? res.statusCode : undefined;
        const message = parseHttpErrorMessage(raw, status);
        fail(new SdkError(sanitize(message), status));
      });
      res.on("error", (error: any) => {
        if (settled) {
          return;
        }
        fail(
          new SdkError(
            sanitize(
              `Failed to read WebSocket upgrade response: ${errorMessage(error)}`,
            ),
          ),
        );
      });
    };
    req.on("upgrade", onUpgrade);
    req.on("response", onResponse);
    req.on("error", (error: any) => {
      if (settled) {
        return;
      }
      fail(
        new SdkError(
          sanitize(
            `Failed to connect to WebSocket endpoint: ${errorMessage(error)}`,
          ),
        ),
      );
    });
    if (timeoutMs > 0) {
      timer = setTimeout(() => {
        fail(
          new SdkError(
            `Timed out connecting to WebSocket endpoint after ${timeoutMs}ms`,
          ),
        );
      }, timeoutMs);
    }
    req.end();
  });
}

function nextWsRequestId(): string {
  wsRequestCounter += 1;
  return `sdk-ws-${Date.now()}-${wsRequestCounter}`;
}

function buildWsChatRequest(
  requestId: string,
  messages: ChatMessage[],
  options: ChatOptions,
): Record<string, unknown> {
  const body: Record<string, unknown> = {
    type: "chat",
    request_id: requestId,
    messages,
    max_tokens: options.maxTokens ?? 256,
  };
  if (options.temperature !== undefined) {
    body.temperature = options.temperature;
  }
  if (options.topP !== undefined) {
    body.top_p = options.topP;
  }
  if (options.topK !== undefined) {
    body.top_k = options.topK;
  }
  if (options.minP !== undefined) {
    body.min_p = options.minP;
  }
  if (options.repetitionPenalty !== undefined) {
    body.repetition_penalty = options.repetitionPenalty;
  }
  if (options.frequencyPenalty !== undefined) {
    body.frequency_penalty = options.frequencyPenalty;
  }
  if (options.presencePenalty !== undefined) {
    body.presence_penalty = options.presencePenalty;
  }
  if (options.seed !== undefined) {
    body.seed = options.seed;
  }
  if (options.stop !== undefined && options.stop.length > 0) {
    body.stop = options.stop;
  }
  return body;
}

export class WsChatClient {
  url: string;
  apiKey: string | null;
  model: string | null;
  timeoutMs: number;

  constructor(url: string, options: WsChatClientOptions = {}) {
    this.url = typeof url === "string" ? url : "";
    const opts = options ?? {};
    this.apiKey =
      typeof opts.apiKey === "string" && opts.apiKey.length > 0
        ? opts.apiKey
        : null;
    this.model =
      typeof opts.model === "string" && opts.model.length > 0
        ? opts.model
        : null;
    const timeout = opts.timeoutMs ?? DEFAULT_WS_TIMEOUT_MS;
    this.timeoutMs =
      typeof timeout === "number" && Number.isFinite(timeout) && timeout > 0
        ? Math.floor(timeout)
        : 0;
  }

  async chatStream(
    messages: ChatMessage[] | string,
    options?: ChatOptions,
    onDelta?: (delta: string) => void,
  ): Promise<ChatReply> {
    const normalizedMessages = normalizeChatMessages(messages);
    const endpoint = normalizeWsUrl(this.url);
    const opts = options ?? {};
    const apiKey = this.apiKey;
    if (apiKey !== null && hasControlCharacters(apiKey)) {
      throw new SdkError("API key must not contain control characters");
    }
    const requestId = nextWsRequestId();
    const request = buildWsChatRequest(requestId, normalizedMessages, opts);
    const { socket, head } = await connectWsEndpoint(
      endpoint,
      apiKey ?? undefined,
      this.timeoutMs,
    );
    const timeoutMs = this.timeoutMs;
    const modelLabel = opts.model ?? this.model ?? "default";
    const sanitize = (message: string): string =>
      apiKey !== null ? message.split(apiKey).join("[REDACTED]") : message;

    return await new Promise<ChatReply>((resolve, reject) => {
      const parser = new WsFrameParser();
      let text = "";
      let settled = false;
      let timer: ReturnType<typeof setTimeout> | undefined;

      function clearTimer(): void {
        if (timer !== undefined) {
          clearTimeout(timer);
          timer = undefined;
        }
      }

      function shutdown(graceful: boolean): void {
        try {
          if (graceful && !socket.destroyed && socket.writable) {
            if (!socket.writableEnded) {
              socket.write(encodeWsFrame(0x8, Buffer.from([0x03, 0xe8])));
            }
            socket.end();
          } else if (!socket.destroyed) {
            socket.destroy();
          }
        } catch {
          try {
            socket.destroy();
          } catch {
            // Ignore socket cleanup errors.
          }
        }
      }

      function cleanup(): void {
        clearTimer();
        socket.removeListener("data", onData);
        socket.removeListener("close", onClose);
      }

      function fail(error: SdkError, graceful: boolean = false): void {
        if (settled) {
          return;
        }
        settled = true;
        cleanup();
        shutdown(graceful);
        reject(error);
      }

      function succeed(reply: ChatReply): void {
        if (settled) {
          return;
        }
        settled = true;
        cleanup();
        shutdown(true);
        resolve(reply);
      }

      function armTimer(): void {
        if (settled || timeoutMs <= 0) {
          return;
        }
        clearTimer();
        timer = setTimeout(() => {
          fail(
            new SdkError(
              `Timed out waiting for WebSocket frame after ${timeoutMs}ms`,
            ),
            false,
          );
        }, timeoutMs);
      }

      function onError(error: any): void {
        if (settled) {
          return;
        }
        fail(
          new SdkError(`WebSocket error: ${sanitize(errorMessage(error))}`),
          false,
        );
      }

      function onClose(): void {
        if (settled) {
          return;
        }
        fail(
          new SdkError(
            "server closed WebSocket connection before chat completed",
          ),
          false,
        );
      }

      function failCallback(error: unknown): void {
        if (settled) {
          return;
        }
        settled = true;
        cleanup();
        try {
          if (!socket.destroyed && socket.writable) {
            socket.write(
              encodeWsFrame(
                0x1,
                Buffer.from(
                  JSON.stringify({ type: "abort", request_id: requestId }),
                  "utf8",
                ),
              ),
            );
          }
        } catch {
          // Best-effort abort notification.
        }
        shutdown(true);
        reject(
          new SdkError(
            `onDelta callback failed: ${sanitize(errorMessage(error))}`,
          ),
        );
      }

      function writeFrame(frame: Buffer): boolean {
        if (settled) {
          return false;
        }
        if (socket.destroyed || !socket.writable) {
          fail(
            new SdkError(
              "Failed to send WebSocket frame: connection is not writable",
            ),
            false,
          );
          return false;
        }
        try {
          socket.write(frame);
          return true;
        } catch (error) {
          fail(
            new SdkError(
              sanitize(`Failed to write WebSocket frame: ${errorMessage(error)}`),
            ),
            false,
          );
          return false;
        }
      }

      function sendPong(payload: Buffer): void {
        if (settled) {
          return;
        }
        writeFrame(encodeWsFrame(0x0a, payload));
      }

      function handleServerText(rawText: string): void {
        if (settled) {
          return;
        }
        let parsed: unknown;
        try {
          parsed = JSON.parse(rawText);
        } catch {
          fail(
            new SdkError("Malformed WebSocket server frame: invalid JSON"),
            true,
          );
          return;
        }
        if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
          fail(new SdkError("Malformed WebSocket server frame"), true);
          return;
        }
        const frame = parsed as Record<string, unknown>;
        const type = frame.type;
        const frameRequestId = frame.request_id;
        const mismatched =
          frameRequestId !== undefined &&
          frameRequestId !== null &&
          frameRequestId !== requestId;
        if (type === "delta") {
          if (mismatched) {
            return;
          }
          if (typeof frame.content !== "string") {
            fail(new SdkError("Malformed WebSocket delta frame"), true);
            return;
          }
          if (frame.content.length === 0) {
            return;
          }
          if (typeof onDelta === "function") {
            try {
              onDelta(frame.content);
            } catch (error) {
              failCallback(error);
              return;
            }
          }
          text += frame.content;
          return;
        }
        if (type === "done") {
          if (mismatched) {
            return;
          }
          const finishReason =
            typeof frame.finish_reason === "string" &&
            frame.finish_reason.length > 0
              ? frame.finish_reason
              : "stop";
          succeed({
            text,
            model: modelLabel,
            promptTokens: 0,
            completionTokens: 0,
            finishReason,
          });
          return;
        }
        if (type === "aborted") {
          if (mismatched) {
            return;
          }
          fail(new SdkError("generation aborted"), true);
          return;
        }
        if (type === "error") {
          const message =
            typeof frame.message === "string"
              ? frame.message
              : "WebSocket server error";
          fail(
            new SdkError(sanitize(`WebSocket server error: ${message}`)),
            true,
          );
          return;
        }
        if (type === "pong") {
          return;
        }
        fail(
          new SdkError("Malformed WebSocket server frame: unknown message type"),
          true,
        );
      }

      function onData(chunk: Buffer): void {
        if (settled) {
          return;
        }
        armTimer();
        let events: WsIncomingEvent[];
        try {
          events = parser.feed(chunk);
        } catch (error) {
          const message =
            error instanceof SdkError
              ? error.message
              : `Malformed WebSocket frame: ${errorMessage(error)}`;
          fail(new SdkError(sanitize(message)), true);
          return;
        }
        for (const event of events) {
          if (settled) {
            return;
          }
          if (event.type === "text") {
            handleServerText(event.text);
          } else if (event.type === "ping") {
            sendPong(event.payload);
          } else if (event.type === "close") {
            fail(
              new SdkError(
                "server closed WebSocket connection before chat completed",
              ),
              false,
            );
            return;
          }
        }
      }

      socket.on("data", onData);
      socket.on("error", onError);
      socket.on("close", onClose);

      if (socket.destroyed || !socket.writable) {
        fail(
          new SdkError("WebSocket connection is not writable"),
          false,
        );
        return;
      }
      try {
        socket.write(
          encodeWsFrame(
            0x1,
            Buffer.from(JSON.stringify(request), "utf8"),
          ),
          (error: any) => {
            if (error) {
              fail(
                new SdkError(
                  sanitize(
                    `Failed to send WebSocket chat request: ${errorMessage(error)}`,
                  ),
                ),
                false,
              );
            }
          },
        );
      } catch (error) {
        fail(
          new SdkError(
            sanitize(
              `Failed to send WebSocket chat request: ${errorMessage(error)}`,
            ),
          ),
          false,
        );
        return;
      }
      armTimer();
      if (head.length > 0) {
        onData(head);
      }
    });
  }

  async chat(
    messages: ChatMessage[] | string,
    options?: ChatOptions,
  ): Promise<ChatReply> {
    return await this.chatStream(messages, options);
  }
}

export interface NostrEvent {
  id: string;
  pubkey: string;
  created_at: number;
  kind: number;
  tags: string[][];
  content: string;
  sig: string;
}

export interface NostrFilter {
  kinds?: number[];
  authors?: string[];
  "#e"?: string[];
  "#p"?: string[];
  since?: number;
  limit?: number;
}

export interface RelayTransport {
  publish(event: NostrEvent): Promise<void> | void;
  query(filter: NostrFilter): Promise<NostrEvent[]> | NostrEvent[];
}

function bytesToHex(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i += 1) {
    out += bytes[i].toString(16).padStart(2, "0");
  }
  return out;
}

function hexToBytes(hex: string): Uint8Array {
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i += 1) {
    out[i] = Number.parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

export class NostrKeypair {
  secret: Uint8Array;
  pubkeyBytes: Uint8Array;
  pubkeyHex: string;

  constructor(secret: Uint8Array) {
    if (!(secret instanceof Uint8Array) || secret.length !== 32) {
      throw new SdkError("Nostr secret key must be exactly 32 bytes");
    }
    this.secret = new Uint8Array(secret);
    this.pubkeyBytes = new Uint8Array(
      createHash("sha256")
        .update("bitos-nostr-pub-v1", "utf8")
        .update(this.secret)
        .digest(),
    );
    this.pubkeyHex = bytesToHex(this.pubkeyBytes);
  }

  static fromSecret(secret: Uint8Array): NostrKeypair {
    return new NostrKeypair(secret);
  }

  static fromSecretHex(hex: string): NostrKeypair {
    if (typeof hex !== "string" || !/^[0-9a-fA-F]{64}$/.test(hex)) {
      throw new SdkError("Invalid secret key hex: expected 64 hexadecimal characters");
    }
    return NostrKeypair.fromSecret(hexToBytes(hex.toLowerCase()));
  }

  static generate(): NostrKeypair {
    return NostrKeypair.fromSecret(new Uint8Array(randomBytes(32)));
  }

  signEventId(eventIdHex: string): string {
    const p1 = createHash("sha256")
      .update(this.secret)
      .update(eventIdHex, "utf8")
      .digest();
    const p2 = createHash("sha256")
      .update(p1)
      .update(this.pubkeyBytes)
      .digest();
    return bytesToHex(p1) + bytesToHex(p2);
  }

  signEvent(input: {
    kind: number;
    content?: string;
    tags?: string[][];
    createdAt?: number;
  }): NostrEvent {
    const kind = input.kind;
    const content = input.content ?? "";
    const tags = (input.tags ?? []).map((tag) => tag.slice());
    const createdAt = input.createdAt ?? Math.floor(Date.now() / 1000);
    const canonical = JSON.stringify([0, this.pubkeyHex, createdAt, kind, tags, content]);
    const id = createHash("sha256").update(canonical, "utf8").digest("hex");
    const sig = this.signEventId(id);
    return {
      id,
      pubkey: this.pubkeyHex,
      created_at: createdAt,
      kind,
      tags,
      content,
      sig,
    };
  }
}

export class InMemoryRelay implements RelayTransport {
  events: NostrEvent[];
  onPublish?: (event: NostrEvent, relay: InMemoryRelay) => Promise<void> | void;

  constructor(onPublish?: (event: NostrEvent, relay: InMemoryRelay) => Promise<void> | void) {
    this.events = [];
    this.onPublish = onPublish;
  }

  async publish(event: NostrEvent): Promise<void> {
    this.events.push(event);
    if (typeof this.onPublish === "function") {
      await this.onPublish(event, this);
    }
  }

  async query(filter: NostrFilter): Promise<NostrEvent[]> {
    const kinds = filter.kinds;
    const authors = filter.authors;
    const eTags = filter["#e"];
    const pTags = filter["#p"];
    const since = filter.since;
    const limit = filter.limit;
    const matched: NostrEvent[] = [];

    for (const event of this.events) {
      if (kinds !== undefined && !kinds.includes(event.kind)) {
        continue;
      }
      if (authors !== undefined && !authors.includes(event.pubkey)) {
        continue;
      }
      if (since !== undefined && event.created_at < since) {
        continue;
      }
      if (
        eTags !== undefined &&
        !event.tags.some((tag) => tag[0] === "e" && tag[1] !== undefined && eTags.includes(tag[1]))
      ) {
        continue;
      }
      if (
        pTags !== undefined &&
        !event.tags.some((tag) => tag[0] === "p" && tag[1] !== undefined && pTags.includes(tag[1]))
      ) {
        continue;
      }
      matched.push(event);
    }

    if (limit !== undefined) {
      return matched.slice(0, Math.max(0, limit));
    }
    return matched;
  }
}

function addSocketListener(ws: any, type: string, listener: (event: any) => void): void {
  if (typeof ws.addEventListener === "function") {
    ws.addEventListener(type, listener);
  } else {
    ws[`on${type}`] = listener;
  }
}

function removeSocketListener(ws: any, type: string, listener: (event: any) => void): void {
  if (typeof ws.removeEventListener === "function") {
    ws.removeEventListener(type, listener);
  } else if (ws[`on${type}`] === listener) {
    ws[`on${type}`] = null;
  }
}

export class WebSocketRelay implements RelayTransport {
  relayUrl: string;
  timeoutMs: number;
  socket: any;
  opening: Promise<any> | null;
  subCounter: number;

  constructor(relayUrl: string, timeoutMs: number = 10000) {
    this.relayUrl = relayUrl;
    this.timeoutMs = timeoutMs;
    this.socket = null;
    this.opening = null;
    this.subCounter = 0;
  }

  close(): void {
    if (this.socket) {
      try {
        this.socket.close();
      } catch {
        // Ignore close errors.
      }
    }
    this.socket = null;
    this.opening = null;
  }

  async ensureOpen(): Promise<any> {
    const Ctor: any = (globalThis as any).WebSocket;
    if (typeof Ctor !== "function") {
      throw new SdkError("WebSocket is not available in this runtime");
    }
    if (typeof this.relayUrl !== "string" || !/^wss?:\/\//i.test(this.relayUrl)) {
      throw new SdkError("Invalid relay URL: expected a ws:// or wss:// URL");
    }
    if (this.socket && this.socket.readyState === 1) {
      return this.socket;
    }
    if (this.opening) {
      return this.opening;
    }
    if (this.socket) {
      try {
        this.socket.close();
      } catch {
        // Ignore close errors from stale sockets.
      }
      this.socket = null;
    }

    let ws: any;
    try {
      ws = new Ctor(this.relayUrl);
    } catch (error) {
      throw new SdkError(`Failed to open WebSocket: ${errorMessage(error)}`);
    }
    this.socket = ws;

    const opening = new Promise<any>((resolve, reject) => {
      let settled = false;
      const cleanup = (): void => {
        clearTimeout(timer);
        removeSocketListener(ws, "open", onOpen);
        removeSocketListener(ws, "error", onError);
        removeSocketListener(ws, "close", onClose);
      };
      const fail = (error: SdkError, closeSocket: boolean): void => {
        if (settled) {
          return;
        }
        settled = true;
        cleanup();
        if (this.socket === ws) {
          this.socket = null;
        }
        if (closeSocket) {
          try {
            ws.close();
          } catch {
            // Ignore close errors.
          }
        }
        reject(error);
      };
      const timer = setTimeout(() => {
        fail(new SdkError(`Timed out connecting to relay after ${this.timeoutMs}ms`), true);
      }, Math.max(0, this.timeoutMs));
      const onOpen = (): void => {
        if (settled) {
          return;
        }
        settled = true;
        cleanup();
        resolve(ws);
      };
      const onError = (): void => {
        fail(new SdkError("WebSocket connection error"), true);
      };
      const onClose = (): void => {
        fail(new SdkError("WebSocket closed before opening"), false);
      };
      addSocketListener(ws, "open", onOpen);
      addSocketListener(ws, "error", onError);
      addSocketListener(ws, "close", onClose);
      if (ws.readyState === 1) {
        onOpen();
      }
    });

    const tracked = opening.finally(() => {
      if (this.opening === tracked) {
        this.opening = null;
      }
    });
    this.opening = tracked;
    return tracked;
  }

  async publish(event: NostrEvent): Promise<void> {
    const ws = await this.ensureOpen();
    try {
      ws.send(JSON.stringify(["EVENT", event]));
    } catch (error) {
      throw new SdkError(`Failed to publish event: ${errorMessage(error)}`);
    }
  }

  async query(filter: NostrFilter): Promise<NostrEvent[]> {
    const ws = await this.ensureOpen();
    this.subCounter += 1;
    const subId = `sub-${this.subCounter}-${Date.now().toString(36)}`;

    return await new Promise<NostrEvent[]>((resolve, reject) => {
      const events: NostrEvent[] = [];
      let settled = false;
      let timer: ReturnType<typeof setTimeout> | undefined;

      const sendClose = (): void => {
        try {
          ws.send(JSON.stringify(["CLOSE", subId]));
        } catch {
          // Ignore close frame errors.
        }
      };
      const cleanup = (): void => {
        if (timer !== undefined) {
          clearTimeout(timer);
          timer = undefined;
        }
        removeSocketListener(ws, "message", onMessage);
        removeSocketListener(ws, "error", onError);
        removeSocketListener(ws, "close", onClose);
      };
      const finish = (error?: SdkError): void => {
        if (settled) {
          return;
        }
        settled = true;
        cleanup();
        if (error) {
          reject(error);
        } else {
          resolve(events);
        }
      };
      const handleText = (text: string): void => {
        if (settled) {
          return;
        }
        let message: unknown;
        try {
          message = JSON.parse(text);
        } catch {
          return;
        }
        if (!Array.isArray(message)) {
          return;
        }
        if (message[0] === "EVENT" && message[1] === subId && message[2]) {
          events.push(message[2] as NostrEvent);
        } else if (message[0] === "EOSE" && message[1] === subId) {
          sendClose();
          finish();
        } else if (message[0] === "CLOSED" && message[1] === subId) {
          finish(new SdkError(`Relay closed subscription ${subId}`));
        }
      };
      const onMessage = (event: any): void => {
        const data = event?.data;
        if (typeof data === "string") {
          handleText(data);
        } else if (data instanceof ArrayBuffer) {
          handleText(new TextDecoder().decode(new Uint8Array(data)));
        } else if (ArrayBuffer.isView(data)) {
          handleText(new TextDecoder().decode(data as Uint8Array));
        } else if (typeof Blob !== "undefined" && data instanceof Blob) {
          data.text().then(handleText).catch(() => {});
        }
      };
      const onError = (): void => {
        finish(new SdkError("WebSocket error during query"));
      };
      const onClose = (): void => {
        finish(new SdkError("WebSocket closed during query"));
      };

      timer = setTimeout(() => {
        sendClose();
        finish(new SdkError(`Timed out waiting for relay response after ${this.timeoutMs}ms`));
      }, Math.max(0, this.timeoutMs));
      addSocketListener(ws, "message", onMessage);
      addSocketListener(ws, "error", onError);
      addSocketListener(ws, "close", onClose);

      try {
        ws.send(JSON.stringify(["REQ", subId, filter]));
      } catch (error) {
        finish(new SdkError(`Failed to send query: ${errorMessage(error)}`));
      }
    });
  }
}

export interface NostrDvmOptions {
  model?: string;
  targetProvider?: string;
  maxPolls?: number;
  pollDelayMs?: number;
}

export function renderPrompt(messages: ChatMessage[]): string {
  let out = "<|bos|>";
  for (const message of messages) {
    out += `<|${message.role}|>\n${message.content}<|eos|>`;
  }
  out += "<|assistant|>\n";
  return out;
}

export class NostrDvmClient {
  relay: RelayTransport;
  keys: NostrKeypair;
  options: NostrDvmOptions;

  constructor(relay: RelayTransport, keys: NostrKeypair, options: NostrDvmOptions = {}) {
    this.relay = relay;
    this.keys = keys;
    this.options = { ...(options ?? {}) };
  }

  makeReply(text: string, options?: ChatOptions): ChatReply {
    return {
      text,
      model: options?.model ?? this.options.model ?? "default",
      promptTokens: 0,
      completionTokens: 0,
      finishReason: "stop",
    };
  }

  async runTextJob(prompt: string, options?: ChatOptions): Promise<ChatReply> {
    const model = options?.model ?? this.options.model ?? null;
    const tags: string[][] = [["i", prompt, "text"]];
    if (model !== null && model !== undefined && model.length > 0) {
      tags.push(["param", "model", model]);
    }
    const maxTokens = options?.maxTokens ?? 256;
    tags.push(["param", "max_tokens", String(maxTokens)]);
    if (
      typeof this.options.targetProvider === "string" &&
      this.options.targetProvider.length > 0
    ) {
      tags.push(["p", this.options.targetProvider]);
    }

    const request = this.keys.signEvent({ kind: 5050, tags, content: "" });
    await this.relay.publish(request);
    const requestId = request.id;

    const maxPolls = this.options.maxPolls ?? 500;
    const delay = this.options.pollDelayMs ?? 10;
    const seenFeedback = new Set<string>();
    let streamed = "";

    for (let attempt = 0; attempt < maxPolls; attempt += 1) {
      const events = await this.relay.query({
        kinds: [7000, 6050],
        "#e": [requestId],
        "#p": [this.keys.pubkeyHex],
      });
      let result: NostrEvent | undefined;
      for (const event of events ?? []) {
        if (!event) {
          continue;
        }
        if (event.kind === 7000) {
          if (!seenFeedback.has(event.id)) {
            seenFeedback.add(event.id);
            if (typeof event.content === "string" && event.content.length > 0) {
              streamed += event.content;
            }
          }
        } else if (event.kind === 6050 && result === undefined) {
          result = event;
        }
      }
      if (result !== undefined) {
        const text = result.content || streamed;
        return this.makeReply(text, options);
      }
      if (delay > 0 && attempt + 1 < maxPolls) {
        await new Promise((resolve) => setTimeout(resolve, delay));
      }
    }

    if (streamed.length > 0) {
      return this.makeReply(streamed, options);
    }
    throw new SdkError(`timed out waiting for NIP-90 DVM result for request ${requestId}`);
  }

  async chat(messages: ChatMessage[] | string, options?: ChatOptions): Promise<ChatReply> {
    const normalized = normalizeChatMessages(messages);
    const prompt = renderPrompt(normalized);
    return await this.runTextJob(prompt, options);
  }

  async complete(prompt: string, options?: ChatOptions): Promise<CompletionReply> {
    if (typeof prompt !== "string" || prompt.length === 0) {
      throw new SdkError("prompt must not be empty");
    }
    return await this.runTextJob(prompt, options);
  }

  async streamChat(
    messages: ChatMessage[] | string,
    options?: ChatOptions,
    onChunk?: (delta: string) => void,
  ): Promise<ChatReply> {
    const reply = await this.chat(messages, options);
    if (reply.text.length > 0 && typeof onChunk === "function") {
      onChunk(reply.text);
    }
    return reply;
  }
}
