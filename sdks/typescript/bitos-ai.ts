// BitOS Intelligence thin TypeScript SDK client (T-11.4).
// Targets the OpenAI-compatible HTTP API (`bitos-ai-api`) and Nostr NIP-90 DVMs.
// Uses only Node.js built-ins and Web standard `fetch`, `TextDecoder`, and `WebSocket`.

import { createHash, randomBytes } from "node:crypto";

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

export interface ServerHealth {
  status: string;
  service: string;
  version: string;
}

export type PaymentRail = "Lightning" | { Cashu: { mint_url: string } };

export type WorkerStatus = "Available" | "Busy" | "Paused" | "Offline";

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
