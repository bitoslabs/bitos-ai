import type {
  AdminModelInfo,
  AdminStatus,
  ChatMessage,
  ChatOptions,
  EndpointConfig,
  MarketplaceJobs,
  ModelInfo,
  NodeStatusResponse,
  PaymentsLedger,
  WorkerProfile,
} from "$lib/types";

export class ApiError extends Error {
  status: number;
  body: unknown;

  constructor(message: string, status: number, body?: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.body = body;
  }
}

export interface RequestOptions {
  method?: string;
  body?: unknown;
  signal?: AbortSignal;
  timeoutMs?: number;
  headers?: Record<string, string>;
  auth?: boolean;
}

export interface StreamHandlers {
  onToken: (token: string) => void;
  onDone?: (meta: { model?: string; latencyMs?: number; tokens?: number }) => void;
  onError?: (error: Error) => void;
}

export interface SseEvent {
  event: string;
  data: string;
  id?: string;
}

export interface MarketplaceEvent {
  type: string;
  payload: Record<string, unknown>;
  at: number;
}

export interface ReconnectOptions {
  maxRetries?: number;
  baseDelayMs?: number;
  maxDelayMs?: number;
  signal?: AbortSignal;
}

const DEFAULT_TIMEOUT_MS = 15_000;

/** Parse a raw SSE chunk buffer into events, returning the remainder. */
export function parseSseBuffer(buffer: string): { events: SseEvent[]; rest: string } {
  const events: SseEvent[] = [];
  const normalized = buffer.replace(/\r\n/g, "\n");
  const blocks = normalized.split("\n\n");
  const rest = blocks.pop() ?? "";
  for (const block of blocks) {
    if (!block.trim()) continue;
    let event = "message";
    let data = "";
    let id: string | undefined;
    for (const line of block.split("\n")) {
      if (line.startsWith(":")) continue; // heartbeat/comment
      const idx = line.indexOf(":");
      const field = idx === -1 ? line : line.slice(0, idx);
      const value = idx === -1 ? "" : line.slice(idx + 1).replace(/^ /, "");
      if (field === "event") event = value;
      else if (field === "data") data = data ? `${data}\n${value}` : value;
      else if (field === "id") id = value;
    }
    if (data !== "" || event !== "message") events.push({ event, data, id });
  }
  return { events, rest };
}

/** Parse Prometheus text exposition format into a metric map (last sample per series). */
export function parsePrometheusText(text: string): Record<string, number> {
  const out: Record<string, number> = {};
  for (const rawLine of text.split("\n")) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#")) continue;
    const match = line.match(/^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eE]+)/);
    if (!match) continue;
    const name = match[1];
    const labels = match[2] ?? "";
    const value = Number(match[3]);
    if (Number.isNaN(value)) continue;
    const key = labels ? `${name}${labels}` : name;
    out[key] = value;
    if (!labels) out[name] = value;
  }
  return out;
}

export class BitosApiClient {
  baseUrl: string;
  apiKey: string | null;

  constructor(baseUrl = "http://127.0.0.1:8080", apiKey: string | null = null) {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this.apiKey = apiKey?.trim() ? apiKey.trim() : null;
  }

  static fromEndpoint(endpoint: EndpointConfig): BitosApiClient {
    return new BitosApiClient(endpoint.baseUrl, endpoint.apiKey ?? null);
  }

  setApiKey(key: string | null): void {
    this.apiKey = key?.trim() ? key.trim() : null;
  }

  buildHeaders(extra: Record<string, string> = {}, auth = true): Record<string, string> {
    const headers: Record<string, string> = { Accept: "application/json", ...extra };
    if (auth && this.apiKey) headers.Authorization = `Bearer ${this.apiKey}`;
    return headers;
  }

  async request<T>(path: string, options: RequestOptions = {}): Promise<T> {
    const {
      method = "GET",
      body,
      signal,
      timeoutMs = DEFAULT_TIMEOUT_MS,
      headers = {},
      auth = true,
    } = options;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(new Error("request timed out")), timeoutMs);
    const onAbort = () => controller.abort(signal?.reason);
    if (signal) {
      if (signal.aborted) controller.abort(signal.reason);
      else signal.addEventListener("abort", onAbort, { once: true });
    }
    try {
      const init: RequestInit = {
        method,
        headers: this.buildHeaders(
          body !== undefined ? { "Content-Type": "application/json", ...headers } : headers,
          auth,
        ),
        body: body !== undefined ? JSON.stringify(body) : undefined,
        signal: controller.signal,
      };
      let response: Response;
      try {
        response = await fetch(`${this.baseUrl}${path}`, init);
      } catch (error) {
        if (signal?.aborted) throw error;
        throw new ApiError(error instanceof Error ? error.message : "network error", 0);
      }
      if (!response.ok) {
        let parsed: unknown = null;
        let message = `${response.status} ${response.statusText}`;
        try {
          const text = await response.text();
          try {
            parsed = JSON.parse(text);
            const errBody = parsed as { error?: { message?: string } | string; message?: string };
            const detail =
              typeof errBody?.error === "string"
                ? errBody.error
                : (errBody?.error?.message ?? errBody?.message);
            if (detail) message = detail;
          } catch {
            if (text) message = text.slice(0, 300);
          }
        } catch {
          // ignore body read errors
        }
        throw new ApiError(message, response.status, parsed);
      }
      if (response.status === 204) return undefined as T;
      const contentType = response.headers.get("content-type") ?? "";
      if (contentType.includes("application/json")) return (await response.json()) as T;
      return (await response.text()) as unknown as T;
    } finally {
      clearTimeout(timer);
      if (signal) signal.removeEventListener("abort", onAbort);
    }
  }

  // ---- Health & status ----
  async health(): Promise<{ status: string; service?: string; version?: string }> {
    return this.request("/health", { auth: false, timeoutMs: 5000 });
  }

  async ready(): Promise<{ status: string; [key: string]: unknown }> {
    return this.request("/health/ready", { auth: false, timeoutMs: 5000 });
  }

  async live(): Promise<{ status: string }> {
    return this.request("/health/live", { auth: false, timeoutMs: 5000 });
  }

  async metricsText(): Promise<string> {
    const response = await fetch(`${this.baseUrl}/metrics`, {
      headers: this.buildHeaders({ Accept: "text/plain" }, false),
    });
    if (!response.ok) {
      throw new ApiError(`${response.status} ${response.statusText}`, response.status);
    }
    return response.text();
  }

  async nodeStatus(): Promise<NodeStatusResponse> {
    return this.request("/v1/node/status");
  }

  async paymentsLedger(): Promise<PaymentsLedger> {
    return this.request("/v1/payments/ledger");
  }

  // ---- Models ----
  async models(): Promise<{ data: ModelInfo[] }> {
    return this.request("/v1/models");
  }

  // ---- Admin ----
  async adminStatus(): Promise<AdminStatus> {
    return this.request("/v1/admin/status");
  }

  async adminModels(): Promise<{ data?: AdminModelInfo[]; models?: AdminModelInfo[] }> {
    return this.request("/v1/admin/models");
  }

  async adminLoadModel(body: { model: string; [key: string]: unknown }): Promise<unknown> {
    return this.request("/v1/admin/models/load", { method: "POST", body });
  }

  async adminUnloadModel(body: { model: string; [key: string]: unknown }): Promise<unknown> {
    return this.request("/v1/admin/models/unload", { method: "POST", body });
  }

  async adminReloadModel(body: { model: string; [key: string]: unknown }): Promise<unknown> {
    return this.request("/v1/admin/models/reload", { method: "POST", body });
  }

  async adminAttachLora(body: {
    model: string;
    adapter: string;
    [key: string]: unknown;
  }): Promise<unknown> {
    return this.request("/v1/admin/models/lora", { method: "POST", body });
  }

  // ---- Marketplace ----
  async marketplaceWorkers(): Promise<{ workers: WorkerProfile[] } | WorkerProfile[]> {
    return this.request("/v1/marketplace/workers");
  }

  async marketplaceJobs(): Promise<MarketplaceJobs> {
    return this.request("/v1/marketplace/jobs");
  }

  async submitMarketplaceJob(body: Record<string, unknown>): Promise<unknown> {
    return this.request("/v1/marketplace/jobs", { method: "POST", body });
  }

  async completeMarketplaceJob(jobId: string, body: Record<string, unknown>): Promise<unknown> {
    return this.request(`/v1/marketplace/jobs/${encodeURIComponent(jobId)}/complete`, {
      method: "POST",
      body,
    });
  }

  async failMarketplaceJob(jobId: string, body: Record<string, unknown>): Promise<unknown> {
    return this.request(`/v1/marketplace/jobs/${encodeURIComponent(jobId)}/fail`, {
      method: "POST",
      body,
    });
  }

  async cancelMarketplaceJob(jobId: string, body: Record<string, unknown> = {}): Promise<unknown> {
    return this.request(`/v1/marketplace/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: "POST",
      body,
    });
  }

  async splitSettleJob(jobId: string, body: Record<string, unknown>): Promise<unknown> {
    return this.request(`/v1/marketplace/jobs/${encodeURIComponent(jobId)}/split-settle`, {
      method: "POST",
      body,
    });
  }

  async depositEscrow(body: Record<string, unknown>): Promise<unknown> {
    return this.request("/v1/marketplace/escrow/deposit", { method: "POST", body });
  }

  // ---- Streaming chat ----
  async streamChat(
    messages: ChatMessage[],
    options: ChatOptions,
    handlers: StreamHandlers,
    signal?: AbortSignal,
  ): Promise<void> {
    const started = performance.now();
    const body: Record<string, unknown> = {
      model: options.model && options.model !== "" ? options.model : "default",
      messages: messages.map((message) => {
        const images = (message.attachments ?? []).filter((a) => a.kind === "image" && a.dataUrl);
        if (images.length === 0) return { role: message.role, content: message.content };
        return {
          role: message.role,
          content: [
            { type: "text", text: message.content },
            ...images.map((image) => ({
              type: "image_url",
              image_url: { url: image.dataUrl },
            })),
          ],
        };
      }),
      stream: true,
    };
    if (options.maxTokens !== undefined) body.max_tokens = options.maxTokens;
    if (options.temperature !== undefined) body.temperature = options.temperature;
    if (options.topP !== undefined) body.top_p = options.topP;
    if (options.seed !== undefined) body.seed = options.seed;
    if (options.stop !== undefined) body.stop = options.stop;

    let response: Response;
    try {
      response = await fetch(`${this.baseUrl}/v1/chat/completions`, {
        method: "POST",
        headers: this.buildHeaders(
          { "Content-Type": "application/json", Accept: "text/event-stream" },
          true,
        ),
        body: JSON.stringify(body),
        signal,
      });
    } catch (error) {
      if (signal?.aborted) return;
      handlers.onError?.(error instanceof Error ? error : new Error("network error"));
      return;
    }
    if (!response.ok) {
      let detail = `${response.status} ${response.statusText}`;
      try {
        const text = await response.text();
        const parsed = JSON.parse(text) as { error?: { message?: string } | string };
        detail =
          typeof parsed.error === "string" ? parsed.error : (parsed.error?.message ?? detail);
      } catch {
        // keep status text
      }
      handlers.onError?.(new ApiError(detail, response.status));
      return;
    }
    if (!response.body) {
      handlers.onError?.(new Error("response has no body"));
      return;
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let tokens = 0;
    let model: string | undefined;
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parsed = parseSseBuffer(buffer);
        buffer = parsed.rest;
        for (const event of parsed.events) {
          if (event.data === "[DONE]") continue;
          try {
            const json = JSON.parse(event.data) as {
              model?: string;
              choices?: Array<{ delta?: { content?: string }; text?: string }>;
              usage?: { completion_tokens?: number };
            };
            if (json.model) model = json.model;
            const delta = json.choices?.[0]?.delta?.content ?? json.choices?.[0]?.text ?? "";
            if (delta) {
              tokens += 1;
              handlers.onToken(delta);
            }
            if (json.usage?.completion_tokens) tokens = json.usage.completion_tokens;
          } catch {
            if (event.data.trim()) handlers.onToken(event.data);
          }
        }
      }
      handlers.onDone?.({ model, latencyMs: performance.now() - started, tokens });
    } catch (error) {
      if (signal?.aborted) return;
      handlers.onError?.(error instanceof Error ? error : new Error("stream failed"));
    } finally {
      try {
        await reader.releaseLock();
      } catch {
        // ignore
      }
    }
  }

  // ---- Marketplace SSE with exponential backoff reconnect ----
  subscribeMarketplaceEvents(
    onEvent: (event: MarketplaceEvent) => void,
    onStatus?: (state: "connecting" | "open" | "reconnecting" | "closed", attempt: number) => void,
    options: ReconnectOptions = {},
  ): () => void {
    const {
      maxRetries = Number.POSITIVE_INFINITY,
      baseDelayMs = 500,
      maxDelayMs = 10_000,
      signal,
    } = options;
    let closed = false;
    let attempt = 0;
    let controller: AbortController | null = null;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;

    const aborted = () => closed || Boolean(signal?.aborted);

    const wait = (ms: number) =>
      new Promise<void>((resolve) => {
        retryTimer = setTimeout(resolve, ms);
      });

    const run = async () => {
      while (!aborted()) {
        onStatus?.(attempt === 0 ? "connecting" : "reconnecting", attempt);
        controller = new AbortController();
        const onOuterAbort = () => controller?.abort();
        signal?.addEventListener("abort", onOuterAbort, { once: true });
        try {
          const response = await fetch(`${this.baseUrl}/v1/marketplace/events`, {
            headers: this.buildHeaders({ Accept: "text/event-stream" }, false),
            signal: controller.signal,
          });
          if (!response.ok || !response.body) {
            throw new ApiError(`${response.status} ${response.statusText}`, response.status);
          }
          attempt = 0;
          onStatus?.("open", 0);
          const reader = response.body.getReader();
          const decoder = new TextDecoder();
          let buffer = "";
          while (!aborted()) {
            const { value, done } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const parsed = parseSseBuffer(buffer);
            buffer = parsed.rest;
            for (const event of parsed.events) {
              if (!event.data) continue;
              try {
                const payload = JSON.parse(event.data) as Record<string, unknown>;
                onEvent({
                  type:
                    event.event === "message"
                      ? String(payload.type ?? payload.event ?? "message")
                      : event.event,
                  payload,
                  at: Date.now(),
                });
              } catch {
                onEvent({ type: event.event, payload: { data: event.data }, at: Date.now() });
              }
            }
          }
          try {
            await reader.releaseLock();
          } catch {
            // ignore
          }
        } catch {
          // fall through to reconnect
        } finally {
          signal?.removeEventListener("abort", onOuterAbort);
        }
        if (aborted()) break;
        if (attempt >= maxRetries) {
          onStatus?.("closed", attempt);
          break;
        }
        attempt += 1;
        const delay = Math.min(maxDelayMs, baseDelayMs * 2 ** (attempt - 1));
        await wait(delay);
      }
      onStatus?.("closed", attempt);
    };

    void run();

    return () => {
      closed = true;
      if (retryTimer) clearTimeout(retryTimer);
      controller?.abort();
    };
  }
}
