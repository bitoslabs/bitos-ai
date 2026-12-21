import {
  ApiError,
  BitosApiClient,
  type MarketplaceEvent,
  type SseEvent,
  parsePrometheusText,
  parseSseBuffer,
} from "$services/api-client";
import { afterEach, describe, expect, it, vi } from "vitest";

interface FakeResponseInit {
  status?: number;
  statusText?: string;
  headers?: Record<string, string>;
  json?: unknown;
  text?: string;
  chunks?: string[];
}

function fakeResponse(init: FakeResponseInit = {}): Response {
  const status = init.status ?? 200;
  const statusText =
    init.statusText ?? (status === 200 ? "OK" : status === 204 ? "No Content" : "Error");
  const headers = init.headers ?? {};
  const textBody =
    init.text ??
    (init.json !== undefined ? JSON.stringify(init.json) : init.chunks ? init.chunks.join("") : "");
  let chunkIndex = 0;
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText,
    headers: {
      get: (name: string) => headers[name.toLowerCase()] ?? null,
    },
    async json() {
      return init.json !== undefined ? init.json : JSON.parse(textBody);
    },
    async text() {
      return textBody;
    },
    body: init.chunks
      ? {
          getReader() {
            return {
              async read() {
                if (chunkIndex >= (init.chunks ?? []).length)
                  return { value: undefined, done: true };
                const value = new TextEncoder().encode((init.chunks ?? [])[chunkIndex++]);
                return { value, done: false };
              },
              async releaseLock() {},
              async cancel() {},
            };
          },
        }
      : null,
  } as unknown as Response;
}

function sseResponse(blocks: string[]): Response {
  return fakeResponse({ headers: { "content-type": "text/event-stream" }, chunks: blocks });
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("parseSseBuffer", () => {
  it("parses event/data/id fields and ignores comments/heartbeats", () => {
    const { events, rest } = parseSseBuffer(
      ': keep-alive\n\nevent: worker_updated\nid: 42\ndata: {"worker_id":"w1"}\n\n: ping\n\n',
    );
    expect(rest).toBe("");
    expect(events).toEqual([{ event: "worker_updated", data: '{"worker_id":"w1"}', id: "42" }]);
  });

  it("joins multiline data and normalizes CRLF", () => {
    const { events, rest } = parseSseBuffer("data: line1\r\ndata: line2\r\n\r\n");
    expect(rest).toBe("");
    expect(events).toHaveLength(1);
    expect(events[0].event).toBe("message");
    expect(events[0].data).toBe("line1\nline2");
  });

  it("returns incomplete trailing chunks as rest and accepts them on the next call", () => {
    const first = parseSseBuffer('data: {"type":"job_up');
    expect(first.events).toHaveLength(0);
    expect(first.rest).toBe('data: {"type":"job_up');
    const second = parseSseBuffer(`${first.rest}dated\"}\n\n`);
    expect(second.rest).toBe("");
    expect(second.events).toHaveLength(1);
    expect(second.events[0].data).toBe('{"type":"job_updated"}');
  });

  it("keeps [DONE] sentinel as data and handles data-less events", () => {
    const { events } = parseSseBuffer("data: [DONE]\n\nevent: ping\n\n");
    expect(events.map((e) => [e.event, e.data])).toEqual([
      ["message", "[DONE]"],
      ["ping", ""],
    ]);
  });

  it("skips empty blocks and data-less message blocks", () => {
    const { events } = parseSseBuffer("\n\ndata\n\n");
    expect(events).toHaveLength(0);
    // A named event with no data is still surfaced.
    const named = parseSseBuffer("event: ping\n\n");
    expect(named.events).toEqual([{ event: "ping", data: "", id: undefined }]);
  });
});

describe("parsePrometheusText", () => {
  it("parses counters, gauges, labels and skips comments/invalid lines", () => {
    const text = [
      "# HELP bitos_requests_total Requests",
      "# TYPE bitos_requests_total counter",
      "bitos_requests_total 42",
      'http_requests_total{method="GET",code="200"} 12',
      'http_requests_total{method="POST",code="500"} 3.5',
      "  bitos_tokens_per_second 123.45  ",
      "bitos_queue_depth 7 1700000000000",
      "invalid line without value",
      "bad_metric NaN",
      "also_bad Inf",
      "# comment with 99",
      "",
    ].join("\n");
    const metrics = parsePrometheusText(text);
    expect(metrics.bitos_requests_total).toBe(42);
    expect(metrics['http_requests_total{method="GET",code="200"}']).toBe(12);
    expect(metrics['http_requests_total{method="POST",code="500"}']).toBe(3.5);
    expect(metrics.bitos_tokens_per_second).toBe(123.45);
    expect(metrics.bitos_queue_depth).toBe(7);
    expect(metrics.bad_metric).toBeUndefined();
    expect(metrics.also_bad).toBeUndefined();
    expect(Object.keys(metrics).some((k) => k.includes("invalid") || k.includes("comment"))).toBe(
      false,
    );
  });

  it("keeps the last sample for repeated series and supports scientific notation", () => {
    const metrics = parsePrometheusText(
      ["gpu_load 1", "gpu_load 2", "sci_metric 1.5e3", "ratio -0.25", "neg -3"].join("\n"),
    );
    expect(metrics.gpu_load).toBe(2);
    expect(metrics.sci_metric).toBe(1500);
    expect(metrics.ratio).toBe(-0.25);
    expect(metrics.neg).toBe(-3);
  });

  it("returns an empty map for empty or comment-only input", () => {
    expect(parsePrometheusText("")).toEqual({});
    expect(parsePrometheusText("# only a comment\n")).toEqual({});
  });
});

describe("BitosApiClient request", () => {
  it("normalizes base URL and API keys", () => {
    const client = new BitosApiClient("https://node.example///", "  secret-key  ");
    expect(client.baseUrl).toBe("https://node.example");
    expect(client.apiKey).toBe("secret-key");
    expect(client.buildHeaders({ "X-Test": "1" })).toEqual({
      Accept: "application/json",
      "X-Test": "1",
      Authorization: "Bearer secret-key",
    });
    expect(client.buildHeaders({}, false)).toEqual({ Accept: "application/json" });
    client.setApiKey("   ");
    expect(client.apiKey).toBeNull();
    const fromEp = BitosApiClient.fromEndpoint({
      id: "ep",
      label: "EP",
      baseUrl: "http://127.0.0.1:8080/",
      apiKey: "k",
    });
    expect(fromEp.apiKey).toBe("k");
  });

  it("injects bearer auth only when requested and sends JSON bodies", async () => {
    const fetchMock = vi.fn(async () =>
      fakeResponse({ headers: { "content-type": "application/json" }, json: { data: [] } }),
    );
    vi.stubGlobal("fetch", fetchMock);
    const client = new BitosApiClient("http://127.0.0.1:8080/", "owner-key");

    const result = await client.adminLoadModel({ model: "bitos-seed-nano" });
    expect(result).toEqual({ data: [] });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("http://127.0.0.1:8080/v1/admin/models/load");
    expect(init.method).toBe("POST");
    expect(init.body).toBe(JSON.stringify({ model: "bitos-seed-nano" }));
    expect(init.headers).toMatchObject({
      Accept: "application/json",
      "Content-Type": "application/json",
      Authorization: "Bearer owner-key",
    });

    fetchMock.mockResolvedValueOnce(
      fakeResponse({ headers: { "content-type": "application/json" }, json: { status: "ok" } }),
    );
    await client.health();
    const [, healthInit] = fetchMock.mock.calls[1] as unknown as [string, RequestInit];
    expect(healthInit.headers).not.toHaveProperty("Authorization");
  });

  it("handles 204, text responses and url-encoded paths", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(fakeResponse({ status: 204, statusText: "No Content" }))
      .mockResolvedValueOnce(
        fakeResponse({ headers: { "content-type": "text/plain" }, text: "ok" }),
      );
    vi.stubGlobal("fetch", fetchMock);
    const client = new BitosApiClient("http://127.0.0.1:8080");

    await expect(client.cancelMarketplaceJob("job-1")).resolves.toBeUndefined();
    const [cancelUrl] = fetchMock.mock.calls[0] as unknown as [string];
    expect(cancelUrl).toBe("http://127.0.0.1:8080/v1/marketplace/jobs/job-1/cancel");

    await expect(client.ready()).resolves.toBe("ok");
  });

  it("encodes job ids in marketplace endpoints", async () => {
    const fetchMock = vi.fn(async () => fakeResponse({ json: { ok: true } }));
    vi.stubGlobal("fetch", fetchMock);
    const client = new BitosApiClient("http://127.0.0.1:8080");
    await client.completeMarketplaceJob("job/with space", { ok: true });
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("http://127.0.0.1:8080/v1/marketplace/jobs/job%2Fwith%20space/complete");
    expect(init.method).toBe("POST");
  });

  it("throws typed ApiError for 401/404/503 and extracts error messages", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        fakeResponse({
          status: 401,
          statusText: "Unauthorized",
          headers: { "content-type": "application/json" },
          json: { error: { message: "missing owner api key" } },
        }),
      )
      .mockResolvedValueOnce(
        fakeResponse({ status: 404, statusText: "Not Found", text: "not here" }),
      )
      .mockResolvedValueOnce(
        fakeResponse({
          status: 503,
          statusText: "Service Unavailable",
          json: { message: "warming up" },
        }),
      );
    vi.stubGlobal("fetch", fetchMock);
    const client = new BitosApiClient("http://127.0.0.1:8080");

    await expect(client.paymentsLedger()).rejects.toMatchObject({
      name: "ApiError",
      status: 401,
      message: "missing owner api key",
    });
    await expect(client.models()).rejects.toMatchObject({ status: 404, message: "not here" });
    const err = await client.nodeStatus().catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err).toMatchObject({ status: 503, message: "warming up" });
  });

  it("wraps network failures as status 0 ApiError", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("connection refused")));
    const client = new BitosApiClient("http://127.0.0.1:8080");
    await expect(client.nodeStatus()).rejects.toMatchObject({
      name: "ApiError",
      status: 0,
      message: "connection refused",
    });
  });

  it("aborts timed-out requests", async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn((_url: string, init?: RequestInit) => {
      return new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () =>
          reject(init.signal?.reason ?? new Error("aborted")),
        );
      });
    });
    vi.stubGlobal("fetch", fetchMock);
    const client = new BitosApiClient("http://127.0.0.1:8080");
    const request = client.request("/v1/slow", { timeoutMs: 25 });
    const assertion = expect(request).rejects.toMatchObject({ name: "ApiError", status: 0 });
    await vi.advanceTimersByTimeAsync(26);
    await assertion;
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("fetches raw Prometheus metrics text and surfaces non-2xx", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        fakeResponse({ headers: { "content-type": "text/plain" }, text: "up 1\n" }),
      )
      .mockResolvedValueOnce(fakeResponse({ status: 404, statusText: "Not Found" }));
    vi.stubGlobal("fetch", fetchMock);
    const client = new BitosApiClient("http://127.0.0.1:8080", "secret");
    await expect(client.metricsText()).resolves.toBe("up 1\n");
    const [, metricsInit] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(metricsInit.headers).not.toHaveProperty("Authorization");
    await expect(client.metricsText()).rejects.toMatchObject({ status: 404 });
  });
});

describe("BitosApiClient streamChat", () => {
  it("streams split SSE chunks, [DONE] and metadata", async () => {
    const fetchMock = vi.fn(async () =>
      sseResponse([
        'data: {"model":"bitos-seed-nano","choices":[{"delta":{"content":"Hel',
        'lo"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":" โลก"}}]}\n\n',
        ": heartbeat\n\n",
        "data: [DONE]\n\n",
        'data: {"usage":{"completion_tokens":3}}\n\n',
      ]),
    );
    vi.stubGlobal("fetch", fetchMock);
    const client = new BitosApiClient("http://127.0.0.1:8080", "key");
    const tokens: string[] = [];
    const done = vi.fn();
    const onError = vi.fn();
    await client.streamChat(
      [
        { role: "system", content: "Be brief" },
        { role: "user", content: "สวัสดี" },
      ],
      {
        model: "bitos-seed-nano",
        temperature: 0.2,
        maxTokens: 64,
        topP: 0.9,
        seed: 7,
        stop: ["END"],
      },
      { onToken: (t) => tokens.push(t), onDone: done, onError },
      new AbortController().signal,
    );
    expect(tokens.join("")).toBe("Hello โลก");
    expect(onError).not.toHaveBeenCalled();
    expect(done).toHaveBeenCalledTimes(1);
    expect(done.mock.calls[0][0]).toMatchObject({ model: "bitos-seed-nano", tokens: 3 });
    expect(typeof done.mock.calls[0][0].latencyMs).toBe("number");

    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("http://127.0.0.1:8080/v1/chat/completions");
    expect(init.method).toBe("POST");
    expect(init.headers).toMatchObject({
      Accept: "text/event-stream",
      "Content-Type": "application/json",
      Authorization: "Bearer key",
    });
    expect(JSON.parse(String(init.body))).toEqual({
      model: "bitos-seed-nano",
      messages: [
        { role: "system", content: "Be brief" },
        { role: "user", content: "สวัสดี" },
      ],
      stream: true,
      max_tokens: 64,
      temperature: 0.2,
      top_p: 0.9,
      seed: 7,
      stop: ["END"],
    });
  });

  it("emits non-JSON data frames as plain tokens", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        sseResponse(["data: plain token\n\n", 'data: {"choices":[{"text":"!"}]}\n\n']),
      ),
    );
    const client = new BitosApiClient("http://127.0.0.1:8080");
    const tokens: string[] = [];
    await client.streamChat(
      [{ role: "user", content: "hi" }],
      {},
      { onToken: (t) => tokens.push(t) },
    );
    expect(tokens).toEqual(["plain token", "!"]);
  });

  it("calls onError with ApiError for non-2xx responses", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        fakeResponse({ status: 401, statusText: "Unauthorized", json: { error: "bad api key" } }),
      ),
    );
    const client = new BitosApiClient("http://127.0.0.1:8080");
    const onError = vi.fn();
    const onDone = vi.fn();
    await client.streamChat(
      [{ role: "user", content: "hi" }],
      { model: "m" },
      { onToken: vi.fn(), onError, onDone },
    );
    expect(onDone).not.toHaveBeenCalled();
    expect(onError).toHaveBeenCalledTimes(1);
    expect(onError.mock.calls[0][0]).toMatchObject({
      name: "ApiError",
      status: 401,
      message: "bad api key",
    });
  });

  it("silently returns when already aborted and reports body-less responses", async () => {
    const aborted = new AbortController();
    aborted.abort();
    const fetchMock = vi.fn(async (_url: string, init?: RequestInit) => {
      if (init?.signal?.aborted) throw new DOMException("Aborted", "AbortError");
      return fakeResponse();
    });
    vi.stubGlobal("fetch", fetchMock);
    const client = new BitosApiClient("http://127.0.0.1:8080");
    const onError = vi.fn();
    await client.streamChat(
      [{ role: "user", content: "hi" }],
      { model: "m" },
      { onToken: vi.fn(), onError },
      aborted.signal,
    );
    expect(onError).not.toHaveBeenCalled();

    vi.stubGlobal(
      "fetch",
      vi.fn(async () => fakeResponse({ json: {} })),
    );
    await client.streamChat(
      [{ role: "user", content: "hi" }],
      { model: "m" },
      { onToken: vi.fn(), onError },
    );
    expect(onError).toHaveBeenCalledWith(
      expect.objectContaining({ message: "response has no body" }),
    );
  });
});

describe("BitosApiClient subscribeMarketplaceEvents", () => {
  it("parses events, reconnects after a failure and aborts cleanly", async () => {
    const fetchMock = vi
      .fn()
      .mockRejectedValueOnce(new Error("relay down"))
      .mockResolvedValueOnce(
        sseResponse([
          'event: worker_updated\ndata: {"type":"worker_updated","worker_id":"w1","online":true}\n\n',
          'data: {"type":"job_updated","job_id":"j1"}\n\n',
          "data: not-json\n\n",
        ]),
      );
    vi.stubGlobal("fetch", fetchMock);
    const client = new BitosApiClient("http://127.0.0.1:8080");
    const events: MarketplaceEvent[] = [];
    const states: Array<[string, number]> = [];
    let stop: (() => void) | null = null;

    stop = client.subscribeMarketplaceEvents(
      (event) => {
        events.push(event);
        // Stop after the third streamed frame so no further reconnect is scheduled.
        if (events.length >= 3) stop?.();
      },
      (state, attempt) => states.push([state, attempt]),
      { baseDelayMs: 5, maxDelayMs: 20, maxRetries: 3 },
    );

    await vi.waitFor(() => expect(events.length).toBeGreaterThanOrEqual(3), {
      timeout: 1000,
      interval: 5,
    });
    stop?.();
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(states.map(([s]) => s)).toContain("connecting");
    expect(states.map(([s]) => s)).toContain("reconnecting");
    expect(states.map(([s]) => s)).toContain("open");

    expect(events[0]).toMatchObject({
      type: "worker_updated",
      payload: { worker_id: "w1", online: true },
    });
    expect(typeof events[0].at).toBe("number");
    expect(events[1]).toMatchObject({ type: "job_updated", payload: { job_id: "j1" } });
    expect(events[2]).toMatchObject({ type: "message", payload: { data: "not-json" } });

    const [, init] = fetchMock.mock.calls[1] as unknown as [string, RequestInit];
    expect(init.headers).toMatchObject({ Accept: "text/event-stream" });
  });

  it("respects maxRetries and closes when the stream never recovers", async () => {
    const fetchMock = vi.fn(async () =>
      fakeResponse({ status: 503, statusText: "Service Unavailable" }),
    );
    vi.stubGlobal("fetch", fetchMock);
    const client = new BitosApiClient("http://127.0.0.1:8080");
    const states: Array<[string, number]> = [];
    const onEvent = vi.fn();

    const stop = client.subscribeMarketplaceEvents(
      onEvent,
      (state, attempt) => states.push([state, attempt]),
      { baseDelayMs: 1, maxDelayMs: 4, maxRetries: 2 },
    );

    await vi.waitFor(() => expect(states.some(([s]) => s === "closed")).toBe(true), {
      timeout: 1000,
      interval: 5,
    });
    stop();
    expect(fetchMock).toHaveBeenCalledTimes(3);
    expect(onEvent).not.toHaveBeenCalled();
    expect(states.filter(([s]) => s === "reconnecting").map(([, a]) => a)).toEqual([1, 2]);
    expect(states.some(([s, a]) => s === "closed" && a === 2)).toBe(true);
  });

  it("stops immediately when the caller aborts via AbortSignal", async () => {
    const fetchMock = vi.fn((_url: string, init?: RequestInit) => {
      return new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () =>
          reject(new DOMException("Aborted", "AbortError")),
        );
      });
    });
    vi.stubGlobal("fetch", fetchMock);
    const client = new BitosApiClient("http://127.0.0.1:8080");
    const controller = new AbortController();
    const states: string[] = [];
    client.subscribeMarketplaceEvents(vi.fn(), (state) => states.push(state), {
      signal: controller.signal,
      baseDelayMs: 1,
      maxRetries: 5,
    });
    await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    controller.abort();
    await vi.waitFor(() => expect(states).toContain("closed"));
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});

// Type-level sanity: SseEvent shape used by consumers.
const _sseShape: SseEvent = { event: "message", data: "x" };
void _sseShape;
