# BitOS Intelligence TypeScript SDK

Thin, dependency-free TypeScript client for:

- `bitos-ai-api` OpenAI-compatible HTTP/SSE endpoints (`/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions`)
- `bitos-ai-api` bidirectional WebSocket chat endpoint (`/ws/chat`) via `WsChatClient`
- Compute marketplace HTTP endpoints (`/v1/marketplace/workers`, `/v1/marketplace/jobs`, `/v1/marketplace/escrow/deposit`, `/v1/marketplace/tick`)
- BitOS Nostr NIP-90 DVM jobs (`kind: 5050` request, `7000` feedback, `6050` result) with an in-memory or WebSocket relay transport

Requires Node.js 24+ (native `.ts` type stripping). No install step or npm dependencies.

## HTTP API: chat, streaming, and models

```ts
import { BitosClient } from "./bitos-ai.ts";
const client = new BitosClient("http://127.0.0.1:8080", "api-key", "bitos-test");
const reply = await client.chat([{ role: "user", content: "Hi!" }]);
const stream = await client.streamChat("Tell me a story", {}, (delta) => process.stdout.write(delta));
console.log(reply.text, stream.finishReason, await client.health(), await client.models());
```

## Compute marketplace

```ts
import { BitosClient } from "./bitos-ai.ts";
const client = new BitosClient("http://127.0.0.1:8080", "api-key");

const worker = {
  worker_id: "worker-1",
  models: ["bitos-test"],
  quantizations: ["q8"],
  vram_mb: 8192,
  ram_mb: 16384,
  compute_score: 80,
  latency_ms: 200,
  price_msats_per_1k_tokens: 100,
  payment_rails: ["Lightning" as const],
  status: "Available" as const,
  updated_at_ms: 1000,
  reliability_bps: 9000,
};
await client.marketplaceRegisterWorker(worker);
console.log(await client.marketplaceWorkers());

await client.marketplaceDeposit({
  owner_id: "requester",
  rail: "Lightning",
  amount_msats: 10000,
});
const receipt = await client.marketplaceSubmitJob(
  {
    job_id: "job-1",
    requester_id: "requester",
    requirements: { model: "bitos-test", quantization: "q8", min_vram_mb: 4096 },
    tokens: { input_tokens: 1000, max_output_tokens: 1000 },
    max_budget_msats: 1000,
    payment_rail: "Lightning",
    created_at_ms: 500,
  },
  1000, // optional now_ms
);
console.log(receipt.assignment, receipt.escrow);

await client.marketplaceCompleteJob("job-1", {
  actual_cost_msats: 200,
  actual_latency_ms: 150,
  settlement_ref: "zap-receipt-1",
});
console.log(await client.marketplaceJobs());
await client.marketplaceDeregisterWorker("worker-1");
```

The other helpers are `marketplaceFailJob`, `marketplaceCancelJob`, and `marketplaceTick`. Request bodies use the API's snake_case wire fields; `now_ms` is omitted when not provided. Worker and job path ids are percent-encoded, and empty ids throw `SdkError` before any request is sent. Errors from the API surface as `SdkError` with `status`.

## Chat and completion options

`client.chat`, `client.complete`, and `client.streamChat` accept an optional `ChatOptions` object:

| Option | Wire field | Type | Notes |
| --- | --- | --- | --- |
| `maxTokens` | `max_tokens` | `number` | Defaults to `256` |
| `temperature` | `temperature` | `number` | Omitted unless set |
| `topP` | `top_p` | `number` | Omitted unless set |
| `topK` | `top_k` | `number` | Omitted unless set; `0` disables top-k filtering server-side |
| `minP` | `min_p` | `number` | Omitted unless set; range `[0, 1)` |
| `repetitionPenalty` | `repetition_penalty` | `number` | Omitted unless set; must be `> 0` |
| `frequencyPenalty` | `frequency_penalty` | `number` | Omitted unless set |
| `presencePenalty` | `presence_penalty` | `number` | Omitted unless set |
| `seed` | `seed` | `number` | Omitted unless set |
| `stop` | `stop` | `string[]` | Omitted unless set |
| `model` | `model` | `string` | Defaults to the client's model |

All fields are optional; unset fields are omitted from the JSON request body so server defaults apply.

```ts
const reply = await client.chat("Hi", {
  maxTokens: 64,
  temperature: 0.7,
  topP: 0.9,
  topK: 40,
  minP: 0.05,
  repetitionPenalty: 1.1,
  frequencyPenalty: 0.2,
  presencePenalty: 0.3,
});
```

## WebSocket chat client (`/ws/chat`)

`WsChatClient` implements the `/ws/chat` protocol directly over Node's `node:http`/`node:https` upgrade support (a dependency-free RFC 6455 client) so it can send `Authorization: Bearer <key>` on the WebSocket upgrade request, which the global `WebSocket` API cannot do. It accepts full `ws://`/`wss://` endpoint URLs or `http://`/`https://` API base URLs (bases normalize to `/ws/chat`; paths are preserved).

```ts
import { WsChatClient } from "./bitos-ai.ts";

const ws = new WsChatClient("http://127.0.0.1:8080", {
  apiKey: process.env.BITOS_API_KEY,
  model: "bitos-test",
  timeoutMs: 60000,
});

const reply = await ws.chatStream(
  [{ role: "user", content: "Hi over WebSocket" }],
  { maxTokens: 64, temperature: 0.7, topP: 0.9, topK: 40, seed: 42 },
  (delta) => process.stdout.write(delta),
);
console.log(reply.text, reply.finishReason);

const simple = await ws.chat("One-shot reply");
```

| Option | Type | Notes |
| --- | --- | --- |
| `apiKey` | `string` | Sent as `Authorization: Bearer <key>` on the upgrade request; control characters are rejected. |
| `model` | `string` | Label reported in `ChatReply.model` (defaults to `"default"`); the WS protocol has no model field. |
| `timeoutMs` | `number` | Handshake and per-frame read timeout in milliseconds. Defaults to `60000`; `0` disables timeouts. |

`ChatOptions` are mapped to snake_case fields in the `chat` frame: `max_tokens` (defaults to `256`), `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`, `seed`, and `stop` (omitted when empty). The server's `delta`, `done`, `aborted`, `error`, and `pong` frames are handled; if the `onDelta` callback throws, the client sends an `abort` frame and closes the socket. All failures are thrown as `SdkError` (with `status` for rejected upgrade responses), and API keys are never logged or included in error messages.

## Nostr NIP-90 DVM client

```ts
import { NostrDvmClient, NostrKeypair, WebSocketRelay } from "./bitos-ai.ts";
const dvm = new NostrDvmClient(new WebSocketRelay("ws://127.0.0.1:8081"), NostrKeypair.generate(), { model: "bitos-dvm-nano" });
const reply = await dvm.chat("Hello Nostr");
const completion = await dvm.complete("Once upon a time", { maxTokens: 32 });
const streamed = await dvm.streamChat("Stream it", {}, (delta) => console.log(delta));
console.log(reply.text, completion.finishReason, streamed.text);
```

`InMemoryRelay` is also exported for tests and local simulation. Errors are thrown as `SdkError` (with `status` set for HTTP failures).

Tests use Node's built-in test runner and an in-process HTTP mock server. Run from this directory:

```bash
node --test bitos-ai.test.ts
```
