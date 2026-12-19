# BitOS Intelligence TypeScript SDK

Thin, dependency-free TypeScript client for:

- `bitos-ai-api` OpenAI-compatible HTTP/SSE endpoints (`/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions`)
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
