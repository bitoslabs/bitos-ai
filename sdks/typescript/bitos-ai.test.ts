import { createHash } from "node:crypto";
import { createServer } from "node:http";
import { test } from "node:test";
import assert from "node:assert/strict";

import {
  BitosClient,
  InMemoryRelay,
  NostrDvmClient,
  NostrKeypair,
  SdkError,
  renderPrompt,
} from "./bitos-ai.ts";

async function readBody(req: any): Promise<string> {
  const chunks: Buffer[] = [];
  for await (const chunk of req) {
    chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
  }
  return Buffer.concat(chunks).toString("utf8");
}

async function startServer(handler: (req: any, res: any) => Promise<void> | void): Promise<{
  url: string;
  close: () => Promise<void>;
}> {
  const server = createServer((req, res) => {
    Promise.resolve(handler(req, res)).catch((error) => {
      if (!res.headersSent) {
        res.statusCode = 500;
        res.setHeader("Content-Type", "application/json");
      }
      res.end(JSON.stringify({ error: { message: String(error) } }));
    });
  });
  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => resolve());
  });
  const address = server.address();
  const port = typeof address === "object" && address ? address.port : 0;
  return {
    url: `http://127.0.0.1:${port}`,
    close: async () => {
      await new Promise<void>((resolve) => {
        server.close(() => resolve());
        if (typeof (server as any).closeAllConnections === "function") {
          (server as any).closeAllConnections();
        }
      });
    },
  };
}

test("NostrKeypair matches the Rust fixture and signs events", () => {
  const secret = new Uint8Array(32).fill(1);
  const keys = NostrKeypair.fromSecret(secret);
  assert.equal(keys.pubkeyHex, "166e91b853a0b81403d7b17427b7e57d13da6fe70e1389726e7e3336295ebc95");

  const event = keys.signEvent({
    kind: 1,
    tags: [["t", "bitos"]],
    content: "hello",
    createdAt: 1700000000,
  });
  assert.equal(event.id, "301e588e7af82cf2f6b9e4b86bdf39bf66d71f730217c796469794e2b195b369");
  assert.equal(
    event.sig,
    "fcc8273df42bec872606ddf9f7d36fc93184f375a1a8712806d3aaf0cc9ac8357757ed8723be0889111f50727af37a6fb3fe9643128818db2b93493e5ea94255",
  );
  assert.equal(event.pubkey, keys.pubkeyHex);
  assert.equal(event.created_at, 1700000000);
  assert.equal(event.kind, 1);
  assert.equal(event.content, "hello");
  assert.deepEqual(event.tags, [["t", "bitos"]]);

  const fromHex = NostrKeypair.fromSecretHex("01".repeat(32));
  assert.equal(fromHex.pubkeyHex, keys.pubkeyHex);
  assert.equal(fromHex.signEventId(event.id), event.sig);

  const generated = NostrKeypair.generate();
  assert.equal(generated.secret.length, 32);
  assert.equal(generated.pubkeyBytes.length, 32);
  assert.equal(generated.pubkeyHex.length, 64);
});

test("InMemoryRelay query filters by kinds, authors, e/p tags, since, and limit", async () => {
  const relay = new InMemoryRelay();
  const alice = NostrKeypair.fromSecret(new Uint8Array(32).fill(1));
  const bob = NostrKeypair.fromSecret(new Uint8Array(32).fill(2));

  const e1 = alice.signEvent({
    kind: 1,
    tags: [["e", "req-1"], ["p", "alice"]],
    content: "one",
    createdAt: 100,
  });
  const e2 = alice.signEvent({
    kind: 2,
    tags: [["e", "req-2"], ["p", "bob"]],
    content: "two",
    createdAt: 200,
  });
  const e3 = alice.signEvent({
    kind: 100,
    tags: [["e", "req-1"], ["p", "bob"]],
    content: "three",
    createdAt: 300,
  });
  const e4 = bob.signEvent({
    kind: 1,
    tags: [["e", "req-1"], ["p", "alice"]],
    content: "four",
    createdAt: 400,
  });

  await relay.publish(e1);
  await relay.publish(e2);
  await relay.publish(e3);
  await relay.publish(e4);
  assert.equal(relay.events.length, 4);

  const ids = (events: { id: string }[]) => events.map((event) => event.id);

  assert.deepEqual(ids(await relay.query({ kinds: [1] })), [e1.id, e4.id]);
  assert.deepEqual(ids(await relay.query({ authors: [alice.pubkeyHex] })), [e1.id, e2.id, e3.id]);
  assert.deepEqual(ids(await relay.query({ "#e": ["req-1"] })), [e1.id, e3.id, e4.id]);
  assert.deepEqual(ids(await relay.query({ "#p": ["alice"] })), [e1.id, e4.id]);
  assert.deepEqual(ids(await relay.query({ since: 200 })), [e2.id, e3.id, e4.id]);
  assert.deepEqual(ids(await relay.query({ limit: 2 })), [e1.id, e2.id]);
  assert.deepEqual(
    ids(await relay.query({ kinds: [1], "#e": ["req-1"], limit: 1 })),
    [e1.id],
  );
});

test("BitosClient.chat sends an authenticated OpenAI-style request and parses the reply", async () => {
  let captured: any = null;
  const server = await startServer(async (req, res) => {
    const raw = await readBody(req);
    captured = {
      method: req.method,
      url: req.url,
      authorization: req.headers.authorization,
      body: JSON.parse(raw),
    };
    res.statusCode = 200;
    res.setHeader("Content-Type", "application/json");
    res.end(
      JSON.stringify({
        id: "chatcmpl-1",
        object: "chat.completion",
        created: 123,
        model: "bitos-test",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: "Hello from BitOS" },
            finish_reason: "stop",
          },
        ],
        usage: { prompt_tokens: 5, completion_tokens: 7, total_tokens: 12 },
      }),
    );
  });

  try {
    const client = new BitosClient(server.url + "/", "secret-key", "bitos-test");
    const reply = await client.chat([
      { role: "system", content: "Be brief" },
      { role: "user", content: "Hi" },
    ]);

    assert.equal(captured.method, "POST");
    assert.equal(captured.url, "/v1/chat/completions");
    assert.equal(captured.authorization, "Bearer secret-key");
    assert.deepEqual(captured.body.messages, [
      { role: "system", content: "Be brief" },
      { role: "user", content: "Hi" },
    ]);
    assert.equal(captured.body.model, "bitos-test");
    assert.equal(captured.body.max_tokens, 256);
    assert.equal(captured.body.stream, false);
    assert.equal("temperature" in captured.body, false);

    assert.deepEqual(reply, {
      text: "Hello from BitOS",
      model: "bitos-test",
      promptTokens: 5,
      completionTokens: 7,
      finishReason: "stop",
    });
  } finally {
    await server.close();
  }
});

test("BitosClient.complete sends options in snake_case and parses completions", async () => {
  let captured: any = null;
  const server = await startServer(async (req, res) => {
    const raw = await readBody(req);
    captured = {
      method: req.method,
      url: req.url,
      authorization: req.headers.authorization,
      body: JSON.parse(raw),
    };
    res.statusCode = 200;
    res.setHeader("Content-Type", "application/json");
    res.end(
      JSON.stringify({
        id: "cmpl-1",
        object: "text_completion",
        created: 123,
        model: "bitos-complete",
        choices: [{ text: " the end", index: 0, finish_reason: "length" }],
        usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 },
      }),
    );
  });

  try {
    const client = new BitosClient(server.url, "secret-key", "bitos-default");
    const reply = await client.complete("Once upon a time", {
      model: "bitos-complete",
      maxTokens: 12,
      temperature: 0.5,
      topP: 0.9,
      seed: 42,
      stop: ["END"],
    });

    assert.equal(captured.method, "POST");
    assert.equal(captured.url, "/v1/completions");
    assert.equal(captured.authorization, "Bearer secret-key");
    assert.equal(captured.body.prompt, "Once upon a time");
    assert.equal(captured.body.model, "bitos-complete");
    assert.equal(captured.body.max_tokens, 12);
    assert.equal(captured.body.temperature, 0.5);
    assert.equal(captured.body.top_p, 0.9);
    assert.equal(captured.body.seed, 42);
    assert.deepEqual(captured.body.stop, ["END"]);
    assert.equal(captured.body.stream, false);

    assert.deepEqual(reply, {
      text: " the end",
      model: "bitos-complete",
      promptTokens: 3,
      completionTokens: 2,
      finishReason: "length",
    });
  } finally {
    await server.close();
  }
});

test("BitosClient.models and health parse responses and honor base path prefixes", async () => {
  const requests: any[] = [];
  const server = await startServer(async (req, res) => {
    requests.push({ method: req.method, url: req.url });
    res.statusCode = 200;
    res.setHeader("Content-Type", "application/json");
    if (req.url === "/api/v1/models") {
      res.end(
        JSON.stringify({
          object: "list",
          data: [
            { id: "bitos-test", object: "model", created: 1, owned_by: "bitos" },
            { id: "bitos-mini", object: "model", created: 2, owned_by: "bitos" },
          ],
        }),
      );
      return;
    }
    if (req.url === "/api/health") {
      res.end(JSON.stringify({ status: "ok", service: "bitos-ai-api", version: "0.1.0" }));
      return;
    }
    res.statusCode = 404;
    res.end(JSON.stringify({ error: { message: "not found" } }));
  });

  try {
    const client = new BitosClient(server.url + "/api///");
    assert.deepEqual(await client.models(), ["bitos-test", "bitos-mini"]);
    assert.deepEqual(await client.health(), {
      status: "ok",
      service: "bitos-ai-api",
      version: "0.1.0",
    });
    assert.deepEqual(requests, [
      { method: "GET", url: "/api/v1/models" },
      { method: "GET", url: "/api/health" },
    ]);
  } finally {
    await server.close();
  }
});

test("BitosClient.streamChat parses split SSE chunks and invokes onChunk", async () => {
  let captured: any = null;
  const streamEvents = [
    {
      id: "chatcmpl-s",
      object: "chat.completion.chunk",
      created: 1,
      model: "bitos-stream",
      choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }],
    },
    {
      id: "chatcmpl-s",
      object: "chat.completion.chunk",
      created: 1,
      model: "bitos-stream",
      choices: [{ index: 0, delta: { content: "Hi " }, finish_reason: null }],
    },
    {
      id: "chatcmpl-s",
      object: "chat.completion.chunk",
      created: 1,
      model: "bitos-stream",
      choices: [{ index: 0, delta: { content: "there" }, finish_reason: null }],
    },
    {
      id: "chatcmpl-s",
      object: "chat.completion.chunk",
      created: 1,
      model: "bitos-stream",
      choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
    },
  ];
  const fullStream =
    streamEvents.map((event) => `data: ${JSON.stringify(event)}\n\n`).join("") +
    "data: [DONE]\n\n";

  const server = await startServer(async (req, res) => {
    const raw = await readBody(req);
    captured = {
      method: req.method,
      url: req.url,
      authorization: req.headers.authorization,
      accept: req.headers.accept,
      body: JSON.parse(raw),
    };
    res.statusCode = 200;
    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache");
    const writeSizes = [17, 43, 29, 7, 61, 11];
    let offset = 0;
    let index = 0;
    while (offset < fullStream.length) {
      const size = writeSizes[index % writeSizes.length];
      res.write(fullStream.slice(offset, offset + size));
      offset += size;
      index += 1;
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    res.end();
  });

  try {
    const client = new BitosClient(server.url, "secret-key", "bitos-default");
    const chunks: string[] = [];
    const reply = await client.streamChat(
      [{ role: "user", content: "Stream me" }],
      { maxTokens: 20, model: "bitos-stream" },
      (delta) => chunks.push(delta),
    );

    assert.equal(captured.method, "POST");
    assert.equal(captured.url, "/v1/chat/completions");
    assert.equal(captured.authorization, "Bearer secret-key");
    assert.equal(captured.accept, "text/event-stream");
    assert.equal(captured.body.stream, true);
    assert.equal(captured.body.model, "bitos-stream");
    assert.equal(captured.body.max_tokens, 20);

    assert.deepEqual(chunks, ["Hi ", "there"]);
    assert.deepEqual(reply, {
      text: "Hi there",
      model: "bitos-stream",
      promptTokens: 0,
      completionTokens: 0,
      finishReason: "stop",
    });
  } finally {
    await server.close();
  }
});

test("BitosClient rejects non-2xx responses with SdkError and parsed error message", async () => {
  const server = await startServer(async (req, res) => {
    await readBody(req);
    if (req.url === "/v1/completions") {
      res.statusCode = 502;
      res.setHeader("Content-Type", "text/plain");
      res.end("upstream unavailable");
      return;
    }
    res.statusCode = 401;
    res.setHeader("Content-Type", "application/json");
    res.end(JSON.stringify({ error: { message: "invalid api key", type: "auth_error" } }));
  });

  try {
    const client = new BitosClient(server.url, "secret-key", "bitos-test");
    await assert.rejects(
      () => client.chat("Hello"),
      (error: any) => {
        assert.ok(error instanceof SdkError);
        assert.equal(error.status, 401);
        assert.match(error.message, /invalid api key/);
        return true;
      },
    );
    await assert.rejects(
      () => client.complete("Hello"),
      (error: any) => {
        assert.ok(error instanceof SdkError);
        assert.equal(error.status, 502);
        assert.match(error.message, /upstream unavailable/);
        return true;
      },
    );
  } finally {
    await server.close();
  }
});

test("BitosClient rejects non-http and invalid base URLs", () => {
  for (const url of ["https://127.0.0.1:8080", "", "not a url", "ftp://localhost"]) {
    assert.throws(
      () => new BitosClient(url),
      (error: any) => {
        assert.ok(error instanceof SdkError);
        assert.match(error.message, /http|invalid/i);
        return true;
      },
    );
  }
  assert.doesNotThrow(() => new BitosClient());
});

test("BitosClient rejects empty messages and prompts before making requests", async () => {
  const client = new BitosClient("http://127.0.0.1:1");
  await assert.rejects(() => client.chat([]), SdkError);
  await assert.rejects(() => client.complete(""), SdkError);
});

test("NostrDvmClient submits NIP-90 jobs, consumes feedback/result, and streams", async () => {
  const clientKeys = NostrKeypair.fromSecret(new Uint8Array(32).fill(1));
  const providerKeys = NostrKeypair.fromSecret(new Uint8Array(32).fill(2));
  const relay = new InMemoryRelay();
  const requests: any[] = [];

  relay.onPublish = async (event, targetRelay) => {
    if (event.kind !== 5050) {
      return;
    }
    requests.push(event);
    await targetRelay.publish(
      providerKeys.signEvent({
        kind: 7000,
        tags: [
          ["status", "partial"],
          ["e", event.id],
          ["p", event.pubkey],
        ],
        content: "nostr sdk reply",
      }),
    );
    await targetRelay.publish(
      providerKeys.signEvent({
        kind: 6050,
        tags: [
          ["e", event.id],
          ["p", event.pubkey],
        ],
        content: "nostr sdk reply",
      }),
    );
  };

  const dvm = new NostrDvmClient(relay, clientKeys, {
    model: "bitos-dvm-nano",
    targetProvider: providerKeys.pubkeyHex,
    maxPolls: 50,
    pollDelayMs: 1,
  });

  const chatReply = await dvm.chat("Hello Nostr");
  assert.deepEqual(chatReply, {
    text: "nostr sdk reply",
    model: "bitos-dvm-nano",
    promptTokens: 0,
    completionTokens: 0,
    finishReason: "stop",
  });
  assert.equal(requests.length, 1);

  const request = requests[0];
  assert.equal(request.kind, 5050);
  assert.equal(request.content, "");
  assert.equal(request.pubkey, clientKeys.pubkeyHex);
  assert.deepEqual(request.tags, [
    ["i", renderPrompt([{ role: "user", content: "Hello Nostr" }]), "text"],
    ["param", "model", "bitos-dvm-nano"],
    ["param", "max_tokens", "256"],
    ["p", providerKeys.pubkeyHex],
  ]);
  const expectedId = createHash("sha256")
    .update(JSON.stringify([0, request.pubkey, request.created_at, request.kind, request.tags, request.content]))
    .digest("hex");
  assert.equal(request.id, expectedId);
  assert.equal(request.sig, clientKeys.signEventId(request.id));

  const completion = await dvm.complete("Raw prompt", { maxTokens: 32 });
  assert.deepEqual(completion, {
    text: "nostr sdk reply",
    model: "bitos-dvm-nano",
    promptTokens: 0,
    completionTokens: 0,
    finishReason: "stop",
  });
  assert.equal(requests.length, 2);
  assert.deepEqual(requests[1].tags, [
    ["i", "Raw prompt", "text"],
    ["param", "model", "bitos-dvm-nano"],
    ["param", "max_tokens", "32"],
    ["p", providerKeys.pubkeyHex],
  ]);

  const chunks: string[] = [];
  const streamReply = await dvm.streamChat(
    [{ role: "user", content: "Stream" }],
    {},
    (delta) => chunks.push(delta),
  );
  assert.deepEqual(streamReply, {
    text: "nostr sdk reply",
    model: "bitos-dvm-nano",
    promptTokens: 0,
    completionTokens: 0,
    finishReason: "stop",
  });
  assert.deepEqual(chunks, ["nostr sdk reply"]);
  assert.equal(requests.length, 3);
});

test("NostrDvmClient times out without a result and rejects empty inputs", async () => {
  const keys = NostrKeypair.fromSecret(new Uint8Array(32).fill(1));
  const relay = new InMemoryRelay();
  const dvm = new NostrDvmClient(relay, keys, { maxPolls: 2, pollDelayMs: 0 });

  await assert.rejects(
    () => dvm.chat("No provider"),
    (error: any) => {
      assert.ok(error instanceof SdkError);
      const requestId = relay.events[0].id;
      assert.equal(error.message, `timed out waiting for NIP-90 DVM result for request ${requestId}`);
      return true;
    },
  );
  assert.equal(relay.events.length, 1);

  await assert.rejects(() => dvm.complete(""), SdkError);
  await assert.rejects(() => dvm.chat([]), SdkError);
  assert.equal(relay.events.length, 1);
});
