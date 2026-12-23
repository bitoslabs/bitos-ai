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
  WsChatClient,
  normalizeWsUrl,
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
    for (const key of [
      "temperature",
      "top_p",
      "top_k",
      "min_p",
      "repetition_penalty",
      "frequency_penalty",
      "presence_penalty",
    ]) {
      assert.equal(key in captured.body, false);
    }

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
      topK: 40,
      minP: 0.05,
      repetitionPenalty: 1.1,
      frequencyPenalty: 0.2,
      presencePenalty: 0.3,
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
    assert.equal(captured.body.top_k, 40);
    assert.equal(captured.body.min_p, 0.05);
    assert.equal(captured.body.repetition_penalty, 1.1);
    assert.equal(captured.body.frequency_penalty, 0.2);
    assert.equal(captured.body.presence_penalty, 0.3);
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

test("BitosClient.embeddings sends single input with options and parses response", async () => {
  let captured: any = null;
  const server = await startServer(async (req, res) => {
    const raw = await readBody(req);
    captured = {
      method: req.method,
      url: req.url,
      authorization: req.headers.authorization,
      contentType: req.headers["content-type"],
      accept: req.headers.accept,
      body: JSON.parse(raw),
    };
    res.statusCode = 200;
    res.setHeader("Content-Type", "application/json");
    res.end(
      JSON.stringify({
        object: "list",
        data: [{ object: "embedding", index: 0, embedding: [0.25, -0.5, 1] }],
        model: "embed-model",
        usage: { prompt_tokens: 3, total_tokens: 3 },
      }),
    );
  });

  try {
    const client = new BitosClient(server.url, "secret-key", "default-model");
    const reply = await client.embeddings("hello", {
      model: "embed-model",
      pooling: "mean",
      normalize: false,
    });

    assert.deepEqual(reply, {
      object: "list",
      data: [{ object: "embedding", index: 0, embedding: [0.25, -0.5, 1] }],
      model: "embed-model",
      usage: { prompt_tokens: 3, total_tokens: 3 },
    });
    assert.equal(captured.method, "POST");
    assert.equal(captured.url, "/v1/embeddings");
    assert.equal(captured.authorization, "Bearer secret-key");
    assert.equal(captured.contentType, "application/json");
    assert.equal(captured.accept, "application/json");
    assert.deepEqual(captured.body, {
      input: "hello",
      model: "embed-model",
      pooling: "mean",
      normalize: false,
    });
  } finally {
    await server.close();
  }
});

test("BitosClient.embeddings sends batch input, defaults model, and tolerates missing usage", async () => {
  const bodies: any[] = [];
  const server = await startServer(async (req, res) => {
    const raw = await readBody(req);
    bodies.push(JSON.parse(raw));
    res.statusCode = 200;
    res.setHeader("Content-Type", "application/json");
    res.end(
      JSON.stringify({
        object: "list",
        data: [
          { object: "embedding", index: 0, embedding: [1.5] },
          { object: "embedding", index: 1, embedding: [-2.5] },
        ],
        model: "default-embed",
      }),
    );
  });

  try {
    const client = new BitosClient(server.url, "secret-key", "default-embed");
    const reply = await client.embeddings(["first", "second"]);
    assert.deepEqual(reply, {
      object: "list",
      data: [
        { object: "embedding", index: 0, embedding: [1.5] },
        { object: "embedding", index: 1, embedding: [-2.5] },
      ],
      model: "default-embed",
      usage: { prompt_tokens: 0, total_tokens: 0 },
    });
    assert.deepEqual(bodies[0], {
      input: ["first", "second"],
      model: "default-embed",
    });
    assert.equal("pooling" in bodies[0], false);
    assert.equal("normalize" in bodies[0], false);

    const modelLess = new BitosClient(server.url, "secret-key");
    await modelLess.embeddings(["third"]);
    assert.deepEqual(bodies[1], { input: ["third"] });
    assert.equal("model" in bodies[1], false);
    assert.equal("pooling" in bodies[1], false);
    assert.equal("normalize" in bodies[1], false);
  } finally {
    await server.close();
  }
});

test("BitosClient.embeddings surfaces HTTP errors and rejects invalid or malformed responses", async () => {
  let mode: "error" | "malformed" = "error";
  let requestCount = 0;
  const server = await startServer(async (req, res) => {
    await readBody(req);
    requestCount += 1;
    res.setHeader("Content-Type", "application/json");
    if (mode === "error") {
      res.statusCode = 400;
      res.end(
        JSON.stringify({
          error: {
            message: "input at index 0 must not be empty",
            type: "invalid_request_error",
          },
        }),
      );
      return;
    }
    res.statusCode = 200;
    res.end(
      JSON.stringify({
        object: "list",
        data: [{ object: "embedding", index: 0, embedding: ["bad"] }],
        model: "m",
      }),
    );
  });

  try {
    const client = new BitosClient(server.url, "secret-key");
    await assert.rejects(
      () => client.embeddings("hello"),
      (error: any) => {
        assert.ok(error instanceof SdkError);
        assert.equal(error.status, 400);
        assert.match(error.message, /input at index 0 must not be empty/);
        return true;
      },
    );
    assert.equal(requestCount, 1);

    mode = "malformed";
    await assert.rejects(
      () => client.embeddings("hello"),
      (error: any) => {
        assert.ok(error instanceof SdkError);
        assert.match(error.message, /Malformed embeddings response/);
        return true;
      },
    );
    assert.equal(requestCount, 2);

    const beforeInvalid = requestCount;
    await assert.rejects(() => client.embeddings(""), SdkError);
    await assert.rejects(() => client.embeddings([]), SdkError);
    await assert.rejects(() => client.embeddings(["ok", ""]), SdkError);
    assert.equal(requestCount, beforeInvalid);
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
      {
        maxTokens: 20,
        topK: 25,
        minP: 0.1,
        repetitionPenalty: 1.15,
        frequencyPenalty: 0.4,
        presencePenalty: 0.5,
        model: "bitos-stream",
      },
      (delta) => chunks.push(delta),
    );

    assert.equal(captured.method, "POST");
    assert.equal(captured.url, "/v1/chat/completions");
    assert.equal(captured.authorization, "Bearer secret-key");
    assert.equal(captured.accept, "text/event-stream");
    assert.equal(captured.body.stream, true);
    assert.equal(captured.body.model, "bitos-stream");
    assert.equal(captured.body.max_tokens, 20);
    assert.equal(captured.body.top_k, 25);
    assert.equal(captured.body.min_p, 0.1);
    assert.equal(captured.body.repetition_penalty, 1.15);
    assert.equal(captured.body.frequency_penalty, 0.4);
    assert.equal(captured.body.presence_penalty, 0.5);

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

test("BitosClient.chat maps extended sampling options to snake_case keys", async () => {
  let captured: any = null;
  const server = await startServer(async (req, res) => {
    const raw = await readBody(req);
    captured = { body: JSON.parse(raw) };
    res.statusCode = 200;
    res.setHeader("Content-Type", "application/json");
    res.end(
      JSON.stringify({
        model: "bitos-test",
        choices: [{ message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
        usage: { prompt_tokens: 1, completion_tokens: 1 },
      }),
    );
  });

  try {
    const client = new BitosClient(server.url, "secret-key", "bitos-test");
    await client.chat("Hi", {
      topK: 0,
      minP: 0,
      repetitionPenalty: 1,
      frequencyPenalty: 0,
      presencePenalty: 0,
    });
    assert.equal(captured.body.top_k, 0);
    assert.equal(captured.body.min_p, 0);
    assert.equal(captured.body.repetition_penalty, 1);
    assert.equal(captured.body.frequency_penalty, 0);
    assert.equal(captured.body.presence_penalty, 0);
    for (const key of ["topK", "minP", "repetitionPenalty", "frequencyPenalty", "presencePenalty"]) {
      assert.equal(key in captured.body, false);
    }

    await client.chat("Hi");
    for (const key of ["top_k", "min_p", "repetition_penalty", "frequency_penalty", "presence_penalty"]) {
      assert.equal(key in captured.body, false);
    }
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

test("BitosClient marketplace lifecycle uses authenticated requests, flattened bodies, and encoded paths", async () => {
  const requests: any[] = [];
  const profile: any = {
    worker_id: "worker-1",
    models: ["bitos-nano-test"],
    quantizations: ["q8"],
    vram_mb: 8192,
    ram_mb: 16384,
    compute_score: 80,
    latency_ms: 200,
    price_msats_per_1k_tokens: 100,
    payment_rails: ["Lightning"],
    status: "Available",
    updated_at_ms: 1000,
    reliability_bps: 9000,
  };
  const assignment: any = {
    job_id: "job-1",
    worker_id: "worker-1",
    quoted_cost_msats: 200,
    payment_rail: "Lightning",
    estimated_latency_ms: 200,
    composite_score: 0.8,
    alternatives: [],
  };
  const heldEscrow: any = {
    job_id: "job-1",
    requester_id: "requester",
    worker_id: "worker-1",
    rail: "Lightning",
    locked_msats: 200,
    settled_msats: 0,
    state: "Held",
    created_at_ms: 1000,
    updated_at_ms: 1000,
    settlement_ref: null,
  };
  const settlement: any = {
    job_id: "job-1",
    requester_id: "requester",
    worker_id: "worker-1",
    rail: "Lightning",
    settled_msats: 200,
    proof_reference: "zap-receipt-1",
    settled_at_ms: 1500,
  };
  const refundedEscrow: any = {
    ...heldEscrow,
    job_id: "job-fail",
    state: "Refunded",
    settlement_ref: "refund:worker timeout",
  };
  let jobsCalls = 0;

  const server = await startServer(async (req, res) => {
    const raw = await readBody(req);
    const record: any = {
      method: req.method,
      url: req.url,
      authorization: req.headers.authorization,
      contentType: req.headers["content-type"],
      body: raw.length > 0 ? JSON.parse(raw) : undefined,
    };
    requests.push(record);
    res.setHeader("Content-Type", "application/json");
    const url = req.url ?? "";
    const method = req.method ?? "";
    const reply = (payload: unknown) => {
      res.statusCode = 200;
      res.end(JSON.stringify(payload));
    };

    if (url === "/v1/marketplace/workers" && method === "GET") {
      reply({ workers: [profile] });
      return;
    }
    if (url === "/v1/marketplace/workers" && method === "POST") {
      reply(record.body);
      return;
    }
    if (url.startsWith("/v1/marketplace/workers/") && method === "DELETE") {
      const decoded = decodeURIComponent(url.slice("/v1/marketplace/workers/".length));
      reply({ ...profile, worker_id: decoded });
      return;
    }
    if (url === "/v1/marketplace/jobs" && method === "GET") {
      jobsCalls += 1;
      reply(
        jobsCalls === 1
          ? { active: [assignment], settlements: [] }
          : { active: [], settlements: [settlement] },
      );
      return;
    }
    if (url === "/v1/marketplace/jobs" && method === "POST") {
      reply({ assignment, escrow: heldEscrow });
      return;
    }
    if (url === "/v1/marketplace/jobs/job-1/complete" && method === "POST") {
      reply(settlement);
      return;
    }
    if (url === "/v1/marketplace/jobs/job-fail/fail" && method === "POST") {
      reply({ ...refundedEscrow, job_id: "job-fail" });
      return;
    }
    if (url === "/v1/marketplace/jobs/job-cancel/cancel" && method === "POST") {
      reply({ ...refundedEscrow, job_id: "job-cancel" });
      return;
    }
    if (url === "/v1/marketplace/escrow/deposit" && method === "POST") {
      reply({ owner_id: record.body.owner_id, available_msats: 10000 });
      return;
    }
    if (url === "/v1/marketplace/tick" && method === "POST") {
      reply({ offline_workers: ["worker-1"], refunded_escrows: [refundedEscrow] });
      return;
    }
    res.statusCode = 404;
    res.end(JSON.stringify({ error: { message: "not found" } }));
  });

  try {
    const client = new BitosClient(server.url, "marketplace-key");
    const last = () => requests[requests.length - 1];

    assert.deepEqual(await client.marketplaceRegisterWorker(profile), profile);
    assert.equal(last().method, "POST");
    assert.equal(last().url, "/v1/marketplace/workers");
    assert.equal(last().authorization, "Bearer marketplace-key");
    assert.equal(last().contentType, "application/json");
    assert.deepEqual(last().body, profile);

    assert.deepEqual(await client.marketplaceWorkers(), [profile]);
    assert.equal(last().method, "GET");
    assert.equal(last().url, "/v1/marketplace/workers");

    const deposit = await client.marketplaceDeposit({
      owner_id: "requester",
      rail: "Lightning",
      amount_msats: 10000,
      now_ms: 900,
    });
    assert.deepEqual(deposit, { owner_id: "requester", available_msats: 10000 });
    assert.equal(last().url, "/v1/marketplace/escrow/deposit");
    assert.deepEqual(last().body, {
      owner_id: "requester",
      rail: "Lightning",
      amount_msats: 10000,
      now_ms: 900,
    });

    const jobRequest: any = {
      job_id: "job-1",
      requester_id: "requester",
      requirements: {
        model: "bitos-nano-test",
        quantization: "q8",
        min_vram_mb: 4096,
        max_latency_ms: 1000,
        max_price_msats_per_1k_tokens: 200,
        min_compute_score: 20,
      },
      tokens: { input_tokens: 1000, max_output_tokens: 1000 },
      max_budget_msats: 1000,
      payment_rail: "Lightning",
      max_wait_ms: 5000,
      created_at_ms: 500,
    };
    const receipt = await client.marketplaceSubmitJob(jobRequest, 1000);
    assert.deepEqual(receipt, { assignment, escrow: heldEscrow });
    assert.equal(last().method, "POST");
    assert.equal(last().url, "/v1/marketplace/jobs");
    assert.deepEqual(last().body, { ...jobRequest, now_ms: 1000 });
    assert.equal("request" in last().body, false);
    assert.equal(last().body.requirements.min_vram_mb, 4096);

    await client.marketplaceSubmitJob(jobRequest);
    assert.equal("now_ms" in last().body, false);

    assert.deepEqual(await client.marketplaceJobs(), {
      active: [assignment],
      settlements: [],
    });
    assert.equal(last().method, "GET");
    assert.equal(last().url, "/v1/marketplace/jobs");

    assert.deepEqual(
      await client.marketplaceCompleteJob("job-1", {
        actual_cost_msats: 200,
        actual_latency_ms: 150,
        settlement_ref: "zap-receipt-1",
        now_ms: 1500,
      }),
      settlement,
    );
    assert.equal(last().url, "/v1/marketplace/jobs/job-1/complete");
    assert.deepEqual(last().body, {
      actual_cost_msats: 200,
      actual_latency_ms: 150,
      settlement_ref: "zap-receipt-1",
      now_ms: 1500,
    });

    assert.deepEqual(await client.marketplaceJobs(), {
      active: [],
      settlements: [settlement],
    });

    const failed = await client.marketplaceFailJob("job-fail", {
      reason: "worker timeout",
      actual_latency_ms: 300,
      now_ms: 100,
    });
    assert.equal(failed.state, "Refunded");
    assert.equal(last().url, "/v1/marketplace/jobs/job-fail/fail");
    assert.deepEqual(last().body, {
      reason: "worker timeout",
      actual_latency_ms: 300,
      now_ms: 100,
    });

    const cancelled = await client.marketplaceCancelJob("job-cancel");
    assert.equal(cancelled.state, "Refunded");
    assert.equal(last().url, "/v1/marketplace/jobs/job-cancel/cancel");
    assert.deepEqual(last().body, {});

    await client.marketplaceCancelJob("job-cancel", 300);
    assert.deepEqual(last().body, { now_ms: 300 });

    const tick = await client.marketplaceTick({
      heartbeat_timeout_ms: 1000,
      escrow_timeout_ms: 2000,
      now_ms: 5000,
    });
    assert.deepEqual(tick, {
      offline_workers: ["worker-1"],
      refunded_escrows: [refundedEscrow],
    });
    assert.equal(last().url, "/v1/marketplace/tick");
    assert.deepEqual(last().body, {
      heartbeat_timeout_ms: 1000,
      escrow_timeout_ms: 2000,
      now_ms: 5000,
    });

    const removed = await client.marketplaceDeregisterWorker("a/b c");
    assert.equal(removed.worker_id, "a/b c");
    assert.equal(last().method, "DELETE");
    assert.equal(last().url, "/v1/marketplace/workers/a%2Fb%20c");
    assert.equal(last().body, undefined);

    for (const request of requests) {
      assert.equal(request.authorization, "Bearer marketplace-key");
    }
  } finally {
    await server.close();
  }
});

test("BitosClient marketplace validates ids and surfaces API errors", async () => {
  let requestCount = 0;
  const server = await startServer(async (req, res) => {
    await readBody(req);
    requestCount += 1;
    res.statusCode = 404;
    res.setHeader("Content-Type", "application/json");
    res.end(JSON.stringify({ error: { message: "worker `missing` is not registered" } }));
  });

  try {
    const client = new BitosClient(server.url, "secret-key");
    await assert.rejects(() => client.marketplaceDeregisterWorker(""), SdkError);
    await assert.rejects(() => client.marketplaceDeregisterWorker("   "), SdkError);
    await assert.rejects(
      () =>
        client.marketplaceCompleteJob("", {
          actual_cost_msats: 1,
          actual_latency_ms: 1,
          settlement_ref: "ref",
        }),
      SdkError,
    );
    await assert.rejects(
      () => client.marketplaceFailJob(" ", { reason: "nope" }),
      SdkError,
    );
    await assert.rejects(() => client.marketplaceCancelJob(""), SdkError);
    assert.equal(requestCount, 0);

    await assert.rejects(
      () => client.marketplaceDeregisterWorker("missing"),
      (error: any) => {
        assert.ok(error instanceof SdkError);
        assert.equal(error.status, 404);
        assert.match(error.message, /worker `missing` is not registered/);
        return true;
      },
    );
    assert.equal(requestCount, 1);
  } finally {
    await server.close();
  }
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

const WS_TEST_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

interface TestWsFrame {
  opcode: number;
  payload: Buffer;
  fin: boolean;
  masked: boolean;
}

function encodeTestServerFrame(
  opcode: number,
  payload: Buffer | string = Buffer.alloc(0),
  fin: boolean = true,
): Buffer {
  const data = Buffer.isBuffer(payload) ? payload : Buffer.from(payload, "utf8");
  let header: Buffer;
  if (data.length < 126) {
    header = Buffer.from([(fin ? 0x80 : 0) | (opcode & 0x0f), data.length]);
  } else if (data.length <= 0xffff) {
    header = Buffer.alloc(4);
    header[0] = (fin ? 0x80 : 0) | (opcode & 0x0f);
    header[1] = 126;
    header.writeUInt16BE(data.length, 2);
  } else {
    header = Buffer.alloc(10);
    header[0] = (fin ? 0x80 : 0) | (opcode & 0x0f);
    header[1] = 127;
    header.writeBigUInt64BE(BigInt(data.length), 2);
  }
  return Buffer.concat([header, data]);
}

class TestWsPeer {
  socket: any;
  buffer: Buffer = Buffer.alloc(0);
  frames: TestWsFrame[] = [];
  waiters: (() => void)[] = [];
  closed: boolean = false;
  ended: boolean = false;

  constructor(socket: any) {
    this.socket = socket;
    socket.on("data", (chunk: Buffer) => {
      this.buffer = Buffer.concat([this.buffer, chunk]);
      this.parse();
      this.notify();
    });
    socket.on("close", () => {
      this.closed = true;
      this.notify();
    });
    socket.on("end", () => {
      this.ended = true;
      this.notify();
    });
    socket.on("error", () => {
      this.closed = true;
      this.notify();
    });
  }

  notify(): void {
    const waiters = this.waiters;
    this.waiters = [];
    for (const waiter of waiters) {
      waiter();
    }
  }

  parse(): void {
    while (this.buffer.length >= 2) {
      const first = this.buffer[0];
      const second = this.buffer[1];
      const fin = (first & 0x80) !== 0;
      const opcode = first & 0x0f;
      const masked = (second & 0x80) !== 0;
      let length = second & 0x7f;
      let offset = 2;
      if (length === 126) {
        if (this.buffer.length < offset + 2) {
          break;
        }
        length = this.buffer.readUInt16BE(offset);
        offset += 2;
      } else if (length === 127) {
        if (this.buffer.length < offset + 8) {
          break;
        }
        length = Number(this.buffer.readBigUInt64BE(offset));
        offset += 8;
      }
      let maskKey: Buffer | null = null;
      if (masked) {
        if (this.buffer.length < offset + 4) {
          break;
        }
        maskKey = Buffer.from(this.buffer.subarray(offset, offset + 4));
        offset += 4;
      }
      if (this.buffer.length < offset + length) {
        break;
      }
      const payload = Buffer.from(this.buffer.subarray(offset, offset + length));
      this.buffer = this.buffer.subarray(offset + length);
      if (maskKey) {
        for (let i = 0; i < payload.length; i += 1) {
          payload[i] ^= maskKey[i & 3];
        }
      }
      this.frames.push({ opcode, payload, fin, masked });
    }
  }

  async nextFrame(index: number, timeoutMs: number = 3000): Promise<TestWsFrame> {
    const deadline = Date.now() + timeoutMs;
    while (this.frames.length <= index) {
      if (this.closed || this.ended) {
        throw new Error(`connection closed before frame ${index}`);
      }
      const remaining = deadline - Date.now();
      if (remaining <= 0) {
        throw new Error(`timed out waiting for client frame ${index}`);
      }
      await new Promise<void>((resolve) => {
        const timer = setTimeout(resolve, remaining);
        this.waiters.push(() => {
          clearTimeout(timer);
          resolve();
        });
      });
    }
    return this.frames[index];
  }

  async waitClosed(timeoutMs: number = 3000): Promise<void> {
    const deadline = Date.now() + timeoutMs;
    while (!this.closed && !this.ended) {
      const remaining = deadline - Date.now();
      if (remaining <= 0) {
        throw new Error("timed out waiting for client socket to close");
      }
      await new Promise<void>((resolve) => {
        const timer = setTimeout(resolve, remaining);
        this.waiters.push(() => {
          clearTimeout(timer);
          resolve();
        });
      });
    }
  }

  sendFrame(
    opcode: number,
    payload: Buffer | string = Buffer.alloc(0),
    fin: boolean = true,
  ): void {
    this.socket.write(encodeTestServerFrame(opcode, payload, fin));
  }

  sendJson(value: unknown): void {
    this.sendFrame(0x1, JSON.stringify(value));
  }
}

async function startWsServer(
  onUpgrade: (req: any, peer: TestWsPeer, socket: any) => Promise<void> | void,
): Promise<{
  url: string;
  wsUrl: string;
  connections: TestWsPeer[];
  tasks: Promise<void>[];
  close: () => Promise<void>;
}> {
  const connections: TestWsPeer[] = [];
  const sockets = new Set<any>();
  const tasks: Promise<void>[] = [];
  const server = createServer((_req, res) => {
    res.statusCode = 404;
    res.setHeader("Content-Type", "application/json");
    res.end(JSON.stringify({ error: { message: "not found" } }));
  });
  server.on("upgrade", (req, socket, head) => {
    sockets.add(socket);
    socket.on("close", () => sockets.delete(socket));
    socket.on("error", () => {});
    const keyHeader = req.headers["sec-websocket-key"];
    const key = Array.isArray(keyHeader) ? keyHeader[0] : keyHeader;
    if (typeof key !== "string" || key.length === 0) {
      socket.write("HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n");
      socket.destroy();
      return;
    }
    const accept = createHash("sha1")
      .update(key + WS_TEST_GUID, "utf8")
      .digest("base64");
    socket.write(
      "HTTP/1.1 101 Switching Protocols\r\n" +
        "Upgrade: websocket\r\n" +
        "Connection: Upgrade\r\n" +
        `Sec-WebSocket-Accept: ${accept}\r\n\r\n`,
    );
    const peer = new TestWsPeer(socket);
    connections.push(peer);
    if (head && head.length > 0) {
      socket.emit("data", head);
    }
    const task = Promise.resolve().then(() => onUpgrade(req, peer, socket));
    tasks.push(task);
    task.catch(() => {
      try {
        socket.destroy();
      } catch {
        // Ignore cleanup errors.
      }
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
    wsUrl: `ws://127.0.0.1:${port}/ws/chat`,
    connections,
    tasks,
    close: async () => {
      for (const socket of sockets) {
        try {
          socket.destroy();
        } catch {
          // Ignore destroy errors.
        }
      }
      await new Promise<void>((resolve) => {
        server.close(() => resolve());
        if (typeof (server as any).closeAllConnections === "function") {
          (server as any).closeAllConnections();
        }
      });
    },
  };
}

test("WsChatClient URL normalization accepts endpoints and HTTP(S) bases", () => {
  assert.equal(
    normalizeWsUrl("http://127.0.0.1:8080"),
    "ws://127.0.0.1:8080/ws/chat",
  );
  assert.equal(
    normalizeWsUrl("https://example.com/"),
    "wss://example.com/ws/chat",
  );
  assert.equal(
    normalizeWsUrl(" ws://127.0.0.1:8080/custom "),
    "ws://127.0.0.1:8080/custom",
  );
  assert.equal(
    normalizeWsUrl("wss://example.com/ws/chat"),
    "wss://example.com/ws/chat",
  );
  assert.equal(
    normalizeWsUrl("HTTP://127.0.0.1:8080"),
    "ws://127.0.0.1:8080/ws/chat",
  );
  assert.equal(
    normalizeWsUrl("http://127.0.0.1:8080/base"),
    "ws://127.0.0.1:8080/base",
  );
  assert.equal(normalizeWsUrl("ws://[::1]:9000"), "ws://[::1]:9000/ws/chat");
  assert.equal(
    normalizeWsUrl("wss://[::1]:9000/custom/path"),
    "wss://[::1]:9000/custom/path",
  );
});

test("WsChatClient rejects invalid URLs, empty messages, and bad API keys before connecting", async () => {
  for (const url of [
    "",
    "   ",
    "ftp://127.0.0.1:1",
    "ws://",
    "wss://",
    "ws:///path",
    "wss:///path",
    "ws://:8080",
    "ws://127.0.0.1:0",
    "ws://127.0.0.1:abc",
    "ws://127.0.0.1:99999",
    "ws://127.0.0.1:80/path?x=1",
    "ws://127.0.0.1:80/path#frag",
    "ws://user:pass@127.0.0.1:80",
    "ws://127.0.0.1:80/a b",
    "ws://127.0.0.1:80/\r\nX: y",
    "ws://::1:80",
    "ws://[::1",
  ]) {
    assert.throws(
      () => normalizeWsUrl(url),
      (error: any) => {
        assert.ok(error instanceof SdkError);
        return true;
      },
      `URL ${JSON.stringify(url)} should be rejected`,
    );
  }

  const server = await startWsServer(async () => {});
  try {
    for (const url of ["ftp://127.0.0.1:1", "ws://", "ws://:8080", "ws://127.0.0.1:0"]) {
      const client = new WsChatClient(url);
      await assert.rejects(() => client.chat("hi"), SdkError);
    }
    const emptyClient = new WsChatClient(server.wsUrl);
    await assert.rejects(() => emptyClient.chat([]), SdkError);
    await assert.rejects(() => emptyClient.chat(""), SdkError);

    for (const key of ["bad\nkey", "bad\rkey", "bad\0key", "bad\u0001key"]) {
      const client = new WsChatClient(server.wsUrl, { apiKey: key });
      await assert.rejects(
        () => client.chat("hi"),
        (error: any) => {
          assert.ok(error instanceof SdkError);
          assert.match(error.message, /control/i);
          assert.equal(error.message.includes(key), false);
          return true;
        },
      );
    }
    assert.equal(server.connections.length, 0);
  } finally {
    await server.close();
  }
});

test("WsChatClient.chatStream sends auth upgrade, maps sampling options, handles ping/pong, and streams", async () => {
  let captured: any = null;
  let capturedPong: TestWsFrame | null = null;
  const server = await startWsServer(async (req, peer) => {
    const chatFrame = await peer.nextFrame(0);
    const chat = JSON.parse(chatFrame.payload.toString("utf8"));
    captured = {
      path: req.url,
      headers: req.headers,
      frame: chatFrame,
      body: chat,
    };
    const requestId = chat.request_id;
    peer.sendJson({ type: "delta", request_id: "other-request", content: "ignored" });
    peer.sendJson({ type: "delta", request_id: requestId, content: "Hel" });
    peer.sendFrame(0x9, "keepalive");
    capturedPong = await peer.nextFrame(1);
    peer.sendJson({ type: "delta", request_id: requestId, content: "lo" });
    peer.sendJson({ type: "done", request_id: requestId, finish_reason: "stop" });
    await peer.waitClosed();
  });

  try {
    const client = new WsChatClient(server.url, {
      apiKey: "test-key",
      model: "constructor-model",
      timeoutMs: 5000,
    });
    const chunks: string[] = [];
    const reply = await client.chatStream(
      [
        { role: "system", content: "be brief" },
        { role: "user", content: "hi" },
        { role: "assistant", content: "hello" },
        { role: "tool", content: "result" },
      ],
      {
        maxTokens: 11,
        temperature: 0.3,
        topP: 0.8,
        topK: 17,
        minP: 0.12,
        repetitionPenalty: 1.25,
        frequencyPenalty: 0.2,
        presencePenalty: 0.35,
        seed: 77,
        stop: ["END"],
        model: "options-model",
      },
      (delta) => chunks.push(delta),
    );

    assert.equal(captured.path, "/ws/chat");
    assert.equal(captured.headers.authorization, "Bearer test-key");
    assert.equal(String(captured.headers.upgrade).toLowerCase(), "websocket");
    assert.equal(String(captured.headers.connection).toLowerCase(), "upgrade");
    assert.equal(captured.headers["sec-websocket-version"], "13");
    assert.equal(typeof captured.headers["sec-websocket-key"], "string");

    assert.equal(captured.frame.opcode, 0x1);
    assert.equal(captured.frame.fin, true);
    assert.equal(captured.frame.masked, true);

    const body = captured.body;
    assert.equal(body.type, "chat");
    assert.equal(typeof body.request_id, "string");
    assert.ok(body.request_id.startsWith("sdk-ws-"));
    assert.deepEqual(body.messages, [
      { role: "system", content: "be brief" },
      { role: "user", content: "hi" },
      { role: "assistant", content: "hello" },
      { role: "tool", content: "result" },
    ]);
    assert.equal(body.max_tokens, 11);
    assert.equal(body.temperature, 0.3);
    assert.equal(body.top_p, 0.8);
    assert.equal(body.top_k, 17);
    assert.equal(body.min_p, 0.12);
    assert.equal(body.repetition_penalty, 1.25);
    assert.equal(body.frequency_penalty, 0.2);
    assert.equal(body.presence_penalty, 0.35);
    assert.equal(body.seed, 77);
    assert.deepEqual(body.stop, ["END"]);
    assert.equal("model" in body, false);
    for (const key of ["maxTokens", "topP", "topK", "minP", "repetitionPenalty", "frequencyPenalty", "presencePenalty"]) {
      assert.equal(key in body, false);
    }

    assert.ok(capturedPong !== null);
    assert.equal(capturedPong!.opcode, 0x0a);
    assert.equal(capturedPong!.masked, true);
    assert.equal(capturedPong!.payload.toString("utf8"), "keepalive");

    assert.deepEqual(chunks, ["Hel", "lo"]);
    assert.deepEqual(reply, {
      text: "Hello",
      model: "options-model",
      promptTokens: 0,
      completionTokens: 0,
      finishReason: "stop",
    });
    await Promise.all(server.tasks);
  } finally {
    await server.close();
  }
});

test("WsChatClient.chat uses defaults, omits unset sampling fields, and accepts a full ws URL", async () => {
  let captured: any = null;
  const server = await startWsServer(async (req, peer) => {
    const frame = await peer.nextFrame(0);
    const chat = JSON.parse(frame.payload.toString("utf8"));
    captured = { path: req.url, headers: req.headers, body: chat };
    peer.sendJson({ type: "delta", request_id: chat.request_id, content: "Hi" });
    peer.sendJson({ type: "done", request_id: chat.request_id, finish_reason: "length" });
    await peer.waitClosed();
  });

  try {
    const client = new WsChatClient(server.wsUrl, { model: "ws-default" });
    const reply = await client.chat("hey");

    assert.equal(captured.path, "/ws/chat");
    assert.equal(captured.headers.authorization, undefined);
    assert.equal(captured.body.type, "chat");
    assert.ok(captured.body.request_id.startsWith("sdk-ws-"));
    assert.deepEqual(captured.body.messages, [{ role: "user", content: "hey" }]);
    assert.equal(captured.body.max_tokens, 256);
    assert.equal("model" in captured.body, false);
    for (const key of [
      "temperature",
      "top_p",
      "top_k",
      "min_p",
      "repetition_penalty",
      "frequency_penalty",
      "presence_penalty",
      "seed",
      "stop",
    ]) {
      assert.equal(key in captured.body, false);
    }

    assert.deepEqual(reply, {
      text: "Hi",
      model: "ws-default",
      promptTokens: 0,
      completionTokens: 0,
      finishReason: "length",
    });
    await Promise.all(server.tasks);
  } finally {
    await server.close();
  }
});

test("WsChatClient reassembles fragmented text frames and extended payload lengths", async () => {
  const big = "x".repeat(200);
  const server = await startWsServer(async (_req, peer) => {
    const frame = await peer.nextFrame(0);
    const chat = JSON.parse(frame.payload.toString("utf8"));
    const payload = Buffer.from(
      JSON.stringify({
        type: "delta",
        request_id: chat.request_id,
        content: big,
      }),
      "utf8",
    );
    const split = 100;
    peer.sendFrame(0x1, payload.subarray(0, split), false);
    peer.sendFrame(0x0, payload.subarray(split), true);
    peer.sendJson({ type: "done", request_id: chat.request_id, finish_reason: "stop" });
    await peer.waitClosed();
  });

  try {
    const client = new WsChatClient(server.wsUrl, { timeoutMs: 5000 });
    const chunks: string[] = [];
    const reply = await client.chatStream("fragment", {}, (delta) => chunks.push(delta));
    assert.deepEqual(chunks, [big]);
    assert.equal(reply.text, big);
    assert.equal(reply.finishReason, "stop");
    await Promise.all(server.tasks);
  } finally {
    await server.close();
  }
});

test("WsChatClient surfaces server error and aborted frames as SdkError", async () => {
  let errorServer = await startWsServer(async (_req, peer) => {
    const frame = await peer.nextFrame(0);
    const chat = JSON.parse(frame.payload.toString("utf8"));
    peer.sendJson({
      type: "error",
      request_id: chat.request_id,
      message: "invalid sampling super-secret-key",
    });
    await peer.waitClosed();
  });
  try {
    const client = new WsChatClient(errorServer.wsUrl, { apiKey: "super-secret-key" });
    await assert.rejects(
      () => client.chat("hi"),
      (error: any) => {
        assert.ok(error instanceof SdkError);
        assert.match(error.message, /invalid sampling/);
        assert.equal(error.message.includes("super-secret-key"), false);
        return true;
      },
    );
    await Promise.all(errorServer.tasks);
  } finally {
    await errorServer.close();
  }

  const abortedServer = await startWsServer(async (_req, peer) => {
    const frame = await peer.nextFrame(0);
    const chat = JSON.parse(frame.payload.toString("utf8"));
    peer.sendJson({ type: "aborted", request_id: chat.request_id });
    await peer.waitClosed();
  });
  try {
    const client = new WsChatClient(abortedServer.wsUrl);
    await assert.rejects(
      () => client.chat("hi"),
      (error: any) => {
        assert.ok(error instanceof SdkError);
        assert.match(error.message, /generation aborted/);
        return true;
      },
    );
    await Promise.all(abortedServer.tasks);
  } finally {
    await abortedServer.close();
  }
});

test("WsChatClient rejects malformed server frames and closed connections", async () => {
  const malformedServer = await startWsServer(async (_req, peer) => {
    await peer.nextFrame(0);
    peer.sendFrame(0x1, "not-json");
    await peer.waitClosed();
  });
  try {
    const client = new WsChatClient(malformedServer.wsUrl);
    await assert.rejects(
      () => client.chat("hi"),
      (error: any) => {
        assert.ok(error instanceof SdkError);
        assert.match(error.message, /Malformed WebSocket server frame/);
        return true;
      },
    );
    await Promise.all(malformedServer.tasks);
  } finally {
    await malformedServer.close();
  }

  const closeFrameServer = await startWsServer(async (_req, peer) => {
    await peer.nextFrame(0);
    peer.sendFrame(0x8, Buffer.from([0x03, 0xe8]));
    await peer.waitClosed();
  });
  try {
    const client = new WsChatClient(closeFrameServer.wsUrl);
    await assert.rejects(
      () => client.chat("hi"),
      (error: any) => {
        assert.ok(error instanceof SdkError);
        assert.match(error.message, /closed/);
        return true;
      },
    );
    await Promise.all(closeFrameServer.tasks);
  } finally {
    await closeFrameServer.close();
  }

  const socketEndServer = await startWsServer(async (_req, peer) => {
    await peer.nextFrame(0);
    peer.socket.end();
  });
  try {
    const client = new WsChatClient(socketEndServer.wsUrl);
    await assert.rejects(
      () => client.chat("hi"),
      (error: any) => {
        assert.ok(error instanceof SdkError);
        assert.match(error.message, /closed/);
        return true;
      },
    );
    await Promise.all(socketEndServer.tasks);
  } finally {
    await socketEndServer.close();
  }
});

test("WsChatClient callback exceptions send abort and reject with SdkError", async () => {
  let capturedAbort: any = null;
  const server = await startWsServer(async (_req, peer) => {
    const frame = await peer.nextFrame(0);
    const chat = JSON.parse(frame.payload.toString("utf8"));
    peer.sendJson({ type: "delta", request_id: chat.request_id, content: "first" });
    const abortFrame = await peer.nextFrame(1);
    capturedAbort = JSON.parse(abortFrame.payload.toString("utf8"));
    await peer.waitClosed();
  });

  try {
    const client = new WsChatClient(server.wsUrl, { timeoutMs: 5000 });
    await assert.rejects(
      () =>
        client.chatStream("hi", {}, () => {
          throw new Error("callback rejected delta");
        }),
      (error: any) => {
        assert.ok(error instanceof SdkError);
        assert.match(error.message, /callback rejected delta/);
        return true;
      },
    );
    await Promise.all(server.tasks);
    assert.equal(capturedAbort.type, "abort");
    assert.ok(typeof capturedAbort.request_id === "string");
    assert.ok(capturedAbort.request_id.startsWith("sdk-ws-"));
  } finally {
    await server.close();
  }
});

test("WsChatClient handshake failures surface SdkError without leaking API keys", async () => {
  let capturedAuthorization: string | undefined;
  const unauthorized = await startServer(async (req, res) => {
    capturedAuthorization = req.headers.authorization;
    res.statusCode = 401;
    res.setHeader("Content-Type", "application/json");
    res.end(
      JSON.stringify({
        error: { message: "unauthorized handshake-secret-key" },
      }),
    );
  });
  try {
    const client = new WsChatClient(unauthorized.url, {
      apiKey: "handshake-secret-key",
    });
    await assert.rejects(
      () => client.chat("hi"),
      (error: any) => {
        assert.ok(error instanceof SdkError);
        assert.equal(error.status, 401);
        assert.match(error.message, /unauthorized/);
        assert.equal(error.message.includes("handshake-secret-key"), false);
        return true;
      },
    );
    assert.equal(capturedAuthorization, "Bearer handshake-secret-key");
  } finally {
    await unauthorized.close();
  }

  const badAcceptServer = createServer();
  const badAcceptSockets = new Set<any>();
  badAcceptServer.on("upgrade", (_req, socket) => {
    badAcceptSockets.add(socket);
    socket.on("error", () => {});
    socket.write(
      "HTTP/1.1 101 Switching Protocols\r\n" +
        "Upgrade: websocket\r\n" +
        "Connection: Upgrade\r\n" +
        "Sec-WebSocket-Accept: invalid-accept\r\n\r\n",
    );
  });
  await new Promise<void>((resolve, reject) => {
    badAcceptServer.once("error", reject);
    badAcceptServer.listen(0, "127.0.0.1", () => resolve());
  });
  const badAcceptAddress = badAcceptServer.address();
  const badAcceptPort =
    typeof badAcceptAddress === "object" && badAcceptAddress
      ? badAcceptAddress.port
      : 0;
  try {
    const client = new WsChatClient(`ws://127.0.0.1:${badAcceptPort}/ws/chat`);
    await assert.rejects(
      () => client.chat("hi"),
      (error: any) => {
        assert.ok(error instanceof SdkError);
        assert.match(error.message, /accept/i);
        return true;
      },
    );
  } finally {
    for (const socket of badAcceptSockets) {
      try {
        socket.destroy();
      } catch {
        // Ignore cleanup errors.
      }
    }
    await new Promise<void>((resolve) => badAcceptServer.close(() => resolve()));
  }

  const dead = await startServer(async () => {});
  const deadUrl = dead.url;
  await dead.close();
  const refusedClient = new WsChatClient(deadUrl, { timeoutMs: 2000 });
  await assert.rejects(
    () => refusedClient.chat("hi"),
    (error: any) => {
      assert.ok(error instanceof SdkError);
      assert.match(error.message, /connect|ECONNREFUSED|refused/i);
      return true;
    },
  );
});

test("WsChatClient enforces read and handshake timeouts", async () => {
  let server = await startWsServer(async (_req, peer) => {
    await peer.nextFrame(0);
    await peer.waitClosed();
  });
  try {
    const client = new WsChatClient(server.wsUrl, { timeoutMs: 100 });
    await assert.rejects(
      () => client.chat("hi"),
      (error: any) => {
        assert.ok(error instanceof SdkError);
        assert.match(error.message, /timed out/i);
        return true;
      },
    );
    await Promise.allSettled(server.tasks);
  } finally {
    await server.close();
  }

  const hanging = await startServer(async () => {});
  try {
    const client = new WsChatClient(hanging.url, { timeoutMs: 100 });
    await assert.rejects(
      () => client.chat("hi"),
      (error: any) => {
        assert.ok(error instanceof SdkError);
        assert.match(error.message, /timed out connecting/i);
        return true;
      },
    );
  } finally {
    await hanging.close();
  }
});

const NODE_STATUS_PAYLOAD = {
  status: "ok",
  service: "bitos-ai",
  version: "0.1.0",
  readiness: "ready",
  hardware: {
    cpu_arch: "aarch64",
    cpu_model: "Apple M1",
    cores: 8,
    ram_mb: 16384,
  },
  models: {
    default_model: "bitos-nano",
    loaded_count: 1,
    max_loaded_models: 2,
    keep_alive_secs: 300,
    loaded: [
      {
        id: "bitos-nano",
        adapter: null,
        idle_secs: 4,
        age_secs: 120,
      },
    ],
  },
  lru: {
    policy: "lru",
    enabled: true,
    max_loaded_models: 2,
    keep_alive_secs: 300,
  },
  worker: {
    available: true,
    state: "active",
    accept_new_jobs: true,
    in_flight_jobs: 1,
    stats: {
      jobs_accepted: 5,
      jobs_completed: 4,
      jobs_failed: 1,
      jobs_rejected: 0,
      pauses: 1,
      resumes: 1,
    },
    config: {
      idle_only: true,
      max_cpu_percent: 70,
      max_ram_mb: 4096,
      max_vram_mb: 4096,
      max_temp_celsius: 75,
      pause_on_battery: true,
      min_user_idle_secs: 60,
    },
  },
  relays: {
    total: 1,
    connected: 1,
    items: [
      {
        url: "wss://relay.example",
        status: "connected",
        attempt: 0,
        consecutive_failures: 0,
        last_error: null,
      },
    ],
  },
  npub:
    "npub1qyqszqczqczqczqczqczqczqczqczqczqczqczqczqczqczqczq",
};

const RUNTIME_STATUS_PAYLOAD = {
  default_model: "m1",
  max_loaded_models: 2,
  keep_alive_secs: 60,
  loaded: [
    { id: "m1", adapter: null, idle_secs: 0, age_secs: 10 },
  ],
};

const LEDGER_PAYLOAD = {
  escrow_entries: [
    {
      job_id: "job-1",
      requester_id: "requester",
      worker_id: "worker-1",
      rail: "Lightning",
      locked_msats: 400,
      settled_msats: 300,
      state: "Released",
      created_at_ms: 100,
      updated_at_ms: 200,
      settlement_ref: "split-ref",
    },
  ],
  settlements: [
    {
      job_id: "job-legacy",
      requester_id: "requester",
      worker_id: "worker-1",
      rail: "Lightning",
      settled_msats: 200,
      proof_reference: "zap-receipt-1",
      settled_at_ms: 150,
    },
  ],
  split_settlements: [
    {
      job_id: "job-1",
      rail: "Lightning",
      locked_msats: 400,
      distributed_msats: 300,
      refunded_msats: 100,
      zap_tips_msats: 15,
      shares: [
        {
          worker_id: "worker-1",
          weight: 2,
          free_contribution: false,
          payout_msats: 200,
          zap_tip_msats: 0,
        },
        {
          worker_id: "worker-2",
          weight: 1,
          free_contribution: false,
          payout_msats: 100,
          zap_tip_msats: 0,
        },
        {
          worker_id: "worker-free",
          weight: 0,
          free_contribution: true,
          payout_msats: 0,
          zap_tip_msats: 15,
        },
      ],
      remainder_policy: "largest_remainder_then_worker_id_asc",
      settlement_ref: "split-ref",
      created_at_ms: 200,
    },
  ],
  summary: {
    escrow_count: 1,
    held_escrow_count: 0,
    released_escrow_count: 1,
    refunded_escrow_count: 0,
    total_locked_msats: 400,
    total_settled_msats: 300,
    total_held_msats: 0,
    total_refunded_msats: 0,
    settlement_count: 1,
    split_settlement_count: 1,
    split_distributed_msats: 300,
    split_refunded_msats: 100,
    split_zap_tips_msats: 15,
  },
};

test("BitosClient.nodeStatus parses typed node status and validates payloads", async () => {
  const requests: any[] = [];
  let malformed = false;
  const server = await startServer(async (req, res) => {
    requests.push({
      method: req.method,
      url: req.url,
      authorization: req.headers.authorization,
    });
    res.statusCode = 200;
    res.setHeader("Content-Type", "application/json");
    if (malformed) {
      res.end(JSON.stringify({ status: "ok" }));
      return;
    }
    res.end(JSON.stringify(NODE_STATUS_PAYLOAD));
  });

  try {
    const client = new BitosClient(server.url, "node-key");
    const status = await client.nodeStatus();
    assert.deepEqual(status, NODE_STATUS_PAYLOAD);
    assert.equal(requests[0].method, "GET");
    assert.equal(requests[0].url, "/v1/node/status");
    assert.equal(requests[0].authorization, "Bearer node-key");

    malformed = true;
    await assert.rejects(
      () => client.nodeStatus(),
      (error: any) => {
        assert.ok(error instanceof SdkError);
        assert.match(error.message, /Malformed node status response/);
        return true;
      },
    );
    assert.equal(requests.length, 2);
  } finally {
    await server.close();
  }
});

test("BitosClient.paymentsLedger parses ledger, split breakdown, and admin errors", async () => {
  const requests: any[] = [];
  const server = await startServer(async (req, res) => {
    requests.push({
      method: req.method,
      url: req.url,
      authorization: req.headers.authorization,
    });
    res.setHeader("Content-Type", "application/json");
    if (req.headers.authorization !== "Bearer admin-key") {
      res.statusCode = 403;
      res.end(
        JSON.stringify({
          error: {
            message: "API key lacks required scope `admin`",
            type: "permission_error",
          },
        }),
      );
      return;
    }
    res.statusCode = 200;
    res.end(JSON.stringify(LEDGER_PAYLOAD));
  });

  try {
    const admin = new BitosClient(server.url, "admin-key");
    const ledger = await admin.paymentsLedger();
    assert.deepEqual(ledger, LEDGER_PAYLOAD);
    assert.equal(requests[0].method, "GET");
    assert.equal(requests[0].url, "/v1/payments/ledger");
    assert.equal(
      ledger.split_settlements[0].shares
        .map((share) => share.payout_msats)
        .reduce((sum, value) => sum + value, 0),
      300,
    );

    const reader = new BitosClient(server.url, "read-key");
    await assert.rejects(
      () => reader.paymentsLedger(),
      (error: any) => {
        assert.ok(error instanceof SdkError);
        assert.equal(error.status, 403);
        assert.match(error.message, /lacks required scope/);
        return true;
      },
    );
    assert.equal(requests[1].authorization, "Bearer read-key");
  } finally {
    await server.close();
  }
});

test("BitosClient.marketplaceEvents streams typed SSE events, ignores heartbeats, and splits chunks", async () => {
  let captured: any = null;
  const frames = [
    "event: relay_status\n",
    `data: ${JSON.stringify({
      type: "relay_status",
      relays: NODE_STATUS_PAYLOAD.relays,
      timestamp_ms: 10,
    })}\n\n`,
    ": keep-alive\n\n",
    "event: worker_updated\n",
    `data: ${JSON.stringify({
      type: "worker_updated",
      action: "registered",
      worker_id: "worker-1",
      timestamp_ms: 20,
    })}\n\n`,
    "event: chunk_progress\n",
    `data: ${JSON.stringify({
      type: "chunk_progress",
      job_id: "swarm-1",
      chunk_index: 1,
      worker_id: "worker-1",
      chunk_verified: true,
      verified_chunks: 2,
      total_chunks: 4,
      job_complete: false,
      timestamp_ms: 30,
    })}\n\n`,
  ];
  const full = frames.join("");
  const server = await startServer(async (req, res) => {
    captured = {
      method: req.method,
      url: req.url,
      authorization: req.headers.authorization,
      accept: req.headers.accept,
    };
    res.statusCode = 200;
    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache");
    const cuts = [5, 19, 37, 11, 23, 41, 17];
    let offset = 0;
    let index = 0;
    while (offset < full.length) {
      const size = cuts[index % cuts.length];
      res.write(full.slice(offset, offset + size));
      offset += size;
      index += 1;
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    res.end();
  });

  try {
    const client = new BitosClient(server.url, "market-key");
    const events: any[] = [];
    for await (const event of client.marketplaceEvents()) {
      events.push(event);
    }
    assert.equal(captured.method, "GET");
    assert.equal(captured.url, "/v1/marketplace/events");
    assert.equal(captured.authorization, "Bearer market-key");
    assert.equal(captured.accept, "text/event-stream");
    assert.equal(events.length, 3);
    assert.equal(events[0].type, "relay_status");
    assert.equal(events[0].relays.connected, 1);
    assert.equal(events[1].type, "worker_updated");
    assert.equal(events[1].worker_id, "worker-1");
    assert.equal(events[2].type, "chunk_progress");
    assert.equal(events[2].chunk_index, 1);
    assert.equal(events[2].verified_chunks, 2);
  } finally {
    await server.close();
  }
});

test("BitosClient.marketplaceEvents surfaces SSE errors and reconnects with Last-Event-ID", async () => {
  const malformedServer = await startServer(async (_req, res) => {
    res.statusCode = 200;
    res.setHeader("Content-Type", "text/event-stream");
    res.end("event: relay_status\ndata: {not-json}\n\n");
  });
  try {
    const client = new BitosClient(malformedServer.url);
    await assert.rejects(
      async () => {
        for await (const _event of client.marketplaceEvents()) {
          // no-op
        }
      },
      (error: any) => {
        assert.ok(error instanceof SdkError);
        assert.match(error.message, /Malformed SSE chunk/);
        return true;
      },
    );
  } finally {
    await malformedServer.close();
  }

  const unauthorizedServer = await startServer(async (_req, res) => {
    res.statusCode = 401;
    res.setHeader("Content-Type", "application/json");
    res.end(JSON.stringify({ error: { message: "missing Authorization header" } }));
  });
  try {
    const client = new BitosClient(unauthorizedServer.url);
    await assert.rejects(
      async () => {
        for await (const _event of client.marketplaceEvents()) {
          // no-op
        }
      },
      (error: any) => {
        assert.ok(error instanceof SdkError);
        assert.equal(error.status, 401);
        assert.match(error.message, /missing Authorization header/);
        return true;
      },
    );
  } finally {
    await unauthorizedServer.close();
  }

  const reconnectRequests: any[] = [];
  const reconnectServer = await startServer(async (req, res) => {
    reconnectRequests.push({
      url: req.url,
      authorization: req.headers.authorization,
      lastEventId: req.headers["last-event-id"],
    });
    res.statusCode = 200;
    res.setHeader("Content-Type", "text/event-stream");
    if (reconnectRequests.length === 1) {
      res.end(
        "id: 1\nevent: relay_status\ndata: " +
          JSON.stringify({
            type: "relay_status",
            relays: { total: 0, connected: 0, items: [] },
            timestamp_ms: 1,
          }) +
          "\n\n",
      );
      return;
    }
    res.end(
      "id: 2\nevent: worker_updated\ndata: " +
        JSON.stringify({
          type: "worker_updated",
          action: "registered",
          worker_id: "worker-1",
          timestamp_ms: 2,
        }) +
        "\n\n",
    );
  });
  try {
    const client = new BitosClient(reconnectServer.url, "reconnect-key");
    const events: any[] = [];
    for await (const event of client.marketplaceEvents({
      reconnect: true,
      reconnectDelayMs: 0,
      maxReconnects: 3,
    })) {
      events.push(event);
      if (events.length === 2) {
        break;
      }
    }
    assert.equal(events.length, 2);
    assert.equal(events[0].type, "relay_status");
    assert.equal(events[1].type, "worker_updated");
    assert.equal(reconnectRequests.length, 2);
    assert.equal(reconnectRequests[0].lastEventId, undefined);
    assert.equal(reconnectRequests[1].lastEventId, "1");
    assert.equal(reconnectRequests[1].authorization, "Bearer reconnect-key");
  } finally {
    await reconnectServer.close();
  }
});

test("BitosClient admin model operations send authenticated JSON and surface errors", async () => {
  const requests: any[] = [];
  const server = await startServer(async (req, res) => {
    const raw = await readBody(req);
    const record: any = {
      method: req.method,
      url: req.url,
      authorization: req.headers.authorization,
      contentType: req.headers["content-type"],
      body: raw.length > 0 ? JSON.parse(raw) : undefined,
    };
    requests.push(record);
    res.setHeader("Content-Type", "application/json");
    if (req.headers.authorization !== "Bearer admin-key") {
      res.statusCode = 403;
      res.end(
        JSON.stringify({
          error: {
            message: "API key lacks required scope `admin`",
            type: "permission_error",
          },
        }),
      );
      return;
    }
    const url = req.url ?? "";
    if (url === "/v1/admin/status" && req.method === "GET") {
      res.statusCode = 200;
      res.end(
        JSON.stringify({
          status: "ok",
          service: "bitos-ai",
          version: "0.1.0",
          model: "m1",
          loaded_models: 1,
          readiness: "ready",
          metrics_enabled: true,
        }),
      );
      return;
    }
    if (url === "/v1/admin/models" && req.method === "GET") {
      res.statusCode = 200;
      res.end(JSON.stringify(RUNTIME_STATUS_PAYLOAD));
      return;
    }
    if (url.startsWith("/v1/admin/models/") && req.method === "POST") {
      res.statusCode = 200;
      res.end(
        JSON.stringify({
          ...RUNTIME_STATUS_PAYLOAD,
          default_model: record.body.model,
          loaded: [
            {
              id: record.body.model,
              adapter: record.body.lora_adapter ?? null,
              idle_secs: 0,
              age_secs: 1,
            },
          ],
        }),
      );
      return;
    }
    res.statusCode = 404;
    res.end(JSON.stringify({ error: { message: "not found" } }));
  });

  try {
    const client = new BitosClient(server.url, "admin-key");
    const status = await client.adminStatus();
    assert.equal(status.model, "m1");
    assert.equal(status.loaded_models, 1);
    assert.equal(requests[0].method, "GET");
    assert.equal(requests[0].url, "/v1/admin/status");

    const models = await client.adminModels();
    assert.deepEqual(models, RUNTIME_STATUS_PAYLOAD);

    const loaded = await client.adminLoadModel("m2");
    assert.equal(loaded.default_model, "m2");
    assert.deepEqual(requests[2].body, { model: "m2" });

    const loadedWithLora = await client.adminLoadModel("m2", "/adapters/a.btla");
    assert.equal(loadedWithLora.loaded[0].adapter, "/adapters/a.btla");
    assert.deepEqual(requests[3].body, {
      model: "m2",
      lora_adapter: "/adapters/a.btla",
    });

    await client.adminUnloadModel("m2");
    assert.equal(requests[4].url, "/v1/admin/models/unload");
    assert.deepEqual(requests[4].body, { model: "m2" });

    await client.adminReloadModel("m2", "/adapters/b.btla");
    assert.equal(requests[5].url, "/v1/admin/models/reload");
    assert.deepEqual(requests[5].body, {
      model: "m2",
      lora_adapter: "/adapters/b.btla",
    });

    await client.adminAttachLora("m2", "/adapters/c.btla");
    assert.equal(requests[6].url, "/v1/admin/models/lora");
    assert.deepEqual(requests[6].body, {
      model: "m2",
      lora_adapter: "/adapters/c.btla",
    });

    for (const request of requests) {
      assert.equal(request.authorization, "Bearer admin-key");
      if (request.method === "POST") {
        assert.equal(request.contentType, "application/json");
      }
    }

    const beforeInvalid = requests.length;
    await assert.rejects(() => client.adminLoadModel(""), SdkError);
    await assert.rejects(() => client.adminUnloadModel("  "), SdkError);
    await assert.rejects(() => client.adminAttachLora("m2", ""), SdkError);
    assert.equal(requests.length, beforeInvalid);

    const reader = new BitosClient(server.url, "read-key");
    await assert.rejects(
      () => reader.adminStatus(),
      (error: any) => {
        assert.ok(error instanceof SdkError);
        assert.equal(error.status, 403);
        assert.match(error.message, /lacks required scope/);
        return true;
      },
    );
    await assert.rejects(
      () => reader.adminAttachLora("m2", "/adapters/a.btla"),
      (error: any) => {
        assert.ok(error instanceof SdkError);
        assert.equal(error.status, 403);
        return true;
      },
    );
  } finally {
    await server.close();
  }
});
