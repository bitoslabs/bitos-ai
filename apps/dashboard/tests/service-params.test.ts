import {
  buildParamTags,
  defaultServiceParams,
  normalizeServiceParams,
  requestedSplitFromParams,
  validateServiceParams,
} from "$lib/service-params";
import type { NostrEventLike } from "$lib/types";
import { afterEach, describe, expect, it, vi } from "vitest";

const SHA = "a".repeat(64);
const SIGNER_PUBKEY = "b".repeat(64);

function nostrWindow() {
  return {
    getPublicKey: vi.fn(async () => SIGNER_PUBKEY),
    signEvent: vi.fn(
      async (template: { kind: number; created_at: number; tags: string[][]; content: string }) =>
        ({
          ...template,
          id: "f".repeat(64),
          pubkey: SIGNER_PUBKEY,
          sig: "c".repeat(128),
        }) as NostrEventLike,
    ),
  };
}

async function freshJobsWithSigner() {
  const signer = nostrWindow();
  (window as unknown as Record<string, unknown>).nostr = signer;
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => {
      throw new Error("backend offline");
    }),
  );
  vi.resetModules();
  const { auth } = await import("$state/auth.svelte");
  const { jobs } = await import("$state/jobs.svelte");
  expect(await auth.connectNip07()).toBe(true);
  const published: NostrEventLike[] = [];
  const fakeClient = {
    publish: vi.fn(async (_relays: string[], event: NostrEventLike) => {
      published.push(event);
    }),
    subscribe: vi.fn(() => () => {}),
    close: vi.fn(),
  };
  jobs.subscribeNostr(fakeClient as never, ["wss://relay.example"]);
  return { jobs, published };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  (window as unknown as Record<string, unknown>).nostr = undefined;
  localStorage.clear();
});

describe("service parameter normalization (Rust wire contracts)", () => {
  it("normalizes OCR params, dedupes languages and omits empty values", () => {
    expect(normalizeServiceParams("ocr", { lang: " TH , en,th ", format: "JSON" })).toEqual({
      lang: "th,en",
      format: "json",
    });
    expect(normalizeServiceParams("ocr", { lang: "lo,,th", format: "pdf" })).toEqual({});
    expect(normalizeServiceParams("ocr", { lang: "", format: "" })).toEqual({});
    expect(normalizeServiceParams("ocr", { unknown: "x" })).toEqual({});
  });

  it("normalizes transcribe lang/format/unit", () => {
    expect(
      normalizeServiceParams("transcribe", {
        lang: " TH ",
        format: "SRT",
        unit: "per_sec",
      }),
    ).toEqual({ lang: "th", format: "srt", unit: "per_sec" });
    expect(normalizeServiceParams("transcribe", { lang: "auto", format: "txt", unit: "" })).toEqual(
      { lang: "auto", format: "txt" },
    );
    expect(normalizeServiceParams("transcribe", { format: "vtt" })).toEqual({});
  });

  it("normalizes scrape params and strict SSRF guard booleans", () => {
    expect(normalizeServiceParams("scrape", { format: "MD", ssrf_guard: "strict" })).toEqual({
      format: "markdown",
      ssrf_guard: "true",
    });
    expect(normalizeServiceParams("scrape", { format: "json", ssrf_guard: false })).toEqual({
      format: "json",
      ssrf_guard: "false",
    });
    expect(normalizeServiceParams("scrape", { format: "" })).toEqual({});
  });

  it("normalizes file-transform params and extracts split without emitting it as param", () => {
    expect(
      normalizeServiceParams("file-transform", {
        from: "CSV",
        to: "JSONL",
        chunk_size: "64",
        clean: "false",
        split: "true",
      }),
    ).toEqual({ from: "csv", to: "jsonl", chunk_size: "64", clean: "false" });
    expect(requestedSplitFromParams("file-transform", { split: "true" })).toBe(true);
    expect(requestedSplitFromParams("file-transform", { split: false })).toBe(false);
    expect(requestedSplitFromParams("ocr", { split: "true" })).toBeNull();
    expect(
      buildParamTags(normalizeServiceParams("file-transform", { from: "", to: "jsonl" })),
    ).toEqual([["param", "to", "jsonl"]]);
  });

  it("normalizes embedding params, including optional model omission", () => {
    expect(
      normalizeServiceParams("embedding", {
        model: "",
        pooling: "last-token",
        normalize: "false",
      }),
    ).toEqual({ pooling: "last_token", normalize: "false" });
    expect(
      normalizeServiceParams("embedding", {
        model: "seed",
        pooling: "mean",
        normalize: true,
      }),
    ).toEqual({ model: "seed", pooling: "mean", normalize: "true" });
    expect(normalizeServiceParams("embedding", { pooling: "cls" })).toEqual({});
  });

  it("normalizes image-gen params with WxH size and unsigned ints", () => {
    expect(
      normalizeServiceParams("image-gen", {
        negative_prompt: " blurry ",
        size: "512X768",
        seed: "42",
        format: "WEBP",
        steps: "28",
      }),
    ).toEqual({
      negative_prompt: "blurry",
      size: "512x768",
      seed: "42",
      format: "webp",
      steps: "28",
    });
    expect(
      normalizeServiceParams("image-gen", {
        negative_prompt: "",
        size: "9000x512",
        seed: "-1",
        format: "gif",
        steps: "0",
      }),
    ).toEqual({});
  });

  it("emits deterministic sorted param tags and validates form values", () => {
    expect(buildParamTags({ to: "jsonl", from: "txt", clean: "true" })).toEqual([
      ["param", "clean", "true"],
      ["param", "from", "txt"],
      ["param", "to", "jsonl"],
    ]);
    expect(validateServiceParams("ocr", { lang: "lo,th,en", format: "markdown" })).toEqual({});
    expect(validateServiceParams("ocr", { lang: "lo,fr" }).lang).toBeTruthy();
    expect(validateServiceParams("image-gen", { size: "bad" }).size).toBeTruthy();
    expect(defaultServiceParams("ocr")).toMatchObject({ lang: "lo,th,en", format: "markdown" });
    expect(defaultServiceParams("embedding")).toMatchObject({ pooling: "mean" });
  });
});

describe("JobsStore emits exact kind:5000 param and x tags", () => {
  it("emits OCR parameters and Blossom input hash", async () => {
    const { jobs, published } = await freshJobsWithSigner();
    const job = await jobs.submitJob({
      service: "ocr",
      prompt: "",
      bidSats: 5,
      split: false,
      params: { lang: "th,en", format: "json", extra: "drop-me", negative_prompt: "" },
      inputSha256: `sha256:${SHA}`,
    });
    expect(published).toHaveLength(1);
    const tags = published[0].tags;
    expect(tags).toContainEqual(["service", "ocr"]);
    expect(tags).toContainEqual(["param", "lang", "th,en"]);
    expect(tags).toContainEqual(["param", "format", "json"]);
    expect(tags).toContainEqual(["x", SHA]);
    expect(tags.some((tag) => tag[1] === "extra")).toBe(false);
    expect(tags.some((tag) => tag[1] === "negative_prompt")).toBe(false);
    expect(job.params).toEqual({ lang: "th,en", format: "json" });
    expect(job.inputSha256).toBe(SHA);
  });

  it("emits transcribe, scrape, embedding and image-gen params with Rust keys", async () => {
    const { jobs, published } = await freshJobsWithSigner();
    await jobs.submitJob({
      service: "transcribe",
      prompt: "",
      bidSats: 0,
      split: false,
      params: { lang: "th", format: "srt", unit: "per_sec" },
      inputSha256: SHA,
    });
    await jobs.submitJob({
      service: "scrape",
      prompt: "https://example.org/docs",
      bidSats: 3,
      split: false,
      params: { format: "markdown", ssrf_guard: true },
    });
    await jobs.submitJob({
      service: "embedding",
      prompt: "hello\nworld",
      bidSats: 0,
      split: false,
      params: { model: "", pooling: "mean", normalize: "true" },
    });
    await jobs.submitJob({
      service: "image-gen",
      prompt: "a cat",
      bidSats: 25,
      split: false,
      params: {
        negative_prompt: "blurry",
        size: "512x768",
        seed: "42",
        format: "webp",
        steps: "28",
      },
    });

    expect(published).toHaveLength(4);
    const [transcribe, scrape, embedding, imageGen] = published;
    expect(transcribe.tags).toContainEqual(["param", "lang", "th"]);
    expect(transcribe.tags).toContainEqual(["param", "format", "srt"]);
    expect(transcribe.tags).toContainEqual(["param", "unit", "per_sec"]);
    expect(transcribe.tags).toContainEqual(["x", SHA]);

    expect(scrape.tags).toContainEqual(["i", "https://example.org/docs", "text"]);
    expect(scrape.tags).toContainEqual(["param", "format", "markdown"]);
    expect(scrape.tags).toContainEqual(["param", "ssrf_guard", "true"]);

    expect(embedding.tags).toContainEqual(["param", "pooling", "mean"]);
    expect(embedding.tags).toContainEqual(["param", "normalize", "true"]);
    expect(embedding.tags.some((tag) => tag[1] === "model")).toBe(false);

    expect(imageGen.tags).toContainEqual(["param", "negative_prompt", "blurry"]);
    expect(imageGen.tags).toContainEqual(["param", "size", "512x768"]);
    expect(imageGen.tags).toContainEqual(["param", "seed", "42"]);
    expect(imageGen.tags).toContainEqual(["param", "format", "webp"]);
    expect(imageGen.tags).toContainEqual(["param", "steps", "28"]);
  });

  it("handles file-transform split:true as a top-level split tag (kind:5050)", async () => {
    const { jobs, published } = await freshJobsWithSigner();
    const job = await jobs.submitJob({
      service: "file-transform",
      prompt: "transform batch",
      bidSats: 0,
      split: false,
      params: {
        from: "txt",
        to: "jsonl",
        chunk_size: "64",
        clean: "false",
        split: "true",
      },
      inputSha256: SHA,
    });
    expect(published).toHaveLength(1);
    const event = published[0];
    expect(event.kind).toBe(5050);
    expect(event.tags).toContainEqual(["split", "true"]);
    expect(event.tags).toContainEqual(["chunks", "4"]);
    expect(event.tags).toContainEqual(["param", "from", "txt"]);
    expect(event.tags).toContainEqual(["param", "to", "jsonl"]);
    expect(event.tags).toContainEqual(["param", "chunk_size", "64"]);
    expect(event.tags).toContainEqual(["param", "clean", "false"]);
    expect(event.tags).toContainEqual(["x", SHA]);
    expect(event.tags.some((tag) => tag[0] === "param" && tag[1] === "split")).toBe(false);
    expect(job.split).toBe(true);
    expect(job.chunksTotal).toBe(4);
  });

  it("uses service-specific default models in the marketplace API request", async () => {
    const bodies: Array<Record<string, unknown>> = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_url: string, init?: RequestInit) => {
        if (init?.body) bodies.push(JSON.parse(String(init.body)) as Record<string, unknown>);
        return {
          ok: true,
          status: 200,
          headers: { get: () => "application/json" },
          async json() {
            return { assignment: { job_id: "srv", worker_id: "w1" }, escrow: {} };
          },
          async text() {
            return "{}";
          },
        } as unknown as Response;
      }),
    );
    vi.resetModules();
    const { jobs } = await import("$state/jobs.svelte");
    for (const service of ["embedding", "ocr", "transcribe", "scrape", "file-transform"]) {
      await jobs.submitJob({
        service,
        prompt: "x",
        bidSats: 0,
        split: false,
      });
    }
    const models = bodies.map((body) => (body.requirements as Record<string, unknown>).model);
    expect(models).toEqual(["seed", "tesseract", "whisper", "scraper", "transform"]);
  });
});
