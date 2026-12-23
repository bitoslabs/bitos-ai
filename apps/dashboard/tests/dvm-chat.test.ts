import type { NostrEventLike } from "$lib/types";
import { buildDvmRequestTemplate, emitSnapshotSuffix } from "$services/dvm-chat";
import {
  KIND_JOB_FEEDBACK,
  KIND_JOB_REQUEST_PARAM,
  KIND_JOB_RESULT_PARAM,
  parseFeedbackEvent,
  parseJobRequestEvent,
  parseResultEvent,
} from "$services/nostr-client";
import { describe, expect, it } from "vitest";

const PUBKEY = "a".repeat(64);

function makeEvent(overrides: Partial<NostrEventLike> = {}): NostrEventLike {
  return {
    id: "b".repeat(64),
    pubkey: PUBKEY,
    created_at: 1_700_000_000,
    kind: KIND_JOB_REQUEST_PARAM,
    tags: [],
    content: "",
    sig: "c".repeat(128),
    ...overrides,
  };
}

describe("Rust NIP-90 wire format", () => {
  it("parses prompts from the i tag and bids in msats", () => {
    const job = parseJobRequestEvent(
      makeEvent({
        tags: [
          ["i", "Summarize the readings", "text"],
          ["service", "llm-inference"],
          ["bid", "120000", "msats"],
          ["param", "model", "bitos-seed-nano"],
          ["param", "max_tokens", "512"],
        ],
      }),
    );
    expect(job).toMatchObject({
      service: "llm-inference",
      bidSats: 120,
      prompt: "Summarize the readings",
      e2ee: false,
    });
    expect(job?.payloadBytes).toBe("Summarize the readings".length);
  });

  it("converts sats-denominated bids without scaling", () => {
    const job = parseJobRequestEvent(
      makeEvent({
        tags: [
          ["i", "hi", "text"],
          ["bid", "7", "sats"],
        ],
      }),
    );
    expect(job?.bidSats).toBe(7);
  });

  it("keeps encrypted prompts opaque", () => {
    const job = parseJobRequestEvent(
      makeEvent({
        tags: [
          ["i", "base64ciphertext", "text"],
          ["encrypted", "nip44"],
          ["x25519", "d".repeat(64)],
        ],
      }),
    );
    expect(job?.e2ee).toBe(true);
    expect(job?.prompt).toBeUndefined();
  });

  it("maps Rust processing/partial feedback statuses and exposes partial content", () => {
    const processing = parseFeedbackEvent(
      makeEvent({
        kind: KIND_JOB_FEEDBACK,
        tags: [
          ["e", "req-1"],
          ["p", PUBKEY],
          ["status", "processing"],
        ],
        content: "",
      }),
    );
    expect(processing).toMatchObject({ status: "running", content: "", encrypted: false });

    const partial = parseFeedbackEvent(
      makeEvent({
        kind: KIND_JOB_FEEDBACK,
        tags: [
          ["e", "req-1"],
          ["p", PUBKEY],
          ["status", "partial"],
        ],
        content: "Hello sk",
      }),
    );
    expect(partial).toMatchObject({ status: "running", content: "Hello sk" });
    expect(partial?.message).toBe("Hello sk");

    const error = parseFeedbackEvent(
      makeEvent({
        kind: KIND_JOB_FEEDBACK,
        tags: [
          ["e", "req-1"],
          ["status", "error"],
        ],
        content: "model failed to load",
      }),
    );
    expect(error?.status).toBe("failed");
  });

  it("reads plaintext kind:6050 results and keeps ciphertext opaque", () => {
    const plain = parseResultEvent(
      makeEvent({
        kind: KIND_JOB_RESULT_PARAM,
        tags: [
          ["e", "req-1"],
          ["p", PUBKEY],
        ],
        content: "final answer",
      }),
    );
    expect(plain).toMatchObject({ output: "final answer", encrypted: false });

    const encrypted = parseResultEvent(
      makeEvent({
        kind: KIND_JOB_RESULT_PARAM,
        tags: [
          ["e", "req-1"],
          ["encrypted", "nip44"],
          ["x25519", "d".repeat(64)],
        ],
        content: "ciphertext",
      }),
    );
    expect(encrypted).toMatchObject({ output: "", encrypted: true });
  });
});

describe("buildDvmRequestTemplate", () => {
  it("builds a kind:5050 template with model/max_tokens params and provider target", () => {
    const template = buildDvmRequestTemplate(
      {
        prompt: "hello",
        model: "bitos-seed-nano",
        maxTokens: 256,
        providerPubkey: "A".repeat(64),
      },
      1_700_000_000,
    );
    expect(template.kind).toBe(KIND_JOB_REQUEST_PARAM);
    expect(template.content).toBe("");
    expect(template.tags).toContainEqual(["i", "hello", "text"]);
    expect(template.tags).toContainEqual(["bid", "0", "msats"]);
    expect(template.tags).toContainEqual(["param", "model", "bitos-seed-nano"]);
    expect(template.tags).toContainEqual(["param", "max_tokens", "256"]);
    expect(template.tags).toContainEqual(["p", "a".repeat(64)]);
  });

  it("marks encrypted requests with nip44 + signer x25519 tags", () => {
    const template = buildDvmRequestTemplate(
      {
        prompt: "base64ciphertext",
        providerPubkey: "A".repeat(64),
        encrypted: true,
        signerPubkey: "B".repeat(64),
      },
      1_700_000_000,
    );
    expect(template.tags).toContainEqual(["encrypted", "nip44"]);
    expect(template.tags).toContainEqual(["x25519", "b".repeat(64)]);
    expect(template.tags).toContainEqual(["p", "a".repeat(64)]);
    expect(template.tags).toContainEqual(["i", "base64ciphertext", "text"]);
    expect(template.content).toBe("");
  });

  it("drops invalid signer pubkeys from encrypted templates", () => {
    const template = buildDvmRequestTemplate(
      { prompt: "ct", encrypted: true, signerPubkey: "not-hex" },
      1_700_000_000,
    );
    expect(template.tags).toContainEqual(["encrypted", "nip44"]);
    expect(template.tags.some((t) => t[0] === "x25519")).toBe(false);
  });

  it("omits placeholder models and invalid provider pubkeys", () => {
    const template = buildDvmRequestTemplate(
      { prompt: "hi", model: "dvm-default", providerPubkey: "worker-1" },
      1_700_000_000,
    );
    expect(template.tags.some((t) => t[0] === "param")).toBe(false);
    expect(template.tags.some((t) => t[0] === "p")).toBe(false);
  });
});

describe("emitSnapshotSuffix", () => {
  it("streams cumulative snapshots without duplicating earlier text", () => {
    const tokens: string[] = [];
    let emitted = "";
    emitted = emitSnapshotSuffix(emitted, "Hel", (t) => tokens.push(t));
    emitted = emitSnapshotSuffix(emitted, "Hello", (t) => tokens.push(t));
    emitted = emitSnapshotSuffix(emitted, "Hello", (t) => tokens.push(t));
    emitted = emitSnapshotSuffix(emitted, "Hello world", (t) => tokens.push(t));
    expect(emitted).toBe("Hello world");
    expect(tokens).toEqual(["Hel", "lo", " world"]);
  });

  it("ignores empty snapshots and appends unrelated deltas", () => {
    const tokens: string[] = [];
    expect(emitSnapshotSuffix("", "", (t) => tokens.push(t))).toBe("");
    expect(emitSnapshotSuffix("abc", "abc", (t) => tokens.push(t))).toBe("abc");
    expect(tokens).toEqual([]);
  });
});
