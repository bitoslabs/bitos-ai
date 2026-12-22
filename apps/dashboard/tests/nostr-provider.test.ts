import {
  buildHubManifestTemplate,
  buildJobCancelTemplate,
  buildJobFeedbackTemplate,
  buildJobResultTemplate,
  buildServiceAnnouncementTemplate,
  slugifyNodeId,
} from "$services/nostr-provider";
import { describe, expect, it } from "vitest";

const REQUESTER_HEX = "79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798";

describe("nostr-provider event builders", () => {
  it("builds a kind:7000 feedback template with status, progress, and requester tag", () => {
    const tpl = buildJobFeedbackTemplate({
      jobId: "job-evt-1",
      requesterPubkey: REQUESTER_HEX,
      status: "processing",
      progress: 0.42,
      message: "Running inference",
      createdAt: 1_700_000_000,
    });
    expect(tpl.kind).toBe(7000);
    expect(tpl.created_at).toBe(1_700_000_000);
    expect(tpl.tags).toEqual([
      ["e", "job-evt-1"],
      ["status", "processing"],
      ["p", REQUESTER_HEX],
      ["progress", "0.42"],
    ]);
    expect(JSON.parse(tpl.content)).toEqual({
      job_id: "job-evt-1",
      status: "processing",
      progress: 0.42,
      message: "Running inference",
    });
  });

  it("builds kind:6000 plaintext and kind:6050 encrypted result templates", () => {
    const plain = buildJobResultTemplate({
      jobId: "job-evt-2",
      requesterPubkey: REQUESTER_HEX,
      output: "hello world",
      createdAt: 1_700_000_010,
    });
    expect(plain.kind).toBe(6000);
    expect(plain.tags).toEqual([
      ["e", "job-evt-2"],
      ["p", REQUESTER_HEX],
    ]);
    expect(JSON.parse(plain.content)).toEqual({ output: "hello world", job_id: "job-evt-2" });

    const encrypted = buildJobResultTemplate({
      jobId: "job-evt-3",
      requesterPubkey: REQUESTER_HEX,
      split: true,
      output: "nip44-ciphertext",
      encrypted: true,
      createdAt: 1_700_000_020,
    });
    expect(encrypted.kind).toBe(6050);
    expect(encrypted.tags).toContainEqual(["encrypted", "nip44"]);
    expect(encrypted.content).toBe("nip44-ciphertext");
  });

  it("builds a NIP-09 kind:5 cancellation template", () => {
    const cancel = buildJobCancelTemplate("job-evt-4", "No longer needed", 1_700_000_030);
    expect(cancel).toEqual({
      kind: 5,
      created_at: 1_700_000_030,
      tags: [["e", "job-evt-4"]],
      content: "No longer needed",
    });
  });

  it("builds a kind:31990 service announcement matching parseServiceEvent format", () => {
    expect(slugifyNodeId("  Mac Mini M1 (Home) ")).toBe("mac-mini-m1-home");
    const ann = buildServiceAnnouncementTemplate({
      name: "Mac Mini M1",
      service: "llm-inference",
      mode: "paid",
      hardware: "apple-m1",
      models: ["qwen2.5-3b", "llama-3.2-1b"],
      quantizations: ["Q4_K_M"],
      priceSats: 12,
      unit: "per-1k-tokens",
      status: "online",
      createdAt: 1_700_000_040,
    });
    expect(ann.kind).toBe(31990);
    expect(ann.tags).toContainEqual(["d", "mac-mini-m1"]);
    expect(ann.tags).toContainEqual(["pricing", "12000:per-1k-tokens"]);
    expect(ann.tags).toContainEqual(["model", "qwen2.5-3b"]);
    expect(ann.tags).toContainEqual(["quantization", "Q4_K_M"]);
    const body = JSON.parse(ann.content) as Record<string, unknown>;
    expect(body.pricing).toEqual({ amount_msats: 12_000, unit: "per-1k-tokens" });
    expect(body.status).toBe("online");
  });

  it("builds a kind:31995 Hub manifest matching parseHubManifestEvent schema", () => {
    const sha = "a".repeat(64);
    const tpl = buildHubManifestTemplate({
      id: "bitoslabs/lao-chat-mini",
      type: "model",
      version: "0.2.0",
      license: "Apache-2.0",
      sha256: sha,
      sizeBytes: 123_456,
      mirrors: ["https://blossom.example/abc"],
      languages: ["lo", "en"],
      tags: ["chat", "q4"],
      provenance: "Fine-tuned from base model",
      createdAt: 1_700_000_050,
    });
    expect(tpl.kind).toBe(31995);
    expect(tpl.tags).toContainEqual(["d", "bitoslabs/lao-chat-mini"]);
    expect(tpl.tags).toContainEqual(["license", "Apache-2.0"]);
    const content = JSON.parse(tpl.content) as Record<string, unknown>;
    expect(content.kind).toBe("model");
    expect(content.id).toBe("bitoslabs/lao-chat-mini");
    expect(content.files).toEqual([
      { sha256: sha, size_bytes: 123_456, mirrors: ["https://blossom.example/abc"] },
    ]);

    expect(() =>
      buildHubManifestTemplate({
        id: "bad/model",
        type: "model",
        license: "MIT",
        sha256: "short",
      }),
    ).toThrow(/SHA-256/);
  });
});
