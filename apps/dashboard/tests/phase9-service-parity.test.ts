import {
  SERVICE_CATALOG,
  buildTaskViews,
  serviceLabel as claimableLabel,
  filterTasks,
  serviceOptions,
} from "$features/provider/tasks/claimable-helpers";
import {
  DEFAULT_NODE_FILTERS,
  SERVICE_OPTIONS,
  filterAndSortNodes,
  serviceLabel as marketplaceLabel,
  nodeCapabilities,
} from "$features/public/marketplace/marketplace-helpers";
import {
  JOB_SERVICE_OPTIONS,
  isValidService,
  serviceLabel as taskLabel,
} from "$features/public/tasks/tasks-helpers";
import type { JobRecord, NodeListing, NostrEventLike } from "$lib/types";
import { normalizeService, parseJobRequestEvent, parseServiceEvent } from "$services/nostr-client";
import { describe, expect, it } from "vitest";

const EPIC16_SERVICES = [
  "image-gen",
  "embedding",
  "file-transform",
  "ocr",
  "transcribe",
  "scrape",
] as const;

function node(service: string, id: string, reliabilityBps = 9800): NodeListing {
  return {
    id,
    npub: `npub1${id.padEnd(58, "0")}`,
    name: `Node ${id}`,
    service,
    mode: "paid",
    hardware: "cpu-x86",
    models: ["model"],
    quantizations: [],
    priceSats: 5,
    unit: "per-request",
    latencyMs: 50,
    reliabilityBps,
    status: "online",
    source: "nostr",
    updatedAt: 1000,
  };
}

function serviceEvent(serviceTag: string, extraTags: string[][] = []): NostrEventLike {
  return {
    id: "e".repeat(64),
    pubkey: "a".repeat(64),
    created_at: 1_700_000_000,
    kind: 31990,
    tags: [["d", `svc-${serviceTag}`], ["service", serviceTag], ...extraTags],
    content: "{}",
    sig: "c".repeat(128),
  };
}

function jobEvent(serviceTag: string): NostrEventLike {
  return {
    id: "f".repeat(64),
    pubkey: "a".repeat(64),
    created_at: 1_700_000_000,
    kind: 5000,
    tags: [
      ["service", serviceTag],
      ["bid", "5000", "msats"],
    ],
    content: "",
    sig: "c".repeat(128),
  };
}

describe("D-09.1 service type parity", () => {
  it("exposes all six EPIC-16 services with human-readable labels", () => {
    const marketplaceValues = SERVICE_OPTIONS.map((option) => option.value);
    const jobValues = JOB_SERVICE_OPTIONS.map((option) => option.value);
    for (const service of EPIC16_SERVICES) {
      expect(marketplaceValues).toContain(service);
      expect(jobValues).toContain(service);
      expect(SERVICE_CATALOG).toContain(service);
      expect(isValidService(service)).toBe(true);

      const marketplace = SERVICE_OPTIONS.find((option) => option.value === service);
      expect(marketplace?.label.trim()).toBeTruthy();
      expect(marketplace?.label).not.toBe(service);

      const job = JOB_SERVICE_OPTIONS.find((option) => option.value === service);
      expect(job?.label.trim()).toBeTruthy();
      expect(job?.hint.trim()).toBeTruthy();

      expect(marketplaceLabel(service)).toBe(marketplace?.label);
      expect(taskLabel(service)).toBe(job?.label);
      expect(claimableLabel(service)).not.toBe(service);
      expect(claimableLabel(service).trim()).toBeTruthy();
    }
  });

  it("filters Marketplace nodes deterministically across all six services", () => {
    const nodes = EPIC16_SERVICES.map((service, index) =>
      node(service, `n-${service}`, 9900 - index * 10),
    );
    for (const service of EPIC16_SERVICES) {
      const filtered = filterAndSortNodes(nodes, {
        ...DEFAULT_NODE_FILTERS,
        service,
      });
      expect(filtered.map((item) => item.service)).toEqual([service]);
    }
    expect(filterAndSortNodes(nodes, { ...DEFAULT_NODE_FILTERS }).map((item) => item.id)).toEqual(
      EPIC16_SERVICES.map((service) => `n-${service}`),
    );
    expect(nodeCapabilities(nodes.find((item) => item.service === "ocr")!)).toContain(
      "OCR (lo/th/en)",
    );
    expect(nodeCapabilities(nodes.find((item) => item.service === "file-transform")!)).toContain(
      "document transform",
    );
    expect(nodeCapabilities(nodes.find((item) => item.service === "embedding")!)).toContain(
      "text embeddings",
    );
    expect(nodeCapabilities(nodes.find((item) => item.service === "transcribe")!)).toContain(
      "audio transcription",
    );
    expect(nodeCapabilities(nodes.find((item) => item.service === "scrape")!)).toContain(
      "SSRF-guarded scrape",
    );
  });

  it("normalizes aliases to canonical Rust service constants", () => {
    const cases: Array<[string, string]> = [
      ["ocr", "ocr"],
      ["ocr-text", "ocr"],
      ["OCR_TEXT", "ocr"],
      ["transcribe", "transcribe"],
      ["asr", "transcribe"],
      ["speech-to-text", "transcribe"],
      ["audio-transcribe", "transcribe"],
      ["scrape", "scrape"],
      ["web-scrape", "scrape"],
      ["embedding", "embedding"],
      ["embeddings", "embedding"],
      ["file-transform", "file-transform"],
      ["file_transform", "file-transform"],
      ["dataset-transform", "file-transform"],
      ["image-gen", "image-gen"],
      ["llm-inference", "llm-inference"],
      ["general-compute", "general-compute"],
      ["iot-sensor", "iot-sensor"],
      ["data-relay", "data-relay"],
    ];
    for (const [alias, expected] of cases) {
      expect(normalizeService(alias, [])).toBe(expected);
    }
    // Unknown/custom service identifiers pass through unchanged.
    expect(normalizeService("my-custom-service", [])).toBe("my-custom-service");
  });

  it("parses kind:31990 and kind:5000 events for every new service", () => {
    for (const service of EPIC16_SERVICES) {
      expect(parseServiceEvent(serviceEvent(service)).service).toBe(service);
      expect(parseJobRequestEvent(jobEvent(service))?.service).toBe(service);
    }
    expect(parseServiceEvent(serviceEvent("asr")).service).toBe("transcribe");
    expect(parseServiceEvent(serviceEvent("web-scrape")).service).toBe("scrape");
    expect(parseServiceEvent(serviceEvent("embeddings")).service).toBe("embedding");
    expect(parseServiceEvent(serviceEvent("dataset-transform")).service).toBe("file-transform");
    expect(parseServiceEvent(serviceEvent("ocr-text")).service).toBe("ocr");

    const fallbackOcr = parseServiceEvent({
      ...serviceEvent("llm-inference"),
      tags: [
        ["d", "fallback-ocr"],
        ["t", "ocr"],
      ],
    });
    expect(fallbackOcr.service).toBe("ocr");
    const fallbackTranscribe = parseServiceEvent({
      ...serviceEvent("llm-inference"),
      tags: [
        ["d", "fallback-transcribe"],
        ["t", "audio"],
      ],
    });
    expect(fallbackTranscribe.service).toBe("transcribe");
  });

  it("handles all six services in Claimable Tasks filters and serviceOptions", () => {
    const jobs: JobRecord[] = EPIC16_SERVICES.map((service, index) => ({
      id: `svc-job-${index}`,
      service,
      requester: "a".repeat(64),
      worker: null,
      bidSats: 0,
      status: "submitted",
      split: false,
      payloadBytes: 10,
      createdAt: 1000 + index,
      updatedAt: 1000 + index,
      progress: 0,
      chunksTotal: 1,
      chunksVerified: 0,
      steps: [],
    }));
    const rule = {
      enabled: false,
      services: ["ocr" as const, "transcribe" as const],
      minBidSats: 0,
      modes: ["free" as const],
      maxPayloadKb: 64,
    };
    const options = serviceOptions(rule, jobs);
    for (const service of EPIC16_SERVICES) expect(options).toContain(service);
    const tasks = buildTaskViews(jobs, rule);
    for (const service of EPIC16_SERVICES) {
      const filtered = filterTasks(tasks, {
        mode: "all",
        minBidSats: 0,
        service,
        search: "",
        wotOnly: false,
      });
      expect(filtered.map((task) => task.job.service)).toEqual([service]);
    }
  });
});
