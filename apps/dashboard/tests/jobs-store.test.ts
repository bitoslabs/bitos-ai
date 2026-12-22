import type { JobRecord } from "$lib/types";
import { afterEach, describe, expect, it, vi } from "vitest";

async function freshJobs() {
  vi.resetModules();
  const mod = await import("$state/jobs.svelte");
  return mod.jobs;
}

function jsonResponse(body: unknown, ok = true, status = 200): Response {
  return {
    ok,
    status,
    statusText: ok ? "OK" : "Error",
    headers: { get: () => "application/json" },
    async json() {
      return body;
    },
    async text() {
      return JSON.stringify(body);
    },
  } as unknown as Response;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("JobsStore selectors and updates", () => {
  it("exposes active demo jobs and filters settled jobs", async () => {
    const jobs = await freshJobs();
    expect(jobs.jobs).toHaveLength(3);
    expect(jobs.demoMode).toBe(true);
    expect(jobs.activeJobs.map((j) => j.status)).toEqual(["verifying", "running"]);
    expect(jobs.openTasksCount).toBe(0);
    expect(jobs.claimableTasks).toEqual([]);
  });

  it("updates progress and appends timeline steps", async () => {
    const jobs = await freshJobs();
    const before = jobs.jobs.find((j) => j.id === "demo-job-free-02");
    expect(before).toBeDefined();
    const stepsBefore = before?.steps.length ?? 0;

    jobs.updateJob(
      "demo-job-free-02",
      { status: "verifying", progress: 0.9 },
      { label: "Verifying output", detail: "chunk 1/1" },
    );
    const after = jobs.jobs.find((j) => j.id === "demo-job-free-02");
    expect(after).toMatchObject({ status: "verifying", progress: 0.9 });
    expect(after?.steps).toHaveLength(stepsBefore + 1);
    expect(after?.steps.at(-1)).toMatchObject({ label: "Verifying output", detail: "chunk 1/1" });
    expect(typeof after?.steps.at(-1)?.at).toBe("number");

    const snapshot = jobs.jobs;
    jobs.updateJob("missing-job", { status: "failed" });
    expect(jobs.jobs).toEqual(snapshot);
  });

  it("matches auto-accept rules by service, minimum bid and payload size", async () => {
    const jobs = await freshJobs();
    jobs.setAutoAccept({ services: ["llm-inference"], minBidSats: 10, maxPayloadKb: 1 });
    expect(
      jobs.matchesAutoAccept({
        id: "j1",
        service: "llm-inference",
        bidSats: 10,
        payloadBytes: 1024,
      } as JobRecord),
    ).toBe(true);
    expect(
      jobs.matchesAutoAccept({
        id: "j2",
        service: "image-gen",
        bidSats: 100,
        payloadBytes: 10,
      } as JobRecord),
    ).toBe(false);
    expect(
      jobs.matchesAutoAccept({
        id: "j3",
        service: "llm-inference",
        bidSats: 9,
        payloadBytes: 10,
      } as JobRecord),
    ).toBe(false);
    expect(
      jobs.matchesAutoAccept({
        id: "j4",
        service: "llm-inference",
        bidSats: 50,
        payloadBytes: 1025,
      } as JobRecord),
    ).toBe(false);
  });

  it("upserts jobs by id and dedupes timeline steps", async () => {
    const jobs = await freshJobs();
    const job: JobRecord = {
      id: "upsert-1",
      service: "general-compute",
      requester: "npub1req",
      worker: null,
      bidSats: 10,
      status: "submitted",
      split: false,
      payloadBytes: 12,
      createdAt: 1_000,
      updatedAt: 1_000,
      progress: 0,
      chunksTotal: 1,
      chunksVerified: 0,
      steps: [{ label: "Published", at: 1_000 }],
    };
    jobs.upsertJob(job);
    expect(jobs.jobs[0].id).toBe("upsert-1");
    expect(jobs.demoMode).toBe(false);

    jobs.upsertJob({
      ...job,
      status: "claimed",
      worker: "w1",
      steps: [
        { label: "Published", at: 1_000 },
        { label: "Claimed", at: 2_000 },
      ],
    });
    const merged = jobs.jobs.find((j) => j.id === "upsert-1");
    expect(merged).toMatchObject({ status: "claimed", worker: "w1" });
    expect(merged?.steps.map((s) => s.label)).toEqual(["Published", "Claimed"]);
    expect(jobs.jobs.filter((j) => j.id === "upsert-1")).toHaveLength(1);
  });
});

describe("JobsStore marketplace SSE events", () => {
  it("applies job_updated (completed) to existing jobs", async () => {
    const jobs = await freshJobs();
    jobs.applyMarketplaceEvent({
      type: "job_updated",
      payload: {
        action: "completed",
        job_id: "demo-job-free-02",
        assignment: { worker_id: "worker-7" },
        escrow: { settlement_ref: "preimage:sse-1" },
        timestamp_ms: 1_800_000_000_000,
      },
      at: 1_800_000_000_000,
    });
    const job = jobs.jobs.find((j) => j.id === "demo-job-free-02");
    expect(job).toMatchObject({
      status: "settled",
      progress: 1,
      worker: "worker-7",
      receiptRef: "preimage:sse-1",
    });
    expect(job?.steps.at(-1)).toMatchObject({
      label: "SSE job_updated · completed",
      detail: "worker worker-7",
    });
  });

  it("maps submitted/assigned/updated/failed/cancelled actions", async () => {
    const jobs = await freshJobs();
    const event = (action: string, job_id = "demo-job-free-02") => ({
      type: "job_updated",
      payload: { action, job_id },
      at: Date.now(),
    });
    jobs.applyMarketplaceEvent(event("updated"));
    expect(jobs.jobs.find((j) => j.id === "demo-job-free-02")?.status).toBe("running");
    jobs.applyMarketplaceEvent(event("assigned"));
    expect(jobs.jobs.find((j) => j.id === "demo-job-free-02")?.status).toBe("claimed");
    jobs.applyMarketplaceEvent(event("failed"));
    expect(jobs.jobs.find((j) => j.id === "demo-job-free-02")?.status).toBe("failed");
    jobs.applyMarketplaceEvent(event("cancelled"));
    expect(jobs.jobs.find((j) => j.id === "demo-job-free-02")?.status).toBe("refunded");
  });

  it("discovers unknown swarm jobs from job_updated events", async () => {
    const jobs = await freshJobs();
    jobs.applyMarketplaceEvent({
      type: "job_updated",
      payload: {
        action: "submitted",
        job_id: "sse-job-1",
        assignment: { worker_id: "worker-9" },
        escrow: { requester_id: "npub1requester", locked_msats: 120_000 },
        swarm_job: {
          parent: {
            job_id: "sse-job-1",
            service: "general-compute",
            requester_id: "npub1requester",
            split: true,
            payload_bytes: 2048,
            chunk_count: 4,
            created_at_ms: 1_699_999_999_000,
          },
          chunks: [
            { status: "Verified", payout_msats: 30_000, assigned_worker: "w1", attempts: 1 },
            {
              status: "Submitted",
              payout_msats: 0,
              submissions: [{ worker_id: "w2" }],
              attempts: 2,
            },
            { status: "Failed", payout_msats: 0, attempts: 3 },
          ],
        },
        timestamp_ms: 1_700_000_123_000,
      },
      at: 1_700_000_123_000,
    });
    const job = jobs.jobs[0];
    expect(job).toMatchObject({
      id: "sse-job-1",
      service: "general-compute",
      requester: "npub1requester",
      worker: "worker-9",
      bidSats: 120,
      status: "claimed",
      split: true,
      payloadBytes: 2048,
      chunksTotal: 4,
      progress: 0,
      createdAt: 1_699_999_999_000,
      updatedAt: 1_700_000_123_000,
    });
    expect(job.steps[0]).toMatchObject({
      label: "SSE job_updated · submitted",
      at: 1_700_000_123_000,
    });
    expect(jobs.jobs).toHaveLength(1);
    expect(jobs.demoMode).toBe(false);
    const chunks = jobs.swarmChunks["sse-job-1"];
    expect(chunks).toHaveLength(3);
    expect(chunks[0]).toMatchObject({
      id: "chunk-1",
      worker: "w1",
      status: "verified",
      msats: 30_000,
      retries: 1,
    });
    expect(chunks[1]).toMatchObject({
      id: "chunk-2",
      worker: "w2",
      status: "running",
      msats: 0,
      retries: 2,
    });
    expect(chunks[2]).toMatchObject({
      id: "chunk-3",
      worker: "unassigned",
      status: "failed",
      retries: 3,
    });
  });

  it("updates swarm chunk status and recalculates verified progress", async () => {
    const jobs = await freshJobs();
    expect(jobs.swarmChunks["demo-job-swarm-01"]).toHaveLength(4);
    jobs.applyMarketplaceEvent({
      type: "chunk_progress",
      payload: {
        job_id: "demo-job-swarm-01",
        chunk_index: 3,
        total_chunks: 4,
        verified_chunks: 4,
        chunk_verified: true,
        job_complete: true,
        worker_id: "worker-4",
      },
      at: Date.now(),
    });
    const chunks = jobs.swarmChunks["demo-job-swarm-01"];
    expect(chunks.find((c) => c.id === "chunk-4")).toMatchObject({
      status: "verified",
      worker: "worker-4",
    });
    const job = jobs.jobs.find((j) => j.id === "demo-job-swarm-01");
    expect(job).toMatchObject({ status: "verifying", chunksVerified: 4, progress: 1 });
    expect(job?.steps.at(-1)?.label).toBe("Chunk 4/4 verified");
  });

  it("marks jobs settled when settlement_recorded arrives (record and split shapes)", async () => {
    const jobs = await freshJobs();
    jobs.applyMarketplaceEvent({
      type: "settlement_recorded",
      payload: {
        record: {
          job_id: "demo-job-swarm-01",
          settled_msats: 120_000,
          proof_reference: "preimage:demo-sse",
        },
      },
      at: Date.now(),
    });
    const job = jobs.jobs.find((j) => j.id === "demo-job-swarm-01");
    expect(job).toMatchObject({ status: "settled", progress: 1, receiptRef: "preimage:demo-sse" });
    expect(job?.steps.at(-1)?.label).toContain("Settlement recorded · 120000 msats");

    jobs.applyMarketplaceEvent({
      type: "settlement_recorded",
      payload: {
        split_settlement: {
          job_id: "demo-job-free-02",
          distributed_msats: 5_000,
          settlement_ref: "split:1",
        },
      },
      at: Date.now(),
    });
    const splitJob = jobs.jobs.find((j) => j.id === "demo-job-free-02");
    expect(splitJob).toMatchObject({ status: "settled", progress: 1, receiptRef: "split:1" });
    expect(splitJob?.steps.at(-1)?.label).toContain("Settlement recorded · 5000 msats");
  });

  it("ignores events without a job id or unknown event types", async () => {
    const jobs = await freshJobs();
    const snapshot = jobs.jobs;
    jobs.applyMarketplaceEvent({ type: "job_updated", payload: { action: "failed" }, at: 1 });
    jobs.applyMarketplaceEvent({ type: "worker_updated", payload: { worker_id: "w1" }, at: 1 });
    jobs.applyMarketplaceEvent({ type: "chunk_progress", payload: {}, at: 1 });
    jobs.applyMarketplaceEvent({ type: "settlement_recorded", payload: {}, at: 1 });
    expect(jobs.jobs).toEqual(snapshot);
  });
});

describe("JobsStore submitJob", () => {
  it("creates a local split swarm job with chunk tracking when the backend is offline", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("offline")));
    const jobs = await freshJobs();
    const job = await jobs.submitJob({
      service: "general-compute",
      prompt: "do work",
      bidSats: 100,
      split: true,
      chunks: 4,
      e2ee: true,
    });
    expect(job.id).toMatch(/^job_/);
    expect(job).toMatchObject({
      service: "general-compute",
      requester: "local",
      bidSats: 100,
      status: "submitted",
      split: true,
      chunksTotal: 4,
      chunksVerified: 0,
      prompt: "do work",
      payloadBytes: 7,
      e2ee: true,
    });
    expect(job.steps[0].label).toContain("kind:5050");
    expect(jobs.jobs[0].id).toBe(job.id);
    expect(jobs.demoMode).toBe(false);
    expect(jobs.openTasksCount).toBe(1);

    const chunks = jobs.swarmChunks[job.id];
    expect(chunks).toHaveLength(4);
    expect(chunks[0]).toMatchObject({
      id: "chunk-1",
      worker: "unassigned",
      status: "pending",
      msats: 25_000,
      retries: 0,
    });
    expect(chunks[3].id).toBe("chunk-4");
  });

  it("clamps bids, supports payload overrides and adopts backend assignment ids", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        jsonResponse({
          assignment: { job_id: "srv-job-123", worker_id: "worker-7" },
          escrow: { state: "Held" },
        }),
      ),
    );
    const jobs = await freshJobs();
    const job = await jobs.submitJob({
      service: "llm-inference",
      prompt: "hello",
      bidSats: -10,
      split: false,
      payloadBytes: 512,
    });
    expect(job).toMatchObject({
      id: "srv-job-123",
      worker: "worker-7",
      status: "claimed",
      progress: 0.05,
      bidSats: 0,
      split: false,
      chunksTotal: 1,
      payloadBytes: 512,
    });
    expect(job.steps.some((s) => s.label === "Assigned to worker-7")).toBe(true);
    expect(jobs.jobs[0].id).toBe("srv-job-123");
    expect(jobs.jobs.some((j) => j.id === "srv-job-123")).toBe(true);
    expect(jobs.jobs.filter((j) => j.id === job.id)).toHaveLength(1);
  });

  it("keeps a submitted local job when the backend is offline for non-split jobs", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("offline")));
    const jobs = await freshJobs();
    const job = await jobs.submitJob({
      service: "image-gen",
      prompt: "cat",
      bidSats: 10,
      split: false,
    });
    expect(job.id).toMatch(/^job_/);
    expect(job).toMatchObject({ status: "submitted", worker: null, split: false, bidSats: 10 });
    expect(job.steps[0].label).toContain("kind:5000");
    expect(jobs.jobs[0].id).toBe(job.id);
  });

  it("advances demo jobs through claim, running, verifying and settled", async () => {
    const jobs = await freshJobs();
    jobs.upsertJob({
      id: "advance-1",
      service: "llm-inference",
      requester: "local",
      worker: null,
      bidSats: 10,
      status: "submitted",
      split: false,
      payloadBytes: 1,
      createdAt: 1,
      updatedAt: 1,
      progress: 0,
      chunksTotal: 2,
      chunksVerified: 0,
      steps: [{ label: "Request published", at: 1 }],
    });
    jobs.advanceDemoJob("advance-1");
    expect(jobs.jobs.find((j) => j.id === "advance-1")).toMatchObject({
      status: "claimed",
      worker: "demo-mac-mini-m1",
      progress: 0.1,
    });

    // Running → verifying → settled.
    for (let i = 0; i < 10; i += 1) {
      jobs.advanceDemoJob("advance-1");
      const current = jobs.jobs.find((j) => j.id === "advance-1");
      if (current?.status === "settled") break;
    }
    const finalJob = jobs.jobs.find((j) => j.id === "advance-1");
    expect(finalJob).toMatchObject({ status: "settled", progress: 1, chunksVerified: 2 });
    expect(finalJob?.output).toBeTruthy();

    jobs.advanceDemoJob("missing");
    expect(jobs.jobs).toHaveLength(4);
  });
});
