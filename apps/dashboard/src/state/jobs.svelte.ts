import { DEMO_JOBS } from "$lib/demo-data";
import {
  buildParamTags,
  normalizeServiceParams,
  requestedSplitFromParams,
} from "$lib/service-params";
import type { JobRecord, MarketplaceEvent, NostrEventLike, ServiceType } from "$lib/types";
import { isValidHexPubkey, shortKey, uid } from "$lib/utils";
import { normalizeSha256Hex } from "$services/blossom";
import {
  KIND_JOB_REQUEST,
  KIND_JOB_REQUEST_PARAM,
  type NostrPoolClient,
  parseFeedbackEvent,
  parseJobRequestEvent,
  parseResultEvent,
} from "$services/nostr-client";
import {
  publishJobCancelEvent,
  publishJobFeedback,
  publishJobResult,
} from "$services/nostr-provider";
import { auth } from "$state/auth.svelte";
import { relays } from "$state/relays.svelte";
import { ui } from "$state/ui.svelte";

export interface SubmitJobInput {
  service: ServiceType;
  prompt: string;
  bidSats: number;
  split: boolean;
  chunks?: number;
  e2ee?: boolean;
  /** Targeted provider secp256k1 pubkey (hex); required for E2EE publishing. */
  providerPubkey?: string | null;
  payloadBytes?: number;
  /** Service-specific parameters serialized as `["param", key, value]` tags. */
  params?: Record<string, string | number | boolean | null | undefined>;
  /** Blossom input blob SHA-256 attached as `["x", <sha256>]`. */
  inputSha256?: string | null;
  /** Convenience aliases accepted from upload/manual hash fields. */
  blossomHash?: string | null;
  sha256?: string | null;
  inputBlossomSha256?: string | null;
}

export interface AutoAcceptRule {
  enabled: boolean;
  services: ServiceType[];
  minBidSats: number;
  modes: Array<"paid" | "free" | "pool">;
  maxPayloadKb: number;
}

class JobsStore {
  jobs = $state<JobRecord[]>(DEMO_JOBS.map((j) => ({ ...j, steps: [...j.steps] })));
  demoMode = $state(true);
  eventsConnected = $state(false);
  eventsStatus = $state<"idle" | "connecting" | "open" | "reconnecting" | "closed">("idle");
  activeFilter = $state<"all" | "active" | "settled" | "failed">("all");
  swarmChunks = $state<
    Record<
      string,
      Array<{
        id: string;
        worker: string;
        status: "pending" | "running" | "verified" | "failed";
        msats: number;
        retries: number;
      }>
    >
  >({
    "demo-job-swarm-01": [
      { id: "chunk-1", worker: "Mac mini M1", status: "verified", msats: 3000, retries: 0 },
      { id: "chunk-2", worker: "Windows i3", status: "verified", msats: 3000, retries: 0 },
      { id: "chunk-3", worker: "Mac mini M1", status: "verified", msats: 3000, retries: 1 },
      { id: "chunk-4", worker: "Windows i3", status: "running", msats: 3000, retries: 0 },
    ],
  });
  autoAccept = $state<AutoAcceptRule>({
    enabled: false,
    services: ["llm-inference"],
    minBidSats: 0,
    modes: ["free", "paid", "pool"],
    maxPayloadKb: 64,
  });
  private stopEvents: (() => void) | null = null;
  private unsubscribeNostr: (() => void) | null = null;
  private nostrClient: NostrPoolClient | null = null;
  /** Once a real request exists, demo fixtures are dropped for good. */
  private liveMode = false;

  private enterLiveMode(): void {
    if (this.liveMode) return;
    this.liveMode = true;
    this.demoMode = false;
    this.jobs = [];
    this.swarmChunks = {};
  }

  /** Resolve a job by local id or by its published NIP-90 event id. */
  private findJob(id: string): JobRecord | undefined {
    return this.jobs.find((j) => j.id === id || j.nostrEventId === id);
  }

  get activeJobs(): JobRecord[] {
    return this.jobs.filter(
      (j) => !["settled", "failed", "refunded", "cancelled"].includes(j.status),
    );
  }

  get claimableTasks(): JobRecord[] {
    return this.jobs.filter((j) => j.status === "submitted" && this.matchesAutoAccept(j));
  }

  get openTasksCount(): number {
    return this.jobs.filter((j) => j.status === "submitted").length;
  }

  matchesAutoAccept(job: JobRecord): boolean {
    const rule = this.autoAccept;
    if (!rule.services.includes(job.service)) return false;
    if (job.bidSats < rule.minBidSats) return false;
    if (job.payloadBytes > rule.maxPayloadKb * 1024) return false;
    return true;
  }

  upsertJob(job: JobRecord): void {
    const idx = this.jobs.findIndex(
      (j) => j.id === job.id || (j.nostrEventId !== undefined && j.nostrEventId === job.id),
    );
    if (idx >= 0) {
      const existing = this.jobs[idx];
      this.jobs = this.jobs.map((j, i) => (i === idx ? mergeJob(j, job) : j));
      if (existing.id !== job.id && !this.swarmChunks[job.id] && this.swarmChunks[existing.id]) {
        this.swarmChunks = {
          ...this.swarmChunks,
          [job.id]: this.swarmChunks[existing.id],
        };
      }
    } else {
      this.jobs = [job, ...this.jobs];
      this.demoMode = false;
    }
  }

  updateJob(
    id: string,
    patch: Partial<JobRecord>,
    step?: { label: string; detail?: string },
  ): void {
    this.jobs = this.jobs.map((job) => {
      if (job.id !== id && job.nostrEventId !== id) return job;
      const steps = step
        ? [...job.steps, { label: step.label, at: Date.now(), detail: step.detail }]
        : job.steps;
      return { ...job, ...patch, steps, updatedAt: Date.now() };
    });
  }

  advanceDemoJob(id: string): void {
    const job = this.jobs.find((j) => j.id === id);
    if (!job) return;
    if (job.status === "submitted") {
      this.updateJob(
        id,
        { status: "claimed", worker: "demo-mac-mini-m1", progress: 0.1 },
        { label: "Claimed by Mac mini M1" },
      );
    } else if (job.status === "claimed" || job.status === "running") {
      const nextProgress = Math.min(1, job.progress + 0.2);
      const chunksVerified = Math.min(job.chunksTotal, Math.round(nextProgress * job.chunksTotal));
      this.updateJob(
        id,
        {
          status: nextProgress >= 1 ? "verifying" : "running",
          progress: nextProgress,
          chunksVerified,
        },
        {
          label:
            nextProgress >= 1
              ? "Stream complete · verifying"
              : `Progress ${Math.round(nextProgress * 100)}%`,
        },
      );
    } else if (job.status === "verifying") {
      this.updateJob(
        id,
        {
          status: "settled",
          progress: 1,
          chunksVerified: job.chunksTotal,
          output: job.output ?? "Output verified and delivered.",
        },
        { label: `Settled · ${job.bidSats} sats` },
      );
    }
  }

  async submitJob(input: SubmitJobInput): Promise<JobRecord> {
    const now = Date.now();
    const jobId = uid("job");
    const payloadBytes = input.payloadBytes ?? new TextEncoder().encode(input.prompt).length;
    const params = normalizeServiceParams(input.service, input.params);
    const splitParam = requestedSplitFromParams(input.service, input.params);
    const splitRequested = input.split || splitParam === true;
    const inputSha256 = normalizeSha256Hex(
      input.inputSha256 ?? input.inputBlossomSha256 ?? input.blossomHash ?? input.sha256 ?? null,
    );
    const initial: JobRecord = {
      id: jobId,
      service: input.service,
      requester: auth.npub ?? "local",
      worker: null,
      bidSats: Math.max(0, Math.round(input.bidSats)),
      status: "submitted",
      split: splitRequested,
      payloadBytes,
      createdAt: now,
      updatedAt: now,
      progress: 0,
      chunksTotal: splitRequested ? Math.max(2, input.chunks ?? 4) : 1,
      chunksVerified: 0,
      prompt: input.prompt,
      steps: [
        {
          label: splitRequested
            ? "Swarm request submitted (kind:5050)"
            : "Request submitted (kind:5000)",
          at: now,
        },
      ],
      e2ee: input.e2ee,
      providerPubkey:
        input.providerPubkey && isValidHexPubkey(input.providerPubkey)
          ? input.providerPubkey.trim().toLowerCase()
          : null,
      params,
      inputSha256,
    };

    // Publish the signed NIP-90 request to the configured write relays when possible.
    const published = await this.publishRequestToRelays(initial, {
      ...input,
      split: splitRequested,
      params,
      inputSha256,
    });
    const job: JobRecord = published
      ? {
          ...initial,
          nostrEventId: published.id,
          updatedAt: Date.now(),
          steps: [
            ...initial.steps,
            {
              label: `Published to ${relays.writeUrls.length} relay(s)`,
              at: Date.now(),
              detail: shortKey(published.id, 8),
            },
          ],
        }
      : input.e2ee
        ? {
            ...initial,
            steps: [
              ...initial.steps,
              {
                label:
                  "NIP-44 E2EE request not published — needs a targeted provider and NIP-07 nip44 signer",
                at: Date.now(),
              },
            ],
          }
        : initial;

    this.enterLiveMode();
    this.jobs = [job, ...this.jobs];
    this.demoMode = false;
    if (splitRequested) {
      this.swarmChunks = {
        ...this.swarmChunks,
        [job.id]: Array.from({ length: job.chunksTotal }, (_, i) => ({
          id: `chunk-${i + 1}`,
          worker: "unassigned",
          status: "pending" as const,
          msats: job.chunksTotal > 0 ? Math.floor((job.bidSats * 1000) / job.chunksTotal) : 0,
          retries: 0,
        })),
      };
      return job;
    }
    const estimatedTokens = Math.max(1, Math.ceil(payloadBytes / 4));
    const budgetMsats = Math.max(1000, job.bidSats * 1000);
    try {
      const receipt = (await auth.api.submitMarketplaceJob({
        job_id: job.id,
        requester_id: job.requester,
        requirements: {
          model: this.defaultModelForService(input.service),
          min_vram_mb: 0,
          max_latency_ms: null,
          max_price_msats_per_1k_tokens: null,
          min_compute_score: null,
        },
        tokens: { input_tokens: 1, max_output_tokens: estimatedTokens },
        max_budget_msats: budgetMsats,
        payment_rail: "Lightning",
        max_wait_ms: 30_000,
        created_at_ms: now,
        now_ms: now,
      })) as {
        assignment?: { job_id?: string; worker_id?: string };
        escrow?: { state?: string };
      };
      const assignedJobId = receipt?.assignment?.job_id ?? job.id;
      const workerId = receipt?.assignment?.worker_id ?? null;
      const finalJob: JobRecord = {
        ...job,
        id: assignedJobId,
        worker: workerId,
        status: "claimed",
        progress: 0.05,
        steps: [
          ...job.steps,
          {
            label: workerId ? `Assigned to ${workerId}` : "Accepted by marketplace",
            at: Date.now(),
          },
        ],
      };
      this.jobs = this.jobs.map((j) => (j.id === job.id ? finalJob : j));
      return finalJob;
    } catch {
      // Backend unavailable or no matching worker/escrow: keep local tracker state.
      return job;
    }
  }

  /**
   * Sign and publish a NIP-90 request (`kind: 5000` / `5050`) to the write relays.
   * Requires a NIP-07 signer. E2EE requests are NIP-44-encrypted to the targeted
   * provider (`p` tag + `x25519` signer pubkey, matching the Rust worker format)
   * and are never published in plaintext; without a provider/signer nothing is
   * published and the job stays a local tracker entry.
   */
  private async publishRequestToRelays(
    job: JobRecord,
    input: SubmitJobInput,
  ): Promise<NostrEventLike | null> {
    if (!this.nostrClient || !auth.permissions.canSign) return null;
    const relayUrls = relays.writeUrls;
    if (relayUrls.length === 0) return null;
    try {
      let inputTagValue = input.prompt;
      const extraTags: string[][] = [];
      const params = normalizeServiceParams(input.service, input.params);
      const inputSha = normalizeSha256Hex(
        input.inputSha256 ?? input.inputBlossomSha256 ?? input.blossomHash ?? input.sha256 ?? null,
      );
      if (input.e2ee) {
        const provider =
          input.providerPubkey && isValidHexPubkey(input.providerPubkey)
            ? input.providerPubkey.trim().toLowerCase()
            : null;
        if (!provider || !auth.canNip44) return null;
        inputTagValue = await auth.nip44Encrypt(provider, input.prompt);
        const signerPubkey = auth.pubkeyHex?.toLowerCase();
        if (!signerPubkey || !isValidHexPubkey(signerPubkey)) return null;
        extraTags.push(["p", provider], ["encrypted", "nip44"], ["x25519", signerPubkey]);
      }
      const tags: string[][] = [
        ["i", inputTagValue, "text"],
        ["service", input.service],
        ["bid", String(Math.max(0, Math.round(job.bidSats * 1000))), "msats"],
        ["output", "text/plain"],
        ...buildParamTags(params),
        ...extraTags,
      ];
      if (job.split) {
        tags.push(["split", "true"], ["chunks", String(job.chunksTotal)]);
      }
      if (inputSha) tags.push(["x", inputSha]);
      const signed = await auth.signEvent({
        kind: job.split ? KIND_JOB_REQUEST_PARAM : KIND_JOB_REQUEST,
        created_at: Math.floor(job.createdAt / 1000),
        tags,
        content: "",
      });
      await this.nostrClient.publish(relayUrls, signed);
      return signed;
    } catch {
      // Signing, encryption or publishing failed: the request still exists locally.
      return null;
    }
  }

  private defaultModelForService(service: ServiceType): string {
    const defaults: Record<string, string> = {
      "llm-inference": "seed",
      "image-gen": "sdxl-turbo",
      embedding: "seed",
      "file-transform": "transform",
      ocr: "tesseract",
      transcribe: "whisper",
      scrape: "scraper",
      "iot-sensor": "esp32-sensor",
      "data-relay": "relay",
      "general-compute": "seed",
    };
    return defaults[service] ?? "seed";
  }

  startMarketplaceEvents(): void {
    this.stopEvents?.();
    this.eventsStatus = "connecting";
    this.stopEvents = auth.api.subscribeMarketplaceEvents(
      (event: MarketplaceEvent) => this.applyMarketplaceEvent(event),
      (state) => {
        this.eventsStatus = state;
        this.eventsConnected = state === "open";
      },
    );
  }

  stopMarketplaceEvents(): void {
    this.stopEvents?.();
    this.stopEvents = null;
    this.eventsConnected = false;
    this.eventsStatus = "idle";
  }

  applyMarketplaceEvent(event: MarketplaceEvent): void {
    const p = event.payload;
    const type = event.type || String(p.type ?? "");
    const at = Number(p.timestamp_ms ?? event.at);
    if (type === "worker_updated") {
      return;
    }
    if (type === "job_updated") {
      const action = String(p.action ?? "updated");
      const assignment = (p.assignment ?? {}) as Record<string, unknown>;
      const escrow = (p.escrow ?? {}) as Record<string, unknown>;
      const swarm = (p.swarm_job ?? null) as Record<string, unknown> | null;
      const parent = (swarm?.parent ?? {}) as Record<string, unknown>;
      const jobId = String(p.job_id ?? assignment.job_id ?? parent.job_id ?? "");
      if (!jobId) return;
      const mappedStatus: Record<string, JobRecord["status"]> = {
        submitted: "claimed",
        assigned: "claimed",
        completed: "settled",
        failed: "failed",
        cancelled: "refunded",
        expired: "refunded",
        updated: "running",
      };
      const nextStatus = mappedStatus[action] ?? "running";
      const workerId = assignment.worker_id ? String(assignment.worker_id) : null;
      const existing = this.findJob(jobId);
      if (!existing) this.enterLiveMode();
      if (swarm && Array.isArray(swarm.chunks)) {
        const chunks = (swarm.chunks as Array<Record<string, unknown>>).map((chunk, index) => {
          const rentals = (chunk.submissions as Array<Record<string, unknown>> | undefined) ?? [];
          const lastWorker =
            rentals.length > 0 ? String(rentals[rentals.length - 1].worker_id ?? "") : "";
          const rawStatus = String(chunk.status ?? "Pending").toLowerCase();
          const status: "pending" | "running" | "verified" | "failed" =
            rawStatus === "verified"
              ? "verified"
              : rawStatus === "timedout" || rawStatus === "failed"
                ? "failed"
                : rawStatus === "claimed" || rawStatus === "submitted"
                  ? "running"
                  : "pending";
          return {
            id: `chunk-${index + 1}`,
            worker: String(chunk.assigned_worker ?? lastWorker ?? "unassigned") || "unassigned",
            status,
            msats: Number(chunk.payout_msats ?? 0),
            retries: Number(chunk.attempts ?? 0),
          };
        });
        this.swarmChunks = { ...this.swarmChunks, [jobId]: chunks };
      }
      const totalChunks = Number(parent.chunk_count ?? existing?.chunksTotal ?? 1);
      if (existing) {
        this.updateJob(
          jobId,
          {
            status: action === "submitted" ? "claimed" : nextStatus,
            worker: workerId ?? existing.worker,
            progress: action === "completed" ? 1 : existing.progress,
            chunksTotal: totalChunks,
            receiptRef:
              escrow.settlement_ref !== undefined && escrow.settlement_ref !== null
                ? String(escrow.settlement_ref)
                : existing.receiptRef,
          },
          {
            label: `SSE job_updated · ${action}`,
            detail: workerId ? `worker ${workerId}` : undefined,
          },
        );
      } else {
        const locked = Number(escrow.locked_msats ?? 0);
        this.jobs = [
          {
            id: jobId,
            service: String(parent.service ?? assignment.service ?? "general-compute"),
            requester: String(parent.requester_id ?? escrow.requester_id ?? "unknown"),
            worker: workerId,
            bidSats: Math.round(locked / 1000),
            status: action === "submitted" ? "claimed" : nextStatus,
            split: Boolean(parent.split ?? swarm),
            payloadBytes: Number(parent.payload_bytes ?? 0),
            createdAt: Number(parent.created_at_ms ?? at),
            updatedAt: at,
            progress: action === "completed" ? 1 : 0,
            chunksTotal: totalChunks,
            chunksVerified: 0,
            steps: [{ label: `SSE job_updated · ${action}`, at }],
          },
          ...this.jobs,
        ];
      }
      return;
    }
    if (type === "chunk_progress") {
      const jobId = String(p.job_id ?? "");
      if (!jobId) return;
      const index = Number(p.chunk_index ?? 0);
      const total = Math.max(1, Number(p.total_chunks ?? this.swarmChunks[jobId]?.length ?? 1));
      const verified = Math.max(0, Number(p.verified_chunks ?? 0));
      const workerId = p.worker_id ? String(p.worker_id) : undefined;
      const current =
        this.swarmChunks[jobId] ??
        Array.from({ length: total }, (_, i) => ({
          id: `chunk-${i + 1}`,
          worker: "unassigned",
          status: "pending" as const,
          msats: 0,
          retries: 0,
        }));
      const normalized =
        current.length === total
          ? current
          : Array.from(
              { length: total },
              (_, i) =>
                current[i] ?? {
                  id: `chunk-${i + 1}`,
                  worker: "unassigned",
                  status: "pending" as const,
                  msats: 0,
                  retries: 0,
                },
            );
      const updatedChunks = normalized.map((chunk, i) =>
        i === index
          ? {
              ...chunk,
              status: (p.chunk_verified ? "verified" : "running") as typeof chunk.status,
              worker: workerId ?? chunk.worker,
            }
          : chunk,
      );
      this.swarmChunks = { ...this.swarmChunks, [jobId]: updatedChunks };
      const existing = this.findJob(jobId);
      if (existing) {
        this.updateJob(
          jobId,
          {
            status: p.job_complete ? "verifying" : "running",
            chunksTotal: total,
            chunksVerified: verified,
            progress: Math.min(1, verified / total),
          },
          { label: `Chunk ${index + 1}/${total} ${p.chunk_verified ? "verified" : "submitted"}` },
        );
      }
      return;
    }
    if (type === "settlement_recorded") {
      const record = (p.record ?? {}) as Record<string, unknown>;
      const split = (p.split_settlement ?? {}) as Record<string, unknown>;
      const jobId = String(record.job_id ?? split.job_id ?? "");
      if (!jobId) return;
      const settled = Number(record.settled_msats ?? split.distributed_msats ?? 0);
      const ref = String(record.proof_reference ?? split.settlement_ref ?? "");
      const existing = this.findJob(jobId);
      if (existing) {
        this.updateJob(
          jobId,
          { status: "settled", progress: 1, receiptRef: ref || existing.receiptRef },
          { label: `Settlement recorded · ${settled} msats` },
        );
      }
    }
  }

  subscribeNostr(client: NostrPoolClient, relayUrls: string[]): void {
    this.unsubscribeNostr?.();
    this.nostrClient = client;
    if (relayUrls.length === 0) return;
    this.unsubscribeNostr = client.subscribe(
      [{ kinds: [5000, 5050, 6000, 6050, 7000], limit: 100 }],
      {
        relays: relayUrls,
        onEvent: (event) => {
          if (event.kind === 5000 || event.kind === 5050) {
            const parsed = parseJobRequestEvent(event);
            if (parsed) {
              this.enterLiveMode();
              this.upsertJob(parsed);
              ui.toast("New claimable task", {
                tone: "info",
                description: `${parsed.service} · ${parsed.bidSats} sats`,
                dedupeKey: `task-${parsed.id}`,
              });
            }
          } else if (event.kind === 7000) {
            const feedback = parseFeedbackEvent(event);
            if (feedback && this.findJob(feedback.jobId)) {
              const existing = this.findJob(feedback.jobId);
              this.updateJob(
                feedback.jobId,
                {
                  status: feedback.status,
                  // Workers rarely report a numeric progress; never regress it to 0.
                  progress: feedback.progress > 0 ? feedback.progress : (existing?.progress ?? 0),
                  output:
                    feedback.content && feedback.content.length > (existing?.output?.length ?? 0)
                      ? feedback.content
                      : existing?.output,
                },
                {
                  label: feedback.encrypted
                    ? `Encrypted feedback: ${feedback.status}`
                    : (feedback.message || `Feedback: ${feedback.status}`).slice(0, 120),
                },
              );
              if (feedback.encrypted && feedback.ciphertext) {
                void auth
                  .nip44Decrypt(event.pubkey, feedback.ciphertext)
                  .then((plain) => {
                    const current = this.findJob(feedback.jobId);
                    if (!current) return;
                    this.updateJob(
                      feedback.jobId,
                      {
                        output:
                          plain.length > (current.output?.length ?? 0) ? plain : current.output,
                      },
                      { label: "Encrypted feedback decrypted" },
                    );
                  })
                  .catch(() => {
                    this.updateJob(
                      feedback.jobId,
                      {},
                      { label: "Encrypted feedback undecryptable" },
                    );
                  });
              }
            }
          } else {
            const result = parseResultEvent(event);
            if (result && this.findJob(result.jobId)) {
              const existing = this.findJob(result.jobId);
              this.updateJob(
                result.jobId,
                {
                  status: result.status,
                  output: result.encrypted
                    ? (existing?.output ??
                      "[NIP-44 encrypted result — decrypt in your NIP-07 wallet]")
                    : result.output,
                  progress: 1,
                  artifact: result.artifact ?? existing?.artifact ?? null,
                  outputSha256: result.outputSha256 ?? existing?.outputSha256 ?? null,
                  outputMime: result.mimeType ?? existing?.outputMime ?? null,
                },
                { label: result.encrypted ? "Encrypted result received" : "Result received" },
              );
              if (result.encrypted && result.ciphertext) {
                void auth
                  .nip44Decrypt(event.pubkey, result.ciphertext)
                  .then((plain) => {
                    this.updateJob(
                      result.jobId,
                      { output: plain },
                      { label: "Encrypted result decrypted" },
                    );
                  })
                  .catch(() => {
                    // Keep the opaque placeholder; the signer could not decrypt it.
                  });
              }
            }
          }
        },
      },
    );
  }

  /**
   * Provider action: claim an open task by signing and publishing `kind:7000`
   * feedback (`status=processing`) to configured write relays.
   */
  async claimTask(jobId: string): Promise<boolean> {
    const job = this.findJob(jobId);
    if (!job) throw new Error("Task not found.");
    if (!auth.permissions.canSign) {
      throw new Error("Sign in with Extension, Remote/QR, or Local Key to claim tasks.");
    }
    const targetRelays = relays.writeUrls.length > 0 ? relays.writeUrls : relays.readUrls;
    const eventId = job.nostrEventId ?? job.id;
    await publishJobFeedback({
      feedback: {
        jobId: eventId,
        requesterPubkey: job.requester,
        status: "processing",
        progress: 0.1,
        message: "Claimed by provider via dashboard",
      },
      relays: targetRelays,
      signEvent: (event) => auth.signEvent(event),
    });
    this.updateJob(
      jobId,
      {
        status: "claimed",
        worker: auth.pubkeyHex ?? job.worker,
        progress: Math.max(job.progress, 0.1),
      },
      { label: "Claimed & published kind:7000" },
    );
    return true;
  }

  /**
   * Provider action: publish a `kind:6000` / `6050` result event (NIP-44
   * encrypted automatically for E2EE jobs) and notify the local API if online.
   */
  async submitTaskResult(jobId: string, output: string): Promise<boolean> {
    const job = this.findJob(jobId);
    if (!job) throw new Error("Task not found.");
    const trimmed = output.trim();
    if (!trimmed) throw new Error("Result output cannot be empty.");
    if (!auth.permissions.canSign) {
      throw new Error("Sign in with Extension, Remote/QR, or Local Key to publish results.");
    }
    const targetRelays = relays.writeUrls.length > 0 ? relays.writeUrls : relays.readUrls;
    await publishJobResult({
      job,
      output: trimmed,
      relays: targetRelays,
      signEvent: (event) => auth.signEvent(event),
      nip44Encrypt: auth.canNip44
        ? (peerPubkey, plaintext) => auth.nip44Encrypt(peerPubkey, plaintext)
        : undefined,
    });
    // Best-effort local marketplace completion when node endpoint is online.
    await auth.api
      .completeMarketplaceJob(jobId, {
        worker_id: auth.pubkeyHex ?? job.worker ?? "provider",
        output: trimmed,
      })
      .catch(() => undefined);
    this.updateJob(
      jobId,
      { status: "verified", output: trimmed, progress: 1, worker: auth.pubkeyHex ?? job.worker },
      {
        label: job.e2ee
          ? "Published encrypted result (kind:6000/6050)"
          : "Published result (kind:6000/6050)",
      },
    );
    return true;
  }

  /**
   * Provider action: publish a `kind:7000` failure feedback event and notify
   * the local marketplace API if available.
   */
  async failTask(jobId: string, reason: string): Promise<boolean> {
    const job = this.findJob(jobId);
    if (!job) throw new Error("Task not found.");
    if (!auth.permissions.canSign) {
      throw new Error("Sign in with Extension, Remote/QR, or Local Key to report failures.");
    }
    const message = reason.trim() || "Task failed by provider.";
    const targetRelays = relays.writeUrls.length > 0 ? relays.writeUrls : relays.readUrls;
    await publishJobFeedback({
      feedback: {
        jobId: job.nostrEventId ?? job.id,
        requesterPubkey: job.requester,
        status: "error",
        message,
      },
      relays: targetRelays,
      signEvent: (event) => auth.signEvent(event),
    });
    await auth.api
      .failMarketplaceJob(jobId, {
        worker_id: auth.pubkeyHex ?? job.worker ?? "provider",
        reason: message,
      })
      .catch(() => undefined);
    this.updateJob(jobId, { status: "failed", error: message }, { label: `Failed: ${message}` });
    return true;
  }

  /**
   * Requester action: broadcast a NIP-09 `kind:5` cancellation event for a
   * relay-published job (returns true if published).
   */
  async cancelRelayJob(jobId: string, reason = "Cancelled by requester"): Promise<boolean> {
    const job = this.findJob(jobId);
    const eventId = job?.nostrEventId;
    if (!job || !eventId || !auth.permissions.canSign) return false;
    const targetRelays = relays.writeUrls.length > 0 ? relays.writeUrls : relays.readUrls;
    if (targetRelays.length === 0) return false;
    await publishJobCancelEvent({
      eventId,
      reason,
      relays: targetRelays,
      signEvent: (event) => auth.signEvent(event),
    });
    this.updateJob(jobId, { status: "cancelled" }, { label: "Broadcast kind:5 cancel event" });
    return true;
  }

  unsubscribeNostrEvents(): void {
    this.unsubscribeNostr?.();
    this.unsubscribeNostr = null;
  }

  setAutoAccept(rule: Partial<AutoAcceptRule>): void {
    this.autoAccept = { ...this.autoAccept, ...rule };
  }
}

function mergeJob(existing: JobRecord, incoming: JobRecord): JobRecord {
  const steps = [...existing.steps];
  for (const step of incoming.steps) {
    if (!steps.some((s) => s.label === step.label && s.at === step.at)) steps.push(step);
  }
  return {
    ...existing,
    ...incoming,
    // A relay event id never replaces the locally tracked job id.
    id: existing.id,
    nostrEventId:
      existing.nostrEventId ?? (incoming.id !== existing.id ? incoming.id : incoming.nostrEventId),
    steps,
  };
}

export const jobs = new JobsStore();
