<script lang="ts">
  import {
    CircleDollarSign,
    CircleExclamationPoint,
    Clock,
    Download,
    ExternalLink,
    Layers,
    Lock,
    Play,
    Receipt,
    Wallet,
  } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import CodeBlock from "$components/CodeBlock.svelte";
  import CopyField from "$components/CopyField.svelte";
  import Drawer from "$components/Drawer.svelte";
  import { router } from "$lib/router.svelte";
  import type { JobRecord } from "$lib/types";
  import {
    cn,
    downloadText,
    formatAgo,
    formatBytes,
    formatMsats,
    formatNumber,
    formatTime,
    shortKey,
  } from "$lib/utils";
  import { auth } from "$state/auth.svelte";
  import { jobs } from "$state/jobs.svelte";
  import { ui } from "$state/ui.svelte";
  import ArtifactPreview from "./ArtifactPreview.svelte";
  import {
    chunkStatusTone,
    feedbackSteps,
    isTerminalStatus,
    jobModeLabel,
    jobModeTone,
    jobStatusLabel,
    jobStatusTone,
    serviceLabel,
  } from "./tasks-helpers";

  let {
    open = $bindable(false),
    job = null,
  }: {
    open?: boolean;
    job?: JobRecord | null;
  } = $props();

  const chunks = $derived(job ? (jobs.swarmChunks[job.id] ?? []) : []);
  const hasChunks = $derived(job ? job.split || chunks.length > 0 : false);
  const chunksVerified = $derived(
    job ? (chunks.length > 0 ? chunks.filter((chunk) => chunk.status === "verified").length : job.chunksVerified) : 0,
  );
  const chunksTotal = $derived(job ? (chunks.length > 0 ? chunks.length : job.chunksTotal) : 0);
  const steps = $derived(job ? job.steps : []);
  const feedback = $derived(job ? feedbackSteps(job) : []);
  const canSimulate = $derived(job ? !isTerminalStatus(job.status) : false);
  const progressPct = $derived(job ? Math.max(0, Math.min(100, Math.round(job.progress * 100))) : 0);
  const receiptIsUrl = $derived(job?.receiptRef ? /^https?:\/\//i.test(job.receiptRef) : false);
  // Demo fixtures can be advanced offline; real jobs only expose real API actions.
  const isDemoJob = $derived(Boolean(job && (jobs.demoMode || job.id.startsWith("demo-"))));
  const canCancelReal = $derived(
    Boolean(job) && !isDemoJob && !isTerminalStatus(job?.status ?? "submitted"),
  );
  let cancelBusy = $state(false);
  let confirmCancel = $state(false);
  let providerBusy = $state(false);
  let resultOutput = $state("");
  let failReason = $state("");
  let showProviderPanel = $state(false);

  function progressColor(status: JobRecord["status"]): string {
    if (status === "failed") return "var(--err)";
    if (status === "refunded" || status === "cancelled") return "var(--warn)";
    if (status === "settled" || status === "verified") return "var(--ok)";
    return "var(--accent)";
  }

  function simulate(): void {
    if (!job) return;
    jobs.advanceDemoJob(job.id);
    // Advance one Swarm chunk per tap for local/demo split jobs so the
    // chunk board stays in sync with advanceDemoJob's progress steps.
    const current = jobs.swarmChunks[job.id];
    if (job.split && current && current.length > 0) {
      const idx = current.findIndex((chunk) => chunk.status === "pending" || chunk.status === "running");
      if (idx >= 0) {
        const chunk = current[idx];
        const nextChunk =
          chunk.status === "pending"
            ? {
                ...chunk,
                status: "running" as const,
                worker: chunk.worker === "unassigned" ? "demo-worker" : chunk.worker,
              }
            : { ...chunk, status: "verified" as const };
        const next = current.map((entry, i) => (i === idx ? nextChunk : entry));
        jobs.swarmChunks = { ...jobs.swarmChunks, [job.id]: next };
        const verified = next.filter((entry) => entry.status === "verified").length;
        jobs.updateJob(job.id, {
          chunksVerified: verified,
          progress: next.length > 0 ? verified / next.length : 0,
        });
      }
    }
    ui.toast("Progress simulated", {
      tone: "info",
      description: `Job ${shortKey(job.id, 8)} advanced`,
      dedupeKey: `job-sim-${job.id}`,
    });
  }

  function simulateFailure(): void {
    if (!job) return;
    jobs.updateJob(
      job.id,
      { status: "failed", error: "Simulated worker failure (offline demo)." },
      { label: "Job failed · simulated" },
    );
    ui.toast("Failure simulated", {
      tone: "warning",
      description: `Job ${shortKey(job.id, 8)} marked failed`,
      dedupeKey: `job-fail-${job.id}`,
    });
  }

  /** Cancel an active job via marketplace API and/or NIP-09 `kind:5` relay event. */
  async function cancelRealJob(): Promise<void> {
    if (!job || cancelBusy) return;
    if (!confirmCancel) {
      confirmCancel = true;
      return;
    }
    cancelBusy = true;
    try {
      let apiOk = false;
      let nostrOk = false;
      try {
        await auth.api.cancelMarketplaceJob(job.id);
        apiOk = true;
      } catch (err) {
        if (!job.nostrEventId || !auth.permissions.canSign) throw err;
      }
      if (job.nostrEventId && auth.permissions.canSign) {
        nostrOk = await jobs.cancelRelayJob(job.id).catch(() => false);
      }
      if (!apiOk && !nostrOk) {
        throw new Error("Could not cancel job on API or Nostr relays.");
      }
      jobs.updateJob(
        job.id,
        { status: apiOk ? "refunded" : "cancelled", progress: 0 },
        {
          label:
            apiOk && nostrOk
              ? "Cancelled · API refunded & kind:5 broadcast"
              : apiOk
                ? "Cancelled · escrow refunded by marketplace API"
                : "Cancelled · kind:5 broadcast to relays",
        },
      );
      ui.toast("Job cancelled", {
        tone: "success",
        description: nostrOk ? "NIP-09 kind:5 event broadcast." : "Escrow refunded by the marketplace API.",
        dedupeKey: "job-cancel",
      });
    } catch (error) {
      ui.toast("Cancel failed", {
        tone: "error",
        description: error instanceof Error ? error.message : "Unknown error",
        dedupeKey: "job-cancel-error",
      });
    } finally {
      cancelBusy = false;
      confirmCancel = false;
    }
  }

  async function claimAsProvider(): Promise<void> {
    if (!job || providerBusy) return;
    if (!auth.permissions.canSign) {
      ui.authDialogOpen = true;
      return;
    }
    providerBusy = true;
    try {
      await jobs.claimTask(job.id);
      showProviderPanel = true;
      ui.toast("Claimed task (kind:7000)", { tone: "success" });
    } catch (error) {
      ui.toast("Claim failed", {
        tone: "error",
        description: error instanceof Error ? error.message : "Unknown error",
      });
    } finally {
      providerBusy = false;
    }
  }

  async function publishResultAsProvider(): Promise<void> {
    if (!job || providerBusy || !resultOutput.trim()) return;
    providerBusy = true;
    try {
      await jobs.submitTaskResult(job.id, resultOutput);
      resultOutput = "";
      showProviderPanel = false;
      ui.toast("Result published", {
        tone: "success",
        description: job.e2ee ? "Encrypted NIP-44 result sent." : "kind:6000/6050 published to relays.",
      });
    } catch (error) {
      ui.toast("Result publish failed", {
        tone: "error",
        description: error instanceof Error ? error.message : "Unknown error",
      });
    } finally {
      providerBusy = false;
    }
  }

  async function failAsProvider(): Promise<void> {
    if (!job || providerBusy) return;
    providerBusy = true;
    try {
      await jobs.failTask(job.id, failReason || "Worker reported failure.");
      failReason = "";
      showProviderPanel = false;
      ui.toast("Failure published (kind:7000)", { tone: "warning" });
    } catch (error) {
      ui.toast("Fail report failed", {
        tone: "error",
        description: error instanceof Error ? error.message : "Unknown error",
      });
    } finally {
      providerBusy = false;
    }
  }

  function refundJob(): void {
    if (!job) return;
    jobs.updateJob(
      job.id,
      { status: "refunded", progress: 0 },
      { label: `Refunded · ${job.bidSats} sats` },
    );
    ui.toast("Refund simulated", {
      tone: "info",
      description: `${formatNumber(job.bidSats)} sats returned to requester`,
      dedupeKey: `job-refund-${job.id}`,
    });
  }

  function downloadOutput(): void {
    if (!job?.output) return;
    downloadText(`${job.id}-output.txt`, job.output);
    ui.toast("Output downloaded", { tone: "success", description: `${job.id}-output.txt`, dedupeKey: "job-download" });
  }
</script>

<Drawer
  bind:open
  title={job ? `Job ${shortKey(job.id, 10)}` : "Job details"}
  description={job ? `${serviceLabel(job.service)} · ${jobModeLabel(job)}` : ""}
  width="max-w-xl"
>
  {#snippet footer()}
    {#if job}
      <div class="mr-auto flex min-w-0 flex-col gap-0.5">
        {#if isDemoJob && canSimulate}
          <span class="text-[10.5px] text-muted-2">Demo fixtures can be advanced offline.</span>
        {:else if canCancelReal}
          <span class="text-[10.5px] text-muted-2">
            {confirmCancel ? "Click again to confirm the refund." : "Cancel asks the API to refund escrow."}
          </span>
        {:else}
          <span class="text-[10.5px] text-muted-2">Job reached a terminal state.</span>
        {/if}
      </div>
      <Button variant="outline" icon={Wallet} onclick={() => router.navigate("/wallet")}>Wallet</Button>
      {#if isDemoJob && canSimulate}
        <Button variant="ghost" size="sm" icon={CircleExclamationPoint} onclick={simulateFailure}>
          Simulate failure
        </Button>
        <Button variant="primary" icon={Play} onclick={simulate}>Simulate progress</Button>
      {:else if canCancelReal}
        <Button
          variant="outline"
          size="sm"
          loading={providerBusy}
          onclick={() => (showProviderPanel = !showProviderPanel)}
        >
          {showProviderPanel ? "Hide provider" : "Respond"}
        </Button>
        <Button
          variant={confirmCancel ? "primary" : "outline"}
          icon={CircleDollarSign}
          loading={cancelBusy}
          onclick={() => void cancelRealJob()}
        >
          {confirmCancel ? "Confirm cancel & refund" : "Cancel & refund"}
        </Button>
      {:else if isDemoJob && job.status === "failed"}
        <Button variant="outline" icon={CircleDollarSign} onclick={refundJob}>Simulate refund</Button>
      {/if}
    {/if}
  {/snippet}

  {#if job}
    <div class="space-y-5">
      <div class="flex flex-wrap items-center gap-1.5">
        <Badge tone={jobStatusTone(job.status)}>{jobStatusLabel(job.status)}</Badge>
        <Badge>{serviceLabel(job.service)}</Badge>
        <Badge tone={jobModeTone(job)}>
          {#if job.split}
            <Layers class="size-3" />
          {/if}
          {jobModeLabel(job)}
        </Badge>
        {#if job.e2ee}
          <Badge tone="accent">
            <Lock class="size-3" />
            NIP-44 E2EE
          </Badge>
        {/if}
      </div>

      {#if job.status === "failed" || job.error}
        <div class="flex items-start gap-2.5 rounded-[var(--radius-widget)] border border-[var(--err-border)] bg-err-soft px-3.5 py-2.5 text-[11.5px] leading-relaxed text-[var(--err)]">
          <CircleExclamationPoint class="mt-0.5 size-4 shrink-0" />
          <div>
            <span class="font-semibold">Job failed.</span>
            {job.error ?? "The worker did not return a verified result."}
            {#if job.bidSats > 0}
              The {formatNumber(job.bidSats)} sat escrow bid is eligible for refund.
            {/if}
          </div>
        </div>
      {:else if job.status === "refunded"}
        <div class="rounded-[var(--radius-widget)] border border-[var(--warn-border)] bg-warn-soft px-3.5 py-2.5 text-[11.5px] leading-relaxed text-[var(--warn)]">
          <span class="font-semibold">Bid refunded.</span>
          {job.bidSats > 0 ? `${formatNumber(job.bidSats)} sats were returned to the requester.` : "No payment was taken."}
          No output was delivered.
        </div>
      {:else if job.status === "cancelled"}
        <div class="rounded-[var(--radius-widget)] border border-line bg-surface px-3.5 py-2.5 text-[11.5px] leading-relaxed text-muted">
          This job was cancelled before settlement.
        </div>
      {/if}

      <div>
        <div class="mb-1.5 flex items-baseline justify-between gap-2">
          <span class="text-[11px] font-semibold text-fg">Progress</span>
          <span class="font-mono text-[11px] text-muted tabular">{progressPct}%</span>
        </div>
        <div class="h-2 w-full overflow-hidden rounded-full bg-surface-2" aria-hidden="true">
          <div
            class="h-full rounded-full transition-all"
            style:width={`${progressPct}%`}
            style:background={progressColor(job.status)}
          ></div>
        </div>
        {#if hasChunks}
          <p class="mt-1.5 text-[10.5px] text-muted-2">
            {chunksVerified}/{chunksTotal} chunks verified{job.split ? " · split payout settles per chunk" : ""}
          </p>
        {/if}
      </div>

      <div class="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
        <div class="rounded-[var(--radius-widget-sm)] border border-line bg-surface p-2.5">
          <div class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Bid</div>
          <div class="mt-0.5 font-mono text-[11.5px] font-semibold text-fg tabular">
            {job.bidSats === 0 ? "0 sats (free)" : `${formatNumber(job.bidSats)} sats`}
          </div>
        </div>
        <div class="rounded-[var(--radius-widget-sm)] border border-line bg-surface p-2.5">
          <div class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Payload</div>
          <div class="mt-0.5 font-mono text-[11.5px] text-toned tabular">{formatBytes(job.payloadBytes)}</div>
        </div>
        <div class="rounded-[var(--radius-widget-sm)] border border-line bg-surface p-2.5">
          <div class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Worker</div>
          <div class="mt-0.5 truncate font-mono text-[11px] text-toned" title={job.worker ?? "Unassigned"}>
            {job.worker ? shortKey(job.worker, 8) : "Unassigned"}
          </div>
        </div>
        <div class="rounded-[var(--radius-widget-sm)] border border-line bg-surface p-2.5">
          <div class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Requester</div>
          <div class="mt-0.5 truncate font-mono text-[11px] text-toned" title={job.requester}>
            {shortKey(job.requester, 8)}
          </div>
        </div>
        <div class="rounded-[var(--radius-widget-sm)] border border-line bg-surface p-2.5">
          <div class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Created</div>
          <div class="mt-0.5 inline-flex items-center gap-1 text-[11px] text-toned">
            <Clock class="size-3" />
            {formatAgo(job.createdAt)}
          </div>
        </div>
        <div class="rounded-[var(--radius-widget-sm)] border border-line bg-surface p-2.5">
          <div class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Updated</div>
          <div class="mt-0.5 inline-flex items-center gap-1 text-[11px] text-toned">
            <Clock class="size-3" />
            {formatAgo(job.updatedAt)}
          </div>
        </div>
      </div>

      {#if hasChunks}
        <div class="space-y-2.5">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <h3 class="flex items-center gap-1.5 text-xs font-semibold text-fg">
              <Layers class="size-3.5 text-accent" />
              Swarm chunk progress
            </h3>
            <Badge tone={chunksTotal > 0 && chunksVerified >= chunksTotal ? "ok" : "info"}>
              {chunksVerified}/{chunksTotal} verified
            </Badge>
          </div>
          {#if chunks.length > 0}
            <div class="space-y-2">
              {#each chunks as chunk (chunk.id)}
                <div class="rounded-[var(--radius-widget-sm)] border border-line bg-surface p-2.5">
                  <div class="flex flex-wrap items-center justify-between gap-2">
                    <div class="flex flex-wrap items-center gap-1.5">
                      <span class="font-mono text-[11px] font-semibold text-fg">{chunk.id}</span>
                      <Badge tone={chunkStatusTone(chunk.status)}>{chunk.status}</Badge>
                    </div>
                    <span class="font-mono text-[10.5px] text-toned tabular">{formatMsats(chunk.msats)}</span>
                  </div>
                  <div class="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-[10.5px] text-muted">
                    <span>worker: <span class="font-medium text-toned">{chunk.worker}</span></span>
                    {#if chunk.retries > 0}
                      <span class="text-[var(--warn)]">retries: {chunk.retries}</span>
                    {/if}
                  </div>
                </div>
              {/each}
            </div>
          {:else}
            <p class="rounded-[var(--radius-widget-sm)] border border-dashed border-line px-3 py-4 text-center text-[11px] text-muted-2">
              Chunk assignments have not been reported yet — {chunksVerified}/{chunksTotal} verified.
            </p>
          {/if}
        </div>
      {/if}

      <div class="space-y-2">
        <h3 class="text-xs font-semibold text-fg">kind:7000 feedback log</h3>
        {#if feedback.length > 0}
          <div class="space-y-2">
            {#each feedback as step, index (index)}
              <div class="flex items-start gap-2 rounded-[var(--radius-widget-sm)] border border-line bg-surface px-2.5 py-2">
                <Badge tone="muted" class="font-mono">kind:7000</Badge>
                <div class="min-w-0 flex-1">
                  <div class="text-[11px] text-toned">{step.label}</div>
                  {#if step.detail}
                    <div class="mt-0.5 text-[10.5px] text-muted-2">{step.detail}</div>
                  {/if}
                </div>
                <span class="shrink-0 font-mono text-[10px] text-muted-2">{formatTime(step.at)}</span>
              </div>
            {/each}
          </div>
        {:else}
          <p class="text-[11px] text-muted-2">No feedback events yet.</p>
        {/if}
      </div>

      <div class="space-y-2">
        <h3 class="text-xs font-semibold text-fg">Status timeline</h3>
        <ol class="ml-1 space-y-3 border-l border-line pl-4">
          {#each steps as step, index (index)}
            <li class="relative">
              <span
                class={cn(
                  "absolute -left-[21px] top-1 size-2 rounded-full border-2 border-panel",
                  index === steps.length - 1 ? "bg-accent" : "bg-surface-3",
                )}
              ></span>
              <div class="flex flex-wrap items-center justify-between gap-2">
                <span class="text-[11.5px] font-medium text-fg">{step.label}</span>
                <span class="font-mono text-[10px] text-muted-2">{formatTime(step.at)}</span>
              </div>
              {#if step.detail}
                <p class="mt-0.5 text-[10.5px] text-muted">{step.detail}</p>
              {/if}
            </li>
          {/each}
        </ol>
      </div>

      {#if job.artifact}
        <ArtifactPreview
          artifact={job.artifact}
          service={job.service}
          filenamePrefix={job.id}
        />
      {/if}

      <div class="space-y-2">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h3 class="text-xs font-semibold text-fg">Output</h3>
          {#if job.output}
            <Button variant="outline" size="sm" icon={Download} onclick={downloadOutput}>Download</Button>
          {/if}
        </div>
        {#if job.output}
          <CodeBlock code={job.output} language="output" filename={`${job.id}.txt`} maxHeight="220px" copyable={true} />
        {:else if job.artifact}
          <p class="text-[10.5px] text-muted-2">
            Output is delivered as a verified Blossom artifact above.
          </p>
        {:else}
          <p class="rounded-[var(--radius-widget-sm)] border border-dashed border-line px-3 py-4 text-center text-[11px] text-muted-2">
            {job.status === "failed" || job.status === "refunded" || job.status === "cancelled"
              ? "No output was produced for this job."
              : "Output will appear here after the worker result passes verification."}
          </p>
        {/if}
      </div>

      <div class="space-y-2">
        <h3 class="flex items-center gap-1.5 text-xs font-semibold text-fg">
          <Receipt class="size-3.5 text-accent-2" />
          Receipt / invoice
        </h3>
        {#if job.receiptRef}
          {#if receiptIsUrl}
            <a
              href={job.receiptRef}
              target="_blank"
              rel="noopener noreferrer"
              class="inline-flex max-w-full items-center gap-1.5 break-all rounded-[var(--radius-widget-sm)] border border-line bg-surface px-2.5 py-2 font-mono text-[11px] text-accent hover:border-[var(--border-bright)]"
            >
              <ExternalLink class="size-3.5 shrink-0" />
              {job.receiptRef}
            </a>
          {:else}
            <CopyField value={job.receiptRef} label="Settlement receipt reference" />
          {/if}
        {:else}
          <p class="text-[11px] text-muted-2">
            {job.status === "settled" ? "Settled without an external receipt reference." : "Receipt appears after settlement."}
          </p>
        {/if}
        {#if job.split && chunks.length > 0}
          <p class="text-[10.5px] text-muted-2">
            Split payout: {chunks.filter((chunk) => chunk.status === "verified").length} verified chunks ·
            {formatMsats(chunks.filter((chunk) => chunk.status === "verified").reduce((sum, chunk) => sum + chunk.msats, 0))}
            released.
          </p>
        {/if}
      </div>

      {#if showProviderPanel && canCancelReal}
        <div class="space-y-3 rounded-[var(--radius-widget)] border border-[var(--accent-border)] bg-accent-soft/40 p-3.5">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <h3 class="text-xs font-semibold text-fg">Provider response</h3>
            {#if job.status === "submitted"}
              <Button variant="outline" size="sm" loading={providerBusy} onclick={() => void claimAsProvider()}>
                Claim (kind:7000)
              </Button>
            {/if}
          </div>
          <label class="block">
            <span class="mb-1 block text-[11px] font-medium text-muted">
              Result output {job.e2ee ? "(encrypted via NIP-44)" : "(kind:6000/6050)"}
            </span>
            <textarea
              class="input min-h-[84px] resize-y font-mono text-xs"
              placeholder="Paste or type the completed job output…"
              bind:value={resultOutput}
            ></textarea>
          </label>
          <div class="flex flex-wrap items-center justify-end gap-2">
            <input
              class="input h-8 min-w-0 flex-1 text-xs"
              placeholder="Optional failure reason…"
              bind:value={failReason}
              aria-label="Failure reason"
            />
            <Button
              variant="ghost"
              size="sm"
              loading={providerBusy}
              onclick={() => void failAsProvider()}
            >
              Report failed
            </Button>
            <Button
              variant="primary"
              size="sm"
              disabled={!resultOutput.trim()}
              loading={providerBusy}
              onclick={() => void publishResultAsProvider()}
            >
              Publish result
            </Button>
          </div>
        </div>
      {/if}
    </div>
  {/if}
</Drawer>
