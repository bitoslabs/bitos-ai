<script lang="ts">
  import { Layers, Lock, Send } from "@lucide/svelte";
  import { onMount } from "svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import Card from "$components/Card.svelte";
  import Toggle from "$components/Toggle.svelte";
  import type { JobRecord } from "$lib/types";
  import { formatBytes, formatNumber, isValidHexPubkey, shortKey } from "$lib/utils";
  import { loadBlossomServer, normalizeSha256Hex } from "$services/blossom";
  import { auth } from "$state/auth.svelte";
  import { jobs } from "$state/jobs.svelte";
  import { nodes } from "$state/nodes.svelte";
  import { ui } from "$state/ui.svelte";
  import BlossomUploadField from "./BlossomUploadField.svelte";
  import ServiceParamsFields from "./ServiceParamsFields.svelte";
  import {
    buildParamTags,
    clearTaskPrefill,
    defaultServiceParams,
    estimatePayloadBytes,
    isValidService,
    JOB_SERVICE_OPTIONS,
    normalizeServiceParams,
    readTaskPrefill,
    requestedSplitFromParams,
    serviceAcceptsBlobInput,
    serviceLabel,
    validateServiceParams,
  } from "./tasks-helpers";

  let {
    onsubmitted,
  }: {
    onsubmitted?: (job: JobRecord) => void;
  } = $props();

  let service = $state("general-compute");
  let serviceParams = $state<Record<string, string>>(defaultServiceParams("general-compute"));
  let prompt = $state("");
  let blossomHash = $state("");
  let blossomServer = $state(loadBlossomServer());
  let bidSats = $state(0);
  let split = $state(false);
  let chunks = $state(4);
  // E2EE is opt-in: it requires a targeted provider, and we never claim
  // encryption while publishing plaintext.
  let e2ee = $state(false);
  let lockEscrow = $state(false);
  let providerPubkey = $state<string>("");
  let submitting = $state(false);
  let prefillNode = $state<string | null>(null);
  let prefillService = $state<string | null>(null);

  const serviceHint = $derived(
    JOB_SERVICE_OPTIONS.find((option) => option.value === service)?.hint ?? "Custom service identifier.",
  );
  const fullPrompt = $derived(prompt.trim());
  const payloadBytes = $derived(estimatePayloadBytes(fullPrompt));
  const normalizedInputSha = $derived(normalizeSha256Hex(blossomHash));
  const invalidInputHash = $derived(blossomHash.trim() !== "" && normalizedInputSha === null);
  const paramsErrors = $derived(validateServiceParams(service, serviceParams));
  const paramsErrorCount = $derived(Object.keys(paramsErrors).length);
  const normalizedParams = $derived(normalizeServiceParams(service, serviceParams));
  const paramTags = $derived(buildParamTags(normalizedParams));
  const splitFromParams = $derived(requestedSplitFromParams(service, serviceParams));
  const effectiveSplit = $derived(split || splitFromParams === true);
  const safeBid = $derived(Number.isFinite(bidSats) ? Math.max(0, Math.round(bidSats)) : 0);
  const effectiveChunks = $derived(
    effectiveSplit ? Math.min(32, Math.max(2, Math.round(chunks) || 2)) : 1,
  );
  const perChunkSats = $derived(effectiveSplit ? safeBid / effectiveChunks : safeBid);
  /** Providers reachable as targeted (kind:5000/5050 + p tag) DVM workers. */
  const eligibleProviders = $derived(
    nodes.all.filter((node) => isValidHexPubkey(node.npub)),
  );
  const selectedProvider = $derived(
    eligibleProviders.find((node) => node.npub.toLowerCase() === providerPubkey) ?? null,
  );
  const e2eeBlocked = $derived(e2ee && providerPubkey === "");
  const hasPromptOrBlob = $derived(
    fullPrompt.length > 0 || (normalizedInputSha !== null && serviceAcceptsBlobInput(service)),
  );
  const canSubmit = $derived(
    !submitting && hasPromptOrBlob && !e2eeBlocked && !invalidInputHash && paramsErrorCount === 0,
  );
  const promptLabel = $derived(service === "scrape" ? "Target URL" : "Prompt / payload");
  const promptPlaceholder = $derived.by(() => {
    if (service === "scrape") return "https://example.org/docs";
    if (service === "image-gen") return "Describe the image to generate…";
    if (service === "embedding") return "Text or JSON array of texts to embed…";
    if (service === "ocr") return "Optional note for the OCR worker (image comes from Blossom)…";
    if (service === "transcribe") return "Optional note for the transcription worker…";
    if (service === "file-transform") return "Optional batch label / output note…";
    return "Describe the task, paste input data, or reference a Blossom artifact…";
  });

  const bidPresets = [0, 10, 50, 120];

  onMount(() => {
    const prefill = readTaskPrefill();
    if (!prefill) return;
    if (prefill.service && isValidService(prefill.service)) {
      service = prefill.service;
      serviceParams = defaultServiceParams(prefill.service);
      prefillService = prefill.service;
    }
    if (prefill.node) prefillNode = prefill.node;
    if (prefill.providerPubkey && isValidHexPubkey(prefill.providerPubkey)) {
      providerPubkey = prefill.providerPubkey.toLowerCase();
      prefillNode = prefill.providerName ?? prefill.node ?? prefillNode;
    }
    clearTaskPrefill();
    if (prefill.node || prefill.service) {
      ui.toast("Task prefill loaded", {
        tone: "info",
        description: [prefill.node, prefill.service].filter(Boolean).join(" · "),
        dedupeKey: "task-prefill",
      });
    }
  });

  async function submit(): Promise<void> {
    if (!canSubmit) return;
    submitting = true;
    try {
      const job = await jobs.submitJob({
        service,
        prompt: fullPrompt,
        bidSats: safeBid,
        split: effectiveSplit,
        chunks: effectiveChunks,
        e2ee,
        providerPubkey: providerPubkey || null,
        payloadBytes,
        params: normalizeServiceParams(service, serviceParams),
        inputSha256: normalizedInputSha,
      });
      if (lockEscrow && safeBid > 0) {
        try {
          await auth.api.depositEscrow({
            job_id: job.id,
            requester_id: job.requester,
            worker_id: providerPubkey || job.worker || "marketplace",
            rail: "Lightning",
            amount_msats: safeBid * 1000,
          });
          jobs.updateJob(job.id, {}, { label: `Escrow locked · ${safeBid} sats` });
        } catch (escrowError) {
          ui.toast("Job posted, escrow lock skipped", {
            tone: "warning",
            description:
              escrowError instanceof Error ? escrowError.message : "Marketplace escrow API unavailable.",
          });
        }
      }
      ui.toast("Job submitted", {
        tone: "success",
        description: `${serviceLabel(job.service)} · ${job.bidSats === 0 ? "free" : `${job.bidSats} sats`}`,
        dedupeKey: "job-submit",
      });
      prompt = "";
      blossomHash = "";
      serviceParams = defaultServiceParams(service);
      onsubmitted?.(job);
    } catch (error) {
      ui.toast("Submit failed", {
        tone: "error",
        description: error instanceof Error ? error.message : "Unknown error",
        dedupeKey: "job-submit-error",
      });
    } finally {
      submitting = false;
    }
  }
</script>

<Card
  title="Submit job"
  description="Publish a kind:5000 request or a kind:5050 Swarm request. Zero-bid jobs run on free community capacity."
  icon={Send}
  padded={true}
>
  {#if prefillNode || prefillService}
    <div class="mb-4 flex flex-wrap items-center gap-2 rounded-[var(--radius-widget-sm)] border border-[var(--info-border)] bg-info-soft px-3 py-2 text-[11px] text-[var(--info)]">
      <span class="font-semibold">Prefilled:</span>
      {#if prefillNode}
        <Badge tone="info">{prefillNode}</Badge>
      {/if}
      {#if prefillService}
        <Badge tone="info">{serviceLabel(prefillService)}</Badge>
      {/if}
    </div>
  {/if}

  <form
    class="space-y-4"
    onsubmit={(event) => {
      event.preventDefault();
      void submit();
    }}
  >
    <label class="block">
      <span class="mb-1 block text-[11px] font-medium text-muted">Service</span>
      <select
        class="input"
        aria-label="Job service"
        value={service}
        onchange={(event) => {
          service = event.currentTarget.value;
          serviceParams = defaultServiceParams(service);
        }}
      >
        {#each JOB_SERVICE_OPTIONS as option (option.value)}
          <option value={option.value}>{option.label}</option>
        {/each}
      </select>
      <span class="mt-1 block text-[10.5px] text-muted-2">{serviceHint}</span>
    </label>

    <ServiceParamsFields {service} bind:value={serviceParams} />
    {#if paramsErrorCount > 0}
      <p class="rounded-[var(--radius-widget-sm)] border border-[var(--warn-border)] bg-warn-soft px-2.5 py-2 text-[10.5px] text-[var(--warn)]">
        {Object.values(paramsErrors).join(" ")}
      </p>
    {/if}

    <label class="block">
      <span class="mb-1 flex items-center justify-between gap-2">
        <span class="text-[11px] font-medium text-muted">{promptLabel}</span>
        <span class="font-mono text-[10px] text-muted-2">{formatBytes(payloadBytes)}</span>
      </span>
      <textarea
        class="input h-auto min-h-[112px] resize-y py-2 leading-relaxed"
        rows="4"
        placeholder={promptPlaceholder}
        aria-label={promptLabel}
        bind:value={prompt}
      ></textarea>
    </label>

    <BlossomUploadField
      {service}
      bind:hash={blossomHash}
      bind:serverUrl={blossomServer}
    />

    <div>
      <div class="mb-1 flex items-center justify-between gap-2">
        <label for="job-bid" class="text-[11px] font-medium text-muted">Bid (sats)</label>
        <span class="text-[10.5px] text-muted-2">{safeBid === 0 ? "Free community job" : "Escrow locked on submit"}</span>
      </div>
      <input
        id="job-bid"
        class="input tabular"
        type="number"
        min="0"
        step="1"
        aria-label="Bid in sats"
        bind:value={bidSats}
      />
      <div class="mt-1.5 flex flex-wrap gap-1.5">
        {#each bidPresets as preset (preset)}
          <button
            type="button"
            class="rounded-full border px-2.5 py-0.5 text-[10.5px] font-semibold transition-colors {safeBid === preset
              ? 'border-[var(--accent-border)] bg-accent-soft text-accent'
              : 'border-line bg-surface text-muted hover:text-fg'}"
            aria-pressed={safeBid === preset}
            onclick={() => (bidSats = preset)}
          >
            {preset === 0 ? "0 · Free" : `${preset} sats`}
          </button>
        {/each}
      </div>
    </div>

    <div class="space-y-3 rounded-[var(--radius-widget-sm)] border border-line bg-surface p-3">
      <Toggle
        bind:checked={split}
        label="Split across Swarm"
        description="Pool mode: divide work into chunks and settle per verified chunk."
      />
      {#if effectiveSplit}
        <label class="block border-t border-line pt-3">
          <span class="mb-1 block text-[11px] font-medium text-muted">Chunk count</span>
          <input
            class="input tabular"
            type="number"
            min="2"
            max="32"
            step="1"
            aria-label="Swarm chunk count"
            bind:value={chunks}
          />
          <span class="mt-1 block text-[10.5px] text-muted-2">
            {effectiveChunks} chunks · ~{formatNumber(perChunkSats, 1)} sats per verified chunk
          </span>
        </label>
      {/if}
      <div class="border-t border-line pt-3">
        <Toggle
          bind:checked={e2ee}
          label="NIP-44 E2EE"
          description="Encrypt the payload to the targeted provider with your active signer (encrypted nip44 + x25519 tags)."
        />
      </div>
      {#if safeBid > 0}
        <div class="border-t border-line pt-3">
          <Toggle
            bind:checked={lockEscrow}
            label="Lock escrow on node API"
            description={`Calls /v1/marketplace/escrow/deposit for ${formatNumber(safeBid)} sats when submitting.`}
          />
        </div>
      {/if}
      <div class="border-t border-line pt-3">
        <label class="block">
          <span class="mb-1 block text-[11px] font-medium text-muted">Target provider</span>
          <select class="input" aria-label="Target provider" bind:value={providerPubkey}>
            <option value="">Broadcast — any worker (plaintext unless E2EE)</option>
            {#each eligibleProviders as provider (provider.id)}
              <option value={provider.npub.toLowerCase()}>
                {provider.name} · {provider.service}
                {provider.x25519Pubkey ? "· NIP-44 advertised" : ""}
              </option>
            {/each}
          </select>
          <span class="mt-1 block text-[10.5px] text-muted-2">
            {#if e2eeBlocked}
              E2EE needs a targeted provider
              {eligibleProviders.length === 0
                ? " — no relay-discovered workers yet; turn E2EE off to broadcast plaintext."
                : " — pick one above. Broadcast E2EE requests are never published in plaintext."}
            {:else if selectedProvider}
              Targeted <span class="font-mono">{shortKey(selectedProvider.npub, 10)}</span>
              {e2ee ? "· payload encrypted to this provider" : "· plaintext request to this provider"}
            {:else}
              Relay-discovered workers with a pubkey become targeted providers.
            {/if}
          </span>
        </label>
      </div>
    </div>

    <div class="rounded-[var(--radius-widget)] border border-line bg-surface p-3.5">
      <div class="mb-2 flex items-center justify-between gap-2">
        <span class="text-[11px] font-semibold text-fg">Summary preview</span>
        {#if safeBid === 0}
          <Badge tone="accent">FREE</Badge>
        {:else if effectiveSplit}
          <Badge tone="info"><Layers class="size-3" /> SWARM</Badge>
        {:else}
          <Badge>PAID</Badge>
        {/if}
      </div>
      <div class="grid grid-cols-2 gap-2.5 text-[11px]">
        <div>
          <div class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Payload</div>
          <div class="mt-0.5 font-mono text-toned tabular">{formatNumber(payloadBytes)} bytes</div>
        </div>
        <div>
          <div class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Estimated cost</div>
          <div class="mt-0.5 font-mono font-semibold text-fg tabular">
            {safeBid === 0 ? "0 sats (free)" : `${formatNumber(safeBid)} sats`}
          </div>
        </div>
        <div>
          <div class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Mode</div>
          <div class="mt-0.5 text-toned">
            {effectiveSplit ? `Swarm · ${effectiveChunks} chunks` : "Single provider"}
          </div>
        </div>
        <div>
          <div class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Privacy</div>
          <div class="mt-0.5 inline-flex items-center gap-1 text-toned">
            {#if e2ee}
              <Lock class="size-3 text-accent" />
              {selectedProvider ? "NIP-44 E2EE → provider" : "NIP-44 E2EE (needs provider)"}
            {:else}
              Public request
            {/if}
          </div>
        </div>
      </div>
      {#if paramTags.length > 0 || normalizedInputSha}
        <div class="mt-2.5 flex flex-wrap gap-1.5 border-t border-line pt-2.5">
          {#if normalizedInputSha}
            <Badge tone="info">x:{normalizedInputSha.slice(0, 10)}…</Badge>
          {/if}
          {#each paramTags as [, key, value] (key)}
            <Badge tone="muted">{key}={value}</Badge>
          {/each}
        </div>
      {/if}
      {#if effectiveSplit && safeBid > 0}
        <p class="mt-2.5 border-t border-line pt-2 text-[10.5px] text-muted-2">
          Escrow locks {formatNumber(safeBid)} sats and releases ~{formatNumber(perChunkSats, 1)} sats per verified chunk.
        </p>
      {/if}
    </div>

    <Button type="submit" variant="primary" icon={Send} loading={submitting} disabled={!canSubmit} class="w-full">
      {submitting ? "Submitting…" : "Submit job"}
    </Button>
  </form>
</Card>
