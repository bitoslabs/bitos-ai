<script lang="ts">
  import { LoaderCircle, Upload } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import { formatBytes } from "$lib/utils";
  import {
    type BlossomUploadResult,
    loadBlossomServer,
    normalizeBlossomServer,
    normalizeSha256Hex,
    saveBlossomServer,
    uploadBlobToBlossom,
  } from "$services/blossom";
  import { inputAcceptForService, serviceAcceptsBlobInput } from "./service-params";

  let {
    service,
    hash = $bindable(""),
    serverUrl = $bindable(loadBlossomServer()),
    fetchFn,
  }: {
    service: string;
    hash?: string;
    serverUrl?: string;
    fetchFn?: typeof fetch;
  } = $props();

  let uploading = $state(false);
  let uploaded = $state<BlossomUploadResult | null>(null);
  let uploadError = $state<string | null>(null);
  let selectedName = $state("");
  let selectedSize = $state(0);

  const normalizedHash = $derived(normalizeSha256Hex(hash));
  const showUpload = $derived(serviceAcceptsBlobInput(service));
  const invalidHash = $derived(hash.trim() !== "" && normalizedHash === null);
  const serverValid = $derived(normalizeBlossomServer(serverUrl) !== null);

  async function onFileSelected(event: Event): Promise<void> {
    const input = event.currentTarget as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;
    selectedName = file.name || "upload.bin";
    selectedSize = file.size;
    uploadError = null;
    uploaded = null;
    const normalized = normalizeBlossomServer(serverUrl);
    if (!normalized) {
      uploadError = "Enter a valid http(s) Blossom server URL before uploading.";
      input.value = "";
      return;
    }
    saveBlossomServer(normalized);
    serverUrl = normalized;
    uploading = true;
    try {
      const result = await uploadBlobToBlossom({
        blob: file,
        serverUrl: normalized,
        mimeType: file.type || undefined,
        filename: file.name,
        fetchFn,
      });
      uploaded = result;
      hash = result.sha256;
      uploadError = null;
    } catch (error) {
      uploaded = null;
      hash = "";
      uploadError =
        error instanceof Error ? error.message : "Upload failed or hash verification rejected.";
    } finally {
      uploading = false;
      input.value = "";
    }
  }

  function clearUpload(): void {
    uploaded = null;
    uploadError = null;
    selectedName = "";
    selectedSize = 0;
    hash = "";
  }
</script>

<div class="space-y-2.5 rounded-[var(--radius-widget-sm)] border border-line bg-surface p-3">
  <div class="flex flex-wrap items-center justify-between gap-2">
    <span class="text-[11px] font-semibold text-fg">Blossom input</span>
    {#if uploaded}
      <Badge tone="ok">Uploaded &amp; verified</Badge>
    {:else if invalidHash}
      <Badge tone="warn">Invalid SHA-256</Badge>
    {:else if normalizedHash}
      <Badge tone="info">SHA-256 attached</Badge>
    {/if}
  </div>

  <label class="block">
    <span class="mb-1 block text-[10.5px] text-muted">Blossom server</span>
    <input
      class="input font-mono text-[11px]"
      type="url"
      placeholder="http://127.0.0.1:9095"
      aria-label="Blossom server URL"
      value={serverUrl}
      oninput={(event) => (serverUrl = event.currentTarget.value)}
      onchange={() => {
        const normalized = saveBlossomServer(serverUrl);
        if (normalized) serverUrl = normalized;
      }}
    />
    {#if !serverValid}
      <span class="mt-1 block text-[10.5px] text-[var(--warn)]">
        Expected an http:// or https:// Blossom base URL.
      </span>
    {/if}
  </label>

  {#if showUpload}
    <label class="block">
      <span class="mb-1 block text-[10.5px] text-muted">
        Upload file to Blossom (client-side SHA-256 verified)
      </span>
      <span class="flex items-center gap-2">
        <input
          type="file"
          class="block min-w-0 flex-1 text-[10.5px] text-muted file:mr-2 file:rounded-md file:border file:border-line file:bg-panel file:px-2 file:py-1 file:text-[10.5px] file:text-toned"
          accept={inputAcceptForService(service)}
          aria-label="Upload input file to Blossom"
          disabled={uploading}
          onchange={(event) => void onFileSelected(event)}
        />
      </span>
    </label>
    {#if uploading}
      <p class="inline-flex items-center gap-1.5 text-[10.5px] text-muted">
        <LoaderCircle class="size-3 animate-spin" />
        Uploading {selectedName || "file"} ({formatBytes(selectedSize)}) and verifying hash…
      </p>
    {/if}
    {#if uploadError}
      <p
        role="alert"
        class="rounded-[var(--radius-widget-sm)] border border-[var(--err-border)] bg-err-soft px-2.5 py-2 text-[10.5px] leading-relaxed text-[var(--err)]"
      >
        Blossom upload rejected: {uploadError}
      </p>
    {/if}
    {#if uploaded}
      <div class="rounded-[var(--radius-widget-sm)] border border-[var(--ok-border)] bg-ok-soft px-2.5 py-2 text-[10.5px] text-[var(--ok)]">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <span class="inline-flex items-center gap-1 font-semibold">
            <Upload class="size-3" />
            {selectedName || "upload"}
          </span>
          <button
            type="button"
            class="text-[10px] underline opacity-80 hover:opacity-100"
            onclick={clearUpload}
          >
            Clear
          </button>
        </div>
        <div class="mt-1 break-all font-mono text-[10px]">{uploaded.sha256}</div>
        <div class="mt-0.5 text-[10px] opacity-80">
          {uploaded.mimeType} · {formatBytes(uploaded.size)}
        </div>
      </div>
    {/if}
  {/if}

  <label class="block">
    <span class="mb-1 block text-[10.5px] text-muted">Blossom hash (manual SHA-256)</span>
    <input
      class="input font-mono text-[11px]"
      type="text"
      placeholder="64-char hex SHA-256 (attached as x tag)"
      aria-label="Blossom input SHA-256"
      bind:value={hash}
      oninput={() => {
        uploaded = null;
        uploadError = null;
      }}
    />
    {#if invalidHash}
      <span class="mt-1 block text-[10.5px] text-[var(--warn)]">
        Enter a 64-character hex SHA-256 digest (optional 0x or sha256: prefix).
      </span>
    {:else if normalizedHash}
      <span class="mt-1 block break-all font-mono text-[10px] text-muted-2">
        x = {normalizedHash}
      </span>
    {:else}
      <span class="mt-1 block text-[10.5px] text-muted-2">
        Large blobs stay on Blossom; only the content hash is referenced in the job request.
      </span>
    {/if}
  </label>
</div>
