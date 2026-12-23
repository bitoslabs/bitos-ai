<script lang="ts">
  import { AlertTriangle, CheckCircle2, Download, ExternalLink, LoaderCircle, RefreshCw } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import CodeBlock from "$components/CodeBlock.svelte";
  import Markdown from "$components/Markdown.svelte";
  import {
    artifactFilename,
    artifactRenderKind,
    formatArtifactText,
  } from "$lib/artifact";
  import type { JobArtifact } from "$lib/types";
  import {
    BlossomHashMismatchError,
    fetchVerifiedBlob,
    loadBlossomServer,
  } from "$services/blossom";

  let {
    artifact,
    service = "",
    serverUrl,
    filenamePrefix,
    fetchFn,
  }: {
    artifact: JobArtifact | null | undefined;
    service?: string;
    serverUrl?: string;
    filenamePrefix?: string;
    fetchFn?: typeof fetch;
  } = $props();

  let status = $state<"idle" | "loading" | "verified" | "mismatch" | "error">("idle");
  let errorMessage = $state("");
  let mismatchExpected = $state("");
  let mismatchActual = $state("");
  let verifiedText = $state("");
  let imageUrl = $state<string | null>(null);
  let verifiedMime = $state("");
  let attempt = $state(0);

  const kind = $derived(artifactRenderKind(artifact?.mimeType, service));
  const resolvedServer = $derived(serverUrl ?? loadBlossomServer());

  function bytesToDataUrl(bytes: Uint8Array, mimeType: string): string {
    let binary = "";
    const chunkSize = 0x8000;
    for (let offset = 0; offset < bytes.length; offset += chunkSize) {
      binary += String.fromCharCode(...bytes.subarray(offset, offset + chunkSize));
    }
    return `data:${mimeType || "application/octet-stream"};base64,${btoa(binary)}`;
  }

  function createPreviewSrc(
    blob: Blob,
    bytes: Uint8Array,
    mimeType: string,
  ): { src: string; revocable: boolean } {
    if (typeof URL !== "undefined" && typeof URL.createObjectURL === "function") {
      return { src: URL.createObjectURL(blob), revocable: true };
    }
    return { src: bytesToDataUrl(bytes, mimeType), revocable: false };
  }

  $effect(() => {
    const current = artifact;
    const expected = current?.sha256;
    const targetUrl = current?.url ?? null;
    const targetServer = resolvedServer;
    const retryKey = attempt;
    void retryKey;
    let cancelled = false;
    let createdImageUrl: string | null = null;

    if (!current || !expected) {
      status = "idle";
      errorMessage = "";
      verifiedText = "";
      imageUrl = null;
      verifiedMime = "";
      return;
    }

    status = "loading";
    errorMessage = "";
    mismatchExpected = "";
    mismatchActual = "";
    verifiedText = "";
    imageUrl = null;
    verifiedMime = "";

    void fetchVerifiedBlob({
      sha256: expected,
      url: targetUrl,
      serverUrl: targetServer,
      fetchFn,
    })
      .then((verified) => {
        if (cancelled) return;
        const renderKind = artifactRenderKind(current.mimeType, service);
        verifiedMime = verified.mimeType;
        if (renderKind === "image") {
          const preview = createPreviewSrc(verified.blob, verified.bytes, verified.mimeType);
          if (preview.revocable) createdImageUrl = preview.src;
          imageUrl = preview.src;
        } else {
          const decoded = new TextDecoder().decode(verified.bytes);
          verifiedText = formatArtifactText(decoded, renderKind);
        }
        status = "verified";
      })
      .catch((error: unknown) => {
        if (cancelled) return;
        if (error instanceof BlossomHashMismatchError) {
          mismatchExpected = error.expected;
          mismatchActual = error.actual;
          errorMessage = error.message;
          status = "mismatch";
          return;
        }
        errorMessage = error instanceof Error ? error.message : "Blossom artifact fetch failed.";
        status = "error";
      });

    return () => {
      cancelled = true;
      if (createdImageUrl) URL.revokeObjectURL(createdImageUrl);
    };
  });

  function downloadArtifact(): void {
    if (!artifact || status !== "verified") return;
    const name = artifactFilename(artifact, service, filenamePrefix);
    if (kind === "image" && imageUrl) {
      const anchor = document.createElement("a");
      anchor.href = imageUrl;
      anchor.download = name;
      anchor.click();
      return;
    }
    const blob = new Blob([verifiedText], {
      type: artifact.mimeType || "text/plain;charset=utf-8",
    });
    const url =
      typeof URL !== "undefined" && typeof URL.createObjectURL === "function"
        ? URL.createObjectURL(blob)
        : bytesToDataUrl(new TextEncoder().encode(verifiedText), artifact.mimeType);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = name;
    anchor.click();
    if (typeof URL !== "undefined" && typeof URL.revokeObjectURL === "function") {
      URL.revokeObjectURL(url);
    }
  }

  function openExternal(): void {
    const target = artifact?.url;
    if (target && /^https?:\/\//i.test(target)) {
      window.open(target, "_blank", "noopener,noreferrer");
    }
  }
</script>

{#if artifact?.sha256}
  <div class="space-y-2">
    <div class="flex flex-wrap items-center justify-between gap-2">
      <div class="flex flex-wrap items-center gap-1.5">
        <h3 class="text-xs font-semibold text-fg">Verified artifact</h3>
        {#if status === "verified"}
          <Badge tone="ok"><CheckCircle2 class="size-3" /> SHA-256 verified</Badge>
        {:else if status === "mismatch"}
          <Badge tone="err">Hash mismatch</Badge>
        {:else if status === "error"}
          <Badge tone="warn">Unavailable</Badge>
        {:else if status === "loading"}
          <Badge tone="info">Verifying…</Badge>
        {/if}
      </div>
      {#if status === "verified"}
        <div class="flex flex-wrap items-center gap-1.5">
          {#if artifact.url}
            <Button variant="ghost" size="sm" icon={ExternalLink} onclick={openExternal}>Open</Button>
          {/if}
          <Button variant="outline" size="sm" icon={Download} onclick={downloadArtifact}>
            Download artifact
          </Button>
        </div>
      {/if}
    </div>

    <div class="break-all rounded-[var(--radius-widget-sm)] border border-line bg-surface px-2.5 py-2 text-[10.5px] text-muted">
      <span class="font-semibold text-toned">x</span>
      <span class="ml-1 font-mono">{artifact.sha256}</span>
      <span class="mx-1.5 text-muted-2">·</span>
      <span class="font-mono">{artifact.mimeType}</span>
    </div>

    {#if status === "loading"}
      <p class="inline-flex items-center gap-1.5 rounded-[var(--radius-widget-sm)] border border-dashed border-line px-3 py-4 text-[11px] text-muted">
        <LoaderCircle class="size-3.5 animate-spin" />
        Fetching Blossom blob and verifying SHA-256 before rendering…
      </p>
    {:else if status === "mismatch"}
      <div
        role="alert"
        class="flex items-start gap-2.5 rounded-[var(--radius-widget)] border border-[var(--err-border)] bg-err-soft px-3.5 py-2.5 text-[11.5px] leading-relaxed text-[var(--err)]"
      >
        <AlertTriangle class="mt-0.5 size-4 shrink-0" />
        <div class="min-w-0 space-y-1">
          <p class="font-semibold">Artifact integrity check failed — preview and download blocked.</p>
          <p class="break-all font-mono text-[10px]">expected {mismatchExpected}</p>
          <p class="break-all font-mono text-[10px]">got {mismatchActual || "missing"}</p>
          <Button variant="outline" size="sm" icon={RefreshCw} onclick={() => (attempt += 1)}>
            Retry
          </Button>
        </div>
      </div>
    {:else if status === "error"}
      <div
        role="alert"
        class="flex items-start gap-2.5 rounded-[var(--radius-widget)] border border-[var(--warn-border)] bg-warn-soft px-3.5 py-2.5 text-[11.5px] leading-relaxed text-[var(--warn)]"
      >
        <AlertTriangle class="mt-0.5 size-4 shrink-0" />
        <div class="min-w-0 space-y-1">
          <p class="font-semibold">Artifact could not be verified: {errorMessage}</p>
          <Button variant="outline" size="sm" icon={RefreshCw} onclick={() => (attempt += 1)}>
            Retry
          </Button>
        </div>
      </div>
    {:else if status === "verified"}
      {#if kind === "image" && imageUrl}
        <div class="overflow-hidden rounded-[var(--radius-widget)] border border-line bg-surface p-2">
          <img
            src={imageUrl}
            alt={`Verified ${verifiedMime || artifact.mimeType} artifact`}
            class="mx-auto max-h-[360px] max-w-full rounded-[var(--radius-widget-sm)] object-contain"
          />
        </div>
      {:else if kind === "markdown"}
        <div class="max-h-[360px] overflow-auto rounded-[var(--radius-widget)] border border-line bg-surface p-3">
          <Markdown source={verifiedText} />
        </div>
      {:else}
        <CodeBlock
          code={verifiedText}
          language={kind === "srt" ? "srt" : kind}
          filename={artifactFilename(artifact, service, filenamePrefix)}
          maxHeight="360px"
          copyable={true}
        />
      {/if}
    {/if}
  </div>
{/if}
