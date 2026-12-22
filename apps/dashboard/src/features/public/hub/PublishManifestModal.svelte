<script lang="ts">
  import { PackagePlus } from "@lucide/svelte";
  import Button from "$components/Button.svelte";
  import Modal from "$components/Modal.svelte";
  import { publishHubManifest } from "$services/nostr-provider";
  import { auth } from "$state/auth.svelte";
  import { relays } from "$state/relays.svelte";
  import { ui } from "$state/ui.svelte";

  let {
    open = $bindable(false),
    onPublished,
  }: {
    open?: boolean;
    onPublished?: () => void;
  } = $props();

  let id = $state("");
  let type = $state<"model" | "dataset" | "lora">("model");
  let version = $state("1.0.0");
  let license = $state("Apache-2.0");
  let sha256 = $state("");
  let sizeBytes = $state("");
  let mirrors = $state("");
  let languages = $state("en");
  let tags = $state("");
  let provenance = $state("");
  let error = $state<string | null>(null);
  let busy = $state(false);

  async function submit(event: SubmitEvent): Promise<void> {
    event.preventDefault();
    error = null;
    if (!auth.permissions.canSign) {
      open = false;
      ui.authDialogOpen = true;
      ui.toast("Sign in required", {
        tone: "info",
        description: "Connect a signer to publish kind:31995 manifests.",
      });
      return;
    }
    busy = true;
    try {
      const targetRelays = relays.writeUrls.length > 0 ? relays.writeUrls : relays.readUrls;
      const signed = await publishHubManifest({
        manifest: {
          id,
          type,
          version,
          license,
          sha256,
          sizeBytes: Number(sizeBytes) || 0,
          mirrors: mirrors
            .split(/[\n,]+/)
            .map((m) => m.trim())
            .filter(Boolean),
          languages: languages
            .split(",")
            .map((l) => l.trim())
            .filter(Boolean),
          tags: tags
            .split(",")
            .map((t) => t.trim())
            .filter(Boolean),
          provenance,
          publisherPubkey: auth.pubkeyHex ?? undefined,
        },
        relays: targetRelays,
        signEvent: (ev) => auth.signEvent(ev),
      });
      ui.toast("Manifest published (kind:31995)", {
        tone: "success",
        description: `${id} · ${signed.id.slice(0, 12)}…`,
      });
      id = "";
      sha256 = "";
      mirrors = "";
      provenance = "";
      open = false;
      onPublished?.();
    } catch (cause) {
      error = cause instanceof Error ? cause.message : "Could not publish manifest.";
    } finally {
      busy = false;
    }
  }
</script>

<Modal
  bind:open
  title="Publish Hub Manifest (kind:31995)"
  description="Publish a verified model, dataset, or LoRA adapter manifest with SHA-256 checksum and Blossom mirrors."
  size="lg"
>
  <form class="space-y-3" onsubmit={submit}>
    <div class="grid gap-3 sm:grid-cols-2">
      <label class="block sm:col-span-2">
        <span class="mb-1 block text-[11px] font-medium text-muted">Artifact ID *</span>
        <input class="input font-mono text-xs" placeholder="bitoslabs/lao-chat-mini" required bind:value={id} />
      </label>
      <label class="block">
        <span class="mb-1 block text-[11px] font-medium text-muted">Type</span>
        <select class="input" bind:value={type}>
          <option value="model">Model</option>
          <option value="dataset">Dataset</option>
          <option value="lora">LoRA adapter</option>
        </select>
      </label>
      <label class="block">
        <span class="mb-1 block text-[11px] font-medium text-muted">Version</span>
        <input class="input font-mono text-xs" placeholder="1.0.0" bind:value={version} />
      </label>
      <label class="block">
        <span class="mb-1 block text-[11px] font-medium text-muted">License *</span>
        <input class="input" placeholder="Apache-2.0" required bind:value={license} />
      </label>
      <label class="block">
        <span class="mb-1 block text-[11px] font-medium text-muted">Size (bytes)</span>
        <input class="input font-mono text-xs" type="number" min="0" placeholder="0" bind:value={sizeBytes} />
      </label>
      <label class="block sm:col-span-2">
        <span class="mb-1 block text-[11px] font-medium text-muted">SHA-256 checksum (64 hex chars) *</span>
        <input class="input font-mono text-xs" placeholder="a1b2c3…" required bind:value={sha256} />
      </label>
      <label class="block sm:col-span-2">
        <span class="mb-1 block text-[11px] font-medium text-muted">Blossom / HTTPS mirrors (comma or newline separated)</span>
        <textarea class="input min-h-[60px] font-mono text-xs" placeholder="https://blossom.example/…" bind:value={mirrors}></textarea>
      </label>
      <label class="block">
        <span class="mb-1 block text-[11px] font-medium text-muted">Languages</span>
        <input class="input text-xs" placeholder="en, lo, th" bind:value={languages} />
      </label>
      <label class="block">
        <span class="mb-1 block text-[11px] font-medium text-muted">Tags</span>
        <input class="input text-xs" placeholder="quantized, q4, chat" bind:value={tags} />
      </label>
      <label class="block sm:col-span-2">
        <span class="mb-1 block text-[11px] font-medium text-muted">Provenance note</span>
        <input class="input text-xs" placeholder="Base model, training data & ADR-006 provenance" bind:value={provenance} />
      </label>
    </div>

    {#if error}
      <p class="text-xs text-[var(--err)]" role="alert">{error}</p>
    {/if}

    <div class="flex items-center justify-end gap-2 pt-2">
      <Button variant="ghost" size="sm" onclick={() => (open = false)}>Cancel</Button>
      <Button type="submit" variant="primary" size="sm" icon={PackagePlus} loading={busy}>
        Publish kind:31995
      </Button>
    </div>
  </form>
</Modal>
