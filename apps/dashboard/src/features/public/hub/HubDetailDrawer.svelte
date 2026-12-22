<script lang="ts">
  import { Check, CloudDownload, Copy, ExternalLink, Link, Lock, Scale, ShieldCheck } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import CodeBlock from "$components/CodeBlock.svelte";
  import CopyField from "$components/CopyField.svelte";
  import Drawer from "$components/Drawer.svelte";
  import type { HubItem } from "$lib/types";
  import { formatAgo, formatBytes } from "$lib/utils";
  import { auth } from "$state/auth.svelte";
  import { copyHubPullCommand, pullHubItem } from "./hub-actions";
  import {
    HUB_PROVENANCE_NOTE,
    hubPullCommand,
    hubTypeLabel,
    hubTypeTone,
    mirrorHost,
    truncateSha,
  } from "./hub-helpers";

  let {
    open = $bindable(false),
    item = null,
  }: {
    open?: boolean;
    item?: HubItem | null;
  } = $props();

  let pulling = $state(false);
  let queued = $state(false);

  const canManage = $derived(auth.permissions.canManageNode);

  async function copyCommand(): Promise<void> {
    if (!item) return;
    await copyHubPullCommand(item);
  }

  async function pull(): Promise<void> {
    if (!item || pulling) return;
    pulling = true;
    try {
      const result = await pullHubItem(item);
      if (result.ok) queued = true;
    } finally {
      pulling = false;
    }
  }
</script>

<Drawer
  bind:open
  title={item?.name ?? "Artifact details"}
  description={item ? `${hubTypeLabel(item.type)} · ${item.license}` : ""}
  width="max-w-lg"
>
  {#snippet footer()}
    {#if item}
      <Button variant="outline" icon={Copy} onclick={() => void copyCommand()}>Copy CLI Pull Command</Button>
      <Button
        variant="primary"
        icon={queued ? Check : CloudDownload}
        loading={pulling}
        onclick={() => void pull()}
      >
        {queued ? "Pull queued" : "Pull to Connected Node"}
      </Button>
    {/if}
  {/snippet}

  {#if item}
    <div class="space-y-5">
      <div class="flex flex-wrap items-center gap-1.5">
        <Badge tone={hubTypeTone(item.type)}>{hubTypeLabel(item.type)}</Badge>
        <Badge tone="muted">{truncateSha(item.sha256)}</Badge>
        {#if queued}
          <Badge tone="ok">
            <Check class="size-3" />
            Queued
          </Badge>
        {/if}
      </div>

      <p class="text-xs leading-relaxed text-toned">{item.description}</p>

      <div class="rounded-[var(--radius-widget)] border border-line bg-surface p-3.5">
        <div class="flex items-start gap-2.5">
          <Scale class="mt-0.5 size-4 shrink-0 text-accent-2" />
          <div class="min-w-0">
            <div class="text-xs font-semibold text-fg">{item.license}</div>
            <p class="mt-1 text-[11px] leading-relaxed text-muted">{HUB_PROVENANCE_NOTE}</p>
          </div>
        </div>
      </div>

      <div class="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
        <div class="rounded-[var(--radius-widget-sm)] border border-line bg-surface p-2.5">
          <div class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">File size</div>
          <div class="mt-0.5 font-mono text-[11.5px] font-semibold text-fg tabular">{formatBytes(item.sizeBytes)}</div>
        </div>
        <div class="rounded-[var(--radius-widget-sm)] border border-line bg-surface p-2.5">
          <div class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Author</div>
          <div class="mt-0.5 truncate text-[11.5px] text-toned">{item.author}</div>
        </div>
        <div class="col-span-2 rounded-[var(--radius-widget-sm)] border border-line bg-surface p-2.5 sm:col-span-1">
          <div class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Updated</div>
          <div class="mt-0.5 text-[11.5px] text-toned">{formatAgo(item.updatedAt)}</div>
        </div>
      </div>

      <div>
        <h3 class="mb-1.5 flex items-center gap-1.5 text-xs font-semibold text-fg">
          <ShieldCheck class="size-3.5 text-accent" />
          SHA-256 checksum
        </h3>
        <CopyField value={item.sha256} label="Full Blossom SHA-256" truncate={false} />
      </div>

      <div>
        <h3 class="mb-1.5 flex items-center gap-1.5 text-xs font-semibold text-fg">
          <Link class="size-3.5 text-accent-2" />
          Mirrors
        </h3>
        <div class="space-y-1.5">
          {#each item.mirrors as mirror (mirror)}
            <a
              href={mirror}
              target="_blank"
              rel="noopener noreferrer"
              class="flex items-center gap-2 rounded-[var(--radius-widget-sm)] border border-line bg-surface px-2.5 py-2 text-[11px] text-toned transition-colors hover:border-[var(--border-bright)] hover:text-accent"
            >
              <ExternalLink class="size-3 shrink-0" />
              <span class="min-w-0 flex-1 truncate font-mono">{mirror}</span>
              <span class="shrink-0 text-[10px] text-muted-2">{mirrorHost(mirror)}</span>
            </a>
          {/each}
        </div>
      </div>

      {#if item.tags.length > 0}
        <div>
          <h3 class="mb-1.5 text-xs font-semibold text-fg">Tags</h3>
          <div class="flex flex-wrap gap-1.5">
            {#each item.tags as tag (tag)}
              <span class="rounded-full border border-line bg-surface px-2 py-0.5 font-mono text-[10.5px] text-muted">
                #{tag}
              </span>
            {/each}
          </div>
        </div>
      {/if}

      <div>
        <h3 class="mb-1.5 text-xs font-semibold text-fg">CLI pull command</h3>
        <CodeBlock code={hubPullCommand(item)} language="bash" filename="terminal" maxHeight="140px" copyable={true} />
        <p class="mt-1.5 text-[10.5px] leading-relaxed text-muted-2">
          Downloads from Blossom/mirrors with resumable transfers and fails closed if the SHA-256 or size does not match.
        </p>
      </div>

      {#if !canManage}
        <div class="flex items-start gap-2 rounded-[var(--radius-widget-sm)] border border-[var(--warn-border)] bg-warn-soft px-3 py-2.5 text-[11px] leading-relaxed text-[var(--warn)]">
          <Lock class="mt-0.5 size-3.5 shrink-0" />
          <span>
            Pull to Connected Node requires an owner/admin API key on the active endpoint. Add it under Owner → Settings,
            or copy the CLI command above.
          </span>
        </div>
      {/if}
    </div>
  {/if}
</Drawer>
