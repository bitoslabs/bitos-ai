<script lang="ts">
  import {
    ArrowUpRight,
    Boxes,
    Check,
    CloudDownload,
    Copy,
    Database,
    Layers,
    Link,
    Lock,
    Scale,
  } from "@lucide/svelte";
  import type { Component } from "svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import CopyField from "$components/CopyField.svelte";
  import type { HubItem } from "$lib/types";
  import { formatAgo, formatBytes } from "$lib/utils";
  import { auth } from "$state/auth.svelte";
  import { copyHubPullCommand, pullHubItem } from "./hub-actions";
  import {
    HUB_PROVENANCE_NOTE,
    hubTypeLabel,
    hubTypeTone,
    mirrorHost,
    truncateSha,
  } from "./hub-helpers";

  let {
    item,
    ondetails,
  }: {
    item: HubItem;
    ondetails: (item: HubItem) => void;
  } = $props();

  const typeIcons: Record<HubItem["type"], Component<any>> = {
    model: Boxes,
    dataset: Database,
    lora: Layers,
  };

  let pulling = $state(false);
  let queued = $state(false);

  const TypeIcon = $derived(typeIcons[item.type]);
  const canManage = $derived(auth.permissions.canManageNode);

  async function copyCommand(): Promise<void> {
    await copyHubPullCommand(item);
  }

  async function pull(): Promise<void> {
    if (pulling) return;
    pulling = true;
    try {
      const result = await pullHubItem(item);
      if (result.ok) queued = true;
    } finally {
      pulling = false;
    }
  }
</script>

<div class="app-card fade-up flex min-w-0 flex-col gap-3 p-4">
  <div class="flex items-start gap-3">
    <span class="icon-box size-9 shrink-0 border-transparent bg-accent-soft text-accent">
      <TypeIcon class="size-4" />
    </span>
    <div class="min-w-0 flex-1">
      <div class="flex flex-wrap items-center gap-1.5">
        <Badge tone={hubTypeTone(item.type)}>{hubTypeLabel(item.type)}</Badge>
        {#if queued}
          <Badge tone="ok">
            <Check class="size-3" />
            Queued
          </Badge>
        {/if}
      </div>
      <h3 class="mt-1.5 break-all font-display text-sm font-semibold tracking-[-0.015em] text-fg" title={item.name}>
        {item.name}
      </h3>
      <div class="mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[10.5px] text-muted-2">
        <span>by <span class="text-toned">{item.author}</span></span>
        <span>·</span>
        <span>Updated {formatAgo(item.updatedAt)}</span>
      </div>
    </div>
    <button
      type="button"
      class="btn btn-ghost btn-icon btn-sm shrink-0"
      aria-label={`View details for ${item.name}`}
      title="View details"
      onclick={() => ondetails(item)}
    >
      <ArrowUpRight class="size-3.5" />
    </button>
  </div>

  <p class="line-clamp-3 text-[11.5px] leading-relaxed text-muted">{item.description}</p>

  <div class="rounded-[var(--radius-widget-sm)] border border-line bg-surface p-2.5">
    <div class="flex items-start gap-2">
      <Scale class="mt-0.5 size-3.5 shrink-0 text-accent-2" />
      <div class="min-w-0 flex-1">
        <div class="text-[11px] font-medium text-fg">{item.license}</div>
        <p class="mt-0.5 line-clamp-2 text-[10px] leading-relaxed text-muted-2" title={HUB_PROVENANCE_NOTE}>
          {HUB_PROVENANCE_NOTE}
        </p>
      </div>
    </div>
  </div>

  <div class="grid grid-cols-2 gap-3">
    <div class="min-w-0">
      <div class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">File size</div>
      <div class="mt-0.5 font-mono text-[11.5px] text-toned tabular">{formatBytes(item.sizeBytes)}</div>
    </div>
    <div class="min-w-0">
      <div class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Mirrors</div>
      <div class="mt-1 flex flex-wrap items-center gap-1">
        {#each item.mirrors.slice(0, 2) as mirror (mirror)}
          <a
            href={mirror}
            target="_blank"
            rel="noopener noreferrer"
            title={mirror}
            class="inline-flex max-w-full items-center gap-1 truncate rounded-full border border-line bg-surface px-2 py-0.5 font-mono text-[10px] text-muted transition-colors hover:border-[var(--border-bright)] hover:text-accent"
          >
            <Link class="size-2.5 shrink-0" />
            <span class="truncate">{mirrorHost(mirror)}</span>
          </a>
        {/each}
        {#if item.mirrors.length > 2}
          <Badge tone="muted">+{item.mirrors.length - 2}</Badge>
        {/if}
      </div>
    </div>
  </div>

  <CopyField value={item.sha256} label={`SHA-256 · ${truncateSha(item.sha256)}`} truncate={true} />

  {#if item.tags.length > 0}
    <div class="flex flex-wrap gap-1.5">
      {#each item.tags as tag (tag)}
        <span class="rounded-full border border-line bg-surface px-2 py-0.5 font-mono text-[10px] text-muted">#{tag}</span>
      {/each}
    </div>
  {/if}

  <div class="mt-auto space-y-2 border-t border-line pt-3">
    <div class="grid grid-cols-1 gap-2">
      <Button variant="outline" size="sm" icon={Copy} onclick={() => void copyCommand()} class="w-full">
        Copy CLI Pull Command
      </Button>
      <Button
        variant="primary"
        size="sm"
        icon={queued ? Check : CloudDownload}
        loading={pulling}
        onclick={() => void pull()}
        class="w-full"
      >
        {queued ? "Pull queued" : "Pull to Connected Node"}
      </Button>
    </div>
    {#if !canManage}
      <p class="flex items-center gap-1 text-[10px] text-muted-2">
        <Lock class="size-2.5 shrink-0" />
        Owner/admin key required to pull directly to a node.
      </p>
    {/if}
  </div>
</div>
