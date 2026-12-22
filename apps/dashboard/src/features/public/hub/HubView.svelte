<script lang="ts">
  import { Boxes, Database, Layers, Package, PackagePlus, Scale, Search, X } from "@lucide/svelte";
  import type { Component } from "svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import EmptyState from "$components/EmptyState.svelte";
  import PageHeader from "$components/PageHeader.svelte";
  import { cn, formatBytes, formatNumber } from "$lib/utils";
  import { hub } from "$state/hub.svelte";
  import HubDetailDrawer from "./HubDetailDrawer.svelte";
  import HubItemCard from "./HubItemCard.svelte";
  import PublishManifestModal from "./PublishManifestModal.svelte";
  import StatTile from "$components/StatTile.svelte";
  import {
    filterHubItems,
    HUB_PROVENANCE_NOTE,
    HUB_TYPES,
    licenseOptions,
    tagOptions,
    validateHubItems,
    type HubFilters,
    type HubTypeFilter,
  } from "./hub-helpers";

  let query = $state("");
  let typeFilter = $state<HubTypeFilter>("all");
  let licenseFilter = $state("all");
  let activeTag = $state<string | null>(null);
  let selectedId = $state<string | null>(null);
  let detailOpen = $state(false);
  let publishOpen = $state(false);

  const validated = $derived(validateHubItems(hub.all));
  const items = $derived(validated.items);
  const licenses = $derived(licenseOptions(items));
  const tags = $derived(tagOptions(items));
  const filters = $derived<HubFilters>({ query, type: typeFilter, license: licenseFilter, tag: activeTag });
  const filtered = $derived(filterHubItems(items, filters));
  const selectedItem = $derived(items.find((item) => item.id === selectedId) ?? null);

  const stats = $derived({
    total: items.length,
    models: items.filter((item) => item.type === "model").length,
    datasets: items.filter((item) => item.type === "dataset").length,
    loras: items.filter((item) => item.type === "lora").length,
    totalBytes: items.reduce((sum, item) => sum + item.sizeBytes, 0),
  });

  const hasActiveFilters = $derived(
    query.trim() !== "" || typeFilter !== "all" || licenseFilter !== "all" || activeTag !== null,
  );

  const kpiTiles: Array<{ label: string; value: string; sub: string; icon: Component<any>; tone: string }> = $derived([
    {
      label: "Artifacts",
      value: formatNumber(stats.total),
      sub: `${formatBytes(stats.totalBytes)} indexed · schema verified`,
      icon: Package,
      tone: "text-accent bg-accent-soft",
    },
    {
      label: "Models",
      value: formatNumber(stats.models),
      sub: "pull with SHA-256 verify",
      icon: Boxes,
      tone: "text-accent-2 bg-info-soft",
    },
    {
      label: "Datasets",
      value: formatNumber(stats.datasets),
      sub: "with provenance manifests",
      icon: Database,
      tone: "text-[var(--info)] bg-info-soft",
    },
    {
      label: "LoRA adapters",
      value: formatNumber(stats.loras),
      sub: "Swarm-mergeable adapters",
      icon: Layers,
      tone: "text-[var(--ok)] bg-ok-soft",
    },
  ]);

  function resetFilters(): void {
    query = "";
    typeFilter = "all";
    licenseFilter = "all";
    activeTag = null;
  }

  function toggleTag(tag: string): void {
    activeTag = activeTag === tag ? null : tag;
  }

  function openDetails(item: (typeof items)[number]): void {
    selectedId = item.id;
    detailOpen = true;
  }
</script>

<div class="space-y-5 sm:space-y-6">
  <PageHeader
    eyebrow="Public · Model Hub"
    title="Model, Dataset & LoRA Hub"
    description="Browse community models, datasets and LoRA adapters with Blossom SHA-256 metadata and ADR-006 provenance. Copy a verified CLI pull command or pull straight to a connected owner node."
    icon={Package}
  >
    {#snippet actions()}
      {#if hub.demoMode}
        <Badge tone="warn">Demo index</Badge>
      {:else}
        <Badge tone="ok">Live relay index</Badge>
      {/if}
      <Badge tone="ok">{items.length} schema-verified</Badge>
      {#if validated.rejected > 0}
        <Badge tone="err">{validated.rejected} invalid dropped</Badge>
      {/if}
      <Button variant="primary" size="sm" icon={PackagePlus} onclick={() => (publishOpen = true)}>
        Publish manifest
      </Button>
    {/snippet}
  </PageHeader>

  <div class="grid grid-cols-2 gap-3 lg:grid-cols-4">
    {#each kpiTiles as tile (tile.label)}
      <StatTile label={tile.label} value={tile.value} sub={tile.sub} icon={tile.icon} tone={tile.tone} />
    {/each}
  </div>

  <details class="group rounded-[var(--radius-widget)] border border-line bg-surface px-3.5 py-2 text-[11px] leading-relaxed text-muted">
    <summary class="flex cursor-pointer list-none items-center gap-2 font-semibold text-toned select-none">
      <Scale class="size-3.5 shrink-0 text-accent-2" />
      <span>Provenance &amp; licensing</span>
      <span class="ml-auto text-[10px] font-medium text-muted-2 group-open:hidden">Show</span>
      <span class="ml-auto hidden text-[10px] font-medium text-muted-2 group-open:inline">Hide</span>
    </summary>
    <p class="mt-2 border-t border-line pt-2">{HUB_PROVENANCE_NOTE}</p>
  </details>

  <div class="app-card space-y-3 p-3 sm:p-4">
    <div class="flex flex-col gap-2 md:flex-row md:items-center">
      <div class="relative min-w-0 flex-1">
        <Search class="pointer-events-none absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-muted-2" />
        <input
          class="input !pl-8"
          placeholder="Search models, datasets, adapters, SHA-256, tags…"
          aria-label="Search hub artifacts"
          bind:value={query}
        />
      </div>
      <select class="input md:w-[220px]" aria-label="Filter by license" bind:value={licenseFilter}>
        <option value="all">All licenses</option>
        {#each licenses as license (license)}
          <option value={license}>{license}</option>
        {/each}
      </select>
    </div>

    <div class="flex flex-wrap items-center gap-1.5" role="group" aria-label="Filter by artifact type">
      {#each HUB_TYPES as option (option.value)}
        <button
          type="button"
          class={cn(
            "rounded-full border px-3 py-1 text-[11px] font-semibold transition-colors",
            typeFilter === option.value
              ? "border-[var(--accent-border)] bg-accent-soft text-accent"
              : "border-line bg-surface text-muted hover:text-fg",
          )}
          aria-pressed={typeFilter === option.value}
          onclick={() => (typeFilter = option.value)}
        >
          {option.label}
        </button>
      {/each}
    </div>

    {#if tags.length > 0}
      <div class="flex flex-wrap items-center gap-1.5 border-t border-line pt-3">
        <span class="mr-1 text-[10px] font-semibold uppercase tracking-wider text-muted-2">Tags</span>
        {#each tags as tag (tag)}
          <button
            type="button"
            class={cn(
              "rounded-full border px-2.5 py-0.5 font-mono text-[10.5px] transition-colors",
              activeTag === tag
                ? "border-[var(--accent-border)] bg-accent-soft text-accent"
                : "border-line bg-surface text-muted hover:text-fg",
            )}
            aria-pressed={activeTag === tag}
            onclick={() => toggleTag(tag)}
          >
            #{tag}
          </button>
        {/each}
      </div>
    {/if}
  </div>

  <div class="flex flex-wrap items-center justify-between gap-2">
    <p class="text-[11.5px] text-muted">
      Showing <span class="font-semibold text-fg tabular">{filtered.length}</span> of
      <span class="font-semibold text-fg tabular">{items.length}</span> artifacts
      {#if activeTag}
        <span class="ml-1">· tag <span class="font-mono text-accent">#{activeTag}</span></span>
      {/if}
    </p>
    {#if hasActiveFilters}
      <Button variant="ghost" size="sm" icon={X} onclick={resetFilters}>Reset filters</Button>
    {/if}
  </div>

  {#if filtered.length === 0}
    <EmptyState
      title="No artifacts match your filters"
      description="Try a different search term, clear the tag chip, or widen the type and license filters."
      icon={Package}
    >
      <Button variant="outline" size="sm" icon={X} onclick={resetFilters}>Reset filters</Button>
    </EmptyState>
  {:else}
    <div class="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
      {#each filtered as item (item.id)}
        <HubItemCard {item} ondetails={openDetails} />
      {/each}
    </div>
  {/if}
</div>

<HubDetailDrawer bind:open={detailOpen} item={selectedItem} />
<PublishManifestModal bind:open={publishOpen} />
