<script lang="ts">
  import {
    Activity,
    Clock,
    Layers,
    ListChecks,
    MapPin,
    MessageSquare,
    ShieldCheck,
    Sparkles,
    Zap,
  } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import CopyField from "$components/CopyField.svelte";
  import Drawer from "$components/Drawer.svelte";
  import StatusDot from "$components/StatusDot.svelte";
  import { router } from "$lib/router.svelte";
  import type { NodeListing } from "$lib/types";
  import { cn, formatAgo, formatBps, formatNumber, isValidHexPubkey } from "$lib/utils";
  import { ui } from "$state/ui.svelte";
  import {
    hardwareLabel,
    isFreeNode,
    modeLabel,
    nodeCapabilities,
    nodeStatusDot,
    nodeStatusLabel,
    reliabilityColor,
    reliabilityWidth,
    serviceLabel,
  } from "./marketplace-helpers";

  let {
    open = $bindable(false),
    node = null,
  }: {
    open?: boolean;
    node?: NodeListing | null;
  } = $props();

  const free = $derived(node ? isFreeNode(node) : false);
  const capabilities = $derived(node ? nodeCapabilities(node) : []);

  function chatHere(): void {
    if (!node) return;
    try {
      sessionStorage.setItem(
        "bitos.chat.target",
        JSON.stringify({ type: "node", id: node.id, name: node.name, e2ee: false }),
      );
    } catch {
      // storage may be unavailable in private mode
    }
    open = false;
    router.navigate("/chat");
    ui.toast("Chat target selected", { tone: "info", description: node.name, dedupeKey: "chat-target" });
  }

  function submitTask(): void {
    if (!node) return;
    try {
      sessionStorage.setItem(
        "bitos.tasks.prefill",
        JSON.stringify({
          service: node.service,
          node: node.name,
          ...(isValidHexPubkey(node.npub)
            ? { providerPubkey: node.npub.toLowerCase(), providerName: node.name }
            : {}),
        }),
      );
    } catch {
      // storage may be unavailable in private mode
    }
    open = false;
    router.navigate("/tasks");
    ui.toast("Task form prefilled", {
      tone: "info",
      description: `${serviceLabel(node.service)} · ${node.name}`,
      dedupeKey: "task-prefill",
    });
  }
</script>

<Drawer
  bind:open
  title={node?.name ?? "Node details"}
  description={node ? `${serviceLabel(node.service)} · ${hardwareLabel(node.hardware)}` : ""}
  width="max-w-lg"
>
  {#snippet footer()}
    {#if node}
      <Button variant="outline" icon={ListChecks} onclick={submitTask}>Submit Task</Button>
      <Button variant="primary" icon={MessageSquare} onclick={chatHere}>Chat here</Button>
    {/if}
  {/snippet}

  {#if node}
    <div class="space-y-5">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div class="flex flex-wrap items-center gap-1.5">
          <Badge tone={node.mode === "free" ? "accent" : node.mode === "pool" ? "info" : "default"}>
            {node.mode === "free" ? "FREE" : node.mode === "pool" ? "POOL / SWARM" : node.mode === "paid" ? "PAID" : "UNLISTED"}
          </Badge>
          <Badge>{serviceLabel(node.service)}</Badge>
          <Badge>{hardwareLabel(node.hardware)}</Badge>
        </div>
        <StatusDot state={nodeStatusDot(node.status)} label={nodeStatusLabel(node.status)} />
      </div>

      <div class="flex flex-wrap items-center gap-3 text-[11px] text-muted">
        {#if node.region}
          <span class="inline-flex items-center gap-1">
            <MapPin class="size-3" />
            {node.region}
          </span>
        {/if}
        <span class="inline-flex items-center gap-1">
          <Clock class="size-3" />
          Updated {formatAgo(node.updatedAt)}
        </span>
        {#if node.source === "nostr"}
          <Badge tone="muted">kind:31990</Badge>
        {:else if node.source === "api"}
          <Badge tone="muted">/v1/marketplace/workers</Badge>
        {:else if node.source === "merged"}
          <Badge tone="muted">kind:31990 + API</Badge>
        {/if}
      </div>

      <div
        class={cn(
          "rounded-[var(--radius-widget)] border px-4 py-3.5",
          free ? "border-[var(--accent-border)] bg-accent-soft" : "border-line bg-surface",
        )}
      >
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div class="flex flex-wrap items-baseline gap-2">
            {#if free}
              <span class="font-display text-2xl font-bold leading-none text-accent">FREE</span>
              <span class="text-xs font-medium text-muted">0 sats · {node.unit}</span>
            {:else}
              <span class="font-display text-2xl font-bold leading-none text-fg tabular">
                {formatNumber(node.priceSats)}
              </span>
              <span class="text-xs font-medium text-muted">sats · {node.unit}</span>
            {/if}
          </div>
          <span class="inline-flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wide text-muted">
            {#if free}
              <Sparkles class="size-3 text-accent" />
            {:else if node.mode === "pool"}
              <Layers class="size-3 text-[var(--info)]" />
            {:else}
              <Zap class="size-3 text-accent" />
            {/if}
            {modeLabel(node.mode)}
          </span>
        </div>
        <p class="mt-2 text-[11px] leading-relaxed text-muted">
          {#if free}
            Free community capacity — no sats required. Reputation and idle-guard thresholds still apply.
          {:else if node.mode === "pool"}
            Pooled Swarm worker — bid is split across verified chunks and settled proportionally per chunk.
          {:else}
            Paid provider — {formatNumber(node.priceSats)} sats billed {node.unit}; escrow settles on verified result.
          {/if}
        </p>
      </div>

      <div class="grid grid-cols-2 gap-3">
        <div class="rounded-[var(--radius-widget-sm)] border border-line bg-surface p-3">
          <div class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Latency</div>
          <div class="mt-1 font-mono text-sm font-semibold text-fg tabular">
            {node.latencyMs !== null ? `${formatNumber(node.latencyMs)} ms` : "—"}
          </div>
        </div>
        <div class="rounded-[var(--radius-widget-sm)] border border-line bg-surface p-3">
          <div class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Pricing unit</div>
          <div class="mt-1 font-mono text-sm font-semibold text-fg">{node.unit}</div>
        </div>
      </div>

      <div>
        <div class="mb-1.5 flex items-baseline justify-between gap-2">
          <span class="text-[11px] font-semibold text-fg">Reputation score</span>
          <span class="font-mono text-xs font-semibold text-fg tabular">
            {formatBps(node.reliabilityBps)} · {formatNumber(node.reliabilityBps)} bps
          </span>
        </div>
        <div class="h-2 w-full overflow-hidden rounded-full bg-surface-2" aria-hidden="true">
          <div
            class="h-full rounded-full"
            style:width={reliabilityWidth(node.reliabilityBps)}
            style:background={reliabilityColor(node.reliabilityBps)}
          ></div>
        </div>
        <p class="mt-1.5 text-[11px] text-muted-2">
          Reliability is tracked in basis points from settled jobs and feedback events.
        </p>
      </div>

      <div class="space-y-2">
        <h3 class="flex items-center gap-1.5 text-xs font-semibold text-fg">
          <ShieldCheck class="size-3.5 text-accent" />
          Advertised models
        </h3>
        {#if node.models.length > 0}
          <div class="flex flex-wrap gap-1.5">
            {#each node.models as model (model)}
              <span class="rounded-full border border-line bg-surface px-2 py-0.5 font-mono text-[10.5px] text-toned">
                {model}
              </span>
            {/each}
          </div>
        {:else}
          <p class="text-[11px] text-muted-2">No models advertised for this service.</p>
        {/if}
        {#if node.quantizations.length > 0}
          <div class="flex flex-wrap items-center gap-1.5 pt-1">
            <span class="text-[10px] font-semibold uppercase tracking-wider text-muted-2">Quantizations</span>
            {#each node.quantizations as quant (quant)}
              <Badge tone="muted">{quant}</Badge>
            {/each}
          </div>
        {/if}
      </div>

      <div class="space-y-2">
        <h3 class="flex items-center gap-1.5 text-xs font-semibold text-fg">
          <Activity class="size-3.5 text-accent-2" />
          Capabilities
        </h3>
        <div class="flex flex-wrap gap-1.5">
          {#each capabilities as cap (cap)}
            <Badge tone="info">{cap}</Badge>
          {/each}
        </div>
      </div>

      <div class="space-y-2">
        <h3 class="text-xs font-semibold text-fg">npub / endpoint</h3>
        <CopyField value={node.npub} label="Provider identifier" />
        <CopyField value={node.id} label="Node id" />
      </div>
    </div>
  {/if}
</Drawer>
