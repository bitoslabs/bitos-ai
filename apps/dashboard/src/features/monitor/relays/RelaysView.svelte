<script lang="ts">
  import { Activity, AlertTriangle, Download, Globe, Plus, Radio, RefreshCw, Upload } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import Card from "$components/Card.svelte";
  import EmptyState from "$components/EmptyState.svelte";
  import PageHeader from "$components/PageHeader.svelte";
  import StatusDot from "$components/StatusDot.svelte";
  import { cn, copyText, formatNumber, shortKey } from "$lib/utils";
  import { fetchNip65Relays, publishNip65Relays } from "$services/nostr-profile";
  import { auth } from "$state/auth.svelte";
  import { relays } from "$state/relays.svelte";
  import { ui } from "$state/ui.svelte";
  import ClusterInviteCard from "./ClusterInviteCard.svelte";
  import QuickIdentityCard from "./QuickIdentityCard.svelte";
  import RelayRow from "./RelayRow.svelte";
  import {
    type RelayFilter,
    relayMatchesFilter,
    validateRelayInput,
  } from "./relays-helpers";

  let relayInput = $state("");
  let addError = $state<string | null>(null);
  let probing = $state(false);
  let probingUrls = $state<Record<string, boolean>>({});
  let activeFilter = $state<RelayFilter>("all");
  let copiedUrl = $state<string | null>(null);
  let now = $state(Date.now());
  let syncingNip65 = $state(false);
  let publishingNip65 = $state(false);
  let copyTimer: ReturnType<typeof setTimeout> | null = null;

  $effect(() => {
    const timer = setInterval(() => {
      now = Date.now();
    }, 5000);
    return () => {
      clearInterval(timer);
      if (copyTimer) clearTimeout(copyTimer);
    };
  });

  const totalEventsPerMin = $derived(
    relays.enabledUrls.reduce((sum, url) => sum + relays.statusFor(url).eventsPerMin, 0),
  );
  const clusterScopeLabel = $derived(
    relays.clusterLabel ?? (relays.clusterNpub ? shortKey(relays.clusterNpub, 10) : "Global"),
  );
  const filterCounts = $derived.by(() => {
    let enabled = 0;
    let connected = 0;
    let issues = 0;
    for (const cfg of relays.configs) {
      const st = relays.statusFor(cfg.url);
      if (cfg.enabled) enabled += 1;
      if (cfg.enabled && st.state === "connected") connected += 1;
      if (relayMatchesFilter(cfg, st, "issues")) issues += 1;
    }
    return { all: relays.configs.length, enabled, connected, issues };
  });
  const filteredConfigs = $derived(
    relays.configs.filter((cfg) => relayMatchesFilter(cfg, relays.statusFor(cfg.url), activeFilter)),
  );
  const fleetBadgeTone = $derived(
    relays.connectedCount > 0 ? "ok" : relays.enabledUrls.length > 0 ? "warn" : "muted",
  );
  const filterOptions: Array<{ id: RelayFilter; label: string }> = [
    { id: "all", label: "All" },
    { id: "enabled", label: "Enabled" },
    { id: "connected", label: "Connected" },
    { id: "issues", label: "Issues" },
  ];

  function addRelay(): void {
    const url = relayInput.trim();
    const error = validateRelayInput(url);
    if (error) {
      addError = error;
      ui.toast("Invalid relay URL", { tone: "error", description: error, dedupeKey: "relay-invalid" });
      return;
    }
    if (relays.configs.some((c) => c.url === url)) {
      addError = "This relay is already in the list.";
      ui.toast("Relay already added", { tone: "warning", dedupeKey: "relay-dup" });
      return;
    }
    const added = relays.addRelay(url);
    if (added) {
      relayInput = "";
      addError = null;
      ui.toast("Relay added", {
        tone: "success",
        description: "Probing now — healthy relays feed discovery immediately.",
      });
    } else {
      addError = "Could not add relay — check the URL and try again.";
    }
  }

  function removeRelay(url: string): void {
    relays.removeRelay(url);
    if (copiedUrl === url) copiedUrl = null;
    ui.toast("Relay removed", { tone: "info", description: url });
  }

  function toggleRelay(url: string, enabled: boolean): void {
    relays.toggleRelay(url, enabled);
  }

  async function probeSingle(url: string): Promise<void> {
    if (probingUrls[url]) return;
    probingUrls = { ...probingUrls, [url]: true };
    try {
      await relays.probeOne(url);
    } finally {
      const next = { ...probingUrls };
      delete next[url];
      probingUrls = next;
    }
  }

  async function probeAll(): Promise<void> {
    if (probing) return;
    probing = true;
    try {
      await relays.probeAll();
      const connected = relays.connectedCount;
      const enabled = relays.enabledUrls.length;
      ui.toast("Relay probe finished", {
        tone: connected > 0 ? "success" : "warning",
        description: `${connected} of ${enabled} enabled relays connected.`,
        dedupeKey: "relay-probe",
      });
    } finally {
      probing = false;
    }
  }

  async function copyRelayUrl(url: string): Promise<void> {
    const ok = await copyText(url);
    if (!ok) {
      ui.toast("Copy failed", { tone: "error" });
      return;
    }
    copiedUrl = url;
    ui.toast("Relay URL copied", { tone: "success", dedupeKey: "relay-copy" });
    if (copyTimer) clearTimeout(copyTimer);
    copyTimer = setTimeout(() => {
      if (copiedUrl === url) copiedUrl = null;
    }, 1600);
  }

  function toggleWot(enabled: boolean): void {
    relays.setWot(enabled);
    ui.toast(enabled ? "WoT filter enabled" : "WoT filter disabled", {
      tone: "info",
      description: enabled
        ? "Discovery prioritises relays and pubkeys in your web of trust."
        : "Discovery accepts all relay events.",
      dedupeKey: "wot-toggle",
    });
  }

  function toggleMonitoring(enabled: boolean): void {
    if (enabled) {
      relays.startMonitoring(20_000);
      ui.toast("Periodic probing started", { tone: "info", dedupeKey: "monitor-toggle" });
    } else {
      relays.stopMonitoring();
      ui.toast("Periodic probing paused", { tone: "info", dedupeKey: "monitor-toggle" });
    }
  }

  async function syncNip65(): Promise<void> {
    if (!auth.pubkeyHex) {
      ui.authDialogOpen = true;
      ui.toast("Connect an identity first", { tone: "info", description: "Need a pubkey to fetch kind:10002." });
      return;
    }
    syncingNip65 = true;
    try {
      const entries = await fetchNip65Relays(auth.pubkeyHex, { relays: relays.readUrls });
      if (entries.length === 0) {
        ui.toast("No NIP-65 relay list found", { tone: "info" });
        return;
      }
      let added = 0;
      for (const entry of entries) {
        if (!relays.configs.some((c) => c.url === entry.url)) {
          if (relays.addRelay(entry.url, { read: entry.read, write: entry.write })) added += 1;
        }
      }
      ui.toast("NIP-65 relays synced", {
        tone: "success",
        description: `Found ${entries.length} relay${entries.length === 1 ? "" : "s"} (${added} new).`,
      });
    } catch (error) {
      ui.toast("NIP-65 sync failed", {
        tone: "error",
        description: error instanceof Error ? error.message : "Could not fetch kind:10002.",
      });
    } finally {
      syncingNip65 = false;
    }
  }

  async function publishNip65(): Promise<void> {
    if (!auth.permissions.canSign) {
      ui.authDialogOpen = true;
      ui.toast("Sign in required", { tone: "info", description: "Connect a signer to publish kind:10002." });
      return;
    }
    const entries = relays.configs
      .filter((c) => c.enabled)
      .map((c) => ({ url: c.url, read: c.read, write: c.write }));
    publishingNip65 = true;
    try {
      await publishNip65Relays({
        entries,
        targetRelays: relays.writeUrls.length > 0 ? relays.writeUrls : relays.readUrls,
        signEvent: (event) => auth.signEvent(event),
      });
      ui.toast("Published NIP-65 relay list", {
        tone: "success",
        description: `${entries.length} relay${entries.length === 1 ? "" : "s"} broadcast as kind:10002.`,
      });
    } catch (error) {
      ui.toast("NIP-65 publish failed", {
        tone: "error",
        description: error instanceof Error ? error.message : "Could not publish kind:10002.",
      });
    } finally {
      publishingNip65 = false;
    }
  }
</script>

<div class="space-y-4 sm:space-y-5">
  <PageHeader
    eyebrow="Monitor · Relay Network"
    title="Relay Manager"
    description="Manage public and LAN Nostr relays, monitor live RTT latency, and filter discovery."
    icon={Radio}
  >
    {#snippet actions()}
      <Button
        variant="outline"
        size="sm"
        icon={Download}
        loading={syncingNip65}
        onclick={() => void syncNip65()}
        title="Import relays from NIP-65 kind:10002"
      >
        Sync NIP-65
      </Button>
      <Button
        variant="outline"
        size="sm"
        icon={Upload}
        loading={publishingNip65}
        onclick={() => void publishNip65()}
        title="Publish enabled relays as NIP-65 kind:10002"
      >
        Publish list
      </Button>
      <Button
        variant="outline"
        size="sm"
        icon={RefreshCw}
        loading={probing}
        onclick={() => void probeAll()}
        title="Probe all enabled relays now"
      >
        Probe all
      </Button>
    {/snippet}
  </PageHeader>

  <!-- Compact KPI summary strip -->
  <div class="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
    <div class="app-card flex items-center justify-between gap-3 px-4 py-3">
      <div class="flex min-w-0 items-center gap-3">
        <span class="icon-box size-8 shrink-0 border-transparent bg-accent-soft text-accent">
          <Radio class="size-4" />
        </span>
        <div class="min-w-0">
          <div class="dash-eyebrow">Connected</div>
          <div class="font-display text-lg font-bold leading-tight tracking-[-0.02em] tabular text-fg">
            {relays.connectedCount}<span class="text-xs font-medium text-muted">/{relays.enabledUrls.length}</span>
          </div>
        </div>
      </div>
      <StatusDot state={relays.connectedCount > 0 ? "connected" : "offline"} pulse={relays.connectedCount > 0} />
    </div>

    <div class="app-card flex items-center justify-between gap-3 px-4 py-3">
      <div class="flex min-w-0 items-center gap-3">
        <span class="icon-box size-8 shrink-0 border-transparent bg-surface-2 text-muted">
          <RefreshCw class="size-4" />
        </span>
        <div class="min-w-0">
          <div class="dash-eyebrow">Auto-probe</div>
          <div class="font-display text-lg font-bold leading-tight tracking-[-0.02em] text-fg">
            {relays.monitoring ? "Every 20s" : "Paused"}
          </div>
        </div>
      </div>
      <StatusDot state={relays.monitoring ? "ok" : "paused"} pulse={relays.monitoring} />
    </div>

    <div class="app-card flex items-center justify-between gap-3 px-4 py-3">
      <div class="flex min-w-0 items-center gap-3">
        <span class="icon-box size-8 shrink-0 border-transparent bg-info-soft text-[var(--info)]">
          <Activity class="size-4" />
        </span>
        <div class="min-w-0">
          <div class="dash-eyebrow">Events / min</div>
          <div class="font-display text-lg font-bold leading-tight tracking-[-0.02em] tabular text-fg">
            {formatNumber(totalEventsPerMin)}
          </div>
        </div>
      </div>
      <Badge tone="muted">live</Badge>
    </div>

    <div class="app-card flex items-center justify-between gap-3 px-4 py-3">
      <div class="flex min-w-0 items-center gap-3">
        <span class="icon-box size-8 shrink-0 border-transparent bg-surface-2 text-muted">
          <Globe class="size-4" />
        </span>
        <div class="min-w-0">
          <div class="dash-eyebrow">Cluster scope</div>
          <div
            class="truncate font-display text-lg font-bold leading-tight tracking-[-0.02em] text-fg"
            title={clusterScopeLabel}
          >
            {clusterScopeLabel}
          </div>
        </div>
      </div>
      <Badge tone={relays.clusterNpub ? "accent" : "muted"}>{relays.clusterNpub ? "Scoped" : "Global"}</Badge>
    </div>
  </div>

  <!-- Primary workspace: Add relay + Filters/Controls + Live Fleet Table -->
  <Card
    title="Relay fleet"
    description="Add public wss:// or LAN ws:// relays. Toggle a relay off to pause reading, writing, and probes."
    icon={Radio}
  >
    {#snippet actions()}
      <span class="hidden text-[11px] text-muted-2 sm:inline">
        {relays.readUrls.length} read · {relays.writeUrls.length} write
      </span>
      <Badge tone={fleetBadgeTone}>
        {relays.connectedCount}/{relays.enabledUrls.length} connected
      </Badge>
    {/snippet}

    <!-- Inline add relay bar -->
    <form
      class="mb-4 space-y-1.5"
      onsubmit={(event) => {
        event.preventDefault();
        addRelay();
      }}
    >
      <div class="flex flex-col gap-2 sm:flex-row">
        <input
          id="relay-url-input"
          class={cn("input min-w-0 flex-1 font-mono text-[12px]", addError && "!border-[var(--err-border)]")}
          placeholder="Add relay URL — e.g. wss://relay.example.com or ws://192.168.2.8:7777"
          aria-label="Relay URL"
          autocomplete="off"
          spellcheck="false"
          bind:value={relayInput}
          aria-invalid={addError ? "true" : "false"}
          aria-describedby={addError ? "relay-url-error" : undefined}
          oninput={() => {
            if (addError) addError = null;
          }}
        />
        <Button type="submit" variant="primary" size="sm" icon={Plus} class="shrink-0">
          Add relay
        </Button>
      </div>
      {#if addError}
        <p id="relay-url-error" class="flex items-start gap-1.5 text-[11px] text-[var(--err)]" role="alert">
          <AlertTriangle class="mt-0.5 size-3 shrink-0" />
          <span>{addError}</span>
        </p>
      {/if}
    </form>

    <!-- Single-row toolbar: filter pills + compact inline switches -->
    <div class="mb-3 flex flex-wrap items-center justify-between gap-2.5 border-y border-line/70 py-2.5">
      <div class="flex flex-wrap items-center gap-1.5" role="tablist" aria-label="Filter relays">
        {#each filterOptions as opt (opt.id)}
          <button
            type="button"
            role="tab"
            aria-selected={activeFilter === opt.id}
            class={cn(
              "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium transition-colors",
              activeFilter === opt.id
                ? "border-accent bg-accent-soft text-accent"
                : "border-line bg-surface text-muted hover:bg-surface-2 hover:text-fg",
            )}
            onclick={() => (activeFilter = opt.id)}
          >
            <span>{opt.label}</span>
            <span class="tabular text-[10px] opacity-75">{filterCounts[opt.id]}</span>
          </button>
        {/each}
      </div>

      <div class="flex flex-wrap items-center gap-3">
        <button
          type="button"
          role="switch"
          aria-checked={relays.wotEnabled}
          class={cn(
            "inline-flex items-center gap-2 rounded-full border px-2.5 py-1 text-[11px] font-medium transition-colors",
            relays.wotEnabled
              ? "border-accent bg-accent-soft text-accent"
              : "border-line bg-surface text-muted hover:bg-surface-2 hover:text-fg",
          )}
          title="Only show requesters with NIP-32 reputation >= 80%"
          onclick={() => toggleWot(!relays.wotEnabled)}
        >
          <span
            class={cn(
              "inline-block size-1.5 rounded-full",
              relays.wotEnabled ? "bg-accent" : "bg-muted-2",
            )}
          ></span>
          <span>WoT filter</span>
        </button>

        <button
          type="button"
          role="switch"
          aria-checked={relays.monitoring}
          class={cn(
            "inline-flex items-center gap-2 rounded-full border px-2.5 py-1 text-[11px] font-medium transition-colors",
            relays.monitoring
              ? "border-[var(--ok-border)] bg-[var(--ok-soft)] text-[var(--ok)]"
              : "border-line bg-surface text-muted hover:bg-surface-2 hover:text-fg",
          )}
          title="Probe all enabled relays every 20 seconds"
          onclick={() => toggleMonitoring(!relays.monitoring)}
        >
          <span
            class={cn(
              "inline-block size-1.5 rounded-full",
              relays.monitoring ? "bg-[var(--ok)]" : "bg-muted-2",
            )}
          ></span>
          <span>Auto-probe 20s</span>
        </button>
      </div>
    </div>

    {#if relays.configs.length === 0}
      <EmptyState
        title="No relays configured"
        description="Add a public wss:// relay or a LAN relay such as ws://192.168.2.8:7777 to start discovering services and tasks."
        icon={Radio}
      />
    {:else if filteredConfigs.length === 0}
      <EmptyState
        title="No matching relays"
        description="No relays match the selected filter right now."
        icon={Radio}
      >
        <Button variant="outline" size="sm" onclick={() => (activeFilter = "all")}>
          Show all relays
        </Button>
      </EmptyState>
    {:else}
      <div class="overflow-hidden rounded-[var(--radius-widget)] border border-line">
        <div
          class="hidden gap-3 border-b border-line bg-surface px-3 py-2 text-[10px] font-semibold uppercase tracking-wider text-muted-2 xl:grid xl:grid-cols-[minmax(0,1fr)_116px_84px_80px_102px_124px_76px] xl:items-center"
        >
          <span>Relay</span>
          <span>State</span>
          <span class="text-right">RTT</span>
          <span class="text-right">Events/min</span>
          <span>Last connected</span>
          <span>RTT history</span>
          <span class="text-right">Actions</span>
        </div>

        {#each filteredConfigs as config (config.url)}
          <RelayRow
            {config}
            {now}
            {copiedUrl}
            probing={Boolean(probingUrls[config.url])}
            onCopy={(url) => void copyRelayUrl(url)}
            onProbe={(url) => void probeSingle(url)}
            onRemove={removeRelay}
            onToggle={toggleRelay}
          />
        {/each}
      </div>
    {/if}

    <div class="mt-3 flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted-2">
      <span>
        Healthy read relays feed Marketplace discovery live.
      </span>
      <div class="flex flex-wrap items-center gap-3">
        <span class="inline-flex items-center gap-1">
          <span class="inline-block size-1.5 rounded-full bg-[var(--ok)]"></span>&lt;150 ms
        </span>
        <span class="inline-flex items-center gap-1">
          <span class="inline-block size-1.5 rounded-full bg-[var(--warn)]"></span>150–400 ms
        </span>
        <span class="inline-flex items-center gap-1">
          <span class="inline-block size-1.5 rounded-full bg-[var(--err)]"></span>&gt;400 ms / failed
        </span>
      </div>
    </div>
  </Card>

  <!-- Secondary configuration: Cluster scope + Identity -->
  <div class="grid gap-4 lg:grid-cols-2">
    <ClusterInviteCard />
    <QuickIdentityCard />
  </div>
</div>
