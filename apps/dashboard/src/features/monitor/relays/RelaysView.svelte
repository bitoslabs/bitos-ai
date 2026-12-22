<script lang="ts">
  import { Activity, AlertTriangle, Globe, Plus, Radio, RefreshCw } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import Card from "$components/Card.svelte";
  import EmptyState from "$components/EmptyState.svelte";
  import PageHeader from "$components/PageHeader.svelte";
  import StatusDot from "$components/StatusDot.svelte";
  import Toggle from "$components/Toggle.svelte";
  import { cn, copyText, formatNumber, shortKey } from "$lib/utils";
  import { relays } from "$state/relays.svelte";
  import { ui } from "$state/ui.svelte";
  import ClusterInviteCard from "./ClusterInviteCard.svelte";
  import RelayRow from "./RelayRow.svelte";
  import QuickIdentityCard from "./QuickIdentityCard.svelte";
  import { validateRelayInput } from "./relays-helpers";

  let relayInput = $state("");
  let addError = $state<string | null>(null);
  let probing = $state(false);
  let copiedUrl = $state<string | null>(null);
  let now = $state(Date.now());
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

</script>

<div class="space-y-5 sm:space-y-6">
  <PageHeader
    eyebrow="Monitor · Relay Network"
  title="Join Relay Manager"
  description="Add public or LAN Nostr relays, monitor live RTT and errors, apply Web-of-Trust filtering, and join cluster pools so discovery stays healthy."
  icon={Radio}
>
  {#snippet actions()}
    <Button
      variant="outline"
      size="sm"
      icon={RefreshCw}
      loading={probing}
      onclick={() => void probeAll()}
      title="Probe all enabled relays now"
    >
      Probe all relays
    </Button>
  {/snippet}
</PageHeader>

<div class="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
  <!-- Connected relays -->
  <div class="app-card p-4">
    <div class="flex items-center justify-between gap-2">
      <div class="flex items-center gap-2.5">
        <span class="icon-box size-8 shrink-0 border-transparent bg-accent-soft text-accent">
          <Radio class="size-4" />
        </span>
        <span class="dash-eyebrow">Connected relays</span>
      </div>
      <StatusDot state={relays.connectedCount > 0 ? "connected" : "offline"} pulse={relays.connectedCount > 0} />
    </div>
    <div class="mt-3 font-display text-[1.6rem] font-bold leading-none tracking-[-0.03em] tabular text-fg">
      {relays.connectedCount}<span class="text-sm font-medium text-muted">/{relays.enabledUrls.length}</span>
    </div>
    <p class="mt-1.5 text-[11px] text-muted">enabled relays currently reachable</p>
  </div>

  <!-- Periodic probes -->
  <div class="app-card p-4">
    <div class="flex items-center justify-between gap-2">
      <div class="flex items-center gap-2.5">
        <span class="icon-box size-8 shrink-0 border-transparent bg-surface-2 text-muted">
          <RefreshCw class="size-4" />
        </span>
        <span class="dash-eyebrow">Periodic probes</span>
      </div>
      <StatusDot state={relays.monitoring ? "ok" : "paused"} pulse={relays.monitoring} />
    </div>
    <div class="mt-3 font-display text-[1.6rem] font-bold leading-none tracking-[-0.03em] text-fg">
      {relays.monitoring ? "Active" : "Paused"}
    </div>
    <p class="mt-1.5 text-[11px] text-muted">
      {relays.monitoring ? "auto-probe every 20s · RTT history rolling" : "manual probe only"}
    </p>
  </div>

  <!-- Events per minute -->
  <div class="app-card p-4">
    <div class="flex items-center justify-between gap-2">
      <div class="flex items-center gap-2.5">
        <span class="icon-box size-8 shrink-0 border-transparent bg-info-soft text-[var(--info)]">
          <Activity class="size-4" />
        </span>
        <span class="dash-eyebrow">Events / min</span>
      </div>
      <Badge tone="muted">live</Badge>
    </div>
    <div class="mt-3 font-display text-[1.6rem] font-bold leading-none tracking-[-0.03em] tabular text-fg">
      {formatNumber(totalEventsPerMin)}
    </div>
    <p class="mt-1.5 text-[11px] text-muted">sum across enabled relays</p>
  </div>

  <!-- Cluster scope -->
  <div class="app-card p-4">
    <div class="flex items-center justify-between gap-2">
      <div class="flex items-center gap-2.5">
        <span class="icon-box size-8 shrink-0 border-transparent bg-surface-2 text-muted">
          <Globe class="size-4" />
        </span>
        <span class="dash-eyebrow">Cluster scope</span>
      </div>
      <Badge tone={relays.clusterNpub ? "accent" : "muted"}>{relays.clusterNpub ? "Scoped" : "Global"}</Badge>
    </div>
    <div class="mt-3 truncate font-display text-xl font-bold leading-none tracking-[-0.03em] text-fg" title={clusterScopeLabel}>
      {clusterScopeLabel}
    </div>
    <p class="mt-1.5 truncate text-[11px] text-muted">
      {relays.clusterNpub ? "Task Board & Fleet filtered to pool" : "all public pools visible"}
    </p>
  </div>
</div>

<div class="grid gap-4 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
  <Card
    title="Add relay"
    description="Accepts wss:// public relays and LAN ws:// relays such as ws://192.168.2.8:7777."
    icon={Plus}
  >
    <form
      class="space-y-2.5"
      onsubmit={(event) => {
        event.preventDefault();
        addRelay();
      }}
    >
      <label for="relay-url-input" class="block text-[11px] font-medium text-muted">Relay URL</label>
      <div class="flex flex-col gap-2 sm:flex-row">
        <input
          id="relay-url-input"
          class={cn("input min-w-0 flex-1 font-mono text-[12px]", addError && "!border-[var(--err-border)]")}
          placeholder="wss://relay.example.com or ws://192.168.2.8:7777"
          autocomplete="off"
          spellcheck="false"
          bind:value={relayInput}
          aria-invalid={addError ? "true" : "false"}
          aria-describedby={addError ? "relay-url-error" : "relay-url-hint"}
          oninput={() => {
            if (addError) addError = null;
          }}
        />
        <Button type="submit" variant="primary" icon={Plus}>
          Add relay
        </Button>
      </div>
      {#if addError}
        <p id="relay-url-error" class="flex items-start gap-1.5 text-[11px] text-[var(--err)]" role="alert">
          <AlertTriangle class="mt-0.5 size-3 shrink-0" />
          <span>{addError}</span>
        </p>
      {:else}
        <p id="relay-url-hint" class="text-[11px] leading-relaxed text-muted-2">
          Validation rejects empty, malformed, and non-WebSocket schemes. LAN <span class="font-mono">ws://</span> relays
          are allowed for local meshes.
        </p>
      {/if}
    </form>
    <div class="mt-4 flex items-start gap-2 rounded-[var(--radius-widget)] border border-line bg-[var(--info-soft)] px-3 py-2.5">
      <Radio class="mt-0.5 size-3.5 shrink-0 text-[var(--info)]" />
      <p class="text-[11px] leading-relaxed text-toned">
        <span class="font-semibold text-fg">Live discovery:</span> healthy read-enabled relays connect immediately and feed
        Marketplace discovery (kind:31990 service announcements and job events) without a page reload.
      </p>
    </div>
  </Card>

  <Card title="Filtering & probing" description="Applies to Nostr discovery and background relay health probes." icon={RefreshCw}>
    <div class="space-y-4">
      <Toggle
        checked={relays.wotEnabled}
        label="Web of Trust (WoT) filter"
        description="Only show requesters whose NIP-32 reputation labels (kind:1985) average 80% or higher. Unknown pubkeys are hidden while this is on."
        onchange={toggleWot}
      />
      <div class="border-t border-line"></div>
      <Toggle
        checked={relays.monitoring}
        label="Periodic relay probing"
        description="Probe all enabled relays every 20s and append RTT samples to the sparklines."
        onchange={toggleMonitoring}
      />
      <div class="flex flex-wrap items-center gap-2 pt-1">
        <span class="text-[11px] text-muted-2">
          {relays.enabledUrls.length} enabled · {relays.readUrls.length} read · {relays.writeUrls.length} write
        </span>
        <span class="text-[11px] text-muted-2">·</span>
        <span class="text-[11px] text-muted-2">Use “Probe all relays” above for an immediate check.</span>
      </div>
    </div>
  </Card>
</div>

<Card
  title="Relay fleet"
  description="Live connection state, RTT latency, events/min, last error, and rolling RTT history. Toggle a relay off to stop reading from it."
  icon={Radio}
>
  {#snippet actions()}
    <Badge tone={relays.connectedCount > 0 ? "ok" : "muted"}>
      {relays.connectedCount}/{relays.enabledUrls.length} connected
    </Badge>
    {#if relays.wotEnabled}
      <Badge tone="accent">WoT on</Badge>
    {/if}
  {/snippet}

  {#if relays.configs.length === 0}
    <EmptyState
      title="No relays configured"
      description="Add a public wss:// relay or a LAN relay such as ws://192.168.2.8:7777 to start discovering services and tasks."
      icon={Radio}
    />
  {:else}
    <div class="overflow-hidden rounded-[var(--radius-widget)] border border-line">
      <div
        class="hidden gap-3 border-b border-line bg-surface px-3 py-2 text-[10px] font-semibold uppercase tracking-wider text-muted-2 xl:grid xl:grid-cols-[minmax(0,1fr)_108px_72px_84px_104px_112px_34px] xl:items-center"
      >
        <span>Relay</span>
        <span>State</span>
        <span class="text-right">RTT</span>
        <span class="text-right">Events/min</span>
        <span>Last connected</span>
        <span>RTT history</span>
        <span class="sr-only">Remove</span>
      </div>

      {#each relays.configs as config (config.url)}
        <RelayRow
          {config}
          {now}
          {copiedUrl}
          onCopy={(url) => void copyRelayUrl(url)}
          onRemove={removeRelay}
          onToggle={toggleRelay}
        />
      {/each}
    </div>
    <p class="mt-3 text-[11px] leading-relaxed text-muted-2">
      Probes open a short-lived WebSocket and request <code class="font-mono text-toned">kind:0</code> with limit 0 to
      measure handshake RTT. Enabled read relays are also subscribed by the Task Board and Fleet views.
    </p>
  {/if}
</Card>

<div class="grid gap-4 lg:grid-cols-2">
  <ClusterInviteCard />
  <QuickIdentityCard />
</div>
</div>
