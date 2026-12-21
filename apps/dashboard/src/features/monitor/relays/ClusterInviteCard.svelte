<script lang="ts">
  import { AlertTriangle, LogOut, Ticket, Users } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import Card from "$components/Card.svelte";
  import CopyField from "$components/CopyField.svelte";
  import { shortKey } from "$lib/utils";
  import { relays } from "$state/relays.svelte";
  import { ui } from "$state/ui.svelte";
  import { parseClusterInvite } from "./relays-helpers";

  let raw = $state("");
  let error = $state<string | null>(null);
  let joining = $state(false);

  function join(): void {
    const result = parseClusterInvite(raw);
    if (!result.ok) {
      error = result.error;
      ui.toast("Invalid cluster invite", { tone: "error", description: result.error, dedupeKey: "cluster-invalid" });
      return;
    }
    error = null;
    joining = true;
    try {
      const { invite } = result;
      relays.joinCluster(invite.cluster_npub, invite.label ?? undefined);
      let added = 0;
      for (const url of invite.relays) {
        if (relays.addRelay(url)) added += 1;
      }
      if (invite.relays.length > 0 || invite.ignoredRelays.length > 0) {
        const parts: string[] = [];
        if (invite.relays.length > 0) parts.push(`${added} of ${invite.relays.length} invite relays added`);
        if (invite.ignoredRelays.length > 0) parts.push(`${invite.ignoredRelays.length} invalid relay entries skipped`);
        ui.toast("Invite relays processed", {
          tone: added > 0 || invite.relays.length === 0 ? "success" : "warning",
          description: parts.join(" · "),
          dedupeKey: "cluster-relays",
        });
      }
      raw = "";
    } finally {
      joining = false;
    }
  }

  function leave(): void {
    relays.leaveCluster();
    ui.toast("Reset to global view", {
      tone: "info",
      description: "Cluster scope cleared for Task Board and Fleet Monitor.",
      dedupeKey: "cluster-left",
    });
  }

  const clusterDisplay = $derived(
    relays.clusterLabel ?? (relays.clusterNpub ? shortKey(relays.clusterNpub, 10) : null),
  );
</script>

<Card
  title="Cluster / Pool invite"
  description="Join a pool with a cluster npub or invite ticket. Scopes the Task Board and Fleet Monitor to that pool; Marketplace discovery stays global."
  icon={Users}
  class="min-w-0"
>
  {#if relays.clusterNpub}
    <div class="mb-4 rounded-[var(--radius-widget)] border border-line bg-[var(--accent-soft)] p-3.5">
      <div class="flex flex-wrap items-center gap-2">
        <Badge tone="accent">Scoped cluster</Badge>
        {#if relays.clusterLabel}
          <span class="font-display text-sm font-semibold text-fg">{relays.clusterLabel}</span>
        {/if}
        <span class="text-[11px] text-muted">Task Board &amp; Fleet scoped</span>
      </div>
      <div class="mt-2.5 flex flex-col gap-2 sm:flex-row sm:items-end">
        <CopyField value={relays.clusterNpub} label="Cluster npub" truncate class="min-w-0 flex-1" />
        <Button variant="outline" size="sm" icon={LogOut} onclick={leave} class="shrink-0">
          Leave / Reset to global
        </Button>
      </div>
      <p class="mt-2 text-[11px] leading-relaxed text-muted">
        Nodes and tasks are filtered to <span class="font-mono text-toned">{clusterDisplay ?? "this pool"}</span> in Task
        Board and Fleet. Use reset to return to the global network view.
      </p>
    </div>
  {/if}

  <form
    class="space-y-2.5"
    onsubmit={(event) => {
      event.preventDefault();
      join();
    }}
  >
    <label for="cluster-invite-input" class="block text-[11px] font-medium text-muted">
      Cluster npub or invite JSON ticket
    </label>
    <textarea
      id="cluster-invite-input"
      class="input h-auto min-h-[84px] resize-y py-2 font-mono text-[11.5px] leading-relaxed"
      rows="3"
      placeholder={'npub1…  or  {"cluster_npub":"npub1…","label":"Local Pool","relays":["wss://relay.example.com"]}'}
      spellcheck="false"
      autocomplete="off"
      bind:value={raw}
      oninput={() => {
        if (error) error = null;
      }}
    ></textarea>
    {#if error}
      <p class="flex items-start gap-1.5 text-[11px] text-[var(--err)]" role="alert">
        <AlertTriangle class="mt-0.5 size-3 shrink-0" />
        <span>{error}</span>
      </p>
    {/if}
    <div class="flex flex-wrap items-center justify-between gap-2">
      <p class="text-[11px] leading-relaxed text-muted-2">
        Ticket fields: <code class="font-mono text-toned">cluster_npub</code> (required),
        <code class="font-mono text-toned">label</code>, <code class="font-mono text-toned">relays[]</code>. Plain
        <code class="font-mono text-toned">npub1…</code> is also accepted.
      </p>
      <Button
        type="submit"
        variant="primary"
        size="sm"
        icon={relays.clusterNpub ? Ticket : Users}
        loading={joining}
        disabled={joining}
      >
        {relays.clusterNpub ? "Switch cluster" : "Join cluster"}
      </Button>
    </div>
  </form>
</Card>
