<script lang="ts">
  import { Check, Copy, Download, ShieldCheck } from "@lucide/svelte";
  import Button from "$components/Button.svelte";
  import CodeBlock from "$components/CodeBlock.svelte";
  import SettingsRow from "$components/SettingsRow.svelte";
  import SettingsSection from "$components/SettingsSection.svelte";
  import { copyText, downloadText } from "$lib/utils";
  import { auth } from "$state/auth.svelte";
  import { jobs } from "$state/jobs.svelte";
  import { nodes } from "$state/nodes.svelte";
  import { relays } from "$state/relays.svelte";
  import { ui } from "$state/ui.svelte";
  import { buildDiagnostics, diagnosticsJson, type DiagnosticsInput } from "./settings-helpers";

  const APP_VERSION = "0.1.0";
  let copied = $state(false);

  const input = $derived<DiagnosticsInput>({
    appVersion: APP_VERSION,
    generatedAt: new Date().toISOString(),
    activeEndpointId: auth.activeEndpointId,
    endpoints: auth.endpoints.map((endpoint) => ({
      id: endpoint.id,
      label: endpoint.label,
      baseUrl: endpoint.baseUrl,
      scope: endpoint.scope ?? null,
      active: endpoint.id === auth.activeEndpointId,
      apiKeyInSession: Boolean(auth.apiKeys[endpoint.id]),
    })),
    identity: {
      mode: auth.mode,
      npub: auth.npub,
      nip07Available: auth.nip07Available,
      role: auth.permissions.role,
      canManageNode: auth.permissions.canManageNode,
      canPay: auth.permissions.canPay,
      canSign: auth.permissions.canSign,
    },
    nodeHealth: auth.nodeHealth,
    nodeVersion: auth.nodeVersion,
    appearance: {
      theme: ui.theme,
      resolvedTheme: ui.resolvedTheme,
      accent: ui.accent,
      width: ui.width,
      motion: ui.motion,
      radius: ui.radius,
      density: ui.density,
    },
    relays: {
      connectedCount: relays.connectedCount,
      enabledCount: relays.enabledUrls.length,
      configs: relays.configs.map((relay) => ({
        url: relay.url,
        enabled: relay.enabled,
        read: relay.read,
        write: relay.write,
      })),
      statuses: relays.configs.map((relay) => {
        const status = relays.statusFor(relay.url);
        return {
          url: relay.url,
          state: status.state,
          rttMs: status.rttMs,
          eventsPerMin: status.eventsPerMin,
          hasError: Boolean(status.lastError),
        };
      }),
    },
    jobs: {
      eventsStatus: jobs.eventsStatus,
      openTasksCount: jobs.openTasksCount,
      demoMode: jobs.demoMode,
    },
    nodes: {
      count: nodes.all.length,
      demoMode: nodes.demoMode,
      lastSyncAt: nodes.lastSyncAt ? new Date(nodes.lastSyncAt).toISOString() : null,
    },
  });

  const preview = $derived(JSON.stringify(buildDiagnostics(input), null, 2));

  async function copyDiagnostics(): Promise<void> {
    const ok = await copyText(diagnosticsJson(input));
    if (!ok) {
      ui.toast("Copy failed", { tone: "error" });
      return;
    }
    copied = true;
    ui.toast("Redacted diagnostics copied", { tone: "success", dedupeKey: "diag-copy" });
    setTimeout(() => {
      copied = false;
    }, 1600);
  }

  function downloadJson(): void {
    downloadText("bitos-dashboard-diagnostics.json", diagnosticsJson(input), "application/json");
    ui.toast("Diagnostics downloaded", { tone: "success" });
  }
</script>

<SettingsSection
  title="Redacted diagnostics"
  description="Copy or export a checklist for support. API keys, nsec keys and NWC URIs are never included."
>
  <SettingsRow
    label="Diagnostics export"
    description="Only whitelisted fields are serialized: endpoint presence booleans, public npub, node health, relay states and appearance settings."
  >
    <span
      class="inline-flex items-center gap-1.5 rounded-full border border-[var(--ok-border)] bg-[var(--ok-soft)] px-2.5 py-1 text-[10.5px] font-semibold text-[var(--ok)]"
    >
      <ShieldCheck class="size-3" />
      Secrets excluded
    </span>
  </SettingsRow>

  <SettingsRow
    label="Export options"
    description="Copy to clipboard or download as JSON. Credentials are stripped before export."
  >
    <Button variant="primary" size="sm" icon={copied ? Check : Copy} onclick={copyDiagnostics}>
      {copied ? "Copied" : "Copy diagnostics"}
    </Button>
    <Button variant="outline" size="sm" icon={Download} onclick={downloadJson}>
      Download JSON
    </Button>
  </SettingsRow>

  <div class="py-4">
    <p class="mb-2 text-[11px] font-medium text-muted">Payload preview</p>
    <CodeBlock
      code={preview}
      language="json"
      filename="bitos-dashboard-diagnostics.json"
      maxHeight="360px"
    />
  </div>
</SettingsSection>
