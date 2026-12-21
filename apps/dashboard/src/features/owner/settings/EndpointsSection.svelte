<script lang="ts">
  import { Activity, Copy, Pencil, Plus, Server, Trash2 } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import Card from "$components/Card.svelte";
  import { cn, copyText, isValidApiBaseUrl, uid } from "$lib/utils";
  import type { EndpointConfig } from "$lib/types";
  import { auth } from "$state/auth.svelte";
  import { ui } from "$state/ui.svelte";
  import { endpointKeyStatus } from "./settings-helpers";

  let editingId = $state("new");
  let label = $state("");
  let baseUrl = $state("");
  let apiKeyInput = $state("");
  let formError = $state("");
  let testingId = $state<string | null>(null);

  function resetForm(): void {
    editingId = "new";
    label = "";
    baseUrl = "";
    apiKeyInput = "";
    formError = "";
  }

  function startEdit(ep: EndpointConfig): void {
    editingId = ep.id;
    label = ep.label;
    baseUrl = ep.baseUrl;
    apiKeyInput = "";
    formError = "";
  }

  function submit(): void {
    const url = baseUrl.trim();
    if (!isValidApiBaseUrl(url)) {
      formError = "Expected an http:// or https:// base URL.";
      return;
    }
    const wasNew = editingId === "new";
    const id = wasNew ? uid("ep") : editingId;
    const key = apiKeyInput.trim();
    const existing = auth.endpoints.find((item) => item.id === id);
    const ok = auth.saveEndpoint({
      id,
      label: label.trim() || url,
      baseUrl: url,
      apiKey: key ? key : undefined,
      scope: existing?.scope ?? "owner",
    });
    if (!ok) {
      formError = auth.authError ?? "Could not save endpoint.";
      ui.toast("Invalid endpoint", {
        tone: "error",
        description: formError,
        dedupeKey: "endpoint-save",
      });
      return;
    }
    if (wasNew) auth.setActiveEndpoint(id);
    resetForm();
    ui.toast(wasNew ? "Endpoint added" : "Endpoint updated", {
      tone: "success",
      description: key ? "API key stored for this session only." : "Stored without an API key.",
      dedupeKey: "endpoint-save",
    });
  }

  function setActive(ep: EndpointConfig): void {
    if (auth.activeEndpointId === ep.id) return;
    auth.setActiveEndpoint(ep.id);
    ui.toast("Active endpoint changed", {
      tone: "success",
      description: `${ep.label} · ${ep.baseUrl}`,
      dedupeKey: "endpoint-active",
    });
  }

  function removeEndpoint(ep: EndpointConfig): void {
    if (auth.endpoints.length <= 1) return;
    auth.removeEndpoint(ep.id);
    if (editingId === ep.id) resetForm();
    ui.toast("Endpoint removed", { tone: "info", description: ep.label, dedupeKey: "endpoint-remove" });
  }

  async function copyUrl(ep: EndpointConfig): Promise<void> {
    const ok = await copyText(ep.baseUrl);
    ui.toast(ok ? "Endpoint URL copied" : "Copy failed", {
      tone: ok ? "success" : "error",
      dedupeKey: "endpoint-copy",
    });
  }

  async function testHealth(ep: EndpointConfig): Promise<void> {
    if (testingId) return;
    testingId = ep.id;
    if (auth.activeEndpointId !== ep.id) auth.setActiveEndpoint(ep.id);
    try {
      await auth.checkHealth();
      if (auth.nodeHealth === "online") {
        ui.toast(`${ep.label} online`, {
          tone: "success",
          description: auth.nodeVersion ? `bitos-ai v${auth.nodeVersion}` : "Health probe OK",
          dedupeKey: "endpoint-health",
        });
      } else {
        ui.toast(`${ep.label} offline`, {
          tone: "error",
          description: `No healthy response from ${ep.baseUrl}`,
          dedupeKey: "endpoint-health",
        });
      }
    } finally {
      testingId = null;
    }
  }

  function activeHealthTone(): "ok" | "err" | "warn" | "muted" {
    if (auth.nodeHealth === "online") return "ok";
    if (auth.nodeHealth === "offline") return "err";
    return "muted";
  }

  function activeHealthLabel(): string {
    if (auth.nodeHealth === "online") {
      return auth.nodeVersion ? `Online · v${auth.nodeVersion}` : "Online";
    }
    if (auth.nodeHealth === "offline") return "Offline";
    return "Health unknown";
  }
</script>

<div class="space-y-5">
  <Card
    title="Saved endpoints"
    description="Manage bitos-ai serve endpoints. The active endpoint drives all dashboard API calls."
    icon={Server}
  >
    <div class="space-y-2.5">
      {#each auth.endpoints as ep (ep.id)}
        <div
          class={cn(
            "rounded-[var(--radius-widget)] border px-3 py-3 transition-colors",
            auth.activeEndpointId === ep.id
              ? "border-[var(--accent-border)] bg-[var(--accent-soft)]"
              : "border-line bg-surface",
          )}
        >
          <div class="flex flex-wrap items-start justify-between gap-3">
            <div class="flex min-w-0 flex-1 items-start gap-2.5">
              <input
                type="radio"
                name="active-endpoint"
                class="mt-1 size-3.5 shrink-0 accent-[var(--accent)]"
                checked={auth.activeEndpointId === ep.id}
                onchange={() => setActive(ep)}
                aria-label={`Set ${ep.label} as active endpoint`}
              />
              <div class="min-w-0 flex-1">
                <div class="flex flex-wrap items-center gap-1.5">
                  <span class="truncate text-xs font-semibold text-fg">{ep.label}</span>
                  {#if auth.activeEndpointId === ep.id}
                    <Badge tone="accent">Active</Badge>
                  {/if}
                  <Badge tone={endpointKeyStatus(auth.apiKeys, ep.id).hasKey ? "ok" : "muted"}>{endpointKeyStatus(auth.apiKeys, ep.id).label}</Badge>
                  {#if auth.activeEndpointId === ep.id}
                    <Badge tone={activeHealthTone()}>{activeHealthLabel()}</Badge>
                  {/if}
                </div>
                <div class="mt-1 flex min-w-0 items-center gap-1.5">
                  <code class="truncate font-mono text-[11px] text-toned" title={ep.baseUrl}>{ep.baseUrl}</code>
                  <button
                    type="button"
                    class="btn btn-ghost btn-icon btn-sm shrink-0"
                    title="Copy endpoint URL"
                    aria-label={`Copy URL for ${ep.label}`}
                    onclick={() => copyUrl(ep)}
                  >
                    <Copy class="size-3.5" />
                  </button>
                </div>
                <div class="mt-1 text-[10.5px] text-muted-2">
                  Scope {ep.scope ?? "owner"} · API keys stay in memory + sessionStorage and are never displayed.
                </div>
              </div>
            </div>

            <div class="flex flex-wrap items-center gap-1.5">
              {#if auth.activeEndpointId !== ep.id}
                <Button variant="outline" size="sm" onclick={() => setActive(ep)}>Set active</Button>
              {/if}
              <Button
                variant="outline"
                size="sm"
                icon={Activity}
                loading={testingId === ep.id}
                disabled={testingId !== null && testingId !== ep.id}
                onclick={() => {
                  void testHealth(ep);
                }}
              >
                Test health
              </Button>
              <Button
                variant="ghost"
                size="sm"
                icon={Pencil}
                ariaLabel={`Edit ${ep.label}`}
                onclick={() => startEdit(ep)}
              >
                Edit
              </Button>
              <Button
                variant="danger"
                size="sm"
                icon={Trash2}
                disabled={auth.endpoints.length <= 1}
                title={auth.endpoints.length <= 1 ? "Keep at least one endpoint" : "Remove endpoint"}
                ariaLabel={`Remove ${ep.label}`}
                onclick={() => removeEndpoint(ep)}
              >
                Remove
              </Button>
            </div>
          </div>
        </div>
      {/each}
    </div>
  </Card>

  <Card
    title={editingId === "new" ? "Add endpoint" : "Edit endpoint"}
    description="Endpoints are stored in localStorage without secrets; API keys are session-only."
    icon={Plus}
  >
    <div class="grid gap-3 sm:grid-cols-2">
      <label class="block min-w-0">
        <span class="mb-1 block text-[11px] font-medium text-muted">Label</span>
        <input class="input" placeholder="Local Node" bind:value={label} aria-label="Endpoint label" />
      </label>
      <label class="block min-w-0">
        <span class="mb-1 block text-[11px] font-medium text-muted">Base URL</span>
        <input
          class="input font-mono"
          placeholder="http://127.0.0.1:8080"
          bind:value={baseUrl}
          aria-label="Endpoint base URL"
        />
      </label>
      <label class="block min-w-0 sm:col-span-2">
        <span class="mb-1 block text-[11px] font-medium text-muted">
          API key {editingId === "new" ? "(optional · session only)" : "(leave blank to keep current key)"}
        </span>
        <input
          class="input font-mono"
          type="password"
          autocomplete="off"
          placeholder={editingId === "new" ? "Bearer token for provider/admin scope" : "•••••••• (unchanged)"}
          bind:value={apiKeyInput}
          aria-label="Endpoint API key"
        />
        <span class="mt-1 block text-[10.5px] text-muted-2">
          Never written to localStorage and never rendered after saving. Clear it from Identity & Security.
        </span>
      </label>
    </div>

    {#if formError}
      <p
        class="mt-3 rounded-[var(--radius-widget)] border border-[var(--err-border)] bg-[var(--err-soft)] px-3 py-2 text-[11px] text-[var(--err)]"
        role="alert"
      >
        {formError}
      </p>
    {/if}

    <div class="mt-4 flex flex-wrap items-center gap-2">
      <Button variant="primary" size="sm" icon={Plus} onclick={submit}>
        {editingId === "new" ? "Save endpoint" : "Update endpoint"}
      </Button>
      {#if editingId !== "new"}
        <Button variant="ghost" size="sm" onclick={resetForm}>Cancel</Button>
      {/if}
      <span class="text-[10.5px] text-muted-2">Health checks use /health on the selected endpoint.</span>
    </div>
  </Card>
</div>
