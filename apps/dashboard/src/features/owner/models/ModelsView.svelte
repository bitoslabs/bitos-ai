<script lang="ts">
  import { onMount } from "svelte";
  import {
    Clock,
    CloudOff,
    Cpu,
    Download,
    Gauge,
    Layers,
    Lock,
    PowerOff,
    RefreshCw,
    RotateCw,
    TriangleAlert,
  } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import Card from "$components/Card.svelte";
  import DataTable from "$components/DataTable.svelte";
  import EmptyState from "$components/EmptyState.svelte";
  import Modal from "$components/Modal.svelte";
  import PageHeader from "$components/PageHeader.svelte";
  import StatusDot from "$components/StatusDot.svelte";
  import Tabs from "$components/Tabs.svelte";
  import { router } from "$lib/router.svelte";
  import type { AdminStatus, ModelInfo } from "$lib/types";
  import { auth } from "$state/auth.svelte";
  import { ui } from "$state/ui.svelte";
  import {
    authModeLabel,
    authModeTone,
    classifyAdminError,
    formatRuntimeSecs,
    formatVram,
    mergePublicCatalog,
    normalizeAdminModels,
    normalizeAdminStatus,
    normalizePublicModels,
    queueSummary,
    readinessTone,
    sampleRuntimeSnapshot,
    type RuntimeModelRow,
    type RuntimeSnapshot,
  } from "./models-helpers";

  type AdminState = "loading" | "ready" | "locked" | "offline" | "error";
  type ModelTab = "overview" | "runtime" | "manage";

  interface ModelColumn {
    key: string;
    label: string;
    sortable?: boolean;
    align?: "left" | "right" | "center";
    width?: string;
    value?: (row: RuntimeModelRow) => string | number;
  }

  let adminState = $state<AdminState>("loading");
  let activeTab = $state<ModelTab>("overview");
  let adminError = $state("");
  let initialLoading = $state(true);
  let refreshing = $state(false);
  let snapshot = $state<RuntimeSnapshot | null>(null);
  let adminStatus = $state<AdminStatus | null>(null);
  let publicModels = $state<ModelInfo[]>([]);
  let publicUnavailable = $state(false);
  let busyKey = $state<string | null>(null);
  let unloadOpen = $state(false);
  let unloadId = $state("");
  let loadModelInput = $state("");
  let loadFormError = $state("");
  let loraModel = $state("");
  let loraAdapter = $state("");
  let loraError = $state("");

  const isOwner = $derived(auth.permissions.canManageNode);
  const actionsAvailable = $derived(isOwner && adminState !== "locked");
  const rows = $derived.by(() => {
    if (!snapshot) return [];
    if (snapshot.sample) return snapshot.all;
    return mergePublicCatalog(snapshot, publicModels);
  });
  const loadedCount = $derived(rows.filter((row) => row.loaded).length);
  const maxLoaded = $derived(snapshot?.maxLoadedModels ?? null);
  const readinessValue = $derived(
    adminStatus?.readiness ?? (adminState === "ready" ? "ready" : null),
  );
  const authMode = $derived(authModeLabel(adminStatus, Boolean(auth.apiKey)));
  const authTone = $derived(authModeTone(adminStatus, Boolean(auth.apiKey)));
  const readinessLevel = $derived(readinessTone(readinessValue));
  const readinessBoxClass = $derived(
    readinessLevel === "ok"
      ? "bg-ok-soft text-[var(--ok)]"
      : readinessLevel === "warn"
        ? "bg-warn-soft text-[var(--warn)]"
        : readinessLevel === "err"
          ? "bg-err-soft text-[var(--err)]"
          : "bg-accent-soft text-accent",
  );
  const queueRows = $derived(queueSummary(adminStatus));
  const modelTabs = $derived([
    { id: "overview", label: "Overview" },
    { id: "runtime", label: "Runtime models", badge: rows.length || undefined },
    ...(actionsAvailable ? [{ id: "manage", label: "Load & LoRA" }] : []),
  ]);

  const columns = $derived.by((): ModelColumn[] => {
    const base: ModelColumn[] = [
      { key: "id", label: "Model", sortable: true, value: (row) => row.id },
      {
        key: "state",
        label: "State",
        sortable: true,
        value: (row) => (row.loaded ? (row.isDefault ? "default" : "loaded") : "unloaded"),
      },
      {
        key: "vramMb",
        label: "VRAM",
        sortable: true,
        align: "right",
        value: (row) => row.vramMb ?? 0,
      },
      {
        key: "memory",
        label: "Memory / LRU",
        value: (row) =>
          row.loaded ? `${row.idleSecs ?? ""}s idle / ${row.ageSecs ?? ""}s age` : row.stateLabel,
      },
    ];
    if (actionsAvailable) {
      base.push({
        key: "actions",
        label: "Actions",
        align: "right",
        width: "220px",
        value: (row) => row.id,
      });
    }
    return base;
  });

  function readinessDot(tone: "ok" | "warn" | "err" | "muted"): "online" | "connecting" | "error" | "offline" {
    if (tone === "ok") return "online";
    if (tone === "warn") return "connecting";
    if (tone === "err") return "error";
    return "offline";
  }

  function stateLabelFor(state: AdminState): string {
    if (state === "ready") return "Runtime connected";
    if (state === "locked") return "Locked";
    if (state === "offline") return "Runtime offline";
    if (state === "error") return "Runtime error";
    return "Loading";
  }

  function stateTone(state: AdminState): "ok" | "warn" | "err" | "muted" {
    if (state === "ready") return "ok";
    if (state === "locked" || state === "error") return "err";
    if (state === "offline") return "warn";
    return "muted";
  }

  async function fetchData(initial = false): Promise<void> {
    if (initial) initialLoading = true;
    else refreshing = true;

    const publicPromise = auth.api.models().then(
      (result) => ({ ok: true as const, models: normalizePublicModels(result) }),
      () => ({ ok: false as const, models: [] as ModelInfo[] }),
    );

    if (!auth.permissions.canManageNode) {
      // Still probe the admin endpoint so a 401/403 from a secured node is surfaced
      // cleanly and the lock state reflects the backend's auth configuration.
      const [publicResult, modelsResult] = await Promise.all([
        publicPromise,
        auth.api.adminModels().then(
          () => ({ ok: true as const }),
          (error) => ({ ok: false as const, error }),
        ),
      ]);
      publicModels = publicResult.models;
      publicUnavailable = !publicResult.ok;
      snapshot = null;
      adminStatus = null;
      adminState = "locked";
      const info = modelsResult.ok ? null : classifyAdminError(modelsResult.error);
      adminError = info?.message || "Owner API key required for admin runtime endpoints.";
      initialLoading = false;
      refreshing = false;
      return;
    }

    const modelsPromise = auth.api.adminModels().then(
      (result) => ({ ok: true as const, result }),
      (error) => ({ ok: false as const, error }),
    );
    const statusPromise = auth.api.adminStatus().then(
      (result) => ({ ok: true as const, result }),
      (error) => ({ ok: false as const, error }),
    );
    const [publicResult, modelsResult, statusResult] = await Promise.all([
      publicPromise,
      modelsPromise,
      statusPromise,
    ]);

    publicModels = publicResult.models;
    publicUnavailable = !publicResult.ok;
    adminStatus = statusResult.ok ? normalizeAdminStatus(statusResult.result) : null;

    if (modelsResult.ok) {
      snapshot = normalizeAdminModels(modelsResult.result);
      adminState = "ready";
      adminError = "";
      if (!loraModel && snapshot.defaultModel) loraModel = snapshot.defaultModel;
    } else {
      const info = classifyAdminError(modelsResult.error);
      adminError = info.message;
      if (info.kind === "locked") {
        adminState = "locked";
        snapshot = null;
      } else if (info.kind === "offline" || info.kind === "not_found") {
        adminState = "offline";
        snapshot = sampleRuntimeSnapshot();
        adminError =
          info.kind === "not_found"
            ? "Runtime admin endpoints not found on this node (404)."
            : info.message;
        if (!loraModel && snapshot.defaultModel) loraModel = snapshot.defaultModel;
      } else {
        adminState = "error";
        snapshot = null;
      }
    }
    initialLoading = false;
    refreshing = false;
  }

  async function refreshNow(): Promise<void> {
    if (refreshing) return;
    await fetchData(false);
    if (!isOwner) {
      ui.toast("Read-only mode", {
        tone: "info",
        description: "Owner API key required for admin actions.",
        dedupeKey: "models-refresh",
      });
    } else if (adminState === "ready") {
      ui.toast("Runtime refreshed", {
        tone: "success",
        description: `${rows.length} model${rows.length === 1 ? "" : "s"} · ${loadedCount} resident`,
        dedupeKey: "models-refresh",
      });
    } else if (adminState === "offline") {
      ui.toast("Runtime unreachable", {
        tone: "warning",
        description: adminError || "Showing sample state.",
        dedupeKey: "models-refresh",
      });
    } else if (adminState === "locked") {
      ui.toast("Admin access locked", {
        tone: "error",
        description: adminError,
        dedupeKey: "models-refresh",
      });
    } else if (adminState === "error") {
      ui.toast("Runtime refresh failed", {
        tone: "error",
        description: adminError,
        dedupeKey: "models-refresh",
      });
    }
  }

  async function runModelAction(kind: "load" | "unload" | "reload", modelId: string): Promise<boolean> {
    if (!isOwner || busyKey) return false;
    const key = `${kind}:${modelId}`;
    busyKey = key;
    let success = false;
    try {
      if (kind === "load") await auth.api.adminLoadModel({ model: modelId });
      else if (kind === "unload") await auth.api.adminUnloadModel({ model: modelId });
      else await auth.api.adminReloadModel({ model: modelId });
      success = true;
      ui.toast(
        kind === "load" ? "Model loaded" : kind === "unload" ? "Model unloaded" : "Model reloaded",
        { tone: "success", description: modelId, dedupeKey: `model-${kind}` },
      );
    } catch (error) {
      const info = classifyAdminError(error);
      if (info.kind === "locked") {
        adminState = "locked";
        adminError = info.message;
        snapshot = null;
      }
      ui.toast(
        kind === "load" ? "Load failed" : kind === "unload" ? "Unload failed" : "Reload failed",
        { tone: "error", description: `${modelId}: ${info.message}`, dedupeKey: `model-${kind}` },
      );
    } finally {
      busyKey = null;
    }
    if (success) await fetchData(false);
    return success;
  }

  function submitLoad(): void {
    const id = loadModelInput.trim();
    if (!id) {
      loadFormError = "Enter a registered model id or path.";
      return;
    }
    loadFormError = "";
    void runModelAction("load", id).then((ok) => {
      if (ok) loadModelInput = "";
      else loadFormError = "Load request failed — see the notification for details.";
    });
  }

  function openUnload(id: string): void {
    unloadId = id;
    unloadOpen = true;
  }

  async function confirmUnload(): Promise<void> {
    const id = unloadId;
    if (!id) {
      unloadOpen = false;
      return;
    }
    const ok = await runModelAction("unload", id);
    unloadOpen = false;
    if (ok) unloadId = "";
  }

  async function attachLora(): Promise<void> {
    const model = loraModel.trim();
    const adapter = loraAdapter.trim();
    if (!model || !adapter) {
      loraError = "Model and adapter path (.btla) are required.";
      return;
    }
    loraError = "";
    if (!isOwner || busyKey) return;
    busyKey = "lora";
    try {
      await auth.api.adminAttachLora({ model, adapter });
      ui.toast("LoRA adapter attached", {
        tone: "success",
        description: `${adapter} → ${model}`,
        dedupeKey: "model-lora",
      });
      loraAdapter = "";
      await fetchData(false);
    } catch (error) {
      const info = classifyAdminError(error);
      if (info.kind === "locked") {
        adminState = "locked";
        adminError = info.message;
        snapshot = null;
      }
      loraError = info.message;
      ui.toast("LoRA attach failed", {
        tone: "error",
        description: info.message,
        dedupeKey: "model-lora",
      });
    } finally {
      busyKey = null;
    }
  }

  onMount(() => {
    void fetchData(true);
  });
</script>

<div class="space-y-5 sm:space-y-6">
  <PageHeader
    eyebrow="Owner · Models & Runtime"
    title="Models & Runtime"
    description="Load, unload, and reload models through /v1/admin/models, inspect LRU capacity, and attach LoRA adapters."
    icon={Cpu}
  >
    {#snippet actions()}
      {#if isOwner}
        <Badge tone="accent">Owner</Badge>
      {:else}
        <Badge tone="muted">Read-only</Badge>
      {/if}
      <Badge tone={stateTone(adminState)}>{stateLabelFor(adminState)}</Badge>
      {#if snapshot?.sample}
        <Badge tone="warn">Sample state</Badge>
      {/if}
      <Button variant="outline" size="sm" icon={RefreshCw} loading={refreshing} onclick={refreshNow}>
        Refresh
      </Button>
    {/snippet}
  </PageHeader>

  {#if !isOwner}
    <Card class="border-[var(--warn-border)]">
      <div class="flex flex-col gap-3 sm:flex-row sm:items-start">
        <span class="icon-box size-9 shrink-0 border-transparent bg-[var(--warn-soft)] text-[var(--warn)]">
          <Lock class="size-4" />
        </span>
        <div class="min-w-0 flex-1">
          <h2 class="font-display text-sm font-semibold text-fg">Owner actions are locked</h2>
          <p class="mt-1 max-w-2xl text-xs leading-relaxed text-muted">
            Attach an owner/admin API key for the active endpoint to load, unload, or reload models and attach LoRA
            adapters. Public <code class="font-mono">/v1/models</code> data remains visible below.
          </p>
          <div class="mt-3">
            <Button variant="primary" size="sm" onclick={() => router.navigate("/settings")}>
              Open Settings
            </Button>
          </div>
        </div>
      </div>
    </Card>
  {:else if adminState === "locked"}
    <Card class="border-[var(--err-border)]">
      <div class="flex flex-col gap-3 sm:flex-row sm:items-start">
        <span class="icon-box size-9 shrink-0 border-transparent bg-[var(--err-soft)] text-[var(--err)]">
          <Lock class="size-4" />
        </span>
        <div class="min-w-0 flex-1">
          <h2 class="font-display text-sm font-semibold text-fg">Admin scope rejected (401 / 403)</h2>
          <p class="mt-1 max-w-2xl text-xs leading-relaxed text-muted">
            {adminError || "The node rejected this API key for /v1/admin/*."} Use an admin-scoped key
            (<code class="font-mono">--admin-key</code>) in Settings. The public model catalog stays visible.
          </p>
          <div class="mt-3 flex flex-wrap gap-2">
            <Button variant="primary" size="sm" onclick={() => router.navigate("/settings")}>
              Open Settings
            </Button>
            <Button variant="outline" size="sm" icon={RefreshCw} loading={refreshing} onclick={refreshNow}>
              Retry
            </Button>
          </div>
        </div>
      </div>
    </Card>
  {:else if adminState === "offline"}
    <Card class="border-[var(--warn-border)]">
      <div class="flex flex-col gap-3 sm:flex-row sm:items-start">
        <span class="icon-box size-9 shrink-0 border-transparent bg-[var(--warn-soft)] text-[var(--warn)]">
          <CloudOff class="size-4" />
        </span>
        <div class="min-w-0 flex-1">
          <h2 class="font-display text-sm font-semibold text-fg">No live runtime — sample state</h2>
          <p class="mt-1 max-w-2xl text-xs leading-relaxed text-muted">
            {adminError ? `${adminError} · ` : ""}Could not reach <code class="font-mono">/v1/admin/models</code>.
            Showing sample models; lifecycle buttons attempt a real call and report errors.
          </p>
        </div>
      </div>
    </Card>
  {:else if adminState === "error"}
    <Card class="border-[var(--err-border)]">
      <div class="flex flex-col gap-3 sm:flex-row sm:items-start">
        <span class="icon-box size-9 shrink-0 border-transparent bg-[var(--err-soft)] text-[var(--err)]">
          <TriangleAlert class="size-4" />
        </span>
        <div class="min-w-0 flex-1">
          <h2 class="font-display text-sm font-semibold text-fg">Runtime request failed</h2>
          <p class="mt-1 max-w-2xl text-xs leading-relaxed text-muted">{adminError || "Unexpected admin API response."}</p>
          <div class="mt-3">
            <Button variant="outline" size="sm" icon={RefreshCw} loading={refreshing} onclick={refreshNow}>
              Retry
            </Button>
          </div>
        </div>
      </div>
    </Card>
  {/if}

  {#if initialLoading && adminState === "loading" && !snapshot}
    <div class="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4" aria-busy="true" aria-label="Loading runtime state">
      {#each [1, 2, 3, 4] as key (key)}
        <div class="app-card space-y-2.5 p-4">
          <div class="skeleton h-2.5 w-20"></div>
          <div class="skeleton h-5 w-28"></div>
          <div class="skeleton h-2.5 w-32"></div>
        </div>
      {/each}
    </div>
  {:else}
    <Tabs
      tabs={modelTabs}
      active={activeTab}
      onchange={(id) => (activeTab = id as ModelTab)}
    />

    {#if activeTab === "overview"}
      {#if isOwner}
        <div class="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
          <div class="app-card min-w-0 p-4">
            <div class="flex items-center justify-between gap-2">
              <div class="flex min-w-0 items-center gap-2.5">
                <span class={["icon-box size-8 shrink-0 border-transparent", readinessBoxClass].join(" ")}>
                  <Gauge class="size-4" />
                </span>
                <span class="dash-eyebrow">Readiness</span>
              </div>
            </div>
            <div class="mt-3 flex flex-wrap items-center gap-2">
              <StatusDot state={readinessDot(readinessLevel)} />
              <span class="font-display text-[1.6rem] font-bold leading-none tracking-[-0.03em] text-fg">
                {readinessValue ?? "—"}
              </span>
              <Badge tone={readinessLevel}>{readinessLevel}</Badge>
            </div>
            <div class="mt-1.5 truncate text-[10.5px] text-muted-2">
              {typeof adminStatus?.service === "string" ? adminStatus.service : "bitos-ai"} · v{typeof adminStatus?.version === "string" ? adminStatus.version : "—"}
            </div>
          </div>

          <div class="app-card min-w-0 p-4">
            <div class="flex items-center justify-between gap-2">
              <div class="flex min-w-0 items-center gap-2.5">
                <span class="icon-box size-8 shrink-0 border-transparent bg-surface-2 text-muted">
                  <Cpu class="size-4" />
                </span>
                <span class="dash-eyebrow">LRU capacity</span>
              </div>
            </div>
            <div class="mt-3 truncate font-display text-[1.6rem] font-bold leading-none tracking-[-0.03em] tabular text-fg">
              {loadedCount} / {maxLoaded ?? "—"} loaded
            </div>
            <div class="mt-1.5 truncate text-[10.5px] text-muted-2">
              LRU eviction by last use · keep-alive {snapshot?.keepAliveSecs ? formatRuntimeSecs(snapshot.keepAliveSecs) : "off"}
            </div>
            <div class="mt-1 truncate text-[10px] text-muted-2" title={rows.filter((row) => row.loaded).map((row) => row.id).join(", ")}>
              Entries: {rows.filter((row) => row.loaded).map((row) => row.id).join(", ") || "none"}
            </div>
          </div>

          <div class="app-card min-w-0 p-4">
            <div class="flex items-center justify-between gap-2">
              <div class="flex min-w-0 items-center gap-2.5">
                <span class="icon-box size-8 shrink-0 border-transparent bg-surface-2 text-muted">
                  <Lock class="size-4" />
                </span>
                <span class="dash-eyebrow">Auth mode</span>
              </div>
            </div>
            <div class="mt-3 flex flex-wrap items-center gap-2">
              <span class="min-w-0 truncate font-display text-[1.6rem] font-bold leading-none tracking-[-0.03em] text-fg">
                {authMode}
              </span>
              <Badge tone={authTone}>{isOwner ? "owner" : "locked"}</Badge>
            </div>
            <div class="mt-1.5 truncate text-[10.5px] text-muted-2">
              Role {auth.permissions.role} · key {auth.apiKey ? "in session" : "not set"}
            </div>
          </div>

          <div class="app-card min-w-0 p-4">
            <div class="flex items-center justify-between gap-2">
              <div class="flex min-w-0 items-center gap-2.5">
                <span class="icon-box size-8 shrink-0 border-transparent bg-surface-2 text-muted">
                  <Clock class="size-4" />
                </span>
                <span class="dash-eyebrow">Queue & limits</span>
              </div>
            </div>
            {#if queueRows.length === 0}
              <div class="mt-3 font-display text-[1.6rem] font-bold leading-none tracking-[-0.03em] text-muted">—</div>
              <div class="mt-1.5 text-[10.5px] text-muted-2">Not reported by this node</div>
            {:else}
              <div class="mt-3 grid grid-cols-2 gap-x-3 gap-y-1.5">
                {#each queueRows.slice(0, 4) as item (item.label)}
                  <div class="min-w-0">
                    <div class="truncate text-[10px] text-muted-2">{item.label}</div>
                    <div class="truncate text-[11px] font-medium tabular text-fg">{item.value}</div>
                  </div>
                {/each}
              </div>
            {/if}
          </div>
        </div>
      {/if}

      {#if publicModels.length > 0 || (publicUnavailable && !isOwner)}
        <Card
          title="Public model catalog"
          description="GET /v1/models from the connected node — visible without owner scope."
          icon={Cpu}
        >
          {#if publicModels.length > 0}
            <div class="flex flex-wrap gap-1.5">
              {#each publicModels as model (model.id)}
                <Badge tone="muted" class="font-mono">{model.id}</Badge>
              {/each}
            </div>
          {:else}
            <p class="text-xs text-muted">Public /v1/models is unreachable or empty on this endpoint.</p>
          {/if}
        </Card>
      {/if}

      <div class="flex items-center justify-between rounded-[var(--radius-widget)] border border-line bg-surface px-4 py-3 text-xs">
        <span class="text-muted">
          <strong class="font-semibold text-fg tabular">{loadedCount}</strong> resident of
          <strong class="font-semibold text-fg tabular">{rows.length}</strong> cataloged models
        </span>
        <Button variant="outline" size="sm" onclick={() => (activeTab = "runtime")}>
          Manage runtime models
        </Button>
      </div>
    {:else if activeTab === "runtime"}
      <Card
        title="Runtime models"
        description={snapshot?.sample
          ? "No live runtime — sample state. Actions attempt real admin calls."
          : "Loaded models, LRU state, and lifecycle actions."}
        icon={Cpu}
      >
      {#snippet actions()}
        {#if snapshot?.sample}
          <Badge tone="warn">Sample state</Badge>
        {:else if adminState === "ready"}
          <Badge tone="ok">{loadedCount}/{maxLoaded ?? "—"} resident</Badge>
        {/if}
      {/snippet}
      {#if rows.length === 0}
        <EmptyState
          title={isOwner ? "No models in runtime" : "Model runtime locked"}
          description={isOwner
            ? "Load a registered model by id to populate the runtime."
            : "Attach an owner/admin API key in Settings to inspect the model runtime."}
          icon={Cpu}
        />
      {:else}
        <DataTable
          columns={columns}
          rows={rows}
          rowKey={(row) => row.id}
          searchable={true}
          searchPlaceholder="Search models…"
          searchText={(row) => `${row.id} ${row.stateLabel} ${row.adapter ?? ""}`}
          emptyTitle="No models match"
          emptyDescription="Try a different search."
          initialSortKey="id"
          initialSortDir="asc"
        >
          {#snippet cell(row: RuntimeModelRow, col: { key: string })}
            {#if col.key === "id"}
              <div class="flex min-w-0 flex-wrap items-center gap-1.5">
                <span class="truncate font-mono text-[11.5px] text-fg" title={row.id}>{row.id}</span>
                {#if row.isDefault}
                  <Badge tone="accent">default</Badge>
                {/if}
                {#if snapshot?.sample}
                  <Badge tone="warn">sample</Badge>
                {/if}
              </div>
            {:else if col.key === "state"}
              <Badge tone={row.loaded ? (row.isDefault ? "accent" : "ok") : "muted"}>
                {row.loaded ? (row.isDefault ? "default" : "loaded") : row.stateLabel}
              </Badge>
            {:else if col.key === "vramMb"}
              <span class="tabular">{formatVram(row.vramMb)}</span>
            {:else if col.key === "memory"}
              {#if row.loaded}
                <div class="text-[11px] text-toned">
                  idle {formatRuntimeSecs(row.idleSecs)} · age {formatRuntimeSecs(row.ageSecs)}
                </div>
                <div class="text-[10px] text-muted-2">LRU cap {maxLoaded ?? "—"} · resident</div>
              {:else}
                <div class="text-[11px] text-muted-2">
                  {row.stateLabel === "available" ? "available in catalog" : "not resident"}
                </div>
              {/if}
              {#if row.adapter}
                <div class="mt-0.5 truncate font-mono text-[10px] text-muted-2" title={row.adapter}>
                  LoRA {row.adapter}
                </div>
              {/if}
            {:else if col.key === "actions"}
              <div class="flex flex-wrap items-center justify-end gap-1.5">
                {#if row.loaded}
                  <Button
                    variant="outline"
                    size="sm"
                    icon={RotateCw}
                    loading={busyKey === `reload:${row.id}`}
                    disabled={busyKey !== null && busyKey !== `reload:${row.id}`}
                    onclick={() => {
                      void runModelAction("reload", row.id);
                    }}
                  >
                    Reload
                  </Button>
                  <Button
                    variant="danger"
                    size="sm"
                    icon={PowerOff}
                    loading={busyKey === `unload:${row.id}`}
                    disabled={busyKey !== null && busyKey !== `unload:${row.id}`}
                    onclick={() => openUnload(row.id)}
                  >
                    Unload
                  </Button>
                {:else}
                  <Button
                    variant="primary"
                    size="sm"
                    icon={Download}
                    loading={busyKey === `load:${row.id}`}
                    disabled={busyKey !== null && busyKey !== `load:${row.id}`}
                    onclick={() => {
                      void runModelAction("load", row.id);
                    }}
                  >
                    Load
                  </Button>
                {/if}
              </div>
            {/if}
          {/snippet}
        </DataTable>
      {/if}
    </Card>

    {:else if activeTab === "manage" && actionsAvailable}
      <div class="mx-auto grid w-full max-w-3xl gap-5">
        <Card
          title="Load model by ID"
          description="POST /v1/admin/models/load · lazily loads a registered model."
          icon={Download}
        >
          <div class="flex flex-col gap-2 sm:flex-row">
            <input
              class="input font-mono"
              placeholder="bitos-seed-3b"
              list="runtime-model-ids"
              bind:value={loadModelInput}
              aria-label="Model id to load"
            />
            <Button
              variant="primary"
              size="sm"
              icon={Download}
              loading={busyKey === `load:${loadModelInput.trim()}`}
              disabled={busyKey !== null}
              onclick={submitLoad}
            >
              Load model
            </Button>
          </div>
          <datalist id="runtime-model-ids">
            {#each rows as row (row.id)}
              <option value={row.id}></option>
            {/each}
          </datalist>
          {#if loadFormError}
            <p class="mt-2 text-[11px] text-[var(--err)]" role="alert">{loadFormError}</p>
          {/if}
          <p class="mt-2 text-[10.5px] leading-relaxed text-muted-2">
            Requests naming a registered model lazily load it; LRU evicts the least-recently-used resident model
            when capacity is reached.
          </p>
        </Card>

        <Card
          title="Attach LoRA adapter"
          description="POST /v1/admin/models/lora · merges a .btla dense delta into attention projections."
          icon={Layers}
        >
          <div class="grid gap-3">
            <label class="block min-w-0">
              <span class="mb-1 block text-[11px] font-medium text-muted">Model</span>
              <input
                class="input font-mono"
                placeholder="bitos-seed-nano"
                list="runtime-model-ids"
                bind:value={loraModel}
                aria-label="Model id for LoRA attachment"
              />
            </label>
            <label class="block min-w-0">
              <span class="mb-1 block text-[11px] font-medium text-muted">Adapter path (.btla)</span>
              <input
                class="input font-mono"
                placeholder="adapters/lao-sft-adapter-v2.btla"
                bind:value={loraAdapter}
                aria-label="LoRA adapter path"
              />
            </label>
            {#if loraError}
              <p class="text-[11px] text-[var(--err)]" role="alert">{loraError}</p>
            {/if}
            <div class="flex justify-end">
              <Button
                variant="primary"
                size="sm"
                icon={Layers}
                loading={busyKey === "lora"}
                disabled={busyKey !== null}
                onclick={() => {
                  void attachLora();
                }}
              >
                Attach LoRA
              </Button>
            </div>
          </div>
        </Card>
      </div>
    {/if}
  {/if}
</div>

<Modal
  bind:open={unloadOpen}
  title="Unload model?"
  description="In-flight requests finish on their existing handle; new requests will reload the model on demand."
  size="sm"
>
  <div class="rounded-[var(--radius-widget)] border border-line bg-surface px-3 py-2 font-mono text-[11px] text-toned">
    {unloadId || "—"}
  </div>
  {#snippet footer()}
    <Button variant="outline" size="sm" onclick={() => (unloadOpen = false)}>Cancel</Button>
    <Button
      variant="danger"
      size="sm"
      icon={PowerOff}
      loading={busyKey === `unload:${unloadId}`}
      onclick={() => {
        void confirmUnload();
      }}
    >
      Unload model
    </Button>
  {/snippet}
</Modal>
