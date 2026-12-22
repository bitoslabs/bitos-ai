<script lang="ts">
  import type { Component } from "svelte";
  import {
    Apple,
    Check,
    ChevronLeft,
    ChevronRight,
    CircuitBoard,
    Coins,
    Cpu,
    FileText,
    Info,
    Layers,
    Monitor,
    Rocket,
    RotateCcw,
    Server,
    ShieldCheck,
    Sparkles,
    Terminal,
  } from "@lucide/svelte";
  import Button from "$components/Button.svelte";
  import Card from "$components/Card.svelte";
  import CodeBlock from "$components/CodeBlock.svelte";
  import PageHeader from "$components/PageHeader.svelte";
  import { cn } from "$lib/utils";
  import { publishServiceAnnouncement } from "$services/nostr-provider";
  import { auth } from "$state/auth.svelte";
  import { relays } from "$state/relays.svelte";
  import { ui } from "$state/ui.svelte";
  import {
    DEFAULT_RELAYS,
    DEVICES,
    PRICE_UNITS,
    ROLES,
    composeLanRelayUrl,
    deviceDef,
    generateOnboarding,
    roleLabel,
    unitLabel,
    validatePriceInput,
    type DeviceDef,
    type DeviceId,
    type PriceUnit,
    type ProviderRole,
  } from "./onboarding-helpers";

  let step = $state(1);
  let deviceId = $state<DeviceId | "">("");
  let role = $state<ProviderRole>("free");
  let priceInput = $state("10");
  let unit = $state<PriceUnit>("per-1k-tokens");
  let deviceName = $state("");
  let lanUrl = $state("");
  let lanPort = $state("");
  let announceStatus = $state<"online" | "idle_only" | "paused" | "offline">("online");
  let announceQuants = $state("Q4_K_M");
  let publishing = $state(false);
  let lastEventId = $state<string | null>(null);

  const steps = [
    { id: 1, label: "Choose device", hint: "Hardware profile" },
    { id: 2, label: "Role & mode", hint: "Pricing and relay" },
    { id: 3, label: "Generate output", hint: "CLI, config, service" },
  ];

  const deviceIcons: Record<DeviceId, Component<any>> = {
    macos: Apple,
    linux: Terminal,
    windows: Monitor,
    rpi5: Cpu,
    esp32: CircuitBoard,
  };

  const roleIcons: Record<ProviderRole, Component<any>> = {
    paid: Coins,
    free: Sparkles,
    pool: Layers,
  };

  const deviceCards = DEVICES.map((item) => ({ ...item, Icon: deviceIcons[item.id] }));
  const roleCards = ROLES.map((item) => ({ ...item, Icon: roleIcons[item.id] }));

  const device = $derived<DeviceDef | null>(deviceId ? deviceDef(deviceId) : null);
  const priceError = $derived(role === "paid" ? validatePriceInput(priceInput) : null);
  const relayResult = $derived(composeLanRelayUrl(lanUrl, lanPort));
  const relayUrl = $derived(relayResult.url);
  const relayError = $derived(relayResult.error);
  const priceSats = $derived(role === "paid" ? Number(priceInput) || 0 : 0);

  const step2Errors = $derived.by(() => {
    const errors: string[] = [];
    if (priceError) errors.push(priceError);
    if (relayError) errors.push(relayError);
    if (deviceName.trim().length > 48) errors.push("Device name must be 48 characters or fewer.");
    return errors;
  });

  const canContinue = $derived(
    step === 1 ? Boolean(device) : step === 2 ? Boolean(device) && step2Errors.length === 0 : true,
  );

  const previewRows = $derived.by(() => {
    if (!device) return [];
    const pricing =
      role === "paid"
        ? `${priceSats.toLocaleString()} sats ${unitLabel(unit)}`
        : role === "free"
          ? "0 sats · free contributor"
          : "Swarm split-sats payout";
    return [
      { label: "Device", value: device.label },
      { label: "Config", value: device.configFile },
      { label: "Role", value: roleLabel(role) },
      { label: "Pricing", value: pricing },
      { label: "Model", value: device.defaultModel || "none (IoT bridge)" },
      {
        label: "Relays",
        value: relayUrl ? `LAN + ${DEFAULT_RELAYS.length} public` : `${DEFAULT_RELAYS.length} public`,
      },
    ];
  });

  const output = $derived.by(() => {
    if (!device) return null;
    return generateOnboarding({
      device,
      role,
      priceSats,
      unit,
      deviceName,
      lanRelayUrl: relayUrl,
      relays: relayUrl ? [relayUrl, ...DEFAULT_RELAYS] : [...DEFAULT_RELAYS],
      model: device.defaultModel,
    });
  });

  function goNext(): void {
    if (!canContinue || step >= 3) return;
    step += 1;
  }

  function goBack(): void {
    if (step > 1) step -= 1;
  }

  function goToStep(target: number): void {
    if (target >= 1 && target <= step) step = target;
  }

  function resetWizard(): void {
    step = 1;
    deviceId = "";
    role = "free";
    priceInput = "10";
    unit = "per-1k-tokens";
    deviceName = "";
    lanUrl = "";
    lanPort = "";
    lastEventId = null;
    ui.toast("Onboarding wizard reset", { tone: "info", dedupeKey: "onboarding-reset" });
  }

  async function publishAnnouncement(): Promise<void> {
    if (!device) return;
    if (!auth.permissions.canSign) {
      ui.authDialogOpen = true;
      ui.toast("Sign in required", {
        tone: "info",
        description: "Connect Extension, Remote/QR, or Local Key to publish kind:31990.",
      });
      return;
    }
    const targetRelays = relays.writeUrls.length > 0 ? relays.writeUrls : relays.readUrls;
    publishing = true;
    try {
      const signed = await publishServiceAnnouncement({
        announcement: {
          name: deviceName.trim() || `${device.label} Node`,
          service: device.defaultModel ? "llm-inference" : "iot-sensor",
          mode: role,
          hardware: device.id,
          models: device.defaultModel ? [device.defaultModel] : [],
          quantizations: announceQuants
            .split(",")
            .map((q) => q.trim())
            .filter(Boolean),
          priceSats: role === "paid" ? priceSats : 0,
          unit,
          status: announceStatus,
        },
        relays: targetRelays,
        signEvent: (event) => auth.signEvent(event),
      });
      lastEventId = signed.id;
      ui.toast("Service announced (kind:31990)", {
        tone: "success",
        description: `Broadcast to ${targetRelays.length} relay${targetRelays.length === 1 ? "" : "s"}.`,
      });
    } catch (error) {
      ui.toast("Publish failed", {
        tone: "error",
        description: error instanceof Error ? error.message : "Could not publish announcement.",
      });
    } finally {
      publishing = false;
    }
  }
</script>

<div class="space-y-5 sm:space-y-6">
  <PageHeader
    eyebrow="Provider · Onboarding"
    title="Provider Onboarding"
    description="Generate a copy-ready CLI command, config.toml, and systemd unit to join the network. Secrets stay as environment placeholders and are never embedded."
    icon={Rocket}
  >
    {#snippet actions()}
      <Button variant="ghost" size="sm" icon={RotateCcw} onclick={resetWizard}>Reset wizard</Button>
    {/snippet}
  </PageHeader>

  <Card padded={true}>
    <div class="flex flex-col gap-3">
      <div class="flex items-center justify-between gap-2 text-[11px]">
        <span class="text-muted">Step {step} of 3</span>
        <span class="font-medium text-fg">{steps[step - 1]?.label}</span>
      </div>
      <div
        class="h-1.5 overflow-hidden rounded-full bg-surface-2"
        role="progressbar"
        aria-label="Onboarding progress"
        aria-valuemin={1}
        aria-valuemax={3}
        aria-valuenow={step}
      >
        <div
          class="h-full rounded-full bg-accent transition-[width] duration-300"
          style:width={`${(step / 3) * 100}%`}
        ></div>
      </div>
      <ol class="grid gap-2 sm:grid-cols-3" aria-label="Onboarding steps">
        {#each steps as item (item.id)}
          <li>
            <button
              type="button"
              class={cn(
                "flex w-full items-center gap-2.5 rounded-[var(--radius-widget)] border px-3 py-2 text-left transition-colors",
                item.id === step
                  ? "border-[var(--accent-border)] bg-[var(--accent-soft)]"
                  : item.id < step
                    ? "border-line bg-surface hover:border-[var(--border-bright)]"
                    : "border-line bg-surface opacity-60",
              )}
              disabled={item.id > step}
              aria-current={item.id === step ? "step" : undefined}
              onclick={() => goToStep(item.id)}
            >
              <span
                class={cn(
                  "grid size-6 shrink-0 place-items-center rounded-full border text-[11px] font-semibold tabular",
                  item.id < step
                    ? "border-transparent bg-[var(--ok-soft)] text-[var(--ok)]"
                    : item.id === step
                      ? "border-transparent bg-accent text-[var(--accent-contrast)]"
                      : "border-line text-muted-2",
                )}
              >
                {#if item.id < step}
                  <Check class="size-3.5" />
                {:else}
                  {item.id}
                {/if}
              </span>
              <span class="min-w-0">
                <span class="block truncate text-xs font-semibold text-fg">{item.label}</span>
                <span class="block truncate text-[10.5px] text-muted-2">{item.hint}</span>
              </span>
            </button>
          </li>
        {/each}
      </ol>
    </div>
  </Card>

  {#if step === 1}
    <Card
      title="Choose your device"
      description="Pick the hardware profile that matches the machine joining the network."
      icon={Cpu}
    >
      <div class="grid gap-3 sm:grid-cols-2 xl:grid-cols-5" role="radiogroup" aria-label="Device type">
        {#each deviceCards as item (item.id)}
          <button
            type="button"
            role="radio"
            aria-checked={deviceId === item.id}
            class={cn(
              "app-card flex h-full flex-col gap-2 p-4 text-left transition-colors",
              deviceId === item.id
                ? "border-[var(--accent-border)] bg-[var(--accent-soft)]"
                : "hover:border-[var(--border-bright)]",
            )}
            onclick={() => (deviceId = item.id)}
          >
            <div class="flex items-center justify-between gap-2">
              <span
                class={cn(
                  "icon-box size-8",
                  deviceId === item.id && "border-transparent bg-[var(--accent-soft)] text-accent",
                )}
              >
                <item.Icon class="size-4" />
              </span>
              {#if deviceId === item.id}
                <span class="inline-flex items-center gap-1 text-[10px] font-semibold text-accent">
                  <Check class="size-3" /> Selected
                </span>
              {/if}
            </div>
            <div>
              <div class="font-display text-sm font-semibold text-fg">{item.label}</div>
              <div class="text-[10.5px] text-muted-2">{item.tagline}</div>
            </div>
            <p class="text-[11px] leading-relaxed text-muted">{item.description}</p>
            <div class="mt-auto truncate font-mono text-[10px] text-muted-2" title={item.configFile}>
              {item.configFile}
            </div>
          </button>
        {/each}
      </div>
    </Card>
  {:else if step === 2}
    <div class="grid gap-5 lg:grid-cols-[minmax(0,1fr)_320px]">
      <Card
        title="Role & mode"
        description="Choose how this node participates and what it charges."
        icon={Coins}
      >
        <div class="space-y-4">
          <div class="grid gap-3 sm:grid-cols-3" role="radiogroup" aria-label="Provider role">
            {#each roleCards as item (item.id)}
              <button
                type="button"
                role="radio"
                aria-checked={role === item.id}
                class={cn(
                  "app-card flex h-full flex-col gap-2 p-3.5 text-left transition-colors",
                  role === item.id
                    ? "border-[var(--accent-border)] bg-[var(--accent-soft)]"
                    : "hover:border-[var(--border-bright)]",
                )}
                onclick={() => (role = item.id)}
              >
                <div class="flex items-center justify-between gap-2">
                  <span
                    class={cn(
                      "icon-box size-7",
                      role === item.id && "border-transparent bg-[var(--accent-soft)] text-accent",
                    )}
                  >
                    <item.Icon class="size-3.5" />
                  </span>
                  {#if role === item.id}
                    <Check class="size-3.5 text-accent" />
                  {/if}
                </div>
                <div>
                  <div class="text-xs font-semibold text-fg">{item.label}</div>
                  <div class="text-[10.5px] text-muted-2">{item.tagline}</div>
                </div>
                <p class="text-[10.5px] leading-relaxed text-muted">{item.description}</p>
              </button>
            {/each}
          </div>

          {#if role === "paid"}
            <div class="grid gap-3 sm:grid-cols-2">
              <label class="block min-w-0">
                <span class="mb-1 block text-[11px] font-medium text-muted">Price (sats)</span>
                <input
                  class="input tabular"
                  type="number"
                  min="0"
                  step="1"
                  value={priceInput}
                  oninput={(event) => (priceInput = event.currentTarget.value)}
                  aria-label="Price in sats"
                  aria-invalid={Boolean(priceError)}
                />
              </label>
              <label class="block min-w-0">
                <span class="mb-1 block text-[11px] font-medium text-muted">Unit</span>
                <select class="input" bind:value={unit} aria-label="Pricing unit">
                  {#each PRICE_UNITS as item (item.id)}
                    <option value={item.id}>{item.label}</option>
                  {/each}
                </select>
                <span class="mt-1 block text-[10px] text-muted-2">
                  {PRICE_UNITS.find((item) => item.id === unit)?.hint ?? ""}
                </span>
              </label>
            </div>
            <p class="text-[10.5px] leading-relaxed text-muted-2">
              NIP-90 DVM requests bill via <code class="font-mono">--price-msats</code>
              ({priceSats.toLocaleString()} sats = {(priceSats * 1000).toLocaleString()} msats). The unit is written
              to your generated config for marketplace metadata.
            </p>
          {:else if role === "free"}
            <div class="rounded-[var(--radius-widget)] border border-line bg-surface px-3 py-2.5 text-[11px] leading-relaxed text-muted">
              Advertises 0-sat tasks to the community. Contributions build NIP-32 reputation for this node.
            </div>
          {:else}
            <div class="rounded-[var(--radius-widget)] border border-line bg-surface px-3 py-2.5 text-[11px] leading-relaxed text-muted">
              Runs <code class="font-mono">bitos-ai worker</code> in a LAN or Internet cluster with pipeline layer
              splits. Payouts follow the coordinator's split-sats settlement.
            </div>
          {/if}

          <label class="block min-w-0">
            <span class="mb-1 block text-[11px] font-medium text-muted">Device name (optional)</span>
            <input
              class="input"
              maxlength="48"
              placeholder="Mac mini M1 · Office"
              bind:value={deviceName}
              aria-label="Optional device name"
            />
          </label>

          <div class="space-y-3 rounded-[var(--radius-widget)] border border-line bg-surface p-3">
            <div>
              <div class="text-xs font-semibold text-fg">LAN relay (optional)</div>
              <p class="mt-0.5 text-[10.5px] leading-relaxed text-muted-2">
                Connect to a local relay such as <code class="font-mono">ws://192.168.2.8</code> on port 7777. It is
                added to the generated relay list.
              </p>
            </div>
            <div class="grid gap-3 sm:grid-cols-[minmax(0,1fr)_120px]">
              <label class="block min-w-0">
                <span class="mb-1 block text-[11px] font-medium text-muted">LAN relay URL</span>
                <input
                  class="input font-mono"
                  placeholder="ws://192.168.2.8"
                  bind:value={lanUrl}
                  aria-label="LAN relay URL"
                />
              </label>
              <label class="block min-w-0">
                <span class="mb-1 block text-[11px] font-medium text-muted">Port</span>
                <input
                  class="input font-mono"
                  inputmode="numeric"
                  placeholder="7777"
                  bind:value={lanPort}
                  aria-label="LAN relay port"
                />
              </label>
            </div>
            {#if relayUrl}
              <div class="text-[10.5px] text-muted-2">
                Resolved relay: <span class="font-mono text-toned">{relayUrl}</span>
              </div>
            {/if}
          </div>

          {#if step2Errors.length > 0}
            <div
              role="alert"
              class="flex items-start gap-2 rounded-[var(--radius-widget)] border border-[var(--err-border)] bg-[var(--err-soft)] px-3 py-2 text-[11px] text-[var(--err)]"
            >
              <Info class="mt-0.5 size-3.5 shrink-0" />
              <ul class="list-inside list-disc space-y-0.5">
                {#each step2Errors as error (error)}
                  <li>{error}</li>
                {/each}
              </ul>
            </div>
          {/if}
        </div>
      </Card>

      <Card
        title="Selection preview"
        description="Quick summary before generating output."
        icon={ShieldCheck}
      >
        <dl class="space-y-2">
          {#each previewRows as row (row.label)}
            <div class="flex items-center justify-between gap-3 rounded-[var(--radius-widget)] border border-line bg-surface px-3 py-2">
              <dt class="text-[11px] text-muted">{row.label}</dt>
              <dd class="truncate text-right text-[11px] font-medium text-fg" title={row.value}>{row.value}</dd>
            </div>
          {/each}
        </dl>
        {#if deviceName.trim()}
          <p class="mt-3 text-[10.5px] text-muted-2">
            Service label: <span class="text-toned">{deviceName.trim()}</span>
          </p>
        {/if}
      </Card>
    </div>
  {:else}
    {#if output && device}
      <div class="space-y-5 fade-up">
        <Card
          title="Review & generate"
          description="Copy each block to your host. No real secrets are embedded."
          icon={Rocket}
        >
          <div class="grid gap-2 sm:grid-cols-2">
            {#each output.summary as row (row.label)}
              <div class="flex items-center justify-between gap-3 rounded-[var(--radius-widget)] border border-line bg-surface px-3 py-2">
                <span class="shrink-0 text-[11px] text-muted">{row.label}</span>
                <span class="truncate text-right text-[11px] font-medium text-fg" title={row.value}>{row.value}</span>
              </div>
            {/each}
          </div>
        </Card>

        <div class="grid gap-5 xl:grid-cols-2">
          <Card
            title="1 · CLI command"
            description="Copy-ready command using documented worker / nostr dvm flags."
            icon={Terminal}
          >
            <CodeBlock
              code={output.cliCommand}
              language="bash"
              filename="Terminal"
              maxHeight="180px"
            />
            <p class="mt-2 text-[10.5px] leading-relaxed text-muted-2">
              The global <code class="font-mono">--config</code> flag precedes the subcommand; CLI flags override
              config defaults. Swap in a registered model from <code class="font-mono">bitos-ai model list</code> if
              needed.
            </p>
          </Card>

          <Card
            title="2 · Secret placeholder"
            description="Environment variable only — never pasted into the dashboard."
            icon={ShieldCheck}
          >
            <CodeBlock
              code={output.envSnippet}
              language="bash"
              filename="/etc/bitos-ai/worker.env"
              maxHeight="180px"
            />
            <p class="mt-2 text-[10.5px] leading-relaxed text-muted-2">
              Prefer a NIP-46 signer/extension or host secret management. The placeholder is read by the CLI from
              <code class="font-mono">BITOS_AI_NOSTR_NSEC</code>; the dashboard never stores or displays the real
              value.
            </p>
          </Card>
        </div>

        <Card
          title={`3 · Generated config · ${output.configPath}`}
          description="Matches the documented config schema; unknown keys are rejected at startup."
          icon={FileText}
        >
          <CodeBlock
            code={output.configToml}
            language="toml"
            filename={output.configPath}
            maxHeight="420px"
          />
        </Card>

        {#if output.systemdUnit && output.systemdFilename}
          <Card
            title="4 · systemd unit (Linux / Raspberry Pi)"
            description="Save as a unit file, install the config and env placeholder, then enable the service."
            icon={Server}
          >
            <CodeBlock
              code={output.systemdUnit}
              language="ini"
              filename={`/etc/systemd/system/${output.systemdFilename}`}
              maxHeight="340px"
            />
            {#if output.systemdInstallSteps.length > 0}
              <ol class="mt-3 space-y-1.5">
                {#each output.systemdInstallSteps as line, index (line)}
                  <li class="flex gap-2 text-[10.5px] text-muted">
                    <span class="shrink-0 font-mono text-muted-2">{index + 1}.</span>
                    <code class="break-all font-mono text-toned">{line}</code>
                  </li>
                {/each}
              </ol>
            {/if}
            <p class="mt-3 text-[10.5px] leading-relaxed text-muted-2">{output.platformNote}</p>
          </Card>
        {:else}
          <Card
            title="4 · Service deployment"
            description="Platform-specific startup guidance (no systemd on this target)."
            icon={Info}
          >
            <div
              class="flex items-start gap-2 rounded-[var(--radius-widget)] border border-[var(--info-border)] bg-[var(--info-soft)] px-3 py-2.5 text-[11px] text-[var(--info)]"
            >
              <Info class="mt-0.5 size-4 shrink-0" />
              <p class="leading-relaxed">{output.platformNote}</p>
            </div>
          </Card>
        {/if}
        <Card
          title="5 · Publish to Nostr Marketplace (kind:31990)"
          description="Announce this node directly to relays so requesters can discover it immediately."
          icon={Rocket}
        >
          <div class="grid gap-3 sm:grid-cols-2">
            <label class="block">
              <span class="mb-1 block text-[11px] font-medium text-muted">Advertised status</span>
              <select class="input" bind:value={announceStatus}>
                <option value="online">Online</option>
                <option value="idle_only">Idle only</option>
                <option value="paused">Paused</option>
                <option value="offline">Offline</option>
              </select>
            </label>
            <label class="block">
              <span class="mb-1 block text-[11px] font-medium text-muted">Quantizations (comma-separated)</span>
              <input class="input font-mono text-xs" placeholder="Q4_K_M, Q8_0" bind:value={announceQuants} />
            </label>
          </div>
          <div class="mt-3 flex flex-wrap items-center gap-2.5">
            <Button
              variant="primary"
              size="sm"
              icon={Rocket}
              loading={publishing}
              onclick={() => void publishAnnouncement()}
            >
              Publish kind:31990
            </Button>
            {#if lastEventId}
              <span class="font-mono text-[10.5px] text-[var(--ok)]">
                Published: {lastEventId.slice(0, 12)}…
              </span>
            {:else if !auth.permissions.canSign}
              <span class="text-[11px] text-muted-2">Sign in required to sign the event.</span>
            {/if}
          </div>
        </Card>
      </div>
    {/if}
  {/if}

  <div class="flex flex-wrap items-center justify-between gap-2">
    <Button variant="outline" size="sm" icon={ChevronLeft} disabled={step === 1} onclick={goBack}>
      Back
    </Button>
    <div class="flex items-center gap-2">
      {#if step === 3}
        <Button variant="ghost" size="sm" icon={RotateCcw} onclick={resetWizard}>Start over</Button>
      {:else}
        <Button variant="primary" size="sm" disabled={!canContinue} onclick={goNext}>
          Next <ChevronRight class="size-3.5" />
        </Button>
      {/if}
    </div>
  </div>
</div>
