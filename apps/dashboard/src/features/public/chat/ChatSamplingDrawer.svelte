<script lang="ts">
  import { Dices, Info, RotateCcw, SlidersHorizontal, Sparkles, Thermometer } from "@lucide/svelte";
  import Button from "$components/Button.svelte";
  import Modal from "$components/Modal.svelte";
  import type { ModelInfo } from "$lib/types";
  import { cn } from "$lib/utils";

  let {
    open = $bindable(false),
    temperature = $bindable(0.7),
    topP = $bindable(0.9),
    maxTokens = $bindable(512),
    modelOverride = $bindable(""),
    seedInput = $bindable(""),
    availableModels = [],
    modelsLoading = false,
    effectiveModelLabel = "default",
    onreset,
  }: {
    open?: boolean;
    temperature?: number;
    topP?: number;
    maxTokens?: number;
    modelOverride?: string;
    seedInput?: string;
    availableModels?: ModelInfo[];
    modelsLoading?: boolean;
    effectiveModelLabel?: string;
    onreset?: () => void;
  } = $props();

  function formatModelOption(m: ModelInfo): string {
    const parts: string[] = [m.id];
    if (typeof m.context_length === "number" && m.context_length > 0) {
      parts.push(`${m.context_length} ctx`);
    }
    if (typeof m.quantization === "string" && m.quantization) parts.push(m.quantization);
    if (typeof m.size_bytes === "number" && m.size_bytes > 0) {
      parts.push(`${(m.size_bytes / (1024 * 1024)).toFixed(1)} MiB`);
    }
    return parts.join(" · ");
  }

  const presets = [
    { id: "precise", label: "Precise", hint: "Deterministic", temperature: 0.2, topP: 0.8, maxTokens: 512 },
    { id: "balanced", label: "Balanced", hint: "Default", temperature: 0.7, topP: 0.9, maxTokens: 512 },
    { id: "creative", label: "Creative", hint: "Varied", temperature: 1.15, topP: 0.95, maxTokens: 1024 },
  ];

  const tokenChips = [256, 512, 1024, 2048];

  const activePreset = $derived(
    presets.find(
      (preset) =>
        Math.abs(preset.temperature - temperature) < 0.001 &&
        Math.abs(preset.topP - topP) < 0.001 &&
        preset.maxTokens === maxTokens,
    )?.id ?? null,
  );

  const isDefault = $derived(
    activePreset === "balanced" && modelOverride.trim() === "" && seedInput.trim() === "",
  );

  const tempPct = $derived(`${Math.min(100, Math.max(0, (temperature / 2) * 100)).toFixed(1)}%`);
  const topPPct = $derived(`${Math.min(100, Math.max(0, topP * 100)).toFixed(1)}%`);

  function applyPreset(preset: (typeof presets)[number]): void {
    temperature = preset.temperature;
    topP = preset.topP;
    maxTokens = preset.maxTokens;
  }

  function randomizeSeed(): void {
    seedInput = String(Math.floor(Math.random() * 2_147_483_647));
  }
</script>

<Modal
  bind:open
  title="Sampling controls"
  description="Applied to the next generation request on the selected target."
  size="md"
>
  {#snippet footer()}
    <Button
      variant="ghost"
      icon={RotateCcw}
      disabled={isDefault}
      onclick={() => onreset?.()}
    >
      Reset defaults
    </Button>
    <Button variant="primary" onclick={() => (open = false)}>Done</Button>
  {/snippet}

  <div class="space-y-5">
    <!-- Presets -->
    <div>
      <div class="mb-2 flex items-center justify-between gap-2">
        <div class="flex items-center gap-1.5">
          <Sparkles class="size-3.5 text-accent" />
          <span class="dash-eyebrow">Presets</span>
        </div>
        {#if !activePreset}
          <span class="badge badge-muted">Custom</span>
        {/if}
      </div>
      <div class="grid grid-cols-3 gap-2" role="group" aria-label="Sampling presets">
        {#each presets as preset (preset.id)}
          <button
            type="button"
            class={cn(
              "rounded-[var(--radius-widget-sm)] border px-3 py-2.5 text-left transition-all",
              activePreset === preset.id
                ? "border-[var(--accent-border)] bg-accent-soft shadow-xs"
                : "border-line bg-surface hover:border-(--border-bright) hover:bg-surface-2",
            )}
            aria-pressed={activePreset === preset.id}
            onclick={() => applyPreset(preset)}
          >
            <span
              class={cn(
                "block text-xs font-semibold",
                activePreset === preset.id ? "text-accent" : "text-fg",
              )}
            >
              {preset.label}
            </span>
            <span class="mt-0.5 block text-[10.5px] text-muted">{preset.hint}</span>
            <span class="mt-1.5 block whitespace-nowrap font-mono text-[9.5px] text-muted-2 tabular">
              T {preset.temperature} · p {preset.topP} · {preset.maxTokens}
            </span>
          </button>
        {/each}
      </div>
    </div>

    <div class="grid gap-5 rounded-[var(--radius-widget)] border border-line bg-surface p-4">
      <!-- Temperature -->
      <div>
        <div class="mb-2 flex items-center justify-between gap-2">
          <label for="chat-temp" class="inline-flex items-center gap-1.5 text-xs font-semibold text-fg">
            <Thermometer class="size-3.5 text-accent" />
            Temperature
          </label>
          <span
            class="rounded-md border border-[var(--accent-border)] bg-accent-soft px-2 py-0.5 font-mono text-[11px] font-semibold text-accent tabular"
          >
            {temperature.toFixed(1)}
          </span>
        </div>
        <input
          id="chat-temp"
          type="range"
          min="0"
          max="2"
          step="0.05"
          style="--pct: {tempPct};"
          class="bd-range"
          bind:value={temperature}
        />
        <div class="mt-1.5 flex justify-between text-[10px] text-muted-2">
          <span>0.0 deterministic</span>
          <span>1.0 balanced</span>
          <span>2.0 creative</span>
        </div>
      </div>

      <!-- Top-p -->
      <div>
        <div class="mb-2 flex items-center justify-between gap-2">
          <label for="chat-top-p" class="inline-flex items-center gap-1.5 text-xs font-semibold text-fg">
            <SlidersHorizontal class="size-3.5 text-accent" />
            Top-p (nucleus)
          </label>
          <span
            class="rounded-md border border-[var(--accent-border)] bg-accent-soft px-2 py-0.5 font-mono text-[11px] font-semibold text-accent tabular"
          >
            {topP.toFixed(2)}
          </span>
        </div>
        <input
          id="chat-top-p"
          type="range"
          min="0"
          max="1"
          step="0.05"
          style="--pct: {topPPct};"
          class="bd-range"
          bind:value={topP}
        />
        <div class="mt-1.5 flex justify-between text-[10px] text-muted-2">
          <span>0.0 focused</span>
          <span>0.5 moderate</span>
          <span>1.0 full nucleus</span>
        </div>
      </div>
    </div>

    <div class="grid gap-3 sm:grid-cols-3">
      <div>
        <div class="mb-1.5 flex items-center justify-between gap-2">
          <label for="chat-max-tokens" class="text-xs font-semibold text-fg">Max tokens</label>
          <span class="font-mono text-[10px] text-muted-2 tabular">1–8192</span>
        </div>
        <input
          id="chat-max-tokens"
          type="number"
          min="1"
          max="8192"
          step="32"
          class="input font-mono tabular"
          bind:value={maxTokens}
        />
        <div class="mt-1.5 flex flex-nowrap gap-1">
          {#each tokenChips as chip (chip)}
            <button
              type="button"
              class={cn(
                "rounded-md border px-1.5 py-0.5 font-mono text-[9.5px] tabular transition-colors whitespace-nowrap",
                maxTokens === chip
                  ? "border-[var(--accent-border)] bg-accent-soft text-accent font-semibold"
                  : "border-line bg-surface text-muted-2 hover:border-(--border-bright) hover:text-fg",
              )}
              onclick={() => (maxTokens = chip)}
            >
              {chip}
            </button>
          {/each}
        </div>
      </div>
      <div class="space-y-1.5">
        <div class="flex items-center justify-between gap-2">
          <label for="chat-model-select" class="text-xs font-semibold text-fg">Model</label>
          {#if modelsLoading}
            <span class="font-mono text-[9.5px] text-muted-2">Loading /v1/models…</span>
          {:else if availableModels.length > 0}
            <span class="font-mono text-[9.5px] text-muted-2">{availableModels.length} from /v1/models</span>
          {/if}
        </div>
        {#if availableModels.length > 0}
          <select
            id="chat-model-select"
            class="input font-mono text-[12px]"
            value={modelOverride}
            onchange={(e) => (modelOverride = (e.currentTarget as HTMLSelectElement).value)}
          >
            <option value="">Auto ({effectiveModelLabel})</option>
            {#each availableModels as m (m.id)}
              <option value={m.id}>{formatModelOption(m)}</option>
            {/each}
          </select>
        {/if}
        <input
          id="chat-model"
          type="text"
          class="input font-mono placeholder:italic"
          placeholder={`Auto (${effectiveModelLabel})`}
          aria-label="Model override"
          bind:value={modelOverride}
        />
      </div>
      <div>
        <label for="chat-seed" class="mb-1.5 block text-xs font-semibold text-fg">Seed</label>
        <div class="relative flex items-center">
          <input
            id="chat-seed"
            type="text"
            inputmode="numeric"
            class="input pr-9 font-mono tabular placeholder:italic"
            placeholder="Random"
            bind:value={seedInput}
          />
          <button
            type="button"
            class="absolute right-1.5 grid size-6 place-items-center rounded-md text-muted-2 transition hover:bg-surface-2 hover:text-fg"
            title="Generate random seed"
            aria-label="Generate random seed"
            onclick={randomizeSeed}
          >
            <Dices class="size-3.5" />
          </button>
        </div>
      </div>
    </div>

    <div class="flex items-start gap-2 rounded-[var(--radius-widget-sm)] border border-line bg-surface px-3 py-2.5 text-[11px] leading-relaxed text-muted">
      <Info class="mt-0.5 size-3.5 shrink-0 text-accent" />
      <p>
        Max tokens caps completion length; leave Model override empty to use the target's advertised
        model (<code class="font-mono font-medium text-fg">{effectiveModelLabel}</code>). Seed makes
        output reproducible when the backend supports it.
      </p>
    </div>
  </div>
</Modal>
