<script lang="ts">
  import Button from "$components/Button.svelte";
  import Drawer from "$components/Drawer.svelte";

  let {
    open = $bindable(false),
    temperature = $bindable(0.7),
    topP = $bindable(0.9),
    maxTokens = $bindable(512),
    modelOverride = $bindable(""),
    seedInput = $bindable(""),
    effectiveModelLabel = "default",
    onreset,
  }: {
    open?: boolean;
    temperature?: number;
    topP?: number;
    maxTokens?: number;
    modelOverride?: string;
    seedInput?: string;
    effectiveModelLabel?: string;
    onreset?: () => void;
  } = $props();
</script>

<Drawer
  bind:open
  title="Sampling controls"
  description="Applied to the next generation request on the selected target."
  width="max-w-md"
>
  {#snippet footer()}
    <Button variant="ghost" onclick={() => onreset?.()}>Reset defaults</Button>
    <Button variant="primary" onclick={() => (open = false)}>Done</Button>
  {/snippet}

  <div class="space-y-5">
    <div>
      <div class="mb-1.5 flex items-center justify-between gap-2">
        <label for="chat-temp" class="text-xs font-semibold text-fg">Temperature</label>
        <span class="font-mono text-[11px] text-muted tabular">{temperature.toFixed(1)}</span>
      </div>
      <input
        id="chat-temp"
        type="range"
        min="0"
        max="2"
        step="0.1"
        class="w-full accent-[var(--accent)]"
        bind:value={temperature}
      />
      <div class="mt-1 flex justify-between text-[10px] text-muted-2">
        <span>0.0 deterministic</span>
        <span>2.0 creative</span>
      </div>
    </div>

    <div>
      <div class="mb-1.5 flex items-center justify-between gap-2">
        <label for="chat-top-p" class="text-xs font-semibold text-fg">Top-p</label>
        <span class="font-mono text-[11px] text-muted tabular">{topP.toFixed(2)}</span>
      </div>
      <input
        id="chat-top-p"
        type="range"
        min="0"
        max="1"
        step="0.05"
        class="w-full accent-[var(--accent)]"
        bind:value={topP}
      />
      <div class="mt-1 flex justify-between text-[10px] text-muted-2">
        <span>0.0 focused</span>
        <span>1.0 full nucleus</span>
      </div>
    </div>

    <label class="block">
      <span class="mb-1.5 block text-xs font-semibold text-fg">Max tokens</span>
      <input
        id="chat-max-tokens"
        type="number"
        min="1"
        max="8192"
        step="32"
        class="input font-mono tabular"
        bind:value={maxTokens}
      />
      <span class="mt-1 block text-[10.5px] text-muted-2">Upper bound on generated completion tokens.</span>
    </label>

    <label class="block">
      <span class="mb-1.5 block text-xs font-semibold text-fg">Model override</span>
      <input
        id="chat-model"
        type="text"
        class="input font-mono"
        placeholder={effectiveModelLabel}
        bind:value={modelOverride}
      />
      <span class="mt-1 block text-[10.5px] text-muted-2">
        Leave empty to use the target's advertised model ({effectiveModelLabel}).
      </span>
    </label>

    <label class="block">
      <span class="mb-1.5 block text-xs font-semibold text-fg">Seed</span>
      <input
        id="chat-seed"
        type="text"
        inputmode="numeric"
        class="input font-mono tabular"
        placeholder="Random (leave empty)"
        bind:value={seedInput}
      />
      <span class="mt-1 block text-[10.5px] text-muted-2">Optional integer seed for reproducible output.</span>
    </label>
  </div>
</Drawer>
