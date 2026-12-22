<script lang="ts">
  import { AlertTriangle, CircleCheck, ScanLine } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import CopyField from "$components/CopyField.svelte";
  import { formatNumber } from "$lib/utils";
  import type { CashuTokenInfo } from "$services/payment-client";
  import { wallet } from "$state/wallet.svelte";

  let tokenInput = $state("");
  let tokenBusy = $state(false);
  let tokenError = $state<string | null>(null);
  let tokenResult = $state<CashuTokenInfo | null>(null);

  async function inspectToken(): Promise<void> {
    tokenError = null;
    const token = tokenInput.trim();
    if (!token) {
      tokenError = "Paste a Cashu ecash token to inspect.";
      return;
    }
    tokenBusy = true;
    try {
      const result = await wallet.inspectToken(token);
      tokenResult = result;
    } catch (error) {
      tokenError = error instanceof Error ? error.message : "Could not inspect token.";
    } finally {
      // Never retain the raw ecash token in the UI after inspection.
      tokenInput = "";
      tokenBusy = false;
    }
  }
</script>

<form
  class="space-y-3"
  onsubmit={(event) => {
    event.preventDefault();
    void inspectToken();
  }}
>
  <div>
    <label for="cashu-token-input" class="mb-1 block text-[11px] font-medium text-muted">Cashu ecash token</label>
    <textarea
      id="cashu-token-input"
      class="input h-auto min-h-[84px] resize-y py-2 font-mono text-[11px] leading-relaxed"
      rows="3"
      placeholder="cashuAeyJ…"
      autocomplete="off"
      autocapitalize="off"
      spellcheck="false"
      bind:value={tokenInput}
      aria-describedby="cashu-token-hint"
    ></textarea>
    <p id="cashu-token-hint" class="mt-1 text-[11px] leading-relaxed text-muted-2">
      Held in memory only for inspection — never logged, stored, or sent to the mint. Input clears after decoding.
    </p>
  </div>
  {#if tokenError}
    <p class="flex items-start gap-1.5 text-[11px] text-[var(--err)]" role="alert">
      <AlertTriangle class="mt-0.5 size-3 shrink-0" />
      <span>{tokenError}</span>
    </p>
  {/if}
  <div class="flex items-center justify-end">
    <Button type="submit" variant="primary" icon={ScanLine} loading={tokenBusy} disabled={tokenBusy || !tokenInput.trim()}>
      Inspect token
    </Button>
  </div>
</form>

{#if tokenResult}
  <div class="mt-4 rounded-[var(--radius-widget)] border border-line bg-surface p-3.5">
    <div class="flex flex-wrap items-center justify-between gap-2">
      <div class="flex flex-wrap items-center gap-1.5">
        {#if tokenResult.valid}
          <Badge tone="ok"><CircleCheck class="size-3" /> Valid ecash token</Badge>
        {:else}
          <Badge tone="err"><AlertTriangle class="size-3" /> Invalid token</Badge>
        {/if}
        <Badge tone="muted">unit {tokenResult.unit}</Badge>
      </div>
      <Button
        variant="ghost"
        size="sm"
        onclick={() => {
          tokenResult = null;
          tokenError = null;
        }}
      >
        Clear
      </Button>
    </div>
    {#if tokenResult.valid}
      <div class="mt-3 grid gap-3 sm:grid-cols-3">
        <div>
          <div class="dash-eyebrow">Amount</div>
          <div class="mt-1 font-display text-base font-bold tabular text-fg">
            {formatNumber(tokenResult.amountSats)} sats
          </div>
        </div>
        <div>
          <div class="dash-eyebrow">Proofs</div>
          <div class="mt-1 font-display text-base font-bold tabular text-fg">{tokenResult.proofs}</div>
        </div>
        <div>
          <div class="dash-eyebrow">Unit</div>
          <div class="mt-1 font-display text-base font-bold text-fg">{tokenResult.unit}</div>
        </div>
      </div>
      {#if tokenResult.mint}
        <CopyField value={tokenResult.mint} label="Mint URL" truncate class="mt-3" />
      {:else}
        <p class="mt-2 text-[11px] text-muted-2">No mint URL encoded in this token.</p>
      {/if}
    {:else}
      <p class="mt-2 text-[11px] leading-relaxed text-[var(--err)]">
        {tokenResult.error ?? "The token could not be decoded."}
      </p>
    {/if}
  </div>
{/if}
