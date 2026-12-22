<script lang="ts">
  import { AlertTriangle, Check, Copy, RefreshCw, Trash2 } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import StatusDot from "$components/StatusDot.svelte";
  import type { RelayConfig } from "$lib/types";
  import { cn, formatAgo, formatNumber } from "$lib/utils";
  import { relays } from "$state/relays.svelte";
  import RelaySparkline from "./RelaySparkline.svelte";
  import { relayKindLabel, relayRttTone, relayStateMeta } from "./relays-helpers";

  let {
    config,
    now,
    copiedUrl,
    probing = false,
    onCopy,
    onProbe,
    onRemove,
    onToggle,
  }: {
    config: RelayConfig;
    now: number;
    copiedUrl: string | null;
    probing?: boolean;
    onCopy: (url: string) => void;
    onProbe: (url: string) => void;
    onRemove: (url: string) => void;
    onToggle: (url: string, enabled: boolean) => void;
  } = $props();

  const status = $derived(relays.statusFor(config.url));
  const meta = $derived(
    config.enabled
      ? relayStateMeta(status.state)
      : { label: "Disabled", dot: "offline" as const, tone: "muted" as const },
  );
  const kind = $derived(relayKindLabel(config.url));
  const isStaleRtt = $derived(!config.enabled || status.state === "error");
  const rttTone = $derived(status.rttMs !== null ? relayRttTone(status.rttMs) : null);
  const configLabel = $derived.by(() => {
    const flags: string[] = [];
    if (config.read) flags.push("read");
    if (config.write) flags.push("write");
    return flags.join(" / ") || "no caps";
  });
</script>

<div
  class={cn(
    "border-b border-line/60 px-3 py-3 transition-colors last:border-0 hover:bg-surface-2/60",
    !config.enabled && "bg-surface/35 opacity-80 hover:opacity-100",
  )}
>
  <div class="grid grid-cols-1 gap-3 xl:grid-cols-[minmax(0,1fr)_116px_84px_80px_102px_124px_76px] xl:items-center">
    <div class="flex min-w-0 items-start gap-2.5">
      <button
        type="button"
        role="switch"
        aria-checked={config.enabled}
        aria-label={`${config.enabled ? "Disable" : "Enable"} relay ${config.url}`}
        class={cn(
          "relative mt-0.5 inline-flex h-5 w-9 shrink-0 items-center rounded-full border transition-colors",
          config.enabled ? "border-transparent bg-accent" : "border-line bg-surface-2",
        )}
        onclick={() => onToggle(config.url, !config.enabled)}
      >
        <span
          class={cn(
            "inline-block size-3.5 rounded-full bg-white shadow transition-transform",
            config.enabled ? "translate-x-[18px]" : "translate-x-[3px]",
          )}
        ></span>
      </button>

      <div class="min-w-0 flex-1">
        <div class="flex flex-wrap items-center gap-1.5">
          <span class="min-w-0 break-all font-mono text-[11.5px] font-medium text-fg" title={config.url}>
            {config.url}
          </span>
          {#if kind}
            <Badge tone="info">{kind}</Badge>
          {/if}
          <Badge tone="muted" class="hidden sm:inline-flex">{configLabel}</Badge>
          <button
            type="button"
            class="btn btn-ghost btn-icon btn-sm shrink-0"
            aria-label={`Copy relay URL ${config.url}`}
            title="Copy relay URL"
            onclick={() => onCopy(config.url)}
          >
            {#if copiedUrl === config.url}
              <Check class="size-3.5 text-[var(--ok)]" />
            {:else}
              <Copy class="size-3.5" />
            {/if}
          </button>
        </div>
        {#if !config.enabled}
          <p class="mt-1 text-[11px] text-muted-2">Disabled — not used for reads, writes, or probes.</p>
        {:else if status.lastError}
          <p class="mt-1 flex items-start gap-1 text-[11px] leading-relaxed text-[var(--err)]" title={status.lastError}>
            <AlertTriangle class="mt-0.5 size-3 shrink-0" />
            <span class="line-clamp-2 break-all">{status.lastError}</span>
          </p>
        {/if}
      </div>
    </div>

    <div class="flex items-center justify-between gap-2 xl:justify-start">
      <span class="text-[10px] uppercase tracking-wider text-muted-2 xl:hidden">State</span>
      <StatusDot
        state={meta.dot}
        pulse={config.enabled && (status.state === "connected" || status.state === "connecting")}
        label={meta.label}
      />
    </div>

    <div class="flex items-center justify-between gap-2 xl:block xl:text-right">
      <span class="text-[10px] uppercase tracking-wider text-muted-2 xl:hidden">RTT</span>
      {#if status.rttMs !== null}
        <div class="inline-flex items-baseline justify-end gap-1 xl:flex">
          <span
            class={cn(
              "tabular text-xs font-medium",
              isStaleRtt
                ? "text-muted"
                : rttTone === "ok"
                  ? "text-[var(--ok)]"
                  : rttTone === "warn"
                    ? "text-[var(--warn)]"
                    : "text-[var(--err)]",
            )}
            title={isStaleRtt ? "Last recorded RTT before disconnect/error" : "Latest probe RTT"}
          >
            {status.rttMs} ms
          </span>
          {#if isStaleRtt}
            <span class="text-[9.5px] text-muted-2">last</span>
          {/if}
        </div>
        <div class="mt-1 hidden h-1 w-full overflow-hidden rounded-full bg-surface-2 xl:block" aria-hidden="true">
          <div
            class={cn(
              "h-full rounded-full transition-all",
              isStaleRtt
                ? "bg-muted-2/60"
                : rttTone === "ok"
                  ? "bg-[var(--ok)]"
                  : rttTone === "warn"
                    ? "bg-[var(--warn)]"
                    : "bg-[var(--err)]",
            )}
            style:width={`${Math.min(100, Math.max(8, (status.rttMs / 600) * 100))}%`}
          ></div>
        </div>
      {:else}
        <span class="tabular text-xs text-muted-2">—</span>
      {/if}
    </div>

    <div class="flex items-center justify-between gap-2 xl:block xl:text-right">
      <span class="text-[10px] uppercase tracking-wider text-muted-2 xl:hidden">Events/min</span>
      <span class="tabular text-xs text-toned">{formatNumber(status.eventsPerMin)}</span>
    </div>

    <div class="flex items-center justify-between gap-2 xl:block">
      <span class="text-[10px] uppercase tracking-wider text-muted-2 xl:hidden">Last connected</span>
      <span
        class="text-[11px] text-muted"
        title={status.lastConnectedAt ? new Date(status.lastConnectedAt).toLocaleString() : "Never connected"}
      >
        {formatAgo(status.lastConnectedAt, now)}
      </span>
    </div>

    <div class="flex items-center gap-2 xl:block">
      <span class="shrink-0 text-[10px] uppercase tracking-wider text-muted-2 xl:hidden">RTT history</span>
      <div class="min-w-0 flex-1 xl:w-[124px]">
        <RelaySparkline history={status.history} disabled={!config.enabled} />
      </div>
    </div>

    <div class="flex items-center justify-end gap-1">
      <Button
        variant="ghost"
        size="sm"
        class="btn-icon"
        icon={RefreshCw}
        loading={probing}
        disabled={!config.enabled}
        ariaLabel={`Probe relay ${config.url}`}
        title={config.enabled ? "Probe this relay now" : "Enable relay to probe"}
        onclick={() => onProbe(config.url)}
      />
      <Button
        variant="ghost"
        size="sm"
        class="btn-icon"
        icon={Trash2}
        ariaLabel={`Remove relay ${config.url}`}
        title="Remove relay"
        onclick={() => onRemove(config.url)}
      />
    </div>
  </div>
</div>
