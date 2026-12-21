<script lang="ts">
  import { ArrowRight, Moon, RefreshCw, Search, Sun } from "@lucide/svelte";
  import { ROUTES, router } from "$lib/router.svelte";
  import { ui } from "$state/ui.svelte";
  import { relays } from "$state/relays.svelte";
  import { nodes } from "$state/nodes.svelte";
  import { jobs } from "$state/jobs.svelte";

  let query = $state("");
  let index = $state(0);

  const commands = $derived.by(() => {
    const list: Array<{ id: string; label: string; hint: string; icon: any; run: () => void }> = ROUTES.map((r) => ({
      id: `route:${r.path}`,
      label: r.label,
      hint: r.description,
      icon: ArrowRight,
      run: () => router.navigate(r.path),
    }));
    list.push(
      {
        id: "cmd:theme",
        label: "Toggle light / dark theme",
        hint: "Appearance",
        icon: ui.resolvedTheme === "dark" ? Sun : Moon,
        run: () => ui.toggleTheme(),
      },
      {
        id: "cmd:probe",
        label: "Probe all relays now",
        hint: "Measure RTT for enabled relays",
        icon: RefreshCw,
        run: () => void relays.probeAll(),
      },
      {
        id: "cmd:sync",
        label: "Refresh marketplace nodes",
        hint: "Pull /v1/marketplace/workers",
        icon: RefreshCw,
        run: () => void nodes.refreshFromApi(),
      },
    );
    void jobs;
    return list;
  });

  const filtered = $derived.by(() => {
    const q = query.trim().toLowerCase();
    if (!q) return commands;
    return commands.filter((c) => `${c.label} ${c.hint}`.toLowerCase().includes(q));
  });

  function close(): void {
    ui.setCommandOpen(false);
    query = "";
    index = 0;
  }

  function run(item: (typeof commands)[number] | undefined): void {
    if (!item) return;
    item.run();
    close();
  }

  function onKeydown(event: KeyboardEvent): void {
    if (!ui.commandOpen) return;
    if (event.key === "Escape") {
      close();
    } else if (event.key === "ArrowDown") {
      event.preventDefault();
      index = (index + 1) % Math.max(1, filtered.length);
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      index = (index - 1 + Math.max(1, filtered.length)) % Math.max(1, filtered.length);
    } else if (event.key === "Enter") {
      event.preventDefault();
      run(filtered[index]);
    }
  }

  function onGlobalKeydown(event: KeyboardEvent): void {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      if (ui.commandOpen) close();
      else ui.setCommandOpen(true);
    }
  }
</script>

<svelte:window onkeydown={onKeydown} onkeydowncapture={onGlobalKeydown} />

{#if ui.commandOpen}
  <div
    class="fixed inset-0 z-[80] flex items-start justify-center bg-[var(--scrim)] px-4 pt-20 backdrop-blur-sm animate-fade"
    role="presentation"
    onclick={(e) => {
      if (e.target === e.currentTarget) close();
    }}
  >
    <div class="app-card w-full max-w-lg overflow-hidden" role="dialog" aria-modal="true" aria-label="Command palette">
      <div class="flex items-center gap-2 border-b border-line px-3.5 py-3">
        <Search class="size-4 shrink-0 text-muted-2" />
        <input
          class="input-bare min-w-0 flex-1 text-sm"
          placeholder="Type a view or command…"
          bind:value={query}
          oninput={() => (index = 0)}
          aria-label="Command search"
        />
        <kbd class="rounded border border-line bg-surface-2 px-1.5 py-0.5 font-mono text-[10px] text-muted-2">ESC</kbd>
      </div>
      <div class="max-h-80 overflow-y-auto p-2">
        {#if filtered.length === 0}
          <p class="px-3 py-6 text-center text-xs text-muted-2">No matching commands.</p>
        {:else}
          {#each filtered as item, i (item.id)}
            <button
              type="button"
              class="flex w-full items-center gap-2.5 rounded-[var(--radius-control)] px-2.5 py-2 text-left transition-colors {i === index ? 'bg-accent-soft' : 'hover:bg-surface-2'}"
              onmouseenter={() => (index = i)}
              onclick={() => run(item)}
            >
              <item.icon class="size-3.5 shrink-0 text-accent" />
              <span class="min-w-0 flex-1">
                <span class="block truncate text-xs font-semibold text-fg">{item.label}</span>
                <span class="block truncate text-[10.5px] text-muted-2">{item.hint}</span>
              </span>
            </button>
          {/each}
        {/if}
      </div>
    </div>
  </div>
{/if}
