<script lang="ts">
  import { Monitor, Moon, Palette, RotateCcw, Sun } from "@lucide/svelte";
  import Button from "$components/Button.svelte";
  import Card from "$components/Card.svelte";
  import { cn } from "$lib/utils";
  import { ui } from "$state/ui.svelte";
  import { DENSITY_OPTIONS, RADIUS_OPTIONS, THEME_OPTIONS } from "./settings-helpers";

  function resetDefaults(): void {
    ui.setTheme("dark");
    ui.setRadius("balanced");
    ui.setDensity("comfortable");
    ui.toast("Appearance reset to defaults", { tone: "success" });
  }

  const themeIcons = { dark: Moon, light: Sun, system: Monitor } as const;
</script>

<div class="space-y-5">
  <Card
    title="Theme"
    description="Dark obsidian and light ceramic palettes share the same semantic tokens."
    icon={Palette}
  >
    <div class="grid gap-2.5 sm:grid-cols-3">
      {#each THEME_OPTIONS as option (option.id)}
        {@const Icon = themeIcons[option.id]}
        <button
          type="button"
          class={cn(
            "flex items-center gap-3 rounded-[var(--radius-widget)] border px-3 py-3 text-left transition-colors",
            ui.theme === option.id
              ? "border-[var(--accent-border)] bg-[var(--accent-soft)]"
              : "border-line bg-surface hover:border-(--border-bright)",
          )}
          aria-pressed={ui.theme === option.id}
          onclick={() => ui.setTheme(option.id)}
        >
          <span class="icon-box size-8 shrink-0">
            <Icon class="size-3.5" />
          </span>
          <span class="min-w-0">
            <span class="block text-xs font-semibold text-fg">{option.label}</span>
            <span class="block text-[10.5px] text-muted-2">{option.hint}</span>
          </span>
        </button>
      {/each}
    </div>
  </Card>

  <Card title="Corner radius" description="Controls cards, widgets and form controls across the dashboard.">
    <div class="grid gap-2.5 sm:grid-cols-3">
      {#each RADIUS_OPTIONS as option (option.id)}
        <button
          type="button"
          class={cn(
            "rounded-[var(--radius-widget)] border px-3 py-3 text-left transition-colors",
            ui.radius === option.id
              ? "border-[var(--accent-border)] bg-[var(--accent-soft)]"
              : "border-line bg-surface hover:border-(--border-bright)",
          )}
          aria-pressed={ui.radius === option.id}
          onclick={() => ui.setRadius(option.id)}
        >
          <span
            class={cn(
              "mb-2 block size-8 border-2 border-accent bg-accent-soft",
              option.id === "soft" && "rounded-xl",
              option.id === "balanced" && "rounded-lg",
              option.id === "sharp" && "rounded-sm",
            )}
          ></span>
          <span class="block text-xs font-semibold text-fg">{option.label}</span>
          <span class="block text-[10.5px] text-muted-2">{option.hint}</span>
        </button>
      {/each}
    </div>
  </Card>

  <Card title="Density" description="Adjust table rows and panel padding for your screen.">
    <div class="grid gap-2.5 sm:grid-cols-2">
      {#each DENSITY_OPTIONS as option (option.id)}
        <button
          type="button"
          class={cn(
            "rounded-[var(--radius-widget)] border px-3 py-3 text-left transition-colors",
            ui.density === option.id
              ? "border-[var(--accent-border)] bg-[var(--accent-soft)]"
              : "border-line bg-surface hover:border-(--border-bright)",
          )}
          aria-pressed={ui.density === option.id}
          onclick={() => ui.setDensity(option.id)}
        >
          <span class="mb-2 flex flex-col gap-1">
            <span class="block h-1.5 w-full rounded-full bg-surface-3"></span>
            <span class="block h-1.5 w-3/4 rounded-full bg-surface-3"></span>
            <span class="block h-1.5 w-1/2 rounded-full bg-surface-3"></span>
          </span>
          <span class="block text-xs font-semibold text-fg">{option.label}</span>
          <span class="block text-[10.5px] text-muted-2">{option.hint}</span>
        </button>
      {/each}
    </div>
    <div class="mt-4 flex justify-end">
      <Button variant="outline" size="sm" icon={RotateCcw} onclick={resetDefaults}>Reset defaults</Button>
    </div>
  </Card>
</div>
