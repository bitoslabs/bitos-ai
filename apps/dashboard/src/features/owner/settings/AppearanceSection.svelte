<script lang="ts">
  import { Check, RotateCcw } from "@lucide/svelte";
  import Button from "$components/Button.svelte";
  import SettingsPills from "$components/SettingsPills.svelte";
  import SettingsRow from "$components/SettingsRow.svelte";
  import SettingsSection from "$components/SettingsSection.svelte";
  import type { AccentMode } from "$lib/types";
  import { ui } from "$state/ui.svelte";
  import {
    DENSITY_OPTIONS,
    MOTION_OPTIONS,
    RADIUS_OPTIONS,
    THEME_OPTIONS,
    WIDTH_OPTIONS,
  } from "./settings-helpers";

  const modePreviews: Record<string, { bg: string; sidebar: string; strong: string; muted: string; accent: string }> = {
    light: {
      bg: "#f7f8fb",
      sidebar: "#eef0f6",
      strong: "#18181b",
      muted: "#a1a1aa",
      accent: "#6d28d9",
    },
    dark: {
      bg: "#0b0e14",
      sidebar: "#12151d",
      strong: "#f3f5f8",
      muted: "#5a6373",
      accent: "#a775ff",
    },
    system: {
      bg: "linear-gradient(105deg, #fcfcfc 0 50%, #0b0e14 50% 100%)",
      sidebar: "linear-gradient(180deg, #f4f4f5 0 50%, #12151d 50% 100%)",
      strong: "#8a8f98",
      muted: "#8a8f98",
      accent: "#8d3dff",
    },
  };

  const accents: Array<{ id: AccentMode; name: string; hint: string; light: string; dark: string }> = [
    { id: "violet", name: "Electric violet", hint: "Default BitOS brand", light: "#6d28d9", dark: "#a775ff" },
    { id: "gold", name: "Bitcoin gold", hint: "Warm orange-gold", light: "#c2410c", dark: "#f7931a" },
    { id: "cyan", name: "Cyan", hint: "Cool technical blue", light: "#0891b2", dark: "#22d3ee" },
    { id: "emerald", name: "Emerald", hint: "Green compute balance", light: "#059669", dark: "#34d399" },
    { id: "amber", name: "Amber", hint: "Soft sunlight", light: "#b45309", dark: "#fbbf24" },
    { id: "garden", name: "Garden", hint: "Lime foliage", light: "#4d7c0f", dark: "#c4f042" },
  ];

  const radiusPills = RADIUS_OPTIONS.map((o) => ({ value: o.id, label: o.label }));
  const densityPills = DENSITY_OPTIONS.map((o) => ({ value: o.id, label: o.label }));
  const widthPills = WIDTH_OPTIONS.map((o) => ({ value: o.id, label: o.label }));
  const motionPills = MOTION_OPTIONS.map((o) => ({ value: o.id, label: o.label }));

  const themeOptions = THEME_OPTIONS.map((option) => ({
    ...option,
    preview: modePreviews[option.id],
  }));
  const activeAccent = $derived(accents.find((a) => a.id === ui.accent) ?? accents[0]);
  const activeAccentDot = $derived(ui.resolvedTheme === "dark" ? activeAccent.dark : activeAccent.light);

  function resetAll(): void {
    ui.resetAppearance();
    ui.toast("Appearance reset to defaults", { tone: "success", dedupeKey: "appearance-reset" });
  }
</script>

<div class="space-y-9">
  <SettingsSection
    title="Visual style"
    description="Choose the palette, accent color, density and geometry that match your workspace."
  >
    <SettingsRow
      label="Color mode"
      description="Dark obsidian and light ceramic palettes share the same semantic tokens. System follows your OS preference."
    >
      <div class="flex items-center gap-1.5" role="group" aria-label="Color mode">
        {#each themeOptions as option (option.id)}
          <button
            type="button"
            class={[
              "group flex w-[76px] flex-col items-center gap-1.5 rounded-[var(--radius-widget)] p-1.5 transition",
              ui.theme === option.id ? "bg-accent-soft" : "hover:bg-surface-2",
            ].join(" ")}
            aria-pressed={ui.theme === option.id}
            aria-label={option.label}
            title={`${option.label} · ${option.hint}`}
            onclick={() => ui.setTheme(option.id)}
          >
            <span
              class={[
                "relative block h-11 w-[68px] overflow-hidden rounded-[8px] border transition",
                ui.theme === option.id
                  ? "border-[var(--accent)] ring-2 ring-[var(--accent-glow)]"
                  : "border-[var(--border-bright)] group-hover:border-[var(--accent-border)]",
              ].join(" ")}
              style:background={option.preview.bg}
              aria-hidden="true"
            >
              <span class="absolute inset-y-0 left-0 w-4" style:background={option.preview.sidebar}></span>
              <span
                class="absolute left-5 top-2 h-1 w-7 rounded-full"
                style:background={option.preview.strong}
              ></span>
              <span
                class="absolute left-5 top-4 h-1 w-5 rounded-full"
                style:background={option.preview.muted}
              ></span>
              <span
                class="absolute bottom-2 left-5 h-2 w-8 rounded-[3px]"
                style:background={option.preview.accent}
              ></span>
            </span>
            <span
              class={[
                "text-[10px] font-semibold transition",
                ui.theme === option.id ? "text-fg" : "text-muted",
              ].join(" ")}
            >
              {option.label}
            </span>
          </button>
        {/each}
      </div>
    </SettingsRow>

    <SettingsRow
      label="Accent color"
      description="Used for buttons, links, active navigation items and focus rings across the dashboard."
    >
      <div class="flex flex-wrap items-center gap-1.5" role="group" aria-label="Accent color">
        {#each accents as option (option.id)}
          <button
            type="button"
            class={[
              "grid size-8 place-items-center rounded-full border transition",
              ui.accent === option.id
                ? "border-[var(--accent)] ring-2 ring-[var(--accent-glow)]"
                : "border-line hover:border-[var(--border-bright)]",
            ].join(" ")}
            aria-label={option.name}
            aria-pressed={ui.accent === option.id}
            title={`${option.name} · ${option.hint}`}
            onclick={() => ui.setAccent(option.id)}
          >
            <span
              class="grid size-5 place-items-center rounded-full ring-1 ring-black/10 dark:ring-white/15"
              style:background={`linear-gradient(135deg, ${option.light}, ${option.dark})`}
              aria-hidden="true"
            >
              {#if ui.accent === option.id}
                <Check class="size-3 text-white drop-shadow" />
              {/if}
            </span>
          </button>
        {/each}
      </div>
      <span
        class="inline-flex items-center gap-1.5 rounded-full border border-line bg-panel px-2.5 py-1.5 text-[11px] font-semibold text-fg"
      >
        <span class="size-2 rounded-full" style:background={activeAccentDot} aria-hidden="true"></span>
        {activeAccent.name}
      </span>
    </SettingsRow>

    <SettingsRow
      label="Content width"
      description="Center the main canvas at a readable standard width or stretch it wide for dashboards."
    >
      <SettingsPills
        options={widthPills}
        value={ui.width}
        ariaLabel="Content width"
        onchange={(value) => ui.setWidth(value === "wide" ? "wide" : "standard")}
      />
    </SettingsRow>

    <SettingsRow
      label="Density"
      description="Adjust table rows, cards and settings spacing for your screen."
    >
      <SettingsPills
        options={densityPills}
        value={ui.density}
        ariaLabel="Density"
        onchange={(value) => ui.setDensity(value === "compact" ? "compact" : "comfortable")}
      />
    </SettingsRow>

    <SettingsRow
      label="Corner radius"
      description="Controls cards, widgets and form controls across the dashboard."
    >
      <SettingsPills
        options={radiusPills}
        value={ui.radius}
        ariaLabel="Corner radius"
        onchange={(value) => ui.setRadius(value === "soft" || value === "sharp" ? value : "balanced")}
      />
    </SettingsRow>

    <SettingsRow
      label="Motion"
      description="Reduce transitions and animations for a calmer interface (respects OS reduced-motion too)."
    >
      <SettingsPills
        options={motionPills}
        value={ui.motion}
        ariaLabel="Motion"
        onchange={(value) => ui.setMotion(value === "reduced" ? "reduced" : "full")}
      />
    </SettingsRow>

    <SettingsRow
      label="Reset appearance"
      description="Restore the default dark theme, electric violet accent, standard width, balanced radius and comfortable density."
    >
      <Button variant="outline" size="sm" icon={RotateCcw} onclick={resetAll}>
        Reset defaults
      </Button>
    </SettingsRow>
  </SettingsSection>
</div>
