<script lang="ts">
  import {
    Activity,
    ArrowLeft,
    ArrowUpRight,
    Cpu,
    FileJson,
    Palette,
    Radio,
    Search,
    Server,
    ShieldCheck,
  } from "@lucide/svelte";
  import { router } from "$lib/router.svelte";
  import { cn, shortKey } from "$lib/utils";
  import { auth } from "$state/auth.svelte";
  import { ui } from "$state/ui.svelte";

  interface SettingsNavItem {
    label: string;
    to: string;
    icon: any;
    description: string;
  }

  const groups: Array<{ label: string; items: SettingsNavItem[] }> = [
    {
      label: "Preferences",
      items: [
        { label: "Appearance", to: "/settings/appearance", icon: Palette, description: "Theme, corner radius and density." },
        { label: "Diagnostics", to: "/settings/diagnostics", icon: FileJson, description: "Redacted support checklist and exports." },
      ],
    },
    {
      label: "Node",
      items: [
        { label: "Endpoints", to: "/settings/endpoints", icon: Server, description: "Saved bitos-ai serve endpoints and API keys." },
        { label: "Identity & Security", to: "/settings/identity", icon: ShieldCheck, description: "Profile, NIP-07, Remote/QR, local key, backups and node security." },
      ],
    },
  ];

  const quickLinks = [
    { label: "Models & Runtime", to: "/models", icon: Cpu },
    { label: "Metrics", to: "/monitor/metrics", icon: Activity },
    { label: "Join Relay", to: "/relays", icon: Radio },
  ];

  let query = $state("");

  const filteredGroups = $derived.by(() => {
    const needle = query.trim().toLowerCase();
    if (!needle) return groups;
    return groups
      .map((group) => ({
        ...group,
        items: group.items.filter((item) =>
          `${item.label} ${item.description} ${group.label}`.toLowerCase().includes(needle),
        ),
      }))
      .filter((group) => group.items.length > 0);
  });

  function isActive(to: string): boolean {
    if (to === "/settings/endpoints") {
      return router.path === "/settings" || router.path === "/settings/" || router.path === to;
    }
    return router.path === to || router.path.startsWith(`${to}/`);
  }

  function go(to: string): void {
    router.navigate(to);
    ui.setMobileNav(false);
  }

  let avatarFailed = $state(false);
  const avatarUrl = $derived(auth.avatarUrl);
  $effect(() => {
    void avatarUrl;
    avatarFailed = false;
  });

  const identityTitle = $derived(
    auth.mode === "none"
      ? "Sign in / Connect"
      : auth.profile?.displayName || auth.profile?.name || (auth.npub ? shortKey(auth.npub, 10) : auth.identityLabel),
  );
  const identitySubtitle = $derived(
    auth.mode === "none"
      ? "Extension, QR, or local key"
      : auth.profile?.nip05 || auth.signerLabel,
  );

  function openProfile(): void {
    if (auth.mode === "none") {
      ui.setMobileNav(false);
      ui.authDialogOpen = true;
    } else {
      go("/settings/identity");
    }
  }
</script>

<div class="flex h-full min-h-0 flex-col">
  <!-- Back to app -->
  <div class="flex h-16 shrink-0 items-center justify-between gap-2 px-3.5">
    <button
      type="button"
      class="inline-flex items-center gap-2 rounded-[var(--radius-control)] px-1.5 py-1.5 text-[13px] font-semibold text-fg transition hover:bg-surface-2"
      onclick={() => go("/marketplace")}
    >
      <ArrowLeft class="size-4 text-muted" />
      Back to app
    </button>
    <button
      type="button"
      class="btn btn-ghost btn-icon btn-sm lg:hidden"
      aria-label="Close navigation"
      onclick={() => ui.setMobileNav(false)}
    >
      ✕
    </button>
  </div>

  <!-- Search + identity -->
  <div class="shrink-0 px-3 pb-3">
    <label class="relative block">
      <Search class="pointer-events-none absolute left-3 top-1/2 size-3.5 -translate-y-1/2 text-muted-2" />
      <input
        type="search"
        class="input !h-9 !rounded-full !pl-8 pr-3 text-xs"
        placeholder="Search settings…"
        aria-label="Search settings"
        bind:value={query}
      />
    </label>

    <div class="mt-4">
      <p class="dash-eyebrow px-2 pb-1.5">Profile</p>
      <button
        type="button"
        class="flex w-full items-center gap-2.5 rounded-[var(--radius-control)] border border-transparent px-2 py-2 text-left transition hover:border-line hover:bg-surface-2"
        onclick={openProfile}
        title={auth.mode === "none" ? "Open sign-in modal" : "Open Identity & Profile"}
      >
        {#if avatarUrl && !avatarFailed}
          <img
            src={avatarUrl}
            alt=""
            class="size-8 shrink-0 rounded-full object-cover ring-1 ring-line"
            referrerpolicy="no-referrer"
            onerror={() => (avatarFailed = true)}
          />
        {:else}
          <img src="/static/bitos-icon.svg" alt="" class="size-8 shrink-0 object-contain" aria-hidden="true" />
        {/if}
        <span class="min-w-0 flex-1">
          <span class="block truncate text-xs font-semibold text-fg">{identityTitle}</span>
          <span class="block truncate text-[10.5px] text-muted-2">{identitySubtitle}</span>
        </span>
        <ArrowUpRight class="size-3.5 shrink-0 text-muted-2" />
      </button>
    </div>
  </div>

  <!-- Sections -->
  <nav class="min-h-0 flex-1 overflow-y-auto overscroll-contain px-3 py-2" aria-label="Settings navigation">
    {#each filteredGroups as group (group.label)}
      <div class="pb-4 last:pb-0">
        <p class="dash-eyebrow px-2.5 pb-1.5 pt-1">{group.label}</p>
        <div class="space-y-0.5">
          {#each group.items as item (item.to)}
            <button
              type="button"
              class={cn(
                "group flex w-full items-center gap-2.5 rounded-[var(--radius-control)] px-2.5 py-2 text-left transition",
                isActive(item.to) ? "bg-accent-soft" : "hover:bg-surface-2",
              )}
              aria-current={isActive(item.to) ? "page" : undefined}
              onclick={() => go(item.to)}
            >
              <item.icon
                class={cn(
                  "size-[18px] shrink-0 transition",
                  isActive(item.to) ? "text-accent" : "text-muted-2 group-hover:text-fg",
                )}
              />
              <span
                class={cn(
                  "min-w-0 flex-1 truncate text-[13px] transition",
                  isActive(item.to) ? "font-semibold text-accent" : "font-medium text-fg",
                )}
              >
                {item.label}
              </span>
            </button>
          {/each}
        </div>
      </div>
    {/each}

    {#if filteredGroups.length === 0}
      <div class="px-2 py-6 text-center">
        <p class="text-[11px] font-medium text-muted">No matching settings.</p>
      </div>
    {/if}
  </nav>

  <!-- Quick links -->
  {#if !query.trim()}
    <div class="shrink-0 border-t border-line px-3 py-3">
      <p class="dash-eyebrow px-2.5 pb-1.5">Jump to</p>
      {#each quickLinks as link (link.to)}
        <button
          type="button"
          class="flex w-full items-center gap-2.5 rounded-[var(--radius-control)] px-2.5 py-2 text-left text-xs font-medium text-muted transition hover:bg-surface-2 hover:text-fg"
          onclick={() => go(link.to)}
        >
          <link.icon class="size-4 text-accent" />
          {link.label}
          <ArrowUpRight class="ml-auto size-3 text-muted-2" />
        </button>
      {/each}
    </div>
  {/if}
</div>
