<script lang="ts">
  import { PanelLeftClose, X, Zap } from "@lucide/svelte";
  import { routeGroups, router } from "$lib/router.svelte";
  import { cn } from "$lib/utils";
  import { auth } from "$state/auth.svelte";
  import { jobs } from "$state/jobs.svelte";
  import { relays } from "$state/relays.svelte";
  import { ui } from "$state/ui.svelte";
  import NavItem from "./NavItem.svelte";
  import SettingsNav from "./SettingsNav.svelte";

  const groups = routeGroups();
  const logoSrc = $derived(
    ui.resolvedTheme === "dark"
      ? "/static/bitos-logo-animated-dark.svg"
      : "/static/bitos-logo-animated.svg",
  );

  const isSettings = $derived(router.path === "/settings" || router.path.startsWith("/settings/"));
  // Settings keeps the sidebar expanded (console parity) so the settings menu is always legible.
  const collapsed = $derived(ui.sidebarCollapsed && !isSettings);

  const badgeFor = (path: string): string | number | null => {
    if (path === "/tasks") return jobs.openTasksCount || null;
    if (path === "/relays") return relays.connectedCount || null;
    if (path === "/chat") return "E2EE";
    return null;
  };

  let avatarFailed = $state(false);
  const avatarUrl = $derived(auth.avatarUrl);
  $effect(() => {
    void avatarUrl;
    avatarFailed = false;
  });

  function isActive(path: string): boolean {
    return router.path === path;
  }

  function go(path: string): void {
    router.navigate(path);
    ui.setMobileNav(false);
  }

  function openIdentity(): void {
    ui.setMobileNav(false);
    if (auth.mode === "none") {
      ui.authDialogOpen = true;
    } else {
      router.navigate("/settings/identity");
    }
  }
</script>

{#if ui.mobileNavOpen}
  <button
    type="button"
    aria-label="Close navigation"
    class="fixed inset-0 z-40 bg-[var(--scrim)] backdrop-blur-sm lg:hidden"
    onclick={() => ui.setMobileNav(false)}
  ></button>
{/if}

<aside
  class={cn(
    "fixed inset-y-0 left-0 z-50 flex flex-col border-r border-line bg-panel transition-all duration-200 lg:sticky lg:top-0 lg:z-30 lg:h-screen lg:translate-x-0 lg:bg-transparent",
    collapsed ? "w-[68px]" : "w-[244px]",
    ui.mobileNavOpen ? "translate-x-0" : "-translate-x-full",
  )}
  aria-label="Sidebar navigation"
>
  {#if isSettings}
    <SettingsNav />
  {:else}
    <!-- Brand -->
    <div
      class={cn(
        "flex h-16 shrink-0 items-center",
        collapsed ? "justify-center px-2" : "justify-between px-4",
      )}
    >
      {#if collapsed}
        <button
          type="button"
          class="grid size-10 shrink-0 place-items-center rounded-xl transition hover:bg-surface-2"
          onclick={() => ui.toggleSidebar()}
          title="Show sidebar"
          aria-label="Show sidebar"
          aria-expanded={false}
        >
          <img src="/static/bitos-icon.svg" alt="BitOS" class="size-9 object-contain" />
        </button>
      {:else}
        <button
          type="button"
          class="flex min-w-0 items-center gap-2.5"
          onclick={() => go("/marketplace")}
          title="Go to home"
          aria-label="BitOS Intelligence home"
        >
          <img src={logoSrc} alt="" class="h-9 w-auto max-w-[52px] shrink-0 object-contain" aria-hidden="true" />
          <span class="min-w-0 text-left">
            <span class="block truncate font-display text-[0.9rem] font-bold tracking-[-0.02em] text-fg">
              BitOS <span class="text-accent">Intelligence</span>
            </span>
            <span class="block truncate text-[10px] text-muted-2">Local-First AI · Nostr</span>
          </span>
        </button>
        <button
          type="button"
          class="btn btn-ghost btn-icon btn-sm hidden lg:inline-flex"
          title="Collapse sidebar"
          aria-label="Collapse sidebar"
          onclick={() => ui.toggleSidebar()}
        >
          <PanelLeftClose class="size-4" />
        </button>
      {/if}
      <button
        type="button"
        class="btn btn-ghost btn-icon btn-sm lg:hidden"
        aria-label="Close navigation"
        onclick={() => ui.setMobileNav(false)}
      >
        <X class="size-4" />
      </button>
    </div>

    <!-- Nav groups -->
    <nav class="min-h-0 flex-1 overflow-y-auto px-2.5 py-4" aria-label="Primary navigation">
      {#each groups as group (group.label)}
        <div class="mb-5">
          {#if !collapsed}
            <div class="dash-eyebrow mb-1.5 px-2.5">{group.label}</div>
          {:else}
            <div class="mx-auto mb-2 h-px w-6 bg-line first:hidden"></div>
          {/if}
          <div class="space-y-0.5">
            {#each group.routes as route (route.path)}
              <NavItem
                {route}
                active={isActive(route.path)}
                {collapsed}
                badge={badgeFor(route.path)}
                onclick={() => go(route.path)}
              />
            {/each}
          </div>
        </div>
      {/each}
    </nav>

    <!-- Footer -->
    {#if !collapsed}
      <div class="shrink-0 p-3">
        <button
          type="button"
          class="flex w-full items-center gap-2.5 rounded-[var(--radius-control)] border border-line bg-surface px-2.5 py-2 text-left transition hover:border-(--border-bright)"
          onclick={openIdentity}
          title={auth.mode === "none" ? "Sign in or connect identity" : "View & edit profile"}
        >
          {#if avatarUrl && !avatarFailed}
            <img
              src={avatarUrl}
              alt=""
              class="size-7 shrink-0 rounded-full object-cover ring-1 ring-line"
              referrerpolicy="no-referrer"
              onerror={() => (avatarFailed = true)}
            />
          {:else}
            <span class="grid size-7 shrink-0 place-items-center rounded-lg bg-accent-soft text-accent">
              <Zap class="size-3.5" />
            </span>
          {/if}
          <span class="min-w-0 flex-1">
            <span class="block truncate text-[11.5px] font-semibold text-fg">
              {auth.mode === "none" ? "Sign in / Connect" : auth.displayName}
            </span>
            <span class="block truncate text-[10px] text-muted-2">
              {auth.mode === "none"
                ? "Extension, QR, or local key"
                : `${auth.signerLabel} · ${auth.permissions.role}`}
            </span>
          </span>
        </button>
      </div>
    {/if}
  {/if}
</aside>
