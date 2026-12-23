<script lang="ts">
  import { Menu, Moon, Radio, Search, Sun, UserRound } from "@lucide/svelte";
  import { onMount } from "svelte";
  import AuthDialog from "$features/auth/AuthDialog.svelte";
  import { router } from "$lib/router.svelte";
  import { cn, shortKey } from "$lib/utils";
  import { auth } from "$state/auth.svelte";
  import { relays } from "$state/relays.svelte";
  import { ui } from "$state/ui.svelte";

  let scrolled = $state(false);
  let avatarFailed = $state(false);
  const current = $derived(router.current);
  const avatarUrl = $derived(auth.avatarUrl);
  $effect(() => {
    void avatarUrl;
    avatarFailed = false;
  });
  const isMac = typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.platform || "");
  const shortcut = isMac ? "⌘K" : "Ctrl K";

  function onScroll(): void {
    scrolled = window.scrollY > 12;
  }

  onMount(() => {
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  });
</script>

<header
  class={cn(
    "bd-glass-header relative sticky top-0 z-30 grid h-16 w-full shrink-0 items-center gap-3 px-4 sm:px-6",
    "grid-cols-[minmax(0,1fr)_auto] md:grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)]",
    scrolled && "is-scrolled",
  )}
>
  <!-- Left: mobile menu + page title -->
  <div class="relative z-10 flex min-w-0 items-center gap-2.5">
    <button
      type="button"
      class="btn btn-ghost btn-icon btn-sm lg:hidden"
      aria-label="Open navigation"
      onclick={() => ui.setMobileNav(true)}
    >
      <Menu class="size-4.5" />
    </button>
    <div class="min-w-0">
      <div class="flex min-w-0 items-center gap-2">
        <span class="dash-eyebrow hidden sm:inline">{current.group}</span>
        <span class="hidden text-muted-2 sm:inline">/</span>
        <h1 class="truncate font-display text-sm font-semibold tracking-tight text-fg sm:text-base">
          {current.label}
        </h1>
      </div>
      <p class="hidden truncate text-[11px] text-muted-2 lg:block">{current.description}</p>
    </div>
  </div>

  <!-- Center: single glass command search pill -->
  <div class="hidden min-w-0 justify-center md:flex">
    <button
      type="button"
      class="bd-search-pill flex h-9 w-auto max-w-full cursor-pointer items-center gap-2.5 rounded-[var(--radius-control)] px-3 text-[12.5px] whitespace-nowrap text-muted transition active:scale-[0.99] hover:text-fg focus-visible:border-accent focus-visible:outline-none"
      aria-label="Open command palette"
      title="Command palette (⌘K)"
      onclick={() => ui.setCommandOpen(true)}
    >
      <Search class="size-4 shrink-0 text-muted-2" />
      <span class="min-w-0 truncate">Search views and commands…</span>
      <kbd
        class="ml-1 shrink-0 rounded-md border border-line bg-surface px-1.5 py-0.5 font-mono text-[10px] font-medium text-muted-2"
      >
        {shortcut}
      </kbd>
    </button>
  </div>

  <!-- Right: header controls -->
  <div class="relative z-10 flex shrink-0 items-center justify-end gap-0.5 sm:gap-1">
    <button
      type="button"
      class="btn btn-ghost btn-icon btn-sm md:hidden"
      aria-label="Open command palette"
      title="Search views and commands"
      onclick={() => ui.setCommandOpen(true)}
    >
      <Search class="size-4" />
    </button>

    <div
      class="hidden h-9 items-center divide-x divide-line rounded-full border border-line bg-surface/80 backdrop-blur-sm lg:inline-flex"
    >
      <button
        type="button"
        class="inline-flex h-full items-center gap-1.5 rounded-l-full px-3 text-xs font-medium text-muted transition hover:bg-surface-2 hover:text-fg"
        onclick={() => router.navigate("/relays")}
        title="Connected relays"
        aria-label="Connected relays"
      >
        <Radio class="size-3.5 text-accent" />
        <span class="tabular">{relays.connectedCount}/{relays.enabledUrls.length}</span>
        <span>relays</span>
      </button>

      <button
        type="button"
        class="hidden h-full items-center gap-1.5 rounded-r-full px-3 text-xs font-medium text-muted transition hover:bg-surface-2 hover:text-fg xl:inline-flex"
        onclick={() => router.navigate("/settings")}
        title="Node health"
        aria-label="Node health"
      >
        <span
          class={cn(
            "inline-block size-2 rounded-full",
            auth.nodeHealth === "online"
              ? "bg-[var(--ok)]"
              : auth.nodeHealth === "offline"
                ? "bg-[var(--err)]"
                : "bg-[var(--muted-2)]",
          )}
        ></span>
        <span class="font-mono text-[11px]">
          {shortKey(auth.activeEndpoint?.baseUrl?.replace(/^https?:\/\//, ""), 9)}
        </span>
      </button>
    </div>

    <button
      type="button"
      class="inline-flex h-9 items-center gap-2 rounded-full px-2.5 text-xs font-semibold text-muted transition hover:bg-surface-2 hover:text-fg"
      onclick={() => {
        ui.authDialogOpen = true;
      }}
      title="Identity & authentication"
      aria-label="Identity & authentication"
    >
      {#if avatarUrl && !avatarFailed}
        <img
          src={avatarUrl}
          alt=""
          class="size-5 rounded-full object-cover ring-1 ring-line"
          referrerpolicy="no-referrer"
          onerror={() => (avatarFailed = true)}
        />
      {:else}
        <UserRound class="size-4" />
      {/if}
      <span class="max-w-[120px] truncate sm:max-w-[150px]">{auth.displayName}</span>
      <span class="hidden rounded-full bg-surface-2 px-1.5 py-0.5 text-[10px] font-semibold uppercase text-muted-2 lg:inline">
        {auth.permissions.role}
      </span>
    </button>

    <button
      type="button"
      class="btn btn-ghost btn-icon btn-sm !rounded-full"
      aria-label="Toggle theme"
      title="Toggle theme"
      onclick={() => ui.toggleTheme()}
    >
      {#if ui.resolvedTheme === "dark"}
        <Sun class="size-4" />
      {:else}
        <Moon class="size-4" />
      {/if}
    </button>
  </div>
</header>

<AuthDialog bind:open={ui.authDialogOpen} />
