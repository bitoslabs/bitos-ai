<script lang="ts">
  import {
    ArrowUpRight,
    Check,
    Copy,
    Globe,
    Pencil,
    RefreshCw,
    Save,
    ShieldCheck,
    X,
    Zap,
  } from "@lucide/svelte";
  import Badge from "$components/Badge.svelte";
  import Button from "$components/Button.svelte";
  import { shortKey } from "$lib/utils";
  import { safeHttpUrl, verifyNip05 } from "$services/nostr-profile";
  import { auth } from "$state/auth.svelte";
  import { relays } from "$state/relays.svelte";
  import { ui } from "$state/ui.svelte";

  let editing = $state(false);
  let avatarFailed = $state(false);
  let bannerFailed = $state(false);
  let copiedField = $state<"npub" | "pubkey" | null>(null);
  let copiedTimer: ReturnType<typeof setTimeout> | null = null;
  let nip05State = $state<"idle" | "checking" | "verified" | "failed">("idle");
  let nip05Reason = $state<string | null>(null);

  let draftName = $state("");
  let draftDisplayName = $state("");
  let draftAbout = $state("");
  let draftPicture = $state("");
  let draftBanner = $state("");
  let draftNip05 = $state("");
  let draftLud16 = $state("");
  let draftWebsite = $state("");

  const avatarUrl = $derived(auth.avatarUrl);
  const bannerUrl = $derived(safeHttpUrl(auth.profile?.banner));
  const websiteUrl = $derived(safeHttpUrl(auth.profile?.website));
  const showAvatar = $derived(Boolean(avatarUrl) && !avatarFailed);
  const showBanner = $derived(Boolean(bannerUrl) && !bannerFailed);
  const heading = $derived(
    auth.profile?.displayName || auth.profile?.name || shortKey(auth.npub, 10),
  );
  const orbBackground = $derived.by(() => {
    const seed = auth.pubkeyHex ?? "bitos";
    let hash = 0;
    for (const ch of seed) hash = (hash * 31 + ch.charCodeAt(0)) % 360;
    return `radial-gradient(circle at 30% 25%, hsl(${hash} 90% 72%), hsl(${(hash + 40) % 360} 82% 54%) 58%, hsl(${(hash + 85) % 360} 70% 36%))`;
  });

  $effect(() => {
    void avatarUrl;
    avatarFailed = false;
  });
  $effect(() => {
    void bannerUrl;
    bannerFailed = false;
  });
  $effect(() => {
    const nip05 = auth.profile?.nip05;
    const pubkey = auth.pubkeyHex;
    if (!nip05 || !pubkey) {
      nip05State = "idle";
      nip05Reason = null;
      return;
    }
    let cancelled = false;
    nip05State = "checking";
    nip05Reason = null;
    void verifyNip05(nip05, pubkey).then((result) => {
      if (cancelled) return;
      nip05State = result.verified ? "verified" : "failed";
      nip05Reason = result.reason ?? null;
    });
    return () => {
      cancelled = true;
    };
  });

  function startEdit(): void {
    draftName = auth.profile?.name ?? "";
    draftDisplayName = auth.profile?.displayName ?? "";
    draftAbout = auth.profile?.about ?? "";
    draftPicture = auth.profile?.picture ?? "";
    draftBanner = auth.profile?.banner ?? "";
    draftNip05 = auth.profile?.nip05 ?? "";
    draftLud16 = auth.profile?.lud16 ?? "";
    draftWebsite = auth.profile?.website ?? "";
    editing = true;
  }

  async function refresh(): Promise<void> {
    const found = await auth.refreshProfile(relays.readUrls);
    if (found) {
      ui.toast("Profile refreshed", {
        tone: "success",
        description: found.displayName || found.name || undefined,
      });
    } else {
      ui.toast("No kind:0 profile found", {
        tone: "info",
        description: "You can create one with Edit profile.",
      });
    }
  }

  async function saveProfile(event: SubmitEvent): Promise<void> {
    event.preventDefault();
    const targetRelays = relays.writeUrls.length > 0 ? relays.writeUrls : relays.readUrls;
    const ok = await auth.updateProfile(
      {
        name: draftName,
        displayName: draftDisplayName,
        about: draftAbout,
        picture: draftPicture,
        banner: draftBanner,
        nip05: draftNip05,
        lud16: draftLud16,
        website: draftWebsite,
      },
      targetRelays,
    );
    if (ok) {
      editing = false;
      ui.toast("Profile published (kind:0)", {
        tone: "success",
        description: `Broadcast to ${targetRelays.length} relay${targetRelays.length === 1 ? "" : "s"}.`,
      });
    } else {
      ui.toast("Profile update failed", {
        tone: "error",
        description: auth.profileError ?? undefined,
      });
    }
  }

  async function copy(field: "npub" | "pubkey", value: string | null, label: string): Promise<void> {
    if (!value) return;
    try {
      await navigator.clipboard.writeText(value);
      copiedField = field;
      ui.toast(label, { tone: "success", dedupeKey: `copy-${field}` });
      if (copiedTimer) clearTimeout(copiedTimer);
      copiedTimer = setTimeout(() => {
        if (copiedField === field) copiedField = null;
      }, 1800);
    } catch {
      ui.toast("Copy failed", { tone: "error" });
    }
  }

  $effect(() => {
    return () => {
      if (copiedTimer) clearTimeout(copiedTimer);
    };
  });
</script>

<section class="overflow-hidden rounded-[var(--radius-widget-lg)] border border-line bg-panel">
  <!-- Banner / Cover -->
  <div
    class="relative h-24 overflow-hidden border-b border-line sm:h-28"
    style="background: radial-gradient(110% 160% at 12% 0%, var(--accent-soft), transparent 58%), linear-gradient(135deg, var(--surface), var(--panel));"
  >
    {#if showBanner}
      <img
        src={bannerUrl}
        alt=""
        class="size-full object-cover"
        referrerpolicy="no-referrer"
        onerror={() => (bannerFailed = true)}
      />
    {:else}
      <div
        class="absolute inset-0 opacity-45"
        style="background-image: radial-gradient(circle at 1px 1px, var(--line-strong) 1px, transparent 0); background-size: 18px 18px"
      ></div>
    {/if}
  </div>

  <div class="px-5 pb-5 sm:px-6 sm:pb-6">
    <!-- Avatar + Actions -->
    <div class="-mt-10 flex flex-wrap items-end justify-between gap-3">
      <div class="relative shrink-0">
        {#if showAvatar}
          <img
            src={avatarUrl}
            alt={heading}
            class="size-20 rounded-full object-cover ring-4 ring-panel"
            referrerpolicy="no-referrer"
            onerror={() => (avatarFailed = true)}
          />
        {:else}
          <span
            class="block size-20 rounded-full ring-4 ring-panel"
            style:background={orbBackground}
            aria-hidden="true"
          ></span>
        {/if}
        {#if auth.permissions.canSign}
          <span
            class="absolute -bottom-0.5 -right-0.5 grid size-6 place-items-center rounded-full border-2 border-panel bg-[var(--ok)] text-white"
            title={auth.signerLabel}
          >
            <Check class="size-3.5" />
          </span>
        {/if}
      </div>

      <div class="mb-1 flex flex-wrap items-center gap-2">
        <Button
          variant="outline"
          size="sm"
          icon={RefreshCw}
          loading={auth.profileLoading}
          onclick={() => void refresh()}
        >
          Refresh
        </Button>
        {#if auth.permissions.canSign && !editing}
          <Button variant="primary" size="sm" icon={Pencil} onclick={startEdit}>
            Edit profile
          </Button>
        {/if}
      </div>
    </div>

    {#if !editing}
      <!-- View Mode -->
      <div class="mt-3.5 flex flex-wrap items-center gap-2">
        <h3 class="text-lg font-bold tracking-tight text-fg">{heading}</h3>
        <Badge tone="ok">
          <ShieldCheck class="size-3" />
          {auth.signerLabel}
        </Badge>
        {#if auth.mode === "nsec"}
          <Badge tone="warn">in-memory</Badge>
        {/if}
        <Badge tone="accent">{auth.permissions.role}</Badge>
      </div>

      <div class="mt-1.5 flex flex-wrap items-center gap-3 text-xs">
        {#if auth.profile?.nip05}
          <span class="inline-flex items-center gap-1 font-medium text-accent">
            {auth.profile.nip05}
            {#if nip05State === "verified"}
              <Badge tone="ok">NIP-05 verified</Badge>
            {:else if nip05State === "failed"}
              <span title={nip05Reason ?? "Could not verify NIP-05"}>
                <Badge tone="muted">unverified</Badge>
              </span>
            {/if}
          </span>
        {/if}
        {#if auth.profile?.lud16}
          <span class="inline-flex items-center gap-1 text-[var(--warn)]">
            <Zap class="size-3" />
            {auth.profile.lud16}
          </span>
        {/if}
      </div>

      {#if auth.profileLoading && !auth.profile}
        <div class="mt-3 space-y-2" aria-hidden="true">
          <span class="block h-3 w-56 max-w-full animate-pulse rounded bg-surface-2"></span>
          <span class="block h-3 w-40 max-w-full animate-pulse rounded bg-surface-2"></span>
        </div>
      {:else if auth.profile?.about}
        <p class="mt-3 max-w-2xl whitespace-pre-line text-sm leading-relaxed text-fg">
          {auth.profile.about}
        </p>
      {:else}
        <p class="mt-3 text-xs text-muted-2">
          No `kind:0` profile metadata loaded from relays yet.
          {#if auth.permissions.canSign}
            Click <strong>Edit profile</strong> to publish your name, avatar, NIP-05, and Lightning
            address.
          {/if}
        </p>
      {/if}

      {#if websiteUrl}
        <a
          href={websiteUrl}
          target="_blank"
          rel="noopener noreferrer"
          class="mt-3 inline-flex items-center gap-1.5 rounded-full border border-line bg-surface px-2.5 py-1 text-[11px] font-medium text-accent transition hover:border-line-strong"
        >
          <Globe class="size-3" />
          {websiteUrl.replace(/^https?:\/\//, "").replace(/\/$/, "")}
          <ArrowUpRight class="size-3" />
        </a>
      {/if}

      <div class="mt-4 grid gap-2.5 sm:grid-cols-2">
        <div class="min-w-0 rounded-[var(--radius-widget)] border border-line bg-surface px-3 py-2.5">
          <div class="flex items-center justify-between gap-2">
            <span class="text-[10.5px] font-medium uppercase tracking-wide text-muted-2">
              Public key (npub)
            </span>
            <button
              type="button"
              class="btn btn-ghost btn-sm !h-6 !px-1.5"
              aria-label="Copy npub"
              onclick={() => void copy("npub", auth.npub, "npub copied")}
            >
              {#if copiedField === "npub"}
                <Check class="size-3 text-[var(--ok)]" />
              {:else}
                <Copy class="size-3" />
              {/if}
            </button>
          </div>
          <p class="mt-1 truncate font-mono text-xs text-fg" title={auth.npub ?? undefined}>
            {auth.npub ?? "—"}
          </p>
        </div>

        <div class="min-w-0 rounded-[var(--radius-widget)] border border-line bg-surface px-3 py-2.5">
          <div class="flex items-center justify-between gap-2">
            <span class="text-[10.5px] font-medium uppercase tracking-wide text-muted-2">
              Hex pubkey
            </span>
            <button
              type="button"
              class="btn btn-ghost btn-sm !h-6 !px-1.5"
              aria-label="Copy hex pubkey"
              onclick={() => void copy("pubkey", auth.pubkeyHex, "Hex pubkey copied")}
            >
              {#if copiedField === "pubkey"}
                <Check class="size-3 text-[var(--ok)]" />
              {:else}
                <Copy class="size-3" />
              {/if}
            </button>
          </div>
          <p class="mt-1 truncate font-mono text-xs text-fg" title={auth.pubkeyHex ?? undefined}>
            {auth.pubkeyHex ?? "—"}
          </p>
        </div>
      </div>
    {:else}
      <!-- Edit Mode (publishes kind:0) -->
      <form class="mt-4 space-y-3" onsubmit={saveProfile}>
        <div class="grid gap-3 sm:grid-cols-2">
          <label class="block">
            <span class="mb-1 block text-[11px] font-medium text-muted">Display name</span>
            <input class="input" placeholder="Alice" bind:value={draftDisplayName} />
          </label>
          <label class="block">
            <span class="mb-1 block text-[11px] font-medium text-muted">Handle / username</span>
            <input class="input" placeholder="alice" bind:value={draftName} />
          </label>
          <label class="block">
            <span class="mb-1 block text-[11px] font-medium text-muted">NIP-05 identifier</span>
            <input class="input font-mono text-xs" placeholder="alice@example.com" bind:value={draftNip05} />
          </label>
          <label class="block">
            <span class="mb-1 block text-[11px] font-medium text-muted">Lightning address (lud16)</span>
            <input class="input font-mono text-xs" placeholder="alice@getalby.com" bind:value={draftLud16} />
          </label>
          <label class="block sm:col-span-2">
            <span class="mb-1 block text-[11px] font-medium text-muted">Bio / About</span>
            <textarea class="input min-h-[76px] resize-y" placeholder="Building open intelligence…" bind:value={draftAbout}></textarea>
          </label>
          <label class="block">
            <span class="mb-1 block text-[11px] font-medium text-muted">Avatar URL</span>
            <input class="input font-mono text-xs" placeholder="https://…/avatar.png" bind:value={draftPicture} />
          </label>
          <label class="block">
            <span class="mb-1 block text-[11px] font-medium text-muted">Banner URL</span>
            <input class="input font-mono text-xs" placeholder="https://…/banner.png" bind:value={draftBanner} />
          </label>
          <label class="block sm:col-span-2">
            <span class="mb-1 block text-[11px] font-medium text-muted">Website</span>
            <input class="input font-mono text-xs" placeholder="https://example.com" bind:value={draftWebsite} />
          </label>
        </div>

        {#if auth.profileError}
          <p class="text-xs text-[var(--err)]" role="alert">{auth.profileError}</p>
        {/if}

        <div class="flex flex-wrap items-center justify-end gap-2 pt-1">
          <Button variant="ghost" size="sm" icon={X} onclick={() => (editing = false)}>
            Cancel
          </Button>
          <Button type="submit" variant="primary" size="sm" icon={Save} loading={auth.profileSaving}>
            Publish kind:0
          </Button>
        </div>
      </form>
    {/if}
  </div>
</section>
