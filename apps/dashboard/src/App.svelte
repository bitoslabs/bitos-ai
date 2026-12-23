<script lang="ts">
  import { onDestroy, onMount } from "svelte";
  import CommandPalette from "$components/shell/CommandPalette.svelte";
  import Sidebar from "$components/shell/Sidebar.svelte";
  import Topbar from "$components/shell/Topbar.svelte";
  import ToastHost from "$components/ToastHost.svelte";
  import ChatView from "$features/public/chat/ChatView.svelte";
  import HubView from "$features/public/hub/HubView.svelte";
  import MarketplaceView from "$features/public/marketplace/MarketplaceView.svelte";
  import TasksView from "$features/public/tasks/TasksView.svelte";
  import FleetView from "$features/provider/fleet/FleetView.svelte";
  import EarningsView from "$features/provider/earnings/EarningsView.svelte";
  import OnboardingView from "$features/provider/onboarding/OnboardingView.svelte";
  import ClaimableView from "$features/provider/tasks/ClaimableView.svelte";
  import ModelsView from "$features/owner/models/ModelsView.svelte";
  import SettingsView from "$features/owner/settings/SettingsView.svelte";
  import MetricsView from "$features/monitor/metrics/MetricsView.svelte";
  import RelaysView from "$features/monitor/relays/RelaysView.svelte";
  import WalletView from "$features/wallet/WalletView.svelte";
  import { router } from "$lib/router.svelte";
  import { sharedNostrPoolClient } from "$services/nostr-client";
  import { auth } from "$state/auth.svelte";
  import { hub } from "$state/hub.svelte";
  import { jobs } from "$state/jobs.svelte";
  import { nodes } from "$state/nodes.svelte";
  import { relays } from "$state/relays.svelte";
  import { reputation } from "$state/reputation.svelte";
  import { ui } from "$state/ui.svelte";

  const nostrClient = sharedNostrPoolClient;
  nostrClient.setHooks({
    onRelayEvent: (url) => relays.recordEvent(url),
    onRelayConnect: (url) => relays.markConnected(url),
    onRelayDisconnect: (url, reason) => relays.markDisconnected(url, reason),
  });
  let started = false;

  onMount(() => {
    if (started) return;
    started = true;
    void auth.checkHealth();
    relays.startMonitoring(20_000);
    void nodes.refreshFromApi();
    jobs.startMarketplaceEvents();
    nodes.subscribeNostr(nostrClient, relays.readUrls);
    jobs.subscribeNostr(nostrClient, relays.readUrls);
    hub.subscribeNostr(nostrClient, relays.readUrls);
    reputation.subscribeNostr(nostrClient, relays.readUrls);
  });

  onDestroy(() => {
    relays.stopMonitoring();
    jobs.stopMarketplaceEvents();
    jobs.unsubscribeNostrEvents();
    nodes.unsubscribeNostrEvents();
    hub.unsubscribeNostrEvents();
    reputation.unsubscribeNostrEvents();
    nostrClient.close();
  });

  $effect(() => {
    const urls = relays.readUrls;
    if (!started) return;
    nodes.subscribeNostr(nostrClient, urls);
    jobs.subscribeNostr(nostrClient, urls);
    hub.subscribeNostr(nostrClient, urls);
    reputation.subscribeNostr(nostrClient, urls);
  });

  const views: Record<string, any> = {
    "/marketplace": MarketplaceView,
    "/chat": ChatView,
    "/tasks": TasksView,
    "/hub": HubView,
    "/fleet": FleetView,
    "/claimable": ClaimableView,
    "/onboarding": OnboardingView,
    "/earnings": EarningsView,
    "/models": ModelsView,
    "/settings": SettingsView,
    "/monitor/metrics": MetricsView,
    "/relays": RelaysView,
    "/wallet": WalletView,
  };

  const CurrentView = $derived.by(() => {
    if (router.path === "/settings" || router.path.startsWith("/settings/")) return SettingsView;
    return views[router.path] ?? MarketplaceView;
  });

  // Chat is a full-viewport workspace: messages scroll internally and the
  // composer docks at the bottom without scrolling the page (Tier-1 parity).
  const isChat = $derived(router.path === "/chat");
</script>

<div class={isChat ? "flex h-dvh w-full overflow-hidden" : "flex min-h-screen w-full"}>
  <Sidebar />
  <div class={isChat ? "flex min-h-0 min-w-0 flex-1 flex-col" : "flex min-w-0 flex-1 flex-col"}>
    <Topbar />
    <main
      class={isChat
        ? "mx-auto flex h-[calc(100dvh-4rem)] min-h-0 w-full flex-1 flex-col overflow-hidden px-4 py-3 sm:px-6 sm:py-4"
        : "mx-auto w-full min-w-0 flex-1 px-4 py-5 sm:px-6 sm:py-6"}
      style:max-width={ui.width === "wide" ? "1500px" : `${isChat ? 1500 : 1200}px`}
    >
      {#key router.path}
        <div class={isChat ? "fade-up flex h-full min-h-0 flex-1 flex-col" : "fade-up"}>
          <CurrentView />
        </div>
      {/key}
    </main>
  </div>
</div>

<CommandPalette />
<ToastHost />
