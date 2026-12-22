<script lang="ts">
  import { FileJson, Palette, Server, ShieldCheck } from "@lucide/svelte";
  import PageHeader from "$components/PageHeader.svelte";
  import { router } from "$lib/router.svelte";
  import AppearanceSection from "./AppearanceSection.svelte";
  import DiagnosticsSection from "./DiagnosticsSection.svelte";
  import EndpointsSection from "./EndpointsSection.svelte";
  import IdentitySecuritySection from "./IdentitySecuritySection.svelte";

  type TabId = "endpoints" | "identity" | "appearance" | "diagnostics";

  const meta: Record<
    TabId,
    { title: string; description: string; eyebrow: string; icon: any }
  > = {
    endpoints: {
      eyebrow: "Settings · Node",
      title: "Endpoints",
      description:
        "Manage saved bitos-ai serve endpoints. The active endpoint drives all dashboard API calls.",
      icon: Server,
    },
    identity: {
      eyebrow: "Settings · Account",
      title: "Identity & Security",
      description:
        "Connect a NIP-07 signer or watch npub, manage session API keys, and inspect the node security summary.",
      icon: ShieldCheck,
    },
    appearance: {
      eyebrow: "Settings · Preferences",
      title: "Appearance",
      description: "Choose the theme, corner radius and density that match your workspace.",
      icon: Palette,
    },
    diagnostics: {
      eyebrow: "Settings · Support",
      title: "Diagnostics",
      description: "Copy or export a redacted diagnostics checklist for support and troubleshooting.",
      icon: FileJson,
    },
  };

  function tabFromPath(path: string): TabId {
    const suffix = path.replace(/^\/settings\/?/, "").split("/")[0];
    if (suffix === "identity" || suffix === "appearance" || suffix === "diagnostics") return suffix;
    return "endpoints";
  }

  const activeTab = $derived<TabId>(tabFromPath(router.path));
  const header = $derived(meta[activeTab]);
</script>

<div class="mx-auto w-full min-w-0 max-w-3xl space-y-6 pb-6">
  <PageHeader
    eyebrow={header.eyebrow}
    title={header.title}
    description={header.description}
    icon={header.icon}
  />

  {#if activeTab === "endpoints"}
    <EndpointsSection />
  {:else if activeTab === "identity"}
    <IdentitySecuritySection />
  {:else if activeTab === "appearance"}
    <AppearanceSection />
  {:else}
    <DiagnosticsSection />
  {/if}
</div>
