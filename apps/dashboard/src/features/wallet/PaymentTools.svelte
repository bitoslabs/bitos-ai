<script lang="ts">
  import { Coins, Receipt } from "@lucide/svelte";
  import Card from "$components/Card.svelte";
  import Tabs from "$components/Tabs.svelte";
  import CashuInspector from "./CashuInspector.svelte";
  import InvoicePanel from "./InvoicePanel.svelte";
  import ZapTips from "./ZapTips.svelte";

  const tabs = [
    { id: "invoice", label: "Create invoice", icon: Receipt },
    { id: "cashu", label: "Cashu token", icon: Coins },
  ];

  let activeTab = $state("invoice");
</script>

<div class="grid gap-4 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,0.85fr)]">
  <Card
    title="Invoice & ecash tools"
    description="Create BOLT11 invoices with a live payment watcher, or inspect Cashu ecash tokens locally."
    icon={Receipt}
    class="min-w-0"
  >
    <Tabs tabs={tabs} bind:active={activeTab} size="sm" />
    <div class="mt-4">
      {#if activeTab === "invoice"}
        <InvoicePanel />
      {:else}
        <CashuInspector />
      {/if}
    </div>
  </Card>

  <ZapTips />
</div>
