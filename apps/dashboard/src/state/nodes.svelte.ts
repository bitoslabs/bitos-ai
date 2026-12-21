import { DEMO_NODES } from "$lib/demo-data";
import type { NodeListing, WorkerProfile } from "$lib/types";
import { type NostrPoolClient, parseServiceEvent } from "$services/nostr-client";
import { auth } from "$state/auth.svelte";

export function workerToNode(worker: WorkerProfile): NodeListing {
  const pricing = worker.pricing ?? {
    amount_msats: worker.price_msats_per_1k_tokens ?? 0,
    unit: worker.price_msats_per_1k_tokens > 0 ? "per_1k_tokens" : "free",
  };
  const priceSats = Math.round((pricing.amount_msats ?? 0) / 1000);
  const service = worker.service_types?.[0]?.trim() || "llm-inference";
  const mode: NodeListing["mode"] =
    worker.mode === "paid" || worker.mode === "free" || worker.mode === "pool"
      ? worker.mode
      : priceSats === 0
        ? "free"
        : "paid";
  const hardware = worker.hardware_class?.trim() || (worker.vram_mb > 0 ? "gpu-cuda" : "cpu-x86");
  const status: NodeListing["status"] =
    worker.status === "Available"
      ? "online"
      : worker.status === "Busy"
        ? "busy"
        : worker.status === "Paused"
          ? "paused"
          : worker.status === "Quarantined"
            ? "quarantined"
            : "offline";
  return {
    id: worker.worker_id,
    npub: worker.worker_id,
    name: worker.worker_id,
    service,
    mode,
    hardware,
    models: worker.models ?? [],
    quantizations: worker.quantizations ?? [],
    priceSats,
    unit: (pricing.unit || "free").replace(/_/g, "-"),
    latencyMs: worker.latency_ms ?? null,
    reliabilityBps: worker.reliability_bps ?? 0,
    status,
    source: "api",
    updatedAt: worker.updated_at_ms || Date.now(),
    raw: worker,
  };
}

/** Merge API worker profiles with kind:31990 announcements, deduping by id/worker_id. */
export function mergeNodes(
  apiNodes: NodeListing[],
  nostrNodes: NodeListing[],
  demo: NodeListing[] = [],
): NodeListing[] {
  const byKey = new Map<string, NodeListing>();
  for (const node of demo) byKey.set(node.id, { ...node, raw: node.raw });
  for (const node of nostrNodes) {
    const existing = byKey.get(node.id);
    byKey.set(node.id, existing ? { ...existing, ...node, source: "merged" } : node);
  }
  for (const node of apiNodes) {
    const existing = byKey.get(node.id);
    byKey.set(node.id, existing ? { ...existing, ...node, source: "merged" } : node);
  }
  return [...byKey.values()].sort((a, b) => b.updatedAt - a.updatedAt);
}

class NodesStore {
  nodes = $state<NodeListing[]>(DEMO_NODES.map((n) => ({ ...n })));
  demoMode = $state(true);
  loading = $state(false);
  lastError = $state<string | null>(null);
  lastSyncAt = $state<number | null>(null);
  private nostrNodes = $state.raw<Record<string, NodeListing>>({});
  private unsubscribeNostr: (() => void) | null = null;

  get all(): NodeListing[] {
    const nostrList = Object.values(this.nostrNodes);
    if (this.demoMode) return mergeNodes([], nostrList, this.nodes);
    return mergeNodes(this.nodes, nostrList, []);
  }

  async refreshFromApi(): Promise<void> {
    this.loading = true;
    this.lastError = null;
    try {
      const result = await auth.api.marketplaceWorkers();
      const workers = Array.isArray(result) ? result : (result.workers ?? []);
      const mapped = workers.map(workerToNode);
      this.nodes = mapped;
      this.demoMode = mapped.length === 0;
      this.lastSyncAt = Date.now();
    } catch (error) {
      this.lastError = error instanceof Error ? error.message : "failed to load workers";
      this.demoMode = true;
    } finally {
      this.loading = false;
    }
  }

  subscribeNostr(client: NostrPoolClient, relays: string[]): void {
    this.unsubscribeNostr?.();
    if (relays.length === 0) return;
    this.unsubscribeNostr = client.subscribe([{ kinds: [31990], limit: 200 }], {
      relays,
      onEvent: (event) => {
        const parsed = parseServiceEvent(event);
        this.nostrNodes = { ...this.nostrNodes, [parsed.id]: parsed };
        if (Object.keys(this.nostrNodes).length > 0) this.demoMode = false;
        this.lastSyncAt = Date.now();
      },
    });
  }

  unsubscribeNostrEvents(): void {
    this.unsubscribeNostr?.();
    this.unsubscribeNostr = null;
  }
}

export const nodes = new NodesStore();
