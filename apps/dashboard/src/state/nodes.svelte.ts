import { DEMO_NODES } from "$lib/demo-data";
import type { NodeListing, WorkerProfile } from "$lib/types";
import { isValidHexPubkey } from "$lib/utils";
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
    ramMb: worker.ram_mb > 0 ? worker.ram_mb : null,
    vramMb: worker.vram_mb > 0 ? worker.vram_mb : null,
    x25519Pubkey:
      worker.x25519_pubkey_hex && isValidHexPubkey(worker.x25519_pubkey_hex)
        ? worker.x25519_pubkey_hex.toLowerCase()
        : null,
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
  /** Worker profiles from the local marketplace API. */
  apiNodes = $state<NodeListing[]>([]);
  loading = $state(false);
  lastError = $state<string | null>(null);
  lastSyncAt = $state<number | null>(null);
  private nostrNodes = $state.raw<Record<string, NodeListing>>({});
  private unsubscribeNostr: (() => void) | null = null;

  /** Demo fixtures are shown only while neither live source has produced a node. */
  get demoMode(): boolean {
    return this.apiNodes.length === 0 && Object.keys(this.nostrNodes).length === 0;
  }

  get all(): NodeListing[] {
    const live = mergeNodes(this.apiNodes, Object.values(this.nostrNodes), []);
    return live.length > 0 ? live : DEMO_NODES.map((n) => ({ ...n }));
  }

  async refreshFromApi(): Promise<void> {
    this.loading = true;
    this.lastError = null;
    try {
      const result = await auth.api.marketplaceWorkers();
      const workers = Array.isArray(result) ? result : (result.workers ?? []);
      this.apiNodes = workers.map(workerToNode);
      this.lastSyncAt = Date.now();
    } catch (error) {
      this.lastError = error instanceof Error ? error.message : "failed to load workers";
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
