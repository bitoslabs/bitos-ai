import { DEMO_HUB_ITEMS } from "$lib/demo-data";
import type { HubItem, NostrEventLike } from "$lib/types";
import {
  KIND_HUB_MANIFEST,
  type NostrPoolClient,
  parseHubManifestEvent,
} from "$services/nostr-client";

function artifactKey(item: HubItem): string {
  return `${item.type}:${item.id}`;
}

/**
 * Live Model / Dataset / LoRA Hub index fed by `kind: 31995` manifests.
 * Falls back to clearly marked demo fixtures only while no relay data exists.
 */
class HubStore {
  items = $state<Record<string, HubItem>>({});
  demoMode = $state(true);
  lastSyncAt = $state<number | null>(null);
  invalidEvents = $state(0);
  private unsubscribeNostr: (() => void) | null = null;

  get all(): HubItem[] {
    const live = Object.values(this.items).sort((a, b) => b.updatedAt - a.updatedAt);
    return live.length > 0 ? live : DEMO_HUB_ITEMS;
  }

  upsert(item: HubItem): void {
    const key = artifactKey(item);
    const existing = this.items[key];
    // Replaceable events: keep the newest manifest for each artifact.
    if (existing && existing.updatedAt > item.updatedAt) return;
    this.items = { ...this.items, [key]: item };
    this.demoMode = false;
    this.lastSyncAt = Date.now();
  }

  /** Validate and ingest one relay event; returns false when it is not a Hub manifest. */
  ingest(event: NostrEventLike): boolean {
    const parsed = parseHubManifestEvent(event);
    if (!parsed) {
      this.invalidEvents += 1;
      return false;
    }
    this.upsert(parsed);
    return true;
  }

  subscribeNostr(client: NostrPoolClient, relayUrls: string[]): void {
    this.unsubscribeNostr?.();
    if (relayUrls.length === 0) return;
    this.unsubscribeNostr = client.subscribe([{ kinds: [KIND_HUB_MANIFEST], limit: 200 }], {
      relays: relayUrls,
      onEvent: (event) => {
        this.ingest(event);
      },
    });
  }

  unsubscribeNostrEvents(): void {
    this.unsubscribeNostr?.();
    this.unsubscribeNostr = null;
  }
}

export const hub = new HubStore();
