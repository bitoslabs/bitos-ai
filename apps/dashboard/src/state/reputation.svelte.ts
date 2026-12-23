import type { NostrEventLike } from "$lib/types";
import { isValidHexPubkey } from "$lib/utils";
import type { NostrPoolClient } from "$services/nostr-client";

export const KIND_NIP32_LABEL = 1985;
/** NIP-32 namespace used by the Rust reputation registry (`bitos.ai/reputation`). */
export const REPUTATION_NAMESPACE = "bitos.ai/reputation";

export interface ReputationLabel {
  id: string;
  /** Subject the label is about (`p` tag). */
  pubkey: string;
  /** Rater pubkey (event author). */
  rater: string;
  label: string;
  /** Signed score in basis points (-10_000..=10_000 per the Rust publisher). */
  scoreBps: number;
  comment: string;
  metrics: Record<string, number>;
  freeContributions: number;
  quarantined: boolean;
  createdAt: number;
}

export interface ReputationSummary {
  pubkey: string;
  totalReviews: number;
  /** Mean of all label scores, clamped to -10_000..=10_000. */
  meanScoreBps: number;
  /** Mean clamped to 0..=10_000 for display gauges. */
  reputationBps: number;
  positiveReviews: number;
  freeContributions: number;
  quarantined: boolean;
  labels: string[];
  updatedAt: number;
}

/** Parse one NIP-32 reputation label; null unless it targets a valid pubkey in our namespace. */
export function parseReputationLabel(event: NostrEventLike): ReputationLabel | null {
  if (event.kind !== KIND_NIP32_LABEL) return null;
  const namespace = event.tags.find((t) => t[0] === "L")?.[1];
  if (namespace !== REPUTATION_NAMESPACE) return null;
  const pubkey = event.tags
    .find((t) => t[0] === "p")?.[1]
    ?.trim()
    .toLowerCase();
  if (!pubkey || !isValidHexPubkey(pubkey)) return null;
  const scoreRaw = Number(event.tags.find((t) => t[0] === "score")?.[1]);
  const scoreBps = Number.isFinite(scoreRaw)
    ? Math.max(-10_000, Math.min(10_000, Math.round(scoreRaw)))
    : 0;
  const metrics: Record<string, number> = {};
  for (const tag of event.tags) {
    if (tag[0] !== "metric" || !tag[1]) continue;
    const value = Number(tag[2]);
    if (Number.isFinite(value)) metrics[tag[1]] = value;
  }
  const label =
    event.tags.find((t) => t[0] === "l" && t[2] === REPUTATION_NAMESPACE)?.[1] ??
    event.tags.find((t) => t[0] === "l")?.[1] ??
    "";
  const flags = new Set(event.tags.filter((t) => t[0] === "t").map((t) => t[1]));
  return {
    id: event.id,
    pubkey,
    rater: event.pubkey,
    label,
    scoreBps,
    comment: event.content ?? "",
    metrics,
    freeContributions: Math.max(0, Math.round(metrics.free_contributions ?? 0)),
    quarantined: flags.has("bitos-ai-quarantined"),
    createdAt: event.created_at * 1000,
  };
}

/** Aggregate labels per subject pubkey (mean score, review counts, flags). */
export function summarizeReputation(labels: ReputationLabel[]): Map<string, ReputationSummary> {
  const grouped = new Map<string, ReputationLabel[]>();
  for (const label of labels) {
    const list = grouped.get(label.pubkey) ?? [];
    list.push(label);
    grouped.set(label.pubkey, list);
  }
  const summaries = new Map<string, ReputationSummary>();
  for (const [pubkey, list] of grouped) {
    // Dedupe by event id (relay echoes) and keep only the newest label per rater
    // so one rater cannot inflate its own weight by republishing.
    const newestPerRater = new Map<string, ReputationLabel>();
    for (const label of list) {
      const current = newestPerRater.get(label.rater);
      if (!current || label.createdAt >= current.createdAt) newestPerRater.set(label.rater, label);
    }
    const unique = [...newestPerRater.values()];
    const sum = unique.reduce((acc, label) => acc + label.scoreBps, 0);
    const meanScoreBps = Math.max(-10_000, Math.min(10_000, Math.round(sum / unique.length)));
    summaries.set(pubkey, {
      pubkey,
      totalReviews: unique.length,
      meanScoreBps,
      reputationBps: Math.max(0, meanScoreBps),
      positiveReviews: unique.filter((label) => label.scoreBps > 0).length,
      freeContributions: unique.reduce((acc, label) => acc + label.freeContributions, 0),
      quarantined: unique.some((label) => label.quarantined),
      labels: [...new Set(unique.map((label) => label.label).filter(Boolean))],
      updatedAt: unique.reduce((acc, label) => Math.max(acc, label.createdAt), 0),
    });
  }
  return summaries;
}

class ReputationStore {
  /** Raw labels keyed by event id (relay echoes deduped). */
  private labels = $state.raw<Record<string, ReputationLabel>>({});
  private unsubscribeNostr: (() => void) | null = null;

  get summaries(): Map<string, ReputationSummary> {
    return summarizeReputation(Object.values(this.labels));
  }

  /** All subject summaries sorted by reputation score (highest first). */
  get summaryList(): ReputationSummary[] {
    return [...this.summaries.values()].sort(
      (a, b) => b.reputationBps - a.reputationBps || a.pubkey.localeCompare(b.pubkey),
    );
  }

  get totalLabels(): number {
    return Object.keys(this.labels).length;
  }

  /** Pubkeys whose aggregate mean score reaches the WoT trust threshold. */
  get trustedPubkeys(): string[] {
    const result: string[] = [];
    for (const summary of this.summaries.values()) {
      if (!summary.quarantined && summary.meanScoreBps >= 8000) result.push(summary.pubkey);
    }
    return result;
  }

  summaryFor(pubkey: string): ReputationSummary | null {
    if (!pubkey) return null;
    return this.summaries.get(pubkey.trim().toLowerCase()) ?? null;
  }

  /** Raw NIP-32 labels targeting one subject pubkey, newest first. */
  labelsFor(pubkey: string): ReputationLabel[] {
    const target = pubkey.trim().toLowerCase();
    if (!target) return [];
    return Object.values(this.labels)
      .filter((label) => label.pubkey === target)
      .sort((a, b) => b.createdAt - a.createdAt || a.id.localeCompare(b.id));
  }

  /** Most recent NIP-32 labels across all subjects (deduped by event id). */
  recentLabels(limit = 50): ReputationLabel[] {
    return Object.values(this.labels)
      .sort((a, b) => b.createdAt - a.createdAt || a.id.localeCompare(b.id))
      .slice(0, Math.max(0, limit));
  }

  /** Real reputation in bps, or null when no NIP-32 label exists for the pubkey. */
  reputationBpsFor(pubkey: string): number | null {
    return this.summaryFor(pubkey)?.reputationBps ?? null;
  }

  isTrusted(pubkey: string): boolean {
    const summary = this.summaryFor(pubkey);
    return Boolean(summary && !summary.quarantined && summary.meanScoreBps >= 8000);
  }

  upsertEvent(event: NostrEventLike): void {
    const parsed = parseReputationLabel(event);
    if (!parsed) return;
    const existing = this.labels[parsed.id];
    if (existing && existing.createdAt >= parsed.createdAt) return;
    this.labels = { ...this.labels, [parsed.id]: parsed };
  }

  subscribeNostr(client: NostrPoolClient, relayUrls: string[]): void {
    this.unsubscribeNostr?.();
    if (relayUrls.length === 0) return;
    this.unsubscribeNostr = client.subscribe(
      [{ kinds: [KIND_NIP32_LABEL], "#L": [REPUTATION_NAMESPACE], limit: 500 }],
      { relays: relayUrls, onEvent: (event) => this.upsertEvent(event) },
    );
  }

  unsubscribeNostrEvents(): void {
    this.unsubscribeNostr?.();
    this.unsubscribeNostr = null;
  }

  /** Test/reset helper: drop all ingested labels. */
  reset(): void {
    this.labels = {};
  }
}

export const reputation = new ReputationStore();
