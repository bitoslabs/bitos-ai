import type { JobRecord, NodeListing } from "$lib/types";
import { hexToNpub, isValidHexPubkey, isValidNpub, npubToHex } from "$lib/utils";

/**
 * Membership rule for cluster / pool scoping (D-03.3).
 *
 * The data model has no dedicated "cluster_id" field on worker profiles,
 * kind:31990 announcements, or kind:5000/5050 job events. The cluster invite
 * only carries a cluster `npub` (plus optional relays/label). We therefore
 * scope by the only coherent identity data that actually exists:
 *
 * - Treat the invite's `cluster_npub` as a secp256k1 identity and compare it
 *   with both npub and 64-hex forms (so a hex worker_id matches an npub).
 * - Nodes match when any identity field (`npub`, `id`, raw `npub`/`pubkey`/
 *   `worker_id`), an explicit raw cluster/pool metadata field
 *   (`cluster_npub`/`cluster_id`/`pool_id`), or a raw event `p`/`cluster`/`pool`
 *   tag value matches that identity.
 * - Jobs match when `requester`, `worker`, or `providerPubkey` (the NIP-90
 *   `p` tag) matches the identity, or when `worker` is an id/npub of a node
 *   that itself matches the cluster (the joined pool member set).
 *
 * Relay provenance is not stored per node/job, so invite relays are used to
 * discover events but are not treated as a fake membership flag.
 */
export interface ClusterIdentityForms {
  /** Trimmed lowercase input used for exact matches (also works for test ids). */
  normalized: string;
  npub: string | null;
  hex: string | null;
}

export function normalizeClusterIdentity(
  raw: string | null | undefined,
): ClusterIdentityForms | null {
  const value = raw
    ?.trim()
    .toLowerCase()
    .replace(/^nostr:/, "");
  if (!value) return null;
  const hex = isValidHexPubkey(value) ? value : npubToHex(value);
  const npub = isValidNpub(value) ? value : isValidHexPubkey(value) ? hexToNpub(value) : null;
  return { normalized: value, npub, hex };
}

function normalizeCandidate(raw: unknown): string | null {
  if (typeof raw !== "string") return null;
  const value = raw
    .trim()
    .toLowerCase()
    .replace(/^nostr:/, "");
  return value || null;
}

export function candidateMatchesCluster(
  candidate: unknown,
  forms: ClusterIdentityForms | null,
): boolean {
  if (!forms) return false;
  const value = normalizeCandidate(candidate);
  if (!value) return false;
  if (value === forms.normalized) return true;
  if (forms.hex && value === forms.hex) return true;
  if (forms.npub && value === forms.npub) return true;

  const candidateHex = isValidHexPubkey(value) ? value : npubToHex(value);
  if (candidateHex && forms.hex && candidateHex === forms.hex) return true;

  const candidateNpub = isValidNpub(value)
    ? value
    : isValidHexPubkey(value)
      ? hexToNpub(value)
      : null;
  return Boolean(candidateNpub && forms.npub && candidateNpub === forms.npub);
}

function rawRecord(raw: unknown): Record<string, unknown> | null {
  return raw && typeof raw === "object" && !Array.isArray(raw)
    ? (raw as Record<string, unknown>)
    : null;
}

const RAW_IDENTITY_FIELDS = [
  "npub",
  "pubkey",
  "worker_id",
  "cluster_npub",
  "clusterNpub",
  "cluster_id",
  "clusterId",
  "pool_id",
  "poolId",
] as const;

const MEMBERSHIP_TAGS = new Set(["p", "cluster", "pool", "cluster_npub", "pool_id"]);

function rawMembershipCandidates(raw: unknown): unknown[] {
  const record = rawRecord(raw);
  if (!record) return [];
  const out: unknown[] = [];
  for (const field of RAW_IDENTITY_FIELDS) out.push(record[field]);
  const tags = record.tags;
  if (Array.isArray(tags)) {
    for (const tag of tags) {
      if (!Array.isArray(tag) || typeof tag[0] !== "string") continue;
      if (!MEMBERSHIP_TAGS.has(tag[0].toLowerCase())) continue;
      if (typeof tag[1] === "string") out.push(tag[1]);
    }
  }
  return out;
}

function nodeIdentityCandidates(node: NodeListing): unknown[] {
  return [node.npub, node.id, ...rawMembershipCandidates(node.raw)];
}

export function nodeMatchesCluster(
  node: NodeListing,
  clusterNpub: string | null | undefined,
): boolean {
  const forms = normalizeClusterIdentity(clusterNpub);
  if (!forms) return true;
  return nodeIdentityCandidates(node).some((value) => candidateMatchesCluster(value, forms));
}

export function filterNodesForCluster<T extends NodeListing>(
  nodes: T[],
  clusterNpub: string | null | undefined,
): T[] {
  const forms = normalizeClusterIdentity(clusterNpub);
  if (!forms) return nodes;
  return nodes.filter((node) =>
    nodeIdentityCandidates(node).some((value) => candidateMatchesCluster(value, forms)),
  );
}

/** Node ids/npubs that belong to the active cluster, used to scope jobs by worker. */
export function clusterMemberIdentities(
  nodes: NodeListing[],
  clusterNpub: string | null | undefined,
): Set<string> {
  const forms = normalizeClusterIdentity(clusterNpub);
  const members = new Set<string>();
  if (!forms) return members;
  for (const node of nodes) {
    const candidates = nodeIdentityCandidates(node);
    if (!candidates.some((value) => candidateMatchesCluster(value, forms))) continue;
    for (const value of candidates) {
      const normalized = normalizeCandidate(value);
      if (normalized) members.add(normalized);
    }
  }
  return members;
}

export function jobMatchesCluster(
  job: JobRecord,
  clusterNpub: string | null | undefined,
  memberIdentities: Set<string> = new Set(),
): boolean {
  const forms = normalizeClusterIdentity(clusterNpub);
  if (!forms) return true;
  const candidates = [job.requester, job.worker, job.providerPubkey];
  if (candidates.some((value) => candidateMatchesCluster(value, forms))) return true;
  if (!job.worker || memberIdentities.size === 0) return false;
  const worker = normalizeCandidate(job.worker);
  if (!worker) return false;
  if (memberIdentities.has(worker)) return true;
  const workerHex = isValidHexPubkey(worker) ? worker : npubToHex(worker);
  if (workerHex && memberIdentities.has(workerHex)) return true;
  const workerNpub = isValidNpub(worker)
    ? worker
    : isValidHexPubkey(worker)
      ? hexToNpub(worker)
      : null;
  return Boolean(workerNpub && memberIdentities.has(workerNpub));
}

export function filterJobsForCluster(
  jobs: JobRecord[],
  clusterNpub: string | null | undefined,
  nodes: NodeListing[] = [],
): JobRecord[] {
  const forms = normalizeClusterIdentity(clusterNpub);
  if (!forms) return jobs;
  const members = clusterMemberIdentities(nodes, clusterNpub);
  return jobs.filter((job) => jobMatchesCluster(job, clusterNpub, members));
}
