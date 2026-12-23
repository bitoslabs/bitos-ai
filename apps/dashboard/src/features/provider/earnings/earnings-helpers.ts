import type { EscrowEntry, PaymentRail, SettlementRecord } from "$lib/types";
import { isValidHexPubkey, isValidNpub, npubToHex } from "$lib/utils";

export const DAY_MS = 86_400_000;

/** Normalize an npub or 64-char hex pubkey to lowercase hex; null when invalid. */
export function normalizePubkey(value: string | null | undefined): string | null {
  if (!value) return null;
  const trimmed = value.trim();
  if (isValidHexPubkey(trimmed)) return trimmed.toLowerCase();
  if (isValidNpub(trimmed)) return npubToHex(trimmed)?.toLowerCase() ?? null;
  return null;
}

/** True when a worker identifier refers to the given normalized hex pubkey. */
export function identityMatches(workerId: string | null | undefined, hex: string | null): boolean {
  if (!hex || !workerId) return false;
  return normalizePubkey(workerId) === hex;
}

export function formatSatsExact(msats: number | null | undefined): string {
  if (msats === null || msats === undefined || Number.isNaN(msats)) return "—";
  const sats = msats / 1000;
  if (Number.isInteger(sats)) return `${sats.toLocaleString()} sats`;
  return `${sats.toLocaleString(undefined, { maximumFractionDigits: 3 })} sats`;
}

export function railShortLabel(rail: PaymentRail): string {
  return rail === "Lightning" ? "Lightning" : "Cashu";
}

export interface ProviderPayout {
  key: string;
  job_id: string;
  requester_id: string;
  worker_id: string;
  msats: number;
  zap_tip_msats: number;
  free_contribution: boolean;
  rail: PaymentRail;
  proof_reference: string;
  settled_at_ms: number;
  /** True when the row is one share of a multi-node split settlement. */
  split: boolean;
}

export interface ProviderEarningsSummary {
  identity: string | null;
  payouts: ProviderPayout[];
  todayMsats: number;
  weekMsats: number;
  allTimeMsats: number;
  pendingEscrowMsats: number;
  heldEscrows: EscrowEntry[];
  settlementJobs: number;
  /** Count of provider payout shares flagged as free contributions. */
  freeContributions: number;
  /** Zap tip msats attached to the provider's split shares. */
  zapTipsMsats: number;
  payoutsWithTips: number;
}

function emptySummary(identity: string | null): ProviderEarningsSummary {
  return {
    identity,
    payouts: [],
    todayMsats: 0,
    weekMsats: 0,
    allTimeMsats: 0,
    pendingEscrowMsats: 0,
    heldEscrows: [],
    settlementJobs: 0,
    freeContributions: 0,
    zapTipsMsats: 0,
    payoutsWithTips: 0,
  };
}

/**
 * Derive identity-scoped provider earnings from the ledger. A settlement with
 * splits credits each matching share (including free/zap-tip metadata); a
 * single-worker settlement credits the full settled amount to its worker.
 */
export function buildProviderEarnings(input: {
  settlements: SettlementRecord[];
  escrows: EscrowEntry[];
  identity: string | null | undefined;
  now?: number;
}): ProviderEarningsSummary {
  const hex = normalizePubkey(input.identity);
  if (!hex) return emptySummary(null);
  const now = input.now ?? Date.now();
  const payouts: ProviderPayout[] = [];

  for (const settlement of input.settlements) {
    const splits = settlement.splits ?? [];
    if (splits.length > 0) {
      splits.forEach((split, index) => {
        if (!identityMatches(split.worker_id, hex)) return;
        payouts.push({
          key: `${settlement.job_id}-${split.worker_id}-${index}`,
          job_id: settlement.job_id,
          requester_id: settlement.requester_id,
          worker_id: split.worker_id,
          msats: Math.max(0, Math.round(split.msats)),
          zap_tip_msats: Math.max(0, Math.round(split.zap_tip_msats ?? 0)),
          free_contribution: Boolean(split.free_contribution),
          rail: settlement.rail,
          proof_reference: settlement.proof_reference,
          settled_at_ms: settlement.settled_at_ms,
          split: true,
        });
      });
    } else if (identityMatches(settlement.worker_id, hex)) {
      payouts.push({
        key: `${settlement.job_id}-${settlement.worker_id}`,
        job_id: settlement.job_id,
        requester_id: settlement.requester_id,
        worker_id: settlement.worker_id,
        msats: Math.max(0, Math.round(settlement.settled_msats)),
        zap_tip_msats: 0,
        free_contribution: false,
        rail: settlement.rail,
        proof_reference: settlement.proof_reference,
        settled_at_ms: settlement.settled_at_ms,
        split: false,
      });
    }
  }

  payouts.sort((a, b) => b.settled_at_ms - a.settled_at_ms || a.job_id.localeCompare(b.job_id));

  const dayStart = new Date(now);
  dayStart.setHours(0, 0, 0, 0);
  const dayStartMs = dayStart.getTime();
  const weekStartMs = now - 7 * DAY_MS;

  let todayMsats = 0;
  let weekMsats = 0;
  let allTimeMsats = 0;
  let zapTipsMsats = 0;
  let payoutsWithTips = 0;
  let freeContributions = 0;
  for (const payout of payouts) {
    allTimeMsats += payout.msats;
    if (payout.settled_at_ms >= dayStartMs) todayMsats += payout.msats;
    if (payout.settled_at_ms >= weekStartMs) weekMsats += payout.msats;
    zapTipsMsats += payout.zap_tip_msats;
    if (payout.zap_tip_msats > 0) payoutsWithTips += 1;
    if (payout.free_contribution) freeContributions += 1;
  }

  const heldEscrows = input.escrows
    .filter((entry) => entry.state === "Held" && identityMatches(entry.worker_id, hex))
    .sort((a, b) => b.updated_at_ms - a.updated_at_ms);
  const pendingEscrowMsats = heldEscrows.reduce(
    (sum, entry) => sum + Math.max(0, Math.round(entry.locked_msats)),
    0,
  );

  return {
    identity: hex,
    payouts,
    todayMsats,
    weekMsats,
    allTimeMsats,
    pendingEscrowMsats,
    heldEscrows,
    settlementJobs: new Set(payouts.map((payout) => payout.job_id)).size,
    freeContributions,
    zapTipsMsats,
    payoutsWithTips,
  };
}
