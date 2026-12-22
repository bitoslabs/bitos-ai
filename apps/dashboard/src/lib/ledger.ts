import type {
  EscrowEntry,
  PaymentsLedger,
  PaymentsLedgerSummary,
  SettlementRecord,
  SplitPayout,
  SplitSettlement,
} from "$lib/types";

export interface NormalizedLedger {
  escrows: EscrowEntry[];
  settlements: SettlementRecord[];
  splitSettlements: SplitSettlement[];
  summary: PaymentsLedgerSummary;
}

export const EMPTY_LEDGER_SUMMARY: PaymentsLedgerSummary = {
  escrow_count: 0,
  held_escrow_count: 0,
  released_escrow_count: 0,
  refunded_escrow_count: 0,
  total_locked_msats: 0,
  total_settled_msats: 0,
  total_held_msats: 0,
  total_refunded_msats: 0,
  settlement_count: 0,
  split_settlement_count: 0,
  split_distributed_msats: 0,
  split_refunded_msats: 0,
  split_zap_tips_msats: 0,
};

/** Convert backend SplitShare entries into the UI's flat SplitPayout rows. */
export function splitSharesToPayouts(split: SplitSettlement): SplitPayout[] {
  return split.shares.map((share) => ({
    worker_id: share.worker_id,
    msats: share.payout_msats,
    weight: share.weight,
    free_contribution: share.free_contribution,
    zap_tip_msats: share.zap_tip_msats,
    verified: true,
  }));
}

/** Verify exact msat accounting for a split settlement (escrow balance invariant). */
export function verifySplitBalance(split: SplitSettlement): {
  ok: boolean;
  distributed: number;
  refunded: number;
  locked: number;
} {
  const distributed = split.shares.reduce((sum, share) => sum + Math.round(share.payout_msats), 0);
  const ok =
    distributed === split.distributed_msats &&
    distributed + split.refunded_msats === split.locked_msats;
  return {
    ok,
    distributed,
    refunded: split.refunded_msats,
    locked: split.locked_msats,
  };
}

/**
 * Normalize backend ledger responses (escrow_entries/split_settlements) and
 * legacy aliases (escrows/splits) into one deterministic structure.
 */
export function normalizeLedger(raw: PaymentsLedger | null | undefined): NormalizedLedger {
  if (!raw) {
    return {
      escrows: [],
      settlements: [],
      splitSettlements: [],
      summary: { ...EMPTY_LEDGER_SUMMARY },
    };
  }
  const escrows = raw.escrow_entries ?? raw.escrows ?? [];
  const settlements = raw.settlements ?? [];
  const splitSettlements = raw.split_settlements ?? [];
  const splitRecords: SettlementRecord[] = splitSettlements.map((split) => ({
    job_id: split.job_id,
    requester_id: "split-settlement",
    worker_id: "split",
    rail: split.rail,
    settled_msats: split.distributed_msats,
    proof_reference: split.settlement_ref ?? "split-settlement",
    settled_at_ms: split.created_at_ms,
    splits: splitSharesToPayouts(split),
  }));
  const legacySplits: SplitPayout[] = raw.splits ?? [];
  const mergedSettlements: SettlementRecord[] = [];
  const seen = new Set<string>();
  for (const settlement of settlements) {
    if (seen.has(settlement.job_id)) continue;
    seen.add(settlement.job_id);
    const matchingSplit = splitSettlements.find((split) => split.job_id === settlement.job_id);
    mergedSettlements.push({
      ...settlement,
      splits:
        settlement.splits ?? (matchingSplit ? splitSharesToPayouts(matchingSplit) : legacySplits),
    });
  }
  for (const record of splitRecords) {
    if (seen.has(record.job_id)) continue;
    seen.add(record.job_id);
    mergedSettlements.push(record);
  }
  if (mergedSettlements.length === 0 && legacySplits.length > 0) {
    mergedSettlements.push({
      job_id: "legacy-split",
      requester_id: "legacy",
      worker_id: "swarm",
      rail: "Lightning",
      settled_msats: legacySplits.reduce((sum, item) => sum + item.msats, 0),
      proof_reference: "legacy-split",
      settled_at_ms: Date.now(),
      splits: legacySplits,
    });
  }
  return {
    escrows,
    settlements: mergedSettlements,
    splitSettlements,
    summary: raw.summary ?? { ...EMPTY_LEDGER_SUMMARY },
  };
}

/** Build redacted ledger rows for CSV/JSON export (never includes credentials). */
export function ledgerExportRows(ledger: NormalizedLedger): Array<Record<string, unknown>> {
  const rows: Array<Record<string, unknown>> = [];
  for (const escrow of ledger.escrows) {
    rows.push({
      kind: "escrow",
      job_id: escrow.job_id,
      worker_id: escrow.worker_id,
      state: escrow.state,
      locked_msats: escrow.locked_msats,
      settled_msats: escrow.settled_msats,
      settlement_ref: escrow.settlement_ref ?? "",
      updated_at_ms: escrow.updated_at_ms,
    });
  }
  for (const settlement of ledger.settlements) {
    for (const split of settlement.splits ?? []) {
      rows.push({
        kind: "split_payout",
        job_id: settlement.job_id,
        worker_id: split.worker_id,
        free_contribution: Boolean(split.free_contribution),
        payout_msats: split.msats,
        zap_tip_msats: split.zap_tip_msats ?? 0,
        settlement_ref: settlement.proof_reference,
      });
    }
    if (!settlement.splits || settlement.splits.length === 0) {
      rows.push({
        kind: "settlement",
        job_id: settlement.job_id,
        worker_id: settlement.worker_id,
        payout_msats: settlement.settled_msats,
        zap_tip_msats: 0,
        settlement_ref: settlement.proof_reference,
      });
    }
  }
  return rows;
}
