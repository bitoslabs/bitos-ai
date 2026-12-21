import type { EscrowEntry, PaymentRail, SettlementRecord, SplitPayout } from "$lib/types";
import { formatBps, shortKey } from "$lib/utils";

/** Escrow timeout window used for the live countdown (30 minutes from last update/creation). */
export const ESCROW_TIMEOUT_MS = 30 * 60 * 1000;

export function railDisplay(rail: PaymentRail): {
  label: string;
  mint: string | null;
  isCashu: boolean;
} {
  if (rail === "Lightning") return { label: "Lightning", mint: null, isCashu: false };
  return { label: "Cashu", mint: rail.Cashu.mint_url, isCashu: true };
}

export function railText(rail: PaymentRail): string {
  if (rail === "Lightning") return "Lightning";
  return `Cashu (${rail.Cashu.mint_url})`;
}

export function shortMint(mintUrl: string): string {
  try {
    const parsed = new URL(mintUrl);
    const path = parsed.pathname === "/" ? "" : parsed.pathname;
    return `${parsed.hostname}${path}`;
  } catch {
    return shortKey(mintUrl, 14);
  }
}

/** Exact sats label for ledger rows (keeps sub-sat msats precise). */
export function satsExact(msats: number | null | undefined): string {
  if (msats === null || msats === undefined || Number.isNaN(msats)) return "—";
  const sats = msats / 1000;
  if (Number.isInteger(sats)) return `${sats.toLocaleString()} sats`;
  return `${sats.toLocaleString(undefined, { maximumFractionDigits: 3 })} sats`;
}

export function escrowDeadline(entry: EscrowEntry): number {
  const base = entry.updated_at_ms || entry.created_at_ms || Date.now();
  return base + ESCROW_TIMEOUT_MS;
}

export function escrowStateTone(state: EscrowEntry["state"]): "warn" | "ok" | "muted" {
  if (state === "Released") return "ok";
  if (state === "Refunded") return "muted";
  return "warn";
}

export function splitBarClass(index: number): string {
  const palette = [
    "bg-accent",
    "bg-accent-2",
    "bg-[var(--ok)]",
    "bg-[var(--warn)]",
    "bg-[var(--info)]",
    "bg-[var(--err)]",
  ];
  return palette[index % palette.length];
}

export function splitPercent(msats: number, total: number): number {
  if (!(total > 0) || !Number.isFinite(msats)) return 0;
  return Math.max(0, Math.min(100, (msats / total) * 100));
}

export function reputationLabel(bps: number | null | undefined): string {
  if (bps === null || bps === undefined) return "NIP-32 reputation";
  return `NIP-32 reputation ${formatBps(bps)}`;
}

/** "12" or "12.5" sats → msats; returns null for invalid/zero input. */
export function parseSatsToMsats(input: string): number | null {
  const cleaned = input.trim().replace(/,/g, "");
  if (!cleaned) return null;
  const sats = Number(cleaned);
  if (!Number.isFinite(sats) || sats <= 0) return null;
  const msats = Math.round(sats * 1000);
  return msats >= 1000 ? msats : null;
}

/** Positive integer sats for zaps. */
export function parsePositiveSats(input: string): number | null {
  const cleaned = input.trim().replace(/,/g, "");
  if (!cleaned) return null;
  const sats = Number(cleaned);
  if (!Number.isFinite(sats) || sats < 1) return null;
  return Math.round(sats);
}

export interface LedgerExportInput {
  escrows: EscrowEntry[];
  settlements: SettlementRecord[];
  splits: SplitPayout[];
  demoMode: boolean;
  ledgerError?: string | null;
}

/**
 * Redacted ledger JSON export. Only explicit safe fields are mapped —
 * NWC URIs, API keys, Cashu tokens, and invoices are never included.
 */
export function buildLedgerExportJson(input: LedgerExportInput): string {
  const payload = {
    exported_at: new Date().toISOString(),
    redacted: true,
    note: "Ledger export — secrets (NWC URI, API keys, Cashu tokens, invoices) are never included.",
    demo_mode: input.demoMode,
    ...(input.ledgerError ? { ledger_error: input.ledgerError } : {}),
    escrows: input.escrows.map((entry) => ({
      job_id: entry.job_id,
      requester_id: entry.requester_id,
      worker_id: entry.worker_id,
      rail: entry.rail,
      locked_msats: entry.locked_msats,
      settled_msats: entry.settled_msats,
      state: entry.state,
      created_at_ms: entry.created_at_ms,
      updated_at_ms: entry.updated_at_ms,
      settlement_ref: entry.settlement_ref,
    })),
    settlements: input.settlements.map((settlement) => ({
      job_id: settlement.job_id,
      requester_id: settlement.requester_id,
      worker_id: settlement.worker_id,
      rail: settlement.rail,
      settled_msats: settlement.settled_msats,
      proof_reference: settlement.proof_reference,
      settled_at_ms: settlement.settled_at_ms,
      splits: (settlement.splits ?? []).map((split) => ({
        worker_id: split.worker_id,
        chunk_id: split.chunk_id ?? null,
        msats: split.msats,
        reputation_bps: split.reputation_bps ?? null,
        verified: split.verified ?? null,
      })),
    })),
    splits: input.splits.map((split) => ({
      worker_id: split.worker_id,
      chunk_id: split.chunk_id ?? null,
      msats: split.msats,
      reputation_bps: split.reputation_bps ?? null,
      verified: split.verified ?? null,
    })),
  };
  return JSON.stringify(payload, null, 2);
}

function splitSumCheck(
  settledMsats: number,
  splits: SplitPayout[] | undefined,
): { ok: boolean; sum: number } | null {
  if (!splits || splits.length === 0) return null;
  const sum = splits.reduce((acc, split) => acc + Math.round(split.msats), 0);
  return { ok: sum === settledMsats, sum };
}

/** Flattened redacted CSV rows for escrows, settlements, and split payouts. */
export function buildLedgerCsvRows(
  escrows: EscrowEntry[],
  settlements: SettlementRecord[],
): Array<Record<string, unknown>> {
  const rows: Array<Record<string, unknown>> = [];

  for (const entry of escrows) {
    rows.push({
      row_type: "escrow",
      job_id: entry.job_id,
      state: entry.state,
      requester_id: entry.requester_id,
      worker_id: entry.worker_id,
      rail: railText(entry.rail),
      locked_msats: entry.locked_msats,
      settled_msats: entry.settled_msats,
      proof_reference: entry.settlement_ref ?? "",
      created_at_ms: entry.created_at_ms,
      updated_at_ms: entry.updated_at_ms,
      settled_at_ms: "",
      split_worker_id: "",
      chunk_id: "",
      split_msats: "",
      reputation_bps: "",
      verified: "",
      split_sum_msats: "",
      split_sum_ok: "",
    });
  }

  for (const settlement of settlements) {
    const check = splitSumCheck(settlement.settled_msats, settlement.splits);
    rows.push({
      row_type: "settlement",
      job_id: settlement.job_id,
      state: "",
      requester_id: settlement.requester_id,
      worker_id: settlement.worker_id,
      rail: railText(settlement.rail),
      locked_msats: "",
      settled_msats: settlement.settled_msats,
      proof_reference: settlement.proof_reference,
      created_at_ms: "",
      updated_at_ms: "",
      settled_at_ms: settlement.settled_at_ms,
      split_worker_id: "",
      chunk_id: "",
      split_msats: "",
      reputation_bps: "",
      verified: "",
      split_sum_msats: check ? check.sum : "",
      split_sum_ok: check ? check.ok : "",
    });

    for (const split of settlement.splits ?? []) {
      rows.push({
        row_type: "split",
        job_id: settlement.job_id,
        state: "",
        requester_id: settlement.requester_id,
        worker_id: settlement.worker_id,
        rail: railText(settlement.rail),
        locked_msats: "",
        settled_msats: settlement.settled_msats,
        proof_reference: settlement.proof_reference,
        created_at_ms: "",
        updated_at_ms: "",
        settled_at_ms: settlement.settled_at_ms,
        split_worker_id: split.worker_id,
        chunk_id: split.chunk_id ?? "",
        split_msats: split.msats,
        reputation_bps: split.reputation_bps ?? "",
        verified: split.verified ?? "",
        split_sum_msats: "",
        split_sum_ok: "",
      });
    }
  }

  return rows;
}

/** Short Cashu mint label for compact table badges, or null for Lightning. */
export function railMintShort(rail: PaymentRail): string | null {
  if (rail === "Lightning") return null;
  return shortKey(shortMint(rail.Cashu.mint_url), 8);
}
