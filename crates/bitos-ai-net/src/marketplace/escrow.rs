//! Escrow ledger tracking requester balances and per-job settlement state (T-11.2).

use std::collections::HashMap;

use crate::error::{NetError, NetResult};
use crate::marketplace::types::{EscrowEntry, EscrowState, PaymentRail};

/// Per-owner balance bucket for a single payment rail.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Balance {
    available_msats: u64,
    locked_msats: u64,
}

/// In-memory escrow and settlement ledger keyed by owner/rail and job ID.
#[derive(Debug, Clone, Default)]
pub struct EscrowLedger {
    balances: HashMap<(String, PaymentRail), Balance>,
    entries: HashMap<String, EscrowEntry>,
}

impl EscrowLedger {
    /// Create an empty escrow ledger.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Credit an owner's available balance on `rail`.
    pub fn deposit(
        &mut self,
        owner_id: &str,
        rail: &PaymentRail,
        amount_msats: u64,
    ) -> NetResult<()> {
        if owner_id.trim().is_empty() {
            return Err(NetError::Marketplace(
                "deposit owner_id must not be empty".into(),
            ));
        }
        rail.validate()?;
        if amount_msats == 0 {
            return Err(NetError::Marketplace(
                "deposit amount_msats must be > 0".into(),
            ));
        }
        let balance = self
            .balances
            .entry((owner_id.to_owned(), rail.clone()))
            .or_default();
        balance.available_msats = balance
            .available_msats
            .checked_add(amount_msats)
            .ok_or_else(|| NetError::Marketplace("available balance overflow".into()))?;
        Ok(())
    }

    /// Available (unlocked) balance for `owner_id` on `rail`.
    #[must_use]
    pub fn available_msats(&self, owner_id: &str, rail: &PaymentRail) -> u64 {
        self.balances
            .get(&(owner_id.to_owned(), rail.clone()))
            .map_or(0, |b| b.available_msats)
    }

    /// Locked (escrowed) balance for `owner_id` on `rail`.
    #[must_use]
    pub fn locked_msats(&self, owner_id: &str, rail: &PaymentRail) -> u64 {
        self.balances
            .get(&(owner_id.to_owned(), rail.clone()))
            .map_or(0, |b| b.locked_msats)
    }

    /// Lock `amount_msats` from the requester's available balance for `job_id`.
    pub fn open_escrow(
        &mut self,
        job_id: &str,
        requester_id: &str,
        worker_id: &str,
        rail: PaymentRail,
        amount_msats: u64,
        now_ms: u64,
    ) -> NetResult<EscrowEntry> {
        if job_id.trim().is_empty() {
            return Err(NetError::Marketplace("job_id must not be empty".into()));
        }
        if requester_id.trim().is_empty() {
            return Err(NetError::Marketplace(
                "requester_id must not be empty".into(),
            ));
        }
        if worker_id.trim().is_empty() {
            return Err(NetError::Marketplace("worker_id must not be empty".into()));
        }
        rail.validate()?;
        if amount_msats == 0 {
            return Err(NetError::Marketplace(
                "escrow amount_msats must be > 0".into(),
            ));
        }
        if self.entries.contains_key(job_id) {
            return Err(NetError::Marketplace(format!(
                "escrow entry already exists for job `{job_id}`"
            )));
        }

        let key = (requester_id.to_owned(), rail.clone());
        let balance = self.balances.entry(key).or_default();
        if balance.available_msats < amount_msats {
            return Err(NetError::Marketplace(format!(
                "insufficient available balance for requester `{requester_id}`: {} < {amount_msats}",
                balance.available_msats
            )));
        }
        let new_locked = balance
            .locked_msats
            .checked_add(amount_msats)
            .ok_or_else(|| NetError::Marketplace("locked balance overflow".into()))?;
        balance.available_msats -= amount_msats;
        balance.locked_msats = new_locked;

        let entry = EscrowEntry {
            job_id: job_id.to_owned(),
            requester_id: requester_id.to_owned(),
            worker_id: worker_id.to_owned(),
            rail,
            locked_msats: amount_msats,
            settled_msats: 0,
            state: EscrowState::Held,
            created_at_ms: now_ms,
            updated_at_ms: now_ms,
            settlement_ref: None,
        };
        self.entries.insert(job_id.to_owned(), entry.clone());
        Ok(entry)
    }

    /// Look up an escrow entry by job ID.
    #[must_use]
    pub fn entry(&self, job_id: &str) -> Option<&EscrowEntry> {
        self.entries.get(job_id)
    }

    /// All escrow entries sorted by `job_id`.
    #[must_use]
    pub fn entries(&self) -> Vec<&EscrowEntry> {
        let mut out: Vec<&EscrowEntry> = self.entries.values().collect();
        out.sort_by(|a, b| a.job_id.cmp(&b.job_id));
        out
    }

    /// Settle a held escrow: pay the worker `actual_cost_msats` and refund the remainder.
    pub fn release_escrow(
        &mut self,
        job_id: &str,
        actual_cost_msats: u64,
        settlement_ref: &str,
        now_ms: u64,
    ) -> NetResult<EscrowEntry> {
        if settlement_ref.trim().is_empty() {
            return Err(NetError::Marketplace(
                "settlement_ref must not be empty".into(),
            ));
        }
        let snapshot = self
            .entries
            .get(job_id)
            .cloned()
            .ok_or_else(|| NetError::Marketplace(format!("unknown escrow job `{job_id}`")))?;
        if snapshot.state != EscrowState::Held {
            return Err(NetError::Marketplace(format!(
                "escrow for job `{job_id}` is not held (state: {:?})",
                snapshot.state
            )));
        }
        if actual_cost_msats > snapshot.locked_msats {
            return Err(NetError::Marketplace(format!(
                "actual cost {actual_cost_msats} exceeds locked amount {} for job `{job_id}`",
                snapshot.locked_msats
            )));
        }

        let refund = snapshot.locked_msats - actual_cost_msats;
        let requester_key = (snapshot.requester_id.clone(), snapshot.rail.clone());
        let worker_key = (snapshot.worker_id.clone(), snapshot.rail.clone());

        let requester_before = self
            .balances
            .get(&requester_key)
            .copied()
            .unwrap_or_default();
        let requester_available = requester_before
            .available_msats
            .checked_add(refund)
            .ok_or_else(|| NetError::Marketplace("requester available balance overflow".into()))?;
        let requester_locked = requester_before
            .locked_msats
            .checked_sub(snapshot.locked_msats)
            .ok_or_else(|| NetError::Marketplace("requester locked balance underflow".into()))?;

        if requester_key == worker_key {
            let worker_available = requester_available
                .checked_add(actual_cost_msats)
                .ok_or_else(|| NetError::Marketplace("worker available balance overflow".into()))?;
            self.balances.insert(
                requester_key,
                Balance {
                    available_msats: worker_available,
                    locked_msats: requester_locked,
                },
            );
        } else {
            let worker_before = self.balances.get(&worker_key).copied().unwrap_or_default();
            let worker_available = worker_before
                .available_msats
                .checked_add(actual_cost_msats)
                .ok_or_else(|| NetError::Marketplace("worker available balance overflow".into()))?;
            self.balances.insert(
                requester_key,
                Balance {
                    available_msats: requester_available,
                    locked_msats: requester_locked,
                },
            );
            self.balances.insert(
                worker_key,
                Balance {
                    available_msats: worker_available,
                    locked_msats: worker_before.locked_msats,
                },
            );
        }

        let entry = self
            .entries
            .get_mut(job_id)
            .ok_or_else(|| NetError::Marketplace(format!("unknown escrow job `{job_id}`")))?;
        entry.state = EscrowState::Released;
        entry.settled_msats = actual_cost_msats;
        entry.settlement_ref = Some(settlement_ref.to_owned());
        entry.updated_at_ms = now_ms;
        Ok(entry.clone())
    }

    /// Refund a held escrow in full to the requester.
    pub fn refund_escrow(
        &mut self,
        job_id: &str,
        reason: &str,
        now_ms: u64,
    ) -> NetResult<EscrowEntry> {
        if reason.trim().is_empty() {
            return Err(NetError::Marketplace(
                "refund reason must not be empty".into(),
            ));
        }
        let snapshot = self
            .entries
            .get(job_id)
            .cloned()
            .ok_or_else(|| NetError::Marketplace(format!("unknown escrow job `{job_id}`")))?;
        if snapshot.state != EscrowState::Held {
            return Err(NetError::Marketplace(format!(
                "escrow for job `{job_id}` is not held (state: {:?})",
                snapshot.state
            )));
        }

        let requester_key = (snapshot.requester_id.clone(), snapshot.rail.clone());
        let requester_before = self
            .balances
            .get(&requester_key)
            .copied()
            .unwrap_or_default();
        let requester_available = requester_before
            .available_msats
            .checked_add(snapshot.locked_msats)
            .ok_or_else(|| NetError::Marketplace("requester available balance overflow".into()))?;
        let requester_locked = requester_before
            .locked_msats
            .checked_sub(snapshot.locked_msats)
            .ok_or_else(|| NetError::Marketplace("requester locked balance underflow".into()))?;
        self.balances.insert(
            requester_key,
            Balance {
                available_msats: requester_available,
                locked_msats: requester_locked,
            },
        );

        let entry = self
            .entries
            .get_mut(job_id)
            .ok_or_else(|| NetError::Marketplace(format!("unknown escrow job `{job_id}`")))?;
        entry.state = EscrowState::Refunded;
        entry.settled_msats = 0;
        entry.settlement_ref = Some(format!("refund:{reason}"));
        entry.updated_at_ms = now_ms;
        Ok(entry.clone())
    }

    /// Refund all held escrows older than `timeout_ms`, returning them sorted by `job_id`.
    pub fn expire_held(&mut self, now_ms: u64, timeout_ms: u64) -> NetResult<Vec<EscrowEntry>> {
        if timeout_ms == 0 {
            return Err(NetError::Marketplace(
                "expire timeout_ms must be > 0".into(),
            ));
        }
        let mut overdue: Vec<String> = self
            .entries
            .values()
            .filter(|e| {
                e.state == EscrowState::Held && now_ms.saturating_sub(e.created_at_ms) > timeout_ms
            })
            .map(|e| e.job_id.clone())
            .collect();
        overdue.sort();

        let mut refunded = Vec::with_capacity(overdue.len());
        for job_id in overdue {
            refunded.push(self.refund_escrow(&job_id, "timeout", now_ms)?);
        }
        Ok(refunded)
    }
}

#[cfg(feature = "nostr")]
impl EscrowLedger {
    /// Verify a NIP-57 Zap Receipt and release a held Lightning escrow entry.
    pub fn release_with_zap_receipt(
        &mut self,
        job_id: &str,
        receipt_event: &crate::nostr::event::NostrEvent,
        actual_cost_msats: u64,
        now_ms: u64,
    ) -> NetResult<EscrowEntry> {
        let snapshot = self
            .entries
            .get(job_id)
            .cloned()
            .ok_or_else(|| NetError::Marketplace(format!("unknown escrow job `{job_id}`")))?;
        if snapshot.rail != PaymentRail::Lightning {
            return Err(NetError::Marketplace(format!(
                "escrow for job `{job_id}` is not on the Lightning rail"
            )));
        }
        if snapshot.state != EscrowState::Held {
            return Err(NetError::Marketplace(format!(
                "escrow for job `{job_id}` is not held (state: {:?})",
                snapshot.state
            )));
        }
        let receipt = crate::nostr::incentives::ZapReceipt::from_event(receipt_event)
            .map_err(|e| NetError::Marketplace(format!("invalid zap receipt: {e}")))?;
        if receipt.recipient_pubkey != snapshot.worker_id {
            return Err(NetError::Marketplace(format!(
                "zap recipient `{}` does not match worker `{}`",
                receipt.recipient_pubkey, snapshot.worker_id
            )));
        }
        if receipt.amount_msats < actual_cost_msats {
            return Err(NetError::Marketplace(format!(
                "zap amount {} msats is less than actual cost {actual_cost_msats} msats",
                receipt.amount_msats
            )));
        }
        self.release_escrow(job_id, actual_cost_msats, &receipt.event_id, now_ms)
    }

    /// Verify a NIP-61 Cashu Nutzap and release a held Cashu escrow entry.
    pub fn release_with_cashu_nutzap(
        &mut self,
        job_id: &str,
        nutzap_event: &crate::nostr::event::NostrEvent,
        actual_cost_msats: u64,
        now_ms: u64,
    ) -> NetResult<EscrowEntry> {
        let snapshot = self
            .entries
            .get(job_id)
            .cloned()
            .ok_or_else(|| NetError::Marketplace(format!("unknown escrow job `{job_id}`")))?;
        let PaymentRail::Cashu { mint_url } = &snapshot.rail else {
            return Err(NetError::Marketplace(format!(
                "escrow for job `{job_id}` is not on the Cashu rail"
            )));
        };
        if snapshot.state != EscrowState::Held {
            return Err(NetError::Marketplace(format!(
                "escrow for job `{job_id}` is not held (state: {:?})",
                snapshot.state
            )));
        }
        let nutzap = crate::nostr::incentives::CashuNutzap::from_event(nutzap_event)
            .map_err(|e| NetError::Marketplace(format!("invalid cashu nutzap: {e}")))?;
        if &nutzap.mint_url != mint_url {
            return Err(NetError::Marketplace(format!(
                "nutzap mint `{}` does not match escrow mint `{mint_url}`",
                nutzap.mint_url
            )));
        }
        if nutzap.recipient_pubkey != snapshot.worker_id {
            return Err(NetError::Marketplace(format!(
                "nutzap recipient `{}` does not match worker `{}`",
                nutzap.recipient_pubkey, snapshot.worker_id
            )));
        }
        let paid_msats = nutzap.total_sats().saturating_mul(1_000);
        if paid_msats < actual_cost_msats {
            return Err(NetError::Marketplace(format!(
                "nutzap amount {paid_msats} msats is less than actual cost {actual_cost_msats} msats"
            )));
        }
        self.release_escrow(job_id, actual_cost_msats, &nutzap.event_id, now_ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rail() -> PaymentRail {
        PaymentRail::Lightning
    }

    #[test]
    fn deposit_and_balances() {
        let mut ledger = EscrowLedger::new();
        ledger.deposit("alice", &rail(), 10_000).unwrap();
        ledger.deposit("alice", &rail(), 5_000).unwrap();
        assert_eq!(ledger.available_msats("alice", &rail()), 15_000);
        assert_eq!(ledger.locked_msats("alice", &rail()), 0);
        assert_eq!(ledger.available_msats("bob", &rail()), 0);

        let cashu = PaymentRail::cashu("https://mint.example").unwrap();
        assert_eq!(ledger.available_msats("alice", &cashu), 0);
    }

    #[test]
    fn deposit_invalid_and_overflow() {
        let mut ledger = EscrowLedger::new();
        assert!(ledger.deposit("", &rail(), 100).is_err());
        assert!(ledger.deposit("alice", &rail(), 0).is_err());
        let bad_rail = PaymentRail::Cashu {
            mint_url: "  ".into(),
        };
        assert!(ledger.deposit("alice", &bad_rail, 100).is_err());

        ledger.deposit("alice", &rail(), u64::MAX).unwrap();
        assert!(ledger.deposit("alice", &rail(), 1).is_err());
    }

    #[test]
    fn open_escrow_locks_funds_and_validates() {
        let mut ledger = EscrowLedger::new();
        ledger.deposit("alice", &rail(), 10_000).unwrap();

        let entry = ledger
            .open_escrow("job-1", "alice", "bob", rail(), 4_000, 100)
            .unwrap();
        assert_eq!(entry.state, EscrowState::Held);
        assert_eq!(entry.locked_msats, 4_000);
        assert_eq!(entry.settled_msats, 0);
        assert_eq!(entry.created_at_ms, 100);
        assert_eq!(entry.updated_at_ms, 100);
        assert_eq!(entry.settlement_ref, None);
        assert_eq!(ledger.available_msats("alice", &rail()), 6_000);
        assert_eq!(ledger.locked_msats("alice", &rail()), 4_000);

        // duplicate job_id
        assert!(
            ledger
                .open_escrow("job-1", "alice", "bob", rail(), 1_000, 101)
                .is_err()
        );
        // insufficient funds
        assert!(
            ledger
                .open_escrow("job-2", "alice", "bob", rail(), 7_000, 101)
                .is_err()
        );
        // invalid fields
        assert!(
            ledger
                .open_escrow("", "alice", "bob", rail(), 100, 101)
                .is_err()
        );
        assert!(
            ledger
                .open_escrow("job-3", "", "bob", rail(), 100, 101)
                .is_err()
        );
        assert!(
            ledger
                .open_escrow("job-3", "alice", "", rail(), 100, 101)
                .is_err()
        );
        assert!(
            ledger
                .open_escrow("job-3", "alice", "bob", rail(), 0, 101)
                .is_err()
        );
        // balances unchanged after failures
        assert_eq!(ledger.available_msats("alice", &rail()), 6_000);
        assert_eq!(ledger.locked_msats("alice", &rail()), 4_000);
    }

    #[test]
    fn release_with_partial_refund() {
        let mut ledger = EscrowLedger::new();
        ledger.deposit("alice", &rail(), 10_000).unwrap();
        ledger
            .open_escrow("job-1", "alice", "bob", rail(), 4_000, 100)
            .unwrap();

        let entry = ledger
            .release_escrow("job-1", 2_500, "zap-event-1", 200)
            .unwrap();
        assert_eq!(entry.state, EscrowState::Released);
        assert_eq!(entry.settled_msats, 2_500);
        assert_eq!(entry.settlement_ref.as_deref(), Some("zap-event-1"));
        assert_eq!(entry.created_at_ms, 100);
        assert_eq!(entry.updated_at_ms, 200);
        assert_eq!(ledger.locked_msats("alice", &rail()), 0);
        assert_eq!(ledger.available_msats("alice", &rail()), 7_500);
        assert_eq!(ledger.available_msats("bob", &rail()), 2_500);
        assert_eq!(ledger.locked_msats("bob", &rail()), 0);
    }

    #[test]
    fn release_invalid_cases() {
        let mut ledger = EscrowLedger::new();
        ledger.deposit("alice", &rail(), 10_000).unwrap();
        ledger
            .open_escrow("job-1", "alice", "bob", rail(), 4_000, 100)
            .unwrap();

        // actual > locked
        assert!(ledger.release_escrow("job-1", 4_001, "ref", 200).is_err());
        // empty settlement_ref
        assert!(ledger.release_escrow("job-1", 4_000, "  ", 200).is_err());
        // unknown entry
        assert!(ledger.release_escrow("missing", 100, "ref", 200).is_err());

        // balances unchanged
        assert_eq!(ledger.available_msats("alice", &rail()), 6_000);
        assert_eq!(ledger.locked_msats("alice", &rail()), 4_000);
        assert_eq!(ledger.entry("job-1").unwrap().state, EscrowState::Held);

        ledger.release_escrow("job-1", 4_000, "ref", 200).unwrap();
        // release after released
        assert!(ledger.release_escrow("job-1", 4_000, "ref2", 300).is_err());
    }

    #[test]
    fn refund_restores_full_balance() {
        let mut ledger = EscrowLedger::new();
        ledger.deposit("alice", &rail(), 10_000).unwrap();
        ledger
            .open_escrow("job-1", "alice", "bob", rail(), 4_000, 100)
            .unwrap();

        assert!(ledger.refund_escrow("job-1", "", 200).is_err());
        let entry = ledger
            .refund_escrow("job-1", "worker offline", 200)
            .unwrap();
        assert_eq!(entry.state, EscrowState::Refunded);
        assert_eq!(entry.settled_msats, 0);
        assert_eq!(
            entry.settlement_ref.as_deref(),
            Some("refund:worker offline")
        );
        assert_eq!(entry.updated_at_ms, 200);
        assert_eq!(ledger.available_msats("alice", &rail()), 10_000);
        assert_eq!(ledger.locked_msats("alice", &rail()), 0);
        assert_eq!(ledger.available_msats("bob", &rail()), 0);

        // refund after refunded
        assert!(ledger.refund_escrow("job-1", "again", 300).is_err());
        // release after refunded
        assert!(ledger.release_escrow("job-1", 0, "ref", 300).is_err());
        // unknown
        assert!(ledger.refund_escrow("missing", "reason", 300).is_err());
    }

    #[test]
    fn expire_held_refunds_only_overdue_sorted() {
        let mut ledger = EscrowLedger::new();
        ledger.deposit("alice", &rail(), 10_000).unwrap();
        ledger
            .open_escrow("job-b", "alice", "bob", rail(), 1_000, 100)
            .unwrap();
        ledger
            .open_escrow("job-a", "alice", "bob", rail(), 2_000, 50)
            .unwrap();
        ledger
            .open_escrow("job-c", "alice", "bob", rail(), 3_000, 1_000)
            .unwrap();
        ledger.release_escrow("job-c", 1_000, "ref", 1_100).unwrap();
        ledger
            .open_escrow("job-d", "alice", "bob", rail(), 500, 1_050)
            .unwrap();

        // job-c released; job-d fresh at 1100; job-a (50) and job-b (100) overdue if now=200, timeout=50
        let refunded = ledger.expire_held(200, 50).unwrap();
        let ids: Vec<&str> = refunded.iter().map(|e| e.job_id.as_str()).collect();
        assert_eq!(ids, vec!["job-a", "job-b"]);
        assert!(refunded.iter().all(|e| e.state == EscrowState::Refunded));
        assert_eq!(
            refunded[0].settlement_ref.as_deref(),
            Some("refund:timeout")
        );

        // job-d created at 1050 is not overdue at now 1100 (1100-1050=50, not > 50)
        let expired = ledger.expire_held(1_100, 50).unwrap();
        assert_eq!(expired.len(), 0);

        // timeout 0 error
        assert!(ledger.expire_held(1_200, 0).is_err());
    }

    #[test]
    fn entries_sorted_and_lookup() {
        let mut ledger = EscrowLedger::new();
        ledger.deposit("alice", &rail(), 10_000).unwrap();
        ledger
            .open_escrow("job-2", "alice", "bob", rail(), 100, 1)
            .unwrap();
        ledger
            .open_escrow("job-1", "alice", "bob", rail(), 200, 2)
            .unwrap();
        let entries = ledger.entries();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].job_id, "job-1");
        assert_eq!(entries[1].job_id, "job-2");
        assert!(ledger.entry("job-1").is_some());
        assert!(ledger.entry("missing").is_none());
    }

    #[test]
    fn self_worker_release_and_refund() {
        let mut ledger = EscrowLedger::new();
        ledger.deposit("alice", &rail(), 10_000).unwrap();
        ledger
            .open_escrow("job-1", "alice", "alice", rail(), 4_000, 10)
            .unwrap();
        assert_eq!(ledger.available_msats("alice", &rail()), 6_000);
        assert_eq!(ledger.locked_msats("alice", &rail()), 4_000);
        ledger.release_escrow("job-1", 3_000, "ref", 20).unwrap();
        assert_eq!(ledger.available_msats("alice", &rail()), 10_000);
        assert_eq!(ledger.locked_msats("alice", &rail()), 0);
    }

    #[cfg(feature = "nostr")]
    mod nostr_tests {
        use super::*;
        use crate::nostr::event::NostrEvent;
        use crate::nostr::incentives::{CashuNutzap, CashuTokenProof, ZapReceipt};
        use crate::nostr::keys::NostrKeypair;

        fn zap_receipt_event(
            provider: &NostrKeypair,
            recipient: &str,
            amount_msats: u64,
        ) -> NostrEvent {
            ZapReceipt::create_signed(provider, recipient, amount_msats, "lnbc1test", None).unwrap()
        }

        #[test]
        fn release_with_zap_receipt_success_and_rejections() {
            let provider = NostrKeypair::generate_seeded(1);
            let worker = NostrKeypair::generate_seeded(2).pubkey_hex();
            let other = NostrKeypair::generate_seeded(3).pubkey_hex();

            let mut ledger = EscrowLedger::new();
            ledger
                .deposit("alice", &PaymentRail::Lightning, 10_000)
                .unwrap();
            ledger
                .open_escrow("job-1", "alice", &worker, PaymentRail::Lightning, 5_000, 10)
                .unwrap();

            // wrong recipient
            let bad_recipient = zap_receipt_event(&provider, &other, 4_000);
            assert!(
                ledger
                    .release_with_zap_receipt("job-1", &bad_recipient, 4_000, 20)
                    .is_err()
            );
            // insufficient amount
            let small = zap_receipt_event(&provider, &worker, 3_000);
            assert!(
                ledger
                    .release_with_zap_receipt("job-1", &small, 4_000, 20)
                    .is_err()
            );

            let receipt = zap_receipt_event(&provider, &worker, 4_000);
            let expected_ref = receipt.id.clone();
            let entry = ledger
                .release_with_zap_receipt("job-1", &receipt, 4_000, 20)
                .unwrap();
            assert_eq!(entry.state, EscrowState::Released);
            assert_eq!(entry.settled_msats, 4_000);
            assert_eq!(entry.settlement_ref.as_deref(), Some(expected_ref.as_str()));
            assert_eq!(
                ledger.available_msats("alice", &PaymentRail::Lightning),
                6_000
            );
            assert_eq!(
                ledger.available_msats(&worker, &PaymentRail::Lightning),
                4_000
            );

            // wrong rail: cashu entry cannot be released by zap receipt
            let cashu = PaymentRail::cashu("https://mint.example").unwrap();
            ledger.deposit("alice", &cashu, 5_000).unwrap();
            ledger
                .open_escrow("job-cashu", "alice", &worker, cashu, 2_000, 10)
                .unwrap();
            let receipt2 = zap_receipt_event(&provider, &worker, 2_000);
            assert!(
                ledger
                    .release_with_zap_receipt("job-cashu", &receipt2, 2_000, 30)
                    .is_err()
            );
        }

        #[test]
        fn release_with_cashu_nutzap_success_and_rejections() {
            let payer = NostrKeypair::generate_seeded(4);
            let worker = NostrKeypair::generate_seeded(5).pubkey_hex();
            let other = NostrKeypair::generate_seeded(6).pubkey_hex();
            let mint = "https://mint.example";
            let other_mint = "https://other-mint.example";

            let proofs = vec![CashuTokenProof {
                id: "proof-1".into(),
                amount_sats: 5,
                secret: "secret-1".into(),
                c_hex: "c1".into(),
            }];

            let mut ledger = EscrowLedger::new();
            let cashu = PaymentRail::cashu(mint).unwrap();
            ledger.deposit("alice", &cashu, 10_000).unwrap();
            ledger
                .open_escrow("job-1", "alice", &worker, cashu.clone(), 4_000, 10)
                .unwrap();

            // wrong mint
            let wrong_mint =
                CashuNutzap::create_signed(&payer, other_mint, &worker, None, &proofs).unwrap();
            assert!(
                ledger
                    .release_with_cashu_nutzap("job-1", &wrong_mint, 4_000, 20)
                    .is_err()
            );
            // wrong recipient
            let wrong_recipient =
                CashuNutzap::create_signed(&payer, mint, &other, None, &proofs).unwrap();
            assert!(
                ledger
                    .release_with_cashu_nutzap("job-1", &wrong_recipient, 4_000, 20)
                    .is_err()
            );
            // insufficient amount (5000 msats < 6000)
            let nutzap = CashuNutzap::create_signed(&payer, mint, &worker, None, &proofs).unwrap();
            assert!(
                ledger
                    .release_with_cashu_nutzap("job-1", &nutzap, 6_000, 20)
                    .is_err()
            );

            let expected_ref = nutzap.id.clone();
            let entry = ledger
                .release_with_cashu_nutzap("job-1", &nutzap, 4_000, 20)
                .unwrap();
            assert_eq!(entry.state, EscrowState::Released);
            assert_eq!(entry.settled_msats, 4_000);
            assert_eq!(entry.settlement_ref.as_deref(), Some(expected_ref.as_str()));
            assert_eq!(ledger.available_msats("alice", &cashu), 6_000);
            assert_eq!(ledger.available_msats(&worker, &cashu), 4_000);

            // wrong rail: lightning entry cannot be released by cashu nutzap
            ledger
                .deposit("alice", &PaymentRail::Lightning, 10_000)
                .unwrap();
            ledger
                .open_escrow(
                    "job-ln",
                    "alice",
                    &worker,
                    PaymentRail::Lightning,
                    2_000,
                    10,
                )
                .unwrap();
            let nutzap2 = CashuNutzap::create_signed(&payer, mint, &worker, None, &proofs).unwrap();
            assert!(
                ledger
                    .release_with_cashu_nutzap("job-ln", &nutzap2, 2_000, 30)
                    .is_err()
            );
        }
    }
}
