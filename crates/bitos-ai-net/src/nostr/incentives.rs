//! Nostr Anti-Spam & Incentives: NIP-13 PoW, NIP-57 Lightning Zaps,
//! NIP-60/61 Cashu Ecash Nutzaps, NIP-32 Reputation Labeling, and [`ProviderGate`] (T-09.6).

use std::collections::{HashMap, HashSet};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::{NetError, NetResult};
use crate::nostr::event::{NostrEvent, NostrFilter};
use crate::nostr::keys::NostrKeypair;
use crate::nostr::relay_pool::{RelayPool, RelayTransport};

pub const KIND_ZAP_REQUEST: u16 = 9734;
pub const KIND_ZAP_RECEIPT: u16 = 9735;
pub const KIND_CASHU_NUTZAP: u16 = 9321;
pub const KIND_NIP32_LABEL: u16 = 1985;
pub const REPUTATION_NAMESPACE: &str = "bitos.ai/reputation";

// ---------------------------------------------------------------------------
// NIP-13 Proof-of-Work Anti-Spam
// ---------------------------------------------------------------------------

/// Count exact leading zero bits in a lowercase hex SHA-256 event ID.
#[must_use]
pub fn leading_zero_bits(hex_id: &str) -> u32 {
    let mut zeros = 0u32;
    for ch in hex_id.bytes() {
        let nibble = match ch {
            b'0'..=b'9' => ch - b'0',
            b'a'..=b'f' => ch - b'a' + 10,
            b'A'..=b'F' => ch - b'A' + 10,
            _ => break,
        };
        if nibble == 0 {
            zeros += 4;
        } else {
            zeros += nibble.leading_zeros() - 4;
            break;
        }
    }
    zeros
}

/// Mine a NIP-13 Proof-of-Work [`NostrEvent`] with at least `target_difficulty` leading zero bits.
pub fn mine_nip13_event(
    keypair: &NostrKeypair,
    kind: u16,
    base_tags: &[Vec<String>],
    content: impl Into<String>,
    target_difficulty: u32,
    max_iters: u64,
) -> NetResult<NostrEvent> {
    let created_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let pubkey = keypair.pubkey_hex();
    let content = content.into();
    let target_str = target_difficulty.to_string();

    for nonce in 0..max_iters {
        let mut tags = base_tags.to_vec();
        tags.push(vec!["nonce".into(), nonce.to_string(), target_str.clone()]);
        let id = NostrEvent::compute_id(&pubkey, created_at, kind, &tags, &content)?;
        if leading_zero_bits(&id) >= target_difficulty {
            let sig = keypair.sign_event_id(&id);
            return Ok(NostrEvent {
                id,
                pubkey,
                created_at,
                kind,
                tags,
                content,
                sig,
            });
        }
    }

    Err(NetError::Nostr(format!(
        "NIP-13 mining exceeded {max_iters} iterations for target difficulty {target_difficulty}"
    )))
}

/// Verify that `event` has a valid canonical NIP-01 ID and satisfies NIP-13 `min_difficulty`.
pub fn verify_nip13_pow(event: &NostrEvent, min_difficulty: u32) -> NetResult<bool> {
    if !event.verify()? {
        return Ok(false);
    }
    if leading_zero_bits(&event.id) < min_difficulty {
        return Ok(false);
    }
    // If a NIP-13 committed target tag is present, ensure it is >= min_difficulty.
    if let Some(nonce_tag) = event
        .tags
        .iter()
        .find(|t| t.first().map(String::as_str) == Some("nonce"))
        && let Some(committed) = nonce_tag.get(2).and_then(|s| s.parse::<u32>().ok())
        && committed < min_difficulty
    {
        return Ok(false);
    }
    Ok(true)
}

// ---------------------------------------------------------------------------
// NIP-57 Lightning Zaps
// ---------------------------------------------------------------------------

/// Parsed NIP-57 Lightning Zap Receipt (`kind: 9735`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZapReceipt {
    pub event_id: String,
    pub recipient_pubkey: String,
    pub amount_msats: u64,
    pub bolt11: String,
    pub job_event_id: Option<String>,
}

impl ZapReceipt {
    /// Construct and sign a NIP-57 `kind: 9735` Zap Receipt event.
    pub fn create_signed(
        lnurl_provider_keys: &NostrKeypair,
        recipient_pubkey: &str,
        amount_msats: u64,
        bolt11: &str,
        job_event_id: Option<&str>,
    ) -> NetResult<NostrEvent> {
        let mut tags = vec![
            vec!["p".into(), recipient_pubkey.to_owned()],
            vec!["amount".into(), amount_msats.to_string()],
            vec!["bolt11".into(), bolt11.to_owned()],
        ];
        if let Some(eid) = job_event_id {
            tags.push(vec!["e".into(), eid.to_owned()]);
        }
        NostrEvent::new_signed(lnurl_provider_keys, KIND_ZAP_RECEIPT, tags, "")
    }

    /// Parse a verified NIP-57 `kind: 9735` Zap Receipt event.
    pub fn from_event(event: &NostrEvent) -> NetResult<Self> {
        if event.kind != KIND_ZAP_RECEIPT {
            return Err(NetError::Nostr(format!(
                "expected NIP-57 kind {KIND_ZAP_RECEIPT}, got {}",
                event.kind
            )));
        }
        if !event.verify()? {
            return Err(NetError::Nostr(
                "invalid NIP-57 zap receipt event ID or signature".into(),
            ));
        }
        let recipient_pubkey = event
            .first_tag_value("p")
            .ok_or_else(|| NetError::Nostr("NIP-57 zap receipt missing `p` tag".into()))?
            .to_owned();
        let amount_msats = event
            .first_tag_value("amount")
            .and_then(|s| s.parse::<u64>().ok())
            .ok_or_else(|| {
                NetError::Nostr("NIP-57 zap receipt missing numeric `amount` tag".into())
            })?;
        let bolt11 = event
            .first_tag_value("bolt11")
            .ok_or_else(|| NetError::Nostr("NIP-57 zap receipt missing `bolt11` tag".into()))?
            .to_owned();
        let job_event_id = event.first_tag_value("e").map(ToOwned::to_owned);
        Ok(Self {
            event_id: event.id.clone(),
            recipient_pubkey,
            amount_msats,
            bolt11,
            job_event_id,
        })
    }
}

// ---------------------------------------------------------------------------
// NIP-60 / NIP-61 Cashu Ecash Pay-Per-Token (Nutzap)
// ---------------------------------------------------------------------------

/// A single Cashu Ecash bearer token proof.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CashuTokenProof {
    pub id: String,
    pub amount_sats: u64,
    pub secret: String,
    pub c_hex: String,
}

/// Parsed NIP-61 Cashu Nutzap (`kind: 9321`) for instant pay-per-token AI inference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CashuNutzap {
    pub event_id: String,
    pub mint_url: String,
    pub recipient_pubkey: String,
    pub job_event_id: Option<String>,
    pub proofs: Vec<CashuTokenProof>,
}

impl CashuNutzap {
    /// Total satoshis carried across all proofs in this Nutzap.
    #[must_use]
    pub fn total_sats(&self) -> u64 {
        self.proofs
            .iter()
            .fold(0u64, |acc, p| acc.saturating_add(p.amount_sats))
    }

    /// Construct and sign a NIP-61 `kind: 9321` Cashu Nutzap event.
    pub fn create_signed(
        payer_keys: &NostrKeypair,
        mint_url: &str,
        recipient_pubkey: &str,
        job_event_id: Option<&str>,
        proofs: &[CashuTokenProof],
    ) -> NetResult<NostrEvent> {
        let mut tags = vec![
            vec!["u".into(), mint_url.to_owned()],
            vec!["p".into(), recipient_pubkey.to_owned()],
        ];
        if let Some(eid) = job_event_id {
            tags.push(vec!["e".into(), eid.to_owned()]);
        }
        for proof in proofs {
            let serialized = serde_json::to_string(proof)
                .map_err(|e| NetError::Nostr(format!("Cashu proof serialize failed: {e}")))?;
            tags.push(vec!["proof".into(), serialized]);
        }
        NostrEvent::new_signed(
            payer_keys,
            KIND_CASHU_NUTZAP,
            tags,
            "bitos-ai token payment",
        )
    }

    /// Parse a verified NIP-61 `kind: 9321` Cashu Nutzap event.
    pub fn from_event(event: &NostrEvent) -> NetResult<Self> {
        if event.kind != KIND_CASHU_NUTZAP {
            return Err(NetError::Nostr(format!(
                "expected NIP-61 kind {KIND_CASHU_NUTZAP}, got {}",
                event.kind
            )));
        }
        if !event.verify()? {
            return Err(NetError::Nostr(
                "invalid NIP-61 nutzap event ID or signature".into(),
            ));
        }
        let mint_url = event
            .first_tag_value("u")
            .ok_or_else(|| NetError::Nostr("NIP-61 nutzap missing mint `u` tag".into()))?
            .to_owned();
        let recipient_pubkey = event
            .first_tag_value("p")
            .ok_or_else(|| NetError::Nostr("NIP-61 nutzap missing `p` tag".into()))?
            .to_owned();
        let job_event_id = event.first_tag_value("e").map(ToOwned::to_owned);

        let mut proofs = Vec::new();
        for tag in &event.tags {
            if tag.first().map(String::as_str) == Some("proof")
                && let Some(raw) = tag.get(1)
            {
                let proof: CashuTokenProof = serde_json::from_str(raw)
                    .map_err(|e| NetError::Nostr(format!("invalid Cashu proof JSON: {e}")))?;
                proofs.push(proof);
            }
        }
        if proofs.is_empty() {
            return Err(NetError::Nostr(
                "NIP-61 nutzap contains no Cashu proofs".into(),
            ));
        }
        Ok(Self {
            event_id: event.id.clone(),
            mint_url,
            recipient_pubkey,
            job_event_id,
            proofs,
        })
    }
}

// ---------------------------------------------------------------------------
// Provider Anti-Spam & Payment Gatekeeper
// ---------------------------------------------------------------------------

/// Configurable provider execution policy (NIP-13 PoW and/or Lightning/Cashu payment).
#[derive(Debug, Clone)]
pub struct GatePolicy {
    /// Provider's own hex pubkey (must match payment recipient).
    pub provider_pubkey: String,
    /// Optional NIP-13 PoW bit difficulty allowing free-tier execution.
    pub min_pow_bits: Option<u32>,
    /// Minimum instant payment in millisatoshis (Lightning Zap or Cashu Nutzap).
    pub min_payment_msats: u64,
    /// Whitelisted Cashu mint URLs accepted by this provider.
    pub trusted_mints: Vec<String>,
}

/// Decision returned by [`ProviderGate::evaluate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GateDecision {
    AcceptedPow { bits: u32 },
    AcceptedZap { msats: u64 },
    AcceptedCashu { sats: u64, mint: String },
    Rejected { reason: String },
}

/// Stateful provider gate enforcing NIP-13 PoW, NIP-57 Zaps, and double-spend-protected NIP-61 Cashu.
#[derive(Debug, Clone)]
pub struct ProviderGate {
    policy: GatePolicy,
    spent_cashu_secrets: HashSet<String>,
    redeemed_zap_ids: HashSet<String>,
}

impl ProviderGate {
    /// Create a new [`ProviderGate`] enforcing `policy`.
    #[must_use]
    pub fn new(policy: GatePolicy) -> Self {
        Self {
            policy,
            spent_cashu_secrets: HashSet::new(),
            redeemed_zap_ids: HashSet::new(),
        }
    }

    /// Evaluate whether `request_event` (optionally paired with a Zap/Nutzap `payment_event`)
    /// is authorized to execute on this provider.
    pub fn evaluate(
        &mut self,
        request_event: &NostrEvent,
        payment_event: Option<&NostrEvent>,
    ) -> NetResult<GateDecision> {
        if let Some(pay) = payment_event {
            if pay.kind == KIND_ZAP_RECEIPT {
                return self.check_zap(request_event, pay);
            }
            if pay.kind == KIND_CASHU_NUTZAP {
                return self.check_cashu(request_event, pay);
            }
        }

        if let Some(min_bits) = self.policy.min_pow_bits
            && verify_nip13_pow(request_event, min_bits)?
        {
            return Ok(GateDecision::AcceptedPow {
                bits: leading_zero_bits(&request_event.id),
            });
        }

        Ok(GateDecision::Rejected {
            reason: format!(
                "payment (>= {} msats) or NIP-13 PoW ({:?} bits) required",
                self.policy.min_payment_msats, self.policy.min_pow_bits
            ),
        })
    }

    fn check_zap(
        &mut self,
        request_event: &NostrEvent,
        pay_event: &NostrEvent,
    ) -> NetResult<GateDecision> {
        let zap = ZapReceipt::from_event(pay_event)?;
        if self.redeemed_zap_ids.contains(&zap.event_id) {
            return Ok(GateDecision::Rejected {
                reason: "zap receipt already redeemed".into(),
            });
        }
        if zap.recipient_pubkey != self.policy.provider_pubkey {
            return Ok(GateDecision::Rejected {
                reason: "zap recipient does not match provider pubkey".into(),
            });
        }
        if let Some(ref eid) = zap.job_event_id
            && eid != &request_event.id
        {
            return Ok(GateDecision::Rejected {
                reason: "zap receipt references a different job event".into(),
            });
        }
        if zap.amount_msats < self.policy.min_payment_msats {
            return Ok(GateDecision::Rejected {
                reason: format!(
                    "insufficient zap: {} < {} msats",
                    zap.amount_msats, self.policy.min_payment_msats
                ),
            });
        }
        self.redeemed_zap_ids.insert(zap.event_id);
        Ok(GateDecision::AcceptedZap {
            msats: zap.amount_msats,
        })
    }

    fn check_cashu(
        &mut self,
        request_event: &NostrEvent,
        pay_event: &NostrEvent,
    ) -> NetResult<GateDecision> {
        let nutzap = CashuNutzap::from_event(pay_event)?;
        if nutzap.recipient_pubkey != self.policy.provider_pubkey {
            return Ok(GateDecision::Rejected {
                reason: "nutzap recipient does not match provider pubkey".into(),
            });
        }
        if !self.policy.trusted_mints.is_empty()
            && !self.policy.trusted_mints.contains(&nutzap.mint_url)
        {
            return Ok(GateDecision::Rejected {
                reason: format!("untrusted Cashu mint `{}`", nutzap.mint_url),
            });
        }
        if let Some(ref eid) = nutzap.job_event_id
            && eid != &request_event.id
        {
            return Ok(GateDecision::Rejected {
                reason: "nutzap references a different job event".into(),
            });
        }
        for proof in &nutzap.proofs {
            if self.spent_cashu_secrets.contains(&proof.secret) {
                return Ok(GateDecision::Rejected {
                    reason: "Cashu proof double-spend detected".into(),
                });
            }
        }
        let total_sats = nutzap.total_sats();
        let paid_msats = total_sats.saturating_mul(1_000);
        if paid_msats < self.policy.min_payment_msats {
            return Ok(GateDecision::Rejected {
                reason: format!(
                    "insufficient Cashu payment: {paid_msats} < {} msats",
                    self.policy.min_payment_msats
                ),
            });
        }
        for proof in &nutzap.proofs {
            self.spent_cashu_secrets.insert(proof.secret.clone());
        }
        Ok(GateDecision::AcceptedCashu {
            sats: total_sats,
            mint: nutzap.mint_url,
        })
    }
}

// ---------------------------------------------------------------------------
// NIP-32 Worker Reputation Labeling (kind: 1985)
// ---------------------------------------------------------------------------

/// Aggregated NIP-32 reputation summary for a compute provider.
#[derive(Debug, Clone, PartialEq)]
pub struct ReputationSummary {
    pub worker_pubkey: String,
    pub total_reviews: usize,
    /// Mean score normalized to `[-1.0, +1.0]` (`score_bps / 10_000`).
    pub mean_score: f32,
    pub positive_reviews: usize,
}

/// Client for publishing and aggregating NIP-32 (`kind: 1985`) provider reputation labels.
pub struct ReputationRegistry<T: RelayTransport> {
    pool: RelayPool<T>,
}

impl<T: RelayTransport> ReputationRegistry<T> {
    /// Wrap a [`RelayPool`] to publish and query NIP-32 reputation labels.
    #[must_use]
    pub const fn new(pool: RelayPool<T>) -> Self {
        Self { pool }
    }

    /// Publish a NIP-32 `kind: 1985` reputation label for `worker_pubkey`.
    ///
    /// `score_bps` is in `[-10_000, +10_000]` (e.g., `+10_000` = reliable/fast, `-10_000` = failed/spam).
    pub fn publish_label(
        &self,
        rater_keys: &NostrKeypair,
        worker_pubkey: &str,
        label: &str,
        score_bps: i32,
        comment: &str,
    ) -> NetResult<NostrEvent> {
        let clamped = score_bps.clamp(-10_000, 10_000);
        let tags = vec![
            vec!["L".into(), REPUTATION_NAMESPACE.into()],
            vec!["l".into(), label.to_owned(), REPUTATION_NAMESPACE.into()],
            vec!["p".into(), worker_pubkey.to_owned()],
            vec!["score".into(), clamped.to_string()],
        ];
        let event = NostrEvent::new_signed(rater_keys, KIND_NIP32_LABEL, tags, comment)?;
        self.pool.publish(event.clone())?;
        Ok(event)
    }

    /// Publish a pre-built, signed reputation label event (e.g. metrics labels from T-14.5).
    pub fn publish_event(&self, event: NostrEvent) -> NetResult<NostrEvent> {
        self.pool.publish(event.clone())?;
        Ok(event)
    }

    /// Aggregate all NIP-32 reputation labels from relays into per-worker [`ReputationSummary`] scores.
    pub fn aggregate_reputation(&self) -> NetResult<HashMap<String, ReputationSummary>> {
        let filter = NostrFilter {
            kinds: Some(vec![KIND_NIP32_LABEL]),
            ..NostrFilter::default()
        };
        let events = self.pool.poll_unique(&filter)?;
        let mut accum: HashMap<String, (usize, i64, usize)> = HashMap::new();

        for ev in events {
            if ev.first_tag_value("L") != Some(REPUTATION_NAMESPACE) {
                continue;
            }
            let Some(worker_pk) = ev.first_tag_value("p") else {
                continue;
            };
            let score_bps = ev
                .first_tag_value("score")
                .and_then(|s| s.parse::<i64>().ok())
                .unwrap_or(0)
                .clamp(-10_000, 10_000);
            let entry = accum.entry(worker_pk.to_owned()).or_insert((0, 0, 0));
            entry.0 += 1;
            entry.1 += score_bps;
            if score_bps > 0 {
                entry.2 += 1;
            }
        }

        let mut out = HashMap::with_capacity(accum.len());
        for (worker_pubkey, (total_reviews, sum_bps, positive_reviews)) in accum {
            let mean_score = (sum_bps as f32) / ((total_reviews as f32) * 10_000.0);
            out.insert(
                worker_pubkey.clone(),
                ReputationSummary {
                    worker_pubkey,
                    total_reviews,
                    mean_score,
                    positive_reviews,
                },
            );
        }
        Ok(out)
    }
}
