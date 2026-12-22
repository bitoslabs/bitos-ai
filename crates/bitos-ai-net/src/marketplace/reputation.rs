//! Heterogeneous pool reputation and anti-abuse scoring (T-14.5).
//!
//! Tracks chunk completion rate, verification accuracy, latency SLA adherence,
//! and voluntary community contributions (`mode: free`), updates scheduling
//! reliability/latency signals, and automatically quarantines workers after
//! configurable repeated failures. NIP-32 (`kind: 1985`) labels can be published
//! from the collected metrics so free contributors build verifiable reputation.

use crate::error::{NetError, NetResult};
use crate::marketplace::registry::WorkerRegistry;
use crate::marketplace::types::{ServiceMode, WorkerStatus};

/// Weight applied to the previous latency estimate in the EMA update.
const LATENCY_EMA_OLD_WEIGHT: f64 = 0.7;
/// Weight applied to the newly observed latency in the EMA update.
const LATENCY_EMA_NEW_WEIGHT: f64 = 0.3;
/// Reliability gain when a verified chunk finishes within the latency SLA.
const VERIFIED_WITHIN_SLA_GAIN_BPS: u32 = 200;
/// Reliability loss when a verified chunk finishes after the latency SLA.
const SLOW_VERIFIED_LOSS_BPS: u32 = 100;
/// Reliability loss for an invalid chunk output.
const INVALID_OUTPUT_LOSS_BPS: u32 = 1_000;
/// Reliability loss for a chunk timeout / missing submission.
const TIMEOUT_LOSS_BPS: u32 = 750;
/// Maximum reliability score in basis points (100%).
const RELIABILITY_MAX_BPS: u32 = 10_000;

/// Configurable anti-abuse thresholds applied by [`WorkerRegistry`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "nostr", derive(serde::Serialize, serde::Deserialize))]
pub struct ReputationPolicy {
    /// Latency target in milliseconds; slower completions lower reliability.
    pub latency_sla_ms: f64,
    /// Consecutive invalid outputs that trigger automatic quarantine (`0` disables).
    pub quarantine_after_invalid_outputs: u32,
    /// Consecutive timeouts that trigger automatic quarantine (`0` disables).
    pub quarantine_after_timeouts: u32,
}

impl Default for ReputationPolicy {
    fn default() -> Self {
        Self {
            latency_sla_ms: 5_000.0,
            quarantine_after_invalid_outputs: 3,
            quarantine_after_timeouts: 5,
        }
    }
}

impl ReputationPolicy {
    /// Validate policy thresholds.
    pub fn validate(&self) -> NetResult<()> {
        if !self.latency_sla_ms.is_finite() || self.latency_sla_ms <= 0.0 {
            return Err(NetError::Marketplace(format!(
                "reputation latency_sla_ms must be finite and > 0, got {}",
                self.latency_sla_ms
            )));
        }
        Ok(())
    }
}

/// Accumulated per-worker reputation metrics used for scheduling and NIP-32 labels.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(feature = "nostr", derive(serde::Serialize, serde::Deserialize))]
pub struct ReputationMetrics {
    pub worker_id: String,
    /// Chunks/jobs attempted (verified + invalid + timed out).
    pub chunks_attempted: u64,
    /// Chunks whose output was verified.
    pub chunks_verified: u64,
    /// Chunks rejected for invalid output/checksum mismatch.
    pub invalid_outputs: u64,
    /// Chunks that timed out before submission.
    pub timeouts: u64,
    /// Number of latency samples observed.
    pub latency_samples: u64,
    /// Verified chunks that completed within the configured latency SLA.
    pub latency_within_sla: u64,
    /// Verified chunks contributed in `mode: free` (voluntary community compute).
    pub free_contributions: u64,
    /// Consecutive invalid outputs (reset by a verified chunk or timeout).
    pub consecutive_invalid_outputs: u32,
    /// Consecutive timeouts (reset by a verified chunk or invalid output).
    pub consecutive_timeouts: u32,
    /// Whether the worker is automatically excluded from scheduling.
    pub quarantined: bool,
    /// Human-readable quarantine reason.
    pub quarantine_reason: Option<String>,
}

impl ReputationMetrics {
    /// Chunk completion rate in basis points (`0..=10_000`).
    #[must_use]
    pub fn completion_rate_bps(&self) -> u32 {
        if self.chunks_attempted == 0 {
            return 10_000;
        }
        ((self.chunks_verified * 10_000) / self.chunks_attempted) as u32
    }

    /// Verification accuracy over submitted/invalid outputs in basis points.
    #[must_use]
    pub fn verification_accuracy_bps(&self) -> u32 {
        let evaluated = self.chunks_verified.saturating_add(self.invalid_outputs);
        if evaluated == 0 {
            return 10_000;
        }
        ((self.chunks_verified * 10_000) / evaluated) as u32
    }

    /// Latency SLA adherence in basis points (`0..=10_000`).
    #[must_use]
    pub fn latency_sla_bps(&self) -> u32 {
        if self.latency_samples == 0 {
            return 10_000;
        }
        ((self.latency_within_sla * 10_000) / self.latency_samples) as u32
    }
}

fn validate_latency(worker_id: &str, latency_ms: f64) -> NetResult<()> {
    if !latency_ms.is_finite() || latency_ms < 0.0 {
        return Err(NetError::Marketplace(format!(
            "worker `{worker_id}` observed latency_ms must be finite and >= 0, got {latency_ms}"
        )));
    }
    Ok(())
}

impl WorkerRegistry {
    /// Replace the reputation/anti-abuse policy after validating it.
    pub fn set_reputation_policy(&mut self, policy: ReputationPolicy) -> NetResult<()> {
        policy.validate()?;
        self.reputation_policy = policy;
        Ok(())
    }

    /// Current reputation/anti-abuse policy.
    #[must_use]
    pub const fn reputation_policy(&self) -> &ReputationPolicy {
        &self.reputation_policy
    }

    /// Metrics for a registered worker.
    #[must_use]
    pub fn reputation(&self, worker_id: &str) -> Option<&ReputationMetrics> {
        self.reputation.get(worker_id)
    }

    /// All worker metrics sorted deterministically by `worker_id`.
    #[must_use]
    pub fn reputations(&self) -> Vec<&ReputationMetrics> {
        let mut out: Vec<&ReputationMetrics> = self.reputation.values().collect();
        out.sort_by(|a, b| a.worker_id.cmp(&b.worker_id));
        out
    }

    /// Whether `worker_id` is currently quarantined.
    #[must_use]
    pub fn is_quarantined(&self, worker_id: &str) -> bool {
        self.reputation
            .get(worker_id)
            .is_some_and(|metrics| metrics.quarantined)
    }

    /// Record a verified chunk completion with observed latency.
    ///
    /// Updates latency EMA, reliability (gain within SLA / small loss when slow),
    /// free community contribution counters, and resets consecutive failure streaks.
    pub fn record_chunk_verified(
        &mut self,
        worker_id: &str,
        latency_ms: f64,
    ) -> NetResult<ReputationMetrics> {
        validate_latency(worker_id, latency_ms)?;
        let sla_ms = self.reputation_policy.latency_sla_ms;
        let free_mode = self
            .workers
            .get(worker_id)
            .ok_or_else(|| {
                NetError::Marketplace(format!("worker `{worker_id}` is not registered"))
            })?
            .mode
            == ServiceMode::Free;
        let profile = self.workers.get_mut(worker_id).ok_or_else(|| {
            NetError::Marketplace(format!("worker `{worker_id}` is not registered"))
        })?;
        profile.latency_ms =
            LATENCY_EMA_OLD_WEIGHT * profile.latency_ms + LATENCY_EMA_NEW_WEIGHT * latency_ms;
        profile.reliability_bps = if latency_ms <= sla_ms {
            profile
                .reliability_bps
                .saturating_add(VERIFIED_WITHIN_SLA_GAIN_BPS)
                .min(RELIABILITY_MAX_BPS)
        } else {
            profile
                .reliability_bps
                .saturating_sub(SLOW_VERIFIED_LOSS_BPS)
        };

        let metrics = self.ensure_metrics(worker_id);
        metrics.chunks_attempted = metrics.chunks_attempted.saturating_add(1);
        metrics.chunks_verified = metrics.chunks_verified.saturating_add(1);
        metrics.latency_samples = metrics.latency_samples.saturating_add(1);
        if latency_ms <= sla_ms {
            metrics.latency_within_sla = metrics.latency_within_sla.saturating_add(1);
        }
        if free_mode {
            metrics.free_contributions = metrics.free_contributions.saturating_add(1);
        }
        metrics.consecutive_invalid_outputs = 0;
        metrics.consecutive_timeouts = 0;
        Ok(metrics.clone())
    }

    /// Record an invalid chunk output and quarantine after the configured streak.
    pub fn record_chunk_invalid_output(&mut self, worker_id: &str) -> NetResult<ReputationMetrics> {
        let profile = self.workers.get_mut(worker_id).ok_or_else(|| {
            NetError::Marketplace(format!("worker `{worker_id}` is not registered"))
        })?;
        profile.reliability_bps = profile
            .reliability_bps
            .saturating_sub(INVALID_OUTPUT_LOSS_BPS);
        let policy = self.reputation_policy.clone();
        let (snapshot, streak) = {
            let metrics = self.ensure_metrics(worker_id);
            metrics.chunks_attempted = metrics.chunks_attempted.saturating_add(1);
            metrics.invalid_outputs = metrics.invalid_outputs.saturating_add(1);
            metrics.consecutive_invalid_outputs =
                metrics.consecutive_invalid_outputs.saturating_add(1);
            metrics.consecutive_timeouts = 0;
            (metrics.clone(), metrics.consecutive_invalid_outputs)
        };
        if policy.quarantine_after_invalid_outputs > 0
            && streak >= policy.quarantine_after_invalid_outputs
        {
            let metrics = self.ensure_metrics(worker_id);
            metrics.quarantined = true;
            metrics.quarantine_reason = Some(format!(
                "repeated invalid outputs ({streak}/{})",
                policy.quarantine_after_invalid_outputs
            ));
            let updated = metrics.clone();
            if let Some(worker) = self.workers.get_mut(worker_id) {
                worker.status = WorkerStatus::Quarantined;
            }
            return Ok(updated);
        }
        Ok(snapshot)
    }

    /// Record a chunk timeout and quarantine after the configured streak.
    pub fn record_chunk_timeout(&mut self, worker_id: &str) -> NetResult<ReputationMetrics> {
        let profile = self.workers.get_mut(worker_id).ok_or_else(|| {
            NetError::Marketplace(format!("worker `{worker_id}` is not registered"))
        })?;
        profile.reliability_bps = profile.reliability_bps.saturating_sub(TIMEOUT_LOSS_BPS);
        let policy = self.reputation_policy.clone();
        let (snapshot, streak) = {
            let metrics = self.ensure_metrics(worker_id);
            metrics.chunks_attempted = metrics.chunks_attempted.saturating_add(1);
            metrics.timeouts = metrics.timeouts.saturating_add(1);
            metrics.consecutive_timeouts = metrics.consecutive_timeouts.saturating_add(1);
            metrics.consecutive_invalid_outputs = 0;
            (metrics.clone(), metrics.consecutive_timeouts)
        };
        if policy.quarantine_after_timeouts > 0 && streak >= policy.quarantine_after_timeouts {
            let metrics = self.ensure_metrics(worker_id);
            metrics.quarantined = true;
            metrics.quarantine_reason = Some(format!(
                "repeated timeouts ({streak}/{})",
                policy.quarantine_after_timeouts
            ));
            let updated = metrics.clone();
            if let Some(worker) = self.workers.get_mut(worker_id) {
                worker.status = WorkerStatus::Quarantined;
            }
            return Ok(updated);
        }
        Ok(snapshot)
    }

    /// Lift a quarantine manually (admin override), clearing failure streaks.
    pub fn lift_quarantine(&mut self, worker_id: &str) -> NetResult<()> {
        if !self.workers.contains_key(worker_id) {
            return Err(NetError::Marketplace(format!(
                "worker `{worker_id}` is not registered"
            )));
        }
        let metrics = self.ensure_metrics(worker_id);
        metrics.quarantined = false;
        metrics.quarantine_reason = None;
        metrics.consecutive_invalid_outputs = 0;
        metrics.consecutive_timeouts = 0;
        if let Some(worker) = self.workers.get_mut(worker_id)
            && worker.status == WorkerStatus::Quarantined
        {
            worker.status = WorkerStatus::Available;
        }
        Ok(())
    }

    /// Ensure a metrics record exists for `worker_id`.
    pub(crate) fn ensure_metrics(&mut self, worker_id: &str) -> &mut ReputationMetrics {
        self.reputation
            .entry(worker_id.to_owned())
            .or_insert_with(|| ReputationMetrics {
                worker_id: worker_id.to_owned(),
                ..ReputationMetrics::default()
            })
    }

    /// Apply anti-abuse quarantine when a streak threshold is reached.
    pub(crate) fn enforce_quarantine(&mut self, worker_id: &str) {
        let policy = self.reputation_policy.clone();
        let Some(metrics) = self.reputation.get(worker_id) else {
            return;
        };
        let invalid_streak = metrics.consecutive_invalid_outputs;
        let timeout_streak = metrics.consecutive_timeouts;
        let reason = if policy.quarantine_after_invalid_outputs > 0
            && invalid_streak >= policy.quarantine_after_invalid_outputs
        {
            Some(format!(
                "repeated invalid outputs ({invalid_streak}/{})",
                policy.quarantine_after_invalid_outputs
            ))
        } else if policy.quarantine_after_timeouts > 0
            && timeout_streak >= policy.quarantine_after_timeouts
        {
            Some(format!(
                "repeated timeouts ({timeout_streak}/{})",
                policy.quarantine_after_timeouts
            ))
        } else {
            None
        };
        if let Some(reason) = reason {
            if let Some(metrics) = self.reputation.get_mut(worker_id) {
                metrics.quarantined = true;
                metrics.quarantine_reason = Some(reason);
            }
            if let Some(worker) = self.workers.get_mut(worker_id) {
                worker.status = WorkerStatus::Quarantined;
            }
        }
    }
}

#[cfg(feature = "nostr")]
mod nip32 {
    use crate::error::{NetError, NetResult};
    use crate::marketplace::reputation::ReputationMetrics;
    use crate::nostr::event::NostrEvent;
    use crate::nostr::incentives::{KIND_NIP32_LABEL, REPUTATION_NAMESPACE, ReputationRegistry};
    use crate::nostr::keys::NostrKeypair;
    use crate::nostr::relay_pool::RelayTransport;

    /// Build a signed NIP-32 (`kind: 1985`) reputation label carrying detailed metrics.
    pub fn build_reputation_label_event(
        rater_keys: &NostrKeypair,
        worker_pubkey: &str,
        metrics: &ReputationMetrics,
        label: &str,
        score_bps: i32,
        comment: &str,
    ) -> NetResult<NostrEvent> {
        if worker_pubkey.trim().is_empty() {
            return Err(NetError::Marketplace(
                "NIP-32 reputation label requires a worker pubkey".into(),
            ));
        }
        let clamped = score_bps.clamp(-10_000, 10_000);
        let mut tags = vec![
            vec!["L".to_owned(), REPUTATION_NAMESPACE.to_owned()],
            vec![
                "l".to_owned(),
                label.to_owned(),
                REPUTATION_NAMESPACE.to_owned(),
            ],
            vec!["p".to_owned(), worker_pubkey.to_owned()],
            vec!["score".to_owned(), clamped.to_string()],
            vec![
                "metric".to_owned(),
                "chunk_completion_bps".to_owned(),
                metrics.completion_rate_bps().to_string(),
            ],
            vec![
                "metric".to_owned(),
                "verification_accuracy_bps".to_owned(),
                metrics.verification_accuracy_bps().to_string(),
            ],
            vec![
                "metric".to_owned(),
                "latency_sla_bps".to_owned(),
                metrics.latency_sla_bps().to_string(),
            ],
            vec![
                "metric".to_owned(),
                "free_contributions".to_owned(),
                metrics.free_contributions.to_string(),
            ],
        ];
        if metrics.free_contributions > 0 {
            tags.push(vec!["t".to_owned(), "bitos-ai-free-contributor".to_owned()]);
        }
        if metrics.quarantined {
            tags.push(vec!["t".to_owned(), "bitos-ai-quarantined".to_owned()]);
        }
        NostrEvent::new_signed(rater_keys, KIND_NIP32_LABEL, tags, comment)
    }

    impl<T: RelayTransport> ReputationRegistry<T> {
        /// Publish a signed NIP-32 metrics label for `worker_pubkey` to relay subscriptions.
        pub fn publish_metrics_label(
            &self,
            rater_keys: &NostrKeypair,
            worker_pubkey: &str,
            metrics: &ReputationMetrics,
            label: &str,
            score_bps: i32,
            comment: &str,
        ) -> NetResult<NostrEvent> {
            let event = build_reputation_label_event(
                rater_keys,
                worker_pubkey,
                metrics,
                label,
                score_bps,
                comment,
            )?;
            self.publish_event(event)
        }
    }
}

#[cfg(feature = "nostr")]
pub use nip32::build_reputation_label_event;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::marketplace::registry::WorkerRegistry;
    use crate::marketplace::scheduler::MarketplaceScheduler;
    use crate::marketplace::types::{
        JobRequirements, MarketplaceJobRequest, PaymentRail, SERVICE_LLM_INFERENCE, ServicePricing,
        TokenEstimate, WorkerProfile,
    };

    fn worker(worker_id: &str, mode: ServiceMode, latency_ms: f64) -> WorkerProfile {
        WorkerProfile {
            worker_id: worker_id.to_owned(),
            models: vec!["bitos-nano".to_owned()],
            quantizations: vec!["q8".to_owned()],
            vram_mb: 0,
            ram_mb: 8_192,
            compute_score: 100.0,
            latency_ms,
            price_msats_per_1k_tokens: if mode == ServiceMode::Free { 0 } else { 100 },
            payment_rails: vec![PaymentRail::Lightning],
            status: WorkerStatus::Available,
            updated_at_ms: 0,
            reliability_bps: 9_000,
            service_types: vec![SERVICE_LLM_INFERENCE.to_owned()],
            mode,
            pricing: if mode == ServiceMode::Free {
                ServicePricing::free()
            } else {
                ServicePricing::per_1k_tokens(100)
            },
            hardware_class: "cpu-x86".to_owned(),
        }
    }

    fn request() -> MarketplaceJobRequest {
        MarketplaceJobRequest {
            job_id: "job-rep".to_owned(),
            requester_id: "requester".to_owned(),
            requirements: JobRequirements {
                model: "bitos-nano".to_owned(),
                quantization: Some("q8".to_owned()),
                min_vram_mb: 0,
                max_latency_ms: None,
                max_price_msats_per_1k_tokens: None,
                min_compute_score: None,
            },
            tokens: TokenEstimate {
                input_tokens: 1_000,
                max_output_tokens: 100,
            },
            max_budget_msats: 1_000,
            payment_rail: PaymentRail::Lightning,
            max_wait_ms: None,
            created_at_ms: 0,
        }
    }

    #[test]
    fn invalid_outputs_quarantine_worker_and_exclude_from_scheduling() {
        let mut registry = WorkerRegistry::new();
        registry
            .set_reputation_policy(ReputationPolicy {
                latency_sla_ms: 1_000.0,
                quarantine_after_invalid_outputs: 2,
                quarantine_after_timeouts: 3,
            })
            .unwrap();
        registry
            .register(worker("good", ServiceMode::Paid, 100.0))
            .unwrap();
        registry
            .register(worker("bad", ServiceMode::Paid, 100.0))
            .unwrap();

        let first = registry.record_chunk_invalid_output("bad").unwrap();
        assert_eq!(first.invalid_outputs, 1);
        assert!(!first.quarantined);
        assert_eq!(registry.get("bad").unwrap().status, WorkerStatus::Available);
        let second = registry.record_chunk_invalid_output("bad").unwrap();
        assert!(second.quarantined);
        assert_eq!(second.completion_rate_bps(), 0);
        assert_eq!(second.verification_accuracy_bps(), 0);
        assert_eq!(second.consecutive_invalid_outputs, 2);
        assert_eq!(
            registry.get("bad").unwrap().status,
            WorkerStatus::Quarantined
        );
        assert!(registry.is_quarantined("bad"));
        assert_eq!(registry.matching(&request().requirements).len(), 1);

        let scheduler = MarketplaceScheduler::with_default_weights();
        let assignment = scheduler
            .schedule(
                &request(),
                &registry.workers().into_iter().cloned().collect::<Vec<_>>(),
            )
            .unwrap();
        assert_eq!(assignment.worker_id, "good");

        // Lifting quarantine restores availability and clears streaks.
        registry.lift_quarantine("bad").unwrap();
        assert!(!registry.is_quarantined("bad"));
        assert_eq!(registry.get("bad").unwrap().status, WorkerStatus::Available);
        // Preserved reliability is lower than the healthy worker.
        assert!(
            registry.get("bad").unwrap().reliability_bps
                < registry.get("good").unwrap().reliability_bps
        );
    }

    #[test]
    fn chronically_slow_worker_drops_in_scheduler_priority() {
        let mut registry = WorkerRegistry::new();
        registry
            .set_reputation_policy(ReputationPolicy {
                latency_sla_ms: 200.0,
                quarantine_after_invalid_outputs: 3,
                quarantine_after_timeouts: 2,
            })
            .unwrap();
        registry
            .register(worker("fast", ServiceMode::Paid, 100.0))
            .unwrap();
        registry
            .register(worker("slow", ServiceMode::Paid, 150.0))
            .unwrap();

        for _ in 0..4 {
            registry.record_chunk_verified("fast", 100.0).unwrap();
            registry.record_chunk_verified("slow", 900.0).unwrap();
        }
        let slow_metrics = registry.reputation("slow").unwrap().clone();
        assert_eq!(slow_metrics.latency_within_sla, 0);
        assert_eq!(slow_metrics.latency_sla_bps(), 0);
        assert_eq!(slow_metrics.verification_accuracy_bps(), 10_000);
        assert!(
            registry.get("slow").unwrap().latency_ms > registry.get("fast").unwrap().latency_ms
        );
        assert!(
            registry.get("slow").unwrap().reliability_bps
                < registry.get("fast").unwrap().reliability_bps
        );

        let scheduler = MarketplaceScheduler::with_default_weights();
        let profiles: Vec<WorkerProfile> = registry.workers().into_iter().cloned().collect();
        let ranked = scheduler.rank_workers(&request(), &profiles).unwrap();
        assert_eq!(ranked[0].worker_id, "fast");
        let fast_quote = ranked.iter().find(|q| q.worker_id == "fast").unwrap();
        let slow_quote = ranked.iter().find(|q| q.worker_id == "slow").unwrap();
        assert!(fast_quote.composite_score > slow_quote.composite_score);

        // Repeated timeouts quarantine the slow worker as well.
        registry.record_chunk_timeout("slow").unwrap();
        let second = registry.record_chunk_timeout("slow").unwrap();
        assert!(second.quarantined);
        assert_eq!(second.timeouts, 2);
        assert_eq!(
            registry.get("slow").unwrap().status,
            WorkerStatus::Quarantined
        );
        let remaining: Vec<WorkerProfile> = registry.workers().into_iter().cloned().collect();
        let assignment = scheduler.schedule(&request(), &remaining).unwrap();
        assert_eq!(assignment.worker_id, "fast");
    }

    #[cfg(feature = "nostr")]
    #[test]
    fn free_contributors_accumulate_verifiable_nip32_reputation_labels() {
        use crate::marketplace::reputation::build_reputation_label_event;
        use crate::nostr::incentives::{REPUTATION_NAMESPACE, ReputationRegistry};
        use crate::nostr::keys::NostrKeypair;
        use crate::nostr::relay_pool::{InMemoryRelayBus, RelayPool};

        let mut registry = WorkerRegistry::new();
        registry
            .register(worker("free-node", ServiceMode::Free, 120.0))
            .unwrap();
        registry
            .register(worker("paid-node", ServiceMode::Paid, 120.0))
            .unwrap();
        for _ in 0..3 {
            registry.record_chunk_verified("free-node", 150.0).unwrap();
        }
        registry.record_chunk_verified("paid-node", 150.0).unwrap();

        let free_metrics = registry.reputation("free-node").unwrap().clone();
        assert_eq!(free_metrics.chunks_verified, 3);
        assert_eq!(free_metrics.free_contributions, 3);
        assert_eq!(free_metrics.completion_rate_bps(), 10_000);
        assert_eq!(free_metrics.verification_accuracy_bps(), 10_000);
        assert_eq!(free_metrics.latency_sla_bps(), 10_000);
        assert_eq!(
            registry.reputation("paid-node").unwrap().free_contributions,
            0
        );

        let bus = InMemoryRelayBus::new();
        let pool = RelayPool::new(vec!["wss://relay.bitos.local".to_owned()], bus.clone()).unwrap();
        let reputation = ReputationRegistry::new(pool);
        let worker_keys = NostrKeypair::generate_seeded(501);
        let rater_keys = NostrKeypair::generate_seeded(502);
        let worker_pubkey = worker_keys.pubkey_hex();

        let first = reputation
            .publish_metrics_label(
                &rater_keys,
                &worker_pubkey,
                &free_metrics,
                "community-contributor",
                9_500,
                "3 verified free contributions",
            )
            .unwrap();
        assert!(first.verify_id().unwrap());
        assert_eq!(first.kind, 1985);
        assert_eq!(first.first_tag_value("l"), Some("community-contributor"));
        assert_eq!(
            first
                .tags
                .iter()
                .find(|t| t.first().map(String::as_str) == Some("L"))
                .and_then(|t| t.get(1))
                .map(String::as_str),
            Some(REPUTATION_NAMESPACE)
        );
        let metrics_tags: Vec<&str> = first
            .tags
            .iter()
            .filter(|t| t.first().map(String::as_str) == Some("metric"))
            .filter_map(|t| t.get(1).map(String::as_str))
            .collect();
        assert!(metrics_tags.contains(&"free_contributions"));
        assert!(metrics_tags.contains(&"chunk_completion_bps"));
        assert!(metrics_tags.contains(&"verification_accuracy_bps"));
        assert!(metrics_tags.contains(&"latency_sla_bps"));

        // A second contribution label accumulates in the NIP-32 aggregate.
        let second = build_reputation_label_event(
            &rater_keys,
            &worker_pubkey,
            &free_metrics,
            "community-contributor",
            9_000,
            "second label",
        )
        .unwrap();
        reputation.publish_event(second).unwrap();

        let aggregate = reputation.aggregate_reputation().unwrap();
        let summary = aggregate.get(&worker_pubkey).unwrap();
        assert_eq!(summary.total_reviews, 2);
        assert_eq!(summary.positive_reviews, 2);
        assert!(summary.mean_score > 0.9);
    }
}
