//! In-memory compute worker registry with capability matching and liveness tracking (T-11.2).

use std::collections::HashMap;

use crate::error::{NetError, NetResult};
use crate::marketplace::reputation::{ReputationMetrics, ReputationPolicy};
use crate::marketplace::types::{JobRequirements, ServiceMode, WorkerProfile, WorkerStatus};

/// Weight applied to the previous latency estimate in the EMA update.
const LATENCY_EMA_OLD_WEIGHT: f64 = 0.7;
/// Weight applied to the newly observed latency in the EMA update.
const LATENCY_EMA_NEW_WEIGHT: f64 = 0.3;
/// Reliability gain in basis points for a successful job.
const RELIABILITY_SUCCESS_GAIN_BPS: u32 = 200;
/// Reliability loss in basis points for a failed job.
const RELIABILITY_FAILURE_LOSS_BPS: u32 = 500;
/// Maximum reliability score in basis points (100%).
const RELIABILITY_MAX_BPS: u32 = 10_000;

/// Registry of compute marketplace workers keyed by `worker_id`.
#[derive(Debug, Clone, Default)]
pub struct WorkerRegistry {
    pub(crate) workers: HashMap<String, WorkerProfile>,
    pub(crate) reputation_policy: ReputationPolicy,
    pub(crate) reputation: HashMap<String, ReputationMetrics>,
}

impl WorkerRegistry {
    /// Create an empty worker registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Validate `profile` and insert or replace it by `worker_id` (upsert).
    pub fn register(&mut self, mut profile: WorkerProfile) -> NetResult<()> {
        profile.normalize_legacy();
        profile.validate()?;
        if self
            .reputation
            .get(&profile.worker_id)
            .is_some_and(|metrics| metrics.quarantined)
        {
            profile.status = WorkerStatus::Quarantined;
        }
        let worker_id = profile.worker_id.clone();
        self.workers.insert(worker_id.clone(), profile);
        self.ensure_metrics(&worker_id);
        Ok(())
    }

    /// Remove a registered worker, returning its profile.
    ///
    /// Returns an error if `worker_id` is not registered.
    pub fn deregister(&mut self, worker_id: &str) -> NetResult<WorkerProfile> {
        let removed = self.workers.remove(worker_id).ok_or_else(|| {
            NetError::Marketplace(format!("worker `{worker_id}` is not registered"))
        })?;
        self.reputation.remove(worker_id);
        Ok(removed)
    }

    /// Update a registered worker's status and `updated_at_ms = now_ms`.
    ///
    /// Returns an error if `worker_id` is not registered.
    pub fn update_status(
        &mut self,
        worker_id: &str,
        status: WorkerStatus,
        now_ms: u64,
    ) -> NetResult<()> {
        let profile = self.workers.get_mut(worker_id).ok_or_else(|| {
            NetError::Marketplace(format!("worker `{worker_id}` is not registered"))
        })?;
        profile.status = status;
        profile.updated_at_ms = now_ms;
        Ok(())
    }

    /// Record a heartbeat from a registered worker by setting `updated_at_ms = now_ms`.
    ///
    /// Does not change the worker's status. Returns an error if `worker_id` is not registered.
    pub fn record_heartbeat(&mut self, worker_id: &str, now_ms: u64) -> NetResult<()> {
        let profile = self.workers.get_mut(worker_id).ok_or_else(|| {
            NetError::Marketplace(format!("worker `{worker_id}` is not registered"))
        })?;
        profile.updated_at_ms = now_ms;
        Ok(())
    }

    /// Update latency and reliability from a completed job outcome.
    ///
    /// Requires finite `latency_ms >= 0`. Latency uses an EMA
    /// (`new = 0.7 * old + 0.3 * observed`). Reliability gains 200 bps on success
    /// (capped at 10_000) or loses 500 bps on failure (floored at 0).
    /// Returns an error if `latency_ms` is invalid or `worker_id` is not registered.
    pub fn record_job_outcome(
        &mut self,
        worker_id: &str,
        latency_ms: f64,
        success: bool,
    ) -> NetResult<()> {
        if !latency_ms.is_finite() || latency_ms < 0.0 {
            return Err(NetError::Marketplace(format!(
                "worker `{worker_id}` observed latency_ms must be finite and >= 0, got {latency_ms}"
            )));
        }
        let profile = self.workers.get_mut(worker_id).ok_or_else(|| {
            NetError::Marketplace(format!("worker `{worker_id}` is not registered"))
        })?;
        profile.latency_ms =
            LATENCY_EMA_OLD_WEIGHT * profile.latency_ms + LATENCY_EMA_NEW_WEIGHT * latency_ms;
        profile.reliability_bps = if success {
            profile
                .reliability_bps
                .saturating_add(RELIABILITY_SUCCESS_GAIN_BPS)
                .min(RELIABILITY_MAX_BPS)
        } else {
            profile
                .reliability_bps
                .saturating_sub(RELIABILITY_FAILURE_LOSS_BPS)
        };
        let free_mode = profile.mode == ServiceMode::Free;
        let sla_ms = self.reputation_policy.latency_sla_ms;
        let metrics = self.ensure_metrics(worker_id);
        metrics.chunks_attempted = metrics.chunks_attempted.saturating_add(1);
        if success {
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
        } else {
            metrics.timeouts = metrics.timeouts.saturating_add(1);
            metrics.consecutive_timeouts = metrics.consecutive_timeouts.saturating_add(1);
            metrics.consecutive_invalid_outputs = 0;
        }
        self.enforce_quarantine(worker_id);
        Ok(())
    }

    /// Look up a registered worker by ID.
    #[must_use]
    pub fn get(&self, worker_id: &str) -> Option<&WorkerProfile> {
        self.workers.get(worker_id)
    }

    /// Look up a registered worker by ID for mutation.
    #[must_use]
    pub fn get_mut(&mut self, worker_id: &str) -> Option<&mut WorkerProfile> {
        self.workers.get_mut(worker_id)
    }

    /// Number of registered workers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.workers.len()
    }

    /// Returns `true` when no workers are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.workers.is_empty()
    }

    /// All registered workers sorted deterministically by `worker_id`.
    #[must_use]
    pub fn workers(&self) -> Vec<&WorkerProfile> {
        let mut workers: Vec<&WorkerProfile> = self.workers.values().collect();
        workers.sort_by(|a, b| a.worker_id.cmp(&b.worker_id));
        workers
    }

    /// Available workers satisfying `requirements`, sorted by `worker_id`.
    ///
    /// A worker must have `status == WorkerStatus::Available` and satisfy
    /// [`WorkerProfile::matches`].
    #[must_use]
    pub fn matching(&self, requirements: &JobRequirements) -> Vec<&WorkerProfile> {
        let mut workers: Vec<&WorkerProfile> = self
            .workers
            .values()
            .filter(|profile| profile.is_available() && profile.matches(requirements))
            .collect();
        workers.sort_by(|a, b| a.worker_id.cmp(&b.worker_id));
        workers
    }

    /// Mark workers whose silence exceeds `timeout_ms` as [`WorkerStatus::Offline`].
    ///
    /// A worker is stale when `now_ms.saturating_sub(updated_at_ms) > timeout_ms`.
    /// Returns the sorted worker IDs that transitioned to `Offline` (workers already
    /// `Offline` are not reported). A `timeout_ms` of `0` disables expiry and returns
    /// an empty list without modifying any worker.
    #[must_use]
    pub fn expire_stale(&mut self, now_ms: u64, timeout_ms: u64) -> Vec<String> {
        if timeout_ms == 0 {
            return Vec::new();
        }
        let mut expired: Vec<String> = self
            .workers
            .values()
            .filter(|profile| {
                !matches!(
                    profile.status,
                    WorkerStatus::Offline | WorkerStatus::Quarantined
                ) && now_ms.saturating_sub(profile.updated_at_ms) > timeout_ms
            })
            .map(|profile| profile.worker_id.clone())
            .collect();
        expired.sort();
        for worker_id in &expired {
            if let Some(profile) = self.workers.get_mut(worker_id) {
                profile.status = WorkerStatus::Offline;
            }
        }
        expired
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::marketplace::types::{
        PaymentRail, SERVICE_LLM_INFERENCE, ServiceMode, ServicePricing,
    };

    fn sample_profile(worker_id: &str) -> WorkerProfile {
        WorkerProfile {
            worker_id: worker_id.to_string(),
            models: vec!["bitos-mini".to_string()],
            quantizations: vec!["q8".to_string()],
            vram_mb: 8_192,
            ram_mb: 16_384,
            compute_score: 100.0,
            latency_ms: 100.0,
            price_msats_per_1k_tokens: 1_000,
            payment_rails: vec![PaymentRail::Lightning],
            status: WorkerStatus::Available,
            updated_at_ms: 1_000,
            reliability_bps: 5_000,
            service_types: vec![SERVICE_LLM_INFERENCE.to_owned()],
            mode: ServiceMode::Paid,
            pricing: ServicePricing::per_1k_tokens(1_000),
            hardware_class: "cpu-x86".to_owned(),
        }
    }

    fn requirements() -> JobRequirements {
        JobRequirements {
            model: "bitos-mini".to_string(),
            quantization: None,
            min_vram_mb: 0,
            max_latency_ms: None,
            max_price_msats_per_1k_tokens: None,
            min_compute_score: None,
        }
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn register_upsert_and_deregister() {
        let mut registry = WorkerRegistry::new();
        assert!(registry.is_empty());

        let mut profile = sample_profile("worker-b");
        assert!(registry.register(profile.clone()).is_ok());
        assert_eq!(registry.len(), 1);
        assert!(!registry.is_empty());

        // Upsert by worker_id replaces the stored profile.
        profile.status = WorkerStatus::Busy;
        profile.vram_mb = 12_288;
        assert!(registry.register(profile.clone()).is_ok());
        assert_eq!(registry.len(), 1);
        assert_eq!(
            registry.get("worker-b").map(|p| (p.status, p.vram_mb)),
            Some((WorkerStatus::Busy, 12_288))
        );

        let removed = registry.deregister("worker-b");
        assert!(removed.is_ok());
        assert!(
            removed
                .map(|p| p.worker_id)
                .is_ok_and(|id| id == "worker-b")
        );
        assert!(registry.get("worker-b").is_none());
        assert!(registry.deregister("worker-b").is_err());
    }

    #[test]
    fn register_rejects_invalid_profile() {
        let mut registry = WorkerRegistry::new();
        let mut invalid = sample_profile("bad");
        invalid.models.clear();
        assert!(registry.register(invalid).is_err());
        assert!(registry.is_empty());

        let mut empty_id = sample_profile("empty");
        empty_id.worker_id = "  ".to_string();
        assert!(registry.register(empty_id).is_err());

        let mut invalid_rail = sample_profile("rail");
        invalid_rail.payment_rails = vec![PaymentRail::Cashu {
            mint_url: String::new(),
        }];
        assert!(registry.register(invalid_rail).is_err());
    }

    #[test]
    fn update_status_requires_registered_worker() {
        let mut registry = WorkerRegistry::new();
        assert!(
            registry
                .update_status("missing", WorkerStatus::Busy, 2_000)
                .is_err()
        );

        let profile = sample_profile("worker-a");
        assert!(registry.register(profile).is_ok());
        assert!(
            registry
                .update_status("worker-a", WorkerStatus::Busy, 2_000)
                .is_ok()
        );
        let stored = registry.get("worker-a");
        assert_eq!(stored.map(|p| p.status), Some(WorkerStatus::Busy));
        assert_eq!(stored.map(|p| p.updated_at_ms), Some(2_000));
    }

    #[test]
    fn workers_and_matching_are_sorted() {
        let mut registry = WorkerRegistry::new();
        for id in ["worker-c", "worker-a", "worker-b"] {
            assert!(registry.register(sample_profile(id)).is_ok());
        }
        let ids: Vec<&str> = registry
            .workers()
            .iter()
            .map(|p| p.worker_id.as_str())
            .collect();
        assert_eq!(ids, vec!["worker-a", "worker-b", "worker-c"]);

        let matching_ids: Vec<&str> = registry
            .matching(&requirements())
            .iter()
            .map(|p| p.worker_id.as_str())
            .collect();
        assert_eq!(matching_ids, vec!["worker-a", "worker-b", "worker-c"]);
    }

    fn assert_matching(registry: &WorkerRegistry, req: &JobRequirements, expected: &[&str]) {
        let actual: Vec<String> = registry
            .matching(req)
            .iter()
            .map(|p| p.worker_id.clone())
            .collect();
        let expected: Vec<String> = expected.iter().map(|s| (*s).to_string()).collect();
        assert_eq!(actual, expected);
    }

    #[test]
    fn matching_filters_by_capability_and_sla() {
        let mut registry = WorkerRegistry::new();

        let mut worker_a = sample_profile("a");
        worker_a.models = vec!["bitos-mini".into(), "bitos-large".into()];
        worker_a.quantizations = vec!["q8".into(), "q4".into()];
        worker_a.vram_mb = 16_384;
        worker_a.latency_ms = 80.0;
        worker_a.price_msats_per_1k_tokens = 500;
        worker_a.compute_score = 200.0;

        let mut worker_b = sample_profile("b");
        worker_b.models = vec!["other-model".into()];

        let mut worker_c = sample_profile("c");
        worker_c.quantizations = vec!["q4".into()];

        let mut worker_d = sample_profile("d");
        worker_d.vram_mb = 4_096;

        let mut worker_e = sample_profile("e");
        worker_e.latency_ms = 500.0;

        let mut worker_f = sample_profile("f");
        worker_f.price_msats_per_1k_tokens = 5_000;

        let mut worker_g = sample_profile("g");
        worker_g.compute_score = 50.0;

        let mut worker_h = sample_profile("h");
        worker_h.status = WorkerStatus::Busy;

        for profile in [
            worker_a, worker_b, worker_c, worker_d, worker_e, worker_f, worker_g, worker_h,
        ] {
            assert!(registry.register(profile).is_ok());
        }

        // Unconstrained model match returns all Available workers with that model
        // ("b" serves a different model, "h" is Busy).
        assert_matching(&registry, &requirements(), &["a", "c", "d", "e", "f", "g"]);

        // Model filter.
        let mut req = requirements();
        req.model = "other-model".to_string();
        assert_matching(&registry, &req, &["b"]);

        // Quantization filter excludes workers without it.
        let mut req = requirements();
        req.quantization = Some("q4".to_string());
        assert_matching(&registry, &req, &["a", "c"]);

        // min_vram.
        let mut req = requirements();
        req.min_vram_mb = 16_384;
        assert_matching(&registry, &req, &["a"]);

        // max_latency.
        let mut req = requirements();
        req.max_latency_ms = Some(100);
        assert_matching(&registry, &req, &["a", "c", "d", "f", "g"]);

        // max_price.
        let mut req = requirements();
        req.max_price_msats_per_1k_tokens = Some(1_000);
        assert_matching(&registry, &req, &["a", "c", "d", "e", "g"]);

        // min_compute_score.
        let mut req = requirements();
        req.min_compute_score = Some(150.0);
        assert_matching(&registry, &req, &["a"]);

        // Combined constraints leave only "a".
        let req = JobRequirements {
            model: "bitos-mini".to_string(),
            quantization: Some("q8".to_string()),
            min_vram_mb: 16_384,
            max_latency_ms: Some(100),
            max_price_msats_per_1k_tokens: Some(1_000),
            min_compute_score: Some(150.0),
        };
        assert_matching(&registry, &req, &["a"]);

        // Availability is enforced independently of `WorkerProfile::matches`.
        assert!(
            registry
                .matching(&requirements())
                .iter()
                .all(|p| p.is_available())
        );
    }

    #[test]
    fn record_heartbeat_updates_timestamp_without_status_change() {
        let mut registry = WorkerRegistry::new();
        let mut profile = sample_profile("worker-a");
        profile.status = WorkerStatus::Busy;
        assert!(registry.register(profile).is_ok());

        assert!(registry.record_heartbeat("worker-a", 5_000).is_ok());
        let stored = registry.get("worker-a");
        assert_eq!(stored.map(|p| p.updated_at_ms), Some(5_000));
        assert_eq!(stored.map(|p| p.status), Some(WorkerStatus::Busy));

        assert!(registry.record_heartbeat("missing", 5_000).is_err());
    }

    #[test]
    fn expire_stale_marks_only_stale_non_offline_and_sorts() {
        let mut registry = WorkerRegistry::new();

        let mut fresh = sample_profile("fresh");
        fresh.updated_at_ms = 9_500;
        let mut stale_b = sample_profile("stale-b");
        stale_b.updated_at_ms = 1_000;
        let mut stale_a = sample_profile("stale-a");
        stale_a.updated_at_ms = 1_000;
        let mut already_offline = sample_profile("offline");
        already_offline.updated_at_ms = 1_000;
        already_offline.status = WorkerStatus::Offline;
        let mut busy_stale = sample_profile("busy-stale");
        busy_stale.updated_at_ms = 1_000;
        busy_stale.status = WorkerStatus::Busy;

        for profile in [fresh, stale_b, stale_a, already_offline, busy_stale] {
            assert!(registry.register(profile).is_ok());
        }

        // timeout_ms = 0 disables expiry.
        assert_eq!(registry.expire_stale(10_000, 0), Vec::<String>::new());
        assert_eq!(
            registry.get("stale-a").map(|p| p.status),
            Some(WorkerStatus::Available)
        );

        // timeout_ms = 5_000: 10_000 - 1_000 = 9_000 > 5_000 is stale.
        let expired = registry.expire_stale(10_000, 5_000);
        assert_eq!(
            expired,
            vec![
                "busy-stale".to_string(),
                "stale-a".to_string(),
                "stale-b".to_string()
            ]
        );
        for id in ["busy-stale", "stale-a", "stale-b", "offline"] {
            assert_eq!(
                registry.get(id).map(|p| p.status),
                Some(WorkerStatus::Offline)
            );
        }
        assert_eq!(
            registry.get("fresh").map(|p| p.status),
            Some(WorkerStatus::Available)
        );

        // Already-offline workers are not re-reported.
        assert_eq!(registry.expire_stale(10_000, 5_000), Vec::<String>::new());

        // Boundary: silence == timeout is not stale (`>` comparison).
        assert!(registry.record_heartbeat("fresh", 10_000).is_ok());
        assert_eq!(registry.expire_stale(15_000, 5_000), Vec::<String>::new());
        assert_eq!(
            registry.get("fresh").map(|p| p.status),
            Some(WorkerStatus::Available)
        );
    }

    #[test]
    fn record_job_outcome_updates_ema_latency_and_reliability() {
        let mut registry = WorkerRegistry::new();
        let mut profile = sample_profile("worker-a");
        profile.latency_ms = 100.0;
        profile.reliability_bps = 5_000;
        assert!(registry.register(profile).is_ok());

        assert!(registry.record_job_outcome("worker-a", 200.0, true).is_ok());
        let stored = registry.get("worker-a");
        assert!(stored.is_some());
        if let Some(stored) = stored {
            assert_close(stored.latency_ms, 0.7 * 100.0 + 0.3 * 200.0);
            assert_eq!(stored.reliability_bps, 5_200);
        }

        // Failure reduces reliability and latency EMA continues.
        assert!(
            registry
                .record_job_outcome("worker-a", 300.0, false)
                .is_ok()
        );
        if let Some(stored) = registry.get("worker-a") {
            let expected = 0.7 * 130.0 + 0.3 * 300.0;
            assert_close(stored.latency_ms, expected);
            assert_eq!(stored.reliability_bps, 4_700);
        }

        // Clamping at upper bound.
        let mut capped = sample_profile("capped");
        capped.reliability_bps = 9_900;
        assert!(registry.register(capped).is_ok());
        assert!(registry.record_job_outcome("capped", 10.0, true).is_ok());
        assert_eq!(
            registry.get("capped").map(|p| p.reliability_bps),
            Some(10_000)
        );

        // Clamping at lower bound.
        let mut floored = sample_profile("floored");
        floored.reliability_bps = 300;
        assert!(registry.register(floored).is_ok());
        assert!(registry.record_job_outcome("floored", 10.0, false).is_ok());
        assert_eq!(registry.get("floored").map(|p| p.reliability_bps), Some(0));
    }

    #[test]
    fn record_job_outcome_rejects_invalid_latency_and_unknown_worker() {
        let mut registry = WorkerRegistry::new();
        assert!(registry.register(sample_profile("worker-a")).is_ok());

        assert!(registry.record_job_outcome("worker-a", -1.0, true).is_err());
        assert!(
            registry
                .record_job_outcome("worker-a", f64::NAN, true)
                .is_err()
        );
        assert!(
            registry
                .record_job_outcome("worker-a", f64::INFINITY, true)
                .is_err()
        );
        assert!(registry.record_job_outcome("missing", 50.0, true).is_err());

        // Rejected updates leave the profile untouched.
        let stored = registry.get("worker-a");
        assert_eq!(stored.map(|p| p.latency_ms), Some(100.0));
        assert_eq!(stored.map(|p| p.reliability_bps), Some(5_000));
    }

    #[test]
    fn get_mut_allows_direct_mutation() {
        let mut registry = WorkerRegistry::new();
        assert!(registry.register(sample_profile("worker-a")).is_ok());
        if let Some(profile) = registry.get_mut("worker-a") {
            profile.vram_mb = 24_576;
        }
        assert_eq!(registry.get("worker-a").map(|p| p.vram_mb), Some(24_576));
        assert!(registry.get_mut("missing").is_none());
    }
}
