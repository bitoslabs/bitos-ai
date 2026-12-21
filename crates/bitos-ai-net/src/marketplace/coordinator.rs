//! Compute Marketplace Coordinator wiring worker registry, budget scheduler, and escrow settlement (T-11.2).

use std::collections::HashMap;

use crate::error::{NetError, NetResult};
use crate::marketplace::escrow::EscrowLedger;
use crate::marketplace::registry::WorkerRegistry;
use crate::marketplace::scheduler::{JobAssignment, MarketplaceScheduler, SchedulingWeights};
use crate::marketplace::swarm::SwarmJob;
use crate::marketplace::types::{
    EscrowEntry, MarketplaceJobRequest, PaymentRail, SettlementRecord, WorkerProfile, WorkerStatus,
};

/// Receipt returned after a job is scheduled and its quoted budget is escrowed.
#[derive(Debug, Clone, PartialEq)]
pub struct JobReceipt {
    pub assignment: JobAssignment,
    pub escrow: EscrowEntry,
}

#[derive(Debug, Clone)]
struct ActiveJob {
    assignment: JobAssignment,
    previous_worker_status: WorkerStatus,
    /// Logical timestamp when the job was submitted.
    #[allow(dead_code)]
    submitted_at_ms: u64,
}

/// Top-level marketplace coordinator: register workers, submit budget-capped jobs,
/// settle escrow on completion, and refund on failure/timeout.
#[derive(Debug, Clone)]
pub struct MarketplaceCoordinator {
    registry: WorkerRegistry,
    scheduler: MarketplaceScheduler,
    escrow: EscrowLedger,
    active_jobs: HashMap<String, ActiveJob>,
    settlement_history: Vec<SettlementRecord>,
    pub(crate) swarm_jobs: HashMap<String, SwarmJob>,
}

impl MarketplaceCoordinator {
    /// Create a coordinator with custom scheduling weights.
    pub fn new(weights: SchedulingWeights) -> NetResult<Self> {
        let scheduler = MarketplaceScheduler::new(weights)?;
        Ok(Self {
            registry: WorkerRegistry::new(),
            scheduler,
            escrow: EscrowLedger::new(),
            active_jobs: HashMap::new(),
            settlement_history: Vec::new(),
            swarm_jobs: HashMap::new(),
        })
    }

    /// Create a coordinator with default scheduling weights and an empty ledger/registry.
    #[must_use]
    pub fn with_defaults() -> Self {
        Self {
            registry: WorkerRegistry::new(),
            scheduler: MarketplaceScheduler::with_default_weights(),
            escrow: EscrowLedger::new(),
            active_jobs: HashMap::new(),
            settlement_history: Vec::new(),
            swarm_jobs: HashMap::new(),
        }
    }

    /// Borrow the worker registry.
    #[must_use]
    pub const fn registry(&self) -> &WorkerRegistry {
        &self.registry
    }

    /// Mutably borrow the worker registry.
    pub fn registry_mut(&mut self) -> &mut WorkerRegistry {
        &mut self.registry
    }

    /// Borrow the job scheduler.
    #[must_use]
    pub const fn scheduler(&self) -> &MarketplaceScheduler {
        &self.scheduler
    }

    /// Borrow the escrow ledger.
    #[must_use]
    pub const fn escrow(&self) -> &EscrowLedger {
        &self.escrow
    }

    /// Mutably borrow the escrow ledger (e.g., for deposits or Nostr proof settlement).
    pub fn escrow_mut(&mut self) -> &mut EscrowLedger {
        &mut self.escrow
    }

    /// Borrow the assignment for an active job.
    #[must_use]
    pub fn assignment(&self, job_id: &str) -> Option<&JobAssignment> {
        self.active_jobs.get(job_id).map(|job| &job.assignment)
    }

    /// All active job assignments sorted deterministically by `job_id`.
    #[must_use]
    pub fn active_assignments(&self) -> Vec<JobAssignment> {
        let mut assignments: Vec<JobAssignment> = self
            .active_jobs
            .values()
            .map(|job| job.assignment.clone())
            .collect();
        assignments.sort_by(|a, b| a.job_id.cmp(&b.job_id));
        assignments
    }

    /// Number of currently active (uncompleted) jobs.
    #[must_use]
    pub fn active_jobs_len(&self) -> usize {
        self.active_jobs.len()
    }

    /// Completed settlement records in completion order.
    #[must_use]
    pub fn settlement_history(&self) -> &[SettlementRecord] {
        &self.settlement_history
    }

    /// Register or update a worker profile.
    pub fn register_worker(&mut self, profile: WorkerProfile) -> NetResult<()> {
        self.registry.register(profile)
    }

    /// Deregister a worker, returning its profile.
    pub fn deregister_worker(&mut self, worker_id: &str) -> NetResult<WorkerProfile> {
        self.registry.deregister(worker_id)
    }

    /// Update a registered worker's status.
    pub fn update_worker_status(
        &mut self,
        worker_id: &str,
        status: WorkerStatus,
        now_ms: u64,
    ) -> NetResult<()> {
        self.registry.update_status(worker_id, status, now_ms)
    }

    /// Record a heartbeat for a registered worker.
    pub fn record_worker_heartbeat(&mut self, worker_id: &str, now_ms: u64) -> NetResult<()> {
        self.registry.record_heartbeat(worker_id, now_ms)
    }

    /// Credit a requester's available balance on `rail`.
    pub fn deposit(
        &mut self,
        owner_id: &str,
        rail: &PaymentRail,
        amount_msats: u64,
    ) -> NetResult<()> {
        self.escrow.deposit(owner_id, rail, amount_msats)
    }

    /// Submit a budget-capped job: schedule the best available worker and lock the quoted cost in escrow.
    pub fn submit_job(
        &mut self,
        request: &MarketplaceJobRequest,
        now_ms: u64,
    ) -> NetResult<JobReceipt> {
        request.validate()?;
        if self.active_jobs.contains_key(&request.job_id)
            || self.escrow.entry(&request.job_id).is_some()
            || self
                .settlement_history
                .iter()
                .any(|record| record.job_id == request.job_id)
        {
            return Err(NetError::Marketplace(format!(
                "job `{}` has already been submitted",
                request.job_id
            )));
        }

        let workers: Vec<WorkerProfile> = self.registry.workers().into_iter().cloned().collect();
        let assignment = self.scheduler.schedule(request, &workers)?;
        let previous_worker_status = self
            .registry
            .get(&assignment.worker_id)
            .map_or(WorkerStatus::Available, |profile| profile.status);

        let escrow = self.escrow.open_escrow(
            &request.job_id,
            &request.requester_id,
            &assignment.worker_id,
            assignment.payment_rail.clone(),
            assignment.quoted_cost_msats,
            now_ms,
        )?;

        // Mark the assigned worker busy so concurrent jobs route to the next best available worker.
        let _ = self
            .registry
            .update_status(&assignment.worker_id, WorkerStatus::Busy, now_ms);
        self.active_jobs.insert(
            request.job_id.clone(),
            ActiveJob {
                assignment: assignment.clone(),
                previous_worker_status,
                submitted_at_ms: now_ms,
            },
        );

        Ok(JobReceipt { assignment, escrow })
    }

    fn restore_worker_after_job(
        &mut self,
        worker_id: &str,
        previous_status: WorkerStatus,
        now_ms: u64,
    ) {
        if self
            .registry
            .get(worker_id)
            .is_some_and(|profile| profile.status == WorkerStatus::Busy)
        {
            let _ = self
                .registry
                .update_status(worker_id, previous_status, now_ms);
        }
    }

    /// Complete an active job: settle escrow, record worker outcome, and emit a settlement record.
    pub fn complete_job(
        &mut self,
        job_id: &str,
        actual_cost_msats: u64,
        actual_latency_ms: f64,
        settlement_ref: &str,
        now_ms: u64,
    ) -> NetResult<SettlementRecord> {
        let active = self
            .active_jobs
            .remove(job_id)
            .ok_or_else(|| NetError::Marketplace(format!("job `{job_id}` is not active")))?;
        let entry =
            match self
                .escrow
                .release_escrow(job_id, actual_cost_msats, settlement_ref, now_ms)
            {
                Ok(entry) => entry,
                Err(err) => {
                    self.active_jobs.insert(job_id.to_owned(), active);
                    return Err(err);
                }
            };

        let worker_id = active.assignment.worker_id.clone();
        self.restore_worker_after_job(&worker_id, active.previous_worker_status, now_ms);
        let _ = self
            .registry
            .record_job_outcome(&worker_id, actual_latency_ms, true);

        let record = SettlementRecord {
            job_id: entry.job_id.clone(),
            requester_id: entry.requester_id.clone(),
            worker_id: entry.worker_id.clone(),
            rail: entry.rail.clone(),
            settled_msats: entry.settled_msats,
            proof_reference: settlement_ref.to_owned(),
            settled_at_ms: now_ms,
        };
        self.settlement_history.push(record.clone());
        Ok(record)
    }

    /// Fail an active job: refund its full escrow and record the outcome on the assigned worker.
    pub fn fail_job(
        &mut self,
        job_id: &str,
        reason: &str,
        actual_latency_ms: Option<f64>,
        now_ms: u64,
    ) -> NetResult<EscrowEntry> {
        let active = self
            .active_jobs
            .remove(job_id)
            .ok_or_else(|| NetError::Marketplace(format!("job `{job_id}` is not active")))?;
        let entry = match self.escrow.refund_escrow(job_id, reason, now_ms) {
            Ok(entry) => entry,
            Err(err) => {
                self.active_jobs.insert(job_id.to_owned(), active);
                return Err(err);
            }
        };

        let worker_id = active.assignment.worker_id.clone();
        self.restore_worker_after_job(&worker_id, active.previous_worker_status, now_ms);
        if let Some(latency_ms) = actual_latency_ms {
            let _ = self
                .registry
                .record_job_outcome(&worker_id, latency_ms, false);
        }
        Ok(entry)
    }

    /// Cancel an active job and refund its escrow.
    pub fn cancel_job(&mut self, job_id: &str, now_ms: u64) -> NetResult<EscrowEntry> {
        self.fail_job(job_id, "cancelled", None, now_ms)
    }

    /// Advance logical time: expire stale workers and refund overdue escrows.
    ///
    /// Returns `(offline_worker_ids, refunded_escrow_entries)`.
    pub fn tick(
        &mut self,
        now_ms: u64,
        heartbeat_timeout_ms: u64,
        escrow_timeout_ms: u64,
    ) -> NetResult<(Vec<String>, Vec<EscrowEntry>)> {
        if heartbeat_timeout_ms == 0 {
            return Err(NetError::Marketplace(
                "heartbeat_timeout_ms must be > 0".into(),
            ));
        }
        if escrow_timeout_ms == 0 {
            return Err(NetError::Marketplace(
                "escrow_timeout_ms must be > 0".into(),
            ));
        }
        let expired_workers = self.registry.expire_stale(now_ms, heartbeat_timeout_ms);
        let refunded = self.escrow.expire_held(now_ms, escrow_timeout_ms)?;
        for entry in &refunded {
            if let Some(active) = self.active_jobs.remove(&entry.job_id) {
                let worker_id = active.assignment.worker_id.clone();
                let previous = active.previous_worker_status;
                self.restore_worker_after_job(&worker_id, previous, now_ms);
            }
        }
        Ok((expired_workers, refunded))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::marketplace::types::{
        EscrowState, JobRequirements, PaymentRail, SERVICE_LLM_INFERENCE, ServiceMode,
        ServicePricing, TokenEstimate, WorkerStatus,
    };

    fn worker(
        worker_id: &str,
        price_msats_per_1k_tokens: u64,
        latency_ms: f64,
        compute_score: f64,
        reliability_bps: u32,
    ) -> WorkerProfile {
        WorkerProfile {
            worker_id: worker_id.to_owned(),
            models: vec!["bitos-nano".to_owned()],
            quantizations: vec!["q8".to_owned()],
            vram_mb: 16_384,
            ram_mb: 32_768,
            compute_score,
            latency_ms,
            price_msats_per_1k_tokens,
            payment_rails: vec![PaymentRail::Lightning],
            status: WorkerStatus::Available,
            updated_at_ms: 0,
            reliability_bps,
            service_types: vec![SERVICE_LLM_INFERENCE.to_owned()],
            mode: ServiceMode::Paid,
            pricing: ServicePricing::per_1k_tokens(price_msats_per_1k_tokens),
            hardware_class: "cpu-x86".to_owned(),
        }
    }

    fn sample_workers() -> Vec<WorkerProfile> {
        vec![
            worker("worker-fast-expensive", 200, 80.0, 80.0, 9_000),
            worker("worker-balanced", 100, 200.0, 60.0, 9_500),
            worker("worker-cheap-slow", 40, 900.0, 30.0, 8_000),
        ]
    }

    fn job_request(
        job_id: &str,
        requester: &str,
        max_budget_msats: u64,
        input_tokens: usize,
        max_output_tokens: usize,
    ) -> MarketplaceJobRequest {
        MarketplaceJobRequest {
            job_id: job_id.to_owned(),
            requester_id: requester.to_owned(),
            requirements: JobRequirements {
                model: "bitos-nano".to_owned(),
                quantization: Some("q8".to_owned()),
                min_vram_mb: 8_192,
                max_latency_ms: Some(1_000),
                max_price_msats_per_1k_tokens: Some(250),
                min_compute_score: Some(20.0),
            },
            tokens: TokenEstimate {
                input_tokens,
                max_output_tokens,
            },
            max_budget_msats,
            payment_rail: PaymentRail::Lightning,
            max_wait_ms: Some(5_000),
            created_at_ms: 1_000,
        }
    }

    #[test]
    fn coordinator_routes_job_to_best_worker_and_settles_escrow() {
        let mut coordinator = MarketplaceCoordinator::with_defaults();
        for profile in sample_workers() {
            coordinator.register_worker(profile).unwrap();
        }
        coordinator
            .deposit("requester", &PaymentRail::Lightning, 10_000)
            .unwrap();

        // 2,000 billable tokens; budget 1,000 msats -> balanced worker wins composite score.
        let request = job_request("job-1", "requester", 1_000, 1_000, 1_000);
        let receipt = coordinator.submit_job(&request, 1_000).unwrap();
        assert_eq!(receipt.assignment.worker_id, "worker-balanced");
        assert_eq!(receipt.assignment.quoted_cost_msats, 200);
        assert_eq!(receipt.assignment.alternatives.len(), 2);
        assert!(
            receipt
                .assignment
                .alternatives
                .iter()
                .all(|q| q.worker_id != "worker-balanced")
        );

        assert_eq!(receipt.escrow.state, EscrowState::Held);
        assert_eq!(receipt.escrow.locked_msats, 200);
        assert_eq!(
            coordinator
                .escrow()
                .available_msats("requester", &PaymentRail::Lightning),
            9_800
        );
        assert_eq!(
            coordinator
                .escrow()
                .locked_msats("requester", &PaymentRail::Lightning),
            200
        );
        assert_eq!(
            coordinator
                .registry()
                .get("worker-balanced")
                .unwrap()
                .status,
            WorkerStatus::Busy
        );
        assert_eq!(coordinator.active_jobs_len(), 1);
        assert_eq!(
            coordinator.assignment("job-1").unwrap().worker_id,
            "worker-balanced"
        );

        // Concurrent second job skips the now-busy balanced worker and picks fast-expensive.
        let request2 = job_request("job-2", "requester", 1_000, 1_000, 1_000);
        let receipt2 = coordinator.submit_job(&request2, 1_100).unwrap();
        assert_eq!(receipt2.assignment.worker_id, "worker-fast-expensive");
        assert_eq!(receipt2.assignment.quoted_cost_msats, 400);

        // Complete job-1 with settlement proof; worker receives payment, remainder refunded.
        let settlement = coordinator
            .complete_job("job-1", 200, 190.0, "zap-receipt-event", 1_500)
            .unwrap();
        assert_eq!(settlement.settled_msats, 200);
        assert_eq!(settlement.proof_reference, "zap-receipt-event");
        assert_eq!(coordinator.settlement_history().len(), 1);
        assert_eq!(
            coordinator.escrow().entry("job-1").unwrap().state,
            EscrowState::Released
        );
        assert_eq!(
            coordinator
                .escrow()
                .available_msats("worker-balanced", &PaymentRail::Lightning),
            200
        );
        assert_eq!(
            coordinator
                .registry()
                .get("worker-balanced")
                .unwrap()
                .status,
            WorkerStatus::Available
        );
        let updated = coordinator.registry().get("worker-balanced").unwrap();
        assert_eq!(updated.reliability_bps, 9_700);
        assert!((updated.latency_ms - 197.0).abs() < 1e-3);

        // Fail job-2 -> full escrow refund and worker outcome recorded.
        let refunded = coordinator
            .fail_job("job-2", "worker timeout", Some(500.0), 1_600)
            .unwrap();
        assert_eq!(refunded.state, EscrowState::Refunded);
        assert_eq!(refunded.settled_msats, 0);
        assert_eq!(
            coordinator
                .escrow()
                .available_msats("requester", &PaymentRail::Lightning),
            9_800
        );
        assert_eq!(
            coordinator
                .escrow()
                .locked_msats("requester", &PaymentRail::Lightning),
            0
        );
        assert_eq!(coordinator.active_jobs_len(), 0);
        let failed_worker = coordinator.registry().get("worker-fast-expensive").unwrap();
        assert_eq!(failed_worker.status, WorkerStatus::Available);
        assert_eq!(failed_worker.reliability_bps, 8_500);
    }

    #[test]
    fn coordinator_enforces_budget_escrow_funds_and_unique_job_ids() {
        let mut coordinator = MarketplaceCoordinator::with_defaults();
        coordinator
            .register_worker(worker("worker-a", 100, 150.0, 50.0, 9_000))
            .unwrap();

        // Budget below cheapest worker cost (2,000 tokens * 100 / 1,000 = 200 msats).
        coordinator
            .deposit("requester", &PaymentRail::Lightning, 10_000)
            .unwrap();
        let over_budget = job_request("job-budget", "requester", 150, 1_000, 1_000);
        let err = coordinator.submit_job(&over_budget, 1_000).unwrap_err();
        assert!(err.to_string().contains("budget"), "{err}");
        assert_eq!(coordinator.active_jobs_len(), 0);
        assert!(coordinator.escrow().entry("job-budget").is_none());
        assert_eq!(
            coordinator.registry().get("worker-a").unwrap().status,
            WorkerStatus::Available
        );

        // Budget OK but requester has insufficient escrow balance.
        let mut poor = MarketplaceCoordinator::with_defaults();
        poor.register_worker(worker("worker-a", 100, 150.0, 50.0, 9_000))
            .unwrap();
        poor.deposit("poor", &PaymentRail::Lightning, 150).unwrap();
        let request = job_request("job-poor", "poor", 1_000, 1_000, 1_000);
        assert!(poor.submit_job(&request, 1_000).is_err());
        assert_eq!(poor.active_jobs_len(), 0);
        assert!(poor.escrow().entry("job-poor").is_none());
        assert_eq!(
            poor.registry().get("worker-a").unwrap().status,
            WorkerStatus::Available
        );

        // Duplicate job id rejected while active.
        let request = job_request("job-ok", "requester", 1_000, 1_000, 1_000);
        coordinator.submit_job(&request, 1_000).unwrap();
        assert!(coordinator.submit_job(&request, 1_100).is_err());

        // Unknown job completion / failure errors.
        assert!(
            coordinator
                .complete_job("missing", 1, 1.0, "ref", 1)
                .is_err()
        );
        assert!(coordinator.fail_job("missing", "reason", None, 1).is_err());

        // No eligible worker at all.
        let mut empty = MarketplaceCoordinator::with_defaults();
        empty
            .deposit("requester", &PaymentRail::Lightning, 10_000)
            .unwrap();
        assert!(
            empty
                .submit_job(&job_request("job-none", "requester", 10_000, 100, 100), 1)
                .is_err()
        );
    }

    #[test]
    fn active_assignments_are_sorted_by_job_id() {
        let mut coordinator = MarketplaceCoordinator::with_defaults();
        coordinator
            .register_worker(worker("worker-a", 100, 150.0, 50.0, 9_000))
            .unwrap();
        coordinator
            .register_worker(worker("worker-b", 100, 150.0, 50.0, 9_000))
            .unwrap();
        coordinator
            .deposit("requester", &PaymentRail::Lightning, 10_000)
            .unwrap();

        coordinator
            .submit_job(&job_request("job-z", "requester", 1_000, 1_000, 1_000), 0)
            .unwrap();
        coordinator
            .submit_job(&job_request("job-a", "requester", 1_000, 1_000, 1_000), 0)
            .unwrap();

        let ids: Vec<String> = coordinator
            .active_assignments()
            .into_iter()
            .map(|assignment| assignment.job_id)
            .collect();
        assert_eq!(ids, vec!["job-a".to_owned(), "job-z".to_owned()]);

        let settlement = coordinator
            .complete_job("job-a", 200, 100.0, "ref", 1)
            .unwrap();
        assert_eq!(settlement.job_id, "job-a");
        let remaining = coordinator.active_assignments();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].job_id, "job-z");
    }

    #[test]
    fn coordinator_tick_expires_stale_workers_and_refunds_overdue_escrows() {
        let mut coordinator = MarketplaceCoordinator::with_defaults();
        coordinator
            .register_worker(worker("worker-stale", 100, 150.0, 50.0, 9_000))
            .unwrap();
        coordinator
            .deposit("requester", &PaymentRail::Lightning, 1_000)
            .unwrap();

        let receipt = coordinator
            .submit_job(
                &job_request("job-tick", "requester", 1_000, 1_000, 1_000),
                0,
            )
            .unwrap();
        assert_eq!(receipt.escrow.state, EscrowState::Held);

        // Nothing expires before timeouts.
        let (expired, refunded) = coordinator.tick(500, 1_000, 2_000).unwrap();
        assert_eq!(expired.len(), 0);
        assert_eq!(refunded.len(), 0);

        // Worker heartbeat timeout (silence 1,500 > 1,000) marks it offline; escrow not overdue yet.
        let (expired, refunded) = coordinator.tick(1_500, 1_000, 2_000).unwrap();
        assert_eq!(expired, vec!["worker-stale".to_owned()]);
        assert_eq!(refunded.len(), 0);
        assert_eq!(
            coordinator.registry().get("worker-stale").unwrap().status,
            WorkerStatus::Offline
        );

        // Escrow timeout (age 2,500 > 2,000) refunds the active job without reviving offline worker.
        let (_, refunded) = coordinator.tick(2_500, 1_000, 2_000).unwrap();
        assert_eq!(refunded.len(), 1);
        assert_eq!(refunded[0].job_id, "job-tick");
        assert_eq!(refunded[0].state, EscrowState::Refunded);
        assert_eq!(coordinator.active_jobs_len(), 0);
        assert_eq!(
            coordinator
                .escrow()
                .available_msats("requester", &PaymentRail::Lightning),
            1_000
        );
        assert_eq!(
            coordinator
                .escrow()
                .locked_msats("requester", &PaymentRail::Lightning),
            0
        );
        assert_eq!(
            coordinator.registry().get("worker-stale").unwrap().status,
            WorkerStatus::Offline
        );

        // Zero timeout rejected.
        assert!(coordinator.tick(3_000, 0, 2_000).is_err());
    }
}
