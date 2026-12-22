//! Budget-aware latency/price scheduler for compute marketplace jobs (T-11.2).

use super::types::{MarketplaceJobRequest, PaymentRail, WorkerProfile};
use crate::error::{NetError, NetResult};

/// Relative weights used to score feasible marketplace workers.
///
/// Higher is better for a worker's composite score; weights do not need to sum to 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchedulingWeights {
    /// Weight for total estimated job cost (cheaper is better).
    pub price: f64,
    /// Weight for worker latency (lower is better).
    pub latency: f64,
    /// Weight for compute benchmark score (higher is better).
    pub compute: f64,
    /// Weight for worker reliability/reputation (higher is better).
    pub reliability: f64,
}

impl Default for SchedulingWeights {
    fn default() -> Self {
        Self {
            price: 0.45,
            latency: 0.30,
            compute: 0.15,
            reliability: 0.10,
        }
    }
}

impl SchedulingWeights {
    /// Validate that all weights are finite and non-negative and the total sum is positive.
    pub fn validate(&self) -> NetResult<()> {
        let components = [
            ("price", self.price),
            ("latency", self.latency),
            ("compute", self.compute),
            ("reliability", self.reliability),
        ];
        for (name, value) in components {
            if !value.is_finite() {
                return Err(NetError::Marketplace(format!(
                    "scheduling weight `{name}` must be finite, got {value}"
                )));
            }
            if value < 0.0 {
                return Err(NetError::Marketplace(format!(
                    "scheduling weight `{name}` must be >= 0, got {value}"
                )));
            }
        }
        let total = self.price + self.latency + self.compute + self.reliability;
        if !total.is_finite() || total <= 0.0 {
            return Err(NetError::Marketplace(format!(
                "scheduling weights must have a finite total sum > 0, got {total}"
            )));
        }
        Ok(())
    }
}

/// Ranked quote for one feasible worker.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "nostr", derive(serde::Serialize, serde::Deserialize))]
pub struct WorkerQuote {
    /// Worker identifier.
    pub worker_id: String,
    /// Estimated total job cost in millisatoshis.
    pub estimated_cost_msats: u64,
    /// Worker mean latency in milliseconds.
    pub estimated_latency_ms: f64,
    /// Normalized composite score in `0.0..=1.0` (higher is better).
    pub composite_score: f64,
}

/// Result of routing a job request to the best feasible worker.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "nostr", derive(serde::Serialize, serde::Deserialize))]
pub struct JobAssignment {
    /// Job identifier.
    pub job_id: String,
    /// Selected worker identifier.
    pub worker_id: String,
    /// Quoted total cost in millisatoshis.
    pub quoted_cost_msats: u64,
    /// Payment rail used for the job.
    pub payment_rail: PaymentRail,
    /// Estimated worker latency in milliseconds.
    pub estimated_latency_ms: f64,
    /// Normalized composite score of the selected worker.
    pub composite_score: f64,
    /// Remaining feasible quotes ranked best-first (excluding the chosen worker).
    pub alternatives: Vec<WorkerQuote>,
}

/// Budget-aware latency/price scheduler over registered worker profiles.
#[derive(Debug, Clone)]
pub struct MarketplaceScheduler {
    weights: SchedulingWeights,
}

impl MarketplaceScheduler {
    /// Create a scheduler with validated scoring weights.
    pub fn new(weights: SchedulingWeights) -> NetResult<Self> {
        weights.validate()?;
        Ok(Self { weights })
    }

    /// Create a scheduler using [`SchedulingWeights::default`].
    #[must_use]
    pub fn with_default_weights() -> Self {
        Self {
            weights: SchedulingWeights::default(),
        }
    }

    /// Current scoring weights.
    #[must_use]
    pub const fn weights(&self) -> SchedulingWeights {
        self.weights
    }

    /// Rank feasible workers for `request`, best-first.
    ///
    /// Returns an empty vector when no worker satisfies status, capability,
    /// payment-rail, and budget constraints.
    pub fn rank_workers(
        &self,
        request: &MarketplaceJobRequest,
        workers: &[WorkerProfile],
    ) -> NetResult<Vec<WorkerQuote>> {
        self.weights.validate()?;
        request.validate()?;
        let eligible = eligible_workers(request, workers);
        let feasible = feasible_workers(request, &eligible);
        Ok(rank_quotes(&self.weights, request, feasible))
    }

    /// Route `request` to the best feasible worker or return a descriptive error.
    pub fn schedule(
        &self,
        request: &MarketplaceJobRequest,
        workers: &[WorkerProfile],
    ) -> NetResult<JobAssignment> {
        self.weights.validate()?;
        request.validate()?;
        let eligible = eligible_workers(request, workers);
        if eligible.is_empty() {
            return Err(NetError::Marketplace(format!(
                "no available worker satisfies job requirements for job `{}` (model `{}`)",
                request.job_id, request.requirements.model
            )));
        }
        let feasible = feasible_workers(request, &eligible);
        if feasible.is_empty() {
            let cheapest = eligible
                .iter()
                .map(|&worker| worker.estimate_cost_msats(request.tokens))
                .min()
                .unwrap_or(u64::MAX);
            return Err(NetError::Marketplace(format!(
                "job `{}` max_budget_msats={} is below cheapest eligible worker cost {} msats",
                request.job_id, request.max_budget_msats, cheapest
            )));
        }
        let mut quotes = rank_quotes(&self.weights, request, feasible);
        let Some(best) = quotes.first().cloned() else {
            return Err(NetError::Marketplace(format!(
                "no feasible worker found for job `{}`",
                request.job_id
            )));
        };
        let alternatives = quotes.split_off(1);
        Ok(JobAssignment {
            job_id: request.job_id.clone(),
            worker_id: best.worker_id,
            quoted_cost_msats: best.estimated_cost_msats,
            payment_rail: request.payment_rail.clone(),
            estimated_latency_ms: best.estimated_latency_ms,
            composite_score: best.composite_score,
            alternatives,
        })
    }
}

/// Workers that satisfy status, capabilities, and payment rail (ignoring budget).
fn eligible_workers<'a>(
    request: &MarketplaceJobRequest,
    workers: &'a [WorkerProfile],
) -> Vec<&'a WorkerProfile> {
    workers
        .iter()
        .filter(|worker| {
            worker.is_available()
                && worker.matches(&request.requirements)
                && worker.accepts_rail(&request.payment_rail)
        })
        .collect()
}

/// Eligible workers whose estimated cost fits within the request budget.
fn feasible_workers<'a>(
    request: &MarketplaceJobRequest,
    eligible: &[&'a WorkerProfile],
) -> Vec<&'a WorkerProfile> {
    eligible
        .iter()
        .copied()
        .filter(|worker| worker.estimate_cost_msats(request.tokens) <= request.max_budget_msats)
        .collect()
}

/// Build and sort normalized quotes for the feasible worker set.
fn rank_quotes(
    weights: &SchedulingWeights,
    request: &MarketplaceJobRequest,
    feasible: Vec<&WorkerProfile>,
) -> Vec<WorkerQuote> {
    if feasible.is_empty() {
        return Vec::new();
    }
    let costs: Vec<u64> = feasible
        .iter()
        .map(|worker| worker.estimate_cost_msats(request.tokens))
        .collect();
    let min_cost = costs.iter().copied().min().unwrap_or(0) as f64;
    let max_cost = costs.iter().copied().max().unwrap_or(0) as f64;

    let latencies: Vec<f64> = feasible
        .iter()
        .map(|worker| worker.latency_ms)
        .filter(|value| value.is_finite())
        .collect();
    let min_latency = latencies.iter().copied().fold(f64::INFINITY, f64::min);
    let max_latency = latencies.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    let computes: Vec<f64> = feasible
        .iter()
        .map(|worker| worker.compute_score)
        .filter(|value| value.is_finite())
        .collect();
    let min_compute = computes.iter().copied().fold(f64::INFINITY, f64::min);
    let max_compute = computes.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    let total_weight = weights.price + weights.latency + weights.compute + weights.reliability;

    let mut quotes: Vec<WorkerQuote> = feasible
        .into_iter()
        .zip(costs)
        .map(|(worker, cost)| {
            let price_score = normalise_inverted(cost as f64, min_cost, max_cost);
            let latency_score = normalise_inverted(worker.latency_ms, min_latency, max_latency);
            let compute_score = normalise_ascending(worker.compute_score, min_compute, max_compute);
            let reliability_score = (f64::from(worker.reliability_bps) / 10_000.0).clamp(0.0, 1.0);

            let weighted = weights.price * price_score
                + weights.latency * latency_score
                + weights.compute * compute_score
                + weights.reliability * reliability_score;
            let composite_score = if total_weight.is_finite() && total_weight > 0.0 {
                (weighted / total_weight).clamp(0.0, 1.0)
            } else {
                0.0
            };

            WorkerQuote {
                worker_id: worker.worker_id.clone(),
                estimated_cost_msats: cost,
                estimated_latency_ms: worker.latency_ms,
                composite_score,
            }
        })
        .collect();

    quotes.sort_by(|a, b| {
        b.composite_score
            .total_cmp(&a.composite_score)
            .then_with(|| a.estimated_cost_msats.cmp(&b.estimated_cost_msats))
            .then_with(|| a.estimated_latency_ms.total_cmp(&b.estimated_latency_ms))
            .then_with(|| a.worker_id.cmp(&b.worker_id))
    });

    quotes
}

/// Normalize a "lower is better" metric where a constant range scores `1.0`.
fn normalise_inverted(value: f64, min: f64, max: f64) -> f64 {
    if !value.is_finite() || !min.is_finite() || !max.is_finite() {
        return 0.0;
    }
    let range = max - min;
    if range <= 0.0 {
        return 1.0;
    }
    ((max - value) / range).clamp(0.0, 1.0)
}

/// Normalize a "higher is better" metric where a constant range scores `1.0`.
fn normalise_ascending(value: f64, min: f64, max: f64) -> f64 {
    if !value.is_finite() || !min.is_finite() || !max.is_finite() {
        return 0.0;
    }
    let range = max - min;
    if range <= 0.0 {
        return 1.0;
    }
    ((value - min) / range).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::marketplace::types::{
        JobRequirements, SERVICE_LLM_INFERENCE, ServiceMode, ServicePricing, TokenEstimate,
        WorkerStatus,
    };

    fn worker(worker_id: &str, price: u64, latency_ms: f64, compute_score: f64) -> WorkerProfile {
        WorkerProfile {
            worker_id: worker_id.to_string(),
            models: vec!["llama-3".to_string()],
            quantizations: vec!["q8".to_string()],
            vram_mb: 8_192,
            ram_mb: 16_384,
            compute_score,
            latency_ms,
            price_msats_per_1k_tokens: price,
            payment_rails: vec![PaymentRail::Lightning],
            status: WorkerStatus::Available,
            updated_at_ms: 1,
            reliability_bps: 9_500,
            service_types: vec![SERVICE_LLM_INFERENCE.to_owned()],
            mode: ServiceMode::Paid,
            pricing: ServicePricing::per_1k_tokens(price),
            hardware_class: "cpu-x86".to_owned(),
        }
    }

    fn request() -> MarketplaceJobRequest {
        MarketplaceJobRequest {
            job_id: "job-1".to_string(),
            requester_id: "requester".to_string(),
            requirements: JobRequirements {
                model: "llama-3".to_string(),
                quantization: Some("q8".to_string()),
                min_vram_mb: 4_096,
                max_latency_ms: None,
                max_price_msats_per_1k_tokens: None,
                min_compute_score: None,
            },
            tokens: TokenEstimate {
                input_tokens: 900,
                max_output_tokens: 100,
            },
            max_budget_msats: 10_000,
            payment_rail: PaymentRail::Lightning,
            max_wait_ms: Some(30_000),
            created_at_ms: 1,
        }
    }

    #[test]
    fn weights_validation_rejects_negative_nan_and_zero_sums() {
        let negative = SchedulingWeights {
            price: -0.1,
            ..SchedulingWeights::default()
        };
        assert!(negative.validate().is_err());

        let nan = SchedulingWeights {
            latency: f64::NAN,
            ..SchedulingWeights::default()
        };
        assert!(nan.validate().is_err());

        let zero = SchedulingWeights {
            price: 0.0,
            latency: 0.0,
            compute: 0.0,
            reliability: 0.0,
        };
        assert!(zero.validate().is_err());
        assert!(MarketplaceScheduler::new(zero).is_err());
        assert!(SchedulingWeights::default().validate().is_ok());
    }

    #[test]
    fn default_weights_match_spec_and_accessor_returns_them() {
        let weights = SchedulingWeights::default();
        assert_eq!(weights.price, 0.45);
        assert_eq!(weights.latency, 0.30);
        assert_eq!(weights.compute, 0.15);
        assert_eq!(weights.reliability, 0.10);
        let scheduler = MarketplaceScheduler::with_default_weights();
        assert_eq!(scheduler.weights(), weights);
    }

    #[test]
    fn budget_filter_excludes_over_budget_fast_worker() {
        let req = request(); // 1,000 tokens, budget 10_000 msats
        let fast_expensive = worker("fast", 20_000, 10.0, 100.0);
        let slow_cheap = worker("cheap", 100, 500.0, 10.0);
        let scheduler = MarketplaceScheduler::with_default_weights();

        let ranked = scheduler
            .rank_workers(&req, &[fast_expensive.clone(), slow_cheap.clone()])
            .expect("ranking succeeds");
        assert_eq!(ranked.len(), 1);
        assert_eq!(ranked[0].worker_id, "cheap");
        assert_eq!(ranked[0].estimated_cost_msats, 100);

        let assignment = scheduler
            .schedule(&req, &[fast_expensive, slow_cheap])
            .expect("schedule succeeds");
        assert_eq!(assignment.worker_id, "cheap");
        assert_eq!(assignment.quoted_cost_msats, 100);
        assert_eq!(assignment.payment_rail, PaymentRail::Lightning);
        assert_eq!(assignment.alternatives, Vec::new());
    }

    #[test]
    fn price_vs_latency_weights_tradeoff_picks_expected_worker() {
        let req = request();
        let cheap_slow = worker("cheap-slow", 100, 1_000.0, 50.0);
        let price_heavy = MarketplaceScheduler::new(SchedulingWeights {
            price: 0.8,
            latency: 0.1,
            compute: 0.05,
            reliability: 0.05,
        })
        .expect("valid weights");
        let chosen = price_heavy
            .schedule(&req, &[cheap_slow.clone(), worker("fast", 300, 10.0, 50.0)])
            .expect("schedule succeeds");
        assert_eq!(chosen.worker_id, "cheap-slow");

        let latency_heavy = MarketplaceScheduler::new(SchedulingWeights {
            price: 0.1,
            latency: 0.8,
            compute: 0.05,
            reliability: 0.05,
        })
        .expect("valid weights");
        let chosen = latency_heavy
            .schedule(&req, &[cheap_slow, worker("fast", 300, 10.0, 50.0)])
            .expect("schedule succeeds");
        assert_eq!(chosen.worker_id, "fast");
    }

    #[test]
    fn capability_matching_filters_on_all_requirements() {
        let mut req = request();
        req.requirements.max_latency_ms = Some(1_000);
        req.requirements.max_price_msats_per_1k_tokens = Some(500);
        req.requirements.min_compute_score = Some(50.0);
        req.max_budget_msats = 1_000;

        let good = worker("good", 100, 200.0, 80.0);

        let mut wrong_model = good.clone();
        wrong_model.worker_id = "wrong-model".into();
        wrong_model.models = vec!["other".into()];

        let mut wrong_quant = good.clone();
        wrong_quant.worker_id = "wrong-quant".into();
        wrong_quant.quantizations = vec!["q4".into()];

        let mut low_vram = good.clone();
        low_vram.worker_id = "low-vram".into();
        low_vram.vram_mb = 1_024;

        let mut too_slow = good.clone();
        too_slow.worker_id = "too-slow".into();
        too_slow.latency_ms = 2_000.0;

        let mut too_expensive = good.clone();
        too_expensive.worker_id = "too-expensive".into();
        too_expensive.price_msats_per_1k_tokens = 600;

        let mut low_compute = good.clone();
        low_compute.worker_id = "low-compute".into();
        low_compute.compute_score = 10.0;

        let mut busy = good.clone();
        busy.worker_id = "busy".into();
        busy.status = WorkerStatus::Busy;

        let mut wrong_rail = good.clone();
        wrong_rail.worker_id = "wrong-rail".into();
        wrong_rail.payment_rails = vec![PaymentRail::Cashu {
            mint_url: "https://mint.example".into(),
        }];

        let workers = vec![
            wrong_model,
            wrong_quant,
            low_vram,
            too_slow,
            too_expensive,
            low_compute,
            busy,
            wrong_rail,
            good,
        ];
        let scheduler = MarketplaceScheduler::with_default_weights();
        let ranked = scheduler
            .rank_workers(&req, &workers)
            .expect("ranking works");
        assert_eq!(ranked.len(), 1);
        assert_eq!(ranked[0].worker_id, "good");
    }

    #[test]
    fn schedule_errors_when_no_eligible_worker() {
        let req = request();
        let mut busy = worker("busy", 100, 10.0, 50.0);
        busy.status = WorkerStatus::Offline;
        let scheduler = MarketplaceScheduler::with_default_weights();
        let err = scheduler
            .schedule(&req, &[busy])
            .expect_err("no eligible worker");
        assert!(
            err.to_string().contains("no available worker"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn schedule_errors_when_eligible_workers_exceed_budget() {
        let req = request(); // budget 10_000
        let first = worker("w1", 20_000, 10.0, 50.0);
        let second = worker("w2", 15_000, 20.0, 50.0);
        let scheduler = MarketplaceScheduler::with_default_weights();
        let err = scheduler
            .schedule(&req, &[first, second])
            .expect_err("budget exceeded");
        let message = err.to_string();
        assert!(
            message.contains("max_budget_msats"),
            "unexpected: {message}"
        );
        assert!(message.contains("15000"), "unexpected: {message}");
    }

    #[test]
    fn ties_break_by_cost_latency_then_worker_id_and_alternatives_are_ranked() {
        let req = request();
        let a = worker("b-worker", 100, 100.0, 50.0);
        let b = worker("a-worker", 100, 100.0, 50.0);
        let c = worker("c-worker", 100, 100.0, 50.0);
        let scheduler = MarketplaceScheduler::with_default_weights();

        let ranked = scheduler
            .rank_workers(&req, &[a.clone(), b.clone(), c.clone()])
            .expect("ranking works");
        let ids: Vec<&str> = ranked.iter().map(|q| q.worker_id.as_str()).collect();
        assert_eq!(ids, vec!["a-worker", "b-worker", "c-worker"]);
        assert!((ranked[0].composite_score - 0.995).abs() < 1e-12);

        let assignment = scheduler
            .schedule(&req, &[a, b, c])
            .expect("schedule works");
        assert_eq!(assignment.worker_id, "a-worker");
        let alt_ids: Vec<&str> = assignment
            .alternatives
            .iter()
            .map(|q| q.worker_id.as_str())
            .collect();
        assert_eq!(alt_ids, vec!["b-worker", "c-worker"]);
    }

    #[test]
    fn invalid_request_is_rejected() {
        let mut req = request();
        req.job_id.clear();
        let scheduler = MarketplaceScheduler::with_default_weights();
        assert!(scheduler.rank_workers(&req, &[]).is_err());
        assert!(scheduler.schedule(&req, &[]).is_err());
    }
}
