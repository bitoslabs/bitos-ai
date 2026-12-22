//! Compute marketplace HTTP handlers and JSON DTOs (T-11.2).
//!
//! Exposes the in-memory [`MarketplaceCoordinator`] over the existing
//! OpenAI-compatible router. All state mutations are fast in-memory operations;
//! no awaits are performed while holding the coordinator lock.

use std::collections::BTreeMap;
use std::sync::MutexGuard;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::{Path, Query, State};
use bitos_ai_net::NetError;
use bitos_ai_net::marketplace::{
    EscrowEntry, JobAssignment, MarketplaceCoordinator, MarketplaceJobRequest, ParentJob,
    PaymentRail, PricingUnit, ServiceMode, SettlementRecord, SplitParticipant, SplitSettlement,
    SwarmJob, SwarmProgress, WorkerProfile,
};
use serde::{Deserialize, Serialize};

use crate::error::{ApiError, ApiResult};
use crate::events::{MarketplaceEvent, current_time_ms};
use crate::routes::AppState;

/// Response for `GET /v1/marketplace/workers`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkersResponse {
    pub workers: Vec<WorkerProfile>,
}

/// Optional capability filters for `GET /v1/marketplace/workers`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct WorkersQuery {
    /// Required service type such as `llm-inference`, `iot-sensor`, or `general-compute`.
    pub service: Option<String>,
    /// Required commercial mode (`paid`, `free`, or `pool`).
    pub mode: Option<String>,
    /// Required hardware class (`esp32`, `rpi5-8gb`, `apple-m1`, `gpu-cuda`, ...).
    pub hardware: Option<String>,
    /// Maximum advertised price in millisatoshis for the node's pricing unit.
    pub max_price_msats: Option<u64>,
}

/// Response for `GET /v1/marketplace/jobs`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobsResponse {
    pub active: Vec<JobAssignment>,
    pub settlements: Vec<SettlementRecord>,
}

/// Request body for `POST /v1/marketplace/jobs`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubmitJobBody {
    #[serde(flatten)]
    pub request: MarketplaceJobRequest,
    #[serde(default)]
    pub now_ms: Option<u64>,
}

/// Response for `POST /v1/marketplace/jobs`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobReceiptBody {
    pub assignment: JobAssignment,
    pub escrow: EscrowEntry,
}

/// Request body for `POST /v1/marketplace/jobs/{job_id}/complete`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompleteJobBody {
    pub actual_cost_msats: u64,
    pub actual_latency_ms: f64,
    pub settlement_ref: String,
    #[serde(default)]
    pub now_ms: Option<u64>,
}

/// Request body for `POST /v1/marketplace/jobs/{job_id}/fail`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailJobBody {
    pub reason: String,
    #[serde(default)]
    pub actual_latency_ms: Option<f64>,
    #[serde(default)]
    pub now_ms: Option<u64>,
}

/// Request body for `POST /v1/marketplace/jobs/{job_id}/cancel`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CancelJobBody {
    #[serde(default)]
    pub now_ms: Option<u64>,
}

/// Request body for `POST /v1/marketplace/escrow/deposit`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DepositBody {
    pub owner_id: String,
    pub rail: PaymentRail,
    pub amount_msats: u64,
    #[serde(default)]
    pub now_ms: Option<u64>,
}

/// Response for `POST /v1/marketplace/escrow/deposit`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DepositResponse {
    pub owner_id: String,
    pub available_msats: u64,
}

/// Request body for `POST /v1/marketplace/tick`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TickBody {
    pub heartbeat_timeout_ms: u64,
    pub escrow_timeout_ms: u64,
    #[serde(default)]
    pub now_ms: Option<u64>,
}

/// Response for `POST /v1/marketplace/tick`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TickResponse {
    pub offline_workers: Vec<String>,
    pub refunded_escrows: Vec<EscrowEntry>,
}

/// Default logical clock when a request omits `now_ms`.
fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
        })
}

fn lock_marketplace(state: &AppState) -> ApiResult<MutexGuard<'_, MarketplaceCoordinator>> {
    state
        .marketplace
        .lock()
        .map_err(|_| ApiError::Server("marketplace coordinator lock poisoned".into()))
}

fn marketplace_error(err: &NetError) -> ApiError {
    ApiError::BadRequest(err.to_string())
}

fn validate_non_empty(field: &str, value: &str) -> ApiResult<()> {
    if value.trim().is_empty() {
        return Err(ApiError::BadRequest(format!("{field} must not be empty")));
    }
    Ok(())
}

fn validate_latency_ms(latency_ms: f64) -> ApiResult<()> {
    if !latency_ms.is_finite() || latency_ms < 0.0 {
        return Err(ApiError::BadRequest(format!(
            "actual_latency_ms must be finite and >= 0, got {latency_ms}"
        )));
    }
    Ok(())
}

/// List registered workers sorted by `worker_id`, optionally filtered by generalized capability fields.
pub(crate) async fn list_workers(
    State(state): State<AppState>,
    Query(query): Query<WorkersQuery>,
) -> ApiResult<Json<WorkersResponse>> {
    let mode = match query.mode.as_deref() {
        Some(raw) => Some(ServiceMode::parse(raw).map_err(|err| marketplace_error(&err))?),
        None => None,
    };
    let workers: Vec<WorkerProfile> = {
        let coordinator = lock_marketplace(&state)?;
        coordinator
            .registry()
            .workers()
            .into_iter()
            .filter(|worker| {
                if let Some(service) = query.service.as_deref()
                    && !worker.service_types.iter().any(|item| item == service)
                {
                    return false;
                }
                if let Some(mode) = mode
                    && worker.mode != mode
                {
                    return false;
                }
                if let Some(hardware) = query.hardware.as_deref()
                    && !worker.hardware_class.eq_ignore_ascii_case(hardware)
                {
                    return false;
                }
                if let Some(max_price) = query.max_price_msats
                    && worker.pricing.unit != PricingUnit::Free
                    && worker.pricing.amount_msats > max_price
                {
                    return false;
                }
                true
            })
            .cloned()
            .collect()
    };
    Ok(Json(WorkersResponse { workers }))
}

/// Register or update a worker profile.
pub(crate) async fn register_worker(
    State(state): State<AppState>,
    Json(mut profile): Json<WorkerProfile>,
) -> ApiResult<Json<WorkerProfile>> {
    profile.normalize_legacy();
    let registered = {
        let mut coordinator = lock_marketplace(&state)?;
        coordinator
            .register_worker(profile.clone())
            .map_err(|err| marketplace_error(&err))?;
        profile
    };
    state.publish_event(MarketplaceEvent::WorkerUpdated {
        action: "registered".to_owned(),
        worker_id: registered.worker_id.clone(),
        worker: Some(registered.clone()),
        timestamp_ms: current_time_ms(),
    });
    Ok(Json(registered))
}

/// Remove a registered worker profile.
pub(crate) async fn deregister_worker(
    State(state): State<AppState>,
    Path(worker_id): Path<String>,
) -> ApiResult<Json<WorkerProfile>> {
    let removed = {
        let mut coordinator = lock_marketplace(&state)?;
        if coordinator.registry().get(&worker_id).is_none() {
            return Err(ApiError::NotFound(format!(
                "worker `{worker_id}` is not registered"
            )));
        }
        coordinator
            .deregister_worker(&worker_id)
            .map_err(|err| marketplace_error(&err))?
    };
    state.publish_event(MarketplaceEvent::WorkerUpdated {
        action: "deregistered".to_owned(),
        worker_id: removed.worker_id.clone(),
        worker: Some(removed.clone()),
        timestamp_ms: current_time_ms(),
    });
    Ok(Json(removed))
}

/// List active job assignments and completed settlement records.
pub(crate) async fn list_jobs(State(state): State<AppState>) -> ApiResult<Json<JobsResponse>> {
    let response = {
        let coordinator = lock_marketplace(&state)?;
        JobsResponse {
            active: coordinator.active_assignments(),
            settlements: coordinator.settlement_history().to_vec(),
        }
    };
    Ok(Json(response))
}

/// Submit a budget-capped job for scheduling and escrow locking.
pub(crate) async fn submit_job(
    State(state): State<AppState>,
    Json(body): Json<SubmitJobBody>,
) -> ApiResult<Json<JobReceiptBody>> {
    let now = body.now_ms.unwrap_or_else(now_ms);
    let receipt = {
        let mut coordinator = lock_marketplace(&state)?;
        coordinator
            .submit_job(&body.request, now)
            .map_err(|err| marketplace_error(&err))?
    };
    state.publish_event(MarketplaceEvent::JobUpdated {
        action: "submitted".to_owned(),
        job_id: receipt.assignment.job_id.clone(),
        assignment: Some(receipt.assignment.clone()),
        escrow: Some(receipt.escrow.clone()),
        swarm_job: None,
        timestamp_ms: current_time_ms(),
    });
    Ok(Json(JobReceiptBody {
        assignment: receipt.assignment,
        escrow: receipt.escrow,
    }))
}

/// Complete an active job, release escrow, and emit a settlement record.
pub(crate) async fn complete_job(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
    Json(body): Json<CompleteJobBody>,
) -> ApiResult<Json<SettlementRecord>> {
    let now = body.now_ms.unwrap_or_else(now_ms);
    let (record, escrow) = {
        let mut coordinator = lock_marketplace(&state)?;
        if coordinator.assignment(&job_id).is_none() {
            return Err(ApiError::NotFound(format!("job `{job_id}` is not active")));
        }
        validate_non_empty("settlement_ref", &body.settlement_ref)?;
        validate_latency_ms(body.actual_latency_ms)?;
        let record = coordinator
            .complete_job(
                &job_id,
                body.actual_cost_msats,
                body.actual_latency_ms,
                body.settlement_ref.trim(),
                now,
            )
            .map_err(|err| marketplace_error(&err))?;
        let escrow = coordinator.escrow().entry(&job_id).cloned();
        (record, escrow)
    };
    state.publish_event(MarketplaceEvent::JobUpdated {
        action: "completed".to_owned(),
        job_id: record.job_id.clone(),
        assignment: None,
        escrow,
        swarm_job: None,
        timestamp_ms: current_time_ms(),
    });
    state.publish_event(MarketplaceEvent::SettlementRecorded {
        record: Some(record.clone()),
        split_settlement: None,
        timestamp_ms: current_time_ms(),
    });
    Ok(Json(record))
}

/// Fail an active job and refund its escrow.
pub(crate) async fn fail_job(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
    Json(body): Json<FailJobBody>,
) -> ApiResult<Json<EscrowEntry>> {
    let now = body.now_ms.unwrap_or_else(now_ms);
    let entry = {
        let mut coordinator = lock_marketplace(&state)?;
        if coordinator.assignment(&job_id).is_none() {
            return Err(ApiError::NotFound(format!("job `{job_id}` is not active")));
        }
        validate_non_empty("reason", &body.reason)?;
        if let Some(latency_ms) = body.actual_latency_ms {
            validate_latency_ms(latency_ms)?;
        }
        coordinator
            .fail_job(&job_id, body.reason.trim(), body.actual_latency_ms, now)
            .map_err(|err| marketplace_error(&err))?
    };
    state.publish_event(MarketplaceEvent::JobUpdated {
        action: "failed".to_owned(),
        job_id: job_id.clone(),
        assignment: None,
        escrow: Some(entry.clone()),
        swarm_job: None,
        timestamp_ms: current_time_ms(),
    });
    Ok(Json(entry))
}

/// Cancel an active job and refund its escrow.
pub(crate) async fn cancel_job(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
    Json(body): Json<CancelJobBody>,
) -> ApiResult<Json<EscrowEntry>> {
    let now = body.now_ms.unwrap_or_else(now_ms);
    let entry = {
        let mut coordinator = lock_marketplace(&state)?;
        if coordinator.assignment(&job_id).is_none() {
            return Err(ApiError::NotFound(format!("job `{job_id}` is not active")));
        }
        coordinator
            .cancel_job(&job_id, now)
            .map_err(|err| marketplace_error(&err))?
    };
    state.publish_event(MarketplaceEvent::JobUpdated {
        action: "cancelled".to_owned(),
        job_id: job_id.clone(),
        assignment: None,
        escrow: Some(entry.clone()),
        swarm_job: None,
        timestamp_ms: current_time_ms(),
    });
    Ok(Json(entry))
}

/// Credit a requester's escrow balance and return the new available balance.
pub(crate) async fn deposit(
    State(state): State<AppState>,
    Json(body): Json<DepositBody>,
) -> ApiResult<Json<DepositResponse>> {
    let available_msats = {
        let mut coordinator = lock_marketplace(&state)?;
        coordinator
            .deposit(&body.owner_id, &body.rail, body.amount_msats)
            .map_err(|err| marketplace_error(&err))?;
        coordinator
            .escrow()
            .available_msats(&body.owner_id, &body.rail)
    };
    Ok(Json(DepositResponse {
        owner_id: body.owner_id,
        available_msats,
    }))
}

/// Advance marketplace logical time, expiring stale workers and overdue escrows.
pub(crate) async fn tick(
    State(state): State<AppState>,
    Json(body): Json<TickBody>,
) -> ApiResult<Json<TickResponse>> {
    let now = body.now_ms.unwrap_or_else(now_ms);
    let (offline_workers, refunded_escrows, offline_profiles) = {
        let mut coordinator = lock_marketplace(&state)?;
        let (offline_workers, refunded_escrows) = coordinator
            .tick(now, body.heartbeat_timeout_ms, body.escrow_timeout_ms)
            .map_err(|err| marketplace_error(&err))?;
        let offline_profiles = offline_workers
            .iter()
            .filter_map(|worker_id| coordinator.registry().get(worker_id).cloned())
            .collect::<Vec<_>>();
        (offline_workers, refunded_escrows, offline_profiles)
    };
    for profile in offline_profiles {
        state.publish_event(MarketplaceEvent::WorkerUpdated {
            action: "status_changed".to_owned(),
            worker_id: profile.worker_id.clone(),
            worker: Some(profile),
            timestamp_ms: current_time_ms(),
        });
    }
    for entry in &refunded_escrows {
        state.publish_event(MarketplaceEvent::JobUpdated {
            action: "expired".to_owned(),
            job_id: entry.job_id.clone(),
            assignment: None,
            escrow: Some(entry.clone()),
            swarm_job: None,
            timestamp_ms: current_time_ms(),
        });
    }
    Ok(Json(TickResponse {
        offline_workers,
        refunded_escrows,
    }))
}

/// Response for `GET /v1/marketplace/swarm/jobs`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwarmJobsResponse {
    pub jobs: Vec<SwarmJob>,
}

/// Request body for `POST /v1/marketplace/swarm/jobs`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubmitSwarmJobBody {
    #[serde(flatten)]
    pub parent: ParentJob,
    #[serde(default)]
    pub now_ms: Option<u64>,
}

/// Request body for `POST /v1/marketplace/swarm/jobs/{job_id}/outputs`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubmitChunkOutputBody {
    pub chunk_index: usize,
    pub worker_id: String,
    pub output: String,
    #[serde(default)]
    pub checksum: Option<String>,
    #[serde(default)]
    pub now_ms: Option<u64>,
}

/// Request body for `POST /v1/marketplace/swarm/jobs/{job_id}/expire` and `/aggregate`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SwarmTimeBody {
    #[serde(default)]
    pub now_ms: Option<u64>,
}

/// Response for `POST /v1/marketplace/swarm/jobs/{job_id}/expire`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwarmExpireResponse {
    pub reassigned_chunks: Vec<usize>,
    pub job: SwarmJob,
}

/// Response for `POST /v1/marketplace/swarm/jobs/{job_id}/aggregate`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwarmAggregateResponse {
    pub job_id: String,
    pub output: String,
    pub checksum: Option<String>,
    pub job: SwarmJob,
}

/// Request body for `POST /v1/marketplace/jobs/{job_id}/split-settle`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitSettleBody {
    pub actual_cost_msats: u64,
    pub participants: Vec<SplitParticipant>,
    #[serde(default)]
    pub zap_tips: BTreeMap<String, u64>,
    pub settlement_ref: String,
    #[serde(default)]
    pub now_ms: Option<u64>,
}

/// Settle an active escrow across multiple recipients with exact msat balancing.
pub(crate) async fn split_settle_job(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
    Json(body): Json<SplitSettleBody>,
) -> ApiResult<Json<SplitSettlement>> {
    let now = body.now_ms.unwrap_or_else(now_ms);
    validate_non_empty("settlement_ref", &body.settlement_ref)?;
    let (settlement, escrow) = {
        let mut coordinator = lock_marketplace(&state)?;
        if coordinator.escrow().entry(&job_id).is_none() {
            return Err(ApiError::NotFound(format!(
                "escrow job `{job_id}` was not found"
            )));
        }
        let settlement = coordinator
            .escrow_mut()
            .settle_split(
                &job_id,
                body.actual_cost_msats,
                &body.participants,
                &body.zap_tips,
                body.settlement_ref.trim(),
                now,
            )
            .map_err(|err| marketplace_error(&err))?;
        let escrow = coordinator.escrow().entry(&job_id).cloned();
        (settlement, escrow)
    };
    state.publish_event(MarketplaceEvent::SettlementRecorded {
        record: None,
        split_settlement: Some(settlement.clone()),
        timestamp_ms: current_time_ms(),
    });
    state.publish_event(MarketplaceEvent::JobUpdated {
        action: "settled".to_owned(),
        job_id: job_id.clone(),
        assignment: None,
        escrow,
        swarm_job: None,
        timestamp_ms: current_time_ms(),
    });
    Ok(Json(settlement))
}

/// List all collaborative swarm jobs sorted by `job_id`.
pub(crate) async fn list_swarm_jobs(
    State(state): State<AppState>,
) -> ApiResult<Json<SwarmJobsResponse>> {
    let jobs = {
        let coordinator = lock_marketplace(&state)?;
        coordinator.swarm_jobs().into_iter().cloned().collect()
    };
    Ok(Json(SwarmJobsResponse { jobs }))
}

/// Submit a parent job for collaborative chunked execution.
pub(crate) async fn submit_swarm_job(
    State(state): State<AppState>,
    Json(body): Json<SubmitSwarmJobBody>,
) -> ApiResult<Json<SwarmJob>> {
    let now = body.now_ms.unwrap_or_else(now_ms);
    let job = {
        let mut coordinator = lock_marketplace(&state)?;
        coordinator
            .submit_swarm_job(body.parent, now)
            .map_err(|err| marketplace_error(&err))?
    };
    state.publish_event(MarketplaceEvent::JobUpdated {
        action: "submitted".to_owned(),
        job_id: job.parent.job_id.clone(),
        assignment: None,
        escrow: None,
        swarm_job: Some(job.clone()),
        timestamp_ms: current_time_ms(),
    });
    Ok(Json(job))
}

/// Fetch one swarm job including its chunks and aggregate output.
pub(crate) async fn get_swarm_job(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
) -> ApiResult<Json<SwarmJob>> {
    let job = {
        let coordinator = lock_marketplace(&state)?;
        coordinator
            .swarm_job(&job_id)
            .cloned()
            .ok_or_else(|| ApiError::NotFound(format!("swarm job `{job_id}` was not found")))?
    };
    Ok(Json(job))
}

/// Submit one worker's chunk output and run chunk verification.
pub(crate) async fn submit_swarm_chunk_output(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
    Json(body): Json<SubmitChunkOutputBody>,
) -> ApiResult<Json<SwarmProgress>> {
    let now = body.now_ms.unwrap_or_else(now_ms);
    validate_non_empty("worker_id", &body.worker_id)?;
    let progress = {
        let mut coordinator = lock_marketplace(&state)?;
        if coordinator.swarm_job(&job_id).is_none() {
            return Err(ApiError::NotFound(format!(
                "swarm job `{job_id}` was not found"
            )));
        }
        coordinator
            .submit_swarm_chunk_output(
                &job_id,
                body.chunk_index,
                body.worker_id.trim(),
                &body.output,
                body.checksum.as_deref(),
                now,
            )
            .map_err(|err| marketplace_error(&err))?
    };
    state.publish_event(MarketplaceEvent::ChunkProgress {
        job_id: job_id.clone(),
        chunk_index: progress.chunk_index,
        worker_id: Some(body.worker_id.trim().to_owned()),
        chunk_verified: progress.chunk_verified,
        verified_chunks: progress.verified_chunks,
        total_chunks: progress.total_chunks,
        job_complete: progress.job_complete,
        timestamp_ms: current_time_ms(),
    });
    Ok(Json(progress))
}

/// Expire overdue swarm chunks and reassign them to eligible workers.
pub(crate) async fn expire_swarm_jobs(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
    Json(body): Json<SwarmTimeBody>,
) -> ApiResult<Json<SwarmExpireResponse>> {
    let now = body.now_ms.unwrap_or_else(now_ms);
    let (reassigned_chunks, job) = {
        let mut coordinator = lock_marketplace(&state)?;
        if coordinator.swarm_job(&job_id).is_none() {
            return Err(ApiError::NotFound(format!(
                "swarm job `{job_id}` was not found"
            )));
        }
        let reassigned = coordinator
            .expire_swarm_chunk_timeouts(&job_id, now)
            .map_err(|err| marketplace_error(&err))?;
        let job = coordinator
            .swarm_job(&job_id)
            .cloned()
            .ok_or_else(|| ApiError::NotFound(format!("swarm job `{job_id}` was not found")))?;
        (reassigned, job)
    };
    let verified_chunks = job.verified_chunks();
    let total_chunks = job.chunks.len();
    for chunk_index in &reassigned_chunks {
        let worker_id = job
            .chunks
            .get(*chunk_index)
            .and_then(|chunk| chunk.assigned_worker.clone());
        state.publish_event(MarketplaceEvent::ChunkProgress {
            job_id: job_id.clone(),
            chunk_index: *chunk_index,
            worker_id,
            chunk_verified: false,
            verified_chunks,
            total_chunks,
            job_complete: false,
            timestamp_ms: current_time_ms(),
        });
    }
    Ok(Json(SwarmExpireResponse {
        reassigned_chunks,
        job,
    }))
}

/// Verify all chunks and aggregate the final swarm output.
pub(crate) async fn aggregate_swarm_job(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
    Json(body): Json<SwarmTimeBody>,
) -> ApiResult<Json<SwarmAggregateResponse>> {
    let now = body.now_ms.unwrap_or_else(now_ms);
    let (output, job) = {
        let mut coordinator = lock_marketplace(&state)?;
        if coordinator.swarm_job(&job_id).is_none() {
            return Err(ApiError::NotFound(format!(
                "swarm job `{job_id}` was not found"
            )));
        }
        let output = coordinator
            .aggregate_swarm_job::<fn(&str, &str) -> bool>(&job_id, None, now)
            .map_err(|err| marketplace_error(&err))?;
        let job = coordinator
            .swarm_job(&job_id)
            .cloned()
            .ok_or_else(|| ApiError::NotFound(format!("swarm job `{job_id}` was not found")))?;
        (output, job)
    };
    state.publish_event(MarketplaceEvent::JobUpdated {
        action: "completed".to_owned(),
        job_id: job_id.clone(),
        assignment: None,
        escrow: None,
        swarm_job: Some(job.clone()),
        timestamp_ms: current_time_ms(),
    });
    Ok(Json(SwarmAggregateResponse {
        job_id,
        checksum: job.aggregated_checksum.clone(),
        output,
        job,
    }))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::Router;
    use axum::body::Body;
    use axum::http::{Method, Request, StatusCode};
    use axum::response::Response;
    use bitos_ai_model::{ModelConfig, TransformerLM};
    use bitos_ai_net::marketplace::{
        EscrowState, JobRequirements, SERVICE_LLM_INFERENCE, ServicePricing, TokenEstimate,
        WorkerStatus,
    };
    use bitos_ai_tokenizer::{ByteLevelTokenizer, Tokenizer};
    use http_body_util::BodyExt;
    use serde::Serialize;
    use serde::de::DeserializeOwned;
    use tower::ServiceExt;

    use super::*;
    use crate::routes::{build_router, build_router_with_security};
    use crate::security::SecurityConfig;
    use crate::service::{InferenceService, LocalInferenceService};

    fn test_state() -> AppState {
        let tok = Arc::new(ByteLevelTokenizer::new());
        let cfg = ModelConfig {
            vocab_size: tok.vocab_size(),
            d_model: 32,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        let model = Arc::new(TransformerLM::new(cfg, 42).unwrap());
        let svc: Arc<dyn InferenceService> =
            Arc::new(LocalInferenceService::new("bitos-nano-test", model, tok));
        AppState::new(svc)
    }

    fn test_router() -> Router {
        build_router(test_state())
    }

    fn worker_profile(worker_id: &str, updated_at_ms: u64) -> WorkerProfile {
        WorkerProfile {
            worker_id: worker_id.to_owned(),
            models: vec!["bitos-nano-test".to_owned()],
            quantizations: vec!["q8".to_owned()],
            vram_mb: 8_192,
            ram_mb: 16_384,
            compute_score: 80.0,
            latency_ms: 200.0,
            price_msats_per_1k_tokens: 100,
            payment_rails: vec![PaymentRail::Lightning],
            status: WorkerStatus::Available,
            updated_at_ms,
            reliability_bps: 9_000,
            service_types: vec![SERVICE_LLM_INFERENCE.to_owned()],
            mode: ServiceMode::Paid,
            pricing: ServicePricing::per_1k_tokens(100),
            hardware_class: "cpu-x86".to_owned(),
        }
    }

    fn job_request(job_id: &str, max_budget_msats: u64) -> MarketplaceJobRequest {
        MarketplaceJobRequest {
            job_id: job_id.to_owned(),
            requester_id: "requester".to_owned(),
            requirements: JobRequirements {
                model: "bitos-nano-test".to_owned(),
                quantization: Some("q8".to_owned()),
                min_vram_mb: 4_096,
                max_latency_ms: Some(1_000),
                max_price_msats_per_1k_tokens: Some(200),
                min_compute_score: Some(20.0),
            },
            tokens: TokenEstimate {
                input_tokens: 1_000,
                max_output_tokens: 1_000,
            },
            max_budget_msats,
            payment_rail: PaymentRail::Lightning,
            max_wait_ms: Some(5_000),
            created_at_ms: 500,
        }
    }

    fn deposit_body(owner_id: &str, amount_msats: u64, now_ms: u64) -> DepositBody {
        DepositBody {
            owner_id: owner_id.to_owned(),
            rail: PaymentRail::Lightning,
            amount_msats,
            now_ms: Some(now_ms),
        }
    }

    fn json_request(method: Method, uri: &str, body: &impl Serialize) -> Request<Body> {
        Request::builder()
            .method(method)
            .uri(uri)
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(body).unwrap()))
            .unwrap()
    }

    fn empty_request(method: Method, uri: &str) -> Request<Body> {
        Request::builder()
            .method(method)
            .uri(uri)
            .body(Body::empty())
            .unwrap()
    }

    async fn send(app: &Router, request: Request<Body>) -> Response {
        app.clone().oneshot(request).await.unwrap()
    }

    async fn send_json(app: &Router, method: Method, uri: &str, body: &impl Serialize) -> Response {
        send(app, json_request(method, uri, body)).await
    }

    async fn read_json<T: DeserializeOwned>(response: Response) -> T {
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice(&bytes).unwrap()
    }

    async fn seed_worker_and_requester(app: &Router) {
        let profile = worker_profile("worker-1", 0);
        let resp = send_json(app, Method::POST, "/v1/marketplace/workers", &profile).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let resp = send_json(
            app,
            Method::POST,
            "/v1/marketplace/escrow/deposit",
            &deposit_body("requester", 10_000, 0),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn marketplace_full_job_lifecycle_over_http() {
        let app = test_router();
        let profile = worker_profile("worker-1", 1_000);

        let resp = send_json(&app, Method::POST, "/v1/marketplace/workers", &profile).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let registered: WorkerProfile = read_json(resp).await;
        assert_eq!(registered, profile);

        let resp = send(&app, empty_request(Method::GET, "/v1/marketplace/workers")).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let workers: WorkersResponse = read_json(resp).await;
        assert_eq!(workers.workers.len(), 1);
        assert_eq!(workers.workers[0].worker_id, "worker-1");

        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/escrow/deposit",
            &deposit_body("requester", 10_000, 900),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let deposit: DepositResponse = read_json(resp).await;
        assert_eq!(deposit.owner_id, "requester");
        assert_eq!(deposit.available_msats, 10_000);

        let submit = SubmitJobBody {
            request: job_request("job-1", 1_000),
            now_ms: Some(1_000),
        };
        let resp = send_json(&app, Method::POST, "/v1/marketplace/jobs", &submit).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let receipt: JobReceiptBody = read_json(resp).await;
        assert_eq!(receipt.assignment.job_id, "job-1");
        assert_eq!(receipt.assignment.worker_id, "worker-1");
        assert_eq!(receipt.assignment.quoted_cost_msats, 200);
        assert_eq!(receipt.escrow.job_id, "job-1");
        assert_eq!(receipt.escrow.state, EscrowState::Held);
        assert_eq!(receipt.escrow.locked_msats, 200);

        let resp = send(&app, empty_request(Method::GET, "/v1/marketplace/jobs")).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let jobs: JobsResponse = read_json(resp).await;
        assert_eq!(jobs.active.len(), 1);
        assert_eq!(jobs.active[0].job_id, "job-1");
        assert_eq!(jobs.settlements.len(), 0);

        let complete = CompleteJobBody {
            actual_cost_msats: 200,
            actual_latency_ms: 150.0,
            settlement_ref: "zap-receipt-1".to_owned(),
            now_ms: Some(1_500),
        };
        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/jobs/job-1/complete",
            &complete,
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let settlement: SettlementRecord = read_json(resp).await;
        assert_eq!(settlement.job_id, "job-1");
        assert_eq!(settlement.settled_msats, 200);
        assert_eq!(settlement.proof_reference, "zap-receipt-1");
        assert_eq!(settlement.settled_at_ms, 1_500);

        let resp = send(&app, empty_request(Method::GET, "/v1/marketplace/jobs")).await;
        let jobs: JobsResponse = read_json(resp).await;
        assert_eq!(jobs.active.len(), 0);
        assert_eq!(jobs.settlements.len(), 1);
        assert_eq!(jobs.settlements[0].job_id, "job-1");

        let resp = send(&app, empty_request(Method::GET, "/v1/marketplace/workers")).await;
        let workers: WorkersResponse = read_json(resp).await;
        assert_eq!(workers.workers[0].status, WorkerStatus::Available);

        // A fresh 1 msat deposit reports the remaining 9,800 msats plus 1.
        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/escrow/deposit",
            &deposit_body("requester", 1, 2_000),
        )
        .await;
        let deposit: DepositResponse = read_json(resp).await;
        assert_eq!(deposit.available_msats, 9_801);
    }

    #[tokio::test]
    async fn marketplace_rejects_invalid_worker_and_missing_resources() {
        let app = test_router();

        let mut bad_profile = worker_profile("bad-worker", 0);
        bad_profile.models.clear();
        let resp = send_json(&app, Method::POST, "/v1/marketplace/workers", &bad_profile).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/jobs/missing/complete",
            &CompleteJobBody {
                actual_cost_msats: 200,
                actual_latency_ms: 10.0,
                settlement_ref: "ref".to_owned(),
                now_ms: Some(1),
            },
        )
        .await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);

        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/jobs/missing/fail",
            &FailJobBody {
                reason: "timeout".to_owned(),
                actual_latency_ms: None,
                now_ms: Some(1),
            },
        )
        .await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);

        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/jobs/missing/cancel",
            &CancelJobBody { now_ms: Some(1) },
        )
        .await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);

        let resp = send(
            &app,
            empty_request(Method::DELETE, "/v1/marketplace/workers/missing"),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn marketplace_rejects_invalid_job_submissions() {
        let app = test_router();
        seed_worker_and_requester(&app).await;

        // Budget below cheapest worker cost (200 msats).
        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/jobs",
            &SubmitJobBody {
                request: job_request("job-low-budget", 10),
                now_ms: Some(1_000),
            },
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        let mut unknown_model = job_request("job-unknown-model", 1_000);
        unknown_model.requirements.model = "missing-model".to_owned();
        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/jobs",
            &SubmitJobBody {
                request: unknown_model,
                now_ms: Some(1_000),
            },
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        let submit = SubmitJobBody {
            request: job_request("job-1", 1_000),
            now_ms: Some(1_000),
        };
        let resp = send_json(&app, Method::POST, "/v1/marketplace/jobs", &submit).await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Duplicate active job id rejected.
        let resp = send_json(&app, Method::POST, "/v1/marketplace/jobs", &submit).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn marketplace_rejects_invalid_transition_bodies() {
        let app = test_router();
        seed_worker_and_requester(&app).await;

        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/jobs",
            &SubmitJobBody {
                request: job_request("job-1", 1_000),
                now_ms: Some(1_000),
            },
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);

        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/jobs/job-1/complete",
            &CompleteJobBody {
                actual_cost_msats: 200,
                actual_latency_ms: 10.0,
                settlement_ref: "   ".to_owned(),
                now_ms: Some(1_100),
            },
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/jobs/job-1/fail",
            &FailJobBody {
                reason: "worker died".to_owned(),
                actual_latency_ms: Some(-1.0),
                now_ms: Some(1_100),
            },
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/jobs/job-1/fail",
            &FailJobBody {
                reason: "  ".to_owned(),
                actual_latency_ms: None,
                now_ms: Some(1_100),
            },
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        let resp = send(&app, empty_request(Method::GET, "/v1/marketplace/jobs")).await;
        let jobs: JobsResponse = read_json(resp).await;
        assert_eq!(jobs.active.len(), 1);

        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/jobs/job-1/cancel",
            &CancelJobBody {
                now_ms: Some(1_200),
            },
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let entry: EscrowEntry = read_json(resp).await;
        assert_eq!(entry.state, EscrowState::Refunded);

        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/escrow/deposit",
            &deposit_body("requester", 0, 1_300),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn marketplace_fail_and_cancel_refund_escrow() {
        let app = test_router();
        seed_worker_and_requester(&app).await;

        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/jobs",
            &SubmitJobBody {
                request: job_request("job-fail", 1_000),
                now_ms: Some(0),
            },
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);

        let fail = FailJobBody {
            reason: "worker timeout".to_owned(),
            actual_latency_ms: Some(300.0),
            now_ms: Some(100),
        };
        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/jobs/job-fail/fail",
            &fail,
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let entry: EscrowEntry = read_json(resp).await;
        assert_eq!(entry.job_id, "job-fail");
        assert_eq!(entry.state, EscrowState::Refunded);
        assert_eq!(entry.settled_msats, 0);
        assert_eq!(entry.locked_msats, 200);
        assert_eq!(
            entry.settlement_ref.as_deref(),
            Some("refund:worker timeout")
        );

        let resp = send(&app, empty_request(Method::GET, "/v1/marketplace/jobs")).await;
        let jobs: JobsResponse = read_json(resp).await;
        assert_eq!(jobs.active.len(), 0);

        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/jobs",
            &SubmitJobBody {
                request: job_request("job-cancel", 1_000),
                now_ms: Some(200),
            },
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);

        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/jobs/job-cancel/cancel",
            &CancelJobBody { now_ms: Some(300) },
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let entry: EscrowEntry = read_json(resp).await;
        assert_eq!(entry.job_id, "job-cancel");
        assert_eq!(entry.state, EscrowState::Refunded);
        assert_eq!(entry.settlement_ref.as_deref(), Some("refund:cancelled"));

        let resp = send(&app, empty_request(Method::GET, "/v1/marketplace/jobs")).await;
        let jobs: JobsResponse = read_json(resp).await;
        assert_eq!(jobs.active.len(), 0);

        // Full refund: a fresh 1 msat deposit reports the original 10,000 msats restored.
        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/escrow/deposit",
            &deposit_body("requester", 1, 400),
        )
        .await;
        let deposit: DepositResponse = read_json(resp).await;
        assert_eq!(deposit.available_msats, 10_001);
    }

    #[tokio::test]
    async fn marketplace_tick_returns_expired_workers_and_refunded_escrows() {
        let app = test_router();
        seed_worker_and_requester(&app).await;

        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/jobs",
            &SubmitJobBody {
                request: job_request("job-tick", 1_000),
                now_ms: Some(0),
            },
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);

        let zero = TickBody {
            heartbeat_timeout_ms: 0,
            escrow_timeout_ms: 2_000,
            now_ms: Some(5_000),
        };
        let resp = send_json(&app, Method::POST, "/v1/marketplace/tick", &zero).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        let tick = TickBody {
            heartbeat_timeout_ms: 1_000,
            escrow_timeout_ms: 2_000,
            now_ms: Some(5_000),
        };
        let resp = send_json(&app, Method::POST, "/v1/marketplace/tick", &tick).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let outcome: TickResponse = read_json(resp).await;
        assert_eq!(outcome.offline_workers, vec!["worker-1".to_owned()]);
        assert_eq!(outcome.refunded_escrows.len(), 1);
        assert_eq!(outcome.refunded_escrows[0].job_id, "job-tick");
        assert_eq!(outcome.refunded_escrows[0].state, EscrowState::Refunded);

        let resp = send(&app, empty_request(Method::GET, "/v1/marketplace/jobs")).await;
        let jobs: JobsResponse = read_json(resp).await;
        assert_eq!(jobs.active.len(), 0);

        let resp = send(&app, empty_request(Method::GET, "/v1/marketplace/workers")).await;
        let workers: WorkersResponse = read_json(resp).await;
        assert_eq!(workers.workers[0].status, WorkerStatus::Offline);
    }

    #[tokio::test]
    async fn marketplace_routes_share_security_middleware() {
        let security = SecurityConfig {
            bearer_api_keys: vec!["secret-market-key".to_owned()],
            enable_nip98_auth: false,
            rate_limit_rpm: None,
            request_timeout_secs: 30,
            ..SecurityConfig::default()
        };
        let app = build_router_with_security(test_state(), security);

        let unauth = send(&app, empty_request(Method::GET, "/v1/marketplace/workers")).await;
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        let request = Request::get("/v1/marketplace/workers")
            .header("authorization", "Bearer secret-market-key")
            .body(Body::empty())
            .unwrap();
        let authorized = send(&app, request).await;
        assert_eq!(authorized.status(), StatusCode::OK);
        let workers: WorkersResponse = read_json(authorized).await;
        assert_eq!(workers.workers.len(), 0);
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn marketplace_workers_support_generalized_services_modes_and_filters() {
        let app = test_router();

        let mut latest_ai = worker_profile("worker-paid", 10);
        latest_ai.service_types = vec![SERVICE_LLM_INFERENCE.to_owned()];
        latest_ai.mode = ServiceMode::Paid;
        latest_ai.pricing = ServicePricing::per_1k_tokens(100);
        latest_ai.hardware_class = "gpu-cuda".to_owned();
        let resp = send_json(&app, Method::POST, "/v1/marketplace/workers", &latest_ai).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let stored: WorkerProfile = read_json(resp).await;
        assert_eq!(stored.mode, ServiceMode::Paid);
        assert_eq!(
            stored.pricing.unit,
            bitos_ai_net::marketplace::PricingUnit::Per1kTokens
        );

        let free = WorkerProfile {
            worker_id: "worker-free".to_owned(),
            models: vec!["bitos-nano-test".to_owned()],
            quantizations: vec!["q4".to_owned()],
            vram_mb: 0,
            ram_mb: 8_192,
            compute_score: 40.0,
            latency_ms: 250.0,
            price_msats_per_1k_tokens: 0,
            payment_rails: vec![PaymentRail::Lightning],
            status: WorkerStatus::Available,
            updated_at_ms: 20,
            reliability_bps: 7_500,
            service_types: vec![
                SERVICE_LLM_INFERENCE.to_owned(),
                "general-compute".to_owned(),
            ],
            mode: ServiceMode::Free,
            pricing: ServicePricing::free(),
            hardware_class: "apple-m1".to_owned(),
        };
        let resp = send_json(&app, Method::POST, "/v1/marketplace/workers", &free).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let iot = WorkerProfile {
            worker_id: "esp32-sensor-1".to_owned(),
            models: Vec::new(),
            quantizations: Vec::new(),
            vram_mb: 0,
            ram_mb: 320,
            compute_score: 1.0,
            latency_ms: 50.0,
            price_msats_per_1k_tokens: 0,
            payment_rails: vec![PaymentRail::Lightning],
            status: WorkerStatus::Available,
            updated_at_ms: 30,
            reliability_bps: 8_000,
            service_types: vec!["iot-sensor".to_owned()],
            mode: ServiceMode::Free,
            pricing: ServicePricing::free(),
            hardware_class: "esp32".to_owned(),
        };
        let resp = send_json(&app, Method::POST, "/v1/marketplace/workers", &iot).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let resp = send(
            &app,
            empty_request(
                Method::GET,
                "/v1/marketplace/workers?service=iot-sensor&mode=free&hardware=esp32",
            ),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let filtered: WorkersResponse = read_json(resp).await;
        assert_eq!(filtered.workers.len(), 1);
        assert_eq!(filtered.workers[0].worker_id, "esp32-sensor-1");
        assert_eq!(
            filtered.workers[0].service_types,
            vec!["iot-sensor".to_owned()]
        );

        let resp = send(
            &app,
            empty_request(Method::GET, "/v1/marketplace/workers?mode=paid"),
        )
        .await;
        let paid: WorkersResponse = read_json(resp).await;
        assert_eq!(paid.workers.len(), 1);
        assert_eq!(paid.workers[0].worker_id, "worker-paid");

        // Legacy profile JSON without generalized fields deserializes and normalizes.
        let legacy = serde_json::json!({
            "worker_id": "legacy-worker",
            "models": ["bitos-nano-test"],
            "quantizations": ["q8"],
            "vram_mb": 0,
            "ram_mb": 4096,
            "compute_score": 10.0,
            "latency_ms": 100.0,
            "price_msats_per_1k_tokens": 33,
            "payment_rails": ["Lightning"],
            "status": "Available",
            "updated_at_ms": 40,
            "reliability_bps": 5000
        });
        let resp = send_json(&app, Method::POST, "/v1/marketplace/workers", &legacy).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let stored: WorkerProfile = read_json(resp).await;
        assert_eq!(stored.service_types, vec![SERVICE_LLM_INFERENCE.to_owned()]);
        assert_eq!(stored.pricing, ServicePricing::per_1k_tokens(33));
        assert_eq!(stored.hardware_class, "cpu-x86");
    }
    #[tokio::test]
    #[allow(clippy::too_many_lines, clippy::items_after_statements)]
    async fn marketplace_swarm_split_claim_timeout_reassign_and_aggregate_via_http() {
        let app = test_router();

        let mut paid_a = worker_profile("swarm-paid-a", 10);
        paid_a.service_types = vec!["general-compute".to_owned()];
        paid_a.mode = ServiceMode::Paid;
        paid_a.pricing = ServicePricing::per_1k_tokens(100);
        paid_a.compute_score = 50.0;
        let resp = send_json(&app, Method::POST, "/v1/marketplace/workers", &paid_a).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let mut paid_b = worker_profile("swarm-paid-b", 10);
        paid_b.service_types = vec!["general-compute".to_owned()];
        paid_b.mode = ServiceMode::Paid;
        paid_b.pricing = ServicePricing::per_1k_tokens(100);
        paid_b.compute_score = 30.0;
        let resp = send_json(&app, Method::POST, "/v1/marketplace/workers", &paid_b).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let mut free = worker_profile("swarm-free", 10);
        free.service_types = vec!["general-compute".to_owned()];
        free.mode = ServiceMode::Free;
        free.pricing = ServicePricing::free();
        free.price_msats_per_1k_tokens = 0;
        free.compute_score = 20.0;
        let resp = send_json(&app, Method::POST, "/v1/marketplace/workers", &free).await;
        assert_eq!(resp.status(), StatusCode::OK);

        #[derive(Serialize)]
        struct Parent<'a> {
            job_id: &'a str,
            requester_id: &'a str,
            service: &'a str,
            payload: &'a str,
            chunk_count: usize,
            max_budget_msats: u64,
            payment_rail: PaymentRail,
            verification: &'a str,
            chunk_timeout_ms: u64,
            created_at_ms: u64,
            now_ms: u64,
        }
        let parent = Parent {
            job_id: "swarm-http-1",
            requester_id: "requester",
            service: "general-compute",
            payload: "AAAABBBBCCCCDDDD",
            chunk_count: 4,
            max_budget_msats: 400,
            payment_rail: PaymentRail::Lightning,
            verification: "checksum",
            chunk_timeout_ms: 1_000,
            created_at_ms: 1_000,
            now_ms: 1_000,
        };
        let resp = send_json(&app, Method::POST, "/v1/marketplace/swarm/jobs", &parent).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let job: SwarmJob = read_json(resp).await;
        assert_eq!(job.chunks.len(), 4);
        let assigned: Vec<(usize, String)> = job
            .chunks
            .iter()
            .map(|chunk| (chunk.chunk_index, chunk.assigned_worker.clone().unwrap()))
            .collect();
        assert_eq!(
            assigned,
            vec![
                (0, "swarm-paid-a".to_owned()),
                (1, "swarm-paid-a".to_owned()),
                (2, "swarm-paid-b".to_owned()),
                (3, "swarm-free".to_owned()),
            ]
        );
        let free_chunk = job
            .chunks
            .iter()
            .find(|chunk| chunk.assigned_worker.as_deref() == Some("swarm-free"))
            .unwrap();
        assert_eq!(free_chunk.payout_msats, 0);

        #[derive(Serialize)]
        #[allow(clippy::struct_field_names)]
        struct Output<'a> {
            chunk_index: usize,
            worker_id: &'a str,
            output: &'a str,
            checksum: Option<&'a str>,
            now_ms: u64,
        }
        for (index, worker, output, now) in [
            (0usize, "swarm-paid-a", "aaaa", 1_100u64),
            (2, "swarm-paid-b", "CCCC", 1_200),
            (3, "swarm-free", "DDDD", 1_200),
        ] {
            let body = Output {
                chunk_index: index,
                worker_id: worker,
                output,
                checksum: Some(&bitos_ai_net::marketplace::swarm_checksum(output)),
                now_ms: now,
            };
            let resp = send_json(
                &app,
                Method::POST,
                "/v1/marketplace/swarm/jobs/swarm-http-1/outputs",
                &body,
            )
            .await;
            assert_eq!(resp.status(), StatusCode::OK);
            let progress: SwarmProgress = read_json(resp).await;
            assert!(progress.chunk_verified);
        }

        #[derive(Serialize)]
        struct Time {
            now_ms: u64,
        }
        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/swarm/jobs/swarm-http-1/expire",
            &Time { now_ms: 2_000 },
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let expired: SwarmExpireResponse = read_json(resp).await;
        assert_eq!(expired.reassigned_chunks, vec![1]);
        assert_eq!(
            expired.job.chunks[1].assigned_worker.as_deref(),
            Some("swarm-paid-b")
        );

        let body = Output {
            chunk_index: 1,
            worker_id: "swarm-paid-b",
            output: "BBBB",
            checksum: Some(&bitos_ai_net::marketplace::swarm_checksum("BBBB")),
            now_ms: 2_100,
        };
        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/swarm/jobs/swarm-http-1/outputs",
            &body,
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let progress: SwarmProgress = read_json(resp).await;
        assert!(progress.job_complete);

        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/swarm/jobs/swarm-http-1/aggregate",
            &Time { now_ms: 2_200 },
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let aggregated: SwarmAggregateResponse = read_json(resp).await;
        assert_eq!(aggregated.output, "aaaaBBBBCCCCDDDD");
        assert_eq!(
            aggregated.job.status,
            bitos_ai_net::marketplace::SwarmStatus::Completed
        );

        let resp = send(
            &app,
            empty_request(Method::GET, "/v1/marketplace/swarm/jobs/swarm-http-1"),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let fetched: SwarmJob = read_json(resp).await;
        assert_eq!(
            fetched.aggregated_output.as_deref(),
            Some("aaaaBBBBCCCCDDDD")
        );

        let resp = send(
            &app,
            empty_request(Method::GET, "/v1/marketplace/swarm/jobs"),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let listed: SwarmJobsResponse = read_json(resp).await;
        assert_eq!(listed.jobs.len(), 1);
    }
    #[tokio::test]
    #[allow(clippy::items_after_statements)]
    async fn marketplace_split_settle_endpoint_balances_exactly() {
        let app = test_router();
        seed_worker_and_requester(&app).await;
        let submit = SubmitJobBody {
            request: job_request("job-split-http", 1_000),
            now_ms: Some(1_000),
        };
        let resp = send_json(&app, Method::POST, "/v1/marketplace/jobs", &submit).await;
        assert_eq!(resp.status(), StatusCode::OK);

        #[derive(Serialize)]
        struct Body<'a> {
            actual_cost_msats: u64,
            participants: Vec<SplitParticipant>,
            zap_tips: BTreeMap<String, u64>,
            settlement_ref: &'a str,
            now_ms: Option<u64>,
        }
        let mut tips = BTreeMap::new();
        tips.insert("worker-free".to_owned(), 15);
        let body = Body {
            actual_cost_msats: 150,
            participants: vec![
                SplitParticipant::paid("worker-1", 3),
                SplitParticipant::paid("worker-2", 1),
                SplitParticipant::free("worker-free"),
            ],
            zap_tips: tips,
            settlement_ref: "split-http-ref",
            now_ms: Some(2_000),
        };
        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/jobs/job-split-http/split-settle",
            &body,
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let settlement: SplitSettlement = read_json(resp).await;
        assert_eq!(settlement.distributed_msats, 150);
        assert_eq!(settlement.refunded_msats, 50);
        assert_eq!(settlement.zap_tips_msats, 15);
        assert_eq!(settlement.payout_for("worker-1"), 113);
        assert_eq!(settlement.payout_for("worker-2"), 37);
        assert_eq!(settlement.payout_for("worker-free"), 0);
        assert_eq!(
            settlement
                .shares
                .iter()
                .map(|share| share.payout_msats)
                .sum::<u64>(),
            150
        );

        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/jobs/job-split-http/split-settle",
            &body,
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        let resp = send_json(
            &app,
            Method::POST,
            "/v1/marketplace/jobs/missing/split-settle",
            &body,
        )
        .await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }
}
