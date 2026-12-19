//! Compute marketplace HTTP handlers and JSON DTOs (T-11.2).
//!
//! Exposes the in-memory [`MarketplaceCoordinator`] over the existing
//! OpenAI-compatible router. All state mutations are fast in-memory operations;
//! no awaits are performed while holding the coordinator lock.

use std::sync::MutexGuard;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::{Path, State};
use bitos_ai_net::NetError;
use bitos_ai_net::marketplace::{
    EscrowEntry, JobAssignment, MarketplaceCoordinator, MarketplaceJobRequest, PaymentRail,
    SettlementRecord, WorkerProfile,
};
use serde::{Deserialize, Serialize};

use crate::error::{ApiError, ApiResult};
use crate::routes::AppState;

/// Response for `GET /v1/marketplace/workers`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkersResponse {
    pub workers: Vec<WorkerProfile>,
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

/// List all registered workers sorted by `worker_id`.
pub(crate) async fn list_workers(
    State(state): State<AppState>,
) -> ApiResult<Json<WorkersResponse>> {
    let workers: Vec<WorkerProfile> = {
        let coordinator = lock_marketplace(&state)?;
        coordinator
            .registry()
            .workers()
            .into_iter()
            .cloned()
            .collect()
    };
    Ok(Json(WorkersResponse { workers }))
}

/// Register or update a worker profile.
pub(crate) async fn register_worker(
    State(state): State<AppState>,
    Json(profile): Json<WorkerProfile>,
) -> ApiResult<Json<WorkerProfile>> {
    let registered = {
        let mut coordinator = lock_marketplace(&state)?;
        coordinator
            .register_worker(profile.clone())
            .map_err(|err| marketplace_error(&err))?;
        profile
    };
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
    let record = {
        let mut coordinator = lock_marketplace(&state)?;
        if coordinator.assignment(&job_id).is_none() {
            return Err(ApiError::NotFound(format!("job `{job_id}` is not active")));
        }
        validate_non_empty("settlement_ref", &body.settlement_ref)?;
        validate_latency_ms(body.actual_latency_ms)?;
        coordinator
            .complete_job(
                &job_id,
                body.actual_cost_msats,
                body.actual_latency_ms,
                body.settlement_ref.trim(),
                now,
            )
            .map_err(|err| marketplace_error(&err))?
    };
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
    let (offline_workers, refunded_escrows) = {
        let mut coordinator = lock_marketplace(&state)?;
        coordinator
            .tick(now, body.heartbeat_timeout_ms, body.escrow_timeout_ms)
            .map_err(|err| marketplace_error(&err))?
    };
    Ok(Json(TickResponse {
        offline_workers,
        refunded_escrows,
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
    use bitos_ai_net::marketplace::{EscrowState, JobRequirements, TokenEstimate, WorkerStatus};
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
}
