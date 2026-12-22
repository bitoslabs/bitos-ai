//! Payment ledger endpoint (`GET /v1/payments/ledger`, D-00.1).
//!
//! Exposes escrow entries, settlement records, and split payout breakdowns from
//! the marketplace coordinator. Responses are read-only and redacted: credentials
//! (API keys, `nsec`, NWC URIs) are never part of the ledger state.

use std::sync::MutexGuard;

use axum::Json;
use axum::extract::State;
use bitos_ai_net::marketplace::{
    EscrowEntry, EscrowState, MarketplaceCoordinator, SettlementRecord, SplitSettlement,
};
use serde::{Deserialize, Serialize};

use crate::error::{ApiError, ApiResult};
use crate::routes::AppState;

/// Aggregate msat counters for the payment ledger.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PaymentsLedgerSummary {
    pub escrow_count: usize,
    pub held_escrow_count: usize,
    pub released_escrow_count: usize,
    pub refunded_escrow_count: usize,
    /// Sum of `locked_msats` across all escrow entries.
    pub total_locked_msats: u64,
    /// Sum of `settled_msats` across all escrow entries.
    pub total_settled_msats: u64,
    /// Sum of `locked_msats` for currently held escrow entries.
    pub total_held_msats: u64,
    /// Sum of `locked_msats` for fully refunded escrow entries.
    pub total_refunded_msats: u64,
    pub settlement_count: usize,
    pub split_settlement_count: usize,
    pub split_distributed_msats: u64,
    pub split_refunded_msats: u64,
    pub split_zap_tips_msats: u64,
}

/// Typed response for `GET /v1/payments/ledger`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PaymentsLedgerResponse {
    pub escrow_entries: Vec<EscrowEntry>,
    pub settlements: Vec<SettlementRecord>,
    pub split_settlements: Vec<SplitSettlement>,
    pub summary: PaymentsLedgerSummary,
}

fn lock_marketplace(state: &AppState) -> ApiResult<MutexGuard<'_, MarketplaceCoordinator>> {
    state
        .marketplace
        .lock()
        .map_err(|_| ApiError::Server("marketplace coordinator lock poisoned".into()))
}

/// Build the ledger response from a locked coordinator snapshot.
#[must_use]
pub(crate) fn build_payments_ledger(
    coordinator: &MarketplaceCoordinator,
) -> PaymentsLedgerResponse {
    let escrow_entries: Vec<EscrowEntry> = coordinator
        .escrow()
        .entries()
        .into_iter()
        .cloned()
        .collect();
    let settlements: Vec<SettlementRecord> = coordinator.settlement_history().to_vec();
    let split_settlements: Vec<SplitSettlement> = coordinator.escrow().split_settlements().to_vec();

    let mut summary = PaymentsLedgerSummary {
        escrow_count: escrow_entries.len(),
        settlement_count: settlements.len(),
        split_settlement_count: split_settlements.len(),
        ..PaymentsLedgerSummary::default()
    };
    for entry in &escrow_entries {
        summary.total_locked_msats = summary
            .total_locked_msats
            .saturating_add(entry.locked_msats);
        summary.total_settled_msats = summary
            .total_settled_msats
            .saturating_add(entry.settled_msats);
        match entry.state {
            EscrowState::Held => {
                summary.held_escrow_count += 1;
                summary.total_held_msats =
                    summary.total_held_msats.saturating_add(entry.locked_msats);
            }
            EscrowState::Released => {
                summary.released_escrow_count += 1;
            }
            EscrowState::Refunded => {
                summary.refunded_escrow_count += 1;
                summary.total_refunded_msats = summary
                    .total_refunded_msats
                    .saturating_add(entry.locked_msats);
            }
        }
    }
    for settlement in &split_settlements {
        summary.split_distributed_msats = summary
            .split_distributed_msats
            .saturating_add(settlement.distributed_msats);
        summary.split_refunded_msats = summary
            .split_refunded_msats
            .saturating_add(settlement.refunded_msats);
        summary.split_zap_tips_msats = summary
            .split_zap_tips_msats
            .saturating_add(settlement.zap_tips_msats);
    }

    PaymentsLedgerResponse {
        escrow_entries,
        settlements,
        split_settlements,
        summary,
    }
}

/// `GET /v1/payments/ledger` — admin/owner-gated escrow and settlement ledger.
pub(crate) async fn payments_ledger_handler(
    State(state): State<AppState>,
) -> ApiResult<Json<PaymentsLedgerResponse>> {
    let response = {
        let coordinator = lock_marketplace(&state)?;
        build_payments_ledger(&coordinator)
    };
    Ok(Json(response))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::body::Body;
    use axum::http::{Method, Request, StatusCode};
    use axum::response::Response;
    use bitos_ai_model::{ModelConfig, TransformerLM};
    use bitos_ai_tokenizer::{ByteLevelTokenizer, Tokenizer};
    use http_body_util::BodyExt;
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

    async fn send(app: &axum::Router, request: Request<Body>) -> Response {
        app.clone().oneshot(request).await.unwrap()
    }

    async fn read_json<T: serde::de::DeserializeOwned>(response: Response) -> T {
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[allow(clippy::needless_pass_by_value)]
    fn json_request(method: Method, uri: &str, body: serde_json::Value) -> Request<Body> {
        Request::builder()
            .method(method)
            .uri(uri)
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap()
    }

    #[tokio::test]
    async fn empty_ledger_returns_typed_structure_openly_when_no_auth_is_configured() {
        let app = build_router(test_state());
        let response = send(
            &app,
            Request::get("/v1/payments/ledger")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let ledger: PaymentsLedgerResponse = read_json(response).await;
        assert_eq!(ledger.escrow_entries.len(), 0);
        assert_eq!(ledger.settlements.len(), 0);
        assert_eq!(ledger.split_settlements.len(), 0);
        assert_eq!(ledger.summary, PaymentsLedgerSummary::default());
    }

    #[tokio::test]
    async fn ledger_requires_admin_auth_and_never_leaks_secrets() {
        let security = SecurityConfig {
            bearer_api_keys: vec!["legacy-secret-key".to_owned()],
            admin_api_keys: vec!["admin-super-secret-key".to_owned()],
            ..SecurityConfig::default()
        };
        let app = build_router_with_security(test_state(), security);

        let unauth = send(
            &app,
            Request::get("/v1/payments/ledger")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        let legacy = send(
            &app,
            Request::get("/v1/payments/ledger")
                .header("authorization", "Bearer legacy-secret-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(legacy.status(), StatusCode::FORBIDDEN);

        let admin = send(
            &app,
            Request::get("/v1/payments/ledger")
                .header("authorization", "Bearer admin-super-secret-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(admin.status(), StatusCode::OK);
        let bytes = admin.into_body().collect().await.unwrap().to_bytes();
        let body = String::from_utf8(bytes.to_vec()).unwrap();
        let ledger: PaymentsLedgerResponse = serde_json::from_str(&body).unwrap();
        assert_eq!(ledger.escrow_entries.len(), 0);
        assert!(!body.contains("admin-super-secret-key"));
        assert!(!body.contains("legacy-secret-key"));
        assert!(!body.contains("nsec1"));
        assert!(!body.contains("\"nsec\""));
        assert!(!body.to_ascii_lowercase().contains("walletconnect"));
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn ledger_reports_escrow_settlements_and_split_breakdown() {
        let app = build_router(test_state());
        let worker = serde_json::json!({
            "worker_id": "worker-1",
            "models": ["bitos-nano-test"],
            "quantizations": ["q8"],
            "vram_mb": 8192,
            "ram_mb": 16384,
            "compute_score": 80.0,
            "latency_ms": 200.0,
            "price_msats_per_1k_tokens": 100,
            "payment_rails": ["Lightning"],
            "status": "Available",
            "updated_at_ms": 0,
            "reliability_bps": 9000
        });
        let res = send(
            &app,
            json_request(Method::POST, "/v1/marketplace/workers", worker),
        )
        .await;
        assert_eq!(res.status(), StatusCode::OK);
        let res = send(
            &app,
            json_request(
                Method::POST,
                "/v1/marketplace/escrow/deposit",
                serde_json::json!({
                    "owner_id": "requester",
                    "rail": "Lightning",
                    "amount_msats": 10000,
                    "now_ms": 0
                }),
            ),
        )
        .await;
        assert_eq!(res.status(), StatusCode::OK);

        for job_id in ["job-1", "job-2"] {
            let res = send(
                &app,
                json_request(
                    Method::POST,
                    "/v1/marketplace/jobs",
                    serde_json::json!({
                        "job_id": job_id,
                        "requester_id": "requester",
                        "requirements": {
                            "model": "bitos-nano-test",
                            "quantization": "q8",
                            "min_vram_mb": 4096,
                            "max_latency_ms": 1000,
                            "max_price_msats_per_1k_tokens": 200,
                            "min_compute_score": 20.0
                        },
                        "tokens": {"input_tokens": 1000, "max_output_tokens": 1000},
                        "max_budget_msats": 1000,
                        "payment_rail": "Lightning",
                        "max_wait_ms": 5000,
                        "created_at_ms": 500,
                        "now_ms": 500
                    }),
                ),
            )
            .await;
            assert_eq!(res.status(), StatusCode::OK, "{job_id}");
            let res = send(
                &app,
                json_request(
                    Method::POST,
                    &format!("/v1/marketplace/jobs/{job_id}/complete"),
                    serde_json::json!({
                        "actual_cost_msats": 200,
                        "actual_latency_ms": 150.0,
                        "settlement_ref": format!("ref-{job_id}"),
                        "now_ms": 1000
                    }),
                ),
            )
            .await;
            assert_eq!(res.status(), StatusCode::OK, "{job_id}");
        }

        // Submit and split-settle a third job with paid + free contributors.
        let res = send(
            &app,
            json_request(
                Method::POST,
                "/v1/marketplace/jobs",
                serde_json::json!({
                    "job_id": "job-split",
                    "requester_id": "requester",
                    "requirements": {
                        "model": "bitos-nano-test",
                        "quantization": "q8",
                        "min_vram_mb": 4096,
                        "max_latency_ms": 1000,
                        "max_price_msats_per_1k_tokens": 200,
                        "min_compute_score": 20.0
                    },
                    "tokens": {"input_tokens": 1000, "max_output_tokens": 1000},
                    "max_budget_msats": 1000,
                    "payment_rail": "Lightning",
                    "max_wait_ms": 5000,
                    "created_at_ms": 1500,
                    "now_ms": 1500
                }),
            ),
        )
        .await;
        assert_eq!(res.status(), StatusCode::OK);
        let res = send(
            &app,
            json_request(
                Method::POST,
                "/v1/marketplace/jobs/job-split/split-settle",
                serde_json::json!({
                    "actual_cost_msats": 150,
                    "participants": [
                        {"worker_id": "worker-1", "weight": 3, "free_contribution": false},
                        {"worker_id": "worker-2", "weight": 1, "free_contribution": false},
                        {"worker_id": "worker-free", "weight": 0, "free_contribution": true}
                    ],
                    "zap_tips": {"worker-free": 15},
                    "settlement_ref": "split-ref",
                    "now_ms": 2000
                }),
            ),
        )
        .await;
        assert_eq!(res.status(), StatusCode::OK);

        let response = send(
            &app,
            Request::get("/v1/payments/ledger")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let ledger: PaymentsLedgerResponse = read_json(response).await;
        assert_eq!(ledger.escrow_entries.len(), 3);
        assert_eq!(ledger.settlements.len(), 2);
        assert_eq!(ledger.split_settlements.len(), 1);
        assert_eq!(ledger.split_settlements[0].distributed_msats, 150);
        assert_eq!(ledger.split_settlements[0].refunded_msats, 50);
        assert_eq!(ledger.split_settlements[0].zap_tips_msats, 15);
        assert_eq!(
            ledger.split_settlements[0]
                .shares
                .iter()
                .map(|share| share.payout_msats)
                .sum::<u64>(),
            150
        );
        assert_eq!(ledger.summary.escrow_count, 3);
        assert_eq!(ledger.summary.released_escrow_count, 3);
        assert_eq!(ledger.summary.settlement_count, 2);
        assert_eq!(ledger.summary.split_settlement_count, 1);
        assert_eq!(ledger.summary.split_distributed_msats, 150);
        assert_eq!(ledger.summary.split_refunded_msats, 50);
        assert_eq!(ledger.summary.split_zap_tips_msats, 15);
        assert_eq!(ledger.summary.total_locked_msats, 600);
        assert_eq!(ledger.summary.total_settled_msats, 550);
    }
}
