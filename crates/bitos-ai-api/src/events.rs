//! Marketplace event bus and SSE stream (`GET /v1/marketplace/events`, D-00.2).
//!
//! Events are published through a bounded Tokio broadcast channel so slow or
//! disconnected dashboard clients can lag without blocking marketplace mutation
//! handlers. Handlers never hold the coordinator mutex across `.await`; they
//! publish after the lock guard has been dropped.

use std::convert::Infallible;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use bitos_ai_net::marketplace::{
    EscrowEntry, JobAssignment, SettlementRecord, SplitSettlement, SwarmJob, WorkerProfile,
};
use futures_util::stream::{self, Stream};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

use crate::node::RelaysStatus;
use crate::routes::AppState;

/// Default bounded capacity for the marketplace broadcast channel.
pub const MARKETPLACE_EVENT_CAPACITY: usize = 256;
/// Interval between SSE keep-alive comments.
pub const MARKETPLACE_SSE_KEEPALIVE_SECS: u64 = 15;

/// Marketplaces events emitted over SSE.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[allow(clippy::large_enum_variant)]
pub enum MarketplaceEvent {
    /// Worker registered, deregistered, or changed availability status.
    WorkerUpdated {
        action: String,
        worker_id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        worker: Option<WorkerProfile>,
        timestamp_ms: u64,
    },
    /// Marketplace job submitted, completed, failed, cancelled, or expired.
    JobUpdated {
        action: String,
        job_id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        assignment: Option<JobAssignment>,
        #[serde(skip_serializing_if = "Option::is_none")]
        escrow: Option<EscrowEntry>,
        #[serde(skip_serializing_if = "Option::is_none")]
        swarm_job: Option<SwarmJob>,
        timestamp_ms: u64,
    },
    /// Swarm chunk verification progress or timeout reassignment.
    ChunkProgress {
        job_id: String,
        chunk_index: usize,
        #[serde(skip_serializing_if = "Option::is_none")]
        worker_id: Option<String>,
        chunk_verified: bool,
        verified_chunks: usize,
        total_chunks: usize,
        job_complete: bool,
        timestamp_ms: u64,
    },
    /// Single-recipient or split escrow settlement recorded.
    SettlementRecorded {
        #[serde(skip_serializing_if = "Option::is_none")]
        record: Option<SettlementRecord>,
        #[serde(skip_serializing_if = "Option::is_none")]
        split_settlement: Option<SplitSettlement>,
        timestamp_ms: u64,
    },
    /// Relay pool connectivity snapshot.
    RelayStatus {
        relays: RelaysStatus,
        timestamp_ms: u64,
    },
}

impl MarketplaceEvent {
    /// SSE `event:` name for this event.
    #[must_use]
    pub const fn event_name(&self) -> &'static str {
        match self {
            Self::WorkerUpdated { .. } => "worker_updated",
            Self::JobUpdated { .. } => "job_updated",
            Self::ChunkProgress { .. } => "chunk_progress",
            Self::SettlementRecorded { .. } => "settlement_recorded",
            Self::RelayStatus { .. } => "relay_status",
        }
    }

    /// Event creation timestamp in Unix milliseconds.
    #[must_use]
    pub const fn timestamp_ms(&self) -> u64 {
        match self {
            Self::WorkerUpdated { timestamp_ms, .. }
            | Self::JobUpdated { timestamp_ms, .. }
            | Self::ChunkProgress { timestamp_ms, .. }
            | Self::SettlementRecorded { timestamp_ms, .. }
            | Self::RelayStatus { timestamp_ms, .. } => *timestamp_ms,
        }
    }
}

/// Current Unix wall-clock time in milliseconds.
#[must_use]
pub(crate) fn current_time_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
        })
}

/// Cloneable bounded broadcast bus for marketplace events.
#[derive(Clone, Debug)]
pub struct EventBus {
    sender: broadcast::Sender<MarketplaceEvent>,
}

impl Default for EventBus {
    fn default() -> Self {
        Self::new(MARKETPLACE_EVENT_CAPACITY)
    }
}

impl EventBus {
    /// Create a bus with the given minimum bounded capacity.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let (sender, _) = broadcast::channel(capacity.max(1));
        Self { sender }
    }

    /// Publish an event to all active subscribers. Returns the number of receivers.
    ///
    /// Publishing with no subscribers is intentionally a no-op.
    #[must_use]
    pub fn publish(&self, event: MarketplaceEvent) -> usize {
        self.sender.send(event).unwrap_or(0)
    }

    /// Subscribe to future events. Lagged subscribers receive
    /// `broadcast::error::RecvError::Lagged` and continue from the oldest
    /// retained event instead of blocking publishers.
    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<MarketplaceEvent> {
        self.sender.subscribe()
    }
}

fn to_sse_event(event: &MarketplaceEvent) -> Event {
    match serde_json::to_string(event) {
        Ok(data) => Event::default().event(event.event_name()).data(data),
        Err(err) => {
            tracing::warn!(error = %err, event = event.event_name(), "failed to serialize marketplace SSE event");
            Event::default()
                .event("error")
                .data(r#"{"type":"error","message":"failed to serialize event"}"#)
        }
    }
}

/// `GET /v1/marketplace/events` — live SSE stream of typed marketplace events.
///
/// A fresh `relay_status` snapshot is emitted on every connection (including
/// reconnects). The stream never acquires the marketplace coordinator lock.
pub(crate) async fn marketplace_events_sse(
    State(state): State<AppState>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let snapshot = state.node_status_snapshot();
    let initial = MarketplaceEvent::RelayStatus {
        relays: RelaysStatus::from_items(snapshot.relays),
        timestamp_ms: current_time_ms(),
    };
    let receiver = state.events.subscribe();
    let stream = stream::unfold(
        (receiver, Some(initial)),
        |(mut receiver, pending)| async move {
            if let Some(event) = pending {
                return Some((Ok(to_sse_event(&event)), (receiver, None)));
            }
            loop {
                match receiver.recv().await {
                    Ok(event) => return Some((Ok(to_sse_event(&event)), (receiver, None))),
                    Err(broadcast::error::RecvError::Lagged(skipped)) => {
                        tracing::warn!(
                            skipped,
                            "marketplace SSE subscriber lagged; skipping missed events"
                        );
                    }
                    Err(broadcast::error::RecvError::Closed) => return None,
                }
            }
        },
    );

    Sse::new(stream).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(MARKETPLACE_SSE_KEEPALIVE_SECS))
            .text("keep-alive"),
    )
}

/// Helper to publish a relay status snapshot through the shared event bus.
#[must_use]
pub fn relay_status_event(relays: RelaysStatus) -> MarketplaceEvent {
    MarketplaceEvent::RelayStatus {
        relays,
        timestamp_ms: current_time_ms(),
    }
}

/// Convenience wrapper used by handlers to publish events without exposing the bus.
impl AppState {
    /// Publish an event to connected dashboard SSE clients.
    pub fn publish_event(&self, event: MarketplaceEvent) {
        let _ = self.events.publish(event);
    }

    /// Cloneable event bus handle for embedders and background tasks.
    #[must_use]
    pub fn event_bus(&self) -> EventBus {
        self.events.clone()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use axum::response::Response;
    use bitos_ai_model::{ModelConfig, TransformerLM};
    use bitos_ai_net::marketplace::{
        JobRequirements, MarketplaceJobRequest, PaymentRail, SERVICE_LLM_INFERENCE, ServiceMode,
        ServicePricing, TokenEstimate, WorkerProfile, WorkerStatus,
    };
    use bitos_ai_tokenizer::{ByteLevelTokenizer, Tokenizer};
    use futures_util::StreamExt;
    use tower::ServiceExt;

    use super::*;
    use crate::routes::{AppState, build_router};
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

    fn worker_profile() -> WorkerProfile {
        WorkerProfile {
            worker_id: "worker-1".to_owned(),
            models: vec!["bitos-nano-test".to_owned()],
            quantizations: vec!["q8".to_owned()],
            vram_mb: 8_192,
            ram_mb: 16_384,
            compute_score: 80.0,
            latency_ms: 200.0,
            price_msats_per_1k_tokens: 100,
            payment_rails: vec![PaymentRail::Lightning],
            status: WorkerStatus::Available,
            updated_at_ms: 1_000,
            reliability_bps: 9_000,
            service_types: vec![SERVICE_LLM_INFERENCE.to_owned()],
            mode: ServiceMode::Paid,
            pricing: ServicePricing::per_1k_tokens(100),
            hardware_class: "cpu-x86".to_owned(),
        }
    }

    async fn read_sse_until<S, T, E>(stream: &mut S, seen: &mut String, needle: &str)
    where
        S: futures_util::Stream<Item = Result<T, E>> + Unpin,
        T: AsRef<[u8]>,
        E: std::fmt::Debug,
    {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        while !seen.contains(needle) {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            assert!(
                !remaining.is_zero(),
                "timed out waiting for {needle} in {seen}"
            );
            let chunk = tokio::time::timeout(remaining, stream.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            seen.push_str(&String::from_utf8_lossy(chunk.as_ref()));
        }
    }

    #[tokio::test]
    async fn sse_streams_initial_relay_status_and_published_events() {
        let state = test_state();
        let bus = state.event_bus();
        let app = build_router(state);
        let response = app
            .clone()
            .oneshot(
                Request::get("/v1/marketplace/events")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let content_type = response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default()
            .to_owned();
        assert!(content_type.contains("text/event-stream"));
        let mut stream = response.into_body().into_data_stream();

        let mut seen = String::new();

        // Fresh connections receive an initial relay_status snapshot.
        read_sse_until(&mut stream, &mut seen, "event: relay_status").await;

        let _ = bus.publish(MarketplaceEvent::ChunkProgress {
            job_id: "swarm-1".to_owned(),
            chunk_index: 0,
            worker_id: Some("worker-1".to_owned()),
            chunk_verified: true,
            verified_chunks: 1,
            total_chunks: 4,
            job_complete: false,
            timestamp_ms: 123,
        });
        read_sse_until(&mut stream, &mut seen, "event: chunk_progress").await;

        // HTTP handler mutation emits a worker_updated event through the bus.
        let profile = serde_json::to_value(worker_profile()).unwrap();
        let res = app
            .clone()
            .oneshot(
                Request::post("/v1/marketplace/workers")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&profile).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        read_sse_until(&mut stream, &mut seen, "event: worker_updated").await;
        assert!(seen.contains("\"worker_id\":\"worker-1\""));
        assert!(seen.contains("\"timestamp_ms\":"));
    }

    #[tokio::test]
    async fn marketplace_job_lifecycle_emits_job_and_settlement_events() {
        let state = test_state();
        let app = build_router(state);
        let response = app
            .clone()
            .oneshot(
                Request::get("/v1/marketplace/events")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let mut stream = response.into_body().into_data_stream();

        let profile = worker_profile();
        let res = app
            .clone()
            .oneshot(
                Request::post("/v1/marketplace/workers")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&profile).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        let deposit = serde_json::json!({
            "owner_id": "requester",
            "rail": "Lightning",
            "amount_msats": 10000,
            "now_ms": 0
        });
        let res = app
            .clone()
            .oneshot(
                Request::post("/v1/marketplace/escrow/deposit")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&deposit).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        let request = MarketplaceJobRequest {
            job_id: "job-sse-1".to_owned(),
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
            max_budget_msats: 1_000,
            payment_rail: PaymentRail::Lightning,
            max_wait_ms: Some(5_000),
            created_at_ms: 500,
        };
        let mut submit = serde_json::to_value(&request).unwrap();
        submit["now_ms"] = serde_json::json!(500);
        let res = app
            .clone()
            .oneshot(
                Request::post("/v1/marketplace/jobs")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&submit).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        let complete = serde_json::json!({
            "actual_cost_msats": 200,
            "actual_latency_ms": 150.0,
            "settlement_ref": "zap-receipt-sse",
            "now_ms": 1000
        });
        let res = app
            .oneshot(
                Request::post("/v1/marketplace/jobs/job-sse-1/complete")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&complete).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        let mut seen = String::new();
        read_sse_until(&mut stream, &mut seen, "event: settlement_recorded").await;
        assert!(seen.contains("event: job_updated"), "saw: {seen}");
        assert!(seen.contains("\"action\":\"submitted\""));
        assert!(seen.contains("\"action\":\"completed\""));
        assert!(seen.contains("zap-receipt-sse"));
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn sse_does_not_wait_for_marketplace_coordinator_lock() {
        let state = test_state();
        let app = build_router(state.clone());
        let guard = state.marketplace.lock().unwrap();
        let response = tokio::time::timeout(
            Duration::from_millis(500),
            app.oneshot(
                Request::get("/v1/marketplace/events")
                    .body(Body::empty())
                    .unwrap(),
            ),
        )
        .await
        .expect("SSE handler must not acquire the coordinator mutex")
        .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        drop(guard);
        let _ = Response::from(response);
    }

    #[tokio::test]
    async fn event_bus_is_bounded_and_lag_safe() {
        let bus = EventBus::new(2);
        let mut receiver = bus.subscribe();
        for index in 0..3 {
            let _ = bus.publish(MarketplaceEvent::RelayStatus {
                relays: RelaysStatus::default(),
                timestamp_ms: index,
            });
        }
        match receiver.recv().await {
            Err(broadcast::error::RecvError::Lagged(skipped)) => {
                assert!(skipped >= 1);
            }
            other => panic!("expected lagged error, got {other:?}"),
        }
        // The receiver resumes at the oldest retained event (1) then sees 2.
        assert_eq!(receiver.recv().await.unwrap().timestamp_ms(), 1);
        assert_eq!(receiver.recv().await.unwrap().timestamp_ms(), 2);
    }

    #[test]
    fn event_bus_is_clone_and_publishes_without_subscribers() {
        let bus = EventBus::default();
        let clone = bus.clone();
        let event = MarketplaceEvent::SettlementRecorded {
            record: None,
            split_settlement: None,
            timestamp_ms: 5,
        };
        assert_eq!(bus.publish(event.clone()), 0);
        assert_eq!(clone.publish(event), 0);
    }
}
