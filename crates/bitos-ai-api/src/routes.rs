//! Thin Axum OpenAI-compatible HTTP & SSE gateway handlers (T-08.1).
//!
//! All CPU/GPU inference compute is offloaded to `tokio::task::spawn_blocking`
//! so async worker threads are never blocked (Rule #7).

use std::collections::VecDeque;
use std::convert::Infallible;
use std::future::{Future, IntoFuture};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use bitos_ai_infer::{EmbeddingConfig, EmbeddingPooling, StreamChunk, TokenStream};
use bitos_ai_model::ModelManifestEntry;
use bitos_ai_net::marketplace::MarketplaceCoordinator;
use bitos_ai_store::Store;
use futures_util::StreamExt;
use futures_util::stream;
use serde::Deserialize;

use crate::events::EventBus;
use crate::http_middleware::{RequestContext, request_context_middleware, with_response_model};
use crate::metrics::Metrics;
use crate::node::{NodeStatusHandle, NodeStatusSnapshot};
use crate::readiness::{Readiness, ReadinessHandle};
use crate::runtime::{ModelRuntime, ModelRuntimeStatus};

use crate::dto::{
    ChatChoice, ChatChunkChoice, ChatChunkDelta, ChatCompletionChunk, ChatCompletionRequest,
    ChatCompletionResponse, CompletionChoice, CompletionChunk, CompletionChunkChoice,
    CompletionRequest, CompletionResponse, EmbeddingObject, EmbeddingRequest, EmbeddingResponse,
    EmbeddingUsage, ErrorDetail, ErrorResponse, HealthResponse, ModelObject, ModelsListResponse,
    OpenAiChatMessage, UsageInfo, finish_reason_str,
};
use crate::error::{ApiError, ApiResult};
use crate::security::{
    ConcurrencyState, SecurityConfig, SecurityState, concurrency_limit_middleware,
    security_middleware,
};
use crate::service::{InferenceService, ServiceChatMessage};

static NEXT_REQ_ID: AtomicU64 = AtomicU64::new(1);

/// Default maximum request body size (1 MiB).
pub const DEFAULT_MAX_BODY_BYTES: usize = 1_048_576;
/// Default graceful-shutdown drain window in seconds.
pub const DEFAULT_SHUTDOWN_GRACE_SECS: u64 = 30;

/// Shared application state injected into Axum handlers.
#[derive(Clone)]
pub struct AppState {
    pub(crate) inference: Option<Arc<dyn InferenceService>>,
    pub(crate) runtime: Option<Arc<ModelRuntime>>,
    pub(crate) marketplace: Arc<Mutex<MarketplaceCoordinator>>,
    pub(crate) max_concurrent_requests: Option<usize>,
    pub(crate) max_queue: usize,
    pub(crate) queue_timeout: Duration,
    #[cfg_attr(not(feature = "ws"), allow(dead_code))]
    pub(crate) enable_ws: bool,
    pub(crate) readiness: ReadinessHandle,
    pub(crate) readiness_delay_ms: u64,
    pub(crate) max_body_bytes: usize,
    pub(crate) shutdown_grace_secs: u64,
    /// Optional local model store exposing its registry as the `/v1/models` catalog.
    pub(crate) store: Option<Store>,
    pub(crate) metrics: Metrics,
    pub(crate) metrics_enabled: bool,
    /// Bounded broadcast bus for live marketplace SSE clients (D-00.2).
    pub(crate) events: EventBus,
    /// Optional node identity/worker/relay snapshots reported by `/v1/node/status`.
    pub(crate) node_status: Arc<RwLock<NodeStatusSnapshot>>,
}

impl AppState {
    /// Wrap an [`InferenceService`] implementation into shared router state.
    #[must_use]
    pub fn new(inference: Arc<dyn InferenceService>) -> Self {
        Self {
            inference: Some(inference),
            runtime: None,
            marketplace: Arc::new(Mutex::new(MarketplaceCoordinator::with_defaults())),
            max_concurrent_requests: None,
            max_queue: 0,
            queue_timeout: Duration::from_secs(30),
            enable_ws: true,
            readiness: ReadinessHandle::new(Readiness::Ready),
            readiness_delay_ms: 0,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            shutdown_grace_secs: DEFAULT_SHUTDOWN_GRACE_SECS,
            store: None,
            metrics: Metrics::new(),
            metrics_enabled: false,
            events: EventBus::default(),
            node_status: Arc::new(RwLock::new(NodeStatusSnapshot::default())),
        }
    }

    /// Attach optional node identity/worker/relay metadata for `/v1/node/status`.
    #[must_use]
    pub fn with_node_status(mut self, snapshot: NodeStatusSnapshot) -> Self {
        self.node_status = Arc::new(RwLock::new(snapshot));
        self
    }

    /// Cloneable handle for updating node status subsystems at runtime.
    #[must_use]
    pub fn node_status_handle(&self) -> NodeStatusHandle {
        NodeStatusHandle::new(Arc::clone(&self.node_status))
    }

    /// Snapshot the currently configured node metadata overrides.
    #[must_use]
    pub(crate) fn node_status_snapshot(&self) -> NodeStatusSnapshot {
        self.node_status
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Expose Prometheus metrics at `GET /metrics` (disabled by default).
    #[must_use]
    pub fn with_metrics_enabled(mut self, enabled: bool) -> Self {
        self.metrics_enabled = enabled;
        self
    }

    /// Cloneable metrics registry handle for recording custom counters/gauges.
    #[must_use]
    pub fn metrics(&self) -> Metrics {
        self.metrics.clone()
    }

    /// Attach the local model store whose registry backs the `/v1/models` catalog.
    ///
    /// When no store is attached (or its registry has no entries), the server
    /// falls back to advertising only the currently loaded model.
    #[must_use]
    pub fn with_store(mut self, store: Store) -> Self {
        self.store = Some(store);
        self
    }

    /// Set the initial readiness state (defaults to [`Readiness::Ready`]).
    ///
    /// Call [`AppState::readiness_handle`] before moving the state into the
    /// router to flip readiness once the model/listener is ready.
    #[must_use]
    pub fn with_readiness(mut self, readiness: Readiness) -> Self {
        self.readiness = ReadinessHandle::new(readiness);
        self
    }

    /// Share a readiness handle created by the load phase.
    #[must_use]
    pub fn with_readiness_handle(mut self, handle: ReadinessHandle) -> Self {
        self.readiness = handle;
        self
    }

    /// Delay before reporting readiness after the listener starts serving.
    ///
    /// Useful for load balancers / orchestrators that need a warm-up window;
    /// `0` (default) marks readiness immediately.
    #[must_use]
    pub fn with_readiness_delay_ms(mut self, delay_ms: u64) -> Self {
        self.readiness_delay_ms = delay_ms;
        self
    }

    /// Cloneable handle for publishing readiness transitions.
    #[must_use]
    pub fn readiness_handle(&self) -> ReadinessHandle {
        self.readiness.clone()
    }

    /// Maximum accepted request body size in bytes (`0` restores the 1 MiB default).
    #[must_use]
    pub fn with_max_body_bytes(mut self, max_body_bytes: usize) -> Self {
        self.max_body_bytes = if max_body_bytes == 0 {
            DEFAULT_MAX_BODY_BYTES
        } else {
            max_body_bytes
        };
        self
    }

    /// Graceful-shutdown drain window in seconds (`0` disables waiting).
    #[must_use]
    pub fn with_shutdown_grace_secs(mut self, grace_secs: u64) -> Self {
        self.shutdown_grace_secs = grace_secs;
        self
    }

    /// Replace the default marketplace coordinator with a custom instance.
    #[must_use]
    pub fn with_marketplace(mut self, coordinator: MarketplaceCoordinator) -> Self {
        self.marketplace = Arc::new(Mutex::new(coordinator));
        self
    }

    /// Enable the multi-model runtime (lazy loading, LRU eviction, idle
    /// keep-alive, admin load/unload/reload, and LoRA adapter attachment).
    ///
    /// The runtime owns the startup model passed to [`AppState::new`]; the state
    /// drops its extra handle so evicted/unloaded models can be freed.
    #[must_use]
    pub fn with_model_runtime(mut self, runtime: Arc<ModelRuntime>) -> Self {
        self.inference = None;
        self.runtime = Some(runtime);
        self
    }

    /// Canonical id of the default model served when requests omit `model`.
    pub(crate) fn default_model_id(&self) -> &str {
        if let Some(runtime) = &self.runtime {
            return runtime.default_model_id();
        }
        self.inference
            .as_deref()
            .map_or("", InferenceService::model_id)
    }

    fn default_context_length(&self) -> Option<usize> {
        if let Some(service) = &self.inference {
            return service.context_length();
        }
        self.runtime
            .as_ref()
            .and_then(|runtime| runtime.default_context_length())
    }

    /// Resolve the per-request model service (lazy-loading through the runtime
    /// when configured) and return its canonical id.
    pub(crate) async fn resolve_service(
        &self,
        requested: Option<&str>,
    ) -> ApiResult<(String, Arc<dyn InferenceService>)> {
        if let Some(runtime) = &self.runtime {
            let runtime = Arc::clone(runtime);
            let requested = requested.map(str::to_owned);
            return tokio::task::spawn_blocking(move || runtime.resolve(requested.as_deref()))
                .await
                .map_err(|err| ApiError::Server(format!("model loader task panicked: {err}")))?;
        }
        let Some(service) = &self.inference else {
            return Err(ApiError::Server(
                "no inference service is configured".into(),
            ));
        };
        let model_name = resolve_request_model(self, requested)?;
        Ok((model_name, Arc::clone(service)))
    }

    fn loaded_model_count(&self) -> u64 {
        self.runtime.as_ref().map_or_else(
            || u64::from(self.readiness.get() == Readiness::Ready),
            |runtime| runtime.loaded_count() as u64,
        )
    }

    /// Cap the number of in-flight HTTP/HTTPS requests handled concurrently.
    ///
    /// Excess requests are rejected with `429 Too Many Requests` (OpenAI
    /// `rate_limit_error` JSON body + `Retry-After: 1`). Streaming responses
    /// hold their permit until the response body finishes or is dropped.
    /// `/health` probes are always allowed and never consume a permit.
    ///
    /// Passing `0` disables the limit (unlimited in-flight requests), matching
    /// the default when this builder is not called.
    #[must_use]
    pub fn with_max_concurrent_requests(mut self, limit: usize) -> Self {
        self.max_concurrent_requests = (limit > 0).then_some(limit);
        self
    }

    /// Enable a bounded wait queue in front of the concurrency limiter.
    ///
    /// When all `max_concurrent_requests` slots are busy, up to `max_queue`
    /// additional requests wait for up to `timeout_secs`. Queue overflow or
    /// timeout returns `503 Service Unavailable` with a `Retry-After` header.
    /// Passing `max_queue = 0` disables the queue (legacy `429` behavior).
    #[must_use]
    pub fn with_bounded_queue(mut self, max_queue: usize, timeout_secs: u64) -> Self {
        self.max_queue = max_queue;
        self.queue_timeout = Duration::from_secs(timeout_secs.max(1));
        self
    }

    /// Like [`AppState::with_bounded_queue`] but with a sub-second [`Duration`]
    /// (primarily for tests and embedded use).
    #[must_use]
    pub fn with_bounded_queue_timeout(mut self, max_queue: usize, timeout: Duration) -> Self {
        self.max_queue = max_queue;
        self.queue_timeout = timeout.max(Duration::from_millis(1));
        self
    }

    /// Control whether the `/ws/chat` WebSocket endpoint is mounted when the
    /// `ws` Cargo feature is enabled.
    ///
    /// Enabled by default for backward compatibility. When disabled, requests
    /// to `/ws/chat` fall through to `404 Not Found`.
    #[must_use]
    pub fn with_ws_enabled(mut self, enabled: bool) -> Self {
        self.enable_ws = enabled;
        self
    }
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn next_completion_id(prefix: &str) -> String {
    let id = NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-bitos-{id}")
}

/// Convert [`ApiError`] into an OpenAI-formatted JSON HTTP response.
pub(crate) struct HttpApiError(ApiError);

impl From<ApiError> for HttpApiError {
    fn from(err: ApiError) -> Self {
        Self(err)
    }
}

impl IntoResponse for HttpApiError {
    fn into_response(self) -> Response {
        let (status, error_type, param, code) = match &self.0 {
            ApiError::BadRequest(_) => {
                (StatusCode::BAD_REQUEST, "invalid_request_error", None, None)
            }
            ApiError::Unauthorized(_) => {
                (StatusCode::UNAUTHORIZED, "authentication_error", None, None)
            }
            ApiError::RateLimited { .. } => (
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                None,
                None,
            ),
            ApiError::NotFound(_) => (StatusCode::NOT_FOUND, "not_found_error", None, None),
            ApiError::ModelNotFound(_) => (
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                Some("model"),
                Some("model_not_found"),
            ),
            ApiError::Server(_) | ApiError::Infer(_) | ApiError::Net(_) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                None,
                None,
            ),
        };
        let body = ErrorResponse {
            error: ErrorDetail {
                message: self.0.to_string(),
                error_type: error_type.to_owned(),
                param: param.map(str::to_owned),
                code: code.map(str::to_owned),
            },
        };
        (status, Json(body)).into_response()
    }
}

/// Convert an [`ApiError`] into an OpenAI-shaped JSON response (shared with WS).
pub(crate) fn api_error_response(err: ApiError) -> Response {
    HttpApiError(err).into_response()
}

/// Build the OpenAI-compatible Axum [`Router`] with default local-dev security (open auth).
pub fn build_router(state: AppState) -> Router {
    build_router_with_security(state, SecurityConfig::default())
}

/// Build the OpenAI-compatible Axum [`Router`] enforcing Bearer / NIP-98 auth, rate limiting, and timeouts.
#[allow(clippy::too_many_lines)]
pub fn build_router_with_security(state: AppState, security: SecurityConfig) -> Router {
    let sec_state = SecurityState::new(security);
    let max_body_bytes = state.max_body_bytes;
    let metrics = state.metrics.clone();
    let metrics_enabled = state.metrics_enabled;
    let router = Router::new()
        .route("/", get(crate::ui::chat_ui_handler))
        .route("/health", get(health_handler))
        .route("/health/live", get(health_live_handler))
        .route("/health/ready", get(health_ready_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/models/{id}", get(model_handler))
        .route("/v1/admin/status", get(admin_status_handler))
        .route("/v1/admin/models", get(admin_models_handler))
        .route("/v1/admin/models/load", post(admin_load_model_handler))
        .route("/v1/admin/models/unload", post(admin_unload_model_handler))
        .route("/v1/admin/models/reload", post(admin_reload_model_handler))
        .route("/v1/admin/models/lora", post(admin_attach_lora_handler))
        .route("/v1/node/status", get(crate::node::node_status_handler))
        .route(
            "/v1/payments/ledger",
            get(crate::payments::payments_ledger_handler),
        )
        .route("/v1/completions", post(completions_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/embeddings", post(embeddings_handler))
        .route(
            "/v1/marketplace/workers",
            get(crate::marketplace::list_workers).post(crate::marketplace::register_worker),
        )
        .route(
            "/v1/marketplace/workers/{worker_id}",
            delete(crate::marketplace::deregister_worker),
        )
        .route(
            "/v1/marketplace/jobs",
            get(crate::marketplace::list_jobs).post(crate::marketplace::submit_job),
        )
        .route(
            "/v1/marketplace/jobs/{job_id}/complete",
            post(crate::marketplace::complete_job),
        )
        .route(
            "/v1/marketplace/jobs/{job_id}/fail",
            post(crate::marketplace::fail_job),
        )
        .route(
            "/v1/marketplace/jobs/{job_id}/cancel",
            post(crate::marketplace::cancel_job),
        )
        .route(
            "/v1/marketplace/jobs/{job_id}/split-settle",
            post(crate::marketplace::split_settle_job),
        )
        .route(
            "/v1/marketplace/escrow/deposit",
            post(crate::marketplace::deposit),
        )
        .route("/v1/marketplace/tick", post(crate::marketplace::tick))
        .route(
            "/v1/marketplace/events",
            get(crate::events::marketplace_events_sse),
        )
        .route(
            "/v1/marketplace/swarm/jobs",
            get(crate::marketplace::list_swarm_jobs).post(crate::marketplace::submit_swarm_job),
        )
        .route(
            "/v1/marketplace/swarm/jobs/{job_id}",
            get(crate::marketplace::get_swarm_job),
        )
        .route(
            "/v1/marketplace/swarm/jobs/{job_id}/outputs",
            post(crate::marketplace::submit_swarm_chunk_output),
        )
        .route(
            "/v1/marketplace/swarm/jobs/{job_id}/expire",
            post(crate::marketplace::expire_swarm_jobs),
        )
        .route(
            "/v1/marketplace/swarm/jobs/{job_id}/aggregate",
            post(crate::marketplace::aggregate_swarm_job),
        );

    #[cfg(feature = "ws")]
    let router = if state.enable_ws {
        router.route("/ws/chat", get(crate::ws::ws_chat_handler))
    } else {
        router
    };
    let router = if metrics_enabled {
        router.route("/metrics", get(metrics_handler))
    } else {
        router
    };

    // Layer order (inner → outer): body limit → concurrency limiter → security
    // → request-context (request id, access log, 413 normalization).
    let router = router.layer(DefaultBodyLimit::max(max_body_bytes));
    let router = if let Some(limit) = state.max_concurrent_requests {
        let queue_state =
            ConcurrencyState::new(limit, state.max_queue, state.queue_timeout, metrics.clone());
        router.layer(axum::middleware::from_fn_with_state(
            queue_state,
            concurrency_limit_middleware,
        ))
    } else {
        router
    };

    router
        .layer(axum::middleware::from_fn_with_state(
            sec_state,
            security_middleware,
        ))
        .layer(axum::middleware::from_fn_with_state(
            RequestContext {
                max_body_bytes,
                metrics,
            },
            request_context_middleware,
        ))
        .with_state(state)
}

/// Resolve when the process receives SIGINT or SIGTERM (Unix) / Ctrl-C.
pub async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut terminate = signal(SignalKind::terminate());
        let mut interrupt = signal(SignalKind::interrupt());
        match (&mut terminate, &mut interrupt) {
            (Ok(terminate), Ok(interrupt)) => {
                tokio::select! {
                    _ = terminate.recv() => {}
                    _ = interrupt.recv() => {}
                }
            }
            _ => {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

/// Serve a router on a bound listener with graceful shutdown and a drain timeout.
pub(crate) async fn serve_router_with_shutdown<L, F>(
    listener: L,
    router: Router,
    shutdown: F,
    grace_secs: u64,
) -> ApiResult<()>
where
    L: axum::serve::Listener + Send + 'static,
    L::Addr: std::fmt::Debug,
    F: Future<Output = ()> + Send + 'static,
{
    let (shutdown_started_tx, shutdown_started_rx) = tokio::sync::oneshot::channel::<()>();
    let shutdown_trigger = async move {
        shutdown.await;
        let _ = shutdown_started_tx.send(());
    };
    let server = axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_trigger)
        .into_future();
    tokio::pin!(server);
    tokio::select! {
        biased;
        result = server.as_mut() => {
            return result
                .map_err(|err| ApiError::Server(format!("HTTP server exited with error: {err}")));
        }
        _ = shutdown_started_rx => {}
    }
    // Start the drain timeout only after shutdown has been requested; wrapping the
    // entire serve future in `timeout` would terminate a healthy server after
    // `grace_secs` of normal uptime.
    if grace_secs == 0 {
        return server
            .as_mut()
            .await
            .map_err(|err| ApiError::Server(format!("HTTP server exited with error: {err}")));
    }
    if let Ok(result) = tokio::time::timeout(Duration::from_secs(grace_secs), server.as_mut()).await
    {
        result.map_err(|err| ApiError::Server(format!("HTTP server exited with error: {err}")))
    } else {
        tracing::warn!(
            grace_secs,
            "graceful shutdown timed out; dropping remaining connections"
        );
        Ok(())
    }
}

/// Serve the API on an already-bound listener with graceful shutdown support.
pub async fn serve_listener_with_security_and_shutdown<L, F>(
    listener: L,
    state: AppState,
    security: SecurityConfig,
    shutdown: F,
) -> ApiResult<()>
where
    L: axum::serve::Listener + Send + 'static,
    L::Addr: std::fmt::Debug,
    F: Future<Output = ()> + Send + 'static,
{
    let readiness = state.readiness_handle();
    let readiness_delay_ms = state.readiness_delay_ms;
    let grace_secs = state.shutdown_grace_secs;
    let reaper = state
        .runtime
        .as_ref()
        .and_then(super::runtime::ModelRuntime::spawn_idle_reaper);
    let router = build_router_with_security(state, security);
    if readiness_delay_ms == 0 {
        readiness.mark_ready();
    } else {
        let delayed = readiness.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(readiness_delay_ms)).await;
            delayed.mark_ready();
        });
    }
    let result = serve_router_with_shutdown(listener, router, shutdown, grace_secs).await;
    if let Some(reaper) = reaper {
        reaper.abort();
    }
    result
}

/// Bind and serve the OpenAI-compatible HTTP/SSE server with explicit security policy
/// and a caller-provided shutdown signal.
pub async fn serve_with_security_and_shutdown<F>(
    bind_addr: &str,
    state: AppState,
    security: SecurityConfig,
    shutdown: F,
) -> ApiResult<()>
where
    F: Future<Output = ()> + Send + 'static,
{
    let listener = tokio::net::TcpListener::bind(bind_addr)
        .await
        .map_err(|err| ApiError::Server(format!("failed to bind {bind_addr}: {err}")))?;
    serve_listener_with_security_and_shutdown(listener, state, security, shutdown).await
}

/// Bind and serve the OpenAI-compatible HTTP/SSE server with explicit security policy
/// (Bearer API keys, NIP-98 auth, rate limit, request timeout).
pub async fn serve_with_security(
    bind_addr: &str,
    state: AppState,
    security: SecurityConfig,
) -> ApiResult<()> {
    serve_with_security_and_shutdown(bind_addr, state, security, shutdown_signal()).await
}

/// Bind and serve the OpenAI-compatible HTTP/SSE server with default development security.
pub async fn serve(bind_addr: &str, state: AppState) -> ApiResult<()> {
    serve_with_security(bind_addr, state, SecurityConfig::default()).await
}

fn probe_payload(status: &str) -> HealthResponse {
    HealthResponse {
        status: status.to_owned(),
        service: "bitos-ai".to_owned(),
        version: env!("CARGO_PKG_VERSION").to_owned(),
    }
}

/// Backward-compatible readiness summary endpoint (`200` when ready, `503` otherwise).
async fn health_handler(State(state): State<AppState>) -> (StatusCode, Json<HealthResponse>) {
    let readiness = state.readiness.get();
    let code = if readiness == Readiness::Ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    let status = if readiness == Readiness::Ready {
        "ok"
    } else {
        readiness.label()
    };
    (code, Json(probe_payload(status)))
}

/// Liveness probe: always `200` while the process is running.
async fn health_live_handler() -> (StatusCode, Json<HealthResponse>) {
    (StatusCode::OK, Json(probe_payload("ok")))
}

/// Readiness probe: `200 ready` only when the model is loaded and serving.
async fn health_ready_handler(State(state): State<AppState>) -> (StatusCode, Json<HealthResponse>) {
    let readiness = state.readiness.get();
    let code = if readiness == Readiness::Ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (code, Json(probe_payload(readiness.label())))
}

/// Admin status endpoint (`GET /v1/admin/status`, requires `admin` scope).
async fn admin_status_handler(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "status": "ok",
        "service": "bitos-ai",
        "version": env!("CARGO_PKG_VERSION"),
        "model": state.default_model_id(),
        "loaded_models": state.loaded_model_count(),
        "readiness": state.readiness.get().label(),
        "metrics_enabled": state.metrics_enabled,
    }))
}

/// Request body for admin model lifecycle endpoints.
#[derive(Debug, Deserialize)]
struct AdminModelRequest {
    model: String,
    #[serde(default, alias = "adapter")]
    lora_adapter: Option<String>,
}

fn runtime_unavailable() -> HttpApiError {
    ApiError::BadRequest(
        "multi-model runtime is not enabled on this server; start `bitos-ai serve` with multi-model support"
            .into(),
    )
    .into()
}

async fn run_model_op<T>(
    op: impl FnOnce() -> ApiResult<T> + Send + 'static,
) -> Result<T, HttpApiError>
where
    T: Send + 'static,
{
    tokio::task::spawn_blocking(op)
        .await
        .map_err(|err| ApiError::Server(format!("model runtime task panicked: {err}")))?
        .map_err(HttpApiError::from)
}

fn normalize_adapter_path(request: &AdminModelRequest) -> Option<std::path::PathBuf> {
    match request.lora_adapter.as_deref().map(str::trim) {
        None | Some("") => None,
        Some(path) => Some(std::path::PathBuf::from(path)),
    }
}

/// List currently loaded models and runtime policy (`GET /v1/admin/models`).
async fn admin_models_handler(State(state): State<AppState>) -> Json<serde_json::Value> {
    if let Some(runtime) = &state.runtime {
        return Json(serde_json::json!(runtime.status()));
    }
    let status = ModelRuntimeStatus {
        default_model: state.default_model_id().to_owned(),
        max_loaded_models: 1,
        keep_alive_secs: None,
        loaded: vec![crate::runtime::LoadedModelStatus {
            id: state.default_model_id().to_owned(),
            adapter: None,
            idle_secs: 0,
            age_secs: 0,
        }],
    };
    Json(serde_json::json!(status))
}

/// Load a model into the runtime (`POST /v1/admin/models/load`).
async fn admin_load_model_handler(
    State(state): State<AppState>,
    Json(request): Json<AdminModelRequest>,
) -> Result<Json<serde_json::Value>, HttpApiError> {
    let Some(runtime) = state.runtime.clone() else {
        return Err(runtime_unavailable());
    };
    let adapter = normalize_adapter_path(&request);
    let model = request.model;
    let status = run_model_op(move || runtime.load(&model, adapter.as_deref())).await?;
    Ok(Json(serde_json::json!(status)))
}

/// Unload a model from the runtime (`POST /v1/admin/models/unload`).
async fn admin_unload_model_handler(
    State(state): State<AppState>,
    Json(request): Json<AdminModelRequest>,
) -> Result<Json<serde_json::Value>, HttpApiError> {
    let Some(runtime) = state.runtime.clone() else {
        return Err(runtime_unavailable());
    };
    let model = request.model;
    let model_for_error = model.clone();
    let removed = run_model_op(move || runtime.unload(&model)).await?;
    if !removed {
        return Err(ApiError::NotFound(format!("model `{model_for_error}` is not loaded")).into());
    }
    let status = state
        .runtime
        .as_ref()
        .map(|runtime| runtime.status())
        .map_or_else(
            || serde_json::json!({"unloaded": model_for_error}),
            |status| serde_json::json!(status),
        );
    Ok(Json(status))
}

/// Reload a model in place (`POST /v1/admin/models/reload`).
async fn admin_reload_model_handler(
    State(state): State<AppState>,
    Json(request): Json<AdminModelRequest>,
) -> Result<Json<serde_json::Value>, HttpApiError> {
    let Some(runtime) = state.runtime.clone() else {
        return Err(runtime_unavailable());
    };
    let adapter = normalize_adapter_path(&request);
    let model = request.model;
    let status = run_model_op(move || runtime.reload(&model, adapter.as_deref())).await?;
    Ok(Json(serde_json::json!(status)))
}

/// Attach a `.btla` LoRA adapter to a model (`POST /v1/admin/models/lora`).
async fn admin_attach_lora_handler(
    State(state): State<AppState>,
    Json(request): Json<AdminModelRequest>,
) -> Result<Json<serde_json::Value>, HttpApiError> {
    let Some(runtime) = state.runtime.clone() else {
        return Err(runtime_unavailable());
    };
    let Some(adapter) = normalize_adapter_path(&request) else {
        return Err(ApiError::BadRequest(
            "field `lora_adapter` (alias `adapter`) is required".into(),
        )
        .into());
    };
    let model = request.model;
    let status = run_model_op(move || runtime.attach_lora(&model, &adapter)).await?;
    Ok(Json(serde_json::json!(status)))
}

/// Prometheus metrics scrape endpoint (`GET /metrics`, enabled with `--enable-metrics`).
async fn metrics_handler(State(state): State<AppState>) -> Response {
    let loaded_models = state.loaded_model_count();
    let body = state.metrics.render(loaded_models);
    (
        StatusCode::OK,
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

fn loaded_model_object(state: &AppState) -> ModelObject {
    ModelObject {
        id: state.default_model_id().to_owned(),
        object: "model".to_owned(),
        created: unix_timestamp(),
        owned_by: "bitos-ai".to_owned(),
        context_length: state.default_context_length(),
        quantization: None,
        size_bytes: None,
    }
}

fn model_object_from_entry(entry: &ModelManifestEntry, state: &AppState) -> ModelObject {
    let context_length = entry.max_seq_len.or_else(|| {
        (entry.id == state.default_model_id())
            .then(|| state.default_context_length())
            .flatten()
    });
    ModelObject {
        id: entry.id.clone(),
        object: "model".to_owned(),
        created: entry.created_at.unwrap_or(0),
        owned_by: "bitos-ai".to_owned(),
        context_length,
        quantization: entry.quantization.clone(),
        size_bytes: entry.size_bytes,
    }
}

fn list_store_models(state: &AppState) -> ApiResult<Vec<ModelManifestEntry>> {
    let Some(store) = &state.store else {
        return Ok(Vec::new());
    };
    store
        .list_models()
        .map_err(|err| ApiError::Server(format!("failed to read model store registry: {err}")))
}

/// Validate a request's optional `model` field against the store catalog or the
/// currently loaded model, returning the canonical model identifier.
fn resolve_request_model(state: &AppState, requested: Option<&str>) -> ApiResult<String> {
    let loaded = state.default_model_id();
    let Some(requested) = requested else {
        return Ok(loaded.to_owned());
    };
    if requested == loaded {
        return Ok(loaded.to_owned());
    }
    if let Some(store) = &state.store {
        let entry = store.get_model(requested).map_err(|err| {
            ApiError::Server(format!("failed to read model store registry: {err}"))
        })?;
        if let Some(entry) = entry {
            return Ok(entry.id);
        }
    }
    Err(ApiError::ModelNotFound(requested.to_owned()))
}

async fn models_handler(
    State(state): State<AppState>,
) -> Result<Json<ModelsListResponse>, HttpApiError> {
    let entries = list_store_models(&state)?;
    let data = if entries.is_empty() {
        vec![loaded_model_object(&state)]
    } else {
        entries
            .iter()
            .map(|entry| model_object_from_entry(entry, &state))
            .collect()
    };
    Ok(Json(ModelsListResponse {
        object: "list".to_owned(),
        data,
    }))
}

async fn model_handler(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<ModelObject>, HttpApiError> {
    if let Some(store) = &state.store {
        let entry = store.get_model(&id).map_err(|err| {
            ApiError::Server(format!("failed to read model store registry: {err}"))
        })?;
        if let Some(entry) = entry {
            return Ok(Json(model_object_from_entry(&entry, &state)));
        }
    }
    if id == state.default_model_id() {
        return Ok(Json(loaded_model_object(&state)));
    }
    Err(ApiError::ModelNotFound(id).into())
}

/// Validate optional sampling overrides that are not already checked by the
/// inference engine, returning an OpenAI `invalid_request_error` (400) on bad input.
fn validate_sampling_overrides(
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
) -> ApiResult<()> {
    if min_p.is_some_and(|value| !value.is_finite() || !(0.0..1.0).contains(&value)) {
        return Err(ApiError::BadRequest(
            "min_p must be finite and in [0.0, 1.0)".into(),
        ));
    }
    if repetition_penalty.is_some_and(|value| !value.is_finite() || value <= 0.0) {
        return Err(ApiError::BadRequest(
            "repetition_penalty must be finite and > 0.0".into(),
        ));
    }
    Ok(())
}

fn error_sse_event(message: String) -> Event {
    let payload = ErrorResponse {
        error: ErrorDetail {
            message,
            error_type: "server_error".to_owned(),
            param: None,
            code: None,
        },
    };
    let data = serde_json::to_string(&payload).unwrap_or_else(|_| {
        r#"{"error":{"message":"stream error","type":"server_error"}}"#.to_owned()
    });
    Event::default().data(data)
}

fn json_data_event<T: serde::Serialize>(value: &T) -> Event {
    match serde_json::to_string(value) {
        Ok(data) => Event::default().data(data),
        Err(err) => error_sse_event(format!("failed to serialize SSE chunk: {err}")),
    }
}

struct CompletionSseState {
    stream: TokenStream,
    req_id: String,
    created: u64,
    model_name: String,
    pending: VecDeque<Result<Event, Infallible>>,
    finished: bool,
    done_sent: bool,
    metrics: Metrics,
}

impl CompletionSseState {
    fn new(
        stream: TokenStream,
        req_id: String,
        created: u64,
        model_name: String,
        metrics: Metrics,
    ) -> Self {
        Self {
            stream,
            req_id,
            created,
            model_name,
            pending: VecDeque::new(),
            finished: false,
            done_sent: false,
            metrics,
        }
    }

    fn push_chunk(&mut self, text: String, finish_reason: Option<String>) {
        let chunk = CompletionChunk {
            id: self.req_id.clone(),
            object: "text_completion".to_owned(),
            created: self.created,
            model: self.model_name.clone(),
            choices: vec![CompletionChunkChoice {
                text,
                index: 0,
                finish_reason,
            }],
        };
        self.pending.push_back(Ok(json_data_event(&chunk)));
    }

    async fn next_event(&mut self) -> Option<Result<Event, Infallible>> {
        loop {
            if let Some(event) = self.pending.pop_front() {
                return Some(event);
            }
            if self.done_sent {
                return None;
            }
            if self.finished {
                self.done_sent = true;
                return Some(Ok(Event::default().data("[DONE]")));
            }
            match self.stream.next().await {
                Some(Ok(chunk)) => {
                    let StreamChunk {
                        token_id,
                        text_delta,
                        stop_reason,
                    } = chunk;
                    if token_id.is_some() || !text_delta.is_empty() {
                        self.metrics.add_tokens(&self.model_name, "completion", 1);
                    }
                    if !text_delta.is_empty() {
                        self.push_chunk(text_delta, None);
                    }
                    if let Some(reason) = stop_reason {
                        self.push_chunk(String::new(), Some(finish_reason_str(&reason).to_owned()));
                        self.finished = true;
                    }
                }
                Some(Err(err)) => {
                    self.pending.push_back(Ok(error_sse_event(err.to_string())));
                    self.finished = true;
                }
                None => {
                    self.push_chunk(String::new(), Some("stop".to_owned()));
                    self.finished = true;
                }
            }
        }
    }
}

fn build_completion_sse_response(
    req_id: String,
    created: u64,
    model_name: String,
    token_stream: TokenStream,
    metrics: Metrics,
) -> Response {
    let state = CompletionSseState::new(token_stream, req_id, created, model_name.clone(), metrics);
    let event_stream = stream::unfold(Some(state), |maybe_state| async move {
        let mut state = maybe_state?;
        let event = state.next_event().await?;
        Some((event, Some(state)))
    });
    with_response_model(
        Sse::new(event_stream)
            .keep_alive(KeepAlive::default())
            .into_response(),
        model_name,
    )
}

struct ChatSseState {
    stream: TokenStream,
    req_id: String,
    created: u64,
    model_name: String,
    pending: VecDeque<Result<Event, Infallible>>,
    finished: bool,
    done_sent: bool,
    metrics: Metrics,
}

impl ChatSseState {
    fn new(
        token_stream: TokenStream,
        req_id: String,
        created: u64,
        model_name: String,
        metrics: Metrics,
    ) -> Self {
        let mut pending = VecDeque::new();
        let role_chunk = ChatCompletionChunk {
            id: req_id.clone(),
            object: "chat.completion.chunk".to_owned(),
            created,
            model: model_name.clone(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatChunkDelta {
                    role: Some("assistant".to_owned()),
                    content: None,
                },
                finish_reason: None,
            }],
        };
        pending.push_back(Ok(json_data_event(&role_chunk)));
        Self {
            stream: token_stream,
            req_id,
            created,
            model_name,
            pending,
            finished: false,
            done_sent: false,
            metrics,
        }
    }

    fn push_chunk(&mut self, content: Option<String>, finish_reason: Option<String>) {
        let chunk = ChatCompletionChunk {
            id: self.req_id.clone(),
            object: "chat.completion.chunk".to_owned(),
            created: self.created,
            model: self.model_name.clone(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatChunkDelta {
                    role: None,
                    content,
                },
                finish_reason,
            }],
        };
        self.pending.push_back(Ok(json_data_event(&chunk)));
    }

    async fn next_event(&mut self) -> Option<Result<Event, Infallible>> {
        loop {
            if let Some(event) = self.pending.pop_front() {
                return Some(event);
            }
            if self.done_sent {
                return None;
            }
            if self.finished {
                self.done_sent = true;
                return Some(Ok(Event::default().data("[DONE]")));
            }
            match self.stream.next().await {
                Some(Ok(chunk)) => {
                    let StreamChunk {
                        token_id,
                        text_delta,
                        stop_reason,
                    } = chunk;
                    if token_id.is_some() || !text_delta.is_empty() {
                        self.metrics.add_tokens(&self.model_name, "completion", 1);
                    }
                    if !text_delta.is_empty() {
                        self.push_chunk(Some(text_delta), None);
                    }
                    if let Some(reason) = stop_reason {
                        self.push_chunk(None, Some(finish_reason_str(&reason).to_owned()));
                        self.finished = true;
                    }
                }
                Some(Err(err)) => {
                    self.pending.push_back(Ok(error_sse_event(err.to_string())));
                    self.finished = true;
                }
                None => {
                    self.push_chunk(None, Some("stop".to_owned()));
                    self.finished = true;
                }
            }
        }
    }
}

fn build_chat_sse_response(
    req_id: String,
    created: u64,
    model_name: String,
    token_stream: TokenStream,
    metrics: Metrics,
) -> Response {
    let state = ChatSseState::new(token_stream, req_id, created, model_name.clone(), metrics);
    let event_stream = stream::unfold(Some(state), |maybe_state| async move {
        let mut state = maybe_state?;
        let event = state.next_event().await?;
        Some((event, Some(state)))
    });
    with_response_model(
        Sse::new(event_stream)
            .keep_alive(KeepAlive::default())
            .into_response(),
        model_name,
    )
}

async fn completions_handler(
    State(state): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> Result<Response, HttpApiError> {
    if req.prompt.is_empty() {
        return Err(ApiError::BadRequest("prompt must not be empty".into()).into());
    }
    validate_sampling_overrides(req.min_p, req.repetition_penalty)?;

    let (model_name, service) = state.resolve_service(req.model.as_deref()).await?;
    let stream_mode = req.stream.unwrap_or(false);
    let sampling = req.to_sampling_config();
    let req_id = next_completion_id("cmpl");
    let created = unix_timestamp();

    if stream_mode {
        let token_stream = service.complete_stream(&req.prompt, &sampling)?;
        return Ok(build_completion_sse_response(
            req_id,
            created,
            model_name,
            token_stream,
            state.metrics.clone(),
        ));
    }

    let prompt = req.prompt;
    let svc = Arc::clone(&service);

    // Rule #7: offload compute to blocking thread pool.
    let output = tokio::task::spawn_blocking(move || svc.complete(&prompt, &sampling))
        .await
        .map_err(|err| ApiError::Server(format!("inference worker panicked: {err}")))??;

    state
        .metrics
        .add_tokens(&model_name, "prompt", output.prompt_tokens);
    state
        .metrics
        .add_tokens(&model_name, "completion", output.generated_tokens);
    let response = Json(CompletionResponse {
        id: req_id,
        object: "text_completion".to_owned(),
        created,
        model: model_name.clone(),
        choices: vec![CompletionChoice {
            text: output.text,
            index: 0,
            finish_reason: finish_reason_str(&output.stop_reason).to_owned(),
        }],
        usage: UsageInfo {
            prompt_tokens: output.prompt_tokens,
            completion_tokens: output.generated_tokens,
            total_tokens: output.prompt_tokens + output.generated_tokens,
        },
    })
    .into_response();
    Ok(with_response_model(response, model_name))
}

async fn chat_completions_handler(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<Response, HttpApiError> {
    if req.messages.is_empty() {
        return Err(ApiError::BadRequest("messages must not be empty".into()).into());
    }
    validate_sampling_overrides(req.min_p, req.repetition_penalty)?;

    let (model_name, service) = state.resolve_service(req.model.as_deref()).await?;
    let stream_mode = req.stream.unwrap_or(false);
    let sampling = req.to_sampling_config();
    let messages: Vec<ServiceChatMessage> = req
        .messages
        .into_iter()
        .map(|m| ServiceChatMessage {
            role: m.role,
            content: m.content,
        })
        .collect();

    if stream_mode {
        let token_stream = service.chat_stream(&messages, &sampling)?;
        return Ok(build_chat_sse_response(
            next_completion_id("chatcmpl"),
            unix_timestamp(),
            model_name,
            token_stream,
            state.metrics.clone(),
        ));
    }

    let svc = Arc::clone(&service);

    // Rule #7: offload compute to blocking thread pool.
    let output = tokio::task::spawn_blocking(move || svc.chat_complete(&messages, &sampling))
        .await
        .map_err(|err| ApiError::Server(format!("inference worker panicked: {err}")))??;

    let req_id = next_completion_id("chatcmpl");
    let created = unix_timestamp();
    let finish_reason = finish_reason_str(&output.stop_reason).to_owned();
    state
        .metrics
        .add_tokens(&model_name, "prompt", output.prompt_tokens);
    state
        .metrics
        .add_tokens(&model_name, "completion", output.generated_tokens);

    let response = Json(ChatCompletionResponse {
        id: req_id,
        object: "chat.completion".to_owned(),
        created,
        model: model_name.clone(),
        choices: vec![ChatChoice {
            index: 0,
            message: OpenAiChatMessage {
                role: "assistant".to_owned(),
                content: output.text,
            },
            finish_reason,
        }],
        usage: UsageInfo {
            prompt_tokens: output.prompt_tokens,
            completion_tokens: output.generated_tokens,
            total_tokens: output.prompt_tokens + output.generated_tokens,
        },
    })
    .into_response();
    Ok(with_response_model(response, model_name))
}

async fn embeddings_handler(
    State(state): State<AppState>,
    Json(req): Json<EmbeddingRequest>,
) -> Result<Response, HttpApiError> {
    let texts = req.input.into_texts();
    if texts.is_empty() {
        return Err(ApiError::BadRequest("input must not be empty".into()).into());
    }
    if let Some((index, _)) = texts.iter().enumerate().find(|(_, text)| text.is_empty()) {
        return Err(
            ApiError::BadRequest(format!("input at index {index} must not be empty")).into(),
        );
    }
    let pooling = match req.pooling.as_deref() {
        Some(raw) => {
            EmbeddingPooling::parse(raw).map_err(|err| ApiError::BadRequest(err.to_string()))?
        }
        None => EmbeddingPooling::default(),
    };
    let config = EmbeddingConfig {
        pooling,
        normalize: req.normalize.unwrap_or(true),
        max_seq_len: None,
    };

    let (model_name, service) = state.resolve_service(req.model.as_deref()).await?;
    let svc = Arc::clone(&service);
    let input_count = texts.len();

    // Rule #7: offload compute to blocking thread pool.
    let output = tokio::task::spawn_blocking(move || svc.embed(&texts, &config))
        .await
        .map_err(|err| ApiError::Server(format!("embedding worker panicked: {err}")))??;

    state
        .metrics
        .add_tokens(&model_name, "prompt", output.prompt_tokens);
    let data = output
        .embeddings
        .into_iter()
        .enumerate()
        .map(|(index, embedding)| EmbeddingObject {
            object: "embedding".to_owned(),
            embedding,
            index,
        })
        .collect::<Vec<_>>();
    if data.len() != input_count {
        return Err(ApiError::Server(format!(
            "embedding service returned {} vectors for {input_count} inputs",
            data.len()
        ))
        .into());
    }
    let response = Json(EmbeddingResponse {
        object: "list".to_owned(),
        data,
        model: model_name.clone(),
        usage: EmbeddingUsage {
            prompt_tokens: output.prompt_tokens,
            total_tokens: output.prompt_tokens,
        },
    })
    .into_response();
    Ok(with_response_model(response, model_name))
}

#[cfg(test)]
mod tests {
    use axum::body::Body;
    use axum::http::{Method, Request, StatusCode};
    use bitos_ai_infer::{GenerationOutput, InferError, SamplingConfig, StopReason};
    use bitos_ai_model::{ModelConfig, TransformerLM};
    use bitos_ai_tokenizer::{ByteLevelTokenizer, Tokenizer};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    use super::*;
    use crate::service::LocalInferenceService;

    fn test_state() -> AppState {
        let tok = Arc::new(ByteLevelTokenizer::new());
        let cfg = ModelConfig {
            vocab_size: tok.vocab_size(),
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 64,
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

    #[tokio::test]
    async fn ws_route_disabled_returns_404() {
        let app = build_router(test_state().with_ws_enabled(false));
        let res = app
            .oneshot(Request::get("/ws/chat").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::NOT_FOUND);
    }

    #[cfg(feature = "ws")]
    #[tokio::test]
    async fn ws_route_is_mounted_by_default_and_when_explicitly_enabled() {
        for app in [
            test_router(),
            build_router(test_state().with_ws_enabled(true)),
        ] {
            let res = app
                .oneshot(Request::get("/ws/chat").body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_ne!(
                res.status(),
                StatusCode::NOT_FOUND,
                "non-upgrade GET /ws/chat should hit the WS handler, not 404"
            );
        }
    }

    #[cfg(not(feature = "ws"))]
    #[tokio::test]
    async fn ws_route_is_not_mounted_without_ws_feature() {
        let res = test_router()
            .oneshot(Request::get("/ws/chat").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn serve_with_security_rejects_invalid_bind_address() {
        let result = serve_with_security(
            "not-a-valid-socket-address",
            test_state(),
            SecurityConfig::default(),
        )
        .await;
        assert!(matches!(result, Err(ApiError::Server(_))));
    }

    #[tokio::test]
    async fn health_and_models_endpoints_return_openai_json() {
        let app = test_router();

        let health_res = app
            .clone()
            .oneshot(Request::get("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(health_res.status(), StatusCode::OK);
        let bytes = health_res.into_body().collect().await.unwrap().to_bytes();
        let health: HealthResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(health.status, "ok");
        assert_eq!(health.service, "bitos-ai");

        let models_res = app
            .clone()
            .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(models_res.status(), StatusCode::OK);
        let bytes = models_res.into_body().collect().await.unwrap().to_bytes();
        let models: ModelsListResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(models.object, "list");
        assert_eq!(models.data.len(), 1);
        assert_eq!(models.data[0].id, "bitos-nano-test");
        assert_eq!(models.data[0].context_length, Some(64));

        // Legacy single-model clients can still address the loaded model by id.
        let one = app
            .clone()
            .oneshot(
                Request::get("/v1/models/bitos-nano-test")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(one.status(), StatusCode::OK);
        let bytes = one.into_body().collect().await.unwrap().to_bytes();
        let one: ModelObject = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(one.id, "bitos-nano-test");
        assert_eq!(one.context_length, Some(64));

        let unknown = app
            .oneshot(
                Request::get("/v1/models/not-a-model")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unknown.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn store_catalog_backs_models_endpoint_and_request_validation() {
        use std::collections::BTreeMap;

        use bitos_ai_store::{ImportRequest, Store};

        let nanos = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let root = std::env::temp_dir().join(format!(
            "bitos-ai-api-catalog-{}-{nanos}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let cfg = ModelConfig {
            vocab_size: 263,
            d_model: 16,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 32,
            max_seq_len: 128,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        let weights = root.join("nano.safetensors");
        let model = TransformerLM::new(cfg.clone(), 7).unwrap();
        let mut metadata = BTreeMap::new();
        cfg.insert_safetensors_metadata(&mut metadata).unwrap();
        model.save_safetensors(&weights, &metadata).unwrap();

        let store = Store::from_home(root.join("home"));
        store
            .import_file(
                &weights,
                ImportRequest {
                    id: "alpha".to_owned(),
                    quantization: Some("q8_0".to_owned()),
                    ..ImportRequest::default()
                },
            )
            .unwrap();
        store
            .import_file(
                &weights,
                ImportRequest {
                    id: "beta".to_owned(),
                    ..ImportRequest::default()
                },
            )
            .unwrap();

        let app = build_router(test_state().with_store(store.clone()));

        let models_res = app
            .clone()
            .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(models_res.status(), StatusCode::OK);
        let bytes = models_res.into_body().collect().await.unwrap().to_bytes();
        let models: ModelsListResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(models.object, "list");
        let catalog_ids: Vec<String> = store
            .list_models()
            .unwrap()
            .into_iter()
            .map(|entry| entry.id)
            .collect();
        assert_eq!(catalog_ids, vec!["alpha", "beta"]);
        assert_eq!(
            models
                .data
                .iter()
                .map(|model| model.id.clone())
                .collect::<Vec<_>>(),
            catalog_ids
        );
        assert_eq!(models.data[0].context_length, Some(128));
        assert_eq!(models.data[0].quantization.as_deref(), Some("q8_0"));
        assert!(models.data[0].size_bytes.unwrap() > 0);
        assert_eq!(models.data[1].context_length, Some(128));
        assert!(models.data[1].quantization.is_none());

        let single = app
            .clone()
            .oneshot(
                Request::get("/v1/models/alpha")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(single.status(), StatusCode::OK);
        let bytes = single.into_body().collect().await.unwrap().to_bytes();
        let single: ModelObject = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(single.id, "alpha");
        assert_eq!(single.context_length, Some(128));
        assert_eq!(single.quantization.as_deref(), Some("q8_0"));

        // A catalog model id is accepted and echoed in the completion response.
        let chat_request = Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"alpha","messages":[{"role":"user","content":"Hi"}],"max_tokens":2,"temperature":0.0}"#,
            ))
            .unwrap();
        let chat_reply = app.clone().oneshot(chat_request).await.unwrap();
        assert_eq!(chat_reply.status(), StatusCode::OK);
        let bytes = chat_reply.into_body().collect().await.unwrap().to_bytes();
        let chat: ChatCompletionResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(chat.model, "alpha");
        assert!(chat.usage.completion_tokens <= 2);

        // The loaded model id stays valid even when it is not in the store catalog.
        let loaded_request = Request::post("/v1/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"bitos-nano-test","prompt":"Hi","max_tokens":2,"temperature":0.0}"#,
            ))
            .unwrap();
        let loaded_reply = app.clone().oneshot(loaded_request).await.unwrap();
        assert_eq!(loaded_reply.status(), StatusCode::OK);
        let bytes = loaded_reply.into_body().collect().await.unwrap().to_bytes();
        let loaded: CompletionResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(loaded.model, "bitos-nano-test");

        // Unknown models return OpenAI-shaped 404 model_not_found everywhere.
        let missing_res = app
            .clone()
            .oneshot(
                Request::get("/v1/models/missing")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(missing_res.status(), StatusCode::NOT_FOUND);
        let bytes = missing_res.into_body().collect().await.unwrap().to_bytes();
        let err: ErrorResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(err.error.error_type, "invalid_request_error");
        assert_eq!(err.error.param.as_deref(), Some("model"));
        assert_eq!(err.error.code.as_deref(), Some("model_not_found"));

        for (path, payload) in [
            (
                "/v1/chat/completions",
                r#"{"model":"missing","messages":[{"role":"user","content":"Hi"}],"max_tokens":2}"#,
            ),
            (
                "/v1/completions",
                r#"{"model":"missing","prompt":"Hi","max_tokens":2}"#,
            ),
        ] {
            let res = app
                .clone()
                .oneshot(
                    Request::post(path)
                        .header("content-type", "application/json")
                        .body(Body::from(payload))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(res.status(), StatusCode::NOT_FOUND, "{path}");
            let bytes = res.into_body().collect().await.unwrap().to_bytes();
            let err: ErrorResponse = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(err.error.error_type, "invalid_request_error", "{path}");
            assert_eq!(err.error.param.as_deref(), Some("model"), "{path}");
            assert_eq!(err.error.code.as_deref(), Some("model_not_found"), "{path}");
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn chat_ui_is_served_at_root_with_security_headers() {
        let app = test_router();
        let res = app
            .oneshot(Request::get("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let content_type = res
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default();
        assert!(
            content_type.starts_with("text/html"),
            "unexpected content-type: {content_type}"
        );
        assert_eq!(
            res.headers()
                .get("x-content-type-options")
                .and_then(|v| v.to_str().ok()),
            Some("nosniff")
        );
        assert!(res.headers().get("content-security-policy").is_some());
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(
            std::str::from_utf8(&bytes).unwrap(),
            crate::ui::CHAT_UI_HTML
        );
        assert!(crate::ui::CHAT_UI_HTML.contains("/v1/chat/completions"));
        assert!(crate::ui::CHAT_UI_HTML.contains("/v1/models"));

        let head = test_router()
            .oneshot(Request::head("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(head.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn chat_ui_stays_public_when_auth_is_enabled() {
        let sec = SecurityConfig {
            bearer_api_keys: vec!["secret-bitos-key".to_owned()],
            enable_nip98_auth: false,
            rate_limit_rpm: Some(1),
            request_timeout_secs: 30,
            ..SecurityConfig::default()
        };
        let app = build_router_with_security(test_state(), sec);

        // The static UI page is reachable without credentials and does not
        // consume the per-client rate-limit budget.
        for _ in 0..2 {
            let page = app
                .clone()
                .oneshot(Request::get("/").body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(page.status(), StatusCode::OK);
        }

        // API routes still require auth.
        let unauth = app
            .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn completions_and_chat_completions_json_and_sse() {
        let app = test_router();

        // 1. POST /v1/completions
        let cmpl_req = Request::post("/v1/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"prompt":"Hello BitOS","max_tokens":4,"temperature":0.0}"#,
            ))
            .unwrap();
        let cmpl_response = app.clone().oneshot(cmpl_req).await.unwrap();
        assert_eq!(cmpl_response.status(), StatusCode::OK);
        let bytes = cmpl_response
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes();
        let cmpl: CompletionResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(cmpl.object, "text_completion");
        assert_eq!(cmpl.choices.len(), 1);
        assert!(cmpl.usage.completion_tokens <= 4);

        // 2. POST /v1/chat/completions (non-streaming JSON with Lao + EN)
        let chat_req = Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"messages":[{"role":"user","content":"ສະບາຍດີ Hello"}],"max_tokens":4,"temperature":0.0}"#,
            ))
            .unwrap();
        let chat_response = app.clone().oneshot(chat_req).await.unwrap();
        assert_eq!(chat_response.status(), StatusCode::OK);
        let bytes = chat_response
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes();
        let chat: ChatCompletionResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(chat.object, "chat.completion");
        assert_eq!(chat.choices[0].message.role, "assistant");

        // 3. POST /v1/chat/completions (SSE stream: true)
        let sse_req = Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":3,"temperature":0.0,"stream":true}"#,
            ))
            .unwrap();
        let sse_response = app.clone().oneshot(sse_req).await.unwrap();
        assert_eq!(sse_response.status(), StatusCode::OK);
        let body_str = String::from_utf8(
            sse_response
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap();
        assert!(body_str.contains("chat.completion.chunk"));
        assert!(body_str.contains("data: [DONE]"));

        // 3b. POST /v1/completions (SSE stream: true)
        let cmpl_sse_req = Request::post("/v1/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"prompt":"Hello BitOS","max_tokens":3,"temperature":0.0,"stream":true}"#,
            ))
            .unwrap();
        let cmpl_sse_response = app.clone().oneshot(cmpl_sse_req).await.unwrap();
        assert_eq!(cmpl_sse_response.status(), StatusCode::OK);
        let cmpl_body = String::from_utf8(
            cmpl_sse_response
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap();
        assert!(cmpl_body.contains("text_completion"));
        assert!(cmpl_body.contains("data: [DONE]"));

        // 4. Empty messages -> 400 Bad Request
        let bad_req = Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"messages":[]}"#))
            .unwrap();
        let bad_response = app.oneshot(bad_req).await.unwrap();
        assert_eq!(bad_response.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn embeddings_endpoint_returns_deterministic_openai_json() {
        let app = test_router();
        let request = Request::post("/v1/embeddings")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"input":["BitOS Intelligence","ສະບາຍດີ ພາສາລາວ"],"pooling":"mean","normalize":true}"#,
            ))
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let first: EmbeddingResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(first.object, "list");
        assert_eq!(first.model, "bitos-nano-test");
        assert_eq!(first.data.len(), 2);
        assert_eq!(first.data[0].object, "embedding");
        assert_eq!(first.data[0].index, 0);
        assert_eq!(first.data[1].index, 1);
        assert_eq!(first.data[0].embedding.len(), 32);
        assert!(first.usage.prompt_tokens > 0);
        assert_eq!(first.usage.total_tokens, first.usage.prompt_tokens);
        for item in &first.data {
            let norm = item
                .embedding
                .iter()
                .map(|value| value * value)
                .sum::<f32>()
                .sqrt();
            assert!((norm - 1.0).abs() < 1e-4);
        }

        // Same request yields identical vectors.
        let second_req = Request::post("/v1/embeddings")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"input":["BitOS Intelligence","ສະບາຍດີ ພາສາລາວ"],"pooling":"mean","normalize":true}"#,
            ))
            .unwrap();
        let second_reply = app.clone().oneshot(second_req).await.unwrap();
        let bytes = second_reply.into_body().collect().await.unwrap().to_bytes();
        let second: EmbeddingResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(first.data, second.data);

        // Single-string input is accepted and non-normalized vectors are returned when asked.
        let single_req = Request::post("/v1/embeddings")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"input":"single text","normalize":false,"pooling":"last_token"}"#,
            ))
            .unwrap();
        let single_reply = app.clone().oneshot(single_req).await.unwrap();
        assert_eq!(single_reply.status(), StatusCode::OK);
        let bytes = single_reply.into_body().collect().await.unwrap().to_bytes();
        let single: EmbeddingResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(single.data.len(), 1);
        assert_eq!(single.data[0].index, 0);

        // Validation and model errors use OpenAI error shapes.
        let empty_req = Request::post("/v1/embeddings")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"input":[]}"#))
            .unwrap();
        let empty_reply = app.clone().oneshot(empty_req).await.unwrap();
        assert_eq!(empty_reply.status(), StatusCode::BAD_REQUEST);

        let missing = Request::post("/v1/embeddings")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"model":"missing","input":"hello"}"#))
            .unwrap();
        let missing_reply = app.oneshot(missing).await.unwrap();
        assert_eq!(missing_reply.status(), StatusCode::NOT_FOUND);
    }

    fn encode_base64_for_test(bytes: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let b0 = u32::from(chunk[0]);
            let b1 = if chunk.len() > 1 {
                u32::from(chunk[1])
            } else {
                0
            };
            let b2 = if chunk.len() > 2 {
                u32::from(chunk[2])
            } else {
                0
            };
            let triple = (b0 << 16) | (b1 << 8) | b2;
            out.push(char::from(TABLE[((triple >> 18) & 0x3F) as usize]));
            out.push(char::from(TABLE[((triple >> 12) & 0x3F) as usize]));
            out.push(if chunk.len() > 1 {
                char::from(TABLE[((triple >> 6) & 0x3F) as usize])
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                char::from(TABLE[(triple & 0x3F) as usize])
            } else {
                '='
            });
        }
        out
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn enforces_bearer_nip98_401_and_rate_limit_429() {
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
            Arc::new(LocalInferenceService::new("bitos-sec-test", model, tok));

        let sec = SecurityConfig {
            bearer_api_keys: vec!["secret-bitos-key".to_owned()],
            enable_nip98_auth: true,
            rate_limit_rpm: Some(2),
            request_timeout_secs: 30,
            ..SecurityConfig::default()
        };
        let app = build_router_with_security(AppState::new(svc), sec);

        // /health is always accessible without auth.
        let health = app
            .clone()
            .oneshot(Request::get("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(health.status(), StatusCode::OK);

        // Missing auth -> 401.
        let unauth = app
            .clone()
            .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        // Valid Bearer -> 200 (1/2) & 200 (2/2), then 3rd -> 429 Too Many Requests.
        for expected in [
            StatusCode::OK,
            StatusCode::OK,
            StatusCode::TOO_MANY_REQUESTS,
        ] {
            let r = app
                .clone()
                .oneshot(
                    Request::get("/v1/models")
                        .header("authorization", "Bearer secret-bitos-key")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(r.status(), expected);
        }

        // Valid NIP-98 kind: 27235 (signed BIP340 event) -> 200 OK (separate bucket from Bearer).
        let nostr_keys = bitos_ai_net::nostr::NostrKeypair::generate_seeded(0x5151);
        let nip98_event = bitos_ai_net::nostr::NostrEvent::new_signed(
            &nostr_keys,
            27235,
            vec![
                vec!["u".to_owned(), "http://localhost:8080/v1/models".to_owned()],
                vec!["method".to_owned(), "GET".to_owned()],
            ],
            "",
        )
        .unwrap();
        let nip98_json = serde_json::to_string(&nip98_event).unwrap();
        let b64 = encode_base64_for_test(nip98_json.as_bytes());
        let nip98_resp = app
            .clone()
            .oneshot(
                Request::get("/v1/models")
                    .header("authorization", format!("Nostr {b64}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(nip98_resp.status(), StatusCode::OK);

        // Tampered signature -> 401 before rate limiting.
        let mut tampered = nip98_event.clone();
        let last = tampered.sig.pop().unwrap_or('0');
        tampered.sig.push(if last == '0' { '1' } else { '0' });
        let tampered_b64 =
            encode_base64_for_test(serde_json::to_string(&tampered).unwrap().as_bytes());
        let tampered_resp = app
            .clone()
            .oneshot(
                Request::get("/v1/models")
                    .header("authorization", format!("Nostr {tampered_b64}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(tampered_resp.status(), StatusCode::UNAUTHORIZED);

        // Signed event whose URL only ends with the path must be rejected.
        let spoofed_event = bitos_ai_net::nostr::NostrEvent::new_signed(
            &nostr_keys,
            27235,
            vec![
                vec![
                    "u".to_owned(),
                    "http://evil.example/prefix/v1/models".to_owned(),
                ],
                vec!["method".to_owned(), "GET".to_owned()],
            ],
            "",
        )
        .unwrap();
        let spoofed_b64 =
            encode_base64_for_test(serde_json::to_string(&spoofed_event).unwrap().as_bytes());
        let spoofed_resp = app
            .oneshot(
                Request::get("/v1/models")
                    .header("authorization", format!("Nostr {spoofed_b64}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(spoofed_resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[derive(Default)]
    struct GateInner {
        entered: usize,
        released: bool,
    }

    struct Gate {
        inner: Mutex<GateInner>,
        cv: std::sync::Condvar,
    }

    impl Gate {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                inner: Mutex::new(GateInner::default()),
                cv: std::sync::Condvar::new(),
            })
        }

        /// Block the calling inference worker until [`Gate::release`] is called.
        fn enter_and_wait(&self) {
            let Ok(mut guard) = self.inner.lock() else {
                return;
            };
            guard.entered += 1;
            self.cv.notify_all();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !guard.released {
                let now = std::time::Instant::now();
                if now >= deadline {
                    break;
                }
                let Ok((next, _)) = self.cv.wait_timeout(guard, deadline - now) else {
                    return;
                };
                guard = next;
            }
        }

        fn release(&self) {
            if let Ok(mut guard) = self.inner.lock() {
                guard.released = true;
                self.cv.notify_all();
            }
        }

        fn entered(&self) -> usize {
            match self.inner.lock() {
                Ok(guard) => guard.entered,
                Err(_) => 0,
            }
        }
    }

    struct BlockingService {
        model_id: String,
        gate: Arc<Gate>,
    }

    impl BlockingService {
        fn new(gate: Arc<Gate>) -> Self {
            Self {
                model_id: "bitos-blocking-test".to_owned(),
                gate,
            }
        }

        fn output() -> GenerationOutput {
            GenerationOutput {
                text: "ok".to_owned(),
                token_ids: vec![1],
                prompt_tokens: 1,
                generated_tokens: 1,
                stop_reason: StopReason::MaxNewTokens,
            }
        }
    }

    impl InferenceService for BlockingService {
        fn model_id(&self) -> &str {
            &self.model_id
        }

        fn complete(
            &self,
            _prompt: &str,
            _config: &bitos_ai_infer::SamplingConfig,
        ) -> ApiResult<GenerationOutput> {
            self.gate.enter_and_wait();
            Ok(Self::output())
        }

        fn chat_complete(
            &self,
            _messages: &[ServiceChatMessage],
            _config: &bitos_ai_infer::SamplingConfig,
        ) -> ApiResult<GenerationOutput> {
            self.gate.enter_and_wait();
            Ok(Self::output())
        }

        fn chat_stream(
            &self,
            _messages: &[ServiceChatMessage],
            _config: &bitos_ai_infer::SamplingConfig,
        ) -> ApiResult<bitos_ai_infer::TokenStream> {
            Ok(final_chunk_stream(StopReason::EosToken))
        }

        fn complete_stream(
            &self,
            _prompt: &str,
            _config: &bitos_ai_infer::SamplingConfig,
        ) -> ApiResult<bitos_ai_infer::TokenStream> {
            Ok(final_chunk_stream(StopReason::EosToken))
        }
    }

    fn final_chunk_stream(stop_reason: StopReason) -> bitos_ai_infer::TokenStream {
        let (tx, rx) = tokio::sync::mpsc::channel(2);
        let _ = tx.try_send(Ok(StreamChunk {
            token_id: Some(1),
            text_delta: "ok".to_owned(),
            stop_reason: Some(stop_reason),
        }));
        drop(tx);
        TokenStream::from_receiver(rx)
    }

    fn chat_req(stream: bool, auth: Option<&str>) -> Request<Body> {
        let payload = format!(
            r#"{{"messages":[{{"role":"user","content":"hi"}}],"max_tokens":1,"temperature":0.0,"stream":{stream}}}"#
        );
        let mut builder =
            Request::post("/v1/chat/completions").header("content-type", "application/json");
        if let Some(token) = auth {
            builder = builder.header("authorization", format!("Bearer {token}"));
        }
        builder.body(Body::from(payload)).unwrap()
    }

    async fn wait_for_entered(gate: &Gate, expected: usize) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while gate.entered() < expected {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for {expected} in-flight request(s)"
            );
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    }

    async fn collect_response(response: Response) -> (StatusCode, Vec<u8>) {
        let status = response.status();
        let bytes = response
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec();
        (status, bytes)
    }

    #[tokio::test]
    async fn concurrency_limit_returns_429_and_releases_permit() {
        let gate = Gate::new();
        let svc: Arc<dyn InferenceService> = Arc::new(BlockingService::new(Arc::clone(&gate)));
        let app = build_router(AppState::new(svc).with_max_concurrent_requests(1));

        let first = {
            let app = app.clone();
            tokio::spawn(async move { app.oneshot(chat_req(false, None)).await.unwrap() })
        };
        wait_for_entered(&gate, 1).await;

        let rejected = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            app.clone().oneshot(chat_req(false, None)),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(rejected.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(rejected.headers().get("retry-after").unwrap(), "1");
        let (_, rejected_bytes) = collect_response(rejected).await;
        let err: ErrorResponse = serde_json::from_slice(&rejected_bytes).unwrap();
        assert_eq!(err.error.error_type, "rate_limit_error");

        // Health probes bypass both security and the concurrency limiter.
        let health = app
            .clone()
            .oneshot(Request::get("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(health.status(), StatusCode::OK);

        gate.release();
        let first_response = tokio::time::timeout(std::time::Duration::from_secs(5), first)
            .await
            .unwrap()
            .unwrap();
        let (status, _) = collect_response(first_response).await;
        assert_eq!(status, StatusCode::OK);

        let after = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            app.clone().oneshot(chat_req(false, None)),
        )
        .await
        .unwrap()
        .unwrap();
        let (status, _) = collect_response(after).await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    async fn concurrency_limit_holds_permit_until_stream_body_finishes() {
        let gate = Gate::new();
        gate.release();
        let svc: Arc<dyn InferenceService> = Arc::new(BlockingService::new(gate));
        let app = build_router(AppState::new(svc).with_max_concurrent_requests(1));

        let stream_response = app.clone().oneshot(chat_req(true, None)).await.unwrap();
        assert_eq!(stream_response.status(), StatusCode::OK);

        // The response body has not been consumed, so the SSE stream still owns the permit.
        let rejected = app.clone().oneshot(chat_req(false, None)).await.unwrap();
        assert_eq!(rejected.status(), StatusCode::TOO_MANY_REQUESTS);
        drop(rejected);

        let (status, bytes) = collect_response(stream_response).await;
        assert_eq!(status, StatusCode::OK);
        assert!(String::from_utf8_lossy(&bytes).contains("data: [DONE]"));

        // Draining and dropping the stream releases the permit.
        let ok = app.clone().oneshot(chat_req(false, None)).await.unwrap();
        let (status, _) = collect_response(ok).await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    async fn zero_concurrent_limit_disables_limiter() {
        let gate = Gate::new();
        let svc: Arc<dyn InferenceService> = Arc::new(BlockingService::new(Arc::clone(&gate)));
        let app = build_router(AppState::new(svc).with_max_concurrent_requests(0));

        let first = {
            let app = app.clone();
            tokio::spawn(async move { app.oneshot(chat_req(false, None)).await.unwrap() })
        };
        let second = {
            let app = app.clone();
            tokio::spawn(async move { app.oneshot(chat_req(false, None)).await.unwrap() })
        };
        wait_for_entered(&gate, 2).await;
        gate.release();

        for task in [first, second] {
            let response = tokio::time::timeout(std::time::Duration::from_secs(5), task)
                .await
                .unwrap()
                .unwrap();
            let (status, _) = collect_response(response).await;
            assert_eq!(status, StatusCode::OK);
        }
    }

    async fn post_json(app: Router, path: &str, body: &str) -> (StatusCode, Vec<u8>) {
        let req = Request::post(path)
            .header("content-type", "application/json")
            .body(Body::from(body.to_owned()))
            .unwrap();
        let response = app.oneshot(req).await.unwrap();
        let (status, bytes) = collect_response(response).await;
        (status, bytes)
    }

    #[tokio::test]
    async fn accepts_extended_sampling_fields_and_enforces_max_completion_tokens() {
        let app = test_router();

        let (status, bytes) = post_json(
            app.clone(),
            "/v1/chat/completions",
            r#"{
                "messages": [{"role": "user", "content": "Hi"}],
                "temperature": 0.0,
                "top_k": 10,
                "min_p": 0.01,
                "repetition_penalty": 1.2,
                "max_tokens": 8,
                "max_completion_tokens": 2
            }"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let chat: ChatCompletionResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(chat.object, "chat.completion");
        assert_eq!(chat.choices.len(), 1);
        assert!(chat.usage.completion_tokens <= 2);

        let (status, bytes) = post_json(
            app,
            "/v1/completions",
            r#"{
                "prompt": "Hello BitOS",
                "temperature": 0.0,
                "top_k": 10,
                "min_p": 0.01,
                "repetition_penalty": 1.2,
                "max_completion_tokens": 2
            }"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let cmpl: CompletionResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(cmpl.object, "text_completion");
        assert_eq!(cmpl.choices.len(), 1);
        assert!(cmpl.usage.completion_tokens <= 2);
    }

    #[tokio::test]
    async fn rejects_invalid_new_sampling_fields_with_400_invalid_request_error() {
        let app = test_router();
        let invalid_cases = [
            ("min_p", "1.0"),
            ("min_p", "-0.1"),
            ("repetition_penalty", "0.0"),
            ("repetition_penalty", "-1.0"),
        ];

        for (field, value) in invalid_cases {
            let chat_body =
                format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"{field}":{value}}}"#);
            let (status, bytes) = post_json(app.clone(), "/v1/chat/completions", &chat_body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{field}={value}");
            let err: ErrorResponse = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(err.error.error_type, "invalid_request_error");
            assert!(err.error.message.contains(field));

            let completion_body = format!(r#"{{"prompt":"hi","{field}":{value}}}"#);
            let (status, bytes) = post_json(app.clone(), "/v1/completions", &completion_body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{field}={value}");
            let err: ErrorResponse = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(err.error.error_type, "invalid_request_error");
            assert!(err.error.message.contains(field));
        }
    }

    #[tokio::test]
    async fn security_auth_runs_before_concurrency_limiter() {
        let gate = Gate::new();
        let svc: Arc<dyn InferenceService> = Arc::new(BlockingService::new(Arc::clone(&gate)));
        let sec = SecurityConfig {
            bearer_api_keys: vec!["secret-bitos-key".to_owned()],
            enable_nip98_auth: false,
            rate_limit_rpm: None,
            request_timeout_secs: 30,
            ..SecurityConfig::default()
        };
        let app =
            build_router_with_security(AppState::new(svc).with_max_concurrent_requests(1), sec);

        let first = {
            let app = app.clone();
            tokio::spawn(async move {
                app.oneshot(chat_req(false, Some("secret-bitos-key")))
                    .await
                    .unwrap()
            })
        };
        wait_for_entered(&gate, 1).await;

        // Missing auth is rejected before touching the saturated concurrency limiter.
        let unauth = app.clone().oneshot(chat_req(false, None)).await.unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);
        let (_, unauth_bytes) = collect_response(unauth).await;
        let err: ErrorResponse = serde_json::from_slice(&unauth_bytes).unwrap();
        assert_eq!(err.error.error_type, "authentication_error");

        // Authenticated request over the cap gets 429.
        let rejected = app
            .clone()
            .oneshot(chat_req(false, Some("secret-bitos-key")))
            .await
            .unwrap();
        assert_eq!(rejected.status(), StatusCode::TOO_MANY_REQUESTS);
        drop(rejected);

        gate.release();
        let first_response = tokio::time::timeout(std::time::Duration::from_secs(5), first)
            .await
            .unwrap()
            .unwrap();
        let (status, _) = collect_response(first_response).await;
        assert_eq!(status, StatusCode::OK);

        let ok = app
            .clone()
            .oneshot(chat_req(false, Some("secret-bitos-key")))
            .await
            .unwrap();
        let (status, _) = collect_response(ok).await;
        assert_eq!(status, StatusCode::OK);
    }

    struct StreamingMockService {
        model_id: String,
        chunks: Vec<StreamChunk>,
        mid_stream_error: Option<String>,
        pre_stream_error: Option<String>,
    }

    impl StreamingMockService {
        fn new(chunks: Vec<StreamChunk>) -> Self {
            Self {
                model_id: "mock-stream-model".to_owned(),
                chunks,
                mid_stream_error: None,
                pre_stream_error: None,
            }
        }

        fn with_mid_stream_error(mut self, message: &str) -> Self {
            self.mid_stream_error = Some(message.to_owned());
            self
        }

        fn with_pre_stream_error(mut self, message: &str) -> Self {
            self.pre_stream_error = Some(message.to_owned());
            self
        }

        fn build_stream(&self) -> TokenStream {
            let capacity = self.chunks.len() + usize::from(self.mid_stream_error.is_some()) + 1;
            let (tx, rx) = tokio::sync::mpsc::channel(capacity);
            for chunk in &self.chunks {
                let _ = tx.try_send(Ok(chunk.clone()));
            }
            if let Some(message) = &self.mid_stream_error {
                let _ = tx.try_send(Err(InferError::Agent(message.clone())));
            }
            drop(tx);
            TokenStream::from_receiver(rx)
        }

        fn fixed_output() -> GenerationOutput {
            GenerationOutput {
                text: "non-stream full".to_owned(),
                token_ids: vec![1, 2],
                prompt_tokens: 3,
                generated_tokens: 2,
                stop_reason: StopReason::MaxNewTokens,
            }
        }
    }

    impl InferenceService for StreamingMockService {
        fn model_id(&self) -> &str {
            &self.model_id
        }

        fn complete(&self, _prompt: &str, _config: &SamplingConfig) -> ApiResult<GenerationOutput> {
            Ok(Self::fixed_output())
        }

        fn chat_complete(
            &self,
            _messages: &[ServiceChatMessage],
            _config: &SamplingConfig,
        ) -> ApiResult<GenerationOutput> {
            Ok(Self::fixed_output())
        }

        fn chat_stream(
            &self,
            _messages: &[ServiceChatMessage],
            _config: &SamplingConfig,
        ) -> ApiResult<TokenStream> {
            if let Some(message) = &self.pre_stream_error {
                return Err(ApiError::BadRequest(message.clone()));
            }
            Ok(self.build_stream())
        }

        fn complete_stream(
            &self,
            _prompt: &str,
            _config: &SamplingConfig,
        ) -> ApiResult<TokenStream> {
            if let Some(message) = &self.pre_stream_error {
                return Err(ApiError::BadRequest(message.clone()));
            }
            Ok(self.build_stream())
        }
    }

    fn sse_data_lines(body: &str) -> Vec<&str> {
        body.lines()
            .filter_map(|line| line.trim().strip_prefix("data:"))
            .map(str::trim)
            .collect()
    }

    fn assert_event_stream_content_type(response: &Response) {
        assert!(
            response
                .headers()
                .get("content-type")
                .and_then(|value| value.to_str().ok())
                .is_some_and(|value| value.contains("text/event-stream"))
        );
    }

    #[tokio::test]
    async fn chat_completions_sse_streams_token_deltas_in_order() {
        let chunks = vec![
            StreamChunk {
                token_id: Some(1),
                text_delta: "Hel".to_owned(),
                stop_reason: None,
            },
            StreamChunk {
                token_id: Some(2),
                text_delta: "lo".to_owned(),
                stop_reason: None,
            },
            StreamChunk {
                token_id: Some(3),
                text_delta: "!".to_owned(),
                stop_reason: Some(StopReason::MaxNewTokens),
            },
        ];
        let svc: Arc<dyn InferenceService> = Arc::new(StreamingMockService::new(chunks));
        let app = build_router(AppState::new(svc));

        let req = Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"messages":[{"role":"user","content":"Hi"}],"stream":true,"temperature":0.0}"#,
            ))
            .unwrap();
        let response = app.oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_event_stream_content_type(&response);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let body = String::from_utf8(bytes.to_vec()).unwrap();

        let data_lines = sse_data_lines(&body);
        assert_eq!(
            data_lines.iter().filter(|line| **line == "[DONE]").count(),
            1
        );
        assert_eq!(data_lines.last().copied(), Some("[DONE]"));

        let chunk_lines: Vec<&str> = data_lines
            .iter()
            .copied()
            .filter(|line| *line != "[DONE]")
            .collect();
        assert_eq!(chunk_lines.len(), 5); // role + 3 content deltas + finish
        let chunks: Vec<ChatCompletionChunk> = chunk_lines
            .iter()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();

        assert!(chunks.iter().all(|c| c.id == chunks[0].id));
        assert!(chunks[0].id.starts_with("chatcmpl-"));
        let created = chunks[0].created;
        assert!(chunks.iter().all(|c| c.created == created));
        assert!(
            chunks
                .iter()
                .all(|c| c.model == "mock-stream-model" && c.object == "chat.completion.chunk")
        );

        let role = &chunks[0].choices[0];
        assert_eq!(role.index, 0);
        assert_eq!(role.delta.role.as_deref(), Some("assistant"));
        assert_eq!(role.delta.content, None);
        assert_eq!(role.finish_reason, None);

        let deltas: Vec<String> = chunks
            .iter()
            .filter_map(|c| c.choices[0].delta.content.clone())
            .collect();
        assert_eq!(
            deltas,
            vec!["Hel".to_owned(), "lo".to_owned(), "!".to_owned()]
        );

        let finish_indices: Vec<usize> = chunks
            .iter()
            .enumerate()
            .filter(|(_, c)| c.choices[0].finish_reason.is_some())
            .map(|(index, _)| index)
            .collect();
        assert_eq!(finish_indices, vec![chunks.len() - 1]);
        let last = chunks.last().unwrap();
        assert_eq!(last.choices[0].finish_reason.as_deref(), Some("length"));
        assert_eq!(last.choices[0].delta.role, None);
        assert_eq!(last.choices[0].delta.content, None);
    }

    #[tokio::test]
    async fn completions_sse_streams_text_chunks_and_finish_reason() {
        let chunks = vec![
            StreamChunk {
                token_id: Some(1),
                text_delta: "A".to_owned(),
                stop_reason: None,
            },
            StreamChunk {
                token_id: Some(2),
                text_delta: "B".to_owned(),
                stop_reason: Some(StopReason::EosToken),
            },
        ];
        let svc: Arc<dyn InferenceService> = Arc::new(StreamingMockService::new(chunks));
        let app = build_router(AppState::new(svc));

        let req = Request::post("/v1/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"prompt":"Hi","stream":true,"temperature":0.0}"#,
            ))
            .unwrap();
        let response = app.clone().oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_event_stream_content_type(&response);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let body = String::from_utf8(bytes.to_vec()).unwrap();
        let data_lines = sse_data_lines(&body);
        assert_eq!(
            data_lines.iter().filter(|line| **line == "[DONE]").count(),
            1
        );
        assert_eq!(data_lines.last().copied(), Some("[DONE]"));

        let chunks: Vec<CompletionChunk> = data_lines
            .iter()
            .copied()
            .filter(|line| *line != "[DONE]")
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(chunks.len(), 3); // "A", "B", final empty finish chunk
        assert!(chunks.iter().all(|c| c.object == "text_completion"));
        assert!(chunks.iter().all(|c| c.id == chunks[0].id));
        assert!(chunks[0].id.starts_with("cmpl-"));
        let created = chunks[0].created;
        assert!(chunks.iter().all(|c| c.created == created));
        assert!(chunks.iter().all(|c| c.model == "mock-stream-model"));
        assert!(
            chunks
                .iter()
                .all(|c| c.choices.len() == 1 && c.choices[0].index == 0)
        );

        assert_eq!(chunks[0].choices[0].text, "A");
        assert_eq!(chunks[0].choices[0].finish_reason, None);
        assert_eq!(chunks[1].choices[0].text, "B");
        assert_eq!(chunks[1].choices[0].finish_reason, None);
        assert_eq!(chunks[2].choices[0].text, "");
        assert_eq!(chunks[2].choices[0].finish_reason.as_deref(), Some("stop"));

        // Non-stream requests still return a JSON CompletionResponse.
        let req = Request::post("/v1/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"prompt":"Hi","stream":false,"temperature":0.0}"#,
            ))
            .unwrap();
        let response = app.oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let completion: CompletionResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(completion.object, "text_completion");
        assert_eq!(completion.choices[0].text, "non-stream full");
    }

    #[tokio::test]
    async fn streaming_sse_mid_stream_errors_emit_error_event_and_done() {
        for (path, payload) in [
            (
                "/v1/chat/completions",
                r#"{"messages":[{"role":"user","content":"Hi"}],"stream":true}"#,
            ),
            ("/v1/completions", r#"{"prompt":"Hi","stream":true}"#),
        ] {
            let chunks = vec![StreamChunk {
                token_id: Some(1),
                text_delta: "partial".to_owned(),
                stop_reason: None,
            }];
            let svc: Arc<dyn InferenceService> = Arc::new(
                StreamingMockService::new(chunks).with_mid_stream_error("backend exploded"),
            );
            let app = build_router(AppState::new(svc));
            let req = Request::post(path)
                .header("content-type", "application/json")
                .body(Body::from(payload))
                .unwrap();
            let response = app.oneshot(req).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{path}");
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            let body = String::from_utf8(bytes.to_vec()).unwrap();
            let data_lines = sse_data_lines(&body);
            assert_eq!(data_lines.last().copied(), Some("[DONE]"), "{path}");
            assert_eq!(
                data_lines.iter().filter(|line| **line == "[DONE]").count(),
                1,
                "{path}"
            );
            let error_pos = data_lines
                .iter()
                .position(|line| line.contains("\"error\""))
                .expect("error event present");
            assert_eq!(error_pos, data_lines.len() - 2, "{path}");
            let err: ErrorResponse = serde_json::from_str(data_lines[error_pos]).unwrap();
            assert_eq!(err.error.error_type, "server_error", "{path}");
            assert!(err.error.message.contains("backend exploded"), "{path}");
            assert!(!body.contains("\"finish_reason\":\""), "{path}");
            assert!(body.contains("partial"), "{path}");
        }
    }

    #[tokio::test]
    async fn streaming_pre_stream_errors_return_json_400_not_sse() {
        for (path, payload) in [
            (
                "/v1/chat/completions",
                r#"{"messages":[{"role":"user","content":"Hi"}],"stream":true}"#,
            ),
            ("/v1/completions", r#"{"prompt":"Hi","stream":true}"#),
        ] {
            let svc: Arc<dyn InferenceService> = Arc::new(
                StreamingMockService::new(Vec::new()).with_pre_stream_error("unsupported option"),
            );
            let app = build_router(AppState::new(svc));
            let req = Request::post(path)
                .header("content-type", "application/json")
                .body(Body::from(payload))
                .unwrap();
            let response = app.oneshot(req).await.unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{path}");
            assert!(
                response
                    .headers()
                    .get("content-type")
                    .and_then(|value| value.to_str().ok())
                    .is_some_and(|value| value.contains("application/json"))
            );
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            let err: ErrorResponse = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(err.error.error_type, "invalid_request_error", "{path}");
            assert!(err.error.message.contains("unsupported option"), "{path}");
            assert!(!String::from_utf8_lossy(&bytes).contains("[DONE]"));
        }
    }

    #[tokio::test]
    async fn health_probes_reflect_readiness_transitions() {
        let state = test_state().with_readiness(Readiness::Loading);
        let handle = state.readiness_handle();
        let app = build_router(state);

        let live = app
            .clone()
            .oneshot(Request::get("/health/live").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(live.status(), StatusCode::OK);

        let ready = app
            .clone()
            .oneshot(Request::get("/health/ready").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(ready.status(), StatusCode::SERVICE_UNAVAILABLE);
        let bytes = ready.into_body().collect().await.unwrap().to_bytes();
        let payload: HealthResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(payload.status, "loading");

        let summary = app
            .clone()
            .oneshot(Request::get("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(summary.status(), StatusCode::SERVICE_UNAVAILABLE);

        handle.set(Readiness::Unavailable);
        let unavailable = app
            .clone()
            .oneshot(Request::get("/health/ready").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(unavailable.status(), StatusCode::SERVICE_UNAVAILABLE);
        let bytes = unavailable.into_body().collect().await.unwrap().to_bytes();
        let payload: HealthResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(payload.status, "unavailable");

        handle.mark_ready();
        let ready = app
            .clone()
            .oneshot(Request::get("/health/ready").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(ready.status(), StatusCode::OK);
        let bytes = ready.into_body().collect().await.unwrap().to_bytes();
        let payload: HealthResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(payload.status, "ready");

        let summary = app
            .oneshot(Request::get("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(summary.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn request_id_is_propagated_or_generated() {
        let app = test_router();
        let propagated = app
            .clone()
            .oneshot(
                Request::get("/health/live")
                    .header("x-request-id", "trace-abc-123")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            propagated.headers().get("x-request-id").unwrap(),
            "trace-abc-123"
        );

        let generated = app
            .clone()
            .oneshot(
                Request::get("/health/live")
                    .header("x-request-id", "bad id with spaces")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let value = generated
            .headers()
            .get("x-request-id")
            .unwrap()
            .to_str()
            .unwrap();
        assert!(value.starts_with("req-"), "{value}");

        let missing = app
            .oneshot(Request::get("/health/live").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert!(missing.headers().get("x-request-id").is_some());
    }

    #[tokio::test]
    async fn oversized_body_returns_openai_413_with_request_id() {
        let app = build_router(test_state().with_max_body_bytes(256));
        let payload = format!(
            r#"{{"messages":[{{"role":"user","content":"{}"}}],"max_tokens":1}}"#,
            "x".repeat(512)
        );
        let response = app
            .clone()
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .header("content-length", payload.len().to_string())
                    .body(Body::from(payload.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert!(response.headers().get("x-request-id").is_some());
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let err: ErrorResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(err.error.error_type, "invalid_request_error");

        // Body limit without an explicit Content-Length header (chunked/stream path).
        let response = app
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(payload))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let err: ErrorResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(err.error.error_type, "invalid_request_error");
    }

    fn assert_valid_prometheus_text(text: &str) {
        for line in text.lines() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (metric_and_labels, value) = line
                .rsplit_once(' ')
                .unwrap_or_else(|| panic!("metric line missing value: {line}"));
            assert!(
                !metric_and_labels.is_empty()
                    && metric_and_labels
                        .chars()
                        .next()
                        .is_some_and(|ch| ch.is_ascii_alphabetic() || ch == '_'),
                "invalid metric name: {line}"
            );
            assert!(
                value.parse::<f64>().is_ok(),
                "metric value is not a number: {line}"
            );
        }
    }

    #[tokio::test]
    async fn metrics_endpoint_is_gated_auth_protected_and_prometheus_formatted() {
        // Disabled by default: route is not mounted.
        let disabled = build_router(test_state());
        let res = disabled
            .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::NOT_FOUND);

        let state = test_state().with_metrics_enabled(true);
        let app = build_router(state);

        let chat_request = Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":2,"temperature":0.0}"#,
            ))
            .unwrap();
        let chat_response = app.clone().oneshot(chat_request).await.unwrap();
        assert_eq!(chat_response.status(), StatusCode::OK);

        let res = app
            .clone()
            .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let content_type = res
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default();
        assert!(
            content_type.starts_with("text/plain; version=0.0.4"),
            "{content_type}"
        );
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert_valid_prometheus_text(&text);
        assert!(
            text.contains(
                "bitos_requests_total{endpoint=\"/v1/chat/completions\",model=\"bitos-nano-test\",status=\"200\"} 1"
            ),
            "{text}"
        );
        assert!(
            text.contains(
                "bitos_request_duration_seconds_count{endpoint=\"/v1/chat/completions\",model=\"bitos-nano-test\"} 1"
            ),
            "{text}"
        );
        assert!(
            text.contains(
                "bitos_request_duration_seconds_bucket{endpoint=\"/v1/chat/completions\",model=\"bitos-nano-test\",le=\"+Inf\"} 1"
            ),
            "{text}"
        );
        assert!(
            text.contains("bitos_tokens_total{model=\"bitos-nano-test\",type=\"prompt\"}"),
            "{text}"
        );
        assert!(
            text.contains("bitos_tokens_total{model=\"bitos-nano-test\",type=\"completion\"}"),
            "{text}"
        );
        assert!(text.contains("bitos_active_requests 0"), "{text}");
        assert!(text.contains("bitos_loaded_models 1"), "{text}");
        assert!(text.contains("bitos_queue_depth 0"), "{text}");

        // With authentication enabled, /metrics requires credentials too.
        let sec = SecurityConfig {
            bearer_api_keys: vec!["metrics-secret".to_owned()],
            enable_nip98_auth: false,
            rate_limit_rpm: None,
            request_timeout_secs: 30,
            ..SecurityConfig::default()
        };
        let secured = build_router_with_security(test_state().with_metrics_enabled(true), sec);
        let unauth = secured
            .clone()
            .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);
        let auth = secured
            .oneshot(
                Request::get("/metrics")
                    .header("authorization", "Bearer metrics-secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(auth.status(), StatusCode::OK);

        // Readiness Loading reports zero loaded models.
        let loading = build_router(
            test_state()
                .with_readiness(Readiness::Loading)
                .with_metrics_enabled(true),
        );
        let res = loading
            .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(text.contains("bitos_loaded_models 0"), "{text}");
    }

    #[tokio::test]
    async fn graceful_shutdown_drains_in_flight_request() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let gate = Gate::new();
        let svc: Arc<dyn InferenceService> = Arc::new(BlockingService::new(Arc::clone(&gate)));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        let state = AppState::new(svc)
            .with_readiness(Readiness::Loading)
            .with_shutdown_grace_secs(5);
        let readiness = state.readiness_handle();
        let server = tokio::spawn(async move {
            serve_listener_with_security_and_shutdown(
                listener,
                state,
                SecurityConfig::default(),
                async move {
                    let _ = shutdown_rx.await;
                },
            )
            .await
        });

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while readiness.get() != Readiness::Ready {
            assert!(std::time::Instant::now() < deadline);
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }

        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let payload = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":1}"#;
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            payload.len(),
            payload
        );
        stream.write_all(request.as_bytes()).await.unwrap();
        wait_for_entered(&gate, 1).await;

        // Begin graceful shutdown while the request is still in flight.
        let _ = shutdown_tx.send(());
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(
            !server.is_finished(),
            "server must drain the in-flight request"
        );

        gate.release();
        let mut response = String::new();
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            stream.read_to_string(&mut response),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");

        let result = tokio::time::timeout(std::time::Duration::from_secs(5), server)
            .await
            .unwrap()
            .unwrap();
        assert!(result.is_ok(), "server exited with error: {result:?}");
        assert_eq!(readiness.get(), Readiness::Ready);
    }

    #[tokio::test]
    async fn server_stays_alive_past_shutdown_grace_until_signal() {
        let svc: Arc<dyn InferenceService> = Arc::new(BlockingService::new(Gate::new()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        let state = AppState::new(svc)
            .with_readiness(Readiness::Loading)
            .with_shutdown_grace_secs(1);
        let readiness = state.readiness_handle();
        let server = tokio::spawn(async move {
            serve_listener_with_security_and_shutdown(
                listener,
                state,
                SecurityConfig::default(),
                async move {
                    let _ = shutdown_rx.await;
                },
            )
            .await
        });

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while readiness.get() != Readiness::Ready {
            assert!(std::time::Instant::now() < deadline);
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }

        // Stay up longer than `shutdown_grace_secs` without a shutdown signal.
        tokio::time::sleep(std::time::Duration::from_millis(1_200)).await;
        assert!(
            !server.is_finished(),
            "server must not time out while still serving normally"
        );

        let _ = shutdown_tx.send(());
        let result = tokio::time::timeout(std::time::Duration::from_secs(5), server)
            .await
            .unwrap()
            .unwrap();
        assert!(result.is_ok(), "server exited with error: {result:?}");
    }

    #[tokio::test]
    async fn cors_allowlist_handles_preflight_and_actual_requests() {
        let sec = SecurityConfig {
            bearer_api_keys: vec!["cors-secret".to_owned()],
            cors_allow_origins: vec!["https://app.example".to_owned()],
            ..SecurityConfig::default()
        };
        let app = build_router_with_security(test_state(), sec);

        // Allowed preflight succeeds without auth.
        let preflight = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::OPTIONS)
                    .uri("/v1/chat/completions")
                    .header("origin", "https://app.example")
                    .header("access-control-request-method", "POST")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(preflight.status(), StatusCode::NO_CONTENT);
        assert_eq!(
            preflight
                .headers()
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok()),
            Some("https://app.example")
        );
        assert!(
            preflight
                .headers()
                .get("access-control-allow-methods")
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| v.contains("POST"))
        );

        // Disallowed preflight is rejected and carries no CORS allow header.
        let blocked = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::OPTIONS)
                    .uri("/v1/chat/completions")
                    .header("origin", "https://evil.example")
                    .header("access-control-request-method", "POST")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(blocked.status(), StatusCode::FORBIDDEN);
        assert!(
            blocked
                .headers()
                .get("access-control-allow-origin")
                .is_none()
        );

        // Actual responses receive the allowlist header and Vary: Origin.
        let allowed = app
            .clone()
            .oneshot(
                Request::get("/v1/models")
                    .header("origin", "https://app.example")
                    .header("authorization", "Bearer cors-secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(allowed.status(), StatusCode::OK);
        assert_eq!(
            allowed
                .headers()
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok()),
            Some("https://app.example")
        );
        assert!(
            allowed
                .headers()
                .get("vary")
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| v.contains("Origin"))
        );

        // A request from an origin outside the allowlist gets no CORS header.
        let disallowed = app
            .oneshot(
                Request::get("/v1/models")
                    .header("origin", "https://evil.example")
                    .header("authorization", "Bearer cors-secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(disallowed.status(), StatusCode::OK);
        assert!(
            disallowed
                .headers()
                .get("access-control-allow-origin")
                .is_none()
        );
    }

    #[tokio::test]
    async fn bounded_queue_overflow_returns_503_with_retry_after() {
        let gate = Gate::new();
        let svc: Arc<dyn InferenceService> = Arc::new(BlockingService::new(Arc::clone(&gate)));
        let app = build_router(
            AppState::new(svc)
                .with_max_concurrent_requests(1)
                .with_bounded_queue_timeout(1, std::time::Duration::from_secs(5)),
        );

        let first = {
            let app = app.clone();
            tokio::spawn(async move { app.oneshot(chat_req(false, None)).await.unwrap() })
        };
        wait_for_entered(&gate, 1).await;

        let second = {
            let app = app.clone();
            tokio::spawn(async move { app.oneshot(chat_req(false, None)).await.unwrap() })
        };
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(!second.is_finished(), "second request should be queued");

        let overflow = app.clone().oneshot(chat_req(false, None)).await.unwrap();
        assert_eq!(overflow.status(), StatusCode::SERVICE_UNAVAILABLE);
        let retry_after = overflow
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .to_owned();
        assert!(!retry_after.is_empty(), "expected Retry-After header");
        let (_, bytes) = collect_response(overflow).await;
        let err: ErrorResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(err.error.error_type, "overloaded_error");

        gate.release();
        for task in [first, second] {
            let result = tokio::time::timeout(std::time::Duration::from_secs(5), task)
                .await
                .unwrap()
                .unwrap();
            let (status, _) = collect_response(result).await;
            assert_eq!(status, StatusCode::OK);
        }
    }

    #[tokio::test]
    async fn bounded_queue_timeout_returns_503_with_retry_after() {
        let gate = Gate::new();
        let svc: Arc<dyn InferenceService> = Arc::new(BlockingService::new(Arc::clone(&gate)));
        let app = build_router(
            AppState::new(svc)
                .with_max_concurrent_requests(1)
                .with_bounded_queue_timeout(1, std::time::Duration::from_millis(100)),
        );

        let first = {
            let app = app.clone();
            tokio::spawn(async move { app.oneshot(chat_req(false, None)).await.unwrap() })
        };
        wait_for_entered(&gate, 1).await;

        let started = std::time::Instant::now();
        let timed_out = app.clone().oneshot(chat_req(false, None)).await.unwrap();
        assert_eq!(timed_out.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(started.elapsed() >= std::time::Duration::from_millis(80));
        assert!(timed_out.headers().get("retry-after").is_some());
        let (_, bytes) = collect_response(timed_out).await;
        let err: ErrorResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(err.error.error_type, "overloaded_error");

        gate.release();
        let first_result = tokio::time::timeout(std::time::Duration::from_secs(5), first)
            .await
            .unwrap()
            .unwrap();
        let (status, _) = collect_response(first_result).await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn scoped_named_and_admin_keys_enforce_route_scopes_and_redact_secrets() {
        use crate::security::{ApiScope, NamedApiKey};

        let sec = SecurityConfig {
            bearer_api_keys: vec!["legacy-secret".to_owned()],
            named_api_keys: vec![
                NamedApiKey {
                    name: "chat-only".to_owned(),
                    key: "chat-secret".to_owned(),
                    scopes: vec![ApiScope::Chat],
                },
                NamedApiKey {
                    name: "ops-admin".to_owned(),
                    key: "named-admin-secret".to_owned(),
                    scopes: vec![ApiScope::Admin],
                },
            ],
            admin_api_keys: vec!["admin-secret".to_owned()],
            ..SecurityConfig::default()
        };
        let app = build_router_with_security(test_state().with_metrics_enabled(true), sec);

        // No credentials -> 401.
        let unauth = app
            .clone()
            .oneshot(
                Request::get("/v1/admin/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        // Named chat-only key can call chat but not models/metrics/admin.
        let chat = app
            .clone()
            .oneshot(chat_req(false, Some("chat-secret")))
            .await
            .unwrap();
        let (status, _) = collect_response(chat).await;
        assert_eq!(status, StatusCode::OK);

        for path in ["/v1/models", "/metrics", "/v1/admin/status"] {
            let res = app
                .clone()
                .oneshot(
                    Request::get(path)
                        .header("authorization", "Bearer chat-secret")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(res.status(), StatusCode::FORBIDDEN, "{path}");
            let (_, bytes) = collect_response(res).await;
            let err: ErrorResponse = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(err.error.error_type, "permission_error");
        }

        // Legacy/plain key has operational scopes but never admin.
        for (path, expected) in [("/v1/models", StatusCode::OK), ("/metrics", StatusCode::OK)] {
            let res = app
                .clone()
                .oneshot(
                    Request::get(path)
                        .header("authorization", "Bearer legacy-secret")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(res.status(), expected, "{path}");
        }
        let legacy_admin = app
            .clone()
            .oneshot(
                Request::get("/v1/admin/status")
                    .header("authorization", "Bearer legacy-secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(legacy_admin.status(), StatusCode::FORBIDDEN);

        // Admin keys (dedicated and named admin scope) reach admin routes.
        for key in ["admin-secret", "named-admin-secret"] {
            let res = app
                .clone()
                .oneshot(
                    Request::get("/v1/admin/status")
                        .header("authorization", format!("Bearer {key}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(res.status(), StatusCode::OK);
            let (_, bytes) = collect_response(res).await;
            let text = String::from_utf8_lossy(&bytes);
            assert!(!text.contains(key), "response leaked key: {text}");
            let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["status"], "ok");
            assert_eq!(body["model"], "bitos-nano-test");
        }

        // Invalid token is rejected without echoing the submitted secret.
        let wrong = "submitted-wrong-secret-xyz";
        let rejected = app
            .oneshot(
                Request::get("/v1/models")
                    .header("authorization", format!("Bearer {wrong}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(rejected.status(), StatusCode::UNAUTHORIZED);
        let (_, bytes) = collect_response(rejected).await;
        let text = String::from_utf8_lossy(&bytes);
        assert!(!text.contains(wrong), "error leaked token: {text}");

        // Debug rendering of the config redacts every secret.
        let debug = format!(
            "{:?}",
            SecurityConfig {
                bearer_api_keys: vec!["legacy-secret".to_owned()],
                named_api_keys: vec![NamedApiKey {
                    name: "chat-only".to_owned(),
                    key: "chat-secret".to_owned(),
                    scopes: vec![ApiScope::Chat],
                }],
                admin_api_keys: vec!["admin-secret".to_owned()],
                ..SecurityConfig::default()
            }
        );
        for secret in ["legacy-secret", "chat-secret", "admin-secret"] {
            assert!(!debug.contains(secret), "Debug leaked {secret}: {debug}");
        }
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn multi_model_runtime_lazy_switches_evicts_and_gates_admin_routes() {
        use std::path::Path;
        use std::sync::Mutex;

        use crate::runtime::{ModelLoader, ModelRuntime};

        struct EchoService {
            id: String,
        }
        impl InferenceService for EchoService {
            fn model_id(&self) -> &str {
                &self.id
            }
            fn context_length(&self) -> Option<usize> {
                Some(32)
            }
            fn complete(
                &self,
                _prompt: &str,
                _config: &SamplingConfig,
            ) -> ApiResult<GenerationOutput> {
                Ok(GenerationOutput {
                    text: self.id.clone(),
                    token_ids: vec![1],
                    prompt_tokens: 1,
                    generated_tokens: 1,
                    stop_reason: StopReason::EosToken,
                })
            }
            fn chat_complete(
                &self,
                _messages: &[ServiceChatMessage],
                _config: &SamplingConfig,
            ) -> ApiResult<GenerationOutput> {
                self.complete("", &SamplingConfig::default())
            }
            fn chat_stream(
                &self,
                _messages: &[ServiceChatMessage],
                _config: &SamplingConfig,
            ) -> ApiResult<TokenStream> {
                Err(ApiError::BadRequest("stub streaming unsupported".into()))
            }
            fn complete_stream(
                &self,
                _prompt: &str,
                _config: &SamplingConfig,
            ) -> ApiResult<TokenStream> {
                Err(ApiError::BadRequest("stub streaming unsupported".into()))
            }
        }

        struct EchoLoader {
            loads: Mutex<Vec<(String, Option<String>)>>,
        }
        impl ModelLoader for EchoLoader {
            fn load_model(
                &self,
                model_id: &str,
                lora_adapter: Option<&Path>,
            ) -> ApiResult<Arc<dyn InferenceService>> {
                self.loads.lock().unwrap().push((
                    model_id.to_owned(),
                    lora_adapter.map(|path| path.display().to_string()),
                ));
                Ok(Arc::new(EchoService {
                    id: model_id.to_owned(),
                }))
            }
        }

        let loader = Arc::new(EchoLoader {
            loads: Mutex::new(Vec::new()),
        });
        let initial: Arc<dyn InferenceService> = Arc::new(EchoService {
            id: "alpha".to_owned(),
        });
        let state = AppState::new(Arc::clone(&initial)).with_metrics_enabled(true);
        let metrics = state.metrics();
        let runtime = Arc::new(ModelRuntime::new(
            "alpha",
            initial,
            loader.clone(),
            2,
            None,
            metrics.clone(),
        ));
        let security = SecurityConfig {
            bearer_api_keys: vec!["user-key".to_owned()],
            admin_api_keys: vec!["admin-key".to_owned()],
            ..SecurityConfig::default()
        };
        let app = build_router_with_security(state.with_model_runtime(runtime), security);

        let admin_json = |path: &str, body: serde_json::Value, key: &str| {
            Request::post(path)
                .header("content-type", "application/json")
                .header("authorization", format!("Bearer {key}"))
                .body(Body::from(body.to_string()))
                .unwrap()
        };

        // Admin model lifecycle routes are inaccessible without an admin key.
        for request in [
            Request::get("/v1/admin/models")
                .header("authorization", "Bearer user-key")
                .body(Body::empty())
                .unwrap(),
            admin_json(
                "/v1/admin/models/load",
                serde_json::json!({"model": "beta"}),
                "user-key",
            ),
        ] {
            let res = app.clone().oneshot(request).await.unwrap();
            assert_eq!(res.status(), StatusCode::FORBIDDEN);
        }

        // Lazy switching loads beta on demand and routes the completion to it.
        let switch_request = Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .header("authorization", "Bearer user-key")
            .body(Body::from(
                r#"{"model":"beta","messages":[{"role":"user","content":"hi"}],"max_tokens":1,"temperature":0.0}"#,
            ))
            .unwrap();
        let switch_response = app.clone().oneshot(switch_request).await.unwrap();
        assert_eq!(switch_response.status(), StatusCode::OK);
        let (_, bytes) = collect_response(switch_response).await;
        let chat: ChatCompletionResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(chat.model, "beta");
        assert!(chat.choices[0].message.content.contains("beta"));

        // Loading a third model under the cap of 2 evicts the LRU model (alpha).
        let load_gamma = admin_json(
            "/v1/admin/models/load",
            serde_json::json!({"model": "gamma"}),
            "admin-key",
        );
        let load_res = app.clone().oneshot(load_gamma).await.unwrap();
        assert_eq!(load_res.status(), StatusCode::OK);
        let (_, bytes) = collect_response(load_res).await;
        let status: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let loaded_ids: Vec<&str> = status["loaded"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry["id"].as_str().unwrap())
            .collect();
        assert_eq!(loaded_ids, vec!["beta", "gamma"]);

        // LoRA attach records the adapter and the admin listing shows it.
        let lora_res = app
            .clone()
            .oneshot(admin_json(
                "/v1/admin/models/lora",
                serde_json::json!({"model": "beta", "lora_adapter": "/tmp/test.btla"}),
                "admin-key",
            ))
            .await
            .unwrap();
        assert_eq!(lora_res.status(), StatusCode::OK);
        let (_, bytes) = collect_response(lora_res).await;
        let status: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let beta = status["loaded"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["id"] == "beta")
            .unwrap();
        assert_eq!(beta["adapter"], "/tmp/test.btla");

        // Reload and unload are available to admin; unknown unload is 404.
        let reload_res = app
            .clone()
            .oneshot(admin_json(
                "/v1/admin/models/reload",
                serde_json::json!({"model": "beta"}),
                "admin-key",
            ))
            .await
            .unwrap();
        assert_eq!(reload_res.status(), StatusCode::OK);
        let unload_res = app
            .clone()
            .oneshot(admin_json(
                "/v1/admin/models/unload",
                serde_json::json!({"model": "gamma"}),
                "admin-key",
            ))
            .await
            .unwrap();
        assert_eq!(unload_res.status(), StatusCode::OK);
        let missing_res = app
            .clone()
            .oneshot(admin_json(
                "/v1/admin/models/unload",
                serde_json::json!({"model": "gamma"}),
                "admin-key",
            ))
            .await
            .unwrap();
        assert_eq!(missing_res.status(), StatusCode::NOT_FOUND);

        // Eviction and lazy load events are observable through Prometheus metrics.
        let metrics_res = app
            .oneshot(
                Request::get("/metrics")
                    .header("authorization", "Bearer user-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(metrics_res.status(), StatusCode::OK);
        let (_, bytes) = collect_response(metrics_res).await;
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("bitos_model_events_total{event=\"load\",model=\"beta\"}"));
        assert!(text.contains("bitos_model_events_total{event=\"evict\",model=\"alpha\"}"));
        assert!(text.contains("bitos_model_events_total{event=\"lora_attach\",model=\"beta\"}"));
        assert!(text.contains("bitos_loaded_models 1") || text.contains("bitos_loaded_models 2"));

        let loads = loader.loads.lock().unwrap().clone();
        assert!(loads.contains(&("beta".to_owned(), None)));
        assert!(loads.contains(&("beta".to_owned(), Some("/tmp/test.btla".to_owned()))));
    }
}
