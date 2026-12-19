//! Thin Axum OpenAI-compatible HTTP & SSE gateway handlers (T-08.1).
//!
//! All CPU/GPU inference compute is offloaded to `tokio::task::spawn_blocking`
//! so async worker threads are never blocked (Rule #7).

use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use bitos_ai_net::marketplace::MarketplaceCoordinator;
use futures_util::stream;

use crate::dto::{
    ChatChoice, ChatChunkChoice, ChatChunkDelta, ChatCompletionChunk, ChatCompletionRequest,
    ChatCompletionResponse, CompletionChoice, CompletionRequest, CompletionResponse, ErrorDetail,
    ErrorResponse, HealthResponse, ModelObject, ModelsListResponse, OpenAiChatMessage, UsageInfo,
    finish_reason_str,
};
use crate::error::{ApiError, ApiResult};
use crate::security::{
    SecurityConfig, SecurityState, concurrency_limit_middleware, security_middleware,
};
use crate::service::{InferenceService, ServiceChatMessage};

static NEXT_REQ_ID: AtomicU64 = AtomicU64::new(1);

/// Shared application state injected into Axum handlers.
#[derive(Clone)]
pub struct AppState {
    pub inference: Arc<dyn InferenceService>,
    pub(crate) marketplace: Arc<Mutex<MarketplaceCoordinator>>,
    pub(crate) max_concurrent_requests: Option<usize>,
}

impl AppState {
    /// Wrap an [`InferenceService`] implementation into shared router state.
    #[must_use]
    pub fn new(inference: Arc<dyn InferenceService>) -> Self {
        Self {
            inference,
            marketplace: Arc::new(Mutex::new(MarketplaceCoordinator::with_defaults())),
            max_concurrent_requests: None,
        }
    }

    /// Replace the default marketplace coordinator with a custom instance.
    #[must_use]
    pub fn with_marketplace(mut self, coordinator: MarketplaceCoordinator) -> Self {
        self.marketplace = Arc::new(Mutex::new(coordinator));
        self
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
struct HttpApiError(ApiError);

impl From<ApiError> for HttpApiError {
    fn from(err: ApiError) -> Self {
        Self(err)
    }
}

impl IntoResponse for HttpApiError {
    fn into_response(self) -> Response {
        let (status, error_type) = match &self.0 {
            ApiError::BadRequest(_) => (StatusCode::BAD_REQUEST, "invalid_request_error"),
            ApiError::Unauthorized(_) => (StatusCode::UNAUTHORIZED, "authentication_error"),
            ApiError::RateLimited { .. } => (StatusCode::TOO_MANY_REQUESTS, "rate_limit_error"),
            ApiError::NotFound(_) => (StatusCode::NOT_FOUND, "not_found_error"),
            ApiError::Server(_) | ApiError::Infer(_) | ApiError::Net(_) => {
                (StatusCode::INTERNAL_SERVER_ERROR, "server_error")
            }
        };
        let body = ErrorResponse {
            error: ErrorDetail {
                message: self.0.to_string(),
                error_type: error_type.to_owned(),
            },
        };
        (status, Json(body)).into_response()
    }
}

/// Build the OpenAI-compatible Axum [`Router`] with default local-dev security (open auth).
pub fn build_router(state: AppState) -> Router {
    build_router_with_security(state, SecurityConfig::default())
}

/// Build the OpenAI-compatible Axum [`Router`] enforcing Bearer / NIP-98 auth, rate limiting, and timeouts.
pub fn build_router_with_security(state: AppState, security: SecurityConfig) -> Router {
    let sec_state = SecurityState::new(security);
    let router = Router::new()
        .route("/health", get(health_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/completions", post(completions_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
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
            "/v1/marketplace/escrow/deposit",
            post(crate::marketplace::deposit),
        )
        .route("/v1/marketplace/tick", post(crate::marketplace::tick));

    #[cfg(feature = "ws")]
    let router = router.route("/ws/chat", get(crate::ws::ws_chat_handler));

    // Concurrency limiting wraps the handlers (inner layer, applied first),
    // while security wraps the limiter (outer layer, applied last) so auth and
    // rate-limit rejections happen before a concurrency permit is consumed.
    let router = if let Some(limit) = state.max_concurrent_requests {
        router.layer(axum::middleware::from_fn_with_state(
            Arc::new(tokio::sync::Semaphore::new(limit)),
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
        .with_state(state)
}

/// Bind and serve the OpenAI-compatible HTTP/SSE server with explicit security policy
/// (Bearer API keys, NIP-98 auth, rate limit, request timeout).
pub async fn serve_with_security(
    bind_addr: &str,
    state: AppState,
    security: SecurityConfig,
) -> ApiResult<()> {
    let listener = tokio::net::TcpListener::bind(bind_addr)
        .await
        .map_err(|err| ApiError::Server(format!("failed to bind {bind_addr}: {err}")))?;
    let router = build_router_with_security(state, security);
    axum::serve(listener, router)
        .await
        .map_err(|err| ApiError::Server(format!("HTTP server exited with error: {err}")))
}

/// Bind and serve the OpenAI-compatible HTTP/SSE server with default development security.
pub async fn serve(bind_addr: &str, state: AppState) -> ApiResult<()> {
    serve_with_security(bind_addr, state, SecurityConfig::default()).await
}

async fn health_handler() -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok".to_owned(),
        service: "bitos-ai".to_owned(),
        version: env!("CARGO_PKG_VERSION").to_owned(),
    })
}

async fn models_handler(State(state): State<AppState>) -> Json<ModelsListResponse> {
    Json(ModelsListResponse {
        object: "list".to_owned(),
        data: vec![ModelObject {
            id: state.inference.model_id().to_owned(),
            object: "model".to_owned(),
            created: unix_timestamp(),
            owned_by: "bitos-ai".to_owned(),
        }],
    })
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

async fn completions_handler(
    State(state): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> Result<Json<CompletionResponse>, HttpApiError> {
    if req.prompt.is_empty() {
        return Err(ApiError::BadRequest("prompt must not be empty".into()).into());
    }
    validate_sampling_overrides(req.min_p, req.repetition_penalty)?;

    let model_name = req
        .model
        .clone()
        .unwrap_or_else(|| state.inference.model_id().to_owned());
    let sampling = req.to_sampling_config();
    let prompt = req.prompt;
    let svc = Arc::clone(&state.inference);

    // Rule #7: offload compute to blocking thread pool.
    let output = tokio::task::spawn_blocking(move || svc.complete(&prompt, &sampling))
        .await
        .map_err(|err| ApiError::Server(format!("inference worker panicked: {err}")))??;

    Ok(Json(CompletionResponse {
        id: next_completion_id("cmpl"),
        object: "text_completion".to_owned(),
        created: unix_timestamp(),
        model: model_name,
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
    }))
}

fn build_chat_sse_response(
    req_id: String,
    created: u64,
    model_name: String,
    text: String,
    finish_reason: String,
) -> Response {
    let mut events: Vec<Result<Event, Infallible>> = Vec::new();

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
    if let Ok(json) = serde_json::to_string(&role_chunk) {
        events.push(Ok(Event::default().data(json)));
    }

    if !text.is_empty() {
        let content_chunk = ChatCompletionChunk {
            id: req_id.clone(),
            object: "chat.completion.chunk".to_owned(),
            created,
            model: model_name.clone(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatChunkDelta {
                    role: None,
                    content: Some(text),
                },
                finish_reason: None,
            }],
        };
        if let Ok(json) = serde_json::to_string(&content_chunk) {
            events.push(Ok(Event::default().data(json)));
        }
    }

    let done_chunk = ChatCompletionChunk {
        id: req_id,
        object: "chat.completion.chunk".to_owned(),
        created,
        model: model_name,
        choices: vec![ChatChunkChoice {
            index: 0,
            delta: ChatChunkDelta {
                role: None,
                content: None,
            },
            finish_reason: Some(finish_reason),
        }],
    };
    if let Ok(json) = serde_json::to_string(&done_chunk) {
        events.push(Ok(Event::default().data(json)));
    }
    events.push(Ok(Event::default().data("[DONE]")));

    Sse::new(stream::iter(events))
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn chat_completions_handler(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<Response, HttpApiError> {
    if req.messages.is_empty() {
        return Err(ApiError::BadRequest("messages must not be empty".into()).into());
    }
    validate_sampling_overrides(req.min_p, req.repetition_penalty)?;

    let model_name = req
        .model
        .clone()
        .unwrap_or_else(|| state.inference.model_id().to_owned());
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
    let svc = Arc::clone(&state.inference);

    // Rule #7: offload compute to blocking thread pool.
    let output = tokio::task::spawn_blocking(move || svc.chat_complete(&messages, &sampling))
        .await
        .map_err(|err| ApiError::Server(format!("inference worker panicked: {err}")))??;

    let req_id = next_completion_id("chatcmpl");
    let created = unix_timestamp();
    let finish_reason = finish_reason_str(&output.stop_reason).to_owned();

    if stream_mode {
        return Ok(build_chat_sse_response(
            req_id,
            created,
            model_name,
            output.text,
            finish_reason,
        ));
    }

    let response = ChatCompletionResponse {
        id: req_id,
        object: "chat.completion".to_owned(),
        created,
        model: model_name,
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
    };
    Ok(Json(response).into_response())
}

#[cfg(test)]
mod tests {
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use bitos_ai_infer::{GenerationOutput, StopReason};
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
            .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(models_res.status(), StatusCode::OK);
        let bytes = models_res.into_body().collect().await.unwrap().to_bytes();
        let models: ModelsListResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(models.object, "list");
        assert_eq!(models.data.len(), 1);
        assert_eq!(models.data[0].id, "bitos-nano-test");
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

        // 4. Empty messages -> 400 Bad Request
        let bad_req = Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"messages":[]}"#))
            .unwrap();
        let bad_response = app.oneshot(bad_req).await.unwrap();
        assert_eq!(bad_response.status(), StatusCode::BAD_REQUEST);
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

        // Valid NIP-98 kind: 27235 -> 200 OK (separate client bucket from Bearer).
        let now = unix_timestamp();
        let nip98_json = serde_json::json!({
            "kind": 27235,
            "pubkey": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "created_at": now,
            "tags": [["u", "http://localhost:8080/v1/models"], ["method", "GET"]],
            "content": ""
        })
        .to_string();
        let b64 = encode_base64_for_test(nip98_json.as_bytes());
        let nip98_resp = app
            .oneshot(
                Request::get("/v1/models")
                    .header("authorization", format!("Nostr {b64}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(nip98_resp.status(), StatusCode::OK);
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
            Err(ApiError::Server(
                "chat_stream is unused in concurrency tests".into(),
            ))
        }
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
}
