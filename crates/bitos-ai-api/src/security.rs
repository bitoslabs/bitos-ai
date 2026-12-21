//! Server security middleware: Bearer API keys (legacy, named/scoped, admin),
//! Nostr NIP-98 HTTP Auth, CORS allowlist, sliding-window rate limiting,
//! bounded concurrency queue, and request timeouts (T-08.3 / T-12.9).
//!
//! Rule #13: Never log API keys, bearer tokens, or raw Authorization headers.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::header::{
    ACCESS_CONTROL_ALLOW_HEADERS, ACCESS_CONTROL_ALLOW_METHODS, ACCESS_CONTROL_ALLOW_ORIGIN,
    ACCESS_CONTROL_EXPOSE_HEADERS, ACCESS_CONTROL_MAX_AGE, ACCESS_CONTROL_REQUEST_METHOD,
    AUTHORIZATION, ORIGIN, RETRY_AFTER, VARY,
};
use axum::http::{HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use bitos_ai_net::nostr::NostrEvent;
use futures_util::StreamExt;
use tokio::sync::Semaphore;

use crate::dto::{ErrorDetail, ErrorResponse};
use crate::error::{ApiError, ApiResult};
use crate::metrics::Metrics;

/// NIP-98 HTTP Auth event kind.
pub const KIND_NIP98_HTTP_AUTH: u16 = 27235;
/// Local dashboard development origin included by [`SecurityConfig::with_dashboard_origins`].
pub const DASHBOARD_DEV_ORIGIN: &str = "http://localhost:5173";
/// Maximum allowed clock skew (seconds) for NIP-98 `created_at`.
const NIP98_MAX_AGE_SECS: u64 = 60;
/// Maximum number of distinct client buckets retained by [`RateLimiter`].
const RATE_LIMITER_MAX_BUCKETS: usize = 4_096;

/// Scope granted to a named API key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ApiScope {
    /// Access to `/v1/completions`, `/v1/chat/completions`, and `/ws/chat`.
    Chat,
    /// Access to `/v1/models` and `/v1/models/{id}`.
    Models,
    /// Access to `/v1/marketplace/*`.
    Marketplace,
    /// Access to `/metrics`.
    Metrics,
    /// Access to `/v1/admin/*` (also implies every other scope).
    Admin,
}

impl ApiScope {
    /// Canonical lowercase scope name used on the CLI and in error messages.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Models => "models",
            Self::Marketplace => "marketplace",
            Self::Metrics => "metrics",
            Self::Admin => "admin",
        }
    }

    /// Parse a scope name (`chat`, `models`, `marketplace`, `metrics`, `admin`).
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "chat" | "inference" => Some(Self::Chat),
            "models" => Some(Self::Models),
            "marketplace" => Some(Self::Marketplace),
            "metrics" => Some(Self::Metrics),
            "admin" => Some(Self::Admin),
            _ => None,
        }
    }

    /// All non-admin scopes granted to legacy/plain Bearer keys and NIP-98 clients.
    #[must_use]
    pub const fn all_non_admin() -> &'static [Self] {
        &[Self::Chat, Self::Models, Self::Marketplace, Self::Metrics]
    }
}

/// A named and scoped API key. Debug output never reveals the secret.
#[derive(Clone)]
pub struct NamedApiKey {
    /// Human-readable key name used for audit logs and rate-limit buckets.
    pub name: String,
    /// Secret token compared in constant time.
    pub key: String,
    /// Scopes granted to this key.
    pub scopes: Vec<ApiScope>,
}

impl fmt::Debug for NamedApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NamedApiKey")
            .field("name", &self.name)
            .field("key", &"<redacted>")
            .field("scopes", &self.scopes)
            .finish()
    }
}

/// Security & abuse-protection settings for the HTTP API gateway.
#[derive(Clone)]
pub struct SecurityConfig {
    /// Legacy unscoped Bearer API keys (full non-admin access).
    pub bearer_api_keys: Vec<String>,
    /// Named/scoped Bearer API keys.
    pub named_api_keys: Vec<NamedApiKey>,
    /// Admin Bearer API keys (grant all scopes including `/v1/admin/*`).
    pub admin_api_keys: Vec<String>,
    /// Allowed CORS origins (empty disables CORS; exact match or `*`).
    pub cors_allow_origins: Vec<String>,
    /// Enable Nostr NIP-98 (`Authorization: Nostr <base64-event>`) authentication.
    pub enable_nip98_auth: bool,
    /// Optional per-client rate limit in requests per minute (`429 Too Many Requests`).
    pub rate_limit_rpm: Option<u32>,
    /// Per-request execution timeout in seconds (`0` disables timeout).
    pub request_timeout_secs: u64,
}

impl Default for SecurityConfig {
    fn default() -> Self {
        Self {
            bearer_api_keys: Vec::new(),
            named_api_keys: Vec::new(),
            admin_api_keys: Vec::new(),
            cors_allow_origins: Vec::new(),
            enable_nip98_auth: false,
            rate_limit_rpm: None,
            request_timeout_secs: 120,
        }
    }
}

impl fmt::Debug for SecurityConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SecurityConfig")
            .field(
                "bearer_api_keys",
                &format_args!("<redacted: {} key(s)>", self.bearer_api_keys.len()),
            )
            .field("named_api_keys", &self.named_api_keys)
            .field(
                "admin_api_keys",
                &format_args!("<redacted: {} key(s)>", self.admin_api_keys.len()),
            )
            .field("cors_allow_origins", &self.cors_allow_origins)
            .field("enable_nip98_auth", &self.enable_nip98_auth)
            .field("rate_limit_rpm", &self.rate_limit_rpm)
            .field("request_timeout_secs", &self.request_timeout_secs)
            .finish()
    }
}

impl SecurityConfig {
    /// Returns `true` if any authentication mechanism is enforced.
    #[must_use]
    pub fn auth_enabled(&self) -> bool {
        !self.bearer_api_keys.is_empty()
            || !self.named_api_keys.is_empty()
            || !self.admin_api_keys.is_empty()
            || self.enable_nip98_auth
    }

    /// Extend the CORS allowlist with additional exact origins (or `*`) without duplicates.
    #[must_use]
    pub fn with_cors_origins<I, S>(mut self, origins: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        for origin in origins {
            let origin = origin.into();
            let origin = origin.trim();
            if origin.is_empty() {
                continue;
            }
            if !self
                .cors_allow_origins
                .iter()
                .any(|existing| existing.eq_ignore_ascii_case(origin))
            {
                self.cors_allow_origins.push(origin.to_owned());
            }
        }
        self
    }

    /// Enable the dashboard CORS profile: the local dev origin
    /// `http://localhost:5173` plus configured production dashboard origins.
    #[must_use]
    pub fn with_dashboard_origins<I, S>(self, production_origins: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.with_cors_origins(
            std::iter::once(DASHBOARD_DEV_ORIGIN.to_owned())
                .chain(production_origins.into_iter().map(std::convert::Into::into)),
        )
    }
}

/// Thread-safe sliding 60-second window rate limiter.
#[derive(Debug, Default)]
pub struct RateLimiter {
    buckets: Mutex<HashMap<String, VecDeque<Instant>>>,
}

impl RateLimiter {
    /// Create a new empty [`RateLimiter`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a request for `client_key` under `limit_rpm`. Returns `Err(retry_after_secs)` if exceeded.
    pub fn check_and_record(&self, client_key: &str, limit_rpm: u32) -> Result<(), u64> {
        let now = Instant::now();
        let window = Duration::from_secs(60);

        let Ok(mut guard) = self.buckets.lock() else {
            return Err(1);
        };
        if !guard.contains_key(client_key) && guard.len() >= RATE_LIMITER_MAX_BUCKETS {
            guard.retain(|_, queue| {
                queue
                    .back()
                    .is_some_and(|latest| now.duration_since(*latest) < window)
            });
            if guard.len() >= RATE_LIMITER_MAX_BUCKETS
                && let Some(oldest_key) = guard
                    .iter()
                    .min_by_key(|(_, queue)| queue.back().copied())
                    .map(|(key, _)| key.clone())
            {
                guard.remove(&oldest_key);
            }
        }
        let queue = guard.entry(client_key.to_owned()).or_default();
        while let Some(&oldest) = queue.front() {
            if now.duration_since(oldest) >= window {
                queue.pop_front();
            } else {
                break;
            }
        }

        if queue.len() >= limit_rpm as usize {
            let retry_after = queue.front().map_or(1, |&oldest| {
                let elapsed = now.duration_since(oldest).as_secs();
                60u64.saturating_sub(elapsed).max(1)
            });
            return Err(retry_after);
        }

        queue.push_back(now);
        Ok(())
    }
}

/// Shared state for [`security_middleware`].
#[derive(Clone)]
pub struct SecurityState {
    pub config: Arc<SecurityConfig>,
    pub limiter: Arc<RateLimiter>,
}

impl SecurityState {
    /// Wrap a [`SecurityConfig`] into shared middleware state.
    #[must_use]
    pub fn new(config: SecurityConfig) -> Self {
        Self {
            config: Arc::new(config),
            limiter: Arc::new(RateLimiter::new()),
        }
    }
}

/// Constant-time byte-slice equality to prevent timing side-channels on API keys.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Decode standard or URL-safe Base64 (RFC 4648, with or without `=` padding)
/// for NIP-98 headers, rejecting non-canonical trailing bits and misplaced padding.
pub(crate) fn decode_base64(input: &str) -> ApiResult<Vec<u8>> {
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if clean.is_empty() {
        return Err(ApiError::Unauthorized("empty NIP-98 base64 payload".into()));
    }

    let pad_count = clean.iter().rev().take_while(|&&b| b == b'=').count();
    if pad_count > 2 {
        return Err(ApiError::Unauthorized("invalid base64 padding".into()));
    }
    let data_len = clean.len() - pad_count;
    if data_len == 0 || data_len % 4 == 1 {
        return Err(ApiError::Unauthorized(
            "invalid base64 payload length".into(),
        ));
    }
    if pad_count > 0 {
        if !clean.len().is_multiple_of(4) {
            return Err(ApiError::Unauthorized("invalid base64 padding".into()));
        }
        let expected_pad = (4 - data_len % 4) % 4;
        if expected_pad != pad_count {
            return Err(ApiError::Unauthorized("invalid base64 padding".into()));
        }
    }
    if clean[..data_len].contains(&b'=') {
        return Err(ApiError::Unauthorized(
            "invalid base64 padding position".into(),
        ));
    }

    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    };

    let mut out = Vec::with_capacity((data_len * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;

    for &b in &clean[..data_len] {
        let v = val(b).ok_or_else(|| ApiError::Unauthorized("invalid base64 character".into()))?;
        buf = (buf << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    if bits > 0 && (buf & ((1u32 << bits) - 1)) != 0 {
        return Err(ApiError::Unauthorized(
            "non-canonical base64 trailing bits".into(),
        ));
    }

    Ok(out)
}

/// Verify that a NIP-98 `u` tag URL uses `expected_path` exactly (not a suffix match).
fn nip98_url_path_matches(candidate: &str, expected_path: &str) -> bool {
    let Some((scheme, rest)) = candidate.split_once("://") else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return false;
    }
    let without_fragment = rest.split('#').next().unwrap_or(rest);
    let without_query = without_fragment
        .split('?')
        .next()
        .unwrap_or(without_fragment);
    let path = without_query
        .find('/')
        .map_or("/", |idx| &without_query[idx..]);
    path == expected_path
}

/// Verify a NIP-98 `Authorization: Nostr <base64>` event against HTTP method and path.
#[cfg(feature = "http")]
fn verify_nip98_header(
    b64_payload: &str,
    expected_method: &str,
    expected_path: &str,
) -> ApiResult<String> {
    let raw = decode_base64(b64_payload)?;
    let event: NostrEvent = serde_json::from_slice(&raw)
        .map_err(|_| ApiError::Unauthorized("invalid NIP-98 event JSON".into()))?;

    if event.kind != KIND_NIP98_HTTP_AUTH {
        return Err(ApiError::Unauthorized(format!(
            "NIP-98 expected kind {KIND_NIP98_HTTP_AUTH}, got {}",
            event.kind
        )));
    }

    if event.pubkey.len() != 64 {
        return Err(ApiError::Unauthorized(
            "NIP-98 event missing valid pubkey".into(),
        ));
    }

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    if now.abs_diff(event.created_at) > NIP98_MAX_AGE_SECS {
        return Err(ApiError::Unauthorized(
            "NIP-98 auth event timestamp expired".into(),
        ));
    }

    let valid = event
        .verify()
        .map_err(|_| ApiError::Unauthorized("invalid NIP-98 event ID or signature".into()))?;
    if !valid {
        return Err(ApiError::Unauthorized(
            "invalid NIP-98 event ID or signature".into(),
        ));
    }

    let mut method_ok = false;
    let mut url_ok = false;
    for tag in &event.tags {
        if let (Some(k), Some(v)) = (tag.first(), tag.get(1)) {
            if k == "method" && v.eq_ignore_ascii_case(expected_method) {
                method_ok = true;
            } else if k == "u" && nip98_url_path_matches(v, expected_path) {
                url_ok = true;
            }
        }
    }

    if !method_ok || !url_ok {
        return Err(ApiError::Unauthorized(
            "NIP-98 `method` or `u` tag does not match request".into(),
        ));
    }

    Ok(format!("nostr:{}", event.pubkey))
}

fn json_error_response(status: StatusCode, error_type: &str, message: String) -> Response {
    let body = ErrorResponse {
        error: ErrorDetail {
            message,
            error_type: error_type.to_owned(),
            param: None,
            code: None,
        },
    };
    (status, Json(body)).into_response()
}

/// The embedded chat UI (`GET /` / `HEAD /`) is public static content shared by
/// every browser session, so it bypasses auth, rate limits, and concurrency caps.
fn is_public_ui_request(req: &Request) -> bool {
    matches!(*req.method(), Method::GET | Method::HEAD) && req.uri().path() == "/"
}

/// Health probe paths (`/health`, `/health/live`, `/health/ready`).
fn is_health_probe_path(path: &str) -> bool {
    matches!(path, "/health" | "/health/live" | "/health/ready")
}

/// Determine which scope a route requires. Public routes require none.
fn required_scope(method: &Method, path: &str) -> Option<ApiScope> {
    if path == "/v1/admin" || path.starts_with("/v1/admin/") {
        return Some(ApiScope::Admin);
    }
    if path == "/v1/payments" || path.starts_with("/v1/payments/") {
        return Some(ApiScope::Admin);
    }
    if path == "/metrics" {
        return Some(ApiScope::Metrics);
    }
    if path.starts_with("/v1/marketplace") {
        return Some(ApiScope::Marketplace);
    }
    if path.starts_with("/v1/models") {
        return Some(ApiScope::Models);
    }
    if matches!(
        path,
        "/v1/completions" | "/v1/chat/completions" | "/ws/chat"
    ) {
        return Some(ApiScope::Chat);
    }
    if matches!(*method, Method::GET | Method::HEAD) && path == "/" {
        return None;
    }
    // `/v1/node/status` is non-secret operational metadata: when auth is
    // configured, any authenticated key may read it; when auth is disabled it
    // is open via the anonymous identity.
    None
}

/// Authenticated caller identity used for authorization and rate-limit buckets.
#[derive(Debug, Clone)]
struct Identity {
    client_key: String,
    scopes: Vec<ApiScope>,
}

impl Identity {
    fn anonymous(all_scopes: bool) -> Self {
        let scopes = if all_scopes {
            ApiScope::all_non_admin()
                .iter()
                .copied()
                .chain(std::iter::once(ApiScope::Admin))
                .collect()
        } else {
            ApiScope::all_non_admin().to_vec()
        };
        Self {
            client_key: "anonymous".to_owned(),
            scopes,
        }
    }

    fn has_scope(&self, scope: ApiScope) -> bool {
        self.scopes.contains(&ApiScope::Admin) || self.scopes.contains(&scope)
    }
}

/// Authenticate a Bearer token against admin, named/scoped, and legacy key lists.
/// Every candidate is compared with constant-time equality without early exit.
fn authenticate_bearer(config: &SecurityConfig, token: &str) -> ApiResult<Identity> {
    let candidate = token.as_bytes();
    let mut matched: Option<Identity> = None;

    for (index, expected) in config.admin_api_keys.iter().enumerate() {
        if constant_time_eq(expected.as_bytes(), candidate) && matched.is_none() {
            matched = Some(Identity {
                client_key: format!("admin:{index}"),
                scopes: vec![ApiScope::Admin],
            });
        }
    }
    for configured in &config.named_api_keys {
        if constant_time_eq(configured.key.as_bytes(), candidate) && matched.is_none() {
            matched = Some(Identity {
                client_key: format!("key:{}", configured.name),
                scopes: configured.scopes.clone(),
            });
        }
    }
    for (index, expected) in config.bearer_api_keys.iter().enumerate() {
        if constant_time_eq(expected.as_bytes(), candidate) && matched.is_none() {
            matched = Some(Identity {
                client_key: format!("bearer:{index}"),
                scopes: ApiScope::all_non_admin().to_vec(),
            });
        }
    }

    matched.ok_or_else(|| ApiError::Unauthorized("invalid Bearer API key".into()))
}

fn allowed_cors_origin(config: &SecurityConfig, origin: &str) -> bool {
    config
        .cors_allow_origins
        .iter()
        .any(|allowed| allowed == "*" || allowed.eq_ignore_ascii_case(origin))
}

fn apply_cors_headers(response: &mut Response, origin: &str) {
    if let Ok(value) = HeaderValue::from_str(origin) {
        response
            .headers_mut()
            .insert(ACCESS_CONTROL_ALLOW_ORIGIN, value);
    }
    response.headers_mut().insert(
        ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, DELETE, OPTIONS"),
    );
    response.headers_mut().insert(
        ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static("Authorization, Content-Type, X-Request-Id"),
    );
    response.headers_mut().insert(
        ACCESS_CONTROL_EXPOSE_HEADERS,
        HeaderValue::from_static("Retry-After, X-Request-Id"),
    );
    response
        .headers_mut()
        .insert(ACCESS_CONTROL_MAX_AGE, HeaderValue::from_static("600"));
    append_vary(response, "Origin");
}

fn append_vary(response: &mut Response, value: &str) {
    if let Some(existing) = response
        .headers()
        .get(VARY)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned)
    {
        if existing
            .split(',')
            .any(|part| part.trim().eq_ignore_ascii_case(value))
        {
            return;
        }
        if let Ok(combined) = HeaderValue::from_str(&format!("{existing}, {value}")) {
            response.headers_mut().insert(VARY, combined);
        }
    } else if let Ok(header) = HeaderValue::from_str(value) {
        response.headers_mut().insert(VARY, header);
    }
}

fn cors_preflight_response(origin: &str) -> Response {
    let mut response = StatusCode::NO_CONTENT.into_response();
    apply_cors_headers(&mut response, origin);
    response
}

/// Shared state for the bounded concurrency queue middleware.
#[derive(Clone)]
pub(crate) struct ConcurrencyState {
    pub(crate) permits: Arc<Semaphore>,
    pub(crate) queue_slots: Option<Arc<Semaphore>>,
    pub(crate) queue_timeout: Duration,
    pub(crate) queue_timeout_secs: u64,
    pub(crate) queued: Arc<AtomicUsize>,
    pub(crate) metrics: Metrics,
}

impl ConcurrencyState {
    pub(crate) fn new(
        limit: usize,
        max_queue: usize,
        queue_timeout: Duration,
        metrics: Metrics,
    ) -> Self {
        Self {
            permits: Arc::new(Semaphore::new(limit)),
            queue_slots: (max_queue > 0).then(|| Arc::new(Semaphore::new(max_queue))),
            queue_timeout,
            queue_timeout_secs: queue_timeout.as_secs().max(1),
            queued: Arc::new(AtomicUsize::new(0)),
            metrics,
        }
    }
}

struct QueueDepthGuard {
    queued: Arc<AtomicUsize>,
    metrics: Metrics,
}

impl Drop for QueueDepthGuard {
    fn drop(&mut self) {
        let previous = self.queued.fetch_sub(1, Ordering::Relaxed);
        let depth = previous.saturating_sub(1);
        self.metrics.set_queue_depth(depth as u64);
    }
}

fn retry_after_response(
    status: StatusCode,
    error_type: &str,
    message: String,
    secs: u64,
) -> Response {
    let mut resp = json_error_response(status, error_type, message);
    if let Ok(hv) = HeaderValue::from_str(&secs.max(1).to_string()) {
        resp.headers_mut().insert(RETRY_AFTER, hv);
    }
    resp
}

/// Axum middleware enforcing the server-side in-flight request cap and optional
/// bounded wait queue (`T-08.3` / `T-12.9`).
///
/// * When the queue is disabled (`max_queue == 0`), excess requests are rejected
///   with `429 Too Many Requests` and `Retry-After: 1` (legacy behavior).
/// * When the queue is enabled, excess requests wait up to `queue_timeout` for a
///   concurrency permit. Queue overflow or timeout returns `503 Service
///   Unavailable` with a `Retry-After` header.
///
/// `/health` probes and the public UI bypass the limiter so liveness checks
/// still work while the server is saturated.
///
/// The acquired permit is attached to the response body stream and released
/// only when the body is completed or dropped, so long-lived SSE responses
/// keep counting toward the in-flight limit.
pub(crate) async fn concurrency_limit_middleware(
    State(state): State<ConcurrencyState>,
    req: Request,
    next: Next,
) -> Response {
    if is_health_probe_path(req.uri().path()) || is_public_ui_request(&req) {
        return next.run(req).await;
    }

    let permit = if let Ok(permit) = Arc::clone(&state.permits).try_acquire_owned() {
        permit
    } else {
        let Some(queue_slots) = state.queue_slots.clone() else {
            return retry_after_response(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                "too many concurrent requests; retry after 1s".into(),
                1,
            );
        };
        let Ok(queue_slot) = queue_slots.try_acquire_owned() else {
            return retry_after_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "overloaded_error",
                format!(
                    "request queue is full; retry after {}s",
                    state.queue_timeout_secs
                ),
                state.queue_timeout_secs,
            );
        };
        let depth = state.queued.fetch_add(1, Ordering::Relaxed) + 1;
        state.metrics.set_queue_depth(depth as u64);
        let _depth_guard = QueueDepthGuard {
            queued: Arc::clone(&state.queued),
            metrics: state.metrics.clone(),
        };
        let acquire = tokio::time::timeout(
            state.queue_timeout,
            Arc::clone(&state.permits).acquire_owned(),
        )
        .await;
        drop(queue_slot);
        match acquire {
            Ok(Ok(permit)) => permit,
            Ok(Err(_)) => {
                return retry_after_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "overloaded_error",
                    "server is shutting down".into(),
                    1,
                );
            }
            Err(_) => {
                return retry_after_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "overloaded_error",
                    format!(
                        "request queue timed out after {}s; retry later",
                        state.queue_timeout_secs
                    ),
                    state.queue_timeout_secs,
                );
            }
        }
    };

    let response = next.run(req).await;
    let (parts, body) = response.into_parts();
    let stream = body.into_data_stream().map(move |chunk| {
        let _permit = &permit;
        chunk
    });
    Response::from_parts(parts, Body::from_stream(stream))
}

async fn security_middleware_inner(sec: SecurityState, req: Request, next: Next) -> Response {
    // Always allow unauthenticated health probes and the embedded chat UI page.
    if is_health_probe_path(req.uri().path()) || is_public_ui_request(&req) {
        return next.run(req).await;
    }

    let identity = if sec.config.auth_enabled() {
        let Some(auth_val) = req
            .headers()
            .get(AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
        else {
            return json_error_response(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "missing Authorization header".into(),
            );
        };

        if let Some(token) = auth_val.strip_prefix("Bearer ") {
            match authenticate_bearer(&sec.config, token) {
                Ok(identity) => identity,
                Err(err) => {
                    return json_error_response(
                        StatusCode::UNAUTHORIZED,
                        "authentication_error",
                        err.to_string(),
                    );
                }
            }
        } else if sec.config.enable_nip98_auth
            && let Some(b64) = auth_val.strip_prefix("Nostr ")
        {
            match verify_nip98_header(b64, req.method().as_str(), req.uri().path()) {
                Ok(identity) => Identity {
                    client_key: identity,
                    scopes: ApiScope::all_non_admin().to_vec(),
                },
                Err(err) => {
                    return json_error_response(
                        StatusCode::UNAUTHORIZED,
                        "authentication_error",
                        err.to_string(),
                    );
                }
            }
        } else {
            return json_error_response(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "unsupported Authorization scheme".into(),
            );
        }
    } else {
        Identity::anonymous(true)
    };

    if let Some(required) = required_scope(req.method(), req.uri().path())
        && !identity.has_scope(required)
    {
        return json_error_response(
            StatusCode::FORBIDDEN,
            "permission_error",
            format!(
                "API key `{}` lacks required scope `{}`",
                identity.client_key,
                required.as_str()
            ),
        );
    }

    if let Some(rpm) = sec.config.rate_limit_rpm
        && let Err(retry_after) = sec.limiter.check_and_record(&identity.client_key, rpm)
    {
        return retry_after_response(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            format!("rate limit exceeded; retry after {retry_after}s"),
            retry_after,
        );
    }

    if sec.config.request_timeout_secs > 0 {
        let dur = Duration::from_secs(sec.config.request_timeout_secs);
        if let Ok(resp) = tokio::time::timeout(dur, next.run(req)).await {
            resp
        } else {
            json_error_response(
                StatusCode::GATEWAY_TIMEOUT,
                "timeout_error",
                format!(
                    "request timed out after {}s",
                    sec.config.request_timeout_secs
                ),
            )
        }
    } else {
        next.run(req).await
    }
}

/// Axum middleware enforcing CORS allowlist, Bearer / NIP-98 auth (`401`),
/// scope authorization (`403`), rate limits (`429`), and timeouts (`504`).
pub async fn security_middleware(
    State(sec): State<SecurityState>,
    req: Request,
    next: Next,
) -> Response {
    let origin = req
        .headers()
        .get(ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let allowed_origin = origin
        .as_deref()
        .filter(|origin| allowed_cors_origin(&sec.config, origin))
        .map(str::to_owned);

    // Handle browser CORS preflight before auth/rate limiting.
    if req.method() == Method::OPTIONS && req.headers().contains_key(ACCESS_CONTROL_REQUEST_METHOD)
    {
        if let Some(origin) = &allowed_origin {
            return cors_preflight_response(origin);
        }
        return json_error_response(
            StatusCode::FORBIDDEN,
            "cors_error",
            "CORS origin is not allowed".into(),
        );
    }

    let mut response = security_middleware_inner(sec, req, next).await;
    if let Some(origin) = &allowed_origin {
        apply_cors_headers(&mut response, origin);
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_time_eq_compares_bytes() {
        assert!(constant_time_eq(b"secret-key", b"secret-key"));
        assert!(!constant_time_eq(b"secret-key", b"secret-kez"));
        assert!(!constant_time_eq(b"secret-key", b"short"));
    }

    #[test]
    fn api_scope_parses_known_and_rejects_unknown() {
        assert_eq!(ApiScope::parse("chat"), Some(ApiScope::Chat));
        assert_eq!(ApiScope::parse("inference"), Some(ApiScope::Chat));
        assert_eq!(ApiScope::parse("MODELS"), Some(ApiScope::Models));
        assert_eq!(ApiScope::parse("marketplace"), Some(ApiScope::Marketplace));
        assert_eq!(ApiScope::parse("metrics"), Some(ApiScope::Metrics));
        assert_eq!(ApiScope::parse("admin"), Some(ApiScope::Admin));
        assert_eq!(ApiScope::parse("root"), None);
    }

    #[test]
    fn security_config_debug_redacts_all_secrets() {
        let config = SecurityConfig {
            bearer_api_keys: vec!["legacy-super-secret".to_owned()],
            named_api_keys: vec![NamedApiKey {
                name: "ci".to_owned(),
                key: "named-super-secret".to_owned(),
                scopes: vec![ApiScope::Chat],
            }],
            admin_api_keys: vec!["admin-super-secret".to_owned()],
            cors_allow_origins: vec!["https://app.example".to_owned()],
            enable_nip98_auth: false,
            rate_limit_rpm: Some(60),
            request_timeout_secs: 30,
        };
        let rendered = format!("{config:?}");
        assert!(rendered.contains("<redacted>"), "{rendered}");
        assert!(!rendered.contains("legacy-super-secret"), "{rendered}");
        assert!(!rendered.contains("named-super-secret"), "{rendered}");
        assert!(!rendered.contains("admin-super-secret"), "{rendered}");
        assert!(rendered.contains("ci"), "{rendered}");
    }

    #[test]
    fn required_scope_maps_routes() {
        assert_eq!(
            required_scope(&Method::GET, "/v1/admin/status"),
            Some(ApiScope::Admin)
        );
        assert_eq!(
            required_scope(&Method::POST, "/v1/chat/completions"),
            Some(ApiScope::Chat)
        );
        assert_eq!(
            required_scope(&Method::GET, "/v1/models/foo"),
            Some(ApiScope::Models)
        );
        assert_eq!(
            required_scope(&Method::POST, "/v1/marketplace/tick"),
            Some(ApiScope::Marketplace)
        );
        assert_eq!(
            required_scope(&Method::GET, "/metrics"),
            Some(ApiScope::Metrics)
        );
        assert_eq!(
            required_scope(&Method::GET, "/v1/payments/ledger"),
            Some(ApiScope::Admin)
        );
        assert_eq!(required_scope(&Method::GET, "/v1/node/status"), None);
        assert_eq!(required_scope(&Method::GET, "/health"), None);
    }

    #[test]
    fn decode_base64_rejects_malformed_padding_and_trailing_bits() {
        assert_eq!(decode_base64("YWJj").unwrap(), b"abc");
        assert_eq!(decode_base64("YWI=").unwrap(), b"ab");
        assert_eq!(decode_base64("YQ==").unwrap(), b"a");
        assert_eq!(decode_base64("YQ").unwrap(), b"a");
        for bad in ["A", "YQ=", "YQ===", "YWJj=abc", "YWJj=", "YR==", "A==="] {
            assert!(decode_base64(bad).is_err(), "expected rejection for {bad}");
        }
    }

    #[test]
    fn rate_limiter_evicts_stale_or_oldest_buckets_at_cap() {
        let limiter = RateLimiter::new();
        let mut recorded = 0u32;
        while limiter.buckets.lock().unwrap().len() < RATE_LIMITER_MAX_BUCKETS {
            limiter
                .check_and_record(&format!("client-{recorded}"), 10)
                .unwrap();
            recorded += 1;
        }
        assert_eq!(recorded as usize, RATE_LIMITER_MAX_BUCKETS);
        limiter.check_and_record("overflow-client", 10).unwrap();
        assert!(limiter.buckets.lock().unwrap().len() <= RATE_LIMITER_MAX_BUCKETS);
        assert!(
            limiter
                .buckets
                .lock()
                .unwrap()
                .contains_key("overflow-client")
        );
        assert!(!limiter.buckets.lock().unwrap().contains_key("client-0"));
    }

    #[test]
    fn dashboard_origins_helper_adds_dev_and_production_origins_deduped() {
        let config = SecurityConfig::default()
            .with_cors_origins(["https://app.example"])
            .with_dashboard_origins(["https://dash.example", "http://localhost:5173"]);
        assert_eq!(
            config.cors_allow_origins,
            vec![
                "https://app.example".to_owned(),
                "http://localhost:5173".to_owned(),
                "https://dash.example".to_owned(),
            ]
        );
    }
}
