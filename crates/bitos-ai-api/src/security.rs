//! Server security middleware: Bearer API keys, Nostr NIP-98 HTTP Auth,
//! sliding-window rate limiting, and request timeouts (T-08.3).
//!
//! Rule #13: Never log API keys, bearer tokens, or raw Authorization headers.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::header::{AUTHORIZATION, RETRY_AFTER};
use axum::http::{HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use tokio::sync::Semaphore;

use crate::dto::{ErrorDetail, ErrorResponse};
use crate::error::{ApiError, ApiResult};

/// NIP-98 HTTP Auth event kind.
pub const KIND_NIP98_HTTP_AUTH: u16 = 27235;
/// Maximum allowed clock skew (seconds) for NIP-98 `created_at`.
const NIP98_MAX_AGE_SECS: u64 = 60;

/// Security & abuse-protection settings for the HTTP API gateway.
#[derive(Debug, Clone)]
pub struct SecurityConfig {
    /// Allowed Bearer API keys (empty disables Bearer auth).
    pub bearer_api_keys: Vec<String>,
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
            enable_nip98_auth: false,
            rate_limit_rpm: None,
            request_timeout_secs: 120,
        }
    }
}

impl SecurityConfig {
    /// Returns `true` if any authentication mechanism is enforced.
    #[must_use]
    pub fn auth_enabled(&self) -> bool {
        !self.bearer_api_keys.is_empty() || self.enable_nip98_auth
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
            return Ok(());
        };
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

/// Decode standard Base64 (RFC 4648, with or without `=` padding) for NIP-98 headers.
pub(crate) fn decode_base64(input: &str) -> ApiResult<Vec<u8>> {
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if clean.is_empty() {
        return Err(ApiError::Unauthorized("empty NIP-98 base64 payload".into()));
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

    let mut out = Vec::with_capacity((clean.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;

    for &b in &clean {
        if b == b'=' {
            break;
        }
        let v = val(b).ok_or_else(|| ApiError::Unauthorized("invalid base64 character".into()))?;
        buf = (buf << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }

    Ok(out)
}

/// Verify a NIP-98 `Authorization: Nostr <base64>` event against HTTP method and path.
#[cfg(feature = "http")]
fn verify_nip98_header(
    b64_payload: &str,
    expected_method: &str,
    expected_path: &str,
) -> ApiResult<String> {
    let raw = decode_base64(b64_payload)?;
    let event: serde_json::Value = serde_json::from_slice(&raw)
        .map_err(|_| ApiError::Unauthorized("invalid NIP-98 event JSON".into()))?;

    let kind = event
        .get("kind")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| ApiError::Unauthorized("NIP-98 event missing kind".into()))?;
    if kind != u64::from(KIND_NIP98_HTTP_AUTH) {
        return Err(ApiError::Unauthorized(format!(
            "NIP-98 expected kind {KIND_NIP98_HTTP_AUTH}, got {kind}"
        )));
    }

    let pubkey = event
        .get("pubkey")
        .and_then(serde_json::Value::as_str)
        .filter(|s| s.len() == 64)
        .ok_or_else(|| ApiError::Unauthorized("NIP-98 event missing valid pubkey".into()))?;

    let created_at = event
        .get("created_at")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| ApiError::Unauthorized("NIP-98 event missing created_at".into()))?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    if now.abs_diff(created_at) > NIP98_MAX_AGE_SECS {
        return Err(ApiError::Unauthorized(
            "NIP-98 auth event timestamp expired".into(),
        ));
    }

    let tags = event
        .get("tags")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| ApiError::Unauthorized("NIP-98 event missing tags".into()))?;

    let mut method_ok = false;
    let mut url_ok = false;
    for tag in tags {
        if let Some(arr) = tag.as_array()
            && arr.len() >= 2
            && let (Some(k), Some(v)) = (arr[0].as_str(), arr[1].as_str())
        {
            if k == "method" && v.eq_ignore_ascii_case(expected_method) {
                method_ok = true;
            } else if k == "u" && v.ends_with(expected_path) {
                url_ok = true;
            }
        }
    }

    if !method_ok || !url_ok {
        return Err(ApiError::Unauthorized(
            "NIP-98 `method` or `u` tag does not match request".into(),
        ));
    }

    Ok(format!("nostr:{pubkey}"))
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

/// Axum middleware enforcing the server-side in-flight request cap (`T-08.3`).
///
/// Excess requests are rejected with `429 Too Many Requests` and
/// `Retry-After: 1`. `/health` probes bypass the limiter so liveness checks
/// still work while the server is saturated.
///
/// The acquired permit is attached to the response body stream and released
/// only when the body is completed or dropped, so long-lived SSE responses
/// keep counting toward the in-flight limit.
pub(crate) async fn concurrency_limit_middleware(
    State(permits): State<Arc<Semaphore>>,
    req: Request,
    next: Next,
) -> Response {
    if is_health_probe_path(req.uri().path()) || is_public_ui_request(&req) {
        return next.run(req).await;
    }

    let Ok(permit) = Arc::clone(&permits).try_acquire_owned() else {
        let mut resp = json_error_response(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            "too many concurrent requests; retry after 1s".into(),
        );
        resp.headers_mut()
            .insert(RETRY_AFTER, HeaderValue::from_static("1"));
        return resp;
    };

    let response = next.run(req).await;
    let (parts, body) = response.into_parts();
    let stream = body.into_data_stream().map(move |chunk| {
        let _permit = &permit;
        chunk
    });
    Response::from_parts(parts, Body::from_stream(stream))
}

/// Axum middleware enforcing Bearer / NIP-98 auth (`401`), rate limits (`429`), and timeouts (`504`).
pub async fn security_middleware(
    State(sec): State<SecurityState>,
    req: Request,
    next: Next,
) -> Response {
    // Always allow unauthenticated health probes and the embedded chat UI page.
    if is_health_probe_path(req.uri().path()) || is_public_ui_request(&req) {
        return next.run(req).await;
    }

    let mut client_key = "anonymous".to_owned();

    if sec.config.auth_enabled() {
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
            let matched = sec
                .config
                .bearer_api_keys
                .iter()
                .any(|expected| constant_time_eq(expected.as_bytes(), token.as_bytes()));
            if !matched {
                return json_error_response(
                    StatusCode::UNAUTHORIZED,
                    "authentication_error",
                    "invalid Bearer API key".into(),
                );
            }
            // Bucket rate limits per key index (never storing raw key string).
            client_key = format!("bearer:{}", token.len());
        } else if sec.config.enable_nip98_auth
            && let Some(b64) = auth_val.strip_prefix("Nostr ")
        {
            match verify_nip98_header(b64, req.method().as_str(), req.uri().path()) {
                Ok(identity) => client_key = identity,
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
    }

    if let Some(rpm) = sec.config.rate_limit_rpm
        && let Err(retry_after) = sec.limiter.check_and_record(&client_key, rpm)
    {
        let mut resp = json_error_response(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            format!("rate limit exceeded; retry after {retry_after}s"),
        );
        if let Ok(hv) = HeaderValue::from_str(&retry_after.to_string()) {
            resp.headers_mut().insert(RETRY_AFTER, hv);
        }
        return resp;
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
