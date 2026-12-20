//! HTTP hardening middleware: request IDs, access logs, and body-size limits.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::{Request, State};
use axum::http::header::CONTENT_LENGTH;
use axum::http::{HeaderName, HeaderValue, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use crate::dto::{ErrorDetail, ErrorResponse};

/// Response/request header carrying the correlation id.
pub const REQUEST_ID_HEADER: &str = "x-request-id";

static NEXT_REQUEST_ID: AtomicU64 = AtomicU64::new(1);

/// Shared state for the request-context middleware.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RequestContext {
    pub(crate) max_body_bytes: usize,
}

fn request_id_header() -> HeaderName {
    HeaderName::from_static(REQUEST_ID_HEADER)
}

fn sanitize_incoming_request_id(value: &HeaderValue) -> Option<String> {
    let text = value.to_str().ok()?.trim();
    if text.is_empty() || text.len() > 128 {
        return None;
    }
    if text
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
    {
        Some(text.to_owned())
    } else {
        None
    }
}

fn generate_request_id() -> String {
    let counter = NEXT_REQUEST_ID.fetch_add(1, Ordering::Relaxed);
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_millis());
    format!("req-{millis:x}-{counter:x}")
}

fn too_large_response(limit: usize, request_id: &str) -> Response {
    let body = ErrorResponse {
        error: ErrorDetail {
            message: format!("request body exceeds limit of {limit} bytes"),
            error_type: "invalid_request_error".to_owned(),
        },
    };
    let mut response = (StatusCode::PAYLOAD_TOO_LARGE, Json(body)).into_response();
    if let Ok(value) = HeaderValue::from_str(request_id) {
        response.headers_mut().insert(request_id_header(), value);
    }
    response
}

fn is_json_response(response: &Response) -> bool {
    response
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.starts_with("application/json"))
}

/// Generate or propagate `X-Request-Id`, enforce `Content-Length` limits,
/// convert framework `413` rejections to OpenAI-shaped errors, and emit
/// structured access logs (without headers/secrets).
pub(crate) async fn request_context_middleware(
    State(context): State<RequestContext>,
    mut req: Request,
    next: Next,
) -> Response {
    let started = Instant::now();
    let request_id = req
        .headers()
        .get(request_id_header())
        .and_then(sanitize_incoming_request_id)
        .unwrap_or_else(generate_request_id);
    let request_id_value = HeaderValue::from_str(&request_id).ok();
    if let Some(value) = request_id_value.clone() {
        req.headers_mut().insert(request_id_header(), value);
    }

    let method = req.method().clone();
    let path = req.uri().path().to_owned();

    if let Some(content_length) = req
        .headers()
        .get(CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok())
        && content_length > context.max_body_bytes as u64
    {
        let response = too_large_response(context.max_body_bytes, &request_id);
        tracing::warn!(
            request_id = %request_id,
            method = %method,
            path = %path,
            status = 413,
            latency_ms = started.elapsed().as_millis() as u64,
            "http request rejected: body too large"
        );
        return response;
    }

    let mut response = next.run(req).await;

    if response.status() == StatusCode::PAYLOAD_TOO_LARGE && !is_json_response(&response) {
        response = too_large_response(context.max_body_bytes, &request_id);
    }
    if let Some(value) = request_id_value {
        response.headers_mut().insert(request_id_header(), value);
    }

    let status = response.status().as_u16();
    let latency_ms = started.elapsed().as_millis() as u64;
    if status >= 400 {
        tracing::warn!(
            request_id = %request_id,
            method = %method,
            path = %path,
            status,
            latency_ms,
            "http request completed"
        );
    } else {
        tracing::info!(
            request_id = %request_id,
            method = %method,
            path = %path,
            status,
            latency_ms,
            "http request completed"
        );
    }
    response
}
