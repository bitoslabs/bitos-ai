//! Minimal built-in browser chat UI served at `GET /`.
//!
//! The page is a single self-contained HTML document (no external assets) that
//! talks only to the same-origin OpenAI-compatible API:
//! `GET /v1/models` and `POST /v1/chat/completions` (streaming SSE).
//! It never persists or logs API keys or prompts.

use axum::http::HeaderValue;
use axum::http::header;
use axum::response::{Html, IntoResponse, Response};

/// Embedded single-page chat UI (compiled into the binary).
pub const CHAT_UI_HTML: &str = include_str!("ui/chat.html");

/// Content Security Policy: no external resources, same-origin API calls only.
pub const CHAT_UI_CSP: &str = "default-src 'none'; script-src 'unsafe-inline'; \
style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; \
base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

/// `GET /` — serve the built-in browser chat UI.
#[must_use]
pub async fn chat_ui_handler() -> Response {
    let mut response = Html(CHAT_UI_HTML).into_response();
    let headers = response.headers_mut();
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    headers.insert(
        header::HeaderName::from_static("content-security-policy"),
        HeaderValue::from_static(CHAT_UI_CSP),
    );
    response
}
