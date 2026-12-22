//! Built-in browser chat UI served at `GET /`.
//!
//! Source assets live under `src/ui/` split by responsibility (`css/*.css`,
//! `js/*.js`) and are bundled into a single self-contained HTML document by
//! `build.rs`. The page talks only to the same-origin OpenAI-compatible API:
//! `GET /health`, `/health/ready`, `/v1/models`, and `POST /v1/chat/completions`
//! (streaming SSE). It never persists or logs API keys.

use axum::http::HeaderValue;
use axum::http::header;
use axum::response::{Html, IntoResponse, Response};

/// Embedded single-page chat UI (bundled at compile time, no external assets).
pub const CHAT_UI_HTML: &str = include_str!(concat!(env!("OUT_DIR"), "/chat_ui.html"));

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_ui_exposes_node_worker_and_metrics_panels_offline() {
        for marker in [
            "Node & Worker",
            "Metrics snapshot (/metrics)",
            "nodeNpub",
            "nodeLoadedModels",
            "nodeWorkerState",
            "nodeRelays",
            "nodeMetricRequests",
            "nodeMetricActive",
            "nodeMetricModels",
            "nodeMetricTokens",
            "/v1/node/status",
            "/metrics",
            "/health/ready",
            "fetchNodeStatus",
            "fetchMetricsSnapshot",
        ] {
            assert!(
                CHAT_UI_HTML.contains(marker),
                "embedded UI missing `{marker}`"
            );
        }
    }

    #[test]
    fn embedded_ui_has_no_external_assets_and_keeps_strict_csp() {
        let html = CHAT_UI_HTML.to_ascii_lowercase();
        assert!(!html.contains("<script src"), "external script tag found");
        assert!(
            !html.contains("<link "),
            "external stylesheet/link tag found"
        );
        assert!(!html.contains("cdn."), "CDN reference found");
        assert!(!html.contains("fetch(\"http://"));
        assert!(!html.contains("fetch('http://"));
        assert!(CHAT_UI_CSP.contains("default-src 'none'"));
        assert!(CHAT_UI_CSP.contains("connect-src 'self'"));
        assert!(CHAT_UI_CSP.contains("script-src 'unsafe-inline'"));
    }
}
