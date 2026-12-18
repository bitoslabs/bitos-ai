//! OpenAI-compatible HTTP/SSE & WebSocket API gateway (EPIC-08).

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod error;

pub use error::{ApiError, ApiResult};

/// Configuration for the HTTP/SSE & WebSocket API server.
#[derive(Debug, Clone)]
pub struct ApiServerConfig {
    pub bind_addr: String,
    pub enable_ws: bool,
    pub enable_nip98_auth: bool,
}
