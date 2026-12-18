//! OpenAI-compatible HTTP/SSE & WebSocket API gateway (EPIC-08).

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

#[cfg(feature = "http")]
pub mod dto;
pub mod error;
#[cfg(feature = "http")]
pub mod routes;
pub mod service;

pub use error::{ApiError, ApiResult};
#[cfg(feature = "http")]
pub use routes::{AppState, build_router, serve};
pub use service::{InferenceService, LocalInferenceService, ServiceChatMessage};

/// Configuration for the HTTP/SSE & WebSocket API server.
#[derive(Debug, Clone)]
pub struct ApiServerConfig {
    pub bind_addr: String,
    pub enable_ws: bool,
    pub enable_nip98_auth: bool,
}
