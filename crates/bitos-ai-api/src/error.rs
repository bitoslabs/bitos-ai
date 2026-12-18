//! Typed error definitions for `bitos-ai-api` (T-01.2).

use bitos_ai_infer::InferError;
use bitos_ai_net::NetError;
use thiserror::Error;

/// Result alias for API server operations.
pub type ApiResult<T> = Result<T, ApiError>;

/// Errors produced by the OpenAI-compatible HTTP/SSE and WebSocket API gateway.
#[derive(Debug, Error)]
pub enum ApiError {
    /// Request failed validation or had malformed JSON/parameters.
    #[error("bad request: {0}")]
    BadRequest(String),

    /// Request lacked valid Bearer API key or NIP-98 HTTP Auth.
    #[error("unauthorized: {0}")]
    Unauthorized(String),

    /// Client exceeded configured request rate limits.
    #[error("rate limit exceeded: retry after {retry_after_secs}s")]
    RateLimited { retry_after_secs: u64 },

    /// Requested model or route was not found.
    #[error("not found: {0}")]
    NotFound(String),

    /// Server bind or transport error.
    #[error("server transport error: {0}")]
    Server(String),

    /// Underlying inference error.
    #[error(transparent)]
    Infer(#[from] InferError),

    /// Underlying networking error.
    #[error(transparent)]
    Net(#[from] NetError),
}
