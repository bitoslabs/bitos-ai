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

    /// Requested model id is not registered or loaded.
    #[error("model `{0}` does not exist")]
    ModelNotFound(String),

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

#[cfg(feature = "http")]
mod http_response {
    use axum::Json;
    use axum::http::StatusCode;
    use axum::response::{IntoResponse, Response};

    use super::ApiError;
    use crate::dto::{ErrorDetail, ErrorResponse};

    impl IntoResponse for ApiError {
        fn into_response(self) -> Response {
            let (status, error_type, param, code) = match &self {
                Self::BadRequest(_) => {
                    (StatusCode::BAD_REQUEST, "invalid_request_error", None, None)
                }
                Self::Unauthorized(_) => {
                    (StatusCode::UNAUTHORIZED, "authentication_error", None, None)
                }
                Self::RateLimited { .. } => (
                    StatusCode::TOO_MANY_REQUESTS,
                    "rate_limit_error",
                    None,
                    None,
                ),
                Self::NotFound(_) => (StatusCode::NOT_FOUND, "not_found_error", None, None),
                Self::ModelNotFound(_) => (
                    StatusCode::NOT_FOUND,
                    "invalid_request_error",
                    Some("model"),
                    Some("model_not_found"),
                ),
                Self::Server(_) | Self::Infer(_) | Self::Net(_) => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    None,
                    None,
                ),
            };
            let body = ErrorResponse {
                error: ErrorDetail {
                    message: self.to_string(),
                    error_type: error_type.to_owned(),
                    param: param.map(str::to_owned),
                    code: code.map(str::to_owned),
                },
            };
            (status, Json(body)).into_response()
        }
    }
}
