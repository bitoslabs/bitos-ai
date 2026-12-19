//! Typed errors for the `bitos-ai-sdk` developer SDK (T-11.4).

use thiserror::Error;

/// Result alias for SDK operations.
pub type SdkResult<T> = Result<T, SdkError>;

/// Errors produced by local, HTTP server, and Nostr inference backends.
#[derive(Debug, Error)]
pub enum SdkError {
    /// Invalid configuration, URL, or request input.
    #[error("invalid SDK input: {0}")]
    InvalidInput(String),

    /// Network transport or socket failure.
    #[error("transport error: {0}")]
    Transport(String),

    /// WebSocket connection, transport, or protocol failure.
    #[error("WebSocket error: {0}")]
    WebSocket(String),

    /// Server returned a non-success HTTP status.
    #[error("HTTP request failed with status {status}: {message}")]
    HttpStatus {
        /// HTTP status code.
        status: u16,
        /// Server-supplied error message or response body.
        message: String,
    },

    /// Malformed or unexpected response payload/protocol frame.
    #[error("protocol error: {0}")]
    Protocol(String),

    /// Local inference failure.
    #[error("inference error: {0}")]
    Inference(String),

    /// Nostr DVM relay or event failure.
    #[error("Nostr DVM error: {0}")]
    Nostr(String),

    /// JSON serialization or parsing failure.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}
