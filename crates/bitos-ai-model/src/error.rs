//! Typed error definitions for `bitos-ai-model` (T-01.2).

use bitos_ai_core::CoreError;
use thiserror::Error;

/// Result alias for model operations.
pub type ModelResult<T> = Result<T, ModelError>;

/// Errors produced by model configuration, forward passes, weight loading, and registry checks.
#[derive(Debug, Error)]
pub enum ModelError {
    /// Model hyperparameters are inconsistent or invalid.
    #[error("invalid model config: {0}")]
    InvalidConfig(String),

    /// Required weight tensor is missing from a checkpoint.
    #[error("missing weight tensor `{name}`")]
    MissingWeight { name: String },

    /// Weight tensor shape does not match the model architecture.
    #[error("weight `{name}` shape mismatch: expected {expected:?}, got {actual:?}")]
    WeightShapeMismatch {
        name: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },

    /// Model checkpoint SHA-256 verification failed.
    #[error("checksum mismatch for model `{model_id}`: expected {expected}, got {actual}")]
    ChecksumMismatch {
        model_id: String,
        expected: String,
        actual: String,
    },

    /// Unsupported external model format or architecture.
    #[error("unsupported model format or architecture: {0}")]
    UnsupportedFormat(String),

    /// Sequence length exceeded the model's maximum context window.
    #[error("sequence length {seq_len} exceeds max context length {max_seq_len}")]
    ContextLengthExceeded { seq_len: usize, max_seq_len: usize },

    /// Underlying tensor/core error.
    #[error(transparent)]
    Core(#[from] CoreError),

    /// Underlying I/O error.
    #[error("model I/O error: {0}")]
    Io(#[from] std::io::Error),
}
