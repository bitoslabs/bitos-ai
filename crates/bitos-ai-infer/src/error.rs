//! Typed error definitions for `bitos-ai-infer` (T-01.2).

use bitos_ai_core::CoreError;
use bitos_ai_model::ModelError;
use bitos_ai_quant::QuantError;
use bitos_ai_tokenizer::TokenizerError;
use thiserror::Error;

/// Result alias for inference and sampling operations.
pub type InferResult<T> = Result<T, InferError>;

/// Errors produced by autoregressive generation, sampling, and KV-cache management.
#[derive(Debug, Error)]
pub enum InferError {
    /// Sampling parameters are out of valid bounds.
    #[error("invalid sampling config: {0}")]
    InvalidSamplingConfig(String),

    /// Prompt is empty or exceeds the maximum context length.
    #[error("invalid prompt: {0}")]
    InvalidPrompt(String),

    /// Generation was cancelled by the caller or runtime.
    #[error("inference request cancelled")]
    Cancelled,

    /// Requested inference operation is not supported by the selected model backend.
    #[error("unsupported inference operation: {0}")]
    Unsupported(String),

    /// AI agent runtime, tool, sandbox, or memory error.
    #[error("agent error: {0}")]
    Agent(String),

    /// Underlying tensor/core error.
    #[error(transparent)]
    Core(#[from] CoreError),

    /// Underlying model error.
    #[error(transparent)]
    Model(#[from] ModelError),

    /// Underlying tokenizer error.
    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),

    /// Underlying quantization error.
    #[error(transparent)]
    Quant(#[from] QuantError),

    /// Distributed pipeline/worker transport error.
    #[error("distributed inference error: {0}")]
    Distributed(String),
}
