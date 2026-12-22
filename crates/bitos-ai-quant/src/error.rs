//! Typed error definitions for `bitos-ai-quant` (T-01.2).

use bitos_ai_core::CoreError;
use thiserror::Error;

/// Result alias for quantization operations.
pub type QuantResult<T> = Result<T, QuantError>;

/// Errors produced by post-training quantization and quantized kernel execution.
#[derive(Debug, Error)]
pub enum QuantError {
    /// Requested quantization format is not supported or disabled at compile time.
    #[error("unsupported quantization format: {0}")]
    UnsupportedFormat(String),

    /// Tensor dimension is not divisible by the quantization block size.
    #[error("invalid block alignment: length {len} is not divisible by block size {block_size}")]
    InvalidBlockAlignment { len: usize, block_size: usize },

    /// Quantized payload buffer is corrupted or truncated.
    #[error("corrupted quantized buffer: {0}")]
    CorruptedBuffer(String),

    /// Underlying tensor/core error.
    #[error(transparent)]
    Core(#[from] CoreError),
}
