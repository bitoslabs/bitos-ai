//! Typed error definitions for `bitos-ai-data` (T-01.2).

use bitos_ai_tokenizer::TokenizerError;
use thiserror::Error;

/// Result alias for dataset pipeline operations.
pub type DataResult<T> = Result<T, DataError>;

/// Errors produced by dataset ingestion, cleaning, deduplication, sharding, and loading.
#[derive(Debug, Error)]
pub enum DataError {
    /// Data source could not be opened or read.
    #[error("data source `{source_name}` error: {reason}")]
    Source { source_name: String, reason: String },

    /// Binary shard header or payload is corrupted or incompatible.
    #[error("invalid dataset shard `{path}`: {reason}")]
    InvalidShard { path: String, reason: String },

    /// Shard SHA-256 integrity verification failed.
    #[error("shard checksum mismatch for `{path}`: expected {expected}, got {actual}")]
    ChecksumMismatch {
        path: String,
        expected: String,
        actual: String,
    },

    /// Dataset is empty or has fewer tokens than required for one sequence.
    #[error("insufficient data: need at least {required} tokens, found {available}")]
    InsufficientData { required: usize, available: usize },

    /// Tokenizer error during dataset preparation.
    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),

    /// Document format conversion, parsing, or chunking error.
    #[error("transform error: {0}")]
    Transform(String),

    /// Underlying I/O error.
    #[error("data I/O error: {0}")]
    Io(#[from] std::io::Error),
}
