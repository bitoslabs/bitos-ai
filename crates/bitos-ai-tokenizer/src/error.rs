//! Typed error definitions for `bitos-ai-tokenizer` (T-01.2).

use thiserror::Error;

/// Result alias for tokenizer operations.
pub type TokenizerResult<T> = Result<T, TokenizerError>;

/// Errors produced by tokenization, BPE training, and serialization.
#[derive(Debug, Error)]
pub enum TokenizerError {
    /// Requested vocabulary size is invalid (e.g., smaller than base byte alphabet).
    #[error("invalid vocabulary size {vocab_size}: minimum supported is {min_vocab_size}")]
    InvalidVocabSize {
        vocab_size: usize,
        min_vocab_size: usize,
    },

    /// Token ID is not present in the vocabulary.
    #[error("unknown token id: {0}")]
    UnknownTokenId(u32),

    /// Special token is missing or malformed.
    #[error("invalid special token `{token}`: {reason}")]
    InvalidSpecialToken { token: String, reason: String },

    /// Failed to serialize or deserialize a tokenizer file.
    #[error("tokenizer serialization error: {0}")]
    Serialization(String),

    /// Underlying I/O error.
    #[error("tokenizer I/O error: {0}")]
    Io(#[from] std::io::Error),
}
