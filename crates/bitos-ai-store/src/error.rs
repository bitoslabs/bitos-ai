//! Typed errors for the local model store.

use std::path::PathBuf;

use bitos_ai_model::ModelError;
use thiserror::Error;

/// Result alias for store operations.
pub type StoreResult<T> = Result<T, StoreError>;

/// Errors produced by model store paths, registry persistence, import, and verification.
#[derive(Debug, Error)]
pub enum StoreError {
    /// Underlying I/O error.
    #[error("store I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Underlying model registry/checksum error.
    #[error(transparent)]
    Model(#[from] ModelError),

    /// Model identifier is empty or contains unsafe path characters.
    #[error(
        "invalid model id `{0}`: use only letters, digits, '.', '_' and '-' (no path separators)"
    )]
    InvalidModelId(String),

    /// No model matches the given id or hash.
    #[error("model not found: `{0}` (run `bitos-ai model list` to see installed models)")]
    ModelNotFound(String),

    /// A model with this id already exists and overwrite was not requested.
    #[error("model `{0}` already exists (pass --force to overwrite)")]
    ModelAlreadyExists(String),

    /// A concurrent store operation holds the registry lock.
    #[error(
        "store is locked by another operation ({0}); remove the lock file if no process is running"
    )]
    LockBusy(PathBuf),

    /// Refused to modify a file outside the store home directory.
    #[error("refusing to remove file outside store home: {}", .0.display())]
    PathOutsideStore(PathBuf),

    /// Invalid store operation argument.
    #[error("invalid store argument: {0}")]
    InvalidArgument(String),

    /// A resumable download failed.
    #[error("download failed: {0}")]
    Download(String),

    /// A downloaded file did not match its expected SHA-256 digest.
    #[error(
        "download integrity mismatch for {}: expected {expected}, got {actual}",
        .path.display()
    )]
    ChecksumMismatch {
        /// Destination file path.
        path: PathBuf,
        /// Expected lowercase hex SHA-256 digest.
        expected: String,
        /// Actual lowercase hex SHA-256 digest.
        actual: String,
    },

    /// A downloaded file did not match its expected size.
    #[error("download size mismatch for {}: expected {expected} bytes, got {actual}", .path.display())]
    SizeMismatch {
        /// Destination file path.
        path: PathBuf,
        /// Expected size in bytes.
        expected: u64,
        /// Actual size in bytes.
        actual: u64,
    },
}
