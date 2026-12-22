//! Typed error definitions for `bitos-ai-train` (T-01.2).

use bitos_ai_core::CoreError;
use bitos_ai_data::DataError;
use bitos_ai_model::ModelError;
use thiserror::Error;

/// Result alias for training and evaluation operations.
pub type TrainResult<T> = Result<T, TrainError>;

/// Errors produced by optimizers, schedulers, checkpoints, training loops, and evaluation.
#[derive(Debug, Error)]
pub enum TrainError {
    /// Training hyperparameters or configuration are invalid.
    #[error("invalid training config: {0}")]
    InvalidConfig(String),

    /// Numerical instability detected during training (e.g., NaN or Inf loss).
    #[error("numerical instability at step {step}: {detail}")]
    NumericalInstability { step: usize, detail: String },

    /// Checkpoint save or resume failed.
    #[error("checkpoint error at `{path}`: {reason}")]
    Checkpoint { path: String, reason: String },

    /// Underlying tensor/core error.
    #[error(transparent)]
    Core(#[from] CoreError),

    /// Underlying model error.
    #[error(transparent)]
    Model(#[from] ModelError),

    /// Underlying data pipeline error.
    #[error(transparent)]
    Data(#[from] DataError),

    /// Underlying I/O error.
    #[error("training I/O error: {0}")]
    Io(#[from] std::io::Error),
}
