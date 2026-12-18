//! High-performance inference, sampling, streaming, continuous batching, and speculative decoding (EPIC-07).

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod error;

pub use error::{InferError, InferResult};

/// Sampling configuration for autoregressive token generation.
#[derive(Debug, Clone)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub max_new_tokens: usize,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            repetition_penalty: 1.1,
            max_new_tokens: 256,
        }
    }
}

impl SamplingConfig {
    /// Validate sampling hyperparameters before starting generation.
    pub fn validate(&self) -> InferResult<()> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(InferError::InvalidSamplingConfig(
                "temperature must be finite and >= 0.0".into(),
            ));
        }
        if !self.top_p.is_finite() || !(0.0..=1.0).contains(&self.top_p) || self.top_p == 0.0 {
            return Err(InferError::InvalidSamplingConfig(
                "top_p must be in (0.0, 1.0]".into(),
            ));
        }
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            return Err(InferError::InvalidSamplingConfig(
                "min_p must be in [0.0, 1.0]".into(),
            ));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(InferError::InvalidSamplingConfig(
                "repetition_penalty must be finite and > 0.0".into(),
            ));
        }
        Ok(())
    }
}
