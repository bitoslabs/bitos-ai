//! Decoder-only Transformer LLM architecture, external model loader, and Model Registry (EPIC-04).

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod attention;
pub mod error;
pub mod rope;

pub use attention::CausalSelfAttention;
pub use error::{ModelError, ModelResult};
pub use rope::{RopeScaling, RotaryEmbedding};

/// Hyperparameters for a decoder-only Transformer (RoPE, GQA, SwiGLU, RMSNorm).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub max_seq_len: usize,
}

impl ModelConfig {
    /// ~10M–30M parameter preset for fast local prototyping & Raspberry Pi edge runs.
    #[must_use]
    pub const fn nano() -> Self {
        Self {
            vocab_size: 32_000,
            d_model: 256,
            n_layers: 6,
            n_heads: 8,
            n_kv_heads: 4,
            max_seq_len: 512,
        }
    }

    /// ~125M parameter preset for conversational SFT experiments.
    #[must_use]
    pub const fn small() -> Self {
        Self {
            vocab_size: 32_000,
            d_model: 768,
            n_layers: 12,
            n_heads: 12,
            n_kv_heads: 4,
            max_seq_len: 2048,
        }
    }

    /// Validate architectural invariants before allocating model weights.
    pub fn validate(&self) -> ModelResult<()> {
        if self.vocab_size == 0 {
            return Err(ModelError::InvalidConfig(
                "vocab_size must be greater than 0".into(),
            ));
        }
        if self.d_model == 0 || self.n_layers == 0 || self.max_seq_len == 0 {
            return Err(ModelError::InvalidConfig(
                "d_model, n_layers, and max_seq_len must be greater than 0".into(),
            ));
        }
        if self.n_heads == 0 || self.n_kv_heads == 0 {
            return Err(ModelError::InvalidConfig(
                "n_heads and n_kv_heads must be greater than 0".into(),
            ));
        }
        if !self.d_model.is_multiple_of(self.n_heads) {
            return Err(ModelError::InvalidConfig(format!(
                "d_model ({}) must be divisible by n_heads ({})",
                self.d_model, self.n_heads
            )));
        }
        if self.n_kv_heads > self.n_heads || !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return Err(ModelError::InvalidConfig(format!(
                "n_heads ({}) must be a positive multiple of n_kv_heads ({})",
                self.n_heads, self.n_kv_heads
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_pass_validation() {
        assert!(ModelConfig::nano().validate().is_ok());
        assert!(ModelConfig::small().validate().is_ok());
    }

    #[test]
    fn rejects_invalid_gqa_head_ratio() {
        let mut cfg = ModelConfig::nano();
        cfg.n_kv_heads = 3;
        assert!(matches!(cfg.validate(), Err(ModelError::InvalidConfig(_))));
    }
}
