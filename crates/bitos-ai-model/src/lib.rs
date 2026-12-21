//! Decoder-only Transformer LLM architecture, external model loader, and Model Registry (EPIC-04).

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::collections::BTreeMap;

pub mod attention;
pub mod block;
pub mod error;
pub mod external;
pub mod ffn;
pub mod flash_attention;
pub mod kv_cache;
pub mod lora;
pub mod paged_kv;
mod precision;
pub mod registry;
pub mod rope;
pub mod safetensors;
pub mod transformer;

pub use attention::CausalSelfAttention;
pub use block::TransformerBlock;
pub use error::{ModelError, ModelResult};
pub use external::{ExternalArch, GgufReader, GgufTensorInfo, GgufValue};
pub use ffn::{SwiGluFfn, default_swiglu_hidden_dim};
pub use flash_attention::{
    FlashAttentionConfig, flash_attention_forward, flash_attention_forward_cached,
    flash_attention_scratch_bytes, standard_attention_score_bytes,
};
pub use kv_cache::{LayerKvCache, ModelKvCache};
pub use lora::{LoraConfig, LoraLinear};
pub use paged_kv::{
    BlockId, PagedKvConfig, PagedKvPool, SequenceKvTable, paged_flash_attention_forward,
};
pub use registry::{ModelManifestEntry, ModelRegistry, compute_file_sha256};
pub use rope::{RopeScaling, RotaryEmbedding};
pub use safetensors::{
    MODEL_CONFIG_METADATA_KEY, MmapSafetensors, SafetensorInfo, infer_model_config,
    load_safetensors_auto, load_safetensors_auto_inference, read_model_config, save_safetensors,
};
pub use transformer::TransformerLM;

/// Hyperparameters for a decoder-only Transformer (RoPE, GQA, SwiGLU, Pre-Norm RMSNorm).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub ffn_dim: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub tie_embeddings: bool,
}

impl ModelConfig {
    /// ~13M parameter preset for fast local prototyping & Raspberry Pi edge runs.
    #[must_use]
    pub const fn nano() -> Self {
        Self {
            vocab_size: 32_000,
            d_model: 256,
            n_layers: 6,
            n_heads: 8,
            n_kv_heads: 4,
            ffn_dim: 768,
            max_seq_len: 512,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    /// ~120M parameter preset for conversational SFT experiments.
    #[must_use]
    pub const fn small() -> Self {
        Self {
            vocab_size: 32_000,
            d_model: 768,
            n_layers: 12,
            n_heads: 12,
            n_kv_heads: 4,
            ffn_dim: 2560,
            max_seq_len: 2048,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    /// ~480M parameter preset for strong multilingual (EN/TH/LO/code) reasoning.
    #[must_use]
    pub const fn base() -> Self {
        Self {
            vocab_size: 32_000,
            d_model: 1280,
            n_layers: 24,
            n_heads: 20,
            n_kv_heads: 4,
            ffn_dim: 3584,
            max_seq_len: 4096,
            rope_theta: 100_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    /// ~1.15B parameter preset for production local & distributed inference.
    #[must_use]
    pub const fn large() -> Self {
        Self {
            vocab_size: 32_000,
            d_model: 2048,
            n_layers: 24,
            n_heads: 16,
            n_kv_heads: 4,
            ffn_dim: 5632,
            max_seq_len: 8192,
            rope_theta: 500_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    /// Analytical total learnable parameter count for this configuration.
    #[must_use]
    pub const fn estimated_param_count(&self) -> usize {
        let head_dim = self.d_model / self.n_heads;
        let kv_dim = self.n_kv_heads * head_dim;
        let embed = self.vocab_size * self.d_model;
        let lm_head = if self.tie_embeddings { 0 } else { embed };
        let attn_per_layer = 2 * self.d_model * self.d_model + 2 * self.d_model * kv_dim;
        let ffn_per_layer = 3 * self.d_model * self.ffn_dim;
        let norms_per_layer = 2 * self.d_model;
        let final_norm = self.d_model;
        embed
            + lm_head
            + self.n_layers * (attn_per_layer + ffn_per_layer + norms_per_layer)
            + final_norm
    }

    /// Validate architectural invariants before allocating model weights.
    pub fn validate(&self) -> ModelResult<()> {
        if self.vocab_size == 0 {
            return Err(ModelError::InvalidConfig(
                "vocab_size must be greater than 0".into(),
            ));
        }
        if self.d_model == 0 || self.n_layers == 0 || self.ffn_dim == 0 || self.max_seq_len == 0 {
            return Err(ModelError::InvalidConfig(
                "d_model, n_layers, ffn_dim, and max_seq_len must be greater than 0".into(),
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
        let head_dim = self.d_model / self.n_heads;
        if !head_dim.is_multiple_of(2) {
            return Err(ModelError::InvalidConfig(format!(
                "head_dim ({head_dim}) must be even for RoPE"
            )));
        }
        if self.n_kv_heads > self.n_heads || !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return Err(ModelError::InvalidConfig(format!(
                "n_heads ({}) must be a positive multiple of n_kv_heads ({})",
                self.n_heads, self.n_kv_heads
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 1.0 {
            return Err(ModelError::InvalidConfig(format!(
                "rope_theta must be finite and > 1.0, got {}",
                self.rope_theta
            )));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(ModelError::InvalidConfig(format!(
                "rms_norm_eps must be finite and > 0.0, got {}",
                self.rms_norm_eps
            )));
        }
        Ok(())
    }

    /// Serialize this config to compact JSON for safetensors metadata.
    pub fn to_metadata_json(&self) -> ModelResult<String> {
        serde_json::to_string(self).map_err(|err| {
            ModelError::UnsupportedFormat(format!("failed to serialize model config: {err}"))
        })
    }

    /// Insert the JSON config into a safetensors metadata map.
    pub fn insert_safetensors_metadata(
        &self,
        metadata: &mut BTreeMap<String, String>,
    ) -> ModelResult<()> {
        metadata.insert(
            MODEL_CONFIG_METADATA_KEY.to_owned(),
            self.to_metadata_json()?,
        );
        Ok(())
    }

    /// Extract and validate config from safetensors metadata; `Ok(None)` if the key is absent.
    /// Returns `Err` if the key is present but invalid JSON or fails [`Self::validate`].
    pub fn from_safetensors_metadata(
        metadata: &BTreeMap<String, String>,
    ) -> ModelResult<Option<Self>> {
        let Some(raw) = metadata.get(MODEL_CONFIG_METADATA_KEY) else {
            return Ok(None);
        };
        let cfg: Self = serde_json::from_str(raw).map_err(|err| {
            ModelError::UnsupportedFormat(format!(
                "invalid model config JSON in `{MODEL_CONFIG_METADATA_KEY}`: {err}"
            ))
        })?;
        cfg.validate()?;
        Ok(Some(cfg))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_presets_validate_and_match_target_parameter_scales() {
        let nano = ModelConfig::nano();
        let small = ModelConfig::small();
        let base = ModelConfig::base();
        let large = ModelConfig::large();

        for cfg in [&nano, &small, &base, &large] {
            cfg.validate().unwrap();
        }

        assert!((10_000_000..=30_000_000).contains(&nano.estimated_param_count()));
        assert!((100_000_000..=150_000_000).contains(&small.estimated_param_count()));
        assert!((400_000_000..=600_000_000).contains(&base.estimated_param_count()));
        assert!(large.estimated_param_count() >= 1_000_000_000);
    }

    #[test]
    fn rejects_invalid_gqa_head_ratio() {
        let mut cfg = ModelConfig::nano();
        cfg.n_kv_heads = 3;
        assert!(matches!(cfg.validate(), Err(ModelError::InvalidConfig(_))));
    }
}
