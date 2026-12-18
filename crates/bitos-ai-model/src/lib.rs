//! Decoder-only Transformer LLM architecture, external model loader, and Model Registry (EPIC-04).

/// Hyperparameters for a decoder-only Transformer (RoPE, GQA, SwiGLU, RMSNorm).
#[derive(Debug, Clone)]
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
    pub fn nano() -> Self {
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
    pub fn small() -> Self {
        Self {
            vocab_size: 32_000,
            d_model: 768,
            n_layers: 12,
            n_heads: 12,
            n_kv_heads: 4,
            max_seq_len: 2048,
        }
    }
}
