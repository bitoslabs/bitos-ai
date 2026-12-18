//! Complete Decoder-Only `TransformerLM` (RoPE + GQA + SwiGLU + Pre-Norm RMSNorm + KV-Cache) (T-04.4 & T-04.5).

use bitos_ai_core::Var;
use bitos_ai_core::nn::{Embedding, Linear, RmsNorm};

use crate::ModelConfig;
use crate::block::TransformerBlock;
use crate::error::{ModelError, ModelResult};
use crate::kv_cache::ModelKvCache;
use crate::rope::{RopeScaling, RotaryEmbedding};

/// Decoder-only Transformer Language Model.
#[derive(Debug, Clone)]
pub struct TransformerLM {
    config: ModelConfig,
    pub tok_embeddings: Embedding,
    pub rope: RotaryEmbedding,
    pub layers: Vec<TransformerBlock>,
    pub final_norm: RmsNorm,
    /// Optional untied LM head (`None` when `config.tie_embeddings == true`).
    pub lm_head: Option<Linear>,
}

impl TransformerLM {
    /// Construct and deterministically initialize a `TransformerLM` from `config` and `seed`.
    pub fn new(config: ModelConfig, seed: u64) -> ModelResult<Self> {
        config.validate()?;
        let head_dim = config.d_model / config.n_heads;

        let tok_embeddings = Embedding::new(config.vocab_size, config.d_model, seed)?;
        let rope = RotaryEmbedding::new(
            head_dim,
            config.max_seq_len,
            config.rope_theta,
            RopeScaling::None,
        )?;

        let mut layers = Vec::with_capacity(config.n_layers);
        for layer_idx in 0..config.n_layers {
            let layer_seed = seed.wrapping_add(((layer_idx + 1) as u64).wrapping_mul(1024));
            layers.push(TransformerBlock::new(
                config.d_model,
                config.n_heads,
                config.n_kv_heads,
                config.ffn_dim,
                config.rms_norm_eps,
                config.n_layers,
                layer_seed,
            )?);
        }

        let final_norm = RmsNorm::new(config.d_model, config.rms_norm_eps)?;
        let lm_head = if config.tie_embeddings {
            None
        } else {
            Some(Linear::new(
                config.d_model,
                config.vocab_size,
                false,
                seed.wrapping_add(999_983),
            )?)
        };

        Ok(Self {
            config,
            tok_embeddings,
            rope,
            layers,
            final_norm,
            lm_head,
        })
    }

    /// Borrow the model configuration.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Allocate a fresh [`ModelKvCache`] sized for this model's layer count.
    #[must_use]
    pub fn new_kv_cache(&self) -> ModelKvCache {
        ModelKvCache::new(self.layers.len())
    }

    /// Exact total number of learnable scalar parameters in this model.
    #[must_use]
    pub fn num_parameters(&self) -> usize {
        self.parameters().iter().map(|p| p.data().numel()).sum()
    }

    /// Full uncached forward pass (used for training and full-context evaluation).
    ///
    /// `token_ids` has length `batch_size * seq_len`. Returns logits of shape `[B, T, vocab_size]`.
    pub fn forward(
        &self,
        token_ids: &[usize],
        batch_size: usize,
        seq_len: usize,
    ) -> ModelResult<Var> {
        self.forward_internal(token_ids, batch_size, seq_len, None)
    }

    /// Cached forward pass for fast prefill & autoregressive token-by-token decoding.
    ///
    /// `token_ids` has length `batch_size * seq_len`. Returns logits of shape `[B, T, vocab_size]`.
    pub fn forward_with_cache(
        &self,
        token_ids: &[usize],
        batch_size: usize,
        seq_len: usize,
        cache: &mut ModelKvCache,
    ) -> ModelResult<Var> {
        if cache.n_layers() != self.layers.len() {
            return Err(ModelError::InvalidConfig(format!(
                "KV-Cache has {} layers, model expects {}",
                cache.n_layers(),
                self.layers.len()
            )));
        }
        self.forward_internal(token_ids, batch_size, seq_len, Some(cache))
    }

    fn forward_internal(
        &self,
        token_ids: &[usize],
        batch_size: usize,
        seq_len: usize,
        mut cache: Option<&mut ModelKvCache>,
    ) -> ModelResult<Var> {
        let pos_offset = cache.as_ref().map_or(0, |c| c.seq_len());
        if pos_offset + seq_len > self.config.max_seq_len {
            return Err(ModelError::ContextLengthExceeded {
                seq_len: pos_offset + seq_len,
                max_seq_len: self.config.max_seq_len,
            });
        }

        let mut h = self
            .tok_embeddings
            .forward(token_ids, [batch_size, seq_len])?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let layer_cache = match cache.as_deref_mut() {
                Some(c) => Some(c.layer_mut(layer_idx)?),
                None => None,
            };
            h = layer.forward(&h, &self.rope, pos_offset, layer_cache)?;
        }

        let normed = self.final_norm.forward(&h)?;
        let logits = if let Some(head) = &self.lm_head {
            head.forward(&normed)?
        } else {
            let wt = self.tok_embeddings.weight.transpose(0, 1)?;
            normed.matmul(&wt)?
        };

        Ok(logits)
    }

    /// Borrow all learnable parameters across embeddings, layers, final norm, and LM head.
    #[must_use]
    pub fn parameters(&self) -> Vec<&Var> {
        let mut params = Vec::new();
        params.extend(self.tok_embeddings.parameters());
        for layer in &self.layers {
            params.extend(layer.parameters());
        }
        params.extend(self.final_norm.parameters());
        if let Some(head) = &self.lm_head {
            params.extend(head.parameters());
        }
        params
    }

    /// Mutably borrow all learnable parameters for optimizer steps.
    pub fn parameters_mut(&mut self) -> Vec<&mut Var> {
        let mut params = Vec::new();
        params.extend(self.tok_embeddings.parameters_mut());
        for layer in &mut self.layers {
            params.extend(layer.parameters_mut());
        }
        params.extend(self.final_norm.parameters_mut());
        if let Some(head) = &mut self.lm_head {
            params.extend(head.parameters_mut());
        }
        params
    }
}

#[cfg(test)]
mod tests {
    use bitos_ai_core::nn::CrossEntropyLoss;

    use super::*;

    fn tiny_config(tie_embeddings: bool) -> ModelConfig {
        ModelConfig {
            vocab_size: 64,
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings,
        }
    }

    #[test]
    fn transformer_param_count_logits_shape_and_backward_stability() {
        for tie in [true, false] {
            let cfg = tiny_config(tie);
            let model = TransformerLM::new(cfg.clone(), 42).unwrap();
            assert_eq!(model.num_parameters(), cfg.estimated_param_count());

            // [B=2, T=5] -> logits [2, 5, 64]
            let tokens = [1usize, 5, 12, 3, 9, 4, 2, 18, 7, 11];
            let targets = [5usize, 12, 3, 9, 4, 2, 18, 7, 11, 0];
            let logits = model.forward(&tokens, 2, 5).unwrap();
            assert_eq!(logits.dims(), &[2, 5, 64]);

            // Compute CrossEntropyLoss and verify backward produces finite, bounded gradient norms.
            let flat_logits = logits.reshape([10, 64]).unwrap();
            let loss = CrossEntropyLoss::new()
                .forward(&flat_logits, &targets)
                .unwrap();
            let store = loss.backward().unwrap();

            for param in model.parameters() {
                let grad = store.get(param).unwrap();
                let norm_sq: f32 = grad
                    .as_f32_slice()
                    .unwrap()
                    .iter()
                    .map(|&v| {
                        assert!(v.is_finite(), "non-finite gradient detected");
                        v * v
                    })
                    .sum();
                assert!(
                    norm_sq.sqrt() < 100.0,
                    "unstable gradient norm: {}",
                    norm_sq.sqrt()
                );
            }
        }
    }

    #[test]
    fn kv_cache_autoregressive_decode_matches_full_uncached_forward() {
        let cfg = tiny_config(true);
        let model = TransformerLM::new(cfg, 123).unwrap();
        let tokens = [3usize, 14, 15, 9, 26, 5];

        // 1. Full uncached forward pass over all 6 tokens.
        let uncached = model.forward(&tokens, 1, tokens.len()).unwrap();
        let uncached_data = uncached.data().as_f32_slice().unwrap();

        // 2. Prefill first 3 tokens, then decode tokens 3, 4, 5 one by one with KV-Cache.
        let mut cache = model.new_kv_cache();
        let prefill_logits = model
            .forward_with_cache(&tokens[..3], 1, 3, &mut cache)
            .unwrap();
        assert_eq!(cache.seq_len(), 3);

        let vocab = model.config().vocab_size;
        for (i, (&c, &u)) in prefill_logits
            .data()
            .as_f32_slice()
            .unwrap()
            .iter()
            .zip(uncached_data[..3 * vocab].iter())
            .enumerate()
        {
            assert!(
                (c - u).abs() < 1e-4,
                "prefill logit mismatch at {i}: cached={c}, uncached={u}"
            );
        }

        for pos in 3..tokens.len() {
            let step_logits = model
                .forward_with_cache(&tokens[pos..=pos], 1, 1, &mut cache)
                .unwrap();
            assert_eq!(cache.seq_len(), pos + 1);
            assert_eq!(step_logits.dims(), &[1, 1, vocab]);

            let step_data = step_logits.data().as_f32_slice().unwrap();
            let expected = &uncached_data[pos * vocab..(pos + 1) * vocab];
            for (v, (&c, &u)) in step_data.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (c - u).abs() < 1e-4,
                    "KV-cache decode mismatch at pos={pos}, vocab={v}: cached={c}, uncached={u}"
                );
            }
        }
    }
}
