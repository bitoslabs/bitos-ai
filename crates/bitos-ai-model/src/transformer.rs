//! Complete Decoder-Only `TransformerLM` (RoPE + GQA + SwiGLU + Pre-Norm RMSNorm + KV-Cache) (T-04.4 & T-04.5).

use std::collections::{BTreeMap, BTreeSet};

use bitos_ai_core::nn::{Embedding, Linear, RmsNorm};
use bitos_ai_core::{DType, Device, Tensor, Var};

use crate::ModelConfig;
use crate::attention::CausalSelfAttention;
use crate::block::TransformerBlock;
use crate::error::{ModelError, ModelResult};
use crate::ffn::SwiGluFfn;
use crate::kv_cache::ModelKvCache;
use crate::precision;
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

/// Preloaded weights for one transformer block, used to construct models without
/// allocating and randomly initializing throwaway weights.
pub(crate) struct TransformerLayerWeights {
    pub attn_norm: Var,
    pub q_proj: Var,
    pub k_proj: Var,
    pub v_proj: Var,
    pub o_proj: Var,
    pub ffn_norm: Var,
    pub gate_proj: Var,
    pub up_proj: Var,
    pub down_proj: Var,
}

impl TransformerLM {
    /// Assemble a model directly from preloaded weight variables (zero random init).
    #[allow(clippy::too_many_lines)]
    pub(crate) fn from_weight_vars(
        config: ModelConfig,
        tok_embedding: Var,
        layer_weights: Vec<TransformerLayerWeights>,
        final_norm_weight: Var,
        lm_head_weight: Option<Var>,
    ) -> ModelResult<Self> {
        config.validate()?;
        if tok_embedding.dims() != [config.vocab_size, config.d_model] {
            return Err(ModelError::WeightShapeMismatch {
                name: "model.embed_tokens.weight".to_owned(),
                expected: vec![config.vocab_size, config.d_model],
                actual: tok_embedding.dims().to_vec(),
            });
        }
        if final_norm_weight.dims() != [config.d_model] {
            return Err(ModelError::WeightShapeMismatch {
                name: "model.norm.weight".to_owned(),
                expected: vec![config.d_model],
                actual: final_norm_weight.dims().to_vec(),
            });
        }
        if layer_weights.len() != config.n_layers {
            return Err(ModelError::InvalidConfig(format!(
                "expected {} transformer layers, got {}",
                config.n_layers,
                layer_weights.len()
            )));
        }
        let rms_norm_eps = config.rms_norm_eps;
        let head_dim = config.d_model / config.n_heads;
        let rope = RotaryEmbedding::new(
            head_dim,
            config.max_seq_len,
            config.rope_theta,
            RopeScaling::None,
        )?;
        let mut layers = Vec::with_capacity(layer_weights.len());
        for weights in layer_weights {
            let attn = CausalSelfAttention::from_linear_weights(
                config.d_model,
                config.n_heads,
                config.n_kv_heads,
                Linear {
                    weight: weights.q_proj,
                    bias: None,
                },
                Linear {
                    weight: weights.k_proj,
                    bias: None,
                },
                Linear {
                    weight: weights.v_proj,
                    bias: None,
                },
                Linear {
                    weight: weights.o_proj,
                    bias: None,
                },
            )?;
            let ffn = SwiGluFfn {
                gate_proj: Linear {
                    weight: weights.gate_proj,
                    bias: None,
                },
                up_proj: Linear {
                    weight: weights.up_proj,
                    bias: None,
                },
                down_proj: Linear {
                    weight: weights.down_proj,
                    bias: None,
                },
            };
            layers.push(TransformerBlock {
                attn_norm: RmsNorm {
                    weight: weights.attn_norm,
                    eps: rms_norm_eps,
                },
                attn,
                ffn_norm: RmsNorm {
                    weight: weights.ffn_norm,
                    eps: rms_norm_eps,
                },
                ffn,
            });
        }
        let lm_head = if config.tie_embeddings {
            None
        } else {
            let weight = lm_head_weight.ok_or_else(|| ModelError::MissingWeight {
                name: "lm_head.weight".to_owned(),
            })?;
            if weight.dims() != [config.vocab_size, config.d_model] {
                return Err(ModelError::WeightShapeMismatch {
                    name: "lm_head.weight".to_owned(),
                    expected: vec![config.vocab_size, config.d_model],
                    actual: weight.dims().to_vec(),
                });
            }
            Some(Linear { weight, bias: None })
        };
        Ok(Self {
            config,
            tok_embeddings: Embedding {
                weight: tok_embedding,
            },
            rope,
            layers,
            final_norm: RmsNorm {
                weight: final_norm_weight,
                eps: rms_norm_eps,
            },
            lm_head,
        })
    }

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

    /// Construct a model from validated named CPU F32 tensors using canonical safetensors names.
    ///
    /// Every required canonical weight must be present with the exact shape implied by `config`,
    /// be a CPU `F32` tensor, and contain only finite values. Unknown tensor names are rejected,
    /// except `lm_head.weight` when `config.tie_embeddings` is `true`, which is ignored to match
    /// [`Self::load_safetensors`] behavior.
    #[allow(clippy::too_many_lines)]
    pub fn from_tensors(
        config: ModelConfig,
        tensors: &BTreeMap<String, Tensor>,
    ) -> ModelResult<Self> {
        config.validate()?;
        let vocab_size = config.vocab_size;
        let d_model = config.d_model;
        let n_layers = config.n_layers;
        let ffn_dim = config.ffn_dim;
        let tie_embeddings = config.tie_embeddings;
        let head_dim = d_model / config.n_heads;
        let kv_dim = config.n_kv_heads * head_dim;

        let mut canonical_keys = BTreeSet::new();
        canonical_keys.insert("model.embed_tokens.weight".to_owned());
        for i in 0..n_layers {
            let prefix = format!("model.layers.{i}");
            for suffix in [
                "input_layernorm.weight",
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "post_attention_layernorm.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            ] {
                canonical_keys.insert(format!("{prefix}.{suffix}"));
            }
        }
        canonical_keys.insert("model.norm.weight".to_owned());
        if !tie_embeddings {
            canonical_keys.insert("lm_head.weight".to_owned());
        }
        for key in tensors.keys() {
            let allowed_tied_lm_head = tie_embeddings && key == "lm_head.weight";
            if !canonical_keys.contains(key) && !allowed_tied_lm_head {
                return Err(ModelError::UnsupportedFormat(format!(
                    "unexpected tensor `{key}` in weight map"
                )));
            }
        }

        let tok_embedding =
            weight_var(tensors, "model.embed_tokens.weight", &[vocab_size, d_model])?;
        let mut layer_weights = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let prefix = format!("model.layers.{i}");
            layer_weights.push(TransformerLayerWeights {
                attn_norm: weight_var(
                    tensors,
                    &format!("{prefix}.input_layernorm.weight"),
                    &[d_model],
                )?,
                q_proj: weight_var(
                    tensors,
                    &format!("{prefix}.self_attn.q_proj.weight"),
                    &[d_model, d_model],
                )?,
                k_proj: weight_var(
                    tensors,
                    &format!("{prefix}.self_attn.k_proj.weight"),
                    &[kv_dim, d_model],
                )?,
                v_proj: weight_var(
                    tensors,
                    &format!("{prefix}.self_attn.v_proj.weight"),
                    &[kv_dim, d_model],
                )?,
                o_proj: weight_var(
                    tensors,
                    &format!("{prefix}.self_attn.o_proj.weight"),
                    &[d_model, d_model],
                )?,
                ffn_norm: weight_var(
                    tensors,
                    &format!("{prefix}.post_attention_layernorm.weight"),
                    &[d_model],
                )?,
                gate_proj: weight_var(
                    tensors,
                    &format!("{prefix}.mlp.gate_proj.weight"),
                    &[ffn_dim, d_model],
                )?,
                up_proj: weight_var(
                    tensors,
                    &format!("{prefix}.mlp.up_proj.weight"),
                    &[ffn_dim, d_model],
                )?,
                down_proj: weight_var(
                    tensors,
                    &format!("{prefix}.mlp.down_proj.weight"),
                    &[d_model, ffn_dim],
                )?,
            });
        }
        let final_norm_weight = weight_var(tensors, "model.norm.weight", &[d_model])?;
        let lm_head_weight = if tie_embeddings {
            None
        } else {
            Some(weight_var(
                tensors,
                "lm_head.weight",
                &[vocab_size, d_model],
            )?)
        };
        Self::from_weight_vars(
            config,
            tok_embedding,
            layer_weights,
            final_norm_weight,
            lm_head_weight,
        )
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

    /// Uncached forward pass returning final normalized hidden states of shape
    /// `[batch_size, seq_len, d_model]` used for embedding extraction.
    pub fn forward_hidden(
        &self,
        token_ids: &[usize],
        batch_size: usize,
        seq_len: usize,
    ) -> ModelResult<Var> {
        if seq_len > self.config.max_seq_len {
            return Err(ModelError::ContextLengthExceeded {
                seq_len,
                max_seq_len: self.config.max_seq_len,
            });
        }
        let mut h = self
            .tok_embeddings
            .forward(token_ids, [batch_size, seq_len])?;
        for layer in &self.layers {
            h = layer.forward(&h, &self.rope, 0, None)?;
        }
        Ok(self.final_norm.forward(&h)?)
    }

    /// Uncached forward pass emulating reduced precision (`DType::F16`/`BF16`) compute,
    /// keeping master parameters in `FP32` with straight-through gradients.
    ///
    /// `DType::F32` delegates to [`Self::forward`].
    pub fn forward_with_precision(
        &self,
        token_ids: &[usize],
        batch_size: usize,
        seq_len: usize,
        dtype: DType,
    ) -> ModelResult<Var> {
        precision::validate_compute_dtype(dtype)?;
        if dtype == DType::F32 {
            return self.forward(token_ids, batch_size, seq_len);
        }
        if seq_len > self.config.max_seq_len {
            return Err(ModelError::ContextLengthExceeded {
                seq_len,
                max_seq_len: self.config.max_seq_len,
            });
        }
        let emb_weight = precision::cast_var(&self.tok_embeddings.weight, dtype)?;
        let mut h = Var::embedding_lookup(&emb_weight, token_ids, [batch_size, seq_len])?;
        h = precision::cast_var(&h, dtype)?;
        for layer in &self.layers {
            h = layer.forward_with_dtype(&h, &self.rope, 0, dtype)?;
        }
        let normed = precision::rms_norm_forward(&self.final_norm, &h, dtype)?;
        let logits = if let Some(head) = &self.lm_head {
            precision::linear_forward(head, &normed, dtype)?
        } else {
            let weight = precision::cast_var(&self.tok_embeddings.weight, dtype)?;
            let wt = weight.transpose(0, 1)?;
            normed.matmul(&wt)?
        };
        Ok(logits)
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

fn weight_var(
    tensors: &BTreeMap<String, Tensor>,
    name: &str,
    expected_shape: &[usize],
) -> ModelResult<Var> {
    let Some(tensor) = tensors.get(name) else {
        return Err(ModelError::MissingWeight {
            name: name.to_owned(),
        });
    };
    if tensor.dims() != expected_shape {
        return Err(ModelError::WeightShapeMismatch {
            name: name.to_owned(),
            expected: expected_shape.to_vec(),
            actual: tensor.dims().to_vec(),
        });
    }
    if tensor.dtype() != DType::F32 || tensor.device() != Device::Cpu {
        return Err(ModelError::UnsupportedFormat(format!(
            "weight `{name}` must be a CPU F32 tensor, got {:?} on {:?}",
            tensor.dtype(),
            tensor.device()
        )));
    }
    let values = tensor.to_vec_f32()?;
    if let Some((index, &value)) = values
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(ModelError::UnsupportedFormat(format!(
            "weight `{name}` contains non-finite value {value} at flat index {index}"
        )));
    }
    Ok(Var::param(Tensor::from_slice(&values, expected_shape)?))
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

    fn weight_map(model: &TransformerLM) -> BTreeMap<String, Tensor> {
        let mut map = BTreeMap::new();
        map.insert(
            "model.embed_tokens.weight".to_owned(),
            model.tok_embeddings.weight.data().clone(),
        );
        for (i, layer) in model.layers.iter().enumerate() {
            let prefix = format!("model.layers.{i}");
            map.insert(
                format!("{prefix}.input_layernorm.weight"),
                layer.attn_norm.weight.data().clone(),
            );
            map.insert(
                format!("{prefix}.self_attn.q_proj.weight"),
                layer.attn.q_proj.weight.data().clone(),
            );
            map.insert(
                format!("{prefix}.self_attn.k_proj.weight"),
                layer.attn.k_proj.weight.data().clone(),
            );
            map.insert(
                format!("{prefix}.self_attn.v_proj.weight"),
                layer.attn.v_proj.weight.data().clone(),
            );
            map.insert(
                format!("{prefix}.self_attn.o_proj.weight"),
                layer.attn.o_proj.weight.data().clone(),
            );
            map.insert(
                format!("{prefix}.post_attention_layernorm.weight"),
                layer.ffn_norm.weight.data().clone(),
            );
            map.insert(
                format!("{prefix}.mlp.gate_proj.weight"),
                layer.ffn.gate_proj.weight.data().clone(),
            );
            map.insert(
                format!("{prefix}.mlp.up_proj.weight"),
                layer.ffn.up_proj.weight.data().clone(),
            );
            map.insert(
                format!("{prefix}.mlp.down_proj.weight"),
                layer.ffn.down_proj.weight.data().clone(),
            );
        }
        map.insert(
            "model.norm.weight".to_owned(),
            model.final_norm.weight.data().clone(),
        );
        if let Some(head) = &model.lm_head {
            map.insert("lm_head.weight".to_owned(), head.weight.data().clone());
        }
        map
    }

    #[test]
    fn from_tensors_rebuilds_tied_and_untied_models_with_matching_logits() {
        let tokens = [1usize, 4, 7, 9];
        for tie in [true, false] {
            let cfg = tiny_config(tie);
            let model = TransformerLM::new(cfg.clone(), 42).unwrap();
            let expected = model
                .forward(&tokens, 1, tokens.len())
                .unwrap()
                .data()
                .as_f32_slice()
                .unwrap()
                .to_vec();
            let map = weight_map(&model);
            let rebuilt = TransformerLM::from_tensors(cfg, &map).unwrap();
            assert_eq!(rebuilt.num_parameters(), model.num_parameters());
            assert_eq!(rebuilt.lm_head.is_some(), !tie);
            let actual = rebuilt
                .forward(&tokens, 1, tokens.len())
                .unwrap()
                .data()
                .as_f32_slice()
                .unwrap()
                .to_vec();
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.iter().zip(&expected) {
                assert!((a - b).abs() < 1e-6, "logits differ: {a} vs {b}");
            }
        }
    }

    #[test]
    fn from_tensors_validates_weights_and_rejects_unknown_tensors() {
        let cfg = tiny_config(false);
        let model = TransformerLM::new(cfg.clone(), 11).unwrap();
        let base = weight_map(&model);

        // Untied models require lm_head.weight.
        let mut missing_head = base.clone();
        missing_head.remove("lm_head.weight");
        assert!(matches!(
            TransformerLM::from_tensors(cfg.clone(), &missing_head),
            Err(ModelError::MissingWeight { ref name }) if name == "lm_head.weight"
        ));

        // Missing per-layer weight reports the canonical name.
        let mut missing_layer = base.clone();
        missing_layer.remove("model.layers.1.mlp.down_proj.weight");
        assert!(matches!(
            TransformerLM::from_tensors(cfg.clone(), &missing_layer),
            Err(ModelError::MissingWeight { ref name })
                if name == "model.layers.1.mlp.down_proj.weight"
        ));

        // Shape mismatch.
        let mut bad_shape = base.clone();
        bad_shape.insert(
            "model.norm.weight".to_owned(),
            Tensor::ones([3], DType::F32, Device::Cpu).unwrap(),
        );
        assert!(matches!(
            TransformerLM::from_tensors(cfg.clone(), &bad_shape),
            Err(ModelError::WeightShapeMismatch { ref name, .. }) if name == "model.norm.weight"
        ));

        // Non-finite values.
        let mut nonfinite = base.clone();
        let mut vals = vec![1.0f32; 32];
        vals[5] = f32::NAN;
        nonfinite.insert(
            "model.norm.weight".to_owned(),
            Tensor::from_slice(&vals, [32]).unwrap(),
        );
        let err = TransformerLM::from_tensors(cfg.clone(), &nonfinite).unwrap_err();
        let rendered = err.to_string();
        assert!(
            rendered.contains("non-finite"),
            "unexpected error: {rendered}"
        );
        assert!(rendered.contains("model.norm.weight"));

        // Wrong dtype.
        let mut wrong_dtype = base.clone();
        wrong_dtype.insert(
            "model.norm.weight".to_owned(),
            Tensor::from_slice_i8(&[1i8; 32], [32]).unwrap(),
        );
        let err = TransformerLM::from_tensors(cfg.clone(), &wrong_dtype).unwrap_err();
        assert!(err.to_string().contains("CPU F32"));

        // Unknown key rejected.
        let mut extra = base.clone();
        extra.insert(
            "model.layers.0.unexpected.weight".to_owned(),
            Tensor::zeros([2, 2], DType::F32, Device::Cpu).unwrap(),
        );
        let err = TransformerLM::from_tensors(cfg, &extra).unwrap_err();
        assert!(err.to_string().contains("unexpected tensor"));

        // Tied models build without lm_head and ignore a stray lm_head when present.
        let tied_cfg = tiny_config(true);
        let tied = TransformerLM::new(tied_cfg.clone(), 11).unwrap();
        let tied_map = weight_map(&tied);
        assert!(!tied_map.contains_key("lm_head.weight"));
        let rebuilt = TransformerLM::from_tensors(tied_cfg.clone(), &tied_map).unwrap();
        assert!(rebuilt.lm_head.is_none());

        let mut with_lm_head = tied_map;
        with_lm_head.insert(
            "lm_head.weight".to_owned(),
            Tensor::zeros([64, 32], DType::F32, Device::Cpu).unwrap(),
        );
        let rebuilt = TransformerLM::from_tensors(tied_cfg, &with_lm_head).unwrap();
        assert!(rebuilt.lm_head.is_none());
    }

    #[test]
    fn forward_with_precision_rounds_compute_values_and_backpropagates_to_master_weights() {
        let cfg = tiny_config(true);
        let model = TransformerLM::new(cfg, 321).unwrap();
        let tokens = [3usize, 14, 15, 9];
        let fp32 = model
            .forward(&tokens, 1, tokens.len())
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
        let bf16 = model
            .forward_with_precision(&tokens, 1, tokens.len(), DType::BF16)
            .unwrap();
        let bf16_vals = bf16.data().to_vec_f32().unwrap();
        let fp16_vals = model
            .forward_with_precision(&tokens, 1, tokens.len(), DType::F16)
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
        assert_eq!(bf16_vals.len(), fp32.len());
        assert!(bf16_vals.iter().all(|v| v.is_finite()));
        assert!(fp16_vals.iter().all(|v| v.is_finite()));
        assert!(
            fp32.iter()
                .zip(bf16_vals.iter())
                .any(|(a, b)| (a - b).abs() > 1e-6),
            "BF16 execution must differ from FP32"
        );
        assert!(
            fp32.iter()
                .zip(fp16_vals.iter())
                .any(|(a, b)| (a - b).abs() > 1e-6),
            "FP16 execution must differ from FP32"
        );

        let loss = bf16.sum_all().unwrap();
        let _ = loss.backward().unwrap();
        for (idx, param) in model.parameters().iter().enumerate() {
            let grad = param
                .grad()
                .unwrap()
                .unwrap_or_else(|| panic!("missing gradient for param {idx}"));
            assert_eq!(grad.dims(), param.dims());
            assert!(grad.as_f32_slice().unwrap().iter().all(|v| v.is_finite()));
        }

        let err = model
            .forward_with_precision(&tokens, 1, tokens.len(), DType::I8)
            .unwrap_err();
        assert!(err.to_string().contains("unsupported mixed-precision"));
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
