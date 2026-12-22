//! Causal Multi-Head Attention & Grouped-Query Attention (GQA) with RoPE (T-04.2).

use bitos_ai_core::nn::Linear;
use bitos_ai_core::{DType, Shape, Tensor, TensorStorage, Var};

use crate::error::{ModelError, ModelResult};
use crate::flash_attention::{FlashAttentionConfig, flash_attention_forward_cached};
use crate::kv_cache::LayerKvCache;
use crate::precision;
use crate::rope::RotaryEmbedding;

/// Build an additive causal attention mask of shape `[1, 1, q_len, k_len]`.
///
/// Entries where `k_pos > pos_offset + q_pos` are masked with `-inf` so softmax
/// assigns exactly zero probability and zero gradient to future positions.
pub(crate) fn causal_mask(q_len: usize, k_len: usize, pos_offset: usize) -> ModelResult<Tensor> {
    let mut data = vec![0.0f32; q_len * k_len];
    for q in 0..q_len {
        let q_abs = pos_offset + q;
        let row = q * k_len;
        for k in 0..k_len {
            if k > q_abs {
                data[row + k] = f32::NEG_INFINITY;
            }
        }
    }
    Ok(Tensor::from_storage(
        Shape::from([1, 1, q_len, k_len]),
        TensorStorage::from_f32_vec(data),
    )?)
}

/// Causal Self-Attention supporting standard MHA (`n_kv_heads == n_heads`),
/// GQA (`1 < n_kv_heads < n_heads`), and MQA (`n_kv_heads == 1`).
#[derive(Debug, Clone)]
pub struct CausalSelfAttention {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
}

impl CausalSelfAttention {
    fn validate_dimensions(
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
    ) -> ModelResult<usize> {
        if d_model == 0 || n_heads == 0 || n_kv_heads == 0 {
            return Err(ModelError::InvalidConfig(
                "attention dimensions must be > 0".into(),
            ));
        }
        if !d_model.is_multiple_of(n_heads) {
            return Err(ModelError::InvalidConfig(format!(
                "d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )));
        }
        if n_kv_heads > n_heads || !n_heads.is_multiple_of(n_kv_heads) {
            return Err(ModelError::InvalidConfig(format!(
                "n_heads ({n_heads}) must be a positive multiple of n_kv_heads ({n_kv_heads})"
            )));
        }
        Ok(d_model / n_heads)
    }

    /// Construct a new `CausalSelfAttention` layer with deterministic per-projection seeds.
    pub fn new(d_model: usize, n_heads: usize, n_kv_heads: usize, seed: u64) -> ModelResult<Self> {
        let head_dim = Self::validate_dimensions(d_model, n_heads, n_kv_heads)?;
        let kv_dim = n_kv_heads * head_dim;

        let q_proj = Linear::new(d_model, d_model, false, seed)?;
        let k_proj = Linear::new(d_model, kv_dim, false, seed.wrapping_add(1))?;
        let v_proj = Linear::new(d_model, kv_dim, false, seed.wrapping_add(2))?;
        let o_proj = Linear::new(d_model, d_model, false, seed.wrapping_add(3))?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            n_heads,
            n_kv_heads,
            head_dim,
        })
    }

    /// Construct attention from preloaded projection weights without random initialization.
    pub(crate) fn from_linear_weights(
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
        q_proj: Linear,
        k_proj: Linear,
        v_proj: Linear,
        o_proj: Linear,
    ) -> ModelResult<Self> {
        let head_dim = Self::validate_dimensions(d_model, n_heads, n_kv_heads)?;
        let kv_dim = n_kv_heads * head_dim;
        let expected = [
            ("q_proj", vec![d_model, d_model]),
            ("k_proj", vec![kv_dim, d_model]),
            ("v_proj", vec![kv_dim, d_model]),
            ("o_proj", vec![d_model, d_model]),
        ];
        for ((name, dims), proj) in expected
            .into_iter()
            .zip([&q_proj, &k_proj, &v_proj, &o_proj])
        {
            if proj.weight.dims() != dims.as_slice() || proj.bias.is_some() {
                return Err(ModelError::WeightShapeMismatch {
                    name: name.to_owned(),
                    expected: dims,
                    actual: proj.weight.dims().to_vec(),
                });
            }
        }
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            n_heads,
            n_kv_heads,
            head_dim,
        })
    }

    /// Number of query heads.
    #[must_use]
    pub const fn n_heads(&self) -> usize {
        self.n_heads
    }

    /// Number of key/value heads (`<= n_heads`).
    #[must_use]
    pub const fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    /// Per-head dimension (`d_model / n_heads`).
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Forward pass for input `x` of shape `[B, T, d_model]` with RoPE and strict causal masking.
    pub fn forward(&self, x: &Var, rope: &RotaryEmbedding, pos_offset: usize) -> ModelResult<Var> {
        self.forward_with_cache(x, rope, pos_offset, None)
    }

    /// Uncached forward pass using reduced-precision (`FP16`/`BF16`-rounded) compute values.
    pub fn forward_with_dtype(
        &self,
        x: &Var,
        rope: &RotaryEmbedding,
        pos_offset: usize,
        dtype: DType,
    ) -> ModelResult<Var> {
        precision::validate_compute_dtype(dtype)?;
        if dtype == DType::F32 {
            return self.forward(x, rope, pos_offset);
        }
        if x.data().rank() != 3 {
            return Err(ModelError::InvalidConfig(format!(
                "CausalSelfAttention expects 3-D input [B, T, D], got {:?}",
                x.dims()
            )));
        }
        let batch = x.dims()[0];
        let seq_len = x.dims()[1];
        let d_model = x.dims()[2];
        let expected_d = self.n_heads * self.head_dim;
        if d_model != expected_d {
            return Err(ModelError::InvalidConfig(format!(
                "CausalSelfAttention input dim mismatch: expected {expected_d}, got {d_model}"
            )));
        }
        let x = precision::cast_var(x, dtype)?;
        let q = precision::linear_forward(&self.q_proj, &x, dtype)?
            .reshape([batch, seq_len, self.n_heads, self.head_dim])?
            .transpose(1, 2)?;
        let k = precision::linear_forward(&self.k_proj, &x, dtype)?
            .reshape([batch, seq_len, self.n_kv_heads, self.head_dim])?
            .transpose(1, 2)?;
        let v = precision::linear_forward(&self.v_proj, &x, dtype)?
            .reshape([batch, seq_len, self.n_kv_heads, self.head_dim])?
            .transpose(1, 2)?;

        let q = precision::cast_var(&rope.apply(&q, pos_offset)?, dtype)?;
        let k = precision::cast_var(&rope.apply(&k, pos_offset)?, dtype)?;
        let v = precision::cast_var(&v, dtype)?;

        let repeat_factor = self.n_heads / self.n_kv_heads;
        let k = precision::cast_var(&k.repeat_interleave(1, repeat_factor)?, dtype)?;
        let v = precision::cast_var(&v.repeat_interleave(1, repeat_factor)?, dtype)?;

        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let kt = k.transpose(2, 3)?;
        let mut scores = precision::cast_var(&q.matmul(&kt)?.mul_scalar(scale)?, dtype)?;
        if seq_len > 1 {
            let mask = causal_mask(seq_len, seq_len, pos_offset)?;
            scores = precision::cast_var(&scores.add(&Var::constant(mask))?, dtype)?;
        }
        let weights = precision::cast_var(&scores.softmax(3)?, dtype)?;
        let context = precision::cast_var(
            &weights
                .matmul(&v)?
                .transpose(1, 2)?
                .reshape([batch, seq_len, expected_d])?,
            dtype,
        )?;
        precision::linear_forward(&self.o_proj, &context, dtype)
    }

    /// Forward pass with optional per-layer [`LayerKvCache`] for fast autoregressive decoding.
    pub fn forward_with_cache(
        &self,
        x: &Var,
        rope: &RotaryEmbedding,
        pos_offset: usize,
        cache: Option<&mut LayerKvCache>,
    ) -> ModelResult<Var> {
        if x.data().rank() != 3 {
            return Err(ModelError::InvalidConfig(format!(
                "CausalSelfAttention expects 3-D input [B, T, D], got {:?}",
                x.dims()
            )));
        }
        let batch = x.dims()[0];
        let seq_len = x.dims()[1];
        let d_model = x.dims()[2];
        let expected_d = self.n_heads * self.head_dim;
        if d_model != expected_d {
            return Err(ModelError::InvalidConfig(format!(
                "CausalSelfAttention input dim mismatch: expected {expected_d}, got {d_model}"
            )));
        }

        // Project Q, K, V -> [B, H, T, head_dim]
        let q = self
            .q_proj
            .forward(x)?
            .reshape([batch, seq_len, self.n_heads, self.head_dim])?
            .transpose(1, 2)?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape([batch, seq_len, self.n_kv_heads, self.head_dim])?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape([batch, seq_len, self.n_kv_heads, self.head_dim])?
            .transpose(1, 2)?;

        // Apply RoPE to Q and K at `pos_offset`.
        let q = rope.apply(&q, pos_offset)?;
        let k = rope.apply(&k, pos_offset)?;

        // Cached inference path: append rows in place (amortized growth, no full
        // concat copies) and run tiled FlashAttention directly over the cache.
        if let Some(kv_cache) = cache {
            if kv_cache.seq_len() != pos_offset {
                return Err(ModelError::InvalidConfig(format!(
                    "KV-Cache position mismatch: cache has {} tokens but pos_offset is {pos_offset}",
                    kv_cache.seq_len()
                )));
            }
            kv_cache.append_tokens(k.data(), v.data())?;
            let cfg = FlashAttentionConfig {
                causal: true,
                pos_offset,
                ..FlashAttentionConfig::default()
            };
            let context = flash_attention_forward_cached(q.data(), kv_cache, cfg)?;
            let context = Var::constant(context)
                .transpose(1, 2)?
                .reshape([batch, seq_len, expected_d])?;
            return Ok(self.o_proj.forward(&context)?);
        }
        let total_k = k.dims()[2];

        // Expand KV heads for GQA (`n_heads / n_kv_heads` repeats; zero-copy when MHA).
        let repeat_factor = self.n_heads / self.n_kv_heads;
        let k = k.repeat_interleave(1, repeat_factor)?;
        let v = v.repeat_interleave(1, repeat_factor)?;

        // Scaled dot-product attention: (Q @ K^T) / sqrt(head_dim)
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let kt = k.transpose(2, 3)?;
        let mut scores = q.matmul(&kt)?.mul_scalar(scale)?;

        if seq_len > 1 {
            let mask = causal_mask(seq_len, total_k, pos_offset)?;
            scores = scores.add(&Var::constant(mask))?;
        }

        let weights = scores.softmax(3)?;
        let context = weights
            .matmul(&v)?
            .transpose(1, 2)?
            .reshape([batch, seq_len, expected_d])?;

        Ok(self.o_proj.forward(&context)?)
    }

    /// Borrow all learnable projection parameters.
    #[must_use]
    pub fn parameters(&self) -> Vec<&Var> {
        let mut params = Vec::with_capacity(4);
        params.extend(self.q_proj.parameters());
        params.extend(self.k_proj.parameters());
        params.extend(self.v_proj.parameters());
        params.extend(self.o_proj.parameters());
        params
    }

    /// Mutably borrow all learnable projection parameters.
    pub fn parameters_mut(&mut self) -> Vec<&mut Var> {
        let mut params = Vec::with_capacity(4);
        params.extend(self.q_proj.parameters_mut());
        params.extend(self.k_proj.parameters_mut());
        params.extend(self.v_proj.parameters_mut());
        params.extend(self.o_proj.parameters_mut());
        params
    }
}

#[cfg(test)]
mod tests {
    use bitos_ai_core::autograd::{GradCheckConfig, check_grad};
    use bitos_ai_core::{DType, Device};

    use super::*;
    use crate::rope::RopeScaling;

    #[test]
    fn gqa_enforces_strict_causal_masking() {
        // n_heads = 4, n_kv_heads = 2 (GQA), d_model = 16, head_dim = 4
        let attn = CausalSelfAttention::new(16, 4, 2, 42).unwrap();
        let rope = RotaryEmbedding::new(4, 32, 10_000.0, RopeScaling::None).unwrap();

        let x1_data = Tensor::randn([1, 5, 16], 10, DType::F32, Device::Cpu)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let mut x2_data = x1_data.clone();
        // Perturb ONLY the last token (index 4).
        for v in &mut x2_data[4 * 16..5 * 16] {
            *v += 5.0;
        }

        let x1 = Var::constant(Tensor::from_slice(&x1_data, [1, 5, 16]).unwrap());
        let x2 = Var::constant(Tensor::from_slice(&x2_data, [1, 5, 16]).unwrap());

        let y1 = attn.forward(&x1, &rope, 0).unwrap();
        let y2 = attn.forward(&x2, &rope, 0).unwrap();

        let o1 = y1.data().as_f32_slice().unwrap();
        let o2 = y2.data().as_f32_slice().unwrap();

        // Positions 0..4 MUST be completely unaffected by perturbing future token 4.
        for i in 0..(4 * 16) {
            assert!(
                (o1[i] - o2[i]).abs() < 1e-6,
                "causal leak detected at element {i}: {} vs {}",
                o1[i],
                o2[i]
            );
        }

        // Position 4 MUST change.
        let last_diff: f32 = (4 * 16..5 * 16).map(|i| (o1[i] - o2[i]).abs()).sum();
        assert!(last_diff > 1e-3, "expected token 4 output to change");
    }

    #[test]
    fn gqa_passes_numerical_grad_check() {
        let attn = CausalSelfAttention::new(8, 4, 2, 77).unwrap();
        let rope = RotaryEmbedding::new(2, 16, 10_000.0, RopeScaling::None).unwrap();
        let x = Tensor::randn([1, 3, 8], 55, DType::F32, Device::Cpu).unwrap();
        let w = Tensor::randn([1, 3, 8], 56, DType::F32, Device::Cpu).unwrap();

        check_grad(std::slice::from_ref(&x), GradCheckConfig::default(), |xs| {
            let y = attn.forward(&xs[0], &rope, 0).map_err(|e| {
                bitos_ai_core::CoreError::InvalidShape {
                    shape: xs[0].dims().to_vec(),
                    reason: e.to_string(),
                }
            })?;
            y.mul(&Var::constant(w.clone()))?.sum_all()
        })
        .unwrap();
    }
}
