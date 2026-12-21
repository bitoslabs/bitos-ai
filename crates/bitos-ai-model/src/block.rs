//! Pre-Norm Decoder Transformer Block (`RMSNorm` + GQA + Residual + `RMSNorm` + SwiGLU + Residual) (T-04.3).

use bitos_ai_core::nn::RmsNorm;
use bitos_ai_core::{DType, Var};

use crate::attention::CausalSelfAttention;
use crate::error::ModelResult;
use crate::ffn::SwiGluFfn;
use crate::kv_cache::LayerKvCache;
use crate::precision;
use crate::rope::RotaryEmbedding;

/// Single Pre-Norm Decoder-Only Transformer Block.
#[derive(Debug, Clone)]
pub struct TransformerBlock {
    pub attn_norm: RmsNorm,
    pub attn: CausalSelfAttention,
    pub ffn_norm: RmsNorm,
    pub ffn: SwiGluFfn,
}

impl TransformerBlock {
    /// Construct a `TransformerBlock` with residual output scaling (`1 / sqrt(2 * n_layers)`).
    pub fn new(
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
        ffn_dim: usize,
        rms_norm_eps: f32,
        n_layers: usize,
        seed: u64,
    ) -> ModelResult<Self> {
        let attn_norm = RmsNorm::new(d_model, rms_norm_eps)?;
        let mut attn = CausalSelfAttention::new(d_model, n_heads, n_kv_heads, seed)?;
        let ffn_norm = RmsNorm::new(d_model, rms_norm_eps)?;
        let mut ffn = SwiGluFfn::new(d_model, ffn_dim, seed.wrapping_add(16))?;

        // Deep residual stream variance stabilization: scale output projections by 1 / sqrt(2 * L).
        let residual_scale = 1.0 / ((2 * n_layers.max(1)) as f32).sqrt();
        attn.o_proj.weight = Var::param(attn.o_proj.weight.data().mul_scalar(residual_scale)?);
        ffn.down_proj.weight = Var::param(ffn.down_proj.weight.data().mul_scalar(residual_scale)?);

        Ok(Self {
            attn_norm,
            attn,
            ffn_norm,
            ffn,
        })
    }

    /// Forward pass through Pre-Norm attention + residual and Pre-Norm SwiGLU FFN + residual.
    pub fn forward(
        &self,
        x: &Var,
        rope: &RotaryEmbedding,
        pos_offset: usize,
        cache: Option<&mut LayerKvCache>,
    ) -> ModelResult<Var> {
        let normed_attn = self.attn_norm.forward(x)?;
        let attn_out = self
            .attn
            .forward_with_cache(&normed_attn, rope, pos_offset, cache)?;
        let h = x.add(&attn_out)?;

        let normed_ffn = self.ffn_norm.forward(&h)?;
        let ffn_out = self.ffn.forward(&normed_ffn)?;
        Ok(h.add(&ffn_out)?)
    }

    /// Forward pass using reduced-precision (`FP16`/`BF16`-rounded) compute values.
    pub fn forward_with_dtype(
        &self,
        x: &Var,
        rope: &RotaryEmbedding,
        pos_offset: usize,
        dtype: DType,
    ) -> ModelResult<Var> {
        precision::validate_compute_dtype(dtype)?;
        if dtype == DType::F32 {
            return self.forward(x, rope, pos_offset, None);
        }
        let x = precision::cast_var(x, dtype)?;
        let normed_attn = precision::rms_norm_forward(&self.attn_norm, &x, dtype)?;
        let attn_out = self
            .attn
            .forward_with_dtype(&normed_attn, rope, pos_offset, dtype)?;
        let h = x.add(&attn_out)?;
        let normed_ffn = precision::rms_norm_forward(&self.ffn_norm, &h, dtype)?;
        let ffn_out = self.ffn.forward_with_dtype(&normed_ffn, dtype)?;
        let out = h.add(&ffn_out)?;
        precision::cast_var(&out, dtype)
    }

    /// Borrow all learnable parameters in this block.
    #[must_use]
    pub fn parameters(&self) -> Vec<&Var> {
        let mut params = Vec::with_capacity(9);
        params.extend(self.attn_norm.parameters());
        params.extend(self.attn.parameters());
        params.extend(self.ffn_norm.parameters());
        params.extend(self.ffn.parameters());
        params
    }

    /// Mutably borrow all learnable parameters in this block.
    pub fn parameters_mut(&mut self) -> Vec<&mut Var> {
        let mut params = Vec::with_capacity(9);
        params.extend(self.attn_norm.parameters_mut());
        params.extend(self.attn.parameters_mut());
        params.extend(self.ffn_norm.parameters_mut());
        params.extend(self.ffn.parameters_mut());
        params
    }
}
