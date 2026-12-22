//! Rotary Positional Embeddings (RoPE) with sin/cos cache and NTK/YaRN context scaling (T-04.1).

use std::f64::consts::TAU;

use bitos_ai_core::{Shape, Tensor, TensorStorage, Var};

use crate::error::{ModelError, ModelResult};

/// Context-length scaling strategy for [`RotaryEmbedding`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RopeScaling {
    /// Standard unscaled RoPE (`theta_i = base^(-2i / head_dim)`).
    None,
    /// NTK-aware base frequency scaling (`base' = base * factor^(D / (D - 2))`).
    Ntk { factor: f32 },
    /// YaRN (Yet another RoPE extensioN) frequency ramp + attention temperature scaling.
    Yarn {
        factor: f32,
        original_max_seq_len: usize,
        beta_fast: f32,
        beta_slow: f32,
    },
}

impl RopeScaling {
    /// Standard YaRN defaults (`beta_fast = 32.0`, `beta_slow = 1.0`).
    #[must_use]
    pub const fn yarn(factor: f32, original_max_seq_len: usize) -> Self {
        Self::Yarn {
            factor,
            original_max_seq_len,
            beta_fast: 32.0,
            beta_slow: 1.0,
        }
    }
}

/// Precomputed sin/cos Rotary Positional Embedding cache.
#[derive(Debug, Clone)]
pub struct RotaryEmbedding {
    head_dim: usize,
    max_seq_len: usize,
    cos_cache: Tensor,
    sin_cache: Tensor,
}

impl RotaryEmbedding {
    /// Precompute sin/cos tables of shape `[max_seq_len, head_dim / 2]` for `base_theta` and `scaling`.
    pub fn new(
        head_dim: usize,
        max_seq_len: usize,
        base_theta: f32,
        scaling: RopeScaling,
    ) -> ModelResult<Self> {
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(ModelError::InvalidConfig(format!(
                "RoPE head_dim must be positive and even, got {head_dim}"
            )));
        }
        if max_seq_len == 0 {
            return Err(ModelError::InvalidConfig(
                "RoPE max_seq_len must be > 0".into(),
            ));
        }
        if !base_theta.is_finite() || base_theta <= 1.0 {
            return Err(ModelError::InvalidConfig(format!(
                "RoPE base_theta must be finite and > 1.0, got {base_theta}"
            )));
        }

        let half = head_dim / 2;
        let (inv_freqs, mscale) = compute_inv_freqs(head_dim, f64::from(base_theta), scaling)?;

        let mut cos_vals = Vec::with_capacity(max_seq_len * half);
        let mut sin_vals = Vec::with_capacity(max_seq_len * half);

        for pos in 0..max_seq_len {
            let p = pos as f64;
            for &freq in &inv_freqs {
                let angle = p * freq;
                cos_vals.push((angle.cos() * mscale) as f32);
                sin_vals.push((angle.sin() * mscale) as f32);
            }
        }

        let cache_shape = Shape::from([max_seq_len, half]);
        let cos_cache =
            Tensor::from_storage(cache_shape.clone(), TensorStorage::from_f32_vec(cos_vals))?;
        let sin_cache = Tensor::from_storage(cache_shape, TensorStorage::from_f32_vec(sin_vals))?;

        Ok(Self {
            head_dim,
            max_seq_len,
            cos_cache,
            sin_cache,
        })
    }

    /// Per-head embedding dimension.
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Maximum cached sequence length.
    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Apply rotary embeddings to a 4-D tensor `x` of shape `[B, H, T, head_dim]`
    /// starting at sequence position `pos_offset` (for KV-cached autoregressive decoding).
    pub fn apply(&self, x: &Var, pos_offset: usize) -> ModelResult<Var> {
        if x.data().rank() != 4 {
            return Err(ModelError::InvalidConfig(format!(
                "RoPE expects 4-D tensor [B, H, T, D], got shape {:?}",
                x.dims()
            )));
        }
        let seq_len = x.dims()[2];
        let dim = x.dims()[3];
        if dim != self.head_dim {
            return Err(ModelError::InvalidConfig(format!(
                "RoPE head_dim mismatch: cache expects {}, got {dim}",
                self.head_dim
            )));
        }
        let end = pos_offset
            .checked_add(seq_len)
            .ok_or(ModelError::ContextLengthExceeded {
                seq_len,
                max_seq_len: self.max_seq_len,
            })?;
        if end > self.max_seq_len {
            return Err(ModelError::ContextLengthExceeded {
                seq_len: end,
                max_seq_len: self.max_seq_len,
            });
        }

        let cos = self.cos_cache.narrow(0, pos_offset, seq_len)?;
        let sin = self.sin_cache.narrow(0, pos_offset, seq_len)?;
        Ok(x.apply_rope(&cos, &sin)?)
    }
}

fn yarn_find_correction_dim(num_rotations: f64, dim: usize, base: f64, max_pos: usize) -> f64 {
    let dim_f = dim as f64;
    let max_pos_f = max_pos as f64;
    (dim_f * (max_pos_f / (num_rotations * TAU)).ln()) / (2.0 * base.ln())
}

fn compute_inv_freqs(
    head_dim: usize,
    base: f64,
    scaling: RopeScaling,
) -> ModelResult<(Vec<f64>, f64)> {
    let half = head_dim / 2;
    let dim_f = head_dim as f64;

    match scaling {
        RopeScaling::None => {
            let freqs = (0..half)
                .map(|i| 1.0 / base.powf((2 * i) as f64 / dim_f))
                .collect();
            Ok((freqs, 1.0))
        }
        RopeScaling::Ntk { factor } => {
            if !factor.is_finite() || factor < 1.0 {
                return Err(ModelError::InvalidConfig(format!(
                    "NTK scaling factor must be finite and >= 1.0, got {factor}"
                )));
            }
            let effective_base = if head_dim > 2 {
                base * f64::from(factor).powf(dim_f / (dim_f - 2.0))
            } else {
                base * f64::from(factor)
            };
            let freqs = (0..half)
                .map(|i| 1.0 / effective_base.powf((2 * i) as f64 / dim_f))
                .collect();
            Ok((freqs, 1.0))
        }
        RopeScaling::Yarn {
            factor,
            original_max_seq_len,
            beta_fast,
            beta_slow,
        } => {
            if !factor.is_finite() || factor < 1.0 || original_max_seq_len == 0 {
                return Err(ModelError::InvalidConfig(format!(
                    "YaRN requires factor >= 1.0 and original_max_seq_len > 0, got factor={factor}, orig={original_max_seq_len}"
                )));
            }
            if !beta_fast.is_finite()
                || !beta_slow.is_finite()
                || beta_fast <= 0.0
                || beta_slow <= 0.0
                || beta_fast <= beta_slow
            {
                return Err(ModelError::InvalidConfig(format!(
                    "YaRN requires finite positive beta_fast > beta_slow, got beta_fast={beta_fast}, beta_slow={beta_slow}"
                )));
            }
            let f = f64::from(factor);
            let low = yarn_find_correction_dim(
                f64::from(beta_fast),
                head_dim,
                base,
                original_max_seq_len,
            )
            .floor()
            .max(0.0);
            let high = yarn_find_correction_dim(
                f64::from(beta_slow),
                head_dim,
                base,
                original_max_seq_len,
            )
            .ceil()
            .min((half.saturating_sub(1)) as f64);

            let span = (high - low).max(1e-6);
            let mut freqs = Vec::with_capacity(half);
            for i in 0..half {
                let base_freq = 1.0 / base.powf((2 * i) as f64 / dim_f);
                let interp_freq = base_freq / f;
                let ramp = ((i as f64 - low) / span).clamp(0.0, 1.0);
                // High-frequency dims (ramp=0) keep base_freq; low-frequency dims (ramp=1) scale by 1/factor.
                let blended = (1.0 - ramp) * base_freq + ramp * interp_freq;
                freqs.push(blended);
            }
            if freqs.iter().any(|freq| !freq.is_finite() || *freq <= 0.0) {
                return Err(ModelError::InvalidConfig(
                    "YaRN produced non-finite or non-positive inverse frequencies".into(),
                ));
            }
            let mscale = if f > 1.0 { 0.1 * f.ln() + 1.0 } else { 1.0 };
            Ok((freqs, mscale))
        }
    }
}

#[cfg(test)]
mod tests {
    use bitos_ai_core::autograd::{GradCheckConfig, check_grad};
    use bitos_ai_core::{DType, Device};

    use super::*;

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }

    #[test]
    fn relative_position_invariance_across_standard_ntk_and_yarn() {
        let head_dim = 16;
        let configs = [
            ("standard", RopeScaling::None, 256),
            ("ntk", RopeScaling::Ntk { factor: 4.0 }, 1024),
            ("yarn", RopeScaling::yarn(4.0, 256), 1024),
        ];

        let q_vec = Tensor::randn([1, 1, 1, head_dim], 11, DType::F32, Device::Cpu).unwrap();
        let k_vec = Tensor::randn([1, 1, 1, head_dim], 22, DType::F32, Device::Cpu).unwrap();

        for (name, scaling, max_len) in configs {
            let rope = RotaryEmbedding::new(head_dim, max_len, 10_000.0, scaling).unwrap();

            // Positions (m=5, n=12) vs shifted (m=5+40, n=12+40) have identical relative distance 7.
            let q_m = rope.apply(&Var::constant(q_vec.clone()), 5).unwrap();
            let k_n = rope.apply(&Var::constant(k_vec.clone()), 12).unwrap();
            let dot_base = dot(
                q_m.data().as_f32_slice().unwrap(),
                k_n.data().as_f32_slice().unwrap(),
            );

            let q_shifted = rope.apply(&Var::constant(q_vec.clone()), 45).unwrap();
            let k_shifted = rope.apply(&Var::constant(k_vec.clone()), 52).unwrap();
            let dot_shifted = dot(
                q_shifted.data().as_f32_slice().unwrap(),
                k_shifted.data().as_f32_slice().unwrap(),
            );

            assert!(
                (dot_base - dot_shifted).abs() < 1e-4,
                "RoPE ({name}) broke relative-position invariance: base={dot_base}, shifted={dot_shifted}"
            );

            // Standard & NTK RoPE are orthogonal rotations and must preserve L2 norm.
            if !matches!(scaling, RopeScaling::Yarn { .. }) {
                let norm_in = dot(q_vec.as_f32_slice().unwrap(), q_vec.as_f32_slice().unwrap());
                let norm_out = dot(
                    q_m.data().as_f32_slice().unwrap(),
                    q_m.data().as_f32_slice().unwrap(),
                );
                assert!((norm_in - norm_out).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn rope_backward_passes_numerical_grad_check() {
        let rope = RotaryEmbedding::new(8, 32, 10_000.0, RopeScaling::None).unwrap();
        let x = Tensor::randn([1, 2, 4, 8], 99, DType::F32, Device::Cpu).unwrap();
        let w = Tensor::randn([1, 2, 4, 8], 100, DType::F32, Device::Cpu).unwrap();

        check_grad(std::slice::from_ref(&x), GradCheckConfig::default(), |xs| {
            let y = rope
                .apply(&xs[0], 3)
                .map_err(|e| bitos_ai_core::CoreError::InvalidShape {
                    shape: xs[0].dims().to_vec(),
                    reason: e.to_string(),
                })?;
            y.mul(&Var::constant(w.clone()))?.sum_all()
        })
        .unwrap();
    }

    #[test]
    fn rejects_odd_head_dim_and_context_overflow() {
        assert!(matches!(
            RotaryEmbedding::new(7, 32, 10_000.0, RopeScaling::None),
            Err(ModelError::InvalidConfig(_))
        ));

        let rope = RotaryEmbedding::new(8, 16, 10_000.0, RopeScaling::None).unwrap();
        let x = Var::constant(Tensor::zeros([1, 2, 8, 8], DType::F32, Device::Cpu).unwrap());
        assert!(matches!(
            rope.apply(&x, 12),
            Err(ModelError::ContextLengthExceeded {
                seq_len: 20,
                max_seq_len: 16
            })
        ));
    }
}
