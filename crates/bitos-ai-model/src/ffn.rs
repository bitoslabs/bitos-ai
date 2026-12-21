//! SwiGLU Feed-Forward Network (`down(silu(gate(x)) * up(x))`) (T-04.3).

use bitos_ai_core::nn::{Linear, silu};
use bitos_ai_core::{DType, Var};

use crate::error::{ModelError, ModelResult};
use crate::precision;

/// Compute the standard Llama-style SwiGLU hidden dimension (`~8/3 * d_model`, aligned to `multiple_of`).
#[must_use]
pub const fn default_swiglu_hidden_dim(d_model: usize, multiple_of: usize) -> usize {
    let raw = (8 * d_model) / 3;
    if multiple_of <= 1 {
        return raw;
    }
    raw.div_ceil(multiple_of) * multiple_of
}

/// SwiGLU Feed-Forward Network used in modern decoder-only Transformers.
#[derive(Debug, Clone)]
pub struct SwiGluFfn {
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
}

impl SwiGluFfn {
    /// Construct a new `SwiGluFfn` with deterministic per-projection seeds.
    pub fn new(d_model: usize, hidden_dim: usize, seed: u64) -> ModelResult<Self> {
        if d_model == 0 || hidden_dim == 0 {
            return Err(ModelError::InvalidConfig(format!(
                "SwiGluFfn requires positive dimensions, got d_model={d_model}, hidden_dim={hidden_dim}"
            )));
        }
        let gate_proj = Linear::new(d_model, hidden_dim, false, seed)?;
        let up_proj = Linear::new(d_model, hidden_dim, false, seed.wrapping_add(1))?;
        let down_proj = Linear::new(hidden_dim, d_model, false, seed.wrapping_add(2))?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    /// Forward pass: `down_proj(silu(gate_proj(x)) * up_proj(x))`.
    pub fn forward(&self, x: &Var) -> ModelResult<Var> {
        let gate = silu(&self.gate_proj.forward(x)?)?;
        let up = self.up_proj.forward(x)?;
        Ok(self.down_proj.forward(&gate.mul(&up)?)?)
    }

    /// Forward pass using reduced-precision (`FP16`/`BF16`-rounded) activations and weights.
    pub fn forward_with_dtype(&self, x: &Var, dtype: DType) -> ModelResult<Var> {
        precision::validate_compute_dtype(dtype)?;
        if dtype == DType::F32 {
            return self.forward(x);
        }
        let x = precision::cast_var(x, dtype)?;
        let gate = silu(&precision::linear_forward(&self.gate_proj, &x, dtype)?)?;
        let gate = precision::cast_var(&gate, dtype)?;
        let up = precision::linear_forward(&self.up_proj, &x, dtype)?;
        let prod = precision::cast_var(&gate.mul(&up)?, dtype)?;
        precision::linear_forward(&self.down_proj, &prod, dtype)
    }

    /// Borrow all learnable projection parameters.
    #[must_use]
    pub fn parameters(&self) -> Vec<&Var> {
        let mut params = Vec::with_capacity(3);
        params.extend(self.gate_proj.parameters());
        params.extend(self.up_proj.parameters());
        params.extend(self.down_proj.parameters());
        params
    }

    /// Mutably borrow all learnable projection parameters.
    pub fn parameters_mut(&mut self) -> Vec<&mut Var> {
        let mut params = Vec::with_capacity(3);
        params.extend(self.gate_proj.parameters_mut());
        params.extend(self.up_proj.parameters_mut());
        params.extend(self.down_proj.parameters_mut());
        params
    }
}
