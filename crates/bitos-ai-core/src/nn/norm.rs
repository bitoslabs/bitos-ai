//! Normalization layers (`RmsNorm`, `LayerNorm`).

use crate::autograd::Var;
use crate::dtype::{DType, Device};
use crate::error::{CoreError, CoreResult};
use crate::tensor::Tensor;

/// Root Mean Square Layer Normalization (`RMSNorm`), standard in modern LLMs (Llama/Qwen/Gemma).
#[derive(Debug, Clone)]
pub struct RmsNorm {
    /// Learnable scale parameter of shape `[dim]`.
    pub weight: Var,
    /// Numerical stability epsilon (typically `1e-5` or `1e-6`).
    pub eps: f32,
}

impl RmsNorm {
    /// Create a new `RmsNorm` layer with `weight` initialized to ones.
    pub fn new(dim: usize, eps: f32) -> CoreResult<Self> {
        if dim == 0 || !eps.is_finite() || eps <= 0.0 {
            return Err(CoreError::InvalidShape {
                shape: vec![dim],
                reason: format!("RmsNorm requires dim > 0 and eps > 0, got dim={dim}, eps={eps}"),
            });
        }
        let weight = Var::param(Tensor::ones([dim], DType::F32, Device::Cpu)?);
        Ok(Self { weight, eps })
    }

    /// Normalize along the last axis and scale by `self.weight`.
    pub fn forward(&self, x: &Var) -> CoreResult<Var> {
        let rank = x.data().rank();
        if rank == 0 {
            return Err(CoreError::RankMismatch {
                expected: 1,
                actual: 0,
            });
        }
        let last_axis = rank - 1;
        let dim = x.dims()[last_axis];
        if self.weight.dims() != [dim] {
            return Err(CoreError::ShapeMismatch {
                expected: self.weight.dims().to_vec(),
                actual: vec![dim],
            });
        }
        let ms = x.mul(x)?.mean(last_axis, true)?;
        let inv_rms = ms.add_scalar(self.eps)?.sqrt()?;
        x.div(&inv_rms)?.mul(&self.weight)
    }

    /// Borrow learnable parameters.
    #[must_use]
    pub fn parameters(&self) -> Vec<&Var> {
        vec![&self.weight]
    }

    /// Mutably borrow learnable parameters for optimizer updates.
    pub fn parameters_mut(&mut self) -> Vec<&mut Var> {
        vec![&mut self.weight]
    }
}

/// Standard Layer Normalization (`LayerNorm`) with learnable affine `weight` and `bias`.
#[derive(Debug, Clone)]
pub struct LayerNorm {
    /// Learnable scale parameter of shape `[dim]`.
    pub weight: Var,
    /// Learnable shift parameter of shape `[dim]`.
    pub bias: Var,
    /// Numerical stability epsilon.
    pub eps: f32,
}

impl LayerNorm {
    /// Create a new `LayerNorm` layer (`weight = 1`, `bias = 0`).
    pub fn new(dim: usize, eps: f32) -> CoreResult<Self> {
        if dim == 0 || !eps.is_finite() || eps <= 0.0 {
            return Err(CoreError::InvalidShape {
                shape: vec![dim],
                reason: format!("LayerNorm requires dim > 0 and eps > 0, got dim={dim}, eps={eps}"),
            });
        }
        let weight = Var::param(Tensor::ones([dim], DType::F32, Device::Cpu)?);
        let bias = Var::param(Tensor::zeros([dim], DType::F32, Device::Cpu)?);
        Ok(Self { weight, bias, eps })
    }

    /// Normalize mean and variance along the last axis and apply affine transform.
    pub fn forward(&self, x: &Var) -> CoreResult<Var> {
        let rank = x.data().rank();
        if rank == 0 {
            return Err(CoreError::RankMismatch {
                expected: 1,
                actual: 0,
            });
        }
        let last_axis = rank - 1;
        let dim = x.dims()[last_axis];
        if self.weight.dims() != [dim] || self.bias.dims() != [dim] {
            return Err(CoreError::ShapeMismatch {
                expected: self.weight.dims().to_vec(),
                actual: vec![dim],
            });
        }
        let mean = x.mean(last_axis, true)?;
        let centered = x.sub(&mean)?;
        let var = centered.mul(&centered)?.mean(last_axis, true)?;
        let std = var.add_scalar(self.eps)?.sqrt()?;
        centered.div(&std)?.mul(&self.weight)?.add(&self.bias)
    }

    /// Borrow learnable parameters.
    #[must_use]
    pub fn parameters(&self) -> Vec<&Var> {
        vec![&self.weight, &self.bias]
    }

    /// Mutably borrow learnable parameters for optimizer updates.
    pub fn parameters_mut(&mut self) -> Vec<&mut Var> {
        vec![&mut self.weight, &mut self.bias]
    }
}
