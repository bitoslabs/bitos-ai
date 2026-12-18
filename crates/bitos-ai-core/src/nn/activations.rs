//! Differentiable activation functions (`SiLU`, `GeLU`).

use crate::autograd::Var;
use crate::error::CoreResult;

/// Sigmoid Linear Unit (`SiLU` / Swish): `x * sigmoid(x)`.
pub fn silu(x: &Var) -> CoreResult<Var> {
    x.mul(&x.sigmoid()?)
}

/// Gaussian Error Linear Unit (`GeLU`, Hendrycks & Gimpel tanh approximation):
/// `0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`.
pub fn gelu(x: &Var) -> CoreResult<Var> {
    // sqrt(2 / pi) ≈ 0.7978845608
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEFF: f32 = 0.044_715;

    let x3 = x.powf(3.0)?;
    let inner = x.add(&x3.mul_scalar(COEFF)?)?.mul_scalar(SQRT_2_OVER_PI)?;
    let gate = inner.tanh()?.add_scalar(1.0)?.mul_scalar(0.5)?;
    x.mul(&gate)
}
