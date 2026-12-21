//! Central-difference numerical gradient checker (Rule #11 / T-02.5).
//!
//! Validates analytical gradients from [`Var::backward`] against finite differences:
//! `df/dx_i ≈ (f(x + eps * e_i) - f(x - eps * e_i)) / (2 * eps)`.

use crate::autograd::Var;
use crate::error::{CoreError, CoreResult};
use crate::storage::TensorStorage;
use crate::tensor::Tensor;

/// Configuration for [`check_grad`].
#[derive(Debug, Clone, Copy)]
pub struct GradCheckConfig {
    /// Perturbation step size `eps` for central differences.
    pub eps: f32,
    /// Absolute error tolerance.
    pub abs_tol: f32,
    /// Relative error tolerance.
    pub rel_tol: f32,
}

impl Default for GradCheckConfig {
    fn default() -> Self {
        Self {
            eps: 1e-3,
            abs_tol: 1e-3,
            rel_tol: 2e-2,
        }
    }
}

/// Verify analytical gradients of a scalar-valued differentiable function `f`
/// with respect to each input tensor in `inputs`.
pub fn check_grad<F>(inputs: &[Tensor], config: GradCheckConfig, f: F) -> CoreResult<()>
where
    F: Fn(&[Var]) -> CoreResult<Var>,
{
    let vars: Vec<Var> = inputs.iter().cloned().map(Var::param).collect();
    let loss = f(&vars)?;
    if loss.data().numel() != 1 {
        return Err(CoreError::InvalidShape {
            shape: loss.dims().to_vec(),
            reason: "check_grad requires a scalar (1-element) output".into(),
        });
    }

    let store = loss.backward()?;

    for (input_idx, var) in vars.iter().enumerate() {
        let analytical = store
            .get(var)
            .ok_or_else(|| CoreError::InvalidShape {
                shape: var.dims().to_vec(),
                reason: format!("missing analytical gradient for input {input_idx}"),
            })?
            .to_vec_f32()?;

        let base_data = inputs[input_idx].to_vec_f32()?;
        let shape = inputs[input_idx].shape().clone();

        for elem_idx in 0..base_data.len() {
            let mut plus = base_data.clone();
            plus[elem_idx] += config.eps;
            let mut plus_inputs = inputs.to_vec();
            plus_inputs[input_idx] =
                Tensor::from_storage(shape.clone(), TensorStorage::from_f32_vec(plus))?;
            let plus_vars: Vec<Var> = plus_inputs.into_iter().map(Var::constant).collect();
            let f_plus = f(&plus_vars)?.data().sum_all()?;

            let mut minus = base_data.clone();
            minus[elem_idx] -= config.eps;
            let mut minus_inputs = inputs.to_vec();
            minus_inputs[input_idx] =
                Tensor::from_storage(shape.clone(), TensorStorage::from_f32_vec(minus))?;
            let minus_vars: Vec<Var> = minus_inputs.into_iter().map(Var::constant).collect();
            let f_minus = f(&minus_vars)?.data().sum_all()?;

            let numerical = (f_plus - f_minus) / (2.0 * config.eps);
            let ana = analytical[elem_idx];
            let diff = (ana - numerical).abs();
            let scale = ana.abs().max(numerical.abs()).max(1.0);

            if diff > config.abs_tol && diff / scale > config.rel_tol {
                return Err(CoreError::InvalidShape {
                    shape: shape.dims().to_vec(),
                    reason: format!(
                        "grad check failed for input {input_idx} elem {elem_idx}: analytical={ana}, numerical={numerical}, diff={diff}"
                    ),
                });
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::dtype::{
        DType, bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits,
    };

    use super::*;

    #[test]
    fn grad_check_binary_broadcast_ops() {
        let a = Tensor::from_slice(&[1.2, 2.3, 0.8, 1.7, 2.1, 0.9], [2, 3]).unwrap();
        let b = Tensor::from_slice(&[0.7, 1.4, 2.2], [1, 3]).unwrap();
        let weights = Tensor::from_slice(&[0.5, -1.2, 0.8, 1.1, -0.4, 0.9], [2, 3]).unwrap();
        let cfg = GradCheckConfig::default();

        // Add
        check_grad(&[a.clone(), b.clone()], cfg, |xs| {
            xs[0]
                .add(&xs[1])?
                .mul(&Var::constant(weights.clone()))?
                .sum_all()
        })
        .unwrap();

        // Sub
        check_grad(&[a.clone(), b.clone()], cfg, |xs| {
            xs[0]
                .sub(&xs[1])?
                .mul(&Var::constant(weights.clone()))?
                .sum_all()
        })
        .unwrap();

        // Mul
        check_grad(&[a.clone(), b.clone()], cfg, |xs| {
            xs[0]
                .mul(&xs[1])?
                .mul(&Var::constant(weights.clone()))?
                .sum_all()
        })
        .unwrap();

        // Div
        check_grad(&[a.clone(), b.clone()], cfg, |xs| {
            xs[0]
                .div(&xs[1])?
                .mul(&Var::constant(weights.clone()))?
                .sum_all()
        })
        .unwrap();

        // Pow
        check_grad(&[a, b], cfg, |xs| {
            xs[0]
                .pow(&xs[1])?
                .mul(&Var::constant(weights.clone()))?
                .sum_all()
        })
        .unwrap();
    }

    #[test]
    fn grad_check_unary_and_scalar_ops() {
        let x = Tensor::from_slice(&[0.6, 1.2, 2.1, 0.9], [2, 2]).unwrap();
        let w = Tensor::from_slice(&[0.7, -0.5, 1.3, 0.4], [2, 2]).unwrap();
        let cfg = GradCheckConfig::default();

        check_grad(std::slice::from_ref(&x), cfg, |xs| {
            xs[0].powf(2.5)?.mul(&Var::constant(w.clone()))?.sum_all()
        })
        .unwrap();

        check_grad(std::slice::from_ref(&x), cfg, |xs| {
            xs[0].exp()?.mul(&Var::constant(w.clone()))?.sum_all()
        })
        .unwrap();

        check_grad(std::slice::from_ref(&x), cfg, |xs| {
            xs[0].log()?.mul(&Var::constant(w.clone()))?.sum_all()
        })
        .unwrap();

        check_grad(std::slice::from_ref(&x), cfg, |xs| {
            xs[0].sqrt()?.mul(&Var::constant(w.clone()))?.sum_all()
        })
        .unwrap();

        check_grad(std::slice::from_ref(&x), cfg, |xs| {
            xs[0].sigmoid()?.mul(&Var::constant(w.clone()))?.sum_all()
        })
        .unwrap();

        check_grad(std::slice::from_ref(&x), cfg, |xs| {
            xs[0].tanh()?.mul(&Var::constant(w.clone()))?.sum_all()
        })
        .unwrap();

        check_grad(std::slice::from_ref(&x), cfg, |xs| {
            xs[0]
                .neg()?
                .add_scalar(3.0)?
                .mul_scalar(0.75)?
                .mul(&Var::constant(w.clone()))?
                .sum_all()
        })
        .unwrap();

        // Clamp (away from non-differentiable boundary points)
        let xc = Tensor::from_slice(&[-1.5, 0.2, 0.8, 2.5], [2, 2]).unwrap();
        check_grad(&[xc], cfg, |xs| {
            xs[0]
                .clamp(0.0, 1.0)?
                .mul(&Var::constant(w.clone()))?
                .sum_all()
        })
        .unwrap();
    }

    #[test]
    fn grad_check_shape_and_matmul_ops() {
        let a = Tensor::from_slice(&[0.3, -0.7, 1.2, 0.5, -0.4, 0.9], [2, 3]).unwrap();
        let b = Tensor::from_slice(&[0.8, -0.2, 0.6, 1.1, -0.5, 0.4], [3, 2]).unwrap();
        let w = Tensor::from_slice(&[1.0, -0.5, 0.7, 0.3], [2, 2]).unwrap();
        let cfg = GradCheckConfig::default();

        // 2D matmul + reshape + transpose
        check_grad(&[a, b], cfg, |xs| {
            let mm = xs[0].matmul(&xs[1])?;
            let t = mm.transpose(0, 1)?.reshape([4])?;
            let w_flat = Var::constant(w.reshape([4])?);
            t.mul(&w_flat)?.sum_all()
        })
        .unwrap();

        // 3D batched broadcasted matmul: [2, 2, 3] @ [3, 2] -> [2, 2, 2]
        let x3 = Tensor::from_slice(
            &[
                0.2, -0.4, 0.7, 0.1, 0.5, -0.3, -0.6, 0.8, 0.2, 0.4, -0.1, 0.9,
            ],
            [2, 2, 3],
        )
        .unwrap();
        let w2 = Tensor::from_slice(&[0.5, -0.3, 0.2, 0.7, -0.4, 0.6], [3, 2]).unwrap();
        check_grad(&[x3, w2], cfg, |xs| xs[0].matmul(&xs[1])?.mean_all()).unwrap();
    }

    #[test]
    fn grad_check_reductions_softmax_and_log_softmax() {
        let x = Tensor::from_slice(&[0.5, -0.3, 1.1, -0.7, 0.2, 0.8], [2, 3]).unwrap();
        let w23 = Tensor::from_slice(&[0.4, -0.9, 1.2, -0.5, 0.7, 0.3], [2, 3]).unwrap();
        let w2 = Tensor::from_slice(&[0.8, -1.1], [2]).unwrap();
        let cfg = GradCheckConfig::default();

        // sum(axis=1, keep_dim=false)
        check_grad(std::slice::from_ref(&x), cfg, |xs| {
            xs[0]
                .sum(1, false)?
                .mul(&Var::constant(w2.clone()))?
                .sum_all()
        })
        .unwrap();

        // mean(axis=1, keep_dim=true)
        check_grad(std::slice::from_ref(&x), cfg, |xs| {
            let w_col = Var::constant(w2.reshape([2, 1])?);
            xs[0].mean(1, true)?.mul(&w_col)?.sum_all()
        })
        .unwrap();

        // softmax(axis=1)
        check_grad(std::slice::from_ref(&x), cfg, |xs| {
            xs[0]
                .softmax(1)?
                .mul(&Var::constant(w23.clone()))?
                .sum_all()
        })
        .unwrap();

        // log_softmax(axis=1)
        check_grad(&[x], cfg, |xs| {
            xs[0]
                .log_softmax(1)?
                .mul(&Var::constant(w23.clone()))?
                .sum_all()
        })
        .unwrap();
    }

    #[test]
    fn grad_check_embedding_repeat_interleave_and_rope() {
        let cfg = GradCheckConfig::default();

        // Embedding lookup with repeated indices accumulates duplicate rows.
        let emb =
            Tensor::from_slice(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], [3, 3]).unwrap();
        let emb_w =
            Tensor::from_slice(&[0.4, -0.3, 0.8, 1.1, -0.5, 0.2, 0.7, -0.9, 0.3], [3, 3]).unwrap();
        check_grad(std::slice::from_ref(&emb), cfg, |xs| {
            Var::embedding_lookup(&xs[0], &[1, 0, 1], [3])?
                .mul(&Var::constant(emb_w.clone()))?
                .sum_all()
        })
        .unwrap();

        // repeat_interleave on axis 1 (GQA KV-head expansion).
        let x = Tensor::from_slice(&[0.3, -0.7, 1.2, 0.5, -0.4, 0.9], [2, 3]).unwrap();
        let w = Tensor::from_slice(
            &[
                0.2, -0.4, 0.6, 1.1, -0.5, 0.3, 0.8, -0.2, 0.7, 0.4, -0.9, 0.1,
            ],
            [2, 6],
        )
        .unwrap();
        check_grad(std::slice::from_ref(&x), cfg, |xs| {
            xs[0]
                .repeat_interleave(1, 2)?
                .mul(&Var::constant(w.clone()))?
                .sum_all()
        })
        .unwrap();

        // Half-split RoPE on [B, H, T, D] with fixed cos/sin tables.
        let hx = Tensor::from_slice(
            &[
                0.2, -0.4, 0.7, 0.1, 0.5, -0.3, -0.6, 0.8, 0.2, 0.4, -0.1, 0.9, 0.3, 0.6, -0.2,
                0.5, -0.8, 0.1, 0.4, 0.7, -0.3, 0.2, 0.9, -0.5,
            ],
            [1, 2, 3, 4],
        )
        .unwrap();
        let hw = Tensor::from_slice(
            &[
                0.5, -0.3, 0.8, 1.2, -0.4, 0.6, 0.1, 0.9, -0.7, 0.2, 0.3, -0.5, 0.6, 0.4, -0.8,
                0.7, 0.1, -0.2, 0.9, 0.5, -0.6, 0.3, 0.2, -0.1,
            ],
            [1, 2, 3, 4],
        )
        .unwrap();
        let cos = Tensor::from_slice(&[1.0, 1.0, 0.5403, 0.8776, -0.4161, 0.9093], [3, 2]).unwrap();
        let sin = Tensor::from_slice(&[0.0, 0.0, 0.8415, 0.4794, 0.9093, 0.4161], [3, 2]).unwrap();
        check_grad(std::slice::from_ref(&hx), cfg, |xs| {
            xs[0]
                .apply_rope(&cos, &sin)?
                .mul(&Var::constant(hw.clone()))?
                .sum_all()
        })
        .unwrap();
    }

    #[test]
    fn round_to_dtype_emulates_precision_with_straight_through_gradient() {
        let x = Var::param(Tensor::from_slice(&[1.000_1, -3.125, 65_520.0, 0.0], [2, 2]).unwrap());
        let w = Tensor::from_slice(&[0.25, -0.5, 1.5, 2.0], [2, 2]).unwrap();

        let y_bf16 = x
            .round_to_dtype(DType::BF16)
            .unwrap()
            .mul(&Var::constant(w.clone()))
            .unwrap()
            .sum_all()
            .unwrap();
        let _ = y_bf16.backward().unwrap();
        let g = x.grad().unwrap().unwrap();
        assert_eq!(g.as_f32_slice().unwrap(), w.as_f32_slice().unwrap());
        x.zero_grad().unwrap();

        let rounded = x.round_to_dtype(DType::BF16).unwrap();
        let vals = rounded.data().as_f32_slice().unwrap();
        assert_eq!(vals[0], bf16_bits_to_f32(f32_to_bf16_bits(1.000_1)));
        assert_ne!(vals[0], 1.000_1);

        let rounded_f16 = x.round_to_dtype(DType::F16).unwrap();
        let vals_f16 = rounded_f16.data().as_f32_slice().unwrap();
        assert_eq!(vals_f16[2], f16_bits_to_f32(f32_to_f16_bits(65_520.0)));

        let err = x.round_to_dtype(DType::I8).unwrap_err();
        assert!(matches!(err, crate::CoreError::UnsupportedDType { .. }));
    }

    #[test]
    fn leaf_grad_and_zero_grad_lifecycle() {
        let x = Var::param(Tensor::from_slice(&[2.0, 3.0], [2]).unwrap());
        // y = sum(x^2) => dy/dx = 2x = [4.0, 6.0]
        let y = x.mul(&x).unwrap().sum_all().unwrap();
        let _ = y.backward().unwrap();

        let g = x.grad().unwrap().unwrap();
        assert_eq!(g.as_f32_slice().unwrap(), &[4.0, 6.0]);

        x.zero_grad().unwrap();
        assert!(x.grad().unwrap().is_none());
    }
}
