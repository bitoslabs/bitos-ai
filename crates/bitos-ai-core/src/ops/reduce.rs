//! Numerically stable tensor reductions and softmax operations (T-02.4).
//!
//! Uses `f64` accumulators and max-shifted log-sum-exp so `sum`, `mean`, `var`,
//! `softmax`, and `log_softmax` remain accurate and never overflow to `NaN`/`Inf`
//! on large logits.

use crate::dtype::{DType, Device};
use crate::error::{CoreError, CoreResult};
use crate::shape::Shape;
use crate::storage::TensorStorage;
use crate::tensor::Tensor;

fn validate_f32_cpu(tensor: &Tensor, op: &'static str) -> CoreResult<()> {
    if tensor.device() != Device::Cpu {
        return Err(CoreError::DeviceMismatch {
            expected: Device::Cpu,
            actual: tensor.device(),
        });
    }
    if tensor.dtype() != DType::F32 {
        return Err(CoreError::UnsupportedDType {
            op,
            dtype: tensor.dtype(),
        });
    }
    Ok(())
}

/// Compute `(outer, axis_len, inner, output_shape)` for a reduction along `axis`.
fn reduction_layout(
    shape: &Shape,
    axis: usize,
    keep_dim: bool,
) -> CoreResult<(usize, usize, usize, Shape)> {
    let rank = shape.rank();
    if axis >= rank {
        return Err(CoreError::AxisOutOfBounds { axis, rank });
    }
    let dims = shape.dims();
    let outer: usize = dims[..axis].iter().product();
    let axis_len = dims[axis];
    let inner: usize = dims[axis + 1..].iter().product();

    let mut out_dims = Vec::with_capacity(if keep_dim { rank } else { rank - 1 });
    for (i, &d) in dims.iter().enumerate() {
        if i == axis {
            if keep_dim {
                out_dims.push(1);
            }
        } else {
            out_dims.push(d);
        }
    }

    Ok((outer, axis_len, inner, Shape::new(out_dims)))
}

impl Tensor {
    /// Sum of all elements in the tensor (accumulated in `f64`).
    pub fn sum_all(&self) -> CoreResult<f32> {
        validate_f32_cpu(self, "sum_all")?;
        let c = self.contiguous()?;
        let sum: f64 = c.as_f32_slice()?.iter().map(|&x| f64::from(x)).sum();
        Ok(sum as f32)
    }

    /// Arithmetic mean of all elements in the tensor (accumulated in `f64`).
    pub fn mean_all(&self) -> CoreResult<f32> {
        validate_f32_cpu(self, "mean_all")?;
        let n = self.shape().numel()?;
        if n == 0 {
            return Err(CoreError::InvalidShape {
                shape: self.dims().to_vec(),
                reason: "cannot compute mean of an empty tensor".into(),
            });
        }
        let c = self.contiguous()?;
        let sum: f64 = c.as_f32_slice()?.iter().map(|&x| f64::from(x)).sum();
        Ok((sum / (n as f64)) as f32)
    }

    /// Sum elements along `axis`.
    pub fn sum(&self, axis: usize, keep_dim: bool) -> CoreResult<Self> {
        validate_f32_cpu(self, "sum")?;
        let (outer, axis_len, inner, out_shape) = reduction_layout(self.shape(), axis, keep_dim)?;
        let c = self.contiguous()?;
        let src = c.as_f32_slice()?;
        let mut out = vec![0.0f32; outer * inner];

        for o in 0..outer {
            let out_base = o * inner;
            let src_outer = o * axis_len * inner;
            for j in 0..inner {
                let mut acc = 0.0f64;
                for k in 0..axis_len {
                    acc += f64::from(src[src_outer + k * inner + j]);
                }
                out[out_base + j] = acc as f32;
            }
        }

        Self::from_storage(out_shape, TensorStorage::from_f32_vec(out))
    }

    /// Mean of elements along `axis`.
    pub fn mean(&self, axis: usize, keep_dim: bool) -> CoreResult<Self> {
        validate_f32_cpu(self, "mean")?;
        let (outer, axis_len, inner, out_shape) = reduction_layout(self.shape(), axis, keep_dim)?;
        if axis_len == 0 {
            return Err(CoreError::InvalidShape {
                shape: self.dims().to_vec(),
                reason: format!("cannot compute mean along zero-length axis {axis}"),
            });
        }
        let c = self.contiguous()?;
        let src = c.as_f32_slice()?;
        let denom = axis_len as f64;
        let mut out = vec![0.0f32; outer * inner];

        for o in 0..outer {
            let out_base = o * inner;
            let src_outer = o * axis_len * inner;
            for j in 0..inner {
                let mut acc = 0.0f64;
                for k in 0..axis_len {
                    acc += f64::from(src[src_outer + k * inner + j]);
                }
                out[out_base + j] = (acc / denom) as f32;
            }
        }

        Self::from_storage(out_shape, TensorStorage::from_f32_vec(out))
    }

    /// Maximum element along `axis`.
    pub fn max(&self, axis: usize, keep_dim: bool) -> CoreResult<Self> {
        validate_f32_cpu(self, "max")?;
        let (outer, axis_len, inner, out_shape) = reduction_layout(self.shape(), axis, keep_dim)?;
        if axis_len == 0 {
            return Err(CoreError::InvalidShape {
                shape: self.dims().to_vec(),
                reason: format!("cannot compute max along zero-length axis {axis}"),
            });
        }
        let c = self.contiguous()?;
        let src = c.as_f32_slice()?;
        let mut out = vec![0.0f32; outer * inner];

        for o in 0..outer {
            let out_base = o * inner;
            let src_outer = o * axis_len * inner;
            for j in 0..inner {
                let mut best = src[src_outer + j];
                for k in 1..axis_len {
                    let v = src[src_outer + k * inner + j];
                    if v > best || v.is_nan() {
                        best = v;
                    }
                }
                out[out_base + j] = best;
            }
        }

        Self::from_storage(out_shape, TensorStorage::from_f32_vec(out))
    }

    /// Indices of the maximum elements along `axis`.
    ///
    /// Returns a flat `Vec<usize>` ordered according to `self.dims()` with `axis` removed.
    pub fn argmax(&self, axis: usize) -> CoreResult<Vec<usize>> {
        validate_f32_cpu(self, "argmax")?;
        let (outer, axis_len, inner, _) = reduction_layout(self.shape(), axis, false)?;
        if axis_len == 0 {
            return Err(CoreError::InvalidShape {
                shape: self.dims().to_vec(),
                reason: format!("cannot compute argmax along zero-length axis {axis}"),
            });
        }
        let c = self.contiguous()?;
        let src = c.as_f32_slice()?;
        let mut out = vec![0usize; outer * inner];

        for o in 0..outer {
            let out_base = o * inner;
            let src_outer = o * axis_len * inner;
            for j in 0..inner {
                let mut best_idx = 0usize;
                let mut best_val = src[src_outer + j];
                for k in 1..axis_len {
                    let v = src[src_outer + k * inner + j];
                    if v > best_val {
                        best_val = v;
                        best_idx = k;
                    }
                }
                out[out_base + j] = best_idx;
            }
        }

        Ok(out)
    }

    /// Variance along `axis` computed with a numerically stable two-pass `f64` algorithm.
    ///
    /// When `unbiased` is `true`, divides by `N - 1` (Bessel's correction); otherwise divides by `N`.
    pub fn var(&self, axis: usize, unbiased: bool, keep_dim: bool) -> CoreResult<Self> {
        validate_f32_cpu(self, "var")?;
        let (outer, axis_len, inner, out_shape) = reduction_layout(self.shape(), axis, keep_dim)?;
        let min_len = if unbiased { 2 } else { 1 };
        if axis_len < min_len {
            return Err(CoreError::InvalidShape {
                shape: self.dims().to_vec(),
                reason: format!(
                    "variance along axis {axis} requires length >= {min_len}, got {axis_len}"
                ),
            });
        }
        let c = self.contiguous()?;
        let src = c.as_f32_slice()?;
        let denom = if unbiased {
            (axis_len - 1) as f64
        } else {
            axis_len as f64
        };
        let mut out = vec![0.0f32; outer * inner];

        for o in 0..outer {
            let out_base = o * inner;
            let src_outer = o * axis_len * inner;
            for j in 0..inner {
                let mut sum = 0.0f64;
                for k in 0..axis_len {
                    sum += f64::from(src[src_outer + k * inner + j]);
                }
                let mean = sum / (axis_len as f64);

                let mut sq_diff = 0.0f64;
                for k in 0..axis_len {
                    let diff = f64::from(src[src_outer + k * inner + j]) - mean;
                    sq_diff += diff * diff;
                }
                out[out_base + j] = (sq_diff / denom) as f32;
            }
        }

        Self::from_storage(out_shape, TensorStorage::from_f32_vec(out))
    }

    /// Numerically stable softmax along `axis`: `exp(x - max) / sum(exp(x - max))`.
    pub fn softmax(&self, axis: usize) -> CoreResult<Self> {
        validate_f32_cpu(self, "softmax")?;
        let (outer, axis_len, inner, _) = reduction_layout(self.shape(), axis, true)?;
        if axis_len == 0 {
            return Err(CoreError::InvalidShape {
                shape: self.dims().to_vec(),
                reason: format!("cannot compute softmax along zero-length axis {axis}"),
            });
        }
        let c = self.contiguous()?;
        let src = c.as_f32_slice()?;
        let mut out = vec![0.0f32; src.len()];

        for o in 0..outer {
            let base = o * axis_len * inner;
            for j in 0..inner {
                let mut max_val = f64::NEG_INFINITY;
                for k in 0..axis_len {
                    let v = f64::from(src[base + k * inner + j]);
                    if v > max_val {
                        max_val = v;
                    }
                }

                let mut sum_exp = 0.0f64;
                for k in 0..axis_len {
                    let e = (f64::from(src[base + k * inner + j]) - max_val).exp();
                    out[base + k * inner + j] = e as f32;
                    sum_exp += e;
                }

                let inv_sum = 1.0 / sum_exp;
                for k in 0..axis_len {
                    let idx = base + k * inner + j;
                    out[idx] = (f64::from(out[idx]) * inv_sum) as f32;
                }
            }
        }

        Self::from_storage(self.shape().clone(), TensorStorage::from_f32_vec(out))
    }

    /// Numerically stable log-softmax along `axis`: `(x - max) - ln(sum(exp(x - max)))`.
    pub fn log_softmax(&self, axis: usize) -> CoreResult<Self> {
        validate_f32_cpu(self, "log_softmax")?;
        let (outer, axis_len, inner, _) = reduction_layout(self.shape(), axis, true)?;
        if axis_len == 0 {
            return Err(CoreError::InvalidShape {
                shape: self.dims().to_vec(),
                reason: format!("cannot compute log_softmax along zero-length axis {axis}"),
            });
        }
        let c = self.contiguous()?;
        let src = c.as_f32_slice()?;
        let mut out = vec![0.0f32; src.len()];

        for o in 0..outer {
            let base = o * axis_len * inner;
            for j in 0..inner {
                let mut max_val = f64::NEG_INFINITY;
                for k in 0..axis_len {
                    let v = f64::from(src[base + k * inner + j]);
                    if v > max_val {
                        max_val = v;
                    }
                }

                let mut sum_exp = 0.0f64;
                for k in 0..axis_len {
                    sum_exp += (f64::from(src[base + k * inner + j]) - max_val).exp();
                }
                let log_sum_exp = max_val + sum_exp.ln();

                for k in 0..axis_len {
                    let idx = base + k * inner + j;
                    out[idx] = (f64::from(src[idx]) - log_sum_exp) as f32;
                }
            }
        }

        Self::from_storage(self.shape().clone(), TensorStorage::from_f32_vec(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() < tol,
                "mismatch at index {i}: actual={a}, expected={e}, diff={}",
                (a - e).abs()
            );
        }
    }

    #[test]
    fn sum_mean_max_argmax_along_axes() {
        // [[1, 5, 3],
        //  [4, 2, 6]]
        let t = Tensor::from_slice(&[1.0, 5.0, 3.0, 4.0, 2.0, 6.0], [2, 3]).unwrap();

        assert!((t.sum_all().unwrap() - 21.0).abs() < 1e-5);
        assert!((t.mean_all().unwrap() - 3.5).abs() < 1e-5);

        let sum0 = t.sum(0, false).unwrap();
        assert_eq!(sum0.dims(), &[3]);
        assert_close(sum0.as_f32_slice().unwrap(), &[5.0, 7.0, 9.0], 1e-5);

        let sum1 = t.sum(1, true).unwrap();
        assert_eq!(sum1.dims(), &[2, 1]);
        assert_close(sum1.as_f32_slice().unwrap(), &[9.0, 12.0], 1e-5);

        let mean1 = t.mean(1, false).unwrap();
        assert_eq!(mean1.dims(), &[2]);
        assert_close(mean1.as_f32_slice().unwrap(), &[3.0, 4.0], 1e-5);

        let max0 = t.max(0, false).unwrap();
        assert_close(max0.as_f32_slice().unwrap(), &[4.0, 5.0, 6.0], 1e-5);
        assert_eq!(t.argmax(0).unwrap(), vec![1, 0, 1]);
        assert_eq!(t.argmax(1).unwrap(), vec![1, 2]);
    }

    #[test]
    fn variance_population_and_unbiased() {
        // Row 0: [2, 4, 4, 4, 5, 5, 7, 9] -> mean=5, pop var=4.0, sample var=32/7
        let t = Tensor::from_slice(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0], [1, 8]).unwrap();
        let pop = t.var(1, false, true).unwrap();
        assert_eq!(pop.dims(), &[1, 1]);
        assert_close(pop.as_f32_slice().unwrap(), &[4.0], 1e-5);

        let sample = t.var(1, true, false).unwrap();
        assert_eq!(sample.dims(), &[1]);
        assert_close(sample.as_f32_slice().unwrap(), &[32.0 / 7.0], 1e-5);
    }

    #[test]
    fn softmax_and_log_softmax_never_nan_or_inf_on_extreme_logits() {
        let extreme = Tensor::from_slice(
            &[
                1000.0,
                1001.0,
                1002.0, // large positive
                -1000.0,
                -1001.0,
                -1002.0, // large negative
                1e6,
                1e6 + 1.0,
                -1e6, // huge spread
            ],
            [3, 3],
        )
        .unwrap();

        let probs = extreme.softmax(1).unwrap();
        let log_probs = extreme.log_softmax(1).unwrap();

        for &p in probs.as_f32_slice().unwrap() {
            assert!(p.is_finite(), "softmax produced non-finite value: {p}");
            assert!((0.0..=1.0).contains(&p));
        }
        for &lp in log_probs.as_f32_slice().unwrap() {
            assert!(
                lp.is_finite(),
                "log_softmax produced non-finite value: {lp}"
            );
            assert!(lp <= 1e-6);
        }

        // Each row sums to 1.0
        let row_sums = probs.sum(1, false).unwrap();
        assert_close(row_sums.as_f32_slice().unwrap(), &[1.0, 1.0, 1.0], 1e-5);

        // exp(log_softmax) == softmax
        let exp_lp = log_probs.exp().unwrap();
        assert_close(
            exp_lp.as_f32_slice().unwrap(),
            probs.as_f32_slice().unwrap(),
            1e-5,
        );
    }

    #[test]
    fn softmax_along_middle_axis_3d() {
        let t = Tensor::from_slice(&[1.0, 2.0, 3.0, 1.0, 2.0, 3.0], [1, 3, 2]).unwrap();
        let sm = t.softmax(1).unwrap();
        let col_sums = sm.sum(1, false).unwrap();
        assert_eq!(col_sums.dims(), &[1, 2]);
        assert_close(col_sums.as_f32_slice().unwrap(), &[1.0, 1.0], 1e-5);
    }

    #[test]
    fn rejects_invalid_axes_and_degenerate_var() {
        let t = Tensor::ones([2, 1], DType::F32, Device::Cpu).unwrap();
        assert!(matches!(
            t.sum(2, false),
            Err(CoreError::AxisOutOfBounds { axis: 2, rank: 2 })
        ));
        assert!(matches!(
            t.var(1, true, false),
            Err(CoreError::InvalidShape { .. })
        ));
    }
}
