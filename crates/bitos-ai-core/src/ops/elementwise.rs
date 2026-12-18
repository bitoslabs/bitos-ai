//! Element-wise tensor operations with NumPy/PyTorch-style broadcasting (T-02.2).
//!
//! Hot paths stay flat and static (DOD): when both operands share the same shape and are
//! contiguous, operations execute over flat slices so LLVM can auto-vectorize them.
//! Broadcast and non-contiguous views use zero-copy stride indexing without intermediate copies.

use crate::dtype::{DType, Device};
use crate::error::{CoreError, CoreResult};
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

/// Apply a unary `f32 -> f32` function element-wise to a tensor.
fn unary_f32(tensor: &Tensor, op: &'static str, f: impl Fn(f32) -> f32) -> CoreResult<Tensor> {
    validate_f32_cpu(tensor, op)?;

    // Fast path: flat contiguous slice.
    if tensor.is_contiguous() {
        let src = tensor.as_f32_slice()?;
        let out: Vec<f32> = src.iter().map(|&x| f(x)).collect();
        return Tensor::from_storage(tensor.shape().clone(), TensorStorage::from_f32_vec(out));
    }

    // General strided path (zero intermediate copy).
    let src = tensor.storage().as_f32_slice()?;
    let shape = tensor.shape();
    let strides = tensor.strides();
    let len = shape.numel()?;
    let rank = shape.rank();
    let mut out = Vec::with_capacity(len);
    let mut coords = vec![0usize; rank];

    for _ in 0..len {
        let rel = strides.flat_offset(&coords, shape)?;
        let idx = tensor
            .offset()
            .checked_add(rel)
            .ok_or(CoreError::Overflow {
                context: "unary op strided offset",
            })?;
        let &val = src.get(idx).ok_or(CoreError::IndexOutOfBounds {
            index: idx,
            len: src.len(),
        })?;
        out.push(f(val));

        for axis in (0..rank).rev() {
            coords[axis] += 1;
            if coords[axis] < shape.dims()[axis] {
                break;
            }
            coords[axis] = 0;
        }
    }

    Tensor::from_storage(shape.clone(), TensorStorage::from_f32_vec(out))
}

/// Apply a binary `(f32, f32) -> f32` function element-wise with full broadcasting.
fn binary_f32(
    lhs: &Tensor,
    rhs: &Tensor,
    op: &'static str,
    f: impl Fn(f32, f32) -> f32,
) -> CoreResult<Tensor> {
    validate_f32_cpu(lhs, op)?;
    validate_f32_cpu(rhs, op)?;

    // Fast path: identical shapes and both contiguous -> flat slice loop.
    if lhs.shape() == rhs.shape() && lhs.is_contiguous() && rhs.is_contiguous() {
        let a = lhs.as_f32_slice()?;
        let b = rhs.as_f32_slice()?;
        let out: Vec<f32> = a.iter().zip(b.iter()).map(|(&x, &y)| f(x, y)).collect();
        return Tensor::from_storage(lhs.shape().clone(), TensorStorage::from_f32_vec(out));
    }

    let out_shape = lhs.shape().broadcast_with(rhs.shape())?;
    let lhs_strides = lhs.strides().broadcast_to(lhs.shape(), &out_shape)?;
    let rhs_strides = rhs.strides().broadcast_to(rhs.shape(), &out_shape)?;

    let lhs_buf = lhs.storage().as_f32_slice()?;
    let rhs_buf = rhs.storage().as_f32_slice()?;
    let len = out_shape.numel()?;
    let rank = out_shape.rank();
    let out_dims = out_shape.dims();
    let lhs_s = lhs_strides.as_slice();
    let rhs_s = rhs_strides.as_slice();

    let mut out = Vec::with_capacity(len);
    let mut coords = vec![0usize; rank];

    for _ in 0..len {
        let mut lhs_idx = lhs.offset();
        let mut rhs_idx = rhs.offset();
        for axis in 0..rank {
            lhs_idx += coords[axis] * lhs_s[axis];
            rhs_idx += coords[axis] * rhs_s[axis];
        }
        let &a = lhs_buf.get(lhs_idx).ok_or(CoreError::IndexOutOfBounds {
            index: lhs_idx,
            len: lhs_buf.len(),
        })?;
        let &b = rhs_buf.get(rhs_idx).ok_or(CoreError::IndexOutOfBounds {
            index: rhs_idx,
            len: rhs_buf.len(),
        })?;
        out.push(f(a, b));

        for axis in (0..rank).rev() {
            coords[axis] += 1;
            if coords[axis] < out_dims[axis] {
                break;
            }
            coords[axis] = 0;
        }
    }

    Tensor::from_storage(out_shape, TensorStorage::from_f32_vec(out))
}

impl Tensor {
    /// Element-wise addition (`self + rhs`) with broadcasting.
    pub fn add(&self, rhs: &Self) -> CoreResult<Self> {
        binary_f32(self, rhs, "add", |a, b| a + b)
    }

    /// Element-wise subtraction (`self - rhs`) with broadcasting.
    pub fn sub(&self, rhs: &Self) -> CoreResult<Self> {
        binary_f32(self, rhs, "sub", |a, b| a - b)
    }

    /// Element-wise multiplication (`self * rhs`) with broadcasting.
    pub fn mul(&self, rhs: &Self) -> CoreResult<Self> {
        binary_f32(self, rhs, "mul", |a, b| a * b)
    }

    /// Element-wise division (`self / rhs`) with broadcasting.
    pub fn div(&self, rhs: &Self) -> CoreResult<Self> {
        binary_f32(self, rhs, "div", |a, b| a / b)
    }

    /// Element-wise exponentiation (`self.powf(rhs)`) with broadcasting.
    pub fn pow(&self, rhs: &Self) -> CoreResult<Self> {
        binary_f32(self, rhs, "pow", f32::powf)
    }

    /// Element-wise power with a scalar exponent (`self ^ exponent`).
    pub fn powf(&self, exponent: f32) -> CoreResult<Self> {
        unary_f32(self, "powf", |x| x.powf(exponent))
    }

    /// Element-wise natural exponential (`e^x`).
    pub fn exp(&self) -> CoreResult<Self> {
        unary_f32(self, "exp", f32::exp)
    }

    /// Element-wise natural logarithm (`ln(x)`).
    pub fn log(&self) -> CoreResult<Self> {
        unary_f32(self, "log", f32::ln)
    }

    /// Element-wise square root (`sqrt(x)`).
    pub fn sqrt(&self) -> CoreResult<Self> {
        unary_f32(self, "sqrt", f32::sqrt)
    }

    /// Element-wise negation (`-x`).
    pub fn neg(&self) -> CoreResult<Self> {
        unary_f32(self, "neg", |x| -x)
    }

    /// Element-wise numerically stable logistic sigmoid (`1 / (1 + e^-x)`).
    pub fn sigmoid(&self) -> CoreResult<Self> {
        unary_f32(self, "sigmoid", |x| {
            if x >= 0.0 {
                1.0 / (1.0 + (-x).exp())
            } else {
                let e = x.exp();
                e / (1.0 + e)
            }
        })
    }

    /// Element-wise hyperbolic tangent (`tanh(x)`).
    pub fn tanh(&self) -> CoreResult<Self> {
        unary_f32(self, "tanh", f32::tanh)
    }

    /// Element-wise clamp restricting values to `[min, max]`.
    pub fn clamp(&self, min: f32, max: f32) -> CoreResult<Self> {
        if min.is_nan() || max.is_nan() || min > max {
            return Err(CoreError::InvalidShape {
                shape: self.dims().to_vec(),
                reason: format!("invalid clamp bounds: min={min}, max={max}"),
            });
        }
        unary_f32(self, "clamp", |x| x.clamp(min, max))
    }

    /// Add a scalar `val` to every element.
    pub fn add_scalar(&self, val: f32) -> CoreResult<Self> {
        unary_f32(self, "add_scalar", |x| x + val)
    }

    /// Multiply every element by a scalar `val`.
    pub fn mul_scalar(&self, val: f32) -> CoreResult<Self> {
        unary_f32(self, "mul_scalar", |x| x * val)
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
    fn binary_ops_1d_and_2d_broadcasting() {
        // 1D: [3] + [1] -> [3]
        let a1 = Tensor::from_slice(&[1.0, 2.0, 3.0], [3]).unwrap();
        let b1 = Tensor::from_slice(&[10.0], [1]).unwrap();
        assert_close(
            a1.add(&b1).unwrap().as_f32_slice().unwrap(),
            &[11.0, 12.0, 13.0],
            1e-5,
        );
        assert_close(
            a1.sub(&b1).unwrap().as_f32_slice().unwrap(),
            &[-9.0, -8.0, -7.0],
            1e-5,
        );
        assert_close(
            a1.mul(&b1).unwrap().as_f32_slice().unwrap(),
            &[10.0, 20.0, 30.0],
            1e-5,
        );
        assert_close(
            a1.div(&b1).unwrap().as_f32_slice().unwrap(),
            &[0.1, 0.2, 0.3],
            1e-5,
        );

        // 2D: [2, 3] + [3] -> [2, 3]
        let m = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]).unwrap();
        let bias = Tensor::from_slice(&[10.0, 20.0, 30.0], [3]).unwrap();
        let sum = m.add(&bias).unwrap();
        assert_eq!(sum.dims(), &[2, 3]);
        assert_close(
            sum.as_f32_slice().unwrap(),
            &[11.0, 22.0, 33.0, 14.0, 25.0, 36.0],
            1e-5,
        );

        // 2D outer broadcast: [2, 1] * [1, 3] -> [2, 3]
        let col = Tensor::from_slice(&[2.0, 3.0], [2, 1]).unwrap();
        let row = Tensor::from_slice(&[10.0, 20.0, 30.0], [1, 3]).unwrap();
        let prod = col.mul(&row).unwrap();
        assert_eq!(prod.dims(), &[2, 3]);
        assert_close(
            prod.as_f32_slice().unwrap(),
            &[20.0, 40.0, 60.0, 30.0, 60.0, 90.0],
            1e-5,
        );
    }

    #[test]
    fn broadcasting_3d_and_4d() {
        // 3D: [2, 1, 3] + [1, 2, 3] -> [2, 2, 3]
        let a = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 1, 3]).unwrap();
        let b = Tensor::from_slice(&[10.0, 20.0, 30.0, 100.0, 200.0, 300.0], [1, 2, 3]).unwrap();
        let out = a.add(&b).unwrap();
        assert_eq!(out.dims(), &[2, 2, 3]);
        assert_close(
            out.as_f32_slice().unwrap(),
            &[
                11.0, 22.0, 33.0, 101.0, 202.0, 303.0, // batch 0
                14.0, 25.0, 36.0, 104.0, 205.0, 306.0, // batch 1
            ],
            1e-5,
        );

        // 4D attention-like mask broadcast: [2, 2, 1, 3] + [1, 1, 2, 3] -> [2, 2, 2, 3]
        let x = Tensor::ones([2, 2, 1, 3], DType::F32, Device::Cpu).unwrap();
        let mask = Tensor::from_slice(&[0.0, -1.0, -2.0, 1.0, 2.0, 3.0], [1, 1, 2, 3]).unwrap();
        let out4 = x.add(&mask).unwrap();
        assert_eq!(out4.dims(), &[2, 2, 2, 3]);
        let expected_tile = [1.0, 0.0, -1.0, 2.0, 3.0, 4.0];
        let mut expected = Vec::with_capacity(24);
        for _ in 0..4 {
            expected.extend_from_slice(&expected_tile);
        }
        assert_close(out4.as_f32_slice().unwrap(), &expected, 1e-5);
    }

    #[test]
    fn unary_and_pow_ops_accuracy() {
        let base = Tensor::from_slice(&[1.0, 4.0, 9.0, 16.0], [2, 2]).unwrap();
        let exp_t = Tensor::from_slice(&[2.0, 0.5], [1, 2]).unwrap();

        assert_close(
            base.pow(&exp_t).unwrap().as_f32_slice().unwrap(),
            &[1.0, 2.0, 81.0, 4.0],
            1e-5,
        );
        assert_close(
            base.sqrt().unwrap().as_f32_slice().unwrap(),
            &[1.0, 2.0, 3.0, 4.0],
            1e-5,
        );
        assert_close(
            base.neg().unwrap().as_f32_slice().unwrap(),
            &[-1.0, -4.0, -9.0, -16.0],
            1e-5,
        );
        assert_close(
            base.clamp(2.0, 10.0).unwrap().as_f32_slice().unwrap(),
            &[2.0, 4.0, 9.0, 10.0],
            1e-5,
        );

        let vals = Tensor::from_slice(&[0.0, 1.0, 2.0], [3]).unwrap();
        let e = vals.exp().unwrap();
        assert_close(
            e.as_f32_slice().unwrap(),
            &[
                1.0,
                std::f32::consts::E,
                std::f32::consts::E * std::f32::consts::E,
            ],
            1e-5,
        );
        let roundtrip = e.log().unwrap();
        assert_close(roundtrip.as_f32_slice().unwrap(), &[0.0, 1.0, 2.0], 1e-5);
    }

    #[test]
    fn ops_work_on_non_contiguous_transposed_views() {
        // [[1, 2, 3], [4, 5, 6]]^T = [[1, 4], [2, 5], [3, 6]]
        let base = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]).unwrap();
        let t = base.transpose(0, 1).unwrap();
        let scaled = t.mul_scalar(2.0).unwrap();
        assert_eq!(scaled.dims(), &[3, 2]);
        assert_close(
            scaled.as_f32_slice().unwrap(),
            &[2.0, 8.0, 4.0, 10.0, 6.0, 12.0],
            1e-5,
        );

        let bias = Tensor::from_slice(&[10.0, 20.0], [2]).unwrap();
        let added = t.add(&bias).unwrap();
        assert_close(
            added.as_f32_slice().unwrap(),
            &[11.0, 24.0, 12.0, 25.0, 13.0, 26.0],
            1e-5,
        );
    }

    #[test]
    fn rejects_incompatible_shapes_and_invalid_clamp() {
        let a = Tensor::zeros([2, 3], DType::F32, Device::Cpu).unwrap();
        let b = Tensor::zeros([2, 4], DType::F32, Device::Cpu).unwrap();
        assert!(matches!(a.add(&b), Err(CoreError::ShapeMismatch { .. })));
        assert!(matches!(
            a.clamp(5.0, 1.0),
            Err(CoreError::InvalidShape { .. })
        ));
    }
}
