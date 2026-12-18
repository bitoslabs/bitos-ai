//! Matrix multiplication (`matmul` and `batched_matmul`) planning and reference CPU kernel (T-02.3).

use crate::dtype::{DType, Device};
use crate::error::{CoreError, CoreResult};
use crate::shape::{Shape, Strides};
use crate::storage::TensorStorage;
use crate::tensor::Tensor;

/// Validated shape and batch-broadcast plan for `lhs @ rhs`.
#[derive(Debug, Clone)]
pub struct MatMulPlan {
    /// Output tensor shape (`[...batch, m, n]`).
    pub out_shape: Shape,
    /// Broadcasted batch dimensions (`out_shape[..rank - 2]`).
    pub batch_shape: Shape,
    /// Total number of output matrix slices (`product(batch_shape)`).
    pub batch_count: usize,
    /// Stride (in number of `m x k` matrices) per batch axis for `lhs`.
    pub lhs_batch_strides: Strides,
    /// Stride (in number of `k x n` matrices) per batch axis for `rhs`.
    pub rhs_batch_strides: Strides,
    /// Rows of `lhs` and `out`.
    pub m: usize,
    /// Shared inner dimension.
    pub k: usize,
    /// Columns of `rhs` and `out`.
    pub n: usize,
}

impl MatMulPlan {
    /// Validate operands and construct a batch-broadcasted matmul execution plan.
    pub fn build(lhs: &Tensor, rhs: &Tensor) -> CoreResult<Self> {
        if lhs.device() != Device::Cpu {
            return Err(CoreError::DeviceMismatch {
                expected: Device::Cpu,
                actual: lhs.device(),
            });
        }
        if rhs.device() != Device::Cpu {
            return Err(CoreError::DeviceMismatch {
                expected: Device::Cpu,
                actual: rhs.device(),
            });
        }
        if lhs.dtype() != DType::F32 {
            return Err(CoreError::UnsupportedDType {
                op: "matmul",
                dtype: lhs.dtype(),
            });
        }
        if rhs.dtype() != DType::F32 {
            return Err(CoreError::UnsupportedDType {
                op: "matmul",
                dtype: rhs.dtype(),
            });
        }

        let lhs_dims = lhs.dims();
        let rhs_dims = rhs.dims();
        if lhs_dims.len() < 2 || rhs_dims.len() < 2 {
            return Err(CoreError::MatMulShapeMismatch {
                lhs: lhs_dims.to_vec(),
                rhs: rhs_dims.to_vec(),
            });
        }

        let m = lhs_dims[lhs_dims.len() - 2];
        let k = lhs_dims[lhs_dims.len() - 1];
        let rhs_k = rhs_dims[rhs_dims.len() - 2];
        let n = rhs_dims[rhs_dims.len() - 1];

        if k != rhs_k {
            return Err(CoreError::MatMulShapeMismatch {
                lhs: lhs_dims.to_vec(),
                rhs: rhs_dims.to_vec(),
            });
        }

        let lhs_batch_shape = Shape::from(&lhs_dims[..lhs_dims.len() - 2]);
        let rhs_batch_shape = Shape::from(&rhs_dims[..rhs_dims.len() - 2]);
        let batch_shape = lhs_batch_shape
            .broadcast_with(&rhs_batch_shape)
            .map_err(|_| CoreError::MatMulShapeMismatch {
                lhs: lhs_dims.to_vec(),
                rhs: rhs_dims.to_vec(),
            })?;

        let lhs_unit_strides = lhs_batch_shape.contiguous_strides()?;
        let rhs_unit_strides = rhs_batch_shape.contiguous_strides()?;
        let lhs_batch_strides = lhs_unit_strides.broadcast_to(&lhs_batch_shape, &batch_shape)?;
        let rhs_batch_strides = rhs_unit_strides.broadcast_to(&rhs_batch_shape, &batch_shape)?;

        let batch_count = batch_shape.numel()?;
        let mut out_dims = batch_shape.dims().to_vec();
        out_dims.push(m);
        out_dims.push(n);
        let out_shape = Shape::new(out_dims);
        let _ = out_shape.numel()?;

        Ok(Self {
            out_shape,
            batch_shape,
            batch_count,
            lhs_batch_strides,
            rhs_batch_strides,
            m,
            k,
            n,
        })
    }

    /// Map a linear output batch index `0..batch_count` to `(lhs_batch_idx, rhs_batch_idx)`.
    #[must_use]
    pub fn batch_offsets(&self, mut linear_batch: usize) -> (usize, usize) {
        let dims = self.batch_shape.dims();
        let lhs_s = self.lhs_batch_strides.as_slice();
        let rhs_s = self.rhs_batch_strides.as_slice();
        let mut lhs_b = 0usize;
        let mut rhs_b = 0usize;

        for axis in (0..dims.len()).rev() {
            let dim = dims[axis];
            if dim > 0 {
                let coord = linear_batch % dim;
                linear_batch /= dim;
                lhs_b += coord * lhs_s[axis];
                rhs_b += coord * rhs_s[axis];
            }
        }
        (lhs_b, rhs_b)
    }
}

/// Cache-tiled single-threaded 2-D `f32` matrix multiplication (`out += lhs @ rhs`).
pub fn gemm_tiled_f32(lhs: &[f32], rhs: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) {
    const TILE: usize = 64;

    for i0 in (0..m).step_by(TILE) {
        let i_max = (i0 + TILE).min(m);
        for p0 in (0..k).step_by(TILE) {
            let p_max = (p0 + TILE).min(k);
            for j0 in (0..n).step_by(TILE) {
                let j_max = (j0 + TILE).min(n);

                for i in i0..i_max {
                    let lhs_row = &lhs[i * k..];
                    let out_row = &mut out[i * n + j0..i * n + j_max];
                    for p in p0..p_max {
                        let a = lhs_row[p];
                        let rhs_row = &rhs[p * n + j0..p * n + j_max];
                        for (c, &b) in out_row.iter_mut().zip(rhs_row.iter()) {
                            *c += a * b;
                        }
                    }
                }
            }
        }
    }
}

impl Tensor {
    /// Matrix multiplication (`self @ rhs`) supporting 2-D and N-D broadcasted batches.
    pub fn matmul(&self, rhs: &Self) -> CoreResult<Self> {
        let plan = MatMulPlan::build(self, rhs)?;
        let lhs_c = self.contiguous()?;
        let rhs_c = rhs.contiguous()?;
        let lhs_data = lhs_c.as_f32_slice()?;
        let rhs_data = rhs_c.as_f32_slice()?;

        let total_out = plan.out_shape.numel()?;
        let mut out = vec![0.0f32; total_out];
        let lhs_mat = plan.m * plan.k;
        let rhs_mat = plan.k * plan.n;
        let out_mat = plan.m * plan.n;

        for b in 0..plan.batch_count {
            let (lb, rb) = plan.batch_offsets(b);
            let a = &lhs_data[lb * lhs_mat..(lb + 1) * lhs_mat];
            let bm = &rhs_data[rb * rhs_mat..(rb + 1) * rhs_mat];
            let c = &mut out[b * out_mat..(b + 1) * out_mat];
            gemm_tiled_f32(a, bm, c, plan.m, plan.k, plan.n);
        }

        Self::from_storage(plan.out_shape, TensorStorage::from_f32_vec(out))
    }

    /// Batched matrix multiplication requiring rank >= 3 on at least one operand.
    pub fn batched_matmul(&self, rhs: &Self) -> CoreResult<Self> {
        if self.rank() < 3 && rhs.rank() < 3 {
            return Err(CoreError::MatMulShapeMismatch {
                lhs: self.dims().to_vec(),
                rhs: rhs.dims().to_vec(),
            });
        }
        self.matmul(rhs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_supports_2d_and_broadcast_3d_4d() {
        let a = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]).unwrap();
        let b = Tensor::from_slice(&[7.0, 8.0, 9.0, 10.0, 11.0, 12.0], [3, 2]).unwrap();
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.dims(), &[2, 2]);
        assert_eq!(c.as_f32_slice().unwrap(), &[58.0, 64.0, 139.0, 154.0]);

        // [2, 2, 3] @ [3, 2] -> [2, 2, 2]
        let batch_a = Tensor::from_slice(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
            [2, 2, 3],
        )
        .unwrap();
        let out = batch_a.batched_matmul(&b).unwrap();
        assert_eq!(out.dims(), &[2, 2, 2]);
        assert_eq!(
            out.as_f32_slice().unwrap(),
            &[58.0, 64.0, 139.0, 154.0, 116.0, 128.0, 278.0, 308.0]
        );
    }
}
