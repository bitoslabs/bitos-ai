//! Matrix multiplication (`matmul` and `batched_matmul`) planning and CPU kernel (T-02.3).
//!
//! The CPU kernel uses 64x64 cache tiling, NEON (`aarch64`) or runtime-detected AVX2+FMA
//! (`x86_64`) inner loops, and `rayon` parallelism across batches, row tiles, or column panels.

use rayon::prelude::*;

use crate::dtype::{DType, Device};
use crate::error::{CoreError, CoreResult};
use crate::shape::{Shape, Strides};
use crate::storage::TensorStorage;
use crate::tensor::Tensor;

const TILE: usize = 64;
const PARALLEL_FLOP_THRESHOLD: usize = 32_768;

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

/// Execute `out[j] += a * rhs[j]` across equal-length slices.
#[inline]
fn fma_row(a: f32, rhs: &[f32], out: &mut [f32]) {
    debug_assert_eq!(rhs.len(), out.len());

    #[cfg(target_arch = "aarch64")]
    {
        fma_row_neon(a, rhs, out);
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime check above verified AVX2 and FMA support on this CPU;
            // `fma_row_avx2` clamps to the shorter slice length and `rhs`/`out` are
            // non-overlapping immutable/mutable borrows.
            unsafe { fma_row_avx2(a, rhs, out) };
            return;
        }
        fma_row_scalar(a, rhs, out);
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        fma_row_scalar(a, rhs, out);
    }
}

#[inline]
fn fma_row_scalar(a: f32, rhs: &[f32], out: &mut [f32]) {
    for (c, &b) in out.iter_mut().zip(rhs.iter()) {
        *c += a * b;
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
#[inline]
fn fma_row_neon(a: f32, rhs: &[f32], out: &mut [f32]) {
    use std::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vld1q_f32, vst1q_f32};

    let len = out.len().min(rhs.len());
    let chunks = len / 4;
    let rem_start = chunks * 4;

    // SAFETY:
    // - AArch64 guarantees NEON support on all targets.
    // - `chunks * 4 <= len <= rhs.len()` and `out.len()`, so every `ptr.add(idx)` for
    //   `idx = c * 4` has at least 4 readable/writable `f32` elements in bounds.
    // - `rhs` and `out` are non-overlapping Rust slices (`&[f32]` and `&mut [f32]`).
    unsafe {
        let va = vdupq_n_f32(a);
        let rhs_ptr = rhs.as_ptr();
        let out_ptr = out.as_mut_ptr();
        for c in 0..chunks {
            let idx = c * 4;
            let vb = vld1q_f32(rhs_ptr.add(idx));
            let vc = vld1q_f32(out_ptr.add(idx));
            let res = vfmaq_f32(vc, va, vb);
            vst1q_f32(out_ptr.add(idx), res);
        }
    }

    if rem_start < len {
        fma_row_scalar(a, &rhs[rem_start..len], &mut out[rem_start..len]);
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
/// # Safety
///
/// Caller must ensure the CPU supports AVX2 and FMA (checked at runtime by
/// `is_x86_feature_detected!`). Bounds are clamped with `.min()` below, so any
/// slice lengths and non-overlapping `rhs`/`out` borrows are safe.
#[target_feature(enable = "avx2,fma")]
unsafe fn fma_row_avx2(a: f32, rhs: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps};

    let len = out.len().min(rhs.len());
    let chunks = len / 8;
    let rem_start = chunks * 8;

    let va = _mm256_set1_ps(a);
    let rhs_ptr = rhs.as_ptr();
    let out_ptr = out.as_mut_ptr();

    // SAFETY: Caller verified AVX2+FMA via `is_x86_feature_detected!`.
    // `chunks * 8 <= len` guarantees every 8-element unaligned load/store is in bounds.
    for c in 0..chunks {
        let idx = c * 8;
        let vb = unsafe { _mm256_loadu_ps(rhs_ptr.add(idx)) };
        let vc = unsafe { _mm256_loadu_ps(out_ptr.add(idx)) };
        let res = _mm256_fmadd_ps(va, vb, vc);
        unsafe { _mm256_storeu_ps(out_ptr.add(idx), res) };
    }

    if rem_start < len {
        fma_row_scalar(a, &rhs[rem_start..len], &mut out[rem_start..len]);
    }
}

/// Compute a contiguous row strip `[rows, n]` of `lhs_strip @ rhs`.
fn gemm_row_strip(
    lhs_strip: &[f32],
    rhs: &[f32],
    out_strip: &mut [f32],
    rows: usize,
    k: usize,
    n: usize,
) {
    for p0 in (0..k).step_by(TILE) {
        let p_max = (p0 + TILE).min(k);
        for j0 in (0..n).step_by(TILE) {
            let j_max = (j0 + TILE).min(n);
            for i in 0..rows {
                let lhs_row = &lhs_strip[i * k..];
                let out_row = &mut out_strip[i * n + j0..i * n + j_max];
                for p in p0..p_max {
                    let a = lhs_row[p];
                    let rhs_row = &rhs[p * n + j0..p * n + j_max];
                    fma_row(a, rhs_row, out_row);
                }
            }
        }
    }
}

/// Compute `m x width` output columns `col_start..col_start + width` of `lhs @ rhs`.
///
/// `rhs` is a contiguous `k x n` matrix; `n` is derived from `rhs.len() / k`.
fn gemm_col_panel(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    col_start: usize,
    width: usize,
) {
    if m == 0 || k == 0 || width == 0 {
        return;
    }
    let n = rhs.len() / k;
    for p0 in (0..k).step_by(TILE) {
        let p_max = (p0 + TILE).min(k);
        for j0 in (0..width).step_by(TILE) {
            let j_max = (j0 + TILE).min(width);
            for i in 0..m {
                let lhs_row = &lhs[i * k..];
                let out_row = &mut out[i * width + j0..i * width + j_max];
                for (p, &a) in lhs_row.iter().enumerate().take(p_max).skip(p0) {
                    let rhs_off = p * n + col_start + j0;
                    let rhs_row = &rhs[rhs_off..rhs_off + (j_max - j0)];
                    fma_row(a, rhs_row, out_row);
                }
            }
        }
    }
}

/// Cache-tiled 2-D `f32` GEMM (`out = lhs @ rhs`), optionally parallelized via `rayon`.
fn gemm_2d_f32(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    allow_parallel: bool,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }

    let flops = m.saturating_mul(k).saturating_mul(n);
    if allow_parallel && flops >= PARALLEL_FLOP_THRESHOLD {
        let threads = rayon::current_num_threads().max(1);
        if m > TILE {
            // Row strips are contiguous in `out`, so parallelize with zero-copy chunks.
            // Keep 64-row strips to bound repeated reads of `rhs` from DRAM.
            let strip_elems = TILE * n;
            out.par_chunks_mut(strip_elems)
                .enumerate()
                .for_each(|(strip_idx, out_strip)| {
                    let i0 = strip_idx * TILE;
                    let rows = out_strip.len() / n;
                    let lhs_strip = &lhs[i0 * k..(i0 + rows) * k];
                    gemm_row_strip(lhs_strip, rhs, out_strip, rows, k, n);
                });
            return;
        }
        if n > TILE {
            // Small `m` with wide `n` (e.g. LM head `[T, d] @ [d, vocab]`):
            // parallelize across column panels and copy panels back into `out`.
            let panel_width = n.div_ceil(threads * 2).clamp(16, TILE);
            let cols: Vec<(usize, usize)> = (0..n)
                .step_by(panel_width)
                .map(|j0| (j0, (j0 + panel_width).min(n)))
                .collect();
            let buffers: Vec<Vec<f32>> = cols
                .par_iter()
                .map(|&(j0, j1)| {
                    let width = j1 - j0;
                    let mut buf = vec![0.0f32; m * width];
                    gemm_col_panel(lhs, rhs, &mut buf, m, k, j0, width);
                    buf
                })
                .collect();
            for (panel_idx, buf) in buffers.iter().enumerate() {
                let (j0, j1) = cols[panel_idx];
                let width = j1 - j0;
                for i in 0..m {
                    out[i * n + j0..i * n + j1].copy_from_slice(&buf[i * width..(i + 1) * width]);
                }
            }
            return;
        }
    }

    gemm_row_strip(lhs, rhs, out, m, k, n);
}

/// Cache-tiled, SIMD-accelerated, `rayon`-parallelized 2-D `f32` GEMM (`out += lhs @ rhs`).
pub fn gemm_tiled_f32(lhs: &[f32], rhs: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) {
    gemm_2d_f32(lhs, rhs, out, m, k, n, true);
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
        let total_flops = plan
            .batch_count
            .saturating_mul(plan.m)
            .saturating_mul(plan.k)
            .saturating_mul(plan.n);
        let parallel_batches =
            plan.batch_count > 1 && out_mat > 0 && total_flops >= PARALLEL_FLOP_THRESHOLD;

        if parallel_batches {
            out.par_chunks_mut(out_mat).enumerate().for_each(|(b, c)| {
                let (lb, rb) = plan.batch_offsets(b);
                let a = &lhs_data[lb * lhs_mat..(lb + 1) * lhs_mat];
                let bm = &rhs_data[rb * rhs_mat..(rb + 1) * rhs_mat];
                gemm_2d_f32(a, bm, c, plan.m, plan.k, plan.n, false);
            });
        } else {
            let allow_parallel = plan.batch_count == 1;
            for b in 0..plan.batch_count {
                let (lb, rb) = plan.batch_offsets(b);
                let a = &lhs_data[lb * lhs_mat..(lb + 1) * lhs_mat];
                let bm = &rhs_data[rb * rhs_mat..(rb + 1) * rhs_mat];
                let c = &mut out[b * out_mat..(b + 1) * out_mat];
                gemm_2d_f32(a, bm, c, plan.m, plan.k, plan.n, allow_parallel);
            }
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

    fn reference_matmul(lhs: &[f32], rhs: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for p in 0..k {
                    acc += f64::from(lhs[i * k + p]) * f64::from(rhs[p * n + j]);
                }
                out[i * n + j] = acc as f32;
            }
        }
        out
    }

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len());
        for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "mismatch at {idx}: actual={a}, expected={e}"
            );
        }
    }

    #[test]
    fn parallel_matmul_paths_match_f64_reference() {
        // Row-strip parallel path: m > TILE, flops >= threshold.
        let (m, k, n) = (130, 70, 90);
        let lhs = Tensor::randn([m, k], 7, DType::F32, Device::Cpu).unwrap();
        let rhs = Tensor::randn([k, n], 11, DType::F32, Device::Cpu).unwrap();
        let out = lhs.matmul(&rhs).unwrap();
        let expected = reference_matmul(
            lhs.as_f32_slice().unwrap(),
            rhs.as_f32_slice().unwrap(),
            m,
            k,
            n,
        );
        assert_close(out.as_f32_slice().unwrap(), &expected, 1e-4);

        // Column-panel parallel path: small m, wide n (LM-head shape).
        let (m, k, n) = (17, 40, 150);
        let lhs = Tensor::randn([m, k], 13, DType::F32, Device::Cpu).unwrap();
        let rhs = Tensor::randn([k, n], 17, DType::F32, Device::Cpu).unwrap();
        let out = lhs.matmul(&rhs).unwrap();
        let expected = reference_matmul(
            lhs.as_f32_slice().unwrap(),
            rhs.as_f32_slice().unwrap(),
            m,
            k,
            n,
        );
        assert_close(out.as_f32_slice().unwrap(), &expected, 1e-4);

        // Batched parallel path: batch_count > 1 with small per-batch matmuls.
        let (batch, m, k, n) = (8, 16, 33, 17);
        let lhs = Tensor::randn([batch, m, k], 19, DType::F32, Device::Cpu).unwrap();
        let rhs = Tensor::randn([batch, k, n], 23, DType::F32, Device::Cpu).unwrap();
        let out = lhs.batched_matmul(&rhs).unwrap();
        let lhs_data = lhs.as_f32_slice().unwrap();
        let rhs_data = rhs.as_f32_slice().unwrap();
        for b in 0..batch {
            let lhs_mat = &lhs_data[b * m * k..(b + 1) * m * k];
            let rhs_mat = &rhs_data[b * k * n..(b + 1) * k * n];
            let expected = reference_matmul(lhs_mat, rhs_mat, m, k, n);
            assert_close(
                &out.as_f32_slice().unwrap()[b * m * n..(b + 1) * m * n],
                &expected,
                1e-4,
            );
        }
    }
}
