//! Cache-tiled, `rayon`-parallelized CPU `matmul` & `batched_matmul` with optional SIMD (T-02.3).
//!
//! - Uses 64x64x64 L1/L2 cache tiling.
//! - Parallelizes across batch slices and row blocks via `rayon` above a work threshold.
//! - Accelerates the inner `c[j] += a * b[j]` FMA loop with ARM NEON (`aarch64`) or
//!   x86 AVX2+FMA (`x86_64`) when `--features simd` is enabled.

use bitos_ai_core::ops::matmul::MatMulPlan;
use bitos_ai_core::{BackendError, BackendResult, Device, Tensor, TensorStorage};
use rayon::prelude::*;

const TILE_M: usize = 64;
const TILE_K: usize = 64;
const TILE_N: usize = 64;
const PARALLEL_FLOP_THRESHOLD: usize = 32_768;

/// Execute `out[j] += a * rhs[j]` across equal-length slices.
#[inline]
fn fma_row(a: f32, rhs: &[f32], out: &mut [f32]) {
    debug_assert_eq!(rhs.len(), out.len());

    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        fma_row_neon(a, rhs, out);
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: Runtime check above verified AVX2 and FMA support on this CPU,
            // and `rhs.len() == out.len()` is validated before calling.
            unsafe { fma_row_avx2(a, rhs, out) };
            return;
        }
        fma_row_scalar(a, rhs, out);
    }

    #[cfg(not(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64"))))]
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

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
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

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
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

/// Compute a horizontal row-strip `[0..rows, 0..n]` of `lhs_strip @ rhs`.
fn gemm_row_strip(
    lhs_strip: &[f32],
    rhs: &[f32],
    out_strip: &mut [f32],
    rows: usize,
    k: usize,
    n: usize,
) {
    for p0 in (0..k).step_by(TILE_K) {
        let p_max = (p0 + TILE_K).min(k);
        for j0 in (0..n).step_by(TILE_N) {
            let j_max = (j0 + TILE_N).min(n);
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

/// Cache-tiled 2-D `f32` GEMM (`out = lhs @ rhs`), optionally parallelized across row tiles.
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
    if allow_parallel && flops >= PARALLEL_FLOP_THRESHOLD && m > TILE_M {
        let strip_elems = TILE_M * n;
        out.par_chunks_mut(strip_elems)
            .enumerate()
            .for_each(|(strip_idx, out_strip)| {
                let i0 = strip_idx * TILE_M;
                let rows = out_strip.len() / n;
                let lhs_strip = &lhs[i0 * k..(i0 + rows) * k];
                gemm_row_strip(lhs_strip, rhs, out_strip, rows, k, n);
            });
    } else {
        for i0 in (0..m).step_by(TILE_M) {
            let rows = (i0 + TILE_M).min(m) - i0;
            let lhs_strip = &lhs[i0 * k..(i0 + rows) * k];
            let out_strip = &mut out[i0 * n..(i0 + rows) * n];
            gemm_row_strip(lhs_strip, rhs, out_strip, rows, k, n);
        }
    }
}

/// High-performance CPU `matmul` supporting 2-D, 3-D, 4-D, and broadcasted batch dimensions.
pub fn cpu_matmul(lhs: &Tensor, rhs: &Tensor) -> BackendResult<Tensor> {
    let plan = MatMulPlan::build(lhs, rhs).map_err(|err| match err {
        bitos_ai_core::CoreError::DeviceMismatch { expected, actual } => {
            BackendError::DeviceMismatch { expected, actual }
        }
        bitos_ai_core::CoreError::UnsupportedDType { dtype, .. } => {
            BackendError::UnsupportedDType {
                device: Device::Cpu,
                dtype,
            }
        }
        other => BackendError::InvalidShape {
            reason: other.to_string(),
        },
    })?;

    let lhs_c = lhs
        .contiguous()
        .map_err(|err| BackendError::ExecutionFailed {
            device: Device::Cpu,
            op: "matmul",
            reason: err.to_string(),
        })?;
    let rhs_c = rhs
        .contiguous()
        .map_err(|err| BackendError::ExecutionFailed {
            device: Device::Cpu,
            op: "matmul",
            reason: err.to_string(),
        })?;
    let lhs_data = lhs_c
        .as_f32_slice()
        .map_err(|err| BackendError::ExecutionFailed {
            device: Device::Cpu,
            op: "matmul",
            reason: err.to_string(),
        })?;
    let rhs_data = rhs_c
        .as_f32_slice()
        .map_err(|err| BackendError::ExecutionFailed {
            device: Device::Cpu,
            op: "matmul",
            reason: err.to_string(),
        })?;

    let total_out = plan
        .out_shape
        .numel()
        .map_err(|err| BackendError::InvalidShape {
            reason: err.to_string(),
        })?;
    let mut out = vec![0.0f32; total_out];
    let lhs_mat = plan.m * plan.k;
    let rhs_mat = plan.k * plan.n;
    let out_mat = plan.m * plan.n;

    if out_mat > 0 {
        if plan.batch_count > 1 {
            out.par_chunks_mut(out_mat)
                .enumerate()
                .for_each(|(b, out_slice)| {
                    let (lb, rb) = plan.batch_offsets(b);
                    let a = &lhs_data[lb * lhs_mat..(lb + 1) * lhs_mat];
                    let bm = &rhs_data[rb * rhs_mat..(rb + 1) * rhs_mat];
                    gemm_2d_f32(a, bm, out_slice, plan.m, plan.k, plan.n, false);
                });
        } else if plan.batch_count == 1 {
            gemm_2d_f32(lhs_data, rhs_data, &mut out, plan.m, plan.k, plan.n, true);
        }
    }

    Tensor::from_storage(plan.out_shape, TensorStorage::from_f32_vec(out)).map_err(|err| {
        BackendError::ExecutionFailed {
            device: Device::Cpu,
            op: "matmul",
            reason: err.to_string(),
        }
    })
}

#[cfg(test)]
mod tests {
    use bitos_ai_core::DType;

    use super::*;

    fn reference_matmul_2d(lhs: &[f32], rhs: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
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
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() < tol,
                "mismatch at index {i}: actual={a}, expected={e}, diff={}",
                (a - e).abs()
            );
        }
    }

    #[test]
    fn tiled_parallel_2d_matmul_matches_f64_reference_across_tile_and_simd_tails() {
        // Non-multiple of 64 (tile) and 4/8 (NEON/AVX2) to exercise all tail paths
        // and exceed PARALLEL_FLOP_THRESHOLD to exercise rayon row-strip parallelism.
        let (m, k, n) = (73, 67, 81);
        let lhs = Tensor::randn([m, k], 101, DType::F32, Device::Cpu).unwrap();
        let rhs = Tensor::randn([k, n], 202, DType::F32, Device::Cpu).unwrap();

        let out = cpu_matmul(&lhs, &rhs).unwrap();
        assert_eq!(out.dims(), &[m, n]);

        let expected = reference_matmul_2d(
            lhs.as_f32_slice().unwrap(),
            rhs.as_f32_slice().unwrap(),
            m,
            k,
            n,
        );
        assert_close(out.as_f32_slice().unwrap(), &expected, 1e-4);
    }

    #[test]
    fn batched_4d_attention_matmul_matches_reference() {
        // [B=2, H=3, T=11, D=13] @ [B=2, H=3, D=13, S=9] -> [2, 3, 11, 9]
        let (batches, heads, seq_q, head_dim, seq_k) = (2, 3, 11, 13, 9);
        let queries = Tensor::randn(
            [batches, heads, seq_q, head_dim],
            11,
            DType::F32,
            Device::Cpu,
        )
        .unwrap();
        let keys = Tensor::randn(
            [batches, heads, head_dim, seq_k],
            22,
            DType::F32,
            Device::Cpu,
        )
        .unwrap();

        let scores = cpu_matmul(&queries, &keys).unwrap();
        assert_eq!(scores.dims(), &[batches, heads, seq_q, seq_k]);

        let q_data = queries.as_f32_slice().unwrap();
        let k_data = keys.as_f32_slice().unwrap();
        let out_data = scores.as_f32_slice().unwrap();

        for batch in 0..(batches * heads) {
            let expected = reference_matmul_2d(
                &q_data[batch * seq_q * head_dim..(batch + 1) * seq_q * head_dim],
                &k_data[batch * head_dim * seq_k..(batch + 1) * head_dim * seq_k],
                seq_q,
                head_dim,
                seq_k,
            );
            assert_close(
                &out_data[batch * seq_q * seq_k..(batch + 1) * seq_q * seq_k],
                &expected,
                1e-4,
            );
        }
    }

    #[test]
    fn broadcasted_and_transposed_matmul_works() {
        // [2, 5, 7] @ ([9, 7]^T) -> [2, 5, 9]
        let x = Tensor::randn([2, 5, 7], 33, DType::F32, Device::Cpu).unwrap();
        let w = Tensor::randn([9, 7], 44, DType::F32, Device::Cpu).unwrap();
        let wt = w.transpose(0, 1).unwrap();

        let out = cpu_matmul(&x, &wt).unwrap();
        assert_eq!(out.dims(), &[2, 5, 9]);

        let core_ref = x.matmul(&wt).unwrap();
        assert_close(
            out.as_f32_slice().unwrap(),
            core_ref.as_f32_slice().unwrap(),
            1e-5,
        );
    }
}
