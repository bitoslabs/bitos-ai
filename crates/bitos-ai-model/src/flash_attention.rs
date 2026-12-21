//! Tiled Flash / Memory-Efficient Attention with online softmax (`O(T)` memory) (T-04.9).
//!
//! Computes exact scaled dot-product attention (with native Grouped-Query Attention support
//! and causal masking) without ever materializing the `[B, H, T_q, T_k]` score matrix.
//! Scratch memory is bounded to `O(block_q * block_kv + block_q * head_dim)`.

use bitos_ai_core::{Shape, Tensor, TensorStorage};

use crate::error::{ModelError, ModelResult};
use crate::kv_cache::LayerKvCache;

/// Tiling and masking configuration for [`flash_attention_forward`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlashAttentionConfig {
    /// Query tile height (`B_r`).
    pub block_q: usize,
    /// Key/Value tile width (`B_c`).
    pub block_kv: usize,
    /// Apply strict causal masking (`k_pos > pos_offset + q_pos`).
    pub causal: bool,
    /// Absolute sequence offset of the first query token (for cached decode / chunked prefill).
    pub pos_offset: usize,
}

impl Default for FlashAttentionConfig {
    fn default() -> Self {
        Self {
            block_q: 32,
            block_kv: 32,
            causal: true,
            pos_offset: 0,
        }
    }
}

/// Peak scratch buffer bytes used by [`flash_attention_forward`] (independent of `T_q * T_k`).
#[must_use]
pub const fn flash_attention_scratch_bytes(cfg: FlashAttentionConfig, head_dim: usize) -> usize {
    let tile_scores = cfg.block_q * cfg.block_kv;
    let accum_and_stats = cfg.block_q * (head_dim + 2);
    (tile_scores + accum_and_stats) * std::mem::size_of::<f32>()
}

/// Score matrix bytes required by naive materialized `Q @ K^T` attention (`O(B * H * T_q * T_k)`).
#[must_use]
pub const fn standard_attention_score_bytes(
    batch: usize,
    n_heads: usize,
    q_len: usize,
    k_len: usize,
) -> usize {
    batch * n_heads * q_len * k_len * std::mem::size_of::<f32>()
}

struct TileScratch {
    scores: Vec<f32>,
    row_max: Vec<f32>,
    row_sum: Vec<f32>,
    tile_out: Vec<f32>,
}

impl TileScratch {
    fn new(cfg: FlashAttentionConfig, head_dim: usize) -> Self {
        Self {
            scores: vec![0.0f32; cfg.block_q * cfg.block_kv],
            row_max: vec![f32::NEG_INFINITY; cfg.block_q],
            row_sum: vec![0.0f32; cfg.block_q],
            tile_out: vec![0.0f32; cfg.block_q * head_dim],
        }
    }
}

#[derive(Clone, Copy)]
struct TileWindow {
    q_start: usize,
    bq: usize,
    k_start: usize,
    bk: usize,
    head_dim: usize,
    scale: f32,
}

fn accumulate_kv_tile(
    q_slice: &[f32],
    k_slice: &[f32],
    v_slice: &[f32],
    win: TileWindow,
    cfg: FlashAttentionConfig,
    scratch: &mut TileScratch,
) {
    let head_dim = win.head_dim;
    for qi in 0..win.bq {
        let q_abs = cfg.pos_offset + win.q_start + qi;
        let q_row = &q_slice[(win.q_start + qi) * head_dim..][..head_dim];
        let s_row = &mut scratch.scores[qi * win.bk..(qi + 1) * win.bk];

        let mut tile_m = f32::NEG_INFINITY;
        for (kj, s_slot) in s_row.iter_mut().enumerate().take(win.bk) {
            let k_abs = win.k_start + kj;
            if cfg.causal && k_abs > q_abs {
                *s_slot = f32::NEG_INFINITY;
                continue;
            }
            let k_row = &k_slice[k_abs * head_dim..][..head_dim];
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q_row[d] * k_row[d];
            }
            let val = dot * win.scale;
            *s_slot = val;
            if val > tile_m {
                tile_m = val;
            }
        }

        if tile_m == f32::NEG_INFINITY {
            continue;
        }

        let m_old = scratch.row_max[qi];
        let m_new = m_old.max(tile_m);
        let alpha = if m_old == f32::NEG_INFINITY {
            0.0
        } else {
            (m_old - m_new).exp()
        };

        let o_row = &mut scratch.tile_out[qi * head_dim..(qi + 1) * head_dim];
        if (alpha - 1.0).abs() > f32::EPSILON {
            for o in o_row.iter_mut() {
                *o *= alpha;
            }
        }

        let mut tile_l = 0.0f32;
        for (kj, &s_val) in s_row.iter().enumerate() {
            if s_val == f32::NEG_INFINITY {
                continue;
            }
            let p = (s_val - m_new).exp();
            tile_l += p;
            let v_row = &v_slice[(win.k_start + kj) * head_dim..][..head_dim];
            for d in 0..head_dim {
                o_row[d] += p * v_row[d];
            }
        }

        scratch.row_max[qi] = m_new;
        scratch.row_sum[qi] = scratch.row_sum[qi] * alpha + tile_l;
    }
}

/// Compute tiled attention for one query head against contiguous KV rows `[T_k, D]`.
#[allow(clippy::too_many_arguments)]
fn compute_head_attention(
    q_head: &[f32],
    k_head: &[f32],
    v_head: &[f32],
    q_len: usize,
    k_len: usize,
    head_dim: usize,
    cfg: FlashAttentionConfig,
    scratch: &mut TileScratch,
    out_head: &mut [f32],
) {
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut q_start = 0;
    while q_start < q_len {
        let q_end = (q_start + cfg.block_q).min(q_len);
        let bq = q_end - q_start;
        scratch.row_max[..bq].fill(f32::NEG_INFINITY);
        scratch.row_sum[..bq].fill(0.0);
        scratch.tile_out[..bq * head_dim].fill(0.0);

        let max_k = if cfg.causal {
            (cfg.pos_offset + q_end).min(k_len)
        } else {
            k_len
        };

        let mut k_start = 0;
        while k_start < max_k {
            let k_end = (k_start + cfg.block_kv).min(max_k);
            let win = TileWindow {
                q_start,
                bq,
                k_start,
                bk: k_end - k_start,
                head_dim,
                scale,
            };
            accumulate_kv_tile(q_head, k_head, v_head, win, cfg, scratch);
            k_start = k_end;
        }

        for qi in 0..bq {
            let inv_l = if scratch.row_sum[qi] > 0.0 {
                1.0 / scratch.row_sum[qi]
            } else {
                0.0
            };
            let src = &scratch.tile_out[qi * head_dim..(qi + 1) * head_dim];
            let dst = &mut out_head[(q_start + qi) * head_dim..][..head_dim];
            for d in 0..head_dim {
                dst[d] = src[d] * inv_l;
            }
        }
        q_start = q_end;
    }
}

/// Exact tiled FlashAttention-2 forward pass with online softmax and native GQA support.
///
/// Expects:
/// - `q`: `[B, H_q, T_q, D]`
/// - `k`: `[B, H_kv, T_k, D]`
/// - `v`: `[B, H_kv, T_k, D]`
///
/// Returns `[B, H_q, T_q, D]` matching materialized attention within `< 1e-5` using `O(T)` memory.
pub fn flash_attention_forward(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    cfg: FlashAttentionConfig,
) -> ModelResult<Tensor> {
    if cfg.block_q == 0 || cfg.block_kv == 0 {
        return Err(ModelError::InvalidConfig(
            "FlashAttentionConfig block_q and block_kv must be > 0".into(),
        ));
    }
    if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 {
        return Err(ModelError::InvalidConfig(format!(
            "flash_attention_forward expects 4-D [B, H, T, D] tensors, got q={:?} k={:?} v={:?}",
            q.dims(),
            k.dims(),
            v.dims()
        )));
    }
    let qd = q.dims();
    let kd = k.dims();
    let vd = v.dims();
    let (batch, n_heads, q_len, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
    let (k_batch, n_kv_heads, k_len, k_dim) = (kd[0], kd[1], kd[2], kd[3]);

    if batch != k_batch || kd != vd || k_dim != head_dim {
        return Err(ModelError::InvalidConfig(format!(
            "flash_attention_forward shape mismatch: q={qd:?}, k={kd:?}, v={vd:?}"
        )));
    }
    if n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
        return Err(ModelError::InvalidConfig(format!(
            "n_heads ({n_heads}) must be a multiple of n_kv_heads ({n_kv_heads})"
        )));
    }

    let q_c = q.contiguous()?;
    let k_c = k.contiguous()?;
    let v_c = v.contiguous()?;
    let q_data = q_c.as_f32_slice()?;
    let k_data = k_c.as_f32_slice()?;
    let v_data = v_c.as_f32_slice()?;

    let gqa_group = n_heads / n_kv_heads;
    let mut out = vec![0.0f32; batch * n_heads * q_len * head_dim];
    let mut scratch = TileScratch::new(cfg, head_dim);
    let q_head_len = q_len * head_dim;
    let kv_head_len = k_len * head_dim;

    for b in 0..batch {
        for h in 0..n_heads {
            let kv_h = h / gqa_group;
            let q_head_base = (b * n_heads + h) * q_head_len;
            let kv_head_base = (b * n_kv_heads + kv_h) * kv_head_len;
            let q_head = &q_data[q_head_base..q_head_base + q_head_len];
            let k_head = &k_data[kv_head_base..kv_head_base + kv_head_len];
            let v_head = &v_data[kv_head_base..kv_head_base + kv_head_len];
            let out_head = &mut out[q_head_base..q_head_base + q_head_len];
            compute_head_attention(
                q_head,
                k_head,
                v_head,
                q_len,
                k_len,
                head_dim,
                cfg,
                &mut scratch,
                out_head,
            );
        }
    }

    Ok(Tensor::from_storage(
        Shape::from([batch, n_heads, q_len, head_dim]),
        TensorStorage::from_f32_vec(out),
    )?)
}

/// Tiled FlashAttention-2 forward pass against a capacity-padded [`LayerKvCache`].
///
/// Avoids materializing a contiguous copy of the cached K/V rows. `k_len` is taken
/// from the cache (which must already include the current `q_len` tokens), and causal
/// position alignment requires `cache.seq_len() == cfg.pos_offset + q_len`.
pub fn flash_attention_forward_cached(
    q: &Tensor,
    cache: &LayerKvCache,
    cfg: FlashAttentionConfig,
) -> ModelResult<Tensor> {
    if cfg.block_q == 0 || cfg.block_kv == 0 {
        return Err(ModelError::InvalidConfig(
            "FlashAttentionConfig block_q and block_kv must be > 0".into(),
        ));
    }
    if q.rank() != 4 {
        return Err(ModelError::InvalidConfig(format!(
            "flash_attention_forward_cached expects 4-D [B, H, T, D] q, got {:?}",
            q.dims()
        )));
    }
    let qd = q.dims();
    let (batch, n_heads, q_len, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
    let (cache_batch, n_kv_heads, k_len, cache_dim) = cache.dims();
    if batch != cache_batch || head_dim != cache_dim {
        return Err(ModelError::InvalidConfig(format!(
            "flash_attention_forward_cached shape mismatch: q={qd:?}, cache=({cache_batch}, {n_kv_heads}, {k_len}, {cache_dim})"
        )));
    }
    if n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
        return Err(ModelError::InvalidConfig(format!(
            "n_heads ({n_heads}) must be a multiple of n_kv_heads ({n_kv_heads})"
        )));
    }
    if q_len == 0 || k_len == 0 || head_dim == 0 {
        return Err(ModelError::InvalidConfig(
            "flash_attention_forward_cached requires positive q_len, k_len, and head_dim".into(),
        ));
    }
    let expected_k_len = cfg.pos_offset.checked_add(q_len).ok_or_else(|| {
        ModelError::InvalidConfig("FlashAttention position offset overflows usize".into())
    })?;
    if cfg.causal && k_len != expected_k_len {
        return Err(ModelError::InvalidConfig(format!(
            "KV-Cache position mismatch: cache has {k_len} tokens but pos_offset {pos_offset} + q_len {q_len} = {expected_k_len}",
            pos_offset = cfg.pos_offset
        )));
    }

    let q_c = q.contiguous()?;
    let q_data = q_c.as_f32_slice()?;
    let gqa_group = n_heads / n_kv_heads;
    let mut out = vec![0.0f32; batch * n_heads * q_len * head_dim];
    let mut scratch = TileScratch::new(cfg, head_dim);
    let q_head_len = q_len * head_dim;

    for b in 0..batch {
        for h in 0..n_heads {
            let kv_h = h / gqa_group;
            let (k_head, v_head) = cache.head_slices(b, kv_h)?;
            let q_head_base = (b * n_heads + h) * q_head_len;
            let q_head = &q_data[q_head_base..q_head_base + q_head_len];
            let out_head = &mut out[q_head_base..q_head_base + q_head_len];
            compute_head_attention(
                q_head,
                k_head,
                v_head,
                q_len,
                k_len,
                head_dim,
                cfg,
                &mut scratch,
                out_head,
            );
        }
    }

    Ok(Tensor::from_storage(
        Shape::from([batch, n_heads, q_len, head_dim]),
        TensorStorage::from_f32_vec(out),
    )?)
}

#[cfg(test)]
mod tests {
    use bitos_ai_core::{DType, Device, Var};

    use super::*;
    use crate::attention::causal_mask;

    #[test]
    fn flash_attention_matches_standard_materialized_gqa_and_cuts_memory_to_o_t() {
        let (batch, n_heads, n_kv_heads, seq_len, head_dim) = (2, 4, 2, 45, 16);
        let q = Tensor::randn(
            [batch, n_heads, seq_len, head_dim],
            11,
            DType::F32,
            Device::Cpu,
        )
        .unwrap();
        let k = Tensor::randn(
            [batch, n_kv_heads, seq_len, head_dim],
            22,
            DType::F32,
            Device::Cpu,
        )
        .unwrap();
        let v = Tensor::randn(
            [batch, n_kv_heads, seq_len, head_dim],
            33,
            DType::F32,
            Device::Cpu,
        )
        .unwrap();

        let k_rep = Var::constant(k.clone()).repeat_interleave(1, 2).unwrap();
        let v_rep = Var::constant(v.clone()).repeat_interleave(1, 2).unwrap();
        let kt = k_rep.transpose(2, 3).unwrap();
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mask = Var::constant(causal_mask(seq_len, seq_len, 0).unwrap());
        let scores = Var::constant(q.clone())
            .matmul(&kt)
            .unwrap()
            .mul_scalar(scale)
            .unwrap()
            .add(&mask)
            .unwrap();
        let probs = scores.softmax(3).unwrap();
        let std_out = probs.matmul(&v_rep).unwrap().data().to_vec_f32().unwrap();

        let cfg = FlashAttentionConfig {
            block_q: 13,
            block_kv: 17,
            causal: true,
            pos_offset: 0,
        };
        let flash_out = flash_attention_forward(&q, &k, &v, cfg)
            .unwrap()
            .to_vec_f32()
            .unwrap();

        assert_eq!(std_out.len(), flash_out.len());
        for (a, b) in std_out.iter().zip(flash_out.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "flash vs std mismatch: std={a} flash={b}"
            );
        }

        let flash_bytes = flash_attention_scratch_bytes(FlashAttentionConfig::default(), 64);
        let std_bytes = standard_attention_score_bytes(1, 16, 2048, 2048);
        assert!(
            flash_bytes * 1000 < std_bytes,
            "expected massive memory reduction: flash={flash_bytes} vs std={std_bytes}"
        );
    }
}
