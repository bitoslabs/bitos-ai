//! Per-layer KV-Cache for fast autoregressive decoding (T-04.5).

use bitos_ai_core::{Shape, Tensor, TensorStorage};

use crate::error::{ModelError, ModelResult};

/// Per-layer Key/Value cache storing past `[B, n_kv_heads, seq_len, head_dim]` states.
///
/// Internally each `(batch, kv_head)` owns a capacity-padded contiguous region so
/// appending a new token writes only the new rows (amortized `O(1)` growth rather than
/// re-copying the full cache on every decode step). The logical layout remains
/// `[B, n_kv_heads, seq_len, head_dim]` for callers.
#[derive(Debug, Clone, Default)]
pub struct LayerKvCache {
    batch_size: usize,
    n_kv_heads: usize,
    seq_len: usize,
    capacity: usize,
    head_dim: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
}

impl LayerKvCache {
    /// Create an empty per-layer KV-Cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            batch_size: 0,
            n_kv_heads: 0,
            seq_len: 0,
            capacity: 0,
            head_dim: 0,
            keys: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Number of tokens currently cached in this layer.
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Cached dimensions `(batch, n_kv_heads, seq_len, head_dim)`.
    #[must_use]
    pub(crate) const fn dims(&self) -> (usize, usize, usize, usize) {
        (
            self.batch_size,
            self.n_kv_heads,
            self.seq_len,
            self.head_dim,
        )
    }

    /// Reset the cache while retaining allocated capacity.
    pub fn clear(&mut self) {
        self.batch_size = 0;
        self.n_kv_heads = 0;
        self.seq_len = 0;
        self.capacity = 0;
        self.head_dim = 0;
        self.keys.clear();
        self.values.clear();
    }

    /// Truncate cached sequence length to `new_seq_len` (used to roll back rejected speculative tokens).
    pub fn truncate(&mut self, new_seq_len: usize) {
        if new_seq_len >= self.seq_len {
            return;
        }
        // Capacity-padded per-head layout makes truncation O(1); stale tail rows are
        // simply overwritten by subsequent appends.
        self.seq_len = new_seq_len;
    }

    /// Append new post-RoPE `new_k`/`new_v` tensors of shape `[B, n_kv_heads, T_new, head_dim]`
    /// into the cache without materializing a concatenated copy.
    #[allow(clippy::too_many_lines)]
    pub fn append_tokens(&mut self, new_k: &Tensor, new_v: &Tensor) -> ModelResult<()> {
        if new_k.rank() != 4 || new_v.rank() != 4 || new_k.dims() != new_v.dims() {
            return Err(ModelError::InvalidConfig(format!(
                "KV-Cache expects matching 4-D [B, H_kv, T, D] tensors, got k={:?}, v={:?}",
                new_k.dims(),
                new_v.dims()
            )));
        }

        let dims = new_k.dims();
        let (batch, kv_heads, new_t, head_dim) = (dims[0], dims[1], dims[2], dims[3]);
        if batch == 0 || kv_heads == 0 || head_dim == 0 {
            return Err(ModelError::InvalidConfig(format!(
                "KV-Cache requires positive batch, kv_heads, and head_dim, got {dims:?}"
            )));
        }
        if self.batch_size != 0
            && (batch != self.batch_size
                || kv_heads != self.n_kv_heads
                || head_dim != self.head_dim)
        {
            return Err(ModelError::InvalidConfig(format!(
                "KV-Cache dimension mismatch: cached ({}, {}, *, {}), got ({batch}, {kv_heads}, {new_t}, {head_dim})",
                self.batch_size, self.n_kv_heads, self.head_dim
            )));
        }

        let k_c = new_k.contiguous()?;
        let v_c = new_v.contiguous()?;
        let k_src = k_c.as_f32_slice()?;
        let v_src = v_c.as_f32_slice()?;
        if new_t == 0 {
            if self.batch_size == 0 {
                self.batch_size = batch;
                self.n_kv_heads = kv_heads;
                self.head_dim = head_dim;
            }
            return Ok(());
        }
        let bh = batch.checked_mul(kv_heads).ok_or_else(|| {
            ModelError::InvalidConfig("KV-Cache batch * kv_heads overflows usize".into())
        })?;
        let total_t = self.seq_len.checked_add(new_t).ok_or_else(|| {
            ModelError::InvalidConfig("KV-Cache sequence length overflows usize".into())
        })?;
        bh.checked_mul(total_t)
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or_else(|| {
                ModelError::InvalidConfig("KV-Cache buffer size overflows usize".into())
            })?;
        if k_src.len() != bh * new_t * head_dim || v_src.len() != bh * new_t * head_dim {
            return Err(ModelError::InvalidConfig(format!(
                "KV-Cache input element count mismatch for shape {dims:?}"
            )));
        }

        self.batch_size = batch;
        self.n_kv_heads = kv_heads;
        self.head_dim = head_dim;

        if total_t > self.capacity {
            let mut new_cap = if self.capacity == 0 {
                total_t.max(4)
            } else {
                self.capacity
            };
            while new_cap < total_t {
                new_cap = new_cap.saturating_mul(2).max(total_t);
            }
            let buf_len = bh
                .checked_mul(new_cap)
                .and_then(|n| n.checked_mul(head_dim))
                .ok_or_else(|| {
                    ModelError::InvalidConfig("KV-Cache capacity overflows usize".into())
                })?;
            let mut next_k = vec![0.0f32; buf_len];
            let mut next_v = vec![0.0f32; buf_len];
            if self.seq_len > 0 {
                let old_stride = self.capacity.checked_mul(head_dim).ok_or_else(|| {
                    ModelError::InvalidConfig("KV-Cache stride overflows usize".into())
                })?;
                let new_stride = new_cap.checked_mul(head_dim).ok_or_else(|| {
                    ModelError::InvalidConfig("KV-Cache stride overflows usize".into())
                })?;
                let copy_len = self.seq_len.checked_mul(head_dim).ok_or_else(|| {
                    ModelError::InvalidConfig("KV-Cache copy length overflows usize".into())
                })?;
                for idx in 0..bh {
                    let old_start = idx * old_stride;
                    let new_start = idx * new_stride;
                    next_k[new_start..new_start + copy_len]
                        .copy_from_slice(&self.keys[old_start..old_start + copy_len]);
                    next_v[new_start..new_start + copy_len]
                        .copy_from_slice(&self.values[old_start..old_start + copy_len]);
                }
            }
            self.keys = next_k;
            self.values = next_v;
            self.capacity = new_cap;
        }

        let head_stride = self.capacity * head_dim;
        let new_rows = new_t * head_dim;
        let old_t = self.seq_len;
        for idx in 0..bh {
            let dst = idx * head_stride + old_t * head_dim;
            let src = idx * new_rows;
            self.keys[dst..dst + new_rows].copy_from_slice(&k_src[src..src + new_rows]);
            self.values[dst..dst + new_rows].copy_from_slice(&v_src[src..src + new_rows]);
        }
        self.seq_len = total_t;
        Ok(())
    }

    /// Borrow one `(batch, kv_head)` region of the cache for `0..seq_len` tokens.
    pub(crate) fn head_slices(
        &self,
        batch_idx: usize,
        kv_head: usize,
    ) -> ModelResult<(&[f32], &[f32])> {
        if batch_idx >= self.batch_size || kv_head >= self.n_kv_heads {
            return Err(ModelError::InvalidConfig(format!(
                "KV-Cache head index ({batch_idx}, {kv_head}) out of bounds for ({}, {})",
                self.batch_size, self.n_kv_heads
            )));
        }
        let idx = batch_idx * self.n_kv_heads + kv_head;
        let head_stride = self
            .capacity
            .checked_mul(self.head_dim)
            .ok_or_else(|| ModelError::InvalidConfig("KV-Cache stride overflows usize".into()))?;
        let base = idx.checked_mul(head_stride).ok_or_else(|| {
            ModelError::InvalidConfig("KV-Cache head offset overflows usize".into())
        })?;
        let len = self.seq_len.checked_mul(self.head_dim).ok_or_else(|| {
            ModelError::InvalidConfig("KV-Cache slice length overflows usize".into())
        })?;
        let end = base.checked_add(len).ok_or_else(|| {
            ModelError::InvalidConfig("KV-Cache slice end overflows usize".into())
        })?;
        if end > self.keys.len() || end > self.values.len() {
            return Err(ModelError::InvalidConfig(
                "KV-Cache internal buffer is shorter than cached sequence length".into(),
            ));
        }
        Ok((&self.keys[base..end], &self.values[base..end]))
    }

    /// Append new post-RoPE `new_k` and `new_v` tensors of shape `[B, n_kv_heads, T_new, head_dim]`
    /// and return full concatenated `(k_all, v_all)` tensors of shape `[B, n_kv_heads, T_total, head_dim]`.
    ///
    /// Prefer [`Self::append_tokens`] plus cached attention in latency-sensitive decode loops;
    /// this convenience method materializes a full contiguous copy for external callers.
    pub fn append(&mut self, new_k: &Tensor, new_v: &Tensor) -> ModelResult<(Tensor, Tensor)> {
        self.append_tokens(new_k, new_v)?;
        let bh = self.batch_size * self.n_kv_heads;
        let row_len = self.seq_len * self.head_dim;
        let head_stride = self.capacity * self.head_dim;
        let mut k_all = Vec::with_capacity(bh * row_len);
        let mut v_all = Vec::with_capacity(bh * row_len);
        for idx in 0..bh {
            let start = idx * head_stride;
            k_all.extend_from_slice(&self.keys[start..start + row_len]);
            v_all.extend_from_slice(&self.values[start..start + row_len]);
        }
        let full_shape = Shape::from([
            self.batch_size,
            self.n_kv_heads,
            self.seq_len,
            self.head_dim,
        ]);
        let k_tensor =
            Tensor::from_storage(full_shape.clone(), TensorStorage::from_f32_vec(k_all))?;
        let v_tensor = Tensor::from_storage(full_shape, TensorStorage::from_f32_vec(v_all))?;
        Ok((k_tensor, v_tensor))
    }
}

/// Full multi-layer KV-Cache owned per generation request (keeping model weights `Send + Sync`).
#[derive(Debug, Clone)]
pub struct ModelKvCache {
    layers: Vec<LayerKvCache>,
    /// Token history recorded by remote/distributed inference models that
    /// recompute full-sequence activations instead of storing per-layer K/V.
    history: Vec<usize>,
}

impl ModelKvCache {
    /// Allocate an empty KV-Cache for a model with `n_layers` Transformer blocks.
    #[must_use]
    pub fn new(n_layers: usize) -> Self {
        Self {
            layers: vec![LayerKvCache::new(); n_layers],
            history: Vec::new(),
        }
    }

    /// Number of layers managed by this cache.
    #[must_use]
    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    /// Current cached sequence length (from layer 0, or 0 if empty).
    #[must_use]
    pub fn seq_len(&self) -> usize {
        self.layers
            .first()
            .map_or(0, LayerKvCache::seq_len)
            .max(self.history.len())
    }

    /// Record appended prompt/decode tokens for models that do not use per-layer K/V.
    pub fn record_history(&mut self, tokens: &[usize]) {
        self.history.extend_from_slice(tokens);
    }

    /// Token history recorded via [`Self::record_history`].
    #[must_use]
    pub fn history(&self) -> &[usize] {
        &self.history
    }

    /// Mutably borrow the cache for `layer_idx`.
    pub fn layer_mut(&mut self, layer_idx: usize) -> ModelResult<&mut LayerKvCache> {
        let len = self.layers.len();
        self.layers.get_mut(layer_idx).ok_or_else(|| {
            ModelError::InvalidConfig(format!(
                "KV-Cache layer index {layer_idx} out of bounds for {len} layers"
            ))
        })
    }

    /// Clear all layer caches.
    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            layer.clear();
        }
        self.history.clear();
    }

    /// Truncate all layers to `new_seq_len` cached tokens (speculative rollback).
    pub fn truncate(&mut self, new_seq_len: usize) {
        for layer in &mut self.layers {
            layer.truncate(new_seq_len);
        }
        self.history.truncate(new_seq_len);
    }
}

#[cfg(test)]
mod tests {
    use bitos_ai_core::{DType, Device, Tensor};

    use super::*;

    #[test]
    fn capacity_padded_append_truncate_and_head_views_match_concatenation() {
        let mut cache = LayerKvCache::new();
        let k1 = Tensor::randn([2, 2, 3, 4], 1, DType::F32, Device::Cpu).unwrap();
        let v1 = Tensor::randn([2, 2, 3, 4], 2, DType::F32, Device::Cpu).unwrap();
        cache.append_tokens(&k1, &v1).unwrap();
        assert_eq!(cache.seq_len(), 3);
        for b in 0..2 {
            for h in 0..2 {
                let (k_slice, v_slice) = cache.head_slices(b, h).unwrap();
                assert_eq!(k_slice.len(), 3 * 4);
                assert!(!k_slice.iter().any(|v| !v.is_finite()));
                assert!(!v_slice.iter().any(|v| !v.is_finite()));
            }
        }

        // Force capacity growth across another append, then truncate (speculative rollback).
        let k2 = Tensor::randn([2, 2, 1, 4], 3, DType::F32, Device::Cpu).unwrap();
        let v2 = Tensor::randn([2, 2, 1, 4], 4, DType::F32, Device::Cpu).unwrap();
        cache.append_tokens(&k2, &v2).unwrap();
        assert_eq!(cache.seq_len(), 4);
        cache.truncate(2);
        assert_eq!(cache.seq_len(), 2);

        // Appending after truncate overwrites the rolled-back tail and preserves earlier rows.
        let k3 = Tensor::randn([2, 2, 2, 4], 5, DType::F32, Device::Cpu).unwrap();
        let v3 = Tensor::randn([2, 2, 2, 4], 6, DType::F32, Device::Cpu).unwrap();
        let (k_all, v_all) = cache.append(&k3, &v3).unwrap();
        assert_eq!(k_all.dims(), &[2, 2, 4, 4]);
        assert_eq!(v_all.dims(), &[2, 2, 4, 4]);

        let mut expected_k = Vec::new();
        let mut expected_v = Vec::new();
        let k1c = k1.contiguous().unwrap();
        let v1c = v1.contiguous().unwrap();
        let k3c = k3.contiguous().unwrap();
        let v3c = v3.contiguous().unwrap();
        let k1d = k1c.as_f32_slice().unwrap();
        let v1d = v1c.as_f32_slice().unwrap();
        let k3d = k3c.as_f32_slice().unwrap();
        let v3d = v3c.as_f32_slice().unwrap();
        for idx in 0..4 {
            let old_start = idx * 3 * 4;
            expected_k.extend_from_slice(&k1d[old_start..old_start + 2 * 4]);
            expected_k.extend_from_slice(&k3d[idx * 2 * 4..(idx + 1) * 2 * 4]);
            expected_v.extend_from_slice(&v1d[old_start..old_start + 2 * 4]);
            expected_v.extend_from_slice(&v3d[idx * 2 * 4..(idx + 1) * 2 * 4]);
        }
        assert_eq!(k_all.as_f32_slice().unwrap(), expected_k.as_slice());
        assert_eq!(v_all.as_f32_slice().unwrap(), expected_v.as_slice());

        let mismatch = Tensor::randn([1, 2, 1, 4], 7, DType::F32, Device::Cpu).unwrap();
        assert!(cache.append_tokens(&mismatch, &mismatch).is_err());
    }
}
