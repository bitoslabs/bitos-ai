//! Per-layer KV-Cache for fast autoregressive decoding (T-04.5).

use bitos_ai_core::{Shape, Tensor, TensorStorage};

use crate::error::{ModelError, ModelResult};

/// Per-layer Key/Value cache storing past `[B, n_kv_heads, seq_len, head_dim]` states.
#[derive(Debug, Clone, Default)]
pub struct LayerKvCache {
    batch_size: usize,
    n_kv_heads: usize,
    seq_len: usize,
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

    /// Reset the cache while retaining allocated capacity.
    pub fn clear(&mut self) {
        self.batch_size = 0;
        self.n_kv_heads = 0;
        self.seq_len = 0;
        self.head_dim = 0;
        self.keys.clear();
        self.values.clear();
    }

    /// Truncate cached sequence length to `new_seq_len` (used to roll back rejected speculative tokens).
    pub fn truncate(&mut self, new_seq_len: usize) {
        if new_seq_len >= self.seq_len {
            return;
        }
        if new_seq_len == 0 {
            // Keep the configured shape metadata so a later append cannot silently
            // rebind the cache to a different batch/head/head_dim configuration.
            self.seq_len = 0;
            self.keys.clear();
            self.values.clear();
            return;
        }
        let bh = self.batch_size * self.n_kv_heads;
        let old_stride = self.seq_len * self.head_dim;
        let new_stride = new_seq_len * self.head_dim;
        let mut next_k = Vec::with_capacity(bh * new_stride);
        let mut next_v = Vec::with_capacity(bh * new_stride);
        for idx in 0..bh {
            let start = idx * old_stride;
            next_k.extend_from_slice(&self.keys[start..start + new_stride]);
            next_v.extend_from_slice(&self.values[start..start + new_stride]);
        }
        self.keys = next_k;
        self.values = next_v;
        self.seq_len = new_seq_len;
    }

    /// Append new post-RoPE `new_k` and `new_v` tensors of shape `[B, n_kv_heads, T_new, head_dim]`
    /// and return full concatenated `(k_all, v_all)` tensors of shape `[B, n_kv_heads, T_total, head_dim]`.
    pub fn append(&mut self, new_k: &Tensor, new_v: &Tensor) -> ModelResult<(Tensor, Tensor)> {
        if new_k.rank() != 4 || new_v.rank() != 4 || new_k.dims() != new_v.dims() {
            return Err(ModelError::InvalidConfig(format!(
                "KV-Cache expects matching 4-D [B, H_kv, T, D] tensors, got k={:?}, v={:?}",
                new_k.dims(),
                new_v.dims()
            )));
        }

        let dims = new_k.dims();
        let (batch, kv_heads, new_t, head_dim) = (dims[0], dims[1], dims[2], dims[3]);
        let k_c = new_k.contiguous()?;
        let v_c = new_v.contiguous()?;
        let k_src = k_c.as_f32_slice()?;
        let v_src = v_c.as_f32_slice()?;

        if self.seq_len == 0 {
            if self.batch_size != 0
                && (batch != self.batch_size
                    || kv_heads != self.n_kv_heads
                    || head_dim != self.head_dim)
            {
                return Err(ModelError::InvalidConfig(format!(
                    "KV-Cache dimension mismatch after truncate: cached ({}, {}, *, {}), got ({batch}, {kv_heads}, {new_t}, {head_dim})",
                    self.batch_size, self.n_kv_heads, self.head_dim
                )));
            }
            self.batch_size = batch;
            self.n_kv_heads = kv_heads;
            self.seq_len = new_t;
            self.head_dim = head_dim;
            self.keys.clear();
            self.values.clear();
            self.keys.extend_from_slice(k_src);
            self.values.extend_from_slice(v_src);
        } else {
            if batch != self.batch_size || kv_heads != self.n_kv_heads || head_dim != self.head_dim
            {
                return Err(ModelError::InvalidConfig(format!(
                    "KV-Cache dimension mismatch: cached ({}, {}, *, {}), got ({batch}, {kv_heads}, {new_t}, {head_dim})",
                    self.batch_size, self.n_kv_heads, self.head_dim
                )));
            }

            let old_t = self.seq_len;
            let total_t = old_t + new_t;
            let bh = batch * kv_heads;
            let old_stride = old_t * head_dim;
            let new_stride = new_t * head_dim;
            let mut next_k = Vec::with_capacity(bh * total_t * head_dim);
            let mut next_v = Vec::with_capacity(bh * total_t * head_dim);

            for idx in 0..bh {
                next_k.extend_from_slice(&self.keys[idx * old_stride..(idx + 1) * old_stride]);
                next_k.extend_from_slice(&k_src[idx * new_stride..(idx + 1) * new_stride]);
                next_v.extend_from_slice(&self.values[idx * old_stride..(idx + 1) * old_stride]);
                next_v.extend_from_slice(&v_src[idx * new_stride..(idx + 1) * new_stride]);
            }

            self.keys = next_k;
            self.values = next_v;
            self.seq_len = total_t;
        }

        let full_shape = Shape::from([
            self.batch_size,
            self.n_kv_heads,
            self.seq_len,
            self.head_dim,
        ]);
        let k_all = Tensor::from_storage(
            full_shape.clone(),
            TensorStorage::from_f32_vec(self.keys.clone()),
        )?;
        let v_all =
            Tensor::from_storage(full_shape, TensorStorage::from_f32_vec(self.values.clone()))?;
        Ok((k_all, v_all))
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
