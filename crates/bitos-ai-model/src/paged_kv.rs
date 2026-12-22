//! Paged KV-Cache physical block pool, Copy-on-Write prefix sharing, and
//! direct block-wise Paged Flash Attention (T-04.9).
//!
//! Eliminates KV-Cache memory fragmentation by partitioning KV storage into fixed-size
//! physical blocks (`block_size` tokens per block) mapped via per-sequence block tables,
//! with reference-counted Copy-on-Write prefix sharing across concurrent requests.

use bitos_ai_core::{Shape, Tensor, TensorStorage};

use crate::error::{ModelError, ModelResult};

/// Identifier of a fixed-size physical KV block inside a [`PagedKvPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockId(pub usize);

/// Configuration for a single layer's [`PagedKvPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvConfig {
    /// Number of tokens stored per physical block (typically `16` or `32`).
    pub block_size: usize,
    /// Total number of physical blocks pre-allocated in the pool.
    pub num_blocks: usize,
    /// Number of KV heads (`n_kv_heads`).
    pub n_kv_heads: usize,
    /// Per-head embedding dimension (`head_dim`).
    pub head_dim: usize,
}

impl PagedKvConfig {
    /// Validate pool dimensions.
    pub fn validate(&self) -> ModelResult<()> {
        if self.block_size == 0
            || self.num_blocks == 0
            || self.n_kv_heads == 0
            || self.head_dim == 0
        {
            return Err(ModelError::InvalidConfig(
                "PagedKvConfig dimensions must all be > 0".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct PhysicalKvBlock {
    /// Layout: `[n_kv_heads, block_size, head_dim]`.
    keys: Vec<f32>,
    /// Layout: `[n_kv_heads, block_size, head_dim]`.
    values: Vec<f32>,
    ref_count: usize,
}

impl PhysicalKvBlock {
    fn new(n_kv_heads: usize, block_size: usize, head_dim: usize) -> Self {
        let len = n_kv_heads * block_size * head_dim;
        Self {
            keys: vec![0.0f32; len],
            values: vec![0.0f32; len],
            ref_count: 0,
        }
    }
}

/// Pre-allocated pool of fixed-size physical KV blocks for a single Transformer layer.
#[derive(Debug, Clone)]
pub struct PagedKvPool {
    config: PagedKvConfig,
    blocks: Vec<PhysicalKvBlock>,
    free_list: Vec<BlockId>,
}

impl PagedKvPool {
    /// Allocate a fresh [`PagedKvPool`] with `config.num_blocks` physical blocks.
    pub fn new(config: PagedKvConfig) -> ModelResult<Self> {
        config.validate()?;
        let mut blocks = Vec::with_capacity(config.num_blocks);
        let mut free_list = Vec::with_capacity(config.num_blocks);
        for id in (0..config.num_blocks).rev() {
            free_list.push(BlockId(id));
        }
        for _ in 0..config.num_blocks {
            blocks.push(PhysicalKvBlock::new(
                config.n_kv_heads,
                config.block_size,
                config.head_dim,
            ));
        }
        Ok(Self {
            config,
            blocks,
            free_list,
        })
    }

    /// Borrow pool configuration.
    #[must_use]
    pub const fn config(&self) -> &PagedKvConfig {
        &self.config
    }

    /// Number of currently free physical blocks.
    #[must_use]
    pub fn free_block_count(&self) -> usize {
        self.free_list.len()
    }

    /// Number of currently allocated physical blocks.
    #[must_use]
    pub fn used_block_count(&self) -> usize {
        self.config.num_blocks - self.free_list.len()
    }

    /// Reference count of a physical block (`0` if free).
    #[must_use]
    pub fn ref_count(&self, id: BlockId) -> usize {
        self.blocks.get(id.0).map_or(0, |b| b.ref_count)
    }

    /// Allocate one free physical block with `ref_count = 1`.
    pub fn allocate_block(&mut self) -> ModelResult<BlockId> {
        let id = self.free_list.pop().ok_or_else(|| {
            ModelError::InvalidConfig(format!(
                "PagedKvPool out of memory: all {} blocks are allocated",
                self.config.num_blocks
            ))
        })?;
        self.blocks[id.0].ref_count = 1;
        Ok(id)
    }

    /// Increment reference count on `id` for zero-copy prefix sharing.
    pub fn retain_block(&mut self, id: BlockId) -> ModelResult<()> {
        let block = self.blocks.get_mut(id.0).ok_or_else(|| {
            ModelError::InvalidConfig(format!("invalid PagedKvPool block id {}", id.0))
        })?;
        if block.ref_count == 0 {
            return Err(ModelError::InvalidConfig(format!(
                "cannot retain free PagedKvPool block {}",
                id.0
            )));
        }
        block.ref_count += 1;
        Ok(())
    }

    /// Decrement reference count on `id`, returning it to the free list when it reaches `0`.
    pub fn release_block(&mut self, id: BlockId) -> ModelResult<()> {
        let block = self.blocks.get_mut(id.0).ok_or_else(|| {
            ModelError::InvalidConfig(format!("invalid PagedKvPool block id {}", id.0))
        })?;
        if block.ref_count == 0 {
            return Err(ModelError::InvalidConfig(format!(
                "cannot release already-free PagedKvPool block {}",
                id.0
            )));
        }
        block.ref_count -= 1;
        if block.ref_count == 0 {
            self.free_list.push(id);
        }
        Ok(())
    }

    /// Copy-on-Write clone: if `id` is shared (`ref_count > 1`), allocate a private copy,
    /// decrement the original's refcount, and return the new private `BlockId`.
    pub fn ensure_unique(&mut self, id: BlockId) -> ModelResult<BlockId> {
        let current = self
            .blocks
            .get(id.0)
            .map(|block| block.ref_count)
            .ok_or_else(|| {
                ModelError::InvalidConfig(format!("invalid PagedKvPool block id {}", id.0))
            })?;
        if current == 0 {
            return Err(ModelError::InvalidConfig(format!(
                "cannot copy-on-write free PagedKvPool block {}",
                id.0
            )));
        }
        if current == 1 {
            return Ok(id);
        }
        let new_id = self.allocate_block()?;
        let keys_copy = self.blocks[id.0].keys.clone();
        let vals_copy = self.blocks[id.0].values.clone();
        self.blocks[new_id.0].keys = keys_copy;
        self.blocks[new_id.0].values = vals_copy;
        self.release_block(id)?;
        Ok(new_id)
    }

    fn write_token_slot(
        &mut self,
        block_id: BlockId,
        slot: usize,
        kv_head: usize,
        k_vec: &[f32],
        v_vec: &[f32],
    ) -> ModelResult<()> {
        let bs = self.config.block_size;
        let hd = self.config.head_dim;
        if block_id.0 >= self.blocks.len() || slot >= bs || kv_head >= self.config.n_kv_heads {
            return Err(ModelError::InvalidConfig(format!(
                "PagedKvPool write out of bounds: block={}, slot={slot}, head={kv_head}",
                block_id.0
            )));
        }
        if k_vec.len() != hd || v_vec.len() != hd {
            return Err(ModelError::InvalidConfig(format!(
                "PagedKvPool token vector length mismatch: expected {hd}"
            )));
        }
        let offset = (kv_head * bs + slot) * hd;
        let block = &mut self.blocks[block_id.0];
        block.keys[offset..offset + hd].copy_from_slice(k_vec);
        block.values[offset..offset + hd].copy_from_slice(v_vec);
        Ok(())
    }

    fn token_kv(
        &self,
        block_id: BlockId,
        slot: usize,
        kv_head: usize,
    ) -> ModelResult<(&[f32], &[f32])> {
        let bs = self.config.block_size;
        let hd = self.config.head_dim;
        if block_id.0 >= self.blocks.len() || slot >= bs || kv_head >= self.config.n_kv_heads {
            return Err(ModelError::InvalidConfig(format!(
                "PagedKvPool read out of bounds: block={}, slot={slot}, head={kv_head}",
                block_id.0
            )));
        }
        let offset = (kv_head * bs + slot) * hd;
        let block = &self.blocks[block_id.0];
        Ok((
            &block.keys[offset..offset + hd],
            &block.values[offset..offset + hd],
        ))
    }
}

/// Per-sequence logical-to-physical block table for PagedAttention.
#[derive(Debug, Clone, Default)]
pub struct SequenceKvTable {
    block_table: Vec<BlockId>,
    seq_len: usize,
}

impl SequenceKvTable {
    /// Create an empty sequence block table.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            block_table: Vec::new(),
            seq_len: 0,
        }
    }

    /// Number of cached tokens in this sequence.
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Physical block IDs mapped to this sequence in logical order.
    #[must_use]
    pub fn block_table(&self) -> &[BlockId] {
        &self.block_table
    }

    /// Zero-copy `O(num_blocks)` fork for shared system-prompt prefix caching or beam branching.
    pub fn fork_prefix(&self, pool: &mut PagedKvPool) -> ModelResult<Self> {
        for &bid in &self.block_table {
            pool.retain_block(bid)?;
        }
        Ok(Self {
            block_table: self.block_table.clone(),
            seq_len: self.seq_len,
        })
    }

    /// Release all physical blocks owned/referenced by this sequence back to `pool`.
    pub fn release(&mut self, pool: &mut PagedKvPool) -> ModelResult<()> {
        for bid in self.block_table.drain(..) {
            pool.release_block(bid)?;
        }
        self.seq_len = 0;
        Ok(())
    }

    /// Append `[1, n_kv_heads, T_new, head_dim]` post-RoPE keys and values into physical blocks,
    /// performing Copy-on-Write automatically if the tail block is shared with another sequence.
    pub fn append_tokens(
        &mut self,
        pool: &mut PagedKvPool,
        new_k: &Tensor,
        new_v: &Tensor,
    ) -> ModelResult<()> {
        if new_k.rank() != 4 || new_k.dims() != new_v.dims() || new_k.dims()[0] != 1 {
            return Err(ModelError::InvalidConfig(format!(
                "SequenceKvTable::append_tokens expects [1, H_kv, T, D], got k={:?} v={:?}",
                new_k.dims(),
                new_v.dims()
            )));
        }
        let cfg = *pool.config();
        let (_, kv_heads, t_new, head_dim) = (
            new_k.dims()[0],
            new_k.dims()[1],
            new_k.dims()[2],
            new_k.dims()[3],
        );
        if kv_heads != cfg.n_kv_heads || head_dim != cfg.head_dim {
            return Err(ModelError::InvalidConfig(format!(
                "KV head/dim mismatch: pool=({}, {}), got=({kv_heads}, {head_dim})",
                cfg.n_kv_heads, cfg.head_dim
            )));
        }

        // Validate all existing table references before mutating anything.
        for &bid in &self.block_table {
            let Some(block) = pool.blocks.get(bid.0) else {
                return Err(ModelError::InvalidConfig(format!(
                    "sequence references invalid block id {}",
                    bid.0
                )));
            };
            if block.ref_count == 0 {
                return Err(ModelError::InvalidConfig(format!(
                    "sequence references free block id {}",
                    bid.0
                )));
            }
        }
        if self.seq_len > self.block_table.len() * cfg.block_size {
            return Err(ModelError::InvalidConfig(format!(
                "sequence length {} exceeds block table capacity {}",
                self.seq_len,
                self.block_table.len() * cfg.block_size
            )));
        }
        // Pre-flight capacity check so a failed append leaves state untouched.
        let first_logical_block = self.seq_len / cfg.block_size;
        let end_logical_block = (self.seq_len + t_new)
            .div_ceil(cfg.block_size)
            .max(first_logical_block);
        let new_blocks_needed = end_logical_block.saturating_sub(self.block_table.len());
        let tail_cow = if t_new > 0
            && !self.block_table.is_empty()
            && !self.seq_len.is_multiple_of(cfg.block_size)
        {
            let tail = self.block_table[self.block_table.len() - 1];
            usize::from(pool.ref_count(tail) > 1)
        } else {
            0
        };
        let required = new_blocks_needed.saturating_add(tail_cow);
        if pool.free_block_count() < required {
            return Err(ModelError::InvalidConfig(format!(
                "PagedKvPool out of memory: need {required} free blocks, have {}",
                pool.free_block_count()
            )));
        }

        let k_c = new_k.contiguous()?;
        let v_c = new_v.contiguous()?;
        let k_src = k_c.as_f32_slice()?;
        let v_src = v_c.as_f32_slice()?;

        for t in 0..t_new {
            let logical_pos = self.seq_len;
            let logical_block = logical_pos / cfg.block_size;
            let slot = logical_pos % cfg.block_size;

            let phys_id = if logical_block == self.block_table.len() {
                let id = pool.allocate_block()?;
                self.block_table.push(id);
                id
            } else {
                let existing = self.block_table[logical_block];
                let unique = pool.ensure_unique(existing)?;
                self.block_table[logical_block] = unique;
                unique
            };

            for h in 0..kv_heads {
                let src_off = (h * t_new + t) * head_dim;
                pool.write_token_slot(
                    phys_id,
                    slot,
                    h,
                    &k_src[src_off..src_off + head_dim],
                    &v_src[src_off..src_off + head_dim],
                )?;
            }
            self.seq_len += 1;
        }
        Ok(())
    }
}

/// Online-softmax Paged Flash Attention reading directly from non-contiguous physical KV blocks.
///
/// Expects `q` of shape `[1, n_heads, q_len, head_dim]`. Returns `[1, n_heads, q_len, head_dim]`
/// without ever concatenating the sequence's KV cache into a contiguous buffer.
pub fn paged_flash_attention_forward(
    q: &Tensor,
    pool: &PagedKvPool,
    table: &SequenceKvTable,
    causal: bool,
    pos_offset: usize,
) -> ModelResult<Tensor> {
    if q.rank() != 4 || q.dims()[0] != 1 {
        return Err(ModelError::InvalidConfig(format!(
            "paged_flash_attention_forward expects [1, H_q, T_q, D], got {:?}",
            q.dims()
        )));
    }
    let cfg = *pool.config();
    let (_, n_heads, q_len, head_dim) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    if head_dim != cfg.head_dim || !n_heads.is_multiple_of(cfg.n_kv_heads) {
        return Err(ModelError::InvalidConfig(format!(
            "head/dim mismatch: q=({n_heads}, {head_dim}), pool=({}, {})",
            cfg.n_kv_heads, cfg.head_dim
        )));
    }

    if q_len == 0 || head_dim == 0 {
        return Err(ModelError::InvalidConfig(
            "paged_flash_attention_forward requires q_len > 0 and head_dim > 0".into(),
        ));
    }
    let total_k = table.seq_len();
    let required_blocks = total_k.div_ceil(cfg.block_size);
    if table.block_table().len() < required_blocks {
        return Err(ModelError::InvalidConfig(format!(
            "sequence block table has {} entries, need {required_blocks} for {total_k} tokens",
            table.block_table().len()
        )));
    }
    for &bid in table.block_table() {
        let block = pool.blocks.get(bid.0).ok_or_else(|| {
            ModelError::InvalidConfig(format!(
                "paged attention references invalid block {}",
                bid.0
            ))
        })?;
        if block.ref_count == 0 {
            return Err(ModelError::InvalidConfig(format!(
                "paged attention references free block {}",
                bid.0
            )));
        }
    }

    let q_c = q.contiguous()?;
    let q_data = q_c.as_f32_slice()?;
    let gqa_group = n_heads / cfg.n_kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; n_heads * q_len * head_dim];
    let mut o_acc = vec![0.0f32; head_dim];

    for h in 0..n_heads {
        let kv_h = h / gqa_group;
        for qi in 0..q_len {
            let q_abs = pos_offset + qi;
            let q_row = &q_data[(h * q_len + qi) * head_dim..][..head_dim];

            let mut m = f32::NEG_INFINITY;
            let mut l = 0.0f32;
            o_acc.fill(0.0);

            let max_k = if causal {
                (q_abs + 1).min(total_k)
            } else {
                total_k
            };

            for (logical_blk, &phys_id) in table.block_table().iter().enumerate() {
                let blk_start = logical_blk * cfg.block_size;
                if blk_start >= max_k {
                    break;
                }
                let blk_tokens = (max_k - blk_start).min(cfg.block_size);

                for slot in 0..blk_tokens {
                    let (k_row, v_row) = pool.token_kv(phys_id, slot, kv_h)?;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_row[d] * k_row[d];
                    }
                    let score = dot * scale;
                    let m_new = m.max(score);
                    let alpha = if m == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (m - m_new).exp()
                    };
                    let p = (score - m_new).exp();

                    for d in 0..head_dim {
                        o_acc[d] = o_acc[d] * alpha + p * v_row[d];
                    }
                    l = l * alpha + p;
                    m = m_new;
                }
            }

            let inv_l = if l > 0.0 { 1.0 / l } else { 0.0 };
            let dst = &mut out[(h * q_len + qi) * head_dim..][..head_dim];
            for d in 0..head_dim {
                dst[d] = o_acc[d] * inv_l;
            }
        }
    }

    Ok(Tensor::from_storage(
        Shape::from([1, n_heads, q_len, head_dim]),
        TensorStorage::from_f32_vec(out),
    )?)
}

#[cfg(test)]
mod tests {
    use bitos_ai_core::{DType, Device};

    use super::*;
    use crate::flash_attention::{FlashAttentionConfig, flash_attention_forward};

    #[test]
    fn paged_kv_cache_cow_prefix_sharing_and_paged_attention_match_flash_attention() {
        let cfg = PagedKvConfig {
            block_size: 4,
            num_blocks: 16,
            n_kv_heads: 2,
            head_dim: 8,
        };
        let mut pool = PagedKvPool::new(cfg).unwrap();
        assert_eq!(pool.free_block_count(), 16);

        // Shared system prompt of 6 tokens (fills block 0 completely + 2 slots of block 1).
        let k_prefix = Tensor::randn([1, 2, 6, 8], 10, DType::F32, Device::Cpu).unwrap();
        let v_prefix = Tensor::randn([1, 2, 6, 8], 20, DType::F32, Device::Cpu).unwrap();

        let mut seq_a = SequenceKvTable::new();
        seq_a
            .append_tokens(&mut pool, &k_prefix, &v_prefix)
            .unwrap();
        assert_eq!(seq_a.seq_len(), 6);
        assert_eq!(seq_a.block_table().len(), 2);
        assert_eq!(pool.used_block_count(), 2);

        // Zero-copy fork for request B sharing the exact same 2 physical blocks.
        let mut seq_b = seq_a.fork_prefix(&mut pool).unwrap();
        assert_eq!(pool.used_block_count(), 2);
        assert_eq!(pool.ref_count(seq_a.block_table()[0]), 2);
        assert_eq!(pool.ref_count(seq_a.block_table()[1]), 2);

        // Request B appends 3 user tokens -> triggers CoW on shared block 1 + allocates block 2!
        let k_b_ext = Tensor::randn([1, 2, 3, 8], 30, DType::F32, Device::Cpu).unwrap();
        let v_b_ext = Tensor::randn([1, 2, 3, 8], 40, DType::F32, Device::Cpu).unwrap();
        seq_b.append_tokens(&mut pool, &k_b_ext, &v_b_ext).unwrap();

        // Block 0 is STILL shared (ref_count = 2), while block 1 diverged via CoW!
        assert_eq!(seq_a.block_table()[0], seq_b.block_table()[0]);
        assert_eq!(pool.ref_count(seq_a.block_table()[0]), 2);
        assert_ne!(seq_a.block_table()[1], seq_b.block_table()[1]);
        assert_eq!(seq_b.seq_len(), 9);
        assert_eq!(seq_a.seq_len(), 6);

        // Verify paged_flash_attention_forward on seq_a matches contiguous flash_attention_forward.
        let q = Tensor::randn([1, 4, 6, 8], 50, DType::F32, Device::Cpu).unwrap();
        let paged_out = paged_flash_attention_forward(&q, &pool, &seq_a, true, 0)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let flash_out =
            flash_attention_forward(&q, &k_prefix, &v_prefix, FlashAttentionConfig::default())
                .unwrap()
                .to_vec_f32()
                .unwrap();

        for (a, b) in paged_out.iter().zip(flash_out.iter()) {
            assert!((a - b).abs() < 1e-5, "paged vs flash mismatch: {a} vs {b}");
        }

        // Release both sequences -> every single block returns cleanly to free_list (zero leak!).
        seq_a.release(&mut pool).unwrap();
        seq_b.release(&mut pool).unwrap();
        assert_eq!(pool.free_block_count(), 16);
        assert_eq!(pool.used_block_count(), 0);
    }
}
