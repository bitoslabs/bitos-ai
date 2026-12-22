//! INT8 (`Q8_0`) symmetric block quantization and on-the-fly quantized MatMul (T-07.4).
//!
//! Layout matches GGUF `Q8_0`: 32 `i8` weights + 1 `f16` scale = 34 bytes per 32 floats (~3.76x RAM reduction).

use bitos_ai_core::dtype::{f16_bits_to_f32, f32_to_f16_bits};
use bitos_ai_core::{Shape, Tensor, TensorStorage};

use crate::error::{QuantError, QuantResult};
use crate::mapped::{BlockStorage, MappedBlocks, SharedWeightBytes};

/// Number of weights per `Q8_0` quantization block.
pub const Q8_0_BLOCK_SIZE: usize = 32;

/// Single `Q8_0` block (34 bytes for 32 weights).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockQ8_0 {
    /// IEEE 754 `f16` bit representation of the block scale `max(|x|) / 127`.
    pub scale_f16: u16,
    /// Quantized symmetric signed 8-bit weights in `[-127, 127]`.
    pub quants: [i8; Q8_0_BLOCK_SIZE],
}

impl BlockQ8_0 {
    /// Exact serialized byte size of one `Q8_0` block.
    pub const BYTE_SIZE: usize = 2 + Q8_0_BLOCK_SIZE;

    /// Quantize a 32-element `f32` slice into a `BlockQ8_0`.
    ///
    /// Non-finite inputs are treated as `0.0`, and the scale is clamped to the
    /// maximum finite `f16` value so dequantization always stays finite.
    #[must_use]
    pub fn quantize_block(vals: &[f32; Q8_0_BLOCK_SIZE]) -> Self {
        const F16_MAX_FINITE: f32 = 65504.0;
        let mut amax = 0.0f32;
        for &v in vals {
            let x = if v.is_finite() { v } else { 0.0 };
            amax = amax.max(x.abs());
        }
        let scale = (amax / 127.0).min(F16_MAX_FINITE);
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let mut quants = [0i8; Q8_0_BLOCK_SIZE];
        for (q, &v) in quants.iter_mut().zip(vals.iter()) {
            let x = if v.is_finite() { v } else { 0.0 };
            *q = (x * inv_scale).round().clamp(-127.0, 127.0) as i8;
        }
        Self {
            scale_f16: f32_to_f16_bits(scale),
            quants,
        }
    }

    /// Dot product of this quantized block against a 32-element `f32` activation block.
    #[inline]
    #[must_use]
    pub fn dot_f32(&self, act: &[f32; Q8_0_BLOCK_SIZE]) -> f32 {
        let scale = f16_bits_to_f32(self.scale_f16);
        let mut acc = 0.0f32;
        for (&q, &a) in self.quants.iter().zip(act.iter()) {
            acc += f32::from(q) * a;
        }
        acc * scale
    }
}

/// Tensor quantized in `Q8_0` format along its contiguous inner dimension.
#[derive(Debug, Clone)]
pub struct Q8_0Tensor {
    shape: Shape,
    blocks: BlockStorage<BlockQ8_0>,
}

impl Q8_0Tensor {
    /// Quantize a CPU `F32` tensor whose last dimension is divisible by 32.
    pub fn quantize(tensor: &Tensor) -> QuantResult<Self> {
        let dims = tensor.dims();
        let last_dim = dims.last().copied().unwrap_or(0);
        if last_dim == 0 || !last_dim.is_multiple_of(Q8_0_BLOCK_SIZE) {
            return Err(QuantError::InvalidBlockAlignment {
                len: last_dim,
                block_size: Q8_0_BLOCK_SIZE,
            });
        }
        let data = tensor.to_vec_f32()?;
        let num_blocks = data.len() / Q8_0_BLOCK_SIZE;
        let mut blocks = Vec::with_capacity(num_blocks);

        for chunk in data.as_chunks::<Q8_0_BLOCK_SIZE>().0 {
            blocks.push(BlockQ8_0::quantize_block(chunk));
        }

        Ok(Self {
            shape: tensor.shape().clone(),
            blocks: BlockStorage::from_vec(blocks),
        })
    }

    /// Original logical tensor shape.
    #[must_use]
    pub const fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Quantized memory footprint in bytes.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.blocks.len() * BlockQ8_0::BYTE_SIZE
    }

    /// Borrow the underlying `Q8_0` block sequence.
    #[must_use]
    pub fn blocks(&self) -> &[BlockQ8_0] {
        self.blocks.as_slice()
    }

    /// Reconstruct a [`Q8_0Tensor`] from a validated shape and block sequence.
    pub fn from_blocks(shape: Shape, blocks: Vec<BlockQ8_0>) -> QuantResult<Self> {
        let dims = shape.dims();
        let last_dim = dims.last().copied().unwrap_or(0);
        if last_dim == 0 || !last_dim.is_multiple_of(Q8_0_BLOCK_SIZE) {
            return Err(QuantError::InvalidBlockAlignment {
                len: last_dim,
                block_size: Q8_0_BLOCK_SIZE,
            });
        }
        let expected_blocks = shape.numel()? / Q8_0_BLOCK_SIZE;
        if blocks.len() != expected_blocks {
            return Err(QuantError::CorruptedBuffer(format!(
                "Q8_0 block count {} does not match shape {:?} ({expected_blocks} blocks)",
                blocks.len(),
                shape.dims()
            )));
        }
        Ok(Self {
            shape,
            blocks: BlockStorage::from_vec(blocks),
        })
    }

    /// Number of stored quantization blocks.
    #[must_use]
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Returns `true` when blocks are backed by zero-copy mapped memory.
    #[must_use]
    pub fn is_mapped(&self) -> bool {
        self.blocks.is_mapped()
    }

    /// Construct from a validated shape and zero-copy mapped block backing.
    pub fn from_mapped(
        shape: Shape,
        backing: SharedWeightBytes,
        byte_offset: usize,
    ) -> QuantResult<Self> {
        let dims = shape.dims();
        let last_dim = dims.last().copied().unwrap_or(0);
        if last_dim == 0 || !last_dim.is_multiple_of(Q8_0_BLOCK_SIZE) {
            return Err(QuantError::InvalidBlockAlignment {
                len: last_dim,
                block_size: Q8_0_BLOCK_SIZE,
            });
        }
        let expected_blocks = shape.numel()? / Q8_0_BLOCK_SIZE;
        let mapped = MappedBlocks::<BlockQ8_0>::new(backing, byte_offset, expected_blocks)?;
        Ok(Self {
            shape,
            blocks: BlockStorage::Mapped(mapped),
        })
    }

    /// Dequantize back to a CPU `F32` [`Tensor`].
    pub fn dequantize(&self) -> QuantResult<Tensor> {
        let mut out = Vec::with_capacity(self.blocks.len() * Q8_0_BLOCK_SIZE);
        for block in self.blocks.as_slice() {
            let scale = f16_bits_to_f32(block.scale_f16);
            for &q in &block.quants {
                out.push(f32::from(q) * scale);
            }
        }
        Ok(Tensor::from_storage(
            self.shape.clone(),
            TensorStorage::from_f32_vec(out),
        )?)
    }

    /// On-the-fly quantized linear projection: `activations [..., K] @ self^T [K, N] -> [..., N]`.
    ///
    /// Expects `self` to be a 2-D quantized weight matrix `[N, K]` and `activations` of rank >= 2
    /// with last dimension `K`.
    pub fn matmul_f32(&self, activations: &Tensor) -> QuantResult<Tensor> {
        if self.shape.rank() != 2 {
            return Err(QuantError::CorruptedBuffer(format!(
                "Q8_0 matmul_f32 requires 2-D weight matrix [N, K], got {:?}",
                self.shape.dims()
            )));
        }
        let n = self.shape.dims()[0];
        let k = self.shape.dims()[1];
        let act_dims = activations.dims();
        if act_dims.len() < 2 || act_dims[act_dims.len() - 1] != k {
            return Err(QuantError::CorruptedBuffer(format!(
                "Q8_0 matmul_f32 activation shape {act_dims:?} incompatible with weight [{n}, {k}]"
            )));
        }

        let rows: usize = act_dims[..act_dims.len() - 1].iter().product();
        let blocks_per_row = k / Q8_0_BLOCK_SIZE;
        let act_c = activations.contiguous()?;
        let act_data = act_c.as_f32_slice()?;

        let mut out = vec![0.0f32; rows * n];
        for r in 0..rows {
            let act_row = &act_data[r * k..(r + 1) * k];
            let out_row = &mut out[r * n..(r + 1) * n];
            for (col, out_cell) in out_row.iter_mut().enumerate() {
                let w_blocks =
                    &self.blocks.as_slice()[col * blocks_per_row..(col + 1) * blocks_per_row];
                let mut sum = 0.0f32;
                for (b_idx, block) in w_blocks.iter().enumerate() {
                    let a_slice = &act_row[b_idx * Q8_0_BLOCK_SIZE..(b_idx + 1) * Q8_0_BLOCK_SIZE];
                    let a_block = <&[f32; Q8_0_BLOCK_SIZE]>::try_from(a_slice).map_err(|_| {
                        QuantError::CorruptedBuffer("Q8_0 activation block length mismatch".into())
                    })?;
                    sum += block.dot_f32(a_block);
                }
                *out_cell = sum;
            }
        }

        let mut out_dims = act_dims[..act_dims.len() - 1].to_vec();
        out_dims.push(n);
        Ok(Tensor::from_storage(
            Shape::new(out_dims),
            TensorStorage::from_f32_vec(out),
        )?)
    }
}
