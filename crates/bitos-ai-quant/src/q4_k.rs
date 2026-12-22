//! INT4 (`Q4_K`) super-block quantization and on-the-fly quantized MatMul (T-07.4).
//!
//! Layout matches GGUF `Q4_K`: a 256-weight super-block is 144 bytes: an `f16` super-block
//! scale `d`, an `f16` super-block minimum scale `dmin`, 12 bytes packing eight 6-bit scales
//! and eight 6-bit mins, and 128 bytes of 4-bit weights (~7.11x RAM reduction).
//!
//! Each 256-weight super-block is split into eight 32-weight sub-blocks `j = 0..8`.
//! Sub-block `j` reconstructs weights as:
//!
//! ```text
//! scale_j = d * sc_j
//! min_j   = dmin * m_j
//! w[j * 32 + l]      = scale_j * (qs[j * 16 + l] & 0x0F) - min_j
//! w[j * 32 + 16 + l] = scale_j * (qs[j * 16 + l] >> 4)   - min_j   (l = 0..16)
//! ```
//!
//! Non-finite inputs (`NaN`, `+/-Inf`) are treated as `0.0` before quantization so the
//! output is always deterministic and finite. Super-block scales are clamped to the
//! maximum finite `f16` value before encoding, which keeps extreme finite inputs finite
//! after dequantization as well.

use bitos_ai_core::dtype::{f16_bits_to_f32, f32_to_f16_bits};
use bitos_ai_core::{Shape, Tensor, TensorStorage};

use crate::error::{QuantError, QuantResult};
use crate::mapped::{BlockStorage, MappedBlocks, SharedWeightBytes};

/// Number of weights per `Q4_K` super-block.
pub const Q4_K_BLOCK_SIZE: usize = 256;

const Q4_K_SUB_BLOCK_SIZE: usize = 32;
const Q4_K_SUB_BLOCKS: usize = 8;
const Q4_K_SUB_BLOCK_BYTES: usize = 16;
const Q4_K_SCALE_BYTES: usize = 12;
const F16_MAX_FINITE: f32 = 65504.0;

/// Single GGUF `Q4_K` super-block (144 bytes for 256 weights).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockQ4K {
    /// `f16` bit representation of the super-block scale `d`.
    pub d_f16: u16,
    /// `f16` bit representation of the super-block minimum scale `dmin`.
    pub dmin_f16: u16,
    /// 12 bytes packing 6-bit scales and mins for the eight 32-weight sub-blocks.
    pub scales: [u8; Q4_K_SCALE_BYTES],
    /// 128 bytes of 4-bit quantized weights. For sub-block `j`, byte `j * 16 + l`
    /// stores weight `j * 32 + l` in its low nibble and weight `j * 32 + 16 + l` in
    /// its high nibble.
    pub qs: [u8; Q4_K_BLOCK_SIZE / 2],
}

impl BlockQ4K {
    /// Exact serialized byte size of one `Q4_K` super-block.
    pub const BYTE_SIZE: usize = 2 + 2 + Q4_K_SCALE_BYTES + Q4_K_BLOCK_SIZE / 2;

    /// Quantize a 256-element `f32` slice into a `Q4_K` super-block.
    ///
    /// Each 32-value sub-block is fitted with an affine range `[min, max]` mapped onto
    /// `q in 0..=15`. The per-sub-block step and offset are then normalized by the
    /// super-block `d` and `dmin` and packed as 6-bit values. Non-finite inputs are
    /// treated as `0.0`.
    #[must_use]
    pub fn quantize_block(vals: &[f32; Q4_K_BLOCK_SIZE]) -> Self {
        let mut raw_scale = [0.0f64; Q4_K_SUB_BLOCKS];
        let mut raw_min = [0.0f64; Q4_K_SUB_BLOCKS];

        for j in 0..Q4_K_SUB_BLOCKS {
            let start = j * Q4_K_SUB_BLOCK_SIZE;
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for &v in &vals[start..start + Q4_K_SUB_BLOCK_SIZE] {
                let x = sanitize_f32(v);
                lo = lo.min(x);
                hi = hi.max(x);
            }
            let min_shift = (-lo).max(0.0);
            let span = hi + min_shift;
            raw_scale[j] = if span.is_finite() && span > 0.0 {
                span / 15.0
            } else {
                0.0
            };
            raw_min[j] = if min_shift.is_finite() && min_shift > 0.0 {
                min_shift
            } else {
                0.0
            };
        }

        let max_scale = raw_scale.iter().copied().fold(0.0f64, f64::max);
        let max_min = raw_min.iter().copied().fold(0.0f64, f64::max);
        let d_raw = if max_scale > 0.0 {
            max_scale / 63.0
        } else {
            0.0
        };
        let dmin_raw = if max_min > 0.0 { max_min / 63.0 } else { 0.0 };
        let (d_f16, d) = encode_f16_nonnegative(d_raw);
        let (dmin_f16, dmin) = encode_f16_nonnegative(dmin_raw);

        let mut scales_6bit = [0u8; Q4_K_SUB_BLOCKS];
        let mut mins_6bit = [0u8; Q4_K_SUB_BLOCKS];
        for j in 0..Q4_K_SUB_BLOCKS {
            if d > 0.0 {
                scales_6bit[j] = round_to_6bit(raw_scale[j] / f64::from(d));
            }
            if dmin > 0.0 {
                mins_6bit[j] = round_to_6bit(raw_min[j] / f64::from(dmin));
            }
        }

        let mut quants = [0u8; Q4_K_BLOCK_SIZE];
        for j in 0..Q4_K_SUB_BLOCKS {
            let step = f64::from(d) * f64::from(scales_6bit[j]);
            let shift = f64::from(dmin) * f64::from(mins_6bit[j]);
            if step > 0.0 {
                let base = j * Q4_K_SUB_BLOCK_SIZE;
                for offset in 0..Q4_K_SUB_BLOCK_SIZE {
                    let x = sanitize_f32(vals[base + offset]);
                    let ratio = ((x + shift) / step).round();
                    quants[base + offset] = if ratio.is_nan() {
                        0
                    } else {
                        ratio.clamp(0.0, 15.0) as u8
                    };
                }
            }
        }

        let mut qs = [0u8; Q4_K_BLOCK_SIZE / 2];
        for j in 0..Q4_K_SUB_BLOCKS {
            let sub_base = j * Q4_K_SUB_BLOCK_SIZE;
            let packed_base = j * Q4_K_SUB_BLOCK_BYTES;
            for l in 0..Q4_K_SUB_BLOCK_BYTES {
                let q_lo = quants[sub_base + l] & 0x0F;
                let q_hi = quants[sub_base + Q4_K_SUB_BLOCK_BYTES + l] & 0x0F;
                qs[packed_base + l] = q_lo | (q_hi << 4);
            }
        }

        Self {
            d_f16,
            dmin_f16,
            scales: pack_scales_mins(scales_6bit, mins_6bit),
            qs,
        }
    }

    /// Dequantize this super-block to 256 `f32` weights using the `Q4_K` formula.
    #[must_use]
    pub fn dequantize_block(&self) -> [f32; Q4_K_BLOCK_SIZE] {
        let d = f16_bits_to_f32(self.d_f16);
        let dmin = f16_bits_to_f32(self.dmin_f16);
        let mut out = [0.0f32; Q4_K_BLOCK_SIZE];

        for j in 0..Q4_K_SUB_BLOCKS {
            let (sc, m) = get_scale_min_k4(j, &self.scales);
            let scale = d * f32::from(sc);
            let min = dmin * f32::from(m);
            let qs_base = j * Q4_K_SUB_BLOCK_BYTES;
            let out_base = j * Q4_K_SUB_BLOCK_SIZE;
            for l in 0..Q4_K_SUB_BLOCK_BYTES {
                let byte = self.qs[qs_base + l];
                let q_lo = f32::from(byte & 0x0F);
                let q_hi = f32::from(byte >> 4);
                out[out_base + l] = scale * q_lo - min;
                out[out_base + Q4_K_SUB_BLOCK_BYTES + l] = scale * q_hi - min;
            }
        }

        out
    }

    /// Dot product of the dequantized super-block weights with a 256-element activation slice.
    #[inline]
    #[must_use]
    pub fn dot_f32(&self, act: &[f32; Q4_K_BLOCK_SIZE]) -> f32 {
        let d = f16_bits_to_f32(self.d_f16);
        let dmin = f16_bits_to_f32(self.dmin_f16);
        let mut acc = 0.0f32;

        for j in 0..Q4_K_SUB_BLOCKS {
            let (sc, m) = get_scale_min_k4(j, &self.scales);
            let scale = d * f32::from(sc);
            let min = dmin * f32::from(m);
            let qs_base = j * Q4_K_SUB_BLOCK_BYTES;
            let act_base = j * Q4_K_SUB_BLOCK_SIZE;
            for l in 0..Q4_K_SUB_BLOCK_BYTES {
                let byte = self.qs[qs_base + l];
                let q_lo = f32::from(byte & 0x0F);
                let q_hi = f32::from(byte >> 4);
                acc += (scale * q_lo - min) * act[act_base + l];
                acc += (scale * q_hi - min) * act[act_base + Q4_K_SUB_BLOCK_BYTES + l];
            }
        }

        acc
    }
}

/// Tensor quantized in `Q4_K` super-blocks along its contiguous inner dimension.
#[derive(Debug, Clone)]
pub struct Q4KTensor {
    shape: Shape,
    blocks: BlockStorage<BlockQ4K>,
}

impl Q4KTensor {
    /// Quantize a CPU `F32` tensor whose last dimension is divisible by 256.
    pub fn quantize(tensor: &Tensor) -> QuantResult<Self> {
        let dims = tensor.dims();
        let last_dim = dims.last().copied().unwrap_or(0);
        if last_dim == 0 || !last_dim.is_multiple_of(Q4_K_BLOCK_SIZE) {
            return Err(QuantError::InvalidBlockAlignment {
                len: last_dim,
                block_size: Q4_K_BLOCK_SIZE,
            });
        }
        let data = tensor.to_vec_f32()?;
        let num_blocks = data.len() / Q4_K_BLOCK_SIZE;
        let mut blocks = Vec::with_capacity(num_blocks);

        for chunk in data.as_chunks::<Q4_K_BLOCK_SIZE>().0 {
            blocks.push(BlockQ4K::quantize_block(chunk));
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
        self.blocks.len() * BlockQ4K::BYTE_SIZE
    }

    /// Borrow the underlying `Q4_K` super-block sequence.
    #[must_use]
    pub fn blocks(&self) -> &[BlockQ4K] {
        self.blocks.as_slice()
    }

    /// Reconstruct a [`Q4KTensor`] from a validated shape and super-block sequence.
    pub fn from_blocks(shape: Shape, blocks: Vec<BlockQ4K>) -> QuantResult<Self> {
        let dims = shape.dims();
        let last_dim = dims.last().copied().unwrap_or(0);
        if last_dim == 0 || !last_dim.is_multiple_of(Q4_K_BLOCK_SIZE) {
            return Err(QuantError::InvalidBlockAlignment {
                len: last_dim,
                block_size: Q4_K_BLOCK_SIZE,
            });
        }
        let expected_blocks = shape.numel()? / Q4_K_BLOCK_SIZE;
        if blocks.len() != expected_blocks {
            return Err(QuantError::CorruptedBuffer(format!(
                "Q4_K block count {} does not match shape {:?} ({expected_blocks} blocks)",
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
        if last_dim == 0 || !last_dim.is_multiple_of(Q4_K_BLOCK_SIZE) {
            return Err(QuantError::InvalidBlockAlignment {
                len: last_dim,
                block_size: Q4_K_BLOCK_SIZE,
            });
        }
        let expected_blocks = shape.numel()? / Q4_K_BLOCK_SIZE;
        let mapped = MappedBlocks::<BlockQ4K>::new(backing, byte_offset, expected_blocks)?;
        Ok(Self {
            shape,
            blocks: BlockStorage::Mapped(mapped),
        })
    }

    /// Dequantize back to a CPU `F32` [`Tensor`].
    pub fn dequantize(&self) -> QuantResult<Tensor> {
        let mut out = Vec::with_capacity(self.blocks.len() * Q4_K_BLOCK_SIZE);
        for block in self.blocks.as_slice() {
            out.extend_from_slice(&block.dequantize_block());
        }
        Ok(Tensor::from_storage(
            self.shape.clone(),
            TensorStorage::from_f32_vec(out),
        )?)
    }

    /// On-the-fly quantized linear projection: `activations [..., K] @ self^T [K, N] -> [..., N]`.
    ///
    /// Expects `self` to be a 2-D quantized weight matrix `[N, K]` with `K` divisible by
    /// 256 and `activations` of rank >= 2 with last dimension `K`.
    pub fn matmul_f32(&self, activations: &Tensor) -> QuantResult<Tensor> {
        if self.shape.rank() != 2 {
            return Err(QuantError::CorruptedBuffer(format!(
                "Q4_K matmul_f32 requires 2-D weight matrix [N, K], got {:?}",
                self.shape.dims()
            )));
        }
        let n = self.shape.dims()[0];
        let k = self.shape.dims()[1];
        let act_dims = activations.dims();
        if act_dims.len() < 2 || act_dims[act_dims.len() - 1] != k {
            return Err(QuantError::CorruptedBuffer(format!(
                "Q4_K matmul_f32 activation shape {act_dims:?} incompatible with weight [{n}, {k}]"
            )));
        }

        let rows: usize = act_dims[..act_dims.len() - 1].iter().product();
        let blocks_per_row = k / Q4_K_BLOCK_SIZE;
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
                    let a_slice = &act_row[b_idx * Q4_K_BLOCK_SIZE..(b_idx + 1) * Q4_K_BLOCK_SIZE];
                    let a: &[f32; Q4_K_BLOCK_SIZE] = a_slice.try_into().map_err(|_| {
                        QuantError::CorruptedBuffer("Q4_K activation slice mismatch".into())
                    })?;
                    sum += block.dot_f32(a);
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

/// Unpack the 6-bit scale and min for sub-block `j` from the 12 GGUF scale bytes.
#[inline]
fn get_scale_min_k4(j: usize, scales: &[u8; Q4_K_SCALE_BYTES]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let d = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (d, m)
    }
}

/// Pack eight 6-bit scales and eight 6-bit mins into the 12 GGUF scale bytes.
///
/// This is the exact inverse of [`get_scale_min_k4`].
fn pack_scales_mins(
    scales: [u8; Q4_K_SUB_BLOCKS],
    mins: [u8; Q4_K_SUB_BLOCKS],
) -> [u8; Q4_K_SCALE_BYTES] {
    let mut packed = [0u8; Q4_K_SCALE_BYTES];
    for j in 0..4 {
        let s_j = scales[j] & 0x3F;
        let s_j4 = scales[j + 4] & 0x3F;
        let m_j = mins[j] & 0x3F;
        let m_j4 = mins[j + 4] & 0x3F;
        packed[j] = s_j | ((s_j4 >> 4) << 6);
        packed[j + 4] = m_j | ((m_j4 >> 4) << 6);
        packed[j + 8] = (s_j4 & 0x0F) | ((m_j4 & 0x0F) << 4);
    }
    packed
}

#[inline]
fn sanitize_f32(value: f32) -> f64 {
    if value.is_finite() {
        f64::from(value)
    } else {
        0.0
    }
}

#[inline]
fn round_to_6bit(value: f64) -> u8 {
    if value.is_finite() {
        value.round().clamp(0.0, 63.0) as u8
    } else {
        0
    }
}

/// Encode a non-negative scale to `f16`, clamping to the maximum finite `f16` value.
/// Returns the encoded bits and the finite decoded value actually used by the encoder.
fn encode_f16_nonnegative(value: f64) -> (u16, f32) {
    let clamped = if value.is_finite() && value > 0.0 {
        value.min(f64::from(F16_MAX_FINITE)) as f32
    } else {
        0.0
    };
    let bits = f32_to_f16_bits(clamped);
    let decoded = f16_bits_to_f32(bits);
    if decoded.is_finite() && decoded >= 0.0 {
        (bits, decoded)
    } else {
        (0, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use bitos_ai_core::{DType, Device, Shape, Tensor};

    use super::*;

    fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = f64::from(x);
            let yf = f64::from(y);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        (dot / (na.sqrt() * nb.sqrt())) as f32
    }

    fn max_abs_error(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn scale_packing_roundtrips_all_6bit_values_including_high_bits() {
        let base_scales = [42u8; Q4_K_SUB_BLOCKS];
        let base_mins = [21u8; Q4_K_SUB_BLOCKS];
        for j in 0..Q4_K_SUB_BLOCKS {
            for sc in 0..64u8 {
                for m in 0..64u8 {
                    let mut scales = base_scales;
                    let mut mins = base_mins;
                    scales[j] = sc;
                    mins[j] = m;
                    let packed = pack_scales_mins(scales, mins);
                    for k in 0..Q4_K_SUB_BLOCKS {
                        assert_eq!(
                            get_scale_min_k4(k, &packed),
                            (scales[k], mins[k]),
                            "mismatch for j={j} sc={sc} m={m} k={k}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn handcrafted_block_dequantizes_to_expected_weights() {
        let expected_pairs = [
            (1u8, 0u8),
            (2, 1),
            (31, 15),
            (63, 63),
            (7, 9),
            (40, 33),
            (16, 48),
            (62, 5),
        ];
        let mut scales = [0u8; Q4_K_SUB_BLOCKS];
        let mut mins = [0u8; Q4_K_SUB_BLOCKS];
        for (j, &(sc, m)) in expected_pairs.iter().enumerate() {
            scales[j] = sc;
            mins[j] = m;
        }
        let packed = pack_scales_mins(scales, mins);
        for (j, &(sc, m)) in expected_pairs.iter().enumerate() {
            assert_eq!(get_scale_min_k4(j, &packed), (sc, m));
        }

        let mut qs = [0u8; Q4_K_BLOCK_SIZE / 2];
        for j in 0..Q4_K_SUB_BLOCKS {
            for l in 0..Q4_K_SUB_BLOCK_BYTES {
                let q_lo = (j * 3 + l) % 16;
                let q_hi = (j * 5 + l * 7 + 1) % 16;
                qs[j * Q4_K_SUB_BLOCK_BYTES + l] = (q_lo as u8) | ((q_hi as u8) << 4);
            }
        }

        let f16_one = f32_to_f16_bits(1.0);
        let block = BlockQ4K {
            d_f16: f16_one,
            dmin_f16: f16_one,
            scales: packed,
            qs,
        };
        let deq = block.dequantize_block();

        for j in 0..Q4_K_SUB_BLOCKS {
            let (sc, m) = expected_pairs[j];
            let scale = f32::from(sc);
            let min = f32::from(m);
            for l in 0..Q4_K_SUB_BLOCK_BYTES {
                let q_lo = ((j * 3 + l) % 16) as f32;
                let q_hi = ((j * 5 + l * 7 + 1) % 16) as f32;
                let expect_lo = scale * q_lo - min;
                let expect_hi = scale * q_hi - min;
                assert!(
                    (deq[j * Q4_K_SUB_BLOCK_SIZE + l] - expect_lo).abs() < 1e-6,
                    "low nibble mismatch j={j} l={l}"
                );
                assert!(
                    (deq[j * Q4_K_SUB_BLOCK_SIZE + Q4_K_SUB_BLOCK_BYTES + l] - expect_hi).abs()
                        < 1e-6,
                    "high nibble mismatch j={j} l={l}"
                );
            }
        }
    }

    #[test]
    fn roundtrip_accuracy_on_seeded_random_tensors() {
        for (dims, seed) in [(vec![256usize], 1u64), (vec![4, 256], 2), (vec![3, 512], 3)] {
            let tensor = Tensor::randn(dims.clone(), seed, DType::F32, Device::Cpu).unwrap();
            let q = Q4KTensor::quantize(&tensor).unwrap();
            assert_eq!(q.shape().dims(), dims.as_slice());
            assert_eq!(q.blocks().len(), tensor.numel() / Q4_K_BLOCK_SIZE);
            assert_eq!(q.byte_len(), q.blocks().len() * BlockQ4K::BYTE_SIZE);

            let deq = q.dequantize().unwrap();
            assert_eq!(deq.dims(), dims.as_slice());
            let original = tensor.as_f32_slice().unwrap();
            let reconstructed = deq.as_f32_slice().unwrap();
            let sim = cosine_similarity(original, reconstructed);
            let err = max_abs_error(original, reconstructed);
            assert!(sim > 0.99, "Q4_K cosine {sim} too low for {dims:?}");
            assert!(err < 0.35, "Q4_K max error {err} too high for {dims:?}");
        }
    }

    #[test]
    fn zero_positive_and_extreme_blocks_stay_finite() {
        let zero = [0.0f32; Q4_K_BLOCK_SIZE];
        let block = BlockQ4K::quantize_block(&zero);
        assert_eq!(block.d_f16, 0);
        assert_eq!(block.dmin_f16, 0);
        assert_eq!(block.scales, [0u8; Q4_K_SCALE_BYTES]);
        assert_eq!(block.qs, [0u8; Q4_K_BLOCK_SIZE / 2]);
        assert!(block.dequantize_block().iter().all(|&v| v == 0.0));

        let mut positive = [0.0f32; Q4_K_BLOCK_SIZE];
        for (i, slot) in positive.iter_mut().enumerate() {
            *slot = 0.25 + (i % 37) as f32 * 0.125;
        }
        let pos_block = BlockQ4K::quantize_block(&positive);
        let pos_deq = pos_block.dequantize_block();
        assert!(pos_deq.iter().all(|v| v.is_finite()));
        let sim = cosine_similarity(&positive, &pos_deq);
        assert!(sim > 0.98, "all-positive Q4_K cosine {sim} too low");
        assert!(max_abs_error(&positive, &pos_deq) < 0.2);

        let mut non_finite = [f32::NAN; Q4_K_BLOCK_SIZE];
        non_finite[1] = f32::INFINITY;
        non_finite[2] = f32::NEG_INFINITY;
        let nf_block = BlockQ4K::quantize_block(&non_finite);
        assert_eq!(nf_block, block);
        assert!(nf_block.dequantize_block().iter().all(|&v| v == 0.0));

        let mut extreme = [0.0f32; Q4_K_BLOCK_SIZE];
        for (i, slot) in extreme.iter_mut().enumerate() {
            *slot = if i % 2 == 0 {
                f32::MAX * (i as f32 / 256.0 + 0.5)
            } else {
                f32::MIN * (i as f32 / 256.0 + 0.5)
            };
        }
        extreme[7] = f32::NAN;
        extreme[9] = f32::INFINITY;
        let extreme_block = BlockQ4K::quantize_block(&extreme);
        assert!(f16_bits_to_f32(extreme_block.d_f16).is_finite());
        assert!(f16_bits_to_f32(extreme_block.dmin_f16).is_finite());
        let extreme_deq = extreme_block.dequantize_block();
        assert!(extreme_deq.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn dot_f32_matches_dequantized_dot_product() {
        let weight = Tensor::randn([256], 11, DType::F32, Device::Cpu).unwrap();
        let act = Tensor::randn([256], 12, DType::F32, Device::Cpu).unwrap();
        let q = Q4KTensor::quantize(&weight).unwrap();
        let block = q.blocks()[0];
        let deq = block.dequantize_block();
        let act_arr: &[f32; Q4_K_BLOCK_SIZE] = act.as_f32_slice().unwrap().try_into().unwrap();
        let expected: f32 = deq.iter().zip(act_arr.iter()).map(|(&w, &a)| w * a).sum();
        let got = block.dot_f32(act_arr);
        assert!(
            (got - expected).abs() <= 1e-4,
            "dot mismatch: got {got}, expected {expected}"
        );
    }

    #[test]
    fn matmul_f32_matches_naive_dequantized_matmul() {
        let weight = Tensor::randn([3, 512], 21, DType::F32, Device::Cpu).unwrap();
        let act = Tensor::randn([2, 4, 512], 22, DType::F32, Device::Cpu).unwrap();
        let q = Q4KTensor::quantize(&weight).unwrap();
        let deq = q.dequantize().unwrap();
        let reference = act.matmul(&deq.transpose(0, 1).unwrap()).unwrap();
        let got = q.matmul_f32(&act).unwrap();
        assert_eq!(got.dims(), &[2, 4, 3]);
        let err = max_abs_error(
            got.as_f32_slice().unwrap(),
            reference.as_f32_slice().unwrap(),
        );
        assert!(err < 1e-3, "matmul mismatch {err}");
    }

    #[test]
    fn validation_and_alignment_errors() {
        let misaligned_128 = Tensor::zeros([4, 128], DType::F32, Device::Cpu).unwrap();
        assert!(matches!(
            Q4KTensor::quantize(&misaligned_128),
            Err(QuantError::InvalidBlockAlignment {
                len: 128,
                block_size: 256
            })
        ));
        let misaligned_255 = Tensor::zeros([255], DType::F32, Device::Cpu).unwrap();
        assert!(matches!(
            Q4KTensor::quantize(&misaligned_255),
            Err(QuantError::InvalidBlockAlignment {
                len: 255,
                block_size: 256
            })
        ));

        let zero_block = BlockQ4K::quantize_block(&[0.0f32; Q4_K_BLOCK_SIZE]);
        let wrong_count = Q4KTensor::from_blocks(Shape::new(vec![512]), vec![zero_block]);
        assert!(matches!(wrong_count, Err(QuantError::CorruptedBuffer(_))));

        let misaligned_from_blocks =
            Q4KTensor::from_blocks(Shape::new(vec![4, 128]), vec![zero_block]);
        assert!(matches!(
            misaligned_from_blocks,
            Err(QuantError::InvalidBlockAlignment {
                len: 128,
                block_size: 256
            })
        ));

        let weights = Tensor::randn([4, 256], 31, DType::F32, Device::Cpu).unwrap();
        let q = Q4KTensor::quantize(&weights).unwrap();
        let act_bad_k = Tensor::zeros([2, 128], DType::F32, Device::Cpu).unwrap();
        assert!(matches!(
            q.matmul_f32(&act_bad_k),
            Err(QuantError::CorruptedBuffer(_))
        ));
        let act_rank1 = Tensor::zeros([256], DType::F32, Device::Cpu).unwrap();
        assert!(matches!(
            q.matmul_f32(&act_rank1),
            Err(QuantError::CorruptedBuffer(_))
        ));

        let weights_3d = Tensor::randn([2, 2, 256], 32, DType::F32, Device::Cpu).unwrap();
        let q3 = Q4KTensor::quantize(&weights_3d).unwrap();
        let act_ok = Tensor::zeros([2, 256], DType::F32, Device::Cpu).unwrap();
        assert!(matches!(
            q3.matmul_f32(&act_ok),
            Err(QuantError::CorruptedBuffer(_))
        ));
    }
}
