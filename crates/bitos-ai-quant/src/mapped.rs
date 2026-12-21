//! Shared zero-copy block views for quantized tensors (T-13.2).

use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use crate::error::{QuantError, QuantResult};

/// Shared immutable byte backing used for zero-copy mapped weights.
pub type SharedWeightBytes = Arc<dyn AsRef<[u8]> + Send + Sync>;

mod sealed {
    pub trait Sealed {}
}

/// Marker for packed quantization block types whose every bit pattern is valid.
///
/// This trait is sealed; only the crate's `#[repr(C)]` plain-integer block structs
/// implement it, so casting arbitrary bytes to `B` in [`MappedBlocks::as_slice`] is
/// sound (no invalid values, no uninitialized padding).
pub trait MappedBlock: Copy + sealed::Sealed {}

#[cfg(feature = "q8")]
impl sealed::Sealed for crate::q8_0::BlockQ8_0 {}
#[cfg(feature = "q8")]
impl MappedBlock for crate::q8_0::BlockQ8_0 {}
#[cfg(feature = "q4")]
impl sealed::Sealed for crate::q4_0::BlockQ4_0 {}
#[cfg(feature = "q4")]
impl MappedBlock for crate::q4_0::BlockQ4_0 {}
#[cfg(feature = "q4")]
impl sealed::Sealed for crate::q4_k::BlockQ4K {}
#[cfg(feature = "q4")]
impl MappedBlock for crate::q4_k::BlockQ4K {}

/// Validated read-only view over a slice of packed quantization blocks.
#[derive(Clone)]
pub struct MappedBlocks<B: MappedBlock> {
    backing: SharedWeightBytes,
    byte_offset: usize,
    len: usize,
    _marker: PhantomData<B>,
}

impl<B: MappedBlock> fmt::Debug for MappedBlocks<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MappedBlocks")
            .field("byte_offset", &self.byte_offset)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl<B: MappedBlock> MappedBlocks<B> {
    /// Validate little-endian layout, alignment, and bounds for `len` blocks.
    pub fn new(backing: SharedWeightBytes, byte_offset: usize, len: usize) -> QuantResult<Self> {
        if !cfg!(target_endian = "little") {
            return Err(QuantError::CorruptedBuffer(
                "mapped quantized blocks require a little-endian target".into(),
            ));
        }
        let byte_len = len.checked_mul(std::mem::size_of::<B>()).ok_or_else(|| {
            QuantError::CorruptedBuffer("mapped block byte length overflow".into())
        })?;
        let end = byte_offset.checked_add(byte_len).ok_or_else(|| {
            QuantError::CorruptedBuffer("mapped block byte range overflow".into())
        })?;
        let raw: &[u8] = AsRef::<[u8]>::as_ref(backing.as_ref());
        if end > raw.len() {
            return Err(QuantError::CorruptedBuffer(format!(
                "mapped block range {byte_offset}..{end} exceeds backing length {}",
                raw.len()
            )));
        }
        let ptr = raw[byte_offset..].as_ptr();
        if ptr.align_offset(std::mem::align_of::<B>()) != 0 {
            return Err(QuantError::CorruptedBuffer(format!(
                "mapped block byte offset {byte_offset} is not aligned to {}",
                std::mem::align_of::<B>()
            )));
        }
        Ok(Self {
            backing,
            byte_offset,
            len,
            _marker: PhantomData,
        })
    }

    /// Number of blocks in the view.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when the view contains no blocks.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Byte range within the backing buffer.
    #[must_use]
    pub const fn byte_range(&self) -> (usize, usize) {
        (
            self.byte_offset,
            self.byte_offset + self.len * std::mem::size_of::<B>(),
        )
    }

    /// Borrow the validated contiguous block slice without copying.
    #[must_use]
    pub fn as_slice(&self) -> &[B] {
        let raw: &[u8] = AsRef::<[u8]>::as_ref(self.backing.as_ref());
        let (start, end) = self.byte_range();
        let slice = &raw[start..end];
        // SAFETY: `new` validated that `start` is aligned for `B` and that
        // `end - start == len * size_of::<B>()`. All supported block types are
        // `#[repr(C)]` plain-integer structs for which every bit pattern is valid,
        // and the backing bytes are immutable for the lifetime of the held `Arc`.
        #[allow(unsafe_code)]
        unsafe {
            std::slice::from_raw_parts(slice.as_ptr().cast::<B>(), self.len)
        }
    }
}

/// Storage for packed quantization blocks: either an owned buffer or a mapped view.
#[derive(Debug, Clone)]
pub enum BlockStorage<B: MappedBlock> {
    Owned(Vec<B>),
    Mapped(MappedBlocks<B>),
}

impl<B: MappedBlock> BlockStorage<B> {
    /// Construct from an owned block vector.
    #[must_use]
    pub fn from_vec(blocks: Vec<B>) -> Self {
        Self::Owned(blocks)
    }

    /// Borrow the contiguous block sequence.
    #[must_use]
    pub fn as_slice(&self) -> &[B] {
        match self {
            Self::Owned(blocks) => blocks,
            Self::Mapped(mapped) => mapped.as_slice(),
        }
    }

    /// Number of stored blocks.
    #[must_use]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// Returns `true` when no blocks are present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` when backed by mapped shared bytes.
    #[must_use]
    pub const fn is_mapped(&self) -> bool {
        matches!(self, Self::Mapped(_))
    }
}

#[cfg(all(test, feature = "q8"))]
mod tests {
    use super::*;
    use crate::{BlockQ8_0, Q8_0_BLOCK_SIZE, Q8_0Tensor, QuantFormat, QuantizedTensor};
    use bitos_ai_core::{Shape, Tensor};

    #[test]
    fn mapped_q8_0_blocks_point_into_backing_and_match_owned_matmul() {
        let weight = Tensor::randn(
            [64, 64],
            9,
            bitos_ai_core::DType::F32,
            bitos_ai_core::Device::Cpu,
        )
        .unwrap();
        let owned = Q8_0Tensor::quantize(&weight).unwrap();
        let bytes: Vec<u8> = owned
            .blocks()
            .iter()
            .flat_map(|block| {
                let mut chunk = Vec::with_capacity(BlockQ8_0::BYTE_SIZE);
                chunk.extend_from_slice(&block.scale_f16.to_le_bytes());
                chunk.extend_from_slice(&block.quants.map(i8::cast_unsigned));
                chunk
            })
            .collect();
        let base = bytes.as_ptr() as usize;
        let backing: SharedWeightBytes = Arc::new(bytes);
        let mapped = Q8_0Tensor::from_mapped(Shape::new(vec![64, 64]), backing, 0).unwrap();
        assert!(mapped.is_mapped());
        assert_eq!(mapped.blocks(), owned.blocks());
        let ptr = mapped.blocks().as_ptr() as usize;
        assert_eq!(ptr, base, "quantized blocks must be viewed in place");
        let act = Tensor::randn(
            [2, 64],
            3,
            bitos_ai_core::DType::F32,
            bitos_ai_core::Device::Cpu,
        )
        .unwrap();
        assert_eq!(
            mapped.matmul_f32(&act).unwrap().as_f32_slice().unwrap(),
            owned.matmul_f32(&act).unwrap().as_f32_slice().unwrap()
        );
        let unaligned: SharedWeightBytes = Arc::new(vec![0u8; owned.byte_len() + 1]);
        assert!(Q8_0Tensor::from_mapped(Shape::new(vec![64, 64]), unaligned, 1).is_err());
        let _ = (
            QuantFormat::Q8_0,
            QuantizedTensor::F32(act),
            Q8_0_BLOCK_SIZE,
        );
    }
}
