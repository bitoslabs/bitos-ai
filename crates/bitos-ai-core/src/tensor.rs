//! N-dimensional `Tensor` handle separating view metadata from backend-owned `TensorStorage`.

use std::sync::Arc;

use crate::dtype::{DType, Device};
use crate::error::{CoreError, CoreResult};
use crate::shape::{Shape, Strides};
use crate::storage::TensorStorage;

/// N-dimensional tensor backed by shared [`TensorStorage`].
///
/// Cloning a `Tensor` is `O(1)` for storage (increments an `Arc` refcount) so
/// view operations (`reshape`, `transpose`, `slice`) remain zero-copy.
#[derive(Debug, Clone)]
pub struct Tensor {
    shape: Shape,
    strides: Strides,
    offset: usize,
    storage: Arc<TensorStorage>,
}

impl Tensor {
    /// Construct a contiguous tensor from a [`Shape`] and owned [`TensorStorage`].
    pub fn from_storage(shape: impl Into<Shape>, storage: TensorStorage) -> CoreResult<Self> {
        let shape = shape.into();
        let expected = shape.numel()?;
        let actual = storage.len();
        if expected != actual {
            return Err(CoreError::DataLengthMismatch { expected, actual });
        }
        let strides = shape.contiguous_strides()?;
        Ok(Self {
            shape,
            strides,
            offset: 0,
            storage: Arc::new(storage),
        })
    }

    /// Construct a zero-initialized CPU tensor.
    ///
    /// For non-CPU devices, allocate via [`crate::Backend::allocate`].
    pub fn zeros(shape: impl Into<Shape>, dtype: DType, device: Device) -> CoreResult<Self> {
        if !device.is_cpu() {
            return Err(CoreError::DeviceMismatch {
                expected: Device::Cpu,
                actual: device,
            });
        }
        let shape = shape.into();
        let len = shape.numel()?;
        let storage = TensorStorage::zeros_cpu(len, dtype);
        Self::from_storage(shape, storage)
    }

    /// Construct a CPU `f32` tensor from a borrowed slice.
    pub fn from_slice_f32(data: &[f32], shape: impl Into<Shape>) -> CoreResult<Self> {
        let shape = shape.into();
        let expected = shape.numel()?;
        if data.len() != expected {
            return Err(CoreError::DataLengthMismatch {
                expected,
                actual: data.len(),
            });
        }
        Self::from_storage(shape, TensorStorage::from_f32_vec(data.to_vec()))
    }

    /// Tensor shape metadata.
    #[must_use]
    pub const fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Tensor dimension sizes.
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        self.shape.dims()
    }

    /// Tensor stride metadata.
    #[must_use]
    pub const fn strides(&self) -> &Strides {
        &self.strides
    }

    /// Starting element offset within the backing [`TensorStorage`].
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Number of dimensions (rank).
    #[must_use]
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    /// Total number of elements in this tensor view.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.shape.dims().iter().product()
    }

    /// Scalar data type of tensor elements.
    #[must_use]
    pub fn dtype(&self) -> DType {
        self.storage.dtype()
    }

    /// Compute device on which the backing storage resides.
    #[must_use]
    pub fn device(&self) -> Device {
        self.storage.device()
    }

    /// Returns `true` if this tensor view is row-major contiguous.
    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        self.strides.is_contiguous(&self.shape)
    }

    /// Borrow the underlying shared [`TensorStorage`].
    #[must_use]
    pub fn storage(&self) -> &TensorStorage {
        &self.storage
    }

    /// Borrow a contiguous CPU `f32` slice for this tensor view.
    pub fn as_f32_slice(&self) -> CoreResult<&[f32]> {
        if !self.is_contiguous() {
            return Err(CoreError::NonContiguousTensor { op: "as_f32_slice" });
        }
        let full = self.storage.as_f32_slice()?;
        let len = self.shape.numel()?;
        let end = self.offset.checked_add(len).ok_or(CoreError::Overflow {
            context: "tensor slice end offset",
        })?;
        full.get(self.offset..end)
            .ok_or(CoreError::DataLengthMismatch {
                expected: end,
                actual: full.len(),
            })
    }

    /// Copy tensor elements into a flat contiguous `Vec<f32>` (CPU `F32` only).
    pub fn to_vec_f32(&self) -> CoreResult<Vec<f32>> {
        if self.is_contiguous() {
            return Ok(self.as_f32_slice()?.to_vec());
        }
        let full = self.storage.as_f32_slice()?;
        let len = self.shape.numel()?;
        let mut out = Vec::with_capacity(len);
        let rank = self.rank();
        let mut coords = vec![0usize; rank];

        for _ in 0..len {
            let rel = self.strides.flat_offset(&coords, &self.shape)?;
            let idx = self.offset.checked_add(rel).ok_or(CoreError::Overflow {
                context: "strided tensor element index",
            })?;
            let &val = full.get(idx).ok_or(CoreError::IndexOutOfBounds {
                index: idx,
                len: full.len(),
            })?;
            out.push(val);

            for axis in (0..rank).rev() {
                coords[axis] += 1;
                if coords[axis] < self.shape.dims()[axis] {
                    break;
                }
                coords[axis] = 0;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_slice_and_zeros_validate_invariants() {
        let t = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2]).unwrap();
        assert_eq!(t.dims(), &[2, 2]);
        assert_eq!(t.numel(), 4);
        assert_eq!(t.dtype(), DType::F32);
        assert_eq!(t.device(), Device::Cpu);
        assert!(t.is_contiguous());
        assert_eq!(t.as_f32_slice().unwrap(), &[1.0, 2.0, 3.0, 4.0]);

        let mismatch = Tensor::from_slice_f32(&[1.0, 2.0], [2, 2]);
        assert!(matches!(
            mismatch,
            Err(CoreError::DataLengthMismatch {
                expected: 4,
                actual: 2
            })
        ));
    }

    #[test]
    fn zeros_rejects_non_cpu_direct_allocation() {
        let err = Tensor::zeros([2, 2], DType::F32, Device::Cuda { index: 0 }).unwrap_err();
        assert!(matches!(
            err,
            CoreError::DeviceMismatch {
                expected: Device::Cpu,
                actual: Device::Cuda { index: 0 }
            }
        ));
    }
}
