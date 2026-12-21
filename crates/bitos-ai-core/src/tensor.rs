//! N-dimensional `Tensor` handle separating view metadata from backend-owned `TensorStorage`.

use std::ops::Range;
use std::sync::Arc;

use crate::dtype::{DType, Device};
use crate::error::{CoreError, CoreResult};
use crate::shape::{Shape, Strides};
use crate::storage::TensorStorage;

/// N-dimensional tensor backed by shared [`TensorStorage`].
///
/// Cloning a `Tensor` is `O(1)` for storage (increments an `Arc` refcount) so
/// view operations (`reshape`, `transpose`, `permute`, `slice`, `narrow`) remain zero-copy.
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
        Self::ensure_cpu_device(device)?;
        let shape = shape.into();
        let len = shape.numel()?;
        Self::from_storage(shape, TensorStorage::zeros_cpu(len, dtype))
    }

    /// Construct a one-initialized CPU tensor.
    pub fn ones(shape: impl Into<Shape>, dtype: DType, device: Device) -> CoreResult<Self> {
        Self::ensure_cpu_device(device)?;
        let shape = shape.into();
        let len = shape.numel()?;
        Self::from_storage(shape, TensorStorage::ones_cpu(len, dtype))
    }

    /// Construct a CPU tensor initialized from standard normal `N(0, 1)` using an explicit seed.
    pub fn randn(
        shape: impl Into<Shape>,
        seed: u64,
        dtype: DType,
        device: Device,
    ) -> CoreResult<Self> {
        Self::randn_with(shape, 0.0, 1.0, seed, dtype, device)
    }

    /// Construct a CPU tensor initialized from `N(mean, std^2)` using an explicit seed.
    pub fn randn_with(
        shape: impl Into<Shape>,
        mean: f32,
        std: f32,
        seed: u64,
        dtype: DType,
        device: Device,
    ) -> CoreResult<Self> {
        Self::ensure_cpu_device(device)?;
        let shape = shape.into();
        let len = shape.numel()?;
        Self::from_storage(shape, TensorStorage::randn_cpu(len, mean, std, seed, dtype))
    }

    /// Construct a CPU `f32` tensor from a borrowed slice.
    pub fn from_slice(data: &[f32], shape: impl Into<Shape>) -> CoreResult<Self> {
        Self::from_slice_f32(data, shape)
    }

    /// Construct a CPU `f32` tensor from a borrowed `f32` slice.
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

    /// Construct a CPU `i8` tensor from a borrowed `i8` slice.
    pub fn from_slice_i8(data: &[i8], shape: impl Into<Shape>) -> CoreResult<Self> {
        let shape = shape.into();
        let expected = shape.numel()?;
        if data.len() != expected {
            return Err(CoreError::DataLengthMismatch {
                expected,
                actual: data.len(),
            });
        }
        Self::from_storage(shape, TensorStorage::from_i8_vec(data.to_vec()))
    }

    fn ensure_cpu_device(device: Device) -> CoreResult<()> {
        if !device.is_cpu() {
            return Err(CoreError::DeviceMismatch {
                expected: Device::Cpu,
                actual: device,
            });
        }
        Ok(())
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

    /// Reshape this tensor to `new_shape` preserving element count.
    ///
    /// Zero-copy when the tensor is already contiguous; otherwise materializes a
    /// contiguous copy first.
    pub fn reshape(&self, new_shape: impl Into<Shape>) -> CoreResult<Self> {
        let new_shape = new_shape.into();
        let old_numel = self.shape.numel()?;
        let new_numel = new_shape.numel()?;
        if old_numel != new_numel {
            return Err(CoreError::InvalidShape {
                shape: new_shape.dims().to_vec(),
                reason: format!("cannot reshape tensor of {old_numel} elements into {new_numel}"),
            });
        }
        let base = if self.is_contiguous() {
            self.clone()
        } else {
            self.contiguous()?
        };
        let new_strides = new_shape.contiguous_strides()?;
        Ok(Self {
            shape: new_shape,
            strides: new_strides,
            offset: base.offset,
            storage: base.storage,
        })
    }

    /// Return a zero-copy view with axes `dim0` and `dim1` swapped.
    pub fn transpose(&self, dim0: usize, dim1: usize) -> CoreResult<Self> {
        let rank = self.rank();
        if dim0 >= rank {
            return Err(CoreError::AxisOutOfBounds { axis: dim0, rank });
        }
        if dim1 >= rank {
            return Err(CoreError::AxisOutOfBounds { axis: dim1, rank });
        }
        let mut new_dims = self.shape.dims().to_vec();
        let mut new_strides = self.strides.as_slice().to_vec();
        new_dims.swap(dim0, dim1);
        new_strides.swap(dim0, dim1);
        Ok(Self {
            shape: Shape::new(new_dims),
            strides: Strides::new(new_strides),
            offset: self.offset,
            storage: Arc::clone(&self.storage),
        })
    }

    /// Return a zero-copy view with axes reordered according to `order`.
    pub fn permute(&self, order: &[usize]) -> CoreResult<Self> {
        let rank = self.rank();
        if order.len() != rank {
            return Err(CoreError::RankMismatch {
                expected: rank,
                actual: order.len(),
            });
        }
        let mut seen = vec![false; rank];
        let mut new_dims = Vec::with_capacity(rank);
        let mut new_strides = Vec::with_capacity(rank);
        for &axis in order {
            if axis >= rank {
                return Err(CoreError::AxisOutOfBounds { axis, rank });
            }
            if seen[axis] {
                return Err(CoreError::InvalidShape {
                    shape: order.to_vec(),
                    reason: format!("duplicate axis {axis} in permute order"),
                });
            }
            seen[axis] = true;
            new_dims.push(self.shape.dims()[axis]);
            new_strides.push(self.strides.as_slice()[axis]);
        }
        Ok(Self {
            shape: Shape::new(new_dims),
            strides: Strides::new(new_strides),
            offset: self.offset,
            storage: Arc::clone(&self.storage),
        })
    }

    /// Return a zero-copy narrowed view along a single `axis` covering `start..start + len`.
    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> CoreResult<Self> {
        let rank = self.rank();
        let dim = self.shape.dim(axis)?;
        let end = start.checked_add(len).ok_or(CoreError::Overflow {
            context: "narrow range end",
        })?;
        if end > dim {
            return Err(CoreError::IndexOutOfBounds {
                index: end,
                len: dim,
            });
        }
        let step = self.strides.as_slice()[axis];
        let delta = start.checked_mul(step).ok_or(CoreError::Overflow {
            context: "narrow offset step",
        })?;
        let new_offset = self.offset.checked_add(delta).ok_or(CoreError::Overflow {
            context: "narrow base offset",
        })?;
        let mut new_dims = self.shape.dims().to_vec();
        new_dims[axis] = len;
        debug_assert_eq!(new_dims.len(), rank);
        Ok(Self {
            shape: Shape::new(new_dims),
            strides: self.strides.clone(),
            offset: new_offset,
            storage: Arc::clone(&self.storage),
        })
    }

    /// Return a zero-copy sliced view with one `Range<usize>` per axis.
    pub fn slice(&self, ranges: &[Range<usize>]) -> CoreResult<Self> {
        let rank = self.rank();
        if ranges.len() != rank {
            return Err(CoreError::RankMismatch {
                expected: rank,
                actual: ranges.len(),
            });
        }
        let mut new_dims = Vec::with_capacity(rank);
        let mut new_offset = self.offset;

        for (axis, range) in ranges.iter().enumerate() {
            let dim = self.shape.dims()[axis];
            if range.start > range.end {
                return Err(CoreError::InvalidShape {
                    shape: self.shape.dims().to_vec(),
                    reason: format!(
                        "slice start {} exceeds end {} on axis {axis}",
                        range.start, range.end
                    ),
                });
            }
            if range.end > dim {
                return Err(CoreError::IndexOutOfBounds {
                    index: range.end,
                    len: dim,
                });
            }
            let len = range.end - range.start;
            let delta = range
                .start
                .checked_mul(self.strides.as_slice()[axis])
                .ok_or(CoreError::Overflow {
                    context: "slice offset multiplication",
                })?;
            new_offset = new_offset.checked_add(delta).ok_or(CoreError::Overflow {
                context: "slice offset addition",
            })?;
            new_dims.push(len);
        }

        Ok(Self {
            shape: Shape::new(new_dims),
            strides: self.strides.clone(),
            offset: new_offset,
            storage: Arc::clone(&self.storage),
        })
    }

    /// Materialize a compact, row-major contiguous tensor.
    ///
    /// Returns an `O(1)` clone if this tensor is already compact and contiguous.
    pub fn contiguous(&self) -> CoreResult<Self> {
        let len = self.shape.numel()?;
        if self.is_contiguous() && self.offset == 0 && self.storage.len() == len {
            return Ok(self.clone());
        }

        let storage = match self.storage.as_ref() {
            TensorStorage::CpuF32(src) => TensorStorage::CpuF32(self.gather_contiguous(src, len)?),
            TensorStorage::MappedF32(src) => {
                TensorStorage::CpuF32(self.gather_contiguous(src.as_f32_slice(), len)?)
            }
            TensorStorage::CpuF16(src) => TensorStorage::CpuF16(self.gather_contiguous(src, len)?),
            TensorStorage::CpuBF16(src) => {
                TensorStorage::CpuBF16(self.gather_contiguous(src, len)?)
            }
            TensorStorage::CpuI8(src) => TensorStorage::CpuI8(self.gather_contiguous(src, len)?),
            TensorStorage::Device(dev) => {
                return Err(CoreError::DeviceMismatch {
                    expected: Device::Cpu,
                    actual: dev.device(),
                });
            }
        };

        Self::from_storage(self.shape.clone(), storage)
    }

    fn gather_contiguous<T: Copy>(&self, src: &[T], len: usize) -> CoreResult<Vec<T>> {
        if self.is_contiguous() {
            let end = self.offset.checked_add(len).ok_or(CoreError::Overflow {
                context: "contiguous slice end",
            })?;
            let slice = src
                .get(self.offset..end)
                .ok_or(CoreError::DataLengthMismatch {
                    expected: end,
                    actual: src.len(),
                })?;
            return Ok(slice.to_vec());
        }

        let mut out = Vec::with_capacity(len);
        let rank = self.rank();
        let mut coords = vec![0usize; rank];

        for _ in 0..len {
            let rel = self.strides.flat_offset(&coords, &self.shape)?;
            let idx = self.offset.checked_add(rel).ok_or(CoreError::Overflow {
                context: "strided tensor element index",
            })?;
            let &val = src.get(idx).ok_or(CoreError::IndexOutOfBounds {
                index: idx,
                len: src.len(),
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
        let full = self.storage.as_f32_slice()?;
        let len = self.shape.numel()?;
        self.gather_contiguous(full, len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::{bf16_bits_to_f32, f16_bits_to_f32};

    #[test]
    fn from_slice_zeros_and_ones_all_dtypes() {
        let t = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], [2, 2]).unwrap();
        assert_eq!(t.dims(), &[2, 2]);
        assert_eq!(t.numel(), 4);
        assert_eq!(t.dtype(), DType::F32);
        assert_eq!(t.device(), Device::Cpu);
        assert!(t.is_contiguous());
        assert_eq!(t.as_f32_slice().unwrap(), &[1.0, 2.0, 3.0, 4.0]);

        let ones_f32 = Tensor::ones([2, 3], DType::F32, Device::Cpu).unwrap();
        assert_eq!(ones_f32.as_f32_slice().unwrap(), &[1.0; 6]);

        let ones_f16 = Tensor::ones([3], DType::F16, Device::Cpu).unwrap();
        for &bits in ones_f16.storage().as_f16_bits_slice().unwrap() {
            assert!((f16_bits_to_f32(bits) - 1.0).abs() < 1e-3);
        }

        let bf16_ones = Tensor::ones([3], DType::BF16, Device::Cpu).unwrap();
        for &bits in bf16_ones.storage().as_bf16_bits_slice().unwrap() {
            assert!((bf16_bits_to_f32(bits) - 1.0).abs() < 1e-2);
        }

        let ones_i8 = Tensor::ones([4], DType::I8, Device::Cpu).unwrap();
        assert_eq!(ones_i8.storage().as_i8_slice().unwrap(), &[1, 1, 1, 1]);

        let mismatch = Tensor::from_slice(&[1.0, 2.0], [2, 2]);
        assert!(matches!(
            mismatch,
            Err(CoreError::DataLengthMismatch {
                expected: 4,
                actual: 2
            })
        ));
    }

    #[test]
    fn randn_is_deterministic_with_explicit_seed() {
        let a = Tensor::randn([4, 8], 777, DType::F32, Device::Cpu).unwrap();
        let b = Tensor::randn([4, 8], 777, DType::F32, Device::Cpu).unwrap();
        let c = Tensor::randn([4, 8], 778, DType::F32, Device::Cpu).unwrap();
        assert_eq!(a.as_f32_slice().unwrap(), b.as_f32_slice().unwrap());
        assert_ne!(a.as_f32_slice().unwrap(), c.as_f32_slice().unwrap());
    }

    #[test]
    fn transpose_permute_and_contiguous_roundtrip() {
        // [[1, 2, 3], [4, 5, 6]] -> transpose -> [[1, 4], [2, 5], [3, 6]]
        let base = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]).unwrap();
        let t = base.transpose(0, 1).unwrap();
        assert_eq!(t.dims(), &[3, 2]);
        assert!(!t.is_contiguous());
        assert!(Arc::ptr_eq(&base.storage, &t.storage));
        assert!(matches!(
            t.as_f32_slice(),
            Err(CoreError::NonContiguousTensor { .. })
        ));

        let c = t.contiguous().unwrap();
        assert!(c.is_contiguous());
        assert_eq!(c.as_f32_slice().unwrap(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

        // 3D permute: [2, 2, 3] -> permute [2, 0, 1] -> [3, 2, 2]
        let data: Vec<f32> = (0..12).map(|x| x as f32).collect();
        let t3 = Tensor::from_slice(&data, [2, 2, 3]).unwrap();
        let p = t3.permute(&[2, 0, 1]).unwrap();
        assert_eq!(p.dims(), &[3, 2, 2]);
        assert!(Arc::ptr_eq(&t3.storage, &p.storage));
        assert_eq!(
            p.to_vec_f32().unwrap(),
            vec![0.0, 3.0, 6.0, 9.0, 1.0, 4.0, 7.0, 10.0, 2.0, 5.0, 8.0, 11.0]
        );
    }

    #[test]
    fn reshape_zero_copy_and_non_contiguous_fallback() {
        let base = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]).unwrap();
        let r = base.reshape([3, 2]).unwrap();
        assert!(Arc::ptr_eq(&base.storage, &r.storage));
        assert_eq!(r.as_f32_slice().unwrap(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        let t = base.transpose(0, 1).unwrap();
        let rt = t.reshape([6]).unwrap();
        assert!(rt.is_contiguous());
        assert_eq!(rt.as_f32_slice().unwrap(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

        assert!(matches!(
            base.reshape([2, 2]),
            Err(CoreError::InvalidShape { .. })
        ));
    }

    #[test]
    fn slice_and_narrow_are_zero_copy() {
        // 3x4 matrix:
        //  0  1  2  3
        //  4  5  6  7
        //  8  9 10 11
        let data: Vec<f32> = (0..12).map(|x| x as f32).collect();
        let base = Tensor::from_slice(&data, [3, 4]).unwrap();

        let sub = base.slice(&[1..3, 1..3]).unwrap();
        assert_eq!(sub.dims(), &[2, 2]);
        assert!(Arc::ptr_eq(&base.storage, &sub.storage));
        assert!(!sub.is_contiguous());
        assert_eq!(sub.to_vec_f32().unwrap(), vec![5.0, 6.0, 9.0, 10.0]);

        let narrowed = base.narrow(0, 1, 2).unwrap();
        assert_eq!(narrowed.dims(), &[2, 4]);
        assert!(narrowed.is_contiguous());
        assert!(Arc::ptr_eq(&base.storage, &narrowed.storage));
        assert_eq!(
            narrowed.as_f32_slice().unwrap(),
            &[4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
        );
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
