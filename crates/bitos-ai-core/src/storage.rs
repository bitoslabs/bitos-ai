//! Backend-owned contiguous tensor storage (DOD / ADR-003).
//!
//! `TensorStorage` separates raw device memory from [`crate::Tensor`] view metadata
//! (`Shape`, `Strides`, `offset`). CPU buffers use flat contiguous `Vec<T>` storage
//! for cache-friendly hot paths, while accelerator backends can store opaque device
//! handles without introducing GPU crate dependencies into `bitos-ai-core`.

use std::any::Any;
use std::fmt;
use std::sync::Arc;

use crate::dtype::{DType, Device, f32_to_bf16_bits, f32_to_f16_bits};
use crate::error::{CoreError, CoreResult};
use crate::rng::SeededRng;

/// Opaque device buffer owned by a non-CPU backend (Metal, CUDA, wgpu, Candle, Burn).
pub struct OpaqueDeviceStorage {
    device: Device,
    dtype: DType,
    len: usize,
    inner: Arc<dyn Any + Send + Sync>,
}

impl OpaqueDeviceStorage {
    /// Wrap a backend-specific handle in an opaque device storage descriptor.
    #[must_use]
    pub fn new<T: Any + Send + Sync + 'static>(
        device: Device,
        dtype: DType,
        len: usize,
        handle: T,
    ) -> Self {
        Self {
            device,
            dtype,
            len,
            inner: Arc::new(handle),
        }
    }

    /// Device where the buffer resides.
    #[must_use]
    pub const fn device(&self) -> Device {
        self.device
    }

    /// Scalar data type of elements stored in the buffer.
    #[must_use]
    pub const fn dtype(&self) -> DType {
        self.dtype
    }

    /// Number of scalar elements stored in the buffer.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the buffer holds zero elements.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Downcast the opaque handle to the backend's concrete buffer type.
    #[must_use]
    pub fn downcast_ref<T: Any + Send + Sync + 'static>(&self) -> Option<&T> {
        self.inner.downcast_ref::<T>()
    }
}

impl Clone for OpaqueDeviceStorage {
    fn clone(&self) -> Self {
        Self {
            device: self.device,
            dtype: self.dtype,
            len: self.len,
            inner: Arc::clone(&self.inner),
        }
    }
}

impl fmt::Debug for OpaqueDeviceStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpaqueDeviceStorage")
            .field("device", &self.device)
            .field("dtype", &self.dtype)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

/// Contiguous storage backing a [`crate::Tensor`].
#[derive(Debug, Clone)]
pub enum TensorStorage {
    /// Host CPU `f32` buffer.
    CpuF32(Vec<f32>),
    /// Host CPU IEEE 754 `f16` bit buffer.
    CpuF16(Vec<u16>),
    /// Host CPU `bf16` bit buffer.
    CpuBF16(Vec<u16>),
    /// Host CPU `i8` buffer.
    CpuI8(Vec<i8>),
    /// Backend-owned accelerator buffer (Metal, CUDA, wgpu, Candle, Burn).
    Device(OpaqueDeviceStorage),
}

impl TensorStorage {
    /// Allocate a zero-initialized CPU storage buffer for `len` elements of `dtype`.
    #[must_use]
    pub fn zeros_cpu(len: usize, dtype: DType) -> Self {
        match dtype {
            DType::F32 => Self::CpuF32(vec![0.0; len]),
            DType::F16 => Self::CpuF16(vec![0; len]),
            DType::BF16 => Self::CpuBF16(vec![0; len]),
            DType::I8 => Self::CpuI8(vec![0; len]),
        }
    }

    /// Allocate a one-initialized CPU storage buffer for `len` elements of `dtype`.
    #[must_use]
    pub fn ones_cpu(len: usize, dtype: DType) -> Self {
        match dtype {
            DType::F32 => Self::CpuF32(vec![1.0; len]),
            DType::F16 => Self::CpuF16(vec![f32_to_f16_bits(1.0); len]),
            DType::BF16 => Self::CpuBF16(vec![f32_to_bf16_bits(1.0); len]),
            DType::I8 => Self::CpuI8(vec![1; len]),
        }
    }

    /// Allocate a deterministically seeded normal-distributed CPU buffer `N(mean, std^2)`.
    #[must_use]
    pub fn randn_cpu(len: usize, mean: f32, std: f32, seed: u64, dtype: DType) -> Self {
        let mut rng = SeededRng::new(seed);
        match dtype {
            DType::F32 => {
                let mut data = Vec::with_capacity(len);
                for _ in 0..len {
                    data.push(mean + std * rng.next_normal_f32());
                }
                Self::CpuF32(data)
            }
            DType::F16 => {
                let mut data = Vec::with_capacity(len);
                for _ in 0..len {
                    data.push(f32_to_f16_bits(mean + std * rng.next_normal_f32()));
                }
                Self::CpuF16(data)
            }
            DType::BF16 => {
                let mut data = Vec::with_capacity(len);
                for _ in 0..len {
                    data.push(f32_to_bf16_bits(mean + std * rng.next_normal_f32()));
                }
                Self::CpuBF16(data)
            }
            DType::I8 => {
                let mut data = Vec::with_capacity(len);
                for _ in 0..len {
                    let v = (mean + std * rng.next_normal_f32())
                        .round()
                        .clamp(f32::from(i8::MIN), f32::from(i8::MAX))
                        as i8;
                    data.push(v);
                }
                Self::CpuI8(data)
            }
        }
    }

    /// Create a CPU `f32` storage buffer from an owned `Vec<f32>`.
    #[must_use]
    pub const fn from_f32_vec(data: Vec<f32>) -> Self {
        Self::CpuF32(data)
    }

    /// Create a CPU `i8` storage buffer from an owned `Vec<i8>`.
    #[must_use]
    pub const fn from_i8_vec(data: Vec<i8>) -> Self {
        Self::CpuI8(data)
    }

    /// Create a CPU `f16` bit storage buffer from an owned `Vec<u16>`.
    #[must_use]
    pub const fn from_f16_bits_vec(data: Vec<u16>) -> Self {
        Self::CpuF16(data)
    }

    /// Create a CPU `bf16` bit storage buffer from an owned `Vec<u16>`.
    #[must_use]
    pub const fn from_bf16_bits_vec(data: Vec<u16>) -> Self {
        Self::CpuBF16(data)
    }

    /// Scalar data type stored in this buffer.
    #[must_use]
    pub const fn dtype(&self) -> DType {
        match self {
            Self::CpuF32(_) => DType::F32,
            Self::CpuF16(_) => DType::F16,
            Self::CpuBF16(_) => DType::BF16,
            Self::CpuI8(_) => DType::I8,
            Self::Device(dev) => dev.dtype(),
        }
    }

    /// Compute device on which this buffer resides.
    #[must_use]
    pub const fn device(&self) -> Device {
        match self {
            Self::CpuF32(_) | Self::CpuF16(_) | Self::CpuBF16(_) | Self::CpuI8(_) => Device::Cpu,
            Self::Device(dev) => dev.device(),
        }
    }

    /// Number of scalar elements in the storage buffer.
    #[must_use]
    pub const fn len(&self) -> usize {
        match self {
            Self::CpuF32(v) => v.len(),
            Self::CpuF16(v) | Self::CpuBF16(v) => v.len(),
            Self::CpuI8(v) => v.len(),
            Self::Device(dev) => dev.len(),
        }
    }

    /// Returns `true` if the storage buffer has zero elements.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Total byte size of the backing buffer, checked against overflow.
    pub fn byte_len(&self) -> CoreResult<usize> {
        self.len()
            .checked_mul(self.dtype().size_in_bytes())
            .ok_or(CoreError::Overflow {
                context: "storage byte length",
            })
    }

    /// Borrow the underlying CPU `f32` slice, validating device and dtype.
    pub fn as_f32_slice(&self) -> CoreResult<&[f32]> {
        match self {
            Self::CpuF32(v) => Ok(v.as_slice()),
            Self::CpuF16(_) | Self::CpuBF16(_) | Self::CpuI8(_) => Err(CoreError::DTypeMismatch {
                expected: DType::F32,
                actual: self.dtype(),
            }),
            Self::Device(dev) => Err(CoreError::DeviceMismatch {
                expected: Device::Cpu,
                actual: dev.device(),
            }),
        }
    }

    /// Borrow the underlying CPU `f16` bit slice, validating device and dtype.
    pub fn as_f16_bits_slice(&self) -> CoreResult<&[u16]> {
        match self {
            Self::CpuF16(v) => Ok(v.as_slice()),
            Self::CpuF32(_) | Self::CpuBF16(_) | Self::CpuI8(_) => Err(CoreError::DTypeMismatch {
                expected: DType::F16,
                actual: self.dtype(),
            }),
            Self::Device(dev) => Err(CoreError::DeviceMismatch {
                expected: Device::Cpu,
                actual: dev.device(),
            }),
        }
    }

    /// Borrow the underlying CPU `bf16` bit slice, validating device and dtype.
    pub fn as_bf16_bits_slice(&self) -> CoreResult<&[u16]> {
        match self {
            Self::CpuBF16(v) => Ok(v.as_slice()),
            Self::CpuF32(_) | Self::CpuF16(_) | Self::CpuI8(_) => Err(CoreError::DTypeMismatch {
                expected: DType::BF16,
                actual: self.dtype(),
            }),
            Self::Device(dev) => Err(CoreError::DeviceMismatch {
                expected: Device::Cpu,
                actual: dev.device(),
            }),
        }
    }

    /// Borrow the underlying CPU `i8` slice, validating device and dtype.
    pub fn as_i8_slice(&self) -> CoreResult<&[i8]> {
        match self {
            Self::CpuI8(v) => Ok(v.as_slice()),
            Self::CpuF32(_) | Self::CpuF16(_) | Self::CpuBF16(_) => Err(CoreError::DTypeMismatch {
                expected: DType::I8,
                actual: self.dtype(),
            }),
            Self::Device(dev) => Err(CoreError::DeviceMismatch {
                expected: Device::Cpu,
                actual: dev.device(),
            }),
        }
    }
}
