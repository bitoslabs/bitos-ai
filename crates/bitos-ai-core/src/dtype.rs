//! Compute device and scalar data type definitions.

use std::fmt;

/// Supported compute devices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Device {
    /// Host CPU (default, always available).
    Cpu,
    /// Apple Silicon Metal GPU device.
    Metal { index: usize },
    /// NVIDIA CUDA GPU device.
    Cuda { index: usize },
    /// Cross-platform WebGPU / Vulkan / DX12 device.
    Wgpu { index: usize },
}

impl Device {
    /// Returns `true` if this device is the host CPU.
    #[must_use]
    pub const fn is_cpu(self) -> bool {
        matches!(self, Self::Cpu)
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => write!(f, "cpu"),
            Self::Metal { index } => write!(f, "metal:{index}"),
            Self::Cuda { index } => write!(f, "cuda:{index}"),
            Self::Wgpu { index } => write!(f, "wgpu:{index}"),
        }
    }
}

/// Supported scalar data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// 32-bit IEEE 754 floating point.
    F32,
    /// 16-bit IEEE 754 floating point.
    F16,
    /// 16-bit Brain Floating Point (bfloat16).
    BF16,
    /// 8-bit signed integer (quantized weights/activations).
    I8,
}

impl DType {
    /// Size of a single element in bytes.
    #[must_use]
    pub const fn size_in_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::I8 => 1,
        }
    }

    /// Returns `true` if the data type is floating point.
    #[must_use]
    pub const fn is_floating_point(self) -> bool {
        matches!(self, Self::F32 | Self::F16 | Self::BF16)
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::F32 => write!(f, "f32"),
            Self::F16 => write!(f, "f16"),
            Self::BF16 => write!(f, "bf16"),
            Self::I8 => write!(f, "i8"),
        }
    }
}
