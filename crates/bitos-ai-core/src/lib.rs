//! Core Tensor, Shape, DType, Storage, and Autograd primitives for BitOS Intelligence.
//!
//! Rule (ADR-002): `bitos-ai-core` must never depend on network, API, CLI, or application crates.

/// Supported compute devices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Metal { index: usize },
    Cuda { index: usize },
    Wgpu { index: usize },
}

/// Supported scalar data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    I8,
}

/// N-dimensional tensor placeholder (Phase 1 / EPIC-02).
#[derive(Debug, Clone)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub device: Device,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn zeros(shape: Vec<usize>, device: Device) -> Self {
        let len = shape.iter().product();
        Self {
            shape,
            dtype: DType::F32,
            device,
            data: vec![0.0; len],
        }
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}
