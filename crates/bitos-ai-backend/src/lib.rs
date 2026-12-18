//! Compute Backend trait and device implementations (CPU, Metal, CUDA, wgpu, Candle/Burn adapters).

use bitos_ai_core::{DType, Device, Tensor};

/// Backend error placeholder (to be expanded with `thiserror` in T-01.2).
#[derive(Debug, Clone)]
pub enum BackendError {
    UnsupportedDevice(Device),
    InvalidShape(String),
}

/// Common compute backend interface (ADR-003).
pub trait Backend: Send + Sync {
    fn device(&self) -> Device;
    fn allocate(&self, shape: &[usize], dtype: DType) -> Result<Tensor, BackendError>;
    fn synchronize(&self) -> Result<(), BackendError>;
}

/// Default pure-Rust CPU backend skeleton.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuBackend;

impl Backend for CpuBackend {
    fn device(&self) -> Device {
        Device::Cpu
    }

    fn allocate(&self, shape: &[usize], _dtype: DType) -> Result<Tensor, BackendError> {
        Ok(Tensor::zeros(shape.to_vec(), Device::Cpu))
    }

    fn synchronize(&self) -> Result<(), BackendError> {
        Ok(())
    }
}
