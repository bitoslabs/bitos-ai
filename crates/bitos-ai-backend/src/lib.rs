//! Compute Backend adapters (CPU, Metal, CUDA, wgpu, Candle/Burn) implementing [`bitos_ai_core::Backend`].

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

#[cfg(any(feature = "candle", feature = "burn"))]
pub mod adapters;
#[cfg(feature = "cpu")]
pub mod cpu;
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "cpu")]
pub mod matmul;
#[cfg(feature = "metal")]
pub mod metal;
#[cfg(feature = "wgpu")]
pub mod wgpu;

#[cfg(feature = "burn")]
pub use adapters::BurnBackend;
#[cfg(feature = "candle")]
pub use adapters::CandleBackend;
pub use bitos_ai_core::{Backend, BackendError, BackendResult};

#[cfg(feature = "cpu")]
pub use cpu::CpuBackend;
#[cfg(feature = "cuda")]
pub use cuda::CudaBackend;
#[cfg(feature = "metal")]
pub use metal::MetalBackend;
#[cfg(feature = "wgpu")]
pub use wgpu::WgpuBackend;

/// Supported compute backend kinds compiled into `bitos-ai-backend`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Cpu,
    Metal,
    Cuda,
    Wgpu,
    Candle,
    Burn,
}

/// List all compute backends enabled at compile time via Cargo features.
#[must_use]
pub fn available_backends() -> Vec<BackendKind> {
    vec![
        #[cfg(feature = "cpu")]
        BackendKind::Cpu,
        #[cfg(feature = "metal")]
        BackendKind::Metal,
        #[cfg(feature = "cuda")]
        BackendKind::Cuda,
        #[cfg(feature = "wgpu")]
        BackendKind::Wgpu,
        #[cfg(feature = "candle")]
        BackendKind::Candle,
        #[cfg(feature = "burn")]
        BackendKind::Burn,
    ]
}

/// Instantiate a boxed [`Backend`] adapter for the requested [`BackendKind`].
pub fn create_backend(kind: BackendKind) -> BackendResult<Box<dyn Backend>> {
    match kind {
        BackendKind::Cpu => {
            #[cfg(feature = "cpu")]
            {
                Ok(Box::new(CpuBackend::new()))
            }
            #[cfg(not(feature = "cpu"))]
            {
                Err(BackendError::UnsupportedDevice(bitos_ai_core::Device::Cpu))
            }
        }
        BackendKind::Metal => {
            #[cfg(feature = "metal")]
            {
                Ok(Box::new(MetalBackend::new()?))
            }
            #[cfg(not(feature = "metal"))]
            {
                Err(BackendError::UnsupportedDevice(
                    bitos_ai_core::Device::Metal { index: 0 },
                ))
            }
        }
        BackendKind::Cuda => {
            #[cfg(feature = "cuda")]
            {
                Ok(Box::new(CudaBackend::new()?))
            }
            #[cfg(not(feature = "cuda"))]
            {
                Err(BackendError::UnsupportedDevice(
                    bitos_ai_core::Device::Cuda { index: 0 },
                ))
            }
        }
        BackendKind::Wgpu => {
            #[cfg(feature = "wgpu")]
            {
                Ok(Box::new(WgpuBackend::new()?))
            }
            #[cfg(not(feature = "wgpu"))]
            {
                Err(BackendError::UnsupportedDevice(
                    bitos_ai_core::Device::Wgpu { index: 0 },
                ))
            }
        }
        BackendKind::Candle => {
            #[cfg(feature = "candle")]
            {
                Ok(Box::new(CandleBackend::cpu()))
            }
            #[cfg(not(feature = "candle"))]
            {
                Err(BackendError::UnsupportedDevice(bitos_ai_core::Device::Cpu))
            }
        }
        BackendKind::Burn => {
            #[cfg(feature = "burn")]
            {
                Ok(Box::new(BurnBackend::cpu()))
            }
            #[cfg(not(feature = "burn"))]
            {
                Err(BackendError::UnsupportedDevice(bitos_ai_core::Device::Cpu))
            }
        }
    }
}
