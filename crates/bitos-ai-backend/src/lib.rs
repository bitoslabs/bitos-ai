//! Compute Backend adapters (CPU, Metal, CUDA, wgpu, Candle/Burn) implementing [`bitos_ai_core::Backend`].

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

#[cfg(feature = "cpu")]
pub mod cpu;
#[cfg(feature = "cpu")]
pub mod matmul;
#[cfg(feature = "metal")]
pub mod metal;

pub use bitos_ai_core::{Backend, BackendError, BackendResult};

#[cfg(feature = "cpu")]
pub use cpu::CpuBackend;
#[cfg(feature = "metal")]
pub use metal::MetalBackend;
