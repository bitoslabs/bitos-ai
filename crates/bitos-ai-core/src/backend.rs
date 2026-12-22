//! Compute `Backend` port trait (Hexagonal Architecture / ADR-003).
//!
//! Defined in `bitos-ai-core` so higher-level crates (`bitos-ai-model`, `bitos-ai-train`,
//! `bitos-ai-infer`) remain hardware-agnostic and never depend directly on GPU crates.

use crate::dtype::{DType, Device};
use crate::error::BackendResult;
use crate::shape::Shape;
use crate::tensor::Tensor;

/// Common compute backend interface implemented by `CpuBackend`, `MetalBackend`,
/// `CudaBackend`, `WgpuBackend`, and optional `Candle`/`Burn` adapters.
pub trait Backend: Send + Sync {
    /// Human-readable backend identifier (e.g., `"cpu"`, `"metal"`, `"cuda"`, `"candle"`).
    #[must_use]
    fn name(&self) -> &'static str;

    /// Primary compute device managed by this backend.
    #[must_use]
    fn device(&self) -> Device;

    /// Allocate a zero-initialized tensor on this backend's device.
    fn allocate(&self, shape: &Shape, dtype: DType) -> BackendResult<Tensor>;

    /// Matrix multiplication (`lhs @ rhs`) supporting 2-D matrices and batched >= 3-D tensors.
    fn matmul(&self, lhs: &Tensor, rhs: &Tensor) -> BackendResult<Tensor>;

    /// Copy a tensor to `target` device, returning a new tensor residing on `target`.
    fn copy_to_device(&self, tensor: &Tensor, target: Device) -> BackendResult<Tensor>;

    /// Wait until all queued asynchronous work on this device has completed.
    fn synchronize(&self) -> BackendResult<()>;
}
