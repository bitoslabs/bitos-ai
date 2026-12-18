//! Typed error definitions for `bitos-ai-core` and compute backends (T-01.2).

use thiserror::Error;

use crate::dtype::{DType, Device};

/// Result alias for `bitos-ai-core` operations.
pub type CoreResult<T> = Result<T, CoreError>;

/// Result alias for [`crate::Backend`] operations.
pub type BackendResult<T> = Result<T, BackendError>;

/// Errors produced by core tensor, shape, storage, and math operations.
#[derive(Debug, Error)]
pub enum CoreError {
    /// Provided tensor shape is invalid for the requested operation.
    #[error("invalid tensor shape {shape:?}: {reason}")]
    InvalidShape { shape: Vec<usize>, reason: String },

    /// Two tensors have incompatible shapes.
    #[error("shape mismatch: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },

    /// Tensor rank does not match what the operation requires.
    #[error("rank mismatch: expected {expected}, got {actual}")]
    RankMismatch { expected: usize, actual: usize },

    /// Axis index is out of bounds for the tensor rank.
    #[error("axis {axis} out of bounds for tensor of rank {rank}")]
    AxisOutOfBounds { axis: usize, rank: usize },

    /// Element or dimension index is out of bounds.
    #[error("index {index} out of bounds for length {len}")]
    IndexOutOfBounds { index: usize, len: usize },

    /// Raw data buffer length does not match tensor element count.
    #[error("data length mismatch: expected {expected} elements, got {actual}")]
    DataLengthMismatch { expected: usize, actual: usize },

    /// Tensor scalar data type does not match the expected type.
    #[error("dtype mismatch: expected {expected}, got {actual}")]
    DTypeMismatch { expected: DType, actual: DType },

    /// Operation is not supported for the given scalar data type.
    #[error("unsupported dtype {dtype} for operation `{op}`")]
    UnsupportedDType { op: &'static str, dtype: DType },

    /// Operation requires tensors to reside on the same compute device.
    #[error("device mismatch: expected {expected}, got {actual}")]
    DeviceMismatch { expected: Device, actual: Device },

    /// Operation requires a contiguous tensor layout.
    #[error("operation `{op}` requires a contiguous tensor")]
    NonContiguousTensor { op: &'static str },

    /// Matrix multiplication operands have incompatible dimensions.
    #[error("incompatible shapes for matmul: lhs={lhs:?}, rhs={rhs:?}")]
    MatMulShapeMismatch { lhs: Vec<usize>, rhs: Vec<usize> },

    /// Integer overflow occurred while computing dimensions, strides, or byte sizes.
    #[error("arithmetic overflow while computing {context}")]
    Overflow { context: &'static str },

    /// Error propagated from a compute backend.
    #[error(transparent)]
    Backend(#[from] BackendError),
}

/// Errors produced by compute backend implementations (`bitos-ai-backend`).
#[derive(Debug, Error)]
pub enum BackendError {
    /// Requested compute device is not supported by this backend.
    #[error("unsupported compute device: {0}")]
    UnsupportedDevice(Device),

    /// Requested scalar data type is not supported on this device.
    #[error("unsupported dtype {dtype} on device {device}")]
    UnsupportedDType { device: Device, dtype: DType },

    /// Requested operation is not implemented for this device.
    #[error("unsupported operation `{op}` on device {device}")]
    UnsupportedOperation { device: Device, op: &'static str },

    /// Memory allocation on the target device failed.
    #[error("failed to allocate {bytes} bytes on {device}: {reason}")]
    AllocationFailed {
        device: Device,
        bytes: usize,
        reason: String,
    },

    /// Provided shape is invalid for the backend operation.
    #[error("invalid shape: {reason}")]
    InvalidShape { reason: String },

    /// Tensor resides on a device other than what the backend expects.
    #[error("device mismatch: expected {expected}, got {actual}")]
    DeviceMismatch { expected: Device, actual: Device },

    /// Tensor transfer between devices failed.
    #[error("failed to copy tensor from {from} to {to}: {reason}")]
    TransferFailed {
        from: Device,
        to: Device,
        reason: String,
    },

    /// Kernel or host execution failed.
    #[error("backend execution failed on {device} during `{op}`: {reason}")]
    ExecutionFailed {
        device: Device,
        op: &'static str,
        reason: String,
    },

    /// Device synchronization failed.
    #[error("failed to synchronize device {device}: {reason}")]
    SynchronizeFailed { device: Device, reason: String },
}
