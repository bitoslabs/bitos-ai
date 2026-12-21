//! Core Tensor, Shape, DType, Storage, Backend port trait, and Autograd primitives for BitOS Intelligence.
//!
//! Architectural invariant (ADR-003): `bitos-ai-core` has ZERO workspace dependencies and
//! must never depend on network, API, CLI, or GPU vendor crates.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod autograd;
pub mod backend;
pub mod dtype;
pub mod error;
pub mod nn;
pub mod ops;
pub mod rng;
pub mod shape;
pub mod storage;
pub mod tensor;
pub mod types;

pub use autograd::{GradStore, Var, VarId};
pub use backend::Backend;
pub use dtype::{DType, Device};
pub use error::{BackendError, BackendResult, CoreError, CoreResult};
pub use rng::SeededRng;
pub use shape::{Shape, Strides};
pub use storage::{MappedF32Storage, OpaqueDeviceStorage, TensorStorage};
pub use tensor::Tensor;
pub use types::{LayerIdx, NodeId, TokenId};
