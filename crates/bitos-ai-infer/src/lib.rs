//! High-performance inference, sampling, streaming, continuous batching, and speculative decoding (EPIC-07).

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod engine;
pub mod error;
pub mod sampler;
pub mod stream;

pub use engine::{GenerationEngine, GenerationOutput, StopReason};
pub use error::{InferError, InferResult};
pub use sampler::{Sampler, SamplingConfig, StandardSampler};
pub use stream::{StreamChunk, TokenStream, Utf8StreamDecoder, generate_stream};
