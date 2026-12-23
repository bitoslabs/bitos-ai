//! High-performance inference, sampling, streaming, continuous batching, and speculative decoding (EPIC-07).

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod agent;
pub mod batching;
pub mod embedding;
pub mod engine;
pub mod error;
pub mod inference_model;
pub mod quantized;
pub mod sampler;
pub mod speculative;
pub mod stream;
pub mod structured;

pub use batching::{
    BatchCompletion, BatchRequest, BatchStepEvent, ContinuousBatchScheduler, PrefixCache,
    PrefixCacheStats,
};
pub use embedding::{EmbeddingConfig, EmbeddingEngine, EmbeddingOutput, EmbeddingPooling};
pub use engine::{GenerationEngine, GenerationOutput, StopReason};
pub use error::{InferError, InferResult};
pub use inference_model::InferenceModel;
pub use quantized::QuantizedTransformer;
pub use sampler::{Sampler, SamplingConfig, StandardSampler};
pub use speculative::{
    SpeculativeConfig, SpeculativeDecoder, SpeculativeMetrics, SpeculativeOutput,
};
pub use stream::{StreamChunk, TokenStream, Utf8StreamDecoder, generate_stream};
pub use structured::{
    ConstrainedDecoder, JsonGrammarState, JsonSchema, ToolCall, ToolDefinition,
    generate_json_constrained, parse_tool_calls, validate_tool_call,
};
