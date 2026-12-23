//! Common causal language-model interface for inference engines (EPIC-07).
//!
//! [`InferenceModel`] lets generation, streaming, continuous batching, constrained decoding,
//! and speculative decoding operate over either a dense [`TransformerLM`] or a compact
//! [`crate::quantized::QuantizedTransformer`] backed by quantized matmul kernels.

use bitos_ai_core::Tensor;
use bitos_ai_model::{ModelConfig, ModelKvCache, TransformerLM};

use crate::error::{InferError, InferResult};

/// Causal language model consumed by inference engines.
///
/// Implementations expose immutable architecture metadata, allocate per-request KV caches,
/// and run a forward pass that appends to `cache` and returns logits `[B, T, vocab_size]`.
pub trait InferenceModel: Send + Sync {
    /// Borrow the architecture configuration.
    fn config(&self) -> &ModelConfig;

    /// Allocate an empty KV cache sized for this model's layer count.
    #[must_use]
    fn new_kv_cache(&self) -> ModelKvCache {
        ModelKvCache::new(self.config().n_layers)
    }

    /// Run a forward pass for `token_ids` (`batch_size * seq_len` tokens) using `cache`,
    /// returning CPU `F32` logits of shape `[batch_size, seq_len, vocab_size]`.
    fn forward_logits(
        &self,
        token_ids: &[usize],
        batch_size: usize,
        seq_len: usize,
        cache: &mut ModelKvCache,
    ) -> InferResult<Tensor>;

    /// Run an uncached forward pass returning final normalized hidden states
    /// `[batch_size, seq_len, d_model]` for embedding extraction.
    fn forward_hidden(
        &self,
        token_ids: &[usize],
        batch_size: usize,
        seq_len: usize,
    ) -> InferResult<Tensor> {
        let _ = (token_ids, batch_size, seq_len);
        Err(InferError::Unsupported(
            "model does not expose hidden states for embeddings".into(),
        ))
    }
}

impl InferenceModel for TransformerLM {
    fn config(&self) -> &ModelConfig {
        TransformerLM::config(self)
    }

    fn forward_logits(
        &self,
        token_ids: &[usize],
        batch_size: usize,
        seq_len: usize,
        cache: &mut ModelKvCache,
    ) -> InferResult<Tensor> {
        let logits = self.forward_with_cache(token_ids, batch_size, seq_len, cache)?;
        Ok(logits.data().clone())
    }

    fn forward_hidden(
        &self,
        token_ids: &[usize],
        batch_size: usize,
        seq_len: usize,
    ) -> InferResult<Tensor> {
        let hidden = TransformerLM::forward_hidden(self, token_ids, batch_size, seq_len)?;
        Ok(hidden.data().clone())
    }
}
