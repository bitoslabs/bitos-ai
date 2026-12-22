//! Local [`InferenceModel`]-backed [`AgentModel`] adapter (T-11.3).

use std::sync::Arc;

use bitos_ai_tokenizer::{
    ByteLevelTokenizer, ChatMessage, ChatTemplate, SpecialTokenLookup, Tokenizer,
};

use crate::engine::GenerationEngine;
use crate::error::{InferError, InferResult};
use crate::inference_model::InferenceModel;
use crate::sampler::SamplingConfig;

use super::runtime::AgentModel;

/// Local [`InferenceModel`]-backed [`AgentModel`] using ChatTemplate + KV-Cache generation.
pub struct LocalAgentModel<T = ByteLevelTokenizer> {
    model: Arc<dyn InferenceModel>,
    tokenizer: T,
    sampling: SamplingConfig,
}

impl<T> LocalAgentModel<T>
where
    T: Tokenizer + SpecialTokenLookup + Send + Sync + 'static,
{
    /// Validate `sampling` and wrap the local model/tokenizer.
    pub fn new(
        model: Arc<dyn InferenceModel>,
        tokenizer: T,
        sampling: SamplingConfig,
    ) -> InferResult<Self> {
        sampling.validate()?;
        Ok(Self {
            model,
            tokenizer,
            sampling,
        })
    }

    /// Borrow the underlying local inference model.
    #[must_use]
    pub fn model(&self) -> &dyn InferenceModel {
        self.model.as_ref()
    }

    /// Borrow the tokenizer used to encode/decode chat turns.
    #[must_use]
    pub const fn tokenizer(&self) -> &T {
        &self.tokenizer
    }

    /// Borrow the configured sampling defaults.
    #[must_use]
    pub const fn sampling(&self) -> &SamplingConfig {
        &self.sampling
    }
}

impl<T> AgentModel for LocalAgentModel<T>
where
    T: Tokenizer + SpecialTokenLookup + Send + Sync + 'static,
{
    fn complete(&mut self, messages: &[ChatMessage], max_new_tokens: usize) -> InferResult<String> {
        let mut sampling = self.sampling.clone();
        sampling.max_new_tokens = max_new_tokens;
        sampling.validate()?;

        let encoded = ChatTemplate::new().encode_messages(&self.tokenizer, messages, true)?;
        if encoded.input_ids.is_empty() {
            return Err(InferError::InvalidPrompt(
                "chat conversation encoded to an empty prompt".into(),
            ));
        }

        let max_seq_len = InferenceModel::config(self.model.as_ref()).max_seq_len;
        if max_seq_len == 0 {
            return Err(InferError::InvalidPrompt(
                "model max_seq_len must be greater than zero".into(),
            ));
        }

        // Keep the most recent tokens (always at least one) so long histories never
        // overflow the model context window.
        let prompt_ids = if encoded.input_ids.len() > max_seq_len {
            &encoded.input_ids[encoded.input_ids.len() - max_seq_len..]
        } else {
            &encoded.input_ids[..]
        };

        let engine = GenerationEngine::new(self.model.as_ref(), &self.tokenizer);
        let output = engine.generate_from_ids(prompt_ids, &sampling)?;
        Ok(output.text)
    }
}

#[cfg(test)]
mod tests {
    use bitos_ai_model::{ModelConfig, TransformerLM};
    use bitos_ai_tokenizer::Tokenizer;

    use super::*;

    #[derive(Debug, Clone)]
    struct WrappedTokenizer(ByteLevelTokenizer);

    impl Tokenizer for WrappedTokenizer {
        fn encode(&self, text: &str) -> bitos_ai_tokenizer::TokenizerResult<Vec<u32>> {
            self.0.encode(text)
        }

        fn decode(&self, tokens: &[u32]) -> bitos_ai_tokenizer::TokenizerResult<String> {
            self.0.decode(tokens)
        }

        fn vocab_size(&self) -> usize {
            self.0.vocab_size()
        }

        fn token_raw_bytes(&self, id: u32) -> Option<Vec<u8>> {
            self.0.token_raw_bytes(id)
        }

        fn special_token_id(&self, token: &str) -> Option<u32> {
            self.0.special_token_id(token)
        }
    }

    impl SpecialTokenLookup for WrappedTokenizer {
        fn lookup_special_token(&self, token: &str) -> Option<u32> {
            self.0.lookup_special_token(token)
        }
    }

    fn tiny_model(max_seq_len: usize) -> (TransformerLM, ByteLevelTokenizer, SamplingConfig) {
        let tokenizer = ByteLevelTokenizer::new();
        let cfg = ModelConfig {
            vocab_size: tokenizer.vocab_size(),
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        let model = TransformerLM::new(cfg, 42).unwrap();
        (model, tokenizer, SamplingConfig::greedy(4))
    }

    #[test]
    fn local_agent_model_completes_chat_and_honors_token_override() {
        let (model, tokenizer, sampling) = tiny_model(32);
        let mut agent = LocalAgentModel::new(Arc::new(model), tokenizer, sampling).unwrap();
        assert_eq!(agent.model().config().max_seq_len, 32);
        assert_eq!(
            agent.tokenizer().vocab_size(),
            agent.model().config().vocab_size
        );
        assert_eq!(agent.sampling().max_new_tokens, 4);

        let messages = vec![
            ChatMessage::system("You are a concise BitOS assistant."),
            ChatMessage::user("Hello"),
        ];
        assert!(agent.complete(&messages, 2).is_ok());
        assert_eq!(agent.complete(&messages, 0).unwrap(), "");
    }

    #[test]
    fn local_agent_model_truncates_long_history_to_context_window() {
        let (model, tokenizer, sampling) = tiny_model(32);
        let mut agent = LocalAgentModel::new(Arc::new(model), tokenizer, sampling).unwrap();
        let messages = vec![
            ChatMessage::system("system"),
            ChatMessage::user("x".repeat(256)),
        ];
        assert!(agent.complete(&messages, 2).is_ok());
    }

    #[test]
    fn local_agent_model_rejects_invalid_sampling() {
        let (model, tokenizer, _) = tiny_model(32);
        let invalid = SamplingConfig {
            temperature: f32::NAN,
            ..SamplingConfig::greedy(4)
        };
        assert!(LocalAgentModel::new(Arc::new(model), tokenizer, invalid).is_err());
    }

    #[test]
    fn local_agent_model_supports_custom_tokenizer_types() {
        let (model, tokenizer, sampling) = tiny_model(32);
        let mut agent =
            LocalAgentModel::new(Arc::new(model), WrappedTokenizer(tokenizer), sampling).unwrap();
        assert_eq!(
            agent.tokenizer().vocab_size(),
            agent.model().config().vocab_size
        );
        let messages = vec![ChatMessage::user("Hello")];
        assert!(agent.complete(&messages, 2).is_ok());
    }
}
