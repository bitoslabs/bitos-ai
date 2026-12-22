//! Local in-process inference backend backed by [`TransformerLM`] and [`GenerationEngine`] (T-11.4).

use bitos_ai_infer::{GenerationEngine, SamplingConfig, StopReason};
use bitos_ai_model::{ModelConfig, TransformerLM};
use bitos_ai_tokenizer::{ByteLevelTokenizer, ChatTemplate, SpecialTokenLookup, Tokenizer};

use crate::error::{SdkError, SdkResult};
use crate::types::{ChatMessage, ChatReply, CompletionReply, InferenceBackend};

/// Default model identifier reported by [`LocalClient::demo`].
const DEMO_MODEL_ID: &str = "bitos-nano-local";

/// In-process local inference backend that runs a [`TransformerLM`] directly.
#[derive(Debug, Clone)]
pub struct LocalClient<T> {
    model_id: String,
    model: TransformerLM,
    tokenizer: T,
}

impl<T> LocalClient<T>
where
    T: Tokenizer + SpecialTokenLookup + Send + Sync + 'static,
{
    /// Create a local backend from an existing model, tokenizer, and model identifier.
    #[must_use]
    pub fn new(model_id: impl Into<String>, model: TransformerLM, tokenizer: T) -> Self {
        Self {
            model_id: model_id.into(),
            model,
            tokenizer,
        }
    }

    /// Active model identifier/label.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Borrow the underlying Transformer model.
    #[must_use]
    pub const fn model(&self) -> &TransformerLM {
        &self.model
    }

    /// Borrow the underlying tokenizer.
    #[must_use]
    pub const fn tokenizer(&self) -> &T {
        &self.tokenizer
    }
}

impl LocalClient<ByteLevelTokenizer> {
    /// Build a deterministic tiny demo model + [`ByteLevelTokenizer`] for quick-start.
    pub fn demo() -> SdkResult<Self> {
        let tokenizer = ByteLevelTokenizer::new();
        let config = ModelConfig {
            vocab_size: tokenizer.vocab_size(),
            d_model: 64,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 128,
            max_seq_len: 512,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        let model =
            TransformerLM::new(config, 42).map_err(|err| SdkError::Inference(err.to_string()))?;
        Ok(Self::new(DEMO_MODEL_ID, model, tokenizer))
    }
}

impl<T> InferenceBackend for LocalClient<T>
where
    T: Tokenizer + SpecialTokenLookup + Send + Sync + 'static,
{
    fn model_id(&self) -> &str {
        self.model_id.as_str()
    }

    fn chat_messages(
        &mut self,
        messages: &[ChatMessage],
        config: &SamplingConfig,
    ) -> SdkResult<ChatReply> {
        if messages.is_empty() {
            return Err(SdkError::InvalidInput(
                "messages must not be empty".to_owned(),
            ));
        }
        let encoded = ChatTemplate::new()
            .encode_messages(&self.tokenizer, messages, true)
            .map_err(|err| SdkError::Inference(err.to_string()))?;
        if encoded.input_ids.is_empty() {
            return Err(SdkError::Inference(
                "encoded chat prompt is empty".to_owned(),
            ));
        }
        let output = GenerationEngine::new(&self.model, &self.tokenizer)
            .generate_from_ids(&encoded.input_ids, config)
            .map_err(|err| SdkError::Inference(err.to_string()))?;
        Ok(ChatReply {
            text: output.text,
            model: self.model_id.clone(),
            prompt_tokens: output.prompt_tokens,
            completion_tokens: output.generated_tokens,
            finish_reason: finish_reason(&output.stop_reason).to_owned(),
        })
    }

    fn complete(&mut self, prompt: &str, config: &SamplingConfig) -> SdkResult<CompletionReply> {
        if prompt.is_empty() {
            return Err(SdkError::InvalidInput(
                "prompt must not be empty".to_owned(),
            ));
        }
        let output = GenerationEngine::new(&self.model, &self.tokenizer)
            .generate(prompt, config)
            .map_err(|err| SdkError::Inference(err.to_string()))?;
        Ok(CompletionReply {
            text: output.text,
            model: self.model_id.clone(),
            prompt_tokens: output.prompt_tokens,
            completion_tokens: output.generated_tokens,
            finish_reason: finish_reason(&output.stop_reason).to_owned(),
        })
    }

    fn stream_chat(
        &mut self,
        messages: &[ChatMessage],
        config: &SamplingConfig,
        on_chunk: &mut dyn FnMut(&str) -> SdkResult<()>,
    ) -> SdkResult<ChatReply> {
        let reply = self.chat_messages(messages, config)?;
        if !reply.text.is_empty() {
            on_chunk(&reply.text)?;
        }
        Ok(reply)
    }

    fn list_models(&mut self) -> SdkResult<Vec<String>> {
        Ok(vec![self.model_id.clone()])
    }
}

/// Map an engine [`StopReason`] to the SDK finish-reason string.
fn finish_reason(reason: &StopReason) -> &'static str {
    match reason {
        StopReason::EosToken | StopReason::StopSequence(_) => "stop",
        StopReason::MaxNewTokens | StopReason::ContextLimit => "length",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ChatMessage, InferenceBackend, SdkError};
    use bitos_ai_tokenizer::ByteLevelTokenizer;

    fn greedy_config(max_new_tokens: usize) -> SamplingConfig {
        SamplingConfig {
            temperature: 0.0,
            max_new_tokens,
            ..SamplingConfig::default()
        }
    }

    #[test]
    fn demo_constructs_with_expected_identity() {
        let client = LocalClient::demo().unwrap();
        assert_eq!(client.model_id(), "bitos-nano-local");
        assert_eq!(
            client.model().config().vocab_size,
            client.tokenizer().vocab_size()
        );
        assert!(client.tokenizer().vocab_size() >= 256);
    }

    #[test]
    fn chat_messages_generates_reply() {
        let mut client = LocalClient::demo().unwrap();
        let messages = vec![
            ChatMessage::system("You are a helpful assistant."),
            ChatMessage::user("Hello"),
        ];
        let config = greedy_config(4);
        let reply = client.chat_messages(&messages, &config).unwrap();
        assert_eq!(reply.model, "bitos-nano-local");
        assert!(
            reply.finish_reason == "stop" || reply.finish_reason == "length",
            "unexpected finish_reason: {}",
            reply.finish_reason
        );
        assert!(reply.prompt_tokens > 0);
        assert!(reply.completion_tokens <= 4);
    }

    #[test]
    fn complete_generates_reply() {
        let mut client = LocalClient::demo().unwrap();
        let config = greedy_config(4);
        let reply = client.complete("Hello", &config).unwrap();
        assert_eq!(reply.model, "bitos-nano-local");
        assert!(reply.finish_reason == "stop" || reply.finish_reason == "length");
        assert!(reply.prompt_tokens > 0);
        assert!(reply.completion_tokens <= 4);
    }

    #[test]
    fn stream_chat_invokes_callback_with_full_text() {
        let mut client = LocalClient::demo().unwrap();
        let messages = vec![ChatMessage::user("Hello")];
        let config = greedy_config(4);
        let mut chunks: Vec<String> = Vec::new();
        let reply = client
            .stream_chat(&messages, &config, &mut |chunk| {
                chunks.push(chunk.to_owned());
                Ok(())
            })
            .unwrap();
        assert_eq!(chunks.concat(), reply.text);
    }

    #[test]
    fn empty_inputs_are_rejected() {
        let mut client = LocalClient::demo().unwrap();
        let config = greedy_config(4);
        let err = client.chat_messages(&[], &config).unwrap_err();
        assert!(matches!(err, SdkError::InvalidInput(_)));

        let err = client.complete("", &config).unwrap_err();
        assert!(matches!(err, SdkError::InvalidInput(_)));
    }

    #[test]
    fn invalid_sampling_config_maps_to_inference_error() {
        let mut client = LocalClient::demo().unwrap();
        let messages = vec![ChatMessage::user("Hello")];

        let bad_temp = SamplingConfig {
            temperature: f32::NAN,
            max_new_tokens: 4,
            ..SamplingConfig::default()
        };
        let err = client.complete("Hello", &bad_temp).unwrap_err();
        assert!(matches!(err, SdkError::Inference(_)));

        let bad_top_p = SamplingConfig {
            top_p: 2.0,
            max_new_tokens: 4,
            ..SamplingConfig::default()
        };
        let err = client.complete("Hello", &bad_top_p).unwrap_err();
        assert!(matches!(err, SdkError::Inference(_)));

        let err = client.chat_messages(&messages, &bad_top_p).unwrap_err();
        assert!(matches!(err, SdkError::Inference(_)));
    }

    #[test]
    fn works_as_trait_object() {
        let mut backend: Box<dyn InferenceBackend> = Box::new(LocalClient::demo().unwrap());
        let messages = vec![ChatMessage::system("Be concise."), ChatMessage::user("Hi")];
        let config = greedy_config(4);

        let chat = backend.chat_messages(&messages, &config).unwrap();
        assert_eq!(chat.model, "bitos-nano-local");

        let completion = backend.complete("Hi", &config).unwrap();
        assert_eq!(completion.model, "bitos-nano-local");

        assert_eq!(
            backend.list_models().unwrap(),
            vec!["bitos-nano-local".to_owned()]
        );
    }

    #[test]
    fn custom_local_client_uses_provided_model_id() {
        let tokenizer = ByteLevelTokenizer::new();
        let config = ModelConfig {
            vocab_size: tokenizer.vocab_size(),
            d_model: 16,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 1,
            ffn_dim: 32,
            max_seq_len: 64,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        let model = TransformerLM::new(config, 7).unwrap();
        let mut client = LocalClient::new("custom-id", model, tokenizer);

        assert_eq!(client.model_id(), "custom-id");
        assert_eq!(client.list_models().unwrap(), vec!["custom-id".to_owned()]);

        let reply = client.complete("Hello", &greedy_config(2)).unwrap();
        assert_eq!(reply.model, "custom-id");
    }
}
