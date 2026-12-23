//! Hexagonal `InferenceService` port and `LocalInferenceService` adapter.
//!
//! Keeps HTTP/WS handlers thin and decoupled from model/tokenizer internals.

use std::sync::Arc;

use bitos_ai_infer::{
    EmbeddingConfig, EmbeddingEngine, EmbeddingOutput, GenerationEngine, GenerationOutput,
    InferenceModel, SamplingConfig, TokenStream, generate_stream,
};
use bitos_ai_tokenizer::{ChatMessage, ChatRole, ChatTemplate, SpecialTokenLookup, Tokenizer};

use crate::error::{ApiError, ApiResult};

/// Service-layer chat turn independent of HTTP serialization format.
#[derive(Debug, Clone)]
pub struct ServiceChatMessage {
    pub role: String,
    pub content: String,
}

/// Application service port called by thin HTTP/SSE/WS handlers.
pub trait InferenceService: Send + Sync {
    /// Identifier of the served model (returned by `GET /v1/models`).
    fn model_id(&self) -> &str;

    /// Maximum context length in tokens, when known (exposed as model metadata).
    fn context_length(&self) -> Option<usize> {
        None
    }

    /// Execute a raw prompt completion.
    fn complete(&self, prompt: &str, config: &SamplingConfig) -> ApiResult<GenerationOutput>;

    /// Execute a multi-turn chat completion using the model's chat template.
    fn chat_complete(
        &self,
        messages: &[ServiceChatMessage],
        config: &SamplingConfig,
    ) -> ApiResult<GenerationOutput>;

    /// Start an async token stream for a multi-turn chat conversation.
    ///
    /// Dropping the returned [`TokenStream`] immediately cancels backend compute.
    fn chat_stream(
        &self,
        messages: &[ServiceChatMessage],
        config: &SamplingConfig,
    ) -> ApiResult<TokenStream>;

    /// Start an async token stream for a raw prompt completion.
    ///
    /// Dropping the returned [`TokenStream`] immediately cancels backend compute.
    fn complete_stream(&self, prompt: &str, config: &SamplingConfig) -> ApiResult<TokenStream>;

    /// Whether this service can compute embeddings for `/v1/embeddings`.
    ///
    /// Used by capability discovery (`GET /v1/node/status`) to advertise
    /// `embedding` only for services that actually implement [`Self::embed`].
    fn supports_embeddings(&self) -> bool {
        false
    }

    /// Compute embeddings for `texts` (OpenAI `/v1/embeddings`).
    ///
    /// Services that do not support hidden-state extraction return an error.
    fn embed(&self, texts: &[String], config: &EmbeddingConfig) -> ApiResult<EmbeddingOutput> {
        let _ = (texts, config);
        Err(ApiError::BadRequest(
            "this model service does not support embeddings".into(),
        ))
    }
}

/// Local in-process inference service backed by an [`InferenceModel`] and a [`Tokenizer`].
pub struct LocalInferenceService<T> {
    model_id: String,
    model: Arc<dyn InferenceModel>,
    tokenizer: Arc<T>,
    chat_template: ChatTemplate,
}

impl<T> LocalInferenceService<T>
where
    T: Tokenizer + SpecialTokenLookup + Send + Sync + 'static,
{
    /// Create a new local inference service for `model` and `tokenizer`.
    #[must_use]
    pub fn new(
        model_id: impl Into<String>,
        model: Arc<dyn InferenceModel>,
        tokenizer: Arc<T>,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            model,
            tokenizer,
            chat_template: ChatTemplate::new(),
        }
    }
}

fn parse_chat_role(role: &str) -> ApiResult<ChatRole> {
    match role {
        "system" => Ok(ChatRole::System),
        "user" => Ok(ChatRole::User),
        "assistant" => Ok(ChatRole::Assistant),
        "tool" => Ok(ChatRole::Tool),
        other => Err(ApiError::BadRequest(format!(
            "unsupported chat message role `{other}`"
        ))),
    }
}

impl<T> InferenceService for LocalInferenceService<T>
where
    T: Tokenizer + SpecialTokenLookup + Send + Sync + 'static,
{
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn context_length(&self) -> Option<usize> {
        Some(self.model.config().max_seq_len)
    }

    fn supports_embeddings(&self) -> bool {
        true
    }

    fn complete(&self, prompt: &str, config: &SamplingConfig) -> ApiResult<GenerationOutput> {
        let engine = GenerationEngine::new(self.model.as_ref(), self.tokenizer.as_ref());
        Ok(engine.generate(prompt, config)?)
    }

    fn chat_complete(
        &self,
        messages: &[ServiceChatMessage],
        config: &SamplingConfig,
    ) -> ApiResult<GenerationOutput> {
        if messages.is_empty() {
            return Err(ApiError::BadRequest(
                "messages array must contain at least one message".into(),
            ));
        }

        let mut converted = Vec::with_capacity(messages.len());
        for m in messages {
            converted.push(ChatMessage::new(parse_chat_role(&m.role)?, &m.content));
        }

        let encoded = self
            .chat_template
            .encode_messages(self.tokenizer.as_ref(), &converted, true)
            .map_err(|err| ApiError::Infer(err.into()))?;

        let engine = GenerationEngine::new(self.model.as_ref(), self.tokenizer.as_ref());
        Ok(engine.generate_from_ids(&encoded.input_ids, config)?)
    }

    fn chat_stream(
        &self,
        messages: &[ServiceChatMessage],
        config: &SamplingConfig,
    ) -> ApiResult<TokenStream> {
        if messages.is_empty() {
            return Err(ApiError::BadRequest(
                "messages array must contain at least one message".into(),
            ));
        }

        let mut converted = Vec::with_capacity(messages.len());
        for m in messages {
            converted.push(ChatMessage::new(parse_chat_role(&m.role)?, &m.content));
        }

        let rendered = self.chat_template.render_prompt(&converted, true);
        Ok(generate_stream(
            Arc::clone(&self.model),
            Arc::clone(&self.tokenizer),
            rendered,
            config.clone(),
        ))
    }

    fn complete_stream(&self, prompt: &str, config: &SamplingConfig) -> ApiResult<TokenStream> {
        Ok(generate_stream(
            Arc::clone(&self.model),
            Arc::clone(&self.tokenizer),
            prompt.to_owned(),
            config.clone(),
        ))
    }

    fn embed(&self, texts: &[String], config: &EmbeddingConfig) -> ApiResult<EmbeddingOutput> {
        let engine = EmbeddingEngine::new(self.model.as_ref(), self.tokenizer.as_ref());
        Ok(engine.embed(texts, config)?)
    }
}
