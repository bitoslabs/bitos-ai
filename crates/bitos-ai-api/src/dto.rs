//! OpenAI-compatible HTTP/SSE JSON Data Transfer Objects (T-08.1).

use bitos_ai_infer::{SamplingConfig, StopReason};
use serde::{Deserialize, Serialize};

/// Response for `GET /health`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub service: String,
    pub version: String,
}

/// Single model entry in `GET /v1/models`.
///
/// The three trailing metadata fields are non-standard extension fields populated
/// from the local model store when known.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelObject {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
    /// Maximum context length in tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<usize>,
    /// Quantization label (`none`, `q8_0`, `q4_0`, `q4_k`), when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    /// Weights file size in bytes, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
}

/// Response for `GET /v1/models`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelsListResponse {
    pub object: String,
    pub data: Vec<ModelObject>,
}

/// Single message inside `POST /v1/chat/completions`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiChatMessage {
    pub role: String,
    pub content: String,
}

/// Request payload for `POST /v1/chat/completions`.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<OpenAiChatMessage>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// OpenAI `max_completion_tokens`; takes precedence over `max_tokens`.
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stop: Option<Vec<String>>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
}

impl ChatCompletionRequest {
    /// Convert OpenAI request parameters into [`SamplingConfig`].
    ///
    /// When both `max_completion_tokens` and `max_tokens` are provided,
    /// `max_completion_tokens` takes precedence.
    #[must_use]
    pub fn to_sampling_config(&self) -> SamplingConfig {
        let defaults = SamplingConfig::default();
        SamplingConfig {
            temperature: self.temperature.unwrap_or(defaults.temperature),
            top_k: self.top_k.unwrap_or(defaults.top_k),
            top_p: self.top_p.unwrap_or(defaults.top_p),
            min_p: self.min_p.unwrap_or(defaults.min_p),
            repetition_penalty: self
                .repetition_penalty
                .unwrap_or(defaults.repetition_penalty),
            max_new_tokens: self
                .max_completion_tokens
                .or(self.max_tokens)
                .unwrap_or(defaults.max_new_tokens),
            frequency_penalty: self.frequency_penalty.unwrap_or(defaults.frequency_penalty),
            presence_penalty: self.presence_penalty.unwrap_or(defaults.presence_penalty),
            seed: self.seed.unwrap_or(defaults.seed),
            stop_sequences: self.stop.clone().unwrap_or_default(),
        }
    }
}

/// Request payload for `POST /v1/completions`.
#[derive(Debug, Clone, Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub prompt: String,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// OpenAI `max_completion_tokens`; takes precedence over `max_tokens`.
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stop: Option<Vec<String>>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
}

impl CompletionRequest {
    /// Convert OpenAI completion parameters into [`SamplingConfig`].
    ///
    /// When both `max_completion_tokens` and `max_tokens` are provided,
    /// `max_completion_tokens` takes precedence.
    #[must_use]
    pub fn to_sampling_config(&self) -> SamplingConfig {
        let defaults = SamplingConfig::default();
        SamplingConfig {
            temperature: self.temperature.unwrap_or(defaults.temperature),
            top_k: self.top_k.unwrap_or(defaults.top_k),
            top_p: self.top_p.unwrap_or(defaults.top_p),
            min_p: self.min_p.unwrap_or(defaults.min_p),
            repetition_penalty: self
                .repetition_penalty
                .unwrap_or(defaults.repetition_penalty),
            max_new_tokens: self
                .max_completion_tokens
                .or(self.max_tokens)
                .unwrap_or(defaults.max_new_tokens),
            frequency_penalty: self.frequency_penalty.unwrap_or(defaults.frequency_penalty),
            presence_penalty: self.presence_penalty.unwrap_or(defaults.presence_penalty),
            seed: self.seed.unwrap_or(defaults.seed),
            stop_sequences: self.stop.clone().unwrap_or_default(),
        }
    }
}

/// Token usage accounting returned in OpenAI responses.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UsageInfo {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

/// Single choice in a non-streaming `POST /v1/chat/completions` response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: OpenAiChatMessage,
    pub finish_reason: String,
}

/// Non-streaming response for `POST /v1/chat/completions`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: UsageInfo,
}

/// Delta payload inside a streaming SSE `chat.completion.chunk`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

/// Single choice inside a streaming SSE `chat.completion.chunk`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChunkChoice {
    pub index: usize,
    pub delta: ChatChunkDelta,
    pub finish_reason: Option<String>,
}

/// Streaming SSE chunk for `POST /v1/chat/completions` (`stream: true`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChunkChoice>,
}

/// Single choice in `POST /v1/completions`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionChoice {
    pub text: String,
    pub index: usize,
    pub finish_reason: String,
}

/// Single choice inside a streaming SSE `text_completion` chunk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionChunkChoice {
    pub text: String,
    pub index: usize,
    pub finish_reason: Option<String>,
}

/// Streaming SSE chunk for `POST /v1/completions` (`stream: true`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChunkChoice>,
}

/// Response for `POST /v1/completions`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: UsageInfo,
}

/// OpenAI-style JSON error envelope.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorResponse {
    pub error: ErrorDetail,
}

/// Inner error object matching OpenAI API format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorDetail {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    /// Parameter that caused the error, when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub param: Option<String>,
    /// Machine-readable error code (e.g. `model_not_found`), when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

/// Map internal [`StopReason`] to OpenAI `finish_reason` string.
#[must_use]
pub const fn finish_reason_str(reason: &StopReason) -> &'static str {
    match reason {
        StopReason::EosToken | StopReason::StopSequence(_) => "stop",
        StopReason::MaxNewTokens | StopReason::ContextLimit => "length",
    }
}

/// `input` field of `POST /v1/embeddings` (string or array of strings).
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    Single(String),
    Multiple(Vec<String>),
}

impl EmbeddingInput {
    /// Expand into a text list preserving request order.
    #[must_use]
    pub fn into_texts(self) -> Vec<String> {
        match self {
            Self::Single(text) => vec![text],
            Self::Multiple(texts) => texts,
        }
    }
}

/// Request payload for `POST /v1/embeddings` (T-16.1).
#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingRequest {
    /// Model id; defaults to the active model when omitted.
    #[serde(default)]
    pub model: Option<String>,
    /// Single string or batch of strings to embed.
    pub input: EmbeddingInput,
    /// Pooling strategy: `mean` (default) or `last_token`.
    #[serde(default)]
    pub pooling: Option<String>,
    /// L2-normalize output vectors (default `true`).
    #[serde(default)]
    pub normalize: Option<bool>,
}

/// Single embedding object in `POST /v1/embeddings` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingObject {
    pub object: String,
    pub embedding: Vec<f32>,
    pub index: usize,
}

/// Token usage for `POST /v1/embeddings`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingUsage {
    pub prompt_tokens: usize,
    pub total_tokens: usize,
}

/// OpenAI-compatible `POST /v1/embeddings` response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingResponse {
    pub object: String,
    pub data: Vec<EmbeddingObject>,
    pub model: String,
    pub usage: EmbeddingUsage,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_request_maps_new_sampling_fields_and_max_completion_tokens() {
        let config: SamplingConfig = serde_json::from_str::<ChatCompletionRequest>(
            r#"{
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.3,
                "top_p": 0.8,
                "top_k": 20,
                "min_p": 0.1,
                "repetition_penalty": 1.3,
                "frequency_penalty": 0.2,
                "presence_penalty": 0.4,
                "max_tokens": 64,
                "max_completion_tokens": 12,
                "seed": 7,
                "stop": ["end"]
            }"#,
        )
        .map(|req| req.to_sampling_config())
        .expect("request payload deserializes");

        assert_eq!(config.temperature, 0.3);
        assert_eq!(config.top_p, 0.8);
        assert_eq!(config.top_k, 20);
        assert_eq!(config.min_p, 0.1);
        assert_eq!(config.repetition_penalty, 1.3);
        assert_eq!(config.frequency_penalty, 0.2);
        assert_eq!(config.presence_penalty, 0.4);
        assert_eq!(config.max_new_tokens, 12);
        assert_eq!(config.seed, 7);
        assert_eq!(config.stop_sequences, vec!["end".to_owned()]);
    }

    #[test]
    fn chat_request_defaults_unchanged_when_new_fields_omitted() {
        let defaults = SamplingConfig::default();
        let config = serde_json::from_str::<ChatCompletionRequest>(
            r#"{"messages": [{"role": "user", "content": "hi"}]}"#,
        )
        .map(|req| req.to_sampling_config())
        .expect("request payload deserializes");

        assert_eq!(config.temperature, defaults.temperature);
        assert_eq!(config.top_p, defaults.top_p);
        assert_eq!(config.top_k, defaults.top_k);
        assert_eq!(config.min_p, defaults.min_p);
        assert_eq!(config.repetition_penalty, defaults.repetition_penalty);
        assert_eq!(config.max_new_tokens, defaults.max_new_tokens);
        assert_eq!(config.frequency_penalty, defaults.frequency_penalty);
        assert_eq!(config.presence_penalty, defaults.presence_penalty);
        assert_eq!(config.seed, defaults.seed);
    }

    #[test]
    fn chat_request_max_completion_tokens_alone_takes_effect() {
        let config = serde_json::from_str::<ChatCompletionRequest>(
            r#"{
                "messages": [{"role": "user", "content": "hi"}],
                "max_completion_tokens": 5
            }"#,
        )
        .map(|req| req.to_sampling_config())
        .expect("request payload deserializes");

        assert_eq!(config.max_new_tokens, 5);
    }

    #[test]
    fn completion_request_maps_new_sampling_fields_and_max_completion_tokens() {
        let config: SamplingConfig = serde_json::from_str::<CompletionRequest>(
            r#"{
                "prompt": "Hello",
                "temperature": 0.2,
                "top_p": 0.7,
                "top_k": 0,
                "min_p": 0.0,
                "repetition_penalty": 1.0,
                "frequency_penalty": 0.1,
                "presence_penalty": 0.3,
                "max_tokens": 64,
                "max_completion_tokens": 9,
                "seed": 11,
                "stop": ["END"]
            }"#,
        )
        .map(|req| req.to_sampling_config())
        .expect("request payload deserializes");

        assert_eq!(config.temperature, 0.2);
        assert_eq!(config.top_p, 0.7);
        assert_eq!(config.top_k, 0);
        assert_eq!(config.min_p, 0.0);
        assert_eq!(config.repetition_penalty, 1.0);
        assert_eq!(config.frequency_penalty, 0.1);
        assert_eq!(config.presence_penalty, 0.3);
        assert_eq!(config.max_new_tokens, 9);
        assert_eq!(config.seed, 11);
        assert_eq!(config.stop_sequences, vec!["END".to_owned()]);
    }

    #[test]
    fn completion_request_defaults_and_max_completion_tokens_precedence() {
        let defaults = SamplingConfig::default();
        let default_config = serde_json::from_str::<CompletionRequest>(r#"{"prompt": "hi"}"#)
            .map(|req| req.to_sampling_config())
            .expect("request payload deserializes");
        assert_eq!(default_config.top_k, defaults.top_k);
        assert_eq!(default_config.min_p, defaults.min_p);
        assert_eq!(
            default_config.repetition_penalty,
            defaults.repetition_penalty
        );
        assert_eq!(default_config.max_new_tokens, defaults.max_new_tokens);

        let only_max_completion = serde_json::from_str::<CompletionRequest>(
            r#"{"prompt": "hi", "max_completion_tokens": 5}"#,
        )
        .map(|req| req.to_sampling_config())
        .expect("request payload deserializes");
        assert_eq!(only_max_completion.max_new_tokens, 5);

        let both = serde_json::from_str::<CompletionRequest>(
            r#"{"prompt": "hi", "max_tokens": 50, "max_completion_tokens": 6}"#,
        )
        .map(|req| req.to_sampling_config())
        .expect("request payload deserializes");
        assert_eq!(both.max_new_tokens, 6);
    }
}
