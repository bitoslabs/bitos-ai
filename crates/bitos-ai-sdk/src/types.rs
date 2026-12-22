//! Shared SDK request/response types and backend port (T-11.4).

pub use bitos_ai_infer::SamplingConfig;
pub use bitos_ai_tokenizer::{ChatMessage, ChatRole};
use serde::{Deserialize, Serialize};

use crate::error::SdkResult;

/// Server health response from `GET /health`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerHealth {
    pub status: String,
    pub service: String,
    pub version: String,
}

/// Result of a chat completion request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatReply {
    /// Assistant output text.
    pub text: String,
    /// Model identifier reported by the backend.
    pub model: String,
    /// Prompt tokens processed (0 when the backend does not report usage).
    pub prompt_tokens: usize,
    /// Completion tokens generated (0 when the backend does not report usage).
    pub completion_tokens: usize,
    /// Finish reason (`"stop"`, `"length"`, etc.).
    pub finish_reason: String,
}

/// Result of a raw text completion request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletionReply {
    /// Generated text.
    pub text: String,
    /// Model identifier reported by the backend.
    pub model: String,
    /// Prompt tokens processed (0 when the backend does not report usage).
    pub prompt_tokens: usize,
    /// Completion tokens generated (0 when the backend does not report usage).
    pub completion_tokens: usize,
    /// Finish reason (`"stop"`, `"length"`, etc.).
    pub finish_reason: String,
}

/// Backend port implemented by local, HTTP server, and Nostr DVM clients.
pub trait InferenceBackend: Send {
    /// Active model identifier/label.
    fn model_id(&self) -> &str;

    /// Execute a multi-turn chat completion.
    fn chat_messages(
        &mut self,
        messages: &[ChatMessage],
        config: &SamplingConfig,
    ) -> SdkResult<ChatReply>;

    /// Execute a raw prompt completion.
    fn complete(&mut self, prompt: &str, config: &SamplingConfig) -> SdkResult<CompletionReply>;

    /// Stream a chat completion, invoking `on_chunk` for each UTF-8 delta.
    fn stream_chat(
        &mut self,
        messages: &[ChatMessage],
        config: &SamplingConfig,
        on_chunk: &mut dyn FnMut(&str) -> SdkResult<()>,
    ) -> SdkResult<ChatReply>;

    /// List model identifiers exposed by the backend.
    fn list_models(&mut self) -> SdkResult<Vec<String>>;
}
