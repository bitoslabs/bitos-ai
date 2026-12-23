//! Ergonomic Rust SDK for local, HTTP server (`bitos-ai-api`), and Nostr NIP-90 inference (T-11.4).
//!
//! Quick start (local):
//! ```no_run
//! let mut client = bitos_ai_sdk::Client::local_demo()?;
//! let reply = client.chat("Hello BitOS", 64)?;
//! println!("{}", reply.text);
//! # Ok::<(), bitos_ai_sdk::SdkError>(())
//! ```
//!
//! Quick start (HTTP server):
//! ```no_run
//! let mut client = bitos_ai_sdk::Client::server_with_key("http://127.0.0.1:8080", "secret-key");
//! let reply = client.chat("Hello from an app", 64)?;
//! println!("{}", reply.text);
//! # Ok::<(), bitos_ai_sdk::SdkError>(())
//! ```
//!
//! Quick start (Nostr NIP-90 DVM):
//! ```no_run
//! # use bitos_ai_sdk::{Client, InMemoryRelayBus, NostrKeypair, RelayPool};
//! let keys = NostrKeypair::generate_seeded(7);
//! let pool = RelayPool::new(vec!["wss://relay.bitos.local".into()], InMemoryRelayBus::new())?;
//! let mut client = Client::nostr(pool, keys, "bitos-dvm-nano", None);
//! let reply = client.chat("Hello Nostr", 64)?;
//! println!("{}", reply.text);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! WebSocket streaming is available through `WsChatClient` when the default
//! `ws` feature is enabled; see the `ws` module for a quick-start example.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod embeddings;
pub mod error;
pub mod http;
pub mod local;
pub mod marketplace;
pub mod nostr;
pub mod types;
#[cfg(feature = "ws")]
pub mod ws;

pub use bitos_ai_net::nostr::{InMemoryRelayBus, NostrKeypair, RelayPool, RelayTransport};
pub use embeddings::{
    EmbeddingInput, EmbeddingObject, EmbeddingOptions, EmbeddingResponse, EmbeddingUsage,
};
pub use error::{SdkError, SdkResult};
pub use http::ServerClient;
pub use local::LocalClient;
pub use marketplace::{
    EscrowEntry, EscrowState, JobAssignment, JobRequirements, MarketplaceDeposit,
    MarketplaceJobReceipt, MarketplaceJobRequest, MarketplaceJobs, MarketplaceTick, PaymentRail,
    PricingUnit, SERVICE_DATA_RELAY, SERVICE_EMBEDDING, SERVICE_FILE_TRANSFORM,
    SERVICE_GENERAL_COMPUTE, SERVICE_IMAGE_GEN, SERVICE_IOT_SENSOR, SERVICE_LLM_INFERENCE,
    SERVICE_OCR, SERVICE_SCRAPE, SERVICE_TRANSCRIBE, ServiceMode, ServicePricing, SettlementRecord,
    SplitParticipant, SplitSettlement, SplitShare, TokenEstimate, WorkerProfile, WorkerStatus,
};
pub use nostr::{DEFAULT_NOSTR_MAX_POLLS, DEFAULT_NOSTR_POLL_DELAY_MS, NostrClient};
pub use types::{
    ChatMessage, ChatReply, ChatRole, CompletionReply, InferenceBackend, SamplingConfig,
    ServerHealth,
};
#[cfg(feature = "ws")]
pub use ws::WsChatClient;

use bitos_ai_model::TransformerLM;
use bitos_ai_tokenizer::{SpecialTokenLookup, Tokenizer};

/// Unified SDK client backed by local, HTTP server, or Nostr DVM inference.
pub struct Client {
    backend: Box<dyn InferenceBackend>,
}

impl Client {
    /// Wrap any [`InferenceBackend`] implementation.
    pub fn new<B: InferenceBackend + 'static>(backend: B) -> Self {
        Self {
            backend: Box::new(backend),
        }
    }

    /// Create a client targeting a `bitos-ai-api` / OpenAI-compatible HTTP server.
    #[must_use]
    pub fn server(base_url: impl Into<String>) -> Self {
        Self::new(ServerClient::new(base_url))
    }

    /// Create a server client with a Bearer API key.
    #[must_use]
    pub fn server_with_key(base_url: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self::new(ServerClient::new(base_url).with_api_key(api_key))
    }

    /// Create a server client with a default model identifier.
    #[must_use]
    pub fn server_with_model(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self::new(ServerClient::new(base_url).with_model(model))
    }

    /// Create an in-process local inference client using a caller-supplied model and tokenizer.
    #[must_use]
    pub fn local<T>(model: TransformerLM, tokenizer: T) -> Self
    where
        T: Tokenizer + SpecialTokenLookup + Send + Sync + 'static,
    {
        Self::new(LocalClient::new("bitos-local", model, tokenizer))
    }

    /// Create an in-process local inference client with an explicit model identifier.
    #[must_use]
    pub fn local_named<T>(model_id: impl Into<String>, model: TransformerLM, tokenizer: T) -> Self
    where
        T: Tokenizer + SpecialTokenLookup + Send + Sync + 'static,
    {
        Self::new(LocalClient::new(model_id, model, tokenizer))
    }

    /// Create a local inference client backed by the tiny deterministic demo model.
    pub fn local_demo() -> SdkResult<Self> {
        Ok(Self::new(LocalClient::demo()?))
    }

    /// Create a client targeting a NIP-90 DVM over `pool`.
    #[must_use]
    pub fn nostr<T: RelayTransport + 'static>(
        pool: RelayPool<T>,
        keys: NostrKeypair,
        model_name: impl Into<String>,
        target_provider: Option<String>,
    ) -> Self {
        Self::new(NostrClient::new(pool, keys, model_name, target_provider))
    }

    /// Create a NIP-90 DVM client backed by an in-memory relay bus (useful for local/testing).
    pub fn nostr_in_memory(
        keys: NostrKeypair,
        model_name: impl Into<String>,
        target_provider: Option<String>,
    ) -> SdkResult<Self> {
        let pool = RelayPool::new(
            vec!["wss://relay.bitos.local".to_owned()],
            InMemoryRelayBus::new(),
        )
        .map_err(|err| SdkError::Nostr(err.to_string()))?;
        Ok(Self::nostr(pool, keys, model_name, target_provider))
    }

    /// Borrow the underlying backend.
    #[must_use]
    pub fn backend(&self) -> &dyn InferenceBackend {
        self.backend.as_ref()
    }

    /// Mutably borrow the underlying backend.
    pub fn backend_mut(&mut self) -> &mut dyn InferenceBackend {
        self.backend.as_mut()
    }

    /// Active model identifier/label.
    #[must_use]
    pub fn model_id(&self) -> &str {
        self.backend.model_id()
    }

    /// Ergonomic single-turn chat: sends one user message with default sampling.
    pub fn chat(&mut self, prompt: &str, max_tokens: usize) -> SdkResult<ChatReply> {
        let config = SamplingConfig {
            max_new_tokens: max_tokens,
            ..SamplingConfig::default()
        };
        self.chat_messages(&[ChatMessage::user(prompt)], &config)
    }

    /// Execute a multi-turn chat completion with explicit sampling configuration.
    pub fn chat_messages(
        &mut self,
        messages: &[ChatMessage],
        config: &SamplingConfig,
    ) -> SdkResult<ChatReply> {
        self.backend.chat_messages(messages, config)
    }

    /// Execute a raw prompt completion with explicit sampling configuration.
    pub fn complete(
        &mut self,
        prompt: &str,
        config: &SamplingConfig,
    ) -> SdkResult<CompletionReply> {
        self.backend.complete(prompt, config)
    }

    /// Stream a chat completion, invoking `on_chunk` for each UTF-8 delta.
    pub fn stream_chat(
        &mut self,
        messages: &[ChatMessage],
        config: &SamplingConfig,
        on_chunk: &mut dyn FnMut(&str) -> SdkResult<()>,
    ) -> SdkResult<ChatReply> {
        self.backend.stream_chat(messages, config, on_chunk)
    }

    /// Ergonomic single-turn streaming chat with default sampling.
    pub fn stream_prompt(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        on_chunk: &mut dyn FnMut(&str) -> SdkResult<()>,
    ) -> SdkResult<ChatReply> {
        let config = SamplingConfig {
            max_new_tokens: max_tokens,
            ..SamplingConfig::default()
        };
        self.stream_chat(&[ChatMessage::user(prompt)], &config, on_chunk)
    }

    /// List model identifiers exposed by the backend.
    pub fn models(&mut self) -> SdkResult<Vec<String>> {
        self.backend.list_models()
    }
}

impl From<ServerClient> for Client {
    fn from(client: ServerClient) -> Self {
        Self::new(client)
    }
}

impl<T> From<LocalClient<T>> for Client
where
    T: Tokenizer + SpecialTokenLookup + Send + Sync + 'static,
{
    fn from(client: LocalClient<T>) -> Self {
        Self::new(client)
    }
}

impl<T: RelayTransport + 'static> From<NostrClient<T>> for Client {
    fn from(client: NostrClient<T>) -> Self {
        Self::new(client)
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::Duration;

    use bitos_ai_net::nostr::DvmProvider;

    use super::*;

    fn spawn_json_server(
        status: &'static str,
        body: &'static str,
        captured: Arc<Mutex<String>>,
    ) -> (String, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut buf = Vec::new();
            let mut tmp = [0u8; 1024];
            loop {
                let n = stream.read(&mut tmp).unwrap();
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                let text = String::from_utf8_lossy(&buf);
                if let Some(idx) = text.find("\r\n\r\n") {
                    let headers = &text[..idx];
                    let content_len = headers
                        .lines()
                        .find_map(|line| {
                            let lower = line.to_ascii_lowercase();
                            lower
                                .strip_prefix("content-length:")
                                .and_then(|v| v.trim().parse::<usize>().ok())
                        })
                        .unwrap_or(0);
                    if buf.len() >= idx + 4 + content_len {
                        break;
                    }
                }
            }
            *captured.lock().unwrap() = String::from_utf8_lossy(&buf).to_string();
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(response.as_bytes()).unwrap();
            stream.flush().unwrap();
        });
        (addr, handle)
    }

    #[test]
    fn local_quickstart_chat_complete_stream_and_models_under_ten_lines() {
        // < 10 lines of actual usage code.
        let mut client = Client::local_demo().unwrap();
        let reply = client.chat("Hello BitOS", 4).unwrap();
        assert_eq!(client.model_id(), "bitos-nano-local");
        assert_eq!(reply.model, "bitos-nano-local");
        assert!(matches!(reply.finish_reason.as_str(), "stop" | "length"));
        assert!(reply.completion_tokens <= 4);

        let completion = client
            .complete(
                "Hello",
                &SamplingConfig {
                    temperature: 0.0,
                    max_new_tokens: 4,
                    ..SamplingConfig::default()
                },
            )
            .unwrap();
        assert_eq!(completion.model, "bitos-nano-local");
        let mut streamed = String::new();
        let stream_reply = client
            .stream_prompt("Stream", 4, &mut |delta| {
                streamed.push_str(delta);
                Ok(())
            })
            .unwrap();
        assert_eq!(streamed, stream_reply.text);
        assert_eq!(
            client.models().unwrap(),
            vec!["bitos-nano-local".to_owned()]
        );
    }

    #[test]
    fn server_quickstart_chat_parses_openai_reply() {
        let body = r#"{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"bitos-remote","choices":[{"index":0,"message":{"role":"assistant","content":"hello from server"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}"#;
        let captured = Arc::new(Mutex::new(String::new()));
        let (addr, handle) = spawn_json_server("200 OK", body, Arc::clone(&captured));

        // < 10 lines of actual usage code.
        let mut client = Client::server_with_key(format!("http://{addr}"), "secret-key");
        let reply = client.chat("Hello server", 8).unwrap();
        assert_eq!(reply.text, "hello from server");
        assert_eq!(reply.model, "bitos-remote");
        assert_eq!(reply.prompt_tokens, 5);
        assert_eq!(reply.completion_tokens, 3);
        assert_eq!(reply.finish_reason, "stop");

        handle.join().unwrap();
        let request = captured.lock().unwrap();
        assert!(request.contains("POST /v1/chat/completions HTTP/1.1"));
        assert!(request.contains("Authorization: Bearer secret-key"));
        assert!(request.contains("\"content\":\"Hello server\""));
    }

    #[test]
    fn nostr_quickstart_chat_routes_through_nip90_dvm() {
        let bus = InMemoryRelayBus::new();
        let relay_urls = vec!["wss://relay.bitos.local".to_owned()];
        let client_pool = RelayPool::new(relay_urls.clone(), bus.clone()).unwrap();
        let provider_pool = RelayPool::new(relay_urls, bus).unwrap();

        let client_keys = NostrKeypair::generate_seeded(11);
        let provider_keys = NostrKeypair::generate_seeded(22);
        let provider = DvmProvider::new(provider_keys.clone(), provider_pool);
        let provider_handle = thread::spawn(move || {
            for _ in 0..100 {
                let requests = provider.poll_requests().unwrap();
                if let Some(req) = requests.into_iter().next() {
                    provider
                        .process_request(&req, |_| Ok("hello from nostr dvm".to_owned()))
                        .unwrap();
                    return;
                }
                thread::sleep(Duration::from_millis(5));
            }
        });

        // < 10 lines of actual usage code.
        let mut client = Client::nostr(
            client_pool,
            client_keys,
            "bitos-dvm-nano",
            Some(provider_keys.pubkey_hex()),
        );
        let reply = client.chat("Hello Nostr", 16).unwrap();
        assert_eq!(reply.text, "hello from nostr dvm");
        assert_eq!(reply.model, "bitos-dvm-nano");
        assert_eq!(reply.finish_reason, "stop");
        assert_eq!(client.models().unwrap(), vec!["bitos-dvm-nano".to_owned()]);

        provider_handle.join().unwrap();
    }

    #[test]
    fn client_supports_from_conversions_and_backend_access() {
        let backend = LocalClient::demo().unwrap();
        let mut client = Client::from(backend);
        assert_eq!(client.backend().model_id(), "bitos-nano-local");
        assert_eq!(client.backend_mut().model_id(), "bitos-nano-local");
        let server = ServerClient::new("http://127.0.0.1:8080").with_model("custom-model");
        let client = Client::from(server);
        assert_eq!(client.model_id(), "custom-model");
    }
}
