//! Nostr NIP-90 DVM [`InferenceBackend`] adapter (T-11.4).
//!
//! Submits text generation jobs (`kind: 5050`) to a relay pool using
//! [`DvmClient`], aggregates streaming feedback (`kind: 7000`), and returns the
//! final job result (`kind: 6050`).

use std::time::Duration;

use bitos_ai_net::nostr::{DvmClient, NostrKeypair, RelayPool, RelayTransport};
use bitos_ai_tokenizer::ChatTemplate;

use crate::error::{SdkError, SdkResult};
use crate::types::{ChatMessage, ChatReply, CompletionReply, InferenceBackend, SamplingConfig};

/// Default maximum number of NIP-90 response polls before timing out.
pub const DEFAULT_NOSTR_MAX_POLLS: usize = 500;
/// Default delay between NIP-90 response polls in milliseconds.
pub const DEFAULT_NOSTR_POLL_DELAY_MS: u64 = 10;

/// [`InferenceBackend`] backed by a remote Nostr NIP-90 DVM provider.
pub struct NostrClient<T: RelayTransport> {
    client: DvmClient<T>,
    model_name: String,
    target_provider: Option<String>,
    max_polls: usize,
    poll_delay_ms: u64,
}

impl<T: RelayTransport> NostrClient<T> {
    /// Create a Nostr DVM backend targeting an optional provider public key.
    #[must_use]
    pub fn new(
        pool: RelayPool<T>,
        keys: NostrKeypair,
        model_name: impl Into<String>,
        target_provider: Option<String>,
    ) -> Self {
        Self {
            client: DvmClient::new(keys, pool),
            model_name: model_name.into(),
            target_provider,
            max_polls: DEFAULT_NOSTR_MAX_POLLS,
            poll_delay_ms: DEFAULT_NOSTR_POLL_DELAY_MS,
        }
    }

    /// Override the response polling budget and delay (useful for tests and tuning).
    #[must_use]
    pub const fn with_polling(mut self, max_polls: usize, poll_delay_ms: u64) -> Self {
        self.max_polls = max_polls;
        self.poll_delay_ms = poll_delay_ms;
        self
    }

    /// Configured model identifier sent to the DVM provider.
    #[must_use]
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// Submit `prompt` as a NIP-90 job and poll until a result or timeout.
    fn request_completion(&self, prompt: &str, config: &SamplingConfig) -> SdkResult<String> {
        let request_id = self
            .client
            .submit_text_job(
                prompt,
                Some(&self.model_name),
                Some(config.max_new_tokens),
                self.target_provider.as_deref(),
            )
            .map_err(|err| SdkError::Nostr(format!("submit NIP-90 job failed: {err}")))?;

        let mut streamed = String::new();
        for _ in 0..self.max_polls.max(1) {
            let (feedbacks, results) = self
                .client
                .poll_responses(&request_id)
                .map_err(|err| SdkError::Nostr(format!("poll NIP-90 responses failed: {err}")))?;

            for feedback in feedbacks {
                if !feedback.partial_content.is_empty() {
                    streamed.push_str(&feedback.partial_content);
                }
            }

            if let Some(result) = results.into_iter().next() {
                let text = if result.output_text.is_empty() {
                    streamed.clone()
                } else {
                    result.output_text
                };
                return Ok(text);
            }

            if self.poll_delay_ms > 0 {
                std::thread::sleep(Duration::from_millis(self.poll_delay_ms));
            }
        }

        if streamed.is_empty() {
            Err(SdkError::Nostr(format!(
                "timed out waiting for NIP-90 result for request {request_id}"
            )))
        } else {
            Ok(streamed)
        }
    }
}

impl<T: RelayTransport + 'static> InferenceBackend for NostrClient<T> {
    fn model_id(&self) -> &str {
        self.model_name.as_str()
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
        let prompt = ChatTemplate::new().render_prompt(messages, true);
        let text = self.request_completion(&prompt, config)?;
        Ok(ChatReply {
            text,
            model: self.model_name.clone(),
            prompt_tokens: 0,
            completion_tokens: 0,
            finish_reason: "stop".to_owned(),
        })
    }

    fn complete(&mut self, prompt: &str, config: &SamplingConfig) -> SdkResult<CompletionReply> {
        if prompt.is_empty() {
            return Err(SdkError::InvalidInput(
                "prompt must not be empty".to_owned(),
            ));
        }
        let text = self.request_completion(prompt, config)?;
        Ok(CompletionReply {
            text,
            model: self.model_name.clone(),
            prompt_tokens: 0,
            completion_tokens: 0,
            finish_reason: "stop".to_owned(),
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
        Ok(vec![self.model_name.clone()])
    }
}

#[cfg(test)]
mod tests {
    use std::thread;

    use bitos_ai_net::nostr::{DvmProvider, InMemoryRelayBus, NostrFilter, RelayTransport};

    use super::*;

    const RELAY_URL: &str = "wss://relay.bitos.local";

    fn relay_pool(bus: &InMemoryRelayBus) -> RelayPool<InMemoryRelayBus> {
        RelayPool::new(vec![RELAY_URL.to_owned()], bus.clone()).expect("relay pool")
    }

    fn sampling_config() -> SamplingConfig {
        SamplingConfig {
            temperature: 0.0,
            max_new_tokens: 16,
            ..SamplingConfig::default()
        }
    }

    fn spawn_provider(
        bus: InMemoryRelayBus,
        provider_keys: NostrKeypair,
        expected_prompt: &'static str,
        reply: &'static str,
    ) -> thread::JoinHandle<()> {
        thread::spawn(move || {
            let provider = DvmProvider::new(provider_keys, relay_pool(&bus));
            for _ in 0..50 {
                if let Ok(requests) = provider.poll_requests()
                    && let Some(req) = requests
                        .iter()
                        .find(|req| req.prompt.contains(expected_prompt))
                {
                    provider
                        .process_request(req, |_| Ok(reply.to_owned()))
                        .expect("process NIP-90 request");
                    return;
                }
                thread::sleep(Duration::from_millis(5));
            }
        })
    }

    #[test]
    fn nostr_client_roundtrip_chat_complete_stream_and_models() {
        let bus = InMemoryRelayBus::new();
        let client_keys = NostrKeypair::generate_seeded(11);
        let provider_keys = NostrKeypair::generate_seeded(22);
        let provider_pubkey = provider_keys.pubkey_hex();

        let mut client = NostrClient::new(
            relay_pool(&bus),
            client_keys,
            "bitos-dvm-nano",
            Some(provider_pubkey),
        )
        .with_polling(200, 5);

        let config = sampling_config();

        // Chat roundtrip.
        let handle = spawn_provider(
            bus.clone(),
            provider_keys.clone(),
            "Hello Nostr",
            "nostr sdk reply",
        );
        let chat = client
            .chat_messages(&[ChatMessage::user("Hello Nostr")], &config)
            .expect("chat reply");
        handle.join().expect("provider thread");
        assert_eq!(chat.text, "nostr sdk reply");
        assert_eq!(chat.model, "bitos-dvm-nano");
        assert_eq!(chat.finish_reason, "stop");
        assert_eq!(chat.prompt_tokens, 0);
        assert_eq!(chat.completion_tokens, 0);

        // Raw completion roundtrip.
        let handle = spawn_provider(
            bus.clone(),
            provider_keys.clone(),
            "Hello prompt",
            "nostr sdk reply",
        );
        let completion = client
            .complete("Hello prompt", &config)
            .expect("completion reply");
        handle.join().expect("provider thread");
        assert_eq!(completion.text, "nostr sdk reply");
        assert_eq!(completion.model, "bitos-dvm-nano");
        assert_eq!(completion.finish_reason, "stop");
        assert_eq!(completion.prompt_tokens, 0);
        assert_eq!(completion.completion_tokens, 0);

        // Streaming chat collects the final chunk.
        let handle = spawn_provider(bus.clone(), provider_keys, "Hello stream", "streamed reply");
        let mut chunks = String::new();
        let streamed = client
            .stream_chat(
                &[ChatMessage::user("Hello stream")],
                &config,
                &mut |chunk| {
                    chunks.push_str(chunk);
                    Ok(())
                },
            )
            .expect("stream reply");
        handle.join().expect("provider thread");
        assert_eq!(streamed.text, "streamed reply");
        assert_eq!(chunks, streamed.text);

        assert_eq!(
            client.list_models().expect("models"),
            vec!["bitos-dvm-nano"]
        );
        assert_eq!(client.model_id(), "bitos-dvm-nano");
        assert_eq!(client.model_name(), "bitos-dvm-nano");
    }

    #[test]
    fn nostr_client_times_out_without_provider() {
        let bus = InMemoryRelayBus::new();
        let mut client = NostrClient::new(
            relay_pool(&bus),
            NostrKeypair::generate_seeded(1),
            "bitos-dvm-nano",
            None,
        )
        .with_polling(2, 0);

        let err = client
            .complete("Hi", &sampling_config())
            .expect_err("should time out");
        let message = err.to_string();
        assert!(message.contains("timed out"), "unexpected error: {message}");
        assert!(message.contains("NIP-90"), "unexpected error: {message}");
    }

    #[test]
    fn nostr_client_rejects_empty_input_without_publishing() {
        let bus = InMemoryRelayBus::new();
        let mut client = NostrClient::new(
            relay_pool(&bus),
            NostrKeypair::generate_seeded(1),
            "bitos-dvm-nano",
            None,
        )
        .with_polling(1, 0);
        let config = sampling_config();

        let err = client
            .complete("", &config)
            .expect_err("empty prompt must fail");
        assert!(matches!(err, SdkError::InvalidInput(_)), "got {err:?}");

        let err = client
            .chat_messages(&[], &config)
            .expect_err("empty messages must fail");
        assert!(matches!(err, SdkError::InvalidInput(_)), "got {err:?}");

        let published = bus.query(&NostrFilter::default()).expect("query relay bus");
        assert!(published.is_empty(), "no events should be published");
    }

    #[test]
    fn nostr_client_zero_poll_budget_still_polls_once() {
        let bus = InMemoryRelayBus::new();
        let mut client = NostrClient::new(
            relay_pool(&bus),
            NostrKeypair::generate_seeded(1),
            "bitos-dvm-nano",
            None,
        )
        .with_polling(0, 0);

        let err = client
            .complete("Hi", &sampling_config())
            .expect_err("should time out");
        assert!(err.to_string().contains("timed out"), "got {err}");
    }
}
