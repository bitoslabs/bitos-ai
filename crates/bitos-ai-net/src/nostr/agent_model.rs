//! Nostr-hosted NIP-90 DVM [`AgentModel`] adapter (T-11.3).

use std::thread;
use std::time::Duration;

use bitos_ai_infer::agent::runtime::AgentModel;
use bitos_ai_infer::{InferError, InferResult};
use bitos_ai_tokenizer::{ChatMessage, ChatTemplate};

use crate::nostr::dvm::DvmClient;
use crate::nostr::relay_pool::RelayTransport;

/// Default maximum DVM response polling attempts.
pub const DEFAULT_NOSTR_AGENT_MAX_POLLS: usize = 200;

/// Default delay between DVM response polls (milliseconds).
const DEFAULT_NOSTR_AGENT_POLL_DELAY_MS: u64 = 100;

/// Nostr NIP-90 DVM-hosted [`AgentModel`] adapter.
pub struct NostrAgentModel<T: RelayTransport> {
    client: DvmClient<T>,
    model_name: String,
    target_provider: Option<String>,
    max_polls: usize,
    poll_delay_ms: u64,
}

impl<T: RelayTransport> NostrAgentModel<T> {
    /// Wrap a [`DvmClient`] targeting `model_name` (optionally directed at one provider pubkey).
    #[must_use]
    pub fn new(
        client: DvmClient<T>,
        model_name: impl Into<String>,
        target_provider: Option<String>,
    ) -> Self {
        Self {
            client,
            model_name: model_name.into(),
            target_provider,
            max_polls: DEFAULT_NOSTR_AGENT_MAX_POLLS,
            poll_delay_ms: DEFAULT_NOSTR_AGENT_POLL_DELAY_MS,
        }
    }

    /// Configure maximum poll attempts and delay between polls (milliseconds).
    #[must_use]
    pub const fn with_polling(mut self, max_polls: usize, poll_delay_ms: u64) -> Self {
        self.max_polls = max_polls;
        self.poll_delay_ms = poll_delay_ms;
        self
    }

    /// Borrow the configured DVM model name.
    #[must_use]
    pub fn model_name(&self) -> &str {
        &self.model_name
    }
}

impl<T: RelayTransport> AgentModel for NostrAgentModel<T> {
    fn complete(&mut self, messages: &[ChatMessage], max_new_tokens: usize) -> InferResult<String> {
        let prompt = ChatTemplate::new().render_prompt(messages, true);
        let request_id = self
            .client
            .submit_text_job(
                &prompt,
                Some(&self.model_name),
                Some(max_new_tokens),
                self.target_provider.as_deref(),
            )
            .map_err(|err| InferError::Agent(format!("Nostr DVM submit failed: {err}")))?;

        let mut streamed = String::new();
        for _ in 0..self.max_polls.max(1) {
            let (feedbacks, results) = self
                .client
                .poll_responses(&request_id)
                .map_err(|err| InferError::Agent(format!("Nostr DVM poll failed: {err}")))?;

            for feedback in feedbacks {
                if !feedback.partial_content.is_empty() {
                    streamed.push_str(&feedback.partial_content);
                }
            }

            if let Some(result) = results.into_iter().next() {
                return Ok(if result.output_text.is_empty() {
                    streamed
                } else {
                    result.output_text
                });
            }

            if self.poll_delay_ms > 0 {
                thread::sleep(Duration::from_millis(self.poll_delay_ms));
            }
        }

        if streamed.is_empty() {
            Err(InferError::Agent(format!(
                "no NIP-90 DVM result for request {request_id}"
            )))
        } else {
            Ok(streamed)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::nostr::dvm::DvmProvider;
    use crate::nostr::keys::NostrKeypair;
    use crate::nostr::relay_pool::{InMemoryRelayBus, RelayPool};

    #[test]
    fn nostr_agent_model_completes_roundtrip_through_dvm_provider() {
        let bus = InMemoryRelayBus::new();
        let relays = vec!["wss://relay.bitos.local".to_owned()];

        let client_keys = NostrKeypair::generate_seeded(701);
        let provider_keys = NostrKeypair::generate_seeded(702);
        let provider_pubkey = provider_keys.pubkey_hex();

        let provider = DvmProvider::new(
            provider_keys,
            RelayPool::new(relays.clone(), bus.clone()).unwrap(),
        );

        let provider_thread = thread::spawn(move || {
            for _ in 0..50 {
                let pending = provider.poll_requests().unwrap();
                if let Some(request) = pending.first() {
                    provider
                        .process_request(request, |_| Ok("agent reply from nostr".to_owned()))
                        .unwrap();
                    return;
                }
                thread::sleep(Duration::from_millis(5));
            }
        });

        let client = DvmClient::new(client_keys, RelayPool::new(relays, bus).unwrap());
        let mut model = NostrAgentModel::new(client, "bitos-dvm-nano", Some(provider_pubkey))
            .with_polling(200, 5);
        assert_eq!(model.model_name(), "bitos-dvm-nano");

        let output = model.complete(&[ChatMessage::user("Hi")], 32).unwrap();
        provider_thread.join().unwrap();
        assert_eq!(output, "agent reply from nostr");
    }

    #[test]
    fn nostr_agent_model_times_out_without_provider() {
        let bus = InMemoryRelayBus::new();
        let relays = vec!["wss://relay.bitos.local".to_owned()];
        let client = DvmClient::new(
            NostrKeypair::generate_seeded(703),
            RelayPool::new(relays, bus).unwrap(),
        );
        let mut model = NostrAgentModel::new(client, "bitos-dvm-nano", None).with_polling(2, 0);

        let err = model.complete(&[ChatMessage::user("Hi")], 16).unwrap_err();
        assert!(err.to_string().contains("no NIP-90 DVM result"));
    }

    #[test]
    fn nostr_agent_model_exposes_model_name() {
        let bus = InMemoryRelayBus::new();
        let relays = vec!["wss://relay.bitos.local".to_owned()];
        let client = DvmClient::new(
            NostrKeypair::generate_seeded(704),
            RelayPool::new(relays, bus).unwrap(),
        );
        let model = NostrAgentModel::new(client, "bitos-nano-q4", None);
        assert_eq!(model.model_name(), "bitos-nano-q4");
        assert_eq!(DEFAULT_NOSTR_AGENT_MAX_POLLS, 200);
    }
}
