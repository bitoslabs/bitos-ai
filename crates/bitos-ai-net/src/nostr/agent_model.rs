//! Nostr-hosted NIP-90 DVM [`AgentModel`] adapter (T-11.3).

use std::thread;
use std::time::Duration;

use bitos_ai_infer::agent::runtime::AgentModel;
use bitos_ai_infer::{InferError, InferResult};
use bitos_ai_tokenizer::{ChatMessage, ChatTemplate};

use crate::nostr::dvm::DvmClient;
use crate::nostr::keys::{NostrKeypair, from_hex_32, to_hex};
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
    require_nip44: bool,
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
            require_nip44: false,
            max_polls: DEFAULT_NOSTR_AGENT_MAX_POLLS,
            poll_delay_ms: DEFAULT_NOSTR_AGENT_POLL_DELAY_MS,
        }
    }

    /// Require NIP-44 encrypted requests (also automatically enabled when a target provider is set).
    #[must_use]
    pub const fn with_require_nip44(mut self, require_nip44: bool) -> Self {
        self.require_nip44 = require_nip44;
        self
    }

    /// Returns `true` if this model requires NIP-44 encrypted DVM requests.
    #[must_use]
    pub const fn requires_nip44(&self) -> bool {
        self.require_nip44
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
        let encrypt = self.require_nip44 || self.target_provider.is_some();
        let request_id = if encrypt {
            let target = self.target_provider.as_deref().ok_or_else(|| {
                InferError::Agent(
                    "Nostr DVM NIP-44 encryption requires a target provider pubkey or npub (--npub)"
                        .to_owned(),
                )
            })?;
            let provider_hex = resolve_provider_pubkey_hex(target)?;
            self.client
                .submit_text_job_encrypted(
                    &provider_hex,
                    &prompt,
                    Some(&self.model_name),
                    Some(max_new_tokens),
                    Some(&provider_hex),
                )
                .map_err(|err| InferError::Agent(format!("Nostr DVM submit failed: {err}")))?
        } else {
            self.client
                .submit_text_job(
                    &prompt,
                    Some(&self.model_name),
                    Some(max_new_tokens),
                    self.target_provider.as_deref(),
                )
                .map_err(|err| InferError::Agent(format!("Nostr DVM submit failed: {err}")))?
        };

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

fn resolve_provider_pubkey_hex(target: &str) -> InferResult<String> {
    let trimmed = target.trim();
    if trimmed.starts_with("npub1") {
        NostrKeypair::decode_npub(trimmed)
            .map(|bytes| to_hex(&bytes))
            .map_err(|err| {
                InferError::Agent(format!(
                    "invalid NIP-44 target provider npub `{target}`: {err}"
                ))
            })
    } else {
        from_hex_32(trimmed)
            .map(|bytes| to_hex(&bytes))
            .map_err(|err| {
                InferError::Agent(format!(
                    "invalid NIP-44 target provider pubkey hex `{target}`: {err}"
                ))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::nostr::dvm::{DvmProvider, KIND_DVM_TEXT_GEN_REQUEST};
    use crate::nostr::event::NostrFilter;
    use crate::nostr::keys::NostrKeypair;
    use crate::nostr::relay_pool::{InMemoryRelayBus, RelayPool, RelayTransport};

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
    fn nostr_agent_model_encrypts_roundtrip_for_nip44_provider_via_npub() {
        let bus = InMemoryRelayBus::new();
        let relays = vec!["wss://relay.bitos.local".to_owned()];

        let client_keys = NostrKeypair::generate_seeded(801);
        let provider_keys = NostrKeypair::generate_seeded(802);
        let provider_pubkey = provider_keys.pubkey_hex();
        let provider_npub = provider_keys.npub().unwrap();

        let provider = DvmProvider::new(
            provider_keys,
            RelayPool::new(relays.clone(), bus.clone()).unwrap(),
        )
        .with_require_nip44(true);
        assert!(provider.requires_nip44());

        let expected_prompt =
            ChatTemplate::new().render_prompt(&[ChatMessage::user("TOP SECRET QUESTION")], true);
        let handler_prompt = expected_prompt.clone();

        let provider_thread = thread::spawn(move || {
            for _ in 0..100 {
                let pending = provider.poll_requests().unwrap();
                if let Some(request) = pending.first() {
                    assert!(request.encrypted);
                    provider
                        .process_request(request, |req| {
                            assert_eq!(req.prompt, handler_prompt);
                            Ok("encrypted agent reply".to_owned())
                        })
                        .unwrap();
                    return;
                }
                thread::sleep(Duration::from_millis(5));
            }
        });

        let client = DvmClient::new(client_keys, RelayPool::new(relays, bus.clone()).unwrap());
        let mut model = NostrAgentModel::new(client, "bitos-dvm-nano", Some(provider_npub))
            .with_polling(200, 5)
            .with_require_nip44(true);
        assert!(model.requires_nip44());

        let output = model
            .complete(&[ChatMessage::user("TOP SECRET QUESTION")], 32)
            .unwrap();
        provider_thread.join().unwrap();
        assert_eq!(output, "encrypted agent reply");

        let raw_requests = bus
            .query(&NostrFilter {
                kinds: Some(vec![KIND_DVM_TEXT_GEN_REQUEST]),
                ..NostrFilter::default()
            })
            .unwrap();
        assert_eq!(raw_requests.len(), 1);
        let raw_request = &raw_requests[0];
        assert_eq!(raw_request.content, "");
        assert_eq!(raw_request.first_tag_value("encrypted"), Some("nip44"));
        assert_eq!(
            raw_request.first_tag_value("p"),
            Some(provider_pubkey.as_str())
        );
        let raw_input = raw_request.first_tag_value("i").unwrap();
        assert_ne!(raw_input, expected_prompt);
        assert!(!raw_input.contains("TOP SECRET QUESTION"));
    }

    #[test]
    fn nostr_agent_model_require_nip44_without_target_provider_errors() {
        let bus = InMemoryRelayBus::new();
        let relays = vec!["wss://relay.bitos.local".to_owned()];
        let client = DvmClient::new(
            NostrKeypair::generate_seeded(803),
            RelayPool::new(relays, bus).unwrap(),
        );
        let mut model = NostrAgentModel::new(client, "bitos-dvm-nano", None)
            .with_polling(2, 0)
            .with_require_nip44(true);

        let err = model
            .complete(&[ChatMessage::user("Hi")], 16)
            .unwrap_err()
            .to_string();
        assert!(err.contains("NIP-44"), "unexpected error: {err}");
        assert!(err.contains("provider"), "unexpected error: {err}");
        assert!(err.contains("--npub"), "unexpected error: {err}");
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
