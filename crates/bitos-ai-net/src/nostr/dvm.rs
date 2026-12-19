//! NIP-90 Data Vending Machine (DVM) AI Provider & Client (`kind: 5050`, `7000`, `6050`) (T-09.2).

use crate::error::{NetError, NetResult};
use crate::nostr::event::{NostrEvent, NostrFilter};
use crate::nostr::keys::{NostrKeypair, from_hex_32, to_hex};
use crate::nostr::nip44::{Nip44Cipher, x25519_pubkey};
use crate::nostr::relay_pool::{RelayPool, RelayTransport};

/// NIP-90 Text Generation Job Request kind.
pub const KIND_DVM_TEXT_GEN_REQUEST: u16 = 5050;
/// NIP-90 Text Generation Job Result kind.
pub const KIND_DVM_TEXT_GEN_RESULT: u16 = 6050;
/// NIP-90 Job Status / Streaming Feedback kind.
pub const KIND_DVM_JOB_FEEDBACK: u16 = 7000;

/// Returns `true` when the event declares a NIP-44 encrypted payload.
#[must_use]
fn is_encrypted_event(event: &NostrEvent) -> bool {
    event
        .first_tag_value("encrypted")
        .is_some_and(|v| v.eq_ignore_ascii_case("nip44"))
}

/// Extract encryption metadata from an event, validating the `x25519` sender key when encrypted.
fn parse_encryption_metadata(event: &NostrEvent, label: &str) -> NetResult<(bool, Option<String>)> {
    if !is_encrypted_event(event) {
        return Ok((false, None));
    }
    let hex = event
        .first_tag_value("x25519")
        .ok_or_else(|| NetError::Nostr(format!("encrypted NIP-90 {label} missing `x25519` tag")))?;
    from_hex_32(hex).map_err(|err| {
        NetError::Nostr(format!(
            "encrypted NIP-90 {label} has invalid `x25519` tag: {err}"
        ))
    })?;
    Ok((true, Some(hex.to_owned())))
}

/// Parsed NIP-90 text generation request (`kind: 5050`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DvmTextRequest {
    pub event_id: String,
    pub client_pubkey: String,
    pub prompt: String,
    pub model: Option<String>,
    pub max_tokens: Option<usize>,
    pub encrypted: bool,
    pub client_x25519_pubkey: Option<String>,
}

impl DvmTextRequest {
    /// Build and sign a NIP-90 `kind: 5050` text generation request event.
    pub fn build_event(
        client_keys: &NostrKeypair,
        prompt: &str,
        model: Option<&str>,
        max_tokens: Option<usize>,
        target_provider_pubkey: Option<&str>,
    ) -> NetResult<NostrEvent> {
        if prompt.is_empty() {
            return Err(NetError::Nostr("DVM prompt must not be empty".into()));
        }
        let mut tags = vec![vec!["i".to_owned(), prompt.to_owned(), "text".to_owned()]];
        if let Some(m) = model {
            tags.push(vec!["param".to_owned(), "model".to_owned(), m.to_owned()]);
        }
        if let Some(mt) = max_tokens {
            tags.push(vec![
                "param".to_owned(),
                "max_tokens".to_owned(),
                mt.to_string(),
            ]);
        }
        if let Some(provider_pk) = target_provider_pubkey {
            tags.push(vec!["p".to_owned(), provider_pk.to_owned()]);
        }
        NostrEvent::new_signed(client_keys, KIND_DVM_TEXT_GEN_REQUEST, tags, "")
    }

    /// Build and sign a NIP-44 encrypted NIP-90 `kind: 5050` request event.
    pub fn build_encrypted_event(
        client_keys: &NostrKeypair,
        provider_x25519_pub_hex: &str,
        prompt: &str,
        model: Option<&str>,
        max_tokens: Option<usize>,
        target_provider_pubkey: Option<&str>,
    ) -> NetResult<NostrEvent> {
        if prompt.is_empty() {
            return Err(NetError::Nostr("DVM prompt must not be empty".into()));
        }
        let peer_x25519 = from_hex_32(provider_x25519_pub_hex)?;
        let cipher = Nip44Cipher::between(client_keys, &peer_x25519);
        let ciphertext = cipher.encrypt(prompt)?;

        let client_x25519_pub = x25519_pubkey(client_keys);
        let client_x25519_hex = to_hex(&client_x25519_pub);

        let mut tags = vec![vec!["i".to_owned(), ciphertext, "text".to_owned()]];
        if let Some(m) = model {
            tags.push(vec!["param".to_owned(), "model".to_owned(), m.to_owned()]);
        }
        if let Some(mt) = max_tokens {
            tags.push(vec![
                "param".to_owned(),
                "max_tokens".to_owned(),
                mt.to_string(),
            ]);
        }
        if let Some(provider_pk) = target_provider_pubkey {
            tags.push(vec!["p".to_owned(), provider_pk.to_owned()]);
        }
        tags.push(vec!["encrypted".to_owned(), "nip44".to_owned()]);
        tags.push(vec!["x25519".to_owned(), client_x25519_hex]);

        NostrEvent::new_signed(client_keys, KIND_DVM_TEXT_GEN_REQUEST, tags, "")
    }

    /// Parse a `DvmTextRequest` from a received `kind: 5050` [`NostrEvent`].
    pub fn from_event(event: &NostrEvent) -> NetResult<Self> {
        if event.kind != KIND_DVM_TEXT_GEN_REQUEST {
            return Err(NetError::Nostr(format!(
                "expected DVM request kind {KIND_DVM_TEXT_GEN_REQUEST}, got {}",
                event.kind
            )));
        }
        let prompt = event
            .first_tag_value("i")
            .ok_or_else(|| NetError::Nostr("NIP-90 request missing `i` input tag".into()))?
            .to_owned();
        let (encrypted, client_x25519_pubkey) = parse_encryption_metadata(event, "request")?;

        let mut model = None;
        let mut max_tokens = None;
        for tag in &event.tags {
            if tag.first().map(String::as_str) == Some("param")
                && let (Some(k), Some(v)) = (tag.get(1), tag.get(2))
            {
                match k.as_str() {
                    "model" => model = Some(v.clone()),
                    "max_tokens" => max_tokens = v.parse::<usize>().ok(),
                    _ => {}
                }
            }
        }

        Ok(Self {
            event_id: event.id.clone(),
            client_pubkey: event.pubkey.clone(),
            prompt,
            model,
            max_tokens,
            encrypted,
            client_x25519_pubkey,
        })
    }
}

/// NIP-90 streaming feedback event (`kind: 7000`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DvmFeedback {
    pub request_id: String,
    pub status: String,
    pub partial_content: String,
    pub encrypted: bool,
    pub sender_x25519_pubkey: Option<String>,
}

impl DvmFeedback {
    /// Build and sign a NIP-90 `kind: 7000` status / streaming feedback event.
    pub fn build_event(
        provider_keys: &NostrKeypair,
        request_id: &str,
        client_pubkey: &str,
        status: &str,
        partial_content: &str,
    ) -> NetResult<NostrEvent> {
        let tags = vec![
            vec!["status".to_owned(), status.to_owned()],
            vec!["e".to_owned(), request_id.to_owned()],
            vec!["p".to_owned(), client_pubkey.to_owned()],
        ];
        NostrEvent::new_signed(provider_keys, KIND_DVM_JOB_FEEDBACK, tags, partial_content)
    }

    /// Build and sign a NIP-44 encrypted NIP-90 `kind: 7000` feedback event.
    ///
    /// Empty `plaintext_content` (e.g. "processing") is sent as empty event content
    /// with the `encrypted`/`x25519` tags still present.
    pub fn build_event_encrypted(
        provider_keys: &NostrKeypair,
        peer_x25519_pub_hex: &str,
        request_id: &str,
        client_pubkey: &str,
        status: &str,
        plaintext_content: &str,
    ) -> NetResult<NostrEvent> {
        let peer_x25519 = from_hex_32(peer_x25519_pub_hex)?;
        let content = if plaintext_content.is_empty() {
            String::new()
        } else {
            let cipher = Nip44Cipher::between(provider_keys, &peer_x25519);
            cipher.encrypt(plaintext_content)?
        };
        let provider_x25519_hex = to_hex(&x25519_pubkey(provider_keys));
        let tags = vec![
            vec!["status".to_owned(), status.to_owned()],
            vec!["e".to_owned(), request_id.to_owned()],
            vec!["p".to_owned(), client_pubkey.to_owned()],
            vec!["encrypted".to_owned(), "nip44".to_owned()],
            vec!["x25519".to_owned(), provider_x25519_hex],
        ];
        NostrEvent::new_signed(provider_keys, KIND_DVM_JOB_FEEDBACK, tags, content)
    }

    /// Parse a `DvmFeedback` from a `kind: 7000` [`NostrEvent`].
    pub fn from_event(event: &NostrEvent) -> NetResult<Self> {
        if event.kind != KIND_DVM_JOB_FEEDBACK {
            return Err(NetError::Nostr(format!(
                "expected DVM feedback kind {KIND_DVM_JOB_FEEDBACK}, got {}",
                event.kind
            )));
        }
        let status = event
            .first_tag_value("status")
            .unwrap_or("processing")
            .to_owned();
        let request_id = event
            .first_tag_value("e")
            .ok_or_else(|| NetError::Nostr("NIP-90 feedback missing `e` tag".into()))?
            .to_owned();
        let (encrypted, sender_x25519_pubkey) = parse_encryption_metadata(event, "feedback")?;
        Ok(Self {
            request_id,
            status,
            partial_content: event.content.clone(),
            encrypted,
            sender_x25519_pubkey,
        })
    }
}

/// NIP-90 final job result event (`kind: 6050`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DvmResult {
    pub request_id: String,
    pub provider_pubkey: String,
    pub output_text: String,
    pub encrypted: bool,
    pub sender_x25519_pubkey: Option<String>,
}

impl DvmResult {
    /// Build and sign a NIP-90 `kind: 6050` final result event.
    pub fn build_event(
        provider_keys: &NostrKeypair,
        request_id: &str,
        client_pubkey: &str,
        output_text: &str,
    ) -> NetResult<NostrEvent> {
        let tags = vec![
            vec!["e".to_owned(), request_id.to_owned()],
            vec!["p".to_owned(), client_pubkey.to_owned()],
        ];
        NostrEvent::new_signed(provider_keys, KIND_DVM_TEXT_GEN_RESULT, tags, output_text)
    }

    /// Build and sign a NIP-44 encrypted NIP-90 `kind: 6050` result event.
    ///
    /// Empty output is sent as empty event content with the `encrypted`/`x25519`
    /// tags still present; clients skip decryption for empty content.
    pub fn build_event_encrypted(
        provider_keys: &NostrKeypair,
        peer_x25519_pub_hex: &str,
        request_id: &str,
        client_pubkey: &str,
        plaintext_content: &str,
    ) -> NetResult<NostrEvent> {
        let peer_x25519 = from_hex_32(peer_x25519_pub_hex)?;
        let content = if plaintext_content.is_empty() {
            String::new()
        } else {
            let cipher = Nip44Cipher::between(provider_keys, &peer_x25519);
            cipher.encrypt(plaintext_content)?
        };
        let provider_x25519_hex = to_hex(&x25519_pubkey(provider_keys));
        let tags = vec![
            vec!["e".to_owned(), request_id.to_owned()],
            vec!["p".to_owned(), client_pubkey.to_owned()],
            vec!["encrypted".to_owned(), "nip44".to_owned()],
            vec!["x25519".to_owned(), provider_x25519_hex],
        ];
        NostrEvent::new_signed(provider_keys, KIND_DVM_TEXT_GEN_RESULT, tags, content)
    }

    /// Parse a `DvmResult` from a `kind: 6050` [`NostrEvent`].
    pub fn from_event(event: &NostrEvent) -> NetResult<Self> {
        if event.kind != KIND_DVM_TEXT_GEN_RESULT {
            return Err(NetError::Nostr(format!(
                "expected DVM result kind {KIND_DVM_TEXT_GEN_RESULT}, got {}",
                event.kind
            )));
        }
        let request_id = event
            .first_tag_value("e")
            .ok_or_else(|| NetError::Nostr("NIP-90 result missing `e` tag".into()))?
            .to_owned();
        let (encrypted, sender_x25519_pubkey) = parse_encryption_metadata(event, "result")?;
        Ok(Self {
            request_id,
            provider_pubkey: event.pubkey.clone(),
            output_text: event.content.clone(),
            encrypted,
            sender_x25519_pubkey,
        })
    }
}

/// Decrypt a NIP-44 payload using `local` and the peer's hex X25519 public key.
fn decrypt_with_peer(
    local: &NostrKeypair,
    peer_x25519_hex: &str,
    payload: &str,
) -> NetResult<String> {
    let peer_x25519 = from_hex_32(peer_x25519_hex)?;
    let cipher = Nip44Cipher::between(local, &peer_x25519);
    cipher.decrypt(payload)
}

/// NIP-90 DVM Client for submitting AI prompts and polling feedback/results.
pub struct DvmClient<T: RelayTransport> {
    keys: NostrKeypair,
    pool: RelayPool<T>,
}

impl<T: RelayTransport> DvmClient<T> {
    /// Create a new [`DvmClient`] bound to `keys` and `pool`.
    #[must_use]
    pub const fn new(keys: NostrKeypair, pool: RelayPool<T>) -> Self {
        Self { keys, pool }
    }

    /// Publish a `kind: 5050` AI text generation request and return its event ID.
    pub fn submit_text_job(
        &self,
        prompt: &str,
        model: Option<&str>,
        max_tokens: Option<usize>,
        target_provider_pubkey: Option<&str>,
    ) -> NetResult<String> {
        let ev = DvmTextRequest::build_event(
            &self.keys,
            prompt,
            model,
            max_tokens,
            target_provider_pubkey,
        )?;
        let id = ev.id.clone();
        self.pool.publish(ev)?;
        Ok(id)
    }

    /// Publish a NIP-44 encrypted `kind: 5050` AI text generation request and return its event ID.
    pub fn submit_text_job_encrypted(
        &self,
        provider_x25519_pub_hex: &str,
        prompt: &str,
        model: Option<&str>,
        max_tokens: Option<usize>,
        target_provider_pubkey: Option<&str>,
    ) -> NetResult<String> {
        let ev = DvmTextRequest::build_encrypted_event(
            &self.keys,
            provider_x25519_pub_hex,
            prompt,
            model,
            max_tokens,
            target_provider_pubkey,
        )?;
        let id = ev.id.clone();
        self.pool.publish(ev)?;
        Ok(id)
    }

    /// Poll streaming `kind: 7000` feedback and `kind: 6050` final results for `request_id`.
    ///
    /// Encrypted payloads are decrypted automatically using this client's keypair.
    pub fn poll_responses(
        &self,
        request_id: &str,
    ) -> NetResult<(Vec<DvmFeedback>, Vec<DvmResult>)> {
        let filter = NostrFilter {
            kinds: Some(vec![KIND_DVM_JOB_FEEDBACK, KIND_DVM_TEXT_GEN_RESULT]),
            e_tags: Some(vec![request_id.to_owned()]),
            p_tags: Some(vec![self.keys.pubkey_hex()]),
            ..NostrFilter::default()
        };
        let events = self.pool.poll_unique(&filter)?;
        let mut feedbacks = Vec::new();
        let mut results = Vec::new();

        for ev in &events {
            if ev.kind == KIND_DVM_JOB_FEEDBACK {
                let mut fb = DvmFeedback::from_event(ev)?;
                if fb.encrypted && !fb.partial_content.is_empty() {
                    let sender_hex = fb.sender_x25519_pubkey.as_deref().ok_or_else(|| {
                        NetError::Nostr(format!(
                            "encrypted DVM feedback for request {request_id} missing `x25519` tag"
                        ))
                    })?;
                    fb.partial_content =
                        decrypt_with_peer(&self.keys, sender_hex, &fb.partial_content)?;
                }
                feedbacks.push(fb);
            } else if ev.kind == KIND_DVM_TEXT_GEN_RESULT {
                let mut res = DvmResult::from_event(ev)?;
                if res.encrypted && !res.output_text.is_empty() {
                    let sender_hex = res.sender_x25519_pubkey.as_deref().ok_or_else(|| {
                        NetError::Nostr(format!(
                            "encrypted DVM result for request {request_id} missing `x25519` tag"
                        ))
                    })?;
                    res.output_text = decrypt_with_peer(&self.keys, sender_hex, &res.output_text)?;
                }
                results.push(res);
            }
        }
        Ok((feedbacks, results))
    }
}

/// NIP-90 DVM AI Provider node polling `kind: 5050` jobs and publishing `kind: 7000` + `kind: 6050`.
pub struct DvmProvider<T: RelayTransport> {
    keys: NostrKeypair,
    pool: RelayPool<T>,
    require_nip44: bool,
}

impl<T: RelayTransport> DvmProvider<T> {
    /// Create a new [`DvmProvider`] bound to `keys` and `pool`.
    #[must_use]
    pub const fn new(keys: NostrKeypair, pool: RelayPool<T>) -> Self {
        Self {
            keys,
            pool,
            require_nip44: false,
        }
    }

    /// Configure whether incoming requests must be NIP-44 encrypted.
    #[must_use]
    pub const fn with_require_nip44(mut self, require_nip44: bool) -> Self {
        self.require_nip44 = require_nip44;
        self
    }

    /// Returns `true` if this provider rejects plaintext requests.
    #[must_use]
    pub const fn requires_nip44(&self) -> bool {
        self.require_nip44
    }

    /// Poll new deduplicated `kind: 5050` text generation requests addressed to this provider (or broadcast).
    pub fn poll_requests(&self) -> NetResult<Vec<DvmTextRequest>> {
        let filter = NostrFilter {
            kinds: Some(vec![KIND_DVM_TEXT_GEN_REQUEST]),
            ..NostrFilter::default()
        };
        let events = self.pool.poll_unique(&filter)?;
        let mut requests = Vec::new();
        for ev in &events {
            requests.push(DvmTextRequest::from_event(ev)?);
        }
        Ok(requests)
    }

    /// Process a single [`DvmTextRequest`] using `handler`, publishing streaming `kind: 7000`
    /// feedback followed by the final `kind: 6050` result event.
    ///
    /// Encrypted requests are decrypted before invoking `handler`, and all emitted
    /// feedback/result content is encrypted to the requesting client's X25519 key.
    pub fn process_request<F>(&self, req: &DvmTextRequest, handler: F) -> NetResult<String>
    where
        F: FnOnce(&DvmTextRequest) -> NetResult<String>,
    {
        if self.require_nip44 && !req.encrypted {
            return Err(NetError::Nostr(
                "provider requires NIP-44 encrypted requests".into(),
            ));
        }

        if req.encrypted {
            let client_x25519_hex = req.client_x25519_pubkey.as_deref().ok_or_else(|| {
                NetError::Nostr(format!(
                    "encrypted DVM request {} missing `x25519` tag",
                    req.event_id
                ))
            })?;
            let client_x25519 = from_hex_32(client_x25519_hex)?;
            let cipher = Nip44Cipher::between(&self.keys, &client_x25519);
            let plaintext_prompt = cipher.decrypt(&req.prompt)?;
            let decrypted_req = DvmTextRequest {
                prompt: plaintext_prompt,
                ..req.clone()
            };

            let processing_fb = DvmFeedback::build_event_encrypted(
                &self.keys,
                client_x25519_hex,
                &req.event_id,
                &req.client_pubkey,
                "processing",
                "",
            )?;
            self.pool.publish(processing_fb)?;

            let output = handler(&decrypted_req)?;

            let partial_fb = DvmFeedback::build_event_encrypted(
                &self.keys,
                client_x25519_hex,
                &req.event_id,
                &req.client_pubkey,
                "partial",
                &output,
            )?;
            self.pool.publish(partial_fb)?;

            let res = DvmResult::build_event_encrypted(
                &self.keys,
                client_x25519_hex,
                &req.event_id,
                &req.client_pubkey,
                &output,
            )?;
            self.pool.publish(res)?;

            return Ok(output);
        }

        // Emit initial "processing" feedback (kind 7000).
        let fb = DvmFeedback::build_event(
            &self.keys,
            &req.event_id,
            &req.client_pubkey,
            "processing",
            "",
        )?;
        self.pool.publish(fb)?;

        let output = handler(req)?;

        // Emit partial streaming feedback (kind 7000) + final result (kind 6050).
        let partial_fb = DvmFeedback::build_event(
            &self.keys,
            &req.event_id,
            &req.client_pubkey,
            "partial",
            &output,
        )?;
        self.pool.publish(partial_fb)?;

        let res = DvmResult::build_event(&self.keys, &req.event_id, &req.client_pubkey, &output)?;
        self.pool.publish(res)?;

        Ok(output)
    }
}

#[cfg(all(test, feature = "nostr"))]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::nostr::relay_pool::InMemoryRelayBus;

    fn relay_pool(relays: &[String], bus: &InMemoryRelayBus) -> RelayPool<InMemoryRelayBus> {
        RelayPool::new(relays.to_vec(), bus.clone()).unwrap()
    }

    fn all_events(bus: &InMemoryRelayBus) -> Vec<NostrEvent> {
        bus.query(&NostrFilter::default()).unwrap()
    }

    #[test]
    fn encrypted_request_roundtrip_keeps_relay_ciphertext_and_decrypts() {
        let bus = InMemoryRelayBus::new();
        let relays = vec!["wss://relay.bitos.local".to_owned()];
        let client_keys = NostrKeypair::generate_seeded(701);
        let provider_keys = NostrKeypair::generate_seeded(702);
        let provider_x25519_hex = to_hex(&x25519_pubkey(&provider_keys));
        let client_x25519_hex = to_hex(&x25519_pubkey(&client_keys));

        let client = DvmClient::new(client_keys.clone(), relay_pool(&relays, &bus));
        let provider = DvmProvider::new(provider_keys.clone(), relay_pool(&relays, &bus))
            .with_require_nip44(true);

        let req_id = client
            .submit_text_job_encrypted(
                &provider_x25519_hex,
                "TOP SECRET PROMPT",
                Some("bitos-nano"),
                Some(8),
                Some(&provider_keys.pubkey_hex()),
            )
            .unwrap();

        // Raw relay event must not expose the prompt.
        let raw_requests = bus
            .query(&NostrFilter {
                kinds: Some(vec![KIND_DVM_TEXT_GEN_REQUEST]),
                ..NostrFilter::default()
            })
            .unwrap();
        assert_eq!(raw_requests.len(), 1);
        let raw_req = &raw_requests[0];
        assert_eq!(raw_req.content, "");
        let raw_i = raw_req.first_tag_value("i").unwrap();
        assert_ne!(raw_i, "TOP SECRET PROMPT");
        assert!(!raw_i.contains("TOP SECRET"));
        assert_eq!(raw_req.first_tag_value("encrypted"), Some("nip44"));
        let x25519_tag = raw_req.first_tag_value("x25519").unwrap();
        assert_eq!(x25519_tag.len(), 64);
        assert_eq!(x25519_tag, client_x25519_hex);

        // Parsed request keeps ciphertext until the provider decrypts it.
        let pending = provider.poll_requests().unwrap();
        assert_eq!(pending.len(), 1);
        assert!(pending[0].encrypted);
        assert_ne!(pending[0].prompt, "TOP SECRET PROMPT");
        assert_eq!(
            pending[0].client_x25519_pubkey.as_deref(),
            Some(client_x25519_hex.as_str())
        );

        let seen_prompt = Arc::new(Mutex::new(String::new()));
        let captured = Arc::clone(&seen_prompt);
        let output = provider
            .process_request(&pending[0], |req| {
                *captured.lock().unwrap() = req.prompt.clone();
                Ok("TOP SECRET ANSWER".to_owned())
            })
            .unwrap();
        assert_eq!(output, "TOP SECRET ANSWER");
        assert_eq!(*seen_prompt.lock().unwrap(), "TOP SECRET PROMPT");

        // Raw relay feedback/result events must not contain the plaintext answer.
        let events = all_events(&bus);
        assert_eq!(events.len(), 4);
        for ev in &events {
            assert!(!ev.content.contains("TOP SECRET ANSWER"));
            assert!(!ev.tags.iter().flatten().any(|v| v.contains("TOP SECRET")));
        }
        let raw_result = events
            .iter()
            .find(|ev| ev.kind == KIND_DVM_TEXT_GEN_RESULT)
            .unwrap();
        assert_ne!(raw_result.content, "");
        assert_ne!(raw_result.content, "TOP SECRET ANSWER");
        assert_eq!(raw_result.first_tag_value("encrypted"), Some("nip44"));
        let raw_partial = events
            .iter()
            .find(|ev| {
                ev.kind == KIND_DVM_JOB_FEEDBACK && ev.first_tag_value("status") == Some("partial")
            })
            .unwrap();
        assert_ne!(raw_partial.content, "");
        assert_ne!(raw_partial.content, "TOP SECRET ANSWER");

        // Client decrypts feedback and result transparently.
        let (feedbacks, results) = client.poll_responses(&req_id).unwrap();
        assert_eq!(feedbacks.len(), 2);
        assert!(feedbacks.iter().all(|fb| fb.encrypted));
        assert_eq!(feedbacks[0].status, "processing");
        assert_eq!(feedbacks[0].partial_content, "");
        assert_eq!(feedbacks[1].status, "partial");
        assert_eq!(feedbacks[1].partial_content, "TOP SECRET ANSWER");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].request_id, req_id);
        assert_eq!(results[0].output_text, "TOP SECRET ANSWER");
        assert!(results[0].encrypted);
        assert_eq!(
            results[0].sender_x25519_pubkey.as_deref(),
            Some(provider_x25519_hex.as_str())
        );
    }

    #[test]
    fn provider_require_nip44_rejects_plaintext_request() {
        let bus = InMemoryRelayBus::new();
        let relays = vec!["wss://relay.bitos.local".to_owned()];
        let client_keys = NostrKeypair::generate_seeded(711);
        let provider_keys = NostrKeypair::generate_seeded(712);

        let provider = DvmProvider::new(provider_keys.clone(), relay_pool(&relays, &bus));
        assert!(!provider.requires_nip44());
        let strict_provider = provider.with_require_nip44(true);
        assert!(strict_provider.requires_nip44());

        let plain_ev = DvmTextRequest::build_event(
            &client_keys,
            "plaintext prompt",
            None,
            None,
            Some(&provider_keys.pubkey_hex()),
        )
        .unwrap();
        bus.publish(plain_ev.clone()).unwrap();
        let req = DvmTextRequest::from_event(&plain_ev).unwrap();
        assert!(!req.encrypted);
        assert!(req.client_x25519_pubkey.is_none());

        let err = strict_provider
            .process_request(&req, |_| Ok("should not run".to_owned()))
            .unwrap_err();
        assert!(err.to_string().contains("NIP-44"));
        assert_eq!(all_events(&bus).len(), 1);
    }
}
