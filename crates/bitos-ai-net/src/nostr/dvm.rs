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

/// Configurable NIP-90 DVM event kinds (`request`, `result`, `feedback`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DvmKinds {
    pub request: u16,
    pub result: u16,
    pub feedback: u16,
}

impl DvmKinds {
    /// Default NIP-90 text generation kinds (`5050` / `6050` / `7000`).
    pub const DEFAULT: Self = Self {
        request: KIND_DVM_TEXT_GEN_REQUEST,
        result: KIND_DVM_TEXT_GEN_RESULT,
        feedback: KIND_DVM_JOB_FEEDBACK,
    };

    /// Construct validated DVM kinds, rejecting zero or duplicate values.
    pub fn new(request: u16, result: u16, feedback: u16) -> NetResult<Self> {
        let kinds = Self {
            request,
            result,
            feedback,
        };
        kinds.validate()?;
        Ok(kinds)
    }

    /// Validate that all kinds are nonzero and distinct.
    pub fn validate(&self) -> NetResult<()> {
        if self.request == 0 || self.result == 0 || self.feedback == 0 {
            return Err(NetError::Nostr(
                "DVM event kinds must all be nonzero".into(),
            ));
        }
        if self.request == self.result
            || self.request == self.feedback
            || self.result == self.feedback
        {
            return Err(NetError::Nostr(format!(
                "DVM event kinds must be distinct (request={}, result={}, feedback={})",
                self.request, self.result, self.feedback
            )));
        }
        Ok(())
    }
}

impl Default for DvmKinds {
    fn default() -> Self {
        Self::DEFAULT
    }
}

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
        Self::build_event_with_kind(
            client_keys,
            prompt,
            model,
            max_tokens,
            target_provider_pubkey,
            KIND_DVM_TEXT_GEN_REQUEST,
        )
    }

    /// Build and sign a NIP-90 text generation request event with a custom kind.
    pub fn build_event_with_kind(
        client_keys: &NostrKeypair,
        prompt: &str,
        model: Option<&str>,
        max_tokens: Option<usize>,
        target_provider_pubkey: Option<&str>,
        kind: u16,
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
        NostrEvent::new_signed(client_keys, kind, tags, "")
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
        Self::build_encrypted_event_with_kind(
            client_keys,
            provider_x25519_pub_hex,
            prompt,
            model,
            max_tokens,
            target_provider_pubkey,
            KIND_DVM_TEXT_GEN_REQUEST,
        )
    }

    /// Build and sign a NIP-44 encrypted NIP-90 request event with a custom kind.
    #[allow(clippy::too_many_arguments)]
    pub fn build_encrypted_event_with_kind(
        client_keys: &NostrKeypair,
        provider_x25519_pub_hex: &str,
        prompt: &str,
        model: Option<&str>,
        max_tokens: Option<usize>,
        target_provider_pubkey: Option<&str>,
        kind: u16,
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

        NostrEvent::new_signed(client_keys, kind, tags, "")
    }

    /// Parse a `DvmTextRequest` from a received `kind: 5050` [`NostrEvent`].
    pub fn from_event(event: &NostrEvent) -> NetResult<Self> {
        Self::from_event_with_kind(event, KIND_DVM_TEXT_GEN_REQUEST)
    }

    /// Parse a `DvmTextRequest` from a received [`NostrEvent`] with the expected kind.
    pub fn from_event_with_kind(event: &NostrEvent, kind: u16) -> NetResult<Self> {
        if event.kind != kind {
            return Err(NetError::Nostr(format!(
                "expected DVM request kind {kind}, got {}",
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
        Self::build_event_with_kind(
            provider_keys,
            request_id,
            client_pubkey,
            status,
            partial_content,
            KIND_DVM_JOB_FEEDBACK,
        )
    }

    /// Build and sign a NIP-90 status / streaming feedback event with a custom kind.
    pub fn build_event_with_kind(
        provider_keys: &NostrKeypair,
        request_id: &str,
        client_pubkey: &str,
        status: &str,
        partial_content: &str,
        kind: u16,
    ) -> NetResult<NostrEvent> {
        let tags = vec![
            vec!["status".to_owned(), status.to_owned()],
            vec!["e".to_owned(), request_id.to_owned()],
            vec!["p".to_owned(), client_pubkey.to_owned()],
        ];
        NostrEvent::new_signed(provider_keys, kind, tags, partial_content)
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
        Self::build_event_encrypted_with_kind(
            provider_keys,
            peer_x25519_pub_hex,
            request_id,
            client_pubkey,
            status,
            plaintext_content,
            KIND_DVM_JOB_FEEDBACK,
        )
    }

    /// Build and sign a NIP-44 encrypted NIP-90 feedback event with a custom kind.
    #[allow(clippy::too_many_arguments)]
    pub fn build_event_encrypted_with_kind(
        provider_keys: &NostrKeypair,
        peer_x25519_pub_hex: &str,
        request_id: &str,
        client_pubkey: &str,
        status: &str,
        plaintext_content: &str,
        kind: u16,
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
        NostrEvent::new_signed(provider_keys, kind, tags, content)
    }

    /// Parse a `DvmFeedback` from a `kind: 7000` [`NostrEvent`].
    pub fn from_event(event: &NostrEvent) -> NetResult<Self> {
        Self::from_event_with_kind(event, KIND_DVM_JOB_FEEDBACK)
    }

    /// Parse a `DvmFeedback` from a [`NostrEvent`] with the expected kind.
    pub fn from_event_with_kind(event: &NostrEvent, kind: u16) -> NetResult<Self> {
        if event.kind != kind {
            return Err(NetError::Nostr(format!(
                "expected DVM feedback kind {kind}, got {}",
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
        Self::build_event_with_kind(
            provider_keys,
            request_id,
            client_pubkey,
            output_text,
            KIND_DVM_TEXT_GEN_RESULT,
        )
    }

    /// Build and sign a NIP-90 final result event with a custom kind.
    pub fn build_event_with_kind(
        provider_keys: &NostrKeypair,
        request_id: &str,
        client_pubkey: &str,
        output_text: &str,
        kind: u16,
    ) -> NetResult<NostrEvent> {
        let tags = vec![
            vec!["e".to_owned(), request_id.to_owned()],
            vec!["p".to_owned(), client_pubkey.to_owned()],
        ];
        NostrEvent::new_signed(provider_keys, kind, tags, output_text)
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
        Self::build_event_encrypted_with_kind(
            provider_keys,
            peer_x25519_pub_hex,
            request_id,
            client_pubkey,
            plaintext_content,
            KIND_DVM_TEXT_GEN_RESULT,
        )
    }

    /// Build and sign a NIP-44 encrypted NIP-90 result event with a custom kind.
    #[allow(clippy::too_many_arguments)]
    pub fn build_event_encrypted_with_kind(
        provider_keys: &NostrKeypair,
        peer_x25519_pub_hex: &str,
        request_id: &str,
        client_pubkey: &str,
        plaintext_content: &str,
        kind: u16,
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
        NostrEvent::new_signed(provider_keys, kind, tags, content)
    }

    /// Parse a `DvmResult` from a `kind: 6050` [`NostrEvent`].
    pub fn from_event(event: &NostrEvent) -> NetResult<Self> {
        Self::from_event_with_kind(event, KIND_DVM_TEXT_GEN_RESULT)
    }

    /// Parse a `DvmResult` from a [`NostrEvent`] with the expected kind.
    pub fn from_event_with_kind(event: &NostrEvent, kind: u16) -> NetResult<Self> {
        if event.kind != kind {
            return Err(NetError::Nostr(format!(
                "expected DVM result kind {kind}, got {}",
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
    kinds: DvmKinds,
}

impl<T: RelayTransport> DvmClient<T> {
    /// Create a new [`DvmClient`] bound to `keys` and `pool`.
    #[must_use]
    pub const fn new(keys: NostrKeypair, pool: RelayPool<T>) -> Self {
        Self {
            keys,
            pool,
            kinds: DvmKinds::DEFAULT,
        }
    }

    /// Configure custom NIP-90 DVM event kinds for this client.
    #[must_use]
    pub const fn with_kinds(mut self, kinds: DvmKinds) -> Self {
        self.kinds = kinds;
        self
    }

    /// Returns the NIP-90 DVM event kinds used by this client.
    #[must_use]
    pub const fn kinds(&self) -> DvmKinds {
        self.kinds
    }

    /// Publish a `kind: 5050` AI text generation request and return its event ID.
    pub fn submit_text_job(
        &self,
        prompt: &str,
        model: Option<&str>,
        max_tokens: Option<usize>,
        target_provider_pubkey: Option<&str>,
    ) -> NetResult<String> {
        self.kinds.validate()?;
        let ev = DvmTextRequest::build_event_with_kind(
            &self.keys,
            prompt,
            model,
            max_tokens,
            target_provider_pubkey,
            self.kinds.request,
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
        self.kinds.validate()?;
        let ev = DvmTextRequest::build_encrypted_event_with_kind(
            &self.keys,
            provider_x25519_pub_hex,
            prompt,
            model,
            max_tokens,
            target_provider_pubkey,
            self.kinds.request,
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
        self.kinds.validate()?;
        let filter = NostrFilter {
            kinds: Some(vec![self.kinds.feedback, self.kinds.result]),
            e_tags: Some(vec![request_id.to_owned()]),
            p_tags: Some(vec![self.keys.pubkey_hex()]),
            ..NostrFilter::default()
        };
        let events = self.pool.poll_unique(&filter)?;
        let mut feedbacks = Vec::new();
        let mut results = Vec::new();

        for ev in &events {
            if ev.kind == self.kinds.feedback {
                let mut fb = DvmFeedback::from_event_with_kind(ev, self.kinds.feedback)?;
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
            } else if ev.kind == self.kinds.result {
                let mut res = DvmResult::from_event_with_kind(ev, self.kinds.result)?;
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
    kinds: DvmKinds,
}

impl<T: RelayTransport> DvmProvider<T> {
    /// Create a new [`DvmProvider`] bound to `keys` and `pool`.
    #[must_use]
    pub const fn new(keys: NostrKeypair, pool: RelayPool<T>) -> Self {
        Self {
            keys,
            pool,
            require_nip44: false,
            kinds: DvmKinds::DEFAULT,
        }
    }

    /// Configure custom NIP-90 DVM event kinds for this provider.
    #[must_use]
    pub const fn with_kinds(mut self, kinds: DvmKinds) -> Self {
        self.kinds = kinds;
        self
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

    /// Returns the NIP-90 DVM event kinds used by this provider.
    #[must_use]
    pub const fn kinds(&self) -> DvmKinds {
        self.kinds
    }

    /// Poll new deduplicated `kind: 5050` text generation requests addressed to this provider (or broadcast).
    pub fn poll_requests(&self) -> NetResult<Vec<DvmTextRequest>> {
        self.kinds.validate()?;
        let filter = NostrFilter {
            kinds: Some(vec![self.kinds.request]),
            ..NostrFilter::default()
        };
        let events = self.pool.poll_unique(&filter)?;
        let mut requests = Vec::new();
        for ev in &events {
            requests.push(DvmTextRequest::from_event_with_kind(
                ev,
                self.kinds.request,
            )?);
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
        self.kinds.validate()?;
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

            let processing_fb = DvmFeedback::build_event_encrypted_with_kind(
                &self.keys,
                client_x25519_hex,
                &req.event_id,
                &req.client_pubkey,
                "processing",
                "",
                self.kinds.feedback,
            )?;
            self.pool.publish(processing_fb)?;

            let output = handler(&decrypted_req)?;

            let partial_fb = DvmFeedback::build_event_encrypted_with_kind(
                &self.keys,
                client_x25519_hex,
                &req.event_id,
                &req.client_pubkey,
                "partial",
                &output,
                self.kinds.feedback,
            )?;
            self.pool.publish(partial_fb)?;

            let res = DvmResult::build_event_encrypted_with_kind(
                &self.keys,
                client_x25519_hex,
                &req.event_id,
                &req.client_pubkey,
                &output,
                self.kinds.result,
            )?;
            self.pool.publish(res)?;

            return Ok(output);
        }

        // Emit initial "processing" feedback (kind 7000).
        let fb = DvmFeedback::build_event_with_kind(
            &self.keys,
            &req.event_id,
            &req.client_pubkey,
            "processing",
            "",
            self.kinds.feedback,
        )?;
        self.pool.publish(fb)?;

        let output = handler(req)?;

        // Emit partial streaming feedback (kind 7000) + final result (kind 6050).
        let partial_fb = DvmFeedback::build_event_with_kind(
            &self.keys,
            &req.event_id,
            &req.client_pubkey,
            "partial",
            &output,
            self.kinds.feedback,
        )?;
        self.pool.publish(partial_fb)?;

        let res = DvmResult::build_event_with_kind(
            &self.keys,
            &req.event_id,
            &req.client_pubkey,
            &output,
            self.kinds.result,
        )?;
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

    #[test]
    fn default_dvm_kinds_match_constants_and_validate() {
        let kinds = DvmKinds::default();
        assert_eq!(kinds, DvmKinds::DEFAULT);
        assert_eq!(kinds.request, KIND_DVM_TEXT_GEN_REQUEST);
        assert_eq!(kinds.result, KIND_DVM_TEXT_GEN_RESULT);
        assert_eq!(kinds.feedback, KIND_DVM_JOB_FEEDBACK);
        assert!(kinds.validate().is_ok());
        assert_eq!(DvmKinds::new(5050, 6050, 7000).unwrap(), kinds);
    }

    #[test]
    fn dvm_kinds_reject_zero_and_duplicate_values() {
        assert!(DvmKinds::new(0, 6050, 7000).is_err());
        assert!(DvmKinds::new(5050, 0, 7000).is_err());
        assert!(DvmKinds::new(5050, 6050, 0).is_err());
        assert!(DvmKinds::new(5050, 5050, 7000).is_err());
        assert!(DvmKinds::new(5050, 6050, 5050).is_err());
        assert!(DvmKinds::new(5050, 6050, 6050).is_err());

        let invalid = DvmKinds {
            request: 5051,
            result: 5051,
            feedback: 7001,
        };
        assert!(invalid.validate().is_err());

        let bus = InMemoryRelayBus::new();
        let relays = vec!["wss://relay.bitos.local".to_owned()];
        let provider = DvmProvider::new(
            NostrKeypair::generate_seeded(721),
            relay_pool(&relays, &bus),
        )
        .with_kinds(invalid);
        assert_eq!(provider.kinds(), invalid);
        let err = provider.poll_requests().unwrap_err();
        assert!(err.to_string().contains("distinct"));
    }

    #[test]
    fn custom_dvm_kinds_roundtrip_request() {
        let custom = DvmKinds::new(5051, 6051, 7001).unwrap();
        let client_keys = NostrKeypair::generate_seeded(731);
        let provider_keys = NostrKeypair::generate_seeded(732);
        let provider_pk = provider_keys.pubkey_hex();
        let provider_x25519_hex = to_hex(&x25519_pubkey(&provider_keys));

        // Plaintext + encrypted requests.
        let plaintext_request = DvmTextRequest::build_event_with_kind(
            &client_keys,
            "custom kind prompt",
            Some("bitos-nano"),
            Some(12),
            Some(&provider_pk),
            custom.request,
        )
        .unwrap();
        assert_eq!(plaintext_request.kind, custom.request);
        let parsed =
            DvmTextRequest::from_event_with_kind(&plaintext_request, custom.request).unwrap();
        assert_eq!(parsed.prompt, "custom kind prompt");
        assert_eq!(parsed.model.as_deref(), Some("bitos-nano"));
        assert_eq!(parsed.max_tokens, Some(12));
        assert!(!parsed.encrypted);
        assert!(DvmTextRequest::from_event(&plaintext_request).is_err());
        let err =
            DvmTextRequest::from_event_with_kind(&plaintext_request, KIND_DVM_TEXT_GEN_REQUEST)
                .unwrap_err();
        assert!(err.to_string().contains("expected DVM request kind"));

        let encrypted_request = DvmTextRequest::build_encrypted_event_with_kind(
            &client_keys,
            &provider_x25519_hex,
            "encrypted custom prompt",
            None,
            None,
            Some(&provider_pk),
            custom.request,
        )
        .unwrap();
        assert_eq!(encrypted_request.kind, custom.request);
        let parsed_encrypted =
            DvmTextRequest::from_event_with_kind(&encrypted_request, custom.request).unwrap();
        assert!(parsed_encrypted.encrypted);
        assert_ne!(parsed_encrypted.prompt, "encrypted custom prompt");

        // Default builder remains on the standard request kind.
        assert_eq!(
            DvmTextRequest::build_event(&client_keys, "default", None, None, None)
                .unwrap()
                .kind,
            KIND_DVM_TEXT_GEN_REQUEST
        );
    }

    #[test]
    fn custom_dvm_kinds_roundtrip_feedback_and_result() {
        let custom = DvmKinds::new(5051, 6051, 7001).unwrap();
        let client_keys = NostrKeypair::generate_seeded(733);
        let provider_keys = NostrKeypair::generate_seeded(734);
        let provider_pk = provider_keys.pubkey_hex();
        let client_pk = client_keys.pubkey_hex();
        let provider_x25519_hex = to_hex(&x25519_pubkey(&provider_keys));
        let request_id = "custom-request-id";

        // Plaintext + encrypted feedback.
        let plaintext_feedback = DvmFeedback::build_event_with_kind(
            &provider_keys,
            request_id,
            &client_pk,
            "processing",
            "",
            custom.feedback,
        )
        .unwrap();
        assert_eq!(plaintext_feedback.kind, custom.feedback);
        let parsed_feedback =
            DvmFeedback::from_event_with_kind(&plaintext_feedback, custom.feedback).unwrap();
        assert_eq!(parsed_feedback.status, "processing");
        assert_eq!(parsed_feedback.request_id, request_id);
        assert!(!parsed_feedback.encrypted);
        assert!(DvmFeedback::from_event(&plaintext_feedback).is_err());

        let encrypted_feedback = DvmFeedback::build_event_encrypted_with_kind(
            &provider_keys,
            &provider_x25519_hex,
            request_id,
            &client_pk,
            "partial",
            "partial custom output",
            custom.feedback,
        )
        .unwrap();
        assert_eq!(encrypted_feedback.kind, custom.feedback);
        let parsed_encrypted_feedback =
            DvmFeedback::from_event_with_kind(&encrypted_feedback, custom.feedback).unwrap();
        assert!(parsed_encrypted_feedback.encrypted);
        assert_eq!(
            parsed_encrypted_feedback.sender_x25519_pubkey.as_deref(),
            Some(provider_x25519_hex.as_str())
        );

        // Plaintext + encrypted results.
        let plaintext_result = DvmResult::build_event_with_kind(
            &provider_keys,
            request_id,
            &client_pk,
            "custom output",
            custom.result,
        )
        .unwrap();
        assert_eq!(plaintext_result.kind, custom.result);
        let parsed_result =
            DvmResult::from_event_with_kind(&plaintext_result, custom.result).unwrap();
        assert_eq!(parsed_result.output_text, "custom output");
        assert_eq!(parsed_result.provider_pubkey, provider_pk);
        assert!(!parsed_result.encrypted);
        assert!(DvmResult::from_event(&plaintext_result).is_err());

        let encrypted_result = DvmResult::build_event_encrypted_with_kind(
            &provider_keys,
            &provider_x25519_hex,
            request_id,
            &client_pk,
            "encrypted custom output",
            custom.result,
        )
        .unwrap();
        assert_eq!(encrypted_result.kind, custom.result);
        let parsed_encrypted_result =
            DvmResult::from_event_with_kind(&encrypted_result, custom.result).unwrap();
        assert!(parsed_encrypted_result.encrypted);
        assert_eq!(
            parsed_encrypted_result.sender_x25519_pubkey.as_deref(),
            Some(provider_x25519_hex.as_str())
        );

        // Default builders remain on the standard kinds.
        assert_eq!(
            DvmFeedback::build_event(&provider_keys, "e", &client_pk, "processing", "")
                .unwrap()
                .kind,
            KIND_DVM_JOB_FEEDBACK
        );
        assert_eq!(
            DvmResult::build_event(&provider_keys, "e", &client_pk, "out")
                .unwrap()
                .kind,
            KIND_DVM_TEXT_GEN_RESULT
        );
    }

    #[test]
    fn provider_with_custom_kinds_polls_and_publishes_custom_kinds() {
        let bus = InMemoryRelayBus::new();
        let relays = vec!["wss://relay.bitos.local".to_owned()];
        let client_keys = NostrKeypair::generate_seeded(741);
        let provider_keys = NostrKeypair::generate_seeded(742);
        let provider_pk = provider_keys.pubkey_hex();
        let provider_x25519_hex = to_hex(&x25519_pubkey(&provider_keys));
        let custom = DvmKinds::new(5051, 6051, 7001).unwrap();

        let client =
            DvmClient::new(client_keys.clone(), relay_pool(&relays, &bus)).with_kinds(custom);
        let provider = DvmProvider::new(provider_keys.clone(), relay_pool(&relays, &bus))
            .with_kinds(custom)
            .with_require_nip44(true);
        assert_eq!(client.kinds(), custom);
        assert_eq!(provider.kinds(), custom);

        let req_id = client
            .submit_text_job_encrypted(
                &provider_x25519_hex,
                "CUSTOM SECRET PROMPT",
                Some("bitos-nano"),
                Some(8),
                Some(&provider_pk),
            )
            .unwrap();

        // Raw request is published under the custom request kind only.
        let custom_requests = bus
            .query(&NostrFilter {
                kinds: Some(vec![custom.request]),
                ..NostrFilter::default()
            })
            .unwrap();
        assert_eq!(custom_requests.len(), 1);
        assert_eq!(custom_requests[0].kind, custom.request);
        assert_eq!(custom_requests[0].content, "");
        assert!(!custom_requests[0].content.contains("CUSTOM SECRET"));
        let default_requests = bus
            .query(&NostrFilter {
                kinds: Some(vec![KIND_DVM_TEXT_GEN_REQUEST]),
                ..NostrFilter::default()
            })
            .unwrap();
        assert_eq!(default_requests.len(), 0);

        let pending = provider.poll_requests().unwrap();
        assert_eq!(pending.len(), 1);
        assert!(pending[0].encrypted);
        assert_ne!(pending[0].prompt, "CUSTOM SECRET PROMPT");

        let seen_prompt = Arc::new(Mutex::new(String::new()));
        let captured = Arc::clone(&seen_prompt);
        let output = provider
            .process_request(&pending[0], |req| {
                *captured.lock().unwrap() = req.prompt.clone();
                Ok("CUSTOM SECRET ANSWER".to_owned())
            })
            .unwrap();
        assert_eq!(output, "CUSTOM SECRET ANSWER");
        assert_eq!(*seen_prompt.lock().unwrap(), "CUSTOM SECRET PROMPT");

        let events = all_events(&bus);
        assert_eq!(events.len(), 4);
        assert_eq!(
            events.iter().filter(|ev| ev.kind == custom.request).count(),
            1
        );
        assert_eq!(
            events
                .iter()
                .filter(|ev| ev.kind == custom.feedback)
                .count(),
            2
        );
        assert_eq!(
            events.iter().filter(|ev| ev.kind == custom.result).count(),
            1
        );
        assert!(events.iter().all(|ev| {
            ev.kind != KIND_DVM_TEXT_GEN_REQUEST
                && ev.kind != KIND_DVM_TEXT_GEN_RESULT
                && ev.kind != KIND_DVM_JOB_FEEDBACK
        }));
        for ev in &events {
            assert!(!ev.content.contains("CUSTOM SECRET ANSWER"));
        }

        let (feedbacks, results) = client.poll_responses(&req_id).unwrap();
        assert_eq!(feedbacks.len(), 2);
        assert_eq!(feedbacks[0].status, "processing");
        assert_eq!(feedbacks[1].status, "partial");
        assert_eq!(feedbacks[1].partial_content, "CUSTOM SECRET ANSWER");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].request_id, req_id);
        assert_eq!(results[0].output_text, "CUSTOM SECRET ANSWER");
        assert!(results[0].encrypted);
    }
}
