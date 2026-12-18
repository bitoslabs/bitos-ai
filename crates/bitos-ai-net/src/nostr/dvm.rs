//! NIP-90 Data Vending Machine (DVM) AI Provider & Client (`kind: 5050`, `7000`, `6050`) (T-09.2).

use crate::error::{NetError, NetResult};
use crate::nostr::event::{NostrEvent, NostrFilter};
use crate::nostr::keys::NostrKeypair;
use crate::nostr::relay_pool::{RelayPool, RelayTransport};

/// NIP-90 Text Generation Job Request kind.
pub const KIND_DVM_TEXT_GEN_REQUEST: u16 = 5050;
/// NIP-90 Text Generation Job Result kind.
pub const KIND_DVM_TEXT_GEN_RESULT: u16 = 6050;
/// NIP-90 Job Status / Streaming Feedback kind.
pub const KIND_DVM_JOB_FEEDBACK: u16 = 7000;

/// Parsed NIP-90 text generation request (`kind: 5050`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DvmTextRequest {
    pub event_id: String,
    pub client_pubkey: String,
    pub prompt: String,
    pub model: Option<String>,
    pub max_tokens: Option<usize>,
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
        })
    }
}

/// NIP-90 streaming feedback event (`kind: 7000`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DvmFeedback {
    pub request_id: String,
    pub status: String,
    pub partial_content: String,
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
        Ok(Self {
            request_id,
            status,
            partial_content: event.content.clone(),
        })
    }
}

/// NIP-90 final job result event (`kind: 6050`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DvmResult {
    pub request_id: String,
    pub provider_pubkey: String,
    pub output_text: String,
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
        Ok(Self {
            request_id,
            provider_pubkey: event.pubkey.clone(),
            output_text: event.content.clone(),
        })
    }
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

    /// Poll streaming `kind: 7000` feedback and `kind: 6050` final results for `request_id`.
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
                feedbacks.push(DvmFeedback::from_event(ev)?);
            } else if ev.kind == KIND_DVM_TEXT_GEN_RESULT {
                results.push(DvmResult::from_event(ev)?);
            }
        }
        Ok((feedbacks, results))
    }
}

/// NIP-90 DVM AI Provider node polling `kind: 5050` jobs and publishing `kind: 7000` + `kind: 6050`.
pub struct DvmProvider<T: RelayTransport> {
    keys: NostrKeypair,
    pool: RelayPool<T>,
}

impl<T: RelayTransport> DvmProvider<T> {
    /// Create a new [`DvmProvider`] bound to `keys` and `pool`.
    #[must_use]
    pub const fn new(keys: NostrKeypair, pool: RelayPool<T>) -> Self {
        Self { keys, pool }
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
    pub fn process_request<F>(&self, req: &DvmTextRequest, handler: F) -> NetResult<String>
    where
        F: FnOnce(&DvmTextRequest) -> NetResult<String>,
    {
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
