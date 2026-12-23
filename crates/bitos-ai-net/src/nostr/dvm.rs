//! NIP-90 Data Vending Machine (DVM) AI Provider & Client (`kind: 5050`, `7000`, `6050`) (T-09.2).

use std::collections::BTreeMap;

use crate::error::{NetError, NetResult};
use crate::nostr::event::{NostrEvent, NostrFilter};
use crate::nostr::keys::{NostrKeypair, from_hex_32, to_hex};
use crate::nostr::nip44::{Nip44Cipher, validate_nip44_pubkey, x25519_pubkey};
use crate::nostr::relay_pool::{RelayPool, RelayTransport};

/// NIP-90 Text Generation Job Request kind.
pub const KIND_DVM_TEXT_GEN_REQUEST: u16 = 5050;
/// NIP-90 Text Generation Job Result kind.
pub const KIND_DVM_TEXT_GEN_RESULT: u16 = 6050;
/// General NIP-90 service job request kind (`kind: 5000`, T-14.2).
pub const KIND_DVM_GENERAL_REQUEST: u16 = 5000;
/// General NIP-90 service job result kind (`kind: 6000`, T-14.2).
pub const KIND_DVM_GENERAL_RESULT: u16 = 6000;
/// NIP-90 Job Status / Streaming Feedback kind.
pub const KIND_DVM_JOB_FEEDBACK: u16 = 7000;

/// Default generalized service type for legacy AI-only requests.
pub const DEFAULT_DVM_SERVICE: &str = "llm-inference";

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

    /// Generalized service kinds (`5000` / `6000` / `7000`).
    pub const GENERAL: Self = Self {
        request: KIND_DVM_GENERAL_REQUEST,
        result: KIND_DVM_GENERAL_RESULT,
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

/// Payment challenge type carried in feedback/result events (T-14.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DvmPaymentKind {
    /// BOLT11 Lightning invoice.
    Bolt11,
    /// Cashu ecash payment token / challenge.
    Cashu,
}

impl DvmPaymentKind {
    /// Stable wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bolt11 => "bolt11",
            Self::Cashu => "cashu",
        }
    }

    /// Parse a wire label into a [`DvmPaymentKind`].
    pub fn parse(raw: &str) -> NetResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bolt11" | "lightning" | "lnbc" => Ok(Self::Bolt11),
            "cashu" | "ecash" => Ok(Self::Cashu),
            other => Err(NetError::Nostr(format!(
                "unknown NIP-90 payment kind `{other}` (expected bolt11 | cashu)"
            ))),
        }
    }
}

/// Optional BOLT11 or Cashu payment challenge embedded in feedback/result events.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DvmPayment {
    pub kind: DvmPaymentKind,
    pub payload: String,
}

impl DvmPayment {
    /// BOLT11 Lightning invoice payment challenge.
    #[must_use]
    pub fn bolt11(invoice: impl Into<String>) -> Self {
        Self {
            kind: DvmPaymentKind::Bolt11,
            payload: invoice.into(),
        }
    }

    /// Cashu ecash payment challenge.
    #[must_use]
    pub fn cashu(token: impl Into<String>) -> Self {
        Self {
            kind: DvmPaymentKind::Cashu,
            payload: token.into(),
        }
    }

    /// Encode as a `["payment", <kind>, <payload>]` tag.
    #[must_use]
    pub fn to_tag(&self) -> Vec<String> {
        vec![
            "payment".to_owned(),
            self.kind.as_str().to_owned(),
            self.payload.clone(),
        ]
    }

    /// Parse a payment tag from an event, if present.
    pub fn from_event(event: &NostrEvent) -> NetResult<Option<Self>> {
        let Some(tag) = event.tags.iter().find(|tag| {
            tag.first().map(String::as_str) == Some("payment")
                && tag.get(1).is_some()
                && tag.get(2).is_some()
        }) else {
            return Ok(None);
        };
        let kind = DvmPaymentKind::parse(tag.get(1).map_or_default(String::as_str))?;
        let payload = tag
            .get(2)
            .filter(|value| !value.trim().is_empty())
            .ok_or_else(|| NetError::Nostr("NIP-90 `payment` tag missing payload".into()))?
            .clone();
        Ok(Some(Self { kind, payload }))
    }
}

/// Flexible specification for generalized NIP-90 job requests (T-14.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DvmRequestSpec {
    /// Service identifier such as `llm-inference`, `iot-sensor`, or `general-compute`.
    pub service: String,
    /// Primary input payload (plaintext, or NIP-44 ciphertext for encrypted builders).
    pub prompt: String,
    /// Optional model identifier param.
    pub model: Option<String>,
    /// Optional max tokens param.
    pub max_tokens: Option<usize>,
    /// Bid in millisatoshis; `0` means free / community contribution.
    pub bid_msats: u64,
    /// Arbitrary extra `param` key-value tags.
    pub params: BTreeMap<String, String>,
    /// Request chunked/split collaborative execution.
    pub split: bool,
}

impl DvmRequestSpec {
    /// Build a spec for `service` with `prompt` and zero bid.
    #[must_use]
    pub fn new(service: impl Into<String>, prompt: impl Into<String>) -> Self {
        Self {
            service: service.into(),
            prompt: prompt.into(),
            model: None,
            max_tokens: None,
            bid_msats: 0,
            params: BTreeMap::new(),
            split: false,
        }
    }

    /// Set the bid in millisatoshis.
    #[must_use]
    pub fn with_bid_msats(mut self, bid_msats: u64) -> Self {
        self.bid_msats = bid_msats;
        self
    }

    /// Set the model param.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Set the max tokens param.
    #[must_use]
    pub fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Add or replace an arbitrary param key-value pair.
    #[must_use]
    pub fn with_param(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.params.insert(key.into(), value.into());
        self
    }

    /// Request split/swarm execution.
    #[must_use]
    pub fn with_split(mut self, split: bool) -> Self {
        self.split = split;
        self
    }
}

/// Append generalized request tags shared by plaintext and encrypted builders.
pub(crate) fn push_request_tags(
    tags: &mut Vec<Vec<String>>,
    service: &str,
    model: Option<&str>,
    max_tokens: Option<usize>,
    bid_msats: u64,
    params: &BTreeMap<String, String>,
    split: bool,
) {
    let service = if service.trim().is_empty() {
        DEFAULT_DVM_SERVICE
    } else {
        service.trim()
    };
    tags.push(vec!["service".to_owned(), service.to_owned()]);
    tags.push(vec![
        "bid".to_owned(),
        bid_msats.to_string(),
        "msats".to_owned(),
    ]);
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
    for (key, value) in params {
        if key == "model" || key == "max_tokens" || key.trim().is_empty() {
            continue;
        }
        tags.push(vec!["param".to_owned(), key.clone(), value.clone()]);
    }
    if split {
        tags.push(vec!["split".to_owned(), "true".to_owned()]);
    }
}

/// Parse a `bid` tag value into millisatoshis.
fn parse_bid_tag(event: &NostrEvent) -> NetResult<u64> {
    let Some(tag) = event
        .tags
        .iter()
        .find(|tag| tag.first().map(String::as_str) == Some("bid") && tag.get(1).is_some())
    else {
        return Ok(0);
    };
    let raw = tag.get(1).map_or_default(String::as_str);
    let amount = raw.trim().parse::<u64>().map_err(|err| {
        NetError::Nostr(format!("NIP-90 `bid` tag value `{raw}` is invalid: {err}"))
    })?;
    let unit = tag.get(2).map(|value| value.trim().to_ascii_lowercase());
    match unit.as_deref() {
        Some("sats" | "sat") => amount.checked_mul(1_000).ok_or_else(|| {
            NetError::Nostr("NIP-90 `bid` tag sats value overflows millisatoshis".into())
        }),
        Some("msats" | "msat" | "") | None => Ok(amount),
        Some(other) => Err(NetError::Nostr(format!(
            "unknown NIP-90 `bid` unit `{other}` (expected sats | msats)"
        ))),
    }
}

/// Parse common request tags (`service`, `bid`, `split`, arbitrary `param`s).
fn parse_request_tags(
    event: &NostrEvent,
) -> NetResult<(String, u64, BTreeMap<String, String>, bool)> {
    let service = event
        .first_tag_value("service")
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(DEFAULT_DVM_SERVICE)
        .to_owned();
    let bid_msats = parse_bid_tag(event)?;
    let split = event
        .first_tag_value("split")
        .is_some_and(|value| value.eq_ignore_ascii_case("true") || value == "1");
    let mut params = BTreeMap::new();
    for tag in &event.tags {
        if tag.first().map(String::as_str) == Some("param")
            && let (Some(k), Some(v)) = (tag.get(1), tag.get(2))
            && !k.trim().is_empty()
        {
            params.insert(k.clone(), v.clone());
        }
    }
    Ok((service, bid_msats, params, split))
}

/// Payment tag values for feedback/result builders (T-14.2).
fn append_payment_tag(tags: &mut Vec<Vec<String>>, payment: Option<&DvmPayment>) {
    if let Some(payment) = payment {
        tags.push(payment.to_tag());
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
    /// Generalized service identifier (`llm-inference` for legacy requests).
    pub service: String,
    /// Bid in millisatoshis (`0` for free requests).
    pub bid_msats: u64,
    /// Arbitrary `param` key-value tags (including `model`/`max_tokens` when present).
    pub params: BTreeMap<String, String>,
    /// Whether the job may be split into collaborative chunks.
    pub split: bool,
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
        push_request_tags(
            &mut tags,
            DEFAULT_DVM_SERVICE,
            model,
            max_tokens,
            0,
            &BTreeMap::new(),
            false,
        );
        if let Some(provider_pk) = target_provider_pubkey {
            tags.push(vec!["p".to_owned(), provider_pk.to_owned()]);
        }
        NostrEvent::new_signed(client_keys, kind, tags, "")
    }

    /// Build and sign a generalized NIP-90 request event from a [`DvmRequestSpec`].
    pub fn build_general_event(
        client_keys: &NostrKeypair,
        spec: &DvmRequestSpec,
        target_provider_pubkey: Option<&str>,
        kind: u16,
    ) -> NetResult<NostrEvent> {
        if spec.prompt.is_empty() {
            return Err(NetError::Nostr("DVM prompt must not be empty".into()));
        }
        let mut tags = vec![vec!["i".to_owned(), spec.prompt.clone(), "text".to_owned()]];
        push_request_tags(
            &mut tags,
            &spec.service,
            spec.model.as_deref(),
            spec.max_tokens,
            spec.bid_msats,
            &spec.params,
            spec.split,
        );
        if let Some(provider_pk) = target_provider_pubkey {
            tags.push(vec!["p".to_owned(), provider_pk.to_owned()]);
        }
        NostrEvent::new_signed(client_keys, kind, tags, "")
    }

    /// Build and sign a NIP-44 encrypted generalized NIP-90 request event.
    pub fn build_general_encrypted_event(
        client_keys: &NostrKeypair,
        provider_x25519_pub_hex: &str,
        spec: &DvmRequestSpec,
        target_provider_pubkey: Option<&str>,
        kind: u16,
    ) -> NetResult<NostrEvent> {
        if spec.prompt.is_empty() {
            return Err(NetError::Nostr("DVM prompt must not be empty".into()));
        }
        let peer_x25519 = from_hex_32(provider_x25519_pub_hex)?;
        let cipher = Nip44Cipher::between(client_keys, &peer_x25519);
        let ciphertext = cipher.encrypt(&spec.prompt)?;
        let client_x25519_hex = to_hex(&x25519_pubkey(client_keys));
        let mut tags = vec![vec!["i".to_owned(), ciphertext, "text".to_owned()]];
        push_request_tags(
            &mut tags,
            &spec.service,
            spec.model.as_deref(),
            spec.max_tokens,
            spec.bid_msats,
            &spec.params,
            spec.split,
        );
        if let Some(provider_pk) = target_provider_pubkey {
            tags.push(vec!["p".to_owned(), provider_pk.to_owned()]);
        }
        tags.push(vec!["encrypted".to_owned(), "nip44".to_owned()]);
        tags.push(vec!["x25519".to_owned(), client_x25519_hex]);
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
        push_request_tags(
            &mut tags,
            DEFAULT_DVM_SERVICE,
            model,
            max_tokens,
            0,
            &BTreeMap::new(),
            false,
        );
        if let Some(provider_pk) = target_provider_pubkey {
            tags.push(vec!["p".to_owned(), provider_pk.to_owned()]);
        }
        tags.push(vec!["encrypted".to_owned(), "nip44".to_owned()]);
        tags.push(vec!["x25519".to_owned(), client_x25519_hex]);

        NostrEvent::new_signed(client_keys, kind, tags, "")
    }

    /// Validate the `x25519` peer tag of an encrypted request.
    ///
    /// BitOS carries the sender's x-only secp256k1 Nostr pubkey in the
    /// legacy-named `x25519` wire tag (standard NIP-44 uses secp256k1 ECDH,
    /// not Curve25519). A tag that differs from the event sender pubkey or
    /// is not a valid secp256k1 point indicates a stale key convention.
    pub fn validate_nip44_peer(&self) -> NetResult<()> {
        if !self.encrypted {
            return Ok(());
        }
        let peer = self.client_x25519_pubkey.as_deref().ok_or_else(|| {
            NetError::Nostr(format!(
                "encrypted DVM request {} missing `x25519` tag",
                self.event_id
            ))
        })?;
        if !peer.eq_ignore_ascii_case(&self.client_pubkey) {
            return Err(NetError::Nostr(format!(
                "`x25519` tag {peer} does not match sender pubkey {} (stale Curve25519 key convention? rebuild client and provider from the same revision)",
                self.client_pubkey
            )));
        }
        let peer_bytes = from_hex_32(peer)?;
        validate_nip44_pubkey(&peer_bytes)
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
        if !event.verify()? {
            return Err(NetError::Nostr(
                "invalid NIP-90 request event ID or signature".into(),
            ));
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
        let (service, bid_msats, params, split) = parse_request_tags(event)?;

        Ok(Self {
            event_id: event.id.clone(),
            client_pubkey: event.pubkey.clone(),
            prompt,
            model,
            max_tokens,
            encrypted,
            client_x25519_pubkey,
            service,
            bid_msats,
            params,
            split,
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
    /// Optional BOLT11/Cashu payment challenge attached to this feedback event.
    pub payment: Option<DvmPayment>,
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

    /// Build and sign a NIP-90 feedback event with an optional payment challenge.
    pub fn build_event_with_payment(
        provider_keys: &NostrKeypair,
        request_id: &str,
        client_pubkey: &str,
        status: &str,
        partial_content: &str,
        payment: Option<&DvmPayment>,
        kind: u16,
    ) -> NetResult<NostrEvent> {
        let mut tags = vec![
            vec!["status".to_owned(), status.to_owned()],
            vec!["e".to_owned(), request_id.to_owned()],
            vec!["p".to_owned(), client_pubkey.to_owned()],
        ];
        append_payment_tag(&mut tags, payment);
        NostrEvent::new_signed(provider_keys, kind, tags, partial_content)
    }

    /// Build and sign a NIP-44 encrypted NIP-90 feedback event with an optional payment challenge.
    #[allow(clippy::too_many_arguments)]
    pub fn build_event_encrypted_with_payment(
        provider_keys: &NostrKeypair,
        peer_x25519_pub_hex: &str,
        request_id: &str,
        client_pubkey: &str,
        status: &str,
        plaintext_content: &str,
        payment: Option<&DvmPayment>,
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
        let mut tags = vec![
            vec!["status".to_owned(), status.to_owned()],
            vec!["e".to_owned(), request_id.to_owned()],
            vec!["p".to_owned(), client_pubkey.to_owned()],
        ];
        append_payment_tag(&mut tags, payment);
        tags.push(vec!["encrypted".to_owned(), "nip44".to_owned()]);
        tags.push(vec!["x25519".to_owned(), provider_x25519_hex]);
        NostrEvent::new_signed(provider_keys, kind, tags, content)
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
        if !event.verify()? {
            return Err(NetError::Nostr(
                "invalid NIP-90 feedback event ID or signature".into(),
            ));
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
            payment: DvmPayment::from_event(event)?,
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
    /// Optional BOLT11/Cashu payment challenge attached to this result event.
    pub payment: Option<DvmPayment>,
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

    /// Build and sign a NIP-90 result event with an optional payment challenge.
    #[allow(clippy::too_many_arguments)]
    pub fn build_event_with_payment(
        provider_keys: &NostrKeypair,
        request_id: &str,
        client_pubkey: &str,
        output_text: &str,
        payment: Option<&DvmPayment>,
        kind: u16,
    ) -> NetResult<NostrEvent> {
        let mut tags = vec![
            vec!["e".to_owned(), request_id.to_owned()],
            vec!["p".to_owned(), client_pubkey.to_owned()],
        ];
        append_payment_tag(&mut tags, payment);
        NostrEvent::new_signed(provider_keys, kind, tags, output_text)
    }

    /// Build and sign a NIP-44 encrypted NIP-90 result event with an optional payment challenge.
    #[allow(clippy::too_many_arguments)]
    pub fn build_event_encrypted_with_payment(
        provider_keys: &NostrKeypair,
        peer_x25519_pub_hex: &str,
        request_id: &str,
        client_pubkey: &str,
        plaintext_content: &str,
        payment: Option<&DvmPayment>,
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
        let mut tags = vec![
            vec!["e".to_owned(), request_id.to_owned()],
            vec!["p".to_owned(), client_pubkey.to_owned()],
        ];
        append_payment_tag(&mut tags, payment);
        tags.push(vec!["encrypted".to_owned(), "nip44".to_owned()]);
        tags.push(vec!["x25519".to_owned(), provider_x25519_hex]);
        NostrEvent::new_signed(provider_keys, kind, tags, content)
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
        if !event.verify()? {
            return Err(NetError::Nostr(
                "invalid NIP-90 result event ID or signature".into(),
            ));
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
            payment: DvmPayment::from_event(event)?,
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

    /// Publish a generalized plaintext NIP-90 job request and return its event ID.
    pub fn submit_general_job(
        &self,
        spec: &DvmRequestSpec,
        target_provider_pubkey: Option<&str>,
    ) -> NetResult<String> {
        self.kinds.validate()?;
        let ev = DvmTextRequest::build_general_event(
            &self.keys,
            spec,
            target_provider_pubkey,
            self.kinds.request,
        )?;
        let id = ev.id.clone();
        self.pool.publish(ev)?;
        Ok(id)
    }

    /// Publish a NIP-44 encrypted generalized NIP-90 job request and return its event ID.
    pub fn submit_general_job_encrypted(
        &self,
        provider_x25519_pub_hex: &str,
        spec: &DvmRequestSpec,
        target_provider_pubkey: Option<&str>,
    ) -> NetResult<String> {
        self.kinds.validate()?;
        let ev = DvmTextRequest::build_general_encrypted_event(
            &self.keys,
            provider_x25519_pub_hex,
            spec,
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
            req.validate_nip44_peer()?;
            let client_x25519_hex = req.client_x25519_pubkey.as_deref().ok_or_else(|| {
                NetError::Nostr(format!(
                    "encrypted DVM request {} missing `x25519` tag",
                    req.event_id
                ))
            })?;
            let client_x25519 = from_hex_32(client_x25519_hex)?;
            validate_nip44_pubkey(&client_x25519)?;
            let cipher = Nip44Cipher::between(&self.keys, &client_x25519);
            let plaintext_prompt = cipher.decrypt(&req.prompt).map_err(|err| {
                NetError::Nostr(format!(
                    "NIP-44 request {} decryption failed (key convention mismatch between client and provider? rebuild both from the same revision): {err}",
                    req.event_id
                ))
            })?;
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
        assert_eq!(client_x25519_hex, client_keys.pubkey_hex());
        assert_eq!(provider_x25519_hex, provider_keys.pubkey_hex());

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
    fn encrypted_request_rejects_x25519_tag_that_differs_from_sender_pubkey() {
        let bus = InMemoryRelayBus::new();
        let relays = vec!["wss://relay.bitos.local".to_owned()];
        let client_keys = NostrKeypair::generate_seeded(711);
        let provider_keys = NostrKeypair::generate_seeded(712);
        let stale_client_keys = NostrKeypair::generate_seeded(713);
        let provider_x25519_hex = to_hex(&x25519_pubkey(&provider_keys));
        let stale_tag = stale_client_keys.pubkey_hex();

        let raw_event = DvmTextRequest::build_encrypted_event(
            &client_keys,
            &provider_x25519_hex,
            "SECRET PROMPT",
            Some("bitos-nano"),
            Some(8),
            Some(&provider_keys.pubkey_hex()),
        )
        .unwrap();
        let mut tags = raw_event.tags;
        for tag in &mut tags {
            if tag.first().map(String::as_str) == Some("x25519") {
                tag[1] = stale_tag.clone();
            }
        }
        let stale_event =
            NostrEvent::new_signed(&client_keys, raw_event.kind, tags, &raw_event.content).unwrap();
        let request =
            DvmTextRequest::from_event_with_kind(&stale_event, KIND_DVM_TEXT_GEN_REQUEST).unwrap();

        let peer_err = request.validate_nip44_peer().unwrap_err().to_string();
        assert!(
            peer_err.contains("does not match sender pubkey"),
            "{peer_err}"
        );

        let provider = DvmProvider::new(provider_keys, relay_pool(&relays, &bus));
        let err = provider
            .process_request(&request, |_| Ok("never".to_owned()))
            .unwrap_err()
            .to_string();
        assert!(err.contains("does not match sender pubkey"), "{err}");
        assert_eq!(all_events(&bus).len(), 0);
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

    #[test]
    #[allow(clippy::too_many_lines)]
    fn generalized_nip90_requests_roundtrip_paid_free_iot_and_splittable() {
        let client_keys = NostrKeypair::generate_seeded(751);
        let provider_keys = NostrKeypair::generate_seeded(752);
        let provider_pk = provider_keys.pubkey_hex();

        // Paid splittable general-compute job with arbitrary params.
        let paid = DvmRequestSpec::new("general-compute", "compute embedding batch")
            .with_bid_msats(2_500_000)
            .with_param("role", "embed")
            .with_param("priority", "high")
            .with_split(true);
        let paid_ev = DvmTextRequest::build_general_event(
            &client_keys,
            &paid,
            Some(&provider_pk),
            KIND_DVM_GENERAL_REQUEST,
        )
        .unwrap();
        assert_eq!(paid_ev.kind, KIND_DVM_GENERAL_REQUEST);
        assert!(paid_ev.verify_id().unwrap());
        assert_eq!(
            paid_ev
                .tags
                .iter()
                .find(|tag| tag.first().map(String::as_str) == Some("bid"))
                .cloned(),
            Some(vec![
                "bid".to_owned(),
                "2500000".to_owned(),
                "msats".to_owned()
            ])
        );
        let parsed_paid =
            DvmTextRequest::from_event_with_kind(&paid_ev, KIND_DVM_GENERAL_REQUEST).unwrap();
        assert_eq!(parsed_paid.service, "general-compute");
        assert_eq!(parsed_paid.bid_msats, 2_500_000);
        assert!(parsed_paid.split);
        assert_eq!(
            parsed_paid.params.get("role").map(String::as_str),
            Some("embed")
        );
        assert_eq!(
            parsed_paid.params.get("priority").map(String::as_str),
            Some("high")
        );
        assert_eq!(parsed_paid.prompt, "compute embedding batch");

        // Free community contributor LLM job with bid 0.
        let free = DvmRequestSpec::new("llm-inference", "hello free node")
            .with_model("bitos-nano")
            .with_max_tokens(32)
            .with_bid_msats(0);
        let free_ev = DvmTextRequest::build_general_event(
            &client_keys,
            &free,
            Some(&provider_pk),
            KIND_DVM_GENERAL_REQUEST,
        )
        .unwrap();
        let parsed_free =
            DvmTextRequest::from_event_with_kind(&free_ev, KIND_DVM_GENERAL_REQUEST).unwrap();
        assert_eq!(parsed_free.service, "llm-inference");
        assert_eq!(parsed_free.bid_msats, 0);
        assert!(!parsed_free.split);
        assert_eq!(parsed_free.model.as_deref(), Some("bitos-nano"));
        assert_eq!(parsed_free.max_tokens, Some(32));

        // Free IoT sensor query.
        let iot = DvmRequestSpec::new("iot-sensor", "{\"op\":\"read\",\"pin\":4}")
            .with_bid_msats(0)
            .with_param("sensor", "temperature")
            .with_param("unit", "c");
        let iot_ev = DvmTextRequest::build_general_event(
            &client_keys,
            &iot,
            Some(&provider_pk),
            KIND_DVM_GENERAL_REQUEST,
        )
        .unwrap();
        let parsed_iot =
            DvmTextRequest::from_event_with_kind(&iot_ev, KIND_DVM_GENERAL_REQUEST).unwrap();
        assert_eq!(parsed_iot.service, "iot-sensor");
        assert_eq!(parsed_iot.bid_msats, 0);
        assert_eq!(
            parsed_iot.params.get("sensor").map(String::as_str),
            Some("temperature")
        );
        assert_eq!(parsed_iot.params.get("unit").map(String::as_str), Some("c"));

        // Legacy 5050 builder still defaults to llm-inference with a free bid.
        let legacy = DvmTextRequest::build_event(
            &client_keys,
            "legacy prompt",
            None,
            None,
            Some(&provider_pk),
        )
        .unwrap();
        let parsed_legacy = DvmTextRequest::from_event(&legacy).unwrap();
        assert_eq!(parsed_legacy.service, DEFAULT_DVM_SERVICE);
        assert_eq!(parsed_legacy.bid_msats, 0);
        assert!(!parsed_legacy.split);

        // Sats-denominated bid tags are normalized to millisatoshis.
        let sats_event = NostrEvent::new_signed(
            &client_keys,
            KIND_DVM_GENERAL_REQUEST,
            vec![
                vec!["i".to_owned(), "paid".to_owned(), "text".to_owned()],
                vec!["service".to_owned(), "image-gen".to_owned()],
                vec!["bid".to_owned(), "21".to_owned(), "sats".to_owned()],
            ],
            "",
        )
        .unwrap();
        let parsed_sats =
            DvmTextRequest::from_event_with_kind(&sats_event, KIND_DVM_GENERAL_REQUEST).unwrap();
        assert_eq!(parsed_sats.service, "image-gen");
        assert_eq!(parsed_sats.bid_msats, 21_000);
    }

    #[test]
    fn generalized_nip90_nip44_e2ee_and_payment_challenges_roundtrip() {
        let bus = InMemoryRelayBus::new();
        let relays = vec!["wss://relay.bitos.local".to_owned()];
        let client_keys = NostrKeypair::generate_seeded(761);
        let provider_keys = NostrKeypair::generate_seeded(762);
        let provider_pk = provider_keys.pubkey_hex();
        let provider_x25519_hex = to_hex(&x25519_pubkey(&provider_keys));

        let client = DvmClient::new(client_keys.clone(), relay_pool(&relays, &bus))
            .with_kinds(DvmKinds::GENERAL);
        let provider = DvmProvider::new(provider_keys.clone(), relay_pool(&relays, &bus))
            .with_kinds(DvmKinds::GENERAL)
            .with_require_nip44(true);

        let spec = DvmRequestSpec::new("general-compute", "SECRET SPLIT PAYLOAD")
            .with_bid_msats(1_235_000)
            .with_param("chunks", "4")
            .with_split(true);
        let req_id = client
            .submit_general_job_encrypted(&provider_x25519_hex, &spec, Some(&provider_pk))
            .unwrap();

        let raw_requests = bus
            .query(&NostrFilter {
                kinds: Some(vec![KIND_DVM_GENERAL_REQUEST]),
                ..NostrFilter::default()
            })
            .unwrap();
        assert_eq!(raw_requests.len(), 1);
        assert!(!raw_requests[0].content.contains("SECRET"));
        assert!(
            !raw_requests[0]
                .tags
                .iter()
                .flatten()
                .any(|v| v.contains("SECRET SPLIT PAYLOAD"))
        );
        assert_eq!(
            raw_requests[0].first_tag_value("service"),
            Some("general-compute")
        );
        assert_eq!(raw_requests[0].first_tag_value("bid"), Some("1235000"));
        assert_eq!(raw_requests[0].first_tag_value("split"), Some("true"));

        let pending = provider.poll_requests().unwrap();
        assert_eq!(pending.len(), 1);
        assert!(pending[0].encrypted);
        assert_eq!(pending[0].service, "general-compute");
        assert_eq!(pending[0].bid_msats, 1_235_000);
        assert!(pending[0].split);
        assert_eq!(
            pending[0].params.get("chunks").map(String::as_str),
            Some("4")
        );
        assert_ne!(pending[0].prompt, "SECRET SPLIT PAYLOAD");

        let seen = Arc::new(Mutex::new(String::new()));
        let captured = Arc::clone(&seen);
        let output = provider
            .process_request(&pending[0], |req| {
                *captured.lock().unwrap() = req.prompt.clone();
                Ok("SECRET SPLIT RESULT".to_owned())
            })
            .unwrap();
        assert_eq!(output, "SECRET SPLIT RESULT");
        assert_eq!(*seen.lock().unwrap(), "SECRET SPLIT PAYLOAD");

        // Attach BOLT11 and Cashu payment challenges to encrypted feedback/result events.
        let bolt11 = DvmPayment::bolt11(
            "lnbc1pvjluezpp5qqqsyqcyq5rqwzqfqqqsyqcyq5rqwzqfqqqsyqcyq5rqwzqfqypq",
        );
        let cashu = DvmPayment::cashu("cashuAeyJ0b2tlbiI6W119");
        let fb_payment = DvmFeedback::build_event_encrypted_with_payment(
            &provider_keys,
            &to_hex(&x25519_pubkey(&client_keys)),
            &req_id,
            &client_keys.pubkey_hex(),
            "payment_required",
            "",
            Some(&bolt11),
            KIND_DVM_JOB_FEEDBACK,
        )
        .unwrap();
        provider.pool.publish(fb_payment).unwrap();

        let res_payment = DvmResult::build_event_encrypted_with_payment(
            &provider_keys,
            &to_hex(&x25519_pubkey(&client_keys)),
            &req_id,
            &client_keys.pubkey_hex(),
            "SECRET SPLIT RESULT",
            Some(&cashu),
            KIND_DVM_GENERAL_RESULT,
        )
        .unwrap();
        provider.pool.publish(res_payment).unwrap();

        // Client decrypts content while preserving generalized metadata and payment challenges.
        let (feedbacks, results) = client.poll_responses(&req_id).unwrap();
        let paid_fb = feedbacks
            .iter()
            .find(|fb| fb.status == "payment_required")
            .expect("payment feedback");
        assert_eq!(paid_fb.payment.as_ref(), Some(&bolt11));
        let paid_res = results
            .iter()
            .find(|res| res.payment.is_some())
            .expect("paid result");
        assert_eq!(paid_res.output_text, "SECRET SPLIT RESULT");
        assert_eq!(paid_res.payment.as_ref(), Some(&cashu));
        assert_eq!(paid_res.request_id, req_id);
    }
}
