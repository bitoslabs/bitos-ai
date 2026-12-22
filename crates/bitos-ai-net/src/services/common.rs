//! Shared wire-contract helpers for EPIC-16 service worker plugins.
//!
//! All service workers exchange NIP-90 events (`kind: 5000` requests, `kind: 7000`
//! progress, `kind: 6000` results) and advertise `kind: 31990` capabilities.
//! Large payloads live on Blossom (BUD-01) and are referenced by their SHA-256 hash.

use std::collections::BTreeMap;

use crate::error::{NetError, NetResult};
use crate::marketplace::types::{PricingUnit, ServiceMode, ServicePricing};
use crate::nostr::blossom::{BlobDescriptor, BlossomTransport, sha256_hex};
use crate::nostr::discovery::{NodeCapability, NodeStatus};
use crate::nostr::dvm::{
    DvmKinds, DvmPayment, DvmTextRequest, KIND_DVM_GENERAL_REQUEST, push_request_tags,
};
use crate::nostr::event::{NostrEvent, NostrFilter};
use crate::nostr::keys::NostrKeypair;
use crate::nostr::keys::to_hex;
use crate::nostr::nip44::x25519_pubkey;

/// Tag/param key carrying the input Blossom SHA-256 hash.
pub const PARAM_INPUT_SHA256: &str = "input_sha256";
/// Alternate param keys accepted for Blossom input hashes from external clients.
pub const INPUT_SHA256_ALIASES: [&str; 4] = [
    "input_sha256",
    "input_blossom_sha256",
    "blossom_sha256",
    "sha256",
];

/// Validate a 64-character lowercase/uppercase hexadecimal SHA-256 digest.
#[must_use]
pub fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Validate and normalize a SHA-256 hex digest to lowercase.
pub fn validate_sha256_hex(value: &str) -> NetResult<String> {
    let trimmed = value.trim();
    if !is_sha256_hex(trimmed) {
        return Err(NetError::BlobStore(format!(
            "invalid SHA-256 digest `{trimmed}` (expected 64 hex characters)"
        )));
    }
    Ok(trimmed.to_ascii_lowercase())
}

/// Parse a `kind: 5000` service request event and verify its advertised service.
pub fn parse_service_request(
    event: &NostrEvent,
    expected_service: &str,
) -> NetResult<DvmTextRequest> {
    let request = DvmTextRequest::from_event_with_kind(event, KIND_DVM_GENERAL_REQUEST)?;
    if !request
        .service
        .trim()
        .eq_ignore_ascii_case(expected_service.trim())
    {
        return Err(NetError::Marketplace(format!(
            "service worker serves `{expected_service}`, got `{}`",
            request.service
        )));
    }
    Ok(request)
}

/// Extract the Blossom input SHA-256 from the event `x` tag or request params.
pub fn request_input_sha256(
    event: &NostrEvent,
    request: &DvmTextRequest,
) -> NetResult<Option<String>> {
    if let Some(sha) = event.first_tag_value("x") {
        return validate_sha256_hex(sha).map(Some);
    }
    if let Some(sha) = request.params.get("input_sha256") {
        return validate_sha256_hex(sha).map(Some);
    }
    for key in INPUT_SHA256_ALIASES {
        if let Some(sha) = request.params.get(key) {
            return validate_sha256_hex(sha).map(Some);
        }
    }
    Ok(None)
}

/// Build and sign a generalized `kind: 5000` service request event.
#[allow(clippy::too_many_arguments)]
pub fn build_service_request_event(
    client_keys: &NostrKeypair,
    service: &str,
    payload: &str,
    input_sha256: Option<&str>,
    params: &BTreeMap<String, String>,
    bid_msats: u64,
    split: bool,
    target_provider_pubkey: Option<&str>,
) -> NetResult<NostrEvent> {
    if service.trim().is_empty() {
        return Err(NetError::Marketplace(
            "service request name must not be empty".into(),
        ));
    }
    let sha = input_sha256.map(validate_sha256_hex).transpose()?;
    let model = params.get("model").map(String::as_str);
    let max_tokens = params
        .get("max_tokens")
        .and_then(|value| value.parse::<usize>().ok());
    let mut tags = vec![vec!["i".to_owned(), payload.to_owned(), "text".to_owned()]];
    push_request_tags(
        &mut tags, service, model, max_tokens, bid_msats, params, split,
    );
    if let Some(sha) = sha {
        tags.push(vec!["x".to_owned(), sha]);
    }
    if let Some(provider) = target_provider_pubkey.filter(|value| !value.trim().is_empty()) {
        tags.push(vec!["p".to_owned(), provider.to_owned()]);
    }
    NostrEvent::new_signed(client_keys, KIND_DVM_GENERAL_REQUEST, tags, "")
}

/// Build and sign a generalized `kind: 6000` service result event.
///
/// Includes the request correlation tags (`e`/`p`), `service`, optional Blossom output
/// SHA-256 (`x`) and MIME type (`m`), and optional payment challenge.
#[allow(clippy::too_many_arguments)]
pub fn build_service_result_event(
    provider_keys: &NostrKeypair,
    request: &DvmTextRequest,
    service: &str,
    output_text: &str,
    output_sha256: Option<&str>,
    mime_type: Option<&str>,
    payment: Option<&DvmPayment>,
) -> NetResult<NostrEvent> {
    let mut tags = vec![
        vec!["e".to_owned(), request.event_id.clone()],
        vec!["p".to_owned(), request.client_pubkey.clone()],
        vec!["service".to_owned(), service.to_owned()],
    ];
    if let Some(sha) = output_sha256 {
        tags.push(vec!["x".to_owned(), validate_sha256_hex(sha)?]);
    }
    if let Some(mime) = mime_type.filter(|value| !value.trim().is_empty()) {
        tags.push(vec!["m".to_owned(), mime.to_owned()]);
    }
    if let Some(payment) = payment {
        tags.push(payment.to_tag());
    }
    NostrEvent::new_signed(provider_keys, DvmKinds::GENERAL.result, tags, output_text)
}

/// Parsed `kind: 6000` service result event.
#[derive(Debug, Clone, PartialEq)]
pub struct ServiceResultEvent {
    pub request_id: String,
    pub provider_pubkey: String,
    pub service: Option<String>,
    pub output_text: String,
    pub output_sha256: Option<String>,
    pub mime_type: Option<String>,
    pub payment: Option<DvmPayment>,
}

/// Parse and verify a `kind: 6000` service result event.
pub fn parse_service_result(
    event: &NostrEvent,
    expected_service: Option<&str>,
) -> NetResult<ServiceResultEvent> {
    if event.kind != DvmKinds::GENERAL.result {
        return Err(NetError::Nostr(format!(
            "expected service result kind {}, got {}",
            DvmKinds::GENERAL.result,
            event.kind
        )));
    }
    if !event.verify()? {
        return Err(NetError::Nostr(
            "service result event has invalid ID or signature".into(),
        ));
    }
    let request_id = event
        .first_tag_value("e")
        .ok_or_else(|| NetError::Nostr("service result missing `e` tag".into()))?
        .to_owned();
    let service = event.first_tag_value("service").map(str::to_owned);
    if let Some(expected) = expected_service
        && service.as_deref() != Some(expected)
    {
        return Err(NetError::Marketplace(format!(
            "service result expected `{expected}`, got {service:?}"
        )));
    }
    let output_sha256 = event
        .first_tag_value("x")
        .map(validate_sha256_hex)
        .transpose()?;
    Ok(ServiceResultEvent {
        request_id,
        provider_pubkey: event.pubkey.clone(),
        service,
        output_text: event.content.clone(),
        output_sha256,
        mime_type: event.first_tag_value("m").map(str::to_owned),
        payment: DvmPayment::from_event(event)?,
    })
}

/// Fetch a Blob from `store` and verify its content hash before returning bytes.
pub fn fetch_verified_blob<B: BlossomTransport>(
    store: &B,
    expected_sha256: &str,
) -> NetResult<Vec<u8>> {
    let expected = validate_sha256_hex(expected_sha256)?;
    let bytes = store.get_blob(&expected)?;
    let actual = sha256_hex(&bytes);
    if actual != expected {
        return Err(NetError::BlobStore(format!(
            "Blossom blob integrity mismatch: expected {expected}, got {actual}"
        )));
    }
    Ok(bytes)
}

/// Upload `data` to `store` under its computed SHA-256 and verify the descriptor hash.
pub fn put_blob_verified<B: BlossomTransport>(
    store: &B,
    data: &[u8],
    mime_type: &str,
) -> NetResult<(String, BlobDescriptor)> {
    let sha = sha256_hex(data);
    let descriptor = store.put_blob(&sha, data, mime_type)?;
    if !descriptor.sha256.eq_ignore_ascii_case(&sha) {
        return Err(NetError::BlobStore(format!(
            "Blossom store returned hash `{}` for expected `{sha}`",
            descriptor.sha256
        )));
    }
    Ok((sha, descriptor))
}

/// Configuration advertised in a `kind: 31990` service capability event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServiceAdvertisement {
    pub service: String,
    pub mode: ServiceMode,
    pub pricing: ServicePricing,
    pub hardware_class: String,
    pub models: Vec<String>,
    pub ram_mb: u64,
    pub vram_mb: u64,
}

impl ServiceAdvertisement {
    /// Build a validated advertisement with default RAM/VRAM and no model list.
    #[must_use]
    pub fn new(
        service: impl Into<String>,
        mode: ServiceMode,
        pricing: ServicePricing,
        hardware_class: impl Into<String>,
    ) -> Self {
        Self {
            service: service.into(),
            mode,
            pricing,
            hardware_class: hardware_class.into(),
            models: Vec::new(),
            ram_mb: 4_096,
            vram_mb: 0,
        }
    }

    /// Attach advertised model labels.
    #[must_use]
    pub fn with_models(mut self, models: Vec<String>) -> Self {
        self.models = models;
        self
    }

    /// Attach advertised RAM/VRAM capacity.
    #[must_use]
    pub const fn with_memory(mut self, ram_mb: u64, vram_mb: u64) -> Self {
        self.ram_mb = ram_mb;
        self.vram_mb = vram_mb;
        self
    }

    /// Validate advertisement fields and pricing/mode consistency.
    pub fn validate(&self) -> NetResult<()> {
        if self.service.trim().is_empty() {
            return Err(NetError::Marketplace(
                "service advertisement name must not be empty".into(),
            ));
        }
        if self.hardware_class.trim().is_empty() {
            return Err(NetError::Marketplace(
                "service advertisement hardware_class must not be empty".into(),
            ));
        }
        if self.models.iter().any(|model| model.trim().is_empty()) {
            return Err(NetError::Marketplace(
                "service advertisement model labels must not be empty".into(),
            ));
        }
        self.pricing.validate()?;
        if self.mode == ServiceMode::Free && self.pricing != ServicePricing::free() {
            return Err(NetError::Marketplace(
                "free service advertisement must use free pricing".into(),
            ));
        }
        if self.mode != ServiceMode::Free
            && self.pricing.unit != PricingUnit::Free
            && self.pricing.amount_msats == 0
        {
            return Err(NetError::Marketplace(
                "paid service advertisement requires a positive price".into(),
            ));
        }
        Ok(())
    }

    /// Convert into a [`NodeCapability`] record for `keys`' node pubkey.
    pub fn to_capability(&self, keys: &NostrKeypair) -> NetResult<NodeCapability> {
        self.validate()?;
        let price_msats_per_1k_tokens = if self.pricing.unit == PricingUnit::Per1kTokens {
            self.pricing.amount_msats
        } else {
            0
        };
        Ok(NodeCapability {
            node_pubkey: keys.pubkey_hex(),
            models: self.models.clone(),
            quantizations: Vec::new(),
            vram_mb: self.vram_mb,
            ram_mb: self.ram_mb,
            price_msats_per_1k_tokens,
            p2p_ticket: None,
            x25519_pubkey_hex: Some(to_hex(&x25519_pubkey(keys))),
            status: NodeStatus::Online,
            updated_at: 0,
            service_types: vec![self.service.clone()],
            mode: self.mode,
            pricing: self.pricing,
            hardware_class: self.hardware_class.clone(),
        })
    }

    /// Build a signed `kind: 31990` capability advertisement event.
    pub fn to_signed_event(&self, keys: &NostrKeypair) -> NetResult<NostrEvent> {
        self.to_capability(keys)?.to_signed_event(keys)
    }
}

/// Build and publish `event` to a relay pool (thin helper for workers/tests).
pub fn publish_event_to_pool<T: crate::nostr::relay_pool::RelayTransport>(
    pool: &crate::nostr::relay_pool::RelayPool<T>,
    event: NostrEvent,
) -> NetResult<NostrEvent> {
    pool.publish(event.clone())?;
    Ok(event)
}

/// Poll events from `pool` matching an exact kind and optional `e` tag.
pub fn poll_events_by_kind<T: crate::nostr::relay_pool::RelayTransport>(
    pool: &crate::nostr::relay_pool::RelayPool<T>,
    kind: u16,
) -> NetResult<Vec<NostrEvent>> {
    pool.poll_unique(&NostrFilter {
        kinds: Some(vec![kind]),
        ..NostrFilter::default()
    })
}
