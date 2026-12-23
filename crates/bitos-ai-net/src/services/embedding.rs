//! Native `embedding` service wire contract (T-16.1).
//!
//! Advertises `service: embedding` through `kind: 31990` capability events and
//! exchanges batch embedding jobs over `kind: 5000` / `kind: 6000` for local and
//! distributed EN/TH/LO retrieval-augmented generation.

use std::collections::BTreeMap;

use crate::error::{NetError, NetResult};
use crate::marketplace::types::{SERVICE_EMBEDDING, ServiceMode, ServicePricing};
use crate::nostr::discovery::{CapabilityQuery, NodeCapability};
use crate::nostr::dvm::DvmTextRequest;
use crate::nostr::event::NostrEvent;
use crate::nostr::keys::NostrKeypair;
use crate::services::common::{
    ServiceAdvertisement, build_service_request_event, build_service_result_event,
    parse_service_request,
};

/// Default token pooling strategy for embedding requests.
pub const DEFAULT_POOLING: &str = "mean";

/// Request/result payload parameters for `service: embedding`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddingServiceParams {
    /// Optional model identifier override.
    pub model: Option<String>,
    /// Pooling strategy (`mean` or `last_token`).
    pub pooling: String,
    /// Whether vectors are L2-normalized.
    pub normalize: bool,
}

impl Default for EmbeddingServiceParams {
    fn default() -> Self {
        Self {
            model: None,
            pooling: DEFAULT_POOLING.to_owned(),
            normalize: true,
        }
    }
}

impl EmbeddingServiceParams {
    /// Parse parameters from a generalized DVM request.
    pub fn parse(params: &BTreeMap<String, String>) -> NetResult<Self> {
        let model = params
            .get("model")
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty());
        let pooling = params
            .get("pooling")
            .map_or(DEFAULT_POOLING, |value| value.trim())
            .to_ascii_lowercase();
        let pooling = match pooling.as_str() {
            "mean" => "mean".to_owned(),
            "last" | "last_token" | "last-token" => "last_token".to_owned(),
            other => {
                return Err(NetError::Marketplace(format!(
                    "unsupported embedding pooling `{other}` (expected mean | last_token)"
                )));
            }
        };
        let normalize = match params.get("normalize").map(|value| value.trim()) {
            None => true,
            Some(value) if value.eq_ignore_ascii_case("true") || value == "1" => true,
            Some(value) if value.eq_ignore_ascii_case("false") || value == "0" => false,
            Some(other) => {
                return Err(NetError::Marketplace(format!(
                    "invalid embedding normalize value `{other}` (expected true | false)"
                )));
            }
        };
        Ok(Self {
            model,
            pooling,
            normalize,
        })
    }

    /// Convert into DVM `param` tags.
    #[must_use]
    pub fn to_param_map(&self) -> BTreeMap<String, String> {
        let mut params = BTreeMap::new();
        if let Some(model) = &self.model {
            params.insert("model".to_owned(), model.clone());
        }
        params.insert("pooling".to_owned(), self.pooling.clone());
        params.insert("normalize".to_owned(), self.normalize.to_string());
        params
    }
}

/// Parsed embedding request envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddingServiceRequest {
    pub request: DvmTextRequest,
    pub params: EmbeddingServiceParams,
    pub texts: Vec<String>,
}

/// Build the `kind: 31990` capability configuration for an embedding node.
#[must_use]
pub fn advertisement(
    model: &str,
    mode: ServiceMode,
    pricing: ServicePricing,
    hardware_class: &str,
) -> ServiceAdvertisement {
    let mut ad = ServiceAdvertisement::new(SERVICE_EMBEDDING, mode, pricing, hardware_class);
    if !model.trim().is_empty() {
        ad = ad.with_models(vec![model.trim().to_owned()]);
    }
    ad
}

/// Sign a `kind: 31990` capability event advertising `service: embedding`.
pub fn advertise_event(
    keys: &NostrKeypair,
    model: &str,
    mode: ServiceMode,
    pricing: ServicePricing,
    hardware_class: &str,
) -> NetResult<NostrEvent> {
    advertisement(model, mode, pricing, hardware_class).to_signed_event(keys)
}

/// Return `true` when `capability` advertises the native embedding service.
#[must_use]
pub fn matches_embedding_service(capability: &NodeCapability) -> bool {
    capability.matches(&CapabilityQuery {
        service: Some(SERVICE_EMBEDDING.to_owned()),
        ..CapabilityQuery::default()
    })
}

/// Build and sign a `kind: 5000` embedding job request event.
pub fn build_request_event(
    client_keys: &NostrKeypair,
    texts: &[String],
    params: &EmbeddingServiceParams,
    bid_msats: u64,
    target_provider_pubkey: Option<&str>,
) -> NetResult<NostrEvent> {
    if texts.is_empty() {
        return Err(NetError::Marketplace(
            "embedding request must contain at least one text".into(),
        ));
    }
    if let Some((index, _)) = texts.iter().enumerate().find(|(_, text)| text.is_empty()) {
        return Err(NetError::Marketplace(format!(
            "embedding request text at index {index} must not be empty"
        )));
    }
    let payload = if texts.len() == 1 {
        texts[0].clone()
    } else {
        serde_json::to_string(texts).map_err(|err| {
            NetError::Marketplace(format!("failed to serialize embedding batch input: {err}"))
        })?
    };
    let param_map = params.to_param_map();
    build_service_request_event(
        client_keys,
        SERVICE_EMBEDDING,
        &payload,
        None,
        &param_map,
        bid_msats,
        false,
        target_provider_pubkey,
    )
}

/// Parse a `kind: 5000` embedding request event.
pub fn parse_request(event: &NostrEvent) -> NetResult<EmbeddingServiceRequest> {
    let request = parse_service_request(event, SERVICE_EMBEDDING)?;
    let params = EmbeddingServiceParams::parse(&request.params)?;
    let texts = if let Ok(batch) = serde_json::from_str::<Vec<String>>(&request.prompt) {
        batch
    } else {
        vec![request.prompt.clone()]
    };
    if texts.is_empty() {
        return Err(NetError::Marketplace(
            "embedding request contains no input texts".into(),
        ));
    }
    if let Some((index, _)) = texts.iter().enumerate().find(|(_, text)| text.is_empty()) {
        return Err(NetError::Marketplace(format!(
            "embedding request text at index {index} must not be empty"
        )));
    }
    Ok(EmbeddingServiceRequest {
        request,
        params,
        texts,
    })
}

/// Build and sign a `kind: 6000` embedding result event with an OpenAI-shaped JSON body.
pub fn build_result_event(
    provider_keys: &NostrKeypair,
    request: &DvmTextRequest,
    model: &str,
    embeddings: &[Vec<f32>],
    prompt_tokens: usize,
) -> NetResult<NostrEvent> {
    if embeddings.is_empty() {
        return Err(NetError::Marketplace(
            "embedding result must contain at least one vector".into(),
        ));
    }
    let data: Vec<serde_json::Value> = embeddings
        .iter()
        .enumerate()
        .map(|(index, embedding)| {
            serde_json::json!({
                "object": "embedding",
                "index": index,
                "embedding": embedding,
            })
        })
        .collect();
    let body = serde_json::json!({
        "object": "list",
        "model": model,
        "data": data,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "total_tokens": prompt_tokens,
        },
    });
    let content = serde_json::to_string(&body).map_err(|err| {
        NetError::Marketplace(format!("failed to serialize embedding result: {err}"))
    })?;
    build_service_result_event(
        provider_keys,
        request,
        SERVICE_EMBEDDING,
        &content,
        None,
        Some("application/json"),
        None,
    )
}

#[cfg(all(test, feature = "nostr"))]
mod tests {
    use super::*;
    use crate::marketplace::types::PricingUnit;
    use crate::nostr::discovery::NodeStatus;
    use crate::services::common::parse_service_result;

    fn paid_per_request(amount: u64) -> ServicePricing {
        ServicePricing {
            amount_msats: amount,
            unit: PricingUnit::PerRequest,
        }
    }

    #[test]
    fn advertises_embedding_service_via_kind_31990() {
        let keys = NostrKeypair::generate_seeded(1601);
        let event = advertise_event(
            &keys,
            "bitos-seed-nano",
            ServiceMode::Free,
            ServicePricing::free(),
            "apple-m1",
        )
        .unwrap();
        assert_eq!(event.kind, 31990);
        assert!(
            event
                .tags
                .iter()
                .any(|tag| tag.as_slice() == ["service", "embedding"])
        );
        let capability = NodeCapability::from_event(&event).unwrap();
        assert_eq!(capability.service_types, vec![SERVICE_EMBEDDING.to_owned()]);
        assert_eq!(capability.mode, ServiceMode::Free);
        assert_eq!(capability.hardware_class, "apple-m1");
        assert_eq!(capability.models, vec!["bitos-seed-nano".to_owned()]);
        assert_eq!(capability.status, NodeStatus::Online);
        assert!(matches_embedding_service(&capability));
        assert!(capability.matches(&CapabilityQuery {
            service: Some(SERVICE_EMBEDDING.to_owned()),
            mode: Some(ServiceMode::Free),
            hardware_class: Some("apple-m1".to_owned()),
            only_available: true,
            ..CapabilityQuery::default()
        }));
    }

    #[test]
    fn request_and_result_roundtrip_multilingual_batch() {
        let client_keys = NostrKeypair::generate_seeded(1602);
        let provider_keys = NostrKeypair::generate_seeded(1603);
        let texts = vec![
            "BitOS Intelligence decentralized compute".to_owned(),
            "ສະບາຍດີ ປັນຍາປະດິດ".to_owned(),
            "สวัสดีครับ ปัญญาประดิษฐ์".to_owned(),
        ];
        let params = EmbeddingServiceParams {
            model: Some("seed".to_owned()),
            pooling: "mean".to_owned(),
            normalize: true,
        };
        let event = build_request_event(
            &client_keys,
            &texts,
            &params,
            0,
            Some(&provider_keys.pubkey_hex()),
        )
        .unwrap();
        assert_eq!(event.kind, 5000);
        let parsed = parse_request(&event).unwrap();
        assert_eq!(parsed.texts, texts);
        assert_eq!(parsed.params, params);
        assert_eq!(parsed.request.service, SERVICE_EMBEDDING);

        let vectors = vec![vec![1.0f32, 0.0], vec![0.0, 1.0], vec![0.5, 0.5]];
        let result_event =
            build_result_event(&provider_keys, &parsed.request, "seed", &vectors, 42).unwrap();
        assert_eq!(result_event.kind, 6000);
        let result = parse_service_result(&result_event, Some(SERVICE_EMBEDDING)).unwrap();
        assert_eq!(result.request_id, event.id);
        assert_eq!(result.provider_pubkey, provider_keys.pubkey_hex());
        assert_eq!(result.mime_type.as_deref(), Some("application/json"));
        let body: serde_json::Value = serde_json::from_str(&result.output_text).unwrap();
        assert_eq!(body["object"], "list");
        assert_eq!(body["model"], "seed");
        assert_eq!(body["data"].as_array().unwrap().len(), 3);
        assert_eq!(body["data"][2]["index"], 2);
        assert_eq!(body["usage"]["prompt_tokens"], 42);
        assert_eq!(body["usage"]["total_tokens"], 42);
    }

    #[test]
    fn rejects_invalid_requests_and_parses_single_input_and_options() {
        let keys = NostrKeypair::generate_seeded(1604);
        let params = EmbeddingServiceParams {
            model: None,
            pooling: "last_token".to_owned(),
            normalize: false,
        };
        let event = build_request_event(&keys, &["hello".to_owned()], &params, 100, None).unwrap();
        let parsed = parse_request(&event).unwrap();
        assert_eq!(parsed.texts, vec!["hello".to_owned()]);
        assert!(!parsed.params.normalize);
        assert_eq!(parsed.params.pooling, "last_token");

        assert!(build_request_event(&keys, &[], &params, 0, None).is_err());
        assert!(build_request_event(&keys, &[String::new()], &params, 0, None).is_err());

        let mut bad_params = BTreeMap::new();
        bad_params.insert("pooling".to_owned(), "cls".to_owned());
        assert!(EmbeddingServiceParams::parse(&bad_params).is_err());

        let mut bool_params = BTreeMap::new();
        bool_params.insert("normalize".to_owned(), "maybe".to_owned());
        assert!(EmbeddingServiceParams::parse(&bool_params).is_err());

        // Paid advertisement validates pricing and advertises it.
        let ad = advertise_event(
            &keys,
            "seed",
            ServiceMode::Paid,
            paid_per_request(2_500),
            "cpu-x86",
        )
        .unwrap();
        let cap = NodeCapability::from_event(&ad).unwrap();
        assert_eq!(cap.pricing, paid_per_request(2_500));
        assert_eq!(cap.mode, ServiceMode::Paid);
    }
}
