//! Pluggable `ocr` sidecar service worker contract and reference client (T-16.3).
//!
//! Wire contract (`service: ocr`):
//! - Advertisement: `kind: 31990` capability event with `service: ocr`, `mode`,
//!   `pricing` (`per_request`), and `hardware_class`.
//! - Request: generalized NIP-90 `kind: 5000` event with:
//!   - `service` tag = `ocr`
//!   - `x` tag (or `input_sha256`/alias param) = Blossom SHA-256 of the input image
//!   - `param` tags `lang=lo,th,en` (comma-separated subset of `lo|th|en`, default
//!     `lo,th,en`) and `format=markdown|json|text` (default `markdown`)
//! - Result: `kind: 6000` event referencing the request via `e`/`p`, with
//!   `service=ocr`, `x` = SHA-256 of the uploaded JSON artifact
//!   (`application/json`) and `m` MIME type. The JSON artifact matches
//!   [`OcrResultDocument`]; the event content is the same JSON string.

use std::collections::{BTreeMap, HashSet};
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{NetError, NetResult};
use crate::marketplace::types::{PricingUnit, SERVICE_OCR, ServiceMode, ServicePricing};
use crate::nostr::blossom::BlossomTransport;
use crate::nostr::dvm::DvmTextRequest;
use crate::nostr::event::NostrEvent;
use crate::nostr::keys::NostrKeypair;
use crate::nostr::relay_pool::{RelayPool, RelayTransport};
use crate::services::common::{
    ServiceAdvertisement, build_service_request_event, build_service_result_event,
    fetch_verified_blob, parse_service_request, put_blob_verified, request_input_sha256,
    validate_sha256_hex,
};

/// Default OCR language list when the request omits `lang`.
pub const DEFAULT_OCR_LANGS: &str = "lo,th,en";
/// Language tokens supported by the OCR contract.
pub const SUPPORTED_OCR_LANGS: [&str; 3] = ["lo", "th", "en"];
/// MIME type of the uploaded OCR result JSON artifact.
pub const OCR_RESULT_MIME: &str = "application/json";
/// Default advertised price per OCR request in millisatoshis.
pub const DEFAULT_OCR_PRICE_MSATS: u64 = 5_000;

/// Desired serialization format recorded in [`OcrParams`] and the result artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OcrFormat {
    /// Markdown text output (default).
    #[default]
    Markdown,
    /// Structured JSON output.
    Json,
    /// Plain text output.
    Text,
}

impl OcrFormat {
    /// Stable lowercase wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Markdown => "markdown",
            Self::Json => "json",
            Self::Text => "text",
        }
    }

    /// Parse a wire/param label into an [`OcrFormat`].
    pub fn parse(raw: &str) -> NetResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "markdown" => Ok(Self::Markdown),
            "json" => Ok(Self::Json),
            "text" => Ok(Self::Text),
            other => Err(NetError::Marketplace(format!(
                "unsupported OCR format `{other}` (expected markdown | json | text)"
            ))),
        }
    }
}

impl fmt::Display for OcrFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Parsed OCR request parameters (`lang` + output `format`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OcrParams {
    /// Normalized comma-separated language list (subset of `lo,th,en`).
    pub lang: String,
    /// Requested output format.
    pub format: OcrFormat,
}

impl Default for OcrParams {
    fn default() -> Self {
        Self {
            lang: DEFAULT_OCR_LANGS.to_owned(),
            format: OcrFormat::Markdown,
        }
    }
}

impl OcrParams {
    /// Construct validated OCR parameters, normalizing the language list.
    pub fn new(lang: &str, format: OcrFormat) -> NetResult<Self> {
        Ok(Self {
            lang: normalize_langs(lang)?,
            format,
        })
    }

    /// Parse OCR parameters from a request's `param` map.
    ///
    /// Missing `lang` defaults to `lo,th,en`; missing `format` defaults to `markdown`.
    pub fn parse_params(params: &BTreeMap<String, String>) -> NetResult<Self> {
        let lang = match params.get("lang") {
            Some(raw) => normalize_langs(raw)?,
            None => DEFAULT_OCR_LANGS.to_owned(),
        };
        let format = match params.get("format") {
            Some(raw) => OcrFormat::parse(raw)?,
            None => OcrFormat::Markdown,
        };
        Ok(Self { lang, format })
    }

    /// Parse OCR parameters from a parsed `kind: 5000` request.
    pub fn from_request(request: &DvmTextRequest) -> NetResult<Self> {
        Self::parse_params(&request.params)
    }

    /// Validate and normalize this parameter set.
    pub fn normalized(&self) -> NetResult<Self> {
        Self::new(&self.lang, self.format)
    }

    /// Convert into the `param` tag map sent on the wire.
    #[must_use]
    pub fn to_param_map(&self) -> BTreeMap<String, String> {
        let mut params = BTreeMap::new();
        params.insert("lang".to_owned(), self.lang.clone());
        params.insert("format".to_owned(), self.format.as_str().to_owned());
        params
    }
}

fn normalize_langs(raw: &str) -> NetResult<String> {
    let mut seen = HashSet::new();
    let mut langs = Vec::new();
    for token in raw.split(',') {
        let lang = token.trim().to_ascii_lowercase();
        if lang.is_empty() {
            return Err(NetError::Marketplace(
                "OCR lang list contains an empty language token".into(),
            ));
        }
        if !SUPPORTED_OCR_LANGS.contains(&lang.as_str()) {
            return Err(NetError::Marketplace(format!(
                "unsupported OCR language `{lang}` (supported: lo, th, en)"
            )));
        }
        if seen.insert(lang.clone()) {
            langs.push(lang);
        }
    }
    if langs.is_empty() {
        return Err(NetError::Marketplace(
            "OCR lang list must contain at least one language".into(),
        ));
    }
    Ok(langs.join(","))
}

/// A recognized text box in image pixel coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrBoundingBox {
    pub text: String,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub confidence: f32,
}

/// Output of an OCR engine for one image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrRecognition {
    pub text: String,
    pub boxes: Vec<OcrBoundingBox>,
}

/// JSON Blossom artifact describing an OCR result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrResultDocument {
    pub service: String,
    pub input_sha256: String,
    pub lang: String,
    pub format: OcrFormat,
    pub text: String,
    pub boxes: Vec<OcrBoundingBox>,
}

impl OcrResultDocument {
    /// Build a result document for `service: ocr` from a recognition result.
    #[must_use]
    pub fn new(
        input_sha256: impl Into<String>,
        params: &OcrParams,
        recognition: &OcrRecognition,
    ) -> Self {
        Self {
            service: SERVICE_OCR.to_owned(),
            input_sha256: input_sha256.into(),
            lang: params.lang.clone(),
            format: params.format,
            text: recognition.text.clone(),
            boxes: recognition.boxes.clone(),
        }
    }
}

/// Narrow port implemented by external/local OCR backends (ISP).
pub trait OcrEngine: Send + Sync {
    /// Recognize text and bounding boxes in `image_bytes` according to `params`.
    fn recognize(&self, image_bytes: &[u8], params: &OcrParams) -> NetResult<OcrRecognition>;
}

/// Result of handling one `kind: 5000` OCR request.
#[derive(Debug, Clone, PartialEq)]
pub struct OcrOutcome {
    /// Verified SHA-256 of the input image fetched from Blossom.
    pub input_sha256: String,
    /// SHA-256 of the uploaded JSON result artifact.
    pub output_sha256: String,
    /// Engine recognition output.
    pub recognition: OcrRecognition,
    /// JSON string of the uploaded [`OcrResultDocument`] artifact.
    pub output_json: String,
    /// Signed `kind: 6000` service result event.
    pub result_event: NostrEvent,
}

/// Default `service: ocr` advertisement (paid, 5,000 msats per request, `cpu-x86`).
#[must_use]
pub fn default_advertisement() -> ServiceAdvertisement {
    ServiceAdvertisement::new(
        SERVICE_OCR,
        ServiceMode::Paid,
        ServicePricing {
            amount_msats: DEFAULT_OCR_PRICE_MSATS,
            unit: PricingUnit::PerRequest,
        },
        "cpu-x86",
    )
}

/// Build and sign a generalized `kind: 5000` OCR request event.
///
/// The Blossom input image SHA-256 is carried in the `x` tag and the normalized
/// `lang`/`format` parameters are carried in `param` tags.
pub fn build_request_event(
    client_keys: &NostrKeypair,
    image_sha256: &str,
    params: &OcrParams,
    bid_msats: u64,
    provider_pubkey: Option<&str>,
) -> NetResult<NostrEvent> {
    let sha = validate_sha256_hex(image_sha256)?;
    let normalized = params.normalized()?;
    let param_map = normalized.to_param_map();
    build_service_request_event(
        client_keys,
        SERVICE_OCR,
        "",
        Some(&sha),
        &param_map,
        bid_msats,
        false,
        provider_pubkey,
    )
}

/// Reference in-process OCR worker bridging Nostr/Blossom and an [`OcrEngine`].
pub struct OcrWorker<B: BlossomTransport, E: OcrEngine> {
    blossom: B,
    engine: E,
    advertisement: ServiceAdvertisement,
}

impl<B: BlossomTransport, E: OcrEngine> OcrWorker<B, E> {
    /// Create a worker with the default paid `service: ocr` advertisement.
    #[must_use]
    pub fn new(blossom: B, engine: E) -> Self {
        Self {
            blossom,
            engine,
            advertisement: default_advertisement(),
        }
    }

    /// Override the advertised capability fields (mode, pricing, hardware, models).
    #[must_use]
    pub fn with_advertisement(mut self, advertisement: ServiceAdvertisement) -> Self {
        self.advertisement = advertisement;
        self
    }

    /// Borrow the configured advertisement.
    #[must_use]
    pub const fn advertisement(&self) -> &ServiceAdvertisement {
        &self.advertisement
    }

    /// Build and sign the worker's `kind: 31990` capability advertisement event.
    pub fn advertise_event(&self, keys: &NostrKeypair) -> NetResult<NostrEvent> {
        if !self
            .advertisement
            .service
            .trim()
            .eq_ignore_ascii_case(SERVICE_OCR)
        {
            return Err(NetError::Marketplace(format!(
                "OCR worker advertisement must target service `{SERVICE_OCR}`, got `{}`",
                self.advertisement.service
            )));
        }
        self.advertisement.to_signed_event(keys)
    }

    /// Build and sign a `kind: 5000` OCR request event (see [`build_request_event`]).
    pub fn build_request_event(
        client_keys: &NostrKeypair,
        image_sha256: &str,
        params: &OcrParams,
        bid_msats: u64,
        provider_pubkey: Option<&str>,
    ) -> NetResult<NostrEvent> {
        crate::services::ocr::build_request_event(
            client_keys,
            image_sha256,
            params,
            bid_msats,
            provider_pubkey,
        )
    }

    /// Validate, fetch, recognize, upload and publish one `kind: 5000` OCR request.
    ///
    /// Steps: parse `service: ocr` request, require Blossom input SHA-256, parse
    /// `lang`/`format`, fetch+verify the image blob, run the OCR engine, upload
    /// the JSON [`OcrResultDocument`] artifact verified by SHA-256, and sign a
    /// `kind: 6000` result event with `x`/`m`/`service` tags.
    pub fn handle_event(
        &self,
        keys: &NostrKeypair,
        request_event: &NostrEvent,
    ) -> NetResult<OcrOutcome> {
        let request = parse_service_request(request_event, SERVICE_OCR)?;
        let input_sha256 = request_input_sha256(request_event, &request)?.ok_or_else(|| {
            NetError::Marketplace(format!(
                "OCR request {} missing Blossom input SHA-256 (`x` tag or input_sha256 param)",
                request.event_id
            ))
        })?;
        let params = OcrParams::from_request(&request)?;
        let image_bytes = fetch_verified_blob(&self.blossom, &input_sha256)?;
        let recognition = self.engine.recognize(&image_bytes, &params)?;

        let document = OcrResultDocument::new(input_sha256.clone(), &params, &recognition);
        let output_json = serde_json::to_string(&document).map_err(|err| {
            NetError::BlobStore(format!("failed to serialize OCR result JSON: {err}"))
        })?;
        let (output_sha256, _descriptor) =
            put_blob_verified(&self.blossom, output_json.as_bytes(), OCR_RESULT_MIME)?;
        let result_event = build_service_result_event(
            keys,
            &request,
            SERVICE_OCR,
            &output_json,
            Some(&output_sha256),
            Some(OCR_RESULT_MIME),
            None,
        )?;

        Ok(OcrOutcome {
            input_sha256,
            output_sha256,
            recognition,
            output_json,
            result_event,
        })
    }

    /// Handle a request and publish its signed `kind: 6000` result to `pool`.
    pub fn handle_and_publish<T: RelayTransport>(
        &self,
        keys: &NostrKeypair,
        request_event: &NostrEvent,
        pool: &RelayPool<T>,
    ) -> NetResult<OcrOutcome> {
        let outcome = self.handle_event(keys, request_event)?;
        pool.publish(outcome.result_event.clone())?;
        Ok(outcome)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::{
        DEFAULT_OCR_LANGS, DEFAULT_OCR_PRICE_MSATS, OCR_RESULT_MIME, OcrBoundingBox, OcrEngine,
        OcrFormat, OcrParams, OcrRecognition, OcrResultDocument, OcrWorker, SERVICE_OCR,
        build_request_event, default_advertisement,
    };
    use crate::error::{NetError, NetResult};
    use crate::marketplace::types::{PricingUnit, ServiceMode, ServicePricing};
    use crate::nostr::blossom::{BlossomTransport, InMemoryBlossomStore, sha256_hex};
    use crate::nostr::discovery::NodeCapability;
    use crate::nostr::event::NostrFilter;
    use crate::nostr::keys::NostrKeypair;
    use crate::nostr::relay_pool::{InMemoryRelayBus, RelayPool, RelayTransport};
    use crate::services::common::{
        ServiceAdvertisement, build_service_request_event, fetch_verified_blob,
        parse_service_request, parse_service_result, put_blob_verified, request_input_sha256,
    };

    const SAMPLE_IMAGE: &[u8] = b"\x89PNG\r\n\x1a\nBITOS_OCR_SAMPLE_LAO_THAI_ENGLISH";

    #[derive(Clone, Default)]
    struct StubOcrEngine {
        calls: Arc<AtomicUsize>,
    }

    impl StubOcrEngine {
        fn new() -> Self {
            Self::default()
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl OcrEngine for StubOcrEngine {
        fn recognize(&self, image_bytes: &[u8], params: &OcrParams) -> NetResult<OcrRecognition> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if image_bytes.is_empty() {
                return Err(NetError::Nostr("OCR engine got empty image".into()));
            }
            Ok(OcrRecognition {
                text: format!(
                    "recognized {} bytes with {}",
                    image_bytes.len(),
                    params.lang
                ),
                boxes: vec![
                    OcrBoundingBox {
                        text: "hello".to_owned(),
                        x: 10,
                        y: 20,
                        width: 120,
                        height: 32,
                        confidence: 0.93,
                    },
                    OcrBoundingBox {
                        text: "lao".to_owned(),
                        x: 10,
                        y: 60,
                        width: 80,
                        height: 32,
                        confidence: 0.88,
                    },
                ],
            })
        }
    }

    fn store_with_sample() -> (InMemoryBlossomStore, String) {
        let store = InMemoryBlossomStore::new("http://127.0.0.1:9/blob");
        let (sha, _) = put_blob_verified(&store, SAMPLE_IMAGE, "image/png").unwrap();
        (store, sha)
    }

    #[test]
    fn ocr_params_defaults_normalization_and_validation() {
        let default = OcrParams::default();
        assert_eq!(default.lang, DEFAULT_OCR_LANGS);
        assert_eq!(default.format, OcrFormat::Markdown);
        assert_eq!(OcrParams::parse_params(&BTreeMap::new()).unwrap(), default);

        let mut map = BTreeMap::new();
        map.insert("lang".to_owned(), " TH , en,th ".to_owned());
        map.insert("format".to_owned(), "JSON".to_owned());
        let parsed = OcrParams::parse_params(&map).unwrap();
        assert_eq!(parsed.lang, "th,en");
        assert_eq!(parsed.format, OcrFormat::Json);
        assert_eq!(
            parsed.to_param_map().get("lang").map(String::as_str),
            Some("th,en")
        );
        assert_eq!(
            parsed.to_param_map().get("format").map(String::as_str),
            Some("json")
        );

        for raw in ["lo,fr", "lo,,th", "", "thai"] {
            let mut bad = BTreeMap::new();
            bad.insert("lang".to_owned(), raw.to_owned());
            let err = OcrParams::parse_params(&bad).unwrap_err();
            assert!(
                err.to_string().contains("OCR") || err.to_string().contains("language"),
                "unexpected error for `{raw}`: {err}"
            );
        }

        let mut bad_format = BTreeMap::new();
        bad_format.insert("format".to_owned(), "pdf".to_owned());
        let err = OcrParams::parse_params(&bad_format).unwrap_err();
        assert!(
            err.to_string().contains("format"),
            "unexpected error: {err}"
        );

        assert_eq!(OcrFormat::parse("markdown").unwrap(), OcrFormat::Markdown);
        assert_eq!(OcrFormat::parse("json").unwrap(), OcrFormat::Json);
        assert_eq!(OcrFormat::parse("text").unwrap(), OcrFormat::Text);
        assert_eq!(OcrFormat::Markdown.as_str(), "markdown");
        assert_eq!(OcrFormat::Json.to_string(), "json");
        assert_eq!(OcrFormat::Text.to_string(), "text");
    }

    #[test]
    fn advertisement_is_kind_31990_ocr_capability_and_can_be_overridden() {
        let keys = NostrKeypair::generate_seeded(1601);
        let store = InMemoryBlossomStore::new("http://127.0.0.1:9/blob");
        let worker = OcrWorker::new(store, StubOcrEngine::new());
        assert_eq!(worker.advertisement(), &default_advertisement());

        let event = worker.advertise_event(&keys).unwrap();
        assert_eq!(event.kind, 31_990);
        assert!(event.verify().unwrap());
        assert_eq!(event.first_tag_value("service"), Some(SERVICE_OCR));

        let capability = NodeCapability::from_event(&event).unwrap();
        assert_eq!(capability.node_pubkey, keys.pubkey_hex());
        assert_eq!(capability.service_types, vec![SERVICE_OCR.to_owned()]);
        assert_eq!(capability.mode, ServiceMode::Paid);
        assert_eq!(
            capability.pricing,
            ServicePricing {
                amount_msats: DEFAULT_OCR_PRICE_MSATS,
                unit: PricingUnit::PerRequest,
            }
        );
        assert_eq!(capability.hardware_class, "cpu-x86");

        let free_ad = ServiceAdvertisement::new(
            SERVICE_OCR,
            ServiceMode::Free,
            ServicePricing::free(),
            "rpi5-8gb",
        )
        .with_models(vec!["tesseract".to_owned()])
        .with_memory(8_192, 0);
        let free_worker = OcrWorker::new(
            InMemoryBlossomStore::new("http://127.0.0.1:9/blob"),
            StubOcrEngine::new(),
        )
        .with_advertisement(free_ad);
        let free_event = free_worker.advertise_event(&keys).unwrap();
        let free_cap = NodeCapability::from_event(&free_event).unwrap();
        assert_eq!(free_cap.mode, ServiceMode::Free);
        assert_eq!(free_cap.pricing, ServicePricing::free());
        assert_eq!(free_cap.hardware_class, "rpi5-8gb");
        assert_eq!(free_cap.models, vec!["tesseract".to_owned()]);

        let wrong_ad = ServiceAdvertisement::new(
            "embedding",
            ServiceMode::Paid,
            ServicePricing::per_1k_tokens(100),
            "cpu-x86",
        );
        let wrong_worker = OcrWorker::new(
            InMemoryBlossomStore::new("http://127.0.0.1:9/blob"),
            StubOcrEngine::new(),
        )
        .with_advertisement(wrong_ad);
        let err = wrong_worker.advertise_event(&keys).unwrap_err();
        assert!(
            err.to_string().contains(SERVICE_OCR),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn request_builder_emits_x_tag_params_and_parses_back() {
        let client_keys = NostrKeypair::generate_seeded(1610);
        let provider_keys = NostrKeypair::generate_seeded(1611);
        let sha = sha256_hex(SAMPLE_IMAGE);
        let params = OcrParams::parse_params(&BTreeMap::from([
            ("lang".to_owned(), "th,en".to_owned()),
            ("format".to_owned(), "json".to_owned()),
        ]))
        .unwrap();
        let provider_pk = provider_keys.pubkey_hex();

        let event =
            build_request_event(&client_keys, &sha, &params, 5_000, Some(&provider_pk)).unwrap();
        assert_eq!(event.kind, 5000);
        assert!(event.verify().unwrap());
        assert_eq!(event.first_tag_value("service"), Some(SERVICE_OCR));
        assert_eq!(event.first_tag_value("x"), Some(sha.as_str()));
        assert_eq!(event.first_tag_value("p"), Some(provider_pk.as_str()));

        let request = parse_service_request(&event, SERVICE_OCR).unwrap();
        assert_eq!(request.service, SERVICE_OCR);
        assert_eq!(request.bid_msats, 5_000);
        assert_eq!(
            request.params.get("lang").map(String::as_str),
            Some("th,en")
        );
        assert_eq!(
            request.params.get("format").map(String::as_str),
            Some("json")
        );
        assert_eq!(
            request_input_sha256(&event, &request).unwrap(),
            Some(sha.clone())
        );

        let broadcast = OcrWorker::<InMemoryBlossomStore, StubOcrEngine>::build_request_event(
            &client_keys,
            &sha,
            &params,
            100,
            None,
        )
        .unwrap();
        assert_eq!(broadcast.first_tag_value("x"), Some(sha.as_str()));
        assert!(broadcast.first_tag_value("p").is_none());

        assert!(build_request_event(&client_keys, "not-a-sha", &params, 0, None).is_err());
    }

    #[test]
    fn end_to_end_ocr_publishes_verified_kind_6000_result() {
        let provider_keys = NostrKeypair::generate_seeded(1620);
        let client_keys = NostrKeypair::generate_seeded(1621);
        let (store, input_sha) = store_with_sample();
        let engine = StubOcrEngine::new();
        let worker = OcrWorker::new(store.clone(), engine.clone());
        let params = OcrParams {
            lang: "lo,th,en".to_owned(),
            format: OcrFormat::Markdown,
        };
        let provider_pk = provider_keys.pubkey_hex();

        let request_event = OcrWorker::<InMemoryBlossomStore, StubOcrEngine>::build_request_event(
            &client_keys,
            &input_sha,
            &params,
            5_000,
            Some(&provider_pk),
        )
        .unwrap();

        let bus = InMemoryRelayBus::new();
        let pool = RelayPool::new(vec!["wss://relay.bitos.local".to_owned()], bus.clone()).unwrap();
        pool.publish(request_event.clone()).unwrap();

        let outcome = worker
            .handle_and_publish(&provider_keys, &request_event, &pool)
            .unwrap();
        assert_eq!(engine.calls(), 1);
        assert_eq!(outcome.input_sha256, input_sha);
        assert_eq!(outcome.output_sha256.len(), 64);
        assert_eq!(
            outcome.recognition.text,
            format!("recognized {} bytes with lo,th,en", SAMPLE_IMAGE.len())
        );
        assert_eq!(outcome.recognition.boxes.len(), 2);

        assert_eq!(outcome.result_event.kind, 6000);
        assert!(outcome.result_event.verify().unwrap());
        let parsed_result = parse_service_result(&outcome.result_event, Some(SERVICE_OCR)).unwrap();
        assert_eq!(parsed_result.request_id, request_event.id);
        assert_eq!(parsed_result.service.as_deref(), Some(SERVICE_OCR));
        assert_eq!(parsed_result.output_text, outcome.output_json);
        assert_eq!(
            parsed_result.output_sha256.as_deref(),
            Some(outcome.output_sha256.as_str())
        );
        assert_eq!(parsed_result.mime_type.as_deref(), Some(OCR_RESULT_MIME));
        assert_eq!(
            outcome.result_event.first_tag_value("x"),
            Some(outcome.output_sha256.as_str())
        );
        assert_eq!(
            outcome.result_event.first_tag_value("m"),
            Some(OCR_RESULT_MIME)
        );

        let artifact_bytes = fetch_verified_blob(&store, &outcome.output_sha256).unwrap();
        assert_eq!(sha256_hex(&artifact_bytes), outcome.output_sha256);
        let document: OcrResultDocument = serde_json::from_slice(&artifact_bytes).unwrap();
        assert_eq!(document.service, SERVICE_OCR);
        assert_eq!(document.input_sha256, input_sha);
        assert_eq!(document.lang, "lo,th,en");
        assert_eq!(document.format, OcrFormat::Markdown);
        assert_eq!(document.text, outcome.recognition.text);
        assert_eq!(document.boxes, outcome.recognition.boxes);
        assert_eq!(
            serde_json::from_str::<OcrResultDocument>(&outcome.result_event.content).unwrap(),
            document
        );

        let results = bus
            .query(&NostrFilter {
                kinds: Some(vec![6000]),
                e_tags: Some(vec![request_event.id.clone()]),
                ..NostrFilter::default()
            })
            .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0], outcome.result_event);

        let advertisement = worker.advertise_event(&provider_keys).unwrap();
        pool.publish(advertisement.clone()).unwrap();
        let advertised = pool
            .poll_unique(&NostrFilter {
                kinds: Some(vec![31_990]),
                ..NostrFilter::default()
            })
            .unwrap();
        assert!(advertised.iter().any(|event| event.id == advertisement.id));
    }

    #[test]
    fn handle_event_rejects_invalid_requests_and_corrupt_blobs() {
        let provider_keys = NostrKeypair::generate_seeded(1630);
        let client_keys = NostrKeypair::generate_seeded(1631);
        let (store, input_sha) = store_with_sample();
        let engine = StubOcrEngine::new();
        let worker = OcrWorker::new(store.clone(), engine.clone());
        let params = OcrParams::default();

        let missing = build_service_request_event(
            &client_keys,
            SERVICE_OCR,
            "",
            None,
            &BTreeMap::new(),
            0,
            false,
            None,
        )
        .unwrap();
        let err = worker.handle_event(&provider_keys, &missing).unwrap_err();
        assert!(
            err.to_string().contains("SHA-256"),
            "unexpected error: {err}"
        );

        let wrong_service = build_service_request_event(
            &client_keys,
            "embedding",
            "",
            Some(&input_sha),
            &BTreeMap::new(),
            0,
            false,
            None,
        )
        .unwrap();
        let err = worker
            .handle_event(&provider_keys, &wrong_service)
            .unwrap_err();
        assert!(
            err.to_string().contains("embedding"),
            "unexpected error: {err}"
        );

        let bad_lang_params = BTreeMap::from([("lang".to_owned(), "lo,fr".to_owned())]);
        let bad_lang = build_service_request_event(
            &client_keys,
            SERVICE_OCR,
            "",
            Some(&input_sha),
            &bad_lang_params,
            0,
            false,
            None,
        )
        .unwrap();
        let err = worker.handle_event(&provider_keys, &bad_lang).unwrap_err();
        assert!(
            err.to_string().contains("unsupported OCR language"),
            "unexpected error: {err}"
        );
        assert_eq!(engine.calls(), 0);

        store.corrupt_blob_for_test(&input_sha);
        let request = build_request_event(&client_keys, &input_sha, &params, 0, None).unwrap();
        let err = worker.handle_event(&provider_keys, &request).unwrap_err();
        assert!(
            err.to_string().contains("integrity mismatch"),
            "unexpected error: {err}"
        );
        assert_eq!(engine.calls(), 0);

        let (mismatched_store, _) = store_with_sample();
        mismatched_store
            .put_blob(&input_sha, b"wrong bytes", "image/png")
            .unwrap();
        let mismatched_worker = OcrWorker::new(mismatched_store, engine.clone());
        let err = mismatched_worker
            .handle_event(&provider_keys, &request)
            .unwrap_err();
        assert!(
            err.to_string().contains("integrity mismatch"),
            "unexpected error: {err}"
        );

        let missing_sha = sha256_hex(b"missing blob");
        let missing_blob_request =
            build_request_event(&client_keys, &missing_sha, &params, 0, None).unwrap();
        let missing_worker = OcrWorker::new(
            InMemoryBlossomStore::new("http://127.0.0.1:9/blob"),
            engine.clone(),
        );
        let err = missing_worker
            .handle_event(&provider_keys, &missing_blob_request)
            .unwrap_err();
        assert!(
            err.to_string().contains("not found"),
            "unexpected error: {err}"
        );
        assert_eq!(engine.calls(), 0);
    }
}
