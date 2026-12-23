//! Optional GPU `image-gen` worker adapter (T-16.6).
//!
//! Wire contract over NIP-90 + Blossom:
//! - `kind: 31990` capability advertisement (`service: image-gen`, `hardware: gpu-cuda`,
//!   `pricing: 25000:per_request`, `mode: paid`).
//! - `kind: 5000` request whose `i` payload is the positive prompt and whose `param` tags
//!   carry `negative_prompt`, `size` (`WIDTHxHEIGHT`), `seed`, `format` (`png` | `webp`),
//!   and optional `steps`.
//! - `kind: 6000` result referencing the uploaded Blossom artifact by SHA-256 (`x`) and
//!   MIME type (`m`), with a JSON summary in `content`.

use std::collections::BTreeMap;

use crate::error::{NetError, NetResult};
use crate::marketplace::types::{PricingUnit, SERVICE_IMAGE_GEN, ServiceMode, ServicePricing};
use crate::nostr::blossom::{BlossomTransport, sha256_hex};
use crate::nostr::dvm::DvmTextRequest;
use crate::nostr::event::NostrEvent;
use crate::nostr::keys::NostrKeypair;

use super::common::{
    ServiceAdvertisement, build_service_request_event, build_service_result_event,
    parse_service_request, put_blob_verified, validate_sha256_hex,
};

/// Default advertised price for one generated image, in millisatoshis.
pub const DEFAULT_IMAGE_GEN_PRICE_MSATS: u64 = 25_000;
/// Default hardware class advertised by GPU image generation workers.
pub const DEFAULT_IMAGE_GEN_HARDWARE_CLASS: &str = "gpu-cuda";
/// Default width and height for requests that omit `size`.
pub const DEFAULT_IMAGE_DIMENSION: u32 = 1024;
/// Maximum accepted width or height per side.
pub const MAX_IMAGE_DIMENSION: u32 = 8192;

/// Supported output encodings for `service: image-gen`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ImageGenFormat {
    /// PNG output (`image/png`).
    #[default]
    Png,
    /// WebP output (`image/webp`).
    Webp,
}

impl ImageGenFormat {
    /// Parse a case-insensitive format label (`png` or `webp`).
    pub fn parse(raw: &str) -> NetResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "png" => Ok(Self::Png),
            "webp" => Ok(Self::Webp),
            other => Err(NetError::Marketplace(format!(
                "unsupported image-gen format `{other}` (expected png | webp)"
            ))),
        }
    }

    /// Stable lowercase wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Webp => "webp",
        }
    }

    /// MIME type advertised in the Blossom descriptor and `kind: 6000` `m` tag.
    #[must_use]
    pub const fn mime_type(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Webp => "image/webp",
        }
    }

    /// File extension (without dot) for backend output files.
    #[must_use]
    pub const fn extension(self) -> &'static str {
        self.as_str()
    }
}

/// Parameters for one `service: image-gen` request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageGenParams {
    /// Positive prompt (the `kind: 5000` `i` payload).
    pub prompt: String,
    /// Optional negative prompt.
    pub negative_prompt: Option<String>,
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Optional deterministic seed.
    pub seed: Option<u64>,
    /// Requested output format.
    pub format: ImageGenFormat,
    /// Optional diffusion step count.
    pub steps: Option<u32>,
}

impl Default for ImageGenParams {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            negative_prompt: None,
            width: DEFAULT_IMAGE_DIMENSION,
            height: DEFAULT_IMAGE_DIMENSION,
            seed: None,
            format: ImageGenFormat::Png,
            steps: None,
        }
    }
}

impl ImageGenParams {
    /// Validate prompt presence, dimension bounds, and optional step count.
    pub fn validate(&self) -> NetResult<()> {
        if self.prompt.trim().is_empty() {
            return Err(NetError::Marketplace(
                "image-gen prompt must not be empty".into(),
            ));
        }
        if !(1..=MAX_IMAGE_DIMENSION).contains(&self.width)
            || !(1..=MAX_IMAGE_DIMENSION).contains(&self.height)
        {
            return Err(NetError::Marketplace(format!(
                "image-gen dimensions {}x{} out of range (each side must be 1..={MAX_IMAGE_DIMENSION})",
                self.width, self.height
            )));
        }
        if self.steps == Some(0) {
            return Err(NetError::Marketplace(
                "image-gen steps must be greater than zero when provided".into(),
            ));
        }
        Ok(())
    }
}

/// Parse a `WIDTHxHEIGHT` size string.
fn parse_size(raw: &str) -> NetResult<(u32, u32)> {
    let trimmed = raw.trim();
    let (width_raw, height_raw) = trimmed.split_once(['x', 'X']).ok_or_else(|| {
        NetError::Marketplace(format!(
            "invalid image-gen size `{raw}` (expected WIDTHxHEIGHT, e.g. 1024x1024)"
        ))
    })?;
    let width = width_raw.trim().parse::<u32>().map_err(|err| {
        NetError::Marketplace(format!(
            "invalid image-gen width `{width_raw}` in size `{raw}`: {err}"
        ))
    })?;
    let height = height_raw.trim().parse::<u32>().map_err(|err| {
        NetError::Marketplace(format!(
            "invalid image-gen height `{height_raw}` in size `{raw}`: {err}"
        ))
    })?;
    Ok((width, height))
}

fn parse_optional_u64(params: &BTreeMap<String, String>, key: &str) -> NetResult<Option<u64>> {
    match params.get(key) {
        Some(raw) if !raw.trim().is_empty() => raw.trim().parse::<u64>().map(Some).map_err(|err| {
            NetError::Marketplace(format!("invalid image-gen `{key}` value `{raw}`: {err}"))
        }),
        _ => Ok(None),
    }
}

fn parse_optional_u32(params: &BTreeMap<String, String>, key: &str) -> NetResult<Option<u32>> {
    match params.get(key) {
        Some(raw) if !raw.trim().is_empty() => raw.trim().parse::<u32>().map(Some).map_err(|err| {
            NetError::Marketplace(format!("invalid image-gen `{key}` value `{raw}`: {err}"))
        }),
        _ => Ok(None),
    }
}

/// Extract [`ImageGenParams`] from a parsed `kind: 5000` request.
///
/// The request `i` payload is the prompt; `param` tags provide `negative_prompt`,
/// `size`, `seed`, `format`, and `steps`.
pub fn parse_request_params(request: &DvmTextRequest) -> NetResult<ImageGenParams> {
    let negative_prompt = request
        .params
        .get("negative_prompt")
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty());
    let (width, height) = match request.params.get("size") {
        Some(raw) if !raw.trim().is_empty() => parse_size(raw)?,
        _ => (DEFAULT_IMAGE_DIMENSION, DEFAULT_IMAGE_DIMENSION),
    };
    let format = match request.params.get("format") {
        Some(raw) if !raw.trim().is_empty() => ImageGenFormat::parse(raw)?,
        _ => ImageGenFormat::Png,
    };
    let params = ImageGenParams {
        prompt: request.prompt.clone(),
        negative_prompt,
        width,
        height,
        seed: parse_optional_u64(&request.params, "seed")?,
        format,
        steps: parse_optional_u32(&request.params, "steps")?,
    };
    params.validate()?;
    Ok(params)
}

/// Build and sign a `kind: 5000` `service: image-gen` request event.
///
/// `prompt` is the request payload; `params` supplies the remaining generation options.
pub fn build_request_event(
    client_keys: &NostrKeypair,
    prompt: &str,
    params: &ImageGenParams,
    bid_msats: u64,
    provider_pubkey: Option<&str>,
) -> NetResult<NostrEvent> {
    let effective = ImageGenParams {
        prompt: prompt.to_owned(),
        ..params.clone()
    };
    effective.validate()?;

    let mut wire_params = BTreeMap::new();
    if let Some(negative) = params
        .negative_prompt
        .as_deref()
        .filter(|value| !value.trim().is_empty())
    {
        wire_params.insert("negative_prompt".to_owned(), negative.to_owned());
    }
    wire_params.insert(
        "size".to_owned(),
        format!("{}x{}", params.width, params.height),
    );
    if let Some(seed) = params.seed {
        wire_params.insert("seed".to_owned(), seed.to_string());
    }
    wire_params.insert("format".to_owned(), params.format.as_str().to_owned());
    if let Some(steps) = params.steps {
        wire_params.insert("steps".to_owned(), steps.to_string());
    }

    build_service_request_event(
        client_keys,
        SERVICE_IMAGE_GEN,
        prompt,
        None,
        &wire_params,
        bid_msats,
        false,
        provider_pubkey,
    )
}

/// Generated image artifact returned by an [`ImageGenEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageGenOutput {
    /// Encoded image bytes (PNG or WebP).
    pub bytes: Vec<u8>,
    /// Actual output width.
    pub width: u32,
    /// Actual output height.
    pub height: u32,
    /// Seed used for generation.
    pub seed: u64,
    /// Actual output format.
    pub format: ImageGenFormat,
}

/// Pluggable image generation backend (sd.cpp, ComfyUI, Flux bridge, or mock).
pub trait ImageGenEngine: Send + Sync {
    /// Generate an image for validated `params`.
    fn generate(&self, params: &ImageGenParams) -> NetResult<ImageGenOutput>;
}

/// Verify that `data` hashes to `expected_sha256`.
pub fn verify_artifact_hash(data: &[u8], expected_sha256: &str) -> NetResult<()> {
    let expected = validate_sha256_hex(expected_sha256)?;
    let actual = sha256_hex(data);
    if !actual.eq_ignore_ascii_case(&expected) {
        return Err(NetError::BlobStore(format!(
            "image-gen artifact hash mismatch: expected {expected}, got {actual}"
        )));
    }
    Ok(())
}

/// Result of handling one `service: image-gen` request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageGenOutcome {
    /// ID of the handled `kind: 5000` request.
    pub request_event_id: String,
    /// SHA-256 hash of the uploaded Blossom artifact.
    pub output_sha256: String,
    /// Output produced by the engine.
    pub output: ImageGenOutput,
    /// JSON summary embedded in the `kind: 6000` result content.
    pub output_text: String,
    /// Signed `kind: 6000` result event.
    pub result_event: NostrEvent,
}

/// GPU `image-gen` worker binding an [`ImageGenEngine`] to Blossom and NIP-90.
#[derive(Debug, Clone)]
pub struct ImageGenWorker<B: BlossomTransport, E: ImageGenEngine> {
    blossom: B,
    engine: E,
    advertisement: ServiceAdvertisement,
}

impl<B: BlossomTransport, E: ImageGenEngine> ImageGenWorker<B, E> {
    /// Create a worker with the default paid `image-gen` GPU advertisement.
    pub fn new(blossom: B, engine: E) -> Self {
        let advertisement = ServiceAdvertisement::new(
            SERVICE_IMAGE_GEN,
            ServiceMode::Paid,
            ServicePricing {
                amount_msats: DEFAULT_IMAGE_GEN_PRICE_MSATS,
                unit: PricingUnit::PerRequest,
            },
            DEFAULT_IMAGE_GEN_HARDWARE_CLASS,
        )
        .with_models(vec!["sdxl".to_owned()])
        .with_memory(32_768, 8_192);
        Self {
            blossom,
            engine,
            advertisement,
        }
    }

    /// Replace the full advertised capability.
    #[must_use]
    pub fn with_advertisement(mut self, advertisement: ServiceAdvertisement) -> Self {
        self.advertisement = advertisement;
        self
    }

    /// Override the advertised pricing.
    #[must_use]
    pub fn with_pricing(mut self, pricing: ServicePricing) -> Self {
        self.advertisement.pricing = pricing;
        self
    }

    /// Override the advertised hardware class.
    #[must_use]
    pub fn with_hardware_class(mut self, hardware_class: impl Into<String>) -> Self {
        self.advertisement.hardware_class = hardware_class.into();
        self
    }

    /// Inspect the configured advertisement.
    #[must_use]
    pub fn advertisement(&self) -> &ServiceAdvertisement {
        &self.advertisement
    }

    /// Build and sign the `kind: 31990` capability advertisement event.
    pub fn advertise_event(&self, keys: &NostrKeypair) -> NetResult<NostrEvent> {
        self.advertisement.to_signed_event(keys)
    }

    /// Process a signed `kind: 5000` request: generate, upload to Blossom, and sign
    /// the `kind: 6000` result.
    pub fn handle_event(
        &self,
        keys: &NostrKeypair,
        request_event: &NostrEvent,
    ) -> NetResult<ImageGenOutcome> {
        let request = parse_service_request(request_event, SERVICE_IMAGE_GEN)?;
        let params = parse_request_params(&request)?;
        let output = self.engine.generate(&params)?;
        if output.bytes.is_empty() {
            return Err(NetError::Marketplace(
                "image-gen engine returned empty output bytes".into(),
            ));
        }
        if output.width == 0 || output.height == 0 {
            return Err(NetError::Marketplace(format!(
                "image-gen engine returned invalid dimensions {}x{}",
                output.width, output.height
            )));
        }

        let mime_type = output.format.mime_type();
        let (output_sha256, _descriptor) =
            put_blob_verified(&self.blossom, &output.bytes, mime_type)?;
        verify_artifact_hash(&output.bytes, &output_sha256)?;

        let output_text = serde_json::json!({
            "sha256": &output_sha256,
            "format": output.format.as_str(),
            "width": output.width,
            "height": output.height,
            "seed": output.seed,
            "prompt": &params.prompt,
        })
        .to_string();

        let result_event = build_service_result_event(
            keys,
            &request,
            SERVICE_IMAGE_GEN,
            &output_text,
            Some(&output_sha256),
            Some(mime_type),
            None,
        )?;

        Ok(ImageGenOutcome {
            request_event_id: request.event_id.clone(),
            output_sha256,
            output,
            output_text,
            result_event,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nostr::blossom::{InMemoryBlossomStore, sha256_hex};
    use crate::nostr::discovery::{KIND_NODE_CAPABILITY, NodeCapability};
    use crate::nostr::dvm::KIND_DVM_GENERAL_REQUEST;
    use crate::services::common::{
        build_service_request_event, fetch_verified_blob, parse_service_result,
    };

    const TEST_PROVIDER_SEED: u64 = 16_601;
    const TEST_CLIENT_SEED: u64 = 16_602;

    #[derive(Debug, Default, Clone, Copy)]
    struct MockGpuEngine;

    impl ImageGenEngine for MockGpuEngine {
        fn generate(&self, params: &ImageGenParams) -> NetResult<ImageGenOutput> {
            let seed = params.seed.unwrap_or(7);
            let mut bytes = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
            bytes.extend_from_slice(&seed.to_be_bytes());
            bytes.extend_from_slice(params.prompt.as_bytes());
            Ok(ImageGenOutput {
                bytes,
                width: params.width,
                height: params.height,
                seed,
                format: params.format,
            })
        }
    }

    #[derive(Debug, Default, Clone, Copy)]
    struct FailingEngine;

    impl ImageGenEngine for FailingEngine {
        fn generate(&self, _params: &ImageGenParams) -> NetResult<ImageGenOutput> {
            Err(NetError::Marketplace("mock GPU backend unavailable".into()))
        }
    }

    fn sample_params() -> ImageGenParams {
        ImageGenParams {
            prompt: "a cat astronaut on mars".to_owned(),
            negative_prompt: Some("blurry, low quality".to_owned()),
            width: 512,
            height: 768,
            seed: Some(42),
            format: ImageGenFormat::Png,
            steps: Some(20),
        }
    }

    fn text_request(prompt: &str, pairs: &[(&str, &str)]) -> DvmTextRequest {
        let mut params = BTreeMap::new();
        for (key, value) in pairs {
            params.insert((*key).to_owned(), (*value).to_owned());
        }
        DvmTextRequest {
            event_id: "request-id".to_owned(),
            client_pubkey: "client-pubkey".to_owned(),
            prompt: prompt.to_owned(),
            model: None,
            max_tokens: None,
            encrypted: false,
            client_x25519_pubkey: None,
            service: SERVICE_IMAGE_GEN.to_owned(),
            bid_msats: DEFAULT_IMAGE_GEN_PRICE_MSATS,
            params,
            split: false,
        }
    }

    #[test]
    fn advertisement_is_gpu_cuda_image_gen_per_request() {
        let keys = NostrKeypair::generate_seeded(TEST_PROVIDER_SEED);
        let store = InMemoryBlossomStore::new("https://blossom.test");
        let worker = ImageGenWorker::new(store, MockGpuEngine);
        let event = worker.advertise_event(&keys).unwrap();

        assert_eq!(event.kind, KIND_NODE_CAPABILITY);
        assert_eq!(event.kind, 31_990);
        assert_eq!(event.first_tag_value("service"), Some(SERVICE_IMAGE_GEN));
        assert_eq!(event.first_tag_value("hardware"), Some("gpu-cuda"));
        assert_eq!(event.first_tag_value("pricing"), Some("25000:per_request"));
        assert_eq!(event.first_tag_value("mode"), Some("paid"));
        assert_eq!(event.first_tag_value("d"), Some("bitos-ai-node"));

        let capability = NodeCapability::from_event(&event).unwrap();
        assert_eq!(capability.service_types, vec![SERVICE_IMAGE_GEN.to_owned()]);
        assert_eq!(capability.hardware_class, "gpu-cuda");
        assert_eq!(capability.mode, ServiceMode::Paid);
        assert_eq!(
            capability.pricing,
            ServicePricing {
                amount_msats: 25_000,
                unit: PricingUnit::PerRequest,
            }
        );
        assert_eq!(capability.price_msats_per_1k_tokens, 0);
        assert_eq!(capability.models, vec!["sdxl".to_owned()]);
        assert_eq!(capability.ram_mb, 32_768);
        assert_eq!(capability.vram_mb, 8_192);
        assert!(capability.x25519_pubkey_hex.is_some());
        assert_eq!(
            capability.x25519_pubkey_hex.as_deref().map(str::len),
            Some(64)
        );
    }

    #[test]
    fn advertisement_builders_override_fields() {
        let keys = NostrKeypair::generate_seeded(TEST_PROVIDER_SEED);
        let store = InMemoryBlossomStore::new("https://blossom.test");
        let worker = ImageGenWorker::new(store, MockGpuEngine)
            .with_pricing(ServicePricing {
                amount_msats: 50_000,
                unit: PricingUnit::PerRequest,
            })
            .with_hardware_class("gpu-metal");
        let event = worker.advertise_event(&keys).unwrap();
        let capability = NodeCapability::from_event(&event).unwrap();
        assert_eq!(capability.hardware_class, "gpu-metal");
        assert_eq!(capability.pricing.amount_msats, 50_000);
        assert_eq!(capability.pricing.unit, PricingUnit::PerRequest);

        let custom = ServiceAdvertisement::new(
            SERVICE_IMAGE_GEN,
            ServiceMode::Paid,
            ServicePricing {
                amount_msats: 10_000,
                unit: PricingUnit::PerRequest,
            },
            "gpu-cuda",
        )
        .with_models(vec!["flux".to_owned()]);
        let worker = ImageGenWorker::new(
            InMemoryBlossomStore::new("https://blossom.test"),
            MockGpuEngine,
        )
        .with_advertisement(custom);
        let event = worker.advertise_event(&keys).unwrap();
        let capability = NodeCapability::from_event(&event).unwrap();
        assert_eq!(capability.models, vec!["flux".to_owned()]);
        assert_eq!(capability.pricing.amount_msats, 10_000);
    }

    #[test]
    fn parses_request_params_from_payload_and_param_tags() {
        let request = text_request(
            "a red fox",
            &[
                ("negative_prompt", "blurry"),
                ("size", "512x768"),
                ("seed", "42"),
                ("format", "webp"),
                ("steps", "28"),
            ],
        );
        let parsed = parse_request_params(&request).unwrap();
        assert_eq!(parsed.prompt, "a red fox");
        assert_eq!(parsed.negative_prompt.as_deref(), Some("blurry"));
        assert_eq!((parsed.width, parsed.height), (512, 768));
        assert_eq!(parsed.seed, Some(42));
        assert_eq!(parsed.format, ImageGenFormat::Webp);
        assert_eq!(parsed.steps, Some(28));
        assert_eq!(parsed.format.as_str(), "webp");
        assert_eq!(parsed.format.mime_type(), "image/webp");
        assert_eq!(parsed.format.extension(), "webp");
        assert_eq!(ImageGenFormat::Png.mime_type(), "image/png");
        assert_eq!(ImageGenFormat::Png.extension(), "png");
        assert_eq!(ImageGenFormat::parse("PNG").unwrap(), ImageGenFormat::Png);

        let defaults = parse_request_params(&text_request("a quiet lake", &[])).unwrap();
        assert_eq!(defaults.width, 1024);
        assert_eq!(defaults.height, 1024);
        assert_eq!(defaults.format, ImageGenFormat::Png);
        assert_eq!(defaults.seed, None);
        assert_eq!(defaults.negative_prompt, None);
        assert_eq!(defaults.steps, None);
    }

    #[test]
    fn rejects_invalid_request_params() {
        assert!(parse_request_params(&text_request("   ", &[])).is_err());
        for bad_size in [
            "512", "512x", "x512", "abcxdef", "0x512", "512x0", "9000x512",
        ] {
            let request = text_request("prompt", &[("size", bad_size)]);
            assert!(
                parse_request_params(&request).is_err(),
                "size `{bad_size}` should be rejected"
            );
        }
        for bad_format in ["jpeg", "gif", "bmp"] {
            let request = text_request("prompt", &[("format", bad_format)]);
            assert!(
                parse_request_params(&request).is_err(),
                "format `{bad_format}` should be rejected"
            );
        }
        assert!(parse_request_params(&text_request("prompt", &[("seed", "nope")])).is_err());
        assert!(parse_request_params(&text_request("prompt", &[("steps", "0")])).is_err());
        assert!(parse_request_params(&text_request("prompt", &[("steps", "-1")])).is_err());
        assert!(ImageGenFormat::parse("jpeg").is_err());
    }

    #[test]
    fn build_request_event_wire_params_round_trip() {
        let client = NostrKeypair::generate_seeded(TEST_CLIENT_SEED);
        let provider = NostrKeypair::generate_seeded(TEST_PROVIDER_SEED);
        let params = sample_params();
        let provider_pubkey = provider.pubkey_hex();
        let event = build_request_event(
            &client,
            &params.prompt,
            &params,
            25_000,
            Some(&provider_pubkey),
        )
        .unwrap();
        assert_eq!(event.kind, KIND_DVM_GENERAL_REQUEST);
        assert_eq!(event.first_tag_value("service"), Some(SERVICE_IMAGE_GEN));
        assert_eq!(event.first_tag_value("i"), Some(params.prompt.as_str()));
        assert_eq!(event.first_tag_value("p"), Some(provider_pubkey.as_str()));

        let parsed_request = parse_service_request(&event, SERVICE_IMAGE_GEN).unwrap();
        assert_eq!(parsed_request.bid_msats, 25_000);
        let parsed_params = parse_request_params(&parsed_request).unwrap();
        assert_eq!(parsed_params, params);

        assert!(build_request_event(&client, "  ", &params, 25_000, None).is_err());
        let bad = ImageGenParams {
            width: 0,
            ..params.clone()
        };
        assert!(build_request_event(&client, &bad.prompt, &bad, 25_000, None).is_err());
    }

    #[test]
    fn verify_artifact_hash_accepts_exact_digest_and_rejects_mismatch() {
        let bytes = b"deterministic image artifact";
        let sha = sha256_hex(bytes);
        verify_artifact_hash(bytes, &sha).unwrap();
        verify_artifact_hash(bytes, &sha.to_ascii_uppercase()).unwrap();
        assert!(verify_artifact_hash(bytes, &"0".repeat(64)).is_err());
        assert!(verify_artifact_hash(bytes, "not-a-digest").is_err());
        assert!(verify_artifact_hash(b"tampered", &sha).is_err());
    }

    #[test]
    fn handle_event_end_to_end_publishes_verified_blossom_result() {
        let client = NostrKeypair::generate_seeded(TEST_CLIENT_SEED);
        let provider = NostrKeypair::generate_seeded(TEST_PROVIDER_SEED);
        let provider_pubkey = provider.pubkey_hex();
        let params = sample_params();
        let request_event = build_request_event(
            &client,
            &params.prompt,
            &params,
            25_000,
            Some(&provider_pubkey),
        )
        .unwrap();

        let store = InMemoryBlossomStore::new("https://blossom.test");
        let worker = ImageGenWorker::new(store.clone(), MockGpuEngine);
        let outcome = worker.handle_event(&provider, &request_event).unwrap();

        assert_eq!(outcome.request_event_id, request_event.id);
        assert_eq!(outcome.output.width, 512);
        assert_eq!(outcome.output.height, 768);
        assert_eq!(outcome.output.seed, 42);
        assert_eq!(outcome.output.format, ImageGenFormat::Png);

        let expected_sha = sha256_hex(&outcome.output.bytes);
        assert_eq!(outcome.output_sha256, expected_sha);
        assert_eq!(outcome.result_event.kind, 6_000);
        assert_eq!(
            outcome.result_event.first_tag_value("x"),
            Some(expected_sha.as_str())
        );
        assert_eq!(outcome.result_event.first_tag_value("m"), Some("image/png"));
        assert!(outcome.result_event.verify().unwrap());

        let result = parse_service_result(&outcome.result_event, Some(SERVICE_IMAGE_GEN)).unwrap();
        assert_eq!(result.request_id, request_event.id);
        assert_eq!(result.service.as_deref(), Some(SERVICE_IMAGE_GEN));
        assert_eq!(result.output_sha256.as_deref(), Some(expected_sha.as_str()));
        assert_eq!(result.mime_type.as_deref(), Some("image/png"));
        assert_eq!(result.output_text, outcome.output_text);
        assert!(result.payment.is_none());

        // Blossom holds the exact bytes under the artifact hash and they verify.
        assert_eq!(store.get_blob(&expected_sha).unwrap(), outcome.output.bytes);
        let fetched = fetch_verified_blob(&store, &expected_sha).unwrap();
        assert_eq!(fetched, outcome.output.bytes);
        verify_artifact_hash(&fetched, &expected_sha).unwrap();

        // Result content is the structured JSON summary.
        let summary: serde_json::Value = serde_json::from_str(&outcome.output_text).unwrap();
        assert_eq!(summary["sha256"], expected_sha);
        assert_eq!(summary["format"], "png");
        assert_eq!(summary["width"], 512);
        assert_eq!(summary["height"], 768);
        assert_eq!(summary["seed"], 42);
        assert_eq!(summary["prompt"], params.prompt);
    }

    #[test]
    fn handle_event_rejects_wrong_service_empty_prompt_and_propagates_engine_error() {
        let client = NostrKeypair::generate_seeded(TEST_CLIENT_SEED);
        let provider = NostrKeypair::generate_seeded(TEST_PROVIDER_SEED);
        let store = InMemoryBlossomStore::new("https://blossom.test");

        let wrong_service_event = build_service_request_event(
            &client,
            "ocr",
            "read this image",
            None,
            &BTreeMap::new(),
            1_000,
            false,
            Some(&provider.pubkey_hex()),
        )
        .unwrap();
        let worker = ImageGenWorker::new(store.clone(), MockGpuEngine);
        assert!(
            worker
                .handle_event(&provider, &wrong_service_event)
                .is_err()
        );

        let empty_prompt_event = build_service_request_event(
            &client,
            SERVICE_IMAGE_GEN,
            "   ",
            None,
            &BTreeMap::new(),
            25_000,
            false,
            Some(&provider.pubkey_hex()),
        )
        .unwrap();
        assert!(worker.handle_event(&provider, &empty_prompt_event).is_err());

        let good_params = sample_params();
        let request_event = build_request_event(
            &client,
            &good_params.prompt,
            &good_params,
            25_000,
            Some(&provider.pubkey_hex()),
        )
        .unwrap();
        let failing = ImageGenWorker::new(store, FailingEngine);
        let err = failing.handle_event(&provider, &request_event).unwrap_err();
        assert!(err.to_string().contains("mock GPU backend unavailable"));
    }

    #[test]
    fn handle_event_uses_engine_output_format_for_webp_result() {
        let client = NostrKeypair::generate_seeded(TEST_CLIENT_SEED);
        let provider = NostrKeypair::generate_seeded(TEST_PROVIDER_SEED);
        let params = ImageGenParams {
            format: ImageGenFormat::Webp,
            seed: Some(9),
            negative_prompt: None,
            ..sample_params()
        };
        let request_event = build_request_event(
            &client,
            &params.prompt,
            &params,
            25_000,
            Some(&provider.pubkey_hex()),
        )
        .unwrap();
        let store = InMemoryBlossomStore::new("https://blossom.test");
        let worker = ImageGenWorker::new(store.clone(), MockGpuEngine);
        let outcome = worker.handle_event(&provider, &request_event).unwrap();
        assert_eq!(outcome.output.format, ImageGenFormat::Webp);
        assert_eq!(outcome.output.seed, 9);
        assert_eq!(
            outcome.result_event.first_tag_value("m"),
            Some("image/webp")
        );
        let summary: serde_json::Value = serde_json::from_str(&outcome.output_text).unwrap();
        assert_eq!(summary["format"], "webp");
        assert_eq!(summary["seed"], 9);
        assert_eq!(
            store.get_blob(&outcome.output_sha256).unwrap(),
            outcome.output.bytes
        );
    }
}
