//! Native `file-transform` Swarm service worker contract and reference worker (T-16.2).
//!
//! Exchanges NIP-90 `kind: 5000` requests / `kind: 6000` results referencing Blossom
//! out-of-band document blobs by SHA-256, and advertises `kind: 31990` capability
//! events for `service: file-transform`. The actual transform engine is injected via
//! the narrow [`FileTransformExecutor`] port so this crate stays independent of
//! `bitos-ai-data`.

use std::collections::BTreeMap;

use crate::error::{NetError, NetResult};
use crate::marketplace::types::{SERVICE_FILE_TRANSFORM, ServiceMode, ServicePricing};
use crate::nostr::blossom::{BlobDescriptor, BlossomTransport, sha256_hex};
use crate::nostr::dvm::{DvmPayment, DvmTextRequest};
use crate::nostr::event::NostrEvent;
use crate::nostr::keys::NostrKeypair;
use crate::services::common::{
    ServiceAdvertisement, ServiceResultEvent, build_service_request_event,
    build_service_result_event, fetch_verified_blob, parse_service_request, parse_service_result,
    put_blob_verified, request_input_sha256,
};

/// Default maximum chunk size in Unicode scalar values.
pub const DEFAULT_CHUNK_CHARS: usize = 512;

/// Wire parameters for a `service: file-transform` job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileTransformParams {
    /// Input document format label (`txt`, `md`, `json`, `jsonl`, `csv`, `parquet`).
    pub from: String,
    /// Output document format label.
    pub to: String,
    /// Maximum Unicode scalar values per output chunk.
    pub chunk_chars: usize,
    /// Clean/strip HTML and normalize whitespace before chunking.
    pub clean: bool,
}

impl Default for FileTransformParams {
    fn default() -> Self {
        Self {
            from: "txt".to_owned(),
            to: "jsonl".to_owned(),
            chunk_chars: DEFAULT_CHUNK_CHARS,
            clean: true,
        }
    }
}

impl FileTransformParams {
    /// Parse and validate parameters from NIP-90 `param` tags.
    ///
    /// Accepts `from`, `to`/`format`, `chunk_size`/`chunk_chars`, and `clean`.
    pub fn from_params(params: &BTreeMap<String, String>) -> NetResult<Self> {
        let from =
            first_non_empty(params, &["from", "input_format"]).unwrap_or_else(|| "txt".to_owned());
        let to = first_non_empty(params, &["to", "format", "to_format"]).ok_or_else(|| {
            NetError::Marketplace("file-transform request requires `to` or `format` param".into())
        })?;
        let chunk_chars = match params
            .get("chunk_chars")
            .or_else(|| params.get("chunk_size"))
        {
            Some(raw) => raw.trim().parse::<usize>().map_err(|err| {
                NetError::Marketplace(format!("invalid file-transform chunk size `{raw}`: {err}"))
            })?,
            None => DEFAULT_CHUNK_CHARS,
        };
        let clean = match params.get("clean") {
            Some(raw) => parse_bool(raw)?,
            None => true,
        };
        let parsed = Self {
            from,
            to,
            chunk_chars,
            clean,
        };
        parsed.validate()?;
        Ok(parsed)
    }

    /// Validate parameter ranges.
    pub fn validate(&self) -> NetResult<()> {
        if self.from.trim().is_empty() {
            return Err(NetError::Marketplace(
                "file-transform `from` format must not be empty".into(),
            ));
        }
        if self.to.trim().is_empty() {
            return Err(NetError::Marketplace(
                "file-transform `to` format must not be empty".into(),
            ));
        }
        if self.chunk_chars == 0 {
            return Err(NetError::Marketplace(
                "file-transform chunk_chars must be > 0".into(),
            ));
        }
        Ok(())
    }

    /// Encode these parameters as NIP-90 `param` key/value pairs.
    #[must_use]
    pub fn to_params(&self) -> BTreeMap<String, String> {
        let mut params = BTreeMap::new();
        params.insert("from".to_owned(), self.from.clone());
        params.insert("to".to_owned(), self.to.clone());
        params.insert("chunk_chars".to_owned(), self.chunk_chars.to_string());
        params.insert("clean".to_owned(), self.clean.to_string());
        params
    }
}

fn first_non_empty(params: &BTreeMap<String, String>, keys: &[&str]) -> Option<String> {
    keys.iter().find_map(|key| {
        params
            .get(*key)
            .map(|value| value.trim())
            .filter(|value| !value.is_empty())
            .map(ToOwned::to_owned)
    })
}

fn parse_bool(raw: &str) -> NetResult<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        other => Err(NetError::Marketplace(format!(
            "invalid file-transform `clean` value `{other}` (expected true or false)"
        ))),
    }
}

/// Parsed `kind: 5000` file-transform request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileTransformRequest {
    /// Decoded NIP-90 request envelope.
    pub request: DvmTextRequest,
    /// Validated transform parameters from the request `param` tags.
    pub params: FileTransformParams,
}

/// One transformed chunk in the wire/executor output contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileTransformChunk {
    /// Zero-based chunk index.
    pub index: usize,
    /// Chunk UTF-8 text.
    pub text: String,
    /// Lowercase hex SHA-256 of the chunk text.
    pub sha256: String,
}

/// Output produced by a [`FileTransformExecutor`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileTransformOutput {
    /// Ordered transformed chunks.
    pub chunks: Vec<FileTransformChunk>,
    /// Encoded output blob bytes in `format`.
    pub output_bytes: Vec<u8>,
    /// Lowercase hex SHA-256 of `output_bytes`.
    pub output_sha256: String,
    /// MIME type of `output_bytes`.
    pub mime_type: String,
    /// Output format label.
    pub format: String,
}

/// Narrow port implemented by the native transform engine (or a sidecar adapter).
pub trait FileTransformExecutor: Send + Sync {
    /// Transform `input` bytes according to `params`.
    fn transform(
        &self,
        input: &[u8],
        params: &FileTransformParams,
    ) -> NetResult<FileTransformOutput>;
}

/// Build a validated `file-transform` service capability advertisement.
pub fn file_transform_advertisement(
    mode: ServiceMode,
    pricing: ServicePricing,
    hardware_class: impl Into<String>,
) -> NetResult<ServiceAdvertisement> {
    let advertisement =
        ServiceAdvertisement::new(SERVICE_FILE_TRANSFORM, mode, pricing, hardware_class);
    validate_advertisement(&advertisement)?;
    Ok(advertisement)
}

/// Default zero-cost community `file-transform` advertisement.
#[must_use]
pub fn free_file_transform_advertisement() -> ServiceAdvertisement {
    ServiceAdvertisement::new(
        SERVICE_FILE_TRANSFORM,
        ServiceMode::Free,
        ServicePricing::free(),
        "cpu-x86",
    )
}

fn validate_advertisement(advertisement: &ServiceAdvertisement) -> NetResult<()> {
    if !advertisement
        .service
        .trim()
        .eq_ignore_ascii_case(SERVICE_FILE_TRANSFORM)
    {
        return Err(NetError::Marketplace(format!(
            "expected service `{SERVICE_FILE_TRANSFORM}`, got `{}`",
            advertisement.service
        )));
    }
    advertisement.validate()
}

/// Build and sign a `kind: 5000` `file-transform` request event.
#[allow(clippy::too_many_arguments)]
pub fn build_file_transform_request_event(
    client_keys: &NostrKeypair,
    payload: &str,
    input_sha256: Option<&str>,
    params: &FileTransformParams,
    bid_msats: u64,
    split: bool,
    target_provider_pubkey: Option<&str>,
) -> NetResult<NostrEvent> {
    params.validate()?;
    build_service_request_event(
        client_keys,
        SERVICE_FILE_TRANSFORM,
        payload,
        input_sha256,
        &params.to_params(),
        bid_msats,
        split,
        target_provider_pubkey,
    )
}

/// Parse and validate a `kind: 5000` `file-transform` request event.
pub fn parse_file_transform_request(event: &NostrEvent) -> NetResult<FileTransformRequest> {
    let request = parse_service_request(event, SERVICE_FILE_TRANSFORM)?;
    let params = FileTransformParams::from_params(&request.params)?;
    Ok(FileTransformRequest { request, params })
}

/// Build and sign a `kind: 6000` `file-transform` result event.
///
/// The event content is a deterministic JSON summary containing chunk count,
/// per-chunk SHA-256/text, and the Blossom output hash/MIME metadata tags.
pub fn build_file_transform_result_event(
    provider_keys: &NostrKeypair,
    request: &DvmTextRequest,
    output: &FileTransformOutput,
    payment: Option<&DvmPayment>,
) -> NetResult<NostrEvent> {
    let summary = output_summary_json(output)?;
    build_service_result_event(
        provider_keys,
        request,
        SERVICE_FILE_TRANSFORM,
        &summary,
        Some(&output.output_sha256),
        Some(&output.mime_type),
        payment,
    )
}

/// Parse and verify a `kind: 6000` `file-transform` result event.
pub fn parse_file_transform_result(event: &NostrEvent) -> NetResult<ServiceResultEvent> {
    parse_service_result(event, Some(SERVICE_FILE_TRANSFORM))
}

/// Reference `file-transform` worker combining Blossom transport and an executor.
#[derive(Debug, Clone)]
pub struct FileTransformWorker<B: BlossomTransport, E: FileTransformExecutor> {
    blossom: B,
    executor: E,
    advertisement: ServiceAdvertisement,
}

/// Result of processing one `file-transform` request event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileTransformOutcome {
    /// Request event ID correlated by the result `e` tag.
    pub request_id: String,
    /// Signed `kind: 6000` result event.
    pub result_event: NostrEvent,
    /// Executor output that was uploaded to Blossom.
    pub output: FileTransformOutput,
    /// Blossom descriptor for the uploaded output bytes.
    pub blob: BlobDescriptor,
}

impl<B: BlossomTransport, E: FileTransformExecutor> FileTransformWorker<B, E> {
    /// Create a free-mode worker with default CPU capability advertisement.
    #[must_use]
    pub fn new(blossom: B, executor: E) -> Self {
        Self {
            blossom,
            executor,
            advertisement: free_file_transform_advertisement(),
        }
    }

    /// Create a worker with an explicit validated advertisement (free/pool/paid).
    pub fn new_with_advertisement(
        blossom: B,
        executor: E,
        advertisement: ServiceAdvertisement,
    ) -> NetResult<Self> {
        validate_advertisement(&advertisement)?;
        Ok(Self {
            blossom,
            executor,
            advertisement,
        })
    }

    /// Borrow the advertised capability record.
    #[must_use]
    pub const fn advertisement(&self) -> &ServiceAdvertisement {
        &self.advertisement
    }

    /// Build and sign the worker's `kind: 31990` capability advertisement event.
    pub fn advertise_event(&self, keys: &NostrKeypair) -> NetResult<NostrEvent> {
        self.advertisement.to_signed_event(keys)
    }

    /// Build and sign a `kind: 5000` `file-transform` request for this service.
    #[allow(clippy::too_many_arguments)]
    pub fn build_request_event(
        &self,
        client_keys: &NostrKeypair,
        payload: &str,
        input_sha256: Option<&str>,
        params: &FileTransformParams,
        bid_msats: u64,
        split: bool,
        target_provider_pubkey: Option<&str>,
    ) -> NetResult<NostrEvent> {
        params.validate()?;
        build_service_request_event(
            client_keys,
            &self.advertisement.service,
            payload,
            input_sha256,
            &params.to_params(),
            bid_msats,
            split,
            target_provider_pubkey,
        )
    }

    /// Handle one `kind: 5000` request: fetch verified Blossom input, execute,
    /// upload verified output blob, and build the correlated `kind: 6000` result.
    pub fn handle_event(
        &self,
        keys: &NostrKeypair,
        event: &NostrEvent,
    ) -> NetResult<FileTransformOutcome> {
        let FileTransformRequest { request, params } = parse_file_transform_request(event)?;
        let input_sha256 = request_input_sha256(event, &request)?.ok_or_else(|| {
            NetError::BlobStore(
                "file-transform request missing Blossom input SHA-256 `x` tag".into(),
            )
        })?;
        let input = fetch_verified_blob(&self.blossom, &input_sha256)?;
        let output = self.executor.transform(&input, &params)?;
        validate_executor_output(&output)?;
        let (uploaded_sha, descriptor) =
            put_blob_verified(&self.blossom, &output.output_bytes, &output.mime_type)?;
        if !uploaded_sha.eq_ignore_ascii_case(&output.output_sha256) {
            return Err(NetError::BlobStore(format!(
                "uploaded Blossom blob hash `{uploaded_sha}` does not match declared output hash `{}`",
                output.output_sha256
            )));
        }
        let result_event = build_file_transform_result_event(keys, &request, &output, None)?;
        Ok(FileTransformOutcome {
            request_id: request.event_id,
            result_event,
            output,
            blob: descriptor,
        })
    }
}

fn validate_executor_output(output: &FileTransformOutput) -> NetResult<()> {
    if output.format.trim().is_empty() {
        return Err(NetError::Marketplace(
            "file-transform executor returned an empty output format".into(),
        ));
    }
    if output.mime_type.trim().is_empty() {
        return Err(NetError::Marketplace(
            "file-transform executor returned an empty MIME type".into(),
        ));
    }
    let expected = sha256_hex(&output.output_bytes);
    if !output.output_sha256.eq_ignore_ascii_case(&expected) {
        return Err(NetError::BlobStore(format!(
            "file-transform output SHA-256 mismatch: declared {}, actual {expected}",
            output.output_sha256
        )));
    }
    for chunk in &output.chunks {
        let actual = sha256_hex(chunk.text.as_bytes());
        if !chunk.sha256.eq_ignore_ascii_case(&actual) {
            return Err(NetError::BlobStore(format!(
                "file-transform chunk {} SHA-256 mismatch: declared {}, actual {actual}",
                chunk.index, chunk.sha256
            )));
        }
    }
    Ok(())
}

fn output_summary_json(output: &FileTransformOutput) -> NetResult<String> {
    let chunks: Vec<serde_json::Value> = output
        .chunks
        .iter()
        .map(|chunk| {
            serde_json::json!({
                "index": chunk.index,
                "sha256": &chunk.sha256,
                "text": &chunk.text,
            })
        })
        .collect();
    serde_json::to_string(&serde_json::json!({
        "format": &output.format,
        "output_sha256": &output.output_sha256,
        "chunk_count": output.chunks.len(),
        "chunks": chunks,
    }))
    .map_err(|err| {
        NetError::Nostr(format!(
            "failed to serialize file-transform result summary: {err}"
        ))
    })
}

#[cfg(test)]
mod tests {
    use crate::marketplace::types::{PricingUnit, ServiceMode};
    use crate::nostr::blossom::InMemoryBlossomStore;
    use crate::nostr::discovery::NodeCapability;
    use crate::nostr::event::NostrFilter;
    use crate::nostr::relay_pool::{InMemoryRelayBus, RelayPool};

    use super::*;

    struct UppercaseJsonlExecutor;

    impl FileTransformExecutor for UppercaseJsonlExecutor {
        fn transform(
            &self,
            input: &[u8],
            _params: &FileTransformParams,
        ) -> NetResult<FileTransformOutput> {
            let text = std::str::from_utf8(input)
                .map_err(|err| NetError::Marketplace(format!("invalid UTF-8 input: {err}")))?
                .trim()
                .to_uppercase();
            let chunk_sha = sha256_hex(text.as_bytes());
            let output_bytes = format!("{}\n", serde_json::json!({ "text": &text })).into_bytes();
            let output_sha256 = sha256_hex(&output_bytes);
            Ok(FileTransformOutput {
                chunks: vec![FileTransformChunk {
                    index: 0,
                    text,
                    sha256: chunk_sha,
                }],
                output_bytes,
                output_sha256,
                mime_type: "application/x-ndjson".to_owned(),
                format: "jsonl".to_owned(),
            })
        }
    }

    #[test]
    fn params_parse_aliases_validate_and_roundtrip() {
        let mut params = BTreeMap::new();
        params.insert("from".to_owned(), "csv".to_owned());
        params.insert("format".to_owned(), "json".to_owned());
        params.insert("chunk_size".to_owned(), "64".to_owned());
        params.insert("clean".to_owned(), "false".to_owned());
        let parsed = FileTransformParams::from_params(&params).unwrap();
        assert_eq!(parsed.from, "csv");
        assert_eq!(parsed.to, "json");
        assert_eq!(parsed.chunk_chars, 64);
        assert!(!parsed.clean);
        let roundtrip = FileTransformParams::from_params(&parsed.to_params()).unwrap();
        assert_eq!(roundtrip, parsed);

        let mut missing_to = BTreeMap::new();
        missing_to.insert("from".to_owned(), "txt".to_owned());
        assert!(FileTransformParams::from_params(&missing_to).is_err());

        let mut zero_chunk = parsed.to_params();
        zero_chunk.insert("chunk_chars".to_owned(), "0".to_owned());
        assert!(FileTransformParams::from_params(&zero_chunk).is_err());

        let mut bad_clean = parsed.to_params();
        bad_clean.insert("clean".to_owned(), "maybe".to_owned());
        assert!(FileTransformParams::from_params(&bad_clean).is_err());
    }

    #[test]
    fn advertisement_is_kind_31990_with_file_transform_service_for_all_modes() {
        let keys = NostrKeypair::generate_seeded(7);
        let store = InMemoryBlossomStore::new("http://blossom.test");
        let worker = FileTransformWorker::new(store, UppercaseJsonlExecutor);

        let event = worker.advertise_event(&keys).unwrap();
        assert_eq!(event.kind, 31_990);
        assert_eq!(
            event.first_tag_value("service"),
            Some(SERVICE_FILE_TRANSFORM)
        );
        assert!(event.verify().unwrap());
        let capability = NodeCapability::from_event(&event).unwrap();
        assert_eq!(capability.service_types, vec!["file-transform".to_owned()]);
        assert_eq!(capability.mode, ServiceMode::Free);
        assert_eq!(capability.pricing, ServicePricing::free());

        for (mode, pricing) in [
            (ServiceMode::Paid, ServicePricing::per_1k_tokens(25)),
            (
                ServiceMode::Pool,
                ServicePricing {
                    amount_msats: 5,
                    unit: PricingUnit::PerRequest,
                },
            ),
            (ServiceMode::Free, ServicePricing::free()),
        ] {
            let advertisement = file_transform_advertisement(mode, pricing, "cpu-x86").unwrap();
            let worker = FileTransformWorker::new_with_advertisement(
                InMemoryBlossomStore::new("http://blossom.test"),
                UppercaseJsonlExecutor,
                advertisement,
            )
            .unwrap();
            let event = worker.advertise_event(&keys).unwrap();
            let capability = NodeCapability::from_event(&event).unwrap();
            assert_eq!(capability.mode, mode);
            assert_eq!(capability.pricing, pricing);
        }

        let wrong_service = ServiceAdvertisement::new(
            "embedding",
            ServiceMode::Free,
            ServicePricing::free(),
            "cpu-x86",
        );
        assert!(
            FileTransformWorker::new_with_advertisement(
                InMemoryBlossomStore::new("http://blossom.test"),
                UppercaseJsonlExecutor,
                wrong_service,
            )
            .is_err()
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn request_through_relay_and_blossom_produces_verified_result() {
        let store = InMemoryBlossomStore::new("http://blossom.test");
        let input = "hello ສະບາຍດີ\n".as_bytes();
        let (input_sha, _descriptor) = put_blob_verified(&store, input, "text/plain").unwrap();
        let worker = FileTransformWorker::new(store.clone(), UppercaseJsonlExecutor);
        let provider_keys = NostrKeypair::generate_seeded(11);
        let requester_keys = NostrKeypair::generate_seeded(22);

        let params = FileTransformParams {
            from: "txt".to_owned(),
            to: "jsonl".to_owned(),
            chunk_chars: 8,
            clean: false,
        };
        let request_event = worker
            .build_request_event(
                &requester_keys,
                "transform batch",
                Some(&input_sha),
                &params,
                0,
                true,
                Some(&provider_keys.pubkey_hex()),
            )
            .unwrap();
        assert_eq!(request_event.kind, 5000);
        assert_eq!(
            request_event.first_tag_value("service"),
            Some(SERVICE_FILE_TRANSFORM)
        );
        assert_eq!(request_event.first_tag_value("split"), Some("true"));
        assert_eq!(request_event.first_tag_value("x"), Some(input_sha.as_str()));
        let parsed = parse_file_transform_request(&request_event).unwrap();
        assert_eq!(parsed.params, params);
        assert!(parsed.request.split);

        let bus = InMemoryRelayBus::new();
        let pool = RelayPool::new(vec!["wss://relay.bitos.test".to_owned()], bus.clone()).unwrap();
        pool.publish(request_event.clone()).unwrap();
        let received = pool
            .poll_unique(&NostrFilter {
                kinds: Some(vec![5000]),
                ..NostrFilter::default()
            })
            .unwrap();
        assert_eq!(received.len(), 1);
        assert_eq!(received[0].id, request_event.id);

        let outcome = worker.handle_event(&provider_keys, &received[0]).unwrap();
        assert_eq!(outcome.request_id, request_event.id);
        assert_eq!(outcome.result_event.kind, 6000);
        assert!(outcome.result_event.verify().unwrap());
        assert_eq!(
            outcome.result_event.first_tag_value("x"),
            Some(outcome.output.output_sha256.as_str())
        );
        assert_eq!(
            outcome.result_event.first_tag_value("m"),
            Some("application/x-ndjson")
        );
        assert_eq!(
            outcome.result_event.first_tag_value("service"),
            Some(SERVICE_FILE_TRANSFORM)
        );

        let result = parse_file_transform_result(&outcome.result_event).unwrap();
        assert_eq!(result.request_id, request_event.id);
        assert_eq!(result.provider_pubkey, provider_keys.pubkey_hex());
        assert_eq!(
            result.output_sha256.as_deref(),
            Some(outcome.output.output_sha256.as_str())
        );
        assert_eq!(result.mime_type.as_deref(), Some("application/x-ndjson"));
        let summary: serde_json::Value = serde_json::from_str(&result.output_text).unwrap();
        assert_eq!(summary["chunk_count"], 1);
        assert_eq!(
            summary["chunks"][0]["sha256"],
            outcome.output.chunks[0].sha256
        );
        assert_eq!(summary["chunks"][0]["text"], outcome.output.chunks[0].text);

        let stored = store.get_blob(&outcome.output.output_sha256).unwrap();
        assert_eq!(stored, outcome.output.output_bytes);
        assert_eq!(sha256_hex(&stored), outcome.output.output_sha256);
        assert_eq!(outcome.blob.sha256, outcome.output.output_sha256);

        pool.publish(outcome.result_event.clone()).unwrap();
        let results = pool
            .poll_unique(&NostrFilter {
                kinds: Some(vec![6000]),
                ..NostrFilter::default()
            })
            .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, outcome.result_event.id);
    }
}
