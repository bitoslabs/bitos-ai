//! Pluggable `transcribe` sidecar worker contract (T-16.4).
//!
//! Wire contract for `service: transcribe` over NIP-90 generalized events and Blossom
//! (BUD-01) content-addressed payloads:
//!
//! - `kind: 31990` capability advertisement: `service: transcribe`, `mode: paid|free`,
//!   `pricing: <amount_msats>:<per_sec|per_request|free>`, `hardware: cpu-x86`.
//! - `kind: 5000` request: `service` tag `transcribe`, Blossom audio SHA-256 in the `x`
//!   tag (or `input_sha256` param), optional params `lang` (`auto` default),
//!   `format` (`srt` default | `txt` | `json`), `unit` (optional pricing unit assertion).
//! - `kind: 7000` progress feedback: `status: processing` then `status: partial` with
//!   the first transcript segment (or `partial: N segments`).
//! - `kind: 6000` result: output artifact SHA-256 in `x`, `m: application/json`,
//!   `amount` tag `<msats> msats`, `pricing` tag `<amount>:<unit>`, content rendered in
//!   the requested transcript format. The JSON artifact on Blossom carries the full
//!   structured transcript plus `cost_msats` computed with exact duration-based pricing.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::error::{NetError, NetResult};
use crate::marketplace::types::{PricingUnit, SERVICE_TRANSCRIBE, ServiceMode, ServicePricing};
use crate::nostr::blossom::BlossomTransport;
use crate::nostr::dvm::{DvmFeedback, DvmKinds, DvmTextRequest};
use crate::nostr::event::NostrEvent;
use crate::nostr::keys::NostrKeypair;
use crate::services::common::{
    ServiceAdvertisement, build_service_request_event, fetch_verified_blob, parse_service_request,
    put_blob_verified, request_input_sha256, validate_sha256_hex,
};

/// Default advertised price in millisatoshis per second of audio.
pub const DEFAULT_TRANSCRIBE_PRICE_MSATS_PER_SEC: u64 = 2_000;
/// Default advertised hardware class for CPU transcription sidecars.
pub const DEFAULT_TRANSCRIBE_HARDWARE_CLASS: &str = "cpu-x86";
/// MIME type used for the transcript JSON artifact on Blossom.
pub const TRANSCRIBE_ARTIFACT_MIME_TYPE: &str = "application/json";

/// Compute the exact transcription cost in millisatoshis for `duration_ms`.
///
/// - [`PricingUnit::Free`] -> `0` (pricing must be zero; validated via
///   [`ServicePricing::validate`]).
/// - [`PricingUnit::PerRequest`] -> flat `amount_msats`.
/// - [`PricingUnit::PerSec`] -> `ceil(amount_msats * duration_ms / 1_000)` computed in
///   `u128` so partial milliseconds round up without intermediate overflow.
/// - [`PricingUnit::Per1kTokens`] is rejected as unsupported for transcription.
pub fn calculate_transcription_cost_msats(
    pricing: ServicePricing,
    duration_ms: u64,
) -> NetResult<u64> {
    pricing.validate()?;
    match pricing.unit {
        PricingUnit::Free => Ok(0),
        PricingUnit::PerRequest => Ok(pricing.amount_msats),
        PricingUnit::PerSec => {
            let scaled = u128::from(pricing.amount_msats) * u128::from(duration_ms);
            let cost = scaled.div_ceil(1_000);
            u64::try_from(cost).map_err(|_| {
                NetError::Marketplace(format!(
                    "transcription cost overflows u64: {} msats/sec x {duration_ms} ms",
                    pricing.amount_msats
                ))
            })
        }
        PricingUnit::Per1kTokens => Err(NetError::Marketplace(
            "pricing unit `per_1k_tokens` is not supported for transcribe".into(),
        )),
    }
}

/// Requested transcript output format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscribeFormat {
    /// SubRip subtitle format (`HH:MM:SS,mmm --> HH:MM:SS,mmm`).
    #[default]
    Srt,
    /// Plain UTF-8 transcript text.
    Txt,
    /// Structured JSON transcript (`TranscribeResult`).
    Json,
}

impl TranscribeFormat {
    /// Stable lowercase wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Srt => "srt",
            Self::Txt => "txt",
            Self::Json => "json",
        }
    }

    /// Parse a wire label (`srt`, `txt`, or `json`).
    pub fn parse(raw: &str) -> NetResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "srt" => Ok(Self::Srt),
            "txt" => Ok(Self::Txt),
            "json" => Ok(Self::Json),
            other => Err(NetError::Marketplace(format!(
                "unknown transcribe format `{other}` (expected srt | txt | json)"
            ))),
        }
    }
}

/// Parsed transcription params (`lang`, `format`, optional `unit` assertion).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscribeParams {
    /// Spoken language hint (defaults to `"auto"`).
    pub lang: String,
    /// Desired output transcript format (defaults to SRT).
    pub format: TranscribeFormat,
    /// Optional client assertion of the advertised pricing unit.
    pub unit: Option<PricingUnit>,
}

impl Default for TranscribeParams {
    fn default() -> Self {
        Self {
            lang: "auto".to_owned(),
            format: TranscribeFormat::Srt,
            unit: None,
        }
    }
}

impl TranscribeParams {
    /// Parse params from a `kind: 5000` request's `param` map.
    pub fn from_request_params(params: &BTreeMap<String, String>) -> NetResult<Self> {
        let lang = params
            .get("lang")
            .map(|value| value.trim())
            .filter(|value| !value.is_empty())
            .unwrap_or("auto")
            .to_owned();
        let format = match params.get("format") {
            Some(raw) => TranscribeFormat::parse(raw)?,
            None => TranscribeFormat::default(),
        };
        let unit = match params.get("unit") {
            Some(raw) => {
                let parsed = PricingUnit::parse(raw)?;
                if parsed == PricingUnit::Per1kTokens {
                    return Err(NetError::Marketplace(
                        "pricing unit `per_1k_tokens` is not supported for transcribe".into(),
                    ));
                }
                Some(parsed)
            }
            None => None,
        };
        Ok(Self { lang, format, unit })
    }

    /// Encode params as a `kind: 5000` `param` map.
    #[must_use]
    pub fn to_request_params(&self) -> BTreeMap<String, String> {
        let mut params = BTreeMap::new();
        params.insert("lang".to_owned(), self.lang.clone());
        params.insert("format".to_owned(), self.format.as_str().to_owned());
        if let Some(unit) = self.unit {
            params.insert("unit".to_owned(), unit.as_str().to_owned());
        }
        params
    }

    /// Verify that an explicit `unit` assertion matches the advertised pricing unit.
    pub fn validate_for_pricing(&self, advertised: ServicePricing) -> NetResult<()> {
        if let Some(unit) = self.unit
            && unit != advertised.unit
        {
            return Err(NetError::Marketplace(format!(
                "transcribe request unit `{}` does not match advertised pricing unit `{}`",
                unit.as_str(),
                advertised.unit.as_str()
            )));
        }
        Ok(())
    }
}

/// One timestamped transcript segment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscribeSegment {
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
}

/// Structured transcription result returned by a [`TranscribeEngine`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscribeResult {
    pub language: String,
    pub duration_ms: u64,
    pub text: String,
    pub segments: Vec<TranscribeSegment>,
}

impl TranscribeResult {
    /// Validate segment timestamp ordering.
    pub fn validate(&self) -> NetResult<()> {
        for (idx, segment) in self.segments.iter().enumerate() {
            if segment.end_ms < segment.start_ms {
                return Err(NetError::Marketplace(format!(
                    "transcribe segment {idx} ends ({} ms) before it starts ({} ms)",
                    segment.end_ms, segment.start_ms
                )));
            }
        }
        Ok(())
    }

    /// Fill missing language from `fallback_lang` and derive text from segments when empty.
    pub fn normalize(&mut self, fallback_lang: &str) {
        if self.language.trim().is_empty() {
            fallback_lang.clone_into(&mut self.language);
        }
        if self.text.trim().is_empty() {
            let joined = self
                .segments
                .iter()
                .map(|segment| segment.text.trim())
                .filter(|text| !text.is_empty())
                .collect::<Vec<_>>()
                .join("\n");
            if !joined.is_empty() {
                self.text = joined;
            }
        }
    }

    /// Render the result as SRT subtitles with numbered segments and `HH:MM:SS,mmm` timestamps.
    #[must_use]
    pub fn to_srt(&self) -> String {
        let mut out = String::new();
        if self.segments.is_empty() {
            if !self.text.is_empty() {
                let _ = writeln!(out, "1");
                let _ = writeln!(
                    out,
                    "{} --> {}",
                    format_srt_timestamp(0),
                    format_srt_timestamp(self.duration_ms)
                );
                let _ = writeln!(out, "{}", self.text.trim_end());
                let _ = writeln!(out);
            }
            return out;
        }
        for (idx, segment) in self.segments.iter().enumerate() {
            let _ = writeln!(out, "{}", idx + 1);
            let _ = writeln!(
                out,
                "{} --> {}",
                format_srt_timestamp(segment.start_ms),
                format_srt_timestamp(segment.end_ms)
            );
            let _ = writeln!(out, "{}", segment.text.trim_end());
            let _ = writeln!(out);
        }
        out
    }

    /// Render the transcript in `format` (`srt`, `txt`, or pretty JSON).
    #[must_use]
    pub fn to_json_text(&self, format: TranscribeFormat) -> String {
        match format {
            TranscribeFormat::Srt => self.to_srt(),
            TranscribeFormat::Txt => self.text.clone(),
            TranscribeFormat::Json => {
                serde_json::to_string_pretty(self).unwrap_or_else(|_| self.text.clone())
            }
        }
    }
}

/// Format a duration in milliseconds as an SRT timestamp (`HH:MM:SS,mmm`).
#[must_use]
pub fn format_srt_timestamp(ms: u64) -> String {
    let hours = ms / 3_600_000;
    let minutes = (ms % 3_600_000) / 60_000;
    let seconds = (ms % 60_000) / 1_000;
    let millis = ms % 1_000;
    format!("{hours:02}:{minutes:02}:{seconds:02},{millis:03}")
}

/// JSON artifact uploaded to Blossom for a completed transcription job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscribeOutputDocument {
    pub service: String,
    pub input_sha256: String,
    pub language: String,
    pub duration_ms: u64,
    pub format: TranscribeFormat,
    pub text: String,
    pub segments: Vec<TranscribeSegment>,
    pub cost_msats: u64,
    pub pricing_unit: PricingUnit,
}

impl TranscribeOutputDocument {
    /// Serialize this artifact as pretty-printed JSON bytes.
    pub fn to_json(&self) -> NetResult<String> {
        serde_json::to_string_pretty(self).map_err(|err| {
            NetError::Marketplace(format!(
                "failed to serialize transcribe output document: {err}"
            ))
        })
    }
}

/// Narrow audio-to-text engine port implemented by in-process or sidecar backends.
pub trait TranscribeEngine: Send + Sync {
    /// Transcribe `audio_bytes` according to `params`.
    fn transcribe(
        &self,
        audio_bytes: &[u8],
        params: &TranscribeParams,
    ) -> NetResult<TranscribeResult>;
}

/// Outcome of handling one `kind: 5000` transcribe request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscribeOutcome {
    pub input_sha256: String,
    pub output_sha256: String,
    pub cost_msats: u64,
    pub result: TranscribeResult,
    pub processing_event: NostrEvent,
    pub partial_event: NostrEvent,
    pub result_event: NostrEvent,
}

/// Pluggable `transcribe` service worker backed by a [`BlossomTransport`] and [`TranscribeEngine`].
pub struct TranscribeWorker<B: BlossomTransport, E: TranscribeEngine> {
    blossom: B,
    engine: E,
    advertisement: ServiceAdvertisement,
}

impl<B: BlossomTransport, E: TranscribeEngine> TranscribeWorker<B, E> {
    /// Create a worker with the default paid `per_sec` advertisement (2,000 msats/sec, `cpu-x86`).
    pub fn new(blossom: B, engine: E) -> Self {
        Self {
            blossom,
            engine,
            advertisement: ServiceAdvertisement::new(
                SERVICE_TRANSCRIBE,
                ServiceMode::Paid,
                ServicePricing {
                    amount_msats: DEFAULT_TRANSCRIBE_PRICE_MSATS_PER_SEC,
                    unit: PricingUnit::PerSec,
                },
                DEFAULT_TRANSCRIBE_HARDWARE_CLASS,
            ),
        }
    }

    /// Inspect the configured capability advertisement.
    #[must_use]
    pub const fn advertisement(&self) -> &ServiceAdvertisement {
        &self.advertisement
    }

    /// Borrow the underlying Blossom transport.
    #[must_use]
    pub const fn blossom(&self) -> &B {
        &self.blossom
    }

    /// Borrow the underlying transcription engine.
    #[must_use]
    pub const fn engine(&self) -> &E {
        &self.engine
    }

    /// Override the advertised commercial mode.
    #[must_use]
    pub fn with_mode(mut self, mode: ServiceMode) -> Self {
        self.advertisement.mode = mode;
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

    /// Attach advertised model labels (e.g. `whisper-large-v3`).
    #[must_use]
    pub fn with_models(mut self, models: Vec<String>) -> Self {
        self.advertisement.models = models;
        self
    }

    /// Override advertised RAM/VRAM capacity.
    #[must_use]
    pub const fn with_memory(mut self, ram_mb: u64, vram_mb: u64) -> Self {
        self.advertisement.ram_mb = ram_mb;
        self.advertisement.vram_mb = vram_mb;
        self
    }

    /// Validate the advertisement for the transcribe contract.
    fn validated_advertisement(&self) -> NetResult<&ServiceAdvertisement> {
        self.advertisement.validate()?;
        if self.advertisement.pricing.unit == PricingUnit::Per1kTokens {
            return Err(NetError::Marketplace(
                "transcribe advertisement cannot use `per_1k_tokens` pricing".into(),
            ));
        }
        Ok(&self.advertisement)
    }

    /// Build and sign the `kind: 31990` capability advertisement event.
    pub fn advertise_event(&self, keys: &NostrKeypair) -> NetResult<NostrEvent> {
        self.validated_advertisement()?;
        self.advertisement.to_signed_event(keys)
    }

    /// Build and sign a `kind: 5000` transcribe request referencing audio on Blossom.
    pub fn build_request_event(
        &self,
        client_keys: &NostrKeypair,
        audio_sha256: &str,
        params: &TranscribeParams,
        bid_msats: u64,
        provider_pubkey: Option<&str>,
    ) -> NetResult<NostrEvent> {
        let advertisement = self.validated_advertisement()?;
        params.validate_for_pricing(advertisement.pricing)?;
        let sha = validate_sha256_hex(audio_sha256)?;
        let request_params = params.to_request_params();
        build_service_request_event(
            client_keys,
            SERVICE_TRANSCRIBE,
            &sha,
            Some(&sha),
            &request_params,
            bid_msats,
            false,
            provider_pubkey,
        )
    }

    /// Handle one `kind: 5000` transcribe request end-to-end.
    ///
    /// Fetches and integrity-checks the Blossom audio input, runs the engine, calculates
    /// exact duration-based pricing, uploads the JSON artifact to Blossom, and returns
    /// signed `kind: 7000` feedback + `kind: 6000` result events for publication.
    pub fn handle_event(
        &self,
        keys: &NostrKeypair,
        request_event: &NostrEvent,
    ) -> NetResult<TranscribeOutcome> {
        let request: DvmTextRequest = parse_service_request(request_event, SERVICE_TRANSCRIBE)?;
        let input_sha256 = request_input_sha256(request_event, &request)?.ok_or_else(|| {
            NetError::Marketplace(
                "transcribe request missing Blossom input SHA-256 (`x` tag or `input_sha256` param)"
                    .into(),
            )
        })?;
        let params = TranscribeParams::from_request_params(&request.params)?;
        let advertisement = self.validated_advertisement()?;
        let pricing = advertisement.pricing;
        params.validate_for_pricing(pricing)?;

        let audio_bytes = fetch_verified_blob(&self.blossom, &input_sha256)?;
        let mut result = self.engine.transcribe(&audio_bytes, &params)?;
        result.normalize(&params.lang);
        result.validate()?;

        let cost_msats = calculate_transcription_cost_msats(pricing, result.duration_ms)?;
        let output_text = result.to_json_text(params.format);

        let document = TranscribeOutputDocument {
            service: SERVICE_TRANSCRIBE.to_owned(),
            input_sha256: input_sha256.clone(),
            language: result.language.clone(),
            duration_ms: result.duration_ms,
            format: params.format,
            text: output_text.clone(),
            segments: result.segments.clone(),
            cost_msats,
            pricing_unit: pricing.unit,
        };
        let document_json = document.to_json()?;
        let (output_sha256, _descriptor) = put_blob_verified(
            &self.blossom,
            document_json.as_bytes(),
            TRANSCRIBE_ARTIFACT_MIME_TYPE,
        )?;

        let processing_event = DvmFeedback::build_event(
            keys,
            &request.event_id,
            &request.client_pubkey,
            "processing",
            "",
        )?;
        let partial_content = result
            .segments
            .first()
            .map(|segment| segment.text.trim())
            .filter(|text| !text.is_empty())
            .map_or_else(
                || format!("partial: {} segments", result.segments.len()),
                str::to_owned,
            );
        let partial_event = DvmFeedback::build_event(
            keys,
            &request.event_id,
            &request.client_pubkey,
            "partial",
            &partial_content,
        )?;

        let tags = vec![
            vec!["e".to_owned(), request.event_id.clone()],
            vec!["p".to_owned(), request.client_pubkey.clone()],
            vec!["service".to_owned(), SERVICE_TRANSCRIBE.to_owned()],
            vec!["x".to_owned(), output_sha256.clone()],
            vec!["m".to_owned(), TRANSCRIBE_ARTIFACT_MIME_TYPE.to_owned()],
            vec![
                "amount".to_owned(),
                cost_msats.to_string(),
                "msats".to_owned(),
            ],
            vec![
                "pricing".to_owned(),
                format!("{}:{}", pricing.amount_msats, pricing.unit.as_str()),
            ],
        ];
        let result_event =
            NostrEvent::new_signed(keys, DvmKinds::GENERAL.result, tags, output_text.as_str())?;

        Ok(TranscribeOutcome {
            input_sha256,
            output_sha256,
            cost_msats,
            result,
            processing_event,
            partial_event,
            result_event,
        })
    }
}

#[cfg(all(test, feature = "nostr"))]
mod tests {
    use crate::nostr::blossom::{InMemoryBlossomStore, sha256_hex};
    use crate::nostr::discovery::NodeCapability;
    use crate::nostr::dvm::KIND_DVM_GENERAL_REQUEST;
    use crate::services::common::parse_service_result;

    use super::*;

    struct MockTranscribeEngine {
        result: TranscribeResult,
    }

    impl MockTranscribeEngine {
        fn new_fixed() -> Self {
            Self {
                result: TranscribeResult {
                    language: "th".to_owned(),
                    duration_ms: 12_500,
                    text: "สวัสดีครับ\nยินดีต้อนรับ".to_owned(),
                    segments: vec![
                        TranscribeSegment {
                            start_ms: 0,
                            end_ms: 6_250,
                            text: "สวัสดีครับ".to_owned(),
                        },
                        TranscribeSegment {
                            start_ms: 6_250,
                            end_ms: 12_500,
                            text: "ยินดีต้อนรับ".to_owned(),
                        },
                    ],
                },
            }
        }
    }

    impl TranscribeEngine for MockTranscribeEngine {
        fn transcribe(
            &self,
            audio_bytes: &[u8],
            _params: &TranscribeParams,
        ) -> NetResult<TranscribeResult> {
            if audio_bytes.is_empty() {
                return Err(NetError::Marketplace("empty audio input".into()));
            }
            Ok(self.result.clone())
        }
    }

    fn seeded_keys(provider_seed: u64, client_seed: u64) -> (NostrKeypair, NostrKeypair) {
        (
            NostrKeypair::generate_seeded(provider_seed),
            NostrKeypair::generate_seeded(client_seed),
        )
    }

    #[test]
    fn pricing_per_sec_rounds_up_and_matches_exact_integer_math() {
        let per_sec = ServicePricing {
            amount_msats: 2_000,
            unit: PricingUnit::PerSec,
        };
        assert_eq!(
            calculate_transcription_cost_msats(per_sec, 12_500).unwrap(),
            25_000
        );
        assert_eq!(calculate_transcription_cost_msats(per_sec, 0).unwrap(), 0);

        let one_msat = ServicePricing {
            amount_msats: 1,
            unit: PricingUnit::PerSec,
        };
        assert_eq!(calculate_transcription_cost_msats(one_msat, 1).unwrap(), 1);
        assert_eq!(
            calculate_transcription_cost_msats(per_sec, 60_000).unwrap(),
            120_000
        );

        let half_sat = ServicePricing {
            amount_msats: 500,
            unit: PricingUnit::PerSec,
        };
        assert_eq!(
            calculate_transcription_cost_msats(half_sat, 60_000).unwrap(),
            30_000
        );
        assert_eq!(calculate_transcription_cost_msats(half_sat, 1).unwrap(), 1);
    }

    #[test]
    fn pricing_per_request_free_and_rejects_unsupported_or_overflow() {
        let per_request = ServicePricing {
            amount_msats: 5_000,
            unit: PricingUnit::PerRequest,
        };
        assert_eq!(
            calculate_transcription_cost_msats(per_request, 0).unwrap(),
            5_000
        );
        assert_eq!(
            calculate_transcription_cost_msats(per_request, 123_456).unwrap(),
            5_000
        );
        assert_eq!(
            calculate_transcription_cost_msats(ServicePricing::free(), 60_000).unwrap(),
            0
        );

        assert!(
            calculate_transcription_cost_msats(
                ServicePricing {
                    amount_msats: 10,
                    unit: PricingUnit::Per1kTokens,
                },
                1_000,
            )
            .is_err()
        );
        assert!(
            calculate_transcription_cost_msats(
                ServicePricing {
                    amount_msats: 1,
                    unit: PricingUnit::Free,
                },
                1_000,
            )
            .is_err()
        );
        assert!(
            calculate_transcription_cost_msats(
                ServicePricing {
                    amount_msats: 0,
                    unit: PricingUnit::PerSec,
                },
                1_000,
            )
            .is_err()
        );

        let overflow = ServicePricing {
            amount_msats: u64::MAX,
            unit: PricingUnit::PerSec,
        };
        let err = calculate_transcription_cost_msats(overflow, u64::MAX).unwrap_err();
        assert!(err.to_string().contains("overflows"));
    }

    #[test]
    fn params_parse_defaults_and_validate_units() {
        let defaults = TranscribeParams::from_request_params(&BTreeMap::new()).unwrap();
        assert_eq!(defaults, TranscribeParams::default());
        assert_eq!(defaults.lang, "auto");
        assert_eq!(defaults.format, TranscribeFormat::Srt);
        assert_eq!(defaults.unit, None);

        let mut params = BTreeMap::new();
        params.insert("lang".to_owned(), "th".to_owned());
        params.insert("format".to_owned(), "json".to_owned());
        params.insert("unit".to_owned(), "per_sec".to_owned());
        let parsed = TranscribeParams::from_request_params(&params).unwrap();
        assert_eq!(parsed.lang, "th");
        assert_eq!(parsed.format, TranscribeFormat::Json);
        assert_eq!(parsed.unit, Some(PricingUnit::PerSec));

        let advertised = ServicePricing {
            amount_msats: 2_000,
            unit: PricingUnit::PerSec,
        };
        assert!(parsed.validate_for_pricing(advertised).is_ok());

        let mismatched = TranscribeParams {
            unit: Some(PricingUnit::PerRequest),
            ..TranscribeParams::default()
        };
        assert!(mismatched.validate_for_pricing(advertised).is_err());

        let mut bad_unit = BTreeMap::new();
        bad_unit.insert("unit".to_owned(), "per_1k_tokens".to_owned());
        assert!(TranscribeParams::from_request_params(&bad_unit).is_err());

        let mut bad_format = BTreeMap::new();
        bad_format.insert("format".to_owned(), "vtt".to_owned());
        assert!(TranscribeParams::from_request_params(&bad_format).is_err());
    }

    #[test]
    fn srt_and_json_rendering_helpers_are_contract_accurate() {
        assert_eq!(format_srt_timestamp(0), "00:00:00,000");
        assert_eq!(format_srt_timestamp(3_661_001), "01:01:01,001");

        let result = MockTranscribeEngine::new_fixed().result;
        assert_eq!(
            result.to_srt(),
            "1\n00:00:00,000 --> 00:00:06,250\nสวัสดีครับ\n\n2\n00:00:06,250 --> 00:00:12,500\nยินดีต้อนรับ\n\n"
        );
        assert_eq!(result.to_json_text(TranscribeFormat::Txt), result.text);
        let json = result.to_json_text(TranscribeFormat::Json);
        let parsed: TranscribeResult = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, result);
    }

    #[test]
    fn advertisement_defaults_and_builder_overrides() {
        let store = InMemoryBlossomStore::new("https://blossom.example");
        let keys = NostrKeypair::generate_seeded(801);
        let worker = TranscribeWorker::new(store.clone(), MockTranscribeEngine::new_fixed());
        assert_eq!(worker.advertisement().service, SERVICE_TRANSCRIBE);
        assert_eq!(worker.advertisement().mode, ServiceMode::Paid);
        assert_eq!(worker.advertisement().pricing.unit, PricingUnit::PerSec);
        assert_eq!(worker.advertisement().pricing.amount_msats, 2_000);

        let event = worker.advertise_event(&keys).unwrap();
        assert_eq!(event.kind, crate::nostr::discovery::KIND_NODE_CAPABILITY);
        let capability = NodeCapability::from_event(&event).unwrap();
        assert!(
            capability
                .service_types
                .contains(&SERVICE_TRANSCRIBE.to_owned())
        );
        assert_eq!(capability.mode, ServiceMode::Paid);
        assert_eq!(capability.pricing.unit, PricingUnit::PerSec);
        assert_eq!(capability.pricing.amount_msats, 2_000);
        assert_eq!(capability.hardware_class, "cpu-x86");
        assert_eq!(capability.node_pubkey, keys.pubkey_hex());
        assert!(
            event
                .tags
                .iter()
                .any(|tag| tag == &vec!["pricing".to_owned(), "2000:per_sec".to_owned()])
        );

        let free = TranscribeWorker::new(store.clone(), MockTranscribeEngine::new_fixed())
            .with_mode(ServiceMode::Free)
            .with_pricing(ServicePricing::free())
            .with_hardware_class("rpi5-8gb");
        let free_event = free.advertise_event(&keys).unwrap();
        let free_cap = NodeCapability::from_event(&free_event).unwrap();
        assert_eq!(free_cap.pricing, ServicePricing::free());
        assert_eq!(free_cap.hardware_class, "rpi5-8gb");

        let invalid_free = TranscribeWorker::new(store.clone(), MockTranscribeEngine::new_fixed())
            .with_mode(ServiceMode::Free);
        assert!(invalid_free.advertise_event(&keys).is_err());

        let unsupported = TranscribeWorker::new(store, MockTranscribeEngine::new_fixed())
            .with_pricing(ServicePricing::per_1k_tokens(100));
        assert!(unsupported.advertise_event(&keys).is_err());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn end_to_end_transcribe_flow_prices_partials_and_artifact() {
        let store = InMemoryBlossomStore::new("https://blossom.example");
        let (provider_keys, client_keys) = seeded_keys(811, 812);
        let audio = b"RIFF....WAVEfake-laothai-audio";
        let (audio_sha, _desc) = put_blob_verified(&store, audio, "audio/wav").unwrap();

        let worker = TranscribeWorker::new(store.clone(), MockTranscribeEngine::new_fixed());
        let params = TranscribeParams {
            lang: "th".to_owned(),
            format: TranscribeFormat::Srt,
            unit: Some(PricingUnit::PerSec),
        };
        let request_event = worker
            .build_request_event(
                &client_keys,
                &audio_sha,
                &params,
                30_000,
                Some(&provider_keys.pubkey_hex()),
            )
            .unwrap();
        assert_eq!(request_event.kind, KIND_DVM_GENERAL_REQUEST);
        assert_eq!(request_event.first_tag_value("x"), Some(audio_sha.as_str()));
        assert_eq!(request_event.first_tag_value("service"), Some("transcribe"));
        assert!(
            request_event
                .tags
                .iter()
                .any(|tag| tag == &vec!["param".to_owned(), "lang".to_owned(), "th".to_owned()])
        );
        assert!(
            request_event
                .tags
                .iter()
                .any(|tag| tag == &vec!["param".to_owned(), "format".to_owned(), "srt".to_owned()])
        );
        assert!(
            request_event.tags.iter().any(
                |tag| tag == &vec!["param".to_owned(), "unit".to_owned(), "per_sec".to_owned()]
            )
        );

        let outcome = worker.handle_event(&provider_keys, &request_event).unwrap();
        assert_eq!(outcome.input_sha256, audio_sha);
        assert_eq!(outcome.cost_msats, 25_000);
        assert_eq!(outcome.result.language, "th");
        assert_eq!(outcome.result.duration_ms, 12_500);

        // kind 7000 progress feedback events.
        assert_eq!(outcome.processing_event.kind, 7_000);
        assert_eq!(
            outcome.processing_event.first_tag_value("status"),
            Some("processing")
        );
        assert_eq!(
            outcome.processing_event.first_tag_value("e"),
            Some(request_event.id.as_str())
        );
        assert_eq!(
            outcome.processing_event.first_tag_value("p"),
            Some(client_keys.pubkey_hex().as_str())
        );
        assert!(outcome.processing_event.verify().unwrap());
        assert_eq!(outcome.partial_event.kind, 7_000);
        assert_eq!(
            outcome.partial_event.first_tag_value("status"),
            Some("partial")
        );
        assert_eq!(outcome.partial_event.content, "สวัสดีครับ");
        assert!(outcome.partial_event.verify().unwrap());

        // kind 6000 result event tags, pricing, and content.
        let result_event = &outcome.result_event;
        assert_eq!(result_event.kind, 6_000);
        assert!(result_event.verify().unwrap());
        assert_eq!(result_event.first_tag_value("service"), Some("transcribe"));
        assert_eq!(
            result_event.first_tag_value("x"),
            Some(outcome.output_sha256.as_str())
        );
        assert_eq!(result_event.first_tag_value("m"), Some("application/json"));
        assert_eq!(result_event.first_tag_value("amount"), Some("25000"));
        assert!(
            result_event.tags.iter().any(
                |tag| tag == &vec!["amount".to_owned(), "25000".to_owned(), "msats".to_owned()]
            )
        );
        assert!(
            result_event
                .tags
                .iter()
                .any(|tag| tag == &vec!["pricing".to_owned(), "2000:per_sec".to_owned()])
        );

        let parsed = parse_service_result(result_event, Some(SERVICE_TRANSCRIBE)).unwrap();
        assert_eq!(parsed.request_id, request_event.id);
        assert_eq!(parsed.provider_pubkey, provider_keys.pubkey_hex());
        assert_eq!(
            parsed.output_sha256.as_deref(),
            Some(outcome.output_sha256.as_str())
        );
        assert_eq!(parsed.mime_type.as_deref(), Some("application/json"));
        assert_eq!(parsed.output_text, result_event.content);

        // Blossom JSON artifact integrity and fields.
        let artifact_bytes = store.get_blob(&outcome.output_sha256).unwrap();
        assert_eq!(sha256_hex(&artifact_bytes), outcome.output_sha256);
        let artifact: TranscribeOutputDocument = serde_json::from_slice(&artifact_bytes).unwrap();
        assert_eq!(artifact.service, "transcribe");
        assert_eq!(artifact.input_sha256, audio_sha);
        assert_eq!(artifact.language, "th");
        assert_eq!(artifact.duration_ms, 12_500);
        assert_eq!(artifact.format, TranscribeFormat::Srt);
        assert_eq!(artifact.cost_msats, 25_000);
        assert_eq!(artifact.pricing_unit, PricingUnit::PerSec);
        assert_eq!(artifact.segments.len(), 2);
        assert_eq!(artifact.text, result_event.content);
        assert_eq!(
            artifact.text,
            "1\n00:00:00,000 --> 00:00:06,250\nสวัสดีครับ\n\n2\n00:00:06,250 --> 00:00:12,500\nยินดีต้อนรับ\n\n"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn handle_event_rejects_bad_requests_mismatched_unit_and_corrupt_blobs() {
        let store = InMemoryBlossomStore::new("https://blossom.example");
        let (provider_keys, client_keys) = seeded_keys(821, 822);
        let audio = b"audio-payload";
        let (audio_sha, _desc) = put_blob_verified(&store, audio, "audio/wav").unwrap();
        let worker = TranscribeWorker::new(store.clone(), MockTranscribeEngine::new_fixed());
        let params = TranscribeParams::default();

        // Wrong service.
        let wrong_service = build_service_request_event(
            &client_keys,
            "ocr",
            "payload",
            Some(&audio_sha),
            &params.to_request_params(),
            0,
            false,
            Some(&provider_keys.pubkey_hex()),
        )
        .unwrap();
        let err = worker
            .handle_event(&provider_keys, &wrong_service)
            .unwrap_err();
        assert!(err.to_string().contains("service worker serves"));

        // Missing input SHA-256.
        let missing_sha = build_service_request_event(
            &client_keys,
            SERVICE_TRANSCRIBE,
            "payload",
            None,
            &params.to_request_params(),
            0,
            false,
            Some(&provider_keys.pubkey_hex()),
        )
        .unwrap();
        let err = worker
            .handle_event(&provider_keys, &missing_sha)
            .unwrap_err();
        assert!(err.to_string().contains("missing Blossom input SHA-256"));

        // Per-1k-token request unit.
        let mut per1k_params = BTreeMap::new();
        per1k_params.insert("unit".to_owned(), "per_1k_tokens".to_owned());
        let per1k = build_service_request_event(
            &client_keys,
            SERVICE_TRANSCRIBE,
            "payload",
            Some(&audio_sha),
            &per1k_params,
            0,
            false,
            Some(&provider_keys.pubkey_hex()),
        )
        .unwrap();
        let err = worker.handle_event(&provider_keys, &per1k).unwrap_err();
        assert!(err.to_string().contains("per_1k_tokens"));

        // Unit mismatch against advertised per_sec pricing.
        let mut mismatch_params = BTreeMap::new();
        mismatch_params.insert("unit".to_owned(), "per_request".to_owned());
        let mismatch = build_service_request_event(
            &client_keys,
            SERVICE_TRANSCRIBE,
            "payload",
            Some(&audio_sha),
            &mismatch_params,
            0,
            false,
            Some(&provider_keys.pubkey_hex()),
        )
        .unwrap();
        let err = worker.handle_event(&provider_keys, &mismatch).unwrap_err();
        assert!(
            err.to_string()
                .contains("does not match advertised pricing unit")
        );

        // Corrupt Blossom blob fails integrity verification before transcription.
        store.corrupt_blob_for_test(&audio_sha);
        let corrupt = build_service_request_event(
            &client_keys,
            SERVICE_TRANSCRIBE,
            "payload",
            Some(&audio_sha),
            &params.to_request_params(),
            0,
            false,
            Some(&provider_keys.pubkey_hex()),
        )
        .unwrap();
        let err = worker.handle_event(&provider_keys, &corrupt).unwrap_err();
        assert!(err.to_string().contains("integrity mismatch"));
    }

    #[test]
    fn handle_event_supports_per_request_and_json_txt_outputs() {
        let store = InMemoryBlossomStore::new("https://blossom.example");
        let (provider_keys, client_keys) = seeded_keys(831, 832);
        let (audio_sha, _desc) = put_blob_verified(&store, b"audio", "audio/wav").unwrap();
        let worker = TranscribeWorker::new(store.clone(), MockTranscribeEngine::new_fixed())
            .with_pricing(ServicePricing {
                amount_msats: 5_000,
                unit: PricingUnit::PerRequest,
            });

        for format in [TranscribeFormat::Txt, TranscribeFormat::Json] {
            let params = TranscribeParams {
                lang: "th".to_owned(),
                format,
                unit: Some(PricingUnit::PerRequest),
            };
            let request = worker
                .build_request_event(&client_keys, &audio_sha, &params, 5_000, None)
                .unwrap();
            let outcome = worker.handle_event(&provider_keys, &request).unwrap();
            assert_eq!(outcome.cost_msats, 5_000);
            let bytes = store.get_blob(&outcome.output_sha256).unwrap();
            let artifact: TranscribeOutputDocument = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(artifact.format, format);
            assert_eq!(artifact.pricing_unit, PricingUnit::PerRequest);
            match format {
                TranscribeFormat::Txt => {
                    assert_eq!(artifact.text, "สวัสดีครับ\nยินดีต้อนรับ");
                }
                TranscribeFormat::Json => {
                    let parsed: TranscribeResult = serde_json::from_str(&artifact.text).unwrap();
                    assert_eq!(parsed.duration_ms, 12_500);
                }
                TranscribeFormat::Srt => {}
            }
        }
    }
}
