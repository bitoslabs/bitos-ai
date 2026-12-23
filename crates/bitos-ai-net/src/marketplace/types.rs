//! Shared marketplace domain types for workers, jobs, scheduling, and settlements (T-11.2).

use std::fmt;

#[cfg(feature = "nostr")]
use serde::{Deserialize, Serialize};

use crate::error::{NetError, NetResult};

/// Well-known marketplace service identifiers (T-14.1).
pub const SERVICE_LLM_INFERENCE: &str = "llm-inference";
/// Image generation service identifier.
pub const SERVICE_IMAGE_GEN: &str = "image-gen";
/// IoT sensor telemetry service identifier.
pub const SERVICE_IOT_SENSOR: &str = "iot-sensor";
/// Data relay service identifier.
pub const SERVICE_DATA_RELAY: &str = "data-relay";
/// General compute service identifier.
pub const SERVICE_GENERAL_COMPUTE: &str = "general-compute";
/// Native text embeddings service identifier (T-16.1).
pub const SERVICE_EMBEDDING: &str = "embedding";
/// Native document transform / chunking swarm service identifier (T-16.2).
pub const SERVICE_FILE_TRANSFORM: &str = "file-transform";
/// Pluggable OCR sidecar service identifier (T-16.3).
pub const SERVICE_OCR: &str = "ocr";
/// Pluggable audio transcription sidecar service identifier (T-16.4).
pub const SERVICE_TRANSCRIBE: &str = "transcribe";
/// Sandboxed web scraping sidecar service identifier (T-16.5).
pub const SERVICE_SCRAPE: &str = "scrape";

/// Commercial mode advertised by a node or worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "nostr", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "nostr", serde(rename_all = "snake_case"))]
pub enum ServiceMode {
    /// Provider charges according to its pricing policy.
    #[default]
    Paid,
    /// Community contributor serving requests at zero cost.
    Free,
    /// Worker participates in a collaborative swarm pool.
    Pool,
}

impl ServiceMode {
    /// Stable lowercase wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Paid => "paid",
            Self::Free => "free",
            Self::Pool => "pool",
        }
    }

    /// Parse a wire label into a [`ServiceMode`].
    pub fn parse(raw: &str) -> NetResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "paid" => Ok(Self::Paid),
            "free" => Ok(Self::Free),
            "pool" => Ok(Self::Pool),
            other => Err(NetError::Marketplace(format!(
                "unknown service mode `{other}` (expected paid | free | pool)"
            ))),
        }
    }
}

/// Unit for advertised marketplace pricing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "nostr", derive(Serialize, Deserialize))]
pub enum PricingUnit {
    /// Millisatoshis per 1,000 billed tokens.
    #[cfg_attr(feature = "nostr", serde(rename = "per_1k_tokens"))]
    Per1kTokens,
    /// Millisatoshis per request.
    #[cfg_attr(feature = "nostr", serde(rename = "per_request"))]
    PerRequest,
    /// Millisatoshis per second of compute.
    #[cfg_attr(feature = "nostr", serde(rename = "per_sec"))]
    PerSec,
    /// Free service (`amount_msats` must be 0).
    #[default]
    #[cfg_attr(feature = "nostr", serde(rename = "free"))]
    Free,
}

impl PricingUnit {
    /// Stable lowercase wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Per1kTokens => "per_1k_tokens",
            Self::PerRequest => "per_request",
            Self::PerSec => "per_sec",
            Self::Free => "free",
        }
    }

    /// Parse a wire label into a [`PricingUnit`].
    pub fn parse(raw: &str) -> NetResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "per_1k_tokens" => Ok(Self::Per1kTokens),
            "per_request" => Ok(Self::PerRequest),
            "per_sec" => Ok(Self::PerSec),
            "free" => Ok(Self::Free),
            other => Err(NetError::Marketplace(format!(
                "unknown pricing unit `{other}` (expected per_1k_tokens | per_request | per_sec | free)"
            ))),
        }
    }
}

/// Advertised `(amount_msats, unit)` price for a service.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "nostr", derive(Serialize, Deserialize))]
pub struct ServicePricing {
    pub amount_msats: u64,
    #[cfg_attr(feature = "nostr", serde(default))]
    pub unit: PricingUnit,
}

impl ServicePricing {
    /// Zero-cost free pricing.
    #[must_use]
    pub const fn free() -> Self {
        Self {
            amount_msats: 0,
            unit: PricingUnit::Free,
        }
    }

    /// Price in millisatoshis per 1,000 tokens.
    #[must_use]
    pub const fn per_1k_tokens(amount_msats: u64) -> Self {
        Self {
            amount_msats,
            unit: PricingUnit::Per1kTokens,
        }
    }

    /// Validate consistency between amount and unit.
    pub fn validate(&self) -> NetResult<()> {
        match (self.unit, self.amount_msats) {
            (PricingUnit::Free, amount) if amount != 0 => Err(NetError::Marketplace(format!(
                "free pricing unit requires amount_msats = 0, got {amount}"
            ))),
            (PricingUnit::Per1kTokens | PricingUnit::PerRequest | PricingUnit::PerSec, 0) => {
                Err(NetError::Marketplace(format!(
                    "pricing unit `{}` requires amount_msats > 0",
                    self.unit.as_str()
                )))
            }
            _ => Ok(()),
        }
    }
}

/// Default service list for legacy LLM-only announcements.
#[must_use]
pub fn default_service_types() -> Vec<String> {
    vec![SERVICE_LLM_INFERENCE.to_owned()]
}

/// Infer a coarse hardware class from advertised VRAM/RAM when legacy records omit it.
fn infer_hardware_class(vram_mb: u64, ram_mb: u64) -> String {
    if vram_mb > 0 {
        "gpu-cuda".to_owned()
    } else if (16_384..32_768).contains(&ram_mb) {
        "rpi5-8gb".to_owned()
    } else {
        "cpu-x86".to_owned()
    }
}

/// Availability state advertised by a compute marketplace worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "nostr", derive(Serialize, Deserialize))]
pub enum WorkerStatus {
    Available,
    Busy,
    Paused,
    Offline,
    /// Automatically excluded after repeated invalid outputs or timeouts (T-14.5).
    Quarantined,
}

impl WorkerStatus {
    /// Stable lowercase wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Available => "available",
            Self::Busy => "busy",
            Self::Paused => "paused",
            Self::Offline => "offline",
            Self::Quarantined => "quarantined",
        }
    }

    /// Parse a wire label back into [`WorkerStatus`].
    pub fn parse(raw: &str) -> NetResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "available" => Ok(Self::Available),
            "busy" => Ok(Self::Busy),
            "paused" => Ok(Self::Paused),
            "offline" => Ok(Self::Offline),
            "quarantined" => Ok(Self::Quarantined),
            other => Err(NetError::Marketplace(format!(
                "unknown worker status `{other}`"
            ))),
        }
    }
}

/// Payment rail used for escrow locking and worker settlement.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "nostr", derive(Serialize, Deserialize))]
pub enum PaymentRail {
    /// NIP-57 Lightning Zaps / BOLT-11 invoices (millisatoshis).
    Lightning,
    /// NIP-60/61 Cashu Ecash Nutzaps (satoshis from a specific mint).
    Cashu { mint_url: String },
}

impl PaymentRail {
    /// Lightning payment rail.
    #[must_use]
    pub const fn lightning() -> Self {
        Self::Lightning
    }

    /// Cashu payment rail bound to a non-empty mint URL.
    pub fn cashu(mint_url: impl Into<String>) -> NetResult<Self> {
        let mint_url = mint_url.into();
        if mint_url.trim().is_empty() {
            return Err(NetError::Marketplace(
                "Cashu payment rail requires a non-empty mint_url".into(),
            ));
        }
        Ok(Self::Cashu { mint_url })
    }

    /// Validate rail-specific fields.
    pub fn validate(&self) -> NetResult<()> {
        match self {
            Self::Cashu { mint_url } if mint_url.trim().is_empty() => Err(NetError::Marketplace(
                "Cashu payment rail requires a non-empty mint_url".into(),
            )),
            Self::Lightning | Self::Cashu { .. } => Ok(()),
        }
    }

    /// Stable wire label (`"lightning"` or `"cashu:<mint_url>"`).
    #[must_use]
    pub fn label(&self) -> String {
        self.to_string()
    }

    /// Parse a stable wire label back into [`PaymentRail`].
    pub fn parse(raw: &str) -> NetResult<Self> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("lightning") {
            return Ok(Self::Lightning);
        }
        if let Some(mint_url) = trimmed.strip_prefix("cashu:") {
            return Self::cashu(mint_url.trim());
        }
        Err(NetError::Marketplace(format!(
            "unsupported payment rail `{raw}`"
        )))
    }
}

impl fmt::Display for PaymentRail {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lightning => f.write_str("lightning"),
            Self::Cashu { mint_url } => write!(f, "cashu:{mint_url}"),
        }
    }
}

/// Registered compute worker profile used for capability matching and scheduling.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "nostr", derive(Serialize, Deserialize))]
pub struct WorkerProfile {
    /// Stable worker identifier (typically the worker's Nostr hex pubkey or node ID).
    pub worker_id: String,
    /// Model presets/identifiers served by this worker.
    pub models: Vec<String>,
    /// Supported quantization formats (e.g., `"q8"`, `"q4"`, `"fp16"`).
    pub quantizations: Vec<String>,
    /// Available GPU VRAM in MiB (`0` for pure CPU workers).
    pub vram_mb: u64,
    /// Available system RAM in MiB.
    pub ram_mb: u64,
    /// Normalized startup compute benchmark score (`>= 0`, higher is faster).
    pub compute_score: f64,
    /// Rolling mean job latency in milliseconds (`>= 0`, lower is better).
    pub latency_ms: f64,
    /// Worker asking price per 1,000 tokens in millisatoshis.
    pub price_msats_per_1k_tokens: u64,
    /// Payment rails accepted by this worker.
    pub payment_rails: Vec<PaymentRail>,
    /// Current availability state.
    pub status: WorkerStatus,
    /// Last heartbeat/profile update timestamp in logical milliseconds.
    pub updated_at_ms: u64,
    /// Reliability/reputation score in basis points (`0..=10_000`).
    pub reliability_bps: u32,
    /// General service types (e.g. `llm-inference`, `iot-sensor`, `general-compute`).
    #[cfg_attr(feature = "nostr", serde(default = "default_service_types"))]
    pub service_types: Vec<String>,
    /// Commercial mode (`paid`, `free`, or `pool`).
    #[cfg_attr(feature = "nostr", serde(default))]
    pub mode: ServiceMode,
    /// Generalized `(amount_msats, unit)` price.
    #[cfg_attr(feature = "nostr", serde(default))]
    pub pricing: ServicePricing,
    /// Coarse hardware class (e.g. `esp32`, `rpi5-8gb`, `apple-m1`, `gpu-cuda`).
    #[cfg_attr(feature = "nostr", serde(default))]
    pub hardware_class: String,
}

impl WorkerProfile {
    /// Fill generalized fields for legacy records that only advertised LLM pricing.
    pub fn normalize_legacy(&mut self) {
        if self.service_types.is_empty() {
            self.service_types = default_service_types();
        }
        if self.hardware_class.trim().is_empty() {
            self.hardware_class = infer_hardware_class(self.vram_mb, self.ram_mb);
        }
        if self.pricing == ServicePricing::default() {
            if self.price_msats_per_1k_tokens > 0 {
                self.pricing = ServicePricing::per_1k_tokens(self.price_msats_per_1k_tokens);
            } else if self.mode == ServiceMode::Free {
                self.pricing = ServicePricing::free();
            }
        }
        if self.mode == ServiceMode::Free {
            self.pricing = ServicePricing::free();
        }
    }

    /// Validate profile fields before registration or publication.
    pub fn validate(&self) -> NetResult<()> {
        if self.worker_id.trim().is_empty() {
            return Err(NetError::Marketplace("worker_id must not be empty".into()));
        }
        if self.service_types.is_empty()
            || self
                .service_types
                .iter()
                .any(|service| service.trim().is_empty())
        {
            return Err(NetError::Marketplace(format!(
                "worker `{}` must advertise at least one non-empty service type",
                self.worker_id
            )));
        }
        let has_non_llm_service = self
            .service_types
            .iter()
            .any(|service| service != SERVICE_LLM_INFERENCE);
        if self.models.is_empty() && !has_non_llm_service {
            return Err(NetError::Marketplace(format!(
                "worker `{}` must advertise at least one non-empty model",
                self.worker_id
            )));
        }
        if self.models.iter().any(|m| m.trim().is_empty()) {
            return Err(NetError::Marketplace(format!(
                "worker `{}` has an empty model label",
                self.worker_id
            )));
        }
        if self.hardware_class.trim().is_empty() {
            return Err(NetError::Marketplace(format!(
                "worker `{}` must advertise a non-empty hardware_class",
                self.worker_id
            )));
        }
        self.pricing.validate()?;
        if self.mode == ServiceMode::Free && self.pricing != ServicePricing::free() {
            return Err(NetError::Marketplace(format!(
                "worker `{}` in free mode must advertise free pricing",
                self.worker_id
            )));
        }
        if self.quantizations.iter().any(|q| q.trim().is_empty()) {
            return Err(NetError::Marketplace(format!(
                "worker `{}` has an empty quantization label",
                self.worker_id
            )));
        }
        if !self.compute_score.is_finite() || self.compute_score < 0.0 {
            return Err(NetError::Marketplace(format!(
                "worker `{}` compute_score must be finite and >= 0, got {}",
                self.worker_id, self.compute_score
            )));
        }
        if !self.latency_ms.is_finite() || self.latency_ms < 0.0 {
            return Err(NetError::Marketplace(format!(
                "worker `{}` latency_ms must be finite and >= 0, got {}",
                self.worker_id, self.latency_ms
            )));
        }
        if self.payment_rails.is_empty() {
            return Err(NetError::Marketplace(format!(
                "worker `{}` must accept at least one payment rail",
                self.worker_id
            )));
        }
        for rail in &self.payment_rails {
            rail.validate()?;
        }
        if self.reliability_bps > 10_000 {
            return Err(NetError::Marketplace(format!(
                "worker `{}` reliability_bps must be <= 10_000, got {}",
                self.worker_id, self.reliability_bps
            )));
        }
        Ok(())
    }

    /// Returns `true` when this worker is currently accepting jobs.
    #[must_use]
    pub const fn is_available(&self) -> bool {
        matches!(self.status, WorkerStatus::Available)
    }

    /// Returns `true` when this worker accepts `rail`.
    #[must_use]
    pub fn accepts_rail(&self, rail: &PaymentRail) -> bool {
        self.payment_rails.iter().any(|r| r == rail)
    }

    /// Returns `true` when this worker satisfies the capability and SLA requirements.
    ///
    /// Availability (`status == Available`) and payment rail compatibility are checked
    /// separately by the registry/scheduler.
    #[must_use]
    pub fn matches(&self, requirements: &JobRequirements) -> bool {
        if !self.models.iter().any(|m| m == &requirements.model) {
            return false;
        }
        if let Some(quant) = &requirements.quantization
            && !self.quantizations.iter().any(|q| q == quant)
        {
            return false;
        }
        if self.vram_mb < requirements.min_vram_mb {
            return false;
        }
        if let Some(max_latency_ms) = requirements.max_latency_ms
            && self.latency_ms > max_latency_ms as f64
        {
            return false;
        }
        if let Some(max_price) = requirements.max_price_msats_per_1k_tokens
            && self.price_msats_per_1k_tokens > max_price
        {
            return false;
        }
        if let Some(min_score) = requirements.min_compute_score
            && self.compute_score < min_score
        {
            return false;
        }
        true
    }

    /// Estimate total job cost in millisatoshis for `tokens`, rounding up partial millisats.
    #[must_use]
    pub fn estimate_cost_msats(&self, tokens: TokenEstimate) -> u64 {
        let billable = tokens.billable_tokens() as u128;
        let price = u128::from(self.price_msats_per_1k_tokens);
        let cost = billable.saturating_mul(price).div_ceil(1_000);
        u64::try_from(cost).unwrap_or(u64::MAX)
    }
}

/// Inference token volume estimate used for price computation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "nostr", derive(Serialize, Deserialize))]
pub struct TokenEstimate {
    pub input_tokens: usize,
    pub max_output_tokens: usize,
}

impl TokenEstimate {
    /// Total billable tokens (`input_tokens + max_output_tokens`).
    #[must_use]
    pub fn billable_tokens(&self) -> usize {
        self.input_tokens.saturating_add(self.max_output_tokens)
    }

    /// Validate token volume.
    pub fn validate(&self) -> NetResult<()> {
        if self.max_output_tokens == 0 {
            return Err(NetError::Marketplace(
                "max_output_tokens must be > 0".into(),
            ));
        }
        if self.billable_tokens() == 0 {
            return Err(NetError::Marketplace(
                "job token estimate must be > 0".into(),
            ));
        }
        Ok(())
    }
}

/// Capability and SLA requirements for a marketplace inference job.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "nostr", derive(Serialize, Deserialize))]
pub struct JobRequirements {
    /// Required model identifier.
    pub model: String,
    /// Optional required quantization format (e.g., `"q8"`).
    pub quantization: Option<String>,
    /// Minimum required VRAM in MiB.
    pub min_vram_mb: u64,
    /// Optional maximum acceptable worker latency in milliseconds.
    pub max_latency_ms: Option<u64>,
    /// Optional maximum acceptable unit price per 1k tokens in millisatoshis.
    pub max_price_msats_per_1k_tokens: Option<u64>,
    /// Optional minimum compute benchmark score.
    pub min_compute_score: Option<f64>,
}

impl JobRequirements {
    /// Validate job requirements.
    pub fn validate(&self) -> NetResult<()> {
        if self.model.trim().is_empty() {
            return Err(NetError::Marketplace(
                "job requirements `model` must not be empty".into(),
            ));
        }
        if self
            .quantization
            .as_ref()
            .is_some_and(|q| q.trim().is_empty())
        {
            return Err(NetError::Marketplace(
                "job requirements quantization must not be empty".into(),
            ));
        }
        if let Some(max_latency) = self.max_latency_ms
            && max_latency == 0
        {
            return Err(NetError::Marketplace(
                "job requirements max_latency_ms must be > 0".into(),
            ));
        }
        if let Some(min_score) = self.min_compute_score
            && (!min_score.is_finite() || min_score < 0.0)
        {
            return Err(NetError::Marketplace(format!(
                "job requirements min_compute_score must be finite and >= 0, got {min_score}"
            )));
        }
        Ok(())
    }
}

/// A user-submitted compute job request with a hard budget cap.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "nostr", derive(Serialize, Deserialize))]
pub struct MarketplaceJobRequest {
    /// Unique job identifier.
    pub job_id: String,
    /// Requester identifier (typically requester Nostr hex pubkey).
    pub requester_id: String,
    /// Capability and SLA requirements.
    pub requirements: JobRequirements,
    /// Expected token volume used for pricing.
    pub tokens: TokenEstimate,
    /// Maximum total budget in millisatoshis.
    pub max_budget_msats: u64,
    /// Payment rail the requester will settle with.
    pub payment_rail: PaymentRail,
    /// Optional maximum queue wait time in milliseconds.
    pub max_wait_ms: Option<u64>,
    /// Request creation timestamp in logical milliseconds.
    pub created_at_ms: u64,
}

impl MarketplaceJobRequest {
    /// Validate request identifiers, requirements, tokens, budget, and payment rail.
    pub fn validate(&self) -> NetResult<()> {
        if self.job_id.trim().is_empty() {
            return Err(NetError::Marketplace("job_id must not be empty".into()));
        }
        if self.requester_id.trim().is_empty() {
            return Err(NetError::Marketplace(
                "requester_id must not be empty".into(),
            ));
        }
        self.requirements.validate()?;
        self.tokens.validate()?;
        if self.max_budget_msats == 0 {
            return Err(NetError::Marketplace("max_budget_msats must be > 0".into()));
        }
        self.payment_rail.validate()?;
        if self.max_wait_ms == Some(0) {
            return Err(NetError::Marketplace(
                "max_wait_ms must be > 0 when specified".into(),
            ));
        }
        Ok(())
    }
}

/// Escrow lifecycle state for a marketplace job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "nostr", derive(Serialize, Deserialize))]
pub enum EscrowState {
    /// Funds are locked from the requester and held pending job completion.
    Held,
    /// Job completed: funds released (with any remainder refunded).
    Released,
    /// Job cancelled/failed/timed out: full locked amount refunded to requester.
    Refunded,
}

/// Ledger entry tracking one job's escrowed funds.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "nostr", derive(Serialize, Deserialize))]
pub struct EscrowEntry {
    pub job_id: String,
    pub requester_id: String,
    pub worker_id: String,
    pub rail: PaymentRail,
    pub locked_msats: u64,
    pub settled_msats: u64,
    pub state: EscrowState,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    /// Settlement receipt reference (Zap receipt event ID, Cashu Nutzap event ID, or reason note).
    pub settlement_ref: Option<String>,
}

/// Settlement announcement linking a completed job to its payment proof.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "nostr", derive(Serialize, Deserialize))]
pub struct SettlementRecord {
    pub job_id: String,
    pub requester_id: String,
    pub worker_id: String,
    pub rail: PaymentRail,
    pub settled_msats: u64,
    /// Zap receipt / Cashu nutzap event ID or transaction reference.
    pub proof_reference: String,
    pub settled_at_ms: u64,
}
