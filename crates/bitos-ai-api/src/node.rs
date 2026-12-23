//! Node status DTOs and `GET /v1/node/status` handler (D-00.1).
//!
//! The response is strictly read-only and never contains secrets: no API keys,
//! no NIP-19 `nsec` private keys, and no wallet connection URIs.

use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock};
use std::time::Instant;

use axum::Json;
use axum::extract::State;
use bitos_ai_net::nostr::relay_pool::{RelayHealth, RelayStatus};
use bitos_ai_net::worker::runtime::WorkerRuntime;
use bitos_ai_net::worker::{WorkerGuardConfig, WorkerRuntimeStats, WorkerState};
use serde::{Deserialize, Serialize};

use crate::routes::AppState;

pub use crate::security::DASHBOARD_DEV_ORIGIN;

/// CPU and memory summary for the host serving the API.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareSummary {
    /// Target architecture reported by Rust (e.g. `aarch64`, `x86_64`).
    pub cpu_arch: String,
    /// Best-effort CPU brand string (`unknown` when unavailable).
    pub cpu_model: String,
    /// Physical core count when available, else logical parallelism.
    pub cores: usize,
    /// Total system RAM in MiB (0 when unavailable).
    pub ram_mb: u64,
    /// Sampled host CPU usage percentage (`0..=100`), absent until a baseline exists.
    #[serde(default)]
    pub cpu_percent: Option<u8>,
    /// Sampled used system RAM in MiB when available.
    #[serde(default)]
    pub used_ram_mb: Option<u64>,
    /// Hottest available thermal sensor in Celsius when the OS exposes one.
    #[serde(default)]
    pub temp_celsius: Option<u8>,
}

/// Snapshot of one resident model in the multi-model runtime.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeLoadedModelStatus {
    pub id: String,
    pub adapter: Option<String>,
    pub idle_secs: u64,
    pub age_secs: u64,
}

/// Loaded model and LRU cache summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeModelsStatus {
    pub default_model: String,
    pub loaded_count: usize,
    pub max_loaded_models: usize,
    pub keep_alive_secs: Option<u64>,
    pub loaded: Vec<NodeLoadedModelStatus>,
}

/// LRU eviction policy summary for the model runtime.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LruState {
    pub policy: String,
    pub enabled: bool,
    pub max_loaded_models: usize,
    pub keep_alive_secs: Option<u64>,
}

/// Lifecycle state of the volunteer idle-compute guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerIdleGuardState {
    /// No idle-guard runtime is attached to this server.
    #[default]
    Inactive,
    Active,
    Draining,
    Paused,
}

impl WorkerIdleGuardState {
    /// Stable lowercase label for API consumers.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Inactive => "inactive",
            Self::Active => "active",
            Self::Draining => "draining",
            Self::Paused => "paused",
        }
    }
}

/// Cumulative worker lifecycle counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerRuntimeStatsSnapshot {
    pub jobs_accepted: u64,
    pub jobs_completed: u64,
    pub jobs_failed: u64,
    pub jobs_rejected: u64,
    pub pauses: u64,
    pub resumes: u64,
}

impl From<WorkerRuntimeStats> for WorkerRuntimeStatsSnapshot {
    fn from(stats: WorkerRuntimeStats) -> Self {
        Self {
            jobs_accepted: stats.jobs_accepted,
            jobs_completed: stats.jobs_completed,
            jobs_failed: stats.jobs_failed,
            jobs_rejected: stats.jobs_rejected,
            pauses: stats.pauses,
            resumes: stats.resumes,
        }
    }
}

/// Configured idle-guard thresholds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerGuardConfigSnapshot {
    pub idle_only: bool,
    pub max_cpu_percent: u8,
    pub max_ram_mb: u64,
    pub max_vram_mb: u64,
    pub max_temp_celsius: u8,
    pub pause_on_battery: bool,
    pub min_user_idle_secs: u64,
}

impl From<&WorkerGuardConfig> for WorkerGuardConfigSnapshot {
    fn from(config: &WorkerGuardConfig) -> Self {
        Self {
            idle_only: config.idle_only,
            max_cpu_percent: config.max_cpu_percent,
            max_ram_mb: config.max_ram_mb,
            max_vram_mb: config.max_vram_mb,
            max_temp_celsius: config.max_temp_celsius,
            pause_on_battery: config.pause_on_battery,
            min_user_idle_secs: config.min_user_idle_secs,
        }
    }
}

/// Worker idle-guard state exposed by the node status endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerIdleGuardStatus {
    pub available: bool,
    pub state: WorkerIdleGuardState,
    pub accept_new_jobs: bool,
    pub in_flight_jobs: usize,
    pub stats: WorkerRuntimeStatsSnapshot,
    pub config: Option<WorkerGuardConfigSnapshot>,
}

impl Default for WorkerIdleGuardStatus {
    fn default() -> Self {
        Self {
            available: false,
            state: WorkerIdleGuardState::Inactive,
            accept_new_jobs: false,
            in_flight_jobs: 0,
            stats: WorkerRuntimeStatsSnapshot::default(),
            config: None,
        }
    }
}

impl WorkerIdleGuardStatus {
    /// Build a live snapshot from a [`WorkerRuntime`].
    #[must_use]
    pub fn from_runtime(runtime: &WorkerRuntime) -> Self {
        let state = match runtime.state() {
            WorkerState::Active => WorkerIdleGuardState::Active,
            WorkerState::Draining => WorkerIdleGuardState::Draining,
            WorkerState::Paused => WorkerIdleGuardState::Paused,
        };
        Self {
            available: true,
            state,
            accept_new_jobs: runtime.accept_new_jobs(),
            in_flight_jobs: runtime.in_flight_jobs(),
            stats: runtime.stats().into(),
            config: Some(runtime.config().into()),
        }
    }
}

/// Connection status of a single configured Nostr relay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelayConnectionStatus {
    Connected,
    Disconnected,
    Backoff,
}

/// Per-relay health record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelayStatusItem {
    pub url: String,
    pub status: RelayConnectionStatus,
    pub attempt: u32,
    pub consecutive_failures: u32,
    pub last_error: Option<String>,
}

impl RelayStatusItem {
    /// Convert a relay-pool health snapshot into its API DTO.
    #[must_use]
    pub fn from_health(health: &RelayHealth) -> Self {
        let (status, attempt) = match health.status {
            RelayStatus::Connected => (RelayConnectionStatus::Connected, 0),
            RelayStatus::Disconnected => (RelayConnectionStatus::Disconnected, 0),
            RelayStatus::Backoff { attempt } => (RelayConnectionStatus::Backoff, attempt),
        };
        Self {
            url: health.url.clone(),
            status,
            attempt,
            consecutive_failures: health.consecutive_failures,
            last_error: health.last_error.clone(),
        }
    }
}

/// Aggregate relay connectivity snapshot.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelaysStatus {
    pub total: usize,
    pub connected: usize,
    pub items: Vec<RelayStatusItem>,
}

impl RelaysStatus {
    /// Build an aggregate snapshot from per-relay items.
    #[must_use]
    pub fn from_items(items: Vec<RelayStatusItem>) -> Self {
        let total = items.len();
        let connected = items
            .iter()
            .filter(|item| item.status == RelayConnectionStatus::Connected)
            .count();
        Self {
            total,
            connected,
            items,
        }
    }
}

/// Runtime overrides for optional node subsystems (attached by the CLI or embedders).
#[derive(Debug, Clone, Default)]
pub struct NodeStatusSnapshot {
    /// Public NIP-19 `npub` of the node; non-`npub1` values are dropped.
    pub npub: Option<String>,
    /// Idle-guard snapshot; `None` reports an inactive guard.
    pub worker: Option<WorkerIdleGuardStatus>,
    /// Relay pool connectivity snapshots.
    pub relays: Vec<RelayStatusItem>,
}

/// Capability label advertised when the active service supports embeddings.
pub const CAPABILITY_EMBEDDING: &str = "embedding";

/// Typed response for `GET /v1/node/status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeStatusResponse {
    pub status: String,
    pub service: String,
    pub version: String,
    pub readiness: String,
    pub hardware: HardwareSummary,
    pub models: NodeModelsStatus,
    pub lru: LruState,
    pub worker: WorkerIdleGuardStatus,
    pub relays: RelaysStatus,
    pub npub: Option<String>,
    /// Active service capabilities (for example `embedding` when `/v1/embeddings` is backed).
    #[serde(default)]
    pub capabilities: Vec<String>,
}

/// Cloneable handle for updating optional node status subsystems at runtime.
#[derive(Debug, Clone)]
pub struct NodeStatusHandle {
    inner: Arc<RwLock<NodeStatusSnapshot>>,
}

impl NodeStatusHandle {
    pub(crate) fn new(inner: Arc<RwLock<NodeStatusSnapshot>>) -> Self {
        Self { inner }
    }

    /// Replace the public `npub`. Only valid `npub1...` values are retained.
    pub fn set_npub(&self, npub: Option<&str>) {
        let sanitized = npub.and_then(sanitize_public_npub);
        let mut guard = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        guard.npub = sanitized;
    }

    /// Attach or clear the worker idle-guard snapshot.
    pub fn set_worker_idle_guard(&self, worker: Option<WorkerIdleGuardStatus>) {
        let mut guard = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        guard.worker = worker;
    }

    /// Replace the relay connectivity snapshot.
    pub fn set_relays(&self, relays: Vec<RelayStatusItem>) {
        let mut guard = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        guard.relays = relays;
    }

    /// Borrow a consistent clone of the current overrides.
    #[must_use]
    pub fn snapshot(&self) -> NodeStatusSnapshot {
        self.inner
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

/// Keep only well-formed public `npub1...` identifiers; reject `nsec` or arbitrary text.
#[must_use]
pub fn sanitize_public_npub(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.len() < 12
        || !trimmed.starts_with("npub1")
        || trimmed.to_ascii_lowercase().contains("nsec")
        || !trimmed.chars().all(|ch| ch.is_ascii_alphanumeric())
    {
        return None;
    }
    Some(trimmed.to_owned())
}

struct HardwareSampler {
    system: sysinfo::System,
    components: sysinfo::Components,
    last_cpu_refresh: Instant,
    cpu_percent: Option<u8>,
}

fn hardware_sampler() -> &'static Mutex<HardwareSampler> {
    static SAMPLER: OnceLock<Mutex<HardwareSampler>> = OnceLock::new();
    SAMPLER.get_or_init(|| {
        let system = sysinfo::System::new_all();
        let components = sysinfo::Components::new_with_refreshed_list();
        Mutex::new(HardwareSampler {
            system,
            components,
            last_cpu_refresh: Instant::now(),
            cpu_percent: None,
        })
    })
}

/// Sample host hardware summary. Static fields (arch/model/cores/total RAM) are read from
/// OS sysinfo; CPU usage needs two samples spaced by `MINIMUM_CPU_UPDATE_INTERVAL`, so the
/// first call returns `cpu_percent: None` rather than blocking the async handler with a sleep.
fn hardware_summary() -> HardwareSummary {
    let mut sampler = hardware_sampler()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    sampler.system.refresh_memory();
    let now = Instant::now();
    if now.duration_since(sampler.last_cpu_refresh) >= sysinfo::MINIMUM_CPU_UPDATE_INTERVAL {
        sampler.system.refresh_cpu_usage();
        sampler.last_cpu_refresh = now;
        let usage = sampler.system.global_cpu_usage();
        if usage.is_finite() {
            sampler.cpu_percent = Some(usage.clamp(0.0, 100.0).round() as u8);
        }
    }
    if !sampler.components.is_empty() {
        sampler.components.refresh(false);
    }
    let temp_celsius = sampler
        .components
        .iter()
        .filter_map(sysinfo::Component::temperature)
        .filter(|temp| temp.is_finite() && *temp > 0.0 && *temp < 150.0)
        .fold(None::<f32>, |max, temp| match max {
            Some(current) if current >= temp => Some(current),
            _ => Some(temp),
        })
        .map(|temp| temp.round().clamp(0.0, 150.0) as u8);
    let cores = sampler
        .system
        .physical_core_count()
        .filter(|count| *count > 0)
        .or_else(|| {
            std::thread::available_parallelism()
                .ok()
                .map(std::num::NonZeroUsize::get)
        })
        .unwrap_or(0);
    let cpu_model = sampler
        .system
        .cpus()
        .first()
        .map(|cpu| cpu.brand().trim().to_owned())
        .filter(|brand| !brand.is_empty())
        .unwrap_or_else(|| "unknown".to_owned());
    let total_memory = sampler.system.total_memory();
    let used_memory = sampler.system.used_memory();
    HardwareSummary {
        cpu_arch: std::env::consts::ARCH.to_owned(),
        cpu_model,
        cores,
        ram_mb: total_memory / (1024 * 1024),
        cpu_percent: sampler.cpu_percent,
        used_ram_mb: Some(used_memory / (1024 * 1024)),
        temp_celsius,
    }
}

fn models_and_lru(state: &AppState) -> (NodeModelsStatus, LruState) {
    if let Some(runtime) = &state.runtime {
        let status = runtime.status();
        let loaded = status
            .loaded
            .into_iter()
            .map(|model| NodeLoadedModelStatus {
                id: model.id,
                adapter: model.adapter,
                idle_secs: model.idle_secs,
                age_secs: model.age_secs,
            })
            .collect::<Vec<_>>();
        let models = NodeModelsStatus {
            default_model: status.default_model,
            loaded_count: loaded.len(),
            max_loaded_models: status.max_loaded_models,
            keep_alive_secs: status.keep_alive_secs,
            loaded,
        };
        let lru = LruState {
            policy: "lru".to_owned(),
            enabled: true,
            max_loaded_models: status.max_loaded_models,
            keep_alive_secs: status.keep_alive_secs,
        };
        return (models, lru);
    }

    let default_model = state.default_model_id().to_owned();
    let loaded = if default_model.is_empty() {
        Vec::new()
    } else {
        vec![NodeLoadedModelStatus {
            id: default_model.clone(),
            adapter: None,
            idle_secs: 0,
            age_secs: 0,
        }]
    };
    let models = NodeModelsStatus {
        default_model,
        loaded_count: loaded.len(),
        max_loaded_models: 1,
        keep_alive_secs: None,
        loaded,
    };
    let lru = LruState {
        policy: "lru".to_owned(),
        enabled: false,
        max_loaded_models: 1,
        keep_alive_secs: None,
    };
    (models, lru)
}

fn active_service_supports_embeddings(state: &AppState) -> bool {
    if let Some(runtime) = &state.runtime {
        return runtime.default_supports_embeddings();
    }
    state
        .inference
        .as_deref()
        .is_some_and(crate::service::InferenceService::supports_embeddings)
}

fn active_capabilities(state: &AppState) -> Vec<String> {
    let mut capabilities = Vec::new();
    if active_service_supports_embeddings(state) {
        capabilities.push(CAPABILITY_EMBEDDING.to_owned());
    }
    capabilities
}

/// Build the full node status response from shared application state.
#[must_use]
pub(crate) fn build_node_status(state: &AppState) -> NodeStatusResponse {
    let snapshot = state.node_status_snapshot();
    let (models, lru) = models_and_lru(state);
    let relays = RelaysStatus::from_items(snapshot.relays);
    let npub = snapshot.npub.as_deref().and_then(sanitize_public_npub);
    let readiness = state.readiness.get();
    NodeStatusResponse {
        status: if readiness == crate::readiness::Readiness::Ready {
            "ok".to_owned()
        } else {
            readiness.label().to_owned()
        },
        service: "bitos-ai".to_owned(),
        version: env!("CARGO_PKG_VERSION").to_owned(),
        readiness: readiness.label().to_owned(),
        hardware: hardware_summary(),
        models,
        lru,
        worker: snapshot.worker.unwrap_or_default(),
        relays,
        npub,
        capabilities: active_capabilities(state),
    }
}

/// `GET /v1/node/status` — typed hardware, model runtime, worker, relay, and identity summary.
pub(crate) async fn node_status_handler(State(state): State<AppState>) -> Json<NodeStatusResponse> {
    Json(build_node_status(&state))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::Router;
    use axum::body::Body;
    use axum::http::{Method, Request, StatusCode};
    use bitos_ai_model::{ModelConfig, TransformerLM};
    use bitos_ai_tokenizer::{ByteLevelTokenizer, Tokenizer};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    use bitos_ai_infer::{GenerationOutput, SamplingConfig, TokenStream};

    use super::*;
    use crate::error::{ApiError, ApiResult};
    use crate::metrics::Metrics;
    use crate::routes::{build_router, build_router_with_security};
    use crate::runtime::{ModelLoader, ModelRuntime};
    use crate::security::SecurityConfig;
    use crate::service::{InferenceService, LocalInferenceService, ServiceChatMessage};

    struct CapabilityService {
        id: &'static str,
        embeddings: bool,
    }

    impl InferenceService for CapabilityService {
        fn model_id(&self) -> &str {
            self.id
        }

        fn supports_embeddings(&self) -> bool {
            self.embeddings
        }

        fn complete(&self, _prompt: &str, _config: &SamplingConfig) -> ApiResult<GenerationOutput> {
            Err(ApiError::BadRequest("stub".into()))
        }

        fn chat_complete(
            &self,
            _messages: &[ServiceChatMessage],
            _config: &SamplingConfig,
        ) -> ApiResult<GenerationOutput> {
            Err(ApiError::BadRequest("stub".into()))
        }

        fn chat_stream(
            &self,
            _messages: &[ServiceChatMessage],
            _config: &SamplingConfig,
        ) -> ApiResult<TokenStream> {
            Err(ApiError::BadRequest("stub".into()))
        }

        fn complete_stream(
            &self,
            _prompt: &str,
            _config: &SamplingConfig,
        ) -> ApiResult<TokenStream> {
            Err(ApiError::BadRequest("stub".into()))
        }
    }

    struct UnusedLoader;

    impl ModelLoader for UnusedLoader {
        fn load_model(
            &self,
            model_id: &str,
            _lora_adapter: Option<&std::path::Path>,
        ) -> ApiResult<Arc<dyn InferenceService>> {
            Err(ApiError::ModelNotFound(model_id.to_owned()))
        }
    }

    fn test_state() -> AppState {
        let tok = Arc::new(ByteLevelTokenizer::new());
        let cfg = ModelConfig {
            vocab_size: tok.vocab_size(),
            d_model: 32,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        let model = Arc::new(TransformerLM::new(cfg, 42).unwrap());
        let svc: Arc<dyn InferenceService> =
            Arc::new(LocalInferenceService::new("bitos-nano-test", model, tok));
        AppState::new(svc)
    }

    async fn read_body(response: axum::response::Response) -> String {
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    #[test]
    fn hardware_summary_exposes_optional_live_usage_fields() {
        let first = hardware_summary();
        assert!(first.used_ram_mb.is_some());
        assert!(first.cores > 0);
        assert!(first.cpu_percent.is_none_or(|cpu| cpu <= 100));
        std::thread::sleep(sysinfo::MINIMUM_CPU_UPDATE_INTERVAL);
        let second = hardware_summary();
        assert!(second.cpu_percent.is_some_and(|cpu| cpu <= 100));
        assert!(second.temp_celsius.is_none_or(|temp| temp <= 150));
    }

    #[tokio::test]
    async fn node_status_returns_typed_defaults_without_optional_subsystems() {
        let app: Router = build_router(test_state());
        let response = app
            .oneshot(Request::get("/v1/node/status").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = read_body(response).await;
        let status: NodeStatusResponse = serde_json::from_str(&body).unwrap();
        assert_eq!(status.status, "ok");
        assert_eq!(status.service, "bitos-ai");
        assert_eq!(status.hardware.cpu_arch, std::env::consts::ARCH);
        assert_ne!(status.hardware.cpu_model, "");
        assert_eq!(status.models.default_model, "bitos-nano-test");
        assert_eq!(status.models.loaded_count, 1);
        assert_eq!(status.lru.policy, "lru");
        assert!(!status.lru.enabled);
        assert!(!status.worker.available);
        assert_eq!(status.worker.state, WorkerIdleGuardState::Inactive);
        assert_eq!(status.relays.total, 0);
        assert_eq!(status.relays.connected, 0);
        assert_eq!(status.npub, None);
        assert_eq!(status.capabilities, vec![CAPABILITY_EMBEDDING.to_owned()]);
    }

    #[tokio::test]
    async fn node_status_capabilities_track_embedding_support() {
        for (embeddings, expected) in [
            (true, vec![CAPABILITY_EMBEDDING.to_owned()]),
            (false, vec![]),
        ] {
            let svc: Arc<dyn InferenceService> = Arc::new(CapabilityService {
                id: "capability-test",
                embeddings,
            });
            let app = build_router(AppState::new(svc));
            let response = app
                .oneshot(Request::get("/v1/node/status").body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let status: NodeStatusResponse =
                serde_json::from_str(&read_body(response).await).unwrap();
            assert_eq!(status.capabilities, expected);
        }
    }

    #[tokio::test]
    async fn node_status_capabilities_follow_the_resident_runtime_default() {
        let startup_svc: Arc<dyn InferenceService> = Arc::new(CapabilityService {
            id: "startup",
            embeddings: true,
        });
        let runtime_default: Arc<dyn InferenceService> = Arc::new(CapabilityService {
            id: "runtime-default",
            embeddings: false,
        });
        let runtime = Arc::new(ModelRuntime::new(
            "runtime-default",
            runtime_default,
            Arc::new(UnusedLoader),
            1,
            None,
            Metrics::new(),
        ));
        let app = build_router(AppState::new(startup_svc).with_model_runtime(runtime));
        let response = app
            .oneshot(Request::get("/v1/node/status").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let status: NodeStatusResponse = serde_json::from_str(&read_body(response).await).unwrap();
        assert_eq!(status.capabilities, Vec::<String>::new());
    }

    #[tokio::test]
    async fn node_status_is_401_without_auth_and_never_leaks_secrets() {
        let npub = "npub1qyqszqczqczqczqczqczqczqczqczqczqczqczqczqczqczqczq";
        let runtime = WorkerRuntime::new(WorkerGuardConfig::default()).unwrap();
        let worker = WorkerIdleGuardStatus::from_runtime(&runtime);
        assert!(worker.available);
        assert_eq!(worker.state, WorkerIdleGuardState::Active);
        assert!(worker.config.is_some());

        let state = test_state().with_node_status(NodeStatusSnapshot {
            npub: Some(npub.to_owned()),
            worker: Some(worker),
            relays: vec![RelayStatusItem {
                url: "wss://relay.example".to_owned(),
                status: RelayConnectionStatus::Connected,
                attempt: 0,
                consecutive_failures: 0,
                last_error: None,
            }],
        });
        let security = SecurityConfig {
            admin_api_keys: vec!["super-secret-admin-key".to_owned()],
            ..SecurityConfig::default()
        };
        let app = build_router_with_security(state, security);

        // Missing credentials -> 401 when auth is configured.
        let unauth = app
            .clone()
            .oneshot(Request::get("/v1/node/status").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        let authorized = app
            .oneshot(
                Request::get("/v1/node/status")
                    .header("authorization", "Bearer super-secret-admin-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(authorized.status(), StatusCode::OK);
        let body = read_body(authorized).await;
        let status: NodeStatusResponse = serde_json::from_str(&body).unwrap();
        assert_eq!(status.npub.as_deref(), Some(npub));
        assert_eq!(status.relays.connected, 1);
        assert_eq!(status.worker.state, WorkerIdleGuardState::Active);
        assert!(!body.contains("super-secret-admin-key"));
        assert!(!body.contains("nsec1"));
        assert!(!body.contains("\"nsec\""));
        assert!(!body.contains("Authorization"));
    }

    #[test]
    fn npub_sanitizer_drops_private_keys_and_non_npub_values() {
        assert_eq!(
            sanitize_public_npub(" npub1abc123def456 "),
            Some("npub1abc123def456".to_owned())
        );
        assert_eq!(sanitize_public_npub("nsec1abc123def456"), None);
        assert_eq!(sanitize_public_npub("https://example.com"), None);
        assert_eq!(sanitize_public_npub("npub1"), None);
    }

    #[tokio::test]
    async fn node_status_handle_updates_runtime_fields() {
        let state = test_state();
        let handle = state.node_status_handle();
        handle.set_npub(Some("nsec1privatekeymustnotleak"));
        handle.set_relays(vec![RelayStatusItem {
            url: "wss://relay.example".to_owned(),
            status: RelayConnectionStatus::Backoff,
            attempt: 2,
            consecutive_failures: 2,
            last_error: None,
        }]);
        let app = build_router(state);
        let response = app
            .oneshot(Request::get("/v1/node/status").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let body = read_body(response).await;
        let status: NodeStatusResponse = serde_json::from_str(&body).unwrap();
        assert_eq!(status.npub, None);
        assert_eq!(status.relays.total, 1);
        assert_eq!(status.relays.connected, 0);
        assert_eq!(
            status.relays.items[0].status,
            RelayConnectionStatus::Backoff
        );
        assert!(!body.contains("nsec1"));
        assert!(!body.contains("\"nsec\""));
    }

    #[tokio::test]
    async fn cors_preflight_allows_dev_and_configured_dashboard_origins() {
        let security = SecurityConfig {
            cors_allow_origins: vec![
                DASHBOARD_DEV_ORIGIN.to_owned(),
                "https://dash.example".to_owned(),
            ],
            ..SecurityConfig::default()
        };
        let app = build_router_with_security(test_state(), security);
        for origin in [DASHBOARD_DEV_ORIGIN, "https://dash.example"] {
            let response = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method(Method::OPTIONS)
                        .uri("/v1/node/status")
                        .header("origin", origin)
                        .header("access-control-request-method", "GET")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::NO_CONTENT, "{origin}");
            assert_eq!(
                response
                    .headers()
                    .get("access-control-allow-origin")
                    .and_then(|value| value.to_str().ok()),
                Some(origin)
            );
        }
    }
}
