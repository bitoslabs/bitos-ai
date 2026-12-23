//! Multi-model runtime: lazy loading, LRU eviction, idle keep-alive, and LoRA
//! adapter attachment (T-12.10).
//!
//! The runtime owns the loaded [`InferenceService`] handles. Requests resolve a
//! model id to an `Arc` service; in-flight requests keep their `Arc` alive even
//! after an admin unload or LRU eviction removes the entry from the cache, so
//! running generations always finish cleanly.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::error::{ApiError, ApiResult};
use crate::metrics::Metrics;
use crate::service::InferenceService;

/// Port used by the runtime to load a registered model (and optional `.btla`
/// LoRA adapter) on demand.
///
/// Implementations live at the CLI/composition edge so the API crate stays
/// decoupled from model loading and tokenizer resolution.
pub trait ModelLoader: Send + Sync {
    /// Load `model_id` (a registered store id/hash or direct path) and attach
    /// `lora_adapter` when provided. The returned service's [`InferenceService::model_id`]
    /// must be the canonical model identifier.
    fn load_model(
        &self,
        model_id: &str,
        lora_adapter: Option<&Path>,
    ) -> ApiResult<Arc<dyn InferenceService>>;
}

/// Snapshot of a single loaded model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LoadedModelStatus {
    /// Canonical model identifier.
    pub id: String,
    /// Attached LoRA adapter path, when one is active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter: Option<String>,
    /// Whole seconds since the model was last used.
    pub idle_secs: u64,
    /// Whole seconds since the model was loaded.
    pub age_secs: u64,
}

/// Snapshot returned by `GET /v1/admin/models` and admin load/unload responses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelRuntimeStatus {
    /// Model used when requests omit the `model` field.
    pub default_model: String,
    /// Maximum number of models kept resident concurrently.
    pub max_loaded_models: usize,
    /// Idle keep-alive timeout in seconds (`None` when disabled).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keep_alive_secs: Option<u64>,
    /// Currently loaded models, sorted by id.
    pub loaded: Vec<LoadedModelStatus>,
}

struct LoadedEntry {
    service: Arc<dyn InferenceService>,
    adapter: Option<String>,
    last_used_tick: u64,
    last_used_at: Instant,
    loaded_at: Instant,
}

struct RuntimeInner {
    entries: BTreeMap<String, LoadedEntry>,
    next_tick: u64,
}

/// Thread-safe multi-model runtime shared by HTTP/WS handlers and admin routes.
pub struct ModelRuntime {
    default_model_id: String,
    loader: Arc<dyn ModelLoader>,
    max_loaded_models: usize,
    keep_alive: Option<Duration>,
    metrics: Metrics,
    inner: Mutex<RuntimeInner>,
    /// Serializes slow load/reload/attach operations without blocking cache hits.
    load_lock: Mutex<()>,
}

impl std::fmt::Debug for ModelRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelRuntime")
            .field("default_model_id", &self.default_model_id)
            .field("max_loaded_models", &self.max_loaded_models)
            .field("keep_alive", &self.keep_alive)
            .finish_non_exhaustive()
    }
}

impl ModelRuntime {
    /// Create a runtime seeded with the already-loaded startup model.
    ///
    /// `max_loaded_models` is clamped to at least `1`. `keep_alive = None` (or
    /// `Some(Duration::ZERO)`) disables idle expiry.
    #[must_use]
    pub fn new(
        default_model_id: impl Into<String>,
        default_service: Arc<dyn InferenceService>,
        loader: Arc<dyn ModelLoader>,
        max_loaded_models: usize,
        keep_alive: Option<Duration>,
        metrics: Metrics,
    ) -> Self {
        let default_model_id = default_model_id.into();
        let keep_alive = keep_alive.filter(|duration| !duration.is_zero());
        let mut entries = BTreeMap::new();
        entries.insert(
            default_model_id.clone(),
            LoadedEntry {
                service: default_service,
                adapter: None,
                last_used_tick: 1,
                last_used_at: Instant::now(),
                loaded_at: Instant::now(),
            },
        );
        metrics.record_model_event("load", &default_model_id);
        Self {
            default_model_id,
            loader,
            max_loaded_models: max_loaded_models.max(1),
            keep_alive,
            metrics,
            inner: Mutex::new(RuntimeInner {
                entries,
                next_tick: 2,
            }),
            load_lock: Mutex::new(()),
        }
    }

    /// Model id used when a request omits `model`.
    #[must_use]
    pub fn default_model_id(&self) -> &str {
        &self.default_model_id
    }

    /// Maximum number of resident models.
    #[must_use]
    pub fn max_loaded_models(&self) -> usize {
        self.max_loaded_models
    }

    /// Idle keep-alive timeout, when enabled.
    #[must_use]
    pub fn keep_alive(&self) -> Option<Duration> {
        self.keep_alive
    }

    /// Number of currently resident models.
    #[must_use]
    pub fn loaded_count(&self) -> usize {
        self.lock_inner().entries.len()
    }

    /// Context length of the default model when it is currently resident.
    #[must_use]
    pub fn default_context_length(&self) -> Option<usize> {
        let inner = self.lock_inner();
        inner
            .entries
            .get(&self.default_model_id)
            .and_then(|entry| entry.service.context_length())
    }

    /// Whether the resident default model service supports embeddings.
    #[must_use]
    pub fn default_supports_embeddings(&self) -> bool {
        let inner = self.lock_inner();
        inner
            .entries
            .get(&self.default_model_id)
            .is_some_and(|entry| entry.service.supports_embeddings())
    }

    fn lock_inner(&self) -> std::sync::MutexGuard<'_, RuntimeInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_load(&self) -> std::sync::MutexGuard<'_, ()> {
        self.load_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn touch(inner: &mut RuntimeInner, id: &str) -> Option<Arc<dyn InferenceService>> {
        let entry = inner.entries.get_mut(id)?;
        entry.last_used_tick = inner.next_tick;
        inner.next_tick = inner.next_tick.wrapping_add(1);
        entry.last_used_at = Instant::now();
        Some(Arc::clone(&entry.service))
    }

    /// Remove entries whose idle time exceeded the keep-alive window.
    fn purge_expired(&self, inner: &mut RuntimeInner) -> Vec<String> {
        let Some(keep_alive) = self.keep_alive else {
            return Vec::new();
        };
        let now = Instant::now();
        let expired: Vec<String> = inner
            .entries
            .iter()
            .filter(|(_, entry)| now.duration_since(entry.last_used_at) >= keep_alive)
            .map(|(id, _)| id.clone())
            .collect();
        for id in &expired {
            inner.entries.remove(id);
            self.metrics.record_model_event("expire", id);
            tracing::info!(
                model = %id,
                keep_alive_secs = keep_alive.as_secs(),
                reason = "keep_alive",
                "unloaded idle model after keep-alive timeout"
            );
        }
        expired
    }

    fn insert_loaded(
        &self,
        inner: &mut RuntimeInner,
        id: &str,
        service: Arc<dyn InferenceService>,
        adapter: Option<String>,
        event: &str,
    ) {
        if !inner.entries.contains_key(id) {
            while inner.entries.len() >= self.max_loaded_models {
                let victim = inner
                    .entries
                    .iter()
                    .min_by_key(|(_, entry)| entry.last_used_tick)
                    .map(|(victim_id, _)| victim_id.clone());
                let Some(victim) = victim else {
                    break;
                };
                inner.entries.remove(&victim);
                self.metrics.record_model_event("evict", &victim);
                tracing::info!(
                    evicted = %victim,
                    loaded = %id,
                    policy = "lru",
                    max_loaded_models = self.max_loaded_models,
                    "evicted least-recently-used model to stay within memory cap"
                );
            }
        }
        let now = Instant::now();
        let tick = inner.next_tick;
        inner.next_tick = inner.next_tick.wrapping_add(1);
        inner.entries.insert(
            id.to_owned(),
            LoadedEntry {
                service,
                adapter,
                last_used_tick: tick,
                last_used_at: now,
                loaded_at: now,
            },
        );
        self.metrics.record_model_event(event, id);
    }

    /// Resolve a request's model id, lazily loading it on a cache miss.
    ///
    /// Returns the canonical model id and its shared service handle. Callers
    /// should invoke this from a blocking task because loading reads weights.
    pub fn resolve(
        &self,
        requested: Option<&str>,
    ) -> ApiResult<(String, Arc<dyn InferenceService>)> {
        let requested = requested.unwrap_or(&self.default_model_id);
        if requested.trim().is_empty() {
            return Err(ApiError::BadRequest("model id must not be empty".into()));
        }

        // Fast path: check the cache and lazily sweep idle entries.
        {
            let mut inner = self.lock_inner();
            let _ = self.purge_expired(&mut inner);
            if let Some(service) = Self::touch(&mut inner, requested) {
                let canonical = service.model_id().to_owned();
                return Ok((canonical, service));
            }
        }

        let _load_guard = self.lock_load();
        {
            let mut inner = self.lock_inner();
            let _ = self.purge_expired(&mut inner);
            if let Some(service) = Self::touch(&mut inner, requested) {
                let canonical = service.model_id().to_owned();
                return Ok((canonical, service));
            }
        }

        let service = self.loader.load_model(requested, None)?;
        let canonical = service.model_id().to_owned();
        let mut inner = self.lock_inner();
        if let Some(existing) = Self::touch(&mut inner, &canonical) {
            return Ok((canonical, existing));
        }
        self.insert_loaded(&mut inner, &canonical, Arc::clone(&service), None, "load");
        tracing::info!(model = %canonical, "lazily loaded model on demand");
        Ok((canonical, service))
    }

    /// Explicitly load a model into the runtime (idempotent when already loaded).
    pub fn load(
        &self,
        model_id: &str,
        lora_adapter: Option<&Path>,
    ) -> ApiResult<ModelRuntimeStatus> {
        let model_id = validate_model_id(model_id)?;
        let _load_guard = self.lock_load();
        {
            let mut inner = self.lock_inner();
            if Self::touch(&mut inner, model_id).is_some() {
                return Ok(self.status_locked(&inner));
            }
        }
        let service = self.loader.load_model(model_id, lora_adapter)?;
        let canonical = service.model_id().to_owned();
        let adapter = lora_adapter.map(|path| path.display().to_string());
        let mut inner = self.lock_inner();
        if inner.entries.contains_key(&canonical) {
            let _ = Self::touch(&mut inner, &canonical);
        } else {
            self.insert_loaded(
                &mut inner,
                &canonical,
                Arc::clone(&service),
                adapter,
                "load",
            );
        }
        tracing::info!(model = %canonical, "admin loaded model");
        Ok(self.status_locked(&inner))
    }

    /// Explicitly unload a resident model. Returns `true` when it was loaded.
    ///
    /// In-flight requests already holding the service handle continue to finish.
    pub fn unload(&self, model_id: &str) -> ApiResult<bool> {
        let model_id = validate_model_id(model_id)?;
        let mut inner = self.lock_inner();
        let removed = inner.entries.remove(model_id).is_some();
        if removed {
            self.metrics.record_model_event("unload", model_id);
            tracing::info!(
                model = %model_id,
                reason = "admin_unload",
                "unloaded model from runtime"
            );
        }
        Ok(removed)
    }

    /// Reload a model, preserving any attached LoRA adapter unless `lora_adapter`
    /// explicitly supplies a new one. The old service remains active if loading fails.
    pub fn reload(
        &self,
        model_id: &str,
        lora_adapter: Option<&Path>,
    ) -> ApiResult<ModelRuntimeStatus> {
        let model_id = validate_model_id(model_id)?;
        let _load_guard = self.lock_load();
        let existing_adapter = {
            let inner = self.lock_inner();
            inner
                .entries
                .get(model_id)
                .and_then(|entry| entry.adapter.clone())
        };
        let effective_adapter: Option<String> = match lora_adapter {
            Some(path) => Some(path.display().to_string()),
            None => existing_adapter.clone(),
        };
        let load_path = match lora_adapter {
            Some(path) => Some(path.to_path_buf()),
            None => existing_adapter.as_deref().map(std::path::PathBuf::from),
        };
        let service = self.loader.load_model(model_id, load_path.as_deref())?;
        let canonical = service.model_id().to_owned();
        let mut inner = self.lock_inner();
        let keep_id = if inner.entries.contains_key(&canonical) {
            canonical.clone()
        } else {
            model_id.to_owned()
        };
        self.insert_loaded(
            &mut inner,
            &keep_id,
            Arc::clone(&service),
            effective_adapter,
            "reload",
        );
        tracing::info!(model = %keep_id, "admin reloaded model");
        Ok(self.status_locked(&inner))
    }

    /// Attach a `.btla` LoRA adapter to `model_id`, replacing the resident service
    /// with the adapted model. The previous service stays active if loading fails.
    pub fn attach_lora(
        &self,
        model_id: &str,
        adapter_path: &Path,
    ) -> ApiResult<ModelRuntimeStatus> {
        let model_id = validate_model_id(model_id)?;
        if adapter_path.as_os_str().is_empty() {
            return Err(ApiError::BadRequest(
                "lora_adapter path must not be empty".into(),
            ));
        }
        let _load_guard = self.lock_load();
        let service = self.loader.load_model(model_id, Some(adapter_path))?;
        let canonical = service.model_id().to_owned();
        let mut inner = self.lock_inner();
        let keep_id = if inner.entries.contains_key(&canonical) {
            canonical.clone()
        } else {
            model_id.to_owned()
        };
        self.insert_loaded(
            &mut inner,
            &keep_id,
            service,
            Some(adapter_path.display().to_string()),
            "lora_attach",
        );
        tracing::info!(
            model = %keep_id,
            adapter = %adapter_path.display(),
            "attached LoRA adapter to model"
        );
        Ok(self.status_locked(&inner))
    }

    /// Remove models that exceeded the idle keep-alive window. Returns removed ids.
    pub fn sweep_idle(&self) -> Vec<String> {
        let mut inner = self.lock_inner();
        let removed = self.purge_expired(&mut inner);
        if !removed.is_empty() {
            tracing::info!(models = ?removed, "keep-alive sweep unloaded idle models");
        }
        removed
    }

    /// Snapshot the runtime state for admin endpoints and tests.
    #[must_use]
    pub fn status(&self) -> ModelRuntimeStatus {
        let mut inner = self.lock_inner();
        let _ = self.purge_expired(&mut inner);
        self.status_locked(&inner)
    }

    fn status_locked(&self, inner: &RuntimeInner) -> ModelRuntimeStatus {
        let now = Instant::now();
        let loaded = inner
            .entries
            .iter()
            .map(|(id, entry)| LoadedModelStatus {
                id: id.clone(),
                adapter: entry.adapter.clone(),
                idle_secs: now.duration_since(entry.last_used_at).as_secs(),
                age_secs: now.duration_since(entry.loaded_at).as_secs(),
            })
            .collect();
        ModelRuntimeStatus {
            default_model: self.default_model_id.clone(),
            max_loaded_models: self.max_loaded_models,
            keep_alive_secs: self.keep_alive.map(|duration| duration.as_secs()),
            loaded,
        }
    }

    /// Spawn a background task that periodically expires idle models.
    ///
    /// Returns `None` when keep-alive is disabled. The task is aborted when the
    /// returned handle is dropped/aborted by the server shutdown path.
    #[must_use]
    pub fn spawn_idle_reaper(self: &Arc<Self>) -> Option<tokio::task::JoinHandle<()>> {
        let keep_alive = self.keep_alive?;
        let interval = (keep_alive / 4).clamp(Duration::from_millis(50), Duration::from_secs(30));
        let runtime = Arc::clone(self);
        Some(tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                ticker.tick().await;
                let _ = runtime.sweep_idle();
            }
        }))
    }
}

fn validate_model_id(model_id: &str) -> ApiResult<&str> {
    let trimmed = model_id.trim();
    if trimmed.is_empty() {
        return Err(ApiError::BadRequest("model id must not be empty".into()));
    }
    Ok(trimmed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitos_ai_infer::{GenerationOutput, SamplingConfig, StopReason, TokenStream};

    use crate::error::ApiError;
    use crate::service::ServiceChatMessage;

    struct StubService {
        id: String,
    }

    impl InferenceService for StubService {
        fn model_id(&self) -> &str {
            &self.id
        }

        fn complete(&self, _prompt: &str, _config: &SamplingConfig) -> ApiResult<GenerationOutput> {
            Ok(GenerationOutput {
                text: self.id.clone(),
                token_ids: vec![1],
                prompt_tokens: 1,
                generated_tokens: 1,
                stop_reason: StopReason::EosToken,
            })
        }

        fn chat_complete(
            &self,
            _messages: &[ServiceChatMessage],
            _config: &SamplingConfig,
        ) -> ApiResult<GenerationOutput> {
            self.complete("", &SamplingConfig::default())
        }

        fn chat_stream(
            &self,
            _messages: &[ServiceChatMessage],
            _config: &SamplingConfig,
        ) -> ApiResult<TokenStream> {
            Err(ApiError::BadRequest("stub streaming unsupported".into()))
        }

        fn complete_stream(
            &self,
            _prompt: &str,
            _config: &SamplingConfig,
        ) -> ApiResult<TokenStream> {
            Err(ApiError::BadRequest("stub streaming unsupported".into()))
        }
    }

    #[derive(Default)]
    struct RecordingLoader {
        loaded: Mutex<Vec<(String, Option<String>)>>,
    }

    impl ModelLoader for RecordingLoader {
        fn load_model(
            &self,
            model_id: &str,
            lora_adapter: Option<&Path>,
        ) -> ApiResult<Arc<dyn InferenceService>> {
            self.loaded
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((
                    model_id.to_owned(),
                    lora_adapter.map(|p| p.display().to_string()),
                ));
            Ok(Arc::new(StubService {
                id: model_id.to_owned(),
            }))
        }
    }

    fn service(id: &str) -> Arc<dyn InferenceService> {
        Arc::new(StubService { id: id.to_owned() })
    }

    #[test]
    fn lazy_load_evicts_lru_and_records_metrics() {
        let loader = Arc::new(RecordingLoader::default());
        let metrics = Metrics::new();
        let runtime = ModelRuntime::new(
            "a",
            service("a"),
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
            2,
            None,
            metrics.clone(),
        );
        assert_eq!(runtime.loaded_count(), 1);
        let (id, _) = runtime.resolve(Some("b")).unwrap();
        assert_eq!(id, "b");
        assert_eq!(runtime.loaded_count(), 2);
        // Touch `a` so `b` becomes the least-recently-used entry.
        runtime.resolve(Some("a")).unwrap();
        let (id, _) = runtime.resolve(Some("c")).unwrap();
        assert_eq!(id, "c");
        assert_eq!(runtime.loaded_count(), 2);
        let status = runtime.status();
        let ids: Vec<&str> = status.loaded.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, vec!["a", "c"]);
        let rendered = metrics.render(runtime.loaded_count() as u64);
        assert!(rendered.contains("bitos_model_events_total{event=\"evict\",model=\"b\"} 1"));
        assert!(rendered.contains("bitos_model_events_total{event=\"load\",model=\"c\"} 1"));
        assert!(rendered.contains("bitos_loaded_models 2"));
        let loads = loader.loaded.lock().unwrap().clone();
        assert_eq!(loads.len(), 2);
    }

    #[test]
    fn admin_reload_preserves_adapter_and_keeps_old_service_on_error() {
        struct FailingLoader {
            fail: std::sync::atomic::AtomicBool,
        }
        impl ModelLoader for FailingLoader {
            fn load_model(
                &self,
                model_id: &str,
                lora_adapter: Option<&Path>,
            ) -> ApiResult<Arc<dyn InferenceService>> {
                if self.fail.load(std::sync::atomic::Ordering::Relaxed) {
                    return Err(ApiError::Server("boom".into()));
                }
                let _ = lora_adapter;
                Ok(Arc::new(StubService {
                    id: model_id.to_owned(),
                }))
            }
        }
        let loader = Arc::new(FailingLoader {
            fail: std::sync::atomic::AtomicBool::new(false),
        });
        let runtime = ModelRuntime::new(
            "a",
            service("a"),
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
            2,
            None,
            Metrics::new(),
        );
        let adapter = Path::new("/tmp/example.btla");
        let status = runtime.reload("a", Some(adapter)).unwrap();
        assert_eq!(
            status.loaded[0].adapter.as_deref(),
            Some("/tmp/example.btla")
        );
        // A failed reload must not remove the currently loaded entry.
        loader
            .fail
            .store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(runtime.reload("a", None).is_err());
        assert_eq!(runtime.loaded_count(), 1);
        assert_eq!(
            runtime.status().loaded[0].adapter.as_deref(),
            Some("/tmp/example.btla")
        );
        // Successful reload without a new path preserves the attached adapter.
        loader
            .fail
            .store(false, std::sync::atomic::Ordering::Relaxed);
        let status = runtime.reload("a", None).unwrap();
        assert_eq!(
            status.loaded[0].adapter.as_deref(),
            Some("/tmp/example.btla")
        );
        assert!(runtime.unload("a").unwrap());
        assert!(!runtime.unload("a").unwrap());
    }

    #[test]
    fn keep_alive_sweeps_idle_models() {
        let loader = Arc::new(RecordingLoader::default());
        let metrics = Metrics::new();
        let runtime = ModelRuntime::new(
            "a",
            service("a"),
            loader as Arc<dyn ModelLoader>,
            4,
            Some(Duration::from_millis(20)),
            metrics.clone(),
        );
        runtime.resolve(Some("b")).unwrap();
        assert_eq!(runtime.loaded_count(), 2);
        std::thread::sleep(Duration::from_millis(40));
        let removed = runtime.sweep_idle();
        assert_eq!(removed.len(), 2);
        assert_eq!(runtime.loaded_count(), 0);
        let rendered = metrics.render(0);
        assert!(rendered.contains("bitos_model_events_total{event=\"expire\",model=\"a\"} 1"));
        assert!(rendered.contains("bitos_model_events_total{event=\"expire\",model=\"b\"} 1"));
    }

    #[test]
    fn in_flight_handle_stays_alive_after_unload_and_lora_attach_records_adapter() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct TrackedService {
            id: String,
            dropped: Arc<AtomicBool>,
        }
        impl Drop for TrackedService {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::SeqCst);
            }
        }
        impl InferenceService for TrackedService {
            fn model_id(&self) -> &str {
                &self.id
            }
            fn complete(
                &self,
                _prompt: &str,
                _config: &SamplingConfig,
            ) -> ApiResult<GenerationOutput> {
                Ok(GenerationOutput {
                    text: self.id.clone(),
                    token_ids: vec![1],
                    prompt_tokens: 1,
                    generated_tokens: 1,
                    stop_reason: StopReason::EosToken,
                })
            }
            fn chat_complete(
                &self,
                _messages: &[ServiceChatMessage],
                _config: &SamplingConfig,
            ) -> ApiResult<GenerationOutput> {
                self.complete("", &SamplingConfig::default())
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

        let loader = Arc::new(RecordingLoader::default());
        let dropped = Arc::new(AtomicBool::new(false));
        let initial: Arc<dyn InferenceService> = Arc::new(TrackedService {
            id: "a".to_owned(),
            dropped: Arc::clone(&dropped),
        });
        let runtime = ModelRuntime::new(
            "a",
            initial,
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
            2,
            None,
            Metrics::new(),
        );
        // Simulate an in-flight request holding the service handle.
        let (_, in_flight) = runtime.resolve(Some("a")).unwrap();
        assert!(runtime.unload("a").unwrap());
        assert!(
            !dropped.load(Ordering::SeqCst),
            "in-flight request handle must keep the service alive after unload"
        );
        drop(in_flight);
        assert!(
            dropped.load(Ordering::SeqCst),
            "service should be freed once the final request handle is dropped"
        );

        let status = runtime.attach_lora("b", Path::new("/tmp/b.btla")).unwrap();
        let loaded_b = status
            .loaded
            .iter()
            .find(|entry| entry.id == "b")
            .expect("model b should be loaded");
        assert_eq!(loaded_b.adapter.as_deref(), Some("/tmp/b.btla"));
        let loads = loader.loaded.lock().unwrap().clone();
        assert_eq!(
            loads.last(),
            Some(&("b".to_owned(), Some("/tmp/b.btla".to_owned())))
        );
    }
}
