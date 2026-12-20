//! `bitos-ai` CLI binary composition root (T-08.4).

mod agent;
mod chat;
mod cli;
mod cmd_bench;
mod cmd_blossom;
mod cmd_config;
mod cmd_data;
mod cmd_doctor;
mod cmd_hub;
mod cmd_lora;
mod cmd_marketplace;
mod cmd_model;
mod cmd_nostr;
mod cmd_p2p;
mod cmd_quantize;
mod cmd_train;
mod cmd_worker;
mod config;
mod download;
mod model_io;
#[cfg(any(feature = "http", feature = "p2p-quic", test))]
mod pem_io;
#[cfg(feature = "http")]
mod spec_service;
mod tty;

use anyhow::{Context, Result, bail};
use bitos_ai_backend::{Backend, CpuBackend};
use bitos_ai_core::{DType, Shape};
use bitos_ai_model::ModelConfig;
use bitos_ai_tokenizer::{BpeTrainer, BpeTrainerConfig, Tokenizer};
use clap::{CommandFactory, FromArgMatches, parser::ValueSource};

use crate::cli::{Cli, Commands, DataAction, HubAction, NostrAction, TokenizerAction};

/// Environment variable selecting log format (`text` default or `json`).
const LOG_FORMAT_ENV: &str = "BITOS_AI_LOG_FORMAT";
/// Optional file path to append logs to (defaults to stderr).
const LOG_FILE_ENV: &str = "BITOS_AI_LOG_FILE";

#[derive(Clone)]
enum LogDestination {
    Stderr,
    File(std::sync::Arc<std::sync::Mutex<std::fs::File>>),
}

enum LogWriter<'a> {
    Stderr(std::io::StderrLock<'a>),
    File(std::sync::MutexGuard<'a, std::fs::File>),
}

impl std::io::Write for LogWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Stderr(writer) => writer.write(buf),
            Self::File(writer) => writer.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Stderr(writer) => writer.flush(),
            Self::File(writer) => writer.flush(),
        }
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for LogDestination {
    type Writer = LogWriter<'a>;

    fn make_writer(&'a self) -> Self::Writer {
        match self {
            Self::Stderr => LogWriter::Stderr(std::io::stderr().lock()),
            Self::File(file) => LogWriter::File(
                file.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            ),
        }
    }
}

fn log_destination() -> LogDestination {
    let Ok(path) = std::env::var(LOG_FILE_ENV) else {
        return LogDestination::Stderr;
    };
    let path = path.trim();
    if path.is_empty() {
        return LogDestination::Stderr;
    }
    match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        Ok(file) => LogDestination::File(std::sync::Arc::new(std::sync::Mutex::new(file))),
        Err(err) => {
            eprintln!("warning: failed to open {LOG_FILE_ENV}={path}: {err}; logging to stderr");
            LogDestination::Stderr
        }
    }
}

fn log_format_is_json() -> bool {
    std::env::var(LOG_FORMAT_ENV).is_ok_and(|format| {
        matches!(
            format.trim().to_ascii_lowercase().as_str(),
            "json" | "ndjson"
        )
    })
}

fn init_tracing() {
    use tracing_subscriber::EnvFilter;

    let filter = EnvFilter::try_from_env("BITOS_AI_LOG")
        .or_else(|_| EnvFilter::try_from_default_env())
        .unwrap_or_else(|_| EnvFilter::new("warn"));
    let destination = log_destination();

    if log_format_is_json() {
        let _ = tracing_subscriber::fmt()
            .json()
            .with_env_filter(filter)
            .with_target(true)
            .with_ansi(false)
            .with_writer(destination)
            .try_init();
    } else {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_target(false)
            .with_writer(destination)
            .try_init();
    }
}

fn enabled_features() -> Vec<&'static str> {
    let mut feats = Vec::new();
    if cfg!(feature = "cpu") {
        feats.push("cpu");
    }
    if cfg!(feature = "simd") {
        feats.push("simd");
    }
    if cfg!(feature = "metal") {
        feats.push("metal");
    }
    if cfg!(feature = "cuda") {
        feats.push("cuda");
    }
    if cfg!(feature = "wgpu") {
        feats.push("wgpu");
    }
    if cfg!(feature = "candle") {
        feats.push("candle");
    }
    if cfg!(feature = "burn") {
        feats.push("burn");
    }
    if cfg!(feature = "q8") {
        feats.push("q8");
    }
    if cfg!(feature = "q4") {
        feats.push("q4");
    }
    if cfg!(feature = "http") {
        feats.push("http");
    }
    if cfg!(feature = "ws") {
        feats.push("ws");
    }
    if cfg!(feature = "nostr") {
        feats.push("nostr");
    }
    if cfg!(feature = "nostr-payments") {
        feats.push("nostr-payments");
    }
    if cfg!(feature = "p2p-quic") {
        feats.push("p2p-quic");
    }
    if cfg!(feature = "lan-mdns") {
        feats.push("lan-mdns");
    }
    if cfg!(feature = "idle-guard") {
        feats.push("idle-guard");
    }
    if cfg!(feature = "parquet") {
        feats.push("parquet");
    }
    feats
}

fn backend_kind_from_config(name: &str) -> Result<Option<bitos_ai_backend::BackendKind>> {
    use bitos_ai_backend::BackendKind;

    match name.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(None),
        "cpu" => Ok(Some(BackendKind::Cpu)),
        "metal" => Ok(Some(BackendKind::Metal)),
        "cuda" => Ok(Some(BackendKind::Cuda)),
        "wgpu" => Ok(Some(BackendKind::Wgpu)),
        "candle" => Ok(Some(BackendKind::Candle)),
        "burn" => Ok(Some(BackendKind::Burn)),
        other => bail!(
            "config: [device].backend has invalid value `{other}` (expected auto | cpu | metal | cuda | wgpu | candle | burn)"
        ),
    }
}

/// Validate the configured compute backend and apply global thread-pool settings.
fn configure_device(config: &config::AppConfig) -> Result<()> {
    use bitos_ai_backend::available_backends;

    if let Some(kind) = backend_kind_from_config(&config.device.backend)? {
        let available = available_backends();
        if !available.contains(&kind) {
            let names: Vec<String> = available
                .iter()
                .map(|backend| format!("{backend:?}").to_ascii_lowercase())
                .collect();
            bail!(
                "configured [device].backend `{}` is not compiled into this binary (available: {}); rebuild with the matching Cargo feature",
                config.device.backend,
                names.join(", ")
            );
        }
    }
    if config.device.threads > 0 {
        let threads = config.device.threads;
        if let Err(err) = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
        {
            tracing::debug!("global thread pool already initialized: {err}");
        }
    }
    Ok(())
}

/// Environment variable overriding the external work root (builds, data, checkpoints).
const EXTERNAL_ROOT_ENV: &str = "BITOS_AI_EXTERNAL_ROOT";
/// Default external HDD work root on macOS (`MTS-HHD`).
const DEFAULT_EXTERNAL_ROOT: &str = "/Volumes/MTS-HHD/bitos-ai";

fn external_root_path() -> std::path::PathBuf {
    std::env::var_os(EXTERNAL_ROOT_ENV)
        .filter(|value| !value.is_empty())
        .map_or_else(
            || std::path::PathBuf::from(DEFAULT_EXTERNAL_ROOT),
            std::path::PathBuf::from,
        )
}

fn external_root_mounted(root: &std::path::Path) -> bool {
    if root.is_dir() {
        return true;
    }
    root.parent().is_some_and(std::path::Path::is_dir)
}

fn format_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    format!("{value:.1} {}", UNITS[unit])
}

#[allow(clippy::too_many_lines)]
fn run_info(
    config_path: &std::path::Path,
    loaded_config: Option<&config::AppConfig>,
    json: bool,
) -> Result<()> {
    let backend = CpuBackend::new();
    let nano = ModelConfig::nano();
    nano.validate().context("default model preset is invalid")?;
    let sample = backend
        .allocate(&Shape::from([1, nano.d_model]), DType::F32)
        .context("CPU sample tensor allocation failed")?;
    backend
        .synchronize()
        .context("CPU backend synchronization failed")?;

    let store = bitos_ai_store::Store::resolve();
    let model_count = store.list_models().map_or(0, |models| models.len());
    let features = enabled_features();
    let available: Vec<String> = bitos_ai_backend::available_backends()
        .iter()
        .map(|kind| format!("{kind:?}").to_ascii_lowercase())
        .collect();
    let external_root = external_root_path();
    let external_mounted = external_root_mounted(&external_root);
    let external_free_bytes = if external_mounted {
        crate::cmd_doctor::free_disk_bytes(&external_root)
    } else {
        None
    };

    if json {
        let value = serde_json::json!({
            "name": "bitos-ai",
            "version": env!("CARGO_PKG_VERSION"),
            "target": format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
            "config": {
                "path": config_path,
                "loaded": loaded_config.is_some(),
                "summary": loaded_config.map(config::AppConfig::summary),
            },
            "backend": {
                "active": backend.name(),
                "device": format!("{:?}", backend.device()),
                "available": available,
            },
            "features": features,
            "hardware": {
                "arch": std::env::consts::ARCH,
                "os": std::env::consts::OS,
                "cpu_threads": std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get),
            },
            "store": {
                "home": store.paths().home(),
                "models_dir": store.paths().models_dir(),
                "registry": store.paths().registry_file(),
                "registry_exists": store.paths().registry_file().is_file(),
                "model_count": model_count,
            },
            "external_storage": {
                "env": EXTERNAL_ROOT_ENV,
                "root": external_root,
                "mounted": external_mounted,
                "available_bytes": external_free_bytes,
                "target_dir": external_root.join("target"),
                "data_dir": external_root.join("data"),
                "checkpoints_dir": external_root.join("checkpoints"),
            },
            "model_presets": {
                "nano": nano.estimated_param_count(),
                "small": ModelConfig::small().estimated_param_count(),
                "base": ModelConfig::base().estimated_param_count(),
                "large": ModelConfig::large().estimated_param_count(),
            },
            "sample_tensor": {
                "shape": sample.shape().dims(),
                "dtype": format!("{:?}", sample.dtype()),
                "numel": sample.numel(),
            },
        });
        println!("{}", serde_json::to_string_pretty(&value)?);
        return Ok(());
    }

    println!(
        "BitOS Intelligence (bitos-ai) v{}",
        env!("CARGO_PKG_VERSION")
    );
    println!(
        "Config:           {} ({})",
        config_path.display(),
        if loaded_config.is_some() {
            "loaded"
        } else {
            "built-in defaults"
        }
    );
    if let Some(cfg) = loaded_config {
        println!("Config summary:   {}", cfg.summary());
    }
    println!(
        "Backend:          {} ({})",
        backend.name(),
        backend.device()
    );
    println!("Enabled features: {}", features.join(", "));
    println!(
        "Model presets:    Nano ({:.1}M) | Small ({:.1}M) | Base ({:.1}M) | Large ({:.2}B)",
        (nano.estimated_param_count() as f64) / 1e6,
        (ModelConfig::small().estimated_param_count() as f64) / 1e6,
        (ModelConfig::base().estimated_param_count() as f64) / 1e6,
        (ModelConfig::large().estimated_param_count() as f64) / 1e9,
    );
    println!(
        "Sample tensor:    shape={}, dtype={}, numel={}",
        sample.shape(),
        sample.dtype(),
        sample.numel()
    );
    println!(
        "Model store:      {} ({} model(s))",
        store.paths().models_dir().display(),
        model_count
    );
    if external_mounted {
        let free = external_free_bytes.map_or_else(
            || "free space unknown".to_owned(),
            |bytes| format!("{} free", format_bytes(bytes)),
        );
        println!(
            "External storage: {} (mounted, {free}; override with {EXTERNAL_ROOT_ENV})",
            external_root.display()
        );
        println!(
            "External paths:   target={} data={} checkpoints={}",
            external_root.join("target").display(),
            external_root.join("data").display(),
            external_root.join("checkpoints").display()
        );
    } else {
        println!(
            "External storage: {} (not mounted; set {EXTERNAL_ROOT_ENV} or mount MTS-HHD)",
            external_root.display()
        );
    }
    Ok(())
}

fn run_tokenizer_train(
    input: &std::path::Path,
    vocab_size: usize,
    output: Option<&std::path::Path>,
) -> Result<()> {
    let text = std::fs::read_to_string(input)
        .with_context(|| format!("failed to read corpus file {}", input.display()))?;
    let trainer =
        BpeTrainer::new(BpeTrainerConfig::new(vocab_size)).context("invalid BPE trainer config")?;
    let tok = trainer
        .train(text.lines())
        .context("BPE tokenizer training failed")?;
    println!(
        "Trained Byte-Level BPE tokenizer: vocab_size={}, learned_merges={}",
        tok.vocab_size(),
        tok.merges().len()
    );
    if let Some(out_path) = output {
        tok.save_json(out_path)
            .with_context(|| format!("failed to save tokenizer to {}", out_path.display()))?;
        println!("Saved tokenizer to {}", out_path.display());
    }
    Ok(())
}

#[cfg(feature = "http")]
fn build_serve_security(args: &cli::ServeArgs) -> Result<bitos_ai_api::SecurityConfig> {
    use bitos_ai_api::SecurityConfig;

    let mut bearer_api_keys = Vec::new();
    if let Some(raw) = args.api_key.as_deref() {
        for key in raw.split(',').map(str::trim).filter(|key| !key.is_empty()) {
            if !bearer_api_keys
                .iter()
                .any(|existing: &String| existing.as_str() == key)
            {
                bearer_api_keys.push(key.to_owned());
            }
        }
        if bearer_api_keys.is_empty() {
            bail!("--api-key must contain at least one non-empty key when provided");
        }
    }
    if args.rate_limit_rpm == Some(0) {
        bail!("--rate-limit-rpm must be > 0 when provided");
    }
    Ok(SecurityConfig {
        bearer_api_keys,
        enable_nip98_auth: args.nip98_auth,
        rate_limit_rpm: args.rate_limit_rpm,
        request_timeout_secs: args.request_timeout_secs,
    })
}

#[cfg(feature = "http")]
fn build_serve_tls(args: &cli::ServeArgs) -> Result<Option<bitos_ai_api::TlsConfig>> {
    use bitos_ai_api::TlsConfig;

    if args.tls_cert.is_empty() && args.tls_key.is_none() {
        return Ok(None);
    }
    if args.tls_cert.is_empty() {
        bail!("--tls-cert is required when --tls-key is provided");
    }
    let Some(key_path) = args.tls_key.as_ref() else {
        bail!("--tls-key is required when --tls-cert is provided");
    };
    let mut chain = Vec::new();
    for path in &args.tls_cert {
        let certs = pem_io::load_certs(path)
            .with_context(|| format!("failed to load TLS certificate {}", path.display()))?;
        chain.extend(certs);
    }
    let key_bytes = pem_io::load_pkcs8_key(key_path)
        .with_context(|| format!("failed to load TLS private key {}", key_path.display()))?;
    let tls = TlsConfig::from_der(chain, key_bytes);
    tls.validate()
        .context("invalid TLS certificate/key material (expected DER or PEM chain + PKCS#8 key)")?;
    Ok(Some(tls))
}

#[cfg(feature = "http")]
#[derive(Debug)]
struct ServeSpeculativeInfo {
    draft_k: usize,
    draft_model_name: String,
}

#[cfg(feature = "http")]
#[derive(Debug)]
struct ServeServiceInfo {
    target_model_name: String,
    tokenizer_kind: &'static str,
    model_kind: &'static str,
    speculative: Option<ServeSpeculativeInfo>,
}

#[cfg(feature = "http")]
fn build_serve_service(
    args: &cli::ServeArgs,
) -> Result<(
    std::sync::Arc<dyn bitos_ai_api::InferenceService>,
    ServeServiceInfo,
)> {
    use std::sync::Arc;

    use bitos_ai_api::{InferenceService, LocalInferenceService};

    use crate::model_io::{LoadedLocalModel, load_local_model};
    use crate::spec_service::SpeculativeInferenceService;

    if !(1..=16).contains(&args.draft_k) {
        bail!(
            "`--draft-k` must be between 1 and 16 (got {})",
            args.draft_k
        );
    }

    let loaded = load_local_model(
        args.model.as_deref(),
        args.tokenizer.as_deref(),
        "bitos-nano-demo",
    )?;
    let target_model_name = loaded.model_name.clone();
    let tokenizer_kind = loaded.tokenizer.kind();
    let model_kind = loaded.model.kind();
    let LoadedLocalModel {
        model: loaded_model,
        tokenizer,
        model_name,
        ..
    } = loaded;
    let tok = Arc::new(tokenizer);
    let model = loaded_model.inference_model();

    let (service, speculative): (Arc<dyn InferenceService>, Option<ServeSpeculativeInfo>) =
        if let Some(draft_path) = args.draft_model.as_deref() {
            let draft_loaded = load_local_model(
                Some(draft_path),
                args.tokenizer.as_deref(),
                "bitos-nano-serve-draft",
            )
            .with_context(|| format!("failed to load draft model {}", draft_path.display()))?;
            let draft_vocab = draft_loaded.tokenizer.vocab_size();
            let target_vocab = tok.vocab_size();
            if draft_vocab != target_vocab {
                bail!(
                    "draft model tokenizer vocab_size {draft_vocab} does not match target tokenizer vocab_size {target_vocab}"
                );
            }
            let draft_model_name = draft_loaded.model_name.clone();
            let draft = draft_loaded.model.inference_model();
            let speculative_service = SpeculativeInferenceService::new(
                model_name,
                model,
                draft,
                Arc::clone(&tok),
                args.draft_k,
            )
            .context("failed to initialize speculative inference service")?;
            let info = ServeSpeculativeInfo {
                draft_k: args.draft_k,
                draft_model_name,
            };
            (Arc::new(speculative_service), Some(info))
        } else {
            (
                Arc::new(LocalInferenceService::new(model_name, model, tok)),
                None,
            )
        };

    Ok((
        service,
        ServeServiceInfo {
            target_model_name,
            tokenizer_kind,
            model_kind,
            speculative,
        },
    ))
}

#[cfg(feature = "http")]
fn run_serve(args: &cli::ServeArgs) -> Result<()> {
    use bitos_ai_api::AppState;

    let (svc, info) = build_serve_service(args)?;
    println!(
        "Loaded model: {} (tokenizer={}, model_kind={})",
        info.target_model_name, info.tokenizer_kind, info.model_kind
    );
    if let Some(speculative) = &info.speculative {
        println!(
            "Speculative decoding: draft_k={}, draft={}",
            speculative.draft_k, speculative.draft_model_name
        );
    }

    let security = build_serve_security(args)?;
    if !is_loopback_bind(&args.bind) && !security.auth_enabled() {
        tracing::warn!(
            bind = %args.bind,
            "binding a non-loopback address without authentication; configure --api-key or --nip98-auth and firewall this port"
        );
        eprintln!(
            "WARNING: binding non-loopback address {} without authentication; configure --api-key or --nip98-auth",
            args.bind
        );
    }
    let rate_limit_summary = security
        .rate_limit_rpm
        .map_or_else(|| "disabled".to_owned(), |rpm| rpm.to_string());
    let concurrency_summary = args
        .max_concurrent_requests
        .map_or_else(|| "unlimited".to_owned(), |limit| limit.to_string());
    let ws_summary = if args.enable_ws { "on" } else { "off" };
    println!(
        "Auth: bearer_keys={}, nip98={}; rate_limit_rpm={}; request_timeout_secs={}; max_concurrent_requests={}; max_body_bytes={}; shutdown_grace_secs={}; ws={ws_summary}",
        security.bearer_api_keys.len(),
        security.enable_nip98_auth,
        rate_limit_summary,
        security.request_timeout_secs,
        concurrency_summary,
        args.max_body_bytes,
        args.shutdown_grace_secs
    );
    let mut state = AppState::new(svc)
        .with_store(bitos_ai_store::Store::resolve())
        .with_ws_enabled(args.enable_ws)
        .with_readiness(bitos_ai_api::Readiness::Loading)
        .with_max_body_bytes(args.max_body_bytes)
        .with_shutdown_grace_secs(args.shutdown_grace_secs)
        .with_metrics_enabled(args.enable_metrics);
    if let Some(limit) = args.max_concurrent_requests {
        state = state.with_max_concurrent_requests(limit);
    }

    let tls = build_serve_tls(args)?;
    let scheme = if tls.is_some() { "https" } else { "http" };
    if let Some(tls) = tls.as_ref() {
        println!(
            "TLS: enabled ({} DER certificate(s), PKCS#8 and key redacted)",
            tls.cert_chain_der.len()
        );
    }
    println!(
        "Starting BitOS Intelligence OpenAI API server on {scheme}://{}",
        args.bind
    );
    tracing::info!(
        bind = %args.bind,
        scheme,
        model = %info.target_model_name,
        metrics = args.enable_metrics,
        "starting OpenAI-compatible API server"
    );
    let runtime_paths = bitos_ai_store::StorePaths::resolve();
    let port = args
        .bind
        .rsplit_once(':')
        .and_then(|(_, port)| port.parse::<u16>().ok())
        .unwrap_or(0);
    let runtime_record = bitos_ai_store::RuntimeRecord::new(
        std::process::id(),
        args.bind.clone(),
        port,
        info.target_model_name.clone(),
    );
    if let Err(err) = bitos_ai_store::write_runtime_state(&runtime_paths, &runtime_record) {
        tracing::warn!(error = %err, "failed to write runtime state file");
    }
    let rt = tokio::runtime::Runtime::new().context("failed to start tokio runtime")?;
    let result = if let Some(tls) = tls {
        rt.block_on(bitos_ai_api::serve_tls_with_security(
            &args.bind, state, security, tls,
        ))
        .context("HTTPS server failed")
    } else {
        rt.block_on(bitos_ai_api::serve_with_security(
            &args.bind, state, security,
        ))
        .context("HTTP server failed")
    };
    let _ = bitos_ai_store::remove_runtime_state(&runtime_paths, std::process::id());
    result
}

/// Returns true when the `host:port` bind address only listens on loopback
/// (`127.0.0.0/8`, `::1`, or `localhost`).
#[cfg(feature = "http")]
fn is_loopback_bind(bind: &str) -> bool {
    let trimmed = bind.trim();
    if let Some(rest) = trimmed.strip_prefix('[')
        && let Some((host, _)) = rest.split_once(']')
    {
        return host
            .parse::<std::net::Ipv6Addr>()
            .is_ok_and(|ip| ip.is_loopback());
    }
    if let Some((host, _)) = trimmed.rsplit_once(':') {
        let host = host.trim_matches(|c| c == '[' || c == ']');
        if host.eq_ignore_ascii_case("localhost") {
            return true;
        }
        return host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback());
    }
    trimmed.eq_ignore_ascii_case("localhost")
}

#[cfg(not(feature = "http"))]
fn run_serve(args: &cli::ServeArgs) -> Result<()> {
    let _ = args;
    anyhow::bail!(
        "`bitos-ai serve` requires the `http` Cargo feature (rebuild with `--features http`)"
    )
}

fn build_eval_suite(spec: &str) -> Result<bitos_ai_train::EvalSuite> {
    use std::collections::BTreeSet;

    use bitos_ai_train::{EvalCategory, EvalSuite};

    let builtin = EvalSuite::builtin_multilingual();
    let mut selected_categories = BTreeSet::new();
    let mut include_all = false;
    let mut ppl_requested = false;
    let mut normalized_tokens = Vec::new();

    for raw in spec.split(',') {
        let token = raw.trim().to_ascii_lowercase();
        if token.is_empty() {
            continue;
        }
        normalized_tokens.push(token.clone());
        match token.as_str() {
            "all" => include_all = true,
            "ppl" | "perplexity" => ppl_requested = true,
            "en" | "english" => {
                selected_categories.insert(EvalCategory::English);
            }
            "th" | "thai" => {
                selected_categories.insert(EvalCategory::Thai);
            }
            "lo" | "lao" => {
                selected_categories.insert(EvalCategory::Lao);
            }
            "th-en" | "multilingual" => {
                selected_categories.insert(EvalCategory::English);
                selected_categories.insert(EvalCategory::Thai);
                selected_categories.insert(EvalCategory::Lao);
            }
            "reasoning" | "instruction" => {
                selected_categories.insert(EvalCategory::InstructionReasoning);
            }
            "hallucination" | "groundedness" => {
                selected_categories.insert(EvalCategory::Groundedness);
            }
            _ => bail!(
                "unknown eval suite selector `{token}`; valid selectors: all, ppl, perplexity, en, english, th, thai, lo, lao, th-en, multilingual, reasoning, instruction, hallucination, groundedness"
            ),
        }
    }

    let tasks = if include_all {
        builtin.tasks.clone()
    } else {
        builtin
            .tasks
            .iter()
            .filter(|task| selected_categories.contains(&task.category))
            .cloned()
            .collect()
    };

    if tasks.is_empty() && !ppl_requested {
        bail!("suite selection produced no tasks");
    }

    let name = if tasks == builtin.tasks {
        builtin.name
    } else if tasks.is_empty() {
        "bitos-ppl".to_owned()
    } else {
        format!("bitos-{}", normalized_tokens.join(","))
    };
    Ok(EvalSuite::new(name, tasks))
}

fn run_eval(args: &cli::EvalArgs) -> Result<()> {
    use bitos_ai_train::TrainError;

    const VALIDATION_TEXT: &str =
        "BitOS Intelligence local-first Rust AI. ສະບາຍດີ ພາສາລາວ. สวัสดีครับ ประเทศไทย. ";

    let loaded = crate::model_io::load_local_model(
        Some(args.model.as_path()),
        args.tokenizer.as_deref(),
        "bitos-nano-demo",
    )?;
    let suite = build_eval_suite(&args.suite)?;
    println!(
        "Loaded model: {} (tokenizer={}, model_kind={}, suite={})",
        loaded.model_name,
        loaded.tokenizer().kind(),
        loaded.model.kind(),
        suite.name
    );

    let validation_ids = loaded
        .tokenizer()
        .encode(&VALIDATION_TEXT.repeat(8))
        .context("failed to encode validation text with loaded tokenizer")?;
    let val_tokens: Vec<usize> = validation_ids.into_iter().map(|id| id as usize).collect();
    let max_seq_len = loaded.config.max_seq_len;
    let seq_len = 8usize
        .min(max_seq_len.saturating_sub(1))
        .max(2)
        .min(max_seq_len);
    let val_source = (val_tokens.len() > seq_len).then_some((val_tokens.as_slice(), seq_len));

    let encode = |text: &str| {
        loaded
            .tokenizer()
            .encode(text)
            .map(|ids| ids.into_iter().map(|id| id as usize).collect())
            .map_err(|err| TrainError::InvalidConfig(err.to_string()))
    };
    let report = match &loaded.model {
        crate::model_io::LoadedModel::F32(model) => suite
            .run(
                loaded.model_name.clone(),
                model.as_ref(),
                encode,
                val_source,
            )
            .context("evaluation suite failed")?,
        crate::model_io::LoadedModel::Quantized(_) => {
            let dequantized = loaded
                .dequantize_f32()
                .context("failed to dequantize .btq model for evaluation")?;
            suite
                .run(loaded.model_name.clone(), &dequantized, encode, val_source)
                .context("evaluation suite failed")?
        }
    };

    println!("{}", report.to_markdown());
    Ok(())
}

/// True when the parsed command is `bitos-ai config init` (which may create a missing `--config` file).
fn is_config_init_command(matches: &clap::ArgMatches) -> bool {
    matches
        .subcommand()
        .is_some_and(|(name, sub)| name == "config" && sub.subcommand_name() == Some("init"))
}

/// Resolve parsed CLI arguments with precedence: explicit CLI flags > `BITOS_AI_*` env vars
/// > TOML config file > built-in defaults.
fn resolve_cli(matches: &clap::ArgMatches) -> Result<(Cli, Option<config::AppConfig>)> {
    let mut cli = Cli::from_arg_matches(matches).context("failed to parse CLI arguments")?;
    let config_is_explicit = matches.value_source("config") != Some(ValueSource::DefaultValue);
    let allow_missing_config = is_config_init_command(matches);
    let (config_path, config_explicit) = if config_is_explicit {
        (cli.config.clone(), !allow_missing_config)
    } else {
        let home_config = bitos_ai_store::StorePaths::resolve().config_file();
        if home_config.is_file() {
            (home_config, true)
        } else {
            (cli.config.clone(), false)
        }
    };
    let doctor_command = matches
        .subcommand()
        .is_some_and(|(name, _)| name == "doctor");
    let loaded = match config::load_optional(&config_path, config_explicit) {
        Ok(loaded) => loaded,
        Err(_) if doctor_command && config_path.is_file() => None,
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to load config {}", config_path.display()));
        }
    };
    if loaded.is_some() || config_path != cli.config {
        cli.config = config_path;
    }
    if let Some(cfg) = &loaded {
        cfg.apply_defaults(&mut cli, matches)
            .with_context(|| format!("failed to apply config {}", cli.config.display()))?;
    }
    Ok((cli, loaded))
}

fn main() -> Result<()> {
    init_tracing();
    let matches = Cli::command().get_matches();
    let (cli, loaded_config) = resolve_cli(&matches)?;
    let allow_demo = cli.allow_demo
        || loaded_config
            .as_ref()
            .is_none_or(|cfg| cfg.model.allow_demo);
    model_io::set_demo_fallback_allowed(allow_demo);
    if let Some(cfg) = &loaded_config {
        configure_device(cfg)
            .with_context(|| format!("failed to apply device config {}", cli.config.display()))?;
    }
    tracing::info!(
        config = %cli.config.display(),
        config_loaded = loaded_config.is_some(),
        "starting bitos-ai CLI"
    );

    match &cli.command {
        Commands::Info(args) => run_info(&cli.config, loaded_config.as_ref(), args.json)?,
        Commands::Config { action } => cmd_config::run_config_action(action, &cli.config)?,
        Commands::Doctor(args) => cmd_doctor::run_doctor(args, &cli.config)?,
        Commands::Ps(args) => cmd_doctor::run_ps(args)?,
        Commands::Bench(args) => cmd_bench::run_bench(args)?,
        Commands::Model { action } => cmd_model::run_model_action(action, &cli.config)?,
        Commands::Tokenizer { action } => match action {
            TokenizerAction::Train {
                input,
                vocab_size,
                output,
            } => run_tokenizer_train(input, *vocab_size, output.as_deref())?,
        },
        Commands::Serve(args) => run_serve(args)?,
        Commands::Blossom(args) => cmd_blossom::run_blossom(args)?,
        Commands::Data { action } => match action {
            DataAction::Prepare {
                input,
                output,
                tokenizer,
                lang,
                dedup,
            } => cmd_data::run_data_prepare(input, output, tokenizer.as_deref(), lang, dedup)?,
            DataAction::NostrSync {
                relays,
                wot_seed,
                output,
            } => cmd_nostr::run_nostr_sync(relays, wot_seed.as_deref(), output)?,
        },
        Commands::Train(args) => cmd_train::run_train(args)?,
        Commands::Eval(args) => run_eval(args)?,
        Commands::Quantize(args) => cmd_quantize::run_quantize(args)?,
        Commands::Chat(args) => chat::run_chat(args)?,
        Commands::Nostr { action } => match action {
            NostrAction::Dvm {
                relays,
                nsec,
                kind_request,
                kind_result,
                kind_feedback,
                model,
                require_nip44,
                pow_bits,
                price_msats,
                max_jobs,
                poll_interval_ms,
                reconnect_initial_ms,
                reconnect_max_ms,
            } => cmd_nostr::run_nostr_dvm(
                relays,
                nsec.as_deref(),
                *kind_request,
                *kind_result,
                *kind_feedback,
                model.as_deref(),
                *require_nip44,
                *pow_bits,
                *price_msats,
                *max_jobs,
                *poll_interval_ms,
                *reconnect_initial_ms,
                *reconnect_max_ms,
            )?,
        },
        Commands::Hub { action } => match action {
            HubAction::Publish(args) => cmd_hub::run_hub_publish(args)?,
            HubAction::Search(args) => cmd_hub::run_hub_search(args)?,
            HubAction::Pull(args) => cmd_hub::run_hub_pull(args)?,
            HubAction::Verify(args) => cmd_hub::run_hub_verify(args)?,
        },
        Commands::Lora { action } => cmd_lora::run_lora_action(action)?,
        Commands::Worker(args) => cmd_worker::run_worker(args)?,
        Commands::Agent(args) => agent::run_agent(args)?,
        Commands::Marketplace(args) => cmd_marketplace::run_marketplace(args)?,
        Commands::P2p { action } => cmd_p2p::run_p2p_action(action)?,
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use bitos_ai_train::{EvalCategory, EvalSuite};

    use super::*;

    fn categories(suite: &EvalSuite) -> BTreeSet<EvalCategory> {
        suite.tasks.iter().map(|task| task.category).collect()
    }

    #[test]
    fn build_eval_suite_selects_all_tasks() {
        let suite = build_eval_suite("all").unwrap();
        assert_eq!(suite.tasks.len(), 5);
        assert_eq!(suite.name, "bitos-multilingual-v1");
        assert_eq!(
            categories(&suite),
            BTreeSet::from([
                EvalCategory::English,
                EvalCategory::Thai,
                EvalCategory::Lao,
                EvalCategory::InstructionReasoning,
                EvalCategory::Groundedness,
            ])
        );
    }

    #[test]
    fn build_eval_suite_supports_multilingual_and_reasoning() {
        let suite = build_eval_suite("th-en,reasoning").unwrap();
        assert_eq!(suite.tasks.len(), 4);
        assert_eq!(
            categories(&suite),
            BTreeSet::from([
                EvalCategory::English,
                EvalCategory::Thai,
                EvalCategory::Lao,
                EvalCategory::InstructionReasoning,
            ])
        );
        assert!(!categories(&suite).contains(&EvalCategory::Groundedness));
    }

    #[test]
    fn build_eval_suite_supports_ppl_only() {
        let suite = build_eval_suite("ppl").unwrap();
        assert_eq!(suite.tasks.len(), 0);
        assert_eq!(suite.name, "bitos-ppl");

        let combined = build_eval_suite("perplexity,en").unwrap();
        assert_eq!(combined.tasks.len(), 1);
        assert_eq!(
            categories(&combined),
            BTreeSet::from([EvalCategory::English])
        );
    }

    #[test]
    fn build_eval_suite_supports_hallucination_only() {
        let suite = build_eval_suite("hallucination").unwrap();
        assert_eq!(suite.tasks.len(), 1);
        assert_eq!(
            categories(&suite),
            BTreeSet::from([EvalCategory::Groundedness])
        );
    }

    #[test]
    fn build_eval_suite_rejects_unknown_and_empty_specs() {
        let err = build_eval_suite("unknown-suite").unwrap_err();
        assert!(err.to_string().contains("unknown eval suite selector"));
        assert!(build_eval_suite("").is_err());
        assert!(build_eval_suite(" , ").is_err());
    }
}

#[cfg(all(test, feature = "http"))]
mod serve_security_tests {
    use std::collections::BTreeMap;
    use std::time::{SystemTime, UNIX_EPOCH};

    use bitos_ai_infer::SamplingConfig;
    use bitos_ai_model::TransformerLM;
    use bitos_ai_tokenizer::{BpeTokenizer, ByteLevelTokenizer, Tokenizer};

    use super::*;
    use crate::cli::ServeArgs;

    fn serve_args(api_key: Option<&str>) -> ServeArgs {
        ServeArgs {
            bind: "127.0.0.1:8080".to_owned(),
            model: None,
            tokenizer: None,
            api_key: api_key.map(str::to_owned),
            nip98_auth: false,
            rate_limit_rpm: None,
            request_timeout_secs: 120,
            tls_cert: Vec::new(),
            tls_key: None,
            max_concurrent_requests: None,
            enable_ws: true,
            draft_model: None,
            draft_k: 4,
            max_body_bytes: 1_048_576,
            shutdown_grace_secs: 30,
            enable_metrics: false,
        }
    }

    #[test]
    fn default_security_config_matches_defaults() {
        let cfg = build_serve_security(&serve_args(None)).unwrap();
        assert_eq!(cfg.bearer_api_keys, Vec::<String>::new());
        assert!(!cfg.enable_nip98_auth);
        assert_eq!(cfg.rate_limit_rpm, None);
        assert_eq!(cfg.request_timeout_secs, 120);
    }

    #[test]
    fn parses_csv_keys_trims_and_deduplicates() {
        let cfg = build_serve_security(&serve_args(Some(" key1 , key2 , , key1 "))).unwrap();
        assert_eq!(cfg.bearer_api_keys, vec!["key1", "key2"]);
    }

    #[test]
    fn rejects_empty_or_blank_api_key() {
        assert!(build_serve_security(&serve_args(Some(" , "))).is_err());
        assert!(build_serve_security(&serve_args(Some(""))).is_err());
        let cfg = build_serve_security(&serve_args(Some("key"))).unwrap();
        assert_eq!(cfg.bearer_api_keys, vec!["key"]);
    }

    #[test]
    fn nip98_flag_enables_nip98_auth() {
        let mut args = serve_args(None);
        args.nip98_auth = true;
        let cfg = build_serve_security(&args).unwrap();
        assert!(cfg.enable_nip98_auth);
    }

    #[test]
    fn validates_rate_limit_rpm() {
        let mut zero = serve_args(None);
        zero.rate_limit_rpm = Some(0);
        assert!(build_serve_security(&zero).is_err());

        let mut limited = serve_args(None);
        limited.rate_limit_rpm = Some(60);
        let cfg = build_serve_security(&limited).unwrap();
        assert_eq!(cfg.rate_limit_rpm, Some(60));
    }

    #[test]
    fn timeout_allows_zero_to_disable() {
        let mut disabled = serve_args(None);
        disabled.request_timeout_secs = 0;
        let cfg = build_serve_security(&disabled).unwrap();
        assert_eq!(cfg.request_timeout_secs, 0);

        let mut short = serve_args(None);
        short.request_timeout_secs = 30;
        let cfg = build_serve_security(&short).unwrap();
        assert_eq!(cfg.request_timeout_secs, 30);
    }

    fn tls_fixture(name: &str) -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name)
    }

    #[test]
    fn build_serve_tls_returns_none_without_flags() {
        let args = serve_args(None);
        assert!(build_serve_tls(&args).unwrap().is_none());
    }

    #[test]
    fn build_serve_tls_requires_cert_and_key_together() {
        let cert = tls_fixture("server_cert.der");
        let key = tls_fixture("server_key_pkcs8.der");

        let mut cert_only = serve_args(None);
        cert_only.tls_cert = vec![cert.clone()];
        assert!(build_serve_tls(&cert_only).is_err());

        let mut key_only = serve_args(None);
        key_only.tls_key = Some(key);
        assert!(build_serve_tls(&key_only).is_err());
    }

    #[test]
    fn build_serve_tls_reads_and_validates_der_chain_and_key() {
        let cert = tls_fixture("server_cert.der");
        let ca = tls_fixture("ca_cert.der");
        let key = tls_fixture("server_key_pkcs8.der");

        let mut args = serve_args(None);
        args.tls_cert = vec![cert.clone(), ca];
        args.tls_key = Some(key);
        let tls = build_serve_tls(&args).unwrap().unwrap();
        assert_eq!(tls.cert_chain_der.len(), 2);
        assert_ne!(tls.private_key_der.len(), 0);
        let debug = format!("{tls:?}");
        assert!(debug.contains("<redacted>"), "{debug}");
        assert!(!debug.contains(&format!("{:?}", tls.private_key_der)));

        let mut missing_cert = serve_args(None);
        missing_cert.tls_cert = vec![std::path::PathBuf::from("/nonexistent/bitos-cert.der")];
        missing_cert.tls_key = Some(tls_fixture("server_key_pkcs8.der"));
        assert!(build_serve_tls(&missing_cert).is_err());

        let mut empty_cert = serve_args(None);
        let tmp =
            std::env::temp_dir().join(format!("bitos-ai-empty-cert-{}.der", std::process::id()));
        std::fs::write(&tmp, []).unwrap();
        empty_cert.tls_cert = vec![tmp.clone()];
        empty_cert.tls_key = Some(tls_fixture("server_key_pkcs8.der"));
        assert!(build_serve_tls(&empty_cert).is_err());
        let _ = std::fs::remove_file(&tmp);

        let mut invalid_key = serve_args(None);
        invalid_key.tls_cert = vec![cert];
        let bad_key =
            std::env::temp_dir().join(format!("bitos-ai-bad-key-{}.der", std::process::id()));
        std::fs::write(&bad_key, b"not-a-key").unwrap();
        invalid_key.tls_key = Some(bad_key.clone());
        assert!(build_serve_tls(&invalid_key).is_err());
        let _ = std::fs::remove_file(&bad_key);
    }

    #[test]
    fn build_serve_tls_accepts_pem_chain_and_mixed_formats() {
        let mut args = serve_args(None);
        args.tls_cert = vec![tls_fixture("server_chain.pem")];
        args.tls_key = Some(tls_fixture("server_key_pkcs8.pem"));
        let tls = build_serve_tls(&args).unwrap().unwrap();
        assert_eq!(tls.cert_chain_der.len(), 2);
        assert_eq!(
            tls.cert_chain_der,
            vec![
                std::fs::read(tls_fixture("server_cert.der")).unwrap(),
                std::fs::read(tls_fixture("ca_cert.der")).unwrap()
            ]
        );
        assert_eq!(
            tls.private_key_der,
            std::fs::read(tls_fixture("server_key_pkcs8.der")).unwrap()
        );

        let mut mixed = serve_args(None);
        mixed.tls_cert = vec![tls_fixture("server_cert.pem")];
        mixed.tls_key = Some(tls_fixture("server_key_pkcs8.der"));
        let tls = build_serve_tls(&mixed).unwrap().unwrap();
        assert_eq!(tls.cert_chain_der.len(), 1);

        let mut der_cert_pem_key = serve_args(None);
        der_cert_pem_key.tls_cert = vec![tls_fixture("server_cert.der")];
        der_cert_pem_key.tls_key = Some(tls_fixture("server_key_pkcs8.pem"));
        let tls = build_serve_tls(&der_cert_pem_key).unwrap().unwrap();
        assert_eq!(tls.cert_chain_der.len(), 1);
    }

    #[test]
    fn build_serve_tls_rejects_malformed_pem_and_unsupported_key() {
        let bad_cert =
            std::env::temp_dir().join(format!("bitos-ai-bad-tls-cert-{}.pem", std::process::id()));
        std::fs::write(
            &bad_cert,
            b"-----BEGIN CERTIFICATE-----\nnot-base64!!!\n-----END CERTIFICATE-----\n",
        )
        .unwrap();
        let mut args = serve_args(None);
        args.tls_cert = vec![bad_cert.clone()];
        args.tls_key = Some(tls_fixture("server_key_pkcs8.pem"));
        assert!(build_serve_tls(&args).is_err());
        let _ = std::fs::remove_file(&bad_cert);

        let mut pkcs1 = serve_args(None);
        pkcs1.tls_cert = vec![tls_fixture("server_cert.pem")];
        pkcs1.tls_key = Some(tls_fixture("server_key_pkcs1.pem"));
        let err = build_serve_tls(&pkcs1).unwrap_err();
        let message = format!("{err:#}");
        assert!(
            message.contains("openssl pkcs8 -topk8 -nocrypt"),
            "{message}"
        );
    }

    #[test]
    fn cli_parses_serve_tls_flags() {
        use clap::Parser;

        let cli = Cli::try_parse_from([
            "bitos-ai",
            "serve",
            "--tls-cert",
            "leaf.der,ca.der",
            "--tls-key",
            "key.der",
        ])
        .unwrap();
        match cli.command {
            Commands::Serve(s) => {
                assert_eq!(s.tls_cert.len(), 2);
                assert_eq!(s.tls_cert[0], std::path::PathBuf::from("leaf.der"));
                assert_eq!(s.tls_cert[1], std::path::PathBuf::from("ca.der"));
                assert_eq!(s.tls_key, Some(std::path::PathBuf::from("key.der")));
            }
            _ => panic!("expected serve command"),
        }
    }

    fn serve_temp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("bitos-serve-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn serve_tiny_config(vocab_size: usize) -> ModelConfig {
        ModelConfig {
            vocab_size,
            d_model: 32,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    fn save_serve_test_model(path: &std::path::Path, config: &ModelConfig, seed: u64) {
        let model = TransformerLM::new(config.clone(), seed).unwrap();
        let mut metadata = BTreeMap::new();
        config.insert_safetensors_metadata(&mut metadata).unwrap();
        model.save_safetensors(path, &metadata).unwrap();
    }

    fn serve_build_err(args: &ServeArgs) -> anyhow::Error {
        match build_serve_service(args) {
            Ok(_) => panic!("expected build_serve_service to fail"),
            Err(err) => err,
        }
    }

    #[test]
    fn build_serve_service_without_draft_uses_local_service() {
        let (svc, info) = build_serve_service(&serve_args(None)).unwrap();
        assert_eq!(svc.model_id(), "bitos-nano-demo");
        assert_eq!(info.target_model_name, "bitos-nano-demo");
        assert_eq!(info.tokenizer_kind, "byte");
        assert_eq!(info.model_kind, "f32");
        assert!(info.speculative.is_none());
    }

    #[test]
    fn build_serve_service_validates_draft_k() {
        for bad in [0_usize, 17] {
            let mut args = serve_args(None);
            args.draft_k = bad;
            args.draft_model = Some(std::path::PathBuf::from("never-loaded.btq"));
            let message = format!("{:#}", serve_build_err(&args));
            assert!(message.contains("--draft-k"), "{message}");
            assert!(message.contains("1 and 16"), "{message}");
        }

        for good in [1_usize, 16] {
            let mut args = serve_args(None);
            args.draft_k = good;
            assert!(build_serve_service(&args).is_ok());
        }
    }

    #[test]
    fn build_serve_service_rejects_missing_and_vocab_mismatched_draft() {
        let dir = serve_temp_dir("draft-errors");

        let missing = dir.join("missing.btq");
        let mut args = serve_args(None);
        args.draft_model = Some(missing.clone());
        let message = format!("{:#}", serve_build_err(&args));
        assert!(message.contains("failed to load draft model"), "{message}");
        assert!(message.contains("missing.btq"), "{message}");

        let draft_dir = dir.join("draft");
        std::fs::create_dir_all(&draft_dir).unwrap();
        let draft_config = serve_tiny_config(256);
        let draft_path = draft_dir.join("draft.safetensors");
        save_serve_test_model(&draft_path, &draft_config, 2);
        let bpe = BpeTokenizer::from_merges(Vec::new(), Vec::new()).unwrap();
        assert_eq!(bpe.vocab_size(), 256);
        bpe.save_json(&draft_dir.join("tokenizer.json")).unwrap();

        let mut args = serve_args(None);
        args.draft_model = Some(draft_path);
        let message = format!("{:#}", serve_build_err(&args));
        assert!(message.contains("vocab_size"), "{message}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_serve_service_with_valid_draft_serves_speculative_output() {
        let dir = serve_temp_dir("valid-draft");
        let config = serve_tiny_config(ByteLevelTokenizer::new().vocab_size());
        let target_path = dir.join("target.safetensors");
        let draft_path = dir.join("draft.safetensors");
        save_serve_test_model(&target_path, &config, 1);
        save_serve_test_model(&draft_path, &config, 2);

        let mut args = serve_args(None);
        args.model = Some(target_path.clone());
        args.draft_model = Some(draft_path.clone());
        args.draft_k = 4;

        let (svc, info) = build_serve_service(&args).unwrap();
        assert_eq!(svc.model_id(), target_path.display().to_string());
        assert_eq!(info.tokenizer_kind, "byte");
        let speculative = info.speculative.expect("speculative info");
        assert_eq!(speculative.draft_k, 4);
        assert_eq!(
            speculative.draft_model_name,
            draft_path.display().to_string()
        );

        let sampling = SamplingConfig {
            temperature: 0.0,
            max_new_tokens: 2,
            ..SamplingConfig::default()
        };
        let output = svc.complete("hi", &sampling).unwrap();
        assert!(output.prompt_tokens > 0);
        assert!(output.generated_tokens <= 2);
        assert_eq!(output.generated_tokens, output.token_ids.len());

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod cli_config_tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    fn temp_config(contents: &str) -> PathBuf {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "bitos-ai-main-config-{}-{nanos}-{seq}.toml",
            std::process::id()
        ));
        std::fs::write(&path, contents).unwrap();
        path
    }

    #[test]
    fn resolve_cli_loads_config_and_cli_flags_win() {
        let path = temp_config(
            "[training]\nstage = \"sft\"\nlearning_rate = 0.05\nmax_steps = 7\n[model]\npreset = \"small\"\n",
        );
        let matches = Cli::command()
            .try_get_matches_from([
                "bitos-ai",
                "--config",
                path.to_str().unwrap(),
                "train",
                "--lr",
                "0.2",
            ])
            .unwrap();
        let (cli, loaded) = resolve_cli(&matches).unwrap();
        assert!(loaded.is_some());
        match &cli.command {
            Commands::Train(t) => {
                assert!(matches!(t.stage, cli::TrainStageArg::Sft));
                assert!(matches!(t.preset, cli::PresetArg::Small));
                assert_eq!(t.max_steps, 7);
                assert!((t.lr - 0.2).abs() < 1e-6);
            }
            other => panic!("expected train command, got {other:?}"),
        }
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn resolve_cli_rejects_missing_or_invalid_explicit_config() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let missing = std::env::temp_dir().join(format!("bitos-ai-missing-{nanos}.toml"));
        let matches = Cli::command()
            .try_get_matches_from(["bitos-ai", "--config", missing.to_str().unwrap(), "info"])
            .unwrap();
        assert!(resolve_cli(&matches).is_err());

        let invalid = temp_config("[device]\nbackend = \"quantum\"\n");
        let matches = Cli::command()
            .try_get_matches_from(["bitos-ai", "--config", invalid.to_str().unwrap(), "info"])
            .unwrap();
        let err = resolve_cli(&matches).unwrap_err();
        assert!(err.to_string().contains("failed to load config"));
        let _ = std::fs::remove_file(invalid);
    }
}
