//! `bitos-ai` CLI binary composition root (T-08.4).

mod agent;
mod build_info;
mod chat;
mod cli;
#[cfg_attr(not(feature = "p2p-quic"), allow(dead_code))]
mod cluster;
mod cmd_bench;
mod cmd_blossom;
mod cmd_config;
mod cmd_data;
mod cmd_doctor;
mod cmd_embed;
mod cmd_hub;
mod cmd_lora;
mod cmd_marketplace;
mod cmd_model;
mod cmd_nostr;
mod cmd_p2p;
mod cmd_quantize;
mod cmd_service;
mod cmd_sidecar;
mod cmd_train;
mod cmd_worker;
mod config;
mod download;
mod eval_gate;
mod model_io;
#[cfg(any(feature = "http", feature = "p2p-quic", test))]
mod pem_io;
#[cfg(feature = "http")]
mod spec_service;
mod support_bundle;
mod tty;

use anyhow::{Context, Result, bail};
use bitos_ai_backend::{Backend, CpuBackend};
use bitos_ai_core::{DType, Shape};
use bitos_ai_model::ModelConfig;
use bitos_ai_tokenizer::{BpeTrainer, BpeTrainerConfig, Tokenizer};
use clap::{CommandFactory, FromArgMatches, parser::ValueSource};

use crate::cli::{
    Cli, Commands, CompletionArgs, CompletionShellArg, DataAction, HubAction, NostrAction,
    TokenizerAction,
};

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
            "version": build_info::VERSION,
            "build": {
                "commit": build_info::COMMIT,
                "date": build_info::BUILD_DATE,
                "target": build_info::TARGET,
                "profile": build_info::PROFILE,
                "features": build_info::FEATURES,
            },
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
        build_info::LONG_VERSION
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
fn parse_scoped_api_key(entry: &str) -> Option<bitos_ai_api::NamedApiKey> {
    use bitos_ai_api::{ApiScope, NamedApiKey};

    let mut parts = entry.splitn(3, ':');
    let (Some(name), Some(scope_spec), Some(secret)) = (parts.next(), parts.next(), parts.next())
    else {
        return None;
    };
    if name.is_empty() || secret.is_empty() {
        return None;
    }
    if !name
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return None;
    }
    let mut scopes = Vec::new();
    for token in scope_spec
        .split('+')
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if token == "*" {
            for scope in ApiScope::all_non_admin() {
                if !scopes.contains(scope) {
                    scopes.push(*scope);
                }
            }
        } else {
            // Not a recognizable scoped-key specification; treat as a plain secret.
            let scope = ApiScope::parse(token)?;
            if !scopes.contains(&scope) {
                scopes.push(scope);
            }
        }
    }
    if scopes.is_empty() {
        return None;
    }
    Some(NamedApiKey {
        name: name.to_owned(),
        key: secret.to_owned(),
        scopes,
    })
}

#[cfg(feature = "http")]
fn build_serve_security(args: &cli::ServeArgs) -> Result<bitos_ai_api::SecurityConfig> {
    use bitos_ai_api::SecurityConfig;

    let mut bearer_api_keys = Vec::new();
    let mut named_api_keys = Vec::new();
    if let Some(raw) = args.api_key.as_deref() {
        for entry in raw.split(',').map(str::trim).filter(|key| !key.is_empty()) {
            if let Some(named) = parse_scoped_api_key(entry) {
                if !named_api_keys
                    .iter()
                    .any(|existing: &bitos_ai_api::NamedApiKey| {
                        existing.name == named.name && existing.key == named.key
                    })
                {
                    named_api_keys.push(named);
                }
            } else if !bearer_api_keys
                .iter()
                .any(|existing: &String| existing.as_str() == entry)
            {
                bearer_api_keys.push(entry.to_owned());
            }
        }
        if bearer_api_keys.is_empty() && named_api_keys.is_empty() {
            bail!("--api-key must contain at least one non-empty key when provided");
        }
    }

    let mut admin_api_keys = Vec::new();
    if let Some(raw) = args.admin_key.as_deref() {
        for key in raw.split(',').map(str::trim).filter(|key| !key.is_empty()) {
            if !admin_api_keys
                .iter()
                .any(|existing: &String| existing.as_str() == key)
            {
                admin_api_keys.push(key.to_owned());
            }
        }
        if admin_api_keys.is_empty() {
            bail!("--admin-key must contain at least one non-empty key when provided");
        }
    }

    if args.rate_limit_rpm == Some(0) {
        bail!("--rate-limit-rpm must be > 0 when provided");
    }
    if args.queue_timeout_secs == Some(0) {
        bail!("--queue-timeout-secs must be > 0 when provided");
    }
    if args.max_loaded_models == Some(0) {
        bail!("--max-loaded-models must be > 0 when provided");
    }
    let mut cors_candidates = args.cors_allow_origins.clone();
    if args.dashboard_dev_cors {
        cors_candidates.push(bitos_ai_api::DASHBOARD_DEV_ORIGIN.to_owned());
    }
    cors_candidates.extend(args.dashboard_origins.iter().cloned());
    let mut cors_allow_origins = Vec::new();
    for raw in &cors_candidates {
        let origin = raw.trim();
        if origin.is_empty() {
            continue;
        }
        if origin != "*" && !origin.starts_with("http://") && !origin.starts_with("https://") {
            bail!(
                "--cors-allow-origins/--dashboard-origins entries must be `*` or start with http:// or https:// (got `{origin}`)"
            );
        }
        if !cors_allow_origins
            .iter()
            .any(|existing: &String| existing.eq_ignore_ascii_case(origin))
        {
            cors_allow_origins.push(origin.to_owned());
        }
    }

    Ok(SecurityConfig {
        bearer_api_keys,
        named_api_keys,
        admin_api_keys,
        cors_allow_origins,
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
    if !args.cluster_peers.is_empty() {
        return build_cluster_serve_service(args);
    }
    build_serve_service_for(
        args.model.as_deref(),
        args.tokenizer.as_deref(),
        args.draft_model.as_deref(),
        args.draft_k,
        "bitos-nano-demo",
        args.lora_adapter.as_deref(),
    )
}

#[cfg(feature = "http")]
#[allow(clippy::too_many_lines)]
fn build_cluster_serve_service(
    args: &cli::ServeArgs,
) -> Result<(
    std::sync::Arc<dyn bitos_ai_api::InferenceService>,
    ServeServiceInfo,
)> {
    #[cfg(not(feature = "p2p-quic"))]
    {
        let _ = args;
        bail!("serve --cluster-peers requires rebuilding `bitos-ai` with `--features p2p-quic`");
    }
    #[cfg(feature = "p2p-quic")]
    {
        use crate::model_io::{LoadedLocalModel, load_local_model_with_adapter};
        use bitos_ai_api::{InferenceService, LocalInferenceService};
        use bitos_ai_net::p2p::{
            ActivationCodec, PipelineStage, RemotePipeline, RemotePipelineModel,
        };
        use std::sync::Arc;

        if !(1..=16).contains(&args.draft_k) {
            bail!(
                "`--draft-k` must be between 1 and 16 (got {})",
                args.draft_k
            );
        }
        if args.draft_model.is_some() {
            bail!("`--draft-model` is not supported together with `--cluster-peers`");
        }
        let peers = cluster::parse_cluster_peers(&args.cluster_peers)?;
        let loaded = load_local_model_with_adapter(
            args.model.as_deref(),
            args.tokenizer.as_deref(),
            "bitos-nano-demo",
            args.lora_adapter.as_deref(),
        )?;
        let LoadedLocalModel {
            config,
            model,
            tokenizer,
            model_name,
        } = loaded;
        let dense = model.dequantize_f32()?;
        let total_layers = config.n_layers;
        let local_id = format!("serve-{}", std::process::id());
        let bind = args
            .p2p_bind
            .clone()
            .unwrap_or_else(|| "127.0.0.1:0".to_owned());
        let transport = cluster::bind_transport(
            &local_id,
            &bind,
            &args.p2p_server_name,
            &args.p2p_cert,
            args.p2p_key.as_deref(),
            &args.p2p_ca,
            &[],
        )?;
        for peer in &peers {
            transport
                .register_ticket(&peer.ticket)
                .with_context(|| format!("failed to register cluster peer `{}`", peer.node_id))?;
        }
        let local_end = peers
            .iter()
            .map(|peer| peer.layers.start)
            .min()
            .unwrap_or(total_layers);
        if local_end == 0 || local_end >= total_layers {
            bail!(
                "invalid cluster layer split: local layers 0..{local_end} must be a non-empty prefix of the {total_layers}-layer model"
            );
        }
        let local_stage =
            PipelineStage::from_model(local_id.clone(), &dense, 0..local_end, true, false)
                .map_err(anyhow::Error::from)?;
        let remote_stages: Vec<(String, std::ops::Range<usize>)> = peers
            .iter()
            .map(|peer| (peer.node_id.clone(), peer.layers.clone()))
            .collect();
        let local_addr = transport
            .local_addr()
            .context("failed to read cluster QUIC bind address")?
            .to_string();
        let pipeline = RemotePipeline::new(
            local_id,
            local_addr,
            local_stage,
            remote_stages,
            Arc::new(transport),
            ActivationCodec::F32,
            total_layers,
        )
        .map_err(anyhow::Error::from)?;
        let remote_model: Arc<dyn bitos_ai_infer::InferenceModel> =
            Arc::new(RemotePipelineModel::new(config, pipeline));
        let tokenizer = Arc::new(tokenizer);
        let tokenizer_kind = tokenizer.kind();
        let service: Arc<dyn InferenceService> = Arc::new(LocalInferenceService::new(
            model_name.clone(),
            remote_model,
            tokenizer,
        ));
        Ok((
            service,
            ServeServiceInfo {
                target_model_name: model_name,
                tokenizer_kind,
                model_kind: "pipeline",
                speculative: None,
            },
        ))
    }
}

#[cfg(feature = "http")]
#[allow(clippy::too_many_arguments)]
fn build_serve_service_for(
    model_path: Option<&std::path::Path>,
    tokenizer_path: Option<&std::path::Path>,
    draft_model_path: Option<&std::path::Path>,
    draft_k: usize,
    default_demo_name: &str,
    lora_adapter: Option<&std::path::Path>,
) -> Result<(
    std::sync::Arc<dyn bitos_ai_api::InferenceService>,
    ServeServiceInfo,
)> {
    use std::sync::Arc;

    use bitos_ai_api::{InferenceService, LocalInferenceService};

    use crate::model_io::{LoadedLocalModel, load_local_model, load_local_model_with_adapter};
    use crate::spec_service::SpeculativeInferenceService;

    if !(1..=16).contains(&draft_k) {
        bail!("`--draft-k` must be between 1 and 16 (got {draft_k})");
    }

    let loaded =
        load_local_model_with_adapter(model_path, tokenizer_path, default_demo_name, lora_adapter)?;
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
        if let Some(draft_path) = draft_model_path {
            let draft_loaded =
                load_local_model(Some(draft_path), tokenizer_path, "bitos-nano-serve-draft")
                    .with_context(|| {
                        format!("failed to load draft model {}", draft_path.display())
                    })?;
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
                draft_k,
            )
            .context("failed to initialize speculative inference service")?;
            let info = ServeSpeculativeInfo {
                draft_k,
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

/// CLI-side [`bitos_ai_api::ModelLoader`] that resolves models from the local
/// store (or direct paths) and attaches optional `.btla` adapters.
#[cfg(feature = "http")]
struct ServeModelLoader {
    tokenizer: Option<std::path::PathBuf>,
    draft_model: Option<std::path::PathBuf>,
    draft_k: usize,
    default_demo_name: String,
    default_model_was_demo: bool,
}

#[cfg(feature = "http")]
impl bitos_ai_api::ModelLoader for ServeModelLoader {
    fn load_model(
        &self,
        model_id: &str,
        lora_adapter: Option<&std::path::Path>,
    ) -> bitos_ai_api::ApiResult<std::sync::Arc<dyn bitos_ai_api::InferenceService>> {
        use bitos_ai_api::{ApiError, InferenceService};

        let path = std::path::Path::new(model_id);
        let is_file = path.is_file();
        let registered = bitos_ai_store::Store::resolve()
            .get_model(model_id)
            .ok()
            .flatten()
            .is_some();
        let is_demo_default =
            self.default_model_was_demo && model_id == self.default_demo_name.as_str();
        if !is_file && !registered && !is_demo_default {
            return Err(ApiError::ModelNotFound(model_id.to_owned()));
        }
        if let Some(adapter) = lora_adapter
            && !adapter.is_file()
        {
            return Err(ApiError::BadRequest(format!(
                "LoRA adapter file does not exist: {}",
                adapter.display()
            )));
        }
        let model_path = if is_demo_default && !is_file && !registered {
            None
        } else {
            Some(path)
        };
        let (service, _info): (std::sync::Arc<dyn InferenceService>, ServeServiceInfo) =
            build_serve_service_for(
                model_path,
                self.tokenizer.as_deref(),
                self.draft_model.as_deref(),
                self.draft_k,
                &self.default_demo_name,
                lora_adapter,
            )
            .map_err(|err| {
                ApiError::Server(format!("failed to load model `{model_id}`: {err:#}"))
            })?;
        Ok(service)
    }
}

#[cfg(feature = "http")]
fn print_serve_security_summary(args: &cli::ServeArgs, security: &bitos_ai_api::SecurityConfig) {
    let rate_limit_summary = security
        .rate_limit_rpm
        .map_or_else(|| "disabled".to_owned(), |rpm| rpm.to_string());
    let concurrency_summary = args
        .max_concurrent_requests
        .map_or_else(|| "unlimited".to_owned(), |limit| limit.to_string());
    let max_queue = args.max_queue.unwrap_or(0);
    let queue_timeout_secs = args.queue_timeout_secs.unwrap_or(30);
    let ws_summary = if args.enable_ws { "on" } else { "off" };
    println!(
        "Auth: bearer_keys={}, named_keys={}, admin_keys={}, nip98={}; cors_origins={}; rate_limit_rpm={}; request_timeout_secs={}; max_concurrent_requests={}; max_queue={}; queue_timeout_secs={}; max_body_bytes={}; shutdown_grace_secs={}; ws={ws_summary}",
        security.bearer_api_keys.len(),
        security.named_api_keys.len(),
        security.admin_api_keys.len(),
        security.enable_nip98_auth,
        security.cors_allow_origins.len(),
        rate_limit_summary,
        security.request_timeout_secs,
        concurrency_summary,
        max_queue,
        queue_timeout_secs,
        args.max_body_bytes,
        args.shutdown_grace_secs
    );
}

/// Build the node-status snapshot reported by `GET /v1/node/status` for `serve`.
///
/// `serve` does not start a relay pool or a worker idle-guard loop, so only
/// identity and configured relay metadata are populated. Configured relays are
/// reported as `disconnected` because no relay connections are opened here.
#[cfg(feature = "http")]
fn build_serve_node_status(config: Option<&config::AppConfig>) -> bitos_ai_api::NodeStatusSnapshot {
    build_serve_node_status_with(config, |name| std::env::var(name).ok())
}

#[cfg(feature = "http")]
fn build_serve_node_status_with(
    config: Option<&config::AppConfig>,
    env_lookup: impl FnOnce(&str) -> Option<String>,
) -> bitos_ai_api::NodeStatusSnapshot {
    bitos_ai_api::NodeStatusSnapshot {
        npub: resolve_serve_npub_with(config, env_lookup),
        // No worker idle-guard runtime is attached to the HTTP server.
        worker: None,
        relays: serve_relay_statuses(config),
    }
}

/// Resolve the public node `npub` from the configured Nostr secret env var.
///
/// Only the public `npub` is retained; the secret key never leaves this
/// function and parser errors are not surfaced in logs or responses.
#[cfg(feature = "http")]
fn resolve_serve_npub_with(
    config: Option<&config::AppConfig>,
    env_lookup: impl FnOnce(&str) -> Option<String>,
) -> Option<String> {
    let env_name = config
        .map(|cfg| cfg.network.nostr.nsec_env.trim())
        .filter(|name| !name.is_empty())
        .unwrap_or("BITOS_AI_NOSTR_NSEC");
    let raw = env_lookup(env_name)?;
    public_npub_from_nsec(&raw, env_name)
}

#[cfg(feature = "http")]
fn public_npub_from_nsec(raw: &str, env_name: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    #[cfg(feature = "nostr")]
    {
        let Ok(keys) = bitos_ai_net::nostr::NostrKeypair::from_nsec(trimmed) else {
            // Rule #13: never log the raw value or parser error details.
            tracing::warn!(
                env = %env_name,
                "ignoring invalid Nostr secret key for node status (expected nsec1...)"
            );
            return None;
        };
        match keys.npub() {
            Ok(npub) => {
                let sanitized = bitos_ai_api::sanitize_public_npub(&npub);
                if sanitized.is_none() {
                    tracing::warn!(
                        env = %env_name,
                        "derived node npub was rejected by the node status sanitizer"
                    );
                }
                sanitized
            }
            Err(err) => {
                tracing::warn!(
                    env = %env_name,
                    error = %err,
                    "failed to encode node npub for node status"
                );
                None
            }
        }
    }
    #[cfg(not(feature = "nostr"))]
    {
        let _ = (trimmed, env_name);
        None
    }
}

#[cfg(feature = "http")]
fn serve_relay_statuses(config: Option<&config::AppConfig>) -> Vec<bitos_ai_api::RelayStatusItem> {
    use bitos_ai_api::{RelayConnectionStatus, RelayStatusItem};

    let Some(config) = config else {
        return Vec::new();
    };
    let mut items: Vec<RelayStatusItem> = Vec::new();
    for raw in &config.network.nostr.relays {
        let url = raw.trim();
        if !(url.starts_with("ws://") || url.starts_with("wss://")) {
            continue;
        }
        if items.iter().any(|item| item.url == url) {
            continue;
        }
        items.push(RelayStatusItem {
            url: url.to_owned(),
            // `serve` does not connect a relay pool; configured relays are idle.
            status: RelayConnectionStatus::Disconnected,
            attempt: 0,
            consecutive_failures: 0,
            last_error: None,
        });
    }
    items
}

#[cfg(feature = "http")]
#[allow(clippy::too_many_lines)]
fn run_serve(args: &cli::ServeArgs, loaded_config: Option<&config::AppConfig>) -> Result<()> {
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
    let max_queue = args.max_queue.unwrap_or(0);
    let queue_timeout_secs = args.queue_timeout_secs.unwrap_or(30);
    let max_loaded_models = args.max_loaded_models.unwrap_or(1).max(1);
    let keep_alive_secs = args.keep_alive_secs.unwrap_or(0);
    print_serve_security_summary(args, &security);
    println!(
        "Multi-model runtime: max_loaded_models={max_loaded_models}; keep_alive_secs={keep_alive_secs}; lora_adapter={}",
        args.lora_adapter
            .as_deref()
            .map_or_else(|| "none".to_owned(), |path| path.display().to_string())
    );
    let mut state = AppState::new(std::sync::Arc::clone(&svc))
        .with_store(bitos_ai_store::Store::resolve())
        .with_node_status(build_serve_node_status(loaded_config))
        .with_ws_enabled(args.enable_ws)
        .with_readiness(bitos_ai_api::Readiness::Loading)
        .with_max_body_bytes(args.max_body_bytes)
        .with_readiness_delay_ms(args.ready_delay_ms)
        .with_shutdown_grace_secs(args.shutdown_grace_secs)
        .with_metrics_enabled(args.enable_metrics);
    if let Some(limit) = args.max_concurrent_requests {
        state = state.with_max_concurrent_requests(limit);
    }
    if max_queue > 0 {
        state = state.with_bounded_queue(max_queue, queue_timeout_secs);
    }
    let loader = std::sync::Arc::new(ServeModelLoader {
        tokenizer: args.tokenizer.clone(),
        draft_model: args.draft_model.clone(),
        draft_k: args.draft_k,
        default_demo_name: "bitos-nano-demo".to_owned(),
        default_model_was_demo: args.model.is_none(),
    });
    let runtime = std::sync::Arc::new(bitos_ai_api::ModelRuntime::new(
        info.target_model_name.clone(),
        svc,
        loader,
        max_loaded_models,
        (keep_alive_secs > 0).then(|| std::time::Duration::from_secs(keep_alive_secs)),
        state.metrics(),
    ));
    let state = state.with_model_runtime(runtime);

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
fn run_serve(args: &cli::ServeArgs, loaded_config: Option<&config::AppConfig>) -> Result<()> {
    let _ = (args, loaded_config);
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

#[allow(clippy::too_many_lines)]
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
    let status_line = format!(
        "Loaded model: {} (tokenizer={}, model_kind={}, suite={})",
        loaded.model_name,
        loaded.tokenizer().kind(),
        loaded.model.kind(),
        suite.name
    );
    if args.json {
        eprintln!("{status_line}");
    } else {
        println!("{status_line}");
    }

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

    let gate_active = args.gate
        || args.gate_max_ppl.is_some()
        || args.gate_max_loss.is_some()
        || args.gate_min_records != 1
        || args.gate_dataset != std::path::Path::new(crate::eval_gate::DEFAULT_GATE_DATASET);
    let gate_report = if gate_active {
        let policy = bitos_ai_train::EvalGatePolicy {
            min_samples: args.gate_min_records,
            max_mean_nll: args.gate_max_loss,
            max_perplexity: args.gate_max_ppl,
        };
        Some(
            crate::eval_gate::run_held_out_gate(&loaded, &args.gate_dataset, &policy)
                .context("held-out evaluation gate failed")?,
        )
    } else {
        None
    };

    if let Some(output) = &args.output {
        let payload = if let Some(gate) = &gate_report {
            serde_json::json!({
                "model_id": loaded.model_name,
                "suite_report": report,
                "gate_report": gate,
            })
        } else {
            serde_json::to_value(&report).context("failed to serialize evaluation report")?
        };
        let json = serde_json::to_string_pretty(&payload)
            .context("failed to serialize evaluation report JSON")?;
        if let Some(parent) = output.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("failed to create output directory {}", parent.display())
            })?;
        }
        std::fs::write(output, json)
            .with_context(|| format!("failed to write evaluation report {}", output.display()))?;
        if args.json {
            eprintln!("Wrote evaluation report: {}", output.display());
        } else {
            println!("Wrote evaluation report: {}", output.display());
        }
    }

    if args.json {
        if let Some(gate) = &gate_report {
            let payload = serde_json::json!({
                "model_id": loaded.model_name,
                "suite_report": report,
                "gate_report": gate,
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&payload)
                    .context("failed to serialize evaluation report JSON")?
            );
        } else {
            println!("{}", report.to_json_pretty()?);
        }
    } else {
        println!("{}", report.to_markdown());
        if let Some(gate) = &gate_report {
            println!("{}", gate.to_markdown());
        }
    }

    if let Some(gate) = &gate_report
        && !gate.passed
    {
        bail!(
            "held-out evaluation gate failed with {} violation(s): {}",
            gate.violations.len(),
            gate.violations.join("; ")
        );
    }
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
        Commands::Serve(args) => run_serve(args, loaded_config.as_ref())?,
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
            DataAction::Transform { .. } => cmd_service::run_data_transform_action(action)?,
        },
        Commands::Train(args) => cmd_train::run_train(args)?,
        Commands::Eval(args) => run_eval(args)?,
        Commands::Quantize(args) => cmd_quantize::run_quantize(args)?,
        Commands::Chat(args) => chat::run_chat(args)?,
        Commands::Embed(args) => cmd_embed::run_embed(args)?,
        Commands::Nostr { action } => match action {
            NostrAction::Dvm {
                relays,
                nsec,
                kind_request,
                kind_result,
                kind_feedback,
                model,
                tokenizer,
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
                tokenizer.as_deref(),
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
        Commands::Completion(args) => run_completion(args),
    }

    Ok(())
}

fn run_completion(args: &CompletionArgs) {
    let shell = match args.shell {
        CompletionShellArg::Bash => clap_complete::Shell::Bash,
        CompletionShellArg::Zsh => clap_complete::Shell::Zsh,
        CompletionShellArg::Fish => clap_complete::Shell::Fish,
        CompletionShellArg::Powershell => clap_complete::Shell::PowerShell,
    };
    let mut command = Cli::command();
    clap_complete::generate(shell, &mut command, "bitos-ai", &mut std::io::stdout());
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
            cluster_peers: Vec::new(),
            p2p_bind: None,
            p2p_cert: Vec::new(),
            p2p_key: None,
            p2p_ca: Vec::new(),
            p2p_server_name: "localhost".to_owned(),
            api_key: api_key.map(str::to_owned),
            admin_key: None,
            cors_allow_origins: Vec::new(),
            dashboard_origins: Vec::new(),
            dashboard_dev_cors: false,
            max_queue: None,
            queue_timeout_secs: None,
            max_loaded_models: None,
            keep_alive_secs: None,
            lora_adapter: None,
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
            ready_delay_ms: 0,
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
    fn parses_named_scoped_and_admin_keys() {
        let mut args = serve_args(Some(
            "legacy-key, ci:chat+models:ci-secret, wild: *:wild-secret, root:admin:root-secret",
        ));
        args.admin_key = Some(" admin-a , admin-b , admin-a ".to_owned());
        let cfg = build_serve_security(&args).unwrap();
        assert_eq!(cfg.bearer_api_keys, vec!["legacy-key"]);
        assert_eq!(cfg.named_api_keys.len(), 3);
        assert_eq!(cfg.named_api_keys[0].name, "ci");
        assert_eq!(cfg.named_api_keys[0].key, "ci-secret");
        assert_eq!(
            cfg.named_api_keys[0].scopes,
            vec![bitos_ai_api::ApiScope::Chat, bitos_ai_api::ApiScope::Models]
        );
        assert!(
            cfg.named_api_keys[1]
                .scopes
                .contains(&bitos_ai_api::ApiScope::Chat)
        );
        assert_eq!(
            cfg.named_api_keys[2].scopes,
            vec![bitos_ai_api::ApiScope::Admin]
        );
        assert_eq!(cfg.admin_api_keys, vec!["admin-a", "admin-b"]);
        assert!(cfg.auth_enabled());
        let debug = format!("{cfg:?}");
        assert!(!debug.contains("ci-secret"));
        assert!(!debug.contains("root-secret"));
        assert!(!debug.contains("admin-a"));

        let mut blank_admin = serve_args(None);
        blank_admin.admin_key = Some(" , ".to_owned());
        assert!(build_serve_security(&blank_admin).is_err());

        // A colon-containing legacy secret that does not parse as scoped stays plain.
        let plain = build_serve_security(&serve_args(Some("https://token.example"))).unwrap();
        assert_eq!(plain.bearer_api_keys, vec!["https://token.example"]);
        assert!(plain.named_api_keys.is_empty());
    }

    #[test]
    fn validates_cors_allowlist_and_queue_timeout() {
        let mut args = serve_args(None);
        args.cors_allow_origins = vec![
            " https://app.example ".to_owned(),
            "https://app.example".to_owned(),
            "http://localhost:3000".to_owned(),
        ];
        let cfg = build_serve_security(&args).unwrap();
        assert_eq!(
            cfg.cors_allow_origins,
            vec!["https://app.example", "http://localhost:3000"]
        );

        let mut invalid = serve_args(None);
        invalid.cors_allow_origins = vec!["app.example".to_owned()];
        assert!(build_serve_security(&invalid).is_err());

        let mut dashboard = serve_args(None);
        dashboard.dashboard_dev_cors = true;
        dashboard.dashboard_origins = vec![
            "https://dash.example".to_owned(),
            "http://localhost:5173".to_owned(),
        ];
        let cfg = build_serve_security(&dashboard).unwrap();
        assert_eq!(
            cfg.cors_allow_origins,
            vec!["http://localhost:5173", "https://dash.example"]
        );

        let mut zero_timeout = serve_args(None);
        zero_timeout.queue_timeout_secs = Some(0);
        assert!(build_serve_security(&zero_timeout).is_err());

        let mut with_queue = serve_args(None);
        with_queue.max_queue = Some(64);
        with_queue.queue_timeout_secs = Some(15);
        let cfg = build_serve_security(&with_queue).unwrap();
        assert_eq!(cfg.request_timeout_secs, 120);

        let mut zero_models = serve_args(None);
        zero_models.max_loaded_models = Some(0);
        assert!(build_serve_security(&zero_models).is_err());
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

    #[test]
    fn completion_scripts_generate_for_all_supported_shells() {
        for shell in [
            clap_complete::Shell::Bash,
            clap_complete::Shell::Zsh,
            clap_complete::Shell::Fish,
            clap_complete::Shell::PowerShell,
        ] {
            let mut command = Cli::command();
            let mut buffer = Vec::new();
            clap_complete::generate(shell, &mut command, "bitos-ai", &mut buffer);
            let text = String::from_utf8(buffer).expect("completion script is UTF-8");
            assert!(
                text.contains("bitos-ai"),
                "completion script for {shell:?} must reference the binary name"
            );
            assert!(
                text.contains("serve"),
                "completion script for {shell:?} must include subcommands"
            );
        }
    }

    #[test]
    fn long_version_includes_build_provenance() {
        let command = Cli::command();
        let version = command.get_long_version();
        let version = version.expect("long version configured");
        assert!(version.contains(build_info::VERSION));
        assert!(version.contains(build_info::TARGET));
        assert!(version.contains("commit "));
        assert!(version.contains("features:"));
    }
}

#[cfg(all(test, feature = "http"))]
mod serve_node_status_tests {
    use super::*;
    use crate::config::AppConfig;
    use bitos_ai_api::{RelayConnectionStatus, sanitize_public_npub};

    #[test]
    fn serve_node_status_is_honest_without_config_or_credentials() {
        let snapshot = build_serve_node_status_with(None, |_| None);
        assert!(snapshot.npub.is_none());
        assert!(snapshot.worker.is_none());
        assert_eq!(snapshot.relays.len(), 0);
    }

    #[cfg(feature = "nostr")]
    #[test]
    fn serve_node_status_exposes_only_public_npub_from_configured_env() {
        use bitos_ai_net::nostr::NostrKeypair;

        let keys = NostrKeypair::generate_seeded(77);
        let nsec = keys.nsec().unwrap();
        let expected_npub = keys.npub().unwrap();
        assert!(sanitize_public_npub(&expected_npub).is_some());

        let mut cfg = AppConfig::default();
        cfg.network.nostr.nsec_env = "CUSTOM_NOSTR_NSEC".to_owned();
        cfg.network.nostr.relays = vec![
            "wss://relay.example".to_owned(),
            "ws://relay2.example".to_owned(),
        ];

        let snapshot = build_serve_node_status_with(Some(&cfg), |name| {
            (name == "CUSTOM_NOSTR_NSEC").then(|| nsec.clone())
        });

        assert_eq!(snapshot.npub.as_deref(), Some(expected_npub.as_str()));
        assert!(snapshot.worker.is_none());
        assert_eq!(snapshot.relays.len(), 2);
        assert!(
            snapshot
                .relays
                .iter()
                .all(|relay| relay.status == RelayConnectionStatus::Disconnected)
        );
        let rendered = format!("{snapshot:?}");
        assert!(!rendered.contains(&nsec), "snapshot leaked nsec secret");
        assert!(!rendered.contains("nsec1"), "snapshot leaked nsec marker");
    }

    #[test]
    fn serve_node_status_ignores_invalid_and_empty_secrets() {
        let invalid = "nsec1definitely-not-a-valid-secret";
        for raw in [Some(invalid), Some("   "), None] {
            let snapshot = build_serve_node_status_with(None, |_| raw.map(str::to_owned));
            assert!(snapshot.npub.is_none());
            let rendered = format!("{snapshot:?}");
            assert!(!rendered.contains(invalid), "snapshot leaked raw secret");
            assert!(!rendered.contains("nsec1"), "snapshot leaked nsec marker");
        }
    }

    #[test]
    fn serve_node_status_reports_configured_relays_as_disconnected_and_deduped() {
        let mut cfg = AppConfig::default();
        cfg.network.nostr.relays = vec![
            " wss://relay.example ".to_owned(),
            "https://not-a-relay.example".to_owned(),
            "wss://relay.example".to_owned(),
            "  ".to_owned(),
            "ws://relay2.example".to_owned(),
        ];

        let snapshot = build_serve_node_status_with(Some(&cfg), |_| None);
        let urls: Vec<&str> = snapshot
            .relays
            .iter()
            .map(|relay| relay.url.as_str())
            .collect();
        assert_eq!(urls, vec!["wss://relay.example", "ws://relay2.example"]);
        assert!(snapshot.relays.iter().all(|relay| relay.status
            == RelayConnectionStatus::Disconnected
            && relay.attempt == 0
            && relay.consecutive_failures == 0
            && relay.last_error.is_none()));
    }
}
