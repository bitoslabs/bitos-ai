//! `bitos-ai lora` — LoRA Swarm adapter publish/list/pull/fetch and merge CLI
//! (Linear / TIES / DARE).
//!
//! Reads `.btla` adapters produced by `bitos-ai train --lora-rank --adapter-out`,
//! publishes/fetches them over the Nostr + Blossom Hub protocol, merges them into
//! dense weight deltas keyed by model weight names, and either writes the dense
//! delta map (`.safetensors`) or applies it to a base model.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use bitos_ai_core::{Tensor, Var};
use bitos_ai_model::{TransformerLM, load_safetensors_auto, save_safetensors};
use bitos_ai_net::nostr::{
    BlossomClient, HttpBlossomTransport, HubArtifactManifest, HubClient, NostrKeypair, RelayPool,
    WebSocketRelayTransport,
};
use bitos_ai_net::p2p::{
    ActivationCodec, DareConfig, LinearMergeConfig, LoraAdapter, LoraHubMetadata, LoraMergeMethod,
    LoraSwarmClient, MergedLoraDelta, TiesConfig, merge_lora_adapters,
};
use serde::Serialize;

use crate::cli::{
    LoraAction, LoraFetchArgs, LoraListArgs, LoraMergeArgs, LoraMergeCliArgs, LoraMergeMethodArg,
    LoraPublishArgs, LoraPullArgs,
};

type SwarmClient = LoraSwarmClient<WebSocketRelayTransport, HttpBlossomTransport>;

/// Relay-only operations never touch Blossom; an inert placeholder endpoint
/// satisfies the generic [`HubClient`] type without opening any network connection.
const LIST_PLACEHOLDER_BLOSSOM: &str = "http://127.0.0.1:1";

const DELTA_FORMAT_VERSION: &str = "1";

const META_METHOD: &str = "lora_merge_method";
const META_SOURCE_ADAPTERS: &str = "lora_source_adapters";
const META_BASE_MODEL: &str = "lora_base_model";
const META_L2_NORM: &str = "lora_delta_l2_norm";
const META_FORMAT_VERSION: &str = "lora_delta_format_version";

const EXPECTED_MODULE_CONVENTION: &str =
    "model.layers.<i>.self_attn.{q_proj,k_proj,v_proj,o_proj}.weight";

/// Machine-readable summary emitted by `bitos-ai lora merge` (and `--json`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LoraMergeSummary {
    pub method: String,
    pub source_adapters: Vec<String>,
    pub base_model: Option<String>,
    pub modules: usize,
    pub l2_norm: f32,
    pub output: String,
    pub delta_out: Option<String>,
}

/// One adapter file written by `bitos-ai lora fetch`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LoraFetchedFile {
    pub id: String,
    pub path: String,
    pub bytes: usize,
}

/// Machine-readable summary emitted by `bitos-ai lora fetch` (and `--json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LoraFetchSummary {
    pub count: usize,
    pub output_dir: String,
    pub files: Vec<LoraFetchedFile>,
}

/// Execute `bitos-ai lora ...`.
pub fn run_lora_action(action: &LoraAction) -> Result<()> {
    match action {
        LoraAction::Merge(args) => {
            let summary = run_lora_merge_cli(args)?;
            print_lora_merge_summary(&summary, args.json)?;
        }
        LoraAction::Publish(args) => run_lora_publish(args)?,
        LoraAction::List(args) => run_lora_list(args)?,
        LoraAction::Pull(args) => run_lora_pull(args)?,
        LoraAction::Fetch(args) => run_lora_fetch(args)?,
    }
    Ok(())
}

/// Validate inputs, merge local `.btla` adapters, and write the requested output file(s).
#[allow(dead_code)]
pub fn run_lora_merge(args: &LoraMergeArgs) -> Result<LoraMergeSummary> {
    run_lora_merge_request(&MergeRequest::from(args))
}

/// Merge adapters from local `--input` files or directly from the remote LoRA Swarm.
pub fn run_lora_merge_cli(args: &LoraMergeCliArgs) -> Result<LoraMergeSummary> {
    run_lora_merge_request(&MergeRequest::from(args))
}

struct MergeRequest {
    input: Vec<PathBuf>,
    method: LoraMergeMethodArg,
    weights: Option<String>,
    no_normalize: bool,
    density: f32,
    dropout: f32,
    seed: u64,
    base_model: Option<PathBuf>,
    output: PathBuf,
    delta_out: Option<PathBuf>,
    relays: Option<String>,
    blossom: Option<String>,
}

impl From<&LoraMergeArgs> for MergeRequest {
    fn from(args: &LoraMergeArgs) -> Self {
        Self {
            input: args.input.clone(),
            method: args.method,
            weights: args.weights.clone(),
            no_normalize: args.no_normalize,
            density: args.density,
            dropout: args.dropout,
            seed: args.seed,
            base_model: args.base_model.clone(),
            output: args.output.clone(),
            delta_out: args.delta_out.clone(),
            relays: None,
            blossom: None,
        }
    }
}

impl From<&LoraMergeCliArgs> for MergeRequest {
    fn from(args: &LoraMergeCliArgs) -> Self {
        Self {
            input: args.input.clone(),
            method: args.method,
            weights: args.weights.clone(),
            no_normalize: args.no_normalize,
            density: args.density,
            dropout: args.dropout,
            seed: args.seed,
            base_model: args.base_model.clone(),
            output: args.output.clone(),
            delta_out: args.delta_out.clone(),
            relays: args.relays.clone(),
            blossom: args.blossom.clone(),
        }
    }
}

enum MergeSource {
    Local(Vec<PathBuf>),
    Swarm { relays: String, blossom: String },
}

fn resolve_merge_source(args: &MergeRequest) -> Result<MergeSource> {
    let relays = non_empty_option(args.relays.as_deref());
    let blossom = non_empty_option(args.blossom.as_deref());
    if !args.input.is_empty() {
        if relays.is_some() || blossom.is_some() {
            bail!("--input cannot be combined with swarm --relays/--blossom; use one source");
        }
        return Ok(MergeSource::Local(args.input.clone()));
    }
    match (relays, blossom) {
        (Some(relays), Some(blossom)) => Ok(MergeSource::Swarm { relays, blossom }),
        _ => bail!("provide --input .btla files or --relays with --blossom"),
    }
}

fn validate_merge_common(args: &MergeRequest) -> Result<()> {
    if !args.density.is_finite() || args.density <= 0.0 || args.density > 1.0 {
        bail!(
            "--density must be finite and in (0, 1], got {}",
            args.density
        );
    }
    if !args.dropout.is_finite() || !(0.0..1.0).contains(&args.dropout) {
        bail!(
            "--dropout must be finite and in [0, 1), got {}",
            args.dropout
        );
    }
    if args
        .delta_out
        .as_ref()
        .is_some_and(|delta_out| delta_out == &args.output)
    {
        bail!("--delta-out must differ from --output");
    }
    Ok(())
}

fn validate_merge_weights(
    args: &MergeRequest,
    weights: Option<&[f32]>,
) -> Result<Option<Vec<f32>>> {
    if matches!(
        args.method,
        LoraMergeMethodArg::Ties | LoraMergeMethodArg::Dare
    ) && let Some(weights) = weights
        && let Some(&bad) = weights.iter().find(|weight| **weight < 0.0)
    {
        bail!(
            "--weights must be non-negative for {} merge, got {bad}",
            args.method.as_str()
        );
    }
    Ok(weights.map(ToOwned::to_owned))
}

fn load_merge_adapters(source: MergeSource) -> Result<Vec<LoraAdapter>> {
    match source {
        MergeSource::Local(paths) => load_adapters(&paths),
        MergeSource::Swarm { relays, blossom } => {
            let client = connect_swarm(&relays, &blossom)?;
            let adapters = client
                .fetch_swarm()
                .context("failed to fetch LoRA adapters from swarm")?;
            if adapters.is_empty() {
                bail!("no LoRA adapters found on relays");
            }
            Ok(adapters)
        }
    }
}

fn run_lora_merge_request(args: &MergeRequest) -> Result<LoraMergeSummary> {
    let source = resolve_merge_source(args)?;
    validate_merge_common(args)?;
    let adapters = load_merge_adapters(source)?;
    let weights = parse_weights(args.weights.as_deref(), adapters.len())?;
    let weights = validate_merge_weights(args, weights.as_deref())?;
    let method = build_merge_method(args, weights);
    let merged = merge_lora_adapters(&adapters, &method).with_context(|| {
        format!(
            "failed to merge {} LoRA adapter(s) with {}",
            adapters.len(),
            args.method.as_str()
        )
    })?;
    let l2_norm = merged
        .l2_norm()
        .context("failed to compute merged LoRA delta L2 norm")?;
    let metadata = merge_metadata(args, &merged, l2_norm);

    if let Some(base_path) = args.base_model.as_deref() {
        let (cfg, mut model) = load_safetensors_auto(base_path)
            .with_context(|| format!("failed to load base model {}", base_path.display()))?;
        apply_deltas_to_model(&mut model, &merged.deltas)?;
        let mut model_metadata = metadata.clone();
        cfg.insert_safetensors_metadata(&mut model_metadata)
            .context("failed to embed model config metadata")?;
        ensure_parent_dir(&args.output)?;
        model
            .save_safetensors(&args.output, &model_metadata)
            .with_context(|| {
                format!(
                    "failed to save merged model weights to {}",
                    args.output.display()
                )
            })?;
        if let Some(delta_out) = args.delta_out.as_deref() {
            write_delta_map(delta_out, &merged.deltas, &metadata)?;
        }
    } else {
        write_delta_map(&args.output, &merged.deltas, &metadata)?;
        if let Some(delta_out) = args.delta_out.as_deref() {
            write_delta_map(delta_out, &merged.deltas, &metadata)?;
        }
    }

    Ok(LoraMergeSummary {
        method: args.method.as_str().to_owned(),
        source_adapters: merged.source_adapters.clone(),
        base_model: merged.base_model.clone(),
        modules: merged.deltas.len(),
        l2_norm,
        output: args.output.display().to_string(),
        delta_out: args
            .delta_out
            .as_ref()
            .map(|path| path.display().to_string()),
    })
}

fn parse_weights(raw: Option<&str>, expected_count: usize) -> Result<Option<Vec<f32>>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let mut weights = Vec::new();
    for token in raw.split(',') {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            bail!("--weights contains an empty entry: `{raw}`");
        }
        let value: f32 = trimmed
            .parse()
            .map_err(|_| anyhow!("invalid merge weight `{trimmed}` in --weights"))?;
        if !value.is_finite() {
            bail!("--weights values must be finite, got `{trimmed}`");
        }
        weights.push(value);
    }
    if weights.len() != expected_count {
        bail!(
            "--weights length mismatch: adapters={expected_count}, weights={}",
            weights.len()
        );
    }
    Ok(Some(weights))
}

fn load_adapters(paths: &[PathBuf]) -> Result<Vec<LoraAdapter>> {
    paths.iter().map(|path| load_adapter_file(path)).collect()
}

fn load_adapter_file(path: &Path) -> Result<LoraAdapter> {
    let bytes = fs::read(path)
        .with_context(|| format!("failed to read LoRA adapter {}", path.display()))?;
    if bytes.is_empty() {
        bail!("LoRA adapter file {} is empty", path.display());
    }
    LoraAdapter::decode(&bytes)
        .with_context(|| format!("failed to decode LoRA adapter {}", path.display()))
}

fn build_merge_method(args: &MergeRequest, weights: Option<Vec<f32>>) -> LoraMergeMethod {
    let normalize = !args.no_normalize;
    match args.method {
        LoraMergeMethodArg::Linear => {
            LoraMergeMethod::Linear(LinearMergeConfig { weights, normalize })
        }
        LoraMergeMethodArg::Ties => LoraMergeMethod::Ties(TiesConfig {
            density: args.density,
            weights,
            normalize,
        }),
        LoraMergeMethodArg::Dare => LoraMergeMethod::Dare(DareConfig {
            drop_prob: args.dropout,
            seed: args.seed,
            rescale: true,
            weights,
            normalize,
        }),
    }
}

fn merge_metadata(
    args: &MergeRequest,
    merged: &MergedLoraDelta,
    l2_norm: f32,
) -> BTreeMap<String, String> {
    let mut metadata = BTreeMap::new();
    metadata.insert(META_METHOD.to_owned(), args.method.as_str().to_owned());
    metadata.insert(
        META_SOURCE_ADAPTERS.to_owned(),
        merged.source_adapters.join(","),
    );
    metadata.insert(META_L2_NORM.to_owned(), l2_norm.to_string());
    metadata.insert(
        META_FORMAT_VERSION.to_owned(),
        DELTA_FORMAT_VERSION.to_owned(),
    );
    if let Some(base) = &merged.base_model {
        metadata.insert(META_BASE_MODEL.to_owned(), base.clone());
    }
    metadata
}

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create output directory {}", parent.display()))?;
    }
    Ok(())
}

fn write_delta_map(
    path: &Path,
    deltas: &BTreeMap<String, Tensor>,
    metadata: &BTreeMap<String, String>,
) -> Result<()> {
    ensure_parent_dir(path)?;
    let named: Vec<(String, &Tensor)> = deltas
        .iter()
        .map(|(name, tensor)| (name.clone(), tensor))
        .collect();
    save_safetensors(path, &named, metadata)
        .with_context(|| format!("failed to save merged LoRA delta to {}", path.display()))?;
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AttentionProjection {
    Q,
    K,
    V,
    O,
}

fn parse_module_name(module: &str) -> Result<(usize, AttentionProjection)> {
    let rest = module.strip_prefix("model.layers.").ok_or_else(|| {
        anyhow!("unknown LoRA module `{module}`; expected `{EXPECTED_MODULE_CONVENTION}`")
    })?;
    let (idx_str, tail) = rest.split_once('.').ok_or_else(|| {
        anyhow!("unknown LoRA module `{module}`; expected `{EXPECTED_MODULE_CONVENTION}`")
    })?;
    let layer_idx: usize = idx_str.parse().map_err(|_| {
        anyhow!(
            "unknown LoRA module `{module}`: layer index `{idx_str}` is not valid; expected `{EXPECTED_MODULE_CONVENTION}`"
        )
    })?;
    let proj_name = tail
        .strip_prefix("self_attn.")
        .and_then(|value| value.strip_suffix(".weight"))
        .ok_or_else(|| {
            anyhow!("unknown LoRA module `{module}`; expected `{EXPECTED_MODULE_CONVENTION}`")
        })?;
    let projection = match proj_name {
        "q_proj" => AttentionProjection::Q,
        "k_proj" => AttentionProjection::K,
        "v_proj" => AttentionProjection::V,
        "o_proj" => AttentionProjection::O,
        other => bail!(
            "unknown LoRA module `{module}`: unsupported projection `{other}`; expected `{EXPECTED_MODULE_CONVENTION}`"
        ),
    };
    Ok((layer_idx, projection))
}

pub(crate) fn apply_deltas_to_model(
    model: &mut TransformerLM,
    deltas: &BTreeMap<String, Tensor>,
) -> Result<()> {
    let layer_count = model.layers.len();
    for (module, delta) in deltas {
        let (layer_idx, projection) = parse_module_name(module)?;
        let layer = model.layers.get_mut(layer_idx).ok_or_else(|| {
            anyhow!(
                "LoRA module `{module}` references layer {layer_idx}, but base model has only {layer_count} layer(s)"
            )
        })?;
        let weight = match projection {
            AttentionProjection::Q => &mut layer.attn.q_proj.weight,
            AttentionProjection::K => &mut layer.attn.k_proj.weight,
            AttentionProjection::V => &mut layer.attn.v_proj.weight,
            AttentionProjection::O => &mut layer.attn.o_proj.weight,
        };
        let base_dims = weight.data().dims().to_vec();
        if base_dims != delta.dims() {
            bail!(
                "shape mismatch for `{module}`: base weight {base_dims:?} vs merged delta {:?}",
                delta.dims()
            );
        }
        let updated = weight
            .data()
            .add(delta)
            .with_context(|| format!("failed to apply LoRA delta to `{module}`"))?;
        *weight = Var::param(updated);
    }
    Ok(())
}

fn print_lora_merge_summary(summary: &LoraMergeSummary, json: bool) -> Result<()> {
    if json {
        let rendered = serde_json::to_string_pretty(summary)
            .context("failed to serialize LoRA merge summary as JSON")?;
        println!("{rendered}");
        return Ok(());
    }
    println!(
        "Merged LoRA adapters: method={}, adapters={}, modules={}, l2_norm={:.6}",
        summary.method,
        summary.source_adapters.len(),
        summary.modules,
        summary.l2_norm
    );
    println!("Source adapters: {}", summary.source_adapters.join(", "));
    if let Some(base) = &summary.base_model {
        println!("Base model: {base}");
    }
    println!("Output: {}", summary.output);
    if let Some(delta_out) = &summary.delta_out {
        println!("Delta output: {delta_out}");
    }
    Ok(())
}

fn non_empty_option(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(ToOwned::to_owned)
}

fn parse_relays(relays: &str) -> Result<Vec<String>> {
    let urls: Vec<String> = relays
        .split(',')
        .map(str::trim)
        .filter(|url| !url.is_empty())
        .map(ToOwned::to_owned)
        .collect();
    if urls.is_empty() {
        bail!("at least one Nostr relay URL is required (comma-separated)");
    }
    Ok(urls)
}

fn parse_blossom(blossom: &str) -> Result<String> {
    let trimmed = blossom.trim();
    if trimmed.is_empty() {
        bail!("a Blossom server URL is required");
    }
    Ok(trimmed.to_owned())
}

fn parse_csv_list(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

fn parse_nsec_secret(raw: &str) -> Result<NostrKeypair> {
    NostrKeypair::from_nsec(raw).map_err(|_| {
        anyhow!("failed to parse publisher Nostr key: expected a valid NIP-19 nsec1... secret key")
    })
}

fn resolve_publisher_keys(nsec: Option<&str>) -> Result<NostrKeypair> {
    if let Some(raw) = nsec.map(str::trim).filter(|s| !s.is_empty()) {
        return parse_nsec_secret(raw);
    }
    if let Some(raw) = std::env::var("BITOS_AI_NOSTR_NSEC")
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
    {
        return parse_nsec_secret(&raw);
    }
    Ok(NostrKeypair::generate_seeded(77))
}

fn connect_swarm(relays: &str, blossom: &str) -> Result<SwarmClient> {
    let relay_urls = parse_relays(relays)?;
    let blossom_url = parse_blossom(blossom)?;
    let transport = WebSocketRelayTransport::new(relay_urls.clone())
        .context("failed to initialize Nostr WebSocket relay transport")?;
    let pool =
        RelayPool::new(relay_urls, transport).context("failed to initialize Nostr relay pool")?;
    let blossom_transport = HttpBlossomTransport::new(blossom_url)
        .context("failed to initialize Blossom HTTP transport")?;
    Ok(LoraSwarmClient::new(HubClient::new(
        pool,
        BlossomClient::new(blossom_transport),
    )))
}

fn require_non_empty(field: &str, value: &str) -> Result<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        bail!("--{field} must not be empty");
    }
    Ok(trimmed.to_owned())
}

fn write_json_pretty<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(value)
        .with_context(|| format!("failed to serialize JSON for {}", path.display()))?;
    fs::write(path, format!("{json}\n"))
        .with_context(|| format!("failed to write {}", path.display()))?;
    Ok(())
}

fn publish_lora_adapter(args: &LoraPublishArgs) -> Result<HubArtifactManifest> {
    let version = require_non_empty("version", &args.version)?;
    let license = require_non_empty("license", &args.license)?;
    let provenance = require_non_empty("provenance", &args.provenance)?;
    let adapter = load_adapter_file(&args.input)?;
    let keys = resolve_publisher_keys(args.nsec.as_deref())?;
    let mut metadata = LoraHubMetadata::new(version, license, provenance);
    metadata.languages = parse_csv_list(&args.languages);
    metadata.tags = parse_csv_list(&args.tags);
    let client = connect_swarm(&args.relays, &args.blossom)?;
    let published = client
        .publish_adapter(&keys, &adapter, &metadata)
        .with_context(|| {
            format!(
                "failed to publish LoRA adapter `{}` to the swarm",
                adapter.id
            )
        })?;
    published
        .validate()
        .context("published LoRA manifest failed validation")?;
    Ok(published)
}

/// Publish a `.btla` LoRA adapter to Blossom and advertise its manifest on Nostr relays.
pub fn run_lora_publish(args: &LoraPublishArgs) -> Result<()> {
    let published = publish_lora_adapter(args)?;
    if let Some(path) = &args.manifest {
        write_json_pretty(path, &published)?;
    }
    println!(
        "Published LoRA adapter: {}@{}",
        published.id, published.version
    );
    println!("  license: {}", published.license);
    println!("  provenance: {}", published.provenance);
    println!("  publisher: {}", published.publisher_pubkey);
    println!("  files: {}", published.files.len());
    for file in &published.files {
        println!(
            "  - {} sha256={} size={} bytes",
            file.filename, file.sha256, file.size_bytes
        );
    }
    if let Some(path) = &args.manifest {
        println!("  manifest: {}", path.display());
    }
    Ok(())
}

fn list_lora_adapters(args: &LoraListArgs) -> Result<Vec<HubArtifactManifest>> {
    let client = if let Some(blossom) = non_empty_option(args.blossom.as_deref()) {
        connect_swarm(&args.relays, &blossom)?
    } else {
        connect_swarm(&args.relays, LIST_PLACEHOLDER_BLOSSOM)?
    };
    client
        .list_adapters()
        .context("failed to list LoRA adapters from relays")
}

/// List LoRA adapter manifests discovered on Nostr relays as JSON or summary lines.
pub fn run_lora_list(args: &LoraListArgs) -> Result<()> {
    let manifests = list_lora_adapters(args)?;
    if args.json {
        let json = serde_json::to_string_pretty(&manifests)
            .context("failed to serialize LoRA adapter manifests as JSON")?;
        println!("{json}");
        return Ok(());
    }
    println!("{} LoRA adapter(s)", manifests.len());
    for manifest in &manifests {
        println!(
            "{}@{} license={} provenance={} files={}",
            manifest.id,
            manifest.version,
            manifest.license,
            manifest.provenance,
            manifest.files.len()
        );
    }
    Ok(())
}

fn matches_lora_target(manifest: &HubArtifactManifest, target: &str) -> bool {
    manifest.id == target
        || format!("{}@{}", manifest.id, manifest.version) == target
        || manifest.files.iter().any(|file| file.sha256 == target)
}

fn pull_lora_adapter(args: &LoraPullArgs) -> Result<(LoraAdapter, Option<HubArtifactManifest>)> {
    let target = args.id_or_hash.trim();
    if target.is_empty() {
        bail!("--id-or-hash must not be empty");
    }
    let client = connect_swarm(&args.relays, &args.blossom)?;
    let adapter = client
        .pull_adapter(target)
        .with_context(|| format!("failed to pull LoRA adapter `{target}` from the swarm"))?;
    let manifest = if args.manifest.is_some() {
        // `RelayPool::poll_unique` deduplicates per client, so resolve the manifest with a
        // fresh client rather than polling the same pool a second time.
        let listing_client = connect_swarm(&args.relays, &args.blossom)?;
        let manifests = listing_client
            .list_adapters()
            .context("failed to list LoRA adapters from relays")?;
        let manifest = manifests
            .into_iter()
            .find(|manifest| matches_lora_target(manifest, target))
            .ok_or_else(|| anyhow!("LoRA adapter `{target}` manifest not found on relays"))?;
        Some(manifest)
    } else {
        None
    };
    Ok((adapter, manifest))
}

/// Pull one LoRA adapter from the Swarm and write it as an F32 `.btla` file.
pub fn run_lora_pull(args: &LoraPullArgs) -> Result<()> {
    let store = bitos_ai_store::Store::resolve();
    run_lora_pull_with_store(args, &store)
}

fn run_lora_pull_with_store(args: &LoraPullArgs, store: &bitos_ai_store::Store) -> Result<()> {
    if args.install && args.output.is_some() {
        bail!("pass either --output or --install, not both");
    }
    if !args.install && args.output.is_none() {
        bail!("--output <PATH> or --install is required");
    }
    let (adapter, manifest) = pull_lora_adapter(args)?;
    let bytes = adapter
        .encode(ActivationCodec::F32)
        .context("failed to encode pulled LoRA adapter")?;
    let output = if args.install {
        store
            .paths()
            .ensure_layout()
            .context("failed to initialize local store")?;
        store
            .paths()
            .adapters_dir()
            .join(safe_lora_filename(&adapter.id)?)
    } else {
        args.output
            .clone()
            .ok_or_else(|| anyhow!("missing --output"))?
    };
    ensure_parent_dir(&output)?;
    fs::write(&output, &bytes)
        .with_context(|| format!("failed to write LoRA adapter {}", output.display()))?;
    if let Some(path) = &args.manifest {
        let manifest = manifest
            .as_ref()
            .ok_or_else(|| anyhow!("LoRA adapter `{}` manifest not found on relays", adapter.id))?;
        write_json_pretty(path, manifest)?;
    }
    println!("Pulled LoRA adapter: {}", adapter.id);
    println!("  rank: {}", adapter.rank);
    println!("  alpha: {}", adapter.alpha);
    println!("  modules: {}", adapter.modules().len());
    println!("  bytes: {}", bytes.len());
    println!("  output: {}", output.display());
    if args.install {
        println!("  installed: {}", output.display());
    }
    if let Some(path) = &args.manifest {
        println!("  manifest: {}", path.display());
    }
    Ok(())
}

/// Convert an adapter ID into a safe single-component `.btla` filename.
///
/// Every character outside ASCII alphanumeric, `-`, `_`, and `.` is replaced with `_`.
/// Empty results and the special components `.` and `..` are rejected.
fn safe_lora_filename(id: &str) -> Result<String> {
    let sanitized: String = id
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
                ch
            } else {
                '_'
            }
        })
        .collect();
    if sanitized.is_empty() || sanitized == "." || sanitized == ".." {
        bail!("LoRA adapter id `{id}` cannot be converted into a safe filename");
    }
    Ok(format!("{sanitized}.btla"))
}

fn plan_lora_filenames(adapters: &[LoraAdapter]) -> Result<Vec<String>> {
    let mut used = HashSet::new();
    let mut names = Vec::with_capacity(adapters.len());
    for adapter in adapters {
        let base = safe_lora_filename(&adapter.id)?;
        let stem = base.strip_suffix(".btla").unwrap_or(base.as_str());
        let mut candidate = base.clone();
        let mut suffix = 1usize;
        while !used.insert(candidate.clone()) {
            candidate = format!("{stem}_{suffix}.btla");
            suffix += 1;
        }
        names.push(candidate);
    }
    Ok(names)
}

fn fetch_lora_adapters(args: &LoraFetchArgs) -> Result<LoraFetchSummary> {
    let client = connect_swarm(&args.relays, &args.blossom)?;
    let adapters = client
        .fetch_swarm()
        .context("failed to fetch LoRA adapters from swarm")?;
    let names = plan_lora_filenames(&adapters)?;
    let mut encoded = Vec::with_capacity(adapters.len());
    for (adapter, name) in adapters.iter().zip(&names) {
        let bytes = adapter
            .encode(ActivationCodec::F32)
            .with_context(|| format!("failed to encode LoRA adapter `{}`", adapter.id))?;
        encoded.push((adapter, name, bytes));
    }
    fs::create_dir_all(&args.output).with_context(|| {
        format!(
            "failed to create output directory {}",
            args.output.display()
        )
    })?;
    let mut files = Vec::with_capacity(encoded.len());
    for (adapter, name, bytes) in encoded {
        let path = args.output.join(name);
        fs::write(&path, &bytes)
            .with_context(|| format!("failed to write LoRA adapter {}", path.display()))?;
        files.push(LoraFetchedFile {
            id: adapter.id.clone(),
            path: path.display().to_string(),
            bytes: bytes.len(),
        });
    }
    let count = files.len();
    Ok(LoraFetchSummary {
        count,
        output_dir: args.output.display().to_string(),
        files,
    })
}

/// Fetch every LoRA adapter from the Swarm into `--output` using safe filenames.
pub fn run_lora_fetch(args: &LoraFetchArgs) -> Result<()> {
    let summary = fetch_lora_adapters(args)?;
    if args.json {
        let json = serde_json::to_string_pretty(&summary)
            .context("failed to serialize LoRA fetch summary as JSON")?;
        println!("{json}");
        return Ok(());
    }
    println!(
        "Fetched {} LoRA adapter(s) to {}",
        summary.count, summary.output_dir
    );
    for file in &summary.files {
        println!("  {} -> {} ({} bytes)", file.id, file.path, file.bytes);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::fs;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::JoinHandle;
    use std::time::Duration;

    use bitos_ai_model::{MmapSafetensors, ModelConfig, TransformerLM, load_safetensors_auto};
    use bitos_ai_net::nostr::{KIND_HUB_MANIFEST, NostrEvent, NostrFilter};
    use bitos_ai_net::p2p::ActivationCodec;
    use tungstenite::Message;

    use super::*;
    use crate::cli::{
        LoraAction, LoraFetchArgs, LoraListArgs, LoraMergeArgs, LoraMergeCliArgs,
        LoraMergeMethodArg, LoraPublishArgs, LoraPullArgs,
    };

    const Q_MODULE: &str = "model.layers.0.self_attn.q_proj.weight";

    fn temp_dir(tag: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "bitos_ai_cmd_lora_{tag}_{}_{nanos}_{n}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn merge_args(inputs: &[PathBuf], output: &Path) -> LoraMergeArgs {
        LoraMergeArgs {
            input: inputs.to_vec(),
            method: LoraMergeMethodArg::Linear,
            weights: None,
            no_normalize: false,
            density: 0.2,
            dropout: 0.9,
            seed: 42,
            base_model: None,
            output: output.to_path_buf(),
            delta_out: None,
            json: false,
        }
    }

    fn write_adapter(path: &Path, adapter: &LoraAdapter) {
        let bytes = adapter.encode(ActivationCodec::F32).unwrap();
        fs::write(path, bytes).unwrap();
    }

    /// Build a rank-2 / alpha-4 adapter (`scaling = 2.0`) whose `A` matrix projects onto the
    /// first two input columns, making the dense delta `2 * B` easy to predict.
    fn linear_adapter(
        id: &str,
        module: &str,
        out_dim: usize,
        in_dim: usize,
        b_values: &[f32],
    ) -> LoraAdapter {
        let rank = 2usize;
        let mut adapter = LoraAdapter::new(id, None, rank, 4.0).unwrap();
        let mut a = vec![0.0f32; rank * in_dim];
        a[0] = 1.0;
        a[in_dim + 1] = 1.0;
        let a = Tensor::from_slice(&a, [rank, in_dim]).unwrap();
        let b = Tensor::from_slice(b_values, [out_dim, rank]).unwrap();
        adapter.insert_pair(module, a, b).unwrap();
        adapter
    }

    fn pseudo_values(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let unit = ((state >> 33) as f32) / ((1u32 << 31) as f32);
                unit - 0.5
            })
            .collect()
    }

    fn named_adapter(id: &str, specs: &[(&str, usize, usize)], seed: u64) -> LoraAdapter {
        let rank = 2usize;
        let mut adapter = LoraAdapter::new(id, None, rank, 4.0).unwrap();
        for (idx, (module, in_dim, out_dim)) in specs.iter().enumerate() {
            let base_seed = seed.wrapping_add((idx as u64) * 100);
            let a = Tensor::from_slice(&pseudo_values(rank * in_dim, base_seed), [rank, *in_dim])
                .unwrap();
            let b = Tensor::from_slice(
                &pseudo_values(out_dim * rank, base_seed.wrapping_add(1)),
                [*out_dim, rank],
            )
            .unwrap();
            adapter.insert_pair(*module, a, b).unwrap();
        }
        adapter
    }

    fn tensor_values(path: &Path, name: &str) -> (Vec<f32>, Vec<usize>) {
        let st = MmapSafetensors::open(path).unwrap();
        let tensor = st.load_tensor_f32(name).unwrap();
        (tensor.to_vec_f32().unwrap(), tensor.dims().to_vec())
    }

    fn tiny_model_config() -> ModelConfig {
        ModelConfig {
            vocab_size: 48,
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    fn model_weight(model: &TransformerLM, module: &str) -> Vec<f32> {
        let (layer_idx, projection) = parse_module_name(module).unwrap();
        let layer = &model.layers[layer_idx];
        let weight = match projection {
            AttentionProjection::Q => &layer.attn.q_proj.weight,
            AttentionProjection::K => &layer.attn.k_proj.weight,
            AttentionProjection::V => &layer.attn.v_proj.weight,
            AttentionProjection::O => &layer.attn.o_proj.weight,
        };
        weight.data().to_vec_f32().unwrap()
    }

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len());
        for (got, want) in actual.iter().zip(expected) {
            assert!(
                (got - want).abs() < tol,
                "value mismatch: got {got}, expected {want}"
            );
        }
    }

    #[test]
    fn lora_merge_linear_writes_averaged_and_unormalized_deltas() {
        let dir = temp_dir("linear");
        let a = linear_adapter("adapter-a", Q_MODULE, 3, 3, &[1.0, 0.0, 0.0, 2.0, 3.0, 0.0]);
        let b = linear_adapter(
            "adapter-b",
            Q_MODULE,
            3,
            3,
            &[2.0, 1.0, 0.0, -1.0, 1.0, 1.0],
        );
        let a_path = dir.join("a.btla");
        let b_path = dir.join("b.btla");
        write_adapter(&a_path, &a);
        write_adapter(&b_path, &b);

        let out = dir.join("nested/merged_delta.safetensors");
        let delta_out = dir.join("copy/delta.safetensors");
        let mut args = merge_args(&[a_path.clone(), b_path.clone()], &out);
        args.delta_out = Some(delta_out.clone());
        let summary = run_lora_merge(&args).unwrap();
        assert_eq!(summary.method, "linear");
        assert_eq!(summary.source_adapters, vec!["adapter-a", "adapter-b"]);
        assert_eq!(summary.base_model, None);
        assert_eq!(summary.modules, 1);
        assert!(summary.l2_norm > 0.0 && summary.l2_norm.is_finite());
        assert_eq!(summary.output, out.display().to_string());
        assert_eq!(summary.delta_out, Some(delta_out.display().to_string()));

        let st = MmapSafetensors::open(&out).unwrap();
        assert_eq!(
            st.metadata().get(META_METHOD).map(String::as_str),
            Some("linear")
        );
        assert_eq!(
            st.metadata().get(META_SOURCE_ADAPTERS).map(String::as_str),
            Some("adapter-a,adapter-b")
        );
        assert_eq!(
            st.metadata().get(META_FORMAT_VERSION).map(String::as_str),
            Some(DELTA_FORMAT_VERSION)
        );
        assert!(st.metadata().contains_key(META_L2_NORM));
        drop(st);

        let (values, dims) = tensor_values(&out, Q_MODULE);
        assert_eq!(dims, vec![3, 3]);
        assert_close(
            &values,
            &[3.0, 1.0, 0.0, 0.0, 1.0, 0.0, 4.0, 1.0, 0.0],
            1e-5,
        );
        // `--delta-out` writes the same dense delta map.
        let (delta_copy, delta_dims) = tensor_values(&delta_out, Q_MODULE);
        assert_eq!(delta_dims, vec![3, 3]);
        assert_close(&delta_copy, &values, 1e-6);

        // Weighted sum without normalization.
        let sum_out = dir.join("sum.safetensors");
        let mut sum_args = merge_args(&[a_path, b_path], &sum_out);
        sum_args.weights = Some("1,2".to_owned());
        sum_args.no_normalize = true;
        let sum_summary = run_lora_merge(&sum_args).unwrap();
        assert_eq!(sum_summary.modules, 1);
        let (sum_values, sum_dims) = tensor_values(&sum_out, Q_MODULE);
        assert_eq!(sum_dims, vec![3, 3]);
        assert_close(
            &sum_values,
            &[10.0, 4.0, 0.0, 0.0, 0.0, 0.0, 10.0, 4.0, 0.0],
            1e-5,
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lora_merge_ties_and_dare_are_finite_deterministic_and_named() {
        let dir = temp_dir("ties_dare");
        let module = "model.layers.1.self_attn.o_proj.weight";
        let a = named_adapter("wide-a", &[(module, 8, 8)], 11);
        let b = named_adapter("wide-b", &[(module, 8, 8)], 22);
        let a_path = dir.join("a.btla");
        let b_path = dir.join("b.btla");
        write_adapter(&a_path, &a);
        write_adapter(&b_path, &b);

        // TIES
        let ties_out = dir.join("ties.safetensors");
        let mut ties_args = merge_args(&[a_path.clone(), b_path.clone()], &ties_out);
        ties_args.method = LoraMergeMethodArg::Ties;
        ties_args.density = 0.5;
        let ties_summary = run_lora_merge(&ties_args).unwrap();
        assert_eq!(ties_summary.method, "ties");
        assert_eq!(ties_summary.source_adapters, vec!["wide-a", "wide-b"]);
        assert_eq!(ties_summary.modules, 1);
        let (ties_values, ties_dims) = tensor_values(&ties_out, module);
        assert_eq!(ties_dims, vec![8, 8]);
        assert!(ties_values.iter().all(|value| value.is_finite()));
        let st = MmapSafetensors::open(&ties_out).unwrap();
        assert_eq!(
            st.metadata().get(META_METHOD).map(String::as_str),
            Some("ties")
        );
        assert_eq!(
            st.metadata().get(META_SOURCE_ADAPTERS).map(String::as_str),
            Some("wide-a,wide-b")
        );

        // DARE determinism with the same seed, variation with a different seed.
        let dare_out_1 = dir.join("dare1.safetensors");
        let dare_out_2 = dir.join("dare2.safetensors");
        let dare_out_3 = dir.join("dare3.safetensors");
        let mut dare_args = merge_args(&[a_path.clone(), b_path.clone()], &dare_out_1);
        dare_args.method = LoraMergeMethodArg::Dare;
        dare_args.dropout = 0.5;
        dare_args.seed = 42;
        let dare_summary = run_lora_merge(&dare_args).unwrap();
        assert_eq!(dare_summary.method, "dare");
        assert_eq!(dare_summary.source_adapters, vec!["wide-a", "wide-b"]);
        assert_eq!(dare_summary.modules, 1);
        let (dare_values_1, dare_dims) = tensor_values(&dare_out_1, module);
        assert_eq!(dare_dims, vec![8, 8]);
        assert!(dare_values_1.iter().all(|value| value.is_finite()));

        dare_args.output = dare_out_2.clone();
        run_lora_merge(&dare_args).unwrap();
        assert_eq!(
            fs::read(&dare_out_1).unwrap(),
            fs::read(&dare_out_2).unwrap(),
            "DARE merge must be deterministic for the same seed"
        );
        let (dare_values_2, _) = tensor_values(&dare_out_2, module);
        assert_eq!(dare_values_1, dare_values_2);

        dare_args.output = dare_out_3.clone();
        dare_args.seed = 9999;
        run_lora_merge(&dare_args).unwrap();
        let (dare_values_3, _) = tensor_values(&dare_out_3, module);
        assert_ne!(
            dare_values_1, dare_values_3,
            "different DARE seeds should change the drop mask"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn lora_merge_applies_dense_delta_to_base_model_and_preserves_base() {
        let dir = temp_dir("base_model");
        let cfg = tiny_model_config();
        let base = TransformerLM::new(cfg.clone(), 42).unwrap();
        let base_path = dir.join("base/model.safetensors");
        fs::create_dir_all(base_path.parent().unwrap()).unwrap();
        let mut base_meta = BTreeMap::new();
        cfg.insert_safetensors_metadata(&mut base_meta).unwrap();
        base.save_safetensors(&base_path, &base_meta).unwrap();
        let base_bytes = fs::read(&base_path).unwrap();

        let specs = [
            ("model.layers.0.self_attn.q_proj.weight", 32, 32),
            ("model.layers.0.self_attn.k_proj.weight", 32, 16),
            ("model.layers.0.self_attn.v_proj.weight", 32, 16),
            ("model.layers.0.self_attn.o_proj.weight", 32, 32),
            ("model.layers.1.self_attn.q_proj.weight", 32, 32),
            ("model.layers.1.self_attn.k_proj.weight", 32, 16),
            ("model.layers.1.self_attn.v_proj.weight", 32, 16),
            ("model.layers.1.self_attn.o_proj.weight", 32, 32),
        ];
        let a = named_adapter("alpha", &specs, 101);
        let b = named_adapter("beta", &specs, 202);
        let a_path = dir.join("alpha.btla");
        let b_path = dir.join("beta.btla");
        write_adapter(&a_path, &a);
        write_adapter(&b_path, &b);

        let merged_path = dir.join("out/merged.safetensors");
        let delta_path = dir.join("out/delta.safetensors");
        let mut args = merge_args(&[a_path, b_path], &merged_path);
        args.base_model = Some(base_path.clone());
        args.delta_out = Some(delta_path.clone());
        let summary = run_lora_merge(&args).unwrap();
        assert_eq!(summary.method, "linear");
        assert_eq!(summary.base_model, None);
        assert_eq!(summary.modules, specs.len());
        assert_eq!(summary.delta_out, Some(delta_path.display().to_string()));

        let (loaded_cfg, merged_model) = load_safetensors_auto(&merged_path).unwrap();
        assert_eq!(loaded_cfg, cfg);

        let delta_store = MmapSafetensors::open(&delta_path).unwrap();
        assert_eq!(delta_store.tensors().len(), specs.len());
        for (module, _, _) in specs {
            let delta = delta_store.load_tensor_f32(module).unwrap();
            let mut expected = model_weight(&base, module);
            let delta_values = delta.to_vec_f32().unwrap();
            for (base_value, delta_value) in expected.iter_mut().zip(&delta_values) {
                *base_value += delta_value;
            }
            let actual = model_weight(&merged_model, module);
            assert_close(&actual, &expected, 1e-5);
        }
        drop(delta_store);

        let tokens = [1usize, 5, 9, 13];
        let base_logits = base
            .forward(&tokens, 1, tokens.len())
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
        let merged_logits = merged_model
            .forward(&tokens, 1, tokens.len())
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
        assert!(
            merged_logits.iter().all(|value| value.is_finite()),
            "merged model logits must be finite"
        );
        assert_ne!(base_logits, merged_logits);

        let merged_store = MmapSafetensors::open(&merged_path).unwrap();
        let metadata = merged_store.metadata();
        assert_eq!(
            metadata.get(META_METHOD).map(String::as_str),
            Some("linear")
        );
        assert_eq!(
            metadata.get(META_SOURCE_ADAPTERS).map(String::as_str),
            Some("alpha,beta")
        );
        assert_eq!(
            metadata.get(META_FORMAT_VERSION).map(String::as_str),
            Some(DELTA_FORMAT_VERSION)
        );
        assert!(metadata.contains_key(META_L2_NORM));
        assert!(metadata.contains_key("bitos.model_config"));
        drop(merged_store);

        assert_eq!(
            fs::read(&base_path).unwrap(),
            base_bytes,
            "base model file must not be modified"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn lora_merge_rejects_invalid_inputs_and_arguments() {
        let dir = temp_dir("errors");
        let adapter = linear_adapter("ok", Q_MODULE, 3, 3, &[1.0, 0.0, 0.0, 2.0, 3.0, 0.0]);
        let good_path = dir.join("good.btla");
        write_adapter(&good_path, &adapter);

        // Malformed magic.
        let bad_magic = dir.join("bad_magic.btla");
        fs::write(&bad_magic, b"NOPE-some-bytes").unwrap();
        let out = dir.join("out.safetensors");
        let err = run_lora_merge(&merge_args(&[bad_magic], &out)).unwrap_err();
        assert!(
            format!("{err:#}").contains("failed to decode LoRA adapter"),
            "{err:#}"
        );

        // Empty and missing adapter files.
        let empty = dir.join("empty.btla");
        fs::write(&empty, []).unwrap();
        let err = run_lora_merge(&merge_args(&[empty], &out)).unwrap_err();
        assert!(format!("{err:#}").contains("is empty"), "{err:#}");
        let err = run_lora_merge(&merge_args(&[dir.join("missing.btla")], &out)).unwrap_err();
        assert!(
            format!("{err:#}").contains("failed to read LoRA adapter"),
            "{err:#}"
        );

        // Weights length mismatch and non-finite weights.
        let mut args = merge_args(std::slice::from_ref(&good_path), &out);
        args.weights = Some("1,2".to_owned());
        let err = run_lora_merge(&args).unwrap_err();
        assert!(
            format!("{err:#}").contains("--weights length mismatch"),
            "{err:#}"
        );
        let mut args = merge_args(std::slice::from_ref(&good_path), &out);
        args.weights = Some("NaN".to_owned());
        assert!(run_lora_merge(&args).is_err());

        // Negative weights are rejected for TIES/DARE but allowed for linear.
        let mut args = merge_args(std::slice::from_ref(&good_path), &out);
        args.weights = Some("-1".to_owned());
        assert!(run_lora_merge(&args).is_ok());
        let mut args = merge_args(
            std::slice::from_ref(&good_path),
            &dir.join("ties_negative.safetensors"),
        );
        args.method = LoraMergeMethodArg::Ties;
        args.weights = Some("-1".to_owned());
        let err = run_lora_merge(&args).unwrap_err();
        assert!(format!("{err:#}").contains("non-negative"), "{err:#}");

        // Invalid density/dropout.
        let mut args = merge_args(std::slice::from_ref(&good_path), &out);
        args.method = LoraMergeMethodArg::Ties;
        args.density = 0.0;
        assert!(run_lora_merge(&args).is_err());
        args.density = 1.5;
        assert!(run_lora_merge(&args).is_err());
        let mut args = merge_args(std::slice::from_ref(&good_path), &out);
        args.method = LoraMergeMethodArg::Dare;
        args.dropout = 1.0;
        assert!(run_lora_merge(&args).is_err());
        args.dropout = -0.1;
        assert!(run_lora_merge(&args).is_err());

        // --delta-out must differ from --output.
        let mut args = merge_args(std::slice::from_ref(&good_path), &out);
        args.delta_out = Some(out.clone());
        let err = run_lora_merge(&args).unwrap_err();
        assert!(
            format!("{err:#}").contains("--delta-out must differ"),
            "{err:#}"
        );

        // Missing base model path.
        let mut args = merge_args(std::slice::from_ref(&good_path), &out);
        args.base_model = Some(dir.join("missing_base.safetensors"));
        let err = run_lora_merge(&args).unwrap_err();
        assert!(
            format!("{err:#}").contains("failed to load base model"),
            "{err:#}"
        );

        // Base model shape/module validation.
        let cfg = tiny_model_config();
        let base = TransformerLM::new(cfg.clone(), 42).unwrap();
        let base_path = dir.join("base.safetensors");
        let mut base_meta = BTreeMap::new();
        cfg.insert_safetensors_metadata(&mut base_meta).unwrap();
        base.save_safetensors(&base_path, &base_meta).unwrap();

        let wrong_shape = dir.join("wrong_shape.btla");
        write_adapter(
            &wrong_shape,
            &linear_adapter("wrong", Q_MODULE, 4, 3, &[1.0; 8]),
        );
        let mut args = merge_args(&[wrong_shape], &out);
        args.base_model = Some(base_path.clone());
        let err = run_lora_merge(&args).unwrap_err();
        assert!(format!("{err:#}").contains("shape mismatch"), "{err:#}");

        let unknown = dir.join("unknown.btla");
        write_adapter(
            &unknown,
            &linear_adapter(
                "unknown",
                "model.layers.0.self_attn.nope.weight",
                3,
                3,
                &[1.0; 6],
            ),
        );
        let mut args = merge_args(&[unknown], &out);
        args.base_model = Some(base_path.clone());
        let err = run_lora_merge(&args).unwrap_err();
        assert!(
            format!("{err:#}").contains("unknown LoRA module"),
            "{err:#}"
        );

        let out_of_range = dir.join("out_of_range.btla");
        write_adapter(
            &out_of_range,
            &linear_adapter(
                "range",
                "model.layers.9.self_attn.q_proj.weight",
                3,
                3,
                &[1.0; 6],
            ),
        );
        let mut args = merge_args(&[out_of_range], &out);
        args.base_model = Some(base_path);
        let err = run_lora_merge(&args).unwrap_err();
        assert!(format!("{err:#}").contains("references layer 9"), "{err:#}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lora_action_wrapper_runs_merge_with_json_summary() {
        let dir = temp_dir("action");
        let adapter = linear_adapter("ok", Q_MODULE, 3, 3, &[1.0, 0.0, 0.0, 2.0, 3.0, 0.0]);
        let path = dir.join("ok.btla");
        write_adapter(&path, &adapter);
        let out = dir.join("out.safetensors");
        let mut args = swarm_merge_args("ws://127.0.0.1:1", "http://127.0.0.1:1", &out);
        args.input = vec![path];
        // Keep the CLI merge action path exercised with a local input only.
        args.relays = None;
        args.blossom = None;
        args.json = true;
        run_lora_action(&LoraAction::Merge(args)).unwrap();
        assert!(out.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    struct MockWsRelay {
        addr: SocketAddr,
        events: Arc<Mutex<Vec<NostrEvent>>>,
        stop: Arc<AtomicBool>,
        accept_handle: Option<JoinHandle<()>>,
        conn_handles: Arc<Mutex<Vec<JoinHandle<()>>>>,
    }

    impl MockWsRelay {
        fn start(initial: Vec<NostrEvent>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let addr = listener.local_addr().unwrap();
            let events = Arc::new(Mutex::new(initial));
            let stop = Arc::new(AtomicBool::new(false));
            let conn_handles: Arc<Mutex<Vec<JoinHandle<()>>>> = Arc::new(Mutex::new(Vec::new()));

            let store = Arc::clone(&events);
            let stop_flag = Arc::clone(&stop);
            let handles = Arc::clone(&conn_handles);
            let accept_handle = std::thread::spawn(move || {
                while !stop_flag.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((stream, _peer)) => {
                            let _ = stream.set_nonblocking(false);
                            let store = Arc::clone(&store);
                            let stop = Arc::clone(&stop_flag);
                            let handle = std::thread::spawn(move || {
                                handle_ws_connection(stream, &store, &stop);
                            });
                            if let Ok(mut conns) = handles.lock() {
                                conns.push(handle);
                            }
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        Err(_) => break,
                    }
                }
            });

            Self {
                addr,
                events,
                stop,
                accept_handle: Some(accept_handle),
                conn_handles,
            }
        }

        fn url(&self) -> String {
            format!("ws://{}", self.addr)
        }

        fn events(&self) -> Vec<NostrEvent> {
            self.events.lock().unwrap().clone()
        }
    }

    impl Drop for MockWsRelay {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(handle) = self.accept_handle.take() {
                let _ = handle.join();
            }
            if let Ok(mut handles) = self.conn_handles.lock() {
                for handle in handles.drain(..) {
                    let _ = handle.join();
                }
            }
        }
    }

    fn handle_ws_connection(
        stream: TcpStream,
        events: &Arc<Mutex<Vec<NostrEvent>>>,
        stop: &Arc<AtomicBool>,
    ) {
        let Ok(mut ws) = tungstenite::accept(stream) else {
            return;
        };
        let _ = ws
            .get_mut()
            .set_read_timeout(Some(Duration::from_millis(100)));
        let _ = ws.get_mut().set_write_timeout(Some(Duration::from_secs(1)));

        while !stop.load(Ordering::SeqCst) {
            match ws.read() {
                Ok(Message::Text(text)) => {
                    handle_client_frame(text.as_str(), &mut ws, events);
                }
                Ok(Message::Close(_)) => {
                    let _ = ws.close(None);
                    let _ = ws.flush();
                    break;
                }
                Ok(
                    Message::Ping(_) | Message::Pong(_) | Message::Binary(_) | Message::Frame(_),
                ) => {}
                Err(tungstenite::Error::Io(err))
                    if matches!(
                        err.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) => {}
                Err(_) => break,
            }
        }
    }

    fn handle_client_frame(
        text: &str,
        ws: &mut tungstenite::WebSocket<TcpStream>,
        events: &Arc<Mutex<Vec<NostrEvent>>>,
    ) {
        let Ok(frame) = serde_json::from_str::<serde_json::Value>(text) else {
            return;
        };
        let Some(items) = frame.as_array() else {
            return;
        };
        match items.first().and_then(serde_json::Value::as_str) {
            Some("EVENT") => {
                let Some(event_value) = items.get(1) else {
                    return;
                };
                let Ok(event) = serde_json::from_value::<NostrEvent>(event_value.clone()) else {
                    return;
                };
                let event_id = event.id.clone();
                if let Ok(mut store) = events.lock() {
                    store.push(event);
                }
                let ok_frame = serde_json::json!(["OK", event_id, true, ""]);
                let _ = ws.send(Message::Text(ok_frame.to_string().into()));
            }
            Some("REQ") => {
                let sub_id = items
                    .get(1)
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("sub")
                    .to_owned();
                let filter = items
                    .get(2)
                    .and_then(|value| serde_json::from_value::<NostrFilter>(value.clone()).ok())
                    .unwrap_or_default();
                let matched = {
                    match events.lock() {
                        Ok(store) => {
                            let mut list: Vec<NostrEvent> = store
                                .iter()
                                .filter(|event| filter.matches(event))
                                .cloned()
                                .collect();
                            if let Some(limit) = filter.limit {
                                list.truncate(limit);
                            }
                            list
                        }
                        Err(_) => Vec::new(),
                    }
                };
                for event in matched {
                    let frame_value = serde_json::json!(["EVENT", sub_id, event]);
                    if ws
                        .send(Message::Text(frame_value.to_string().into()))
                        .is_err()
                    {
                        return;
                    }
                }
                let eose = serde_json::json!(["EOSE", sub_id]);
                let _ = ws.send(Message::Text(eose.to_string().into()));
            }
            Some(_) | None => {}
        }
    }

    struct MockBlossomServer {
        addr: SocketAddr,
        blobs: Arc<Mutex<HashMap<String, Vec<u8>>>>,
        stop: Arc<AtomicBool>,
        accept_handle: Option<JoinHandle<()>>,
        conn_handles: Arc<Mutex<Vec<JoinHandle<()>>>>,
    }

    impl MockBlossomServer {
        fn start() -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let addr = listener.local_addr().unwrap();
            let blobs = Arc::new(Mutex::new(HashMap::new()));
            let stop = Arc::new(AtomicBool::new(false));
            let conn_handles: Arc<Mutex<Vec<JoinHandle<()>>>> = Arc::new(Mutex::new(Vec::new()));

            let store = Arc::clone(&blobs);
            let stop_flag = Arc::clone(&stop);
            let handles = Arc::clone(&conn_handles);
            let accept_handle = std::thread::spawn(move || {
                while !stop_flag.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((stream, _peer)) => {
                            let _ = stream.set_nonblocking(false);
                            let store = Arc::clone(&store);
                            let handle = std::thread::spawn(move || {
                                handle_blossom_connection(stream, &store);
                            });
                            if let Ok(mut conns) = handles.lock() {
                                conns.push(handle);
                            }
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        Err(_) => break,
                    }
                }
            });

            Self {
                addr,
                blobs,
                stop,
                accept_handle: Some(accept_handle),
                conn_handles,
            }
        }

        fn url(&self) -> String {
            format!("http://{}", self.addr)
        }

        fn blobs(&self) -> HashMap<String, Vec<u8>> {
            self.blobs.lock().unwrap().clone()
        }
    }

    impl Drop for MockBlossomServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(handle) = self.accept_handle.take() {
                let _ = handle.join();
            }
            if let Ok(mut handles) = self.conn_handles.lock() {
                for handle in handles.drain(..) {
                    let _ = handle.join();
                }
            }
        }
    }

    fn handle_blossom_connection(stream: TcpStream, blobs: &Arc<Mutex<HashMap<String, Vec<u8>>>>) {
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
        let mut reader = BufReader::new(stream);
        let mut request_line = String::new();
        if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
            return;
        }
        let mut parts = request_line.split_whitespace();
        let method = parts.next().unwrap_or("").to_owned();
        let path = parts.next().unwrap_or("").to_owned();

        let mut content_length = 0usize;
        let mut sha_header: Option<String> = None;
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).unwrap_or(0);
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((name, value)) = line.split_once(':') {
                let value = value.trim();
                if name.trim().eq_ignore_ascii_case("content-length") {
                    content_length = value.parse().unwrap_or(0);
                } else if name.trim().eq_ignore_ascii_case("x-sha-256") {
                    sha_header = Some(value.to_owned());
                }
            }
        }

        let (status, response_body) = if method == "PUT" && path == "/upload" {
            let mut body = vec![0u8; content_length];
            if reader.read_exact(&mut body).is_err() {
                return;
            }
            if let Some(sha) = sha_header {
                if let Ok(mut store) = blobs.lock() {
                    store.insert(sha, body);
                }
                ("HTTP/1.1 200 OK", Vec::new())
            } else {
                ("HTTP/1.1 400 Bad Request", Vec::new())
            }
        } else if method == "GET" && path.len() > 1 {
            let stored = {
                let Ok(store) = blobs.lock() else {
                    return;
                };
                store.get(path.trim_start_matches('/')).cloned()
            };
            match stored {
                Some(bytes) => ("HTTP/1.1 200 OK", bytes),
                None => ("HTTP/1.1 404 Not Found", Vec::new()),
            }
        } else {
            ("HTTP/1.1 404 Not Found", Vec::new())
        };

        let head = format!(
            "{status}\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            response_body.len()
        );
        let stream = reader.get_mut();
        let _ = stream.write_all(head.as_bytes());
        let _ = stream.write_all(&response_body);
        let _ = stream.flush();
    }

    fn publish_args(
        input: PathBuf,
        relays: String,
        blossom: String,
        nsec: Option<String>,
        manifest: Option<PathBuf>,
    ) -> LoraPublishArgs {
        LoraPublishArgs {
            input,
            relays,
            blossom,
            nsec,
            version: "1.0.0".to_owned(),
            license: "Apache-2.0".to_owned(),
            provenance: "community corpus".to_owned(),
            languages: "en,th".to_owned(),
            tags: "lang".to_owned(),
            manifest,
        }
    }

    fn swarm_merge_args(relays: &str, blossom: &str, output: &Path) -> LoraMergeCliArgs {
        LoraMergeCliArgs {
            input: Vec::new(),
            method: LoraMergeMethodArg::Linear,
            weights: None,
            no_normalize: false,
            density: 0.2,
            dropout: 0.9,
            seed: 42,
            base_model: None,
            output: output.to_path_buf(),
            delta_out: None,
            json: false,
            relays: Some(relays.to_owned()),
            blossom: Some(blossom.to_owned()),
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn lora_swarm_publish_list_pull_fetch_and_merge_e2e() {
        let dir = temp_dir("swarm_e2e");
        let relay = MockWsRelay::start(Vec::new());
        let blossom = MockBlossomServer::start();
        let relay_url = relay.url();
        let blossom_url = blossom.url();

        let first = linear_adapter(
            "team/adapter",
            Q_MODULE,
            3,
            3,
            &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
        );
        let second = linear_adapter("second", Q_MODULE, 3, 3, &[3.0, 0.0, 0.0, 1.0, 0.0, 1.0]);
        let first_path = dir.join("first.btla");
        let second_path = dir.join("second.btla");
        write_adapter(&first_path, &first);
        write_adapter(&second_path, &second);

        let keys = NostrKeypair::generate_seeded(7788);
        let nsec = keys.nsec().unwrap();
        let published_manifest_path = dir.join("published/first.json");
        run_lora_publish(&publish_args(
            first_path,
            relay_url.clone(),
            blossom_url.clone(),
            Some(nsec.clone()),
            Some(published_manifest_path.clone()),
        ))
        .unwrap();

        let mut second_publish = publish_args(
            second_path,
            relay_url.clone(),
            blossom_url.clone(),
            Some(nsec.clone()),
            None,
        );
        second_publish.version = "2.0.0".to_owned();
        second_publish.license = "MIT".to_owned();
        second_publish.provenance = "community Rust corpus".to_owned();
        second_publish.languages = "code".to_owned();
        second_publish.tags = "code".to_owned();
        run_lora_publish(&second_publish).unwrap();

        let published_json = fs::read_to_string(&published_manifest_path).unwrap();
        let published: HubArtifactManifest = serde_json::from_str(&published_json).unwrap();
        assert_eq!(published.id, "team/adapter");
        assert_eq!(published.version, "1.0.0");
        assert_eq!(published.license, "Apache-2.0");
        assert_eq!(published.provenance, "community corpus");
        assert_eq!(published.languages, vec!["en", "th"]);
        assert_eq!(published.tags, vec!["lang"]);
        assert_eq!(published.publisher_pubkey, keys.pubkey_hex());
        assert_eq!(published.files.len(), 1);
        assert_eq!(published.files[0].filename, "team_adapter.lora.bin");
        let stored = blossom.blobs();
        let blob = stored
            .get(&published.files[0].sha256)
            .expect("published adapter blob missing from mock blossom")
            .clone();
        assert_eq!(blob, first.encode(ActivationCodec::F16).unwrap());

        let hub_events: Vec<NostrEvent> = relay
            .events()
            .into_iter()
            .filter(|event| event.kind == KIND_HUB_MANIFEST)
            .collect();
        assert_eq!(hub_events.len(), 2);
        assert!(hub_events.iter().all(|event| event.verify_id().unwrap()));

        let listed = list_lora_adapters(&LoraListArgs {
            relays: relay_url.clone(),
            blossom: None,
            json: false,
        })
        .unwrap();
        assert_eq!(listed.len(), 2);
        let listed_first = listed
            .iter()
            .find(|manifest| manifest.id == "team/adapter")
            .unwrap();
        assert_eq!(listed_first.version, "1.0.0");
        assert_eq!(listed_first.license, "Apache-2.0");
        assert_eq!(listed_first.provenance, "community corpus");
        assert_eq!(listed_first.files.len(), 1);
        run_lora_list(&LoraListArgs {
            relays: relay_url.clone(),
            blossom: None,
            json: true,
        })
        .unwrap();

        let pulled_path = dir.join("pulled/nested/team.btla");
        let pull_manifest_path = dir.join("pulled/meta/manifest.json");
        run_lora_pull(&LoraPullArgs {
            relays: relay_url.clone(),
            blossom: blossom_url.clone(),
            id_or_hash: "team/adapter".to_owned(),
            output: Some(pulled_path.clone()),
            install: false,
            manifest: Some(pull_manifest_path.clone()),
        })
        .unwrap();
        let pulled_bytes = fs::read(&pulled_path).unwrap();
        let pulled = LoraAdapter::decode(&pulled_bytes).unwrap();
        assert_eq!(pulled.id, "team/adapter");
        assert_eq!(pulled.rank, 2);
        assert!((pulled.alpha - 4.0).abs() < 1e-6);
        assert_eq!(pulled.modules(), vec![Q_MODULE.to_owned()]);
        assert_eq!(pulled_bytes, pulled.encode(ActivationCodec::F32).unwrap());
        let key_b = format!("{Q_MODULE}.lora_b");
        let original_b = first.tensors.get(&key_b).unwrap().to_vec_f32().unwrap();
        let pulled_b = pulled.tensors.get(&key_b).unwrap().to_vec_f32().unwrap();
        assert_close(&pulled_b, &original_b, 5e-3);
        let pulled_manifest: HubArtifactManifest =
            serde_json::from_str(&fs::read_to_string(&pull_manifest_path).unwrap()).unwrap();
        assert_eq!(pulled_manifest.id, "team/adapter");
        assert_eq!(pulled_manifest.version, "1.0.0");

        let pulled_at = dir.join("pulled/by_at.btla");
        run_lora_pull(&LoraPullArgs {
            relays: relay_url.clone(),
            blossom: blossom_url.clone(),
            id_or_hash: "team/adapter@1.0.0".to_owned(),
            output: Some(pulled_at.clone()),
            install: false,
            manifest: None,
        })
        .unwrap();
        assert!(pulled_at.exists());

        let pulled_hash = dir.join("pulled/by_hash.btla");
        run_lora_pull(&LoraPullArgs {
            relays: relay_url.clone(),
            blossom: blossom_url.clone(),
            id_or_hash: listed_first.files[0].sha256.clone(),
            output: Some(pulled_hash.clone()),
            install: false,
            manifest: None,
        })
        .unwrap();
        assert_eq!(fs::read(&pulled_hash).unwrap(), pulled_bytes);

        let lora_home = dir.join("lora-install-home");
        let lora_store = bitos_ai_store::Store::from_home(&lora_home);
        run_lora_pull_with_store(
            &LoraPullArgs {
                relays: relay_url.clone(),
                blossom: blossom_url.clone(),
                id_or_hash: "team/adapter".to_owned(),
                output: None,
                install: true,
                manifest: None,
            },
            &lora_store,
        )
        .unwrap();
        let installed = lora_store.paths().adapters_dir().join("team_adapter.btla");
        assert!(installed.is_file());
        let installed_adapter = LoraAdapter::decode(&fs::read(&installed).unwrap()).unwrap();
        assert_eq!(installed_adapter.id, "team/adapter");

        let fetch_dir = dir.join("fetched/swarm");
        let fetch_summary = fetch_lora_adapters(&LoraFetchArgs {
            relays: relay_url.clone(),
            blossom: blossom_url.clone(),
            output: fetch_dir.clone(),
            json: false,
        })
        .unwrap();
        assert_eq!(fetch_summary.count, 2);
        assert_eq!(fetch_summary.files.len(), 2);
        let mut names: Vec<String> = fetch_summary
            .files
            .iter()
            .map(|file| {
                Path::new(&file.path)
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        names.sort();
        assert_eq!(
            names,
            vec!["second.btla".to_owned(), "team_adapter.btla".to_owned()]
        );
        let fetched_path = fetch_dir.join("team_adapter.btla");
        let fetched = LoraAdapter::decode(&fs::read(&fetched_path).unwrap()).unwrap();
        assert_eq!(fetched.id, "team/adapter");
        let fetched_b = fetched.tensors.get(&key_b).unwrap().to_vec_f32().unwrap();
        assert_close(&fetched_b, &original_b, 5e-3);
        run_lora_fetch(&LoraFetchArgs {
            relays: relay_url.clone(),
            blossom: blossom_url.clone(),
            output: fetch_dir,
            json: true,
        })
        .unwrap();

        let merged_path = dir.join("merged/swarm_delta.safetensors");
        let mut merge_cli = swarm_merge_args(&relay_url, &blossom_url, &merged_path);
        merge_cli.no_normalize = true;
        let merge_summary = run_lora_merge_cli(&merge_cli).unwrap();
        assert_eq!(merge_summary.method, "linear");
        assert_eq!(merge_summary.modules, 1);
        let mut sources = merge_summary.source_adapters.clone();
        sources.sort();
        assert_eq!(
            sources,
            vec!["second".to_owned(), "team/adapter".to_owned()]
        );
        let (values, dims) = tensor_values(&merged_path, Q_MODULE);
        assert_eq!(dims, vec![3, 3]);
        assert_close(
            &values,
            &[8.0, 0.0, 0.0, 0.0, 4.0, 0.0, 2.0, 2.0, 0.0],
            1e-3,
        );

        // Writing the pulled manifest JSON under an existing directory path fails cleanly.
        let err = run_lora_pull(&LoraPullArgs {
            relays: relay_url,
            blossom: blossom_url,
            id_or_hash: "team/adapter".to_owned(),
            output: Some(dir.join("pulled/bad_manifest.btla")),
            install: false,
            manifest: Some(dir.join("pulled")),
        })
        .unwrap_err();
        assert!(format!("{err:#}").contains("failed to write"), "{err:#}");

        let _ = fs::remove_dir_all(&dir);
    }

    fn assert_err_contains<T: std::fmt::Debug>(result: Result<T>, needle: &str) {
        let err = result.unwrap_err();
        let rendered = format!("{err:#}");
        assert!(
            rendered.contains(needle),
            "expected `{needle}` in `{rendered}`"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn lora_swarm_validates_sources_inputs_and_metadata() {
        let dir = temp_dir("swarm_errors");
        let adapter = linear_adapter("ok", Q_MODULE, 3, 3, &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0]);
        let adapter_path = dir.join("ok.btla");
        write_adapter(&adapter_path, &adapter);
        let keys = NostrKeypair::generate_seeded(9901);
        let nsec = keys.nsec().unwrap();
        let dummy_relays = "ws://127.0.0.1:1".to_owned();
        let dummy_blossom = "http://127.0.0.1:1".to_owned();
        let out = dir.join("out.safetensors");

        let mut merge_args_cli = LoraMergeCliArgs {
            input: Vec::new(),
            method: LoraMergeMethodArg::Linear,
            weights: None,
            no_normalize: false,
            density: 0.2,
            dropout: 0.9,
            seed: 42,
            base_model: None,
            output: out.clone(),
            delta_out: None,
            json: false,
            relays: None,
            blossom: None,
        };
        assert_err_contains(
            run_lora_merge_cli(&merge_args_cli),
            "provide --input .btla files or --relays with --blossom",
        );
        merge_args_cli.input = vec![adapter_path.clone()];
        merge_args_cli.relays = Some(dummy_relays.clone());
        merge_args_cli.blossom = Some(dummy_blossom.clone());
        assert_err_contains(
            run_lora_merge_cli(&merge_args_cli),
            "--input cannot be combined with swarm --relays/--blossom; use one source",
        );
        merge_args_cli.blossom = None;
        assert_err_contains(
            run_lora_merge_cli(&merge_args_cli),
            "--input cannot be combined with swarm --relays/--blossom; use one source",
        );
        merge_args_cli.input.clear();
        merge_args_cli.relays = Some(dummy_relays.clone());
        assert_err_contains(
            run_lora_merge_cli(&merge_args_cli),
            "provide --input .btla files or --relays with --blossom",
        );
        merge_args_cli.blossom = Some(dummy_blossom.clone());
        merge_args_cli.delta_out = Some(out.clone());
        assert_err_contains(
            run_lora_merge_cli(&merge_args_cli),
            "--delta-out must differ",
        );
        merge_args_cli.delta_out = None;
        merge_args_cli.density = 0.0;
        assert_err_contains(run_lora_merge_cli(&merge_args_cli), "--density");
        merge_args_cli.density = 0.2;

        let pub_args = publish_args(
            adapter_path.clone(),
            " , ".to_owned(),
            dummy_blossom.clone(),
            Some(nsec.clone()),
            None,
        );
        assert_err_contains(
            publish_lora_adapter(&pub_args),
            "at least one Nostr relay URL",
        );
        let pub_args = publish_args(
            adapter_path.clone(),
            dummy_relays.clone(),
            "   ".to_owned(),
            Some(nsec.clone()),
            None,
        );
        assert_err_contains(
            publish_lora_adapter(&pub_args),
            "a Blossom server URL is required",
        );
        assert_err_contains(
            list_lora_adapters(&LoraListArgs {
                relays: " , ".to_owned(),
                blossom: None,
                json: false,
            }),
            "at least one Nostr relay URL",
        );
        assert_err_contains(
            run_lora_pull(&LoraPullArgs {
                relays: dummy_relays.clone(),
                blossom: dummy_blossom.clone(),
                id_or_hash: "   ".to_owned(),
                output: Some(dir.join("never.btla")),
                install: false,
                manifest: None,
            }),
            "--id-or-hash must not be empty",
        );
        assert_err_contains(
            fetch_lora_adapters(&LoraFetchArgs {
                relays: "  ".to_owned(),
                blossom: dummy_blossom.clone(),
                output: dir.join("fetch_a"),
                json: false,
            }),
            "at least one Nostr relay URL",
        );
        assert_err_contains(
            fetch_lora_adapters(&LoraFetchArgs {
                relays: dummy_relays.clone(),
                blossom: "   ".to_owned(),
                output: dir.join("fetch_b"),
                json: false,
            }),
            "a Blossom server URL is required",
        );

        let missing = dir.join("missing.btla");
        let pub_args = publish_args(
            missing,
            dummy_relays.clone(),
            dummy_blossom.clone(),
            Some(nsec.clone()),
            None,
        );
        assert_err_contains(
            publish_lora_adapter(&pub_args),
            "failed to read LoRA adapter",
        );
        let empty = dir.join("empty.btla");
        fs::write(&empty, []).unwrap();
        let pub_args = publish_args(
            empty,
            dummy_relays.clone(),
            dummy_blossom.clone(),
            Some(nsec.clone()),
            None,
        );
        assert_err_contains(publish_lora_adapter(&pub_args), "is empty");
        let bad = dir.join("bad.btla");
        fs::write(&bad, b"NOPE-not-an-adapter").unwrap();
        let pub_args = publish_args(
            bad,
            dummy_relays.clone(),
            dummy_blossom.clone(),
            Some(nsec.clone()),
            None,
        );
        assert_err_contains(
            publish_lora_adapter(&pub_args),
            "failed to decode LoRA adapter",
        );

        for (field, needle) in [
            ("version", "--version"),
            ("license", "--license"),
            ("provenance", "--provenance"),
        ] {
            let mut pub_args = publish_args(
                adapter_path.clone(),
                dummy_relays.clone(),
                dummy_blossom.clone(),
                Some(nsec.clone()),
                None,
            );
            match field {
                "version" => pub_args.version = "  ".to_owned(),
                "license" => pub_args.license = String::new(),
                _ => pub_args.provenance = " ".to_owned(),
            }
            assert_err_contains(publish_lora_adapter(&pub_args), needle);
        }

        let raw_nsec = "nsec1invalid";
        let pub_args = publish_args(
            adapter_path,
            dummy_relays,
            dummy_blossom,
            Some(raw_nsec.to_owned()),
            None,
        );
        let err = publish_lora_adapter(&pub_args).unwrap_err();
        let rendered = format!("{err:#}");
        assert!(rendered.contains("failed to parse publisher Nostr key"));
        assert!(!rendered.contains(raw_nsec));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lora_swarm_unknown_adapter_and_empty_swarm_errors() {
        let dir = temp_dir("swarm_empty");
        let relay = MockWsRelay::start(Vec::new());
        let blossom = MockBlossomServer::start();
        let relay_url = relay.url();
        let blossom_url = blossom.url();

        assert_err_contains(
            run_lora_pull(&LoraPullArgs {
                relays: relay_url.clone(),
                blossom: blossom_url.clone(),
                id_or_hash: "missing/adapter".to_owned(),
                output: Some(dir.join("missing.btla")),
                install: false,
                manifest: None,
            }),
            "not found",
        );
        assert_err_contains(
            run_lora_pull(&LoraPullArgs {
                relays: relay_url.clone(),
                blossom: blossom_url.clone(),
                id_or_hash: String::new(),
                output: Some(dir.join("empty_target.btla")),
                install: false,
                manifest: None,
            }),
            "--id-or-hash must not be empty",
        );
        assert_err_contains(
            run_lora_merge_cli(&swarm_merge_args(
                &relay_url,
                &blossom_url,
                &dir.join("empty_merge.safetensors"),
            )),
            "no LoRA adapters found on relays",
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lora_safe_filenames_and_collision_planning() {
        assert_eq!(
            safe_lora_filename("team/adapter").unwrap(),
            "team_adapter.btla"
        );
        assert_eq!(
            safe_lora_filename("café/lora:v1").unwrap(),
            "caf__lora_v1.btla"
        );
        assert_eq!(safe_lora_filename("a-b_c.d").unwrap(), "a-b_c.d.btla");
        for bad in ["", ".", ".."] {
            assert!(
                safe_lora_filename(bad).is_err(),
                "id {bad:?} must be rejected"
            );
        }

        let adapters = vec![
            LoraAdapter::new("a/b", None, 2, 4.0).unwrap(),
            LoraAdapter::new("a_b", None, 2, 4.0).unwrap(),
            LoraAdapter::new("a:b", None, 2, 4.0).unwrap(),
        ];
        assert_eq!(
            plan_lora_filenames(&adapters).unwrap(),
            vec![
                "a_b.btla".to_owned(),
                "a_b_1.btla".to_owned(),
                "a_b_2.btla".to_owned()
            ]
        );
    }

    #[test]
    fn lora_swarm_rejects_empty_relays_and_blossom_for_pull_and_merge() {
        let dir = temp_dir("empty_network");
        let out = dir.join("never.btla");
        assert_err_contains(
            run_lora_pull(&LoraPullArgs {
                relays: "  ".to_owned(),
                blossom: "http://127.0.0.1:1".to_owned(),
                id_or_hash: "team/adapter".to_owned(),
                output: Some(out.clone()),
                install: false,
                manifest: None,
            }),
            "at least one Nostr relay URL",
        );
        assert_err_contains(
            run_lora_pull(&LoraPullArgs {
                relays: "ws://127.0.0.1:1".to_owned(),
                blossom: "   ".to_owned(),
                id_or_hash: "team/adapter".to_owned(),
                output: Some(out.clone()),
                install: false,
                manifest: None,
            }),
            "a Blossom server URL is required",
        );
        assert!(!out.exists());

        let swarm_out = dir.join("merged.safetensors");
        let mut merge = swarm_merge_args("  ", "http://127.0.0.1:1", &swarm_out);
        assert_err_contains(
            run_lora_merge_cli(&merge),
            "provide --input .btla files or --relays with --blossom",
        );
        merge.relays = Some(" , ".to_owned());
        merge.blossom = Some("http://127.0.0.1:1".to_owned());
        assert_err_contains(run_lora_merge_cli(&merge), "at least one Nostr relay URL");
        merge.relays = Some("ws://127.0.0.1:1".to_owned());
        merge.blossom = Some("   ".to_owned());
        assert_err_contains(
            run_lora_merge_cli(&merge),
            "provide --input .btla files or --relays with --blossom",
        );
        assert!(!swarm_out.exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
