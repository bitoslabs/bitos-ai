//! Declarative `clap` CLI definition for `bitos-ai` (T-08.4).
//!
//! Every subcommand supports `--help`, global `--config`, flag overrides,
//! and `BITOS_AI_*` environment variables.

use std::path::PathBuf;

use bitos_ai_net::p2p::tensor_wire::ActivationCodec;
use clap::{Args, Parser, Subcommand, ValueEnum};

#[allow(unused_imports)]
use crate::build_info;

/// BitOS Intelligence — Open Intelligence Infrastructure (Native Rust + Nostr + QUIC P2P).
#[derive(Debug, Parser)]
#[command(
    name = "bitos-ai",
    version = build_info::VERSION,
    long_version = build_info::LONG_VERSION,
    about,
    propagate_version = true
)]
pub struct Cli {
    /// Path to TOML configuration file.
    #[arg(
        long,
        global = true,
        env = "BITOS_AI_CONFIG",
        default_value = "configs/default.toml"
    )]
    pub config: PathBuf,

    /// Allow falling back to the built-in deterministic demo model when `--model` is omitted.
    #[arg(long, global = true)]
    pub allow_demo: bool,

    /// Subcommand to execute.
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
#[allow(clippy::large_enum_variant)]
pub enum Commands {
    /// Show hardware, enabled Cargo features, backend & model preset info.
    Info(InfoArgs),
    /// Inspect, validate, or initialize the runtime configuration file.
    Config {
        #[command(subcommand)]
        action: ConfigAction,
    },
    /// Diagnose configuration, backend, store permissions, models, and server readiness.
    Doctor(DoctorArgs),
    /// List running BitOS Intelligence server processes from runtime state.
    Ps(PsArgs),
    /// Benchmark inference latency and throughput for a model id or file path.
    Bench(BenchArgs),
    /// Manage locally installed models (import, list, show, verify, remove, default).
    Model {
        #[command(subcommand)]
        action: ModelAction,
    },
    /// Train or inspect the multilingual Byte-level BPE tokenizer (EN/TH/LO/code).
    Tokenizer {
        #[command(subcommand)]
        action: TokenizerAction,
    },
    /// Prepare, clean, deduplicate & shard training datasets.
    Data {
        #[command(subcommand)]
        action: DataAction,
    },
    /// Run Pre-training, SFT, DPO, LoRA, or DiLoCo distributed training.
    Train(TrainArgs),
    /// Run Perplexity, TH/EN/LO, Reasoning & Hallucination benchmarks.
    Eval(EvalArgs),
    /// Quantize model weights to INT8 (`Q8_0`) or INT4 (`Q4_0`/`Q4_K`).
    Quantize(QuantizeArgs),
    /// Interactive streaming chat client (local, remote HTTP, or Nostr DVM).
    Chat(ChatArgs),
    /// Compute text embeddings locally or via an OpenAI-compatible `/v1/embeddings` endpoint.
    Embed(EmbedArgs),
    /// Start OpenAI-compatible HTTP/SSE & WebSocket API server.
    Serve(ServeArgs),
    /// Start a self-hosted BUD-01 content-addressed Blossom blob server.
    Blossom(BlossomServeArgs),
    /// Run Nostr NIP-90 DVM AI provider node.
    Nostr {
        #[command(subcommand)]
        action: NostrAction,
    },
    /// Publish, search, pull, or verify community models and datasets on the Hub.
    Hub {
        #[command(subcommand)]
        action: HubAction,
    },
    /// LoRA adapter swarm utilities (merge community `.btla` adapters).
    Lora {
        #[command(subcommand)]
        action: LoraAction,
    },
    /// Join a LAN (`mDNS`) or Internet (`QUIC`/`Nostr`) compute cluster, advertise `--service`
    /// capabilities, or launch a `sidecar` worker (`scripts/workers/*.py`).
    Worker(WorkerArgs),
    /// Run AI Agent runtime with tool/function calling and memory.
    Agent(AgentArgs),
    /// Interact with the Compute Marketplace HTTP API (workers, jobs, escrow, tick).
    Marketplace(MarketplaceArgs),
    /// QUIC P2P cluster certificate utilities.
    P2p {
        #[command(subcommand)]
        action: P2pAction,
    },
    /// Generate shell completion scripts (bash, zsh, fish, powershell).
    Completion(CompletionArgs),
}

/// Arguments for `bitos-ai completion`.
#[derive(Debug, Args)]
pub struct CompletionArgs {
    /// Target shell for the completion script.
    #[arg(value_enum)]
    pub shell: CompletionShellArg,
}

/// Supported shells for `bitos-ai completion`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CompletionShellArg {
    Bash,
    Zsh,
    Fish,
    Powershell,
}

/// Arguments for `bitos-ai info`.
#[derive(Debug, Args)]
pub struct InfoArgs {
    /// Print the system information as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Configuration subcommands (`bitos-ai config ...`).
#[derive(Debug, Subcommand)]
pub enum ConfigAction {
    /// Print the resolved configuration and its source path.
    Show(ConfigShowArgs),
    /// Validate the configuration file and report errors.
    Validate(ConfigValidateArgs),
    /// Write a commented default configuration file.
    Init(ConfigInitArgs),
    /// Print the effective configuration file path.
    Path(ConfigPathArgs),
}

/// Arguments for `bitos-ai config show`.
#[derive(Debug, Args)]
pub struct ConfigShowArgs {
    /// Print the configuration as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `bitos-ai config validate`.
#[derive(Debug, Args)]
pub struct ConfigValidateArgs {
    /// Print the validation result as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `bitos-ai config init`.
#[derive(Debug, Args)]
pub struct ConfigInitArgs {
    /// Overwrite an existing configuration file.
    #[arg(long)]
    pub force: bool,
    /// Write the configuration to this path instead of the effective config path.
    #[arg(long)]
    pub output: Option<PathBuf>,
    /// Print the written path as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `bitos-ai config path`.
#[derive(Debug, Args)]
pub struct ConfigPathArgs {
    /// Print the path as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `bitos-ai doctor`.
#[derive(Debug, Args)]
pub struct DoctorArgs {
    /// Print structured check results as JSON.
    #[arg(long)]
    pub json: bool,
    /// Apply safe fixes (create dirs, chmod, clean stale locks/runtime/temp files).
    #[arg(long)]
    pub fix: bool,
    /// Write a redacted `.tar.gz` diagnostics support bundle (optional path; defaults to
    /// `bitos-ai-support-bundle.tar.gz` in the current directory).
    #[arg(
        long,
        value_name = "PATH",
        num_args = 0..=1,
        default_missing_value = "bitos-ai-support-bundle.tar.gz",
        help = "Write a redacted .tar.gz diagnostics support bundle (optional PATH)"
    )]
    pub bundle: Option<PathBuf>,
}

/// Arguments for `bitos-ai ps`.
#[derive(Debug, Args)]
pub struct PsArgs {
    /// Print running servers as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `bitos-ai bench`.
#[derive(Debug, Args)]
pub struct BenchArgs {
    /// Registered model id / SHA-256 prefix or a model file path.
    pub model: String,
    /// Optional tokenizer JSON matching the model vocabulary.
    #[arg(long, env = "BITOS_AI_TOKENIZER")]
    pub tokenizer: Option<PathBuf>,
    /// Number of prompt tokens to prefill (default 32).
    #[arg(long, default_value_t = 32)]
    pub prompt_tokens: usize,
    /// Number of output tokens to generate (default 16).
    #[arg(long, default_value_t = 16)]
    pub output_tokens: usize,
    /// Print benchmark metrics as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Local model store subcommands (`bitos-ai model ...`).
#[derive(Debug, Subcommand)]
#[allow(clippy::large_enum_variant)]
pub enum ModelAction {
    /// List installed models from the local store.
    List(ModelListArgs),
    /// Show metadata for an installed model id/hash or a model file path.
    Show(ModelShowArgs),
    /// Import a model weights file (and optional tokenizer) into the local store.
    #[command(disable_version_flag = true)]
    Import(ModelImportArgs),
    /// Remove one or more models from the local store.
    Remove(ModelRemoveArgs),
    /// Verify SHA-256 checksums of installed models.
    Verify(ModelVerifyArgs),
    /// Show or set the default model used when `--model` is omitted.
    Default(ModelDefaultArgs),
    /// Print the resolved weights path for a model id/hash or file path.
    Path(ModelPathArgs),
    /// Download and verify a model from the Hub, a Blossom server, or an HTTP URL.
    Pull(ModelPullArgs),
    /// Report store disk usage and remove unreferenced files.
    Gc(ModelGcArgs),
}

/// Sort order for `bitos-ai model list`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ModelSortArg {
    Name,
    Size,
    Modified,
}

/// Arguments for `bitos-ai model list`.
#[derive(Debug, Args)]
pub struct ModelListArgs {
    /// Print the model list as a JSON array.
    #[arg(long)]
    pub json: bool,
    /// Sort order: name, size, or modified.
    #[arg(long, value_enum, default_value_t = ModelSortArg::Name)]
    pub sort: ModelSortArg,
    /// List model files in a directory instead of the local store.
    #[arg(long, conflicts_with = "service")]
    pub dir: Option<PathBuf>,
    /// List models from an OpenAI-compatible HTTP service (`GET /v1/models`).
    #[arg(long, conflicts_with = "dir", env = "BITOS_AI_SERVICE")]
    pub service: Option<String>,
}

/// Arguments for `bitos-ai model show`.
#[derive(Debug, Args)]
pub struct ModelShowArgs {
    /// Registered model id / SHA-256 (prefix) or a model file path.
    pub model: String,
    /// Print the model metadata as JSON.
    #[arg(long)]
    pub json: bool,
    /// Show all metadata fields (including tokenizer and timestamps).
    #[arg(long)]
    pub verbose: bool,
}

/// Arguments for `bitos-ai model import`.
#[derive(Debug, Args)]
pub struct ModelImportArgs {
    /// Path to a `.safetensors`, `.btq`, or other model weights file.
    pub path: PathBuf,
    /// Model identifier to register (defaults to the source file stem).
    #[arg(long)]
    pub id: Option<String>,
    /// Model version string (default `0.1.0`).
    #[arg(long)]
    pub version: Option<String>,
    /// Architecture label (default `unknown`).
    #[arg(long)]
    pub architecture: Option<String>,
    /// License identifier or statement (ADR-006; default `unspecified`).
    #[arg(long)]
    pub license: Option<String>,
    /// Provenance/source description (defaults to the source path).
    #[arg(long)]
    pub provenance: Option<String>,
    /// Optional tokenizer JSON copied into the local store alongside the model.
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,
    /// Quantization label (`none`, `q8_0`, `q4_0`, `q4_k`).
    #[arg(long)]
    pub quantization: Option<String>,
    /// Format override (defaults to file extension).
    #[arg(long)]
    pub format: Option<String>,
    /// Tag to attach to the model entry (repeatable).
    #[arg(long = "tag")]
    pub tags: Vec<String>,
    /// Replace an existing entry with the same id.
    #[arg(long)]
    pub force: bool,
    /// Print the registered model entry as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `bitos-ai model remove`.
#[derive(Debug, Args)]
pub struct ModelRemoveArgs {
    /// Model ids or SHA-256 prefixes to remove.
    #[arg(required = true, num_args = 1..)]
    pub ids: Vec<String>,
    /// Also delete model/tokenizer files owned by the local store.
    #[arg(long)]
    pub delete_files: bool,
    /// Confirm deletion without prompting.
    #[arg(long)]
    pub yes: bool,
    /// Print a JSON summary.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `bitos-ai model verify`.
#[derive(Debug, Args)]
pub struct ModelVerifyArgs {
    /// Model ids or SHA-256 prefixes to verify (omit with `--all`).
    pub ids: Vec<String>,
    /// Verify every registered model.
    #[arg(long)]
    pub all: bool,
    /// Print verification outcomes as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `bitos-ai model default`.
#[derive(Debug, Args)]
pub struct ModelDefaultArgs {
    /// Registered model id to set as the default (omit to show current default).
    pub model: Option<String>,
    /// Clear the configured default model.
    #[arg(long, conflicts_with = "model")]
    pub clear: bool,
    /// Print the result as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `bitos-ai model path`.
#[derive(Debug, Args)]
pub struct ModelPathArgs {
    /// Registered model id / SHA-256 (prefix) or a model file path.
    pub model: String,
    /// Print the resolved paths as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `bitos-ai model pull` (resumable verified downloads).
#[derive(Debug, Args)]
pub struct ModelPullArgs {
    /// Hub artifact id (`id`, `id@version`, or SHA-256), Blossom SHA-256, or `http(s)://` URL.
    pub target: String,
    /// Model identifier to register (defaults to the manifest id or URL file stem).
    #[arg(long, value_name = "ID")]
    pub id: Option<String>,
    /// Expected 64-hex SHA-256 digest (required for direct URL and Blossom pulls).
    #[arg(long, value_name = "SHA256")]
    pub sha256: Option<String>,
    /// Expected file size in bytes (optional; validated when set).
    #[arg(long, value_name = "BYTES")]
    pub size: Option<u64>,
    /// Output file name inside the model directory (defaults to the manifest/URL name).
    #[arg(long, value_name = "NAME")]
    pub file: Option<String>,
    /// Comma-separated Nostr relay URLs to query for Hub manifests.
    #[arg(long, env = "BITOS_AI_NOSTR_RELAYS", default_value = "")]
    pub relays: String,
    /// Blossom HTTP blob server URL used to download artifact files.
    #[arg(long, env = "BITOS_AI_BLOSSOM_SERVER", default_value = "")]
    pub blossom: String,
    /// Optional license recorded in the store (defaults to manifest license or `unspecified`).
    #[arg(long)]
    pub license: Option<String>,
    /// Optional provenance recorded in the store.
    #[arg(long)]
    pub provenance: Option<String>,
    /// Replace an existing model entry with the same id.
    #[arg(long)]
    pub force: bool,
    /// Print the registered model entry as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `bitos-ai model gc`.
#[derive(Debug, Args)]
pub struct ModelGcArgs {
    /// Report what would be removed without deleting files.
    #[arg(long)]
    pub dry_run: bool,
    /// Also remove orphaned `.part`/`.tmp` download files without active locks.
    #[arg(long)]
    pub include_partials: bool,
    /// Print the report as JSON.
    #[arg(long)]
    pub json: bool,
}

/// P2P subcommands for the QUIC P2P stack.
#[derive(Debug, Subcommand)]
pub enum P2pAction {
    /// Generate a cluster CA and node certificates for `worker --p2p-cert/--p2p-key/--p2p-ca`.
    Keygen(P2pKeygenArgs),
    /// Publish a signed Nostr kind 21059 P2P ticket announcement to relays.
    Signal(P2pSignalArgs),
    /// Poll Nostr kind 21059 P2P ticket announcements from relays.
    Discover(P2pDiscoverArgs),
}

/// Encoding format for generated P2P certificate and key files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum PemFormatArg {
    /// Binary DER-encoded files.
    Der,
    /// Base64 PEM-encoded files (`CERTIFICATE` / `PRIVATE KEY` blocks).
    Pem,
}

/// Arguments for `bitos-ai p2p keygen`.
#[derive(Debug, Args)]
pub struct P2pKeygenArgs {
    /// Output directory for generated certificate/key files (created if missing).
    #[arg(long, env = "BITOS_AI_P2P_OUTPUT", value_name = "DIR")]
    pub output: PathBuf,
    /// Number of node certificates to generate (1..=64).
    #[arg(long, env = "BITOS_AI_P2P_NODES", default_value_t = 1)]
    pub nodes: usize,
    /// Certificate common name for generated node certificates.
    #[arg(long, env = "BITOS_AI_P2P_COMMON_NAME", default_value = "localhost")]
    pub common_name: String,
    /// Comma-separated DNS subject alternative names (e.g. `localhost,node.local`).
    #[arg(long, env = "BITOS_AI_P2P_DNS", default_value = "localhost")]
    pub dns: String,
    /// Comma-separated IP subject alternative names (e.g. `127.0.0.1`).
    #[arg(long, env = "BITOS_AI_P2P_IP", default_value = "127.0.0.1")]
    pub ip: String,
    /// Certificate validity in days (1..=36500) for the CA and node certificates.
    #[arg(long, env = "BITOS_AI_P2P_DAYS", default_value_t = 3_650)]
    pub days: u32,
    /// Common name for the generated cluster CA certificate.
    #[arg(long, env = "BITOS_AI_P2P_CA_NAME", default_value = "BitOS Cluster CA")]
    pub ca_name: String,
    /// Encoding format for generated certificate and key files.
    #[arg(
        long,
        env = "BITOS_AI_P2P_FORMAT",
        value_enum,
        default_value_t = PemFormatArg::Der
    )]
    pub format: PemFormatArg,
    /// Overwrite existing certificate/key files in the output directory.
    #[arg(long, default_value_t = false)]
    pub force: bool,
    /// Print a pretty JSON summary of the written files instead of human-readable output.
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

/// Arguments for `bitos-ai p2p signal`.
#[derive(Debug, Args)]
pub struct P2pSignalArgs {
    /// Comma-separated Nostr relay URLs used to publish the ticket.
    #[arg(long, env = "BITOS_AI_NOSTR_RELAYS")]
    pub relays: String,
    /// Node id advertised in the P2P ticket.
    #[arg(long)]
    pub node_id: String,
    /// Direct address advertised in the ticket (e.g. `127.0.0.1:9001`).
    #[arg(long)]
    pub direct_addr: Option<String>,
    /// Relay URL advertised in the ticket.
    #[arg(long)]
    pub relay_url: Option<String>,
    /// Optional target node id for directed signaling (`p` tag).
    #[arg(long)]
    pub target: Option<String>,
    /// NIP-19 `nsec1...` signing secret key (never logged).
    #[arg(long, env = "BITOS_AI_NOSTR_NSEC")]
    pub nsec: Option<String>,
    /// Print a pretty JSON summary instead of human-readable output.
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

/// Arguments for `bitos-ai p2p discover`.
#[derive(Debug, Args)]
pub struct P2pDiscoverArgs {
    /// Comma-separated Nostr relay URLs used to query tickets.
    #[arg(long, env = "BITOS_AI_NOSTR_RELAYS")]
    pub relays: String,
    /// Optional target node id: include broadcasts and signals directed to this node.
    #[arg(long)]
    pub target: Option<String>,
    /// Print a pretty JSON array instead of human-readable output.
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

#[derive(Debug, Subcommand)]
pub enum TokenizerAction {
    /// Train a Byte-level BPE tokenizer from a UTF-8 text file or directory.
    Train {
        #[arg(long, env = "BITOS_AI_TOKENIZER_INPUT")]
        input: PathBuf,
        #[arg(long, env = "BITOS_AI_VOCAB_SIZE", default_value_t = 32_000)]
        vocab_size: usize,
        #[arg(long, env = "BITOS_AI_TOKENIZER_OUTPUT")]
        output: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
pub enum DataAction {
    /// Clean, deduplicate, and shard text into mmap `.bin` files.
    Prepare {
        #[arg(long, env = "BITOS_AI_DATA_INPUT")]
        input: PathBuf,
        #[arg(long, env = "BITOS_AI_DATA_OUTPUT")]
        output: PathBuf,
        #[arg(long, env = "BITOS_AI_TOKENIZER")]
        tokenizer: Option<PathBuf>,
        #[arg(long, env = "BITOS_AI_DATA_LANGS", default_value = "en,th,lo")]
        lang: String,
        #[arg(long, default_value = "minhash")]
        dedup: String,
    },
    /// Ingest public notes from Nostr relays (Web of Trust filtered).
    NostrSync {
        #[arg(long, env = "BITOS_AI_NOSTR_RELAYS", default_value = "")]
        relays: String,
        #[arg(long, env = "BITOS_AI_WOT_SEED")]
        wot_seed: Option<String>,
        #[arg(long, env = "BITOS_AI_DATA_OUTPUT")]
        output: PathBuf,
    },
    /// Clean, convert, and chunk a document batch between supported formats.
    Transform {
        #[arg(long, env = "BITOS_AI_DATA_INPUT")]
        input: PathBuf,
        #[arg(long, env = "BITOS_AI_DATA_OUTPUT")]
        output: PathBuf,
        #[arg(long, default_value = "txt")]
        from: String,
        #[arg(long, default_value = "jsonl")]
        to: String,
        #[arg(long, default_value_t = 512)]
        chunk_size: usize,
        #[arg(long, default_value_t = false)]
        no_clean: bool,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum TrainStageArg {
    Pretrain,
    Sft,
    Dpo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum PresetArg {
    Nano,
    Small,
    Base,
    Large,
}

/// Training compute precision selected via `--dtype`/`[device].dtype`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DtypeArg {
    F32,
    Bf16,
    F16,
}

impl DtypeArg {
    /// Parse a config `[device].dtype` value.
    pub fn from_config_str(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "f32" => Ok(Self::F32),
            "bf16" => Ok(Self::Bf16),
            "f16" | "fp16" => Ok(Self::F16),
            other => Err(format!(
                "unknown dtype `{other}` (expected f32 | bf16 | f16)"
            )),
        }
    }
}

/// Custom transformer architecture dimensions resolved from `[model]` config.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelDimsArg {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub tie_embeddings: bool,
}

/// Activation/pseudo-gradient compression codec for DiLoCo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ActivationCodecArg {
    /// Lossless 32-bit float (config: `none` or `f32`).
    #[value(name = "f32")]
    F32,
    /// IEEE-754 16-bit half precision (config: `fp16` or `f16`).
    #[value(name = "f16")]
    F16,
    /// Symmetric per-tensor 8-bit quantization (config: `int8`).
    #[value(name = "int8")]
    Int8,
}

impl ActivationCodecArg {
    /// Parse a config `activation_compression` value.
    ///
    /// Accepts `none`/`f32` -> [`Self::F32`], `fp16`/`f16` -> [`Self::F16`],
    /// and `int8` -> [`Self::Int8`].
    pub fn from_config_str(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "none" | "f32" => Ok(Self::F32),
            "fp16" | "f16" => Ok(Self::F16),
            "int8" => Ok(Self::Int8),
            other => Err(format!(
                "unknown activation compression codec `{other}` (expected none | fp16 | int8)"
            )),
        }
    }

    /// Convert this CLI value into the wire [`ActivationCodec`].
    #[must_use]
    pub const fn as_activation_codec(self) -> ActivationCodec {
        match self {
            Self::F32 => ActivationCodec::F32,
            Self::F16 => ActivationCodec::F16,
            Self::Int8 => ActivationCodec::Int8,
        }
    }
}

/// Distributed training mode selector for `bitos-ai train --distributed <mode>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DistributedModeArg {
    /// Synchronized DiLoCo training across QUIC peers.
    Diloco,
}

#[derive(Debug, Args)]
pub struct TrainArgs {
    #[arg(long, env = "BITOS_AI_TRAIN_STAGE", value_enum, default_value_t = TrainStageArg::Pretrain)]
    pub stage: TrainStageArg,
    #[arg(long, env = "BITOS_AI_MODEL_PRESET", value_enum, default_value_t = PresetArg::Nano)]
    pub preset: PresetArg,
    #[arg(long, env = "BITOS_AI_DATA_DIR")]
    pub data: Option<PathBuf>,
    /// Optional tokenizer JSON (`bitos-bpe-v1` or HuggingFace `tokenizer.json`);
    /// its `vocab_size` defines the trained model's embedding vocabulary.
    #[arg(long, env = "BITOS_AI_TOKENIZER")]
    pub tokenizer: Option<PathBuf>,
    #[arg(long, env = "BITOS_AI_LORA_RANK")]
    pub lora_rank: Option<usize>,
    /// Optional LoRA scaling alpha (defaults to 2 * rank when omitted).
    #[arg(long, env = "BITOS_AI_LORA_ALPHA")]
    pub lora_alpha: Option<f32>,
    #[arg(long, env = "BITOS_AI_RESUME")]
    pub resume: Option<PathBuf>,
    #[arg(long, env = "BITOS_AI_DILOCO", default_value_t = false)]
    pub diloco: bool,
    /// Number of local AdamW steps per DiLoCo round (defaults to --max-steps when omitted).
    #[arg(long, env = "BITOS_AI_DILOCO_INNER_STEPS")]
    pub diloco_inner_steps: Option<usize>,
    /// Activation/pseudo-gradient compression codec for DiLoCo (f32|f16|int8; default f16).
    #[arg(
        long,
        env = "BITOS_AI_DILOCO_CODEC",
        value_enum,
        default_value_t = ActivationCodecArg::F16
    )]
    pub diloco_codec: ActivationCodecArg,
    /// Distributed training mode (`diloco` synchronizes pseudo-gradients across `--peers` over QUIC).
    #[arg(long, env = "BITOS_AI_DISTRIBUTED", value_enum)]
    pub distributed: Option<DistributedModeArg>,
    /// Number of local steps between distributed DiLoCo synchronization rounds.
    #[arg(long, env = "BITOS_AI_SYNC_EVERY")]
    pub sync_every: Option<usize>,
    /// Comma-separated peer tickets (`bitos-p2p://<node_id>?direct=<addr>&relay=`) for distributed training.
    #[arg(long, env = "BITOS_AI_PEERS", value_delimiter = ',')]
    pub peers: Vec<String>,
    /// Local node identifier advertised to peers.
    #[arg(long, env = "BITOS_AI_NODE_ID")]
    pub node_id: Option<String>,
    /// Data shard index for disjoint multi-worker training (`0..num_shards`).
    #[arg(long, env = "BITOS_AI_SHARD_INDEX", default_value_t = 0)]
    pub shard_index: usize,
    /// Total number of contiguous data shards to split the token stream into.
    #[arg(long, env = "BITOS_AI_NUM_SHARDS", default_value_t = 1)]
    pub num_shards: usize,
    /// UDP bind address for the distributed-training QUIC listener (default `127.0.0.1:0`).
    #[arg(long, env = "BITOS_AI_P2P_BIND")]
    pub p2p_bind: Option<String>,
    /// Certificate chain file(s), DER or PEM, for distributed-training QUIC identity.
    #[arg(long, env = "BITOS_AI_P2P_CERT", value_delimiter = ',')]
    pub p2p_cert: Vec<PathBuf>,
    /// PKCS#8 private key file matching `--p2p-cert`.
    #[arg(long, env = "BITOS_AI_P2P_KEY")]
    pub p2p_key: Option<PathBuf>,
    /// Trusted root CA certificate file(s), DER or PEM, for distributed-training peers.
    #[arg(long, env = "BITOS_AI_P2P_CA", value_delimiter = ',')]
    pub p2p_ca: Vec<PathBuf>,
    /// Expected TLS server name (SNI) for peer QUIC certificates.
    #[arg(long, env = "BITOS_AI_P2P_SERVER_NAME", default_value = "localhost")]
    pub p2p_server_name: String,
    #[arg(long, env = "BITOS_AI_MAX_STEPS", default_value_t = 100)]
    pub max_steps: usize,
    #[arg(long, env = "BITOS_AI_LR", default_value_t = 3e-4)]
    pub lr: f32,
    /// Number of sequences per micro-batch.
    #[arg(long, env = "BITOS_AI_BATCH_SIZE", default_value_t = 1)]
    pub batch_size: usize,
    /// Number of micro-batches accumulated per optimizer step.
    #[arg(long, env = "BITOS_AI_GRAD_ACCUM_STEPS", default_value_t = 1)]
    pub grad_accum_steps: usize,
    /// Decoupled AdamW weight decay.
    #[arg(long, env = "BITOS_AI_WEIGHT_DECAY", default_value_t = 0.01)]
    pub weight_decay: f32,
    /// Global L2 gradient norm clipping threshold.
    #[arg(long, env = "BITOS_AI_GRAD_CLIP", default_value_t = 1.0)]
    pub grad_clip: f32,
    /// Number of linear learning-rate warmup steps.
    #[arg(long, env = "BITOS_AI_WARMUP_STEPS", default_value_t = 0)]
    pub warmup_steps: usize,
    /// Minimum cosine-decay learning rate (defaults to 10% of `--lr`).
    #[arg(long, env = "BITOS_AI_MIN_LR")]
    pub min_lr: Option<f32>,
    /// Save optimizer checkpoints every N steps (0 disables; requires `--checkpoint-dir`).
    #[arg(long, env = "BITOS_AI_SAVE_EVERY_STEPS")]
    pub save_every_steps: Option<usize>,
    /// Evaluate validation perplexity every N steps (0 disables periodic evaluation).
    #[arg(long, env = "BITOS_AI_EVAL_EVERY_STEPS")]
    pub eval_every_steps: Option<usize>,
    /// Directory for optimizer checkpoints saved during pre-training.
    #[arg(long, env = "BITOS_AI_CHECKPOINT_DIR")]
    pub checkpoint_dir: Option<PathBuf>,
    /// LoRA training dropout probability in `[0, 1)`.
    #[arg(long, env = "BITOS_AI_LORA_DROPOUT")]
    pub lora_dropout: Option<f32>,
    /// Comma-separated LoRA target projections (`q_proj,k_proj,v_proj,o_proj`).
    #[arg(long, env = "BITOS_AI_LORA_TARGET_MODULES")]
    pub lora_target_modules: Option<String>,
    /// Training precision (`f32`, `bf16`, or `f16`; `bf16`/`f16` enable mixed precision for pre-training).
    #[arg(long, env = "BITOS_AI_DTYPE", value_enum)]
    pub dtype: Option<DtypeArg>,
    /// Custom model dimensions resolved from `[model]` config (preset is used when absent).
    #[arg(skip)]
    pub model_dims: Option<ModelDimsArg>,
    /// Optional output `.safetensors` path for the trained model weights.
    #[arg(long, env = "BITOS_AI_TRAIN_OUTPUT")]
    pub output: Option<PathBuf>,
    /// Optional output `.btla` path for the trained LoRA adapter (requires `--lora-rank`).
    #[arg(long, env = "BITOS_AI_TRAIN_ADAPTER_OUT")]
    pub adapter_out: Option<PathBuf>,
    /// Adapter identifier embedded in the exported `.btla` file.
    #[arg(
        long,
        env = "BITOS_AI_TRAIN_ADAPTER_ID",
        default_value = "bitos-cli-lora"
    )]
    pub adapter_id: String,
}

#[derive(Debug, Args)]
pub struct EvalArgs {
    #[arg(long, env = "BITOS_AI_MODEL")]
    pub model: PathBuf,
    /// Optional tokenizer JSON (`bitos-bpe-v1` or HuggingFace `tokenizer.json`).
    #[arg(long, env = "BITOS_AI_TOKENIZER")]
    pub tokenizer: Option<PathBuf>,
    #[arg(long, env = "BITOS_AI_EVAL_SUITE", default_value = "all")]
    pub suite: String,
    /// Run the held-out evaluation gate (assistant NLL/perplexity thresholds).
    #[arg(long, env = "BITOS_AI_EVAL_GATE", default_value_t = false)]
    pub gate: bool,
    /// Held-out chat JSONL dataset for the evaluation gate.
    #[arg(
        long,
        env = "BITOS_AI_EVAL_GATE_DATASET",
        default_value = "data/bitos_seed/v0.1/evaluation/seed_eval.jsonl"
    )]
    pub gate_dataset: PathBuf,
    /// Maximum allowed held-out assistant perplexity for the gate.
    #[arg(long, env = "BITOS_AI_EVAL_GATE_MAX_PPL")]
    pub gate_max_ppl: Option<f64>,
    /// Maximum allowed held-out mean assistant NLL for the gate.
    #[arg(long, env = "BITOS_AI_EVAL_GATE_MAX_LOSS")]
    pub gate_max_loss: Option<f64>,
    /// Minimum held-out records required for the gate.
    #[arg(long, env = "BITOS_AI_EVAL_GATE_MIN_RECORDS", default_value_t = 1)]
    pub gate_min_records: usize,
    /// Write a JSON evaluation report (suite + optional gate) to this path.
    #[arg(long, env = "BITOS_AI_EVAL_OUTPUT")]
    pub output: Option<PathBuf>,
    /// Emit JSON instead of Markdown on stdout.
    #[arg(long, env = "BITOS_AI_EVAL_JSON", default_value_t = false)]
    pub json: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum QuantMethodArg {
    #[value(name = "q8_0", alias = "q8-0")]
    Q8_0,
    #[value(name = "q4_0", alias = "q4-0")]
    Q4_0,
    #[value(name = "q4_k", alias = "q4k")]
    Q4K,
}

#[derive(Debug, Args)]
pub struct QuantizeArgs {
    #[arg(long, env = "BITOS_AI_QUANT_INPUT")]
    pub input: PathBuf,
    #[arg(long, env = "BITOS_AI_QUANT_OUTPUT")]
    pub output: PathBuf,
    #[arg(long, env = "BITOS_AI_QUANT_METHOD", value_enum, default_value_t = QuantMethodArg::Q4_0)]
    pub method: QuantMethodArg,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum RuntimeModeArg {
    Local,
    Remote,
    Nostr,
}

#[derive(Debug, Args)]
pub struct ChatArgs {
    #[arg(long, env = "BITOS_AI_MODE", value_enum, default_value_t = RuntimeModeArg::Local)]
    pub mode: RuntimeModeArg,
    #[arg(long, env = "BITOS_AI_MODEL")]
    pub model: Option<PathBuf>,
    /// Optional tokenizer JSON (`bitos-bpe-v1` or HuggingFace `tokenizer.json`).
    #[arg(long, env = "BITOS_AI_TOKENIZER")]
    pub tokenizer: Option<PathBuf>,
    #[arg(long, env = "BITOS_AI_ENDPOINT")]
    pub endpoint: Option<String>,
    #[arg(long, env = "BITOS_AI_NPUB")]
    pub npub: Option<String>,
    /// Comma-separated Nostr relay URLs for `--mode nostr` (omit to use the local in-memory bus).
    #[arg(long, env = "BITOS_AI_NOSTR_RELAYS")]
    pub relays: Option<String>,
    #[arg(long, env = "BITOS_AI_TEMP", default_value_t = 0.7)]
    pub temp: f32,
    #[arg(long, env = "BITOS_AI_TOP_P", default_value_t = 0.9)]
    pub top_p: f32,
    /// Top-K token filtering (`0` disables Top-K filtering).
    #[arg(long, env = "BITOS_AI_TOP_K", default_value_t = 40)]
    pub top_k: usize,
    /// Min-P threshold in `[0.0, 1.0)` relative to the top token probability.
    #[arg(long, env = "BITOS_AI_MIN_P", default_value_t = 0.05)]
    pub min_p: f32,
    /// Multiplicative repetition penalty (`1.0` disables; must be `> 0.0`).
    #[arg(long, env = "BITOS_AI_REPETITION_PENALTY", default_value_t = 1.1)]
    pub repetition_penalty: f32,
    #[arg(long, env = "BITOS_AI_MAX_TOKENS", default_value_t = 256)]
    pub max_tokens: usize,
    /// Optional draft model (`.safetensors`) for lossless speculative decoding in `--mode local`.
    #[arg(long, env = "BITOS_AI_DRAFT_MODEL")]
    pub draft_model: Option<PathBuf>,
    /// Draft tokens proposed per target verification step (`1..=16`; default 4).
    #[arg(long, env = "BITOS_AI_DRAFT_K", default_value_t = 4)]
    pub draft_k: usize,
}

/// Embedding pooling strategy exposed by `bitos-ai embed`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum EmbedPoolingArg {
    /// Average hidden states across all input tokens.
    Mean,
    /// Use the final input token's hidden state.
    #[value(name = "last_token", alias = "last-token", alias = "last")]
    LastToken,
}

impl EmbedPoolingArg {
    /// Stable lowercase wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::LastToken => "last_token",
        }
    }
}

/// Arguments for `bitos-ai embed`.
#[derive(Debug, Args)]
pub struct EmbedArgs {
    /// Input text, `@path` to read a file, an existing file path, or `-` for stdin
    /// (repeatable; multiple inputs are embedded as one batch).
    #[arg(
        long = "input",
        alias = "text",
        value_name = "TEXT|PATH|-",
        action = clap::ArgAction::Append
    )]
    pub input: Vec<String>,
    /// Positional input text(s), `@path`, existing file paths, or `-` for stdin.
    #[arg(value_name = "INPUT")]
    pub positional: Vec<String>,
    /// Read input text from a file (`-` for stdin; repeatable).
    #[arg(
        long = "input-file",
        alias = "file",
        value_name = "PATH",
        action = clap::ArgAction::Append
    )]
    pub input_files: Vec<String>,
    /// Local model id/path (or remote model id sent in the request body).
    #[arg(long, env = "BITOS_AI_MODEL")]
    pub model: Option<PathBuf>,
    /// Optional tokenizer JSON (`bitos-bpe-v1` or HuggingFace `tokenizer.json`) for local models.
    #[arg(long, env = "BITOS_AI_TOKENIZER")]
    pub tokenizer: Option<PathBuf>,
    /// Remote OpenAI-compatible base URL; when set, calls `<url>/v1/embeddings`
    /// instead of running the local model.
    #[arg(long, env = "BITOS_AI_ENDPOINT")]
    pub endpoint: Option<String>,
    /// Optional Bearer API key for a remote `/v1/embeddings` endpoint (never printed).
    #[arg(long, env = "BITOS_AI_API_KEY")]
    pub api_key: Option<String>,
    /// Embedding pooling strategy (`mean` or `last_token`).
    #[arg(
        long,
        env = "BITOS_AI_EMBED_POOLING",
        value_enum,
        default_value_t = EmbedPoolingArg::Mean
    )]
    pub pooling: EmbedPoolingArg,
    /// L2-normalize output vectors (default true; disable with `--no-normalize`).
    #[arg(long, env = "BITOS_AI_EMBED_NORMALIZE", default_value_t = true)]
    pub normalize: bool,
    /// Disable L2 normalization of output vectors.
    #[arg(long, default_value_t = false, conflicts_with = "normalize")]
    pub no_normalize: bool,
    /// Print the OpenAI-compatible embeddings response as JSON.
    #[arg(long, env = "BITOS_AI_EMBED_JSON", default_value_t = false)]
    pub json: bool,
}

impl EmbedArgs {
    /// Effective L2-normalization flag (`--normalize` enabled and not disabled by `--no-normalize`).
    #[must_use]
    pub const fn effective_normalize(&self) -> bool {
        self.normalize && !self.no_normalize
    }
}

#[derive(Debug, Args)]
#[allow(clippy::struct_excessive_bools)]
pub struct ServeArgs {
    #[arg(long, env = "BITOS_AI_HTTP_BIND", default_value = "127.0.0.1:8080")]
    pub bind: String,
    #[arg(long, env = "BITOS_AI_MODEL")]
    pub model: Option<PathBuf>,
    /// Optional tokenizer JSON (`bitos-bpe-v1` or HuggingFace `tokenizer.json`).
    #[arg(long, env = "BITOS_AI_TOKENIZER")]
    pub tokenizer: Option<PathBuf>,
    /// Comma-separated remote pipeline stage tickets (`bitos-p2p://<node>?direct=<addr>&layers=<start>-<end>`).
    /// Enables distributed pipeline inference with layer 0..start executed locally.
    #[arg(long, env = "BITOS_AI_CLUSTER_PEERS", value_delimiter = ',')]
    pub cluster_peers: Vec<String>,
    /// UDP bind address for the QUIC P2P listener used by `--cluster-peers` (default `127.0.0.1:0`).
    #[arg(long, env = "BITOS_AI_P2P_BIND")]
    pub p2p_bind: Option<String>,
    /// Certificate chain file(s), DER or PEM, for `--cluster-peers` QUIC identity.
    #[arg(long, env = "BITOS_AI_P2P_CERT", value_delimiter = ',')]
    pub p2p_cert: Vec<PathBuf>,
    /// PKCS#8 private key file matching `--p2p-cert` for `--cluster-peers`.
    #[arg(long, env = "BITOS_AI_P2P_KEY")]
    pub p2p_key: Option<PathBuf>,
    /// Trusted root CA certificate file(s), DER or PEM, for `--cluster-peers`.
    #[arg(long, env = "BITOS_AI_P2P_CA", value_delimiter = ',')]
    pub p2p_ca: Vec<PathBuf>,
    /// Expected TLS server name (SNI) for peer QUIC certificates.
    #[arg(long, env = "BITOS_AI_P2P_SERVER_NAME", default_value = "localhost")]
    pub p2p_server_name: String,
    /// Comma-separated Bearer API keys (empty/omitted disables Bearer auth).
    /// Supports legacy `secret` keys and scoped `name:scope1+scope2:secret` keys
    /// (scopes: `chat`, `models`, `marketplace`, `metrics`, `admin`, or `*`).
    #[arg(long, env = "BITOS_AI_API_KEY")]
    pub api_key: Option<String>,
    /// Comma-separated admin Bearer API keys granting `/v1/admin/*` access (never printed).
    #[arg(long, env = "BITOS_AI_ADMIN_KEY")]
    pub admin_key: Option<String>,
    /// Comma-separated CORS origins allowed to call the API (empty disables CORS; exact origin or `*`).
    #[arg(long, env = "BITOS_AI_CORS_ALLOW_ORIGINS", value_delimiter = ',')]
    pub cors_allow_origins: Vec<String>,
    /// Additional CORS origins allowed for the web dashboard (merged with `--cors-allow-origins`).
    #[arg(long, env = "BITOS_AI_DASHBOARD_ORIGINS", value_delimiter = ',')]
    pub dashboard_origins: Vec<String>,
    /// Also allow the local dashboard dev origin `http://localhost:5173` via CORS.
    #[arg(long, env = "BITOS_AI_DASHBOARD_DEV_CORS", default_value_t = false)]
    pub dashboard_dev_cors: bool,
    /// Maximum requests waiting for a concurrency slot when saturated (0 disables queueing).
    #[arg(long, env = "BITOS_AI_MAX_QUEUE")]
    pub max_queue: Option<usize>,
    /// Seconds a queued request waits before returning `503 Service Unavailable` (default 30).
    #[arg(long, env = "BITOS_AI_QUEUE_TIMEOUT_SECS")]
    pub queue_timeout_secs: Option<u64>,
    #[arg(long, env = "BITOS_AI_NIP98_AUTH", default_value_t = false)]
    pub nip98_auth: bool,
    /// Optional per-client rate limit in requests per minute (omit to disable).
    #[arg(long, env = "BITOS_AI_RATE_LIMIT_RPM")]
    pub rate_limit_rpm: Option<u32>,
    /// Per-request execution timeout in seconds (0 disables timeout).
    #[arg(long, env = "BITOS_AI_REQUEST_TIMEOUT_SECS", default_value_t = 120)]
    pub request_timeout_secs: u64,
    /// TLS certificate chain files, DER or PEM (leaf first; comma-separated or repeated), to serve HTTPS.
    #[arg(long, env = "BITOS_AI_TLS_CERT", value_delimiter = ',')]
    pub tls_cert: Vec<PathBuf>,
    /// PKCS#8 private key file, DER or PEM, for native HTTPS (required with `--tls-cert`).
    #[arg(long, env = "BITOS_AI_TLS_KEY")]
    pub tls_key: Option<PathBuf>,
    /// Maximum concurrent in-flight requests (0 disables limiting; omit to use config/unlimited).
    #[arg(long, env = "BITOS_AI_MAX_CONCURRENT_REQUESTS")]
    pub max_concurrent_requests: Option<usize>,
    /// Enable the WebSocket `/ws/chat` endpoint (requires the `ws` Cargo feature; default true).
    #[arg(
        long,
        env = "BITOS_AI_ENABLE_WS",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    pub enable_ws: bool,
    /// Optional draft model (.safetensors or .btq) for lossless speculative decoding.
    #[arg(long, env = "BITOS_AI_DRAFT_MODEL")]
    pub draft_model: Option<PathBuf>,
    /// Draft tokens proposed per target verification step (1..=16; default 4).
    #[arg(long, env = "BITOS_AI_DRAFT_K", default_value_t = 4)]
    pub draft_k: usize,
    /// Maximum accepted HTTP request body size in bytes (default 1 MiB).
    #[arg(long, env = "BITOS_AI_MAX_BODY_BYTES", default_value_t = 1_048_576)]
    pub max_body_bytes: usize,
    /// Seconds to drain in-flight requests on SIGINT/SIGTERM before exiting (0 = no drain wait).
    #[arg(long, env = "BITOS_AI_SHUTDOWN_GRACE_SECS", default_value_t = 30)]
    pub shutdown_grace_secs: u64,
    /// Expose Prometheus metrics at `GET /metrics` (subject to auth when auth is enabled).
    #[arg(long, env = "BITOS_AI_ENABLE_METRICS", default_value_t = false)]
    pub enable_metrics: bool,
    /// Maximum number of models kept loaded concurrently (LRU eviction; default 1).
    #[arg(long, env = "BITOS_AI_MAX_LOADED_MODELS")]
    pub max_loaded_models: Option<usize>,
    /// Seconds a loaded model may stay idle before unloading (0 disables keep-alive expiry).
    #[arg(
        long = "keep-alive",
        alias = "keep-alive-secs",
        env = "BITOS_AI_KEEP_ALIVE_SECS"
    )]
    pub keep_alive_secs: Option<u64>,
    /// Optional `.btla` LoRA adapter merged into the initial model at startup.
    #[arg(long, env = "BITOS_AI_LORA_ADAPTER")]
    pub lora_adapter: Option<PathBuf>,
    /// Optional delay in milliseconds before reporting `/health/ready` as ready after binding.
    #[arg(long, env = "BITOS_AI_READY_DELAY_MS", default_value_t = 0)]
    pub ready_delay_ms: u64,
}

#[derive(Debug, Args)]
pub struct BlossomServeArgs {
    /// Address to bind the self-hosted BUD-01 Blossom blob server.
    #[arg(long, env = "BITOS_AI_BLOSSOM_BIND", default_value = "127.0.0.1:9095")]
    pub bind: String,
    /// Directory where content-addressed blobs are stored (created if missing).
    #[arg(
        long,
        env = "BITOS_AI_BLOSSOM_DATA_DIR",
        default_value = "data/blossom"
    )]
    pub data_dir: PathBuf,
    /// Maximum accepted upload size in bytes (must be > 0; default 64 MiB).
    #[arg(
        long,
        env = "BITOS_AI_BLOSSOM_MAX_UPLOAD_BYTES",
        default_value_t = 67_108_864
    )]
    pub max_upload_bytes: usize,
    /// Reject uploads and deletes while still serving existing blobs.
    #[arg(long, env = "BITOS_AI_BLOSSOM_READ_ONLY", default_value_t = false)]
    pub read_only: bool,
    /// TLS certificate chain files, DER or PEM (leaf first; comma-separated or repeated), to serve HTTPS.
    #[arg(long, env = "BITOS_AI_TLS_CERT", value_delimiter = ',')]
    pub tls_cert: Vec<PathBuf>,
    /// PKCS#8 private key file, DER or PEM, for native HTTPS (required with `--tls-cert`).
    #[arg(long, env = "BITOS_AI_TLS_KEY")]
    pub tls_key: Option<PathBuf>,
}

#[derive(Debug, Subcommand)]
pub enum NostrAction {
    /// Start a Nostr NIP-90 Data Vending Machine (DVM) provider node.
    Dvm {
        #[arg(long, env = "BITOS_AI_NOSTR_RELAYS", default_value = "")]
        relays: String,
        #[arg(long, env = "BITOS_AI_NOSTR_NSEC")]
        nsec: Option<String>,
        /// Override the NIP-90 job request kind (default 5050 or `[network.nostr].dvm_kind_request`).
        #[arg(long, env = "BITOS_AI_DVM_KIND_REQUEST")]
        kind_request: Option<u16>,
        /// Override the NIP-90 job result kind (default 6050 or `[network.nostr].dvm_kind_result`).
        #[arg(long, env = "BITOS_AI_DVM_KIND_RESULT")]
        kind_result: Option<u16>,
        /// Override the NIP-90 feedback kind (default 7000 or `[network.nostr].dvm_kind_feedback`).
        #[arg(long, env = "BITOS_AI_DVM_KIND_FEEDBACK")]
        kind_feedback: Option<u16>,
        #[arg(long, env = "BITOS_AI_MODEL")]
        model: Option<PathBuf>,
        /// Optional tokenizer JSON (`bitos-bpe-v1` or HuggingFace `tokenizer.json`).
        #[arg(long, env = "BITOS_AI_TOKENIZER")]
        tokenizer: Option<PathBuf>,
        #[arg(long, env = "BITOS_AI_REQUIRE_NIP44", default_value_t = true)]
        require_nip44: bool,
        #[arg(long, env = "BITOS_AI_POW_BITS", default_value_t = 0)]
        pow_bits: u8,
        #[arg(long, env = "BITOS_AI_PRICE_MSATS", default_value_t = 0)]
        price_msats: u64,
        /// Stop after processing this many jobs (omit to run continuously).
        #[arg(long, env = "BITOS_AI_DVM_MAX_JOBS")]
        max_jobs: Option<usize>,
        /// Relay poll interval in milliseconds.
        #[arg(long, env = "BITOS_AI_DVM_POLL_MS", default_value_t = 250)]
        poll_interval_ms: u64,
        /// Initial reconnect backoff delay in milliseconds for relay connections.
        #[arg(long, env = "BITOS_AI_NOSTR_RECONNECT_INITIAL_MS")]
        reconnect_initial_ms: Option<u64>,
        /// Maximum reconnect backoff delay in milliseconds for relay connections.
        #[arg(long, env = "BITOS_AI_NOSTR_RECONNECT_MAX_MS")]
        reconnect_max_ms: Option<u64>,
    },
}

/// LoRA adapter Swarm subcommands.
#[derive(Debug, Subcommand)]
pub enum LoraAction {
    /// Merge `.btla` LoRA adapters (local files or remote Swarm) with Linear, TIES, or DARE.
    Merge(LoraMergeCliArgs),
    /// Publish a `.btla` LoRA adapter to the Hub (Nostr manifest + Blossom blob).
    #[command(disable_version_flag = true)]
    Publish(LoraPublishArgs),
    /// List LoRA adapter manifests discovered on Nostr relays.
    List(LoraListArgs),
    /// Pull one LoRA adapter from the Swarm and write a `.btla` file.
    Pull(LoraPullArgs),
    /// Fetch every LoRA adapter from the Swarm into a directory of `.btla` files.
    Fetch(LoraFetchArgs),
}

/// LoRA swarm merge algorithms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum LoraMergeMethodArg {
    /// Weighted linear combination of adapter deltas.
    Linear,
    /// TIES: trim, elect sign, and merge.
    Ties,
    /// DARE: drop entries and rescale survivors.
    Dare,
}

impl LoraMergeMethodArg {
    /// Stable lowercase method name used in metadata and JSON summaries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Ties => "ties",
            Self::Dare => "dare",
        }
    }
}

/// Programmatic arguments for local `bitos-ai lora merge` (kept for backward compatibility).
#[derive(Debug, Args)]
#[allow(clippy::struct_excessive_bools)]
pub struct LoraMergeArgs {
    /// Input `.btla` adapter files (repeatable or comma-separated).
    #[arg(long, value_delimiter = ',', value_name = "PATH")]
    pub input: Vec<PathBuf>,
    /// Merge algorithm to use.
    #[arg(long, value_enum, default_value_t = LoraMergeMethodArg::Linear)]
    pub method: LoraMergeMethodArg,
    /// Comma-separated per-adapter merge weights (defaults to uniform `1.0`).
    #[arg(long, value_name = "CSV", allow_hyphen_values = true)]
    pub weights: Option<String>,
    /// Do not normalize weights (use a weighted sum instead of a weighted average).
    #[arg(long, default_value_t = false)]
    pub no_normalize: bool,
    /// TIES density: fraction of largest-magnitude entries kept per tensor in `(0, 1]`.
    #[arg(long, default_value_t = 0.2, allow_hyphen_values = true)]
    pub density: f32,
    /// DARE drop probability in `[0, 1)`.
    #[arg(long, default_value_t = 0.9, allow_hyphen_values = true)]
    pub dropout: f32,
    /// Deterministic seed for DARE drop masks.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Optional base `.safetensors` model; when provided, applies the merged delta to it.
    #[arg(long, value_name = "PATH")]
    pub base_model: Option<PathBuf>,
    /// Output path: merged `.safetensors` model with `--base-model`, otherwise dense delta map.
    #[arg(long, value_name = "PATH")]
    pub output: PathBuf,
    /// Optional additional path to write the merged dense delta `.safetensors` map.
    #[arg(long, value_name = "PATH")]
    pub delta_out: Option<PathBuf>,
    /// Print a pretty JSON summary instead of human-readable output.
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

/// Arguments for `bitos-ai lora merge` (local `.btla` files or remote Swarm).
#[derive(Debug, Args)]
#[allow(clippy::struct_excessive_bools)]
pub struct LoraMergeCliArgs {
    /// Input `.btla` adapter files (repeatable or comma-separated; omit for Swarm merge).
    #[arg(long, value_delimiter = ',', value_name = "PATH")]
    pub input: Vec<PathBuf>,
    /// Merge algorithm to use.
    #[arg(long, value_enum, default_value_t = LoraMergeMethodArg::Linear)]
    pub method: LoraMergeMethodArg,
    /// Comma-separated per-adapter merge weights (defaults to uniform `1.0`).
    #[arg(long, value_name = "CSV", allow_hyphen_values = true)]
    pub weights: Option<String>,
    /// Do not normalize weights (use a weighted sum instead of a weighted average).
    #[arg(long, default_value_t = false)]
    pub no_normalize: bool,
    /// TIES density: fraction of largest-magnitude entries kept per tensor in `(0, 1]`.
    #[arg(long, default_value_t = 0.2, allow_hyphen_values = true)]
    pub density: f32,
    /// DARE drop probability in `[0, 1)`.
    #[arg(long, default_value_t = 0.9, allow_hyphen_values = true)]
    pub dropout: f32,
    /// Deterministic seed for DARE drop masks.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Optional base `.safetensors` model; when provided, applies the merged delta to it.
    #[arg(long, value_name = "PATH")]
    pub base_model: Option<PathBuf>,
    /// Output path: merged `.safetensors` model with `--base-model`, otherwise dense delta map.
    #[arg(long, value_name = "PATH")]
    pub output: PathBuf,
    /// Optional additional path to write the merged dense delta `.safetensors` map.
    #[arg(long, value_name = "PATH")]
    pub delta_out: Option<PathBuf>,
    /// Print a pretty JSON summary instead of human-readable output.
    #[arg(long, default_value_t = false)]
    pub json: bool,
    /// Comma-separated Nostr relay URLs to fetch community adapters from (requires `--blossom`).
    #[arg(long, env = "BITOS_AI_NOSTR_RELAYS")]
    pub relays: Option<String>,
    /// Blossom HTTP blob server URL used to download swarm adapters (requires `--relays`).
    #[arg(long, env = "BITOS_AI_BLOSSOM_SERVER")]
    pub blossom: Option<String>,
}

/// Arguments for `bitos-ai lora publish`.
#[derive(Debug, Args)]
pub struct LoraPublishArgs {
    /// Input `.btla` LoRA adapter file.
    #[arg(long, value_name = "PATH")]
    pub input: PathBuf,
    /// Comma-separated Nostr relay URLs used to publish the manifest.
    #[arg(long, env = "BITOS_AI_NOSTR_RELAYS", default_value = "")]
    pub relays: String,
    /// Blossom HTTP blob server URL (for example `http://127.0.0.1:3000`).
    #[arg(long, env = "BITOS_AI_BLOSSOM_SERVER", default_value = "")]
    pub blossom: String,
    /// NIP-19 `nsec1...` publisher secret key (never logged).
    #[arg(long, env = "BITOS_AI_NOSTR_NSEC")]
    pub nsec: Option<String>,
    /// Adapter version string (for example `1.0.0`).
    #[arg(long = "version", value_name = "VERSION")]
    pub version: String,
    /// License identifier or statement (ADR-006).
    #[arg(long)]
    pub license: String,
    /// Provenance or source description (ADR-006).
    #[arg(long)]
    pub provenance: String,
    /// Comma-separated language codes (for example `en,th`).
    #[arg(long, default_value = "")]
    pub languages: String,
    /// Comma-separated tags (for example `lang,swarm`).
    #[arg(long, default_value = "")]
    pub tags: String,
    /// Optional path to write the published Hub manifest JSON.
    #[arg(long, value_name = "PATH")]
    pub manifest: Option<PathBuf>,
}

/// Arguments for `bitos-ai lora list`.
#[derive(Debug, Args)]
pub struct LoraListArgs {
    /// Comma-separated Nostr relay URLs to query for LoRA manifests.
    #[arg(long, env = "BITOS_AI_NOSTR_RELAYS", default_value = "")]
    pub relays: String,
    /// Optional Blossom HTTP blob server URL (listing only reads relays).
    #[arg(long, env = "BITOS_AI_BLOSSOM_SERVER")]
    pub blossom: Option<String>,
    /// Print matching manifests as a pretty JSON array.
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

/// Arguments for `bitos-ai lora pull`.
#[derive(Debug, Args)]
pub struct LoraPullArgs {
    /// Comma-separated Nostr relay URLs to query for LoRA manifests.
    #[arg(long, env = "BITOS_AI_NOSTR_RELAYS", default_value = "")]
    pub relays: String,
    /// Blossom HTTP blob server URL used to download the adapter blob.
    #[arg(long, env = "BITOS_AI_BLOSSOM_SERVER", default_value = "")]
    pub blossom: String,
    /// Adapter ID, `id@version`, or any file SHA-256 hash.
    #[arg(long = "id-or-hash", value_name = "TARGET")]
    pub id_or_hash: String,
    /// Output `.btla` adapter file path (parent directories are created).
    #[arg(long, value_name = "PATH")]
    pub output: Option<PathBuf>,
    /// Install the adapter into the local store (`adapters/`) instead of writing `--output`.
    #[arg(long)]
    pub install: bool,
    /// Optional path to write the pulled Hub manifest JSON.
    #[arg(long, value_name = "PATH")]
    pub manifest: Option<PathBuf>,
}

/// Arguments for `bitos-ai lora fetch`.
#[derive(Debug, Args)]
pub struct LoraFetchArgs {
    /// Comma-separated Nostr relay URLs to query for LoRA manifests.
    #[arg(long, env = "BITOS_AI_NOSTR_RELAYS", default_value = "")]
    pub relays: String,
    /// Blossom HTTP blob server URL used to download adapter blobs.
    #[arg(long, env = "BITOS_AI_BLOSSOM_SERVER", default_value = "")]
    pub blossom: String,
    /// Output directory for fetched `.btla` adapter files (created if missing).
    #[arg(long, value_name = "DIR")]
    pub output: PathBuf,
    /// Print a pretty JSON summary instead of human-readable output.
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

/// Hub subcommands for the decentralized Model & Dataset Hub (`T-11.1`).
#[derive(Debug, Subcommand)]
pub enum HubAction {
    /// Publish files to Blossom and advertise the artifact manifest on Nostr relays.
    #[command(disable_version_flag = true)]
    Publish(HubPublishArgs),
    /// Search Hub artifact manifests indexed on Nostr relays.
    Search(HubSearchArgs),
    /// Pull and verify all files of a Hub artifact into an output directory.
    Pull(HubPullArgs),
    /// Verify a Hub artifact's file SHA-256 hashes without writing artifact files.
    Verify(HubVerifyArgs),
}

/// Artifact category accepted by Hub commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum HubKindArg {
    /// Base model weights.
    Model,
    /// Low-rank LoRA adapter.
    #[value(name = "lora_adapter")]
    LoraAdapter,
    /// Dataset shards or corpus files.
    Dataset,
    /// Tokenizer files.
    Tokenizer,
}

/// Arguments for `bitos-ai hub publish`.
#[derive(Debug, Args)]
pub struct HubPublishArgs {
    /// Comma-separated Nostr relay URLs used to publish the manifest.
    #[arg(long, env = "BITOS_AI_NOSTR_RELAYS", default_value = "")]
    pub relays: String,
    /// Blossom HTTP blob server URL (for example `http://127.0.0.1:3000`).
    #[arg(long, env = "BITOS_AI_BLOSSOM_SERVER", default_value = "")]
    pub blossom: String,
    /// NIP-19 `nsec1...` publisher secret key (never logged).
    #[arg(long, env = "BITOS_AI_NOSTR_NSEC")]
    pub nsec: Option<String>,
    /// Artifact kind.
    #[arg(long, value_enum)]
    pub kind: HubKindArg,
    /// Artifact identifier (for example `bitos/nano-en-th-lo`).
    #[arg(long)]
    pub id: String,
    /// Artifact version string (for example `1.0.0`).
    #[arg(long = "version", value_name = "VERSION")]
    pub version: String,
    /// License identifier or statement (ADR-006).
    #[arg(long)]
    pub license: String,
    /// Provenance or source description (ADR-006).
    #[arg(long)]
    pub provenance: String,
    /// Comma-separated language codes (for example `en,th,lo`).
    #[arg(long, default_value = "")]
    pub languages: String,
    /// Comma-separated tags (for example `q4_0,edge`).
    #[arg(long, default_value = "")]
    pub tags: String,
    /// File to upload to Blossom and reference in the manifest (repeatable).
    #[arg(long = "file", required = true, value_name = "PATH")]
    pub files: Vec<PathBuf>,
    /// Optional path to write the published manifest JSON.
    #[arg(long, value_name = "PATH")]
    pub manifest: Option<PathBuf>,
}

/// Arguments for `bitos-ai hub search`.
#[derive(Debug, Args)]
pub struct HubSearchArgs {
    /// Comma-separated Nostr relay URLs to query.
    #[arg(long, env = "BITOS_AI_NOSTR_RELAYS", default_value = "")]
    pub relays: String,
    /// Filter by artifact kind.
    #[arg(long, value_enum)]
    pub kind: Option<HubKindArg>,
    /// Filter by artifact ID substring (case-insensitive).
    #[arg(long)]
    pub id: Option<String>,
    /// Filter by supported language code.
    #[arg(long)]
    pub language: Option<String>,
    /// Filter by license identifier.
    #[arg(long)]
    pub license: Option<String>,
    /// Filter by exact file SHA-256 hash.
    #[arg(long)]
    pub sha256: Option<String>,
    /// Filter by tag.
    #[arg(long)]
    pub tag: Option<String>,
    /// Print matching manifests as a pretty JSON array.
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

/// Arguments for `bitos-ai hub pull`.
#[derive(Debug, Args)]
pub struct HubPullArgs {
    /// Comma-separated Nostr relay URLs to query for manifests.
    #[arg(long, env = "BITOS_AI_NOSTR_RELAYS", default_value = "")]
    pub relays: String,
    /// Blossom HTTP blob server URL used to download artifact files.
    #[arg(long, env = "BITOS_AI_BLOSSOM_SERVER", default_value = "")]
    pub blossom: String,
    /// Artifact ID, `id@version`, or any file SHA-256 hash.
    #[arg(long = "id-or-hash", value_name = "TARGET")]
    pub id_or_hash: String,
    /// Output directory for downloaded artifact files.
    #[arg(long, value_name = "DIR")]
    pub output: Option<PathBuf>,
    /// Install a pulled model artifact into the local store (`models/<id>/` or `adapters/`).
    #[arg(long)]
    pub install: bool,
    /// Optional path to write the pulled manifest JSON.
    #[arg(long, value_name = "PATH")]
    pub manifest: Option<PathBuf>,
}

/// Arguments for `bitos-ai hub verify`.
#[derive(Debug, Args)]
pub struct HubVerifyArgs {
    /// Comma-separated Nostr relay URLs to query for manifests.
    #[arg(long, env = "BITOS_AI_NOSTR_RELAYS", default_value = "")]
    pub relays: String,
    /// Blossom HTTP blob server URL used to download artifact files for verification.
    #[arg(long, env = "BITOS_AI_BLOSSOM_SERVER", default_value = "")]
    pub blossom: String,
    /// Artifact ID, `id@version`, or any file SHA-256 hash.
    #[arg(long = "id-or-hash", value_name = "TARGET")]
    pub id_or_hash: String,
    /// Optional path to write the verified manifest JSON.
    #[arg(long, value_name = "PATH")]
    pub manifest: Option<PathBuf>,
}

#[derive(Debug, Args)]
#[allow(clippy::struct_excessive_bools)]
pub struct WorkerArgs {
    /// Optional worker subcommand (for example `sidecar` to launch a Blossom-backed Python worker).
    #[command(subcommand)]
    pub action: Option<WorkerAction>,
    #[arg(long, env = "BITOS_AI_WORKER_ROLE", default_value = "auto")]
    pub role: String,
    /// Comma-separated marketplace services advertised in `kind: 31990` capability heartbeats
    /// (alias `--services`; supported: `llm-inference`, `image-gen`, `iot-sensor`, `data-relay`,
    /// `general-compute`, `embedding`, `file-transform`, `ocr`, `transcribe`, `scrape`).
    #[arg(
        long = "service",
        visible_alias = "services",
        env = "BITOS_AI_WORKER_SERVICES",
        value_delimiter = ',',
        value_parser = parse_service_type,
        default_value = "llm-inference"
    )]
    pub services: Vec<String>,
    /// Layer assignment: `auto`, a count, or a half-open range `start..end` for `--role inference`.
    #[arg(long, env = "BITOS_AI_WORKER_LAYERS", default_value = "auto")]
    pub layers: String,
    /// Model checkpoint used when serving a pipeline stage (`--role inference --layers start..end`).
    #[arg(long, env = "BITOS_AI_MODEL")]
    pub model: Option<PathBuf>,
    /// Optional tokenizer JSON for model loading.
    #[arg(long, env = "BITOS_AI_TOKENIZER")]
    pub tokenizer: Option<PathBuf>,
    /// Optional cluster node id override (`--role trainer` / pipeline tickets); defaults to the worker pubkey.
    #[arg(long, env = "BITOS_AI_NODE_ID")]
    pub node_id: Option<String>,
    /// Training dataset path for `--role trainer` (omit for deterministic synthetic data).
    #[arg(long, env = "BITOS_AI_TRAIN_DATA_DIR")]
    pub train_data: Option<PathBuf>,
    /// Peer tickets (`bitos-p2p://...`) for distributed DiLoCo in `--role trainer`.
    #[arg(long, env = "BITOS_AI_PEERS", value_delimiter = ',')]
    pub peers: Vec<String>,
    /// Local steps between DiLoCo synchronization rounds for `--role trainer`.
    #[arg(long, env = "BITOS_AI_SYNC_EVERY")]
    pub sync_every: Option<usize>,
    /// Data shard index for disjoint `--role trainer` training.
    #[arg(long, env = "BITOS_AI_SHARD_INDEX", default_value_t = 0)]
    pub shard_index: usize,
    /// Total number of contiguous data shards for `--role trainer`.
    #[arg(long, env = "BITOS_AI_NUM_SHARDS", default_value_t = 1)]
    pub num_shards: usize,
    /// Outer DiLoCo rounds for `--role trainer` (default 1).
    #[arg(long, env = "BITOS_AI_TRAIN_ROUNDS", default_value_t = 1)]
    pub train_rounds: usize,
    /// Output `.safetensors` checkpoint for `--role trainer`.
    #[arg(long, env = "BITOS_AI_TRAIN_OUTPUT")]
    pub train_output: Option<PathBuf>,
    #[arg(long, env = "BITOS_AI_CLUSTER_NPUB")]
    pub cluster_npub: Option<String>,
    #[arg(long, env = "BITOS_AI_LAN_MDNS", default_value_t = true)]
    pub lan_mdns: bool,
    #[arg(long, env = "BITOS_AI_IDLE_ONLY", default_value_t = false)]
    pub idle_only: bool,
    #[arg(long, env = "BITOS_AI_MAX_CPU", default_value_t = 70)]
    pub max_cpu: u8,
    #[arg(long, env = "BITOS_AI_MAX_RAM", default_value_t = 4096)]
    pub max_ram: u64,
    #[arg(long, env = "BITOS_AI_MAX_TEMP", default_value_t = 75)]
    pub max_temp: u8,
    #[arg(long, env = "BITOS_AI_PAUSE_ON_BATTERY", default_value_t = true)]
    pub pause_on_battery: bool,
    /// Optional comma-separated Nostr relays for cluster capability heartbeats.
    #[arg(long, env = "BITOS_AI_NOSTR_RELAYS")]
    pub relays: Option<String>,
    /// Poll/re-evaluation interval in milliseconds.
    #[arg(long, env = "BITOS_AI_WORKER_INTERVAL_MS", default_value_t = 1000)]
    pub interval_ms: u64,
    /// Stop after this many worker loop cycles (omit to run continuously).
    #[arg(long, env = "BITOS_AI_WORKER_MAX_CYCLES")]
    pub max_cycles: Option<usize>,
    /// Enable the QUIC P2P listener and advertise a `bitos-p2p://` ticket in capability heartbeats.
    #[arg(long, env = "BITOS_AI_P2P_QUIC", default_value_t = false)]
    pub p2p_quic: bool,
    /// UDP bind address for the QUIC P2P listener (defaults to `0.0.0.0:9001` or config `quic_port`).
    #[arg(long, env = "BITOS_AI_P2P_BIND")]
    pub p2p_bind: Option<String>,
    /// Path(s) to an X.509 certificate chain, DER or PEM (leaf first; repeatable/comma-separated).
    #[arg(long, env = "BITOS_AI_P2P_CERT", value_delimiter = ',')]
    pub p2p_cert: Vec<PathBuf>,
    /// Path to the PKCS#8 private key file, DER or PEM, matching `--p2p-cert`.
    #[arg(long, env = "BITOS_AI_P2P_KEY")]
    pub p2p_key: Option<PathBuf>,
    /// Path(s) to trusted root CA certificates, DER or PEM (repeatable/comma-separated).
    #[arg(long, env = "BITOS_AI_P2P_CA", value_delimiter = ',')]
    pub p2p_ca: Vec<PathBuf>,
    /// Expected TLS server name (SNI) for peer QUIC certificates.
    #[arg(long, env = "BITOS_AI_P2P_SERVER_NAME", default_value = "localhost")]
    pub p2p_server_name: String,
    /// Bootstrap peer ticket(s) in `bitos-p2p://<node_id>?direct=<addr>` form (repeatable/comma-separated).
    #[arg(long, env = "BITOS_AI_P2P_BOOTSTRAP", value_delimiter = ',')]
    pub p2p_bootstrap: Vec<String>,
    /// Initial reconnect backoff delay in milliseconds for relay connections.
    #[arg(long, env = "BITOS_AI_NOSTR_RECONNECT_INITIAL_MS")]
    pub reconnect_initial_ms: Option<u64>,
    /// Maximum reconnect backoff delay in milliseconds for relay connections.
    #[arg(long, env = "BITOS_AI_NOSTR_RECONNECT_MAX_MS")]
    pub reconnect_max_ms: Option<u64>,
    /// IoT bridge device identifier (`--role bridge`).
    #[arg(long, env = "BITOS_AI_BRIDGE_DEVICE_ID", default_value = "esp32-01")]
    pub bridge_device_id: String,
    /// IoT bridge sensor metric (`--role bridge`).
    #[arg(long, env = "BITOS_AI_BRIDGE_METRIC", default_value = "temperature")]
    pub bridge_metric: String,
    /// IoT bridge sensor unit (`--role bridge`).
    #[arg(long, env = "BITOS_AI_BRIDGE_UNIT", default_value = "celsius")]
    pub bridge_unit: String,
    /// IoT bridge settlement mode: `free`, `paid`, or `pool` (`--role bridge`).
    #[arg(long, env = "BITOS_AI_BRIDGE_MODE", default_value = "free")]
    pub bridge_mode: String,
    /// IoT bridge per-request price in millisatoshis for paid mode (`--role bridge`).
    #[arg(long, env = "BITOS_AI_BRIDGE_PRICE_MSATS", default_value_t = 0)]
    pub bridge_price_msats: u64,
    /// IoT bridge upstream transport: `simulated`, `serial`, `mqtt`, or `http` (`--role bridge`).
    #[arg(long, env = "BITOS_AI_BRIDGE_TRANSPORT", default_value = "simulated")]
    pub bridge_transport: String,
    /// Serial device path, MQTT broker URL, or local HTTP sensor endpoint (`--role bridge`).
    #[arg(long, env = "BITOS_AI_BRIDGE_ENDPOINT")]
    pub bridge_endpoint: Option<String>,
}

/// Optional subcommands for `bitos-ai worker`.
#[derive(Debug, Subcommand)]
pub enum WorkerAction {
    /// Launch and supervise a Blossom-backed Python sidecar worker (`scripts/workers/*.py`).
    Sidecar(SidecarArgs),
}

/// Supported Python sidecar workers launched by `bitos-ai worker sidecar`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SidecarWorkerArg {
    /// OCR sidecar (`ocr_worker.py`).
    Ocr,
    /// Audio transcription sidecar (`transcribe_worker.py`).
    Transcribe,
    /// Sandboxed web scraping sidecar (`scrape_worker.py`).
    Scrape,
    /// GPU image generation sidecar (`image_gen_worker.py`).
    #[value(name = "image-gen", alias = "image_gen")]
    ImageGen,
}

impl SidecarWorkerArg {
    /// Stable lowercase sidecar name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ocr => "ocr",
            Self::Transcribe => "transcribe",
            Self::Scrape => "scrape",
            Self::ImageGen => "image-gen",
        }
    }

    /// Script filename under `scripts/workers/`.
    #[must_use]
    pub const fn script_file(self) -> &'static str {
        match self {
            Self::Ocr => "ocr_worker.py",
            Self::Transcribe => "transcribe_worker.py",
            Self::Scrape => "scrape_worker.py",
            Self::ImageGen => "image_gen_worker.py",
        }
    }

    /// Marketplace service type served by this sidecar.
    #[allow(dead_code)] // Available for capability advertisement wiring and tests.
    #[must_use]
    pub const fn service_type(self) -> &'static str {
        match self {
            Self::Ocr => "ocr",
            Self::Transcribe => "transcribe",
            Self::Scrape => "scrape",
            Self::ImageGen => "image-gen",
        }
    }
}

/// Arguments for `bitos-ai worker sidecar <ocr|transcribe|scrape|image-gen>`.
#[derive(Debug, Args)]
pub struct SidecarArgs {
    /// Sidecar worker to launch.
    #[arg(value_enum)]
    pub worker: SidecarWorkerArg,
    /// `python3`-compatible interpreter used to run the sidecar script.
    #[arg(long, env = "BITOS_AI_PYTHON", default_value = "python3")]
    pub python: String,
    /// Directory containing the sidecar `*_worker.py` scripts.
    #[arg(
        long = "workers-dir",
        env = "BITOS_AI_WORKERS_DIR",
        default_value = "scripts/workers"
    )]
    pub workers_dir: PathBuf,
    /// Comma-separated Nostr relay URLs (alias `--relay`; repeatable).
    #[arg(
        long = "relays",
        visible_alias = "relay",
        env = "BITOS_AI_NOSTR_RELAYS",
        value_delimiter = ','
    )]
    pub relays: Vec<String>,
    /// Environment variable holding the provider secret key (never passed in argv or logs).
    #[arg(
        long = "nsec-env",
        env = "BITOS_AI_SIDECAR_NSEC_ENV",
        default_value = "BITOS_AI_NOSTR_NSEC"
    )]
    pub nsec_env: String,
    /// Blossom server base URL (alias `--blossom-url`).
    #[arg(long, visible_alias = "blossom-url", env = "BITOS_AI_BLOSSOM_SERVER")]
    pub blossom: Option<String>,
    /// Scrape host allowlist entry, host or `*.domain` (repeatable/comma-separated; `scrape` only).
    #[arg(
        long = "allow-host",
        env = "BITOS_AI_SIDECAR_ALLOW_HOSTS",
        value_delimiter = ','
    )]
    pub allow_host: Vec<String>,
    /// Stop after handling N relay events (forwarded as `--max-events`).
    #[arg(long)]
    pub max_events: Option<usize>,
    /// Print the resolved launch plan without reading the secret or spawning Python.
    #[arg(long, default_value_t = false)]
    pub dry_run: bool,
}

/// Recognized marketplace service identifiers accepted by `worker --service`.
pub const SUPPORTED_SERVICES: [&str; 10] = [
    "llm-inference",
    "image-gen",
    "iot-sensor",
    "data-relay",
    "general-compute",
    "embedding",
    "file-transform",
    "ocr",
    "transcribe",
    "scrape",
];

/// Parse and normalize one service identifier for clap `--service` values.
///
/// Accepts case-insensitive names and underscores as hyphens, rejecting unknown
/// services with a message listing every supported value.
pub fn parse_service_type(raw: &str) -> Result<String, String> {
    let normalized = raw.trim().to_ascii_lowercase().replace('_', "-");
    if normalized.is_empty() || !SUPPORTED_SERVICES.contains(&normalized.as_str()) {
        return Err(format!(
            "unknown service type `{}` (supported: {})",
            raw.trim(),
            SUPPORTED_SERVICES.join(", ")
        ));
    }
    Ok(normalized)
}

/// Validate and normalize `WorkerArgs::services` for programmatic callers/tests.
pub fn validate_service_types(services: &[String]) -> Result<Vec<String>, String> {
    if services.is_empty() {
        return Err(format!(
            "at least one service type is required (supported: {})",
            SUPPORTED_SERVICES.join(", ")
        ));
    }
    let mut normalized = Vec::with_capacity(services.len());
    for raw in services {
        let service = parse_service_type(raw)?;
        if !normalized.contains(&service) {
            normalized.push(service);
        }
    }
    Ok(normalized)
}

#[derive(Debug, Args)]
pub struct AgentArgs {
    /// Model path or identifier label (local demo model or remote/DVM model name).
    #[arg(long, env = "BITOS_AI_MODEL")]
    pub model: Option<PathBuf>,
    /// Optional tokenizer JSON (`bitos-bpe-v1` or HuggingFace `tokenizer.json`).
    #[arg(long, env = "BITOS_AI_TOKENIZER")]
    pub tokenizer: Option<PathBuf>,
    /// Comma-separated tools: file,shell,web,nostr and/or JSON MCP tool spec files (`.json`).
    #[arg(long, env = "BITOS_AI_AGENT_TOOLS", default_value = "file")]
    pub tools: String,
    /// Inference backend mode: local, remote (OpenAI-compatible), or nostr (NIP-90 DVM).
    #[arg(long, env = "BITOS_AI_MODE", value_enum, default_value_t = RuntimeModeArg::Local)]
    pub mode: RuntimeModeArg,
    /// One-shot task prompt. If omitted, tasks are read line-by-line from stdin.
    #[arg(long, env = "BITOS_AI_AGENT_TASK")]
    pub task: Option<String>,
    /// Maximum Plan -> Act -> Observe iterations per task.
    #[arg(long, env = "BITOS_AI_AGENT_MAX_STEPS", default_value_t = 8)]
    pub max_steps: usize,
    /// Maximum new tokens per model turn.
    #[arg(long, env = "BITOS_AI_AGENT_MAX_TOKENS", default_value_t = 256)]
    pub max_tokens: usize,
    /// Top-K token filtering (`0` disables Top-K filtering).
    #[arg(long, env = "BITOS_AI_TOP_K", default_value_t = 40)]
    pub top_k: usize,
    /// Min-P threshold in `[0.0, 1.0)` relative to the top token probability.
    #[arg(long, env = "BITOS_AI_MIN_P", default_value_t = 0.05)]
    pub min_p: f32,
    /// Multiplicative repetition penalty (`1.0` disables; must be `> 0.0`).
    #[arg(long, env = "BITOS_AI_REPETITION_PENALTY", default_value_t = 1.1)]
    pub repetition_penalty: f32,
    /// Sandbox workspace root for file/shell tools (defaults to current directory).
    #[arg(long, env = "BITOS_AI_AGENT_WORKSPACE")]
    pub workspace: Option<PathBuf>,
    /// Persistent agent memory JSON file (defaults to `<workspace>/.bitos-agent-memory.json`).
    #[arg(long, env = "BITOS_AI_AGENT_MEMORY")]
    pub memory: Option<PathBuf>,
    /// Remote OpenAI-compatible endpoint when `--mode remote`.
    #[arg(long, env = "BITOS_AI_ENDPOINT")]
    pub endpoint: Option<String>,
    /// Target NIP-90 DVM provider pubkey when `--mode nostr`.
    #[arg(long, env = "BITOS_AI_NPUB")]
    pub npub: Option<String>,
    /// Comma-separated Nostr relay URLs for `--mode nostr` (omit to use the local in-memory bus).
    #[arg(long, env = "BITOS_AI_NOSTR_RELAYS")]
    pub relays: Option<String>,
    /// Require NIP-44 encryption for `--mode nostr` requests (automatic when `--npub` is set).
    #[arg(long, env = "BITOS_AI_REQUIRE_NIP44", default_value_t = false)]
    pub require_nip44: bool,
    /// Delay between NIP-90 DVM response polls in milliseconds (`--mode nostr`).
    #[arg(long, env = "BITOS_AI_AGENT_POLL_INTERVAL_MS", default_value_t = 100)]
    pub poll_interval_ms: u64,
    /// Total NIP-90 DVM response wait timeout in milliseconds (`--mode nostr`).
    #[arg(long, env = "BITOS_AI_AGENT_TIMEOUT_MS", default_value_t = 20_000)]
    pub timeout_ms: u64,
    /// Print verbose per-step assistant text, parsed tool calls, and observations.
    #[arg(long, default_value_t = false)]
    pub verbose: bool,
    /// Emit a structured JSON summary of agent runs instead of human-readable output.
    #[arg(long, default_value_t = false)]
    pub json: bool,
    /// Comma-separated program allowlist for the sandboxed `shell` tool.
    #[arg(
        long,
        env = "BITOS_AI_AGENT_ALLOWED_COMMANDS",
        default_value = "echo,ls,cat,pwd,head,tail,wc"
    )]
    pub allowed_commands: String,
    /// Comma-separated host allowlist for the sandboxed `web` tool.
    #[arg(
        long,
        env = "BITOS_AI_AGENT_ALLOWED_HOSTS",
        default_value = "localhost,127.0.0.1"
    )]
    pub allowed_hosts: String,
}

/// Arguments shared by all `bitos-ai marketplace` subcommands.
#[derive(Debug, Args)]
pub struct MarketplaceArgs {
    /// Base URL of the marketplace HTTP API server.
    #[arg(
        long,
        global = true,
        env = "BITOS_AI_ENDPOINT",
        default_value = "http://127.0.0.1:8080"
    )]
    pub endpoint: String,
    /// Bearer API key sent as `Authorization: Bearer <key>` (never printed).
    #[arg(long, global = true, env = "BITOS_AI_API_KEY")]
    pub api_key: Option<String>,
    /// Print raw API responses as pretty JSON instead of summaries.
    #[arg(long, global = true, default_value_t = false)]
    pub json: bool,
    /// Marketplace action to execute.
    #[command(subcommand)]
    pub action: MarketplaceAction,
}

/// Top-level marketplace API actions.
#[derive(Debug, Subcommand)]
pub enum MarketplaceAction {
    /// List, register, or deregister marketplace workers.
    Workers {
        #[command(subcommand)]
        action: MarketplaceWorkersAction,
    },
    /// List, submit, complete, fail, or cancel marketplace jobs.
    Jobs {
        #[command(subcommand)]
        action: MarketplaceJobsAction,
    },
    /// Settle an active escrow across multiple workers with exact msat balancing.
    SplitSettle(MarketplaceSplitSettleArgs),
    /// Credit a requester's escrow balance on a Lightning or Cashu rail.
    Deposit(MarketplaceDepositArgs),
    /// Advance marketplace logical time and expire stale workers/escrows.
    Tick(MarketplaceTickArgs),
}

/// Worker subcommands for the marketplace API.
#[derive(Debug, Subcommand)]
pub enum MarketplaceWorkersAction {
    /// List all registered workers.
    List,
    /// Register or update a worker from a JSON profile file.
    Register {
        /// Path to a `WorkerProfile` JSON file.
        #[arg(long, value_name = "PATH")]
        profile: PathBuf,
    },
    /// Deregister a worker by ID.
    Deregister {
        /// Worker identifier to remove.
        #[arg(long)]
        worker_id: String,
    },
}

/// Job subcommands for the marketplace API.
#[derive(Debug, Subcommand)]
pub enum MarketplaceJobsAction {
    /// List active job assignments and settlement history.
    List,
    /// Submit a job from a JSON request file.
    Submit {
        /// Path to a `MarketplaceJobRequest` JSON file.
        #[arg(long, value_name = "PATH")]
        request: PathBuf,
        /// Optional logical timestamp in milliseconds.
        #[arg(long)]
        now_ms: Option<u64>,
    },
    /// Complete an active job and settle its escrow.
    Complete(MarketplaceCompleteArgs),
    /// Fail an active job and refund its escrow.
    Fail(MarketplaceFailArgs),
    /// Cancel an active job and refund its escrow.
    Cancel(MarketplaceCancelArgs),
}

/// Arguments for `bitos-ai marketplace jobs complete`.
#[derive(Debug, Args)]
pub struct MarketplaceCompleteArgs {
    /// Identifier of the active job.
    #[arg(long)]
    pub job_id: String,
    /// Actual settlement cost in millisatoshis.
    #[arg(long)]
    pub cost_msats: u64,
    /// Actual execution latency in milliseconds.
    #[arg(long)]
    pub latency_ms: f64,
    /// Settlement proof reference (for example a Zap receipt event ID).
    #[arg(long)]
    pub settlement_ref: String,
    /// Optional logical timestamp in milliseconds.
    #[arg(long)]
    pub now_ms: Option<u64>,
}

/// Arguments for `bitos-ai marketplace jobs fail`.
#[derive(Debug, Args)]
pub struct MarketplaceFailArgs {
    /// Identifier of the active job.
    #[arg(long)]
    pub job_id: String,
    /// Failure reason recorded on the refund.
    #[arg(long)]
    pub reason: String,
    /// Optional actual execution latency in milliseconds.
    #[arg(long)]
    pub latency_ms: Option<f64>,
    /// Optional logical timestamp in milliseconds.
    #[arg(long)]
    pub now_ms: Option<u64>,
}

/// Arguments for `bitos-ai marketplace jobs cancel`.
#[derive(Debug, Args)]
pub struct MarketplaceCancelArgs {
    /// Identifier of the active job.
    #[arg(long)]
    pub job_id: String,
    /// Optional logical timestamp in milliseconds.
    #[arg(long)]
    pub now_ms: Option<u64>,
}

/// Arguments for `bitos-ai marketplace split-settle`.
#[derive(Debug, Args)]
pub struct MarketplaceSplitSettleArgs {
    /// Identifier of the active escrowed job.
    #[arg(long)]
    pub job_id: String,
    /// Actual total settlement cost in millisatoshis.
    #[arg(long)]
    pub cost_msats: u64,
    /// Path to a JSON array of `SplitParticipant` objects (`worker_id`, `weight`, `free_contribution`).
    #[arg(long, value_name = "PATH")]
    pub participants: PathBuf,
    /// Optional path to a JSON object mapping `worker_id` to Zap tip msats.
    #[arg(long, value_name = "PATH")]
    pub zap_tips: Option<PathBuf>,
    /// Settlement proof reference.
    #[arg(long)]
    pub settlement_ref: String,
    /// Optional logical timestamp in milliseconds.
    #[arg(long)]
    pub now_ms: Option<u64>,
}

/// Arguments for `bitos-ai marketplace deposit`.
#[derive(Debug, Args)]
pub struct MarketplaceDepositArgs {
    /// Requester identifier whose escrow balance is credited.
    #[arg(long)]
    pub owner_id: String,
    /// Payment rail: `lightning` or `cashu:<mint_url>`.
    #[arg(long)]
    pub rail: String,
    /// Deposit amount in millisatoshis.
    #[arg(long)]
    pub amount_msats: u64,
    /// Optional logical timestamp in milliseconds.
    #[arg(long)]
    pub now_ms: Option<u64>,
}

/// Arguments for `bitos-ai marketplace tick`.
#[derive(Debug, Args)]
pub struct MarketplaceTickArgs {
    /// Workers without a heartbeat within this window are marked offline.
    #[arg(long = "heartbeat-timeout-ms")]
    pub heartbeat_timeout: u64,
    /// Escrows older than this window are refunded.
    #[arg(long = "escrow-timeout-ms")]
    pub escrow_timeout: u64,
    /// Optional logical timestamp in milliseconds.
    #[arg(long = "now-ms")]
    pub now: Option<u64>,
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;

    use super::*;

    #[test]
    fn clap_command_tree_is_valid() {
        Cli::command().debug_assert();
    }

    #[test]
    fn parses_core_subcommands_with_global_config() {
        let cli = Cli::try_parse_from([
            "bitos-ai",
            "--config",
            "custom.toml",
            "serve",
            "--bind",
            "0.0.0.0:9090",
        ])
        .unwrap();
        assert_eq!(cli.config, PathBuf::from("custom.toml"));
        assert!(matches!(cli.command, Commands::Serve(ref s) if s.bind == "0.0.0.0:9090"));

        let worker = Cli::try_parse_from([
            "bitos-ai",
            "worker",
            "--idle-only",
            "--max-cpu",
            "50",
            "--max-temp",
            "70",
        ])
        .unwrap();
        assert!(
            matches!(worker.command, Commands::Worker(ref w) if w.idle_only && w.max_cpu == 50 && w.max_temp == 70)
        );
    }

    #[test]
    fn parses_worker_p2p_flags_and_defaults() {
        let defaults = Cli::try_parse_from(["bitos-ai", "worker"]).unwrap();
        let Commands::Worker(worker) = defaults.command else {
            panic!("expected worker subcommand");
        };
        assert!(!worker.p2p_quic);
        assert!(worker.p2p_bind.is_none());
        assert_eq!(worker.p2p_cert, Vec::<PathBuf>::new());
        assert!(worker.p2p_key.is_none());
        assert_eq!(worker.p2p_ca, Vec::<PathBuf>::new());
        assert_eq!(worker.p2p_server_name, "localhost");
        assert_eq!(worker.p2p_bootstrap, Vec::<String>::new());

        let parsed = Cli::try_parse_from([
            "bitos-ai",
            "worker",
            "--p2p-quic",
            "--p2p-bind",
            "127.0.0.1:0",
            "--p2p-cert",
            "leaf.der,chain.der",
            "--p2p-key",
            "key.der",
            "--p2p-ca",
            "ca1.der,ca2.der",
            "--p2p-server-name",
            "node.example",
            "--p2p-bootstrap",
            "bitos-p2p://a?direct=127.0.0.1:1,bitos-p2p://b?direct=127.0.0.1:2",
        ])
        .unwrap();
        let Commands::Worker(worker) = parsed.command else {
            panic!("expected worker subcommand");
        };
        assert!(worker.p2p_quic);
        assert_eq!(worker.p2p_bind.as_deref(), Some("127.0.0.1:0"));
        assert_eq!(
            worker.p2p_cert,
            vec![PathBuf::from("leaf.der"), PathBuf::from("chain.der")]
        );
        assert_eq!(worker.p2p_key, Some(PathBuf::from("key.der")));
        assert_eq!(
            worker.p2p_ca,
            vec![PathBuf::from("ca1.der"), PathBuf::from("ca2.der")]
        );
        assert_eq!(worker.p2p_server_name, "node.example");
        assert_eq!(
            worker.p2p_bootstrap,
            vec![
                "bitos-p2p://a?direct=127.0.0.1:1".to_owned(),
                "bitos-p2p://b?direct=127.0.0.1:2".to_owned()
            ]
        );
    }

    #[test]
    fn parses_p2p_keygen_subcommand_and_defaults() {
        let defaults =
            Cli::try_parse_from(["bitos-ai", "p2p", "keygen", "--output", "certs"]).unwrap();
        let Commands::P2p { action } = defaults.command else {
            panic!("expected p2p subcommand");
        };
        let P2pAction::Keygen(args) = action else {
            panic!("expected p2p keygen");
        };
        assert_eq!(args.output, PathBuf::from("certs"));
        assert_eq!(args.nodes, 1);
        assert_eq!(args.common_name, "localhost");
        assert_eq!(args.dns, "localhost");
        assert_eq!(args.ip, "127.0.0.1");
        assert_eq!(args.days, 3_650);
        assert_eq!(args.ca_name, "BitOS Cluster CA");
        assert_eq!(args.format, PemFormatArg::Der);
        assert!(!args.force);
        assert!(!args.json);

        let parsed = Cli::try_parse_from([
            "bitos-ai",
            "p2p",
            "keygen",
            "--output",
            "out",
            "--nodes",
            "2",
            "--common-name",
            "node.example",
            "--dns",
            "localhost,node.local",
            "--ip",
            "127.0.0.1,::1",
            "--days",
            "30",
            "--ca-name",
            "Test CA",
            "--format",
            "pem",
            "--force",
            "--json",
        ])
        .unwrap();
        assert!(matches!(
            parsed.command,
            Commands::P2p {
                action: P2pAction::Keygen(ref p)
            } if p.output.as_path() == std::path::Path::new("out")
                && p.nodes == 2
                && p.common_name == "node.example"
                && p.dns == "localhost,node.local"
                && p.ip == "127.0.0.1,::1"
                && p.days == 30
                && p.ca_name == "Test CA"
                && p.format == PemFormatArg::Pem
                && p.force
                && p.json
        ));

        assert!(
            Cli::try_parse_from(["bitos-ai", "p2p", "keygen"]).is_err(),
            "missing --output must be rejected"
        );
        assert!(
            Cli::try_parse_from([
                "bitos-ai", "p2p", "keygen", "--output", "out", "--format", "jks"
            ])
            .is_err(),
            "invalid --format must be rejected"
        );
        assert!(Cli::try_parse_from(["bitos-ai", "p2p", "bogus"]).is_err());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn parses_p2p_signal_and_discover_subcommands() {
        let signal = Cli::try_parse_from([
            "bitos-ai",
            "p2p",
            "signal",
            "--relays",
            "ws://127.0.0.1:7000",
            "--node-id",
            "node-a",
            "--direct-addr",
            "127.0.0.1:9001",
            "--relay-url",
            "wss://relay.example",
            "--target",
            "node-b",
            "--nsec",
            "nsec1test",
            "--json",
        ])
        .unwrap();
        let Commands::P2p {
            action: P2pAction::Signal(ref s),
        } = signal.command
        else {
            panic!("expected p2p signal");
        };
        assert_eq!(s.relays, "ws://127.0.0.1:7000");
        assert_eq!(s.node_id, "node-a");
        assert_eq!(s.direct_addr.as_deref(), Some("127.0.0.1:9001"));
        assert_eq!(s.relay_url.as_deref(), Some("wss://relay.example"));
        assert_eq!(s.target.as_deref(), Some("node-b"));
        assert_eq!(s.nsec.as_deref(), Some("nsec1test"));
        assert!(s.json);

        let minimal_signal = Cli::try_parse_from([
            "bitos-ai",
            "p2p",
            "signal",
            "--relays",
            "ws://127.0.0.1:7000",
            "--node-id",
            "node-a",
        ])
        .unwrap();
        let Commands::P2p {
            action: P2pAction::Signal(ref s),
        } = minimal_signal.command
        else {
            panic!("expected p2p signal");
        };
        assert!(s.direct_addr.is_none());
        assert!(s.relay_url.is_none());
        assert!(s.target.is_none());
        assert!(s.nsec.is_none());
        assert!(!s.json);

        let discover = Cli::try_parse_from([
            "bitos-ai",
            "p2p",
            "discover",
            "--relays",
            "ws://127.0.0.1:7000,ws://127.0.0.1:7001",
            "--target",
            "node-b",
            "--json",
        ])
        .unwrap();
        let Commands::P2p {
            action: P2pAction::Discover(ref d),
        } = discover.command
        else {
            panic!("expected p2p discover");
        };
        assert_eq!(d.relays, "ws://127.0.0.1:7000,ws://127.0.0.1:7001");
        assert_eq!(d.target.as_deref(), Some("node-b"));
        assert!(d.json);

        let minimal_discover = Cli::try_parse_from([
            "bitos-ai",
            "p2p",
            "discover",
            "--relays",
            "ws://127.0.0.1:7000",
        ])
        .unwrap();
        let Commands::P2p {
            action: P2pAction::Discover(ref d),
        } = minimal_discover.command
        else {
            panic!("expected p2p discover");
        };
        assert!(d.target.is_none());
        assert!(!d.json);

        assert!(
            Cli::try_parse_from(["bitos-ai", "p2p", "signal", "--node-id", "node-a"]).is_err(),
            "missing --relays must be rejected"
        );
        assert!(
            Cli::try_parse_from(["bitos-ai", "p2p", "signal", "--relays", "ws://x"]).is_err(),
            "missing --node-id must be rejected"
        );
        assert!(
            Cli::try_parse_from(["bitos-ai", "p2p", "discover"]).is_err(),
            "missing --relays must be rejected"
        );
    }

    #[test]
    fn parses_hub_subcommands_and_kind_values() {
        let publish = Cli::try_parse_from([
            "bitos-ai",
            "hub",
            "publish",
            "--relays",
            "ws://127.0.0.1:1",
            "--blossom",
            "http://127.0.0.1:2",
            "--kind",
            "model",
            "--id",
            "x",
            "--version",
            "1",
            "--license",
            "MIT",
            "--provenance",
            "src",
            "--file",
            "a.safetensors",
        ])
        .unwrap();
        assert!(matches!(
            publish.command,
            Commands::Hub {
                action: HubAction::Publish(ref p)
            } if p.relays == "ws://127.0.0.1:1"
                && p.blossom == "http://127.0.0.1:2"
                && p.kind == HubKindArg::Model
                && p.id == "x"
                && p.version == "1"
                && p.license == "MIT"
                && p.provenance == "src"
                && p.files == vec![PathBuf::from("a.safetensors")]
                && p.languages.is_empty()
                && p.tags.is_empty()
                && p.manifest.is_none()
        ));

        let lora = Cli::try_parse_from([
            "bitos-ai",
            "hub",
            "publish",
            "--relays",
            "ws://127.0.0.1:1",
            "--blossom",
            "http://127.0.0.1:2",
            "--kind",
            "lora_adapter",
            "--id",
            "x",
            "--version",
            "1",
            "--license",
            "MIT",
            "--provenance",
            "src",
            "--file",
            "a.bin",
            "--file",
            "b.bin",
            "--languages",
            "en,th",
            "--tags",
            "edge",
            "--manifest",
            "m.json",
        ])
        .unwrap();
        assert!(matches!(
            lora.command,
            Commands::Hub {
                action: HubAction::Publish(ref p)
            } if p.kind == HubKindArg::LoraAdapter
                && p.files.len() == 2
                && p.languages == "en,th"
                && p.tags == "edge"
                && p.manifest.as_deref() == Some(std::path::Path::new("m.json"))
        ));
    }

    #[test]
    fn parses_hub_search_pull_and_verify_subcommands() {
        let search = Cli::try_parse_from([
            "bitos-ai",
            "hub",
            "search",
            "--relays",
            "ws://127.0.0.1:1",
            "--json",
        ])
        .unwrap();
        assert!(matches!(
            search.command,
            Commands::Hub {
                action: HubAction::Search(ref s)
            } if s.relays == "ws://127.0.0.1:1" && s.json && s.kind.is_none() && s.id.is_none()
        ));

        let pull = Cli::try_parse_from([
            "bitos-ai",
            "hub",
            "pull",
            "--relays",
            "ws://127.0.0.1:1",
            "--blossom",
            "http://127.0.0.1:2",
            "--id-or-hash",
            "x@1",
            "--output",
            "out",
            "--manifest",
            "m.json",
        ])
        .unwrap();
        assert!(matches!(
            pull.command,
            Commands::Hub {
                action: HubAction::Pull(ref p)
            } if p.id_or_hash == "x@1"
                && p.output.as_deref() == Some(std::path::Path::new("out"))
                && p.manifest.as_deref() == Some(std::path::Path::new("m.json"))
        ));

        let verify = Cli::try_parse_from([
            "bitos-ai",
            "hub",
            "verify",
            "--relays",
            "ws://127.0.0.1:1",
            "--blossom",
            "http://127.0.0.1:2",
            "--id-or-hash",
            "x",
        ])
        .unwrap();
        assert!(matches!(
            verify.command,
            Commands::Hub {
                action: HubAction::Verify(ref v)
            } if v.id_or_hash == "x" && v.manifest.is_none()
        ));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn parses_marketplace_workers_and_jobs_subcommands() {
        let list = Cli::try_parse_from([
            "bitos-ai",
            "marketplace",
            "workers",
            "list",
            "--endpoint",
            "http://127.0.0.1:9",
            "--api-key",
            "test-key",
            "--json",
        ])
        .unwrap();
        assert!(matches!(
            list.command,
            Commands::Marketplace(ref m)
                if m.endpoint == "http://127.0.0.1:9"
                    && m.api_key.as_deref() == Some("test-key")
                    && m.json
                    && matches!(m.action, MarketplaceAction::Workers { action: MarketplaceWorkersAction::List })
        ));

        // Global marketplace flags are accepted before nested subcommands too.
        let register = Cli::try_parse_from([
            "bitos-ai",
            "marketplace",
            "--endpoint",
            "http://127.0.0.1:9",
            "--json",
            "workers",
            "register",
            "--profile",
            "worker.json",
        ])
        .unwrap();
        assert!(matches!(
            register.command,
            Commands::Marketplace(ref m)
                if m.endpoint == "http://127.0.0.1:9"
                    && m.json
                    && matches!(
                        m.action,
                        MarketplaceAction::Workers {
                            action: MarketplaceWorkersAction::Register { ref profile }
                        } if profile == std::path::Path::new("worker.json")
                    )
        ));

        let deregister = Cli::try_parse_from([
            "bitos-ai",
            "marketplace",
            "workers",
            "deregister",
            "--worker-id",
            "worker-1",
        ])
        .unwrap();
        assert!(matches!(
            deregister.command,
            Commands::Marketplace(ref m)
                if matches!(
                    m.action,
                    MarketplaceAction::Workers {
                        action: MarketplaceWorkersAction::Deregister { ref worker_id }
                    } if worker_id == "worker-1"
                )
        ));

        let submit = Cli::try_parse_from([
            "bitos-ai",
            "marketplace",
            "jobs",
            "submit",
            "--request",
            "job.json",
            "--now-ms",
            "1000",
        ])
        .unwrap();
        assert!(matches!(
            submit.command,
            Commands::Marketplace(ref m)
                if matches!(
                    m.action,
                    MarketplaceAction::Jobs {
                        action: MarketplaceJobsAction::Submit { ref request, now_ms: Some(1000) }
                    } if request == std::path::Path::new("job.json")
                )
        ));

        let complete = Cli::try_parse_from([
            "bitos-ai",
            "marketplace",
            "jobs",
            "complete",
            "--job-id",
            "job-1",
            "--cost-msats",
            "200",
            "--latency-ms",
            "150.5",
            "--settlement-ref",
            "zap-1",
            "--now-ms",
            "1500",
        ])
        .unwrap();
        assert!(matches!(
            complete.command,
            Commands::Marketplace(ref m)
                if matches!(
                    m.action,
                    MarketplaceAction::Jobs {
                        action: MarketplaceJobsAction::Complete(ref c)
                    } if c.job_id == "job-1"
                        && c.cost_msats == 200
                        && (c.latency_ms - 150.5).abs() < 1e-9
                        && c.settlement_ref == "zap-1"
                        && c.now_ms == Some(1500)
                )
        ));

        let fail = Cli::try_parse_from([
            "bitos-ai",
            "marketplace",
            "jobs",
            "fail",
            "--job-id",
            "job-2",
            "--reason",
            "worker timeout",
        ])
        .unwrap();
        assert!(matches!(
            fail.command,
            Commands::Marketplace(ref m)
                if matches!(
                    m.action,
                    MarketplaceAction::Jobs {
                        action: MarketplaceJobsAction::Fail(ref f)
                    } if f.job_id == "job-2"
                        && f.reason == "worker timeout"
                        && f.latency_ms.is_none()
                        && f.now_ms.is_none()
                )
        ));

        let cancel = Cli::try_parse_from([
            "bitos-ai",
            "marketplace",
            "jobs",
            "cancel",
            "--job-id",
            "job-3",
            "--now-ms",
            "600",
        ])
        .unwrap();
        assert!(matches!(
            cancel.command,
            Commands::Marketplace(ref m)
                if matches!(
                    m.action,
                    MarketplaceAction::Jobs {
                        action: MarketplaceJobsAction::Cancel(ref c)
                    } if c.job_id == "job-3" && c.now_ms == Some(600)
                )
        ));
    }

    #[test]
    fn parses_marketplace_deposit_tick_and_rejects_unknown_subcommands() {
        let deposit = Cli::try_parse_from([
            "bitos-ai",
            "marketplace",
            "deposit",
            "--owner-id",
            "requester",
            "--rail",
            "cashu:https://mint.example",
            "--amount-msats",
            "10000",
            "--now-ms",
            "900",
        ])
        .unwrap();
        assert!(matches!(
            deposit.command,
            Commands::Marketplace(MarketplaceArgs {
                action: MarketplaceAction::Deposit(ref d),
                ..
            }) if d.owner_id == "requester"
                && d.rail == "cashu:https://mint.example"
                && d.amount_msats == 10_000
                && d.now_ms == Some(900)
        ));

        let tick = Cli::try_parse_from([
            "bitos-ai",
            "marketplace",
            "tick",
            "--heartbeat-timeout-ms",
            "1000",
            "--escrow-timeout-ms",
            "2000",
        ])
        .unwrap();
        assert!(matches!(
            tick.command,
            Commands::Marketplace(MarketplaceArgs {
                action: MarketplaceAction::Tick(ref t),
                ..
            }) if t.heartbeat_timeout == 1_000
                && t.escrow_timeout == 2_000
                && t.now.is_none()
        ));

        assert!(
            Cli::try_parse_from(["bitos-ai", "marketplace", "bogus"]).is_err(),
            "unknown marketplace subcommand must be rejected"
        );
        assert!(
            Cli::try_parse_from(["bitos-ai", "marketplace", "workers"]).is_err(),
            "missing nested workers subcommand must be rejected"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn parses_lora_merge_subcommand_and_defaults() {
        let defaults = Cli::try_parse_from([
            "bitos-ai",
            "lora",
            "merge",
            "--input",
            "a.btla",
            "--output",
            "merged.safetensors",
        ])
        .unwrap();
        let Commands::Lora { action } = defaults.command else {
            panic!("expected lora subcommand");
        };
        let LoraAction::Merge(args) = action else {
            panic!("expected lora merge subcommand");
        };
        assert_eq!(args.input, vec![PathBuf::from("a.btla")]);
        assert_eq!(args.method, LoraMergeMethodArg::Linear);
        assert!(args.weights.is_none());
        assert!(!args.no_normalize);
        assert!((args.density - 0.2).abs() < 1e-6);
        assert!((args.dropout - 0.9).abs() < 1e-6);
        assert_eq!(args.seed, 42);
        assert!(args.base_model.is_none());
        assert_eq!(args.output, PathBuf::from("merged.safetensors"));
        assert!(args.delta_out.is_none());
        assert!(!args.json);
        assert!(args.relays.is_none());
        assert!(args.blossom.is_none());

        let parsed = Cli::try_parse_from([
            "bitos-ai",
            "lora",
            "merge",
            "--input",
            "a.btla,b.btla",
            "--input",
            "c.btla",
            "--method",
            "ties",
            "--weights",
            "1,2,3",
            "--no-normalize",
            "--density",
            "0.5",
            "--dropout",
            "0.25",
            "--seed",
            "7",
            "--base-model",
            "base.safetensors",
            "--output",
            "out.safetensors",
            "--delta-out",
            "delta.safetensors",
            "--json",
        ])
        .unwrap();
        let Commands::Lora {
            action: LoraAction::Merge(args),
        } = parsed.command
        else {
            panic!("expected lora merge subcommand");
        };
        assert_eq!(
            args.input,
            vec![
                PathBuf::from("a.btla"),
                PathBuf::from("b.btla"),
                PathBuf::from("c.btla")
            ]
        );
        assert_eq!(args.method, LoraMergeMethodArg::Ties);
        assert_eq!(args.weights.as_deref(), Some("1,2,3"));
        assert!(args.no_normalize);
        assert!((args.density - 0.5).abs() < 1e-6);
        assert!((args.dropout - 0.25).abs() < 1e-6);
        assert_eq!(args.seed, 7);
        assert_eq!(
            args.base_model.as_deref(),
            Some(std::path::Path::new("base.safetensors"))
        );
        assert_eq!(args.output, PathBuf::from("out.safetensors"));
        assert_eq!(
            args.delta_out.as_deref(),
            Some(std::path::Path::new("delta.safetensors"))
        );
        assert!(args.json);
        assert_eq!(LoraMergeMethodArg::Linear.as_str(), "linear");
        assert_eq!(LoraMergeMethodArg::Ties.as_str(), "ties");
        assert_eq!(LoraMergeMethodArg::Dare.as_str(), "dare");

        let dare = Cli::try_parse_from([
            "bitos-ai",
            "lora",
            "merge",
            "--input",
            "a.btla",
            "--method",
            "dare",
            "--output",
            "out.safetensors",
        ])
        .unwrap();
        assert!(matches!(
            dare.command,
            Commands::Lora {
                action: LoraAction::Merge(LoraMergeCliArgs {
                    method: LoraMergeMethodArg::Dare,
                    ..
                })
            }
        ));

        // `--input` is now optional at parse time; source validation happens at runtime.
        let no_input = Cli::try_parse_from(["bitos-ai", "lora", "merge", "--output", "x"]).unwrap();
        assert!(matches!(
            no_input.command,
            Commands::Lora {
                action: LoraAction::Merge(LoraMergeCliArgs {
                    ref input,
                    method: LoraMergeMethodArg::Linear,
                    ..
                })
            } if input.is_empty()
        ));
        assert!(
            Cli::try_parse_from([
                "bitos-ai", "lora", "merge", "--input", "a.btla", "--method", "bogus", "--output",
                "x"
            ])
            .is_err()
        );
        assert!(Cli::try_parse_from(["bitos-ai", "lora"]).is_err());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn parses_lora_remote_subcommands_and_swarm_merge_flags() {
        let publish = Cli::try_parse_from([
            "bitos-ai",
            "lora",
            "publish",
            "--input",
            "adapter.btla",
            "--relays",
            "ws://127.0.0.1:7000",
            "--blossom",
            "http://127.0.0.1:3000",
            "--nsec",
            "nsec1example",
            "--version",
            "1.2.3",
            "--license",
            "Apache-2.0",
            "--provenance",
            "community corpus",
            "--languages",
            "en,th",
            "--tags",
            "lang,swarm",
            "--manifest",
            "published.json",
        ])
        .unwrap();
        let Commands::Lora {
            action: LoraAction::Publish(args),
        } = publish.command
        else {
            panic!("expected lora publish subcommand");
        };
        assert_eq!(args.input, PathBuf::from("adapter.btla"));
        assert_eq!(args.relays, "ws://127.0.0.1:7000");
        assert_eq!(args.blossom, "http://127.0.0.1:3000");
        assert_eq!(args.nsec.as_deref(), Some("nsec1example"));
        assert_eq!(args.version, "1.2.3");
        assert_eq!(args.license, "Apache-2.0");
        assert_eq!(args.provenance, "community corpus");
        assert_eq!(args.languages, "en,th");
        assert_eq!(args.tags, "lang,swarm");
        assert_eq!(args.manifest, Some(PathBuf::from("published.json")));

        let list = Cli::try_parse_from([
            "bitos-ai",
            "lora",
            "list",
            "--relays",
            "ws://relay.example",
            "--json",
        ])
        .unwrap();
        let Commands::Lora {
            action: LoraAction::List(args),
        } = list.command
        else {
            panic!("expected lora list subcommand");
        };
        assert_eq!(args.relays, "ws://relay.example");
        assert!(args.blossom.is_none());
        assert!(args.json);

        let pull = Cli::try_parse_from([
            "bitos-ai",
            "lora",
            "pull",
            "--relays",
            "ws://relay.example",
            "--blossom",
            "http://blossom.example",
            "--id-or-hash",
            "team/adapter",
            "--output",
            "out/adapter.btla",
            "--manifest",
            "out/manifest.json",
        ])
        .unwrap();
        let Commands::Lora {
            action: LoraAction::Pull(args),
        } = pull.command
        else {
            panic!("expected lora pull subcommand");
        };
        assert_eq!(args.id_or_hash, "team/adapter");
        assert_eq!(args.output, Some(PathBuf::from("out/adapter.btla")));
        assert_eq!(args.manifest, Some(PathBuf::from("out/manifest.json")));

        let fetch = Cli::try_parse_from([
            "bitos-ai",
            "lora",
            "fetch",
            "--relays",
            "ws://relay.example",
            "--blossom",
            "http://blossom.example",
            "--output",
            "out/adapters",
            "--json",
        ])
        .unwrap();
        let Commands::Lora {
            action: LoraAction::Fetch(args),
        } = fetch.command
        else {
            panic!("expected lora fetch subcommand");
        };
        assert_eq!(args.output, PathBuf::from("out/adapters"));
        assert!(args.json);

        let merge_swarm = Cli::try_parse_from([
            "bitos-ai",
            "lora",
            "merge",
            "--relays",
            "ws://relay.example",
            "--blossom",
            "http://blossom.example",
            "--method",
            "linear",
            "--no-normalize",
            "--output",
            "swarm_delta.safetensors",
        ])
        .unwrap();
        let Commands::Lora {
            action: LoraAction::Merge(args),
        } = merge_swarm.command
        else {
            panic!("expected lora merge subcommand");
        };
        assert_eq!(args.input, Vec::<PathBuf>::new());
        assert_eq!(args.relays.as_deref(), Some("ws://relay.example"));
        assert_eq!(args.blossom.as_deref(), Some("http://blossom.example"));
        assert!(args.no_normalize);
        assert_eq!(args.output, PathBuf::from("swarm_delta.safetensors"));

        assert!(
            Cli::try_parse_from(["bitos-ai", "lora", "publish", "--relays", "ws://r"]).is_err(),
            "publish requires --input"
        );
        assert!(
            Cli::try_parse_from([
                "bitos-ai",
                "lora",
                "pull",
                "--relays",
                "ws://r",
                "--blossom",
                "http://b"
            ])
            .is_err(),
            "pull requires --id-or-hash and --output"
        );
    }

    #[test]
    fn parses_train_tokenizer_flag_and_defaults() {
        let defaults = Cli::try_parse_from(["bitos-ai", "train"]).unwrap();
        let Commands::Train(args) = defaults.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(args.tokenizer, None);

        let parsed =
            Cli::try_parse_from(["bitos-ai", "train", "--tokenizer", "data/tokenizer.json"])
                .unwrap();
        let Commands::Train(args) = parsed.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(args.tokenizer, Some(PathBuf::from("data/tokenizer.json")));
    }

    #[test]
    fn parses_train_lora_adapter_export_flags() {
        let defaults = Cli::try_parse_from(["bitos-ai", "train", "--lora-rank", "4"]).unwrap();
        let Commands::Train(args) = defaults.command else {
            panic!("expected train subcommand");
        };
        assert!(args.adapter_out.is_none());
        assert_eq!(args.adapter_id, "bitos-cli-lora");

        let parsed = Cli::try_parse_from([
            "bitos-ai",
            "train",
            "--lora-rank",
            "4",
            "--adapter-out",
            "out/adapter.btla",
            "--adapter-id",
            "community-lora",
        ])
        .unwrap();
        let Commands::Train(args) = parsed.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(args.adapter_out, Some(PathBuf::from("out/adapter.btla")));
        assert_eq!(args.adapter_id, "community-lora");
    }

    #[test]
    fn parses_train_lora_alpha_and_diloco_flags_and_defaults() {
        let defaults = Cli::try_parse_from(["bitos-ai", "train"]).unwrap();
        let Commands::Train(args) = defaults.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(args.lora_alpha, None);
        assert_eq!(args.diloco_inner_steps, None);
        assert_eq!(args.diloco_codec, ActivationCodecArg::F16);
        assert_eq!(
            args.diloco_codec.as_activation_codec(),
            ActivationCodec::F16
        );

        let parsed = Cli::try_parse_from([
            "bitos-ai",
            "train",
            "--lora-rank",
            "8",
            "--lora-alpha",
            "64",
            "--diloco",
            "--diloco-inner-steps",
            "12",
            "--diloco-codec",
            "int8",
        ])
        .unwrap();
        let Commands::Train(args) = parsed.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(args.lora_rank, Some(8));
        assert!(
            args.lora_alpha
                .is_some_and(|alpha| (alpha - 64.0).abs() < 1e-6),
            "lora_alpha={:?}",
            args.lora_alpha
        );
        assert!(args.diloco);
        assert_eq!(args.diloco_inner_steps, Some(12));
        assert_eq!(args.diloco_codec, ActivationCodecArg::Int8);
        assert_eq!(
            args.diloco_codec.as_activation_codec(),
            ActivationCodec::Int8
        );

        let f32_codec =
            Cli::try_parse_from(["bitos-ai", "train", "--diloco-codec", "f32"]).unwrap();
        assert!(matches!(
            f32_codec.command,
            Commands::Train(ref args) if args.diloco_codec == ActivationCodecArg::F32
        ));

        assert_eq!(
            ActivationCodecArg::from_config_str("none").unwrap(),
            ActivationCodecArg::F32
        );
        assert_eq!(
            ActivationCodecArg::from_config_str("f32").unwrap(),
            ActivationCodecArg::F32
        );
        assert_eq!(
            ActivationCodecArg::from_config_str("fp16").unwrap(),
            ActivationCodecArg::F16
        );
        assert_eq!(
            ActivationCodecArg::from_config_str("f16").unwrap(),
            ActivationCodecArg::F16
        );
        assert_eq!(
            ActivationCodecArg::from_config_str("int8").unwrap(),
            ActivationCodecArg::Int8
        );
        assert!(ActivationCodecArg::from_config_str("zstd").is_err());

        assert!(
            Cli::try_parse_from(["bitos-ai", "train", "--diloco-codec", "zstd"]).is_err(),
            "invalid --diloco-codec must be rejected"
        );
    }

    #[test]
    fn parses_train_training_hyperparameter_flags_and_defaults() {
        let defaults = Cli::try_parse_from(["bitos-ai", "train"]).unwrap();
        let Commands::Train(args) = defaults.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(args.batch_size, 1);
        assert_eq!(args.grad_accum_steps, 1);
        assert!((args.weight_decay - 0.01).abs() < 1e-6);
        assert!((args.grad_clip - 1.0).abs() < 1e-6);
        assert_eq!(args.warmup_steps, 0);

        let parsed = Cli::try_parse_from([
            "bitos-ai",
            "train",
            "--batch-size",
            "4",
            "--grad-accum-steps",
            "3",
            "--weight-decay",
            "0.05",
            "--grad-clip",
            "0.5",
            "--warmup-steps",
            "12",
        ])
        .unwrap();
        let Commands::Train(args) = parsed.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(args.batch_size, 4);
        assert_eq!(args.grad_accum_steps, 3);
        assert!((args.weight_decay - 0.05).abs() < 1e-6);
        assert!((args.grad_clip - 0.5).abs() < 1e-6);
        assert_eq!(args.warmup_steps, 12);
    }

    #[test]
    fn parses_chat_speculative_draft_flags_and_defaults() {
        let defaults = Cli::try_parse_from(["bitos-ai", "chat"]).unwrap();
        let Commands::Chat(args) = defaults.command else {
            panic!("expected chat subcommand");
        };
        assert_eq!(args.draft_model, None);
        assert_eq!(args.draft_k, 4);

        let parsed = Cli::try_parse_from([
            "bitos-ai",
            "chat",
            "--mode",
            "local",
            "--draft-model",
            "draft.safetensors",
            "--draft-k",
            "6",
        ])
        .unwrap();
        let Commands::Chat(args) = parsed.command else {
            panic!("expected chat subcommand");
        };
        assert_eq!(args.draft_model, Some(PathBuf::from("draft.safetensors")));
        assert_eq!(args.draft_k, 6);
    }

    #[test]
    fn parses_serve_speculative_draft_flags_and_defaults() {
        let defaults = Cli::try_parse_from(["bitos-ai", "serve"]).unwrap();
        let Commands::Serve(args) = defaults.command else {
            panic!("expected serve subcommand");
        };
        assert_eq!(args.draft_model, None);
        assert_eq!(args.draft_k, 4);

        let parsed = Cli::try_parse_from([
            "bitos-ai",
            "serve",
            "--draft-model",
            "draft.btq",
            "--draft-k",
            "6",
        ])
        .unwrap();
        let Commands::Serve(args) = parsed.command else {
            panic!("expected serve subcommand");
        };
        assert_eq!(args.draft_model, Some(PathBuf::from("draft.btq")));
        assert_eq!(args.draft_k, 6);
    }

    #[test]
    fn parses_serve_enable_ws_flag_and_defaults() {
        let defaults = Cli::try_parse_from(["bitos-ai", "serve"]).unwrap();
        let Commands::Serve(args) = defaults.command else {
            panic!("expected serve subcommand");
        };
        assert!(args.enable_ws, "enable_ws must default to true");

        let disabled = Cli::try_parse_from(["bitos-ai", "serve", "--enable-ws", "false"]).unwrap();
        let Commands::Serve(args) = disabled.command else {
            panic!("expected serve subcommand");
        };
        assert!(!args.enable_ws);

        let enabled = Cli::try_parse_from(["bitos-ai", "serve", "--enable-ws", "true"]).unwrap();
        let Commands::Serve(args) = enabled.command else {
            panic!("expected serve subcommand");
        };
        assert!(args.enable_ws);

        assert!(
            Cli::try_parse_from(["bitos-ai", "serve", "--enable-ws", "maybe"]).is_err(),
            "invalid --enable-ws value must be rejected"
        );
    }

    #[test]
    fn parses_chat_and_agent_extended_sampling_flags_and_defaults() {
        let chat_defaults = Cli::try_parse_from(["bitos-ai", "chat"]).unwrap();
        let Commands::Chat(chat) = chat_defaults.command else {
            panic!("expected chat subcommand");
        };
        assert_eq!(chat.top_k, 40);
        assert!((chat.min_p - 0.05).abs() < 1e-6);
        assert!((chat.repetition_penalty - 1.1).abs() < 1e-6);

        let chat_parsed = Cli::try_parse_from([
            "bitos-ai",
            "chat",
            "--top-k",
            "17",
            "--min-p",
            "0.07",
            "--repetition-penalty",
            "1.25",
        ])
        .unwrap();
        let Commands::Chat(chat) = chat_parsed.command else {
            panic!("expected chat subcommand");
        };
        assert_eq!(chat.top_k, 17);
        assert!((chat.min_p - 0.07).abs() < 1e-6);
        assert!((chat.repetition_penalty - 1.25).abs() < 1e-6);

        let agent_defaults = Cli::try_parse_from(["bitos-ai", "agent"]).unwrap();
        let Commands::Agent(agent) = agent_defaults.command else {
            panic!("expected agent subcommand");
        };
        assert_eq!(agent.top_k, 40);
        assert!((agent.min_p - 0.05).abs() < 1e-6);
        assert!((agent.repetition_penalty - 1.1).abs() < 1e-6);

        let agent_parsed = Cli::try_parse_from([
            "bitos-ai",
            "agent",
            "--top-k",
            "0",
            "--min-p",
            "0.0",
            "--repetition-penalty",
            "1.0",
        ])
        .unwrap();
        let Commands::Agent(agent) = agent_parsed.command else {
            panic!("expected agent subcommand");
        };
        assert_eq!(agent.top_k, 0);
        assert!(agent.min_p.abs() < 1e-6);
        assert!((agent.repetition_penalty - 1.0).abs() < 1e-6);
    }

    #[test]
    fn parses_blossom_flags_and_defaults() {
        let defaults = Cli::try_parse_from(["bitos-ai", "blossom"]).unwrap();
        let Commands::Blossom(args) = defaults.command else {
            panic!("expected blossom subcommand");
        };
        assert_eq!(args.bind, "127.0.0.1:9095");
        assert_eq!(args.data_dir, PathBuf::from("data/blossom"));
        assert_eq!(args.max_upload_bytes, 67_108_864);
        assert!(!args.read_only);
        assert_eq!(args.tls_cert, Vec::<PathBuf>::new());
        assert_eq!(args.tls_key, None);

        let parsed = Cli::try_parse_from([
            "bitos-ai",
            "blossom",
            "--bind",
            "0.0.0.0:9195",
            "--data-dir",
            "/tmp/blossom-data",
            "--max-upload-bytes",
            "4096",
            "--read-only",
            "--tls-cert",
            "leaf.der,ca.der",
            "--tls-key",
            "key.der",
        ])
        .unwrap();
        let Commands::Blossom(args) = parsed.command else {
            panic!("expected blossom subcommand");
        };
        assert_eq!(args.bind, "0.0.0.0:9195");
        assert_eq!(args.data_dir, PathBuf::from("/tmp/blossom-data"));
        assert_eq!(args.max_upload_bytes, 4096);
        assert!(args.read_only);
        assert_eq!(
            args.tls_cert,
            vec![PathBuf::from("leaf.der"), PathBuf::from("ca.der")]
        );
        assert_eq!(args.tls_key, Some(PathBuf::from("key.der")));

        assert!(
            Cli::try_parse_from(["bitos-ai", "blossom", "--max-upload-bytes", "nope"]).is_err(),
            "invalid --max-upload-bytes must be rejected"
        );
    }

    #[test]
    fn parses_completion_shells_and_doctor_bundle_flag() {
        for shell in ["bash", "zsh", "fish", "powershell"] {
            let parsed =
                Cli::try_parse_from(["bitos-ai", "completion", shell]).expect("completion shell");
            let Commands::Completion(args) = parsed.command else {
                panic!("expected completion subcommand");
            };
            assert!(matches!(
                (shell, args.shell),
                ("bash", CompletionShellArg::Bash)
                    | ("zsh", CompletionShellArg::Zsh)
                    | ("fish", CompletionShellArg::Fish)
                    | ("powershell", CompletionShellArg::Powershell)
            ));
        }
        assert!(Cli::try_parse_from(["bitos-ai", "completion", "nushell"]).is_err());

        let default_bundle =
            Cli::try_parse_from(["bitos-ai", "doctor", "--bundle"]).expect("doctor --bundle");
        let Commands::Doctor(args) = default_bundle.command else {
            panic!("expected doctor subcommand");
        };
        assert_eq!(
            args.bundle,
            Some(PathBuf::from("bitos-ai-support-bundle.tar.gz"))
        );

        let explicit_bundle =
            Cli::try_parse_from(["bitos-ai", "doctor", "--bundle", "/tmp/diag.tar.gz"])
                .expect("doctor --bundle PATH");
        let Commands::Doctor(args) = explicit_bundle.command else {
            panic!("expected doctor subcommand");
        };
        assert_eq!(args.bundle, Some(PathBuf::from("/tmp/diag.tar.gz")));
    }

    #[test]
    fn parses_quantize_canonical_methods_and_legacy_aliases() {
        for (raw, expected) in [
            ("q8_0", QuantMethodArg::Q8_0),
            ("q4_0", QuantMethodArg::Q4_0),
            ("q4_k", QuantMethodArg::Q4K),
            ("q8-0", QuantMethodArg::Q8_0),
            ("q4-0", QuantMethodArg::Q4_0),
            ("q4k", QuantMethodArg::Q4K),
        ] {
            let parsed = Cli::try_parse_from([
                "bitos-ai",
                "quantize",
                "--input",
                "model.safetensors",
                "--output",
                "model.btq",
                "--method",
                raw,
            ])
            .unwrap_or_else(|err| panic!("expected quantize method `{raw}` to parse: {err}"));
            let Commands::Quantize(args) = parsed.command else {
                panic!("expected quantize subcommand");
            };
            assert_eq!(args.method, expected, "method `{raw}` mapped incorrectly");
        }
        let default = Cli::try_parse_from([
            "bitos-ai",
            "quantize",
            "--input",
            "model.safetensors",
            "--output",
            "model.btq",
        ])
        .expect("default quantize method");
        let Commands::Quantize(args) = default.command else {
            panic!("expected quantize subcommand");
        };
        assert_eq!(args.method, QuantMethodArg::Q4_0);
        assert!(
            Cli::try_parse_from([
                "bitos-ai",
                "quantize",
                "--input",
                "model.safetensors",
                "--output",
                "model.btq",
                "--method",
                "bogus"
            ])
            .is_err()
        );
    }

    #[test]
    fn parses_embed_flags_defaults_and_validates_pooling() {
        let defaults = Cli::try_parse_from(["bitos-ai", "embed"]).unwrap();
        let Commands::Embed(args) = defaults.command else {
            panic!("expected embed subcommand");
        };
        assert_eq!(args.input, Vec::<String>::new());
        assert_eq!(args.positional, Vec::<String>::new());
        assert_eq!(args.input_files, Vec::<String>::new());
        assert!(args.model.is_none());
        assert!(args.tokenizer.is_none());
        assert!(args.endpoint.is_none());
        assert!(args.api_key.is_none());
        assert_eq!(args.pooling, EmbedPoolingArg::Mean);
        assert!(args.normalize);
        assert!(!args.no_normalize);
        assert!(!args.json);

        let parsed = Cli::try_parse_from([
            "bitos-ai",
            "embed",
            "--input",
            "hello",
            "--input-file",
            "doc.txt",
            "--endpoint",
            "http://127.0.0.1:8080",
            "--model",
            "embed-model",
            "--tokenizer",
            "tokenizer.json",
            "--pooling",
            "last_token",
            "--no-normalize",
            "--json",
            "positional",
        ])
        .unwrap();
        let Commands::Embed(args) = parsed.command else {
            panic!("expected embed subcommand");
        };
        assert_eq!(args.input, vec!["hello".to_owned()]);
        assert_eq!(args.input_files, vec!["doc.txt".to_owned()]);
        assert_eq!(args.positional, vec!["positional".to_owned()]);
        assert_eq!(args.endpoint.as_deref(), Some("http://127.0.0.1:8080"));
        assert_eq!(args.model, Some(PathBuf::from("embed-model")));
        assert_eq!(args.tokenizer, Some(PathBuf::from("tokenizer.json")));
        assert_eq!(args.pooling, EmbedPoolingArg::LastToken);
        assert!(args.normalize);
        assert!(args.no_normalize);
        assert!(args.json);

        let explicit_normalize =
            Cli::try_parse_from(["bitos-ai", "embed", "--input", "x", "--normalize"]).unwrap();
        let Commands::Embed(args) = explicit_normalize.command else {
            panic!("expected embed subcommand");
        };
        assert!(args.normalize);
        assert!(!args.no_normalize);

        for alias in ["last-token", "last"] {
            let parsed = Cli::try_parse_from(["bitos-ai", "embed", "--pooling", alias]).unwrap();
            let Commands::Embed(args) = parsed.command else {
                panic!("expected embed subcommand");
            };
            assert_eq!(args.pooling, EmbedPoolingArg::LastToken);
        }
        assert!(
            Cli::try_parse_from(["bitos-ai", "embed", "--pooling", "max"]).is_err(),
            "unknown --pooling must be rejected"
        );
        assert!(
            Cli::try_parse_from(["bitos-ai", "embed", "--unknown-flag"]).is_err(),
            "unknown embed flag must be rejected"
        );
    }

    #[test]
    fn parses_worker_service_alias_and_validates_service_types() {
        let defaults = Cli::try_parse_from(["bitos-ai", "worker"]).unwrap();
        let Commands::Worker(args) = defaults.command else {
            panic!("expected worker subcommand");
        };
        assert_eq!(args.services, vec!["llm-inference".to_owned()]);
        assert!(args.action.is_none());

        let singular = Cli::try_parse_from([
            "bitos-ai",
            "worker",
            "--service",
            "Embedding,file_transform",
        ])
        .unwrap();
        let Commands::Worker(args) = singular.command else {
            panic!("expected worker subcommand");
        };
        assert_eq!(
            args.services,
            vec!["embedding".to_owned(), "file-transform".to_owned()]
        );

        let legacy = Cli::try_parse_from([
            "bitos-ai",
            "worker",
            "--services",
            "ocr",
            "--services",
            "transcribe,scrape",
        ])
        .unwrap();
        let Commands::Worker(args) = legacy.command else {
            panic!("expected worker subcommand");
        };
        assert_eq!(
            args.services,
            vec![
                "ocr".to_owned(),
                "transcribe".to_owned(),
                "scrape".to_owned()
            ]
        );

        let all = Cli::try_parse_from([
            "bitos-ai",
            "worker",
            "--service",
            "llm-inference,image-gen,iot-sensor,data-relay,general-compute,embedding,file-transform,ocr,transcribe,scrape",
        ])
        .unwrap();
        let Commands::Worker(args) = all.command else {
            panic!("expected worker subcommand");
        };
        assert_eq!(args.services.len(), SUPPORTED_SERVICES.len());

        assert!(
            Cli::try_parse_from(["bitos-ai", "worker", "--service", "bogus"]).is_err(),
            "unknown --service must be rejected"
        );
        assert!(
            Cli::try_parse_from(["bitos-ai", "worker", "--services", "embedding,,ocr"]).is_err(),
            "empty --service item must be rejected"
        );
        assert!(
            validate_service_types(&[]).is_err(),
            "programmatic empty services must be rejected"
        );
        assert_eq!(
            validate_service_types(&["Embedding".to_owned(), "embedding".to_owned()]).unwrap(),
            vec!["embedding".to_owned()]
        );
    }

    #[test]
    fn parses_worker_sidecar_flags_and_validates_choices() {
        let parsed = Cli::try_parse_from([
            "bitos-ai",
            "worker",
            "sidecar",
            "ocr",
            "--relay",
            "ws://127.0.0.1:8080",
            "--relays",
            "wss://relay.example",
            "--nsec-env",
            "CUSTOM_NSEC",
            "--blossom",
            "http://127.0.0.1:3000",
            "--max-events",
            "5",
            "--dry-run",
        ])
        .unwrap();
        let Commands::Worker(args) = parsed.command else {
            panic!("expected worker subcommand");
        };
        let Some(WorkerAction::Sidecar(sidecar)) = args.action else {
            panic!("expected sidecar action");
        };
        assert_eq!(sidecar.worker, SidecarWorkerArg::Ocr);
        assert_eq!(
            sidecar.relays,
            vec![
                "ws://127.0.0.1:8080".to_owned(),
                "wss://relay.example".to_owned()
            ]
        );
        assert_eq!(sidecar.nsec_env, "CUSTOM_NSEC");
        assert_eq!(sidecar.blossom.as_deref(), Some("http://127.0.0.1:3000"));
        assert_eq!(sidecar.max_events, Some(5));
        assert!(sidecar.dry_run);

        let scrape = Cli::try_parse_from([
            "bitos-ai",
            "worker",
            "sidecar",
            "scrape",
            "--allow-host",
            "example.org,*.example.net",
            "--blossom-url",
            "https://blossom.example",
            "x",
        ]);
        // `x` is not a valid sidecar positional/flag and must be rejected.
        assert!(scrape.is_err());
        let scrape = Cli::try_parse_from([
            "bitos-ai",
            "worker",
            "sidecar",
            "scrape",
            "--allow-host",
            "example.org,*.example.net",
            "--blossom-url",
            "https://blossom.example",
        ])
        .unwrap();
        let Commands::Worker(args) = scrape.command else {
            panic!("expected worker subcommand");
        };
        let Some(WorkerAction::Sidecar(sidecar)) = args.action else {
            panic!("expected sidecar action");
        };
        assert_eq!(sidecar.worker, SidecarWorkerArg::Scrape);
        assert_eq!(
            sidecar.allow_host,
            vec!["example.org".to_owned(), "*.example.net".to_owned()]
        );
        assert_eq!(sidecar.blossom.as_deref(), Some("https://blossom.example"));

        for (raw, expected) in [
            ("ocr", SidecarWorkerArg::Ocr),
            ("transcribe", SidecarWorkerArg::Transcribe),
            ("scrape", SidecarWorkerArg::Scrape),
            ("image-gen", SidecarWorkerArg::ImageGen),
            ("image_gen", SidecarWorkerArg::ImageGen),
        ] {
            let parsed = Cli::try_parse_from(["bitos-ai", "worker", "sidecar", raw]).unwrap();
            let Commands::Worker(args) = parsed.command else {
                panic!("expected worker subcommand");
            };
            let Some(WorkerAction::Sidecar(sidecar)) = args.action else {
                panic!("expected sidecar action");
            };
            assert_eq!(sidecar.worker, expected);
        }

        assert!(Cli::try_parse_from(["bitos-ai", "worker", "sidecar"]).is_err());
        assert!(Cli::try_parse_from(["bitos-ai", "worker", "sidecar", "pdf"]).is_err());
        assert!(Cli::try_parse_from(["bitos-ai", "worker", "bogus"]).is_err());
    }

    #[test]
    fn help_documents_embed_services_and_sidecar_options() {
        let top = Cli::command().render_long_help().to_string();
        assert!(top.contains("embed"));
        assert!(top.contains("worker"));

        let mut command = Cli::command();
        let embed_help = command
            .find_subcommand_mut("embed")
            .expect("embed subcommand")
            .render_long_help()
            .to_string();
        for flag in [
            "--input",
            "--input-file",
            "--endpoint",
            "--model",
            "--pooling",
            "--normalize",
            "--no-normalize",
            "--json",
            "mean",
            "last_token",
        ] {
            assert!(embed_help.contains(flag), "embed help missing `{flag}`");
        }

        let mut command = Cli::command();
        let worker = command
            .find_subcommand_mut("worker")
            .expect("worker subcommand");
        let worker_help = worker.render_long_help().to_string();
        for needle in [
            "--service",
            "--services",
            "sidecar",
            "embedding",
            "ocr",
            "transcribe",
            "scrape",
            "image-gen",
        ] {
            assert!(
                worker_help.contains(needle),
                "worker help missing `{needle}`: {worker_help}"
            );
        }
        let sidecar_help = worker
            .find_subcommand_mut("sidecar")
            .expect("sidecar subcommand")
            .render_long_help()
            .to_string();
        for flag in [
            "ocr",
            "transcribe",
            "scrape",
            "image-gen",
            "--relay",
            "--relays",
            "--nsec-env",
            "--blossom",
            "--allow-host",
        ] {
            assert!(
                sidecar_help.contains(flag),
                "sidecar help missing `{flag}`: {sidecar_help}"
            );
        }

        let embed_help = Cli::try_parse_from(["bitos-ai", "embed", "--help"]).unwrap_err();
        assert_eq!(embed_help.kind(), clap::error::ErrorKind::DisplayHelp);
        let rendered = embed_help.to_string();
        assert!(rendered.contains("--pooling"));
        assert!(rendered.contains("--normalize"));
    }
}
