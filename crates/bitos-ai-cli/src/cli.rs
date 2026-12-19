//! Declarative `clap` CLI definition for `bitos-ai` (T-08.4).
//!
//! Every subcommand supports `--help`, global `--config`, flag overrides,
//! and `BITOS_AI_*` environment variables.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};

/// BitOS Intelligence — Open Intelligence Infrastructure (Native Rust + Nostr + QUIC P2P).
#[derive(Debug, Parser)]
#[command(name = "bitos-ai", version, about, propagate_version = true)]
pub struct Cli {
    /// Path to TOML configuration file.
    #[arg(
        long,
        global = true,
        env = "BITOS_AI_CONFIG",
        default_value = "configs/default.toml"
    )]
    pub config: PathBuf,

    /// Subcommand to execute.
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Show hardware, enabled Cargo features, backend & model preset info.
    Info,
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
    /// Start OpenAI-compatible HTTP/SSE & WebSocket API server.
    Serve(ServeArgs),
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
    /// Join a LAN (`mDNS`) or Internet (`QUIC`/`Nostr`) compute cluster.
    Worker(WorkerArgs),
    /// Run AI Agent runtime with tool/function calling and memory.
    Agent(AgentArgs),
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
        #[arg(long, env = "BITOS_AI_NOSTR_RELAYS")]
        relays: String,
        #[arg(long, env = "BITOS_AI_WOT_SEED")]
        wot_seed: Option<String>,
        #[arg(long, env = "BITOS_AI_DATA_OUTPUT")]
        output: PathBuf,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum TrainStageArg {
    Pretrain,
    Sft,
    Dpo,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum PresetArg {
    Nano,
    Small,
    Base,
    Large,
}

#[derive(Debug, Args)]
pub struct TrainArgs {
    #[arg(long, env = "BITOS_AI_TRAIN_STAGE", value_enum, default_value_t = TrainStageArg::Pretrain)]
    pub stage: TrainStageArg,
    #[arg(long, env = "BITOS_AI_MODEL_PRESET", value_enum, default_value_t = PresetArg::Nano)]
    pub preset: PresetArg,
    #[arg(long, env = "BITOS_AI_DATA_DIR")]
    pub data: Option<PathBuf>,
    #[arg(long, env = "BITOS_AI_LORA_RANK")]
    pub lora_rank: Option<usize>,
    #[arg(long, env = "BITOS_AI_RESUME")]
    pub resume: Option<PathBuf>,
    #[arg(long, env = "BITOS_AI_DILOCO", default_value_t = false)]
    pub diloco: bool,
    #[arg(long, env = "BITOS_AI_MAX_STEPS", default_value_t = 100)]
    pub max_steps: usize,
    #[arg(long, env = "BITOS_AI_LR", default_value_t = 3e-4)]
    pub lr: f32,
    /// Optional output `.safetensors` path for the trained model weights.
    #[arg(long, env = "BITOS_AI_TRAIN_OUTPUT")]
    pub output: Option<PathBuf>,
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
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum QuantMethodArg {
    Q8_0,
    Q4_0,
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
    #[arg(long, env = "BITOS_AI_MAX_TOKENS", default_value_t = 256)]
    pub max_tokens: usize,
}

#[derive(Debug, Args)]
pub struct ServeArgs {
    #[arg(long, env = "BITOS_AI_HTTP_BIND", default_value = "127.0.0.1:8080")]
    pub bind: String,
    #[arg(long, env = "BITOS_AI_MODEL")]
    pub model: Option<PathBuf>,
    /// Optional tokenizer JSON (`bitos-bpe-v1` or HuggingFace `tokenizer.json`).
    #[arg(long, env = "BITOS_AI_TOKENIZER")]
    pub tokenizer: Option<PathBuf>,
    /// Comma-separated Bearer API keys (empty/omitted disables Bearer auth).
    #[arg(long, env = "BITOS_AI_API_KEY")]
    pub api_key: Option<String>,
    #[arg(long, env = "BITOS_AI_NIP98_AUTH", default_value_t = false)]
    pub nip98_auth: bool,
    /// Optional per-client rate limit in requests per minute (omit to disable).
    #[arg(long, env = "BITOS_AI_RATE_LIMIT_RPM")]
    pub rate_limit_rpm: Option<u32>,
    /// Per-request execution timeout in seconds (0 disables timeout).
    #[arg(long, env = "BITOS_AI_REQUEST_TIMEOUT_SECS", default_value_t = 120)]
    pub request_timeout_secs: u64,
}

#[derive(Debug, Subcommand)]
pub enum NostrAction {
    /// Start a Nostr NIP-90 Data Vending Machine (DVM) provider node.
    Dvm {
        #[arg(long, env = "BITOS_AI_NOSTR_RELAYS")]
        relays: String,
        #[arg(long, env = "BITOS_AI_NOSTR_NSEC")]
        nsec: Option<String>,
        #[arg(long, env = "BITOS_AI_MODEL")]
        model: Option<PathBuf>,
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
    },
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
    #[arg(long, env = "BITOS_AI_NOSTR_RELAYS")]
    pub relays: String,
    /// Blossom HTTP blob server URL (for example `http://127.0.0.1:3000`).
    #[arg(long, env = "BITOS_AI_BLOSSOM_SERVER")]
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
    #[arg(long, env = "BITOS_AI_NOSTR_RELAYS")]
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
    #[arg(long, env = "BITOS_AI_NOSTR_RELAYS")]
    pub relays: String,
    /// Blossom HTTP blob server URL used to download artifact files.
    #[arg(long, env = "BITOS_AI_BLOSSOM_SERVER")]
    pub blossom: String,
    /// Artifact ID, `id@version`, or any file SHA-256 hash.
    #[arg(long = "id-or-hash", value_name = "TARGET")]
    pub id_or_hash: String,
    /// Output directory for downloaded artifact files.
    #[arg(long, value_name = "DIR")]
    pub output: PathBuf,
    /// Optional path to write the pulled manifest JSON.
    #[arg(long, value_name = "PATH")]
    pub manifest: Option<PathBuf>,
}

/// Arguments for `bitos-ai hub verify`.
#[derive(Debug, Args)]
pub struct HubVerifyArgs {
    /// Comma-separated Nostr relay URLs to query for manifests.
    #[arg(long, env = "BITOS_AI_NOSTR_RELAYS")]
    pub relays: String,
    /// Blossom HTTP blob server URL used to download artifact files for verification.
    #[arg(long, env = "BITOS_AI_BLOSSOM_SERVER")]
    pub blossom: String,
    /// Artifact ID, `id@version`, or any file SHA-256 hash.
    #[arg(long = "id-or-hash", value_name = "TARGET")]
    pub id_or_hash: String,
    /// Optional path to write the verified manifest JSON.
    #[arg(long, value_name = "PATH")]
    pub manifest: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct WorkerArgs {
    #[arg(long, env = "BITOS_AI_WORKER_ROLE", default_value = "auto")]
    pub role: String,
    #[arg(long, env = "BITOS_AI_WORKER_LAYERS", default_value = "auto")]
    pub layers: String,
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
                && p.output.as_path() == std::path::Path::new("out")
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
}
