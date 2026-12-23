//! Runtime TOML configuration loading and precedence resolution.
//!
//! Mirrors the schema of `configs/default.toml` into typed sections. Missing
//! sections or fields fall back to the defaults below, while unknown fields are
//! rejected so configuration typos fail fast.
//!
//! CLI flags and `BITOS_AI_*` environment variables always take precedence over
//! config values. [`AppConfig::apply_defaults`] only fills arguments that were
//! not explicitly supplied by the user.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use clap::ArgMatches;
use clap::parser::ValueSource;
use serde::{Deserialize, Serialize};

use crate::cli::{
    ActivationCodecArg, AgentArgs, ChatArgs, Cli, Commands, DataAction, DtypeArg, EmbedArgs,
    HubAction, LoraAction, ModelDimsArg, NostrAction, P2pAction, PresetArg, ServeArgs, TrainArgs,
    TrainStageArg, WorkerAction, WorkerArgs,
};

const MAX_RATE_LIMIT_RPM: u32 = 1_000_000;

/// Top-level runtime configuration.
#[derive(Debug, Clone, PartialEq, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct AppConfig {
    pub device: DeviceConfig,
    pub model: ModelConfig,
    pub lora: LoraConfig,
    pub data: DataConfig,
    pub training: TrainingConfig,
    pub inference: InferenceConfig,
    pub network: NetworkConfig,
    pub worker: WorkerConfig,
}

/// `[device]` compute backend and threading settings.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct DeviceConfig {
    pub backend: String,
    pub threads: usize,
    pub dtype: String,
}

impl Default for DeviceConfig {
    fn default() -> Self {
        Self {
            backend: "auto".to_owned(),
            threads: 0,
            dtype: "f32".to_owned(),
        }
    }
}

/// `[model]` transformer architecture settings.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelConfig {
    pub preset: String,
    /// Default registered model id used when `--model` is omitted (empty = none).
    pub default_model: String,
    /// Permits the deterministic demo model fallback when no `--model` is configured.
    pub allow_demo: bool,
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub tie_embeddings: bool,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            preset: "nano".to_owned(),
            default_model: String::new(),
            allow_demo: true,
            vocab_size: 32_000,
            d_model: 256,
            n_layers: 6,
            n_heads: 8,
            n_kv_heads: 4,
            max_seq_len: 512,
            rope_theta: 10_000.0,
            tie_embeddings: true,
        }
    }
}

/// `[lora]` low-rank adapter settings.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct LoraConfig {
    pub enabled: bool,
    pub rank: usize,
    pub alpha: f32,
    pub dropout: f32,
    pub target_modules: Vec<String>,
}

impl Default for LoraConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            rank: 16,
            alpha: 32.0,
            dropout: 0.05,
            target_modules: vec![
                "q_proj".to_owned(),
                "k_proj".to_owned(),
                "v_proj".to_owned(),
                "o_proj".to_owned(),
            ],
        }
    }
}

/// `[data]` dataset shard and preprocessing settings.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct DataConfig {
    pub train_shards: String,
    pub val_shards: String,
    pub seq_packing: bool,
    pub shuffle_seed: u64,
    pub dedup_threshold: f32,
    pub languages: Vec<String>,
}

impl Default for DataConfig {
    fn default() -> Self {
        Self {
            train_shards: "data/shards/train".to_owned(),
            val_shards: "data/shards/val".to_owned(),
            seq_packing: true,
            shuffle_seed: 42,
            dedup_threshold: 0.85,
            languages: vec!["en".to_owned(), "th".to_owned()],
        }
    }
}

/// `[training]` optimization and checkpointing settings.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct TrainingConfig {
    pub stage: String,
    pub batch_size: usize,
    pub grad_accum_steps: usize,
    pub learning_rate: f32,
    pub min_lr: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub warmup_steps: usize,
    pub max_steps: usize,
    pub save_every_steps: usize,
    pub eval_every_steps: usize,
    pub checkpoint_dir: String,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            stage: "pretrain".to_owned(),
            batch_size: 16,
            grad_accum_steps: 4,
            learning_rate: 3e-4,
            min_lr: 3e-5,
            weight_decay: 0.01,
            grad_clip: 1.0,
            warmup_steps: 200,
            max_steps: 10_000,
            save_every_steps: 500,
            eval_every_steps: 250,
            checkpoint_dir: "data/checkpoints".to_owned(),
        }
    }
}

/// `[inference]` sampling and quantization settings.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct InferenceConfig {
    pub quantization: String,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub max_new_tokens: usize,
    pub speculative_draft_model: String,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            quantization: "none".to_owned(),
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            repetition_penalty: 1.1,
            max_new_tokens: 256,
            speculative_draft_model: String::new(),
        }
    }
}

/// `[network]` server, Nostr and P2P settings.
#[derive(Debug, Clone, PartialEq, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct NetworkConfig {
    pub server: ServerConfig,
    pub nostr: NostrConfig,
    pub p2p: P2pConfig,
}

/// `[network.server]` HTTP/SSE/WebSocket server settings.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServerConfig {
    pub http_bind: String,
    pub enable_ws: bool,
    pub enable_nip98_auth: bool,
    pub rate_limit_rpm: u32,
    pub max_concurrent_requests: usize,
    /// Maximum requests waiting for a concurrency slot (`0` disables queueing).
    pub max_queue: usize,
    /// Seconds a queued request waits before returning `503` (default 30).
    pub queue_timeout_secs: u64,
    /// CORS origin allowlist (empty disables CORS).
    pub cors_allow_origins: Vec<String>,
    /// Additional CORS origins for the web dashboard (merged with `cors_allow_origins`).
    pub dashboard_origins: Vec<String>,
    /// Also allow the local dashboard dev origin `http://localhost:5173`.
    pub dashboard_dev_cors: bool,
    /// Maximum number of models kept loaded concurrently (LRU eviction).
    pub max_loaded_models: usize,
    /// Seconds a loaded model may stay idle before unloading (`0` disables keep-alive).
    pub keep_alive_secs: u64,
    /// Optional `.btla` LoRA adapter attached to the startup model.
    pub lora_adapter: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            http_bind: "127.0.0.1:8080".to_owned(),
            enable_ws: true,
            enable_nip98_auth: false,
            rate_limit_rpm: 60,
            max_concurrent_requests: 16,
            max_queue: 0,
            queue_timeout_secs: 30,
            cors_allow_origins: Vec::new(),
            dashboard_origins: Vec::new(),
            dashboard_dev_cors: false,
            max_loaded_models: 1,
            keep_alive_secs: 0,
            lora_adapter: String::new(),
        }
    }
}

/// `[network.nostr]` Nostr control-plane and DVM settings.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct NostrConfig {
    pub enabled: bool,
    pub relays: Vec<String>,
    pub nsec_env: String,
    pub dvm_kind_request: u32,
    pub dvm_kind_result: u32,
    pub dvm_kind_feedback: u32,
    pub require_nip44_encryption: bool,
    pub min_pow_bits: u32,
    pub blossom_servers: Vec<String>,
    pub wot_enabled: bool,
    pub reconnect_initial_ms: u64,
    pub reconnect_max_ms: u64,
}

impl Default for NostrConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            relays: vec![
                "wss://relay.damus.io".to_owned(),
                "wss://nos.lol".to_owned(),
                "wss://relay.nostr.band".to_owned(),
            ],
            nsec_env: "BITOS_AI_NOSTR_NSEC".to_owned(),
            dvm_kind_request: 5050,
            dvm_kind_result: 6050,
            dvm_kind_feedback: 7000,
            require_nip44_encryption: true,
            min_pow_bits: 0,
            blossom_servers: Vec::new(),
            wot_enabled: true,
            reconnect_initial_ms: 500,
            reconnect_max_ms: 30_000,
        }
    }
}

/// `[network.p2p]` QUIC P2P and DiLoCo settings.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct P2pConfig {
    pub enabled: bool,
    pub quic_port: u16,
    pub bootstrap_peers: Vec<String>,
    pub pipeline_layer_range: String,
    pub diloco_inner_steps: usize,
    pub activation_compression: String,
}

impl Default for P2pConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            quic_port: 9090,
            bootstrap_peers: Vec::new(),
            pipeline_layer_range: "auto".to_owned(),
            diloco_inner_steps: 250,
            activation_compression: "fp16".to_owned(),
        }
    }
}

/// `[worker]` volunteer worker idle-guard and role settings.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct WorkerConfig {
    pub role: String,
    pub lan_mdns_discovery: bool,
    pub idle_only: bool,
    pub max_cpu_percent: u32,
    pub max_ram_mb: u64,
    pub max_temp_celsius: u32,
    pub pause_on_battery: bool,
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self {
            role: "auto".to_owned(),
            lan_mdns_discovery: true,
            idle_only: true,
            max_cpu_percent: 50,
            max_ram_mb: 2048,
            max_temp_celsius: 75,
            pause_on_battery: true,
        }
    }
}

impl AppConfig {
    /// Validate enum values, ranges and cross-field invariants.
    pub fn validate(&self) -> Result<()> {
        self.device.validate()?;
        self.model.validate()?;
        self.lora.validate()?;
        self.data.validate()?;
        self.training.validate()?;
        self.inference.validate()?;
        self.network.validate()?;
        self.worker.validate()?;
        Ok(())
    }

    /// Apply config values only to CLI arguments not explicitly provided.
    pub fn apply_defaults(&self, cli: &mut Cli, matches: &ArgMatches) -> Result<()> {
        match &mut cli.command {
            Commands::Train(args) => self.apply_train(args, matches),
            Commands::Data {
                action: DataAction::Prepare { lang, dedup, .. },
            } => self.apply_data_prepare(lang, dedup, matches),
            Commands::Data {
                action:
                    DataAction::NostrSync {
                        relays, wot_seed, ..
                    },
            } => self.apply_nostr_sync(relays, wot_seed, matches),
            Commands::Chat(args) => self.apply_chat(args, matches),
            Commands::Embed(args) => self.apply_embed(args, matches),
            Commands::Serve(args) => self.apply_serve(args, matches),
            Commands::Nostr {
                action:
                    NostrAction::Dvm {
                        relays,
                        nsec,
                        require_nip44,
                        pow_bits,
                        kind_request,
                        kind_result,
                        kind_feedback,
                        reconnect_initial_ms,
                        reconnect_max_ms,
                        model,
                        ..
                    },
            } => self.apply_nostr_dvm(
                relays,
                nsec,
                require_nip44,
                pow_bits,
                kind_request,
                kind_result,
                kind_feedback,
                reconnect_initial_ms,
                reconnect_max_ms,
                model,
                matches,
            ),
            Commands::Hub { action } => self.apply_hub(action, matches),
            Commands::Lora { action } => self.apply_lora(action, matches),
            Commands::Worker(args) => self.apply_worker(args, matches),
            Commands::Agent(args) => self.apply_agent(args, matches),
            Commands::P2p { action } => {
                if let P2pAction::Signal(args) = action {
                    let sub = subcommand(subcommand(matches, "p2p")?, "signal")?;
                    self.apply_nsec_env(&mut args.nsec, sub);
                }
                Ok(())
            }
            Commands::Data {
                action: DataAction::Transform { .. },
            }
            | Commands::Info(_)
            | Commands::Config { .. }
            | Commands::Doctor(_)
            | Commands::Ps(_)
            | Commands::Bench(_)
            | Commands::Model { .. }
            | Commands::Tokenizer { .. }
            | Commands::Blossom(_)
            | Commands::Eval(_)
            | Commands::Quantize(_)
            | Commands::Marketplace(_)
            | Commands::Completion(_) => Ok(()),
        }
    }

    /// One-line summary of resolved runtime settings (never includes secrets).
    #[must_use]
    pub fn summary(&self) -> String {
        format!(
            "backend={} dtype={} threads={} preset={} http_bind={} worker_role={}",
            self.device.backend,
            self.device.dtype,
            self.device.threads,
            self.model.preset,
            self.network.server.http_bind,
            self.worker.role
        )
    }

    fn apply_train(&self, args: &mut TrainArgs, matches: &ArgMatches) -> Result<()> {
        let sub = subcommand(matches, "train")?;
        if !is_explicit(sub, "stage") {
            args.stage = parse_train_stage(&self.training.stage)?;
        }
        if self.lora.enabled && !is_explicit(sub, "lora_rank") {
            args.lora_rank = Some(self.lora.rank);
        }
        if self.lora.enabled && !is_explicit(sub, "lora_alpha") {
            args.lora_alpha = Some(self.lora.alpha);
        }
        if !is_explicit(sub, "max_steps") {
            args.max_steps = self.training.max_steps;
        }
        if !is_explicit(sub, "lr") {
            args.lr = self.training.learning_rate;
        }
        if !is_explicit(sub, "batch_size") {
            args.batch_size = self.training.batch_size;
        }
        if !is_explicit(sub, "grad_accum_steps") {
            args.grad_accum_steps = self.training.grad_accum_steps;
        }
        if !is_explicit(sub, "weight_decay") {
            args.weight_decay = self.training.weight_decay;
        }
        if !is_explicit(sub, "grad_clip") {
            args.grad_clip = self.training.grad_clip;
        }
        if !is_explicit(sub, "warmup_steps") {
            args.warmup_steps = self.training.warmup_steps;
        }
        if !is_explicit(sub, "min_lr") {
            args.min_lr = Some(self.training.min_lr);
        }
        if !is_explicit(sub, "save_every_steps") {
            args.save_every_steps = Some(self.training.save_every_steps);
        }
        if !is_explicit(sub, "eval_every_steps") {
            args.eval_every_steps = Some(self.training.eval_every_steps);
        }
        if !is_explicit(sub, "checkpoint_dir") {
            args.checkpoint_dir = Some(PathBuf::from(&self.training.checkpoint_dir));
        }
        if !is_explicit(sub, "dtype") {
            args.dtype =
                Some(DtypeArg::from_config_str(&self.device.dtype).map_err(anyhow::Error::msg)?);
        }
        let lora_enabled = self.lora.enabled || args.lora_rank.is_some();
        if lora_enabled && !is_explicit(sub, "lora_dropout") {
            args.lora_dropout = Some(self.lora.dropout);
        }
        if lora_enabled && !is_explicit(sub, "lora_target_modules") {
            args.lora_target_modules = Some(self.lora.target_modules.join(","));
        }
        if !is_explicit(sub, "preset") {
            args.preset = parse_preset(&self.model.preset)?;
            args.model_dims = self.model.custom_dims_override();
        }
        if args.diloco || args.distributed.is_some() {
            if !is_explicit(sub, "diloco_inner_steps") {
                args.diloco_inner_steps = Some(self.network.p2p.diloco_inner_steps);
            }
            if !is_explicit(sub, "diloco_codec") {
                args.diloco_codec =
                    ActivationCodecArg::from_config_str(&self.network.p2p.activation_compression)
                        .map_err(anyhow::Error::msg)?;
            }
        }
        Ok(())
    }

    fn apply_data_prepare(
        &self,
        lang: &mut String,
        dedup: &mut String,
        matches: &ArgMatches,
    ) -> Result<()> {
        let data = subcommand(matches, "data")?;
        let prepare = subcommand(data, "prepare")?;
        if !is_explicit(prepare, "lang") {
            *lang = self.data.languages.join(",");
        }
        if !is_explicit(prepare, "dedup") {
            *dedup = format!("minhash:{}", self.data.dedup_threshold);
        }
        Ok(())
    }

    fn apply_nostr_sync(
        &self,
        relays: &mut String,
        wot_seed: &mut Option<String>,
        matches: &ArgMatches,
    ) -> Result<()> {
        let data = subcommand(matches, "data")?;
        let sync = subcommand(data, "nostr-sync")?;
        self.fill_relays(relays, sync);
        if !self.network.nostr.wot_enabled && !is_explicit(sync, "wot_seed") {
            *wot_seed = None;
        }
        Ok(())
    }

    fn apply_chat(&self, args: &mut ChatArgs, matches: &ArgMatches) -> Result<()> {
        let sub = subcommand(matches, "chat")?;
        if !is_explicit(sub, "temp") {
            args.temp = self.inference.temperature;
        }
        if !is_explicit(sub, "top_p") {
            args.top_p = self.inference.top_p;
        }
        if !is_explicit(sub, "top_k") {
            args.top_k = self.inference.top_k;
        }
        if !is_explicit(sub, "min_p") {
            args.min_p = self.inference.min_p;
        }
        if !is_explicit(sub, "repetition_penalty") {
            args.repetition_penalty = self.inference.repetition_penalty;
        }
        if !is_explicit(sub, "max_tokens") {
            args.max_tokens = self.inference.max_new_tokens;
        }
        if !is_explicit(sub, "relays") && !self.network.nostr.relays.is_empty() {
            args.relays = Some(self.network.nostr.relays.join(","));
        }
        if !is_explicit(sub, "draft_model") {
            let draft = self.inference.speculative_draft_model.trim();
            if !draft.is_empty() {
                args.draft_model = Some(PathBuf::from(draft));
            }
        }
        self.fill_default_model(&mut args.model, sub);
        Ok(())
    }

    fn apply_embed(&self, args: &mut EmbedArgs, matches: &ArgMatches) -> Result<()> {
        let sub = subcommand(matches, "embed")?;
        self.fill_default_model(&mut args.model, sub);
        Ok(())
    }

    fn fill_default_model(&self, model: &mut Option<PathBuf>, sub: &ArgMatches) {
        if !is_explicit(sub, "model") && model.is_none() {
            let default = self.model.default_model.trim();
            if !default.is_empty() {
                *model = Some(PathBuf::from(default));
            }
        }
    }

    fn apply_serve(&self, args: &mut ServeArgs, matches: &ArgMatches) -> Result<()> {
        let sub = subcommand(matches, "serve")?;
        if !is_explicit(sub, "bind") {
            args.bind.clone_from(&self.network.server.http_bind);
        }
        if !is_explicit(sub, "nip98_auth") {
            args.nip98_auth = self.network.server.enable_nip98_auth;
        }
        if !is_explicit(sub, "rate_limit_rpm") {
            args.rate_limit_rpm = Some(self.network.server.rate_limit_rpm);
        }
        if !is_explicit(sub, "max_concurrent_requests") {
            args.max_concurrent_requests = Some(self.network.server.max_concurrent_requests);
        }
        if !is_explicit(sub, "enable_ws") {
            args.enable_ws = self.network.server.enable_ws;
        }
        if !is_explicit(sub, "max_queue") {
            args.max_queue = Some(self.network.server.max_queue);
        }
        if !is_explicit(sub, "queue_timeout_secs") {
            args.queue_timeout_secs = Some(self.network.server.queue_timeout_secs);
        }
        if !is_explicit(sub, "cors_allow_origins") {
            args.cors_allow_origins
                .clone_from(&self.network.server.cors_allow_origins);
        }
        if !is_explicit(sub, "dashboard_origins") {
            args.dashboard_origins
                .clone_from(&self.network.server.dashboard_origins);
        }
        if !is_explicit(sub, "dashboard_dev_cors") {
            args.dashboard_dev_cors = self.network.server.dashboard_dev_cors;
        }
        if !is_explicit(sub, "max_loaded_models") {
            args.max_loaded_models = Some(self.network.server.max_loaded_models);
        }
        if !is_explicit(sub, "keep_alive_secs") {
            args.keep_alive_secs = Some(self.network.server.keep_alive_secs);
        }
        if !is_explicit(sub, "lora_adapter") && args.lora_adapter.is_none() {
            let adapter = self.network.server.lora_adapter.trim();
            if !adapter.is_empty() {
                args.lora_adapter = Some(PathBuf::from(adapter));
            }
        }
        if !is_explicit(sub, "draft_model") {
            let draft = self.inference.speculative_draft_model.trim();
            if !draft.is_empty() {
                args.draft_model = Some(PathBuf::from(draft));
            }
        }
        self.fill_default_model(&mut args.model, sub);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_nostr_dvm(
        &self,
        relays: &mut String,
        nsec: &mut Option<String>,
        require_nip44: &mut bool,
        pow_bits: &mut u8,
        kind_request: &mut Option<u16>,
        kind_result: &mut Option<u16>,
        kind_feedback: &mut Option<u16>,
        reconnect_initial_ms: &mut Option<u64>,
        reconnect_max_ms: &mut Option<u64>,
        model: &mut Option<PathBuf>,
        matches: &ArgMatches,
    ) -> Result<()> {
        let nostr = subcommand(matches, "nostr")?;
        let dvm = subcommand(nostr, "dvm")?;
        self.fill_relays(relays, dvm);
        self.fill_default_model(model, dvm);
        self.apply_nsec_env(nsec, dvm);
        if !is_explicit(dvm, "require_nip44") {
            *require_nip44 = self.network.nostr.require_nip44_encryption;
        }
        if !is_explicit(dvm, "pow_bits") {
            *pow_bits = u8::try_from(self.network.nostr.min_pow_bits)
                .context("config: [network.nostr].min_pow_bits must fit in u8")?;
        }
        if !is_explicit(dvm, "kind_request") {
            *kind_request = Some(
                u16::try_from(self.network.nostr.dvm_kind_request)
                    .context("config: [network.nostr].dvm_kind_request must fit in u16")?,
            );
        }
        if !is_explicit(dvm, "kind_result") {
            *kind_result = Some(
                u16::try_from(self.network.nostr.dvm_kind_result)
                    .context("config: [network.nostr].dvm_kind_result must fit in u16")?,
            );
        }
        if !is_explicit(dvm, "kind_feedback") {
            *kind_feedback = Some(
                u16::try_from(self.network.nostr.dvm_kind_feedback)
                    .context("config: [network.nostr].dvm_kind_feedback must fit in u16")?,
            );
        }
        if !is_explicit(dvm, "reconnect_initial_ms") {
            *reconnect_initial_ms = Some(self.network.nostr.reconnect_initial_ms);
        }
        if !is_explicit(dvm, "reconnect_max_ms") {
            *reconnect_max_ms = Some(self.network.nostr.reconnect_max_ms);
        }
        Ok(())
    }

    fn apply_hub(&self, action: &mut HubAction, matches: &ArgMatches) -> Result<()> {
        let hub = subcommand(matches, "hub")?;
        match action {
            HubAction::Publish(args) => {
                let sub = subcommand(hub, "publish")?;
                self.fill_relays(&mut args.relays, sub);
                self.fill_blossom(&mut args.blossom, sub);
                self.apply_nsec_env(&mut args.nsec, sub);
            }
            HubAction::Search(args) => {
                let sub = subcommand(hub, "search")?;
                self.fill_relays(&mut args.relays, sub);
            }
            HubAction::Pull(args) => {
                let sub = subcommand(hub, "pull")?;
                self.fill_relays(&mut args.relays, sub);
                self.fill_blossom(&mut args.blossom, sub);
            }
            HubAction::Verify(args) => {
                let sub = subcommand(hub, "verify")?;
                self.fill_relays(&mut args.relays, sub);
                self.fill_blossom(&mut args.blossom, sub);
            }
        }
        Ok(())
    }

    fn apply_lora(&self, action: &mut LoraAction, matches: &ArgMatches) -> Result<()> {
        let lora = subcommand(matches, "lora")?;
        match action {
            LoraAction::Merge(args) => {
                // Local `--input` merges must not inherit network defaults; otherwise
                // `resolve_merge_source` sees a relay/blossom pair and rejects the
                // local adapter inputs as a mixed swarm/local source.
                if args.input.is_empty() {
                    let sub = subcommand(lora, "merge")?;
                    if !is_explicit(sub, "relays") && args.relays.is_none() {
                        args.relays = self.default_relays();
                    }
                    if !is_explicit(sub, "blossom") && args.blossom.is_none() {
                        args.blossom = self.default_blossom();
                    }
                }
            }
            LoraAction::Publish(args) => {
                let sub = subcommand(lora, "publish")?;
                self.fill_relays(&mut args.relays, sub);
                self.fill_blossom(&mut args.blossom, sub);
                self.apply_nsec_env(&mut args.nsec, sub);
            }
            LoraAction::List(args) => {
                let sub = subcommand(lora, "list")?;
                self.fill_relays(&mut args.relays, sub);
                if !is_explicit(sub, "blossom") && args.blossom.is_none() {
                    args.blossom = self.default_blossom();
                }
            }
            LoraAction::Pull(args) => {
                let sub = subcommand(lora, "pull")?;
                self.fill_relays(&mut args.relays, sub);
                self.fill_blossom(&mut args.blossom, sub);
            }
            LoraAction::Fetch(args) => {
                let sub = subcommand(lora, "fetch")?;
                self.fill_relays(&mut args.relays, sub);
                self.fill_blossom(&mut args.blossom, sub);
            }
        }
        Ok(())
    }

    fn default_relays(&self) -> Option<String> {
        (!self.network.nostr.relays.is_empty()).then(|| self.network.nostr.relays.join(","))
    }

    fn default_blossom(&self) -> Option<String> {
        self.network
            .nostr
            .blossom_servers
            .iter()
            .map(|server| server.trim())
            .find(|server| !server.is_empty())
            .map(ToOwned::to_owned)
    }

    fn fill_relays(&self, relays: &mut String, sub: &ArgMatches) {
        if !is_explicit(sub, "relays")
            && relays.trim().is_empty()
            && let Some(default) = self.default_relays()
        {
            *relays = default;
        }
    }

    fn fill_blossom(&self, blossom: &mut String, sub: &ArgMatches) {
        if !is_explicit(sub, "blossom")
            && blossom.trim().is_empty()
            && let Some(default) = self.default_blossom()
        {
            *blossom = default;
        }
    }

    fn apply_nsec_env(&self, nsec: &mut Option<String>, sub: &ArgMatches) {
        if is_explicit(sub, "nsec") {
            return;
        }
        if nsec
            .as_deref()
            .is_some_and(|value| !value.trim().is_empty())
        {
            return;
        }
        let env_name = self.network.nostr.nsec_env.trim();
        if env_name.is_empty() {
            return;
        }
        if let Ok(value) = std::env::var(env_name) {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                *nsec = Some(trimmed.to_owned());
            }
        }
    }

    fn apply_worker(&self, args: &mut WorkerArgs, matches: &ArgMatches) -> Result<()> {
        let sub = subcommand(matches, "worker")?;
        if !is_explicit(sub, "role") {
            args.role.clone_from(&self.worker.role);
        }
        if !is_explicit(sub, "layers") {
            args.layers
                .clone_from(&self.network.p2p.pipeline_layer_range);
        }
        if !is_explicit(sub, "lan_mdns") {
            args.lan_mdns = self.worker.lan_mdns_discovery;
        }
        if !is_explicit(sub, "idle_only") {
            args.idle_only = self.worker.idle_only;
        }
        if !is_explicit(sub, "max_cpu") {
            args.max_cpu = u8::try_from(self.worker.max_cpu_percent)
                .context("config: [worker].max_cpu_percent must fit in u8")?;
        }
        if !is_explicit(sub, "max_ram") {
            args.max_ram = self.worker.max_ram_mb;
        }
        if !is_explicit(sub, "max_temp") {
            args.max_temp = u8::try_from(self.worker.max_temp_celsius)
                .context("config: [worker].max_temp_celsius must fit in u8")?;
        }
        self.fill_default_model(&mut args.model, sub);
        if !is_explicit(sub, "pause_on_battery") {
            args.pause_on_battery = self.worker.pause_on_battery;
        }
        if !is_explicit(sub, "relays") && !self.network.nostr.relays.is_empty() {
            args.relays = Some(self.network.nostr.relays.join(","));
        }
        if !is_explicit(sub, "p2p_quic") {
            args.p2p_quic = self.network.p2p.enabled;
        }
        if !is_explicit(sub, "p2p_bind") && args.p2p_bind.is_none() && self.network.p2p.enabled {
            args.p2p_bind = Some(format!("0.0.0.0:{}", self.network.p2p.quic_port));
        }
        if !is_explicit(sub, "p2p_bootstrap")
            && args.p2p_bootstrap.is_empty()
            && !self.network.p2p.bootstrap_peers.is_empty()
        {
            args.p2p_bootstrap
                .clone_from(&self.network.p2p.bootstrap_peers);
        }
        if !is_explicit(sub, "reconnect_initial_ms") {
            args.reconnect_initial_ms = Some(self.network.nostr.reconnect_initial_ms);
        }
        if !is_explicit(sub, "reconnect_max_ms") {
            args.reconnect_max_ms = Some(self.network.nostr.reconnect_max_ms);
        }
        if let Some(WorkerAction::Sidecar(sidecar)) = args.action.as_mut() {
            let side = subcommand(sub, "sidecar")?;
            if !is_explicit(side, "relays") && sidecar.relays.is_empty() {
                sidecar.relays = self
                    .network
                    .nostr
                    .relays
                    .iter()
                    .map(|relay| relay.trim())
                    .filter(|relay| !relay.is_empty())
                    .map(ToOwned::to_owned)
                    .collect();
            }
            if !is_explicit(side, "blossom") && sidecar.blossom.is_none() {
                sidecar.blossom = self.default_blossom();
            }
            if !is_explicit(side, "nsec_env") && !self.network.nostr.nsec_env.trim().is_empty() {
                self.network
                    .nostr
                    .nsec_env
                    .trim()
                    .clone_into(&mut sidecar.nsec_env);
            }
        }
        Ok(())
    }

    fn apply_agent(&self, args: &mut AgentArgs, matches: &ArgMatches) -> Result<()> {
        let sub = subcommand(matches, "agent")?;
        if !is_explicit(sub, "max_tokens") {
            args.max_tokens = self.inference.max_new_tokens;
        }
        if !is_explicit(sub, "top_k") {
            args.top_k = self.inference.top_k;
        }
        if !is_explicit(sub, "min_p") {
            args.min_p = self.inference.min_p;
        }
        if !is_explicit(sub, "repetition_penalty") {
            args.repetition_penalty = self.inference.repetition_penalty;
        }
        if !is_explicit(sub, "relays") && !self.network.nostr.relays.is_empty() {
            args.relays = Some(self.network.nostr.relays.join(","));
        }
        self.fill_default_model(&mut args.model, sub);
        Ok(())
    }
}

/// Parse and validate a configuration from TOML text.
pub fn from_toml_str(input: &str) -> Result<AppConfig> {
    let config: AppConfig = toml::from_str(input)?;
    config.validate()?;
    Ok(config)
}

/// Load and validate a configuration file.
pub fn load(path: &Path) -> Result<AppConfig> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read config file {}", path.display()))?;
    from_toml_str(&text).with_context(|| format!("invalid config file {}", path.display()))
}

/// Config file written by write-oriented commands (`model default`, `config init`):
/// the `--config` path when it was supplied explicitly, otherwise
/// `$BITOS_AI_HOME/config.toml`.
#[must_use]
pub fn effective_config_path(cli_config: &Path) -> PathBuf {
    let default_cli = Path::new("configs/default.toml");
    let store_cfg = bitos_ai_store::StorePaths::resolve().config_file();
    if cli_config == store_cfg {
        cli_config.to_path_buf()
    } else if cli_config == default_cli {
        store_cfg
    } else {
        cli_config.to_path_buf()
    }
}

/// Load a configuration file if it exists.
///
/// A missing file is an error when `explicit` is `true` and `Ok(None)` when it
/// is `false`. Existing files that are unreadable or invalid always error.
pub fn load_optional(path: &Path, explicit: bool) -> Result<Option<AppConfig>> {
    match path.try_exists() {
        Ok(true) => load(path).map(Some),
        Ok(false) => {
            if explicit {
                bail!("config file not found: {}", path.display());
            }
            Ok(None)
        }
        Err(err) => {
            Err(err).with_context(|| format!("failed to inspect config file {}", path.display()))
        }
    }
}

impl DeviceConfig {
    fn validate(&self) -> Result<()> {
        ensure_allowed(
            "[device].backend",
            &self.backend,
            &["auto", "cpu", "metal", "cuda", "wgpu", "candle", "burn"],
        )?;
        ensure_allowed("[device].dtype", &self.dtype, &["f32", "bf16", "f16"])?;
        Ok(())
    }
}

impl ModelConfig {
    /// Return custom dimensions when any `[model]` architecture field differs from defaults.
    fn custom_dims_override(&self) -> Option<ModelDimsArg> {
        let defaults = Self::default();
        let differs = self.vocab_size != defaults.vocab_size
            || self.d_model != defaults.d_model
            || self.n_layers != defaults.n_layers
            || self.n_heads != defaults.n_heads
            || self.n_kv_heads != defaults.n_kv_heads
            || self.max_seq_len != defaults.max_seq_len
            || (self.rope_theta - defaults.rope_theta).abs() > f32::EPSILON
            || self.tie_embeddings != defaults.tie_embeddings;
        differs.then_some(ModelDimsArg {
            vocab_size: self.vocab_size,
            d_model: self.d_model,
            n_layers: self.n_layers,
            n_heads: self.n_heads,
            n_kv_heads: self.n_kv_heads,
            max_seq_len: self.max_seq_len,
            rope_theta: self.rope_theta,
            tie_embeddings: self.tie_embeddings,
        })
    }

    fn validate(&self) -> Result<()> {
        ensure_allowed(
            "[model].preset",
            &self.preset,
            &["nano", "small", "base", "large"],
        )?;
        if !self.default_model.is_empty() {
            bitos_ai_store::validate_model_id(&self.default_model)
                .map_err(|err| anyhow::anyhow!("config: [model].default_model: {err}"))?;
        }
        ensure!(
            self.vocab_size > 0,
            "config: [model].vocab_size must be > 0"
        );
        ensure!(self.d_model > 0, "config: [model].d_model must be > 0");
        ensure!(self.n_layers > 0, "config: [model].n_layers must be > 0");
        ensure!(self.n_heads > 0, "config: [model].n_heads must be > 0");
        ensure!(
            self.n_kv_heads > 0,
            "config: [model].n_kv_heads must be > 0"
        );
        ensure!(
            self.max_seq_len > 0,
            "config: [model].max_seq_len must be > 0"
        );
        ensure!(
            self.n_kv_heads <= self.n_heads,
            "config: [model].n_kv_heads must be <= n_heads"
        );
        ensure!(
            self.n_heads.is_multiple_of(self.n_kv_heads),
            "config: [model].n_heads must be a multiple of n_kv_heads"
        );
        ensure!(
            self.d_model.is_multiple_of(self.n_heads),
            "config: [model].d_model must be divisible by n_heads"
        );
        ensure!(
            (self.d_model / self.n_heads).is_multiple_of(2),
            "config: [model] head_dim (d_model / n_heads) must be even for RoPE"
        );
        ensure!(
            self.rope_theta.is_finite() && self.rope_theta > 0.0,
            "config: [model].rope_theta must be finite and > 0"
        );
        Ok(())
    }
}

impl LoraConfig {
    fn validate(&self) -> Result<()> {
        ensure!(self.rank > 0, "config: [lora].rank must be > 0");
        ensure!(
            self.alpha.is_finite() && self.alpha > 0.0,
            "config: [lora].alpha must be finite and > 0"
        );
        ensure!(
            (0.0..1.0).contains(&self.dropout),
            "config: [lora].dropout must be within 0.0..1.0"
        );
        ensure!(
            !self.target_modules.is_empty(),
            "config: [lora].target_modules must not be empty"
        );
        for module in &self.target_modules {
            ensure!(
                matches!(module.as_str(), "q_proj" | "k_proj" | "v_proj" | "o_proj"),
                "config: [lora].target_modules contains unsupported module `{module}` (expected q_proj, k_proj, v_proj, o_proj)"
            );
        }
        Ok(())
    }
}

impl DataConfig {
    fn validate(&self) -> Result<()> {
        ensure_non_empty("[data].train_shards", &self.train_shards)?;
        ensure!(
            (0.0..=1.0).contains(&self.dedup_threshold),
            "config: [data].dedup_threshold must be within 0.0..=1.0"
        );
        Ok(())
    }
}

impl TrainingConfig {
    fn validate(&self) -> Result<()> {
        ensure_allowed("[training].stage", &self.stage, &["pretrain", "sft", "dpo"])?;
        ensure!(
            self.batch_size > 0,
            "config: [training].batch_size must be > 0"
        );
        ensure!(
            self.grad_accum_steps > 0,
            "config: [training].grad_accum_steps must be > 0"
        );
        ensure!(
            self.learning_rate.is_finite() && self.learning_rate >= 0.0,
            "config: [training].learning_rate must be finite and >= 0"
        );
        ensure!(
            self.min_lr.is_finite() && self.min_lr >= 0.0,
            "config: [training].min_lr must be finite and >= 0"
        );
        ensure!(
            self.weight_decay.is_finite() && self.weight_decay >= 0.0,
            "config: [training].weight_decay must be finite and >= 0"
        );
        ensure!(
            self.grad_clip.is_finite() && self.grad_clip > 0.0,
            "config: [training].grad_clip must be finite and > 0"
        );
        ensure_non_empty("[training].checkpoint_dir", &self.checkpoint_dir)?;
        Ok(())
    }
}

impl InferenceConfig {
    fn validate(&self) -> Result<()> {
        ensure_allowed(
            "[inference].quantization",
            &self.quantization,
            &["none", "q8_0", "q4_k"],
        )?;
        ensure!(
            self.temperature.is_finite() && self.temperature >= 0.0,
            "config: [inference].temperature must be finite and >= 0"
        );
        ensure!(self.top_k > 0, "config: [inference].top_k must be > 0");
        ensure!(
            (0.0..=1.0).contains(&self.top_p),
            "config: [inference].top_p must be within 0.0..=1.0"
        );
        ensure!(
            (0.0..1.0).contains(&self.min_p),
            "config: [inference].min_p must be within 0.0..1.0"
        );
        ensure!(
            self.repetition_penalty.is_finite() && self.repetition_penalty > 0.0,
            "config: [inference].repetition_penalty must be finite and > 0"
        );
        ensure!(
            self.max_new_tokens > 0,
            "config: [inference].max_new_tokens must be > 0"
        );
        Ok(())
    }
}

impl NetworkConfig {
    fn validate(&self) -> Result<()> {
        self.server.validate()?;
        self.nostr.validate()?;
        self.p2p.validate()?;
        Ok(())
    }
}

impl ServerConfig {
    fn validate(&self) -> Result<()> {
        ensure_non_empty("[network.server].http_bind", &self.http_bind)?;
        ensure!(
            self.rate_limit_rpm > 0,
            "config: [network.server].rate_limit_rpm must be > 0"
        );
        ensure!(
            self.rate_limit_rpm <= MAX_RATE_LIMIT_RPM,
            "config: [network.server].rate_limit_rpm must be <= {MAX_RATE_LIMIT_RPM}"
        );
        ensure!(
            self.max_concurrent_requests > 0,
            "config: [network.server].max_concurrent_requests must be > 0"
        );
        ensure!(
            self.queue_timeout_secs > 0,
            "config: [network.server].queue_timeout_secs must be > 0"
        );
        ensure!(
            self.max_loaded_models > 0,
            "config: [network.server].max_loaded_models must be > 0"
        );
        for origin in &self.cors_allow_origins {
            let origin = origin.trim();
            ensure!(
                !origin.is_empty()
                    && (origin == "*"
                        || origin.starts_with("http://")
                        || origin.starts_with("https://")),
                "config: [network.server].cors_allow_origins entries must be `*` or start with http:// or https://"
            );
        }
        for origin in &self.dashboard_origins {
            let origin = origin.trim();
            ensure!(
                !origin.is_empty()
                    && (origin == "*"
                        || origin.starts_with("http://")
                        || origin.starts_with("https://")),
                "config: [network.server].dashboard_origins entries must be `*` or start with http:// or https://"
            );
        }
        Ok(())
    }
}

impl NostrConfig {
    fn validate(&self) -> Result<()> {
        for relay in &self.relays {
            ensure!(
                relay.starts_with("ws://") || relay.starts_with("wss://"),
                "config: [network.nostr].relays entries must start with ws:// or wss:// (got `{relay}`)"
            );
        }
        ensure_non_empty("[network.nostr].nsec_env", &self.nsec_env)?;
        for (field, kind) in [
            ("dvm_kind_request", self.dvm_kind_request),
            ("dvm_kind_result", self.dvm_kind_result),
            ("dvm_kind_feedback", self.dvm_kind_feedback),
        ] {
            ensure!(
                kind > 0 && u16::try_from(kind).is_ok(),
                "config: [network.nostr].{field} must be within 1..=65535"
            );
        }
        ensure!(
            self.dvm_kind_request != self.dvm_kind_result
                && self.dvm_kind_request != self.dvm_kind_feedback
                && self.dvm_kind_result != self.dvm_kind_feedback,
            "config: [network.nostr] DVM kinds must be distinct"
        );
        for server in &self.blossom_servers {
            ensure!(
                !server.trim().is_empty(),
                "config: [network.nostr].blossom_servers entries must not be empty"
            );
        }
        ensure!(
            self.reconnect_initial_ms > 0,
            "config: [network.nostr].reconnect_initial_ms must be > 0"
        );
        ensure!(
            self.reconnect_max_ms >= self.reconnect_initial_ms,
            "config: [network.nostr].reconnect_max_ms must be >= reconnect_initial_ms"
        );
        Ok(())
    }
}

impl P2pConfig {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.quic_port > 0,
            "config: [network.p2p].quic_port must be > 0"
        );
        ensure!(
            self.diloco_inner_steps > 0,
            "config: [network.p2p].diloco_inner_steps must be > 0"
        );
        ensure_non_empty(
            "[network.p2p].pipeline_layer_range",
            &self.pipeline_layer_range,
        )?;
        ensure_allowed(
            "[network.p2p].activation_compression",
            &self.activation_compression,
            &["none", "fp16", "int8"],
        )?;
        Ok(())
    }
}

impl WorkerConfig {
    fn validate(&self) -> Result<()> {
        ensure_allowed(
            "[worker].role",
            &self.role,
            &["auto", "inference", "trainer", "draft", "coordinator"],
        )?;
        ensure!(
            (1..=100).contains(&self.max_cpu_percent),
            "config: [worker].max_cpu_percent must be within 1..=100"
        );
        ensure!(
            self.max_ram_mb > 0,
            "config: [worker].max_ram_mb must be > 0"
        );
        ensure!(
            self.max_temp_celsius > 0,
            "config: [worker].max_temp_celsius must be > 0"
        );
        Ok(())
    }
}

fn ensure_allowed(field: &str, value: &str, allowed: &[&str]) -> Result<()> {
    if allowed.contains(&value) {
        Ok(())
    } else {
        bail!(
            "config: {field} must be one of {} (got `{value}`)",
            allowed.join(" | ")
        );
    }
}

fn ensure_non_empty(field: &str, value: &str) -> Result<()> {
    if value.trim().is_empty() {
        bail!("config: {field} must not be empty");
    }
    Ok(())
}

fn is_explicit(matches: &ArgMatches, arg_id: &str) -> bool {
    matches!(
        matches.value_source(arg_id),
        Some(ValueSource::CommandLine | ValueSource::EnvVariable)
    )
}

fn subcommand<'a>(matches: &'a ArgMatches, name: &str) -> Result<&'a ArgMatches> {
    matches
        .subcommand_matches(name)
        .with_context(|| format!("missing `{name}` subcommand matches"))
}

fn parse_train_stage(value: &str) -> Result<TrainStageArg> {
    match value {
        "pretrain" => Ok(TrainStageArg::Pretrain),
        "sft" => Ok(TrainStageArg::Sft),
        "dpo" => Ok(TrainStageArg::Dpo),
        other => bail!("config: [training].stage has invalid value `{other}`"),
    }
}

fn parse_preset(value: &str) -> Result<PresetArg> {
    match value {
        "nano" => Ok(PresetArg::Nano),
        "small" => Ok(PresetArg::Small),
        "base" => Ok(PresetArg::Base),
        "large" => Ok(PresetArg::Large),
        other => bail!("config: [model].preset has invalid value `{other}`"),
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use clap::{CommandFactory, FromArgMatches};

    use super::*;

    const DEFAULT_TOML: &str = include_str!("../../../configs/default.toml");

    fn parse_cli(args: &[&str]) -> (Cli, ArgMatches) {
        let matches = Cli::command().try_get_matches_from(args).unwrap();
        let cli = Cli::from_arg_matches(&matches).unwrap();
        (cli, matches)
    }

    fn temp_config_path() -> (PathBuf, PathBuf) {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "bitos-ai-config-test-{}-{nanos}-{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        (dir, path)
    }

    fn custom_config() -> AppConfig {
        AppConfig {
            training: TrainingConfig {
                stage: "dpo".to_owned(),
                batch_size: 8,
                grad_accum_steps: 2,
                learning_rate: 0.001,
                weight_decay: 0.05,
                grad_clip: 0.5,
                warmup_steps: 12,
                max_steps: 42,
                ..TrainingConfig::default()
            },
            model: ModelConfig {
                preset: "small".to_owned(),
                ..ModelConfig::default()
            },
            lora: LoraConfig {
                enabled: true,
                rank: 8,
                ..LoraConfig::default()
            },
            data: DataConfig {
                languages: vec!["ja".to_owned(), "ko".to_owned()],
                ..DataConfig::default()
            },
            inference: InferenceConfig {
                temperature: 0.2,
                top_k: 12,
                top_p: 0.8,
                min_p: 0.1,
                repetition_penalty: 1.3,
                max_new_tokens: 99,
                ..InferenceConfig::default()
            },
            network: NetworkConfig {
                server: ServerConfig {
                    http_bind: "0.0.0.0:9091".to_owned(),
                    enable_nip98_auth: true,
                    rate_limit_rpm: 120,
                    ..ServerConfig::default()
                },
                nostr: NostrConfig {
                    relays: vec![
                        "wss://relay.example".to_owned(),
                        "wss://relay2.example".to_owned(),
                    ],
                    require_nip44_encryption: false,
                    min_pow_bits: 16,
                    ..NostrConfig::default()
                },
                p2p: P2pConfig::default(),
            },
            worker: WorkerConfig {
                role: "coordinator".to_owned(),
                lan_mdns_discovery: false,
                idle_only: false,
                max_cpu_percent: 35,
                max_ram_mb: 1024,
                max_temp_celsius: 65,
                pause_on_battery: false,
            },
            ..AppConfig::default()
        }
    }

    #[test]
    fn default_toml_parses_and_matches_defaults() {
        let cfg = from_toml_str(DEFAULT_TOML).unwrap();
        assert_eq!(cfg, AppConfig::default());
        assert_eq!(cfg.model.d_model, 256);
        assert_eq!(cfg.network.server.http_bind, "127.0.0.1:8080");
        assert_eq!(cfg.worker.role, "auto");
    }

    #[test]
    fn partial_config_uses_defaults() {
        let cfg = from_toml_str(
            "[model]\nd_model = 128\n[network.server]\nhttp_bind = \"0.0.0.0:9000\"\n",
        )
        .unwrap();
        assert_eq!(cfg.model.d_model, 128);
        assert_eq!(cfg.model.n_layers, 6);
        assert_eq!(cfg.network.server.http_bind, "0.0.0.0:9000");
        assert!(cfg.network.server.enable_ws);
        assert_eq!(cfg.network.server.rate_limit_rpm, 60);
        assert_eq!(cfg.worker.role, "auto");
        assert_eq!(cfg.device.threads, 0);
    }

    #[test]
    fn rejects_unknown_fields() {
        let err = from_toml_str("[device]\nbackend = \"cpu\"\nbogus = 1\n").unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("bogus"), "{msg}");

        let err = from_toml_str("[mystery]\nvalue = 1\n").unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("mystery"), "{msg}");
    }

    #[test]
    fn rejects_invalid_values() {
        let cases = [
            ("[device]\nbackend = \"tpu\"\n", "backend"),
            ("[device]\ndtype = \"i8\"\n", "dtype"),
            ("[model]\npreset = \"xl\"\n", "preset"),
            ("[model]\nvocab_size = 0\n", "vocab_size"),
            ("[model]\nd_model = 255\n", "d_model"),
            ("[model]\nn_heads = 0\n", "n_heads"),
            ("[model]\nn_kv_heads = 16\n", "n_kv_heads"),
            ("[model]\nmax_seq_len = 0\n", "max_seq_len"),
            ("[model]\nrope_theta = 0.0\n", "rope_theta"),
            ("[lora]\nrank = 0\n", "rank"),
            ("[lora]\nalpha = 0.0\n", "alpha"),
            ("[lora]\ndropout = 1.5\n", "dropout"),
            ("[data]\ntrain_shards = \"\"\n", "train_shards"),
            ("[data]\ndedup_threshold = 1.5\n", "dedup_threshold"),
            ("[training]\nstage = \"rlhf\"\n", "stage"),
            ("[training]\nbatch_size = 0\n", "batch_size"),
            ("[training]\ngrad_accum_steps = 0\n", "grad_accum_steps"),
            ("[training]\nlearning_rate = -1.0\n", "learning_rate"),
            ("[training]\ngrad_clip = 0.0\n", "grad_clip"),
            ("[training]\ncheckpoint_dir = \"\"\n", "checkpoint_dir"),
            ("[inference]\nquantization = \"q2_k\"\n", "quantization"),
            ("[inference]\ntemperature = -1.0\n", "temperature"),
            ("[inference]\ntop_k = 0\n", "top_k"),
            ("[inference]\ntop_p = 1.5\n", "top_p"),
            ("[inference]\nmin_p = 1.0\n", "min_p"),
            (
                "[inference]\nrepetition_penalty = 0.0\n",
                "repetition_penalty",
            ),
            ("[inference]\nmax_new_tokens = 0\n", "max_new_tokens"),
            ("[network.server]\nhttp_bind = \"\"\n", "http_bind"),
            ("[network.server]\nrate_limit_rpm = 0\n", "rate_limit_rpm"),
            (
                "[network.server]\nrate_limit_rpm = 1000001\n",
                "rate_limit_rpm",
            ),
            (
                "[network.server]\nmax_concurrent_requests = 0\n",
                "max_concurrent_requests",
            ),
            (
                "[network.nostr]\nrelays = [\"http://relay.example\"]\n",
                "relays",
            ),
            (
                "[network.nostr]\nreconnect_initial_ms = 0\n",
                "reconnect_initial_ms",
            ),
            (
                "[network.nostr]\nreconnect_max_ms = 100\n",
                "reconnect_max_ms",
            ),
            ("[network.p2p]\nquic_port = 0\n", "quic_port"),
            (
                "[network.p2p]\ndiloco_inner_steps = 0\n",
                "diloco_inner_steps",
            ),
            (
                "[network.p2p]\npipeline_layer_range = \"\"\n",
                "pipeline_layer_range",
            ),
            (
                "[network.p2p]\nactivation_compression = \"zstd\"\n",
                "activation_compression",
            ),
            ("[worker]\nrole = \"boss\"\n", "role"),
            ("[worker]\nmax_cpu_percent = 0\n", "max_cpu_percent"),
            ("[worker]\nmax_ram_mb = 0\n", "max_ram_mb"),
            ("[worker]\nmax_temp_celsius = 0\n", "max_temp_celsius"),
        ];
        for (toml, needle) in cases {
            let err = from_toml_str(toml).unwrap_err();
            let msg = format!("{err:#}");
            assert!(
                msg.contains(needle),
                "expected `{needle}` in `{msg}` for `{toml}`"
            );
        }
    }

    #[test]
    fn load_reads_valid_file() {
        let (dir, path) = temp_config_path();
        fs::write(&path, "[device]\nthreads = 4\n").unwrap();
        let cfg = load(&path).unwrap();
        assert_eq!(cfg.device.threads, 4);

        fs::write(&path, "[device]\nbackend = \"nope\"\n").unwrap();
        let err = load(&path).unwrap_err();
        assert!(err.to_string().contains(&path.display().to_string()));
        let msg = format!("{err:#}");
        assert!(msg.contains("backend"), "{msg}");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn load_optional_handles_missing_and_valid_files() {
        let (dir, path) = temp_config_path();
        assert!(load_optional(&path, false).unwrap().is_none());
        let err = load_optional(&path, true).unwrap_err();
        assert!(err.to_string().contains(&path.display().to_string()));

        fs::write(&path, "[worker]\nrole = \"trainer\"\n").unwrap();
        let loaded = load_optional(&path, false).unwrap().unwrap();
        assert_eq!(loaded.worker.role, "trainer");
        assert!(load_optional(&path, true).unwrap().is_some());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn load_optional_rejects_invalid_existing_file() {
        let (dir, path) = temp_config_path();
        fs::write(&path, "[device]\nbackend = \"tpu\"\n").unwrap();
        assert!(load_optional(&path, false).is_err());
        assert!(load_optional(&path, true).is_err());
        assert!(load(&path).is_err());

        fs::write(&path, "this is not toml = [").unwrap();
        assert!(load_optional(&path, false).is_err());
        let err = load(&path).unwrap_err();
        assert!(err.to_string().contains(&path.display().to_string()));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn summary_reports_resolved_runtime_settings() {
        let summary = custom_config().summary();
        assert!(summary.contains("backend=auto"), "{summary}");
        assert!(summary.contains("preset=small"), "{summary}");
        assert!(summary.contains("http_bind=0.0.0.0:9091"), "{summary}");
        assert!(summary.contains("worker_role=coordinator"), "{summary}");
        assert!(!summary.contains("nsec"), "{summary}");

        let default_summary = AppConfig::default().summary();
        assert!(default_summary.contains("preset=nano"), "{default_summary}");
        assert!(
            default_summary.contains("http_bind=127.0.0.1:8080"),
            "{default_summary}"
        );
    }

    #[test]
    fn apply_defaults_fills_train_from_config() {
        let cfg = custom_config();
        let (mut cli, matches) = parse_cli(&["bitos-ai", "train", "--stage", "sft"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Train(args) = &cli.command else {
            panic!("expected train subcommand");
        };
        assert!(matches!(args.stage, TrainStageArg::Sft));
        assert!(matches!(args.preset, PresetArg::Small));
        assert_eq!(args.max_steps, 42);
        assert_eq!(args.lora_rank, Some(8));
        assert!((args.lr - 0.001).abs() < 1e-6, "lr={}", args.lr);
        assert_eq!(args.batch_size, 8);
        assert_eq!(args.grad_accum_steps, 2);
        assert!(
            (args.weight_decay - 0.05).abs() < 1e-6,
            "weight_decay={}",
            args.weight_decay
        );
        assert!(
            (args.grad_clip - 0.5).abs() < 1e-6,
            "grad_clip={}",
            args.grad_clip
        );
        assert_eq!(args.warmup_steps, 12);
    }

    #[test]
    fn apply_defaults_fills_train_training_defaults_from_config() {
        let cfg = AppConfig::default();
        let (mut cli, matches) = parse_cli(&["bitos-ai", "train"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Train(args) = &cli.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(args.batch_size, 16);
        assert_eq!(args.grad_accum_steps, 4);
        assert!((args.weight_decay - 0.01).abs() < 1e-6);
        assert!((args.grad_clip - 1.0).abs() < 1e-6);
        assert_eq!(args.warmup_steps, 200);
    }

    #[test]
    fn apply_defaults_uses_config_train_stage_when_not_explicit() {
        let cfg = custom_config();
        let (mut cli, matches) = parse_cli(&["bitos-ai", "train"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Train(args) = &cli.command else {
            panic!("expected train subcommand");
        };
        assert!(matches!(args.stage, TrainStageArg::Dpo));
        assert!(matches!(args.preset, PresetArg::Small));
        assert_eq!(args.max_steps, 42);
    }

    #[test]
    fn apply_defaults_keeps_explicit_train_flags() {
        let cfg = custom_config();
        let (mut cli, matches) = parse_cli(&[
            "bitos-ai",
            "train",
            "--stage",
            "pretrain",
            "--preset",
            "large",
            "--max-steps",
            "7",
            "--lr",
            "0.5",
            "--lora-rank",
            "4",
            "--batch-size",
            "3",
            "--grad-accum-steps",
            "5",
            "--weight-decay",
            "0.2",
            "--grad-clip",
            "2.5",
            "--warmup-steps",
            "9",
        ]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Train(args) = &cli.command else {
            panic!("expected train subcommand");
        };
        assert!(matches!(args.stage, TrainStageArg::Pretrain));
        assert!(matches!(args.preset, PresetArg::Large));
        assert_eq!(args.max_steps, 7);
        assert_eq!(args.lora_rank, Some(4));
        assert!((args.lr - 0.5).abs() < 1e-6);
        assert_eq!(args.batch_size, 3);
        assert_eq!(args.grad_accum_steps, 5);
        assert!(
            (args.weight_decay - 0.2).abs() < 1e-6,
            "weight_decay={}",
            args.weight_decay
        );
        assert!(
            (args.grad_clip - 2.5).abs() < 1e-6,
            "grad_clip={}",
            args.grad_clip
        );
        assert_eq!(args.warmup_steps, 9);
    }

    #[test]
    fn apply_defaults_skips_lora_rank_when_lora_disabled() {
        let mut cfg = custom_config();
        cfg.lora.enabled = false;
        let (mut cli, matches) = parse_cli(&["bitos-ai", "train"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Train(args) = &cli.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(args.lora_rank, None);
        assert_eq!(args.lora_alpha, None);
    }

    #[test]
    fn apply_defaults_fills_train_lora_alpha_from_config() {
        let mut cfg = custom_config();
        cfg.lora.alpha = 64.0;

        let (mut cli, matches) = parse_cli(&["bitos-ai", "train"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Train(args) = &cli.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(args.lora_rank, Some(8));
        assert!(
            args.lora_alpha
                .is_some_and(|alpha| (alpha - 64.0).abs() < 1e-6),
            "lora_alpha={:?}",
            args.lora_alpha
        );

        let (mut cli, matches) = parse_cli(&["bitos-ai", "train", "--lora-alpha", "12.5"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Train(args) = &cli.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(args.lora_rank, Some(8));
        assert!(
            args.lora_alpha
                .is_some_and(|alpha| (alpha - 12.5).abs() < 1e-6),
            "lora_alpha={:?}",
            args.lora_alpha
        );
    }

    #[test]
    fn apply_defaults_fills_train_diloco_from_config() {
        let mut cfg = custom_config();
        cfg.network.p2p = P2pConfig {
            diloco_inner_steps: 12,
            activation_compression: "int8".to_owned(),
            ..P2pConfig::default()
        };

        let (mut cli, matches) = parse_cli(&["bitos-ai", "train", "--diloco"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Train(args) = &cli.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(args.diloco_inner_steps, Some(12));
        assert_eq!(args.diloco_codec, ActivationCodecArg::Int8);

        // Config DiLoCo defaults are only applied when `--diloco` is active.
        let (mut cli, matches) = parse_cli(&["bitos-ai", "train"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Train(args) = &cli.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(args.diloco_inner_steps, None);
        assert_eq!(args.diloco_codec, ActivationCodecArg::F16);

        // Explicit flags win over config.
        let (mut cli, matches) = parse_cli(&[
            "bitos-ai",
            "train",
            "--diloco",
            "--diloco-inner-steps",
            "5",
            "--diloco-codec",
            "f32",
        ]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Train(args) = &cli.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(args.diloco_inner_steps, Some(5));
        assert_eq!(args.diloco_codec, ActivationCodecArg::F32);

        // Explicit inner steps without `--diloco` remain set so validation rejects them.
        let (mut cli, matches) = parse_cli(&["bitos-ai", "train", "--diloco-inner-steps", "5"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Train(args) = &cli.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(args.diloco_inner_steps, Some(5));
        assert_eq!(args.diloco_codec, ActivationCodecArg::F16);

        cfg.network.p2p.activation_compression = "none".to_owned();
        let (mut cli, matches) = parse_cli(&["bitos-ai", "train", "--diloco"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Train(args) = &cli.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(args.diloco_codec, ActivationCodecArg::F32);
    }

    #[test]
    fn apply_defaults_fills_data_prepare_lang() {
        let cfg = custom_config();
        let (mut cli, matches) = parse_cli(&[
            "bitos-ai", "data", "prepare", "--input", "in.txt", "--output", "out",
        ]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Data {
            action: DataAction::Prepare { lang, .. },
        } = &cli.command
        else {
            panic!("expected data prepare subcommand");
        };
        assert_eq!(lang, "ja,ko");

        let (mut cli, matches) = parse_cli(&[
            "bitos-ai", "data", "prepare", "--input", "in.txt", "--output", "out", "--lang", "fr",
        ]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Data {
            action: DataAction::Prepare { lang, .. },
        } = &cli.command
        else {
            panic!("expected data prepare subcommand");
        };
        assert_eq!(lang, "fr");
    }

    #[test]
    fn apply_defaults_fills_chat_from_config() {
        let cfg = custom_config();
        let (mut cli, matches) = parse_cli(&["bitos-ai", "chat"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Chat(args) = &cli.command else {
            panic!("expected chat subcommand");
        };
        assert!((args.temp - 0.2).abs() < 1e-6);
        assert!((args.top_p - 0.8).abs() < 1e-6);
        assert_eq!(args.top_k, 12);
        assert!((args.min_p - 0.1).abs() < 1e-6);
        assert!((args.repetition_penalty - 1.3).abs() < 1e-6);
        assert_eq!(args.max_tokens, 99);
        assert_eq!(
            args.relays.as_deref(),
            Some("wss://relay.example,wss://relay2.example")
        );
        assert_eq!(args.draft_model, None);
        assert_eq!(args.draft_k, 4);
    }

    #[test]
    fn apply_defaults_fills_chat_speculative_draft_model_from_config() {
        let cfg = from_toml_str("[inference]\nspeculative_draft_model = \" draft.safetensors \"\n")
            .unwrap();
        let (mut cli, matches) = parse_cli(&["bitos-ai", "chat"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Chat(args) = &cli.command else {
            panic!("expected chat subcommand");
        };
        assert_eq!(args.draft_model, Some(PathBuf::from("draft.safetensors")));
        assert_eq!(args.draft_k, 4);

        let (mut cli, matches) = parse_cli(&[
            "bitos-ai",
            "chat",
            "--draft-model",
            "other.safetensors",
            "--draft-k",
            "6",
        ]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Chat(args) = &cli.command else {
            panic!("expected chat subcommand");
        };
        assert_eq!(args.draft_model, Some(PathBuf::from("other.safetensors")));
        assert_eq!(args.draft_k, 6);

        let empty = AppConfig::default();
        let (mut cli, matches) = parse_cli(&["bitos-ai", "chat"]);
        empty.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Chat(args) = &cli.command else {
            panic!("expected chat subcommand");
        };
        assert_eq!(args.draft_model, None);
    }

    #[test]
    fn apply_defaults_keeps_explicit_chat_flags() {
        let cfg = custom_config();
        let (mut cli, matches) = parse_cli(&[
            "bitos-ai",
            "chat",
            "--temp",
            "1.25",
            "--top-p",
            "0.5",
            "--top-k",
            "7",
            "--min-p",
            "0.25",
            "--repetition-penalty",
            "1.4",
            "--max-tokens",
            "12",
            "--relays",
            "wss://cli.example",
        ]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Chat(args) = &cli.command else {
            panic!("expected chat subcommand");
        };
        assert!((args.temp - 1.25).abs() < 1e-6);
        assert!((args.top_p - 0.5).abs() < 1e-6);
        assert_eq!(args.top_k, 7);
        assert!((args.min_p - 0.25).abs() < 1e-6);
        assert!((args.repetition_penalty - 1.4).abs() < 1e-6);
        assert_eq!(args.max_tokens, 12);
        assert_eq!(args.relays.as_deref(), Some("wss://cli.example"));
    }

    #[test]
    fn apply_defaults_leaves_relays_none_when_config_relays_empty() {
        let mut cfg = custom_config();
        cfg.network.nostr.relays.clear();
        let (mut cli, matches) = parse_cli(&["bitos-ai", "chat"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Chat(args) = &cli.command else {
            panic!("expected chat subcommand");
        };
        assert_eq!(args.relays, None);
    }

    #[test]
    fn apply_defaults_fills_serve_from_config() {
        let cfg = custom_config();
        let (mut cli, matches) = parse_cli(&["bitos-ai", "serve"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Serve(args) = &cli.command else {
            panic!("expected serve subcommand");
        };
        assert_eq!(args.bind, "0.0.0.0:9091");
        assert!(args.nip98_auth);
        assert_eq!(args.rate_limit_rpm, Some(120));
        assert_eq!(args.request_timeout_secs, 120);
        assert_eq!(args.max_concurrent_requests, Some(16));
        assert!(args.enable_ws);
        assert_eq!(args.draft_model, None);
        assert_eq!(args.draft_k, 4);
    }

    #[test]
    fn apply_defaults_fills_serve_enable_ws_from_config() {
        let mut cfg = AppConfig::default();
        cfg.network.server.enable_ws = false;
        let (mut cli, matches) = parse_cli(&["bitos-ai", "serve"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Serve(args) = &cli.command else {
            panic!("expected serve subcommand");
        };
        assert!(!args.enable_ws);

        let (mut cli, matches) = parse_cli(&["bitos-ai", "serve", "--enable-ws", "true"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Serve(args) = &cli.command else {
            panic!("expected serve subcommand");
        };
        assert!(args.enable_ws, "explicit --enable-ws must override config");
    }

    #[test]
    fn apply_defaults_fills_serve_speculative_draft_model_from_config() {
        let cfg =
            from_toml_str("[inference]\nspeculative_draft_model = \" draft.btq \"\n").unwrap();
        let (mut cli, matches) = parse_cli(&["bitos-ai", "serve"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Serve(args) = &cli.command else {
            panic!("expected serve subcommand");
        };
        assert_eq!(args.draft_model, Some(PathBuf::from("draft.btq")));
        assert_eq!(args.draft_k, 4);

        let (mut cli, matches) = parse_cli(&[
            "bitos-ai",
            "serve",
            "--draft-model",
            "other.btq",
            "--draft-k",
            "6",
        ]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Serve(args) = &cli.command else {
            panic!("expected serve subcommand");
        };
        assert_eq!(args.draft_model, Some(PathBuf::from("other.btq")));
        assert_eq!(args.draft_k, 6);

        let empty = AppConfig::default();
        let (mut cli, matches) = parse_cli(&["bitos-ai", "serve"]);
        empty.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Serve(args) = &cli.command else {
            panic!("expected serve subcommand");
        };
        assert_eq!(args.draft_model, None);
    }

    #[test]
    fn apply_defaults_keeps_explicit_serve_flags() {
        let cfg = custom_config();
        let (mut cli, matches) = parse_cli(&[
            "bitos-ai",
            "serve",
            "--bind",
            "127.0.0.1:9999",
            "--rate-limit-rpm",
            "5",
            "--request-timeout-secs",
            "30",
            "--max-concurrent-requests",
            "0",
        ]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Serve(args) = &cli.command else {
            panic!("expected serve subcommand");
        };
        assert_eq!(args.bind, "127.0.0.1:9999");
        assert_eq!(args.rate_limit_rpm, Some(5));
        assert_eq!(args.request_timeout_secs, 30);
        assert_eq!(args.max_concurrent_requests, Some(0));

        let mut disabled_cfg = custom_config();
        disabled_cfg.network.server.enable_nip98_auth = false;
        let (mut cli, matches) = parse_cli(&["bitos-ai", "serve", "--nip98-auth"]);
        disabled_cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Serve(args) = &cli.command else {
            panic!("expected serve subcommand");
        };
        assert!(args.nip98_auth);

        let (mut cli, matches) = parse_cli(&["bitos-ai", "serve", "--enable-ws", "false"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Serve(args) = &cli.command else {
            panic!("expected serve subcommand");
        };
        assert!(!args.enable_ws, "explicit --enable-ws must win over config");
    }

    #[test]
    fn raw_cli_defaults_remain_untouched_without_config() {
        let (cli, _matches) = parse_cli(&["bitos-ai", "serve"]);
        let Commands::Serve(args) = &cli.command else {
            panic!("expected serve subcommand");
        };
        assert_eq!(args.rate_limit_rpm, None);
        assert_eq!(args.max_concurrent_requests, None);
        assert!(!args.nip98_auth);
        assert!(args.enable_ws);
        assert_eq!(args.bind, "127.0.0.1:8080");
    }

    #[test]
    fn apply_defaults_fills_nostr_dvm_from_config() {
        let cfg = custom_config();
        let (mut cli, matches) = parse_cli(&[
            "bitos-ai",
            "nostr",
            "dvm",
            "--relays",
            "wss://relay.example",
        ]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Nostr {
            action:
                NostrAction::Dvm {
                    require_nip44,
                    pow_bits,
                    ..
                },
        } = &cli.command
        else {
            panic!("expected nostr dvm subcommand");
        };
        assert!(!*require_nip44);
        assert_eq!(*pow_bits, 16);
    }

    #[test]
    fn apply_defaults_keeps_explicit_nostr_dvm_flags() {
        let cfg = custom_config();
        let (mut cli, matches) = parse_cli(&[
            "bitos-ai",
            "nostr",
            "dvm",
            "--relays",
            "wss://relay.example",
            "--require-nip44",
            "--pow-bits",
            "4",
        ]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Nostr {
            action:
                NostrAction::Dvm {
                    require_nip44,
                    pow_bits,
                    ..
                },
        } = &cli.command
        else {
            panic!("expected nostr dvm subcommand");
        };
        assert!(*require_nip44);
        assert_eq!(*pow_bits, 4);
    }

    #[test]
    fn apply_defaults_fills_worker_limits_from_config() {
        let cfg = custom_config();
        let (mut cli, matches) = parse_cli(&["bitos-ai", "worker", "--role", "trainer"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Worker(args) = &cli.command else {
            panic!("expected worker subcommand");
        };
        assert_eq!(args.role, "trainer");
        assert!(!args.lan_mdns);
        assert!(!args.idle_only);
        assert_eq!(args.max_cpu, 35);
        assert_eq!(args.max_ram, 1024);
        assert_eq!(args.max_temp, 65);
        assert!(!args.pause_on_battery);
        assert_eq!(
            args.relays.as_deref(),
            Some("wss://relay.example,wss://relay2.example")
        );
        assert!(!args.p2p_quic);
        assert!(args.p2p_bind.is_none());
        assert_eq!(args.p2p_bootstrap, Vec::<String>::new());
    }

    #[test]
    fn apply_defaults_fills_worker_p2p_from_config() {
        let mut cfg = custom_config();
        cfg.network.p2p = P2pConfig {
            enabled: true,
            quic_port: 9443,
            bootstrap_peers: vec![
                "bitos-p2p://bootstrap-a?direct=10.0.0.1:9001".to_owned(),
                "bitos-p2p://bootstrap-b?direct=10.0.0.2:9001".to_owned(),
            ],
            ..P2pConfig::default()
        };

        let (mut cli, matches) = parse_cli(&["bitos-ai", "worker"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Worker(args) = &cli.command else {
            panic!("expected worker subcommand");
        };
        assert!(args.p2p_quic);
        assert_eq!(args.p2p_bind.as_deref(), Some("0.0.0.0:9443"));
        assert_eq!(args.p2p_bootstrap, cfg.network.p2p.bootstrap_peers);
        assert_eq!(args.p2p_cert, Vec::<std::path::PathBuf>::new());
        assert!(args.p2p_key.is_none());
        assert_eq!(args.p2p_ca, Vec::<std::path::PathBuf>::new());
        assert_eq!(args.p2p_server_name, "localhost");
    }

    #[test]
    fn apply_defaults_keeps_explicit_worker_p2p_flags() {
        let mut cfg = custom_config();
        cfg.network.p2p = P2pConfig {
            enabled: true,
            quic_port: 9443,
            bootstrap_peers: vec!["bitos-p2p://config?direct=10.0.0.1:9001".to_owned()],
            ..P2pConfig::default()
        };

        let (mut cli, matches) = parse_cli(&[
            "bitos-ai",
            "worker",
            "--p2p-bind",
            "127.0.0.1:0",
            "--p2p-bootstrap",
            "bitos-p2p://cli?direct=127.0.0.1:1234",
        ]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Worker(args) = &cli.command else {
            panic!("expected worker subcommand");
        };
        assert!(args.p2p_quic);
        assert_eq!(args.p2p_bind.as_deref(), Some("127.0.0.1:0"));
        assert_eq!(
            args.p2p_bootstrap,
            vec!["bitos-p2p://cli?direct=127.0.0.1:1234".to_owned()]
        );
    }

    #[test]
    fn apply_defaults_leaves_worker_p2p_disabled_by_default() {
        let cfg = custom_config();
        let (mut cli, matches) = parse_cli(&["bitos-ai", "worker"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Worker(args) = &cli.command else {
            panic!("expected worker subcommand");
        };
        assert!(!args.p2p_quic);
        assert!(args.p2p_bind.is_none());
        assert_eq!(args.p2p_bootstrap, Vec::<String>::new());
    }

    #[test]
    fn apply_defaults_uses_config_worker_role_when_not_explicit() {
        let cfg = custom_config();
        let (mut cli, matches) = parse_cli(&["bitos-ai", "worker"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Worker(args) = &cli.command else {
            panic!("expected worker subcommand");
        };
        assert_eq!(args.role, "coordinator");
    }

    #[test]
    fn apply_defaults_worker_explicit_flags_win() {
        let cfg = custom_config();
        let (mut cli, matches) = parse_cli(&[
            "bitos-ai",
            "worker",
            "--role",
            "trainer",
            "--lan-mdns",
            "--idle-only",
            "--max-cpu",
            "90",
            "--max-ram",
            "4096",
            "--max-temp",
            "80",
            "--pause-on-battery",
            "--relays",
            "wss://cli.example",
        ]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Worker(args) = &cli.command else {
            panic!("expected worker subcommand");
        };
        assert_eq!(args.role, "trainer");
        assert!(args.lan_mdns);
        assert!(args.idle_only);
        assert_eq!(args.max_cpu, 90);
        assert_eq!(args.max_ram, 4096);
        assert_eq!(args.max_temp, 80);
        assert!(args.pause_on_battery);
        assert_eq!(args.relays.as_deref(), Some("wss://cli.example"));
    }

    #[test]
    fn apply_defaults_fills_agent_from_config() {
        let cfg = custom_config();
        let (mut cli, matches) = parse_cli(&["bitos-ai", "agent"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Agent(args) = &cli.command else {
            panic!("expected agent subcommand");
        };
        assert_eq!(args.max_tokens, 99);
        assert_eq!(args.top_k, 12);
        assert!((args.min_p - 0.1).abs() < 1e-6);
        assert!((args.repetition_penalty - 1.3).abs() < 1e-6);
        assert_eq!(
            args.relays.as_deref(),
            Some("wss://relay.example,wss://relay2.example")
        );
    }

    #[test]
    fn apply_defaults_keeps_explicit_agent_flags() {
        let cfg = custom_config();
        let (mut cli, matches) = parse_cli(&[
            "bitos-ai",
            "agent",
            "--top-k",
            "7",
            "--min-p",
            "0.25",
            "--repetition-penalty",
            "1.4",
            "--max-tokens",
            "42",
            "--relays",
            "wss://cli.example",
        ]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Agent(args) = &cli.command else {
            panic!("expected agent subcommand");
        };
        assert_eq!(args.top_k, 7);
        assert!((args.min_p - 0.25).abs() < 1e-6);
        assert!((args.repetition_penalty - 1.4).abs() < 1e-6);
        assert_eq!(args.max_tokens, 42);
        assert_eq!(args.relays.as_deref(), Some("wss://cli.example"));
    }

    #[test]
    fn rejects_invalid_dvm_kinds_lora_targets_and_empty_network_values() {
        let cases = [
            (
                "[network.nostr]\ndvm_kind_request = 5050\ndvm_kind_result = 5050\n",
                "distinct",
            ),
            (
                "[network.nostr]\ndvm_kind_request = 0\n",
                "dvm_kind_request",
            ),
            ("[network.nostr]\nnsec_env = \"   \"\n", "nsec_env"),
            (
                "[network.nostr]\nblossom_servers = [\"\"]\n",
                "blossom_servers",
            ),
            (
                "[lora]\ntarget_modules = [\"gate_proj\"]\n",
                "target_modules",
            ),
            ("[lora]\ntarget_modules = []\n", "target_modules"),
            ("[lora]\ndropout = 1.0\n", "dropout"),
            (
                "[model]\nn_heads = 6\nn_kv_heads = 4\nd_model = 24\n",
                "n_kv_heads",
            ),
        ];
        for (toml, needle) in cases {
            let err = from_toml_str(toml).unwrap_err();
            let msg = format!("{err:#}");
            assert!(
                msg.contains(needle),
                "expected `{needle}` in `{msg}` for `{toml}`"
            );
        }
    }

    #[test]
    fn apply_defaults_fills_train_checkpoint_eval_lora_and_dtype_from_config() {
        let cfg = from_toml_str(
            "[device]\ndtype = \"bf16\"\n[training]\nmin_lr = 0.0002\nsave_every_steps = 7\neval_every_steps = 3\ncheckpoint_dir = \"ckpts\"\n[lora]\nenabled = true\nrank = 4\nalpha = 8.0\ndropout = 0.1\ntarget_modules = [\"q_proj\", \"v_proj\"]\n",
        )
        .unwrap();
        let (mut cli, matches) = parse_cli(&["bitos-ai", "train"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Train(args) = &cli.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(args.lora_rank, Some(4));
        assert!((args.lora_dropout.unwrap() - 0.1).abs() < 1e-6);
        assert_eq!(args.lora_target_modules.as_deref(), Some("q_proj,v_proj"));
        assert!((args.min_lr.unwrap() - 0.0002).abs() < 1e-8);
        assert_eq!(args.save_every_steps, Some(7));
        assert_eq!(args.eval_every_steps, Some(3));
        assert_eq!(args.checkpoint_dir, Some(PathBuf::from("ckpts")));
        assert_eq!(args.dtype, Some(DtypeArg::Bf16));

        let (mut explicit, matches) = parse_cli(&[
            "bitos-ai",
            "train",
            "--lora-rank",
            "4",
            "--min-lr",
            "0.0005",
            "--save-every-steps",
            "0",
            "--dtype",
            "f16",
            "--lora-dropout",
            "0.0",
            "--lora-target-modules",
            "k_proj",
        ]);
        cfg.apply_defaults(&mut explicit, &matches).unwrap();
        let Commands::Train(args) = &explicit.command else {
            panic!("expected train subcommand");
        };
        assert!((args.min_lr.unwrap() - 0.0005).abs() < 1e-8);
        assert_eq!(args.save_every_steps, Some(0));
        assert_eq!(args.dtype, Some(DtypeArg::F16));
        assert_eq!(args.lora_dropout, Some(0.0));
        assert_eq!(args.lora_target_modules.as_deref(), Some("k_proj"));
        assert_eq!(args.eval_every_steps, Some(3));
    }

    #[test]
    fn seed_tier_configs_validate_and_match_target_parameter_scales() {
        fn resolve(toml: &str) -> bitos_ai_model::ModelConfig {
            let cfg = from_toml_str(toml).unwrap();
            let m = &cfg.model;
            let ffn_dim = bitos_ai_model::default_swiglu_hidden_dim(m.d_model, 256);
            let model_cfg = bitos_ai_model::ModelConfig {
                vocab_size: m.vocab_size,
                d_model: m.d_model,
                n_layers: m.n_layers,
                n_heads: m.n_heads,
                n_kv_heads: m.n_kv_heads,
                ffn_dim,
                max_seq_len: m.max_seq_len,
                rope_theta: m.rope_theta,
                rms_norm_eps: 1e-5,
                tie_embeddings: m.tie_embeddings,
            };
            model_cfg.validate().unwrap();
            model_cfg
        }

        let mini = resolve(include_str!("../../../configs/bitos-seed-mini.toml"));
        let small = resolve(include_str!("../../../configs/bitos-seed-small.toml"));
        let base = resolve(include_str!("../../../configs/bitos-seed-base.toml"));

        assert_eq!(mini.estimated_param_count(), 30_075_200);
        assert_eq!(small.estimated_param_count(), 50_055_552);
        assert_eq!(base.estimated_param_count(), 125_264_640);

        assert!((29_000_000..=31_000_000).contains(&mini.estimated_param_count()));
        assert!((49_000_000..=51_000_000).contains(&small.estimated_param_count()));
        assert!((124_000_000..=126_000_000).contains(&base.estimated_param_count()));

        assert_eq!(mini.vocab_size, 32_000);
        assert_eq!(mini.d_model, 320);
        assert_eq!(mini.ffn_dim, 1_024);
        assert_eq!(mini.max_seq_len, 512);
        assert_eq!(small.d_model, 384);
        assert_eq!(small.n_layers, 24);
        assert_eq!(small.ffn_dim, 1_024);
        assert_eq!(base.d_model, 768);
        assert_eq!(base.ffn_dim, 2_048);
        assert!(mini.tie_embeddings && small.tie_embeddings && base.tie_embeddings);
    }

    #[test]
    fn apply_defaults_uses_custom_model_dims_unless_cli_preset_is_explicit() {
        let cfg = from_toml_str(
            "[model]\npreset = \"small\"\nvocab_size = 1000\nd_model = 128\nn_layers = 2\nn_heads = 4\nn_kv_heads = 2\nmax_seq_len = 128\nrope_theta = 20000.0\ntie_embeddings = false\n",
        )
        .unwrap();
        let (mut cli, matches) = parse_cli(&["bitos-ai", "train"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Train(args) = &cli.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(args.preset, PresetArg::Small);
        let dims = args.model_dims.clone().expect("custom model dims");
        assert_eq!(dims.vocab_size, 1000);
        assert_eq!(dims.d_model, 128);
        assert_eq!(dims.n_heads, 4);
        assert_eq!(dims.n_kv_heads, 2);
        assert!(!dims.tie_embeddings);
        assert!((dims.rope_theta - 20000.0).abs() < 1e-3);

        let (mut explicit, matches) = parse_cli(&["bitos-ai", "train", "--preset", "base"]);
        cfg.apply_defaults(&mut explicit, &matches).unwrap();
        let Commands::Train(args) = &explicit.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(args.preset, PresetArg::Base);
        assert!(args.model_dims.is_none());

        let defaults = from_toml_str(DEFAULT_TOML).unwrap();
        let (mut cli, matches) = parse_cli(&["bitos-ai", "train"]);
        defaults.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Train(args) = &cli.command else {
            panic!("expected train subcommand");
        };
        assert!(args.model_dims.is_none());
        assert_eq!(args.dtype, Some(DtypeArg::F32));
    }

    #[test]
    fn apply_defaults_fills_network_defaults_for_hub_lora_nostr_data_and_worker() {
        let cfg = from_toml_str(
            "[data]\ndedup_threshold = 0.7\n[network.nostr]\nrelays = [\"wss://a.example\", \"wss://b.example\"]\nblossom_servers = [\"https://blossom.example\"]\nrequire_nip44_encryption = false\nmin_pow_bits = 8\ndvm_kind_request = 5100\ndvm_kind_result = 6100\ndvm_kind_feedback = 7100\n[network.p2p]\npipeline_layer_range = \"2\"\n",
        )
        .unwrap();

        let (mut cli, matches) = parse_cli(&["bitos-ai", "hub", "search", "--id", "model"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Hub {
            action: HubAction::Search(args),
        } = &cli.command
        else {
            panic!("expected hub search");
        };
        assert_eq!(args.relays, "wss://a.example,wss://b.example");

        let (mut cli, matches) = parse_cli(&["bitos-ai", "lora", "list"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Lora {
            action: LoraAction::List(args),
        } = &cli.command
        else {
            panic!("expected lora list");
        };
        assert_eq!(args.relays, "wss://a.example,wss://b.example");
        assert_eq!(args.blossom.as_deref(), Some("https://blossom.example"));

        let (mut cli, matches) =
            parse_cli(&["bitos-ai", "nostr", "dvm", "--model", "m.safetensors"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Nostr {
            action:
                NostrAction::Dvm {
                    relays,
                    require_nip44,
                    pow_bits,
                    kind_request,
                    kind_result,
                    kind_feedback,
                    reconnect_initial_ms,
                    reconnect_max_ms,
                    ..
                },
        } = &cli.command
        else {
            panic!("expected nostr dvm");
        };
        assert_eq!(relays, "wss://a.example,wss://b.example");
        assert!(!*require_nip44);
        assert_eq!(*pow_bits, 8);
        assert_eq!(*kind_request, Some(5100));
        assert_eq!(*kind_result, Some(6100));
        assert_eq!(*kind_feedback, Some(7100));
        assert_eq!(*reconnect_initial_ms, Some(500));
        assert_eq!(*reconnect_max_ms, Some(30_000));

        let (mut cli, matches) =
            parse_cli(&["bitos-ai", "data", "nostr-sync", "--output", "out.bin"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Data {
            action: DataAction::NostrSync { relays, .. },
        } = &cli.command
        else {
            panic!("expected data nostr-sync");
        };
        assert_eq!(relays, "wss://a.example,wss://b.example");

        let (mut cli, matches) = parse_cli(&[
            "bitos-ai", "data", "prepare", "--input", "in", "--output", "out",
        ]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Data {
            action: DataAction::Prepare { dedup, .. },
        } = &cli.command
        else {
            panic!("expected data prepare");
        };
        assert_eq!(dedup, "minhash:0.7");

        let (mut cli, matches) = parse_cli(&["bitos-ai", "worker"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Worker(args) = &cli.command else {
            panic!("expected worker");
        };
        assert_eq!(args.layers, "2");
        assert_eq!(args.reconnect_initial_ms, Some(500));
        assert_eq!(args.reconnect_max_ms, Some(30_000));
    }

    #[test]
    fn apply_defaults_scopes_lora_merge_network_defaults_to_swarm_mode() {
        let cfg = from_toml_str(
            "[network.nostr]\nrelays = [\"wss://a.example\", \"wss://b.example\"]\nblossom_servers = [\"https://blossom.example\"]\n",
        )
        .unwrap();

        let (mut cli, matches) = parse_cli(&[
            "bitos-ai",
            "lora",
            "merge",
            "--output",
            "merged.safetensors",
        ]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Lora {
            action: LoraAction::Merge(args),
        } = &cli.command
        else {
            panic!("expected lora merge");
        };
        assert_eq!(
            args.relays.as_deref(),
            Some("wss://a.example,wss://b.example")
        );
        assert_eq!(args.blossom.as_deref(), Some("https://blossom.example"));

        let (mut cli, matches) = parse_cli(&[
            "bitos-ai",
            "lora",
            "merge",
            "--input",
            "a.btla",
            "--output",
            "merged.safetensors",
        ]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Lora {
            action: LoraAction::Merge(args),
        } = &cli.command
        else {
            panic!("expected lora merge with local inputs");
        };
        assert_eq!(args.input.len(), 1);
        assert!(args.relays.is_none());
        assert!(args.blossom.is_none());
    }

    #[test]
    fn apply_defaults_leaves_configless_commands_untouched() {
        let cfg = custom_config();
        for args in [
            vec!["bitos-ai", "info"],
            vec!["bitos-ai", "tokenizer", "train", "--input", "corpus.txt"],
            vec!["bitos-ai", "eval", "--model", "model.safetensors"],
            vec![
                "bitos-ai",
                "quantize",
                "--input",
                "model.safetensors",
                "--output",
                "model.btq",
            ],
            vec![
                "bitos-ai",
                "data",
                "nostr-sync",
                "--relays",
                "wss://relay.example",
                "--output",
                "out.bin",
            ],
        ] {
            let (mut cli, matches) = parse_cli(&args);
            cfg.apply_defaults(&mut cli, &matches).unwrap();
        }
    }

    #[test]
    fn apply_defaults_fills_embed_default_model_and_keeps_explicit_flags() {
        let mut cfg = custom_config();
        cfg.model.default_model = "embed-default".to_owned();

        let (mut cli, matches) = parse_cli(&["bitos-ai", "embed", "--input", "hello"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Embed(args) = &cli.command else {
            panic!("expected embed subcommand");
        };
        assert_eq!(args.model, Some(PathBuf::from("embed-default")));
        assert_eq!(args.pooling, crate::cli::EmbedPoolingArg::Mean);
        assert!(args.normalize);

        let (mut cli, matches) = parse_cli(&[
            "bitos-ai",
            "embed",
            "--input",
            "hello",
            "--model",
            "explicit-model",
            "--pooling",
            "last_token",
            "--no-normalize",
        ]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Embed(args) = &cli.command else {
            panic!("expected embed subcommand");
        };
        assert_eq!(args.model, Some(PathBuf::from("explicit-model")));
        assert_eq!(args.pooling, crate::cli::EmbedPoolingArg::LastToken);
        assert!(!args.effective_normalize());
    }

    #[test]
    fn apply_defaults_fills_sidecar_network_defaults_and_respects_explicit_flags() {
        let mut cfg = custom_config();
        cfg.network.nostr.blossom_servers = vec!["https://blossom.example".to_owned()];
        cfg.network.nostr.nsec_env = "CONFIG_NOSTR_NSEC".to_owned();

        let (mut cli, matches) = parse_cli(&["bitos-ai", "worker", "sidecar", "ocr"]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Worker(args) = &cli.command else {
            panic!("expected worker subcommand");
        };
        let Some(WorkerAction::Sidecar(sidecar)) = &args.action else {
            panic!("expected sidecar action");
        };
        assert_eq!(
            sidecar.relays,
            vec![
                "wss://relay.example".to_owned(),
                "wss://relay2.example".to_owned()
            ]
        );
        assert_eq!(sidecar.blossom.as_deref(), Some("https://blossom.example"));
        assert_eq!(sidecar.nsec_env, "CONFIG_NOSTR_NSEC");

        let (mut cli, matches) = parse_cli(&[
            "bitos-ai",
            "worker",
            "sidecar",
            "scrape",
            "--relay",
            "ws://127.0.0.1:8080",
            "--blossom",
            "http://127.0.0.1:3000",
            "--nsec-env",
            "CLI_NSEC",
        ]);
        cfg.apply_defaults(&mut cli, &matches).unwrap();
        let Commands::Worker(args) = &cli.command else {
            panic!("expected worker subcommand");
        };
        let Some(WorkerAction::Sidecar(sidecar)) = &args.action else {
            panic!("expected sidecar action");
        };
        assert_eq!(sidecar.relays, vec!["ws://127.0.0.1:8080".to_owned()]);
        assert_eq!(sidecar.blossom.as_deref(), Some("http://127.0.0.1:3000"));
        assert_eq!(sidecar.nsec_env, "CLI_NSEC");
    }
}
