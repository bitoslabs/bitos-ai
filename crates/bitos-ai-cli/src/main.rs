//! `bitos-ai` CLI binary composition root (T-08.4).

mod chat;
mod cli;

use anyhow::{Context, Result};
use bitos_ai_backend::{Backend, CpuBackend};
use bitos_ai_core::{DType, Shape};
use bitos_ai_model::ModelConfig;
use bitos_ai_tokenizer::{BpeTrainer, BpeTrainerConfig, Tokenizer};
use clap::Parser;

use crate::cli::{Cli, Commands, DataAction, NostrAction, TokenizerAction};

fn init_tracing() {
    use tracing_subscriber::EnvFilter;

    let filter = EnvFilter::try_from_env("BITOS_AI_LOG")
        .or_else(|_| EnvFilter::try_from_default_env())
        .unwrap_or_else(|_| EnvFilter::new("warn"));

    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .try_init();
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
    if cfg!(feature = "lan-mdns") {
        feats.push("lan-mdns");
    }
    if cfg!(feature = "idle-guard") {
        feats.push("idle-guard");
    }
    feats
}

fn run_info(config_path: &std::path::Path) -> Result<()> {
    let backend = CpuBackend::new();
    let nano = ModelConfig::nano();
    nano.validate().context("default model preset is invalid")?;
    let sample = backend
        .allocate(&Shape::from([1, nano.d_model]), DType::F32)
        .context("CPU sample tensor allocation failed")?;
    backend
        .synchronize()
        .context("CPU backend synchronization failed")?;

    println!(
        "BitOS Intelligence (bitos-ai) v{}",
        env!("CARGO_PKG_VERSION")
    );
    println!("Config path:      {}", config_path.display());
    println!(
        "Backend:          {} ({})",
        backend.name(),
        backend.device()
    );
    println!("Enabled features: {}", enabled_features().join(", "));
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
fn run_serve(args: &cli::ServeArgs) -> Result<()> {
    use std::sync::Arc;

    use bitos_ai_api::{AppState, InferenceService, LocalInferenceService};
    use bitos_ai_model::TransformerLM;
    use bitos_ai_tokenizer::ByteLevelTokenizer;

    let tok = Arc::new(ByteLevelTokenizer::new());
    let cfg = ModelConfig {
        vocab_size: tok.vocab_size(),
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        ffn_dim: 128,
        max_seq_len: 256,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-5,
        tie_embeddings: true,
    };
    let model =
        Arc::new(TransformerLM::new(cfg, 42).context("failed to initialize TransformerLM")?);
    let model_label = args
        .model
        .as_ref()
        .map_or_else(|| "bitos-nano-demo".to_owned(), |p| p.display().to_string());
    let svc: Arc<dyn InferenceService> =
        Arc::new(LocalInferenceService::new(model_label, model, tok));

    println!(
        "Starting BitOS Intelligence OpenAI API server on http://{}",
        args.bind
    );
    let rt = tokio::runtime::Runtime::new().context("failed to start tokio runtime")?;
    rt.block_on(bitos_ai_api::serve(&args.bind, AppState::new(svc)))
        .context("HTTP server failed")
}

#[cfg(not(feature = "http"))]
fn run_serve(args: &cli::ServeArgs) -> Result<()> {
    let _ = args;
    anyhow::bail!(
        "`bitos-ai serve` requires the `http` Cargo feature (rebuild with `--features http`)"
    )
}

fn run_eval(args: &cli::EvalArgs) -> Result<()> {
    use bitos_ai_model::TransformerLM;
    use bitos_ai_tokenizer::ByteLevelTokenizer;
    use bitos_ai_train::{EvalSuite, TrainError};

    let tok = ByteLevelTokenizer::new();
    let cfg = ModelConfig {
        vocab_size: tok.vocab_size(),
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        ffn_dim: 128,
        max_seq_len: 256,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-5,
        tie_embeddings: true,
    };
    let model = TransformerLM::new(cfg, 42).context("failed to initialize eval TransformerLM")?;
    let suite = EvalSuite::builtin_multilingual();
    let model_label = args.model.display().to_string();

    let report = suite
        .run(
            model_label,
            &model,
            |text| {
                tok.encode(text)
                    .map(|ids| ids.into_iter().map(|id| id as usize).collect())
                    .map_err(|err| TrainError::InvalidConfig(err.to_string()))
            },
            None,
        )
        .context("evaluation suite failed")?;

    println!("{}", report.to_markdown());
    Ok(())
}

fn run_worker(args: &cli::WorkerArgs) -> Result<()> {
    println!(
        "BitOS Intelligence Worker [role={}, layers={}, lan_mdns={}]",
        args.role, args.layers, args.lan_mdns
    );
    #[cfg(feature = "idle-guard")]
    {
        use bitos_ai_net::worker::{
            HostTelemetry, IdleComputeGuard, WorkerGuardConfig, run_startup_compute_benchmark,
        };

        let bench = run_startup_compute_benchmark(32, 4)
            .context("startup compute micro-benchmark failed")?;
        let guard_cfg = WorkerGuardConfig {
            idle_only: args.idle_only,
            max_cpu_percent: args.max_cpu,
            max_ram_mb: args.max_ram,
            max_temp_celsius: args.max_temp,
            pause_on_battery: args.pause_on_battery,
            ..WorkerGuardConfig::default()
        };
        let mut guard = IdleComputeGuard::new(guard_cfg);
        let probe = HostTelemetry {
            cpu_percent: 10,
            used_ram_mb: 512,
            used_vram_mb: 0,
            temp_celsius: 45,
            on_battery: false,
            user_idle_secs: 120,
        };
        let status = guard.evaluate(&probe);
        println!(
            "Startup micro-benchmark: {:.3} GFLOP/s (compute_score={:.2})",
            bench.gflops, bench.compute_score
        );
        println!(
            "Idle-Compute Guard: state={:?}, idle_only={}, max_cpu={}%, max_ram={}MB, max_temp={}C",
            status.state, args.idle_only, args.max_cpu, args.max_ram, args.max_temp
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    init_tracing();
    let cli = Cli::parse();
    tracing::info!(config = %cli.config.display(), "starting bitos-ai CLI");

    match &cli.command {
        Commands::Info => run_info(&cli.config)?,
        Commands::Tokenizer { action } => match action {
            TokenizerAction::Train {
                input,
                vocab_size,
                output,
            } => run_tokenizer_train(input, *vocab_size, output.as_deref())?,
        },
        Commands::Serve(args) => run_serve(args)?,
        Commands::Data { action } => match action {
            DataAction::Prepare {
                input,
                output,
                lang,
                dedup,
                ..
            } => {
                println!(
                    "Data prepare configured (input={}, output={}, lang={lang}, dedup={dedup}). Pipeline wiring: EPIC-05.",
                    input.display(),
                    output.display()
                );
            }
            DataAction::NostrSync { relays, output, .. } => {
                println!(
                    "Nostr corpus sync configured (relays={relays}, output={}). Pipeline wiring: EPIC-05.",
                    output.display()
                );
            }
        },
        Commands::Train(args) => {
            println!(
                "Train configured (stage={:?}, preset={:?}, max_steps={}, lr={}, diloco={}). Dataset loader wiring: EPIC-05/06.",
                args.stage, args.preset, args.max_steps, args.lr, args.diloco
            );
        }
        Commands::Eval(args) => run_eval(args)?,
        Commands::Quantize(args) => {
            println!(
                "Quantize configured (input={}, output={}, method={:?}). Checkpoint loader: T-04.6.",
                args.input.display(),
                args.output.display(),
                args.method
            );
        }
        Commands::Chat(args) => chat::run_chat(args)?,
        Commands::Nostr { action } => match action {
            NostrAction::Dvm {
                relays,
                require_nip44,
                pow_bits,
                price_msats,
                ..
            } => {
                // Rule #13: never log `nsec` private keys.
                println!(
                    "Nostr NIP-90 DVM configured (relays={relays}, nip44={require_nip44}, pow_bits={pow_bits}, price_msats={price_msats}). Relay client: EPIC-09."
                );
            }
        },
        Commands::Worker(args) => run_worker(args)?,
        Commands::Agent(args) => {
            println!(
                "Agent runtime configured (mode={:?}, tools={}). Runtime: T-11.3.",
                args.mode, args.tools
            );
        }
    }

    Ok(())
}
