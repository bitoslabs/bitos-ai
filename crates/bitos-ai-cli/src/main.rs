//! `bitos-ai` CLI binary composition root (T-08.4).

mod agent;
mod chat;
mod cli;
mod cmd_data;
mod cmd_nostr;
mod cmd_quantize;
mod cmd_train;
mod model_io;

use anyhow::{Context, Result, bail};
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

    let loaded = crate::model_io::load_local_model(
        args.model.as_deref(),
        args.tokenizer.as_deref(),
        "bitos-nano-demo",
    )?;
    println!(
        "Loaded model: {} (tokenizer={})",
        loaded.model_name,
        loaded.tokenizer.kind()
    );
    let crate::model_io::LoadedLocalModel {
        model,
        tokenizer,
        model_name,
        ..
    } = loaded;
    let tok = Arc::new(tokenizer);
    let model = Arc::new(model);
    let svc: Arc<dyn InferenceService> =
        Arc::new(LocalInferenceService::new(model_name, model, tok));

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
        "Loaded model: {} (tokenizer={}, suite={})",
        loaded.model_name,
        loaded.tokenizer().kind(),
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

    let report = suite
        .run(
            loaded.model_name.clone(),
            &loaded.model,
            |text| {
                loaded
                    .tokenizer()
                    .encode(text)
                    .map(|ids| ids.into_iter().map(|id| id as usize).collect())
                    .map_err(|err| TrainError::InvalidConfig(err.to_string()))
            },
            val_source,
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
                model,
                require_nip44,
                pow_bits,
                price_msats,
                max_jobs,
                poll_interval_ms,
            } => cmd_nostr::run_nostr_dvm(
                relays,
                nsec.as_deref(),
                model.as_deref(),
                *require_nip44,
                *pow_bits,
                *price_msats,
                *max_jobs,
                *poll_interval_ms,
            )?,
        },
        Commands::Worker(args) => run_worker(args)?,
        Commands::Agent(args) => agent::run_agent(args)?,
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
