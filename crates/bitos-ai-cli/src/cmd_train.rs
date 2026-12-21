//! `bitos-ai train` command wiring (T-08.4).
//!
//! Supports Stage 1 pre-training (single-process or a local DiLoCo round),
//! Stage 2 assistant-only SFT, and Stage 3 DPO alignment with deterministic
//! synthetic data when no `--data` path is provided.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use bitos_ai_core::nn::{CrossEntropyLoss, Linear};
use bitos_ai_core::{DType, Device, Tensor, Var};
use bitos_ai_data::{
    DEFAULT_CODE_AND_DOC_EXTENSIONS, DirStream, JsonlStream, MmapShard, TxtStream,
};
#[cfg(feature = "parquet")]
use bitos_ai_data::{parquet_files_in_dir, read_parquet_documents};
use bitos_ai_model::{
    LoraConfig, LoraLinear, ModelConfig, TransformerLM, default_swiglu_hidden_dim,
};
use bitos_ai_net::p2p::LoraAdapter;
#[cfg(feature = "p2p-quic")]
use bitos_ai_net::p2p::diloco::P2pGradientSync;
use bitos_ai_net::p2p::diloco::{
    DilocoConfig, DilocoCoordinator, PseudoGradient, RoundOutcome, run_local_diloco_steps,
};
use bitos_ai_net::p2p::tensor_wire::ActivationCodec;
#[cfg(feature = "p2p-quic")]
use bitos_ai_net::p2p::{P2pTicket, QuicP2pTransport};
use bitos_ai_tokenizer::{
    ChatMessage, ChatRole, ChatTemplate, SpecialTokenLookup, SpecialTokens, Tokenizer,
};
use bitos_ai_train::{
    AdamW, AdamWConfig, DpoConfig, DpoExample, DpoMetrics, DpoTrainer, LrSchedule, LrScheduler,
    PrecisionMode, PretrainConfig, PretrainTrainer, SFT_IGNORE_INDEX, SftConfig, SftMetrics,
    SftSample, SftTrainer, StepMetrics,
};

#[cfg(feature = "p2p-quic")]
use crate::cli::WorkerArgs;
use crate::cli::{DistributedModeArg, DtypeArg, PresetArg, TrainArgs, TrainStageArg};
use crate::model_io::LoadedTokenizer;

const DEFAULT_SEQ_LEN_CAP: usize = 32;
const SYNTHETIC_TOKEN_MIN_LEN: usize = 128;
const SYNTHETIC_DOC: &str = "BitOS Intelligence local-first Rust AI.";
const SFT_SYSTEM_PROMPT: &str = "You are BitOS Seed.";
const SFT_USER_PROMPT: &str = "Continue the following text.";
const DPO_PROMPT: &str = "Question: What is BitOS? Answer:";
const DILOCO_WORKER_ID: &str = "cli-local-worker";
#[cfg(feature = "p2p-quic")]
const DILOCO_STREAM_BASE: u64 = 0x4449_4C00; // "DIL"

/// Execute `bitos-ai train`.
#[allow(clippy::too_many_lines)]
pub fn run_train(args: &TrainArgs) -> Result<()> {
    validate_train_args(args)?;

    let diloco_enabled = args.diloco || args.distributed.is_some();
    if diloco_enabled && !matches!(args.stage, TrainStageArg::Pretrain) {
        bail!("--diloco / --distributed diloco is only supported with --stage pretrain");
    }

    let tokenizer = match args.tokenizer.as_deref() {
        Some(path) => LoadedTokenizer::from_file(path)
            .with_context(|| format!("failed to load tokenizer {}", path.display()))?,
        None => LoadedTokenizer::byte(),
    };
    let cfg = resolve_model_config(args, tokenizer.vocab_size())?;
    let mut model = load_or_init_model(&cfg, args.resume.as_deref())?;

    let min_lr = resolved_min_lr(args);
    let eval_every_steps = resolved_eval_every_steps(args);
    let save_every_steps = resolved_save_every_steps(args);
    println!(
        "BitOS Intelligence train: stage={:?}, preset={:?}, max_steps={}, lr={}, min_lr={}, batch_size={}, grad_accum_steps={}, warmup_steps={}, weight_decay={}, grad_clip={}, eval_every_steps={}, save_every_steps={}",
        args.stage,
        args.preset,
        args.max_steps,
        args.lr,
        min_lr,
        args.batch_size,
        args.grad_accum_steps,
        args.warmup_steps,
        args.weight_decay,
        args.grad_clip,
        eval_every_steps,
        save_every_steps,
    );
    println!(
        "Tokenizer: kind={}, vocab_size={}",
        tokenizer.kind(),
        tokenizer.vocab_size()
    );
    if let Some(dir) = &args.checkpoint_dir {
        println!("Checkpoint dir: {}", dir.display());
    }
    if let Some(dtype) = args.dtype {
        println!("Training dtype: {}", dtype_label(dtype));
    }
    println!("Model parameters: {}", model.num_parameters());

    if let Some(rank) = args.lora_rank {
        let alpha = args.lora_alpha.unwrap_or((rank as f32) * 2.0);
        let target_modules = resolve_lora_target_modules(args)?;
        let dropout = args.lora_dropout.unwrap_or(0.0);
        let mut lora = LoraModel::new(&model, rank, alpha, &target_modules, dropout)
            .context("failed to initialize LoRA adapters")?;
        let trainable_params: usize = lora
            .trainable_parameters()
            .iter()
            .map(|param| param.data().numel())
            .sum();
        println!(
            "LoRA rank={rank}, alpha={alpha}, dropout={dropout}, targets={}, trainable params={trainable_params}, frozen base params={}",
            target_modules.join(","),
            model.num_parameters()
        );

        match args.stage {
            TrainStageArg::Pretrain => {
                let seq_len = training_seq_len(model.config().max_seq_len);
                let tokens = match &args.data {
                    Some(path) => load_pretrain_tokens(path, &tokenizer, cfg.vocab_size)?,
                    None => synthetic_tokens(
                        &tokenizer,
                        cfg.vocab_size,
                        synthetic_token_length(args, seq_len),
                    )?,
                };
                println!("Token stream: {} tokens (seq_len={seq_len})", tokens.len());
                let losses =
                    train_lora_pretrain(&mut lora, args, &tokens, model.config().max_seq_len)?;
                print_lora_summary("LoRA pretrain", &losses);
            }
            TrainStageArg::Sft => {
                let samples = load_sft_samples(args.data.as_deref(), &tokenizer, &cfg)?;
                println!("SFT samples: {}", samples.len());
                let losses = train_lora_sft(&mut lora, args, &samples)?;
                print_lora_summary("LoRA SFT", &losses);
            }
            TrainStageArg::Dpo => {
                bail!("--lora-rank is supported for --stage pretrain|sft");
            }
        }

        export_lora_adapter(&lora, args)?;

        let mut merged = model.clone();
        lora.merge_into_model(&mut merged)?;
        if args.output.is_some() {
            save_model_output(&merged, args)?;
        } else {
            println!(
                "LoRA adapters trained and merged in memory; no --output path given, skipping checkpoint save"
            );
        }
        return Ok(());
    }

    match args.stage {
        TrainStageArg::Pretrain => {
            let seq_len = training_seq_len(cfg.max_seq_len);
            let tokens = match &args.data {
                Some(path) => load_pretrain_tokens(path, &tokenizer, cfg.vocab_size)?,
                None => synthetic_tokens(
                    &tokenizer,
                    cfg.vocab_size,
                    synthetic_token_length(args, seq_len),
                )?,
            };
            println!("Token stream: {} tokens (seq_len={seq_len})", tokens.len());

            #[cfg(feature = "p2p-quic")]
            let distributed_handled = if matches!(
                args.distributed,
                Some(DistributedModeArg::Diloco)
            ) {
                let summary = train_diloco_distributed(&mut model, args, &tokens)?;
                println!(
                    "DiLoCo distributed complete: rounds={}, local_steps_per_round={}, first_loss={:.4}, last_loss={:.4}, mean_pseudo_grad_norm={:.4}, outer_update_norm={:.4}, momentum_norm={:.4}, total_compressed_bytes={}",
                    summary.rounds,
                    summary.inner_steps,
                    summary.first_loss,
                    summary.last_loss,
                    summary.last_round.mean_pseudo_grad_norm,
                    summary.last_round.outer_update_norm,
                    summary.last_round.momentum_norm,
                    summary.total_compressed_bytes,
                );
                true
            } else {
                false
            };
            #[cfg(not(feature = "p2p-quic"))]
            let distributed_handled = false;
            if !distributed_handled {
                if args.diloco {
                    let summary = train_diloco(&mut model, args, &tokens)?;
                    println!(
                        "DiLoCo round {}: local_steps={}, local_final_loss={:.4}, pseudo_grad_norm={:.4}, compressed_bytes={}, mean_pseudo_grad_norm={:.4}, outer_update_norm={:.4}, momentum_norm={:.4}",
                        summary.round.round,
                        summary.local_steps,
                        summary.local_final_loss,
                        summary.pseudo_grad_norm,
                        summary.compressed_bytes,
                        summary.round.mean_pseudo_grad_norm,
                        summary.round.outer_update_norm,
                        summary.round.momentum_norm,
                    );
                } else {
                    let history = train_pretrain(&mut model, args, &tokens)?;
                    print_pretrain_summary(&history);
                }
            }
        }
        TrainStageArg::Sft => {
            let samples = load_sft_samples(args.data.as_deref(), &tokenizer, &cfg)?;
            println!("SFT samples: {}", samples.len());
            let history = train_sft(&mut model, args, &samples)?;
            print_sft_summary(&history);
        }
        TrainStageArg::Dpo => {
            let docs = load_documents_or_synthetic(args.data.as_deref())?;
            let examples = build_dpo_examples(&docs, &tokenizer, &cfg)?;
            println!("DPO examples: {}", examples.len());
            let history = train_dpo(&mut model, args, &examples)?;
            print_dpo_summary(&history);
        }
    }

    save_model_output(&model, args)?;
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn validate_train_args(args: &TrainArgs) -> Result<()> {
    if args.max_steps == 0 {
        bail!("--max-steps must be greater than 0");
    }
    if !args.lr.is_finite() || args.lr <= 0.0 {
        bail!("--lr must be finite and greater than 0, got {}", args.lr);
    }
    if args.batch_size == 0 {
        bail!("--batch-size must be greater than 0");
    }
    if args.grad_accum_steps == 0 {
        bail!("--grad-accum-steps must be greater than 0");
    }
    if !args.weight_decay.is_finite() || args.weight_decay < 0.0 {
        bail!(
            "--weight-decay must be finite and greater than or equal to 0, got {}",
            args.weight_decay
        );
    }
    if !args.grad_clip.is_finite() || args.grad_clip <= 0.0 {
        bail!(
            "--grad-clip must be finite and greater than 0, got {}",
            args.grad_clip
        );
    }
    if args.adapter_out.is_some() {
        if args.lora_rank.is_none() {
            bail!("--adapter-out requires --lora-rank");
        }
        if args.adapter_id.trim().is_empty() {
            bail!("--adapter-id must not be empty when --adapter-out is used");
        }
    }
    if let Some(alpha) = args.lora_alpha {
        if !alpha.is_finite() || alpha <= 0.0 {
            bail!("--lora-alpha must be finite and greater than 0, got {alpha}");
        }
        if args.lora_rank.is_none() {
            bail!("--lora-alpha requires --lora-rank");
        }
    }
    if let Some(min_lr) = args.min_lr
        && (!min_lr.is_finite() || min_lr < 0.0 || min_lr > args.lr)
    {
        bail!(
            "--min-lr must be finite, >= 0, and <= --lr ({}), got {min_lr}",
            args.lr
        );
    }
    if let Some(dir) = &args.checkpoint_dir
        && dir.as_os_str().to_string_lossy().trim().is_empty()
    {
        bail!("--checkpoint-dir must not be empty");
    }
    if let Some(dropout) = args.lora_dropout {
        if !dropout.is_finite() || !(0.0..1.0).contains(&dropout) {
            bail!("--lora-dropout must be finite and in [0, 1), got {dropout}");
        }
        if args.lora_rank.is_none() {
            bail!("--lora-dropout requires --lora-rank");
        }
    }
    if let Some(raw) = &args.lora_target_modules {
        parse_lora_target_modules(raw)?;
        if args.lora_rank.is_none() {
            bail!("--lora-target-modules requires --lora-rank");
        }
    }
    let diloco_enabled = args.diloco || args.distributed.is_some();
    if matches!(args.dtype, Some(DtypeArg::Bf16 | DtypeArg::F16))
        && (!matches!(args.stage, TrainStageArg::Pretrain) || diloco_enabled)
    {
        bail!(
            "--dtype bf16/f16 enables mixed precision, which is only wired for standard pre-training (--stage pretrain without --diloco)"
        );
    }
    if let Some(inner_steps) = args.diloco_inner_steps {
        if inner_steps == 0 {
            bail!("--diloco-inner-steps must be greater than 0");
        }
        if !diloco_enabled {
            bail!("--diloco-inner-steps requires --diloco or --distributed diloco");
        }
    }
    if let Some(sync_every) = args.sync_every {
        if sync_every == 0 {
            bail!("--sync-every must be greater than 0");
        }
        if !diloco_enabled {
            bail!("--sync-every requires --diloco or --distributed diloco");
        }
    }
    if args.num_shards == 0 {
        bail!("--num-shards must be greater than 0");
    }
    if args.shard_index >= args.num_shards {
        bail!(
            "--shard-index {} must be less than --num-shards {}",
            args.shard_index,
            args.num_shards
        );
    }
    if !args.peers.is_empty() && !matches!(args.distributed, Some(DistributedModeArg::Diloco)) {
        bail!("--peers requires --distributed diloco");
    }
    if matches!(args.distributed, Some(DistributedModeArg::Diloco)) {
        #[cfg(not(feature = "p2p-quic"))]
        bail!("--distributed diloco requires the `p2p-quic` feature");
        #[cfg(feature = "p2p-quic")]
        if args.peers.is_empty() {
            bail!("--distributed diloco requires at least one peer ticket via --peers");
        }
    }
    if args.distributed.is_some() && !matches!(args.stage, TrainStageArg::Pretrain) {
        bail!("--distributed diloco is only supported with --stage pretrain");
    }
    if let Some(rank) = args.lora_rank {
        if rank == 0 {
            bail!("--lora-rank must be greater than 0");
        }
        if diloco_enabled {
            bail!("--lora-rank cannot be combined with --diloco / --distributed diloco");
        }
        match args.stage {
            TrainStageArg::Pretrain | TrainStageArg::Sft => {}
            TrainStageArg::Dpo => {
                bail!("--lora-rank is supported for --stage pretrain|sft");
            }
        }
    }
    Ok(())
}

fn preset_config(preset: PresetArg) -> ModelConfig {
    match preset {
        PresetArg::Nano => ModelConfig::nano(),
        PresetArg::Small => ModelConfig::small(),
        PresetArg::Base => ModelConfig::base(),
        PresetArg::Large => ModelConfig::large(),
    }
}

const LORA_TARGET_MODULES: [&str; 4] = ["q_proj", "k_proj", "v_proj", "o_proj"];
const CUSTOM_FFN_MULTIPLE_OF: usize = 256;

/// Resolve the model architecture from the preset, optional custom `[model]` dimensions,
/// and the active tokenizer vocab size (embeddings must match the tokenizer exactly).
fn resolve_model_config(args: &TrainArgs, tokenizer_vocab_size: usize) -> Result<ModelConfig> {
    let mut cfg = preset_config(args.preset);
    if let Some(dims) = &args.model_dims {
        cfg.d_model = dims.d_model;
        cfg.n_layers = dims.n_layers;
        cfg.n_heads = dims.n_heads;
        cfg.n_kv_heads = dims.n_kv_heads;
        cfg.ffn_dim = default_swiglu_hidden_dim(dims.d_model, CUSTOM_FFN_MULTIPLE_OF);
        cfg.max_seq_len = dims.max_seq_len;
        cfg.rope_theta = dims.rope_theta;
        cfg.tie_embeddings = dims.tie_embeddings;
    }
    cfg.vocab_size = tokenizer_vocab_size;
    cfg.validate()
        .with_context(|| format!("invalid model configuration: {cfg:?}"))?;
    Ok(cfg)
}

fn resolved_min_lr(args: &TrainArgs) -> f32 {
    args.min_lr.unwrap_or(args.lr * 0.1)
}

fn resolved_eval_every_steps(args: &TrainArgs) -> usize {
    args.eval_every_steps.unwrap_or(args.max_steps)
}

fn resolved_save_every_steps(args: &TrainArgs) -> usize {
    args.save_every_steps.unwrap_or(0)
}

fn dtype_label(dtype: DtypeArg) -> &'static str {
    match dtype {
        DtypeArg::F32 => "f32",
        DtypeArg::Bf16 => "bf16",
        DtypeArg::F16 => "f16",
    }
}

fn default_lora_target_modules() -> Vec<String> {
    LORA_TARGET_MODULES
        .iter()
        .map(|module| (*module).to_owned())
        .collect()
}

fn parse_lora_target_modules(raw: &str) -> Result<Vec<String>> {
    let modules: Vec<String> = raw
        .split(',')
        .map(str::trim)
        .filter(|module| !module.is_empty())
        .map(str::to_owned)
        .collect();
    validate_lora_target_modules(&modules)?;
    Ok(modules)
}

fn validate_lora_target_modules(target_modules: &[String]) -> Result<()> {
    if target_modules.is_empty() {
        bail!("--lora-target-modules must list at least one of q_proj, k_proj, v_proj, o_proj");
    }
    let mut seen: Vec<&str> = Vec::with_capacity(target_modules.len());
    for module in target_modules {
        if !LORA_TARGET_MODULES.contains(&module.as_str()) {
            bail!(
                "--lora-target-modules: unsupported projection `{module}` (allowed: q_proj, k_proj, v_proj, o_proj)"
            );
        }
        if seen.contains(&module.as_str()) {
            bail!("--lora-target-modules: duplicate projection `{module}`");
        }
        seen.push(module.as_str());
    }
    Ok(())
}

fn resolve_lora_target_modules(args: &TrainArgs) -> Result<Vec<String>> {
    match &args.lora_target_modules {
        Some(raw) => parse_lora_target_modules(raw),
        None => Ok(default_lora_target_modules()),
    }
}

fn load_or_init_model(cfg: &ModelConfig, resume: Option<&Path>) -> Result<TransformerLM> {
    match resume {
        Some(path) => {
            let model_path = resolve_checkpoint_path(path)?;
            TransformerLM::load_safetensors(cfg, &model_path).with_context(|| {
                format!(
                    "failed to load model checkpoint from {}",
                    model_path.display()
                )
            })
        }
        None => TransformerLM::new(cfg.clone(), 42).context("failed to initialize TransformerLM"),
    }
}

fn resolve_checkpoint_path(path: &Path) -> Result<PathBuf> {
    if !path.is_dir() {
        return Ok(path.to_path_buf());
    }
    let mut files = Vec::new();
    for entry in std::fs::read_dir(path)
        .with_context(|| format!("failed to read checkpoint directory {}", path.display()))?
    {
        let entry = entry.with_context(|| {
            format!(
                "failed to read entry in checkpoint directory {}",
                path.display()
            )
        })?;
        let candidate = entry.path();
        if candidate.is_file() && has_extension(&candidate, "safetensors") {
            files.push(candidate);
        }
    }
    files.sort();
    files.pop().ok_or_else(|| {
        anyhow!(
            "no .safetensors checkpoint found in directory {}",
            path.display()
        )
    })
}

fn has_extension(path: &Path, ext: &str) -> bool {
    path.extension()
        .and_then(|value| value.to_str())
        .is_some_and(|value| value.eq_ignore_ascii_case(ext))
}

fn training_seq_len(max_seq_len: usize) -> usize {
    let cap = max_seq_len.max(1);
    DEFAULT_SEQ_LEN_CAP
        .min(max_seq_len.saturating_sub(1))
        .max(2)
        .min(cap)
}

fn adamw_config(args: &TrainArgs) -> AdamWConfig {
    AdamWConfig {
        lr: args.lr,
        weight_decay: args.weight_decay,
        grad_clip: Some(args.grad_clip),
        ..AdamWConfig::default()
    }
}

fn synthetic_token_length(args: &TrainArgs, seq_len: usize) -> usize {
    let window = args
        .batch_size
        .saturating_mul(args.grad_accum_steps)
        .saturating_mul(seq_len)
        .saturating_mul(2);
    SYNTHETIC_TOKEN_MIN_LEN.max(window)
}

fn write_metadata(args: &TrainArgs) -> BTreeMap<String, String> {
    let mut metadata = BTreeMap::new();
    metadata.insert("stage".to_owned(), format!("{:?}", args.stage));
    metadata.insert("preset".to_owned(), format!("{:?}", args.preset));
    metadata.insert("max_steps".to_owned(), args.max_steps.to_string());
    metadata.insert("lr".to_owned(), args.lr.to_string());
    metadata.insert("batch_size".to_owned(), args.batch_size.to_string());
    metadata.insert(
        "grad_accum_steps".to_owned(),
        args.grad_accum_steps.to_string(),
    );
    metadata.insert("warmup_steps".to_owned(), args.warmup_steps.to_string());
    metadata.insert("weight_decay".to_owned(), args.weight_decay.to_string());
    metadata.insert("grad_clip".to_owned(), args.grad_clip.to_string());
    metadata.insert("min_lr".to_owned(), resolved_min_lr(args).to_string());
    metadata.insert(
        "eval_every_steps".to_owned(),
        resolved_eval_every_steps(args).to_string(),
    );
    metadata.insert(
        "save_every_steps".to_owned(),
        resolved_save_every_steps(args).to_string(),
    );
    if let Some(dir) = &args.checkpoint_dir {
        metadata.insert("checkpoint_dir".to_owned(), dir.display().to_string());
    }
    if let Some(dtype) = args.dtype {
        metadata.insert("dtype".to_owned(), dtype_label(dtype).to_owned());
    }
    if let Some(rank) = args.lora_rank {
        metadata.insert("lora_rank".to_owned(), rank.to_string());
        metadata.insert(
            "lora_dropout".to_owned(),
            args.lora_dropout.unwrap_or(0.0).to_string(),
        );
        let target_modules =
            resolve_lora_target_modules(args).unwrap_or_else(|_| default_lora_target_modules());
        metadata.insert("lora_target_modules".to_owned(), target_modules.join(","));
    }
    metadata
}

/// Write the trained LoRA adapter to `--adapter-out` as a `.btla` blob, if requested.
fn export_lora_adapter(lora: &LoraModel<'_>, args: &TrainArgs) -> Result<()> {
    let Some(path) = args.adapter_out.as_deref() else {
        return Ok(());
    };
    let adapter = lora
        .to_lora_adapter(args.adapter_id.trim().to_owned())
        .context("failed to build LoRA adapter for export")?;
    adapter
        .validate()
        .context("exported LoRA adapter failed validation")?;
    let bytes = adapter
        .encode(ActivationCodec::F32)
        .context("failed to encode LoRA adapter")?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create adapter directory {}", parent.display()))?;
    }
    std::fs::write(path, &bytes)
        .with_context(|| format!("failed to write LoRA adapter to {}", path.display()))?;
    println!(
        "Saved LoRA adapter: id={}, rank={}, modules={}, bytes={}, path={}",
        adapter.id,
        adapter.rank,
        adapter.modules().len(),
        bytes.len(),
        path.display()
    );
    Ok(())
}

fn save_model_output(model: &TransformerLM, args: &TrainArgs) -> Result<()> {
    let Some(path) = args.output.as_deref() else {
        return Ok(());
    };
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create output directory {}", parent.display()))?;
    }
    let mut metadata = write_metadata(args);
    model
        .config()
        .insert_safetensors_metadata(&mut metadata)
        .context("failed to embed model config metadata")?;
    model
        .save_safetensors(path, &metadata)
        .with_context(|| format!("failed to save model weights to {}", path.display()))?;
    println!("Saved model weights to {}", path.display());
    Ok(())
}

// ---------------------------------------------------------------------------
// Data ingestion and tokenization
// ---------------------------------------------------------------------------

fn parquet_column_from_env() -> Option<String> {
    #[cfg(feature = "parquet")]
    {
        std::env::var("BITOS_AI_PARQUET_COLUMN")
            .ok()
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
    }
    #[cfg(not(feature = "parquet"))]
    {
        None
    }
}

fn load_text_docs(path: &Path) -> Result<Vec<String>> {
    let parquet_column = parquet_column_from_env();
    load_text_docs_with_parquet_column(path, parquet_column.as_deref())
}

#[cfg(feature = "parquet")]
fn extend_trimmed_docs(docs: &mut Vec<String>, raw_docs: Vec<String>) {
    for doc in raw_docs {
        let text = doc.trim();
        if !text.is_empty() {
            docs.push(text.to_owned());
        }
    }
}

fn load_directory_docs(path: &Path, parquet_column: Option<&str>) -> Result<Vec<String>> {
    let stream = DirStream::open(path, DEFAULT_CODE_AND_DOC_EXTENSIONS)
        .with_context(|| format!("failed to open text directory {}", path.display()))?;
    let mut docs = Vec::new();
    for record in stream {
        let record = record.with_context(|| {
            format!(
                "failed to read text record from directory {}",
                path.display()
            )
        })?;
        let text = record.text.trim();
        if !text.is_empty() {
            docs.push(text.to_owned());
        }
    }
    #[cfg(feature = "parquet")]
    {
        let parquet_files = parquet_files_in_dir(path).with_context(|| {
            format!(
                "failed to scan directory {} for Parquet files",
                path.display()
            )
        })?;
        for file in parquet_files {
            let parquet_docs =
                read_parquet_documents(&file, parquet_column).with_context(|| {
                    format!("failed to read Parquet corpus from {}", file.display())
                })?;
            extend_trimmed_docs(&mut docs, parquet_docs);
        }
    }
    #[cfg(not(feature = "parquet"))]
    {
        let _ = parquet_column;
    }
    Ok(docs)
}

fn load_text_docs_with_parquet_column(
    path: &Path,
    parquet_column: Option<&str>,
) -> Result<Vec<String>> {
    if !path.exists() {
        bail!("data path does not exist: {}", path.display());
    }

    if path.is_dir() {
        return load_directory_docs(path, parquet_column);
    }

    if !path.is_file() {
        bail!(
            "unsupported data path (not a file or directory): {}",
            path.display()
        );
    }

    let ext = path
        .extension()
        .and_then(|value| value.to_str())
        .map(str::to_ascii_lowercase);
    if ext.as_deref() == Some("parquet") {
        #[cfg(feature = "parquet")]
        {
            let parquet_docs = read_parquet_documents(path, parquet_column).with_context(|| {
                format!("failed to read Parquet corpus from {}", path.display())
            })?;
            let mut docs = Vec::new();
            extend_trimmed_docs(&mut docs, parquet_docs);
            return Ok(docs);
        }
        #[cfg(not(feature = "parquet"))]
        {
            let _ = parquet_column;
            bail!(
                "Parquet input requires rebuilding `bitos-ai` with `--features parquet`: {}",
                path.display()
            );
        }
    }
    if matches!(ext.as_deref(), Some("jsonl" | "json")) {
        let text_attempt = read_jsonl_docs(path, "text");
        if let Ok(docs) = &text_attempt
            && !docs.is_empty()
        {
            return Ok(docs.clone());
        }
        return match read_jsonl_docs(path, "content") {
            Ok(docs) => Ok(docs),
            Err(content_err) => match text_attempt {
                Ok(docs) => Ok(docs),
                Err(text_err) => Err(anyhow!(
                    "failed to read JSONL/JSON docs from {} (text field: {text_err:#}; content field: {content_err:#})",
                    path.display()
                )),
            },
        };
    }

    let stream = TxtStream::open(path)
        .with_context(|| format!("failed to open text file {}", path.display()))?;
    let mut docs = Vec::new();
    for record in stream {
        let record = record
            .with_context(|| format!("failed to read text record from {}", path.display()))?;
        let text = record.text.trim();
        if !text.is_empty() {
            docs.push(text.to_owned());
        }
    }
    Ok(docs)
}

fn read_jsonl_docs(path: &Path, field: &str) -> Result<Vec<String>> {
    let stream = JsonlStream::open(path, field).with_context(|| {
        format!(
            "failed to open JSONL file {} (field `{field}`)",
            path.display()
        )
    })?;
    let mut docs = Vec::new();
    for record in stream {
        let record = record.with_context(|| {
            format!(
                "failed to parse JSONL record in {} (field `{field}`)",
                path.display()
            )
        })?;
        let text = record.text.trim();
        if !text.is_empty() {
            docs.push(text.to_owned());
        }
    }
    Ok(docs)
}

fn load_documents_or_synthetic(data: Option<&Path>) -> Result<Vec<String>> {
    match data {
        Some(path) => {
            let docs = load_text_docs(path)?;
            if docs.is_empty() {
                bail!("no non-empty text documents found under {}", path.display());
            }
            Ok(docs)
        }
        None => Ok(vec![SYNTHETIC_DOC.to_owned()]),
    }
}

fn load_pretrain_tokens<T>(path: &Path, tokenizer: &T, vocab_size: usize) -> Result<Vec<usize>>
where
    T: Tokenizer + SpecialTokenLookup,
{
    if !path.exists() {
        bail!("data path does not exist: {}", path.display());
    }

    let tokens = if path.is_file() {
        if has_extension(path, "bin") {
            read_shard_tokens(path)?
        } else {
            let docs = load_text_docs(path)?;
            encode_docs(&docs, tokenizer)?
        }
    } else if path.is_dir() {
        if let Some(shard) = first_bin_file(path)? {
            read_shard_tokens(&shard)?
        } else {
            let docs = load_text_docs(path)?;
            encode_docs(&docs, tokenizer)?
        }
    } else {
        bail!("unsupported data path: {}", path.display());
    };

    if tokens.is_empty() {
        bail!("no tokens could be loaded from {}", path.display());
    }
    validate_token_ids(&tokens, vocab_size, "pretrain token stream")?;
    Ok(tokens)
}

fn first_bin_file(dir: &Path) -> Result<Option<PathBuf>> {
    let mut bins = Vec::new();
    for entry in std::fs::read_dir(dir)
        .with_context(|| format!("failed to read data directory {}", dir.display()))?
    {
        let entry = entry
            .with_context(|| format!("failed to read entry in directory {}", dir.display()))?;
        let candidate = entry.path();
        if candidate.is_file() && has_extension(&candidate, "bin") {
            bins.push(candidate);
        }
    }
    bins.sort();
    Ok(bins.into_iter().next())
}

fn read_shard_tokens(path: &Path) -> Result<Vec<usize>> {
    let shard = MmapShard::open(path, true)
        .with_context(|| format!("failed to open token shard {}", path.display()))?;
    let mut tokens = Vec::with_capacity(shard.len());
    shard
        .read_into_usize(0, shard.len(), &mut tokens)
        .with_context(|| format!("failed to read token shard {}", path.display()))?;
    Ok(tokens)
}

fn encode_docs<T>(docs: &[String], tokenizer: &T) -> Result<Vec<usize>>
where
    T: Tokenizer + SpecialTokenLookup,
{
    let eos_id = tokenizer.lookup_special_token(SpecialTokens::EOS);
    let mut tokens = Vec::new();
    for doc in docs {
        let ids = tokenizer
            .encode(doc)
            .context("failed to encode document with tokenizer")?;
        tokens.extend(ids.into_iter().map(|id| id as usize));
        if let Some(eos) = eos_id {
            tokens.push(eos as usize);
        }
    }
    Ok(tokens)
}

fn synthetic_tokens<T>(tokenizer: &T, vocab_size: usize, min_len: usize) -> Result<Vec<usize>>
where
    T: Tokenizer,
{
    let pattern: Vec<usize> = tokenizer
        .encode("bitos intelligence local first rust ai ")
        .context("failed to encode synthetic token pattern")?
        .into_iter()
        .map(|id| id as usize)
        .collect();
    if pattern.is_empty() {
        bail!("synthetic token pattern encoded to zero tokens");
    }
    let pattern_len = pattern.len();
    let repeats = min_len.div_ceil(pattern_len).max(1);
    let tokens: Vec<usize> = pattern
        .into_iter()
        .cycle()
        .take(repeats * pattern_len)
        .collect();
    validate_token_ids(&tokens, vocab_size, "synthetic token stream")?;
    Ok(tokens)
}

fn validate_token_ids(tokens: &[usize], vocab_size: usize, label: &str) -> Result<()> {
    if let Some((index, &token)) = tokens.iter().enumerate().find(|&(_, &t)| t >= vocab_size) {
        bail!("{label}: token {token} at index {index} is >= model vocab_size {vocab_size}");
    }
    Ok(())
}

fn validate_token_ids_u32(ids: &[u32], vocab_size: usize, label: &str) -> Result<()> {
    if let Some((index, &id)) = ids
        .iter()
        .enumerate()
        .find(|&(_, &t)| t as usize >= vocab_size)
    {
        bail!("{label}: token {id} at index {index} is >= model vocab_size {vocab_size}");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Stage helpers
// ---------------------------------------------------------------------------

fn train_pretrain(
    model: &mut TransformerLM,
    args: &TrainArgs,
    tokens: &[usize],
) -> Result<Vec<StepMetrics>> {
    let seq_len = training_seq_len(model.config().max_seq_len);
    if tokens.len() <= seq_len {
        bail!(
            "pretrain token stream length {} must exceed seq_len {seq_len}",
            tokens.len()
        );
    }

    let (train_tokens, val_tokens) = if tokens.len() >= seq_len.saturating_mul(4) {
        let split = (tokens.len() * 2) / 3;
        (&tokens[..split], Some(&tokens[split..]))
    } else {
        (tokens, None)
    };

    let config = pretrain_config(args, seq_len);
    let mut trainer =
        PretrainTrainer::new(model, config).context("failed to initialize pre-training trainer")?;
    match args.dtype {
        Some(DtypeArg::Bf16) => {
            trainer = trainer.with_mixed_precision(PrecisionMode::Bf16, false);
        }
        Some(DtypeArg::F16) => {
            trainer = trainer.with_mixed_precision(PrecisionMode::Fp16, false);
        }
        _ => {}
    }
    if let Some(resume) = args.resume.as_deref() {
        let checkpoint_dir = if resume.is_dir() {
            resume
        } else {
            resume
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
        };
        if PretrainTrainer::has_checkpoint(checkpoint_dir) {
            let completed_step = trainer
                .load_checkpoint(model, checkpoint_dir)
                .with_context(|| {
                    format!(
                        "failed to resume pre-training state from {}",
                        checkpoint_dir.display()
                    )
                })?;
            println!("Resumed pre-training from checkpoint step {completed_step}");
        }
    }
    trainer
        .train(model, train_tokens, val_tokens)
        .context("pre-training failed")
}

fn pretrain_config(args: &TrainArgs, seq_len: usize) -> PretrainConfig {
    PretrainConfig {
        seq_len,
        batch_size: args.batch_size,
        grad_accum_steps: args.grad_accum_steps,
        max_steps: args.max_steps,
        warmup_steps: args.warmup_steps,
        min_lr: resolved_min_lr(args),
        eval_every_steps: resolved_eval_every_steps(args),
        save_every_steps: resolved_save_every_steps(args),
        checkpoint_dir: args.checkpoint_dir.clone(),
        adamw: adamw_config(args),
    }
}

fn train_sft(
    model: &mut TransformerLM,
    args: &TrainArgs,
    samples: &[SftSample],
) -> Result<Vec<SftMetrics>> {
    let config = sft_config(args);
    let mut trainer = SftTrainer::new(model, config).context("failed to initialize SFT trainer")?;
    trainer.train(model, samples).context("SFT training failed")
}

fn sft_config(args: &TrainArgs) -> SftConfig {
    SftConfig {
        max_steps: args.max_steps,
        warmup_steps: args.warmup_steps,
        min_lr: resolved_min_lr(args),
        adamw: adamw_config(args),
    }
}

fn train_dpo(
    model: &mut TransformerLM,
    args: &TrainArgs,
    examples: &[DpoExample],
) -> Result<Vec<DpoMetrics>> {
    let reference = model.clone();
    let config = dpo_config(args);
    let mut trainer = DpoTrainer::new(model, config).context("failed to initialize DPO trainer")?;
    trainer
        .train(model, &reference, examples)
        .context("DPO training failed")
}

fn dpo_config(args: &TrainArgs) -> DpoConfig {
    DpoConfig {
        beta: 0.1,
        max_steps: args.max_steps,
        adamw: adamw_config(args),
    }
}

struct DilocoSummary {
    local_final_loss: f32,
    local_steps: usize,
    pseudo_grad_norm: f32,
    compressed_bytes: usize,
    round: RoundOutcome,
}

fn train_diloco(
    model: &mut TransformerLM,
    args: &TrainArgs,
    tokens: &[usize],
) -> Result<DilocoSummary> {
    let seq_len = training_seq_len(model.config().max_seq_len);
    if tokens.len() <= seq_len {
        bail!(
            "DiLoCo token stream length {} must exceed seq_len {seq_len}",
            tokens.len()
        );
    }

    let config = diloco_config(args, seq_len);
    config.validate().context("invalid DiLoCo configuration")?;

    let mut coordinator = DilocoCoordinator::from_model(config.clone(), model)
        .context("failed to initialize DiLoCo coordinator")?;
    let round = coordinator.round();
    let mut local_model = model.clone();
    let seed = 42u64.wrapping_add(round);
    let local_outcome = run_local_diloco_steps(
        &mut local_model,
        tokens,
        &config,
        round,
        DILOCO_WORKER_ID,
        seed,
    )
    .context("local DiLoCo steps failed")?;

    let compressed = local_outcome
        .pseudo_gradient
        .encode(config.codec)
        .context("failed to encode DiLoCo pseudo-gradient")?;
    let decoded =
        PseudoGradient::decode(&compressed).context("failed to decode DiLoCo pseudo-gradient")?;
    let round_outcome = coordinator
        .apply_round(model, &[decoded])
        .context("failed to apply DiLoCo outer round")?;

    Ok(DilocoSummary {
        local_final_loss: local_outcome.final_loss,
        local_steps: local_outcome.losses.len(),
        pseudo_grad_norm: local_outcome.pseudo_gradient.l2_norm(),
        compressed_bytes: compressed.len(),
        round: round_outcome,
    })
}

fn diloco_config(args: &TrainArgs, seq_len: usize) -> DilocoConfig {
    DilocoConfig {
        inner_steps: args
            .sync_every
            .or(args.diloco_inner_steps)
            .unwrap_or(args.max_steps),
        seq_len,
        batch_size: args.batch_size,
        inner_adamw: adamw_config(args),
        outer_lr: 0.7,
        outer_momentum: 0.9,
        outer_nesterov: true,
        codec: args.diloco_codec.as_activation_codec(),
    }
}

#[cfg(feature = "p2p-quic")]
struct ClusterDilocoSummary {
    rounds: usize,
    inner_steps: usize,
    first_loss: f32,
    last_loss: f32,
    last_round: RoundOutcome,
    total_compressed_bytes: usize,
}

/// Partition `tokens` into `num_shards` disjoint contiguous shards and return shard `index`.
#[cfg_attr(not(feature = "p2p-quic"), allow(dead_code))]
fn shard_tokens(tokens: &[usize], index: usize, num_shards: usize) -> Result<Vec<usize>> {
    if num_shards == 0 {
        bail!("--num-shards must be greater than 0");
    }
    if index >= num_shards {
        bail!("--shard-index {index} must be less than --num-shards {num_shards}");
    }
    let base = tokens.len() / num_shards;
    let remainder = tokens.len() % num_shards;
    let start = index * base + index.min(remainder);
    let len = base + usize::from(index < remainder);
    if len == 0 {
        bail!(
            "data shard {index}/{num_shards} is empty: token stream has only {} tokens",
            tokens.len()
        );
    }
    Ok(tokens[start..start + len].to_vec())
}

#[cfg(feature = "p2p-quic")]
fn parse_train_peer_tickets(raw: &[String]) -> Result<Vec<P2pTicket>> {
    if raw.is_empty() {
        bail!("distributed training requires at least one peer ticket via --peers");
    }
    let mut tickets = Vec::with_capacity(raw.len());
    for entry in raw {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ticket = P2pTicket::decode(trimmed).with_context(|| {
            format!(
                "invalid --peers ticket `{trimmed}`: expected `bitos-p2p://<node_id>?direct=<addr>&relay=`"
            )
        })?;
        tickets.push(ticket);
    }
    if tickets.is_empty() {
        bail!("distributed training requires at least one non-empty peer ticket via --peers");
    }
    Ok(tickets)
}

#[cfg(feature = "p2p-quic")]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_diloco_cluster_rounds<F>(
    model: &mut TransformerLM,
    tokens: &[usize],
    config: &DilocoConfig,
    rounds: usize,
    local_id: &str,
    peer_ids: &[String],
    transport: &QuicP2pTransport,
    mut on_round: F,
) -> Result<ClusterDilocoSummary>
where
    F: FnMut(&TransformerLM, &RoundOutcome, usize) -> Result<()>,
{
    if rounds == 0 {
        bail!("distributed DiLoCo requires at least one round");
    }
    if peer_ids.is_empty() {
        bail!("distributed DiLoCo requires at least one remote peer");
    }
    config.validate().context("invalid DiLoCo configuration")?;
    let seq_len = config.seq_len;
    if tokens.len() <= seq_len {
        bail!(
            "DiLoCo token shard length {} must exceed seq_len {seq_len}",
            tokens.len()
        );
    }
    let mut coordinator = DilocoCoordinator::from_model(config.clone(), model)
        .context("failed to initialize DiLoCo coordinator")?;
    let sync = P2pGradientSync::new(transport.clone());
    let mut first_loss = None;
    let mut last_loss = 0.0f32;
    let mut last_round = RoundOutcome {
        round: 0,
        workers: 0,
        mean_pseudo_grad_norm: 0.0,
        outer_update_norm: 0.0,
        momentum_norm: 0.0,
    };
    let mut total_compressed_bytes = 0usize;

    for round_index in 0..rounds {
        let round = coordinator.round();
        let mut local_model = model.clone();
        let local_outcome = run_local_diloco_steps(
            &mut local_model,
            tokens,
            config,
            round,
            local_id,
            42u64.wrapping_add(round),
        )
        .with_context(|| format!("local DiLoCo steps failed on round {round}"))?;
        let local_grad_norm = local_outcome.pseudo_gradient.l2_norm();
        let local_grad = local_outcome.pseudo_gradient;
        let stream_id = DILOCO_STREAM_BASE + round;
        let mut compressed_bytes = 0usize;
        for peer in peer_ids {
            compressed_bytes = compressed_bytes
                .checked_add(
                    sync.send_gradient(peer, stream_id, &local_grad, config.codec)
                        .with_context(|| {
                            format!("failed to send pseudo-gradient to peer `{peer}` round {round}")
                        })?,
                )
                .ok_or_else(|| anyhow!("compressed byte counter overflow"))?;
        }

        let mut gradients = Vec::with_capacity(peer_ids.len() + 1);
        gradients.push(local_grad);
        for _ in 0..peer_ids.len() {
            let remote = sync
                .recv_gradient(local_id, stream_id)
                .with_context(|| format!("failed to receive pseudo-gradient on round {round}"))?;
            if remote.round != round {
                bail!(
                    "peer `{}` sent round {} pseudo-gradient during round {round}",
                    remote.worker_id,
                    remote.round
                );
            }
            if !peer_ids.iter().any(|peer| peer == &remote.worker_id) {
                bail!(
                    "received pseudo-gradient from unexpected worker `{}` (expected one of {peer_ids:?})",
                    remote.worker_id
                );
            }
            gradients.push(remote);
        }
        gradients.sort_by(|a, b| a.worker_id.cmp(&b.worker_id));
        if gradients
            .windows(2)
            .any(|window| window[0].worker_id == window[1].worker_id)
        {
            bail!("duplicate pseudo-gradient worker ids in round {round}");
        }

        let round_outcome = coordinator
            .apply_round(model, &gradients)
            .with_context(|| format!("failed to apply DiLoCo outer round {round}"))?;
        let _ = stream_id;
        total_compressed_bytes = total_compressed_bytes.saturating_add(compressed_bytes);
        if first_loss.is_none() {
            first_loss = Some(local_outcome.final_loss);
        }
        last_loss = local_outcome.final_loss;
        last_round = round_outcome;
        println!(
            "DiLoCo round {}: local_steps={}, local_final_loss={:.4}, pseudo_grad_norm={:.4}, transmitted_bytes={}, workers={}, mean_pseudo_grad_norm={:.4}, outer_update_norm={:.4}, momentum_norm={:.4}",
            round_outcome.round,
            local_outcome.losses.len(),
            local_outcome.final_loss,
            local_grad_norm,
            compressed_bytes,
            round_outcome.workers,
            round_outcome.mean_pseudo_grad_norm,
            round_outcome.outer_update_norm,
            round_outcome.momentum_norm,
        );
        on_round(model, &round_outcome, round_index)?;
    }

    Ok(ClusterDilocoSummary {
        rounds,
        inner_steps: config.inner_steps,
        first_loss: first_loss.unwrap_or(0.0),
        last_loss,
        last_round,
        total_compressed_bytes,
    })
}

#[cfg(feature = "p2p-quic")]
fn save_train_checkpoint(
    model: &TransformerLM,
    path: &Path,
    metadata: &BTreeMap<String, String>,
) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).with_context(|| {
            format!("failed to create checkpoint directory {}", parent.display())
        })?;
    }
    let mut metadata = metadata.clone();
    model
        .config()
        .insert_safetensors_metadata(&mut metadata)
        .context("failed to embed model config metadata")?;
    model
        .save_safetensors(path, &metadata)
        .with_context(|| format!("failed to save checkpoint to {}", path.display()))?;
    Ok(())
}

#[cfg(feature = "p2p-quic")]
fn train_diloco_distributed(
    model: &mut TransformerLM,
    args: &TrainArgs,
    tokens: &[usize],
) -> Result<ClusterDilocoSummary> {
    if args.peers.is_empty() {
        bail!("--distributed diloco requires at least one peer ticket via --peers");
    }
    let local_id = args
        .node_id
        .clone()
        .unwrap_or_else(|| format!("trainer-{}", std::process::id()));
    if local_id.trim().is_empty() {
        bail!("--node-id must not be empty");
    }
    let tickets = parse_train_peer_tickets(&args.peers)?;
    let peer_ids: Vec<String> = tickets
        .iter()
        .filter(|ticket| ticket.node_id != local_id)
        .map(|ticket| ticket.node_id.clone())
        .collect();
    if peer_ids.is_empty() {
        bail!(
            "--peers must include at least one peer whose node_id differs from local node `{local_id}`"
        );
    }

    let shard = shard_tokens(tokens, args.shard_index, args.num_shards)?;
    let seq_len = training_seq_len(model.config().max_seq_len);
    let mut config = diloco_config(args, seq_len);
    if let Some(sync_every) = args.sync_every {
        config.inner_steps = sync_every;
    }
    config.validate().context("invalid DiLoCo configuration")?;
    if shard.len() <= seq_len {
        bail!(
            "data shard {}/{} has {} tokens, which must exceed seq_len {seq_len}",
            args.shard_index,
            args.num_shards,
            shard.len()
        );
    }
    let rounds = args.max_steps.div_ceil(config.inner_steps).max(1);
    let bind = args
        .p2p_bind
        .clone()
        .unwrap_or_else(|| "127.0.0.1:0".to_owned());
    let transport = crate::cluster::bind_transport(
        &local_id,
        &bind,
        &args.p2p_server_name,
        &args.p2p_cert,
        args.p2p_key.as_deref(),
        &args.p2p_ca,
        &[],
    )?;
    for ticket in &tickets {
        if ticket.node_id != local_id {
            transport
                .register_ticket(ticket)
                .with_context(|| format!("failed to register peer `{}`", ticket.node_id))?;
        }
    }
    println!(
        "DiLoCo distributed: node_id={local_id}, peers={:?}, shard={}/{}, shard_tokens={}, rounds={rounds}, sync_every={}, codec={:?}",
        peer_ids,
        args.shard_index,
        args.num_shards,
        shard.len(),
        config.inner_steps,
        config.codec
    );
    let metadata = write_metadata(args);
    let save_every = args.save_every_steps.unwrap_or(0);
    let checkpoint_dir = args.checkpoint_dir.clone();
    let mut round_counter = 0usize;
    let summary = run_diloco_cluster_rounds(
        model,
        &shard,
        &config,
        rounds,
        &local_id,
        &peer_ids,
        &transport,
        |model, round_outcome, _round_index| {
            round_counter += 1;
            if let Some(dir) = checkpoint_dir.as_deref()
                && save_every > 0
                && round_counter.is_multiple_of(save_every)
            {
                let path = dir.join(format!(
                    "diloco-round-{:04}.safetensors",
                    round_outcome.round + 1
                ));
                save_train_checkpoint(model, &path, &metadata)?;
                println!("Saved DiLoCo checkpoint {}", path.display());
            }
            Ok(())
        },
    )?;
    Ok(summary)
}

/// Distributed DiLoCo runner used by `bitos-ai worker --role trainer`.
#[cfg(feature = "p2p-quic")]
pub fn run_worker_trainer(
    args: &WorkerArgs,
    transport: &QuicP2pTransport,
    local_id: &str,
) -> Result<()> {
    if args.train_rounds == 0 {
        bail!("--train-rounds must be greater than 0");
    }
    let tokenizer = match args.tokenizer.as_deref() {
        Some(path) => LoadedTokenizer::from_file(path)
            .with_context(|| format!("failed to load tokenizer {}", path.display()))?,
        None => LoadedTokenizer::byte(),
    };
    let mut cfg = ModelConfig::nano();
    cfg.vocab_size = tokenizer.vocab_size();
    cfg.validate()
        .context("invalid Nano model configuration for trainer worker")?;
    let mut model = match args.model.as_deref() {
        Some(path) => TransformerLM::load_safetensors(&cfg, path).with_context(|| {
            format!(
                "failed to load trainer worker model from {}",
                path.display()
            )
        })?,
        None => TransformerLM::new(cfg.clone(), 42)
            .context("failed to initialize trainer worker model")?,
    };
    let tokens = match &args.train_data {
        Some(path) => load_pretrain_tokens(path, &tokenizer, cfg.vocab_size)?,
        None => synthetic_tokens(&tokenizer, cfg.vocab_size, 512)?,
    };
    let shard = shard_tokens(&tokens, args.shard_index, args.num_shards)?;
    let seq_len = training_seq_len(model.config().max_seq_len);
    let config = DilocoConfig {
        inner_steps: args.sync_every.unwrap_or(1),
        seq_len,
        batch_size: 1,
        inner_adamw: AdamWConfig {
            lr: 1e-3,
            weight_decay: 0.0,
            ..AdamWConfig::default()
        },
        outer_lr: 0.7,
        outer_momentum: 0.9,
        outer_nesterov: true,
        codec: ActivationCodec::F16,
    };
    config.validate().context("invalid DiLoCo configuration")?;
    if shard.len() <= seq_len {
        bail!(
            "trainer worker shard {}/{} has {} tokens, which must exceed seq_len {seq_len}",
            args.shard_index,
            args.num_shards,
            shard.len()
        );
    }
    let tickets = parse_train_peer_tickets(&args.peers)?;
    let peer_ids: Vec<String> = tickets
        .iter()
        .filter(|ticket| ticket.node_id != local_id)
        .map(|ticket| ticket.node_id.clone())
        .collect();
    if peer_ids.is_empty() {
        bail!("worker --role trainer requires at least one peer differing from `{local_id}`");
    }
    println!(
        "Trainer worker DiLoCo: node_id={local_id}, peers={:?}, shard={}/{}, shard_tokens={}, rounds={}, sync_every={}",
        peer_ids,
        args.shard_index,
        args.num_shards,
        shard.len(),
        args.train_rounds,
        config.inner_steps
    );
    let summary = run_diloco_cluster_rounds(
        &mut model,
        &shard,
        &config,
        args.train_rounds,
        local_id,
        &peer_ids,
        transport,
        |_, _, _| Ok(()),
    )?;
    if let Some(path) = args.train_output.as_deref() {
        let mut metadata = BTreeMap::new();
        metadata.insert("stage".to_owned(), "Pretrain".to_owned());
        metadata.insert("preset".to_owned(), "Nano".to_owned());
        metadata.insert("distributed".to_owned(), "diloco".to_owned());
        metadata.insert("shard_index".to_owned(), args.shard_index.to_string());
        metadata.insert("num_shards".to_owned(), args.num_shards.to_string());
        save_train_checkpoint(&model, path, &metadata)?;
        println!("Saved trainer worker checkpoint to {}", path.display());
    }
    println!(
        "Trainer worker DiLoCo complete: rounds={}, inner_steps={}, first_loss={:.4}, last_loss={:.4}, total_compressed_bytes={}",
        summary.rounds,
        summary.inner_steps,
        summary.first_loss,
        summary.last_loss,
        summary.total_compressed_bytes
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// LoRA adapter training
// ---------------------------------------------------------------------------

/// LoRA-wrapped attention projections for a single transformer layer.
///
/// Unselected projections stay `None` and run through the frozen base weights.
struct LoraAttention {
    q: Option<LoraLinear>,
    k: Option<LoraLinear>,
    v: Option<LoraLinear>,
    o: Option<LoraLinear>,
}

/// LoRA adapters attached to one transformer block (FFN stays frozen in the base model).
struct LoraLayerAdapters {
    attn: LoraAttention,
}

/// LoRA-augmented view over a frozen [`TransformerLM`].
struct LoraModel<'a> {
    base: &'a TransformerLM,
    adapters: Vec<LoraLayerAdapters>,
    rank: usize,
    alpha: f32,
    scaling: f32,
    target_modules: Vec<String>,
    dropout: f32,
}

impl<'a> LoraModel<'a> {
    fn new(
        base: &'a TransformerLM,
        rank: usize,
        alpha: f32,
        target_modules: &[String],
        dropout: f32,
    ) -> Result<Self> {
        validate_lora_target_modules(target_modules)?;
        let selected: Vec<String> = LORA_TARGET_MODULES
            .iter()
            .filter(|module| target_modules.iter().any(|target| target == *module))
            .map(|module| (*module).to_owned())
            .collect();
        let config = LoraConfig {
            rank,
            alpha,
            target_modules: selected.clone(),
            dropout,
        };
        config.validate().context("invalid LoRA configuration")?;
        let scaling = config.scaling();
        let has = |name: &str| selected.iter().any(|module| module == name);

        let mut adapters = Vec::with_capacity(base.layers.len());
        for (layer_idx, layer) in base.layers.iter().enumerate() {
            let base_seed = 1_000u64 + (layer_idx as u64) * 4;
            let q = if has("q_proj") {
                Some(
                    LoraLinear::from_linear(&layer.attn.q_proj, &config, base_seed).with_context(
                        || format!("failed to build LoRA q_proj adapter for layer {layer_idx}"),
                    )?,
                )
            } else {
                None
            };
            let k = if has("k_proj") {
                Some(
                    LoraLinear::from_linear(&layer.attn.k_proj, &config, base_seed.wrapping_add(1))
                        .with_context(|| {
                            format!("failed to build LoRA k_proj adapter for layer {layer_idx}")
                        })?,
                )
            } else {
                None
            };
            let v = if has("v_proj") {
                Some(
                    LoraLinear::from_linear(&layer.attn.v_proj, &config, base_seed.wrapping_add(2))
                        .with_context(|| {
                            format!("failed to build LoRA v_proj adapter for layer {layer_idx}")
                        })?,
                )
            } else {
                None
            };
            let o = if has("o_proj") {
                Some(
                    LoraLinear::from_linear(&layer.attn.o_proj, &config, base_seed.wrapping_add(3))
                        .with_context(|| {
                            format!("failed to build LoRA o_proj adapter for layer {layer_idx}")
                        })?,
                )
            } else {
                None
            };
            adapters.push(LoraLayerAdapters {
                attn: LoraAttention { q, k, v, o },
            });
        }

        Ok(Self {
            base,
            adapters,
            rank,
            alpha,
            scaling,
            target_modules: selected,
            dropout,
        })
    }

    /// Run a selected LoRA projection with deterministic dropout, or the frozen base projection.
    fn project(
        &self,
        adapter: Option<&LoraLinear>,
        base_projection: &Linear,
        x: &Var,
        step: usize,
        layer_idx: usize,
        module_idx: usize,
    ) -> Result<Var> {
        match adapter {
            Some(adapter) => {
                let seed = lora_dropout_seed(step, layer_idx, module_idx);
                Ok(adapter.forward_with_dropout(x, self.dropout, seed)?)
            }
            None => Ok(base_projection.forward(x)?),
        }
    }

    fn forward(
        &self,
        token_ids: &[usize],
        batch_size: usize,
        seq_len: usize,
        step: usize,
    ) -> Result<Var> {
        let cfg = self.base.config();
        if seq_len > cfg.max_seq_len {
            bail!(
                "LoRA forward seq_len {seq_len} exceeds model max_seq_len {}",
                cfg.max_seq_len
            );
        }
        if self.adapters.len() != self.base.layers.len() {
            bail!(
                "LoRA adapter count {} does not match model layer count {}",
                self.adapters.len(),
                self.base.layers.len()
            );
        }

        let mut h = self
            .base
            .tok_embeddings
            .forward(token_ids, [batch_size, seq_len])?;

        for (layer_idx, layer) in self.base.layers.iter().enumerate() {
            let adapters = self.adapters.get(layer_idx).ok_or_else(|| {
                anyhow!("missing LoRA adapters for transformer layer {layer_idx}")
            })?;
            let attn = &layer.attn;
            let d_model = cfg.d_model;
            let n_heads = attn.n_heads();
            let n_kv_heads = attn.n_kv_heads();
            let head_dim = attn.head_dim();

            let normed_attn = layer.attn_norm.forward(&h)?;
            let q = self
                .project(
                    adapters.attn.q.as_ref(),
                    &attn.q_proj,
                    &normed_attn,
                    step,
                    layer_idx,
                    0,
                )?
                .reshape([batch_size, seq_len, n_heads, head_dim])?
                .transpose(1, 2)?;
            let k = self
                .project(
                    adapters.attn.k.as_ref(),
                    &attn.k_proj,
                    &normed_attn,
                    step,
                    layer_idx,
                    1,
                )?
                .reshape([batch_size, seq_len, n_kv_heads, head_dim])?
                .transpose(1, 2)?;
            let v = self
                .project(
                    adapters.attn.v.as_ref(),
                    &attn.v_proj,
                    &normed_attn,
                    step,
                    layer_idx,
                    2,
                )?
                .reshape([batch_size, seq_len, n_kv_heads, head_dim])?
                .transpose(1, 2)?;

            let q = self.base.rope.apply(&q, 0)?;
            let k = self.base.rope.apply(&k, 0)?;

            let repeat_factor = n_heads / n_kv_heads;
            let k = k.repeat_interleave(1, repeat_factor)?;
            let v = v.repeat_interleave(1, repeat_factor)?;

            let kt = k.transpose(2, 3)?;
            let scale = 1.0 / (head_dim as f32).sqrt();
            let mut scores = q.matmul(&kt)?.mul_scalar(scale)?;
            if seq_len > 1 {
                let mask = lora_causal_mask(seq_len)?;
                scores = scores.add(&Var::constant(mask))?;
            }
            let weights = scores.softmax(3)?;
            let context = weights
                .matmul(&v)?
                .transpose(1, 2)?
                .reshape([batch_size, seq_len, d_model])?;
            let attn_out = self.project(
                adapters.attn.o.as_ref(),
                &attn.o_proj,
                &context,
                step,
                layer_idx,
                3,
            )?;
            h = h.add(&attn_out)?;

            // FFN remains frozen from the base model.
            let normed_ffn = layer.ffn_norm.forward(&h)?;
            let ffn_out = layer.ffn.forward(&normed_ffn)?;
            h = h.add(&ffn_out)?;
        }

        let normed = self.base.final_norm.forward(&h)?;
        let logits = if let Some(head) = &self.base.lm_head {
            head.forward(&normed)?
        } else {
            let wt = self.base.tok_embeddings.weight.transpose(0, 1)?;
            normed.matmul(&wt)?
        };
        Ok(logits)
    }

    fn trainable_parameters(&self) -> Vec<&Var> {
        let mut params = Vec::with_capacity(self.adapters.len() * self.target_modules.len() * 2);
        for adapters in &self.adapters {
            for projection in [
                &adapters.attn.q,
                &adapters.attn.k,
                &adapters.attn.v,
                &adapters.attn.o,
            ]
            .into_iter()
            .flatten()
            {
                params.push(&projection.lora_a);
                params.push(&projection.lora_b);
            }
        }
        params
    }

    fn trainable_parameters_mut(&mut self) -> Vec<&mut Var> {
        let mut params = Vec::with_capacity(self.adapters.len() * self.target_modules.len() * 2);
        for adapters in &mut self.adapters {
            let attn = &mut adapters.attn;
            for projection in [&mut attn.q, &mut attn.k, &mut attn.v, &mut attn.o]
                .into_iter()
                .flatten()
            {
                params.push(&mut projection.lora_a);
                params.push(&mut projection.lora_b);
            }
        }
        params
    }

    fn merge_into_model(&mut self, model: &mut TransformerLM) -> Result<()> {
        if model.layers.len() != self.adapters.len() {
            bail!(
                "cannot merge {} LoRA adapter layers into model with {} layers",
                self.adapters.len(),
                model.layers.len()
            );
        }
        for (layer_idx, adapters) in self.adapters.iter().enumerate() {
            let attn = &adapters.attn;
            let layer = model
                .layers
                .get_mut(layer_idx)
                .ok_or_else(|| anyhow!("missing model layer {layer_idx} while merging LoRA"))?;
            if let Some(adapter) = &attn.q {
                layer.attn.q_proj.weight = Var::param(merge_lora_weight(adapter, self.scaling)?);
            }
            if let Some(adapter) = &attn.k {
                layer.attn.k_proj.weight = Var::param(merge_lora_weight(adapter, self.scaling)?);
            }
            if let Some(adapter) = &attn.v {
                layer.attn.v_proj.weight = Var::param(merge_lora_weight(adapter, self.scaling)?);
            }
            if let Some(adapter) = &attn.o {
                layer.attn.o_proj.weight = Var::param(merge_lora_weight(adapter, self.scaling)?);
            }
        }
        Ok(())
    }

    /// Snapshot the trainable adapters as a portable [`LoraAdapter`] keyed by model weight names.
    ///
    /// Module keys follow the safetensors naming convention
    /// `model.layers.{i}.self_attn.{q_proj,k_proj,v_proj,o_proj}.weight` and `alpha` is
    /// chosen so that `LoraAdapter::scaling()` equals this model's scaling. `base_model`
    /// is left `None` so adapters can be merged across matching architectures/presets.
    fn to_lora_adapter(&self, id: String) -> Result<LoraAdapter> {
        let mut adapter = LoraAdapter::new(id, None, self.rank, self.alpha)
            .context("failed to initialize exported LoRA adapter")?;
        for (layer_idx, adapters) in self.adapters.iter().enumerate() {
            let attn = &adapters.attn;
            let projections = [
                ("q_proj", &attn.q),
                ("k_proj", &attn.k),
                ("v_proj", &attn.v),
                ("o_proj", &attn.o),
            ];
            for (proj_name, projection) in projections {
                let Some(projection) = projection else {
                    continue;
                };
                let module = format!("model.layers.{layer_idx}.self_attn.{proj_name}.weight");
                let lora_a = copy_adapter_tensor(projection.lora_a.data(), &module, "lora_a")?;
                let lora_b = copy_adapter_tensor(projection.lora_b.data(), &module, "lora_b")?;
                adapter
                    .insert_pair(module, lora_a, lora_b)
                    .with_context(|| {
                        format!("failed to export LoRA `{proj_name}` adapter for layer {layer_idx}")
                    })?;
            }
        }
        adapter
            .validate()
            .context("exported LoRA adapter failed validation")?;
        Ok(adapter)
    }
}

fn copy_adapter_tensor(tensor: &Tensor, module: &str, suffix: &str) -> Result<Tensor> {
    let values = tensor.to_vec_f32().with_context(|| {
        format!("failed to read LoRA tensor `{module}.{suffix}` for adapter export")
    })?;
    Tensor::from_slice(&values, tensor.dims().to_vec()).with_context(|| {
        format!("failed to copy LoRA tensor `{module}.{suffix}` for adapter export")
    })
}

fn merge_lora_weight(adapter: &LoraLinear, scaling: f32) -> Result<Tensor> {
    let delta = adapter
        .lora_b
        .data()
        .matmul(adapter.lora_a.data())?
        .mul_scalar(scaling)?;
    Ok(adapter.base_weight.data().add(&delta)?)
}

fn lora_dropout_seed(step: usize, layer_idx: usize, module_idx: usize) -> u64 {
    (step as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((layer_idx as u64).wrapping_mul(0x100))
        .wrapping_add(module_idx as u64)
        .wrapping_add(1)
}

fn lora_causal_mask(seq_len: usize) -> Result<Tensor> {
    let mut data = vec![0.0f32; seq_len * seq_len];
    for q in 0..seq_len {
        let row = q * seq_len;
        for k in (q + 1)..seq_len {
            data[row + k] = -1.0e9;
        }
    }
    Ok(Tensor::from_slice(&data, [1, 1, seq_len, seq_len])?)
}

fn lora_optimizer_step(
    lora: &mut LoraModel<'_>,
    optimizer: &mut AdamW,
    lr: f32,
    loss: &Var,
    step: usize,
) -> Result<f32> {
    let loss_val = loss.data().sum_all()?;
    if !loss_val.is_finite() {
        bail!("LoRA training produced non-finite loss at step {step}: {loss_val}");
    }
    let store = loss.backward().context("LoRA backward failed")?;

    let grads = {
        let params = lora.trainable_parameters();
        let mut grads = Vec::with_capacity(params.len());
        for param in &params {
            let grad = match store.get(param) {
                Some(tensor) => tensor.clone(),
                None => Tensor::zeros(param.shape().clone(), DType::F32, Device::Cpu)?,
            };
            grads.push(grad);
        }
        grads
    };

    let mut params_mut = lora.trainable_parameters_mut();
    optimizer
        .step_with_lr(&mut params_mut, &grads, lr)
        .context("LoRA optimizer step failed")?;
    Ok(loss_val)
}

fn lora_optimizer(lora: &LoraModel<'_>, args: &TrainArgs) -> Result<AdamW> {
    let numels: Vec<usize> = lora
        .trainable_parameters()
        .iter()
        .map(|param| param.data().numel())
        .collect();
    AdamW::new(adamw_config(args), &numels).context("failed to initialize LoRA optimizer")
}

fn lora_scheduler(args: &TrainArgs) -> Result<LrScheduler> {
    LrScheduler::new(
        args.lr,
        args.warmup_steps,
        args.max_steps,
        LrSchedule::CosineDecay {
            min_lr: resolved_min_lr(args),
        },
    )
    .context("failed to initialize LoRA learning-rate scheduler")
}

fn train_lora_pretrain(
    lora: &mut LoraModel<'_>,
    args: &TrainArgs,
    tokens: &[usize],
    model_max_seq_len: usize,
) -> Result<Vec<f32>> {
    let seq_len = training_seq_len(model_max_seq_len);
    if tokens.len() <= seq_len {
        bail!(
            "LoRA pretrain token stream length {} must exceed seq_len {seq_len}",
            tokens.len()
        );
    }
    let vocab = lora.base.config().vocab_size;
    let mut optimizer = lora_optimizer(lora, args)?;
    let scheduler = lora_scheduler(args)?;
    let window = tokens.len() - seq_len;
    let mut losses = Vec::with_capacity(args.max_steps);

    for step in 0..args.max_steps {
        let start = (step * seq_len) % window;
        let inputs = &tokens[start..start + seq_len];
        let targets = &tokens[(start + 1)..=(start + seq_len)];
        let logits = lora.forward(inputs, 1, seq_len, step)?;
        let flat = logits.reshape([seq_len, vocab])?;
        let loss = CrossEntropyLoss::new().forward(&flat, targets)?;
        let loss_val =
            lora_optimizer_step(lora, &mut optimizer, scheduler.lr_at(step), &loss, step)?;
        losses.push(loss_val);
    }
    Ok(losses)
}

fn train_lora_sft(
    lora: &mut LoraModel<'_>,
    args: &TrainArgs,
    samples: &[SftSample],
) -> Result<Vec<f32>> {
    if samples.is_empty() {
        bail!("LoRA SFT requires at least one training sample");
    }
    let vocab = lora.base.config().vocab_size;
    let mut optimizer = lora_optimizer(lora, args)?;
    let scheduler = lora_scheduler(args)?;
    let loss_fn = CrossEntropyLoss::with_ignore_index(SFT_IGNORE_INDEX);
    let mut losses = Vec::with_capacity(args.max_steps);

    for step in 0..args.max_steps {
        let sample_idx = step % samples.len();
        let sample = &samples[sample_idx];
        if sample.input_ids.is_empty() || sample.input_ids.len() != sample.targets.len() {
            bail!(
                "SFT sample {sample_idx} length mismatch: inputs={}, targets={}",
                sample.input_ids.len(),
                sample.targets.len()
            );
        }
        let seq_len = sample.input_ids.len();
        let logits = lora.forward(&sample.input_ids, 1, seq_len, step)?;
        let flat = logits.reshape([seq_len, vocab])?;
        let loss = loss_fn.forward(&flat, &sample.targets)?;
        let loss_val =
            lora_optimizer_step(lora, &mut optimizer, scheduler.lr_at(step), &loss, step)?;
        losses.push(loss_val);
    }
    Ok(losses)
}

fn print_lora_summary(label: &str, losses: &[f32]) {
    if let (Some(first), Some(last)) = (losses.first(), losses.last()) {
        println!(
            "{label} complete: steps={}, first_loss={:.4}, last_loss={:.4}",
            losses.len(),
            first,
            last
        );
    }
}

// ---------------------------------------------------------------------------
// SFT sample construction
// ---------------------------------------------------------------------------

fn load_sft_samples<T>(
    data: Option<&Path>,
    tokenizer: &T,
    cfg: &ModelConfig,
) -> Result<Vec<SftSample>>
where
    T: Tokenizer + SpecialTokenLookup,
{
    if let Some(path) = data
        && let Some(conversations) = try_load_chat_jsonl(path)?
    {
        return build_chat_sft_samples(&conversations, tokenizer, cfg);
    }
    let docs = load_documents_or_synthetic(data)?;
    build_sft_samples(&docs, tokenizer, cfg)
}

/// Parse a `.jsonl` file whose records contain a `messages` array. Returns `Ok(None)` when
/// the file is not chat JSONL so the caller can fall back to plain-text document loading.
fn try_load_chat_jsonl(path: &Path) -> Result<Option<Vec<Vec<ChatMessage>>>> {
    if !path.is_file() {
        return Ok(None);
    }
    let ext = path
        .extension()
        .and_then(|value| value.to_str())
        .map(str::to_ascii_lowercase);
    if !matches!(ext.as_deref(), Some("jsonl" | "json")) {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read {} as UTF-8", path.display()))?;
    let mut conversations = Vec::new();
    let mut saw_json = false;
    let mut saw_messages = false;
    for (line_no, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(record) = serde_json::from_str::<serde_json::Value>(trimmed) else {
            return Ok(None);
        };
        saw_json = true;
        let Some(messages) = record.get("messages").and_then(serde_json::Value::as_array) else {
            if conversations.is_empty() {
                return Ok(None);
            }
            bail!(
                "{}:{}: expected a `messages` array in every chat JSONL record",
                path.display(),
                line_no + 1
            );
        };
        saw_messages = true;
        let mut parsed = Vec::with_capacity(messages.len());
        for (idx, message) in messages.iter().enumerate() {
            let role = message
                .get("role")
                .and_then(serde_json::Value::as_str)
                .with_context(|| {
                    format!(
                        "{}:{}: message {idx} is missing a string `role`",
                        path.display(),
                        line_no + 1
                    )
                })?;
            let content = message
                .get("content")
                .and_then(serde_json::Value::as_str)
                .with_context(|| {
                    format!(
                        "{}:{}: message {idx} is missing string `content`",
                        path.display(),
                        line_no + 1
                    )
                })?;
            let role = match role {
                "system" => ChatRole::System,
                "user" => ChatRole::User,
                "assistant" => ChatRole::Assistant,
                "tool" => ChatRole::Tool,
                other => bail!(
                    "{}:{}: unsupported role `{other}` (expected system|user|assistant|tool)",
                    path.display(),
                    line_no + 1
                ),
            };
            parsed.push(ChatMessage::new(role, content));
        }
        conversations.push(parsed);
    }
    if saw_json && saw_messages && !conversations.is_empty() {
        Ok(Some(conversations))
    } else {
        Ok(None)
    }
}

fn build_chat_sft_samples<T>(
    conversations: &[Vec<ChatMessage>],
    tokenizer: &T,
    cfg: &ModelConfig,
) -> Result<Vec<SftSample>>
where
    T: Tokenizer + SpecialTokenLookup,
{
    let template = ChatTemplate::new();
    let mut samples = Vec::new();
    for (conv_idx, conversation) in conversations.iter().enumerate() {
        if conversation.is_empty() {
            continue;
        }
        if !conversation
            .iter()
            .any(|m| m.role == ChatRole::Assistant && !m.content.trim().is_empty())
        {
            bail!("chat SFT conversation {conv_idx} has no non-empty assistant message");
        }
        let mut messages = Vec::with_capacity(conversation.len() + 1);
        if conversation[0].role != ChatRole::System {
            messages.push(ChatMessage::system(crate::chat::DEFAULT_SYSTEM_PROMPT));
        }
        messages.extend(conversation.iter().cloned());

        let encoded = template
            .encode_messages(tokenizer, &messages, false)
            .with_context(|| format!("failed to encode chat SFT conversation {conv_idx}"))?;
        if encoded.input_ids.len() > cfg.max_seq_len {
            bail!(
                "chat SFT conversation {conv_idx} encoded to {} tokens, exceeding model max_seq_len {}",
                encoded.input_ids.len(),
                cfg.max_seq_len
            );
        }
        let (inputs, targets) = encoded.shifted_sft_pair(SFT_IGNORE_INDEX);
        if inputs.is_empty() {
            continue;
        }
        validate_token_ids_u32(&inputs, cfg.vocab_size, "SFT input")?;
        for &target in &targets {
            if target != SFT_IGNORE_INDEX && target >= cfg.vocab_size {
                bail!(
                    "SFT target token {target} is >= model vocab_size {}",
                    cfg.vocab_size
                );
            }
        }
        let sample =
            SftSample::from_u32_pair(&inputs, targets).context("failed to build SFT sample")?;
        samples.push(sample);
    }
    if samples.is_empty() {
        bail!("no usable chat SFT samples could be built from the provided JSONL");
    }
    Ok(samples)
}

fn build_sft_samples<T>(docs: &[String], tokenizer: &T, cfg: &ModelConfig) -> Result<Vec<SftSample>>
where
    T: Tokenizer + SpecialTokenLookup,
{
    let template = ChatTemplate::new();
    let base_messages = [
        ChatMessage::system(SFT_SYSTEM_PROMPT),
        ChatMessage::user(SFT_USER_PROMPT),
        ChatMessage::assistant(""),
    ];
    let base = template
        .encode_messages(tokenizer, &base_messages, true)
        .context("failed to encode SFT chat template header")?;
    if base.input_ids.len() >= cfg.max_seq_len {
        bail!(
            "model max_seq_len {} is too small for the SFT chat template (header needs {} tokens)",
            cfg.max_seq_len,
            base.input_ids.len()
        );
    }
    let budget = cfg.max_seq_len - base.input_ids.len();
    let mut samples = Vec::new();

    for doc in docs {
        let trimmed = doc.trim();
        if trimmed.is_empty() {
            continue;
        }
        for chunk in split_utf8_chunks(trimmed, budget) {
            let content = chunk.trim();
            if content.is_empty() {
                continue;
            }
            let messages = [
                ChatMessage::system(SFT_SYSTEM_PROMPT),
                ChatMessage::user(SFT_USER_PROMPT),
                ChatMessage::assistant(content),
            ];
            let encoded = template
                .encode_messages(tokenizer, &messages, true)
                .context("failed to encode SFT chat sample")?;
            if encoded.input_ids.len() > cfg.max_seq_len {
                bail!(
                    "encoded SFT sample length {} exceeds model max_seq_len {}",
                    encoded.input_ids.len(),
                    cfg.max_seq_len
                );
            }
            let (inputs, targets) = encoded.shifted_sft_pair(SFT_IGNORE_INDEX);
            if inputs.is_empty() {
                continue;
            }
            validate_token_ids_u32(&inputs, cfg.vocab_size, "SFT input")?;
            for &target in &targets {
                if target != SFT_IGNORE_INDEX && target >= cfg.vocab_size {
                    bail!(
                        "SFT target token {target} is >= model vocab_size {}",
                        cfg.vocab_size
                    );
                }
            }
            let sample =
                SftSample::from_u32_pair(&inputs, targets).context("failed to build SFT sample")?;
            samples.push(sample);
        }
    }

    if samples.is_empty() {
        bail!("no usable SFT samples could be built from the provided text");
    }
    Ok(samples)
}

// ---------------------------------------------------------------------------
// DPO example construction
// ---------------------------------------------------------------------------

fn build_dpo_examples<T>(
    docs: &[String],
    tokenizer: &T,
    cfg: &ModelConfig,
) -> Result<Vec<DpoExample>>
where
    T: Tokenizer,
{
    let prompt_u32 = tokenizer
        .encode(DPO_PROMPT)
        .context("failed to encode DPO prompt")?;
    validate_token_ids_u32(&prompt_u32, cfg.vocab_size, "DPO prompt")?;
    let prompt_ids: Vec<usize> = prompt_u32.into_iter().map(|id| id as usize).collect();
    if prompt_ids.is_empty() {
        bail!("DPO prompt encoded to zero tokens");
    }
    if prompt_ids.len() > cfg.max_seq_len {
        bail!(
            "DPO prompt length {} exceeds model max_seq_len {}",
            prompt_ids.len(),
            cfg.max_seq_len
        );
    }
    let max_response = cfg.max_seq_len - prompt_ids.len() + 1;
    let mut examples = Vec::new();

    for doc in docs {
        let trimmed = doc.trim();
        if trimmed.is_empty() {
            continue;
        }
        for chunk in split_utf8_chunks(trimmed, max_response) {
            let chosen = chunk.trim();
            if chosen.is_empty() {
                continue;
            }
            let chosen_u32 = tokenizer
                .encode(chosen)
                .context("failed to encode DPO chosen response")?;
            if chosen_u32.is_empty() {
                continue;
            }
            let Some(rejected_text) = make_rejected_text(chosen, max_response) else {
                continue;
            };
            let rejected_u32 = tokenizer
                .encode(&rejected_text)
                .context("failed to encode DPO rejected response")?;
            if rejected_u32.is_empty() || rejected_u32 == chosen_u32 {
                continue;
            }
            validate_token_ids_u32(&chosen_u32, cfg.vocab_size, "DPO chosen response")?;
            validate_token_ids_u32(&rejected_u32, cfg.vocab_size, "DPO rejected response")?;
            if chosen_u32.len() > max_response || rejected_u32.len() > max_response {
                bail!(
                    "DPO response length exceeds allowed {max_response} tokens for model max_seq_len {}",
                    cfg.max_seq_len
                );
            }
            let chosen_ids = chosen_u32.into_iter().map(|id| id as usize).collect();
            let rejected_ids = rejected_u32.into_iter().map(|id| id as usize).collect();
            examples.push(DpoExample {
                prompt_ids: prompt_ids.clone(),
                chosen_ids,
                rejected_ids,
            });
        }
    }

    if examples.is_empty() {
        bail!("no usable DPO preference examples could be built from the provided text");
    }
    Ok(examples)
}

fn make_rejected_text(chosen: &str, max_bytes: usize) -> Option<String> {
    if max_bytes == 0 {
        return None;
    }
    let reversed_words: String = chosen
        .split_whitespace()
        .rev()
        .collect::<Vec<_>>()
        .join(" ");
    let reversed_chars: String = chosen.chars().rev().collect();
    let prefixed = format!("~{chosen}");

    for candidate in [reversed_words, reversed_chars, prefixed] {
        let trimmed = truncate_utf8(&candidate, max_bytes).trim();
        if !trimmed.is_empty() && trimmed != chosen {
            return Some(trimmed.to_owned());
        }
    }
    None
}

fn split_utf8_chunks(text: &str, max_bytes: usize) -> Vec<&str> {
    if max_bytes == 0 || text.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        if rest.len() <= max_bytes {
            chunks.push(rest);
            break;
        }
        let mut cut = max_bytes;
        while cut > 0 && !rest.is_char_boundary(cut) {
            cut -= 1;
        }
        if cut == 0 {
            cut = rest.chars().next().map_or(rest.len(), char::len_utf8);
        }
        chunks.push(&rest[..cut]);
        rest = &rest[cut..];
    }
    chunks
}

fn truncate_utf8(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut cut = max_bytes;
    while cut > 0 && !text.is_char_boundary(cut) {
        cut -= 1;
    }
    &text[..cut]
}

// ---------------------------------------------------------------------------
// Summary output
// ---------------------------------------------------------------------------

fn print_pretrain_summary(history: &[StepMetrics]) {
    if let (Some(first), Some(last)) = (history.first(), history.last()) {
        println!(
            "Pretrain complete: steps={}, first_train_loss={:.4}, last_train_loss={:.4}, last_lr={:.6}, last_grad_norm={:.4}",
            history.len(),
            first.train_loss,
            last.train_loss,
            last.lr,
            last.grad_norm,
        );
        if let (Some(val_loss), Some(val_ppl)) = (last.val_loss, last.val_ppl) {
            println!("Validation loss={val_loss:.4}, perplexity={val_ppl:.2}");
        }
    }
}

fn print_sft_summary(history: &[SftMetrics]) {
    if let (Some(first), Some(last)) = (history.first(), history.last()) {
        println!(
            "SFT complete: steps={}, first_loss={:.4}, last_loss={:.4}, last_lr={:.6}, last_grad_norm={:.4}",
            history.len(),
            first.loss,
            last.loss,
            last.lr,
            last.grad_norm,
        );
    }
}

fn print_dpo_summary(history: &[DpoMetrics]) {
    if let (Some(first), Some(last)) = (history.first(), history.last()) {
        println!(
            "DPO complete: steps={}, first_loss={:.4}, last_loss={:.4}, last_reward_margin={:.4}, last_chosen_reward={:.4}, last_rejected_reward={:.4}",
            history.len(),
            first.loss,
            last.loss,
            last.reward_margin,
            last.chosen_reward,
            last.rejected_reward,
        );
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use bitos_ai_model::load_safetensors_auto;
    use bitos_ai_net::p2p::{LinearMergeConfig, merge_linear};
    use bitos_ai_tokenizer::ByteLevelTokenizer;

    use super::*;
    use crate::cli::{ActivationCodecArg, LoraMergeArgs, LoraMergeMethodArg};

    fn tiny_config() -> ModelConfig {
        let tokenizer = ByteLevelTokenizer::new();
        ModelConfig {
            vocab_size: tokenizer.vocab_size(),
            d_model: 16,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 1,
            ffn_dim: 32,
            max_seq_len: 128,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    fn base_args(stage: TrainStageArg) -> TrainArgs {
        TrainArgs {
            stage,
            preset: PresetArg::Nano,
            data: None,
            tokenizer: None,
            lora_rank: None,
            lora_alpha: None,
            resume: None,
            diloco: false,
            diloco_inner_steps: None,
            diloco_codec: ActivationCodecArg::F16,
            distributed: None,
            sync_every: None,
            peers: Vec::new(),
            node_id: None,
            shard_index: 0,
            num_shards: 1,
            p2p_bind: None,
            p2p_cert: Vec::new(),
            p2p_key: None,
            p2p_ca: Vec::new(),
            p2p_server_name: "localhost".to_owned(),
            max_steps: 2,
            lr: 1e-2,
            batch_size: 1,
            grad_accum_steps: 1,
            weight_decay: 0.01,
            grad_clip: 1.0,
            warmup_steps: 0,
            output: None,
            adapter_out: None,
            adapter_id: "bitos-cli-lora".to_owned(),
            min_lr: None,
            save_every_steps: None,
            eval_every_steps: None,
            checkpoint_dir: None,
            lora_dropout: None,
            lora_target_modules: None,
            dtype: None,
            model_dims: None,
        }
    }

    fn temp_test_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("bitos_ai_cmd_train_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn unique_temp_test_dir(name: &str) -> PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "bitos_ai_cmd_train_{name}_{}_{}_{}",
            std::process::id(),
            nanos,
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn training_config_helpers_propagate_hyperparameters_and_metadata() {
        let mut args = base_args(TrainStageArg::Pretrain);
        args.max_steps = 9;
        args.lr = 2e-3;
        args.batch_size = 4;
        args.grad_accum_steps = 3;
        args.warmup_steps = 7;
        args.weight_decay = 0.05;
        args.grad_clip = 0.5;

        let pretrain = pretrain_config(&args, 16);
        assert_eq!(pretrain.seq_len, 16);
        assert_eq!(pretrain.batch_size, 4);
        assert_eq!(pretrain.grad_accum_steps, 3);
        assert_eq!(pretrain.max_steps, 9);
        assert_eq!(pretrain.warmup_steps, 7);
        assert!((pretrain.adamw.weight_decay - 0.05).abs() < 1e-6);
        assert_eq!(pretrain.adamw.grad_clip, Some(0.5));
        assert!((pretrain.adamw.lr - 2e-3).abs() < 1e-9);
        assert!((pretrain.min_lr - 2e-4).abs() < 1e-9);
        assert_eq!(pretrain.eval_every_steps, 9);
        assert_eq!(pretrain.save_every_steps, 0);
        assert_eq!(pretrain.checkpoint_dir, None);

        let sft = sft_config(&args);
        assert_eq!(sft.max_steps, 9);
        assert_eq!(sft.warmup_steps, 7);
        assert!((sft.adamw.weight_decay - 0.05).abs() < 1e-6);
        assert_eq!(sft.adamw.grad_clip, Some(0.5));
        assert!((sft.min_lr - 2e-4).abs() < 1e-9);

        let dpo = dpo_config(&args);
        assert_eq!(dpo.max_steps, 9);
        assert!((dpo.adamw.weight_decay - 0.05).abs() < 1e-6);
        assert_eq!(dpo.adamw.grad_clip, Some(0.5));

        let diloco = diloco_config(&args, 16);
        assert_eq!(diloco.seq_len, 16);
        assert_eq!(diloco.batch_size, 4);
        assert_eq!(diloco.inner_steps, 9);
        assert!((diloco.inner_adamw.weight_decay - 0.05).abs() < 1e-6);
        assert_eq!(diloco.inner_adamw.grad_clip, Some(0.5));

        let metadata = write_metadata(&args);
        assert_eq!(metadata["batch_size"], "4");
        assert_eq!(metadata["grad_accum_steps"], "3");
        assert_eq!(metadata["warmup_steps"], "7");
        assert_eq!(metadata["weight_decay"], "0.05");
        assert_eq!(metadata["grad_clip"], "0.5");

        let default_args = base_args(TrainStageArg::Pretrain);
        assert_eq!(synthetic_token_length(&default_args, 32), 128);
        assert_eq!(synthetic_token_length(&args, 32), 768);
    }

    #[test]
    fn train_validates_training_hyperparameters() {
        let default_args = base_args(TrainStageArg::Pretrain);
        assert!(validate_train_args(&default_args).is_ok());

        let mut args = base_args(TrainStageArg::Pretrain);
        args.batch_size = 0;
        let err = validate_train_args(&args).unwrap_err();
        assert!(
            format!("{err:#}").contains("--batch-size"),
            "unexpected error: {err:#}"
        );

        let mut args = base_args(TrainStageArg::Pretrain);
        args.grad_accum_steps = 0;
        let err = validate_train_args(&args).unwrap_err();
        assert!(
            format!("{err:#}").contains("--grad-accum-steps"),
            "unexpected error: {err:#}"
        );

        for bad_weight_decay in [-0.1_f32, f32::NAN, f32::INFINITY] {
            let mut invalid = base_args(TrainStageArg::Pretrain);
            invalid.weight_decay = bad_weight_decay;
            let err = validate_train_args(&invalid).unwrap_err();
            assert!(
                format!("{err:#}").contains("--weight-decay"),
                "expected --weight-decay error for {bad_weight_decay}: {err:#}"
            );
        }

        for bad_grad_clip in [0.0_f32, -1.0, f32::NAN, f32::INFINITY] {
            let mut invalid = base_args(TrainStageArg::Pretrain);
            invalid.grad_clip = bad_grad_clip;
            let err = validate_train_args(&invalid).unwrap_err();
            assert!(
                format!("{err:#}").contains("--grad-clip"),
                "expected --grad-clip error for {bad_grad_clip}: {err:#}"
            );
        }

        let mut args = base_args(TrainStageArg::Pretrain);
        args.weight_decay = 0.0;
        args.warmup_steps = 1_000_000;
        assert!(
            validate_train_args(&args).is_ok(),
            "zero weight decay and large warmup should be accepted"
        );
    }

    #[test]
    fn metadata_includes_resolved_scheduler_dtype_and_lora_fields() {
        let mut args = base_args(TrainStageArg::Pretrain);
        args.min_lr = Some(1e-4);
        args.eval_every_steps = Some(3);
        args.save_every_steps = Some(2);
        args.checkpoint_dir = Some(PathBuf::from("ckpts"));
        args.dtype = Some(DtypeArg::Bf16);
        args.lora_rank = Some(4);
        args.lora_dropout = Some(0.25);
        args.lora_target_modules = Some("q_proj, v_proj".to_owned());

        let metadata = write_metadata(&args);
        assert_eq!(metadata["min_lr"], "0.0001");
        assert_eq!(metadata["eval_every_steps"], "3");
        assert_eq!(metadata["save_every_steps"], "2");
        assert_eq!(metadata["checkpoint_dir"], "ckpts");
        assert_eq!(metadata["dtype"], "bf16");
        assert_eq!(metadata["lora_dropout"], "0.25");
        assert_eq!(metadata["lora_target_modules"], "q_proj,v_proj");

        let defaults = base_args(TrainStageArg::Pretrain);
        let default_metadata = write_metadata(&defaults);
        assert_eq!(default_metadata["min_lr"], (defaults.lr * 0.1).to_string());
        assert_eq!(
            default_metadata["eval_every_steps"],
            defaults.max_steps.to_string()
        );
        assert_eq!(default_metadata["save_every_steps"], "0");
        assert!(!default_metadata.contains_key("checkpoint_dir"));
        assert!(!default_metadata.contains_key("dtype"));
        assert!(!default_metadata.contains_key("lora_dropout"));
    }

    #[test]
    fn pretrain_checkpoint_and_eval_schedule_writes_checkpoints_and_val_metrics() {
        let cfg = tiny_config();
        let mut model = TransformerLM::new(cfg.clone(), 42).unwrap();
        let tokenizer = ByteLevelTokenizer::new();
        let seq_len = training_seq_len(cfg.max_seq_len);
        let mut args = base_args(TrainStageArg::Pretrain);
        args.max_steps = 2;
        args.lr = 1e-2;
        let tokens = synthetic_tokens(
            &tokenizer,
            cfg.vocab_size,
            synthetic_token_length(&args, seq_len),
        )
        .unwrap();

        let dir = temp_test_dir("checkpoint_eval");
        args.checkpoint_dir = Some(dir.clone());
        args.save_every_steps = Some(1);
        args.eval_every_steps = Some(1);
        assert!(validate_train_args(&args).is_ok());

        let config = pretrain_config(&args, seq_len);
        assert_eq!(config.eval_every_steps, 1);
        assert_eq!(config.save_every_steps, 1);
        assert_eq!(config.checkpoint_dir.as_deref(), Some(dir.as_path()));
        assert!((config.min_lr - (args.lr * 0.1)).abs() < 1e-9);

        let history = train_pretrain(&mut model, &args, &tokens).unwrap();
        assert_eq!(history.len(), 2);
        for metrics in &history {
            assert!(metrics.val_loss.is_some_and(f32::is_finite));
            assert!(metrics.val_ppl.is_some_and(f32::is_finite));
        }
        assert!(dir.join("adamw_step_1.bin").exists());
        assert!(dir.join("adamw_step_2.bin").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bf16_mixed_precision_pretrain_smoke() {
        let cfg = tiny_config();
        let mut model = TransformerLM::new(cfg.clone(), 42).unwrap();
        let tokenizer = ByteLevelTokenizer::new();
        let seq_len = training_seq_len(cfg.max_seq_len);
        let mut args = base_args(TrainStageArg::Pretrain);
        args.max_steps = 1;
        args.lr = 1e-2;
        args.dtype = Some(DtypeArg::Bf16);
        assert!(validate_train_args(&args).is_ok());
        let tokens = synthetic_tokens(
            &tokenizer,
            cfg.vocab_size,
            synthetic_token_length(&args, seq_len),
        )
        .unwrap();

        let history = train_pretrain(&mut model, &args, &tokens).unwrap();
        assert_eq!(history.len(), 1);
        assert!(history[0].train_loss.is_finite());
        assert!(history[0].grad_norm.is_finite());
    }

    #[test]
    fn train_with_bpe_tokenizer_saves_model_matching_tokenizer_vocab() {
        let dir = unique_temp_test_dir("bpe_tokenizer_vocab");
        let corpus = [
            "ສະບາຍດີ ພາສາລາວ BitOS Intelligence local-first.",
            "สวัสดีครับ ปัญญาประดิษฐ์ BitOS Intelligence.",
            "BitOS Intelligence trains local Rust models on edge devices.",
        ];
        let trainer =
            bitos_ai_tokenizer::BpeTrainer::new(bitos_ai_tokenizer::BpeTrainerConfig::new(400))
                .unwrap();
        let tokenizer = trainer.train(corpus).unwrap();
        let tokenizer_vocab = tokenizer.vocab_size();
        assert!(tokenizer_vocab > ByteLevelTokenizer::new().vocab_size());
        let tokenizer_path = dir.join("tokenizer.json");
        tokenizer.save_json(&tokenizer_path).unwrap();

        let data_path = dir.join("corpus.txt");
        fs::write(&data_path, corpus.join("\n")).unwrap();

        let mut args = base_args(TrainStageArg::Pretrain);
        args.data = Some(data_path);
        args.tokenizer = Some(tokenizer_path.clone());
        args.max_steps = 1;
        args.lr = 1e-2;
        args.model_dims = Some(crate::cli::ModelDimsArg {
            vocab_size: 32_000,
            d_model: 32,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 1,
            max_seq_len: 64,
            rope_theta: 10_000.0,
            tie_embeddings: true,
        });
        let model_path = dir.join("model.safetensors");
        args.output = Some(model_path.clone());
        run_train(&args).unwrap();

        let (config, _model) = load_safetensors_auto(&model_path).unwrap();
        assert_eq!(config.vocab_size, tokenizer_vocab);

        // The saved model must now load with the same tokenizer in chat/serve/eval.
        let loaded =
            crate::model_io::load_local_model(Some(&model_path), Some(&tokenizer_path), "test")
                .unwrap();
        assert_eq!(loaded.tokenizer.kind(), "bpe");
        assert_eq!(loaded.config.vocab_size, loaded.tokenizer.vocab_size());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_model_config_applies_custom_dims_and_validates() {
        let default_args = base_args(TrainStageArg::Pretrain);
        let byte_vocab = ByteLevelTokenizer::new().vocab_size();
        let mut expected = ModelConfig::nano();
        expected.vocab_size = byte_vocab;
        assert_eq!(
            resolve_model_config(&default_args, byte_vocab).unwrap(),
            expected
        );

        let mut args = base_args(TrainStageArg::Pretrain);
        args.preset = PresetArg::Small;
        args.model_dims = Some(crate::cli::ModelDimsArg {
            vocab_size: 128,
            d_model: 64,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            max_seq_len: 64,
            rope_theta: 50_000.0,
            tie_embeddings: false,
        });
        let cfg = resolve_model_config(&args, 435).unwrap();
        // Tokenizer vocab always wins so saved models load with the same tokenizer.
        assert_eq!(cfg.vocab_size, 435);
        assert_eq!(cfg.d_model, 64);
        assert_eq!(cfg.n_layers, 2);
        assert_eq!(cfg.n_heads, 4);
        assert_eq!(cfg.n_kv_heads, 2);
        assert_eq!(
            cfg.ffn_dim,
            default_swiglu_hidden_dim(64, CUSTOM_FFN_MULTIPLE_OF)
        );
        assert_eq!(cfg.max_seq_len, 64);
        assert!((cfg.rope_theta - 50_000.0).abs() < 1e-6);
        assert!(!cfg.tie_embeddings);
        assert_eq!(cfg.rms_norm_eps, ModelConfig::small().rms_norm_eps);

        let mut invalid = base_args(TrainStageArg::Pretrain);
        invalid.model_dims = Some(crate::cli::ModelDimsArg {
            vocab_size: 128,
            d_model: 30,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            max_seq_len: 64,
            rope_theta: 10_000.0,
            tie_embeddings: true,
        });
        let err = resolve_model_config(&invalid, 435).unwrap_err();
        assert!(
            format!("{err:#}").contains("invalid model configuration"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn train_validates_scheduler_lora_target_and_dtype_options() {
        for bad_min_lr in [-1e-3_f32, f32::NAN, f32::INFINITY] {
            let mut invalid = base_args(TrainStageArg::Pretrain);
            invalid.min_lr = Some(bad_min_lr);
            let err = validate_train_args(&invalid).unwrap_err();
            assert!(
                format!("{err:#}").contains("--min-lr"),
                "expected --min-lr error for {bad_min_lr}: {err:#}"
            );
        }
        let mut excessive_min_lr = base_args(TrainStageArg::Pretrain);
        excessive_min_lr.min_lr = Some(excessive_min_lr.lr * 2.0);
        let err = validate_train_args(&excessive_min_lr).unwrap_err();
        assert!(format!("{err:#}").contains("--min-lr"), "{err:#}");

        let mut valid_min_lr = base_args(TrainStageArg::Pretrain);
        valid_min_lr.min_lr = Some(0.0);
        assert!(validate_train_args(&valid_min_lr).is_ok());
        valid_min_lr.min_lr = Some(valid_min_lr.lr);
        assert!(validate_train_args(&valid_min_lr).is_ok());

        let mut empty_ckpt = base_args(TrainStageArg::Pretrain);
        empty_ckpt.checkpoint_dir = Some(PathBuf::from("   "));
        let err = validate_train_args(&empty_ckpt).unwrap_err();
        assert!(format!("{err:#}").contains("--checkpoint-dir"), "{err:#}");

        for bad_dropout in [-0.1_f32, 1.0, f32::NAN, f32::INFINITY] {
            let mut invalid = base_args(TrainStageArg::Pretrain);
            invalid.lora_rank = Some(2);
            invalid.lora_dropout = Some(bad_dropout);
            let err = validate_train_args(&invalid).unwrap_err();
            assert!(
                format!("{err:#}").contains("--lora-dropout"),
                "expected --lora-dropout error for {bad_dropout}: {err:#}"
            );
        }
        let mut dropout_without_rank = base_args(TrainStageArg::Pretrain);
        dropout_without_rank.lora_dropout = Some(0.1);
        let err = validate_train_args(&dropout_without_rank).unwrap_err();
        assert!(
            format!("{err:#}").contains("--lora-dropout requires --lora-rank"),
            "{err:#}"
        );

        for bad_targets in ["q_proj,q_proj", "gate_proj", "q_proj,gate_proj", ",,"] {
            let mut invalid = base_args(TrainStageArg::Pretrain);
            invalid.lora_rank = Some(2);
            invalid.lora_target_modules = Some(bad_targets.to_owned());
            let err = validate_train_args(&invalid).unwrap_err();
            assert!(
                format!("{err:#}").contains("--lora-target-modules"),
                "expected --lora-target-modules error for `{bad_targets}`: {err:#}"
            );
        }
        let mut targets_without_rank = base_args(TrainStageArg::Pretrain);
        targets_without_rank.lora_target_modules = Some("q_proj".to_owned());
        let err = validate_train_args(&targets_without_rank).unwrap_err();
        assert!(
            format!("{err:#}").contains("--lora-target-modules requires --lora-rank"),
            "{err:#}"
        );
        let mut valid_targets = base_args(TrainStageArg::Pretrain);
        valid_targets.lora_rank = Some(2);
        valid_targets.lora_dropout = Some(0.1);
        valid_targets.lora_target_modules = Some(" q_proj , v_proj ".to_owned());
        assert!(validate_train_args(&valid_targets).is_ok());
        assert_eq!(
            resolve_lora_target_modules(&valid_targets).unwrap(),
            vec!["q_proj".to_owned(), "v_proj".to_owned()]
        );

        for dtype in [DtypeArg::Bf16, DtypeArg::F16] {
            let mut pretrain = base_args(TrainStageArg::Pretrain);
            pretrain.dtype = Some(dtype);
            assert!(validate_train_args(&pretrain).is_ok());

            let mut diloco = base_args(TrainStageArg::Pretrain);
            diloco.dtype = Some(dtype);
            diloco.diloco = true;
            let err = validate_train_args(&diloco).unwrap_err();
            assert!(format!("{err:#}").contains("--dtype"), "{err:#}");
            assert!(format!("{err:#}").contains("mixed precision"), "{err:#}");

            for stage in [TrainStageArg::Sft, TrainStageArg::Dpo] {
                let mut args = base_args(stage);
                args.dtype = Some(dtype);
                let err = validate_train_args(&args).unwrap_err();
                assert!(format!("{err:#}").contains("--dtype"), "{err:#}");
            }
        }
        let mut f32_sft = base_args(TrainStageArg::Sft);
        f32_sft.dtype = Some(DtypeArg::F32);
        assert!(validate_train_args(&f32_sft).is_ok());
    }

    #[test]
    fn pretrain_respects_batch_size_grad_accum_warmup_and_adamw_fields() {
        let cfg = tiny_config();
        let mut model = TransformerLM::new(cfg.clone(), 42).unwrap();
        let tokenizer = ByteLevelTokenizer::new();
        let seq_len = training_seq_len(cfg.max_seq_len);

        let mut args = base_args(TrainStageArg::Pretrain);
        args.max_steps = 4;
        args.lr = 1e-2;
        args.batch_size = 2;
        args.grad_accum_steps = 2;
        args.warmup_steps = 2;
        args.weight_decay = 0.05;
        args.grad_clip = 0.5;

        let tokens = synthetic_tokens(
            &tokenizer,
            cfg.vocab_size,
            synthetic_token_length(&args, seq_len),
        )
        .unwrap();
        assert!(tokens.len() >= 256);

        let history = train_pretrain(&mut model, &args, &tokens).unwrap();
        assert_eq!(history.len(), 4);
        assert!(
            history
                .iter()
                .all(|m| m.train_loss.is_finite() && m.grad_norm.is_finite() && m.lr.is_finite())
        );
        assert!(
            history[0].lr < history[1].lr,
            "warmup should ramp lr: step0={}, step1={}",
            history[0].lr,
            history[1].lr
        );
    }

    #[test]
    fn pretrain_loop_reduces_loss_and_saves_reloadable_checkpoint() {
        let cfg = tiny_config();
        let mut model = TransformerLM::new(cfg.clone(), 42).unwrap();
        let tokenizer = ByteLevelTokenizer::new();
        let tokens = synthetic_tokens(&tokenizer, cfg.vocab_size, SYNTHETIC_TOKEN_MIN_LEN).unwrap();

        let mut args = base_args(TrainStageArg::Pretrain);
        args.max_steps = 5;
        args.lr = 1e-2;

        let history = train_pretrain(&mut model, &args, &tokens).unwrap();
        assert_eq!(history.len(), 5);
        assert!(history.iter().all(|m| m.train_loss.is_finite()));
        let first_loss = history.first().unwrap().train_loss;
        let last_loss = history.last().unwrap().train_loss;
        assert!(
            last_loss < first_loss,
            "expected pretrain loss to decrease: first={first_loss}, last={last_loss}"
        );

        let out_dir = temp_test_dir("pretrain");
        let out_path = out_dir.join("model.safetensors");
        args.output = Some(out_path.clone());
        save_model_output(&model, &args).unwrap();
        assert!(out_path.exists());

        let loaded = TransformerLM::load_safetensors(&cfg, &out_path).unwrap();
        let probe = &tokens[..8];
        let original = model
            .forward(probe, 1, 8)
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
        let reloaded = loaded
            .forward(probe, 1, 8)
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
        assert_eq!(original.len(), reloaded.len());
        for (a, b) in original.iter().zip(&reloaded) {
            assert!((a - b).abs() < 1e-6, "reloaded logits differ: {a} vs {b}");
        }

        let _ = fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn sft_builds_samples_and_runs_with_finite_metrics() {
        let cfg = tiny_config();
        let tokenizer = ByteLevelTokenizer::new();
        let docs = vec!["BitOS trains local Rust models on edge devices.".to_owned()];
        let samples = build_sft_samples(&docs, &tokenizer, &cfg).unwrap();
        assert_ne!(samples.len(), 0);
        for sample in &samples {
            assert_ne!(sample.input_ids.len(), 0);
            assert!(sample.input_ids.len() <= cfg.max_seq_len);
            assert!(sample.input_ids.iter().all(|&id| id < cfg.vocab_size));
            assert!(
                sample
                    .targets
                    .iter()
                    .any(|&target| target != SFT_IGNORE_INDEX),
                "assistant targets should be trained"
            );
        }

        let mut model = TransformerLM::new(cfg, 42).unwrap();
        let mut args = base_args(TrainStageArg::Sft);
        args.max_steps = 2;
        args.lr = 1e-2;
        args.warmup_steps = 2;
        args.weight_decay = 0.05;
        args.grad_clip = 0.5;
        let history = train_sft(&mut model, &args, &samples).unwrap();
        assert_eq!(history.len(), 2);
        assert!(
            history
                .iter()
                .all(|m| m.loss.is_finite() && m.grad_norm.is_finite() && m.lr.is_finite())
        );
        assert!(
            history[0].lr < history[1].lr,
            "SFT warmup should ramp lr: step0={}, step1={}",
            history[0].lr,
            history[1].lr
        );
    }

    #[test]
    fn dpo_builds_examples_and_runs_with_finite_metrics() {
        let cfg = tiny_config();
        let tokenizer = ByteLevelTokenizer::new();
        let docs = vec!["BitOS Intelligence is a local-first Rust AI.".to_owned()];
        let examples = build_dpo_examples(&docs, &tokenizer, &cfg).unwrap();
        assert_ne!(examples.len(), 0);
        for example in &examples {
            assert_ne!(example.prompt_ids.len(), 0);
            assert_ne!(example.chosen_ids.len(), 0);
            assert_ne!(example.rejected_ids.len(), 0);
            assert_ne!(example.chosen_ids, example.rejected_ids);
            assert!(example.prompt_ids.len() + example.chosen_ids.len() - 1 <= cfg.max_seq_len);
            assert!(example.prompt_ids.len() + example.rejected_ids.len() - 1 <= cfg.max_seq_len);
            for ids in [
                &example.prompt_ids,
                &example.chosen_ids,
                &example.rejected_ids,
            ] {
                assert!(ids.iter().all(|&id| id < cfg.vocab_size));
            }
        }

        let mut model = TransformerLM::new(cfg, 42).unwrap();
        let mut args = base_args(TrainStageArg::Dpo);
        args.max_steps = 2;
        args.lr = 1e-2;
        args.weight_decay = 0.05;
        args.grad_clip = 0.5;
        let history = train_dpo(&mut model, &args, &examples).unwrap();
        assert_eq!(history.len(), 2);
        assert!(
            history
                .iter()
                .all(|m| m.loss.is_finite() && m.reward_margin.is_finite())
        );
    }

    #[test]
    fn diloco_round_updates_model_with_finite_metrics() {
        let cfg = tiny_config();
        let mut model = TransformerLM::new(cfg.clone(), 42).unwrap();
        let before = model.parameters()[0].data().to_vec_f32().unwrap();
        let tokenizer = ByteLevelTokenizer::new();
        let tokens = synthetic_tokens(&tokenizer, cfg.vocab_size, SYNTHETIC_TOKEN_MIN_LEN).unwrap();

        let mut args = base_args(TrainStageArg::Pretrain);
        args.diloco = true;
        args.max_steps = 2;
        args.lr = 1e-2;
        args.batch_size = 2;
        args.weight_decay = 0.05;
        args.grad_clip = 0.5;
        let summary = train_diloco(&mut model, &args, &tokens).unwrap();

        assert!(summary.local_final_loss.is_finite());
        assert_eq!(summary.local_steps, 2);
        assert!(summary.pseudo_grad_norm.is_finite());
        assert!(summary.compressed_bytes > 0);
        assert!(summary.round.mean_pseudo_grad_norm.is_finite());
        assert!(summary.round.outer_update_norm.is_finite());
        assert!(summary.round.momentum_norm.is_finite());

        let after = model.parameters()[0].data().to_vec_f32().unwrap();
        assert_ne!(
            before, after,
            "DiLoCo outer round should update model weights"
        );
    }

    #[test]
    fn diloco_respects_inner_steps_and_codec_sizes() {
        let cfg = tiny_config();
        let tokenizer = ByteLevelTokenizer::new();
        let tokens = synthetic_tokens(&tokenizer, cfg.vocab_size, SYNTHETIC_TOKEN_MIN_LEN).unwrap();

        let mut inner_args = base_args(TrainStageArg::Pretrain);
        inner_args.diloco = true;
        inner_args.max_steps = 5;
        inner_args.diloco_inner_steps = Some(3);
        inner_args.lr = 1e-2;
        let mut model = TransformerLM::new(cfg.clone(), 42).unwrap();
        let summary = train_diloco(&mut model, &inner_args, &tokens).unwrap();
        assert_eq!(summary.local_steps, 3);
        assert!(summary.local_final_loss.is_finite());
        assert!(summary.compressed_bytes > 0);
        assert!(summary.round.outer_update_norm.is_finite());

        let mut bytes_by_codec = Vec::new();
        for codec in [
            ActivationCodecArg::F32,
            ActivationCodecArg::F16,
            ActivationCodecArg::Int8,
        ] {
            let mut args = base_args(TrainStageArg::Pretrain);
            args.diloco = true;
            args.max_steps = 2;
            args.lr = 1e-2;
            args.diloco_codec = codec;
            let mut model = TransformerLM::new(cfg.clone(), 42).unwrap();
            let summary = train_diloco(&mut model, &args, &tokens).unwrap();
            assert_eq!(summary.local_steps, 2);
            assert!(summary.local_final_loss.is_finite());
            bytes_by_codec.push((codec, summary.compressed_bytes));
        }
        assert!(
            bytes_by_codec[0].1 > bytes_by_codec[1].1 && bytes_by_codec[1].1 > bytes_by_codec[2].1,
            "expected F32 > F16 > Int8 compressed sizes, got {bytes_by_codec:?}"
        );
    }

    fn lora_test_config() -> ModelConfig {
        ModelConfig {
            vocab_size: 64,
            d_model: 16,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 1,
            ffn_dim: 32,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn lora_pretrain_updates_only_adapters_and_merges_saveable_weights() {
        let cfg = lora_test_config();
        let base = TransformerLM::new(cfg.clone(), 42).unwrap();
        let original_q = base.layers[0]
            .attn
            .q_proj
            .weight
            .data()
            .to_vec_f32()
            .unwrap();
        let original_emb = base.tok_embeddings.weight.data().to_vec_f32().unwrap();
        let base_params = base.num_parameters();

        let mut lora = LoraModel::new(&base, 2, 4.0, &default_lora_target_modules(), 0.0).unwrap();
        let trainable_params: usize = lora
            .trainable_parameters()
            .iter()
            .map(|param| param.data().numel())
            .sum();
        assert!(
            trainable_params < base_params,
            "adapter params ({trainable_params}) should be far smaller than base ({base_params})"
        );

        let tokens: Vec<usize> = (0..48).map(|i| (i % 31) + 1).collect();
        let probe = &tokens[..8];
        let base_logits = base
            .forward(probe, 1, 8)
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
        let initial_lora_logits = lora
            .forward(probe, 1, 8, 0)
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
        assert_eq!(base_logits.len(), initial_lora_logits.len());
        for (base_val, lora_val) in base_logits.iter().zip(&initial_lora_logits) {
            assert!(
                (base_val - lora_val).abs() < 1e-4,
                "zero-init LoRA should match base forward: {base_val} vs {lora_val}"
            );
        }

        let initial_b = lora.adapters[0]
            .attn
            .q
            .as_ref()
            .unwrap()
            .lora_b
            .data()
            .to_vec_f32()
            .unwrap();
        assert!(initial_b.iter().all(|&value| value == 0.0));

        let mut args = base_args(TrainStageArg::Pretrain);
        args.lora_rank = Some(2);
        args.max_steps = 5;
        args.lr = 1e-2;
        args.warmup_steps = 2;
        args.weight_decay = 0.05;
        args.grad_clip = 0.5;
        let losses = train_lora_pretrain(&mut lora, &args, &tokens, cfg.max_seq_len).unwrap();
        assert_eq!(losses.len(), 5);
        assert!(losses.iter().all(|loss| loss.is_finite()));

        let trained_b = lora.adapters[0]
            .attn
            .q
            .as_ref()
            .unwrap()
            .lora_b
            .data()
            .to_vec_f32()
            .unwrap();
        assert!(
            trained_b.iter().any(|value| value.abs() > 0.0),
            "expected lora_b to be updated during training"
        );

        // Frozen base model weights must remain unchanged.
        assert_eq!(
            base.layers[0]
                .attn
                .q_proj
                .weight
                .data()
                .to_vec_f32()
                .unwrap(),
            original_q
        );
        assert_eq!(
            base.tok_embeddings.weight.data().to_vec_f32().unwrap(),
            original_emb
        );

        let mut merged = base.clone();
        lora.merge_into_model(&mut merged).unwrap();
        let merged_q = merged.layers[0]
            .attn
            .q_proj
            .weight
            .data()
            .to_vec_f32()
            .unwrap();
        assert_ne!(merged_q, original_q);
        assert_eq!(
            merged.tok_embeddings.weight.data().to_vec_f32().unwrap(),
            original_emb
        );

        let out_dir = temp_test_dir("lora_pretrain");
        let out_path = out_dir.join("lora_merged.safetensors");
        let mut save_args = args;
        save_args.output = Some(out_path.clone());
        save_model_output(&merged, &save_args).unwrap();
        assert!(out_path.exists());
        let loaded = TransformerLM::load_safetensors(&cfg, &out_path).unwrap();
        let merged_logits = merged
            .forward(probe, 1, 8)
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
        let loaded_logits = loaded
            .forward(probe, 1, 8)
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
        assert_eq!(merged_logits.len(), loaded_logits.len());
        for (merged_val, loaded_val) in merged_logits.iter().zip(&loaded_logits) {
            assert!(
                (merged_val - loaded_val).abs() < 1e-5,
                "reloaded merged logits differ: {merged_val} vs {loaded_val}"
            );
        }
        let _ = fs::remove_dir_all(&out_dir);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn lora_target_subset_limits_params_exports_and_merges_only_selected() {
        let cfg = lora_test_config();
        let base = TransformerLM::new(cfg.clone(), 42).unwrap();
        let all_targets = default_lora_target_modules();
        let only_q = vec!["q_proj".to_owned()];

        let all_lora = LoraModel::new(&base, 2, 4.0, &all_targets, 0.0).unwrap();
        let mut lora = LoraModel::new(&base, 2, 4.0, &only_q, 0.0).unwrap();
        let all_params: usize = all_lora
            .trainable_parameters()
            .iter()
            .map(|param| param.data().numel())
            .sum();
        let subset_params: usize = lora
            .trainable_parameters()
            .iter()
            .map(|param| param.data().numel())
            .sum();
        assert!(
            subset_params < all_params,
            "q-only adapters ({subset_params}) must be smaller than all targets ({all_params})"
        );
        assert_eq!(lora.trainable_parameters().len(), 2);
        assert_eq!(all_lora.trainable_parameters().len(), 8);

        let forward_numels: Vec<usize> = lora
            .trainable_parameters()
            .iter()
            .map(|param| param.data().numel())
            .collect();
        let backward_numels: Vec<usize> = lora
            .trainable_parameters_mut()
            .iter()
            .map(|param| param.data().numel())
            .collect();
        assert_eq!(forward_numels, backward_numels);

        let tokens: Vec<usize> = (0..48).map(|i| (i % 31) + 1).collect();
        let mut args = base_args(TrainStageArg::Pretrain);
        args.lora_rank = Some(2);
        args.lora_target_modules = Some("q_proj".to_owned());
        args.lora_dropout = Some(0.1);
        args.max_steps = 3;
        args.lr = 1e-2;
        assert!(validate_train_args(&args).is_ok());
        let losses = train_lora_pretrain(&mut lora, &args, &tokens, cfg.max_seq_len).unwrap();
        assert_eq!(losses.len(), 3);
        assert!(losses.iter().all(|loss| loss.is_finite()));

        let adapter = lora.to_lora_adapter("q-only".to_owned()).unwrap();
        assert_eq!(adapter.modules().len(), cfg.n_layers);
        for layer_idx in 0..cfg.n_layers {
            let module = format!("model.layers.{layer_idx}.self_attn.q_proj.weight");
            assert!(adapter.tensors.contains_key(&format!("{module}.lora_a")));
            assert!(adapter.tensors.contains_key(&format!("{module}.lora_b")));
            for other in ["k_proj", "v_proj", "o_proj"] {
                let module = format!("model.layers.{layer_idx}.self_attn.{other}.weight");
                assert!(!adapter.tensors.contains_key(&format!("{module}.lora_a")));
                assert!(!adapter.tensors.contains_key(&format!("{module}.lora_b")));
            }
        }

        let mut merged = base.clone();
        lora.merge_into_model(&mut merged).unwrap();
        assert_ne!(
            manual_weight_after(&merged, 0, "q_proj"),
            manual_weight_before(&base, 0, "q_proj")
                .to_vec_f32()
                .unwrap()
        );
        for proj in ["k_proj", "v_proj", "o_proj"] {
            assert_eq!(
                manual_weight_after(&merged, 0, proj),
                manual_weight_before(&base, 0, proj).to_vec_f32().unwrap(),
                "unselected `{proj}` weight must stay untouched by merge"
            );
        }

        assert!(LoraModel::new(&base, 2, 4.0, &[], 0.0).is_err());
        assert!(
            LoraModel::new(
                &base,
                2,
                4.0,
                &["q_proj".to_owned(), "q_proj".to_owned()],
                0.0
            )
            .is_err()
        );
        assert!(LoraModel::new(&base, 2, 4.0, &["gate_proj".to_owned()], 0.0).is_err());
        assert!(LoraModel::new(&base, 2, 4.0, &only_q, 1.0).is_err());
    }

    #[test]
    fn lora_sft_trains_finite_and_rejects_invalid_configs() {
        let cfg = lora_test_config();
        let model = TransformerLM::new(cfg, 42).unwrap();
        let samples = vec![
            SftSample {
                input_ids: vec![1, 2, 3, 4, 5, 6],
                targets: vec![SFT_IGNORE_INDEX, SFT_IGNORE_INDEX, 4, 5, 6, 0],
            },
            SftSample {
                input_ids: vec![2, 3, 4, 5],
                targets: vec![3, 4, 5, 0],
            },
        ];

        let mut lora = LoraModel::new(&model, 2, 4.0, &default_lora_target_modules(), 0.0).unwrap();
        let mut args = base_args(TrainStageArg::Sft);
        args.lora_rank = Some(2);
        args.max_steps = 3;
        args.lr = 1e-2;
        args.warmup_steps = 2;
        args.weight_decay = 0.05;
        args.grad_clip = 0.5;
        let losses = train_lora_sft(&mut lora, &args, &samples).unwrap();
        assert_eq!(losses.len(), 3);
        assert!(losses.iter().all(|loss| loss.is_finite()));

        assert!(LoraModel::new(&model, 0, 4.0, &default_lora_target_modules(), 0.0).is_err());

        let bad_sample = vec![SftSample {
            input_ids: vec![1, 2],
            targets: vec![2],
        }];
        let mut bad_lora =
            LoraModel::new(&model, 2, 4.0, &default_lora_target_modules(), 0.0).unwrap();
        assert!(train_lora_sft(&mut bad_lora, &args, &bad_sample).is_err());

        let mut invalid = base_args(TrainStageArg::Pretrain);
        invalid.lora_rank = Some(0);
        assert!(validate_train_args(&invalid).is_err());
        assert!(run_train(&invalid).is_err());

        let mut invalid = base_args(TrainStageArg::Pretrain);
        invalid.lora_rank = Some(2);
        invalid.diloco = true;
        assert!(validate_train_args(&invalid).is_err());

        let mut invalid = base_args(TrainStageArg::Dpo);
        invalid.lora_rank = Some(2);
        assert!(validate_train_args(&invalid).is_err());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn lora_adapter_export_names_modules_matches_scaling_and_writes_btla() {
        let cfg = lora_test_config();
        let base = TransformerLM::new(cfg.clone(), 42).unwrap();
        let mut lora = LoraModel::new(&base, 2, 4.0, &default_lora_target_modules(), 0.0).unwrap();
        let tokens: Vec<usize> = (0..48).map(|i| (i % 31) + 1).collect();
        let mut args = base_args(TrainStageArg::Pretrain);
        args.lora_rank = Some(2);
        args.max_steps = 5;
        args.lr = 1e-2;
        train_lora_pretrain(&mut lora, &args, &tokens, cfg.max_seq_len).unwrap();

        let adapter = lora.to_lora_adapter("bitos-test-lora".to_owned()).unwrap();
        assert_eq!(adapter.id, "bitos-test-lora");
        assert_eq!(adapter.rank, 2);
        assert_eq!(adapter.base_model, None);
        assert!((adapter.alpha - 4.0).abs() < 1e-6);
        assert!(
            (adapter.scaling() - lora.scaling).abs() < 1e-6,
            "adapter scaling {} must match LoRA model scaling {}",
            adapter.scaling(),
            lora.scaling
        );
        let modules = adapter.modules();
        assert_eq!(modules.len(), cfg.n_layers * 4);
        for layer_idx in 0..cfg.n_layers {
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                let module = format!("model.layers.{layer_idx}.self_attn.{proj}.weight");
                assert!(
                    adapter.tensors.contains_key(&format!("{module}.lora_a")),
                    "missing lora_a tensor for `{module}`"
                );
                assert!(
                    adapter.tensors.contains_key(&format!("{module}.lora_b")),
                    "missing lora_b tensor for `{module}`"
                );
            }
        }

        let bytes = adapter.encode(ActivationCodec::F32).unwrap();
        let decoded = LoraAdapter::decode(&bytes).unwrap();
        assert_eq!(decoded.id, adapter.id);
        assert_eq!(decoded.rank, adapter.rank);
        assert_eq!(decoded.alpha, adapter.alpha);
        assert_eq!(decoded.modules(), modules);
        for (key, tensor) in &adapter.tensors {
            let decoded_values = decoded.tensors[key].to_vec_f32().unwrap();
            let original_values = tensor.to_vec_f32().unwrap();
            assert_eq!(
                decoded_values, original_values,
                "roundtrip mismatch for {key}"
            );
        }

        // Single-adapter linear merge + dense delta application must equal LoraModel::merge_into_model.
        let merged = merge_linear(&[decoded], &LinearMergeConfig::default()).unwrap();
        let mut manual = base.clone();
        lora.merge_into_model(&mut manual).unwrap();
        for layer_idx in 0..cfg.n_layers {
            for (proj, name) in [
                ("q_proj", "q_proj"),
                ("k_proj", "k_proj"),
                ("v_proj", "v_proj"),
                ("o_proj", "o_proj"),
            ] {
                let module = format!("model.layers.{layer_idx}.self_attn.{proj}.weight");
                let delta = merged.deltas.get(&module).unwrap();
                let base_weight = manual_weight_before(&base, layer_idx, name);
                let expected = manual_weight_after(&manual, layer_idx, name);
                let applied = base_weight.add(delta).unwrap().to_vec_f32().unwrap();
                assert_eq!(applied.len(), expected.len());
                for (got, want) in applied.iter().zip(&expected) {
                    assert!(
                        (got - want).abs() < 1e-5,
                        "merge mismatch for `{module}`: {got} vs {want}"
                    );
                }
            }
        }

        let out_dir = temp_test_dir("lora_adapter_export");
        let adapter_path = out_dir.join("nested/adapter.btla");
        let mut export_args = args;
        export_args.adapter_out = Some(adapter_path.clone());
        export_args.adapter_id = "  bitos-test-lora  ".to_owned();
        export_lora_adapter(&lora, &export_args).unwrap();
        assert!(adapter_path.exists());
        let written = fs::read(&adapter_path).unwrap();
        let decoded_written = LoraAdapter::decode(&written).unwrap();
        assert_eq!(decoded_written.id, "bitos-test-lora");
        assert_eq!(decoded_written.modules().len(), cfg.n_layers * 4);
        let _ = fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn lora_custom_alpha_controls_scaling_and_exported_adapter() {
        let cfg = lora_test_config();
        let base = TransformerLM::new(cfg.clone(), 42).unwrap();
        let mut lora = LoraModel::new(&base, 2, 8.0, &default_lora_target_modules(), 0.0).unwrap();
        assert!((lora.alpha - 8.0).abs() < 1e-6);
        assert!((lora.scaling - 4.0).abs() < 1e-6);

        let tokens: Vec<usize> = (0..48).map(|i| (i % 31) + 1).collect();
        let mut args = base_args(TrainStageArg::Pretrain);
        args.lora_rank = Some(2);
        args.lora_alpha = Some(8.0);
        args.max_steps = 5;
        args.lr = 1e-2;
        train_lora_pretrain(&mut lora, &args, &tokens, cfg.max_seq_len).unwrap();

        let adapter = lora.to_lora_adapter("custom-alpha".to_owned()).unwrap();
        assert_eq!(adapter.rank, 2);
        assert!((adapter.alpha - 8.0).abs() < 1e-6);
        assert!((adapter.scaling() - 4.0).abs() < 1e-6);

        // Merged weights must use alpha / rank = 4.0, not the default 2.0 scaling.
        let mut merged = base.clone();
        lora.merge_into_model(&mut merged).unwrap();
        let merged_q = merged.layers[0]
            .attn
            .q_proj
            .weight
            .data()
            .to_vec_f32()
            .unwrap();
        let expected_scaled = merge_lora_weight(lora.adapters[0].attn.q.as_ref().unwrap(), 4.0)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let default_scaled = merge_lora_weight(lora.adapters[0].attn.q.as_ref().unwrap(), 2.0)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        assert_eq!(merged_q, expected_scaled);
        assert_ne!(merged_q, default_scaled);

        assert!(LoraModel::new(&base, 2, 0.0, &default_lora_target_modules(), 0.0).is_err());
        assert!(LoraModel::new(&base, 2, -4.0, &default_lora_target_modules(), 0.0).is_err());
        assert!(LoraModel::new(&base, 2, f32::NAN, &default_lora_target_modules(), 0.0).is_err());
    }

    fn manual_weight_before(base: &TransformerLM, layer_idx: usize, proj: &str) -> Tensor {
        let attn = &base.layers[layer_idx].attn;
        let weight = match proj {
            "q_proj" => &attn.q_proj.weight,
            "k_proj" => &attn.k_proj.weight,
            "v_proj" => &attn.v_proj.weight,
            "o_proj" => &attn.o_proj.weight,
            other => panic!("unexpected projection {other}"),
        };
        weight.data().clone()
    }

    fn manual_weight_after(model: &TransformerLM, layer_idx: usize, proj: &str) -> Vec<f32> {
        let attn = &model.layers[layer_idx].attn;
        let weight = match proj {
            "q_proj" => &attn.q_proj.weight,
            "k_proj" => &attn.k_proj.weight,
            "v_proj" => &attn.v_proj.weight,
            "o_proj" => &attn.o_proj.weight,
            other => panic!("unexpected projection {other}"),
        };
        weight.data().to_vec_f32().unwrap()
    }

    #[test]
    fn train_validates_lora_adapter_export_args() {
        let mut args = base_args(TrainStageArg::Pretrain);
        args.adapter_out = Some(PathBuf::from("adapter.btla"));
        let err = validate_train_args(&args).unwrap_err();
        assert!(
            format!("{err:#}").contains("--adapter-out requires --lora-rank"),
            "{err:#}"
        );
        assert!(run_train(&args).is_err());

        args.lora_rank = Some(2);
        args.adapter_id = "   ".to_owned();
        let err = validate_train_args(&args).unwrap_err();
        assert!(
            format!("{err:#}").contains("--adapter-id must not be empty"),
            "{err:#}"
        );

        args.adapter_id = "ok-lora".to_owned();
        assert!(validate_train_args(&args).is_ok());

        let mut dpo = base_args(TrainStageArg::Dpo);
        dpo.lora_rank = Some(2);
        dpo.adapter_out = Some(PathBuf::from("adapter.btla"));
        assert!(validate_train_args(&dpo).is_err());
    }

    #[test]
    fn train_validates_lora_alpha_and_diloco_overrides() {
        let mut args = base_args(TrainStageArg::Pretrain);
        args.lora_rank = Some(2);
        args.lora_alpha = Some(8.0);
        assert!(validate_train_args(&args).is_ok());

        for bad_alpha in [0.0_f32, -1.0, f32::NAN, f32::INFINITY] {
            let mut invalid = base_args(TrainStageArg::Pretrain);
            invalid.lora_rank = Some(2);
            invalid.lora_alpha = Some(bad_alpha);
            let err = validate_train_args(&invalid).unwrap_err();
            assert!(
                format!("{err:#}").contains("--lora-alpha"),
                "expected --lora-alpha error for {bad_alpha}: {err:#}"
            );
        }

        let mut alpha_without_rank = base_args(TrainStageArg::Pretrain);
        alpha_without_rank.lora_alpha = Some(8.0);
        let err = validate_train_args(&alpha_without_rank).unwrap_err();
        assert!(
            format!("{err:#}").contains("--lora-alpha requires --lora-rank"),
            "{err:#}"
        );

        let mut diloco = base_args(TrainStageArg::Pretrain);
        diloco.diloco = true;
        diloco.diloco_inner_steps = Some(3);
        assert!(validate_train_args(&diloco).is_ok());

        let mut zero_inner = base_args(TrainStageArg::Pretrain);
        zero_inner.diloco = true;
        zero_inner.diloco_inner_steps = Some(0);
        let err = validate_train_args(&zero_inner).unwrap_err();
        assert!(
            format!("{err:#}").contains("--diloco-inner-steps must be greater than 0"),
            "{err:#}"
        );

        let mut inner_without_diloco = base_args(TrainStageArg::Pretrain);
        inner_without_diloco.diloco_inner_steps = Some(3);
        let err = validate_train_args(&inner_without_diloco).unwrap_err();
        assert!(
            format!("{err:#}").contains("--diloco-inner-steps requires --diloco"),
            "{err:#}"
        );

        for codec in [
            ActivationCodecArg::F32,
            ActivationCodecArg::F16,
            ActivationCodecArg::Int8,
        ] {
            let mut codec_args = base_args(TrainStageArg::Pretrain);
            codec_args.diloco = true;
            codec_args.diloco_codec = codec;
            assert!(validate_train_args(&codec_args).is_ok());
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn trained_lora_adapter_roundtrips_through_lora_merge_cli() {
        let cfg = lora_test_config();
        let base = TransformerLM::new(cfg.clone(), 42).unwrap();
        let mut lora = LoraModel::new(&base, 2, 4.0, &default_lora_target_modules(), 0.0).unwrap();
        let tokens: Vec<usize> = (0..48).map(|i| (i % 31) + 1).collect();
        let mut args = base_args(TrainStageArg::Pretrain);
        args.lora_rank = Some(2);
        args.max_steps = 5;
        args.lr = 1e-2;
        train_lora_pretrain(&mut lora, &args, &tokens, cfg.max_seq_len).unwrap();

        let adapter = lora.to_lora_adapter("roundtrip-lora".to_owned()).unwrap();
        let bytes = adapter.encode(ActivationCodec::F32).unwrap();

        let dir = temp_test_dir("lora_merge_roundtrip");
        let base_path = dir.join("base.safetensors");
        let mut base_meta = BTreeMap::new();
        cfg.insert_safetensors_metadata(&mut base_meta).unwrap();
        base.save_safetensors(&base_path, &base_meta).unwrap();

        let adapter_path = dir.join("roundtrip.btla");
        fs::write(&adapter_path, bytes).unwrap();
        let merged_path = dir.join("merged.safetensors");
        let delta_path = dir.join("delta.safetensors");
        let merge_args = LoraMergeArgs {
            input: vec![adapter_path],
            method: LoraMergeMethodArg::Linear,
            weights: None,
            no_normalize: false,
            density: 0.2,
            dropout: 0.9,
            seed: 42,
            base_model: Some(base_path),
            output: merged_path.clone(),
            delta_out: Some(delta_path),
            json: false,
        };
        let summary = crate::cmd_lora::run_lora_merge(&merge_args).unwrap();
        assert_eq!(summary.source_adapters, vec!["roundtrip-lora"]);
        assert_eq!(summary.modules, cfg.n_layers * 4);

        let (loaded_cfg, merged_model) = load_safetensors_auto(&merged_path).unwrap();
        assert_eq!(loaded_cfg, cfg);
        let mut manual = base.clone();
        lora.merge_into_model(&mut manual).unwrap();
        for layer_idx in 0..cfg.n_layers {
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                let actual = manual_weight_after(&merged_model, layer_idx, proj);
                let expected = manual_weight_after(&manual, layer_idx, proj);
                assert_eq!(actual.len(), expected.len());
                for (got, want) in actual.iter().zip(&expected) {
                    assert!(
                        (got - want).abs() < 1e-5,
                        "roundtrip mismatch layer {layer_idx} {proj}: {got} vs {want}"
                    );
                }
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn invalid_args_and_missing_resume_return_errors() {
        let mut args = base_args(TrainStageArg::Pretrain);
        args.max_steps = 0;
        assert!(run_train(&args).is_err());

        let mut args = base_args(TrainStageArg::Pretrain);
        args.lr = 0.0;
        assert!(run_train(&args).is_err());

        let mut args = base_args(TrainStageArg::Pretrain);
        args.lr = f32::NAN;
        assert!(run_train(&args).is_err());

        let dir = temp_test_dir("missing_resume");
        let mut args = base_args(TrainStageArg::Pretrain);
        args.resume = Some(dir.join("missing.safetensors"));
        assert!(run_train(&args).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "parquet")]
    const PARQUET_TRAIN_ROW_ONE: &str = "BitOS Intelligence local first Rust AI.";
    #[cfg(feature = "parquet")]
    const PARQUET_TRAIN_ROW_TWO: &str = "BitOS trains small local models on edge devices.";
    #[cfg(feature = "parquet")]
    const PARQUET_TRAIN_ROW_THREE: &str = "BitOS encodes text corpora with a byte tokenizer.";

    #[cfg(feature = "parquet")]
    #[test]
    fn parquet_file_docs_pretrain_tokens_and_bin_shard_paths() {
        use bitos_ai_data::ShardWriter;

        let dir = unique_temp_test_dir("parquet_file");
        let parquet_path = dir.join("corpus.parquet");
        let rows = [
            PARQUET_TRAIN_ROW_ONE,
            PARQUET_TRAIN_ROW_TWO,
            PARQUET_TRAIN_ROW_THREE,
            PARQUET_TRAIN_ROW_ONE,
        ];
        bitos_ai_data::write_uncompressed_text_parquet(&parquet_path, "text", &rows).unwrap();

        let docs = load_text_docs(&parquet_path).unwrap();
        assert_eq!(
            docs,
            rows.iter().map(|row| (*row).to_owned()).collect::<Vec<_>>()
        );

        let explicit = load_text_docs_with_parquet_column(&parquet_path, Some("text")).unwrap();
        assert_eq!(explicit, docs);
        let err = load_text_docs_with_parquet_column(&parquet_path, Some("missing"))
            .err()
            .unwrap();
        let message = format!("{err:#}");
        assert!(message.contains("corpus.parquet"), "{message}");

        let tokenizer = ByteLevelTokenizer::new();
        let tokens =
            load_pretrain_tokens(&parquet_path, &tokenizer, tokenizer.vocab_size()).unwrap();
        assert_eq!(tokens, encode_docs(&docs, &tokenizer).unwrap());
        assert!(tokens.len() > 32);

        // .bin shard input stays on the mmap shard path.
        let shard_path = dir.join("tokens.bin");
        let shard_docs: Vec<&str> = rows.iter().copied().cycle().take(6).collect();
        let meta = ShardWriter::write_from_docs(
            &shard_path,
            "source=test;license=Apache-2.0",
            &tokenizer,
            shard_docs,
            None,
        )
        .unwrap();
        let shard_tokens =
            load_pretrain_tokens(&shard_path, &tokenizer, tokenizer.vocab_size()).unwrap();
        assert_eq!(shard_tokens.len(), meta.token_count);
        assert_ne!(shard_tokens, tokens);
        // A directory with a .bin shard keeps preferring the shard over parquet files.
        let shard_dir = dir.join("shard-dir");
        fs::create_dir_all(&shard_dir).unwrap();
        fs::copy(&shard_path, shard_dir.join("a.bin")).unwrap();
        fs::copy(&parquet_path, shard_dir.join("b.parquet")).unwrap();
        let dir_tokens =
            load_pretrain_tokens(&shard_dir, &tokenizer, tokenizer.vocab_size()).unwrap();
        assert_eq!(dir_tokens.len(), meta.token_count);

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "parquet")]
    #[test]
    fn parquet_directory_docs_combines_parquet_and_text_and_works_alone() {
        let dir = unique_temp_test_dir("parquet_dir");
        let input = dir.join("corpus");
        fs::create_dir_all(input.join("nested")).unwrap();
        fs::create_dir_all(input.join(".git")).unwrap();
        fs::write(input.join("a.txt"), format!("{PARQUET_TRAIN_ROW_ONE}\n")).unwrap();
        bitos_ai_data::write_uncompressed_text_parquet(
            &input.join("nested").join("first.parquet"),
            "text",
            &[PARQUET_TRAIN_ROW_TWO],
        )
        .unwrap();
        bitos_ai_data::write_uncompressed_text_parquet(
            &input.join("z.parquet"),
            "body",
            &[PARQUET_TRAIN_ROW_THREE],
        )
        .unwrap();
        fs::write(
            input.join(".git").join("ignored.parquet"),
            b"not a parquet file",
        )
        .unwrap();

        let docs = load_text_docs(&input).unwrap();
        assert_eq!(
            docs,
            vec![
                PARQUET_TRAIN_ROW_ONE.to_owned(),
                PARQUET_TRAIN_ROW_TWO.to_owned(),
                PARQUET_TRAIN_ROW_THREE.to_owned(),
            ]
        );

        let only = dir.join("only-parquet");
        fs::create_dir_all(only.join("nested")).unwrap();
        let rows = [
            PARQUET_TRAIN_ROW_ONE,
            PARQUET_TRAIN_ROW_TWO,
            PARQUET_TRAIN_ROW_THREE,
            PARQUET_TRAIN_ROW_ONE,
        ];
        bitos_ai_data::write_uncompressed_text_parquet(
            &only.join("nested").join("a.parquet"),
            "content",
            &rows,
        )
        .unwrap();
        let only_docs = load_text_docs(&only).unwrap();
        assert_eq!(
            only_docs,
            rows.iter().map(|row| (*row).to_owned()).collect::<Vec<_>>()
        );

        let tokenizer = ByteLevelTokenizer::new();
        let tokens = load_pretrain_tokens(&only, &tokenizer, tokenizer.vocab_size()).unwrap();
        assert!(tokens.len() > 32);

        // Explicit column selection applies to every parquet file in a directory.
        let explicit_dir = dir.join("explicit");
        fs::create_dir_all(&explicit_dir).unwrap();
        bitos_ai_data::write_uncompressed_text_parquet(
            &explicit_dir.join("one.parquet"),
            "body",
            &[PARQUET_TRAIN_ROW_TWO],
        )
        .unwrap();
        assert_eq!(
            load_text_docs_with_parquet_column(&explicit_dir, Some("body")).unwrap(),
            vec![PARQUET_TRAIN_ROW_TWO.to_owned()]
        );
        assert!(load_text_docs_with_parquet_column(&explicit_dir, Some("missing")).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "parquet")]
    #[test]
    fn run_train_accepts_parquet_data_for_pretrain_sft_and_dpo() {
        let dir = unique_temp_test_dir("parquet_e2e");
        let parquet_path = dir.join("corpus.parquet");
        let rows = [
            PARQUET_TRAIN_ROW_ONE,
            PARQUET_TRAIN_ROW_TWO,
            PARQUET_TRAIN_ROW_THREE,
            PARQUET_TRAIN_ROW_ONE,
        ];
        bitos_ai_data::write_uncompressed_text_parquet(&parquet_path, "text", &rows).unwrap();

        for stage in [
            TrainStageArg::Pretrain,
            TrainStageArg::Sft,
            TrainStageArg::Dpo,
        ] {
            let mut args = base_args(stage);
            args.max_steps = 1;
            args.lr = 1e-2;
            args.data = Some(parquet_path.clone());
            let output = dir.join(format!("model-{stage:?}.safetensors"));
            args.output = Some(output.clone());
            run_train(&args).unwrap();
            assert!(output.exists(), "missing output for {stage:?}");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(not(feature = "parquet"))]
    #[test]
    fn parquet_input_without_feature_reports_rebuild_hint_and_dirs_ignore_parquet() {
        let dir = unique_temp_test_dir("parquet_off");
        let input = dir.join("corpus.parquet");
        fs::write(&input, b"placeholder").unwrap();

        let err = load_text_docs(&input).err().unwrap();
        let message = format!("{err:#}");
        assert!(
            message
                .contains("Parquet input requires rebuilding `bitos-ai` with `--features parquet`"),
            "{message}"
        );
        assert!(message.contains("corpus.parquet"), "{message}");

        let tokenizer = ByteLevelTokenizer::new();
        assert!(load_pretrain_tokens(&input, &tokenizer, tokenizer.vocab_size()).is_err());
        let mut args = base_args(TrainStageArg::Sft);
        args.data = Some(input.clone());
        assert!(run_train(&args).is_err());

        // Directories keep ignoring parquet files and still read regular text files.
        let mixed = dir.join("mixed");
        fs::create_dir_all(&mixed).unwrap();
        let row = "BitOS Intelligence local first Rust AI.";
        fs::write(mixed.join("a.txt"), format!("{row}\n")).unwrap();
        fs::write(mixed.join("b.parquet"), b"placeholder").unwrap();
        assert_eq!(load_text_docs(&mixed).unwrap(), vec![row.to_owned()]);

        let _ = fs::remove_dir_all(&dir);
    }
}
