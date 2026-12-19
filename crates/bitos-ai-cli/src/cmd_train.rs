//! `bitos-ai train` command wiring (T-08.4).
//!
//! Supports Stage 1 pre-training (single-process or a local DiLoCo round),
//! Stage 2 assistant-only SFT, and Stage 3 DPO alignment with deterministic
//! synthetic data when no `--data` path is provided.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use bitos_ai_data::{
    DEFAULT_CODE_AND_DOC_EXTENSIONS, DirStream, JsonlStream, MmapShard, TxtStream,
};
use bitos_ai_model::{ModelConfig, TransformerLM};
use bitos_ai_net::p2p::diloco::{
    DilocoConfig, DilocoCoordinator, PseudoGradient, RoundOutcome, run_local_diloco_steps,
};
use bitos_ai_net::p2p::tensor_wire::ActivationCodec;
use bitos_ai_tokenizer::{ByteLevelTokenizer, ChatMessage, ChatTemplate, SpecialTokens, Tokenizer};
use bitos_ai_train::{
    AdamWConfig, DpoConfig, DpoExample, DpoMetrics, DpoTrainer, PretrainConfig, PretrainTrainer,
    SFT_IGNORE_INDEX, SftConfig, SftMetrics, SftSample, SftTrainer, StepMetrics,
};

use crate::cli::{PresetArg, TrainArgs, TrainStageArg};

const DEFAULT_SEQ_LEN_CAP: usize = 32;
const SYNTHETIC_TOKEN_MIN_LEN: usize = 128;
const SYNTHETIC_DOC: &str = "BitOS Intelligence local-first Rust AI.";
const SFT_SYSTEM_PROMPT: &str = "You are BitOS Intelligence.";
const SFT_USER_PROMPT: &str = "Continue the following text.";
const DPO_PROMPT: &str = "Question: What is BitOS? Answer:";
const DILOCO_WORKER_ID: &str = "cli-local-worker";

/// Execute `bitos-ai train`.
pub fn run_train(args: &TrainArgs) -> Result<()> {
    validate_train_args(args)?;

    if args.lora_rank.is_some() {
        bail!("--lora-rank CLI training is not wired yet; omit --lora-rank");
    }
    if args.diloco && !matches!(args.stage, TrainStageArg::Pretrain) {
        bail!("--diloco is only supported with --stage pretrain");
    }

    let cfg = preset_config(args.preset);
    let mut model = load_or_init_model(&cfg, args.resume.as_deref())?;
    let tokenizer = ByteLevelTokenizer::new();

    println!(
        "BitOS Intelligence train: stage={:?}, preset={:?}, max_steps={}, lr={}",
        args.stage, args.preset, args.max_steps, args.lr
    );
    println!("Model parameters: {}", model.num_parameters());

    match args.stage {
        TrainStageArg::Pretrain => {
            let tokens = match &args.data {
                Some(path) => load_pretrain_tokens(path, &tokenizer, cfg.vocab_size)?,
                None => synthetic_tokens(&tokenizer, cfg.vocab_size, SYNTHETIC_TOKEN_MIN_LEN)?,
            };
            let seq_len = training_seq_len(cfg.max_seq_len);
            println!("Token stream: {} tokens (seq_len={seq_len})", tokens.len());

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
        TrainStageArg::Sft => {
            let docs = load_documents_or_synthetic(args.data.as_deref())?;
            let samples = build_sft_samples(&docs, &tokenizer, &cfg)?;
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

fn validate_train_args(args: &TrainArgs) -> Result<()> {
    if args.max_steps == 0 {
        bail!("--max-steps must be greater than 0");
    }
    if !args.lr.is_finite() || args.lr <= 0.0 {
        bail!("--lr must be finite and greater than 0, got {}", args.lr);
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

fn adamw_config(lr: f32) -> AdamWConfig {
    AdamWConfig {
        lr,
        weight_decay: 0.01,
        grad_clip: Some(1.0),
        ..AdamWConfig::default()
    }
}

fn write_metadata(args: &TrainArgs) -> BTreeMap<String, String> {
    let mut metadata = BTreeMap::new();
    metadata.insert("stage".to_owned(), format!("{:?}", args.stage));
    metadata.insert("preset".to_owned(), format!("{:?}", args.preset));
    metadata.insert("max_steps".to_owned(), args.max_steps.to_string());
    metadata.insert("lr".to_owned(), args.lr.to_string());
    metadata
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
    let metadata = write_metadata(args);
    model
        .save_safetensors(path, &metadata)
        .with_context(|| format!("failed to save model weights to {}", path.display()))?;
    println!("Saved model weights to {}", path.display());
    Ok(())
}

// ---------------------------------------------------------------------------
// Data ingestion and tokenization
// ---------------------------------------------------------------------------

fn load_text_docs(path: &Path) -> Result<Vec<String>> {
    if !path.exists() {
        bail!("data path does not exist: {}", path.display());
    }

    if path.is_dir() {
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
        return Ok(docs);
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

fn load_pretrain_tokens(
    path: &Path,
    tokenizer: &ByteLevelTokenizer,
    vocab_size: usize,
) -> Result<Vec<usize>> {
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

fn encode_docs(docs: &[String], tokenizer: &ByteLevelTokenizer) -> Result<Vec<usize>> {
    let eos_id = tokenizer.special_token_id(SpecialTokens::EOS);
    let mut tokens = Vec::new();
    for doc in docs {
        let ids = tokenizer
            .encode(doc)
            .context("failed to encode document with byte-level tokenizer")?;
        tokens.extend(ids.into_iter().map(|id| id as usize));
        if let Some(eos) = eos_id {
            tokens.push(eos as usize);
        }
    }
    Ok(tokens)
}

fn synthetic_tokens(
    tokenizer: &ByteLevelTokenizer,
    vocab_size: usize,
    min_len: usize,
) -> Result<Vec<usize>> {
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

    let config = PretrainConfig {
        seq_len,
        batch_size: 1,
        grad_accum_steps: 1,
        max_steps: args.max_steps,
        warmup_steps: 0,
        min_lr: args.lr * 0.1,
        eval_every_steps: args.max_steps,
        save_every_steps: 0,
        checkpoint_dir: None,
        adamw: adamw_config(args.lr),
    };
    let mut trainer =
        PretrainTrainer::new(model, config).context("failed to initialize pre-training trainer")?;
    trainer
        .train(model, train_tokens, val_tokens)
        .context("pre-training failed")
}

fn train_sft(
    model: &mut TransformerLM,
    args: &TrainArgs,
    samples: &[SftSample],
) -> Result<Vec<SftMetrics>> {
    let config = SftConfig {
        max_steps: args.max_steps,
        warmup_steps: 0,
        min_lr: args.lr * 0.1,
        adamw: adamw_config(args.lr),
    };
    let mut trainer = SftTrainer::new(model, config).context("failed to initialize SFT trainer")?;
    trainer.train(model, samples).context("SFT training failed")
}

fn train_dpo(
    model: &mut TransformerLM,
    args: &TrainArgs,
    examples: &[DpoExample],
) -> Result<Vec<DpoMetrics>> {
    let reference = model.clone();
    let config = DpoConfig {
        beta: 0.1,
        max_steps: args.max_steps,
        adamw: adamw_config(args.lr),
    };
    let mut trainer = DpoTrainer::new(model, config).context("failed to initialize DPO trainer")?;
    trainer
        .train(model, &reference, examples)
        .context("DPO training failed")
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

    let config = DilocoConfig {
        inner_steps: args.max_steps,
        seq_len,
        batch_size: 1,
        inner_adamw: adamw_config(args.lr),
        outer_lr: 0.7,
        outer_momentum: 0.9,
        outer_nesterov: true,
        codec: ActivationCodec::F16,
    };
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

// ---------------------------------------------------------------------------
// SFT sample construction
// ---------------------------------------------------------------------------

fn build_sft_samples(
    docs: &[String],
    tokenizer: &ByteLevelTokenizer,
    cfg: &ModelConfig,
) -> Result<Vec<SftSample>> {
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

fn build_dpo_examples(
    docs: &[String],
    tokenizer: &ByteLevelTokenizer,
    cfg: &ModelConfig,
) -> Result<Vec<DpoExample>> {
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

    use super::*;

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
            lora_rank: None,
            resume: None,
            diloco: false,
            max_steps: 2,
            lr: 1e-2,
            output: None,
        }
    }

    fn temp_test_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("bitos_ai_cmd_train_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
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
        let history = train_sft(&mut model, &args, &samples).unwrap();
        assert_eq!(history.len(), 2);
        assert!(
            history
                .iter()
                .all(|m| m.loss.is_finite() && m.grad_norm.is_finite())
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
        let summary = train_diloco(&mut model, &args, &tokens).unwrap();

        assert!(summary.local_final_loss.is_finite());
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
}
