//! `bitos-ai bench` inference benchmark (EPIC-12 / T-12.4).

use std::time::Instant;

use anyhow::{Context, Result, bail};
use bitos_ai_infer::{GenerationEngine, SamplingConfig};
use bitos_ai_tokenizer::Tokenizer;
use serde_json::json;

use crate::cli::BenchArgs;

#[cfg(unix)]
#[allow(unsafe_code)]
fn current_rss_bytes() -> Option<u64> {
    // SAFETY: `getrusage` writes into the zeroed `rusage` struct; failure is checked
    // via the return code before the field is read.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `usage` is a valid, writable pointer for the duration of the call.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &raw mut usage) };
    if rc != 0 {
        return None;
    }
    let raw = usage.ru_maxrss.max(0) as u64;
    // macOS reports bytes; Linux reports KiB.
    if cfg!(target_os = "macos") {
        Some(raw)
    } else {
        Some(raw.saturating_mul(1024))
    }
}

#[cfg(not(unix))]
fn current_rss_bytes() -> Option<u64> {
    None
}

/// Run `bitos-ai bench <id|path>`.
pub fn run_bench(args: &BenchArgs) -> Result<()> {
    if args.prompt_tokens == 0 {
        bail!("--prompt-tokens must be > 0");
    }
    if args.output_tokens == 0 {
        bail!("--output-tokens must be > 0");
    }

    let loaded = crate::model_io::load_local_model(
        Some(std::path::Path::new(&args.model)),
        args.tokenizer.as_deref(),
        "bitos-nano-demo",
    )?;

    let base_tokens = loaded
        .tokenizer()
        .encode("BitOS Intelligence local-first Rust inference benchmark. ")
        .context("failed to encode benchmark prompt")?;
    if base_tokens.is_empty() {
        bail!("tokenizer produced no tokens for benchmark prompt");
    }
    let mut prompt_ids = Vec::with_capacity(args.prompt_tokens);
    while prompt_ids.len() < args.prompt_tokens {
        for &token in &base_tokens {
            if prompt_ids.len() == args.prompt_tokens {
                break;
            }
            prompt_ids.push(token);
        }
    }

    let model = loaded.model.inference_model();
    let prompt_usize: Vec<usize> = prompt_ids.iter().map(|&id| id as usize).collect();

    // TTFT proxy: prompt prefill + first-token logits materialization.
    let prefill_start = Instant::now();
    let mut cache = model.new_kv_cache();
    let _logits = model
        .forward_logits(&prompt_usize, 1, prompt_usize.len(), &mut cache)
        .context("benchmark prefill failed")?;
    let ttft = prefill_start.elapsed();

    let config = SamplingConfig {
        temperature: 0.0,
        max_new_tokens: args.output_tokens,
        seed: 42,
        stop_sequences: Vec::new(),
        ..SamplingConfig::default()
    };
    let engine = GenerationEngine::new(model.as_ref(), loaded.tokenizer());
    let gen_start = Instant::now();
    let output = engine
        .generate_from_ids(&prompt_ids, &config)
        .context("benchmark generation failed")?;
    let elapsed = gen_start.elapsed();
    let generated = output.generated_tokens;
    let seconds = elapsed.as_secs_f64();
    let tokens_per_sec = if seconds > 0.0 {
        generated as f64 / seconds
    } else {
        0.0
    };
    let ttft_ms = ttft.as_secs_f64() * 1000.0;
    let total_ms = elapsed.as_secs_f64() * 1000.0;
    let rss_bytes = current_rss_bytes();

    if args.json {
        let value = json!({
            "model": loaded.model_name,
            "model_kind": loaded.model.kind(),
            "prompt_tokens": output.prompt_tokens,
            "requested_output_tokens": args.output_tokens,
            "output_tokens": generated,
            "ttft_ms": ttft_ms,
            "total_ms": total_ms,
            "tokens_per_sec": tokens_per_sec,
            "rss_bytes": rss_bytes,
            "stop_reason": format!("{:?}", output.stop_reason),
        });
        println!("{}", serde_json::to_string_pretty(&value)?);
    } else {
        println!("Model:          {}", loaded.model_name);
        println!("Kind:           {}", loaded.model.kind());
        println!("Prompt tokens:  {}", output.prompt_tokens);
        println!(
            "Output tokens:  {generated} (requested {})",
            args.output_tokens
        );
        println!("TTFT:           {ttft_ms:.2} ms");
        println!("Total:          {total_ms:.2} ms");
        println!("Throughput:     {tokens_per_sec:.2} tok/s");
        if let Some(rss) = rss_bytes {
            println!("RSS:            {:.1} MiB", rss as f64 / 1_048_576.0);
        }
    }
    Ok(())
}
