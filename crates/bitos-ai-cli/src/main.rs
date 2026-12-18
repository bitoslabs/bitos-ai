use anyhow::{Context, Result};
use bitos_ai_backend::{Backend, CpuBackend};
use bitos_ai_core::{DType, Shape};
use bitos_ai_model::ModelConfig;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let command = args.get(1).map_or("help", String::as_str);

    match command {
        "info" => {
            let backend = CpuBackend::new();
            let cfg = ModelConfig::nano();
            cfg.validate().context("default model preset is invalid")?;
            let sample = backend
                .allocate(&Shape::from([1, cfg.d_model]), DType::F32)
                .context("CPU sample tensor allocation failed")?;
            backend
                .synchronize()
                .context("CPU backend synchronization failed")?;

            println!("BitOS Intelligence (bitos-ai) workspace initialized!");
            println!("Backend: {} ({})", backend.name(), backend.device());
            println!("Default model preset: {cfg:?}");
            println!(
                "Sample tensor: shape={}, dtype={}, numel={}",
                sample.shape(),
                sample.dtype(),
                sample.numel()
            );
        }
        "tokenizer" | "data" | "train" | "eval" | "quantize" | "chat" | "serve" | "worker"
        | "nostr" | "agent" => {
            println!(
                "Command `{command}` is scaffolded and ready for implementation. See docs/EPICS_AND_TASKS.md."
            );
        }
        _ => {
            println!(
                "BitOS Intelligence — Open Intelligence Infrastructure (Native Rust + Nostr + P2P)"
            );
            println!();
            println!("Usage: bitos-ai <command>");
            println!("Commands:");
            println!("  info       Show hardware, backend & default model preset info");
            println!("  tokenizer  Train or inspect Byte-level BPE tokenizer (EPIC-03)");
            println!("  data       Prepare, clean, deduplicate & shard datasets (EPIC-05)");
            println!("  train      Run Pre-training / SFT / DPO / LoRA / DiLoCo (EPIC-06)");
            println!(
                "  eval       Run Perplexity, TH/EN, Reasoning & Hallucination benchmarks (EPIC-06)"
            );
            println!("  quantize   Quantize weights to INT8 (Q8_0) or INT4 (Q4_K) (EPIC-07)");
            println!("  chat       Interactive local, remote, or Nostr chat client (EPIC-08)");
            println!("  serve      Start OpenAI-compatible HTTP/SSE & WebSocket API (EPIC-08)");
            println!("  nostr      Start Nostr NIP-90 DVM AI provider node (EPIC-09)");
            println!(
                "  worker     Join a LAN (mDNS) or Internet (QUIC/Nostr) compute cluster (EPIC-10)"
            );
            println!("  agent      Run AI Agent runtime with tool/function calling (EPIC-11)");
        }
    }

    Ok(())
}
