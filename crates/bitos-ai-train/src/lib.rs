//! Pre-training, SFT, DPO, LoRA, evaluation benchmarks, and DiLoCo distributed training (EPIC-06).

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod error;

pub use error::{TrainError, TrainResult};

/// Training stage supported by `bitos-ai-train`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainStage {
    Pretrain,
    Sft,
    Dpo,
}
