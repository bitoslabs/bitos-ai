//! Pre-training, SFT, DPO, LoRA, evaluation benchmarks, and DiLoCo distributed training (EPIC-06).

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod error;
pub mod optimizer;
pub mod pretrain;
pub mod scheduler;

pub use error::{TrainError, TrainResult};
pub use optimizer::{AdamW, AdamWConfig, AdamWState, clip_global_grad_norm};
pub use pretrain::{PretrainConfig, PretrainTrainer, StepMetrics, evaluate_perplexity};
pub use scheduler::{LrSchedule, LrScheduler};

/// Training stage supported by `bitos-ai-train`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainStage {
    Pretrain,
    Sft,
    Dpo,
}
