//! Pre-training, SFT, DPO, LoRA, evaluation benchmarks, and DiLoCo distributed training (EPIC-06).

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod checkpoint;
pub mod dpo;
pub mod error;
pub mod eval;
pub mod mixed_precision;
pub mod optimizer;
pub mod pretrain;
pub mod scheduler;
pub mod sft;

pub use checkpoint::{CheckpointedStepResult, checkpointed_forward_backward};
pub use dpo::{DpoConfig, DpoExample, DpoMetrics, DpoTrainer, response_logprob};
pub use error::{TrainError, TrainResult};
pub use eval::{
    CategoryScore, EvalCategory, EvalGatePolicy, EvalGateReport, EvalReport, EvalSuite, EvalTask,
    HardwareTelemetry, HeldOutEvalReport, HeldOutGroupScore, HeldOutItem, HeldOutSampleScore,
    PerplexityMetrics, evaluate_held_out,
};
pub use mixed_precision::{
    CompactTensor, GradScaler, GradScalerConfig, GradScalerState, PrecisionMode, ScaledStepOutcome,
    TrainingMemoryEstimate,
};
pub use optimizer::{AdamW, AdamWConfig, AdamWState, clip_global_grad_norm};
pub use pretrain::{PretrainConfig, PretrainTrainer, StepMetrics, evaluate_perplexity};
pub use scheduler::{LrSchedule, LrScheduler};
pub use sft::{SFT_IGNORE_INDEX, SftConfig, SftMetrics, SftSample, SftTrainer, sft_loss};

/// Training stage supported by `bitos-ai-train`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainStage {
    Pretrain,
    Sft,
    Dpo,
}
