//! Pre-training, SFT, DPO, LoRA, evaluation benchmarks, and DiLoCo distributed training (EPIC-06).

/// Training stage supported by `bitos-ai-train`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainStage {
    Pretrain,
    Sft,
    Dpo,
}
