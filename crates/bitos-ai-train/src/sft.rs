//! Stage 2: Supervised Fine-Tuning (SFT) with strict assistant-only loss masking (T-06.4).

use bitos_ai_core::nn::CrossEntropyLoss;
use bitos_ai_core::{DType, Device, Tensor, Var};
use bitos_ai_model::TransformerLM;

use crate::error::{TrainError, TrainResult};
use crate::optimizer::{AdamW, AdamWConfig};
use crate::scheduler::{LrSchedule, LrScheduler};

/// Sentinel target index excluded from SFT cross-entropy loss (system, user, tool, and header tokens).
pub const SFT_IGNORE_INDEX: usize = usize::MAX;

/// A single shifted SFT training example with assistant-only target masking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SftSample {
    /// Input token IDs `[0..L-1]`.
    pub input_ids: Vec<usize>,
    /// Target token IDs `[1..L]` with non-assistant positions set to [`SFT_IGNORE_INDEX`].
    pub targets: Vec<usize>,
}

impl SftSample {
    /// Construct an [`SftSample`] directly from an `EncodedChat` (`(input_ids, targets)`).
    pub fn from_u32_pair(inputs: &[u32], targets: Vec<usize>) -> TrainResult<Self> {
        if inputs.is_empty() || inputs.len() != targets.len() {
            return Err(TrainError::InvalidConfig(format!(
                "SftSample length mismatch: inputs={}, targets={}",
                inputs.len(),
                targets.len()
            )));
        }
        Ok(Self {
            input_ids: inputs.iter().map(|&id| id as usize).collect(),
            targets,
        })
    }
}

/// Configuration for Stage 2 SFT.
#[derive(Debug, Clone, Copy)]
pub struct SftConfig {
    pub max_steps: usize,
    pub warmup_steps: usize,
    pub min_lr: f32,
    pub adamw: AdamWConfig,
}

/// Per-step metrics emitted by [`SftTrainer`].
#[derive(Debug, Clone, Copy)]
pub struct SftMetrics {
    pub step: usize,
    pub loss: f32,
    pub lr: f32,
    pub grad_norm: f32,
}

/// Compute assistant-only SFT cross-entropy loss for a single [`SftSample`].
pub fn sft_loss(model: &TransformerLM, sample: &SftSample) -> TrainResult<Var> {
    let seq_len = sample.input_ids.len();
    let vocab = model.config().vocab_size;
    let logits = model.forward(&sample.input_ids, 1, seq_len)?;
    let flat = logits.reshape([seq_len, vocab])?;
    let loss_fn = CrossEntropyLoss::with_ignore_index(SFT_IGNORE_INDEX);
    Ok(loss_fn.forward(&flat, &sample.targets)?)
}

/// Stage 2 Supervised Fine-Tuning trainer computing loss strictly on `<|assistant|>` tokens.
pub struct SftTrainer {
    config: SftConfig,
    optimizer: AdamW,
    scheduler: LrScheduler,
}

impl SftTrainer {
    /// Create a new [`SftTrainer`] for `model`.
    pub fn new(model: &TransformerLM, config: SftConfig) -> TrainResult<Self> {
        config.adamw.validate()?;
        if config.max_steps == 0 {
            return Err(TrainError::InvalidConfig(
                "SFT max_steps must be > 0".into(),
            ));
        }
        let numels: Vec<usize> = model
            .parameters()
            .iter()
            .map(|p| p.data().numel())
            .collect();
        let optimizer = AdamW::new(config.adamw, &numels)?;
        let scheduler = LrScheduler::new(
            config.adamw.lr,
            config.warmup_steps,
            config.max_steps,
            LrSchedule::CosineDecay {
                min_lr: config.min_lr,
            },
        )?;
        Ok(Self {
            config,
            optimizer,
            scheduler,
        })
    }

    /// Run SFT over `samples` for `config.max_steps`.
    pub fn train(
        &mut self,
        model: &mut TransformerLM,
        samples: &[SftSample],
    ) -> TrainResult<Vec<SftMetrics>> {
        if samples.is_empty() {
            return Err(TrainError::InvalidConfig(
                "SFT requires at least one training sample".into(),
            ));
        }

        let mut history = Vec::with_capacity(self.config.max_steps);
        for step in 0..self.config.max_steps {
            let sample = &samples[step % samples.len()];
            let loss = sft_loss(model, sample)?;
            let loss_val = loss.data().sum_all()?;
            if !loss_val.is_finite() {
                return Err(TrainError::NumericalInstability {
                    step,
                    detail: format!("non-finite SFT loss: {loss_val}"),
                });
            }

            let store = loss.backward()?;
            let params = model.parameters();
            let mut grads = Vec::with_capacity(params.len());
            for p in &params {
                let g = match store.get(p) {
                    Some(t) => t.clone(),
                    None => Tensor::zeros(p.shape().clone(), DType::F32, Device::Cpu)?,
                };
                grads.push(g);
            }

            let lr = self.scheduler.lr_at(step);
            let mut params_mut = model.parameters_mut();
            let grad_norm = self.optimizer.step_with_lr(&mut params_mut, &grads, lr)?;

            history.push(SftMetrics {
                step,
                loss: loss_val,
                lr,
                grad_norm,
            });
        }

        Ok(history)
    }
}

#[cfg(test)]
mod tests {
    use bitos_ai_model::ModelConfig;

    use super::*;

    #[test]
    fn sft_computes_loss_strictly_on_assistant_tokens_and_converges() {
        let cfg = ModelConfig {
            vocab_size: 32,
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        let mut model = TransformerLM::new(cfg, 42).unwrap();

        // Prompt tokens [1, 2, 3] are masked out (SFT_IGNORE_INDEX);
        // Assistant response tokens [10, 11, 12, 0] are trained.
        let sample = SftSample {
            input_ids: vec![1, 2, 3, 10, 11, 12],
            targets: vec![SFT_IGNORE_INDEX, SFT_IGNORE_INDEX, 10, 11, 12, 0],
        };

        let sft_cfg = SftConfig {
            max_steps: 35,
            warmup_steps: 4,
            min_lr: 1e-3,
            adamw: AdamWConfig {
                lr: 2e-2,
                weight_decay: 0.01,
                grad_clip: Some(1.0),
                ..AdamWConfig::default()
            },
        };

        let mut trainer = SftTrainer::new(&model, sft_cfg).unwrap();
        let history = trainer.train(&mut model, &[sample]).unwrap();

        let first_loss = history[0].loss;
        let last_loss = history.last().unwrap().loss;
        assert!(
            last_loss < first_loss * 0.15,
            "SFT loss did not decrease cleanly: first={first_loss}, last={last_loss}"
        );
    }
}
