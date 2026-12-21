//! Stage 1: Autoregressive Next-Token Pre-Training Loop (T-06.3).
//!
//! Supports gradient accumulation, AdamW + Cosine LR schedule, validation perplexity,
//! and automatic optimizer state checkpointing.

use std::path::PathBuf;

use bitos_ai_core::nn::CrossEntropyLoss;
use bitos_ai_core::{DType, Device, Tensor};
use bitos_ai_model::TransformerLM;

use crate::checkpoint::checkpointed_forward_backward;
use crate::error::{TrainError, TrainResult};
use crate::mixed_precision::{GradScaler, PrecisionMode};
use crate::optimizer::{AdamW, AdamWConfig};
use crate::scheduler::{LrSchedule, LrScheduler};

/// Configuration for Stage 1 Pre-Training.
#[derive(Debug, Clone)]
pub struct PretrainConfig {
    pub seq_len: usize,
    pub batch_size: usize,
    pub grad_accum_steps: usize,
    pub max_steps: usize,
    pub warmup_steps: usize,
    pub min_lr: f32,
    pub eval_every_steps: usize,
    pub save_every_steps: usize,
    pub checkpoint_dir: Option<PathBuf>,
    pub adamw: AdamWConfig,
}

impl PretrainConfig {
    /// Validate pre-training hyperparameters.
    pub fn validate(&self) -> TrainResult<()> {
        if self.seq_len == 0 || self.batch_size == 0 || self.grad_accum_steps == 0 {
            return Err(TrainError::InvalidConfig(
                "seq_len, batch_size, and grad_accum_steps must be > 0".into(),
            ));
        }
        if self.max_steps == 0 {
            return Err(TrainError::InvalidConfig("max_steps must be > 0".into()));
        }
        self.adamw.validate()?;
        Ok(())
    }
}

/// Metrics recorded for each optimizer step during pre-training.
#[derive(Debug, Clone, Copy)]
pub struct StepMetrics {
    pub step: usize,
    pub train_loss: f32,
    pub val_loss: Option<f32>,
    pub val_ppl: Option<f32>,
    pub lr: f32,
    pub grad_norm: f32,
}

/// Slice a micro-batch of `(inputs, targets)` of shape `[batch_size, seq_len]` from a token stream.
fn build_micro_batch(
    tokens: &[usize],
    batch_size: usize,
    seq_len: usize,
    start_offset: usize,
) -> TrainResult<(Vec<usize>, Vec<usize>)> {
    if tokens.len() <= seq_len {
        return Err(TrainError::InvalidConfig(format!(
            "token stream length ({}) must exceed seq_len ({seq_len})",
            tokens.len()
        )));
    }
    let max_start = tokens.len() - seq_len;
    let total = batch_size * seq_len;
    let mut inputs = Vec::with_capacity(total);
    let mut targets = Vec::with_capacity(total);

    for b in 0..batch_size {
        let pos = (start_offset + b * seq_len) % max_start;
        inputs.extend_from_slice(&tokens[pos..pos + seq_len]);
        targets.extend_from_slice(&tokens[pos + 1..pos + 1 + seq_len]);
    }
    Ok((inputs, targets))
}

/// Evaluate mean cross-entropy loss and perplexity (`exp(loss)`) on a validation token stream.
pub fn evaluate_perplexity(
    model: &TransformerLM,
    val_tokens: &[usize],
    seq_len: usize,
) -> TrainResult<(f32, f32)> {
    if seq_len == 0 {
        return Err(TrainError::InvalidConfig(
            "validation seq_len must be greater than 0".into(),
        ));
    }
    if seq_len > model.config().max_seq_len {
        return Err(TrainError::InvalidConfig(format!(
            "validation seq_len ({seq_len}) exceeds model max_seq_len ({})",
            model.config().max_seq_len
        )));
    }
    if val_tokens.len() <= seq_len {
        return Err(TrainError::InvalidConfig(format!(
            "validation token stream length ({}) must exceed seq_len ({seq_len})",
            val_tokens.len()
        )));
    }

    let loss_fn = CrossEntropyLoss::new();
    let vocab = model.config().vocab_size;
    let mut total_loss = 0.0f64;
    let mut windows = 0usize;
    let mut pos = 0usize;

    while pos + seq_len < val_tokens.len() {
        let inputs = &val_tokens[pos..pos + seq_len];
        let targets = &val_tokens[pos + 1..pos + 1 + seq_len];
        let logits = model.forward(inputs, 1, seq_len)?;
        let flat = logits.reshape([seq_len, vocab])?;
        let loss = loss_fn.forward(&flat, targets)?;
        total_loss += f64::from(loss.data().sum_all()?);
        windows += 1;
        pos += seq_len;
    }

    let mean_loss = (total_loss / (windows.max(1) as f64)) as f32;
    if !mean_loss.is_finite() {
        return Err(TrainError::NumericalInstability {
            step: 0,
            detail: format!("non-finite validation loss: {mean_loss}"),
        });
    }
    let ppl = f64::from(mean_loss).exp().min(f64::from(f32::MAX)) as f32;
    Ok((mean_loss, ppl))
}

/// Stage 1 Pre-Training driver for [`TransformerLM`].
pub struct PretrainTrainer {
    config: PretrainConfig,
    optimizer: AdamW,
    scheduler: LrScheduler,
    precision: PrecisionMode,
    activation_checkpointing: bool,
    scaler: GradScaler,
}

impl PretrainTrainer {
    /// Construct a `PretrainTrainer` sized to `model`.
    pub fn new(model: &TransformerLM, config: PretrainConfig) -> TrainResult<Self> {
        config.validate()?;
        let param_numels: Vec<usize> = model
            .parameters()
            .iter()
            .map(|p| p.data().numel())
            .collect();
        let optimizer = AdamW::new(config.adamw, &param_numels)?;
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
            precision: PrecisionMode::Fp32,
            activation_checkpointing: false,
            scaler: GradScaler::for_precision(PrecisionMode::Fp32),
        })
    }

    /// Enable Mixed Precision (`BF16`/`FP16` + dynamic loss scaling) and/or Activation Checkpointing.
    #[must_use]
    pub fn with_mixed_precision(
        mut self,
        precision: PrecisionMode,
        activation_checkpointing: bool,
    ) -> Self {
        self.precision = precision;
        self.activation_checkpointing = activation_checkpointing;
        self.scaler = GradScaler::for_precision(precision);
        self
    }

    /// Borrow the active [`GradScaler`] (useful for inspecting loss scale and skipped steps).
    #[must_use]
    pub const fn scaler(&self) -> &GradScaler {
        &self.scaler
    }

    /// Borrow the underlying [`AdamW`] optimizer (e.g., for manual checkpoint inspection).
    #[must_use]
    pub const fn optimizer(&self) -> &AdamW {
        &self.optimizer
    }

    fn micro_batch_forward_backward(
        &self,
        model: &TransformerLM,
        inputs: &[usize],
        targets: &[usize],
        loss_fn: &CrossEntropyLoss,
    ) -> TrainResult<(f32, Vec<Tensor>)> {
        if self.activation_checkpointing {
            let res = checkpointed_forward_backward(
                model,
                inputs,
                targets,
                self.config.batch_size,
                self.config.seq_len,
                self.precision,
                self.scaler.scale(),
            )?;
            return Ok((res.loss, res.grads));
        }

        let vocab = model.config().vocab_size;
        let logits = model.forward(inputs, self.config.batch_size, self.config.seq_len)?;
        let flat = logits.reshape([self.config.batch_size * self.config.seq_len, vocab])?;
        let loss = loss_fn.forward(&flat, targets)?;
        let raw_loss = loss.data().sum_all()?;
        let scaled_loss = self.scaler.scale_loss(&loss)?;
        let store = scaled_loss.backward()?;
        let params = model.parameters();
        let mut grads = Vec::with_capacity(params.len());
        for p in &params {
            let g = match store.get(p) {
                Some(t) => t.clone(),
                None => Tensor::zeros(p.shape().clone(), DType::F32, Device::Cpu)?,
            };
            grads.push(g);
        }
        Ok((raw_loss, grads))
    }

    /// Run Stage 1 pre-training on `train_tokens` (and optional `val_tokens`) for `config.max_steps`.
    pub fn train(
        &mut self,
        model: &mut TransformerLM,
        train_tokens: &[usize],
        val_tokens: Option<&[usize]>,
    ) -> TrainResult<Vec<StepMetrics>> {
        let loss_fn = CrossEntropyLoss::new();
        let accum = self.config.grad_accum_steps;
        let inv_accum = 1.0 / (accum as f32);
        let mut history = Vec::with_capacity(self.config.max_steps);
        let mut cursor = 0usize;

        for step in 0..self.config.max_steps {
            let mut accum_grads: Option<Vec<Tensor>> = None;
            let mut step_loss = 0.0f32;

            for _ in 0..accum {
                let (inputs, targets) = build_micro_batch(
                    train_tokens,
                    self.config.batch_size,
                    self.config.seq_len,
                    cursor,
                )?;
                cursor = cursor.wrapping_add(self.config.batch_size * self.config.seq_len);

                let (loss_val, micro_grads) =
                    self.micro_batch_forward_backward(model, &inputs, &targets, &loss_fn)?;

                if !loss_val.is_finite() {
                    return Err(TrainError::NumericalInstability {
                        step,
                        detail: format!("non-finite training loss: {loss_val}"),
                    });
                }
                step_loss += loss_val * inv_accum;

                match &mut accum_grads {
                    None => {
                        let mut grads = Vec::with_capacity(micro_grads.len());
                        for g in micro_grads {
                            grads.push(g.mul_scalar(inv_accum)?);
                        }
                        accum_grads = Some(grads);
                    }
                    Some(grads) => {
                        for (idx, g) in micro_grads.iter().enumerate() {
                            grads[idx] = grads[idx].add(&g.mul_scalar(inv_accum)?)?;
                        }
                    }
                }
            }

            let lr = self.scheduler.lr_at(step);
            let mut grads = accum_grads.ok_or_else(|| {
                TrainError::InvalidConfig("gradient accumulation produced no gradients".into())
            })?;
            let mut params_mut = model.parameters_mut();
            let outcome =
                self.scaler
                    .step_optimizer(&mut self.optimizer, &mut params_mut, &mut grads, lr)?;
            let grad_norm = outcome.grad_norm.unwrap_or(0.0);

            let (val_loss, val_ppl) = if let Some(val) = val_tokens
                && self.config.eval_every_steps > 0
                && ((step + 1).is_multiple_of(self.config.eval_every_steps)
                    || step + 1 == self.config.max_steps)
            {
                let (vl, vp) = evaluate_perplexity(model, val, self.config.seq_len)?;
                (Some(vl), Some(vp))
            } else {
                (None, None)
            };

            if let Some(dir) = &self.config.checkpoint_dir
                && self.config.save_every_steps > 0
                && ((step + 1).is_multiple_of(self.config.save_every_steps)
                    || step + 1 == self.config.max_steps)
            {
                std::fs::create_dir_all(dir)?;
                let ckpt_path = dir.join(format!("adamw_step_{}.bin", step + 1));
                self.optimizer.state().save_to_file(&ckpt_path)?;
            }

            history.push(StepMetrics {
                step,
                train_loss: step_loss,
                val_loss,
                val_ppl,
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
    fn pretrain_loop_reduces_val_loss_and_learns_next_token_generation() {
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

        // Synthetic structured token pattern (simulating a repeating phrase).
        let pattern = [1usize, 5, 9, 13, 17, 21, 25, 29];
        let train_tokens: Vec<usize> = pattern.iter().copied().cycle().take(64).collect();
        let val_tokens: Vec<usize> = pattern.iter().copied().cycle().take(24).collect();

        let (init_val_loss, init_ppl) = evaluate_perplexity(&model, &val_tokens, 8).unwrap();

        let train_cfg = PretrainConfig {
            seq_len: 8,
            batch_size: 2,
            grad_accum_steps: 2,
            max_steps: 45,
            warmup_steps: 5,
            min_lr: 1e-3,
            eval_every_steps: 15,
            save_every_steps: 0,
            checkpoint_dir: None,
            adamw: AdamWConfig {
                lr: 2e-2,
                weight_decay: 0.01,
                grad_clip: Some(1.0),
                ..AdamWConfig::default()
            },
        };

        let mut trainer = PretrainTrainer::new(&model, train_cfg).unwrap();
        let history = trainer
            .train(&mut model, &train_tokens, Some(&val_tokens))
            .unwrap();

        let last = history.last().unwrap();
        let final_val_loss = last.val_loss.unwrap();
        let final_ppl = last.val_ppl.unwrap();

        assert!(
            final_val_loss < init_val_loss * 0.15,
            "expected strong validation loss reduction: init={init_val_loss}, final={final_val_loss}"
        );
        assert!(
            final_ppl < init_ppl * 0.25,
            "expected strong perplexity reduction: init={init_ppl}, final={final_ppl}"
        );

        // Autoregressive greedy generation from prefix `[1, 5]` using KV-Cache must reproduce `[9, 13, 17]`.
        let mut cache = model.new_kv_cache();
        let mut generated = vec![1usize, 5];
        let prefill = model
            .forward_with_cache(&generated, 1, generated.len(), &mut cache)
            .unwrap();
        let vocab = model.config().vocab_size;
        let last_logits = prefill.data().narrow(1, generated.len() - 1, 1).unwrap();
        let mut next_tok = last_logits.reshape([vocab]).unwrap().argmax(0).unwrap()[0];
        generated.push(next_tok);

        for _ in 0..2 {
            let step_out = model
                .forward_with_cache(&[next_tok], 1, 1, &mut cache)
                .unwrap();
            next_tok = step_out.data().reshape([vocab]).unwrap().argmax(0).unwrap()[0];
            generated.push(next_tok);
        }

        assert_eq!(&generated[..5], &[1, 5, 9, 13, 17]);
    }
}
