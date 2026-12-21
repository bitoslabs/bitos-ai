//! Stage 3: Direct Preference Optimization (DPO) on `(prompt, chosen, rejected)` tuples (T-06.5).
//!
//! Optimizes the Rafailov et al. (2023) objective:
//! `L_DPO = -log(sigmoid(beta * ((log pi(y_w|x) - log ref(y_w|x)) - (log pi(y_l|x) - log ref(y_l|x)))))`.

use bitos_ai_core::{DType, Device, Tensor, TensorStorage, Var};
use bitos_ai_model::TransformerLM;

use crate::error::{TrainError, TrainResult};
use crate::optimizer::{AdamW, AdamWConfig};

/// A single preference tuple `(prompt, chosen_response, rejected_response)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DpoExample {
    pub prompt_ids: Vec<usize>,
    pub chosen_ids: Vec<usize>,
    pub rejected_ids: Vec<usize>,
}

/// Configuration for Stage 3 DPO alignment.
#[derive(Debug, Clone, Copy)]
pub struct DpoConfig {
    /// KL regularization temperature `beta` (typically `0.1`–`0.5`).
    pub beta: f32,
    pub max_steps: usize,
    pub adamw: AdamWConfig,
}

/// Per-step DPO optimization metrics.
#[derive(Debug, Clone, Copy)]
pub struct DpoMetrics {
    pub step: usize,
    pub loss: f32,
    pub chosen_reward: f32,
    pub rejected_reward: f32,
    pub reward_margin: f32,
}

/// Compute differentiable sum of log-probabilities `sum_t log P(response_t | prompt, response_<t>)`.
pub fn response_logprob(
    model: &TransformerLM,
    prompt_ids: &[usize],
    response_ids: &[usize],
) -> TrainResult<Var> {
    if prompt_ids.is_empty() || response_ids.is_empty() {
        return Err(TrainError::InvalidConfig(
            "DPO prompt_ids and response_ids must both be non-empty".into(),
        ));
    }

    let mut full = Vec::with_capacity(prompt_ids.len() + response_ids.len());
    full.extend_from_slice(prompt_ids);
    full.extend_from_slice(response_ids);

    let seq_len = full.len() - 1;
    let vocab = model.config().vocab_size;
    let logits = model.forward(&full[..seq_len], 1, seq_len)?;
    let log_probs = logits.reshape([seq_len, vocab])?.log_softmax(1)?;

    // Build a one-hot mask strictly over response token positions `prompt_len - 1 .. seq_len`.
    let mut mask = vec![0.0f32; seq_len * vocab];
    let resp_start = prompt_ids.len() - 1;
    for (offset, &target_tok) in response_ids.iter().enumerate() {
        let row = resp_start + offset;
        if target_tok >= vocab {
            return Err(TrainError::InvalidConfig(format!(
                "DPO response token {target_tok} out of bounds for vocab {vocab}"
            )));
        }
        mask[row * vocab + target_tok] = 1.0;
    }

    let mask_tensor = Tensor::from_storage([seq_len, vocab], TensorStorage::from_f32_vec(mask))?;
    Ok(log_probs.mul(&Var::constant(mask_tensor))?.sum_all()?)
}

/// Stage 3 DPO alignment trainer.
pub struct DpoTrainer {
    config: DpoConfig,
    optimizer: AdamW,
}

impl DpoTrainer {
    /// Construct a [`DpoTrainer`] for policy `model`.
    pub fn new(model: &TransformerLM, config: DpoConfig) -> TrainResult<Self> {
        config.adamw.validate()?;
        if !config.beta.is_finite() || config.beta <= 0.0 {
            return Err(TrainError::InvalidConfig(format!(
                "DPO beta must be finite and > 0, got {}",
                config.beta
            )));
        }
        if config.max_steps == 0 {
            return Err(TrainError::InvalidConfig(
                "DPO max_steps must be > 0".into(),
            ));
        }
        let numels: Vec<usize> = model
            .parameters()
            .iter()
            .map(|p| p.data().numel())
            .collect();
        let optimizer = AdamW::new(config.adamw, &numels)?;
        Ok(Self { config, optimizer })
    }

    /// Train `policy` against frozen `reference` model on preference `examples`.
    pub fn train(
        &mut self,
        policy: &mut TransformerLM,
        reference: &TransformerLM,
        examples: &[DpoExample],
    ) -> TrainResult<Vec<DpoMetrics>> {
        if examples.is_empty() {
            return Err(TrainError::InvalidConfig(
                "DPO requires at least one preference example".into(),
            ));
        }

        // Precompute frozen reference log-probabilities once (no autograd graph needed).
        let mut ref_logprobs = Vec::with_capacity(examples.len());
        for ex in examples {
            let ref_w = response_logprob(reference, &ex.prompt_ids, &ex.chosen_ids)?
                .data()
                .sum_all()?;
            let ref_l = response_logprob(reference, &ex.prompt_ids, &ex.rejected_ids)?
                .data()
                .sum_all()?;
            ref_logprobs.push((ref_w, ref_l));
        }

        let mut history = Vec::with_capacity(self.config.max_steps);
        for step in 0..self.config.max_steps {
            let idx = step % examples.len();
            let ex = &examples[idx];
            let (ref_w, ref_l) = ref_logprobs[idx];

            let pi_w = response_logprob(policy, &ex.prompt_ids, &ex.chosen_ids)?;
            let pi_l = response_logprob(policy, &ex.prompt_ids, &ex.rejected_ids)?;

            // Implicit rewards: r_w = beta * (log pi_w - log ref_w), r_l = beta * (log pi_l - log ref_l).
            let chosen_delta = pi_w.add_scalar(-ref_w)?;
            let rejected_delta = pi_l.add_scalar(-ref_l)?;
            let chosen_reward = chosen_delta.mul_scalar(self.config.beta)?;
            let rejected_reward = rejected_delta.mul_scalar(self.config.beta)?;
            let margin = chosen_reward.sub(&rejected_reward)?;

            // DPO loss = -log(sigmoid(margin)) = softplus(-margin), evaluated in a
            // numerically stable branch form without adding an epsilon bias.
            let margin_scalar = margin.data().sum_all()?;
            let loss = if margin_scalar >= 0.0 {
                margin.neg()?.exp()?.add_scalar(1.0)?.log()?
            } else {
                margin.neg()?.add(&margin.exp()?.add_scalar(1.0)?.log()?)?
            };

            let loss_val = loss.data().sum_all()?;
            let cw_val = chosen_reward.data().sum_all()?;
            let rl_val = rejected_reward.data().sum_all()?;
            let margin_val = margin.data().sum_all()?;

            if !loss_val.is_finite() {
                return Err(TrainError::NumericalInstability {
                    step,
                    detail: format!("non-finite DPO loss: {loss_val}"),
                });
            }

            let store = loss.backward()?;
            let params = policy.parameters();
            let mut grads = Vec::with_capacity(params.len());
            for p in &params {
                let g = match store.get(p) {
                    Some(t) => t.clone(),
                    None => Tensor::zeros(p.shape().clone(), DType::F32, Device::Cpu)?,
                };
                grads.push(g);
            }

            let mut params_mut = policy.parameters_mut();
            let _ = self.optimizer.step(&mut params_mut, &grads)?;

            history.push(DpoMetrics {
                step,
                loss: loss_val,
                chosen_reward: cw_val,
                rejected_reward: rl_val,
                reward_margin: margin_val,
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
    fn dpo_increases_chosen_over_rejected_logprob_margin() {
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

        let reference = TransformerLM::new(cfg.clone(), 42).unwrap();
        let mut policy = TransformerLM::new(cfg, 42).unwrap();

        let example = DpoExample {
            prompt_ids: vec![1, 2, 3],
            chosen_ids: vec![10, 11, 12],
            rejected_ids: vec![20, 21, 22],
        };

        let dpo_cfg = DpoConfig {
            beta: 0.2,
            max_steps: 25,
            adamw: AdamWConfig {
                lr: 1e-2,
                weight_decay: 0.0,
                grad_clip: Some(1.0),
                ..AdamWConfig::default()
            },
        };

        let mut trainer = DpoTrainer::new(&policy, dpo_cfg).unwrap();
        let history = trainer.train(&mut policy, &reference, &[example]).unwrap();

        let first = history[0];
        let last = history.last().unwrap();

        // At step 0, policy == reference so initial reward margin is ~0.0.
        assert!(first.reward_margin.abs() < 1e-4);
        assert!(
            last.reward_margin > 1.0,
            "expected DPO reward margin to increase cleanly, got {}",
            last.reward_margin
        );
        assert!(
            last.loss < first.loss * 0.5,
            "expected DPO loss to decrease: first={}, last={}",
            first.loss,
            last.loss
        );
    }
}
