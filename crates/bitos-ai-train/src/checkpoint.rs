//! Layer-wise Activation Checkpointing (Gradient Checkpointing / Rematerialization) (T-06.6).
//!
//! Instead of keeping the entire `N`-layer autograd computation graph alive simultaneously,
//! [`checkpointed_forward_backward`] saves only compact `[B, T, D]` layer-boundary
//! activations (optionally packed as `BF16` or `FP16`) during the forward pass, then
//! rematerializes one Transformer layer at a time in reverse order during backward.
//!
//! This reduces peak activation memory from `O(N)` layers to `O(1)` layer + compact
//! boundaries while producing mathematically identical gradients (exact to `< 1e-5` in `FP32`).

use bitos_ai_core::nn::CrossEntropyLoss;
use bitos_ai_core::{DType, Device, GradStore, Tensor, Var};
use bitos_ai_model::TransformerLM;

use crate::error::{TrainError, TrainResult};
use crate::mixed_precision::{CompactTensor, PrecisionMode};

/// Output of a single checkpointed forward + rematerialized backward pass.
#[derive(Debug)]
pub struct CheckpointedStepResult {
    /// Unscaled mean cross-entropy loss for the micro-batch.
    pub loss: f32,
    /// Parameter gradients in exact [`TransformerLM::parameters`] order (scaled by `loss_scale`).
    pub grads: Vec<Tensor>,
    /// Total bytes stored across all saved layer-boundary checkpoints.
    pub checkpoint_bytes: usize,
}

fn accumulate_grads(
    all_params: &[&Var],
    param_grads: &mut [Tensor],
    store: &GradStore,
) -> TrainResult<()> {
    for (idx, param) in all_params.iter().enumerate() {
        if let Some(g) = store.get(param) {
            param_grads[idx] = param_grads[idx].add(g)?;
        }
    }
    Ok(())
}

/// Run a memory-efficient forward + rematerialized backward pass over [`TransformerLM`].
///
/// - During forward, each Transformer layer runs on a detached input so its internal
///   attention & FFN autograd graph is immediately freed after saving its compact
///   `[B, T, D]` input boundary in `precision` (`FP32`, `BF16`, or `FP16`).
/// - During backward, each layer is recomputed in reverse order and differentiated via
///   [`Var::backward_with_grad`], handling both tied and untied LM heads accurately.
pub fn checkpointed_forward_backward(
    model: &TransformerLM,
    input_ids: &[usize],
    targets: &[usize],
    batch_size: usize,
    seq_len: usize,
    precision: PrecisionMode,
    loss_scale: f32,
) -> TrainResult<CheckpointedStepResult> {
    if batch_size == 0 || seq_len == 0 {
        return Err(TrainError::InvalidConfig(
            "batch_size and seq_len must be > 0".into(),
        ));
    }
    let expected_tokens = batch_size * seq_len;
    if input_ids.len() != expected_tokens || targets.len() != expected_tokens {
        return Err(TrainError::InvalidConfig(format!(
            "expected {expected_tokens} input/target tokens, got inputs={} targets={}",
            input_ids.len(),
            targets.len()
        )));
    }
    if !loss_scale.is_finite() || loss_scale <= 0.0 {
        return Err(TrainError::InvalidConfig(format!(
            "loss_scale must be finite and > 0, got {loss_scale}"
        )));
    }

    let vocab = model.config().vocab_size;
    let all_params = model.parameters();
    let mut param_grads: Vec<Tensor> = Vec::with_capacity(all_params.len());
    for p in &all_params {
        param_grads.push(Tensor::zeros(p.shape().clone(), DType::F32, Device::Cpu)?);
    }

    // 1. Detached forward pass: save only compact layer input boundaries.
    let mut h_data = {
        let emb = model
            .tok_embeddings
            .forward(input_ids, [batch_size, seq_len])?;
        emb.data().clone()
    };

    let mut boundaries: Vec<CompactTensor> = Vec::with_capacity(model.layers.len());
    let mut checkpoint_bytes = 0usize;

    for layer in &model.layers {
        let boundary = precision.pack_tensor(&h_data)?;
        checkpoint_bytes += boundary.memory_bytes();
        let h_in = boundary.to_f32_tensor()?;
        boundaries.push(boundary);

        let detached = Var::constant(h_in);
        let out = layer.forward(&detached, &model.rope, 0, None)?;
        h_data = out.data().clone();
    }

    // 2. Final norm + LM head + CrossEntropyLoss backward.
    let final_boundary = precision.pack_tensor(&h_data)?;
    checkpoint_bytes += final_boundary.memory_bytes();
    let h_final_var = Var::new(final_boundary.to_f32_tensor()?, true);

    let normed = model.final_norm.forward(&h_final_var)?;
    let logits = if let Some(head) = &model.lm_head {
        head.forward(&normed)?
    } else {
        let wt = model.tok_embeddings.weight.transpose(0, 1)?;
        normed.matmul(&wt)?
    };
    let flat = logits.reshape([expected_tokens, vocab])?;
    let loss = CrossEntropyLoss::new().forward(&flat, targets)?;
    let raw_loss = loss.data().sum_all()?;

    let scaled_loss = if (loss_scale - 1.0).abs() > f32::EPSILON {
        loss.mul_scalar(loss_scale)?
    } else {
        loss
    };
    let head_store = scaled_loss.backward()?;
    accumulate_grads(&all_params, &mut param_grads, &head_store)?;

    let mut grad_h =
        head_store
            .get(&h_final_var)
            .cloned()
            .ok_or_else(|| TrainError::NumericalInstability {
                step: 0,
                detail: "missing upstream gradient at final transformer boundary".into(),
            })?;

    // 3. Reverse layer-by-layer rematerialization.
    for (layer_idx, layer) in model.layers.iter().enumerate().rev() {
        let h_in = boundaries[layer_idx].to_f32_tensor()?;
        let h_in_var = Var::new(h_in, true);
        let out = layer.forward(&h_in_var, &model.rope, 0, None)?;
        let layer_store = out.backward_with_grad(grad_h)?;
        accumulate_grads(&all_params, &mut param_grads, &layer_store)?;

        grad_h = layer_store.get(&h_in_var).cloned().ok_or_else(|| {
            TrainError::NumericalInstability {
                step: 0,
                detail: format!("missing upstream gradient at layer {layer_idx}"),
            }
        })?;
    }

    // 4. Embedding backward (adds into tok_embeddings.weight; handles tied LM head automatically).
    let emb = model
        .tok_embeddings
        .forward(input_ids, [batch_size, seq_len])?;
    let emb_store = emb.backward_with_grad(grad_h)?;
    accumulate_grads(&all_params, &mut param_grads, &emb_store)?;

    Ok(CheckpointedStepResult {
        loss: raw_loss,
        grads: param_grads,
        checkpoint_bytes,
    })
}

#[cfg(test)]
mod tests {
    use bitos_ai_model::ModelConfig;

    use super::*;
    use crate::mixed_precision::GradScaler;
    use crate::optimizer::{AdamW, AdamWConfig};

    fn tiny_model_config(tie_embeddings: bool) -> ModelConfig {
        ModelConfig {
            vocab_size: 32,
            d_model: 16,
            n_layers: 3,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 32,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings,
        }
    }

    #[test]
    fn checkpointed_backward_matches_standard_autograd_for_tied_and_untied_models() {
        let inputs = [1usize, 5, 9, 2, 7, 3, 11, 4];
        let targets = [5usize, 9, 2, 7, 3, 11, 4, 0];

        for tie in [true, false] {
            let model = TransformerLM::new(tiny_model_config(tie), 42).unwrap();

            // Standard full-graph forward + backward.
            let logits = model.forward(&inputs, 2, 4).unwrap();
            let flat = logits.reshape([8, 32]).unwrap();
            let std_loss = CrossEntropyLoss::new().forward(&flat, &targets).unwrap();
            let std_loss_val = std_loss.data().sum_all().unwrap();
            let std_store = std_loss.backward().unwrap();

            // Checkpointed rematerialized forward + backward in FP32.
            let ckpt = checkpointed_forward_backward(
                &model,
                &inputs,
                &targets,
                2,
                4,
                PrecisionMode::Fp32,
                1.0,
            )
            .unwrap();

            assert!(
                (std_loss_val - ckpt.loss).abs() < 1e-5,
                "loss mismatch (tie={tie}): std={std_loss_val} ckpt={}",
                ckpt.loss
            );

            for (idx, param) in model.parameters().iter().enumerate() {
                let std_g = std_store.get(param).unwrap().to_vec_f32().unwrap();
                let ckpt_g = ckpt.grads[idx].to_vec_f32().unwrap();
                assert_eq!(std_g.len(), ckpt_g.len());
                for (a, b) in std_g.iter().zip(ckpt_g.iter()) {
                    assert!(
                        (a - b).abs() < 1e-4,
                        "grad mismatch (tie={tie}, param={idx}): std={a} ckpt={b}"
                    );
                }
            }
        }
    }

    #[test]
    fn mixed_precision_bf16_and_fp16_checkpointed_training_converges_without_nans() {
        let inputs = [1usize, 2, 3, 4, 1, 2, 3, 4];
        let targets = [2usize, 3, 4, 1, 2, 3, 4, 1];

        for mode in [PrecisionMode::Bf16, PrecisionMode::Fp16] {
            let mut model = TransformerLM::new(tiny_model_config(true), 7).unwrap();
            let param_numels: Vec<usize> = model
                .parameters()
                .iter()
                .map(|p| p.data().numel())
                .collect();
            let mut opt = AdamW::new(
                AdamWConfig {
                    lr: 3e-2,
                    weight_decay: 0.0,
                    ..AdamWConfig::default()
                },
                &param_numels,
            )
            .unwrap();
            let mut scaler = GradScaler::for_precision(mode);

            let mut losses = Vec::new();
            for _ in 0..8 {
                let mut res = checkpointed_forward_backward(
                    &model,
                    &inputs,
                    &targets,
                    2,
                    4,
                    mode,
                    scaler.scale(),
                )
                .unwrap();
                assert!(res.loss.is_finite());
                // Compact 16-bit boundary storage: (n_layers + 1) * B * T * D * 2 bytes.
                assert_eq!(res.checkpoint_bytes, 4 * 8 * 16 * 2);

                let mut params_mut = model.parameters_mut();
                let outcome = scaler
                    .step_optimizer(&mut opt, &mut params_mut, &mut res.grads, 3e-2)
                    .unwrap();
                assert!(outcome.stepped);
                losses.push(res.loss);
            }

            assert!(
                losses[losses.len() - 1] < losses[0],
                "{mode:?} checkpointed training loss did not decrease: {losses:?}"
            );
        }
    }
}
