//! Mixed Precision (`BF16`/`FP16`) storage & dynamic loss scaling (`GradScaler`) (T-06.6).
//!
//! Keeps master weights and optimizer moments in `FP32` for numerical stability while
//! rounding forward activations/weights to `BF16`/`FP16` representable values in
//! non-checkpointed execution, packing activation checkpoint boundaries into compact
//! 16-bit buffers (~50% memory reduction), and protecting `FP16` gradients from
//! underflow/overflow with automatic dynamic loss scaling.

use bitos_ai_core::dtype::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits};
use bitos_ai_core::{DType, Shape, Tensor, TensorStorage, Var};
use bitos_ai_model::ModelConfig;
use serde::{Deserialize, Serialize};

use crate::error::{TrainError, TrainResult};
use crate::optimizer::AdamW;

/// Training compute/activation precision mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrecisionMode {
    /// Full 32-bit IEEE-754 floating point (baseline).
    #[default]
    Fp32,
    /// Brain Float 16 (same exponent range as `FP32`; no loss scaling needed).
    Bf16,
    /// IEEE-754 Half Precision (requires [`GradScaler`] dynamic loss scaling).
    Fp16,
}

impl PrecisionMode {
    /// Number of bytes per scalar element in this precision mode.
    #[must_use]
    pub const fn bytes_per_element(self) -> usize {
        match self {
            Self::Fp32 => 4,
            Self::Bf16 | Self::Fp16 => 2,
        }
    }

    /// Compute dtype used to round activations and weights during forward execution.
    #[must_use]
    pub const fn compute_dtype(self) -> DType {
        match self {
            Self::Fp32 => DType::F32,
            Self::Bf16 => DType::BF16,
            Self::Fp16 => DType::F16,
        }
    }

    /// Returns `true` if this precision requires dynamic loss scaling (`FP16`).
    #[must_use]
    pub const fn uses_loss_scaling(self) -> bool {
        matches!(self, Self::Fp16)
    }

    /// Round-trip an `f32` value through this precision's representable bit pattern.
    #[must_use]
    pub fn cast_scalar(self, value: f32) -> f32 {
        match self {
            Self::Fp32 => value,
            Self::Bf16 => bf16_bits_to_f32(f32_to_bf16_bits(value)),
            Self::Fp16 => f16_bits_to_f32(f32_to_f16_bits(value)),
        }
    }

    /// Pack an `F32` [`Tensor`] into a compact [`CompactTensor`] using this precision.
    pub fn pack_tensor(self, tensor: &Tensor) -> TrainResult<CompactTensor> {
        let data = tensor.to_vec_f32()?;
        let shape = tensor.shape().clone();
        let buffer = match self {
            Self::Fp32 => CompactBuffer::F32(data),
            Self::Bf16 => {
                let packed = data.into_iter().map(f32_to_bf16_bits).collect();
                CompactBuffer::Bf16(packed)
            }
            Self::Fp16 => {
                let packed = data.into_iter().map(f32_to_f16_bits).collect();
                CompactBuffer::F16(packed)
            }
        };
        Ok(CompactTensor {
            shape,
            mode: self,
            buffer,
        })
    }
}

#[derive(Debug, Clone)]
enum CompactBuffer {
    F32(Vec<f32>),
    Bf16(Vec<u16>),
    F16(Vec<u16>),
}

/// Memory-compact tensor representation (`FP32`, `BF16`, or `FP16`).
///
/// Used to store activation checkpoints and reduced-precision intermediate tensors at
/// half the memory footprint of `FP32`.
#[derive(Debug, Clone)]
pub struct CompactTensor {
    shape: Shape,
    mode: PrecisionMode,
    buffer: CompactBuffer,
}

impl CompactTensor {
    /// Original tensor shape.
    #[must_use]
    pub const fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Precision mode used to pack this tensor.
    #[must_use]
    pub const fn mode(&self) -> PrecisionMode {
        self.mode
    }

    /// Total number of scalar elements.
    #[must_use]
    pub fn numel(&self) -> usize {
        match &self.buffer {
            CompactBuffer::F32(v) => v.len(),
            CompactBuffer::Bf16(v) | CompactBuffer::F16(v) => v.len(),
        }
    }

    /// Exact payload memory footprint in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        match &self.buffer {
            CompactBuffer::F32(v) => v.len() * std::mem::size_of::<f32>(),
            CompactBuffer::Bf16(v) | CompactBuffer::F16(v) => v.len() * std::mem::size_of::<u16>(),
        }
    }

    /// Unpack back into a contiguous `FP32` [`Tensor`] for compute.
    pub fn to_f32_tensor(&self) -> TrainResult<Tensor> {
        let values: Vec<f32> = match &self.buffer {
            CompactBuffer::F32(v) => v.clone(),
            CompactBuffer::Bf16(v) => v.iter().copied().map(bf16_bits_to_f32).collect(),
            CompactBuffer::F16(v) => v.iter().copied().map(f16_bits_to_f32).collect(),
        };
        let tensor = Tensor::from_storage(self.shape.clone(), TensorStorage::from_f32_vec(values))?;
        Ok(tensor)
    }
}

/// Configuration for dynamic loss scaling ([`GradScaler`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GradScalerConfig {
    /// Initial loss scale factor (standard `FP16` default: `65_536.0`).
    pub init_scale: f32,
    /// Factor by which scale grows after `growth_interval` consecutive clean steps.
    pub growth_factor: f32,
    /// Factor by which scale backs off immediately upon detecting `NaN`/`Inf` gradients.
    pub backoff_factor: f32,
    /// Consecutive overflow-free steps before growing the scale.
    pub growth_interval: usize,
    /// Minimum allowed loss scale floor.
    pub min_scale: f32,
    /// Maximum allowed loss scale ceiling.
    pub max_scale: f32,
    /// Whether dynamic loss scaling is active (`true` for `FP16`, `false` for `FP32`/`BF16`).
    pub enabled: bool,
}

impl Default for GradScalerConfig {
    fn default() -> Self {
        Self {
            init_scale: 65_536.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 2_000,
            min_scale: 1.0,
            max_scale: 16_777_216.0,
            enabled: true,
        }
    }
}

impl GradScalerConfig {
    /// Construct a disabled no-op scaler configuration (used for `FP32` and `BF16`).
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            init_scale: 1.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 2_000,
            min_scale: 1.0,
            max_scale: 16_777_216.0,
            enabled: false,
        }
    }

    /// Validate scaler configuration invariants.
    pub fn validate(&self) -> TrainResult<()> {
        if !self.init_scale.is_finite() || self.init_scale <= 0.0 {
            return Err(TrainError::InvalidConfig(format!(
                "GradScaler init_scale must be finite and > 0, got {}",
                self.init_scale
            )));
        }
        if !self.growth_factor.is_finite() || self.growth_factor <= 1.0 {
            return Err(TrainError::InvalidConfig(format!(
                "GradScaler growth_factor must be > 1.0, got {}",
                self.growth_factor
            )));
        }
        if !self.backoff_factor.is_finite() || !(0.0..1.0).contains(&self.backoff_factor) {
            return Err(TrainError::InvalidConfig(format!(
                "GradScaler backoff_factor must be in (0, 1), got {}",
                self.backoff_factor
            )));
        }
        if self.growth_interval == 0 {
            return Err(TrainError::InvalidConfig(
                "GradScaler growth_interval must be > 0".into(),
            ));
        }
        if !self.min_scale.is_finite()
            || !self.max_scale.is_finite()
            || self.min_scale <= 0.0
            || self.max_scale < self.min_scale
        {
            return Err(TrainError::InvalidConfig(format!(
                "GradScaler min_scale ({}) / max_scale ({}) invalid",
                self.min_scale, self.max_scale
            )));
        }
        Ok(())
    }
}

/// Outcome of a [`GradScaler::step_optimizer`] call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScaledStepOutcome {
    /// `true` if gradients were finite and the optimizer updated weights; `false` if skipped.
    pub stepped: bool,
    /// Pre-clip global gradient L2 norm when `stepped == true`.
    pub grad_norm: Option<f32>,
    /// Active loss scale after this step's growth/backoff update.
    pub loss_scale: f32,
}

/// Serializable dynamic-loss-scaler state for exact training resume.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GradScalerState {
    pub config: GradScalerConfig,
    pub scale: f32,
    pub growth_tracker: usize,
    pub skipped_steps: u64,
}

/// Dynamic Loss Scaler preventing `FP16` gradient underflow and `NaN`/`Inf` weight corruption.
#[derive(Debug, Clone)]
pub struct GradScaler {
    config: GradScalerConfig,
    scale: f32,
    growth_tracker: usize,
    skipped_steps: u64,
}

impl GradScaler {
    /// Create a validated [`GradScaler`].
    pub fn new(config: GradScalerConfig) -> TrainResult<Self> {
        config.validate()?;
        let scale = if config.enabled {
            config.init_scale.clamp(config.min_scale, config.max_scale)
        } else {
            1.0
        };
        Ok(Self {
            config,
            scale,
            growth_tracker: 0,
            skipped_steps: 0,
        })
    }

    /// Create the standard [`GradScaler`] for a given [`PrecisionMode`].
    ///
    /// Enabled for `FP16`; disabled pass-through for `BF16` and `FP32`.
    #[must_use]
    pub fn for_precision(mode: PrecisionMode) -> Self {
        let config = if mode.uses_loss_scaling() {
            GradScalerConfig::default()
        } else {
            GradScalerConfig::disabled()
        };
        Self {
            scale: if config.enabled {
                config.init_scale
            } else {
                1.0
            },
            config,
            growth_tracker: 0,
            skipped_steps: 0,
        }
    }

    /// Snapshot the full scaler state for checkpoint serialization.
    #[must_use]
    pub const fn state(&self) -> GradScalerState {
        GradScalerState {
            config: self.config,
            scale: self.scale,
            growth_tracker: self.growth_tracker,
            skipped_steps: self.skipped_steps,
        }
    }

    /// Restore scaler state from a checkpoint after validating configuration and scale.
    pub fn load_state(&mut self, state: GradScalerState) -> TrainResult<()> {
        state.config.validate()?;
        if !state.scale.is_finite() || state.scale <= 0.0 {
            return Err(TrainError::InvalidConfig(format!(
                "GradScaler checkpoint scale must be finite and > 0, got {}",
                state.scale
            )));
        }
        let scale = if state.config.enabled {
            if state.scale < state.config.min_scale || state.scale > state.config.max_scale {
                return Err(TrainError::InvalidConfig(format!(
                    "GradScaler checkpoint scale {} outside [{} , {}]",
                    state.scale, state.config.min_scale, state.config.max_scale
                )));
            }
            state.scale
        } else {
            1.0
        };
        self.config = state.config;
        self.scale = scale;
        self.growth_tracker = state.growth_tracker;
        self.skipped_steps = state.skipped_steps;
        Ok(())
    }

    /// Current active loss scale factor (`1.0` when disabled).
    #[must_use]
    pub const fn scale(&self) -> f32 {
        if self.config.enabled { self.scale } else { 1.0 }
    }

    /// Whether dynamic loss scaling is enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    /// Total number of optimizer steps skipped due to gradient overflow/`NaN`.
    #[must_use]
    pub const fn skipped_steps(&self) -> u64 {
        self.skipped_steps
    }

    /// Consecutive clean steps since the last scale adjustment.
    #[must_use]
    pub const fn growth_tracker(&self) -> usize {
        self.growth_tracker
    }

    /// Multiply `loss` by the current loss scale before calling `.backward()`.
    pub fn scale_loss(&self, loss: &Var) -> TrainResult<Var> {
        if !self.config.enabled {
            return Ok(loss.clone());
        }
        Ok(loss.mul_scalar(self.scale)?)
    }

    /// Unscale `grads` in-place by `1 / scale` and return `Ok(true)` iff every gradient element is finite.
    ///
    /// If any element is `NaN` or `±Inf`, returns `Ok(false)` so the caller can safely skip
    /// the optimizer step and back off the loss scale.
    pub fn unscale_and_check(&self, grads: &mut [Tensor]) -> TrainResult<bool> {
        let inv_scale = if self.config.enabled {
            1.0 / self.scale
        } else {
            1.0
        };
        let mut all_finite = true;
        for grad in grads.iter_mut() {
            let mut vals = grad.to_vec_f32()?;
            for v in &mut vals {
                let unscaled = *v * inv_scale;
                if !unscaled.is_finite() {
                    all_finite = false;
                }
                *v = unscaled;
            }
            if self.config.enabled {
                *grad =
                    Tensor::from_storage(grad.shape().clone(), TensorStorage::from_f32_vec(vals))?;
            }
        }
        Ok(all_finite)
    }

    /// Unscale gradients, guard against `NaN`/`Inf`, step `optimizer` if finite, and update the loss scale.
    pub fn step_optimizer(
        &mut self,
        optimizer: &mut AdamW,
        params: &mut [&mut Var],
        grads: &mut [Tensor],
        lr: f32,
    ) -> TrainResult<ScaledStepOutcome> {
        let finite = self.unscale_and_check(grads)?;

        if !finite {
            self.skipped_steps = self.skipped_steps.saturating_add(1);
            if self.config.enabled {
                self.scale = (self.scale * self.config.backoff_factor).max(self.config.min_scale);
                self.growth_tracker = 0;
            }
            return Ok(ScaledStepOutcome {
                stepped: false,
                grad_norm: None,
                loss_scale: self.scale(),
            });
        }

        let grad_norm = optimizer.step_with_lr(params, grads, lr)?;

        if self.config.enabled {
            self.growth_tracker += 1;
            if self.growth_tracker >= self.config.growth_interval {
                self.scale = (self.scale * self.config.growth_factor).min(self.config.max_scale);
                self.growth_tracker = 0;
            }
        }

        Ok(ScaledStepOutcome {
            stepped: true,
            grad_norm: Some(grad_norm),
            loss_scale: self.scale(),
        })
    }
}

/// Analytical training memory estimator comparing `FP32` baseline vs Mixed Precision + Checkpointing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrainingMemoryEstimate {
    /// Bytes held by live forward-pass activations (attention, FFN, residuals).
    pub activation_bytes: usize,
    /// Bytes held by saved checkpoint boundary tensors (`0` when checkpointing is off).
    pub checkpoint_boundary_bytes: usize,
    /// Bytes held by active working weights & gradients during compute.
    pub working_weight_bytes: usize,
}

impl TrainingMemoryEstimate {
    /// Total estimated working training memory in bytes.
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.activation_bytes + self.checkpoint_boundary_bytes + self.working_weight_bytes
    }

    /// Estimate activation and working memory for a decoder-only Transformer step.
    #[must_use]
    pub fn estimate_transformer(
        model_cfg: &ModelConfig,
        batch_size: usize,
        seq_len: usize,
        precision: PrecisionMode,
        activation_checkpointing: bool,
    ) -> Self {
        let bpe = precision.bytes_per_element();
        let bt = batch_size * seq_len;
        // Per-layer live activations: Q, K, V, attn_scores (B*H*T*T), attn_out, gate, up, silu, residual.
        let per_layer_elements = bt * (4 * model_cfg.d_model + 3 * model_cfg.ffn_dim)
            + batch_size * model_cfg.n_heads * seq_len * seq_len;
        let per_layer_bytes = per_layer_elements * bpe;

        let (activation_bytes, checkpoint_boundary_bytes) = if activation_checkpointing {
            // Only 1 layer's internal graph is alive at any instant during recomputation,
            // plus `n_layers` compact `[B, T, D]` boundary checkpoints.
            (
                per_layer_bytes,
                model_cfg.n_layers * bt * model_cfg.d_model * bpe,
            )
        } else {
            (model_cfg.n_layers * per_layer_bytes, 0)
        };

        // Working weights + gradients in the active precision.
        let working_weight_bytes = model_cfg.estimated_param_count() * bpe;

        Self {
            activation_bytes,
            checkpoint_boundary_bytes,
            working_weight_bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use bitos_ai_core::{DType, Device};

    use super::*;
    use crate::optimizer::AdamWConfig;

    #[test]
    fn compact_tensor_bf16_and_fp16_halve_memory_and_roundtrip() {
        let src = Tensor::from_storage(
            Shape::new(vec![4, 8]),
            TensorStorage::from_f32_vec((0..32).map(|i| (i as f32 - 16.0) * 0.125).collect()),
        )
        .unwrap();

        let fp32 = PrecisionMode::Fp32.pack_tensor(&src).unwrap();
        let bf16 = PrecisionMode::Bf16.pack_tensor(&src).unwrap();
        let fp16 = PrecisionMode::Fp16.pack_tensor(&src).unwrap();

        assert_eq!(fp32.memory_bytes(), 32 * 4);
        assert_eq!(bf16.memory_bytes(), 32 * 2);
        assert_eq!(fp16.memory_bytes(), 32 * 2);

        let src_vals = src.to_vec_f32().unwrap();
        let bf16_vals = bf16.to_f32_tensor().unwrap().to_vec_f32().unwrap();
        let fp16_vals = fp16.to_f32_tensor().unwrap().to_vec_f32().unwrap();

        for i in 0..src_vals.len() {
            assert!((src_vals[i] - bf16_vals[i]).abs() < 1e-2);
            assert!((src_vals[i] - fp16_vals[i]).abs() < 1e-3);
        }
    }

    #[test]
    fn grad_scaler_backs_off_on_nan_without_corrupting_weights_and_grows_on_clean_steps() {
        let cfg = GradScalerConfig {
            init_scale: 1024.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 2,
            min_scale: 1.0,
            max_scale: 8192.0,
            enabled: true,
        };
        let mut scaler = GradScaler::new(cfg).unwrap();

        let mut weight = Var::new(
            Tensor::from_storage(
                Shape::new(vec![2, 2]),
                TensorStorage::from_f32_vec(vec![1.0, 2.0, 3.0, 4.0]),
            )
            .unwrap(),
            true,
        );
        let mut opt = AdamW::new(AdamWConfig::default(), &[4]).unwrap();

        // 1. Inject an overflow (Inf) gradient -> step must be skipped, weights untouched, scale halved.
        let mut bad_grads = vec![
            Tensor::from_storage(
                Shape::new(vec![2, 2]),
                TensorStorage::from_f32_vec(vec![1.0, f32::INFINITY, 0.5, 0.25]),
            )
            .unwrap(),
        ];
        let outcome = scaler
            .step_optimizer(&mut opt, &mut [&mut weight], &mut bad_grads, 1e-3)
            .unwrap();
        assert!(!outcome.stepped);
        assert!(outcome.grad_norm.is_none());
        assert_eq!(scaler.skipped_steps(), 1);
        assert!((scaler.scale() - 512.0).abs() < 1e-6);
        assert_eq!(
            weight.data().to_vec_f32().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );

        // 2. Two consecutive clean scaled steps -> weights update cleanly and scale grows 2x (512 -> 1024).
        for step_idx in 0..2 {
            let scaled_val = 0.1 * scaler.scale();
            let mut good_grads = vec![
                Tensor::from_storage(
                    Shape::new(vec![2, 2]),
                    TensorStorage::from_f32_vec(vec![scaled_val; 4]),
                )
                .unwrap(),
            ];
            let res = scaler
                .step_optimizer(&mut opt, &mut [&mut weight], &mut good_grads, 1e-2)
                .unwrap();
            assert!(res.stepped);
            assert!(res.grad_norm.unwrap().is_finite());
            if step_idx == 1 {
                assert!((scaler.scale() - 1024.0).abs() < 1e-6);
            }
        }
        assert!(
            weight
                .data()
                .to_vec_f32()
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
    }

    #[test]
    fn mixed_precision_plus_checkpointing_cuts_memory_by_over_50_percent() {
        let model_cfg = ModelConfig {
            vocab_size: 32_000,
            d_model: 512,
            n_layers: 8,
            n_heads: 8,
            n_kv_heads: 4,
            ffn_dim: 1536,
            max_seq_len: 1024,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        let baseline = TrainingMemoryEstimate::estimate_transformer(
            &model_cfg,
            4,
            256,
            PrecisionMode::Fp32,
            false,
        );
        let optimized = TrainingMemoryEstimate::estimate_transformer(
            &model_cfg,
            4,
            256,
            PrecisionMode::Bf16,
            true,
        );
        let ratio = optimized.total_bytes() as f64 / baseline.total_bytes() as f64;
        assert!(
            ratio <= 0.50,
            "expected >=50% memory reduction, got ratio {ratio:.3} ({} vs {})",
            optimized.total_bytes(),
            baseline.total_bytes()
        );
        // Verify dummy zeros allocation compiles and works cleanly.
        let _z = Tensor::zeros([2, 2], DType::F32, Device::Cpu).unwrap();
    }
}
