//! LoRA (Low-Rank Adaptation) adapter layers with merge/unmerge support (T-04.8).
//!
//! Freezes pretrained base weights (`requires_grad = false`) and trains only
//! low-rank matrices `A` (`[rank, in]`) and `B` (`[out, rank]`) with scaling `alpha / rank`.

use bitos_ai_core::nn::Linear;
use bitos_ai_core::{DType, Device, Tensor, Var};

use crate::error::{ModelError, ModelResult};

/// Configuration for LoRA adapters.
#[derive(Debug, Clone)]
pub struct LoraConfig {
    /// Low-rank bottleneck dimension `r` (e.g., `8` or `16`).
    pub rank: usize,
    /// LoRA scaling factor `alpha` (effective scale = `alpha / rank`).
    pub alpha: f32,
    /// Target module names (e.g., `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`).
    pub target_modules: Vec<String>,
}

impl Default for LoraConfig {
    fn default() -> Self {
        Self {
            rank: 8,
            alpha: 16.0,
            target_modules: vec![
                "q_proj".to_owned(),
                "k_proj".to_owned(),
                "v_proj".to_owned(),
                "o_proj".to_owned(),
            ],
        }
    }
}

impl LoraConfig {
    /// Validate LoRA configuration.
    pub fn validate(&self) -> ModelResult<()> {
        if self.rank == 0 {
            return Err(ModelError::InvalidConfig("LoRA rank must be > 0".into()));
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 {
            return Err(ModelError::InvalidConfig(format!(
                "LoRA alpha must be finite and > 0, got {}",
                self.alpha
            )));
        }
        Ok(())
    }

    /// Effective adapter scaling `alpha / rank`.
    #[must_use]
    pub fn scaling(&self) -> f32 {
        self.alpha / (self.rank as f32)
    }
}

/// Frozen [`Linear`] layer augmented with trainable low-rank `(lora_a, lora_b)` adapters.
#[derive(Debug, Clone)]
pub struct LoraLinear {
    /// Frozen base weight matrix of shape `[out_features, in_features]` (`requires_grad = false`).
    pub base_weight: Var,
    /// Optional frozen base bias of shape `[out_features]`.
    pub base_bias: Option<Var>,
    /// Trainable down-projection `A` of shape `[rank, in_features]`.
    pub lora_a: Var,
    /// Trainable up-projection `B` of shape `[out_features, rank]` (zero-initialized).
    pub lora_b: Var,
    scaling: f32,
    merged: bool,
}

impl LoraLinear {
    /// Wrap an existing [`Linear`] layer with frozen base weights and freshly initialized LoRA `(A, B)`.
    pub fn from_linear(base: &Linear, config: &LoraConfig, seed: u64) -> ModelResult<Self> {
        config.validate()?;
        let out_features = base.weight.dims()[0];
        let in_features = base.weight.dims()[1];

        let std = (1.0 / (in_features as f32)).sqrt();
        let lora_a = Var::param(Tensor::randn_with(
            [config.rank, in_features],
            0.0,
            std,
            seed,
            DType::F32,
            Device::Cpu,
        )?);
        // Zero-init B so initial adapter contribution `(B @ A) * scaling == 0`.
        let lora_b = Var::param(Tensor::zeros(
            [out_features, config.rank],
            DType::F32,
            Device::Cpu,
        )?);

        Ok(Self {
            base_weight: base.weight.detach(),
            base_bias: base.bias.as_ref().map(Var::detach),
            lora_a,
            lora_b,
            scaling: config.scaling(),
            merged: false,
        })
    }

    /// Returns `true` if LoRA weights are currently merged into `base_weight`.
    #[must_use]
    pub const fn is_merged(&self) -> bool {
        self.merged
    }

    /// Forward pass:
    /// - When unmerged: `x @ W^T + ((x @ A^T) @ B^T) * scaling (+ bias)`
    /// - When merged: `x @ W_merged^T (+ bias)` (zero extra inference cost)
    pub fn forward(&self, x: &Var) -> ModelResult<Var> {
        let wt = self.base_weight.transpose(0, 1)?;
        let mut out = x.matmul(&wt)?;

        if !self.merged {
            let at = self.lora_a.transpose(0, 1)?;
            let bt = self.lora_b.transpose(0, 1)?;
            let delta = x.matmul(&at)?.matmul(&bt)?.mul_scalar(self.scaling)?;
            out = out.add(&delta)?;
        }

        if let Some(bias) = &self.base_bias {
            out = out.add(bias)?;
        }
        Ok(out)
    }

    /// Compute the low-rank weight delta `(B @ A) * scaling` of shape `[out_features, in_features]`.
    fn adapter_delta(&self) -> ModelResult<Tensor> {
        Ok(self
            .lora_b
            .data()
            .matmul(self.lora_a.data())?
            .mul_scalar(self.scaling)?)
    }

    /// Merge LoRA delta directly into `base_weight` for zero-overhead inference.
    pub fn merge(&mut self) -> ModelResult<()> {
        if self.merged {
            return Ok(());
        }
        let delta = self.adapter_delta()?;
        let merged_w = self.base_weight.data().add(&delta)?;
        self.base_weight = Var::constant(merged_w);
        self.merged = true;
        Ok(())
    }

    /// Subtract LoRA delta from `base_weight` to restore original frozen weights or swap adapters.
    pub fn unmerge(&mut self) -> ModelResult<()> {
        if !self.merged {
            return Ok(());
        }
        let delta = self.adapter_delta()?;
        let restored_w = self.base_weight.data().sub(&delta)?;
        self.base_weight = Var::constant(restored_w);
        self.merged = false;
        Ok(())
    }

    /// Borrow ONLY the trainable low-rank `(A, B)` parameters (`base_weight` remains frozen).
    #[must_use]
    pub fn trainable_parameters(&self) -> Vec<&Var> {
        vec![&self.lora_a, &self.lora_b]
    }

    /// Mutably borrow ONLY the trainable low-rank `(A, B)` parameters.
    pub fn trainable_parameters_mut(&mut self) -> Vec<&mut Var> {
        vec![&mut self.lora_a, &mut self.lora_b]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lora_trains_only_low_rank_adapters_and_merges_unmerges_cleanly() {
        let base = Linear::new(16, 8, true, 10).unwrap();
        let orig_base_weights = base.weight.data().to_vec_f32().unwrap();

        let cfg = LoraConfig {
            rank: 4,
            alpha: 8.0,
            ..LoraConfig::default()
        };
        let mut lora = LoraLinear::from_linear(&base, &cfg, 20).unwrap();

        let x = Var::constant(Tensor::randn([4, 16], 30, DType::F32, Device::Cpu).unwrap());
        let target = Var::constant(Tensor::randn([4, 8], 31, DType::F32, Device::Cpu).unwrap());

        // Step 0: zero-initialized B means LoRA output equals base Linear output identically.
        let y_base = base.forward(&x).unwrap();
        let y_init = lora.forward(&x).unwrap();
        assert_eq!(
            y_base.data().as_f32_slice().unwrap(),
            y_init.data().as_f32_slice().unwrap()
        );

        // Train ONLY (lora_a, lora_b) for 40 steps with SGD.
        let mut first_loss = 0.0f32;
        let mut last_loss = 0.0f32;
        for step in 0..40 {
            let pred = lora.forward(&x).unwrap();
            let diff = pred.sub(&target).unwrap();
            let loss = diff.mul(&diff).unwrap().mean_all().unwrap();
            let lv = loss.data().sum_all().unwrap();
            if step == 0 {
                first_loss = lv;
            }
            last_loss = lv;

            let store = loss.backward().unwrap();
            // Frozen base weight must have NO gradient.
            assert!(store.get(&lora.base_weight).is_none());

            for p in lora.trainable_parameters_mut() {
                let g = store.get(p).unwrap();
                let updated = p.data().sub(&g.mul_scalar(0.2).unwrap()).unwrap();
                *p = Var::param(updated);
            }
        }

        assert!(
            last_loss < first_loss * 0.2,
            "LoRA failed to converge: {first_loss} -> {last_loss}"
        );
        assert_eq!(
            lora.base_weight.data().to_vec_f32().unwrap(),
            orig_base_weights
        );

        // Merge -> output must match unmerged forward within float tolerance.
        let unmerged_out = lora.forward(&x).unwrap().data().to_vec_f32().unwrap();
        lora.merge().unwrap();
        assert!(lora.is_merged());
        let merged_out = lora.forward(&x).unwrap().data().to_vec_f32().unwrap();
        for (a, b) in unmerged_out.iter().zip(merged_out.iter()) {
            assert!((a - b).abs() < 1e-5, "merge mismatch: {a} vs {b}");
        }

        // Unmerge -> base weights restored cleanly.
        lora.unmerge().unwrap();
        assert!(!lora.is_merged());
        for (a, b) in lora
            .base_weight
            .data()
            .to_vec_f32()
            .unwrap()
            .iter()
            .zip(orig_base_weights.iter())
        {
            assert!((a - b).abs() < 1e-5, "unmerge mismatch: {a} vs {b}");
        }
    }
}
