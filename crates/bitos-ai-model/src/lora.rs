//! LoRA (Low-Rank Adaptation) adapter layers with merge/unmerge support (T-04.8).
//!
//! Freezes pretrained base weights (`requires_grad = false`) and trains only
//! low-rank matrices `A` (`[rank, in]`) and `B` (`[out, rank]`) with scaling `alpha / rank`.

use bitos_ai_core::nn::Linear;
use bitos_ai_core::{DType, Device, SeededRng, Tensor, Var};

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
    /// LoRA training dropout probability applied to adapter inputs (`0.0..1.0`).
    pub dropout: f32,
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
            dropout: 0.0,
        }
    }
}

/// Validate a LoRA dropout probability (must be finite and in `0.0..1.0`).
fn validate_dropout(dropout: f32) -> ModelResult<()> {
    if !dropout.is_finite() || !(0.0..1.0).contains(&dropout) {
        return Err(ModelError::InvalidConfig(format!(
            "LoRA dropout must be finite and in [0, 1), got {dropout}"
        )));
    }
    Ok(())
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
        validate_dropout(self.dropout)?;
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
    /// Exact delta applied by [`Self::merge`], retained for lossless [`Self::unmerge`].
    merged_delta: Option<Tensor>,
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
            merged_delta: None,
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

    /// Training forward pass with inverted dropout on the adapter input.
    ///
    /// Each element of `x` feeding `lora_a` is kept with probability `1 - dropout`
    /// and scaled by `1 / (1 - dropout)`, otherwise zeroed. The mask is drawn
    /// deterministically from a SplitMix64 stream seeded by `seed` in row-major order.
    /// When merged or `dropout == 0.0`, this is identical to [`Self::forward`].
    pub fn forward_with_dropout(&self, x: &Var, dropout: f32, seed: u64) -> ModelResult<Var> {
        validate_dropout(dropout)?;
        if self.merged || dropout == 0.0 {
            return self.forward(x);
        }

        let wt = self.base_weight.transpose(0, 1)?;
        let mut out = x.matmul(&wt)?;

        // Inverted dropout mask applied elementwise in row-major order.
        let keep_scale = 1.0 / (1.0 - dropout);
        let mut rng = SeededRng::new(seed);
        let mut mask = Vec::with_capacity(x.data().numel());
        for _ in 0..x.data().numel() {
            let sample = rng.next_open_closed_f64() as f32;
            mask.push(if sample >= dropout { keep_scale } else { 0.0 });
        }
        let mask = Var::constant(Tensor::from_slice(&mask, x.dims().to_vec())?);
        let dropped_x = x.mul(&mask)?;

        let at = self.lora_a.transpose(0, 1)?;
        let bt = self.lora_b.transpose(0, 1)?;
        let delta = dropped_x
            .matmul(&at)?
            .matmul(&bt)?
            .mul_scalar(self.scaling)?;
        out = out.add(&delta)?;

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
        self.merged_delta = Some(delta);
        self.merged = true;
        Ok(())
    }

    /// Subtract the exact applied LoRA delta from `base_weight` to restore original frozen weights.
    pub fn unmerge(&mut self) -> ModelResult<()> {
        if !self.merged {
            return Ok(());
        }
        let delta = self.merged_delta.take().ok_or_else(|| {
            ModelError::InvalidConfig("merged LoRA state is missing delta".into())
        })?;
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
            dropout: 0.0,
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

    fn make_lora_with_nonzero_b(seed: u64) -> (LoraLinear, Var) {
        let base = Linear::new(16, 8, true, 10).unwrap();
        let cfg = LoraConfig {
            rank: 4,
            alpha: 8.0,
            target_modules: vec!["q_proj".to_owned()],
            dropout: 0.0,
        };
        let mut lora = LoraLinear::from_linear(&base, &cfg, seed).unwrap();
        // Zero-init B would hide adapter dropout; populate it for meaningful tests.
        lora.lora_b = Var::param(
            Tensor::randn_with(
                [8, 4],
                0.0,
                0.5,
                seed.wrapping_add(1),
                DType::F32,
                Device::Cpu,
            )
            .unwrap(),
        );
        let x = Var::constant(
            Tensor::randn_with(
                [32, 16],
                0.0,
                1.0,
                seed.wrapping_add(2),
                DType::F32,
                Device::Cpu,
            )
            .unwrap(),
        );
        (lora, x)
    }

    #[test]
    fn dropout_zero_matches_forward() {
        let (lora, x) = make_lora_with_nonzero_b(42);
        let expected = lora.forward(&x).unwrap().data().to_vec_f32().unwrap();
        let actual = lora
            .forward_with_dropout(&x, 0.0, 44)
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
        assert_eq!(expected.len(), actual.len());
        for (a, b) in expected.iter().zip(actual.iter()) {
            assert!((a - b).abs() <= 1e-6, "dropout=0 mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn dropout_same_seed_reproducible_and_different_seeds_differ() {
        let (lora, x) = make_lora_with_nonzero_b(7);
        let first = lora
            .forward_with_dropout(&x, 0.5, 51)
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
        let second = lora
            .forward_with_dropout(&x, 0.5, 51)
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
        let other = lora
            .forward_with_dropout(&x, 0.5, 52)
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
        assert_eq!(first, second);
        assert_ne!(first, other);
    }

    #[test]
    fn invalid_dropout_is_rejected() {
        let (lora, x) = make_lora_with_nonzero_b(11);
        for bad in [-0.1f32, f32::NAN, 1.0, f32::INFINITY] {
            let cfg = LoraConfig {
                rank: 4,
                alpha: 8.0,
                target_modules: vec![],
                dropout: bad,
            };
            assert!(
                matches!(cfg.validate(), Err(ModelError::InvalidConfig(_))),
                "config validate accepted dropout {bad}"
            );
            assert!(
                matches!(
                    lora.forward_with_dropout(&x, bad, 3),
                    Err(ModelError::InvalidConfig(_))
                ),
                "forward_with_dropout accepted dropout {bad}"
            );
        }
    }

    #[test]
    fn dropout_scales_surviving_activations_with_inverted_scaling() {
        let in_features = 16usize;
        let out_features = 8usize;
        let rank = 4usize;
        let rows = 128usize;
        let base = Linear::new(in_features, out_features, false, 13).unwrap();
        let cfg = LoraConfig {
            rank,
            alpha: rank as f32,
            target_modules: vec![],
            dropout: 0.5,
        };
        let mut lora = LoraLinear::from_linear(&base, &cfg, 17).unwrap();
        // Zero base so output equals adapter contribution only, scaling = 1.
        lora.base_weight = Var::constant(
            Tensor::zeros([out_features, in_features], DType::F32, Device::Cpu).unwrap(),
        );
        lora.base_bias = None;
        lora.lora_a = Var::param(
            Tensor::from_slice(&vec![1.0f32; rank * in_features], vec![rank, in_features]).unwrap(),
        );
        lora.lora_b = Var::param(
            Tensor::from_slice(&vec![1.0f32; out_features * rank], vec![out_features, rank])
                .unwrap(),
        );
        let x = Var::constant(
            Tensor::from_slice(&vec![1.0f32; rows * in_features], vec![rows, in_features]).unwrap(),
        );
        let y = lora
            .forward_with_dropout(&x, 0.5, 99)
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();

        // Per row: each kept element contributes 2.0 (inverted scaling), summed over
        // `in_features` and replicated `rank` times via B. Expected mean = in_features * 2
        // * 0.5 * rank = 64; unscaled mask would give 32.
        let mut mean = 0.0f64;
        for &val in &y {
            assert!(val >= -1e-3 && val <= (2.0 * in_features as f32 * rank as f32) + 1e-3);
            let multiples = val / (2.0 * rank as f32);
            assert!(
                (multiples - multiples.round()).abs() < 1e-3,
                "value {val} is not a multiple of inverted-dropout scale"
            );
            mean += f64::from(val);
        }
        mean /= y.len() as f64;
        let expected_mean = in_features as f64 * rank as f64;
        assert!(
            (mean - expected_mean).abs() < 5.0,
            "inverted dropout mean {mean} far from expected {expected_mean}"
        );
    }
}
