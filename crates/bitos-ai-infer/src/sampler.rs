//! Deterministic sampling pipeline: Greedy, Temperature, Top-K, Top-P, Min-P,
//! and Repetition / Frequency / Presence penalties (T-07.2).

use std::collections::HashMap;

use bitos_ai_core::SeededRng;

use crate::error::{InferError, InferResult};

/// Sampling configuration for autoregressive token generation.
#[derive(Debug, Clone)]
pub struct SamplingConfig {
    /// Softmax temperature (`0.0` selects deterministic greedy decoding).
    pub temperature: f32,
    /// Top-K truncation (`0` disables Top-K filtering).
    pub top_k: usize,
    /// Nucleus sampling cumulative probability threshold in `(0.0, 1.0]`.
    pub top_p: f32,
    /// Min-P threshold in `[0.0, 1.0)` relative to the top token probability.
    pub min_p: f32,
    /// Multiplicative repetition penalty (`1.0` disables; `> 1.0` discourages repeats).
    pub repetition_penalty: f32,
    /// Additive frequency penalty per occurrence in history (`0.0` disables).
    pub frequency_penalty: f32,
    /// Additive presence penalty if token appeared at least once (`0.0` disables).
    pub presence_penalty: f32,
    /// Maximum number of new tokens to generate.
    pub max_new_tokens: usize,
    /// Explicit RNG seed for reproducible sampling (Rule #12).
    pub seed: u64,
    /// Optional custom stop strings that terminate generation when matched.
    pub stop_sequences: Vec<String>,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            repetition_penalty: 1.1,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            max_new_tokens: 256,
            seed: 42,
            stop_sequences: Vec::new(),
        }
    }
}

impl SamplingConfig {
    /// Greedy decoding preset (`temperature = 0.0`, no penalties).
    #[must_use]
    pub fn greedy(max_new_tokens: usize) -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            max_new_tokens,
            seed: 0,
            stop_sequences: Vec::new(),
        }
    }

    /// Validate sampling hyperparameters before starting generation.
    pub fn validate(&self) -> InferResult<()> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(InferError::InvalidSamplingConfig(
                "temperature must be finite and >= 0.0".into(),
            ));
        }
        if !self.top_p.is_finite() || !(0.0..=1.0).contains(&self.top_p) || self.top_p == 0.0 {
            return Err(InferError::InvalidSamplingConfig(
                "top_p must be in (0.0, 1.0]".into(),
            ));
        }
        if !self.min_p.is_finite() || !(0.0..1.0).contains(&self.min_p) {
            return Err(InferError::InvalidSamplingConfig(
                "min_p must be in [0.0, 1.0)".into(),
            ));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(InferError::InvalidSamplingConfig(
                "repetition_penalty must be finite and > 0.0".into(),
            ));
        }
        if !self.frequency_penalty.is_finite() || !self.presence_penalty.is_finite() {
            return Err(InferError::InvalidSamplingConfig(
                "frequency_penalty and presence_penalty must be finite".into(),
            ));
        }
        Ok(())
    }
}

/// Narrow sampler port trait (Hexagonal Architecture / ISP).
pub trait Sampler {
    /// Select the next token ID given raw unnormalized `logits` and prior token `history`.
    fn sample(&mut self, logits: &[f32], history: &[u32]) -> InferResult<u32>;
}

/// Standard deterministic token sampler implementing the full filtering & penalty pipeline.
#[derive(Debug, Clone)]
pub struct StandardSampler {
    config: SamplingConfig,
    rng: SeededRng,
}

impl StandardSampler {
    /// Create and validate a [`StandardSampler`].
    pub fn new(config: SamplingConfig) -> InferResult<Self> {
        config.validate()?;
        let rng = SeededRng::new(config.seed);
        Ok(Self { config, rng })
    }

    /// Borrow the sampler configuration.
    #[must_use]
    pub const fn config(&self) -> &SamplingConfig {
        &self.config
    }
}

impl Sampler for StandardSampler {
    #[allow(clippy::too_many_lines)]
    fn sample(&mut self, logits: &[f32], history: &[u32]) -> InferResult<u32> {
        if logits.is_empty() {
            return Err(InferError::InvalidSamplingConfig(
                "cannot sample from empty logits".into(),
            ));
        }

        let mut adjusted = logits.to_vec();

        // 1. Apply repetition, frequency, and presence penalties.
        let use_rep = (self.config.repetition_penalty - 1.0).abs() > f32::EPSILON;
        let use_freq = self.config.frequency_penalty.abs() > f32::EPSILON;
        let use_pres = self.config.presence_penalty.abs() > f32::EPSILON;

        if !history.is_empty() && (use_rep || use_freq || use_pres) {
            let mut counts: HashMap<u32, u32> = HashMap::new();
            for &tok in history {
                *counts.entry(tok).or_insert(0) += 1;
            }
            for (tok, count) in counts {
                if let Some(score) = adjusted.get_mut(tok as usize) {
                    if use_rep {
                        if *score > 0.0 {
                            *score /= self.config.repetition_penalty;
                        } else {
                            *score *= self.config.repetition_penalty;
                        }
                    }
                    if use_freq {
                        *score -= self.config.frequency_penalty * (count as f32);
                    }
                    if use_pres {
                        *score -= self.config.presence_penalty;
                    }
                }
            }
        }

        // 2. Greedy decoding when temperature == 0.0.
        if self.config.temperature == 0.0 {
            let mut best_idx = 0usize;
            let mut best_val = adjusted[0];
            for (i, &v) in adjusted.iter().enumerate().skip(1) {
                if v > best_val {
                    best_val = v;
                    best_idx = i;
                }
            }
            return Ok(best_idx as u32);
        }

        // 3. Temperature-scaled numerically stable softmax.
        let inv_temp = 1.0 / f64::from(self.config.temperature);
        let max_logit = adjusted.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let max_f = f64::from(max_logit);

        let mut candidates: Vec<(u32, f64)> = Vec::with_capacity(adjusted.len());
        let mut sum_exp = 0.0f64;
        for (idx, &v) in adjusted.iter().enumerate() {
            let e = ((f64::from(v) - max_f) * inv_temp).exp();
            sum_exp += e;
            candidates.push((idx as u32, e));
        }

        if sum_exp <= 0.0 || !sum_exp.is_finite() {
            return Ok(0);
        }
        let inv_sum = 1.0 / sum_exp;
        for (_, p) in &mut candidates {
            *p *= inv_sum;
        }

        // 4. Sort descending by probability (deterministic tie-break by token ID).
        candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        // 5. Top-K filtering.
        if self.config.top_k > 0 && self.config.top_k < candidates.len() {
            candidates.truncate(self.config.top_k);
        }

        // Renormalize over the retained Top-K set so Min-P and Top-P thresholds
        // are evaluated against the actual candidate distribution.
        let retained_mass: f64 = candidates.iter().map(|(_, p)| *p).sum();
        if retained_mass > 0.0 && retained_mass.is_finite() {
            let inv_retained = 1.0 / retained_mass;
            for (_, p) in &mut candidates {
                *p *= inv_retained;
            }
        }

        // 6. Min-P filtering relative to top probability.
        if self.config.min_p > 0.0 && !candidates.is_empty() {
            let threshold = f64::from(self.config.min_p) * candidates[0].1;
            let keep = candidates
                .iter()
                .take_while(|(_, p)| *p >= threshold)
                .count()
                .max(1);
            candidates.truncate(keep);
        }

        // 7. Top-P (nucleus) filtering.
        if self.config.top_p < 1.0 && !candidates.is_empty() {
            let target = f64::from(self.config.top_p);
            let mut cumulative = 0.0f64;
            let mut keep = 0usize;
            for (_, p) in &candidates {
                cumulative += *p;
                keep += 1;
                if cumulative >= target {
                    break;
                }
            }
            candidates.truncate(keep.max(1));
        }

        // 8. Renormalize and draw from deterministic SeededRng.
        let total_p: f64 = candidates.iter().map(|(_, p)| *p).sum();
        let u = self.rng.next_open_closed_f64() * total_p;
        let mut acc = 0.0f64;
        for &(tok, p) in &candidates {
            acc += p;
            if acc >= u {
                return Ok(tok);
            }
        }

        Ok(candidates[0].0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_penalties_behave_as_expected() {
        let logits = [0.5f32, 2.5, 1.5, -1.0];
        let mut greedy = StandardSampler::new(SamplingConfig::greedy(16)).unwrap();
        assert_eq!(greedy.sample(&logits, &[]).unwrap(), 1);

        // Strong repetition + presence penalty on token 1 shifts selection to token 2.
        let cfg = SamplingConfig {
            temperature: 0.0,
            repetition_penalty: 2.0,
            presence_penalty: 1.0,
            ..SamplingConfig::greedy(16)
        };
        let mut penalized = StandardSampler::new(cfg).unwrap();
        assert_eq!(penalized.sample(&logits, &[1, 1]).unwrap(), 2);
    }

    #[test]
    fn identical_seeds_yield_deterministic_outputs_with_top_k_top_p_min_p() {
        let logits = [0.2f32, 1.4, 1.1, 0.9, -2.0, 0.7, 1.3, 0.1];
        let cfg = SamplingConfig {
            temperature: 0.9,
            top_k: 4,
            top_p: 0.85,
            min_p: 0.1,
            repetition_penalty: 1.05,
            seed: 98765,
            ..SamplingConfig::default()
        };

        let mut a = StandardSampler::new(cfg.clone()).unwrap();
        let mut b = StandardSampler::new(cfg).unwrap();
        let mut hist_a = Vec::new();
        let mut hist_b = Vec::new();

        for _ in 0..32 {
            let ta = a.sample(&logits, &hist_a).unwrap();
            let tb = b.sample(&logits, &hist_b).unwrap();
            assert_eq!(ta, tb);
            hist_a.push(ta);
            hist_b.push(tb);
        }
    }
}
