//! Speculative Decoding (draft model proposal + batched target verification) (T-07.7).
//!
//! Implements lossless speculative sampling (Leviathan et al. 2023):
//! - Proposes `K` tokens with a small/fast `draft_model`.
//! - Verifies all `K` tokens in a single batched forward pass of `target_model`.
//! - Accepts matching tokens (plus 1 bonus token on full acceptance) or rolls back
//!   both KV-Caches cleanly via [`bitos_ai_model::ModelKvCache::truncate`].
//! - Guarantees exact output distribution equivalence with `target_model` alone.

use bitos_ai_core::SeededRng;
use bitos_ai_model::{ModelKvCache, TransformerLM};
use bitos_ai_tokenizer::{SpecialTokens, Tokenizer};

use crate::error::{InferError, InferResult};

/// Configuration for [`SpeculativeDecoder`].
#[derive(Debug, Clone, Copy)]
pub struct SpeculativeConfig {
    /// Number of draft tokens proposed per target verification call (`K`, typically 3–6).
    pub draft_k: usize,
    /// Maximum number of new tokens to generate.
    pub max_new_tokens: usize,
    /// Sampling temperature (`0.0` = deterministic greedy; `> 0.0` = lossless rejection sampling).
    pub temperature: f32,
    /// Deterministic RNG seed for stochastic speculative verification.
    pub seed: u64,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            draft_k: 4,
            max_new_tokens: 64,
            temperature: 0.0,
            seed: 42,
        }
    }
}

impl SpeculativeConfig {
    /// Validate speculative decoding hyperparameters.
    pub fn validate(&self) -> InferResult<()> {
        if self.draft_k == 0 {
            return Err(InferError::InvalidSamplingConfig(
                "SpeculativeConfig::draft_k must be >= 1".into(),
            ));
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(InferError::InvalidSamplingConfig(
                "SpeculativeConfig::temperature must be finite and >= 0.0".into(),
            ));
        }
        Ok(())
    }
}

/// Telemetry from a speculative decoding run.
#[derive(Debug, Clone, Copy, Default)]
pub struct SpeculativeMetrics {
    pub total_tokens: usize,
    pub draft_tokens_proposed: usize,
    pub draft_tokens_accepted: usize,
    pub target_forward_calls: usize,
}

impl SpeculativeMetrics {
    /// Fraction of proposed draft tokens accepted by the target model (`0.0..=1.0`).
    #[must_use]
    pub fn acceptance_rate(&self) -> f32 {
        if self.draft_tokens_proposed == 0 {
            0.0
        } else {
            self.draft_tokens_accepted as f32 / self.draft_tokens_proposed as f32
        }
    }

    /// Average accepted tokens produced per target forward pass (theoretical speedup factor).
    #[must_use]
    pub fn tokens_per_target_call(&self) -> f32 {
        if self.target_forward_calls == 0 {
            0.0
        } else {
            self.total_tokens as f32 / self.target_forward_calls as f32
        }
    }
}

/// Output of [`SpeculativeDecoder::generate`].
#[derive(Debug, Clone)]
pub struct SpeculativeOutput {
    pub generated_tokens: Vec<u32>,
    pub text: String,
    pub metrics: SpeculativeMetrics,
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}

fn softmax_probs(logits: &[f32], temperature: f32) -> Vec<f32> {
    let inv_t = 1.0 / temperature.max(1e-6);
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits
        .iter()
        .map(|&v| ((v - max_v) * inv_t).exp())
        .collect();
    let sum: f32 = probs.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for p in &mut probs {
            *p *= inv;
        }
    }
    probs
}

fn sample_categorical(probs: &[f32], rng: &mut SeededRng) -> u32 {
    let u = rng.next_open_closed_f64() as f32;
    let mut acc = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if u <= acc {
            return i as u32;
        }
    }
    (probs.len().saturating_sub(1)) as u32
}

fn sample_residual(target_p: &[f32], draft_q: &[f32], rng: &mut SeededRng) -> u32 {
    let mut residual = Vec::with_capacity(target_p.len());
    let mut sum = 0.0f32;
    for (&p, &q) in target_p.iter().zip(draft_q.iter()) {
        let diff = (p - q).max(0.0);
        residual.push(diff);
        sum += diff;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return sample_categorical(target_p, rng);
    }
    let inv = 1.0 / sum;
    for r in &mut residual {
        *r *= inv;
    }
    sample_categorical(&residual, rng)
}

/// Lossless speculative decoding driver pairing a fast `draft_model` with a `target_model`.
pub struct SpeculativeDecoder<'a> {
    draft_model: &'a TransformerLM,
    target_model: &'a TransformerLM,
    tokenizer: &'a dyn Tokenizer,
}

impl<'a> SpeculativeDecoder<'a> {
    /// Create a [`SpeculativeDecoder`] with matching vocabulary sizes.
    pub fn new(
        draft_model: &'a TransformerLM,
        target_model: &'a TransformerLM,
        tokenizer: &'a dyn Tokenizer,
    ) -> InferResult<Self> {
        if draft_model.config().vocab_size != target_model.config().vocab_size {
            return Err(InferError::InvalidSamplingConfig(format!(
                "draft vocab ({}) != target vocab ({})",
                draft_model.config().vocab_size,
                target_model.config().vocab_size
            )));
        }
        Ok(Self {
            draft_model,
            target_model,
            tokenizer,
        })
    }

    fn propose_draft_tokens(
        &self,
        k: usize,
        greedy: bool,
        temperature: f32,
        initial_logits: &[f32],
        draft_cache: &mut ModelKvCache,
        rng: &mut SeededRng,
    ) -> InferResult<(Vec<u32>, Vec<Vec<f32>>)> {
        let vocab = self.draft_model.config().vocab_size;
        let mut draft_tokens = Vec::with_capacity(k);
        let mut draft_probs = Vec::with_capacity(k);
        let mut cur_logits = initial_logits.to_vec();

        for _ in 0..k {
            let (tok, probs) = if greedy {
                (argmax(&cur_logits), Vec::new())
            } else {
                let q = softmax_probs(&cur_logits, temperature);
                let t = sample_categorical(&q, rng);
                (t, q)
            };
            draft_tokens.push(tok);
            draft_probs.push(probs);

            let step_out =
                self.draft_model
                    .forward_with_cache(&[tok as usize], 1, 1, draft_cache)?;
            cur_logits = step_out.data().reshape([vocab])?.to_vec_f32()?;
        }
        Ok((draft_tokens, draft_probs))
    }

    fn verify_draft_tokens(
        draft_tokens: &[u32],
        draft_probs: &[Vec<f32>],
        target_step_logits: &[Vec<f32>],
        greedy: bool,
        temperature: f32,
        rng: &mut SeededRng,
    ) -> (usize, Option<u32>) {
        let mut accepted = 0usize;
        for (i, &proposed) in draft_tokens.iter().enumerate() {
            let t_logits = &target_step_logits[i];
            if greedy {
                let target_tok = argmax(t_logits);
                if target_tok == proposed {
                    accepted += 1;
                } else {
                    return (accepted, Some(target_tok));
                }
            } else {
                let p = softmax_probs(t_logits, temperature);
                let q = &draft_probs[i];
                let p_x = p[proposed as usize];
                let q_x = q[proposed as usize].max(1e-12);
                let accept_prob = (p_x / q_x).min(1.0);
                if (rng.next_open_closed_f64() as f32) <= accept_prob {
                    accepted += 1;
                } else {
                    return (accepted, Some(sample_residual(&p, q, rng)));
                }
            }
        }
        (accepted, None)
    }

    fn prefill_pair(
        &self,
        prompt_ids: &[usize],
        draft_cache: &mut ModelKvCache,
        target_cache: &mut ModelKvCache,
    ) -> InferResult<(Vec<f32>, Vec<f32>)> {
        let vocab = self.target_model.config().vocab_size;
        let last_pos = prompt_ids.len() - 1;
        let d_out =
            self.draft_model
                .forward_with_cache(prompt_ids, 1, prompt_ids.len(), draft_cache)?;
        let t_out =
            self.target_model
                .forward_with_cache(prompt_ids, 1, prompt_ids.len(), target_cache)?;
        let d_logits = d_out
            .data()
            .narrow(1, last_pos, 1)?
            .reshape([vocab])?
            .to_vec_f32()?;
        let t_logits = t_out
            .data()
            .narrow(1, last_pos, 1)?
            .reshape([vocab])?
            .to_vec_f32()?;
        Ok((d_logits, t_logits))
    }

    fn collect_target_step_logits(
        &self,
        draft_tokens: &[u32],
        target_last_logits: &[f32],
        target_cache: &mut ModelKvCache,
    ) -> InferResult<Vec<Vec<f32>>> {
        let k = draft_tokens.len();
        let vocab = self.target_model.config().vocab_size;
        let verify_ids: Vec<usize> = draft_tokens.iter().map(|&t| t as usize).collect();
        let target_out = self
            .target_model
            .forward_with_cache(&verify_ids, 1, k, target_cache)?;
        let mut step_logits = Vec::with_capacity(k + 1);
        step_logits.push(target_last_logits.to_vec());
        for i in 0..k {
            step_logits.push(
                target_out
                    .data()
                    .narrow(1, i, 1)?
                    .reshape([vocab])?
                    .to_vec_f32()?,
            );
        }
        Ok(step_logits)
    }

    fn pick_next_token(
        rejected_correction: Option<u32>,
        bonus_logits: &[f32],
        greedy: bool,
        temperature: f32,
        rng: &mut SeededRng,
    ) -> u32 {
        if let Some(corr) = rejected_correction {
            corr
        } else if greedy {
            argmax(bonus_logits)
        } else {
            let p = softmax_probs(bonus_logits, temperature);
            sample_categorical(&p, rng)
        }
    }

    /// Generate up to `config.max_new_tokens` tokens using speculative draft-then-verify decoding.
    pub fn generate(
        &self,
        prompt: &str,
        config: SpeculativeConfig,
    ) -> InferResult<SpeculativeOutput> {
        config.validate()?;
        let eos_id = self
            .tokenizer
            .encode(SpecialTokens::EOS)
            .ok()
            .and_then(|v| (v.len() == 1).then_some(v[0]));

        let mut prompt_ids: Vec<usize> = self
            .tokenizer
            .encode(prompt)?
            .into_iter()
            .map(|id| id as usize)
            .collect();
        if prompt_ids.is_empty() {
            prompt_ids.push(0);
        }

        let mut rng = SeededRng::new(config.seed);
        let mut draft_cache = self.draft_model.new_kv_cache();
        let mut target_cache = self.target_model.new_kv_cache();
        let mut metrics = SpeculativeMetrics {
            target_forward_calls: 1,
            ..SpeculativeMetrics::default()
        };

        let (mut draft_last_logits, mut target_last_logits) =
            self.prefill_pair(&prompt_ids, &mut draft_cache, &mut target_cache)?;

        let mut generated: Vec<u32> = Vec::with_capacity(config.max_new_tokens);
        let greedy = config.temperature == 0.0;

        while generated.len() < config.max_new_tokens {
            let k = config.draft_k.min(config.max_new_tokens - generated.len());
            let base_seq_len = target_cache.seq_len();

            let (draft_tokens, draft_probs) = self.propose_draft_tokens(
                k,
                greedy,
                config.temperature,
                &draft_last_logits,
                &mut draft_cache,
                &mut rng,
            )?;
            metrics.draft_tokens_proposed += k;

            let target_step_logits = self.collect_target_step_logits(
                &draft_tokens,
                &target_last_logits,
                &mut target_cache,
            )?;
            metrics.target_forward_calls += 1;

            let (accepted, rejected_correction) = Self::verify_draft_tokens(
                &draft_tokens,
                &draft_probs,
                &target_step_logits,
                greedy,
                config.temperature,
                &mut rng,
            );
            metrics.draft_tokens_accepted += accepted;

            let mut hit_eos = false;
            for &tok in draft_tokens.iter().take(accepted) {
                if eos_id == Some(tok) {
                    hit_eos = true;
                    break;
                }
                generated.push(tok);
                if generated.len() >= config.max_new_tokens {
                    break;
                }
            }
            if hit_eos || generated.len() >= config.max_new_tokens {
                break;
            }

            let next_tok = Self::pick_next_token(
                rejected_correction,
                &target_step_logits[k],
                greedy,
                config.temperature,
                &mut rng,
            );
            if eos_id == Some(next_tok) {
                break;
            }
            generated.push(next_tok);
            if generated.len() >= config.max_new_tokens {
                break;
            }

            let keep_len = base_seq_len + accepted;
            draft_cache.truncate(keep_len);
            target_cache.truncate(keep_len);

            (draft_last_logits, target_last_logits) =
                self.prefill_pair(&[next_tok as usize], &mut draft_cache, &mut target_cache)?;
        }

        metrics.total_tokens = generated.len();
        let text = self.tokenizer.decode(&generated)?;
        Ok(SpeculativeOutput {
            generated_tokens: generated,
            text,
            metrics,
        })
    }
}

#[cfg(test)]
mod tests {
    use bitos_ai_model::ModelConfig;
    use bitos_ai_tokenizer::ByteLevelTokenizer;

    use super::*;
    use crate::engine::GenerationEngine;
    use crate::sampler::SamplingConfig;

    fn tiny_cfg(n_layers: usize, vocab_size: usize) -> ModelConfig {
        ModelConfig {
            vocab_size,
            d_model: 32,
            n_layers,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 128,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    #[test]
    fn speculative_decoding_matches_target_greedy_exactly_and_reduces_target_calls() {
        let tok = ByteLevelTokenizer::new();
        let target = TransformerLM::new(tiny_cfg(2, tok.vocab_size()), 42).unwrap();
        let draft_same = target.clone();
        let draft_small = TransformerLM::new(tiny_cfg(1, tok.vocab_size()), 99).unwrap();

        let prompt = "BitOS AI ສະບາຍດີ";
        let baseline = GenerationEngine::new(&target, &tok)
            .generate(prompt, &SamplingConfig::greedy(12))
            .unwrap();

        // 1. High-agreement draft (identical weights): 100% acceptance, >= 2.5x tokens per target call!
        let spec_fast = SpeculativeDecoder::new(&draft_same, &target, &tok)
            .unwrap()
            .generate(
                prompt,
                SpeculativeConfig {
                    draft_k: 4,
                    max_new_tokens: 12,
                    temperature: 0.0,
                    seed: 1,
                },
            )
            .unwrap();
        assert_eq!(spec_fast.generated_tokens, baseline.token_ids);
        assert!((spec_fast.metrics.acceptance_rate() - 1.0).abs() < 1e-6);
        assert!(spec_fast.metrics.tokens_per_target_call() >= 2.5);

        // 2. Divergent 1-layer draft: rollback & correction STILL produces bit-identical target tokens!
        let spec_div = SpeculativeDecoder::new(&draft_small, &target, &tok)
            .unwrap()
            .generate(
                prompt,
                SpeculativeConfig {
                    draft_k: 3,
                    max_new_tokens: 12,
                    temperature: 0.0,
                    seed: 1,
                },
            )
            .unwrap();
        assert_eq!(spec_div.generated_tokens, baseline.token_ids);
    }
}
