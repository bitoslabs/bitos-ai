//! Speculative Decoding (draft model proposal + batched target verification) (T-07.7).
//!
//! Implements lossless speculative sampling (Leviathan et al. 2023):
//! - Proposes `K` tokens with a small/fast `draft_model`.
//! - Verifies all `K` tokens in a single batched forward pass of `target_model`.
//! - Accepts matching tokens (plus 1 bonus token on full acceptance) or rolls back
//!   both KV-Caches cleanly via [`bitos_ai_model::ModelKvCache::truncate`].
//! - Guarantees exact output distribution equivalence with `target_model` alone.

use bitos_ai_core::SeededRng;
use bitos_ai_model::ModelKvCache;
use bitos_ai_tokenizer::{SpecialTokens, Tokenizer};

use crate::error::{InferError, InferResult};
use crate::inference_model::InferenceModel;
use crate::stream::Utf8StreamDecoder;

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
    draft_model: &'a dyn InferenceModel,
    target_model: &'a dyn InferenceModel,
    tokenizer: &'a dyn Tokenizer,
}

impl<'a> SpeculativeDecoder<'a> {
    /// Create a [`SpeculativeDecoder`] with matching vocabulary sizes.
    pub fn new(
        draft_model: &'a dyn InferenceModel,
        target_model: &'a dyn InferenceModel,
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

            let step_out = self
                .draft_model
                .forward_logits(&[tok as usize], 1, 1, draft_cache)?;
            cur_logits = step_out.reshape([vocab])?.to_vec_f32()?;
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
                .forward_logits(prompt_ids, 1, prompt_ids.len(), draft_cache)?;
        let t_out =
            self.target_model
                .forward_logits(prompt_ids, 1, prompt_ids.len(), target_cache)?;
        let d_logits = d_out
            .narrow(1, last_pos, 1)?
            .reshape([vocab])?
            .to_vec_f32()?;
        let t_logits = t_out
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
            .forward_logits(&verify_ids, 1, k, target_cache)?;
        let mut step_logits = Vec::with_capacity(k + 1);
        step_logits.push(target_last_logits.to_vec());
        for i in 0..k {
            step_logits.push(target_out.narrow(1, i, 1)?.reshape([vocab])?.to_vec_f32()?);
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
        let prompt_ids: Vec<usize> = self
            .tokenizer
            .encode(prompt)?
            .into_iter()
            .map(|id| id as usize)
            .collect();
        self.generate_stream_core(&prompt_ids, config, &mut |_| Ok(()))
    }

    /// Generate with an explicit token-id prompt (e.g. a chat-template encoded prompt).
    pub fn generate_from_ids(
        &self,
        prompt_ids: &[usize],
        config: SpeculativeConfig,
    ) -> InferResult<SpeculativeOutput> {
        self.generate_from_ids_stream(prompt_ids, config, &mut |_| Ok(()))
    }

    /// Generate from token-id prompt and stream incremental UTF-8 text deltas via `on_delta`.
    ///
    /// Concatenated deltas always equal [`SpeculativeOutput::text`]. `on_delta` is only
    /// invoked for non-empty deltas, and an error returned by `on_delta` aborts generation
    /// and is propagated to the caller.
    pub fn generate_from_ids_stream(
        &self,
        prompt_ids: &[usize],
        config: SpeculativeConfig,
        on_delta: &mut dyn FnMut(&str) -> InferResult<()>,
    ) -> InferResult<SpeculativeOutput> {
        self.generate_stream_core(prompt_ids, config, on_delta)
    }

    fn emit_token_delta(
        &self,
        token: u32,
        utf8: &mut Utf8StreamDecoder,
        text: &mut String,
        on_delta: &mut dyn FnMut(&str) -> InferResult<()>,
    ) -> InferResult<()> {
        let piece = if let Some(bytes) = self.tokenizer.token_raw_bytes(token) {
            utf8.push_bytes(&bytes)
        } else {
            // Match non-streaming generation decoding: flush pending regular-token
            // bytes before emitting a special token's textual form.
            let mut piece = utf8.flush();
            piece.push_str(&self.tokenizer.decode(&[token])?);
            piece
        };
        if !piece.is_empty() {
            on_delta(&piece)?;
            text.push_str(&piece);
        }
        Ok(())
    }

    fn prepare_prompt_ids(&self, prompt_ids: &[usize]) -> InferResult<Vec<usize>> {
        let mut prompt_ids = prompt_ids.to_vec();
        if prompt_ids.is_empty() {
            prompt_ids.push(0);
        }

        let vocab = self.target_model.config().vocab_size;
        for &id in &prompt_ids {
            if id >= vocab {
                return Err(InferError::InvalidPrompt(format!(
                    "prompt token id {id} out of range for vocab_size {vocab}"
                )));
            }
        }
        let max_seq_len = self
            .draft_model
            .config()
            .max_seq_len
            .min(self.target_model.config().max_seq_len);
        if prompt_ids.len() > max_seq_len {
            return Err(InferError::InvalidPrompt(format!(
                "prompt length {} exceeds model max_seq_len {max_seq_len}",
                prompt_ids.len()
            )));
        }
        Ok(prompt_ids)
    }

    #[allow(clippy::too_many_lines)]
    fn generate_stream_core(
        &self,
        prompt_ids: &[usize],
        config: SpeculativeConfig,
        on_delta: &mut dyn FnMut(&str) -> InferResult<()>,
    ) -> InferResult<SpeculativeOutput> {
        config.validate()?;
        let prompt_ids = self.prepare_prompt_ids(prompt_ids)?;

        let eos_id = self
            .tokenizer
            .special_token_id(SpecialTokens::EOS)
            .or_else(|| {
                self.tokenizer
                    .encode(SpecialTokens::EOS)
                    .ok()
                    .and_then(|v| (v.len() == 1).then_some(v[0]))
            });
        let max_seq_len = self
            .draft_model
            .config()
            .max_seq_len
            .min(self.target_model.config().max_seq_len);
        let max_context_new = max_seq_len.saturating_sub(prompt_ids.len());

        let mut rng = SeededRng::new(config.seed);
        let mut draft_cache = self.draft_model.new_kv_cache();
        let mut target_cache = self.target_model.new_kv_cache();
        let mut metrics = SpeculativeMetrics {
            target_forward_calls: 1,
            ..SpeculativeMetrics::default()
        };
        let mut utf8 = Utf8StreamDecoder::new();
        let mut text = String::new();

        let (mut draft_last_logits, mut target_last_logits) =
            self.prefill_pair(&prompt_ids, &mut draft_cache, &mut target_cache)?;

        let mut generated: Vec<u32> = Vec::with_capacity(config.max_new_tokens);
        let greedy = config.temperature == 0.0;

        while generated.len() < config.max_new_tokens && generated.len() < max_context_new {
            let k = config
                .draft_k
                .min(config.max_new_tokens - generated.len())
                .min(max_context_new - generated.len());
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
                self.emit_token_delta(tok, &mut utf8, &mut text, on_delta)?;
                if generated.len() >= config.max_new_tokens || generated.len() >= max_context_new {
                    break;
                }
            }
            if hit_eos
                || generated.len() >= config.max_new_tokens
                || generated.len() >= max_context_new
            {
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
            self.emit_token_delta(next_tok, &mut utf8, &mut text, on_delta)?;
            if generated.len() >= config.max_new_tokens || generated.len() >= max_context_new {
                break;
            }

            let keep_len = base_seq_len + accepted;
            draft_cache.truncate(keep_len);
            target_cache.truncate(keep_len);

            (draft_last_logits, target_last_logits) =
                self.prefill_pair(&[next_tok as usize], &mut draft_cache, &mut target_cache)?;
        }

        let tail = utf8.flush();
        if !tail.is_empty() {
            on_delta(&tail)?;
            text.push_str(&tail);
        }

        metrics.total_tokens = generated.len();
        Ok(SpeculativeOutput {
            generated_tokens: generated,
            text,
            metrics,
        })
    }
}

#[cfg(test)]
mod tests {
    use bitos_ai_core::nn::Linear;
    use bitos_ai_core::{DType, Device, Tensor, Var};
    use bitos_ai_model::{ModelConfig, TransformerLM};
    use bitos_ai_tokenizer::{ByteLevelTokenizer, TokenizerResult};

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

    fn zero_logits_model(cfg: &ModelConfig, seed: u64) -> TransformerLM {
        let mut untied = cfg.clone();
        untied.tie_embeddings = false;
        let mut model = TransformerLM::new(untied, seed).unwrap();
        let weight = Tensor::zeros([cfg.vocab_size, cfg.d_model], DType::F32, Device::Cpu).unwrap();
        model.lm_head = Some(Linear {
            weight: Var::param(weight),
            bias: None,
        });
        model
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

    #[test]
    fn generate_from_ids_matches_generate_for_encoded_prompt() {
        let tok = ByteLevelTokenizer::new();
        let target = TransformerLM::new(tiny_cfg(2, tok.vocab_size()), 42).unwrap();
        let draft = TransformerLM::new(tiny_cfg(1, tok.vocab_size()), 99).unwrap();
        let decoder = SpeculativeDecoder::new(&draft, &target, &tok).unwrap();

        let prompt = "BitOS speculative ສະບາຍດີ";
        let prompt_ids: Vec<usize> = tok
            .encode(prompt)
            .unwrap()
            .into_iter()
            .map(|id| id as usize)
            .collect();

        for (temperature, seed, max_new_tokens) in [(0.0, 1, 12), (0.7, 123, 10)] {
            let config = SpeculativeConfig {
                draft_k: 4,
                max_new_tokens,
                temperature,
                seed,
            };
            let from_prompt = decoder.generate(prompt, config).unwrap();
            let from_ids = decoder.generate_from_ids(&prompt_ids, config).unwrap();

            assert_eq!(from_ids.generated_tokens, from_prompt.generated_tokens);
            assert_eq!(from_ids.text, from_prompt.text);
            assert_eq!(
                from_ids.text,
                crate::engine::decode_generated_tokens(&tok, &from_ids.generated_tokens).unwrap()
            );
            assert_eq!(
                from_ids.metrics.total_tokens,
                from_prompt.metrics.total_tokens
            );
            assert_eq!(
                from_ids.metrics.draft_tokens_proposed,
                from_prompt.metrics.draft_tokens_proposed
            );
            assert_eq!(
                from_ids.metrics.draft_tokens_accepted,
                from_prompt.metrics.draft_tokens_accepted
            );
            assert_eq!(
                from_ids.metrics.target_forward_calls,
                from_prompt.metrics.target_forward_calls
            );
        }
    }

    #[test]
    fn streaming_deltas_concatenate_to_text_and_propagate_callback_errors() {
        let tok = ByteLevelTokenizer::new();
        let target = TransformerLM::new(tiny_cfg(2, tok.vocab_size()), 42).unwrap();
        let draft = TransformerLM::new(tiny_cfg(1, tok.vocab_size()), 99).unwrap();
        let decoder = SpeculativeDecoder::new(&draft, &target, &tok).unwrap();

        let prompt_ids: Vec<usize> = tok
            .encode("streaming ສະບາຍດີ")
            .unwrap()
            .into_iter()
            .map(|id| id as usize)
            .collect();
        let config = SpeculativeConfig {
            draft_k: 4,
            max_new_tokens: 9,
            temperature: 0.0,
            seed: 7,
        };

        let mut chunks = Vec::new();
        let output = decoder
            .generate_from_ids_stream(&prompt_ids, config, &mut |delta| {
                chunks.push(delta.to_owned());
                Ok(())
            })
            .unwrap();
        assert_ne!(chunks.len(), 0);
        assert!(chunks.iter().all(|chunk| !chunk.is_empty()));
        assert_eq!(chunks.concat(), output.text);
        assert_eq!(
            output.text,
            crate::engine::decode_generated_tokens(&tok, &output.generated_tokens).unwrap()
        );

        let err = decoder
            .generate_from_ids_stream(&prompt_ids, config, &mut |_| Err(InferError::Cancelled))
            .unwrap_err();
        assert!(matches!(err, InferError::Cancelled));
    }

    #[test]
    fn empty_prompt_and_single_token_generation_are_supported() {
        let tok = ByteLevelTokenizer::new();
        let target = TransformerLM::new(tiny_cfg(2, tok.vocab_size()), 42).unwrap();
        let draft = TransformerLM::new(tiny_cfg(1, tok.vocab_size()), 99).unwrap();
        let decoder = SpeculativeDecoder::new(&draft, &target, &tok).unwrap();

        let config = SpeculativeConfig {
            draft_k: 4,
            max_new_tokens: 1,
            temperature: 0.0,
            seed: 5,
        };
        let from_empty = decoder.generate("", config).unwrap();
        let from_ids = decoder.generate_from_ids(&[], config).unwrap();
        assert_eq!(from_ids.generated_tokens, from_empty.generated_tokens);
        assert_eq!(from_ids.text, from_empty.text);
        assert!(from_ids.generated_tokens.len() <= 1);

        let mut chunks = Vec::new();
        let streamed = decoder
            .generate_from_ids_stream(&[], config, &mut |delta| {
                chunks.push(delta.to_owned());
                Ok(())
            })
            .unwrap();
        assert_eq!(chunks.concat(), streamed.text);
    }

    #[test]
    fn invalid_prompt_ids_and_config_are_rejected_without_panicking() {
        let tok = ByteLevelTokenizer::new();
        let target = TransformerLM::new(tiny_cfg(2, tok.vocab_size()), 42).unwrap();
        let draft = TransformerLM::new(tiny_cfg(1, tok.vocab_size()), 99).unwrap();
        let decoder = SpeculativeDecoder::new(&draft, &target, &tok).unwrap();
        let config = SpeculativeConfig {
            draft_k: 4,
            max_new_tokens: 4,
            temperature: 0.0,
            seed: 1,
        };
        let vocab = tok.vocab_size();

        let err = decoder.generate_from_ids(&[vocab], config).unwrap_err();
        assert!(matches!(err, InferError::InvalidPrompt(_)));
        let err = decoder
            .generate_from_ids(&[0, vocab + 10], config)
            .unwrap_err();
        assert!(matches!(err, InferError::InvalidPrompt(_)));

        let too_long = vec![0usize; target.config().max_seq_len + 1];
        let err = decoder.generate_from_ids(&too_long, config).unwrap_err();
        assert!(matches!(err, InferError::InvalidPrompt(_)));

        let bad_config = SpeculativeConfig {
            draft_k: 0,
            ..config
        };
        let err = decoder.generate_from_ids(&[1], bad_config).unwrap_err();
        assert!(matches!(err, InferError::InvalidSamplingConfig(_)));
    }

    #[test]
    fn draft_vocab_mismatch_is_rejected_by_new() {
        let tok = ByteLevelTokenizer::new();
        let target = TransformerLM::new(tiny_cfg(2, tok.vocab_size()), 42).unwrap();
        let draft = TransformerLM::new(tiny_cfg(1, tok.vocab_size() - 1), 99).unwrap();
        let err = SpeculativeDecoder::new(&draft, &target, &tok)
            .err()
            .unwrap();
        assert!(matches!(err, InferError::InvalidSamplingConfig(_)));
    }

    #[test]
    fn eos_token_is_not_emitted_and_stops_generation() {
        struct EosZeroTokenizer {
            vocab: usize,
            eos_id: u32,
        }

        impl Tokenizer for EosZeroTokenizer {
            fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
                if text == SpecialTokens::EOS {
                    return Ok(vec![self.eos_id]);
                }
                Ok(text
                    .bytes()
                    .map(u32::from)
                    .filter(|&id| (id as usize) < self.vocab)
                    .collect())
            }

            fn decode(&self, tokens: &[u32]) -> TokenizerResult<String> {
                Ok(tokens.iter().map(ToString::to_string).collect())
            }

            fn vocab_size(&self) -> usize {
                self.vocab
            }

            fn token_raw_bytes(&self, id: u32) -> Option<Vec<u8>> {
                ((id as usize) < self.vocab).then(|| id.to_string().into_bytes())
            }
        }

        let cfg = tiny_cfg(1, 263);
        let draft = zero_logits_model(&cfg, 1);
        let target = zero_logits_model(&cfg, 2);
        let tok = EosZeroTokenizer {
            vocab: 263,
            eos_id: 0,
        };
        let decoder = SpeculativeDecoder::new(&draft, &target, &tok).unwrap();
        let config = SpeculativeConfig {
            draft_k: 4,
            max_new_tokens: 4,
            temperature: 0.0,
            seed: 1,
        };

        let mut chunks = Vec::new();
        let output = decoder
            .generate_from_ids_stream(&[1usize], config, &mut |delta| {
                chunks.push(delta.to_owned());
                Ok(())
            })
            .unwrap();
        assert_eq!(output.generated_tokens, Vec::<u32>::new());
        assert_eq!(output.text, "");
        assert_eq!(chunks, Vec::<String>::new());
        assert_eq!(output.metrics.total_tokens, 0);
    }
    #[test]
    fn speculative_generation_never_exceeds_model_context_window() {
        let tok = ByteLevelTokenizer::new();
        let cfg = tiny_cfg(1, tok.vocab_size());
        let draft = zero_logits_model(&cfg, 1);
        let target = zero_logits_model(&cfg, 2);
        let decoder = SpeculativeDecoder::new(&draft, &target, &tok).unwrap();
        let config = SpeculativeConfig {
            draft_k: 4,
            max_new_tokens: 8,
            temperature: 0.0,
            seed: 7,
        };

        // Prompt leaves room for exactly one new token before max_seq_len = 128.
        let mut prompt = vec![1usize; cfg.max_seq_len - 1];
        let out = decoder.generate_from_ids(&prompt, config).unwrap();
        assert_eq!(out.generated_tokens.len(), 1);

        // Prompt already at max_seq_len must return cleanly with zero new tokens.
        prompt.push(2);
        let out = decoder.generate_from_ids(&prompt, config).unwrap();
        assert_eq!(out.generated_tokens, Vec::<u32>::new());
    }
}
