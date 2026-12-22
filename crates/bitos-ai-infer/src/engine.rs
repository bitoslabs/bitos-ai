//! Autoregressive generation engine with Prefill + KV-Cache Decode and stop sequences (T-07.1).

use bitos_ai_tokenizer::{SpecialTokenLookup, SpecialTokens, Tokenizer};

use crate::error::{InferError, InferResult};
use crate::inference_model::InferenceModel;
use crate::sampler::{Sampler, SamplingConfig, StandardSampler};
use crate::stream::Utf8StreamDecoder;

/// Reason autoregressive token generation terminated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    /// Model emitted the `<|eos|>` control token.
    EosToken,
    /// Generated text matched a caller-configured stop string.
    StopSequence(String),
    /// Reached `SamplingConfig::max_new_tokens`.
    MaxNewTokens,
    /// Reached `ModelConfig::max_seq_len`.
    ContextLimit,
}

/// Completed result of a generation request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationOutput {
    /// Decoded generated text (excluding the prompt and any matched stop sequence).
    pub text: String,
    /// Generated token IDs (excluding `<|eos|>`).
    pub token_ids: Vec<u32>,
    /// Number of prompt tokens processed during prefill.
    pub prompt_tokens: usize,
    /// Number of new tokens generated during decode.
    pub generated_tokens: usize,
    /// Reason generation stopped.
    pub stop_reason: StopReason,
}

/// Local autoregressive generation engine backed by an [`InferenceModel`] and KV-Cache.
pub struct GenerationEngine<'a, T> {
    model: &'a dyn InferenceModel,
    tokenizer: &'a T,
}

impl<'a, T> GenerationEngine<'a, T>
where
    T: Tokenizer + SpecialTokenLookup,
{
    /// Bind an [`InferenceModel`] and tokenizer into a reusable generation engine.
    #[must_use]
    pub const fn new(model: &'a dyn InferenceModel, tokenizer: &'a T) -> Self {
        Self { model, tokenizer }
    }

    /// Generate text autoregressively from a UTF-8 `prompt` (Prefill + KV-Cache Decode).
    pub fn generate(&self, prompt: &str, config: &SamplingConfig) -> InferResult<GenerationOutput> {
        let prompt_ids = self.tokenizer.encode(prompt)?;
        self.generate_from_ids(&prompt_ids, config)
    }

    /// Generate tokens autoregressively starting from pre-encoded `prompt_ids`.
    pub fn generate_from_ids(
        &self,
        prompt_ids: &[u32],
        config: &SamplingConfig,
    ) -> InferResult<GenerationOutput> {
        config.validate()?;
        if prompt_ids.is_empty() {
            return Err(InferError::InvalidPrompt(
                "prompt must contain at least one token".into(),
            ));
        }

        let max_seq_len = self.model.config().max_seq_len;
        if prompt_ids.len() > max_seq_len {
            return Err(InferError::InvalidPrompt(format!(
                "prompt length {} exceeds model max_seq_len {max_seq_len}",
                prompt_ids.len()
            )));
        }

        let mut sampler = StandardSampler::new(config.clone())?;
        let eos_id = self.tokenizer.lookup_special_token(SpecialTokens::EOS);
        let vocab = self.model.config().vocab_size;

        if config.max_new_tokens == 0 {
            return Ok(GenerationOutput {
                text: String::new(),
                token_ids: Vec::new(),
                prompt_tokens: prompt_ids.len(),
                generated_tokens: 0,
                stop_reason: StopReason::MaxNewTokens,
            });
        }

        // 1. Prefill prompt into fresh per-request KV-Cache.
        let mut cache = self.model.new_kv_cache();
        let prompt_usize: Vec<usize> = prompt_ids.iter().map(|&id| id as usize).collect();
        let prefill_logits =
            self.model
                .forward_logits(&prompt_usize, 1, prompt_usize.len(), &mut cache)?;

        let mut next_logits = prefill_logits
            .narrow(1, prompt_usize.len() - 1, 1)?
            .reshape([vocab])?
            .to_vec_f32()?;

        let mut history: Vec<u32> = prompt_ids.to_vec();
        let mut generated_ids: Vec<u32> = Vec::with_capacity(config.max_new_tokens.min(256));
        let mut stop_reason = StopReason::MaxNewTokens;
        let mut final_text = String::new();

        // 2. Autoregressive single-token KV-Cache decode loop.
        for _ in 0..config.max_new_tokens {
            // No room for another token once the cache already holds max_seq_len tokens.
            if cache.seq_len() >= max_seq_len {
                stop_reason = StopReason::ContextLimit;
                if config.stop_sequences.is_empty() {
                    final_text = decode_generated_tokens(self.tokenizer, &generated_ids)?;
                }
                break;
            }
            let next_tok = sampler.sample(&next_logits, &history)?;

            if eos_id == Some(next_tok) {
                stop_reason = StopReason::EosToken;
                final_text = decode_generated_tokens(self.tokenizer, &generated_ids)?;
                break;
            }

            generated_ids.push(next_tok);
            history.push(next_tok);

            // Check custom stop sequences if configured.
            if !config.stop_sequences.is_empty() {
                let decoded = decode_generated_tokens(self.tokenizer, &generated_ids)?;
                if let Some((pos, matched_seq)) =
                    find_earliest_stop(&decoded, &config.stop_sequences)
                {
                    decoded[..pos].clone_into(&mut final_text);
                    stop_reason = StopReason::StopSequence(matched_seq);
                    break;
                }
                final_text = decoded;
            }

            if generated_ids.len() >= config.max_new_tokens {
                if config.stop_sequences.is_empty() {
                    final_text = decode_generated_tokens(self.tokenizer, &generated_ids)?;
                }
                stop_reason = StopReason::MaxNewTokens;
                break;
            }

            // The token just generated occupies position cache.seq_len(); if that reaches
            // max_seq_len there is no context room to decode further tokens.
            if cache.seq_len() + 1 >= max_seq_len {
                if config.stop_sequences.is_empty() {
                    final_text = decode_generated_tokens(self.tokenizer, &generated_ids)?;
                }
                stop_reason = StopReason::ContextLimit;
                break;
            }

            let step_logits = self
                .model
                .forward_logits(&[next_tok as usize], 1, 1, &mut cache)?;
            next_logits = step_logits.reshape([vocab])?.to_vec_f32()?;
        }

        Ok(GenerationOutput {
            text: final_text,
            generated_tokens: generated_ids.len(),
            token_ids: generated_ids,
            prompt_tokens: prompt_ids.len(),
            stop_reason,
        })
    }
}

/// Decode generated token IDs with the same UTF-8 boundary handling as the streaming
/// path: regular token bytes feed a [`Utf8StreamDecoder`] (replacement char only for
/// genuinely malformed byte sequences) while special tokens emit their textual form.
pub(crate) fn decode_generated_tokens<T: Tokenizer + ?Sized>(
    tokenizer: &T,
    tokens: &[u32],
) -> InferResult<String> {
    let mut utf8 = Utf8StreamDecoder::new();
    let mut out = String::new();
    for &id in tokens {
        if let Some(bytes) = tokenizer.token_raw_bytes(id) {
            out.push_str(&utf8.push_bytes(&bytes));
        } else {
            out.push_str(&utf8.flush());
            out.push_str(&tokenizer.decode(&[id])?);
        }
    }
    out.push_str(&utf8.flush());
    Ok(out)
}

pub(crate) fn find_earliest_stop(text: &str, stops: &[String]) -> Option<(usize, String)> {
    let mut best: Option<(usize, &String)> = None;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        if let Some(pos) = text.find(stop.as_str()) {
            match best {
                None => best = Some((pos, stop)),
                Some((best_pos, _)) if pos < best_pos => best = Some((pos, stop)),
                _ => {}
            }
        }
    }
    best.map(|(pos, s)| (pos, s.clone()))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use bitos_ai_core::Tensor;
    use bitos_ai_model::{ModelConfig, ModelKvCache, TransformerLM};
    use bitos_ai_tokenizer::ByteLevelTokenizer;

    use super::*;

    fn tiny_byte_model() -> TransformerLM {
        let tok = ByteLevelTokenizer::new();
        let cfg = ModelConfig {
            vocab_size: tok.vocab_size(),
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 64,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        TransformerLM::new(cfg, 42).unwrap()
    }

    #[test]
    fn generates_deterministically_and_respects_max_new_tokens() {
        let tok = ByteLevelTokenizer::new();
        let model = tiny_byte_model();
        let engine = GenerationEngine::new(&model, &tok);

        let cfg = SamplingConfig {
            temperature: 0.8,
            top_k: 16,
            top_p: 0.9,
            max_new_tokens: 10,
            seed: 777,
            ..SamplingConfig::default()
        };

        let out_a = engine.generate("ສະບາຍດີ Hello", &cfg).unwrap();
        let out_b = engine.generate("ສະບາຍດີ Hello", &cfg).unwrap();

        assert_eq!(out_a, out_b);
        assert!(out_a.generated_tokens <= 10);
        assert!(matches!(
            out_a.stop_reason,
            StopReason::MaxNewTokens | StopReason::EosToken
        ));
    }

    #[test]
    fn stops_accurately_on_custom_stop_sequence() {
        let tok = ByteLevelTokenizer::new();
        let model = tiny_byte_model();
        let engine = GenerationEngine::new(&model, &tok);

        // First generate 8 greedy tokens to inspect a guaranteed 1-char substring in output.
        let base_cfg = SamplingConfig::greedy(8);
        let full = engine.generate("Hi", &base_cfg).unwrap();
        if let Some(ch) = full.text.chars().nth(2) {
            let stop_str = ch.to_string();
            let stop_cfg = SamplingConfig {
                stop_sequences: vec![stop_str.clone()],
                ..base_cfg
            };
            let stopped = engine.generate("Hi", &stop_cfg).unwrap();
            assert_eq!(stopped.stop_reason, StopReason::StopSequence(stop_str));
            assert!(!stopped.text.contains(ch));
        }
    }

    struct CountingModel {
        inner: TransformerLM,
        forward_calls: AtomicUsize,
    }

    impl InferenceModel for CountingModel {
        fn config(&self) -> &ModelConfig {
            self.inner.config()
        }

        fn forward_logits(
            &self,
            token_ids: &[usize],
            batch_size: usize,
            seq_len: usize,
            cache: &mut ModelKvCache,
        ) -> InferResult<Tensor> {
            self.forward_calls.fetch_add(1, Ordering::SeqCst);
            InferenceModel::forward_logits(&self.inner, token_ids, batch_size, seq_len, cache)
        }
    }

    #[test]
    fn generation_engine_dispatches_through_custom_inference_model() {
        let tok = ByteLevelTokenizer::new();
        let counting = CountingModel {
            inner: tiny_byte_model(),
            forward_calls: AtomicUsize::new(0),
        };
        let model_ref: &dyn InferenceModel = &counting;
        let engine = GenerationEngine::new(model_ref, &tok);

        let cfg = SamplingConfig::greedy(4);
        let out = engine.generate("Hi", &cfg).unwrap();
        let calls = counting.forward_calls.load(Ordering::SeqCst);

        assert!(calls >= 1);
        match out.stop_reason {
            StopReason::EosToken => assert_eq!(calls, out.generated_tokens + 1),
            StopReason::MaxNewTokens => assert_eq!(calls, out.generated_tokens.max(1)),
            _ => {}
        }
        assert!(calls <= 1 + cfg.max_new_tokens);
    }

    #[test]
    fn generated_token_decode_matches_streaming_utf8_behavior() {
        let tok = ByteLevelTokenizer::new();
        let decoded =
            decode_generated_tokens(&tok, &[u32::from(b'o'), u32::from(b'k'), 0x80]).unwrap();
        assert_eq!(decoded, "ok\u{FFFD}");
        let bos = tok.special_token_id(SpecialTokens::BOS).unwrap();
        assert_eq!(
            decode_generated_tokens(&tok, &[bos, u32::from(b'A')]).unwrap(),
            "<|bos|>A"
        );
    }
}
