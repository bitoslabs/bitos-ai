//! Continuous Batching & System-Prompt Prefix Caching for concurrent server workloads (T-07.6).
//!
//! - [`PrefixCache`] caches pre-computed [`ModelKvCache`] states for shared system prompts
//!   so concurrent requests skip redundant prefill computation.
//! - [`ContinuousBatchScheduler`] performs iteration-level scheduling, admitting waiting
//!   requests as soon as slots free up and decoding active requests step-by-step.

use std::collections::{HashMap, VecDeque};

use bitos_ai_model::{ModelKvCache, TransformerLM};
use bitos_ai_tokenizer::{SpecialTokens, Tokenizer};

use crate::engine::StopReason;
use crate::error::InferResult;
use crate::sampler::{Sampler, SamplingConfig, StandardSampler};
use crate::stream::Utf8StreamDecoder;

/// Runtime hit/miss telemetry for [`PrefixCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub entries: usize,
    pub saved_prefill_tokens: u64,
}

#[derive(Debug, Clone)]
struct CachedPrefixEntry {
    kv_cache: ModelKvCache,
    last_logits: Vec<f32>,
    last_used_tick: u64,
}

/// Shared system-prompt KV-Cache store avoiding redundant prefill across concurrent requests.
#[derive(Debug, Clone)]
pub struct PrefixCache {
    max_entries: usize,
    tick: u64,
    entries: HashMap<Vec<u32>, CachedPrefixEntry>,
    stats: PrefixCacheStats,
}

impl PrefixCache {
    /// Create a [`PrefixCache`] holding up to `max_entries` distinct prompt prefixes.
    #[must_use]
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            tick: 0,
            entries: HashMap::new(),
            stats: PrefixCacheStats::default(),
        }
    }

    /// Current cache hit/miss and saved-token statistics.
    #[must_use]
    pub fn stats(&self) -> PrefixCacheStats {
        PrefixCacheStats {
            entries: self.entries.len(),
            ..self.stats
        }
    }

    /// Explicitly prefill and pin a shared system prompt prefix in the cache.
    pub fn warm_prefix(&mut self, model: &TransformerLM, prefix_tokens: &[u32]) -> InferResult<()> {
        if prefix_tokens.is_empty() || self.entries.contains_key(prefix_tokens) {
            return Ok(());
        }
        let ids_usize: Vec<usize> = prefix_tokens.iter().map(|&t| t as usize).collect();
        let mut cache = model.new_kv_cache();
        let out = model.forward_with_cache(&ids_usize, 1, ids_usize.len(), &mut cache)?;
        let vocab = model.config().vocab_size;
        let last_logits = out
            .data()
            .narrow(1, ids_usize.len() - 1, 1)?
            .reshape([vocab])?
            .to_vec_f32()?;
        self.insert(prefix_tokens.to_vec(), cache, last_logits);
        Ok(())
    }

    /// Look up the longest cached prefix of `prompt_tokens`, returning `(prefix_len, kv_cache, last_logits)`.
    pub fn match_longest_prefix(
        &mut self,
        prompt_tokens: &[u32],
    ) -> Option<(usize, ModelKvCache, Vec<f32>)> {
        let mut best_key: Option<Vec<u32>> = None;
        let mut best_len = 0usize;

        for key in self.entries.keys() {
            if key.len() <= prompt_tokens.len()
                && key.len() > best_len
                && prompt_tokens.starts_with(key)
            {
                best_len = key.len();
                best_key = Some(key.clone());
            }
        }

        if let Some(key) = best_key {
            self.tick += 1;
            let tick = self.tick;
            if let Some(entry) = self.entries.get_mut(&key) {
                entry.last_used_tick = tick;
                self.stats.hits += 1;
                self.stats.saved_prefill_tokens += best_len as u64;
                return Some((best_len, entry.kv_cache.clone(), entry.last_logits.clone()));
            }
        }

        self.stats.misses += 1;
        None
    }

    fn insert(&mut self, key: Vec<u32>, kv_cache: ModelKvCache, last_logits: Vec<f32>) {
        if self.entries.len() >= self.max_entries
            && let Some(lru_key) = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.last_used_tick)
                .map(|(k, _)| k.clone())
        {
            self.entries.remove(&lru_key);
        }
        self.tick += 1;
        self.entries.insert(
            key,
            CachedPrefixEntry {
                kv_cache,
                last_logits,
                last_used_tick: self.tick,
            },
        );
    }
}

/// Request queued into [`ContinuousBatchScheduler`].
#[derive(Debug, Clone)]
pub struct BatchRequest {
    pub id: u64,
    pub prompt_tokens: Vec<u32>,
    pub sampling: SamplingConfig,
}

/// Token event emitted by a single continuous-batching decode iteration.
#[derive(Debug, Clone)]
pub struct BatchStepEvent {
    pub request_id: u64,
    pub token_id: u32,
    pub text_delta: String,
    pub finished: bool,
    pub stop_reason: Option<StopReason>,
}

/// Final completed response for a batched request.
#[derive(Debug, Clone)]
pub struct BatchCompletion {
    pub request_id: u64,
    pub generated_tokens: Vec<u32>,
    pub text: String,
    pub stop_reason: StopReason,
    pub reused_prefix_tokens: usize,
}

struct ActiveRequest {
    id: u64,
    cache: ModelKvCache,
    last_logits: Vec<f32>,
    history: Vec<u32>,
    generated_tokens: Vec<u32>,
    generated_text: String,
    utf8: Utf8StreamDecoder,
    sampler: StandardSampler,
    sampling: SamplingConfig,
    reused_prefix_tokens: usize,
}

/// Iteration-level continuous batching scheduler with shared [`PrefixCache`] support.
pub struct ContinuousBatchScheduler {
    max_active: usize,
    next_id: u64,
    waiting: VecDeque<BatchRequest>,
    active: Vec<ActiveRequest>,
    completed: Vec<BatchCompletion>,
    prefix_cache: PrefixCache,
}

impl ContinuousBatchScheduler {
    /// Create a scheduler allowing up to `max_active` concurrent active requests.
    #[must_use]
    pub fn new(max_active: usize, max_cached_prefixes: usize) -> Self {
        Self {
            max_active: max_active.max(1),
            next_id: 1,
            waiting: VecDeque::new(),
            active: Vec::new(),
            completed: Vec::new(),
            prefix_cache: PrefixCache::new(max_cached_prefixes),
        }
    }

    /// Mutable access to the shared [`PrefixCache`] (e.g., to warm a system prompt).
    pub const fn prefix_cache_mut(&mut self) -> &mut PrefixCache {
        &mut self.prefix_cache
    }

    /// Read-only access to [`PrefixCache`] hit/miss statistics.
    #[must_use]
    pub fn prefix_stats(&self) -> PrefixCacheStats {
        self.prefix_cache.stats()
    }

    /// Number of requests currently waiting or actively decoding.
    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.waiting.len() + self.active.len()
    }

    /// Enqueue a new generation request and return its assigned request ID.
    pub fn submit(&mut self, prompt_tokens: Vec<u32>, sampling: SamplingConfig) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.waiting.push_back(BatchRequest {
            id,
            prompt_tokens,
            sampling,
        });
        id
    }

    fn admit_waiting(&mut self, model: &TransformerLM) -> InferResult<()> {
        let vocab = model.config().vocab_size;

        while self.active.len() < self.max_active {
            let Some(mut req) = self.waiting.pop_front() else {
                break;
            };
            req.sampling.validate()?;
            if req.prompt_tokens.is_empty() {
                req.prompt_tokens.push(0);
            }

            let (cache, last_logits, reused_prefix_tokens) =
                if let Some((prefix_len, mut cached_kv, cached_logits)) =
                    self.prefix_cache.match_longest_prefix(&req.prompt_tokens)
                {
                    let suffix = &req.prompt_tokens[prefix_len..];
                    if suffix.is_empty() {
                        (cached_kv, cached_logits, prefix_len)
                    } else {
                        let suffix_usize: Vec<usize> = suffix.iter().map(|&t| t as usize).collect();
                        let out = model.forward_with_cache(
                            &suffix_usize,
                            1,
                            suffix_usize.len(),
                            &mut cached_kv,
                        )?;
                        let logits = out
                            .data()
                            .narrow(1, suffix_usize.len() - 1, 1)?
                            .reshape([vocab])?
                            .to_vec_f32()?;
                        (cached_kv, logits, prefix_len)
                    }
                } else {
                    let mut kv = model.new_kv_cache();
                    let ids: Vec<usize> = req.prompt_tokens.iter().map(|&t| t as usize).collect();
                    let out = model.forward_with_cache(&ids, 1, ids.len(), &mut kv)?;
                    let logits = out
                        .data()
                        .narrow(1, ids.len() - 1, 1)?
                        .reshape([vocab])?
                        .to_vec_f32()?;
                    (kv, logits, 0)
                };

            let sampler = StandardSampler::new(req.sampling.clone())?;
            let _ = cache.seq_len();
            self.active.push(ActiveRequest {
                id: req.id,
                cache,
                last_logits,
                history: req.prompt_tokens,
                generated_tokens: Vec::new(),
                generated_text: String::new(),
                utf8: Utf8StreamDecoder::new(),
                sampler,
                sampling: req.sampling,
                reused_prefix_tokens,
            });
        }
        Ok(())
    }

    /// Execute one iteration-level continuous-batching step across all active requests.
    pub fn step(
        &mut self,
        model: &TransformerLM,
        tokenizer: &dyn Tokenizer,
    ) -> InferResult<Vec<BatchStepEvent>> {
        self.admit_waiting(model)?;
        let vocab = model.config().vocab_size;
        let eos_id = tokenizer
            .encode(SpecialTokens::EOS)
            .ok()
            .and_then(|v| (v.len() == 1).then_some(v[0]));

        let mut events = Vec::with_capacity(self.active.len());
        let mut still_active = Vec::with_capacity(self.active.len());

        for mut req in self.active.drain(..) {
            if req.sampling.max_new_tokens == 0 {
                self.completed.push(BatchCompletion {
                    request_id: req.id,
                    generated_tokens: req.generated_tokens,
                    text: req.generated_text,
                    stop_reason: StopReason::MaxNewTokens,
                    reused_prefix_tokens: req.reused_prefix_tokens,
                });
                continue;
            }

            let next_tok = req.sampler.sample(&req.last_logits, &req.history)?;
            let mut stop_reason = None;
            let mut delta = String::new();

            if eos_id == Some(next_tok) {
                stop_reason = Some(StopReason::EosToken);
            } else {
                req.generated_tokens.push(next_tok);
                req.history.push(next_tok);
                if let Some(raw) = tokenizer.token_raw_bytes(next_tok) {
                    delta = req.utf8.push_bytes(&raw);
                    req.generated_text.push_str(&delta);
                }
                if let Some(matched) = req
                    .sampling
                    .stop_sequences
                    .iter()
                    .find(|s| !s.is_empty() && req.generated_text.ends_with(s.as_str()))
                {
                    stop_reason = Some(StopReason::StopSequence(matched.clone()));
                } else if req.generated_tokens.len() >= req.sampling.max_new_tokens {
                    stop_reason = Some(StopReason::MaxNewTokens);
                }
            }

            let finished = stop_reason.is_some();
            events.push(BatchStepEvent {
                request_id: req.id,
                token_id: next_tok,
                text_delta: delta,
                finished,
                stop_reason: stop_reason.clone(),
            });

            if let Some(reason) = stop_reason {
                let tail = req.utf8.flush();
                req.generated_text.push_str(&tail);
                self.completed.push(BatchCompletion {
                    request_id: req.id,
                    generated_tokens: req.generated_tokens,
                    text: req.generated_text,
                    stop_reason: reason,
                    reused_prefix_tokens: req.reused_prefix_tokens,
                });
            } else {
                let step_out =
                    model.forward_with_cache(&[next_tok as usize], 1, 1, &mut req.cache)?;
                req.last_logits = step_out.data().reshape([vocab])?.to_vec_f32()?;
                still_active.push(req);
            }
        }

        self.active = still_active;
        Ok(events)
    }

    /// Drive all queued and active requests to completion, returning their completions.
    pub fn run_to_completion(
        &mut self,
        model: &TransformerLM,
        tokenizer: &dyn Tokenizer,
    ) -> InferResult<Vec<BatchCompletion>> {
        while self.pending_count() > 0 {
            let _ = self.step(model, tokenizer)?;
        }
        Ok(std::mem::take(&mut self.completed))
    }
}

#[cfg(test)]
mod tests {
    use bitos_ai_model::ModelConfig;
    use bitos_ai_tokenizer::ByteLevelTokenizer;

    use super::*;
    use crate::engine::GenerationEngine;

    #[test]
    fn continuous_batching_shares_system_prompt_prefix_cache_and_matches_single_request() {
        let tok = ByteLevelTokenizer::new();
        let cfg = ModelConfig {
            vocab_size: tok.vocab_size(),
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 128,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        let model = TransformerLM::new(cfg, 77).unwrap();

        let sys_prompt = "System: You are BitOS Intelligence.";
        let sys_tokens = tok.encode(sys_prompt).unwrap();
        let prompt_a = tok.encode(&format!("{sys_prompt} Hello")).unwrap();
        let prompt_b = tok.encode(&format!("{sys_prompt} ສະບາຍດີ")).unwrap();
        let prompt_c = tok.encode(&format!("{sys_prompt} สวัสดี")).unwrap();

        let mut scheduler = ContinuousBatchScheduler::new(2, 8);
        scheduler
            .prefix_cache_mut()
            .warm_prefix(&model, &sys_tokens)
            .unwrap();

        let greedy = SamplingConfig::greedy(6);
        let id_a = scheduler.submit(prompt_a.clone(), greedy.clone());
        let id_b = scheduler.submit(prompt_b, greedy.clone());
        let id_c = scheduler.submit(prompt_c, greedy.clone());

        let completions = scheduler.run_to_completion(&model, &tok).unwrap();
        assert_eq!(completions.len(), 3);

        // All 3 concurrent requests must hit the shared system-prompt KV-Cache!
        let stats = scheduler.prefix_stats();
        assert_eq!(stats.hits, 3);
        assert_eq!(stats.saved_prefill_tokens, (sys_tokens.len() * 3) as u64);

        for c in &completions {
            assert_eq!(c.reused_prefix_tokens, sys_tokens.len());
            assert_eq!(c.generated_tokens.len(), 6);
            assert!(c.request_id == id_a || c.request_id == id_b || c.request_id == id_c);
        }

        // Verify exact equivalence with uncached single-request GenerationEngine for prompt_a!
        let single = GenerationEngine::new(&model, &tok)
            .generate(&format!("{sys_prompt} Hello"), &greedy)
            .unwrap();
        let comp_a = completions.iter().find(|c| c.request_id == id_a).unwrap();
        assert_eq!(comp_a.generated_tokens, single.token_ids);
    }
}
