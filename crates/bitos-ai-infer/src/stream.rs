//! Async token streaming (`tokio` / `futures::Stream`) with UTF-8 multi-byte buffering (T-07.3).
//!
//! Ensures 3-byte Thai/Lao characters and 4-byte emoji sequences are buffered cleanly
//! across token boundaries and never split into corrupted replacement characters.

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use bitos_ai_tokenizer::{SpecialTokenLookup, SpecialTokens, Tokenizer};
use futures_util::Stream;
use tokio::sync::mpsc;

use crate::engine::StopReason;
use crate::error::{InferError, InferResult};
use crate::inference_model::InferenceModel;
use crate::sampler::{Sampler, SamplingConfig, StandardSampler};

/// Incremental UTF-8 byte buffer that emits only complete, valid UTF-8 strings.
///
/// Any trailing incomplete multi-byte sequence (e.g., 1–2 bytes of a 3-byte Thai/Lao
/// codepoint or 1–3 bytes of a 4-byte emoji) is held in `pending` until the remaining
/// bytes arrive.
#[derive(Debug, Default, Clone)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    /// Create a new empty [`Utf8StreamDecoder`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    /// Push raw token bytes and return any newly completed valid UTF-8 text.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();

        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        if let Ok(prefix) = std::str::from_utf8(&self.pending[..valid_up_to]) {
                            out.push_str(prefix);
                        }
                        self.pending.drain(..valid_up_to);
                    }
                    if let Some(bad_len) = err.error_len() {
                        // Genuinely invalid byte sequence -> emit replacement char and advance.
                        out.push('\u{FFFD}');
                        self.pending.drain(..bad_len.min(self.pending.len()));
                    } else {
                        // Incomplete multi-byte UTF-8 sequence at end -> wait for next token.
                        break;
                    }
                }
            }
        }

        out
    }

    /// Flush any remaining incomplete bytes at end-of-stream.
    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

/// Single streamed token event yielded by [`TokenStream`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamChunk {
    /// Generated token ID (`None` on a final flush-only chunk).
    pub token_id: Option<u32>,
    /// Complete valid UTF-8 text delta (may be empty while buffering a multi-byte char).
    pub text_delta: String,
    /// Set to `Some(reason)` on the final chunk of the stream.
    pub stop_reason: Option<StopReason>,
}

/// Async stream of generated token chunks backed by a bounded `tokio::sync::mpsc` channel.
///
/// Dropping the `TokenStream` immediately cancels the background decode task.
pub struct TokenStream {
    rx: mpsc::Receiver<InferResult<StreamChunk>>,
}

impl TokenStream {
    /// Wrap an `mpsc::Receiver` of [`StreamChunk`] events into a [`TokenStream`].
    #[must_use]
    pub const fn from_receiver(rx: mpsc::Receiver<InferResult<StreamChunk>>) -> Self {
        Self { rx }
    }
}

impl Stream for TokenStream {
    type Item = InferResult<StreamChunk>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

/// Spawn an async KV-cached token stream for a UTF-8 `prompt`.
///
/// Heavy model compute runs on `tokio::task::spawn_blocking` (Rule #7) and stops
/// immediately if the returned [`TokenStream`] is dropped.
pub fn generate_stream<T>(
    model: Arc<dyn InferenceModel>,
    tokenizer: Arc<T>,
    prompt: String,
    config: SamplingConfig,
) -> TokenStream
where
    T: Tokenizer + SpecialTokenLookup + Send + Sync + 'static,
{
    let (tx, rx) = mpsc::channel(64);

    tokio::task::spawn_blocking(move || {
        if let Err(err) =
            run_stream_worker(model.as_ref(), tokenizer.as_ref(), &prompt, &config, &tx)
        {
            let _ = tx.blocking_send(Err(err));
        }
    });

    TokenStream { rx }
}

fn run_stream_worker<T>(
    model: &dyn InferenceModel,
    tokenizer: &T,
    prompt: &str,
    config: &SamplingConfig,
    tx: &mpsc::Sender<InferResult<StreamChunk>>,
) -> InferResult<()>
where
    T: Tokenizer + SpecialTokenLookup,
{
    config.validate()?;
    let prompt_ids = tokenizer.encode(prompt)?;
    if prompt_ids.is_empty() {
        return Err(InferError::InvalidPrompt(
            "prompt must contain at least one token".into(),
        ));
    }
    let max_seq_len = model.config().max_seq_len;
    if prompt_ids.len() > max_seq_len {
        return Err(InferError::InvalidPrompt(format!(
            "prompt length {} exceeds model max_seq_len {max_seq_len}",
            prompt_ids.len()
        )));
    }

    if config.max_new_tokens == 0 {
        let _ = tx.blocking_send(Ok(StreamChunk {
            token_id: None,
            text_delta: String::new(),
            stop_reason: Some(StopReason::MaxNewTokens),
        }));
        return Ok(());
    }

    let mut sampler = StandardSampler::new(config.clone())?;
    let eos_id = tokenizer.lookup_special_token(SpecialTokens::EOS);
    let vocab = model.config().vocab_size;

    let mut cache = model.new_kv_cache();
    let prompt_usize: Vec<usize> = prompt_ids.iter().map(|&id| id as usize).collect();
    let prefill = model.forward_logits(&prompt_usize, 1, prompt_usize.len(), &mut cache)?;
    let mut next_logits = prefill
        .narrow(1, prompt_usize.len() - 1, 1)?
        .reshape([vocab])?
        .to_vec_f32()?;

    let mut history = prompt_ids;
    let mut utf8 = Utf8StreamDecoder::new();
    let mut emitted = 0usize;

    for _ in 0..config.max_new_tokens {
        let next_tok = sampler.sample(&next_logits, &history)?;

        if eos_id == Some(next_tok) {
            let tail = utf8.flush();
            let _ = tx.blocking_send(Ok(StreamChunk {
                token_id: None,
                text_delta: tail,
                stop_reason: Some(StopReason::EosToken),
            }));
            return Ok(());
        }

        emitted += 1;
        history.push(next_tok);

        let delta = if let Some(bytes) = tokenizer.token_raw_bytes(next_tok) {
            utf8.push_bytes(&bytes)
        } else {
            // Special/control token: flush pending raw bytes before emitting its text form.
            let mut piece = utf8.flush();
            piece.push_str(&tokenizer.decode(&[next_tok])?);
            piece
        };

        let is_last = emitted >= config.max_new_tokens || cache.seq_len() >= max_seq_len;
        let stop_reason = if emitted >= config.max_new_tokens {
            Some(StopReason::MaxNewTokens)
        } else if cache.seq_len() >= max_seq_len {
            Some(StopReason::ContextLimit)
        } else {
            None
        };

        let mut text_delta = delta;
        if is_last {
            text_delta.push_str(&utf8.flush());
        }

        if tx
            .blocking_send(Ok(StreamChunk {
                token_id: Some(next_tok),
                text_delta,
                stop_reason,
            }))
            .is_err()
        {
            // Receiver dropped (client aborted) -> cancel immediately.
            return Ok(());
        }

        if is_last {
            return Ok(());
        }

        let step = model.forward_logits(&[next_tok as usize], 1, 1, &mut cache)?;
        next_logits = step.reshape([vocab])?.to_vec_f32()?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use bitos_ai_model::{ModelConfig, TransformerLM};
    use bitos_ai_tokenizer::ByteLevelTokenizer;
    use futures_util::StreamExt;

    use super::*;
    use crate::GenerationEngine;

    #[test]
    fn utf8_stream_decoder_buffers_thai_lao_and_emoji_byte_by_byte() {
        let mut dec = Utf8StreamDecoder::new();
        let text = "สวัสดีครับ 🇹🇭 ສະບາຍດີ ພາສາລາວ 🇱🇦 Hello 🚀👨‍👩‍👧‍👦";
        let mut assembled = String::new();

        // Feed literally 1 raw byte per step (worst-case split across 3-byte TH/Lao and 4-byte emoji).
        for &byte in text.as_bytes() {
            let chunk = dec.push_bytes(&[byte]);
            assert!(
                !chunk.contains('\u{FFFD}'),
                "decoder emitted replacement char on split UTF-8 byte"
            );
            assembled.push_str(&chunk);
        }
        assembled.push_str(&dec.flush());
        assert_eq!(assembled, text);
    }

    #[tokio::test]
    async fn async_token_stream_matches_non_streaming_generation() {
        let tok = Arc::new(ByteLevelTokenizer::new());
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
        let model: Arc<dyn InferenceModel> = Arc::new(TransformerLM::new(cfg, 42).unwrap());

        let sampling = SamplingConfig {
            temperature: 0.7,
            max_new_tokens: 8,
            seed: 555,
            ..SamplingConfig::default()
        };

        let expected = GenerationEngine::new(model.as_ref(), tok.as_ref())
            .generate("ສະບາຍດີ", &sampling)
            .unwrap();

        let mut stream = generate_stream(
            Arc::clone(&model),
            Arc::clone(&tok),
            "ສະບາຍດີ".to_owned(),
            sampling,
        );

        let mut streamed_ids = Vec::new();
        let mut last_reason = None;
        while let Some(item) = stream.next().await {
            let chunk = item.unwrap();
            if let Some(id) = chunk.token_id {
                streamed_ids.push(id);
            }
            if chunk.stop_reason.is_some() {
                last_reason = chunk.stop_reason;
            }
        }

        assert_eq!(streamed_ids, expected.token_ids);
        assert_eq!(last_reason, Some(expected.stop_reason));
    }
}
