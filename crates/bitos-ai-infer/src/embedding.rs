//! Sentence/document embedding extraction over [`InferenceModel`] (T-16.1).
//!
//! Runs the decoder stack without the LM head, pools token hidden states
//! (mean or last-token), and optionally L2-normalizes each vector.

use bitos_ai_tokenizer::Tokenizer;

use crate::error::{InferError, InferResult};
use crate::inference_model::InferenceModel;

/// Token pooling strategy applied to final hidden states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EmbeddingPooling {
    /// Average hidden states across all input tokens.
    #[default]
    Mean,
    /// Use the hidden state of the final input token.
    LastToken,
}

impl EmbeddingPooling {
    /// Stable lowercase wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::LastToken => "last_token",
        }
    }

    /// Parse a wire label (`mean` or `last_token`).
    pub fn parse(raw: &str) -> InferResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mean" => Ok(Self::Mean),
            "last" | "last_token" | "last-token" => Ok(Self::LastToken),
            other => Err(InferError::InvalidPrompt(format!(
                "unknown embedding pooling `{other}` (expected mean | last_token)"
            ))),
        }
    }
}

/// Embedding extraction configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddingConfig {
    /// Pooling strategy applied over token hidden states.
    pub pooling: EmbeddingPooling,
    /// L2-normalize each output vector to unit length.
    pub normalize: bool,
    /// Optional per-request context cap, clamped to the model `max_seq_len`.
    pub max_seq_len: Option<usize>,
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            pooling: EmbeddingPooling::Mean,
            normalize: true,
            max_seq_len: None,
        }
    }
}

/// Result of embedding one or more input texts.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingOutput {
    /// One embedding vector per input text, in request order.
    pub embeddings: Vec<Vec<f32>>,
    /// Total number of encoded prompt tokens across all inputs.
    pub prompt_tokens: usize,
}

/// Embedding extraction engine backed by an [`InferenceModel`] and [`Tokenizer`].
pub struct EmbeddingEngine<'a, T> {
    model: &'a dyn InferenceModel,
    tokenizer: &'a T,
}

impl<'a, T> EmbeddingEngine<'a, T>
where
    T: Tokenizer,
{
    /// Bind a model and tokenizer into a reusable embedding engine.
    #[must_use]
    pub const fn new(model: &'a dyn InferenceModel, tokenizer: &'a T) -> Self {
        Self { model, tokenizer }
    }

    /// Compute embeddings for `texts` in request order.
    pub fn embed(
        &self,
        texts: &[String],
        config: &EmbeddingConfig,
    ) -> InferResult<EmbeddingOutput> {
        if texts.is_empty() {
            return Err(InferError::InvalidPrompt(
                "embedding input must contain at least one text".into(),
            ));
        }
        let model_max = self.model.config().max_seq_len;
        if model_max == 0 {
            return Err(InferError::InvalidPrompt(
                "model max_seq_len must be greater than 0".into(),
            ));
        }
        let max_seq_len = config
            .max_seq_len
            .map_or(model_max, |limit| limit.min(model_max));
        if max_seq_len == 0 {
            return Err(InferError::InvalidPrompt(
                "embedding max_seq_len must be greater than 0".into(),
            ));
        }

        let mut embeddings = Vec::with_capacity(texts.len());
        let mut prompt_tokens = 0usize;
        for (index, text) in texts.iter().enumerate() {
            if text.is_empty() {
                return Err(InferError::InvalidPrompt(format!(
                    "embedding input at index {index} must not be empty"
                )));
            }
            let encoded = self.tokenizer.encode(text)?;
            if encoded.is_empty() {
                return Err(InferError::InvalidPrompt(format!(
                    "embedding input at index {index} encoded to zero tokens"
                )));
            }
            let ids: Vec<usize> = encoded
                .iter()
                .take(max_seq_len)
                .map(|&id| id as usize)
                .collect();
            prompt_tokens = prompt_tokens.saturating_add(ids.len());
            let seq_len = ids.len();
            let hidden = self.model.forward_hidden(&ids, 1, seq_len)?;
            let dims = hidden.dims().to_vec();
            let expected = [1, seq_len, self.model.config().d_model];
            if dims != expected {
                return Err(InferError::InvalidPrompt(format!(
                    "model produced hidden shape {dims:?}, expected {expected:?}"
                )));
            }
            let hidden = hidden.to_vec_f32()?;
            let vector = pool_hidden(&hidden, seq_len, expected[2], config.pooling)?;
            let vector = if config.normalize {
                l2_normalize(vector)
            } else {
                vector
            };
            embeddings.push(vector);
        }

        Ok(EmbeddingOutput {
            embeddings,
            prompt_tokens,
        })
    }
}

fn pool_hidden(
    hidden: &[f32],
    seq_len: usize,
    d_model: usize,
    pooling: EmbeddingPooling,
) -> InferResult<Vec<f32>> {
    if d_model == 0 || seq_len == 0 || hidden.len() != seq_len * d_model {
        return Err(InferError::InvalidPrompt(format!(
            "invalid hidden buffer length {} for seq_len {seq_len} and d_model {d_model}",
            hidden.len()
        )));
    }
    match pooling {
        EmbeddingPooling::Mean => {
            let mut out = vec![0.0f32; d_model];
            for token in 0..seq_len {
                let row = &hidden[token * d_model..(token + 1) * d_model];
                for (slot, &value) in out.iter_mut().zip(row) {
                    *slot += value;
                }
            }
            let denom = seq_len as f32;
            for value in &mut out {
                *value /= denom;
            }
            Ok(out)
        }
        EmbeddingPooling::LastToken => {
            let start = (seq_len - 1) * d_model;
            Ok(hidden[start..start + d_model].to_vec())
        }
    }
}

fn l2_normalize(mut vector: Vec<f32>) -> Vec<f32> {
    let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm.is_finite() && norm > 0.0 {
        for value in &mut vector {
            *value /= norm;
        }
    }
    vector
}

#[cfg(test)]
mod tests {
    use bitos_ai_model::{ModelConfig, TransformerLM};
    use bitos_ai_tokenizer::ByteLevelTokenizer;

    use super::*;

    fn tiny_model() -> TransformerLM {
        let tok = ByteLevelTokenizer::new();
        let cfg = ModelConfig {
            vocab_size: tok.vocab_size(),
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        TransformerLM::new(cfg, 42).unwrap()
    }

    fn norm(vector: &[f32]) -> f32 {
        vector.iter().map(|v| v * v).sum::<f32>().sqrt()
    }

    #[test]
    fn embeddings_are_deterministic_batched_and_normalized() {
        let tok = ByteLevelTokenizer::new();
        let model = tiny_model();
        let engine = EmbeddingEngine::new(&model, &tok);
        let texts = vec![
            "BitOS Intelligence".to_owned(),
            "ສະບາຍດີ ພາສາລາວ".to_owned(),
            "สวัสดีครับ".to_owned(),
        ];
        let config = EmbeddingConfig::default();

        let first = engine.embed(&texts, &config).unwrap();
        let second = engine.embed(&texts, &config).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.embeddings.len(), texts.len());
        assert!(first.prompt_tokens > 0);
        for vector in &first.embeddings {
            assert_eq!(vector.len(), 32);
            assert!((norm(vector) - 1.0).abs() < 1e-4);
            assert!(vector.iter().all(|value| value.is_finite()));
        }
        assert_ne!(first.embeddings[0], first.embeddings[1]);

        // Batch results match single-item requests.
        for (index, text) in texts.iter().enumerate() {
            let single = engine.embed(std::slice::from_ref(text), &config).unwrap();
            assert_eq!(single.embeddings[0], first.embeddings[index]);
        }
    }

    #[test]
    fn pooling_modes_and_normalize_toggle_change_vectors() {
        let tok = ByteLevelTokenizer::new();
        let model = tiny_model();
        let engine = EmbeddingEngine::new(&model, &tok);
        let texts = vec!["mean versus last token".to_owned()];

        let mean = engine.embed(&texts, &EmbeddingConfig::default()).unwrap();
        let last = engine
            .embed(
                &texts,
                &EmbeddingConfig {
                    pooling: EmbeddingPooling::LastToken,
                    ..EmbeddingConfig::default()
                },
            )
            .unwrap();
        let unnormalized = engine
            .embed(
                &texts,
                &EmbeddingConfig {
                    normalize: false,
                    ..EmbeddingConfig::default()
                },
            )
            .unwrap();
        assert_ne!(mean.embeddings[0], last.embeddings[0]);
        assert!((norm(&unnormalized.embeddings[0]) - 1.0).abs() > 1e-3);

        let truncated = engine
            .embed(
                &texts,
                &EmbeddingConfig {
                    max_seq_len: Some(2),
                    ..EmbeddingConfig::default()
                },
            )
            .unwrap();
        assert_eq!(truncated.prompt_tokens, 2);
    }

    #[test]
    fn rejects_empty_input() {
        let tok = ByteLevelTokenizer::new();
        let model = tiny_model();
        let engine = EmbeddingEngine::new(&model, &tok);
        assert!(engine.embed(&[], &EmbeddingConfig::default()).is_err());
        assert!(
            engine
                .embed(&[String::new()], &EmbeddingConfig::default())
                .is_err()
        );
        assert!(EmbeddingPooling::parse("last_token").is_ok());
        assert!(EmbeddingPooling::parse("bogus").is_err());
    }
}
