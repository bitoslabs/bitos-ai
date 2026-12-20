//! Speculative-decoding [`InferenceService`] adapter for `bitos-ai serve`.
//!
//! Pairs a small draft model with the served target model for lossless speculative
//! decoding while keeping the API layer decoupled from model internals. The speculative
//! core only supports `temperature`, `seed`, and `max_new_tokens`; requests using
//! non-default sampling filters are rejected with `400 Bad Request`.
//!
//! Streaming chunks expose text deltas only (`token_id: None`) because the speculative
//! decoder emits accepted tokens in batches and exposes no per-token callback.

use std::sync::Arc;

use bitos_ai_api::service::{InferenceService, ServiceChatMessage};
use bitos_ai_api::{ApiError, ApiResult};
use bitos_ai_infer::{
    GenerationOutput, InferError, InferResult, InferenceModel, SamplingConfig, SpeculativeConfig,
    SpeculativeDecoder, StopReason, StreamChunk, TokenStream,
};
use bitos_ai_tokenizer::{ChatMessage, ChatRole, ChatTemplate, Tokenizer};
use tokio::sync::mpsc;

use crate::model_io::LoadedTokenizer;

const DRAFT_K_MIN: usize = 1;
const DRAFT_K_MAX: usize = 16;
const DEFAULT_TOP_K: usize = 40;
const DEFAULT_TOP_P: f32 = 0.9;
const DEFAULT_MIN_P: f32 = 0.05;
const DEFAULT_REPETITION_PENALTY: f32 = 1.1;

/// Inference service backed by paired target and draft [`InferenceModel`]s.
pub struct SpeculativeInferenceService {
    model_id: String,
    target: Arc<dyn InferenceModel>,
    draft: Arc<dyn InferenceModel>,
    tokenizer: Arc<LoadedTokenizer>,
    draft_k: usize,
    chat_template: ChatTemplate,
}

impl SpeculativeInferenceService {
    /// Create a speculative inference service for `target` + `draft` sharing `tokenizer`.
    ///
    /// Validates `draft_k` in `1..=16` and that target, draft, and tokenizer vocabularies match.
    pub fn new(
        model_id: impl Into<String>,
        target: Arc<dyn InferenceModel>,
        draft: Arc<dyn InferenceModel>,
        tokenizer: Arc<LoadedTokenizer>,
        draft_k: usize,
    ) -> ApiResult<Self> {
        if !(DRAFT_K_MIN..=DRAFT_K_MAX).contains(&draft_k) {
            return Err(ApiError::BadRequest(format!(
                "`--draft-k` must be between {DRAFT_K_MIN} and {DRAFT_K_MAX} (got {draft_k})"
            )));
        }

        let target_vocab = target.config().vocab_size;
        let draft_vocab = draft.config().vocab_size;
        if draft_vocab != target_vocab {
            return Err(ApiError::BadRequest(format!(
                "draft model vocab_size {draft_vocab} does not match target model vocab_size {target_vocab}"
            )));
        }

        let tokenizer_vocab = tokenizer.vocab_size();
        if target_vocab != tokenizer_vocab {
            return Err(ApiError::BadRequest(format!(
                "target model vocab_size {target_vocab} does not match tokenizer vocab_size {tokenizer_vocab}"
            )));
        }

        // Reuse the decoder's compatibility guard (currently equal draft/target vocab).
        SpeculativeDecoder::new(draft.as_ref(), target.as_ref(), tokenizer.as_ref())
            .map_err(ApiError::Infer)?;

        Ok(Self {
            model_id: model_id.into(),
            target,
            draft,
            tokenizer,
            draft_k,
            chat_template: ChatTemplate::new(),
        })
    }

    /// Number of draft tokens proposed per target verification step.
    #[allow(dead_code)] // Exercised by unit tests; binary crate exposes no lib API.
    #[must_use]
    pub const fn draft_k(&self) -> usize {
        self.draft_k
    }

    fn max_seq_len(&self) -> usize {
        self.target
            .config()
            .max_seq_len
            .min(self.draft.config().max_seq_len)
    }

    fn prepare_prompt(&self, encoded_ids: &[u32], config: &SamplingConfig) -> (Vec<usize>, usize) {
        let max_seq_len = self.max_seq_len();
        let prompt_ids: Vec<usize> = if encoded_ids.len() >= max_seq_len {
            let keep = max_seq_len.saturating_sub(1).max(1).min(encoded_ids.len());
            encoded_ids[encoded_ids.len() - keep..]
                .iter()
                .map(|&id| id as usize)
                .collect()
        } else {
            encoded_ids.iter().map(|&id| id as usize).collect()
        };

        // An empty prompt is normalized to `[0]` by the decoder and still occupies one slot.
        let prompt_slots = prompt_ids.len().max(1);
        let available = max_seq_len.saturating_sub(prompt_slots);
        let capped_max_new_tokens = config.max_new_tokens.min(available);
        (prompt_ids, capped_max_new_tokens)
    }

    fn generate_from_ids(
        &self,
        prompt_ids: &[usize],
        config: &SamplingConfig,
        capped_max_new_tokens: usize,
    ) -> ApiResult<GenerationOutput> {
        let prompt_tokens = prompt_ids.len();
        if capped_max_new_tokens == 0 {
            return Ok(GenerationOutput {
                text: String::new(),
                token_ids: Vec::new(),
                prompt_tokens,
                generated_tokens: 0,
                stop_reason: StopReason::MaxNewTokens,
            });
        }

        let decoder = SpeculativeDecoder::new(
            self.draft.as_ref(),
            self.target.as_ref(),
            self.tokenizer.as_ref(),
        )?;
        let spec_config = SpeculativeConfig {
            draft_k: self.draft_k,
            max_new_tokens: capped_max_new_tokens,
            temperature: config.temperature,
            seed: config.seed,
        };
        let output = decoder.generate_from_ids(prompt_ids, spec_config)?;
        let generated_tokens = output.generated_tokens.len();
        Ok(GenerationOutput {
            text: output.text,
            token_ids: output.generated_tokens,
            prompt_tokens,
            generated_tokens,
            stop_reason: derive_stop_reason(generated_tokens, capped_max_new_tokens),
        })
    }

    fn stream_prepared_prompt(
        &self,
        prompt_ids: &[usize],
        config: &SamplingConfig,
        capped_max_new_tokens: usize,
    ) -> ApiResult<TokenStream> {
        let spec_config = SpeculativeConfig {
            draft_k: self.draft_k,
            max_new_tokens: capped_max_new_tokens,
            temperature: config.temperature,
            seed: config.seed,
        };

        if capped_max_new_tokens == 0 {
            let (tx, rx) = mpsc::channel(1);
            let _ = tx.try_send(Ok(StreamChunk {
                token_id: None,
                text_delta: String::new(),
                stop_reason: Some(StopReason::MaxNewTokens),
            }));
            return Ok(TokenStream::from_receiver(rx));
        }

        let prompt_ids = prompt_ids.to_vec();
        let (tx, rx) = mpsc::channel::<InferResult<StreamChunk>>(64);
        let target = Arc::clone(&self.target);
        let draft = Arc::clone(&self.draft);
        let tokenizer = Arc::clone(&self.tokenizer);
        std::thread::Builder::new()
            .name("bitos-spec-stream".to_owned())
            .spawn(move || {
                if let Err(err) = run_stream_worker(
                    draft.as_ref(),
                    target.as_ref(),
                    tokenizer.as_ref(),
                    &prompt_ids,
                    spec_config,
                    &tx,
                ) {
                    let _ = tx.blocking_send(Err(err));
                }
            })
            .map_err(|err| {
                ApiError::Server(format!("failed to spawn speculative decode worker: {err}"))
            })?;

        Ok(TokenStream::from_receiver(rx))
    }

    fn encode_chat_prompt(&self, messages: &[ServiceChatMessage]) -> ApiResult<Vec<u32>> {
        if messages.is_empty() {
            return Err(ApiError::BadRequest(
                "messages array must contain at least one message".into(),
            ));
        }

        let mut converted = Vec::with_capacity(messages.len());
        for message in messages {
            converted.push(ChatMessage::new(
                parse_chat_role(&message.role)?,
                &message.content,
            ));
        }

        let encoded = self
            .chat_template
            .encode_messages(self.tokenizer.as_ref(), &converted, true)
            .map_err(|err| ApiError::Infer(err.into()))?;
        Ok(encoded.input_ids)
    }
}

impl InferenceService for SpeculativeInferenceService {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn context_length(&self) -> Option<usize> {
        Some(self.max_seq_len())
    }

    fn complete(&self, prompt: &str, config: &SamplingConfig) -> ApiResult<GenerationOutput> {
        validate_sampling(config)?;
        let encoded = self
            .tokenizer
            .encode(prompt)
            .map_err(|err| ApiError::Infer(err.into()))?;
        let (prompt_ids, capped_max_new_tokens) = self.prepare_prompt(&encoded, config);
        self.generate_from_ids(&prompt_ids, config, capped_max_new_tokens)
    }

    fn chat_complete(
        &self,
        messages: &[ServiceChatMessage],
        config: &SamplingConfig,
    ) -> ApiResult<GenerationOutput> {
        validate_sampling(config)?;
        let encoded = self.encode_chat_prompt(messages)?;
        let (prompt_ids, capped_max_new_tokens) = self.prepare_prompt(&encoded, config);
        self.generate_from_ids(&prompt_ids, config, capped_max_new_tokens)
    }

    fn chat_stream(
        &self,
        messages: &[ServiceChatMessage],
        config: &SamplingConfig,
    ) -> ApiResult<TokenStream> {
        validate_sampling(config)?;
        let encoded = self.encode_chat_prompt(messages)?;
        let (prompt_ids, capped_max_new_tokens) = self.prepare_prompt(&encoded, config);
        self.stream_prepared_prompt(&prompt_ids, config, capped_max_new_tokens)
    }

    fn complete_stream(&self, prompt: &str, config: &SamplingConfig) -> ApiResult<TokenStream> {
        validate_sampling(config)?;
        let encoded = self
            .tokenizer
            .encode(prompt)
            .map_err(|err| ApiError::Infer(err.into()))?;
        let (prompt_ids, capped_max_new_tokens) = self.prepare_prompt(&encoded, config);
        self.stream_prepared_prompt(&prompt_ids, config, capped_max_new_tokens)
    }
}

fn parse_chat_role(role: &str) -> ApiResult<ChatRole> {
    match role {
        "system" => Ok(ChatRole::System),
        "user" => Ok(ChatRole::User),
        "assistant" => Ok(ChatRole::Assistant),
        "tool" => Ok(ChatRole::Tool),
        other => Err(ApiError::BadRequest(format!(
            "unsupported chat message role `{other}`"
        ))),
    }
}

fn validate_sampling(config: &SamplingConfig) -> ApiResult<()> {
    if !config.temperature.is_finite() || config.temperature < 0.0 {
        return Err(ApiError::BadRequest(format!(
            "speculative serving supports temperature, seed, and max_tokens only: temperature must be finite and >= 0 (got {})",
            config.temperature
        )));
    }

    let rejected = if config.top_k != DEFAULT_TOP_K {
        Some(format!("top_k={}", config.top_k))
    } else if approx_differs(config.top_p, DEFAULT_TOP_P) {
        Some(format!("top_p={}", config.top_p))
    } else if approx_differs(config.min_p, DEFAULT_MIN_P) {
        Some(format!("min_p={}", config.min_p))
    } else if approx_differs(config.repetition_penalty, DEFAULT_REPETITION_PENALTY) {
        Some(format!("repetition_penalty={}", config.repetition_penalty))
    } else if config.frequency_penalty != 0.0 {
        Some(format!("frequency_penalty={}", config.frequency_penalty))
    } else if config.presence_penalty != 0.0 {
        Some(format!("presence_penalty={}", config.presence_penalty))
    } else if !config.stop_sequences.is_empty() {
        Some("stop_sequences".to_owned())
    } else {
        None
    };

    if let Some(option) = rejected {
        return Err(ApiError::BadRequest(format!(
            "speculative serving supports temperature, seed, and max_tokens only (unsupported sampling option: {option})"
        )));
    }
    Ok(())
}

fn approx_differs(value: f32, expected: f32) -> bool {
    let delta = value - expected;
    !delta.is_finite() || delta.abs() > 1e-6
}

/// The speculative core does not expose an EOS flag: stopping before the cap implies EOS.
fn derive_stop_reason(generated: usize, capped_max_new_tokens: usize) -> StopReason {
    if capped_max_new_tokens == 0 || generated >= capped_max_new_tokens {
        StopReason::MaxNewTokens
    } else {
        StopReason::EosToken
    }
}

fn run_stream_worker(
    draft: &dyn InferenceModel,
    target: &dyn InferenceModel,
    tokenizer: &LoadedTokenizer,
    prompt_ids: &[usize],
    config: SpeculativeConfig,
    tx: &mpsc::Sender<InferResult<StreamChunk>>,
) -> InferResult<()> {
    let decoder = SpeculativeDecoder::new(draft, target, tokenizer)?;
    let output = {
        let mut on_delta = |delta: &str| -> InferResult<()> {
            tx.blocking_send(Ok(StreamChunk {
                token_id: None,
                text_delta: delta.to_owned(),
                stop_reason: None,
            }))
            .map_err(|_| InferError::Agent("client stream closed".into()))
        };
        decoder.generate_from_ids_stream(prompt_ids, config, &mut on_delta)?
    };

    let stop_reason = derive_stop_reason(output.generated_tokens.len(), config.max_new_tokens);
    let _ = tx.blocking_send(Ok(StreamChunk {
        token_id: None,
        text_delta: String::new(),
        stop_reason: Some(stop_reason),
    }));
    Ok(())
}

#[cfg(all(test, feature = "http"))]
mod tests {
    use std::sync::Arc;

    use bitos_ai_api::{ApiError, InferenceService, LocalInferenceService, ServiceChatMessage};
    use bitos_ai_infer::{SamplingConfig, StopReason, StreamChunk, TokenStream};
    use bitos_ai_model::{ModelConfig, TransformerLM};
    use futures_util::StreamExt;

    use super::*;
    use crate::model_io::LoadedTokenizer;

    const MODEL_ID: &str = "spec-model";

    fn tiny_config(vocab_size: usize, max_seq_len: usize) -> ModelConfig {
        ModelConfig {
            vocab_size,
            d_model: 32,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    fn dyn_model(model: TransformerLM) -> Arc<dyn InferenceModel> {
        let concrete: Arc<TransformerLM> = Arc::new(model);
        let dynamic: Arc<dyn InferenceModel> = concrete;
        dynamic
    }

    fn build_service(max_seq_len: usize, draft_k: usize) -> SpeculativeInferenceService {
        let tokenizer = Arc::new(LoadedTokenizer::byte());
        let vocab = tokenizer.vocab_size();
        let target = dyn_model(
            TransformerLM::new(tiny_config(vocab, max_seq_len), 1).expect("target model"),
        );
        let draft =
            dyn_model(TransformerLM::new(tiny_config(vocab, max_seq_len), 2).expect("draft model"));
        SpeculativeInferenceService::new(MODEL_ID, target, draft, tokenizer, draft_k)
            .expect("speculative service")
    }

    fn default_config(max_new_tokens: usize) -> SamplingConfig {
        SamplingConfig {
            temperature: 0.0,
            max_new_tokens,
            ..SamplingConfig::default()
        }
    }

    fn api_err<T>(result: ApiResult<T>) -> ApiError {
        match result {
            Ok(_) => panic!("expected error result"),
            Err(err) => err,
        }
    }

    fn messages() -> Vec<ServiceChatMessage> {
        vec![
            ServiceChatMessage {
                role: "system".to_owned(),
                content: "You are helpful.".to_owned(),
            },
            ServiceChatMessage {
                role: "user".to_owned(),
                content: "Hi".to_owned(),
            },
        ]
    }

    async fn collect_stream(
        mut stream: TokenStream,
    ) -> (String, Option<StopReason>, Vec<StreamChunk>) {
        let mut text = String::new();
        let mut stop_reason = None;
        let mut chunks = Vec::new();
        while let Some(item) = stream.next().await {
            let chunk = item.expect("stream chunk");
            if !chunk.text_delta.is_empty() {
                text.push_str(&chunk.text_delta);
            }
            if chunk.stop_reason.is_some() {
                stop_reason.clone_from(&chunk.stop_reason);
            }
            chunks.push(chunk);
        }
        (text, stop_reason, chunks)
    }

    #[test]
    fn new_validates_draft_k_and_vocab_sizes() {
        let tokenizer = Arc::new(LoadedTokenizer::byte());
        let vocab = tokenizer.vocab_size();
        let target = dyn_model(TransformerLM::new(tiny_config(vocab, 16), 1).unwrap());
        let draft = dyn_model(TransformerLM::new(tiny_config(vocab, 16), 2).unwrap());

        for bad_k in [0_usize, 17, usize::MAX] {
            let err = api_err(SpeculativeInferenceService::new(
                MODEL_ID,
                Arc::clone(&target),
                Arc::clone(&draft),
                Arc::clone(&tokenizer),
                bad_k,
            ));
            assert!(matches!(err, ApiError::BadRequest(_)));
            let message = err.to_string();
            assert!(message.contains("--draft-k"), "{message}");
        }
        for good_k in [1_usize, 16] {
            assert!(
                SpeculativeInferenceService::new(
                    MODEL_ID,
                    Arc::clone(&target),
                    Arc::clone(&draft),
                    Arc::clone(&tokenizer),
                    good_k,
                )
                .is_ok()
            );
        }

        let wrong_draft_vocab =
            dyn_model(TransformerLM::new(tiny_config(vocab - 1, 16), 2).unwrap());
        let err = api_err(SpeculativeInferenceService::new(
            MODEL_ID,
            Arc::clone(&target),
            wrong_draft_vocab,
            Arc::clone(&tokenizer),
            4,
        ));
        assert!(matches!(err, ApiError::BadRequest(_)));
        let message = err.to_string();
        assert!(message.contains("draft model vocab_size"), "{message}");

        let wrong_target_vocab =
            dyn_model(TransformerLM::new(tiny_config(vocab - 1, 16), 1).unwrap());
        let matching_draft = dyn_model(TransformerLM::new(tiny_config(vocab - 1, 16), 2).unwrap());
        let err = api_err(SpeculativeInferenceService::new(
            MODEL_ID,
            wrong_target_vocab,
            matching_draft,
            Arc::clone(&tokenizer),
            4,
        ));
        assert!(matches!(err, ApiError::BadRequest(_)));
        let message = err.to_string();
        assert!(message.contains("tokenizer vocab_size"), "{message}");
    }

    #[test]
    fn accessors_and_greedy_complete_match_local_inference_service() {
        let service = build_service(32, 4);
        assert_eq!(service.model_id(), MODEL_ID);
        assert_eq!(service.draft_k(), 4);

        let tokenizer = Arc::new(LoadedTokenizer::byte());
        let vocab = tokenizer.vocab_size();
        let target = dyn_model(TransformerLM::new(tiny_config(vocab, 32), 1).unwrap());
        let draft = dyn_model(TransformerLM::new(tiny_config(vocab, 32), 2).unwrap());
        let local = LocalInferenceService::new(MODEL_ID, target, tokenizer);
        let speculative = SpeculativeInferenceService::new(
            MODEL_ID,
            dyn_model(TransformerLM::new(tiny_config(vocab, 32), 1).unwrap()),
            draft,
            Arc::new(LoadedTokenizer::byte()),
            4,
        )
        .unwrap();

        let spec_config = default_config(4);
        let local_config = SamplingConfig {
            repetition_penalty: 1.0,
            ..spec_config.clone()
        };
        let spec_out = speculative.complete("BitOS AI", &spec_config).unwrap();
        let local_out = local.complete("BitOS AI", &local_config).unwrap();

        assert_eq!(spec_out.token_ids, local_out.token_ids);
        assert_eq!(spec_out.text, local_out.text);
        assert_ne!(spec_out.text, "");
        assert_ne!(spec_out.token_ids, Vec::<u32>::new());
        assert_eq!(spec_out.generated_tokens, spec_out.token_ids.len());
        assert!(spec_out.generated_tokens <= 4);
        assert!(spec_out.prompt_tokens > 0);
        assert_eq!(spec_out.stop_reason, StopReason::MaxNewTokens);
    }

    #[test]
    fn complete_rejects_unsupported_sampling_options() {
        let service = build_service(32, 4);
        let base = default_config(4);

        let invalid_configs = [
            SamplingConfig {
                top_k: 10,
                ..base.clone()
            },
            SamplingConfig {
                top_k: 0,
                ..base.clone()
            },
            SamplingConfig {
                top_p: 0.95,
                ..base.clone()
            },
            SamplingConfig {
                min_p: 0.1,
                ..base.clone()
            },
            SamplingConfig {
                repetition_penalty: 1.2,
                ..base.clone()
            },
            SamplingConfig {
                frequency_penalty: 0.5,
                ..base.clone()
            },
            SamplingConfig {
                presence_penalty: 0.5,
                ..base.clone()
            },
            SamplingConfig {
                stop_sequences: vec!["x".to_owned()],
                ..base.clone()
            },
            SamplingConfig {
                temperature: -1.0,
                ..base.clone()
            },
            SamplingConfig {
                temperature: f32::NAN,
                ..base
            },
        ];

        for config in invalid_configs {
            let err = api_err(service.complete("Hi", &config));
            assert!(matches!(err, ApiError::BadRequest(_)), "{err:?}");
            let message = err.to_string();
            assert!(
                message.contains("speculative serving supports"),
                "{message}"
            );
            assert!(
                message.contains("temperature, seed, and max_tokens only"),
                "{message}"
            );
        }
    }

    #[test]
    fn chat_complete_matches_local_service_and_validates_messages() {
        let tokenizer = Arc::new(LoadedTokenizer::byte());
        let vocab = tokenizer.vocab_size();
        let target = dyn_model(TransformerLM::new(tiny_config(vocab, 32), 1).unwrap());
        let draft = dyn_model(TransformerLM::new(tiny_config(vocab, 32), 2).unwrap());
        let speculative = SpeculativeInferenceService::new(
            MODEL_ID,
            Arc::clone(&target),
            draft,
            Arc::clone(&tokenizer),
            4,
        )
        .unwrap();
        let local = LocalInferenceService::new(MODEL_ID, target, tokenizer);

        let spec_config = default_config(4);
        let local_config = SamplingConfig {
            repetition_penalty: 1.0,
            ..spec_config.clone()
        };
        let spec_out = speculative
            .chat_complete(&messages(), &spec_config)
            .unwrap();
        let local_out = local.chat_complete(&messages(), &local_config).unwrap();

        assert_eq!(spec_out.token_ids, local_out.token_ids);
        assert_eq!(spec_out.text, local_out.text);
        assert_ne!(spec_out.text, "");
        assert_eq!(spec_out.generated_tokens, spec_out.token_ids.len());
        assert!(spec_out.generated_tokens <= 4);
        assert!(spec_out.prompt_tokens > 0);
        assert_eq!(spec_out.stop_reason, StopReason::MaxNewTokens);

        let err = api_err(speculative.chat_complete(&[], &spec_config));
        assert!(matches!(err, ApiError::BadRequest(_)));
        assert!(
            err.to_string()
                .contains("messages array must contain at least one message")
        );

        let invalid_role = vec![ServiceChatMessage {
            role: "developer".to_owned(),
            content: "Hi".to_owned(),
        }];
        let err = api_err(speculative.chat_complete(&invalid_role, &spec_config));
        assert!(matches!(err, ApiError::BadRequest(_)));
        assert!(err.to_string().contains("unsupported chat message role"));

        let tool_role = vec![ServiceChatMessage {
            role: "tool".to_owned(),
            content: "result".to_owned(),
        }];
        assert!(speculative.chat_complete(&tool_role, &spec_config).is_ok());
    }

    #[tokio::test]
    async fn chat_stream_matches_chat_complete_and_emits_final_stop_reason() {
        let service = build_service(32, 4);
        let config = default_config(4);
        let messages = messages();

        let full = service.chat_complete(&messages, &config).unwrap();
        let stream = service.chat_stream(&messages, &config).unwrap();
        let (streamed_text, stop_reason, chunks) = collect_stream(stream).await;

        assert_eq!(streamed_text, full.text);
        assert_eq!(stop_reason, Some(full.stop_reason));
        assert_ne!(chunks.len(), 0);
        assert!(chunks.iter().all(|chunk| chunk.token_id.is_none()));
        assert_eq!(
            chunks.last().and_then(|c| c.stop_reason.clone()),
            stop_reason
        );
        assert!(chunks.last().is_some_and(|c| c.text_delta.is_empty()));
    }

    #[tokio::test]
    async fn complete_stream_matches_complete_and_emits_final_stop_reason() {
        let service = build_service(32, 4);
        let config = default_config(4);

        let full = service.complete("BitOS AI", &config).unwrap();
        let stream = service.complete_stream("BitOS AI", &config).unwrap();
        let (streamed_text, stop_reason, chunks) = collect_stream(stream).await;

        assert_eq!(streamed_text, full.text);
        assert_eq!(stop_reason, Some(full.stop_reason));
        assert_ne!(full.text, "");
        assert_ne!(chunks.len(), 0);
        assert!(chunks.iter().all(|chunk| chunk.token_id.is_none()));
        assert_eq!(
            chunks.last().and_then(|c| c.stop_reason.clone()),
            stop_reason
        );
        assert!(chunks.last().is_some_and(|c| c.text_delta.is_empty()));
    }

    #[tokio::test]
    async fn complete_stream_rejects_invalid_sampling_synchronously() {
        let service = build_service(32, 4);
        let bad_sampling = SamplingConfig {
            top_p: 0.95,
            ..default_config(4)
        };
        let err = api_err(service.complete_stream("Hi", &bad_sampling));
        assert!(matches!(err, ApiError::BadRequest(_)));
        assert!(err.to_string().contains("speculative serving supports"));
    }

    #[tokio::test]
    async fn chat_stream_rejects_invalid_requests_synchronously() {
        let service = build_service(32, 4);
        let config = default_config(4);

        let err = api_err(service.chat_stream(&[], &config));
        assert!(matches!(err, ApiError::BadRequest(_)));
        assert!(
            err.to_string()
                .contains("messages array must contain at least one message")
        );

        let invalid_role = vec![ServiceChatMessage {
            role: "bogus".to_owned(),
            content: "Hi".to_owned(),
        }];
        let err = api_err(service.chat_stream(&invalid_role, &config));
        assert!(matches!(err, ApiError::BadRequest(_)));

        let bad_sampling = SamplingConfig {
            top_p: 0.95,
            ..config
        };
        let err = api_err(service.chat_stream(&messages(), &bad_sampling));
        assert!(matches!(err, ApiError::BadRequest(_)));
        assert!(err.to_string().contains("speculative serving supports"));
    }

    #[tokio::test]
    async fn streaming_stops_cleanly_when_receiver_is_dropped() {
        let service = build_service(32, 4);
        let config = default_config(64);
        let stream = service.chat_stream(&messages(), &config).unwrap();
        drop(stream);
    }

    #[test]
    fn context_trimming_caps_max_new_tokens_and_handles_zero_budget() {
        let max_seq_len = 16;
        let service = build_service(max_seq_len, 4);
        let config = default_config(4);

        let long_prompt = "abcdefghijklmnopqrstuvwxyz";
        let out = service.complete(long_prompt, &config).unwrap();
        assert_eq!(out.prompt_tokens, max_seq_len - 1);
        assert!(out.generated_tokens <= 1);
        assert_eq!(out.generated_tokens, out.token_ids.len());

        let short_out = service.complete("Hi", &default_config(100)).unwrap();
        assert_eq!(short_out.prompt_tokens, 2);
        assert!(short_out.generated_tokens <= max_seq_len - 2);
        assert_eq!(short_out.generated_tokens, short_out.token_ids.len());

        let zero_out = service.complete("Hi", &default_config(0)).unwrap();
        assert_eq!(zero_out.text, "");
        assert_eq!(zero_out.token_ids, Vec::<u32>::new());
        assert_eq!(zero_out.generated_tokens, 0);
        assert!(zero_out.prompt_tokens > 0);
        assert_eq!(zero_out.stop_reason, StopReason::MaxNewTokens);
    }

    #[tokio::test]
    async fn context_trimming_applies_to_chat_stream() {
        let service = build_service(16, 4);
        let long_prompt = "long prompt ".repeat(20);
        let messages = vec![ServiceChatMessage {
            role: "user".to_owned(),
            content: long_prompt,
        }];

        let full = service
            .chat_complete(&messages, &default_config(4))
            .unwrap();
        let stream = service.chat_stream(&messages, &default_config(4)).unwrap();
        let (text, stop_reason, chunks) = collect_stream(stream).await;
        assert_eq!(text, full.text);
        assert_eq!(stop_reason, Some(full.stop_reason));
        assert_ne!(chunks.len(), 0);

        let zero = service.chat_stream(&messages, &default_config(0)).unwrap();
        let (zero_text, zero_stop, zero_chunks) = collect_stream(zero).await;
        assert_eq!(zero_text, "");
        assert_eq!(zero_stop, Some(StopReason::MaxNewTokens));
        assert_eq!(zero_chunks.len(), 1);
        assert_eq!(zero_chunks[0].text_delta, "");
        assert_eq!(zero_chunks[0].token_id, None);
    }
}
