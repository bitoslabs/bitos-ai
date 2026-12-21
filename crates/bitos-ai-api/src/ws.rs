//! Bidirectional WebSocket chat endpoint (`/ws/chat`) with mid-generation abort (T-08.2).
//!
//! Dropping the active [`TokenStream`] immediately closes its bounded channel and
//! halts the background `spawn_blocking` decode loop on the very next token.

use std::sync::Arc;

use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::{IntoResponse, Response};
use bitos_ai_infer::{SamplingConfig, TokenStream};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::dto::{OpenAiChatMessage, finish_reason_str};
use crate::routes::AppState;
use crate::service::{InferenceService, ServiceChatMessage};

/// Client-to-server JSON frame accepted by `/ws/chat`.
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WsClientMessage {
    /// Start streaming a chat completion (cancels any active generation on this socket).
    Chat {
        #[serde(default)]
        request_id: Option<String>,
        messages: Vec<OpenAiChatMessage>,
        #[serde(default)]
        temperature: Option<f32>,
        #[serde(default)]
        top_p: Option<f32>,
        #[serde(default)]
        max_tokens: Option<usize>,
        #[serde(default)]
        stop: Option<Vec<String>>,
        #[serde(default)]
        top_k: Option<usize>,
        #[serde(default)]
        min_p: Option<f32>,
        #[serde(default)]
        repetition_penalty: Option<f32>,
        #[serde(default)]
        frequency_penalty: Option<f32>,
        #[serde(default)]
        presence_penalty: Option<f32>,
        #[serde(default)]
        seed: Option<u64>,
    },
    /// Immediately cancel the active generation and drop backend compute.
    Abort {
        #[serde(default)]
        request_id: Option<String>,
    },
    /// Application-level keepalive ping.
    Ping,
}

/// Server-to-client JSON frame emitted by `/ws/chat`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WsServerMessage {
    /// Incremental UTF-8 text delta.
    Delta { request_id: String, content: String },
    /// Generation completed normally.
    Done {
        request_id: String,
        finish_reason: String,
    },
    /// Generation cancelled by client `abort` frame.
    Aborted { request_id: String },
    /// Protocol or inference error.
    Error {
        #[serde(skip_serializing_if = "Option::is_none")]
        request_id: Option<String>,
        message: String,
    },
    /// Response to client `ping`.
    Pong,
}

struct ActiveGeneration {
    request_id: String,
    stream: TokenStream,
}

/// Axum HTTP upgrade handler mounted at `GET /ws/chat`.
pub async fn ws_chat_handler(ws: WebSocketUpgrade, State(state): State<AppState>) -> Response {
    match state.resolve_service(None).await {
        Ok((_, inference)) => ws
            .on_upgrade(move |socket| handle_axum_socket(socket, inference))
            .into_response(),
        Err(err) => crate::routes::api_error_response(err),
    }
}

async fn handle_axum_socket(mut socket: WebSocket, inference: Arc<dyn InferenceService>) {
    let (in_tx, in_rx) = mpsc::channel::<String>(32);
    let (out_tx, mut out_rx) = mpsc::channel::<WsServerMessage>(64);

    let session_task = tokio::spawn(drive_ws_session(inference, in_rx, out_tx));

    loop {
        tokio::select! {
            maybe_out = out_rx.recv() => {
                let Some(server_msg) = maybe_out else {
                    break;
                };
                let Ok(text) = serde_json::to_string(&server_msg) else {
                    continue;
                };
                if socket.send(Message::Text(text.into())).await.is_err() {
                    break;
                }
            }
            maybe_in = socket.recv() => {
                match maybe_in {
                    Some(Ok(Message::Text(text))) => {
                        if in_tx.send(text.to_string()).await.is_err() {
                            break;
                        }
                    }
                    Some(Ok(Message::Ping(payload))) => {
                        if socket.send(Message::Pong(payload)).await.is_err() {
                            break;
                        }
                    }
                    Some(Ok(Message::Close(_)) | Err(_)) | None => {
                        break;
                    }
                    Some(Ok(_)) => {}
                }
            }
        }
    }

    // Dropping `in_tx` ends `drive_ws_session`, which drops any active `TokenStream`
    // and cancels backend compute immediately.
    drop(in_tx);
    let _ = session_task.await;
}

/// Validate optional sampling overrides that the inference engine does not
/// already normalize, matching the HTTP API's range checks.
fn validate_sampling_overrides(
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
) -> Result<(), String> {
    if min_p.is_some_and(|value| !value.is_finite() || !(0.0..1.0).contains(&value)) {
        return Err("min_p must be finite and in [0.0, 1.0)".to_owned());
    }
    if repetition_penalty.is_some_and(|value| !value.is_finite() || value <= 0.0) {
        return Err("repetition_penalty must be finite and > 0.0".to_owned());
    }
    Ok(())
}

async fn handle_client_frame(
    raw: &str,
    inference: &Arc<dyn InferenceService>,
    active: &mut Option<ActiveGeneration>,
    req_counter: &mut u64,
    outgoing: &mpsc::Sender<WsServerMessage>,
) {
    let parsed: Result<WsClientMessage, _> = serde_json::from_str(raw);
    match parsed {
        Err(err) => {
            let _ = outgoing
                .send(WsServerMessage::Error {
                    request_id: None,
                    message: format!("invalid WebSocket message JSON: {err}"),
                })
                .await;
        }
        Ok(WsClientMessage::Ping) => {
            let _ = outgoing.send(WsServerMessage::Pong).await;
        }
        Ok(WsClientMessage::Abort { request_id }) => {
            if let Some(prev) = active.take() {
                let id = request_id.unwrap_or(prev.request_id);
                // Dropping `prev.stream` closes its channel and halts backend compute.
                drop(prev.stream);
                let _ = outgoing
                    .send(WsServerMessage::Aborted { request_id: id })
                    .await;
            } else if let Some(id) = request_id {
                let _ = outgoing
                    .send(WsServerMessage::Aborted { request_id: id })
                    .await;
            }
        }
        Ok(WsClientMessage::Chat {
            request_id,
            messages,
            temperature,
            top_p,
            max_tokens,
            stop,
            top_k,
            min_p,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            seed,
        }) => {
            *req_counter += 1;
            let req_id = request_id.unwrap_or_else(|| format!("ws-bitos-{req_counter}"));

            if let Err(message) = validate_sampling_overrides(min_p, repetition_penalty) {
                let _ = outgoing
                    .send(WsServerMessage::Error {
                        request_id: Some(req_id),
                        message,
                    })
                    .await;
                return;
            }

            if let Some(prev) = active.take() {
                drop(prev.stream);
                let _ = outgoing
                    .send(WsServerMessage::Aborted {
                        request_id: prev.request_id,
                    })
                    .await;
            }

            let svc_msgs: Vec<ServiceChatMessage> = messages
                .into_iter()
                .map(|m| ServiceChatMessage {
                    role: m.role,
                    content: m.content,
                })
                .collect();
            let defaults = SamplingConfig::default();
            let sampling = SamplingConfig {
                temperature: temperature.unwrap_or(defaults.temperature),
                top_k: top_k.unwrap_or(defaults.top_k),
                top_p: top_p.unwrap_or(defaults.top_p),
                min_p: min_p.unwrap_or(defaults.min_p),
                repetition_penalty: repetition_penalty.unwrap_or(defaults.repetition_penalty),
                max_new_tokens: max_tokens.unwrap_or(defaults.max_new_tokens),
                frequency_penalty: frequency_penalty.unwrap_or(defaults.frequency_penalty),
                presence_penalty: presence_penalty.unwrap_or(defaults.presence_penalty),
                seed: seed.unwrap_or(defaults.seed),
                stop_sequences: stop.unwrap_or_default(),
            };

            match inference.chat_stream(&svc_msgs, &sampling) {
                Ok(stream) => {
                    *active = Some(ActiveGeneration {
                        request_id: req_id,
                        stream,
                    });
                }
                Err(err) => {
                    let _ = outgoing
                        .send(WsServerMessage::Error {
                            request_id: Some(req_id),
                            message: err.to_string(),
                        })
                        .await;
                }
            }
        }
    }
}

/// Transport-agnostic bidirectional WebSocket chat session state machine.
///
/// Concurrently polls incoming client frames and the active [`TokenStream`].
/// Receiving an `abort` frame (or closing the inbound channel) immediately drops
/// the [`TokenStream`], cancelling backend compute.
pub async fn drive_ws_session(
    inference: Arc<dyn InferenceService>,
    mut incoming: mpsc::Receiver<String>,
    outgoing: mpsc::Sender<WsServerMessage>,
) {
    let mut active: Option<ActiveGeneration> = None;
    let mut req_counter: u64 = 0;

    loop {
        tokio::select! {
            biased;

            maybe_raw = incoming.recv() => {
                let Some(raw) = maybe_raw else {
                    drop(active.take());
                    break;
                };
                handle_client_frame(&raw, &inference, &mut active, &mut req_counter, &outgoing).await;
            }

            maybe_chunk = async {
                match active.as_mut() {
                    Some(gen_state) => gen_state.stream.next().await,
                    None => std::future::pending().await,
                }
            } => {
                match maybe_chunk {
                    Some(Ok(chunk)) => {
                        let req_id = active
                            .as_ref()
                            .map_or_else(String::new, |g| g.request_id.clone());
                        if !chunk.text_delta.is_empty() {
                            let _ = outgoing.send(WsServerMessage::Delta {
                                request_id: req_id.clone(),
                                content: chunk.text_delta,
                            }).await;
                        }
                        if let Some(reason) = chunk.stop_reason {
                            active = None;
                            let _ = outgoing.send(WsServerMessage::Done {
                                request_id: req_id,
                                finish_reason: finish_reason_str(&reason).to_owned(),
                            }).await;
                        }
                    }
                    Some(Err(err)) => {
                        let req_id = active.take().map(|g| g.request_id);
                        let _ = outgoing.send(WsServerMessage::Error {
                            request_id: req_id,
                            message: err.to_string(),
                        }).await;
                    }
                    None => {
                        if let Some(done) = active.take() {
                            let _ = outgoing.send(WsServerMessage::Done {
                                request_id: done.request_id,
                                finish_reason: "stop".to_owned(),
                            }).await;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;

    use bitos_ai_infer::{GenerationOutput, InferResult, StopReason, StreamChunk};
    use bitos_ai_model::{ModelConfig, TransformerLM};
    use bitos_ai_tokenizer::{ByteLevelTokenizer, Tokenizer};

    use super::*;
    use crate::error::ApiResult;
    use crate::service::LocalInferenceService;

    /// Slow mock service used to prove that client `abort` immediately halts backend compute.
    struct CancellableMockService {
        steps_completed: Arc<AtomicUsize>,
        cancelled: Arc<AtomicBool>,
    }

    impl InferenceService for CancellableMockService {
        fn model_id(&self) -> &'static str {
            "mock-slow-stream"
        }

        fn complete(&self, _prompt: &str, _config: &SamplingConfig) -> ApiResult<GenerationOutput> {
            unreachable!()
        }

        fn chat_complete(
            &self,
            _messages: &[ServiceChatMessage],
            _config: &SamplingConfig,
        ) -> ApiResult<GenerationOutput> {
            unreachable!()
        }

        fn chat_stream(
            &self,
            _messages: &[ServiceChatMessage],
            _config: &SamplingConfig,
        ) -> ApiResult<TokenStream> {
            let (tx, rx) = mpsc::channel::<InferResult<StreamChunk>>(1);
            let steps = Arc::clone(&self.steps_completed);
            let cancelled = Arc::clone(&self.cancelled);

            tokio::spawn(async move {
                for i in 0..1_000usize {
                    let chunk = StreamChunk {
                        token_id: Some(i as u32),
                        text_delta: format!("tok{i} "),
                        stop_reason: None,
                    };
                    if tx.send(Ok(chunk)).await.is_err() {
                        cancelled.store(true, Ordering::SeqCst);
                        return;
                    }
                    steps.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            });

            Ok(TokenStream::from_receiver(rx))
        }

        fn complete_stream(
            &self,
            _prompt: &str,
            _config: &SamplingConfig,
        ) -> ApiResult<TokenStream> {
            unreachable!()
        }
    }

    type CaptureSlot = Arc<Mutex<Option<(Vec<ServiceChatMessage>, SamplingConfig)>>>;

    /// Mock service that records the messages and [`SamplingConfig`] passed to `chat_stream`.
    struct CaptureService {
        captured: CaptureSlot,
    }

    impl InferenceService for CaptureService {
        fn model_id(&self) -> &'static str {
            "mock-capture"
        }

        fn complete(&self, _prompt: &str, _config: &SamplingConfig) -> ApiResult<GenerationOutput> {
            unreachable!()
        }

        fn chat_complete(
            &self,
            _messages: &[ServiceChatMessage],
            _config: &SamplingConfig,
        ) -> ApiResult<GenerationOutput> {
            unreachable!()
        }

        fn chat_stream(
            &self,
            messages: &[ServiceChatMessage],
            config: &SamplingConfig,
        ) -> ApiResult<TokenStream> {
            *self.captured.lock().unwrap() = Some((messages.to_vec(), config.clone()));
            let (tx, rx) = mpsc::channel::<InferResult<StreamChunk>>(1);
            tokio::spawn(async move {
                let _ = tx
                    .send(Ok(StreamChunk {
                        token_id: Some(1),
                        text_delta: "ok".to_owned(),
                        stop_reason: Some(StopReason::EosToken),
                    }))
                    .await;
            });
            Ok(TokenStream::from_receiver(rx))
        }

        fn complete_stream(
            &self,
            _prompt: &str,
            _config: &SamplingConfig,
        ) -> ApiResult<TokenStream> {
            unreachable!()
        }
    }

    #[test]
    fn ws_client_message_parses_extended_sampling_fields() {
        let parsed: WsClientMessage = serde_json::from_str(
            r#"{"type":"chat","request_id":"req-ext","messages":[{"role":"user","content":"hi"}],"temperature":0.3,"top_p":0.8,"max_tokens":12,"stop":["END"],"top_k":17,"min_p":0.1,"repetition_penalty":1.2,"frequency_penalty":0.25,"presence_penalty":0.35,"seed":7}"#,
        )
        .unwrap();
        match parsed {
            WsClientMessage::Chat {
                request_id,
                messages,
                temperature,
                top_p,
                max_tokens,
                stop,
                top_k,
                min_p,
                repetition_penalty,
                frequency_penalty,
                presence_penalty,
                seed,
            } => {
                assert_eq!(request_id.as_deref(), Some("req-ext"));
                assert_eq!(messages.len(), 1);
                assert_eq!(messages[0].role, "user");
                assert_eq!(messages[0].content, "hi");
                assert!((temperature.unwrap() - 0.3).abs() < 1e-6);
                assert!((top_p.unwrap() - 0.8).abs() < 1e-6);
                assert_eq!(max_tokens, Some(12));
                assert_eq!(stop, Some(vec!["END".to_owned()]));
                assert_eq!(top_k, Some(17));
                assert!((min_p.unwrap() - 0.1).abs() < 1e-6);
                assert!((repetition_penalty.unwrap() - 1.2).abs() < 1e-6);
                assert!((frequency_penalty.unwrap() - 0.25).abs() < 1e-6);
                assert!((presence_penalty.unwrap() - 0.35).abs() < 1e-6);
                assert_eq!(seed, Some(7));
            }
            other => panic!("unexpected ws client message: {other:?}"),
        }
    }

    #[tokio::test]
    async fn ws_chat_propagates_extended_sampling_fields_and_messages() {
        let captured = Arc::new(Mutex::new(None));
        let svc: Arc<dyn InferenceService> = Arc::new(CaptureService {
            captured: Arc::clone(&captured),
        });

        let (in_tx, in_rx) = mpsc::channel(16);
        let (out_tx, mut out_rx) = mpsc::channel(32);
        let handle = tokio::spawn(drive_ws_session(svc, in_rx, out_tx));

        in_tx
            .send(
                r#"{"type":"chat","request_id":"ext-1","messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hi"}],"temperature":0.25,"top_p":0.8,"max_tokens":9,"stop":["STOP"],"top_k":13,"min_p":0.12,"repetition_penalty":1.3,"frequency_penalty":0.2,"presence_penalty":0.3,"seed":77}"#
                    .to_owned(),
            )
            .await
            .unwrap();

        let mut saw_delta = false;
        loop {
            match out_rx.recv().await.unwrap() {
                WsServerMessage::Delta {
                    request_id,
                    content,
                } => {
                    assert_eq!(request_id, "ext-1");
                    assert_eq!(content, "ok");
                    saw_delta = true;
                }
                WsServerMessage::Done {
                    request_id,
                    finish_reason,
                } => {
                    assert_eq!(request_id, "ext-1");
                    assert_eq!(finish_reason, "stop");
                    break;
                }
                other => panic!("unexpected ws message: {other:?}"),
            }
        }
        assert!(saw_delta);

        {
            let guard = captured.lock().unwrap();
            let (messages, config) = guard.as_ref().expect("chat_stream should be called");
            assert_eq!(messages.len(), 2);
            assert_eq!(messages[0].role, "system");
            assert_eq!(messages[0].content, "be brief");
            assert_eq!(messages[1].role, "user");
            assert_eq!(messages[1].content, "hi");
            assert!((config.temperature - 0.25).abs() < 1e-6);
            assert_eq!(config.top_k, 13);
            assert!((config.top_p - 0.8).abs() < 1e-6);
            assert!((config.min_p - 0.12).abs() < 1e-6);
            assert!((config.repetition_penalty - 1.3).abs() < 1e-6);
            assert!((config.frequency_penalty - 0.2).abs() < 1e-6);
            assert!((config.presence_penalty - 0.3).abs() < 1e-6);
            assert_eq!(config.max_new_tokens, 9);
            assert_eq!(config.seed, 77);
            assert_eq!(config.stop_sequences, vec!["STOP".to_owned()]);
        }

        drop(in_tx);
        handle.await.unwrap();
    }

    #[tokio::test]
    async fn ws_chat_invalid_sampling_emits_error_without_generation() {
        let captured = Arc::new(Mutex::new(None));
        let svc: Arc<dyn InferenceService> = Arc::new(CaptureService {
            captured: Arc::clone(&captured),
        });

        let (in_tx, in_rx) = mpsc::channel(16);
        let (out_tx, mut out_rx) = mpsc::channel(32);
        let handle = tokio::spawn(drive_ws_session(svc, in_rx, out_tx));

        in_tx
            .send(
                r#"{"type":"chat","request_id":"bad-min-p","messages":[{"role":"user","content":"hi"}],"min_p":1.0}"#
                    .to_owned(),
            )
            .await
            .unwrap();
        match out_rx.recv().await.unwrap() {
            WsServerMessage::Error {
                request_id,
                message,
            } => {
                assert_eq!(request_id.as_deref(), Some("bad-min-p"));
                assert!(message.contains("min_p"), "unexpected message: {message}");
            }
            other => panic!("unexpected ws message: {other:?}"),
        }

        in_tx
            .send(
                r#"{"type":"chat","request_id":"bad-rep","messages":[{"role":"user","content":"hi"}],"repetition_penalty":0.0}"#
                    .to_owned(),
            )
            .await
            .unwrap();
        match out_rx.recv().await.unwrap() {
            WsServerMessage::Error {
                request_id,
                message,
            } => {
                assert_eq!(request_id.as_deref(), Some("bad-rep"));
                assert!(
                    message.contains("repetition_penalty"),
                    "unexpected message: {message}"
                );
            }
            other => panic!("unexpected ws message: {other:?}"),
        }

        assert!(
            captured.lock().unwrap().is_none(),
            "invalid sampling must not start generation"
        );

        drop(in_tx);
        handle.await.unwrap();
    }

    #[tokio::test]
    async fn ws_chat_streams_local_multilingual_tokens_and_ping_pong() {
        let tok = Arc::new(ByteLevelTokenizer::new());
        let cfg = ModelConfig {
            vocab_size: tok.vocab_size(),
            d_model: 32,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 128,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        let model = Arc::new(TransformerLM::new(cfg, 42).unwrap());
        let svc: Arc<dyn InferenceService> =
            Arc::new(LocalInferenceService::new("bitos-ws-test", model, tok));

        let (in_tx, in_rx) = mpsc::channel(16);
        let (out_tx, mut out_rx) = mpsc::channel(32);
        let handle = tokio::spawn(drive_ws_session(svc, in_rx, out_tx));

        // 1. Ping -> Pong
        in_tx.send(r#"{"type":"ping"}"#.to_owned()).await.unwrap();
        assert_eq!(out_rx.recv().await.unwrap(), WsServerMessage::Pong);

        // 2. Multilingual chat request -> Delta(s) + Done
        in_tx
            .send(
                r#"{"type":"chat","request_id":"req-1","messages":[{"role":"user","content":"ສະບາຍດີ Hello"}],"max_tokens":4,"temperature":0.0}"#
                    .to_owned(),
            )
            .await
            .unwrap();

        let mut saw_done = false;
        let mut combined = String::new();
        while let Some(msg) = out_rx.recv().await {
            match msg {
                WsServerMessage::Delta {
                    request_id,
                    content,
                } => {
                    assert_eq!(request_id, "req-1");
                    combined.push_str(&content);
                }
                WsServerMessage::Done { request_id, .. } => {
                    assert_eq!(request_id, "req-1");
                    saw_done = true;
                    break;
                }
                other => panic!("unexpected ws message: {other:?}"),
            }
        }
        assert!(saw_done);
        assert_ne!(combined, "");

        drop(in_tx);
        handle.await.unwrap();
    }

    #[tokio::test]
    async fn ws_client_abort_immediately_cancels_backend_compute() {
        let steps_completed = Arc::new(AtomicUsize::new(0));
        let cancelled = Arc::new(AtomicBool::new(false));
        let svc: Arc<dyn InferenceService> = Arc::new(CancellableMockService {
            steps_completed: Arc::clone(&steps_completed),
            cancelled: Arc::clone(&cancelled),
        });

        let (in_tx, in_rx) = mpsc::channel(16);
        let (out_tx, mut out_rx) = mpsc::channel(32);
        let handle = tokio::spawn(drive_ws_session(svc, in_rx, out_tx));

        in_tx
            .send(
                r#"{"type":"chat","request_id":"slow-1","messages":[{"role":"user","content":"Long story"}]}"#
                    .to_owned(),
            )
            .await
            .unwrap();

        // Wait for the first streamed token to prove generation started.
        let first = out_rx.recv().await.unwrap();
        assert!(matches!(
            first,
            WsServerMessage::Delta { ref request_id, .. } if request_id == "slow-1"
        ));

        // Send abort mid-generation.
        in_tx
            .send(r#"{"type":"abort","request_id":"slow-1"}"#.to_owned())
            .await
            .unwrap();

        let mut saw_aborted = false;
        for _ in 0..8 {
            if let Some(msg) = out_rx.recv().await
                && msg
                    == (WsServerMessage::Aborted {
                        request_id: "slow-1".to_owned(),
                    })
            {
                saw_aborted = true;
                break;
            }
        }
        assert!(saw_aborted, "expected Aborted frame after client abort");

        // Give the background task a brief moment to observe the closed channel.
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(
            cancelled.load(Ordering::SeqCst),
            "backend compute task must stop immediately upon abort"
        );
        assert!(
            steps_completed.load(Ordering::SeqCst) < 10,
            "backend should have halted well before 1000 tokens"
        );

        drop(in_tx);
        handle.await.unwrap();
    }
}
