//! Bidirectional WebSocket chat endpoint (`/ws/chat`) with mid-generation abort (T-08.2).
//!
//! Dropping the active [`TokenStream`] immediately closes its bounded channel and
//! halts the background `spawn_blocking` decode loop on the very next token.

use std::sync::Arc;

use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::IntoResponse;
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
pub async fn ws_chat_handler(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_axum_socket(socket, state.inference))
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
            seed,
        }) => {
            if let Some(prev) = active.take() {
                drop(prev.stream);
                let _ = outgoing
                    .send(WsServerMessage::Aborted {
                        request_id: prev.request_id,
                    })
                    .await;
            }

            *req_counter += 1;
            let req_id = request_id.unwrap_or_else(|| format!("ws-bitos-{req_counter}"));
            let svc_msgs: Vec<ServiceChatMessage> = messages
                .into_iter()
                .map(|m| ServiceChatMessage {
                    role: m.role,
                    content: m.content,
                })
                .collect();
            let sampling = SamplingConfig {
                temperature: temperature.unwrap_or(0.7),
                top_p: top_p.unwrap_or(0.9),
                max_new_tokens: max_tokens.unwrap_or(256),
                stop_sequences: stop.unwrap_or_default(),
                seed: seed.unwrap_or(42),
                ..SamplingConfig::default()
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
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;

    use bitos_ai_infer::{GenerationOutput, InferResult, StreamChunk};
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
            max_seq_len: 64,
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
