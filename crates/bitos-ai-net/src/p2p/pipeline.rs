//! Distributed Inference via Pipeline Parallelism across heterogeneous nodes (T-10.4).
//!
//! Splits a [`TransformerLM`] contiguously across weighted cluster nodes
//! (matching [`crate::worker::WeightedScheduler`]) and streams intermediate
//! hidden-state activations over [`P2pTransport`] using `F32`, `F16`, or `Int8`
//! binary tensor frames.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bitos_ai_core::nn::{Embedding, Linear, RmsNorm};
use bitos_ai_core::{Tensor, Var};
use bitos_ai_infer::{InferError, InferResult, InferenceModel};
use bitos_ai_model::{ModelConfig, ModelKvCache, RotaryEmbedding, TransformerBlock, TransformerLM};

use crate::error::{NetError, NetResult};
use crate::p2p::tensor_wire::{ActivationCodec, TensorFrame};
use crate::p2p::transport::P2pTransport;
use crate::worker::LayerAssignment;

/// Well-known QUIC/P2P stream id carrying remote pipeline stage RPC requests.
pub const PIPELINE_STAGE_STREAM_ID: u64 = 0x5053_5447; // "PSTG"
const PIPELINE_RPC_MAGIC: &[u8; 4] = b"BTPR";

/// Input accepted by a single [`PipelineStage`].
#[derive(Debug, Clone)]
pub enum StageInput<'a> {
    /// Entry stage input: raw token IDs of length `batch_size * seq_len`.
    Tokens {
        token_ids: &'a [usize],
        batch_size: usize,
        seq_len: usize,
    },
    /// Downstream stage input: hidden-state activation tensor `[B, T, d_model]`.
    Hidden(Tensor),
}

/// Single node's slice of a pipeline-parallel [`TransformerLM`].
#[derive(Debug, Clone)]
pub struct PipelineStage {
    pub node_id: String,
    pub layer_range: Range<usize>,
    tok_embeddings: Option<Embedding>,
    rope: RotaryEmbedding,
    layers: Vec<TransformerBlock>,
    final_norm: Option<RmsNorm>,
    lm_head: Option<Linear>,
    tied_embedding_weight: Option<Var>,
}

impl PipelineStage {
    /// Extract a contiguous [`PipelineStage`] (`layer_range`) from `model`.
    pub fn from_model(
        node_id: impl Into<String>,
        model: &TransformerLM,
        layer_range: Range<usize>,
        is_first: bool,
        is_last: bool,
    ) -> NetResult<Self> {
        let total = model.layers.len();
        if layer_range.start >= layer_range.end || layer_range.end > total {
            return Err(NetError::P2p(format!(
                "invalid pipeline layer_range {layer_range:?} for model with {total} layers"
            )));
        }

        let tok_embeddings = is_first.then(|| model.tok_embeddings.clone());
        let layers = model.layers[layer_range.clone()].to_vec();
        let (final_norm, lm_head, tied_embedding_weight) = if is_last {
            if let Some(head) = &model.lm_head {
                (Some(model.final_norm.clone()), Some(head.clone()), None)
            } else {
                (
                    Some(model.final_norm.clone()),
                    None,
                    Some(model.tok_embeddings.weight.clone()),
                )
            }
        } else {
            (None, None, None)
        };

        Ok(Self {
            node_id: node_id.into(),
            layer_range,
            tok_embeddings,
            rope: model.rope.clone(),
            layers,
            final_norm,
            lm_head,
            tied_embedding_weight,
        })
    }

    /// Execute this stage's forward pass and return either hidden states or final logits.
    pub fn forward_stage(&self, input: StageInput<'_>, pos_offset: usize) -> NetResult<Tensor> {
        let mut h = match input {
            StageInput::Tokens {
                token_ids,
                batch_size,
                seq_len,
            } => {
                let emb = self.tok_embeddings.as_ref().ok_or_else(|| {
                    NetError::P2p(format!(
                        "stage `{}` received raw tokens but is not the entry stage",
                        self.node_id
                    ))
                })?;
                emb.forward(token_ids, [batch_size, seq_len])?
            }
            StageInput::Hidden(tensor) => Var::constant(tensor),
        };

        for layer in &self.layers {
            h = layer.forward(&h, &self.rope, pos_offset, None)?;
        }

        if let Some(norm) = &self.final_norm {
            let normed = norm.forward(&h)?;
            let logits = if let Some(head) = &self.lm_head {
                head.forward(&normed)?
            } else if let Some(emb_w) = &self.tied_embedding_weight {
                let wt = emb_w.transpose(0, 1)?;
                normed.matmul(&wt)?
            } else {
                return Err(NetError::P2p(
                    "final pipeline stage missing both lm_head and tied embedding weight".into(),
                ));
            };
            Ok(logits.data().clone())
        } else {
            Ok(h.data().clone())
        }
    }
}

/// Multi-node pipeline-parallel inference coordinator streaming activations over [`P2pTransport`].
pub struct DistributedPipeline<T: P2pTransport> {
    stages: Vec<PipelineStage>,
    transport: T,
    codec: ActivationCodec,
}

impl<T: P2pTransport> DistributedPipeline<T> {
    /// Split `model` across weighted `assignments` and bind to `transport` with `codec`.
    pub fn from_assignments(
        model: &TransformerLM,
        assignments: &[LayerAssignment],
        transport: T,
        codec: ActivationCodec,
    ) -> NetResult<Self> {
        if assignments.is_empty() {
            return Err(NetError::P2p(
                "distributed pipeline requires at least one stage assignment".into(),
            ));
        }

        let n = assignments.len();
        let mut expected_start = 0usize;
        let mut stages = Vec::with_capacity(n);

        for (idx, a) in assignments.iter().enumerate() {
            if a.layers.start != expected_start {
                return Err(NetError::P2p(format!(
                    "non-contiguous pipeline assignment at stage {idx}: expected start {expected_start}, got {}",
                    a.layers.start
                )));
            }
            expected_start = a.layers.end;
            stages.push(PipelineStage::from_model(
                &a.node_id,
                model,
                a.layers.clone(),
                idx == 0,
                idx + 1 == n,
            )?);
        }

        if expected_start != model.layers.len() {
            return Err(NetError::P2p(format!(
                "pipeline covers {expected_start} layers, but model has {}",
                model.layers.len()
            )));
        }

        Ok(Self {
            stages,
            transport,
            codec,
        })
    }

    /// Borrow the underlying transport (e.g. to inspect transferred bytes).
    #[must_use]
    pub const fn transport(&self) -> &T {
        &self.transport
    }

    /// Execute a full forward pass across all pipeline stages, streaming compressed
    /// activations from stage `i` to stage `i + 1` via [`P2pTransport`].
    pub fn forward(
        &self,
        stream_id: u64,
        token_ids: &[usize],
        batch_size: usize,
        seq_len: usize,
    ) -> NetResult<Tensor> {
        let mut current = self.stages[0].forward_stage(
            StageInput::Tokens {
                token_ids,
                batch_size,
                seq_len,
            },
            0,
        )?;

        for stage_idx in 1..self.stages.len() {
            let next_node = &self.stages[stage_idx].node_id;
            let wire_frame = TensorFrame::encode(&current, self.codec)?;
            self.transport
                .send_frame(next_node, stream_id, &wire_frame)?;

            let received = self.transport.recv_frame(next_node, stream_id)?;
            let hidden = TensorFrame::decode(&received)?;
            current = self.stages[stage_idx].forward_stage(StageInput::Hidden(hidden), 0)?;
        }

        Ok(current)
    }
}

/// Build a pipeline RPC request envelope carrying origin routing metadata and payload.
fn encode_rpc_envelope(
    origin_id: &str,
    origin_addr: &str,
    reply_stream: u64,
    pos_offset: u64,
    payload: &[u8],
) -> Vec<u8> {
    let mut out =
        Vec::with_capacity(4 + 4 + origin_id.len() + 4 + origin_addr.len() + 8 + 8 + payload.len());
    out.extend_from_slice(PIPELINE_RPC_MAGIC);
    out.extend_from_slice(&(origin_id.len() as u32).to_le_bytes());
    out.extend_from_slice(origin_id.as_bytes());
    out.extend_from_slice(&(origin_addr.len() as u32).to_le_bytes());
    out.extend_from_slice(origin_addr.as_bytes());
    out.extend_from_slice(&reply_stream.to_le_bytes());
    out.extend_from_slice(&pos_offset.to_le_bytes());
    out.extend_from_slice(payload);
    out
}

struct RpcEnvelope<'a> {
    origin_id: String,
    origin_addr: String,
    reply_stream: u64,
    pos_offset: u64,
    payload: &'a [u8],
}

fn decode_rpc_envelope(bytes: &[u8]) -> NetResult<RpcEnvelope<'_>> {
    if bytes.len() < 4 || &bytes[..4] != PIPELINE_RPC_MAGIC {
        return Err(NetError::P2p("invalid pipeline RPC envelope magic".into()));
    }
    let mut pos = 4usize;
    let read_u32 = |pos: &mut usize| -> NetResult<u32> {
        let end = pos
            .checked_add(4)
            .ok_or_else(|| NetError::P2p("pipeline RPC offset overflow".into()))?;
        let raw = bytes
            .get(*pos..end)
            .ok_or_else(|| NetError::P2p("truncated pipeline RPC envelope".into()))?;
        *pos = end;
        Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
    };
    let read_u64 = |pos: &mut usize| -> NetResult<u64> {
        let end = pos
            .checked_add(8)
            .ok_or_else(|| NetError::P2p("pipeline RPC offset overflow".into()))?;
        let raw = bytes
            .get(*pos..end)
            .ok_or_else(|| NetError::P2p("truncated pipeline RPC envelope".into()))?;
        *pos = end;
        let mut arr = [0u8; 8];
        arr.copy_from_slice(raw);
        Ok(u64::from_le_bytes(arr))
    };
    let read_str = |pos: &mut usize| -> NetResult<String> {
        let len = read_u32(pos)? as usize;
        let end = pos
            .checked_add(len)
            .ok_or_else(|| NetError::P2p("pipeline RPC string overflow".into()))?;
        let raw = bytes
            .get(*pos..end)
            .ok_or_else(|| NetError::P2p("truncated pipeline RPC envelope".into()))?;
        *pos = end;
        std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|err| NetError::P2p(format!("invalid UTF-8 in pipeline RPC envelope: {err}")))
    };
    let origin_id = read_str(&mut pos)?;
    let origin_addr = read_str(&mut pos)?;
    let reply_stream = read_u64(&mut pos)?;
    let pos_offset = read_u64(&mut pos)?;
    Ok(RpcEnvelope {
        origin_id,
        origin_addr,
        reply_stream,
        pos_offset,
        payload: &bytes[pos..],
    })
}

/// Blocking server loop: receive one remote stage request, run `stage`, and send the reply.
///
/// Returns `Ok(())` after serving one request. Transport timeouts propagate as errors so
/// callers can choose to continue polling.
pub fn serve_pipeline_stage_once<P: P2pTransport>(
    transport: &P,
    local_id: &str,
    stage: &PipelineStage,
    codec: ActivationCodec,
) -> NetResult<()> {
    let request = transport.recv_frame(local_id, PIPELINE_STAGE_STREAM_ID)?;
    let envelope = decode_rpc_envelope(&request)?;
    transport.register_peer_addr(&envelope.origin_id, &envelope.origin_addr)?;
    let hidden = TensorFrame::decode(envelope.payload)?;
    let output = stage.forward_stage(StageInput::Hidden(hidden), envelope.pos_offset as usize)?;
    let response = TensorFrame::encode(&output, codec)?;
    transport.send_frame(&envelope.origin_id, envelope.reply_stream, &response)
}

/// Coordinator-side pipeline executing stage 0 locally and remote stages over RPC.
pub struct RemotePipeline<P: P2pTransport> {
    local_id: String,
    local_addr: String,
    local_stage: PipelineStage,
    remote_stages: Vec<(String, Range<usize>)>,
    transport: Arc<P>,
    codec: ActivationCodec,
    total_layers: usize,
    next_stream: AtomicU64,
}

impl<P: P2pTransport> RemotePipeline<P> {
    /// Create a remote pipeline with stage 0 executed locally and remaining layers on peers.
    pub fn new(
        local_id: impl Into<String>,
        local_addr: impl Into<String>,
        local_stage: PipelineStage,
        remote_stages: Vec<(String, Range<usize>)>,
        transport: Arc<P>,
        codec: ActivationCodec,
        total_layers: usize,
    ) -> NetResult<Self> {
        if local_stage.layer_range.start != 0 {
            return Err(NetError::P2p(format!(
                "local pipeline stage must start at layer 0, got {:?}",
                local_stage.layer_range
            )));
        }
        let mut expected = local_stage.layer_range.end;
        if expected > total_layers {
            return Err(NetError::P2p(format!(
                "local pipeline range {:?} exceeds {total_layers} layers",
                local_stage.layer_range
            )));
        }
        for (node, range) in &remote_stages {
            if range.start != expected || range.end <= range.start || range.end > total_layers {
                return Err(NetError::P2p(format!(
                    "non-contiguous remote pipeline stage `{node}` range {range:?}, expected start {expected}"
                )));
            }
            expected = range.end;
        }
        if expected != total_layers {
            return Err(NetError::P2p(format!(
                "remote pipeline covers {expected} layers, model has {total_layers}"
            )));
        }
        Ok(Self {
            local_id: local_id.into(),
            local_addr: local_addr.into(),
            local_stage,
            remote_stages,
            transport,
            codec,
            total_layers,
            next_stream: AtomicU64::new(1),
        })
    }

    /// Validate that the configured stages cover every model layer exactly once.
    #[must_use]
    pub const fn total_layers(&self) -> usize {
        self.total_layers
    }

    /// Run a full forward pass across the local stage and remote peers.
    pub fn forward_tokens(
        &self,
        token_ids: &[usize],
        batch_size: usize,
        seq_len: usize,
        pos_offset: usize,
    ) -> NetResult<Tensor> {
        let mut current = self.local_stage.forward_stage(
            StageInput::Tokens {
                token_ids,
                batch_size,
                seq_len,
            },
            pos_offset,
        )?;
        for (node, _) in &self.remote_stages {
            let stream_id = self.next_stream.fetch_add(1, Ordering::Relaxed);
            let payload = TensorFrame::encode(&current, self.codec)?;
            let envelope = encode_rpc_envelope(
                &self.local_id,
                &self.local_addr,
                stream_id,
                pos_offset as u64,
                &payload,
            );
            self.transport
                .send_frame(node, PIPELINE_STAGE_STREAM_ID, &envelope)?;
            let response = self.transport.recv_frame(&self.local_id, stream_id)?;
            current = TensorFrame::decode(&response)?;
        }
        Ok(current)
    }
}

/// [`InferenceModel`] adapter that recomputes full history through a [`RemotePipeline`]
/// and returns logits for the newly supplied tokens.
pub struct RemotePipelineModel<P: P2pTransport> {
    config: ModelConfig,
    pipeline: RemotePipeline<P>,
}

impl<P: P2pTransport> RemotePipelineModel<P> {
    /// Wrap a [`RemotePipeline`] with the architecture config needed by inference engines.
    #[must_use]
    pub const fn new(config: ModelConfig, pipeline: RemotePipeline<P>) -> Self {
        Self { config, pipeline }
    }
}

impl<P: P2pTransport> InferenceModel for RemotePipelineModel<P> {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn forward_logits(
        &self,
        token_ids: &[usize],
        batch_size: usize,
        seq_len: usize,
        cache: &mut ModelKvCache,
    ) -> InferResult<Tensor> {
        if batch_size != 1 || token_ids.len() != seq_len {
            return Err(InferError::InvalidPrompt(
                "distributed pipeline model supports batch_size = 1".into(),
            ));
        }
        cache.record_history(token_ids);
        let history = cache.history().to_vec();
        let logits = self
            .pipeline
            .forward_tokens(&history, 1, history.len(), 0)
            .map_err(|err| InferError::Distributed(err.to_string()))?;
        let vocab = self.config.vocab_size;
        let history_len = history.len();
        if logits.dims() != [1, history_len, vocab] {
            return Err(InferError::Distributed(format!(
                "pipeline returned logits shape {:?}, expected [1, {history_len}, {vocab}]",
                logits.dims()
            )));
        }
        if seq_len == history_len {
            Ok(logits)
        } else if seq_len == 1 {
            logits
                .narrow(1, history_len - 1, 1)
                .and_then(|t| t.contiguous())
                .map_err(InferError::from)
        } else {
            let start = history_len - seq_len;
            logits
                .narrow(1, start, seq_len)
                .and_then(|t| t.contiguous())
                .map_err(InferError::from)
        }
    }
}
