//! Distributed Inference via Pipeline Parallelism across heterogeneous nodes (T-10.4).
//!
//! Splits a [`TransformerLM`] contiguously across weighted cluster nodes
//! (matching [`crate::worker::WeightedScheduler`]) and streams intermediate
//! hidden-state activations over [`P2pTransport`] using `F32`, `F16`, or `Int8`
//! binary tensor frames.

use std::ops::Range;

use bitos_ai_core::nn::{Embedding, Linear, RmsNorm};
use bitos_ai_core::{Tensor, Var};
use bitos_ai_model::{RotaryEmbedding, TransformerBlock, TransformerLM};

use crate::error::{NetError, NetResult};
use crate::p2p::tensor_wire::{ActivationCodec, TensorFrame};
use crate::p2p::transport::P2pTransport;
use crate::worker::LayerAssignment;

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
