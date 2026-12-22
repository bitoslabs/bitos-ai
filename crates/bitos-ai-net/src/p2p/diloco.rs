//! DiLoCo (Distributed Low-Communication) Training over P2P, Blossom, and Nostr (T-10.5).
//!
//! Each worker runs `H` local AdamW steps on its own data shard without network traffic,
//! computes a compressed pseudo-gradient `theta_start - theta_local`, and synchronizes it
//! to the coordinator. The coordinator averages pseudo-gradients and applies an outer
//! Nesterov momentum update to the shared global weights.

#[cfg(feature = "nostr")]
use std::collections::BTreeSet;

use bitos_ai_core::nn::CrossEntropyLoss;
use bitos_ai_core::{Tensor, Var};
use bitos_ai_model::TransformerLM;
use bitos_ai_train::{AdamW, AdamWConfig};

use crate::error::{NetError, NetResult};
use crate::p2p::tensor_wire::{ActivationCodec, TensorFrame};
use crate::p2p::transport::P2pTransport;

const GRAD_MAGIC: [u8; 4] = *b"BTDG";
const GRAD_VERSION: u8 = 1;

/// Deterministic SplitMix64 PRNG used for reproducible local data sampling.
struct DetRng {
    state: u64,
}

impl DetRng {
    const fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01B3);
    }
    hash
}

/// Configuration for DiLoCo inner/outer training loops and pseudo-gradient compression.
#[derive(Debug, Clone)]
pub struct DilocoConfig {
    /// Number of local AdamW steps `H` per communication round.
    pub inner_steps: usize,
    /// Sequence length of local training micro-batches.
    pub seq_len: usize,
    /// Number of sequences per local micro-batch.
    pub batch_size: usize,
    /// Optimizer configuration for the local inner loop (AdamW state is reset every round).
    pub inner_adamw: AdamWConfig,
    /// Outer pseudo-gradient learning rate applied by the coordinator.
    pub outer_lr: f32,
    /// Outer Nesterov momentum coefficient (`beta` in `[0, 1)`).
    pub outer_momentum: f32,
    /// Apply Nesterov lookahead (`g + beta * m`) instead of plain momentum (`m`).
    pub outer_nesterov: bool,
    /// Compression codec for pseudo-gradient synchronization.
    pub codec: ActivationCodec,
}

impl Default for DilocoConfig {
    fn default() -> Self {
        Self {
            inner_steps: 10,
            seq_len: 8,
            batch_size: 1,
            inner_adamw: AdamWConfig {
                lr: 1e-3,
                weight_decay: 0.0,
                ..AdamWConfig::default()
            },
            outer_lr: 0.7,
            outer_momentum: 0.9,
            outer_nesterov: true,
            codec: ActivationCodec::F16,
        }
    }
}

impl DilocoConfig {
    /// Validate DiLoCo hyperparameters.
    pub fn validate(&self) -> NetResult<()> {
        if self.inner_steps == 0 {
            return Err(NetError::Diloco(
                "inner_steps must be > 0 for DiLoCo rounds".into(),
            ));
        }
        if self.seq_len == 0 || self.batch_size == 0 {
            return Err(NetError::Diloco(
                "seq_len and batch_size must be > 0".into(),
            ));
        }
        if !self.outer_lr.is_finite() || self.outer_lr <= 0.0 {
            return Err(NetError::Diloco(format!(
                "outer_lr must be finite and > 0, got {}",
                self.outer_lr
            )));
        }
        if !self.outer_momentum.is_finite() || !(0.0..1.0).contains(&self.outer_momentum) {
            return Err(NetError::Diloco(format!(
                "outer_momentum must be in [0, 1), got {}",
                self.outer_momentum
            )));
        }
        self.inner_adamw
            .validate()
            .map_err(|err| NetError::Diloco(format!("invalid inner AdamW config: {err}")))?;
        Ok(())
    }
}

/// Compressed worker pseudo-gradient `theta_start - theta_local` for one DiLoCo round.
#[derive(Debug, Clone, PartialEq)]
pub struct PseudoGradient {
    /// Zero-based DiLoCo round index this pseudo-gradient belongs to.
    pub round: u64,
    /// Stable identifier of the producing worker node.
    pub worker_id: String,
    /// Parameter shapes in canonical [`TransformerLM::parameters`] order.
    pub shapes: Vec<Vec<usize>>,
    /// Flattened pseudo-gradient values matching `shapes`.
    pub values: Vec<f32>,
}

struct WireCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> WireCursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_slice(&mut self, len: usize) -> NetResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| NetError::Diloco("pseudo-gradient cursor overflow".into()))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| NetError::Diloco("truncated pseudo-gradient wire frame".into()))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> NetResult<u8> {
        let slice = self.read_slice(1)?;
        slice
            .first()
            .copied()
            .ok_or_else(|| NetError::Diloco("missing byte in pseudo-gradient frame".into()))
    }

    fn read_u16(&mut self) -> NetResult<u16> {
        let slice: [u8; 2] = self
            .read_slice(2)?
            .try_into()
            .map_err(|_| NetError::Diloco("invalid u16 in pseudo-gradient frame".into()))?;
        Ok(u16::from_le_bytes(slice))
    }

    fn read_u32(&mut self) -> NetResult<u32> {
        let slice: [u8; 4] = self
            .read_slice(4)?
            .try_into()
            .map_err(|_| NetError::Diloco("invalid u32 in pseudo-gradient frame".into()))?;
        Ok(u32::from_le_bytes(slice))
    }

    fn read_u64(&mut self) -> NetResult<u64> {
        let slice: [u8; 8] = self
            .read_slice(8)?
            .try_into()
            .map_err(|_| NetError::Diloco("invalid u64 in pseudo-gradient frame".into()))?;
        Ok(u64::from_le_bytes(slice))
    }

    fn read_string(&mut self) -> NetResult<String> {
        let len = usize::from(self.read_u16()?);
        let bytes = self.read_slice(len)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|err| NetError::Diloco(format!("invalid UTF-8 string in frame: {err}")))
    }

    const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }
}

impl PseudoGradient {
    /// Total scalar element count implied by `shapes`.
    pub fn total_numel(&self) -> NetResult<usize> {
        let mut total = 0usize;
        for shape in &self.shapes {
            let mut numel = 1usize;
            for &d in shape {
                numel = numel
                    .checked_mul(d)
                    .ok_or_else(|| NetError::Diloco("pseudo-gradient shape overflow".into()))?;
            }
            total = total
                .checked_add(numel)
                .ok_or_else(|| NetError::Diloco("pseudo-gradient total size overflow".into()))?;
        }
        Ok(total)
    }

    /// L2 norm of the flattened pseudo-gradient.
    #[must_use]
    pub fn l2_norm(&self) -> f32 {
        self.values
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt() as f32
    }

    /// Encode the pseudo-gradient into a compact, checksummed binary wire frame using `codec`.
    pub fn encode(&self, codec: ActivationCodec) -> NetResult<Vec<u8>> {
        let total = self.total_numel()?;
        if total != self.values.len() {
            return Err(NetError::Diloco(format!(
                "pseudo-gradient length mismatch: shapes imply {total}, values={}",
                self.values.len()
            )));
        }
        if self.shapes.is_empty() || self.values.is_empty() {
            return Err(NetError::Diloco("pseudo-gradient cannot be empty".into()));
        }
        if self.values.iter().any(|v| !v.is_finite()) {
            return Err(NetError::Diloco(
                "pseudo-gradient contains non-finite values".into(),
            ));
        }
        let worker_bytes = self.worker_id.as_bytes();
        let worker_len = u16::try_from(worker_bytes.len())
            .map_err(|_| NetError::Diloco("worker_id exceeds u16 length limit".into()))?;
        let shape_count = u16::try_from(self.shapes.len())
            .map_err(|_| NetError::Diloco("too many parameter shapes in pseudo-gradient".into()))?;

        let values_tensor = Tensor::from_slice(&self.values, [self.values.len()])?;
        let frame = TensorFrame::encode(&values_tensor, codec)?;
        let frame_len = u32::try_from(frame.len())
            .map_err(|_| NetError::Diloco("compressed pseudo-gradient frame exceeds u32".into()))?;

        let mut out = Vec::with_capacity(frame.len() + 64);
        out.extend_from_slice(&GRAD_MAGIC);
        out.push(GRAD_VERSION);
        out.extend_from_slice(&self.round.to_le_bytes());
        out.extend_from_slice(&worker_len.to_le_bytes());
        out.extend_from_slice(worker_bytes);
        out.extend_from_slice(&shape_count.to_le_bytes());
        for shape in &self.shapes {
            let ndim = u16::try_from(shape.len())
                .map_err(|_| NetError::Diloco("parameter rank exceeds u16".into()))?;
            out.extend_from_slice(&ndim.to_le_bytes());
            for &dim in shape {
                let dim_u32 = u32::try_from(dim)
                    .map_err(|_| NetError::Diloco("parameter dim exceeds u32".into()))?;
                out.extend_from_slice(&dim_u32.to_le_bytes());
            }
        }
        out.extend_from_slice(&frame_len.to_le_bytes());
        out.extend_from_slice(&frame);
        Ok(out)
    }

    /// Decode and validate a compressed pseudo-gradient wire frame.
    pub fn decode(bytes: &[u8]) -> NetResult<Self> {
        let mut cursor = WireCursor::new(bytes);
        let magic = cursor.read_slice(4)?;
        if magic != GRAD_MAGIC {
            return Err(NetError::Diloco(
                "invalid pseudo-gradient frame magic".into(),
            ));
        }
        let version = cursor.read_u8()?;
        if version != GRAD_VERSION {
            return Err(NetError::Diloco(format!(
                "unsupported pseudo-gradient frame version {version}"
            )));
        }
        let round = cursor.read_u64()?;
        let worker_id = cursor.read_string()?;
        let shape_count = usize::from(cursor.read_u16()?);
        if shape_count == 0 {
            return Err(NetError::Diloco(
                "pseudo-gradient frame has no shapes".into(),
            ));
        }
        let mut shapes = Vec::with_capacity(shape_count);
        for _ in 0..shape_count {
            let ndim = usize::from(cursor.read_u16()?);
            let mut shape = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                shape.push(cursor.read_u32()? as usize);
            }
            shapes.push(shape);
        }
        let frame_len = cursor.read_u32()? as usize;
        let frame_bytes = cursor.read_slice(frame_len)?;
        if cursor.remaining() != 0 {
            return Err(NetError::Diloco(format!(
                "pseudo-gradient frame has {} trailing bytes",
                cursor.remaining()
            )));
        }

        let values_tensor = TensorFrame::decode(frame_bytes)?;
        let values = values_tensor.to_vec_f32()?;
        let grad = Self {
            round,
            worker_id,
            shapes,
            values,
        };
        let total = grad.total_numel()?;
        if total != grad.values.len() {
            return Err(NetError::Diloco(format!(
                "decoded pseudo-gradient length mismatch: shapes imply {total}, values={}",
                grad.values.len()
            )));
        }
        Ok(grad)
    }
}

/// Result of a worker's local DiLoCo inner loop.
#[derive(Debug, Clone)]
pub struct LocalRoundOutcome {
    /// Compressed-ready pseudo-gradient relative to the round's starting weights.
    pub pseudo_gradient: PseudoGradient,
    /// Local training losses for each inner AdamW step.
    pub losses: Vec<f32>,
    /// Last local training loss.
    pub final_loss: f32,
}

/// Flatten all model parameters into canonical shapes and contiguous values.
fn flatten_model_parameters(model: &TransformerLM) -> NetResult<(Vec<Vec<usize>>, Vec<f32>)> {
    let params = model.parameters();
    let mut shapes = Vec::with_capacity(params.len());
    let mut values = Vec::new();
    for p in &params {
        shapes.push(p.dims().to_vec());
        values.extend(p.data().to_vec_f32()?);
    }
    Ok((shapes, values))
}

/// Replace all model parameters from flattened `values` matching `shapes` in order.
fn apply_flattened_parameters(
    model: &mut TransformerLM,
    shapes: &[Vec<usize>],
    values: &[f32],
) -> NetResult<()> {
    let mut params_mut = model.parameters_mut();
    if params_mut.len() != shapes.len() {
        return Err(NetError::Diloco(format!(
            "parameter count mismatch: model={}, flattened={}",
            params_mut.len(),
            shapes.len()
        )));
    }
    let mut cursor = 0usize;
    for (idx, param) in params_mut.iter_mut().enumerate() {
        let shape = shapes.get(idx).ok_or_else(|| {
            NetError::Diloco(format!("missing flattened shape for parameter {idx}"))
        })?;
        if param.dims() != shape.as_slice() {
            return Err(NetError::Diloco(format!(
                "parameter {idx} shape mismatch: model={:?}, flattened={shape:?}",
                param.dims()
            )));
        }
        let n = param.data().numel();
        let end = cursor
            .checked_add(n)
            .ok_or_else(|| NetError::Diloco("flattened parameter cursor overflow".into()))?;
        let chunk = values.get(cursor..end).ok_or_else(|| {
            NetError::Diloco(format!(
                "flattened values truncated at parameter {idx}: need {end}, have {}",
                values.len()
            ))
        })?;
        if chunk.iter().any(|v| !v.is_finite()) {
            return Err(NetError::Diloco(format!(
                "parameter {idx} received non-finite values"
            )));
        }
        let tensor = Tensor::from_slice(chunk, shape.clone())?;
        **param = Var::param(tensor);
        cursor = end;
    }
    if cursor != values.len() {
        return Err(NetError::Diloco(format!(
            "flattened values have {} trailing elements",
            values.len() - cursor
        )));
    }
    Ok(())
}

fn sample_micro_batch(
    tokens: &[usize],
    seq_len: usize,
    batch_size: usize,
    rng: &mut DetRng,
) -> NetResult<(Vec<usize>, Vec<usize>)> {
    if tokens.len() <= seq_len {
        return Err(NetError::Diloco(format!(
            "local token stream length ({}) must exceed seq_len ({seq_len})",
            tokens.len()
        )));
    }
    let max_start = tokens.len() - seq_len;
    let total = batch_size
        .checked_mul(seq_len)
        .ok_or_else(|| NetError::Diloco("micro-batch size overflow".into()))?;
    let mut inputs = Vec::with_capacity(total);
    let mut targets = Vec::with_capacity(total);
    for _ in 0..batch_size {
        let start = (rng.next_u64() as usize) % max_start;
        let input_end = start + seq_len;
        let target_end = start + seq_len + 1;
        let input_slice = tokens.get(start..input_end).ok_or_else(|| {
            NetError::Diloco("local micro-batch input slice out of bounds".into())
        })?;
        let target_slice = tokens.get(start + 1..target_end).ok_or_else(|| {
            NetError::Diloco("local micro-batch target slice out of bounds".into())
        })?;
        inputs.extend_from_slice(input_slice);
        targets.extend_from_slice(target_slice);
    }
    Ok((inputs, targets))
}

/// Run `config.inner_steps` local AdamW steps on `model` without any network communication.
///
/// The model is updated in place to `theta_local`, and the returned [`PseudoGradient`]
/// captures `theta_start - theta_local` in canonical parameter order. The inner AdamW
/// optimizer state is intentionally reset at the start of every DiLoCo round.
pub fn run_local_diloco_steps(
    model: &mut TransformerLM,
    train_tokens: &[usize],
    config: &DilocoConfig,
    round: u64,
    worker_id: &str,
    seed: u64,
) -> NetResult<LocalRoundOutcome> {
    config.validate()?;
    if train_tokens.len() <= config.seq_len {
        return Err(NetError::Diloco(format!(
            "local token stream length ({}) must exceed seq_len ({})",
            train_tokens.len(),
            config.seq_len
        )));
    }
    if config.seq_len > model.config().max_seq_len {
        return Err(NetError::Diloco(format!(
            "seq_len {} exceeds model max_seq_len {}",
            config.seq_len,
            model.config().max_seq_len
        )));
    }

    let (shapes, start_values) = flatten_model_parameters(model)?;
    let param_numels: Vec<usize> = model
        .parameters()
        .iter()
        .map(|p| p.data().numel())
        .collect();
    let mut optimizer = AdamW::new(config.inner_adamw, &param_numels)?;
    let loss_fn = CrossEntropyLoss::new();
    let vocab = model.config().vocab_size;
    let worker_hash = fnv1a_64(worker_id.as_bytes());

    let mut losses = Vec::with_capacity(config.inner_steps);
    for step in 0..config.inner_steps {
        let step_seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ worker_hash
            ^ round.wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (step as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        let mut rng = DetRng::new(step_seed);
        let (inputs, targets) =
            sample_micro_batch(train_tokens, config.seq_len, config.batch_size, &mut rng)?;

        let logits = model.forward(&inputs, config.batch_size, config.seq_len)?;
        let flat = logits.reshape([config.batch_size * config.seq_len, vocab])?;
        let loss = loss_fn.forward(&flat, &targets)?;
        let loss_val = loss.data().sum_all()?;
        if !loss_val.is_finite() {
            return Err(NetError::Diloco(format!(
                "non-finite local loss {loss_val} on worker `{worker_id}` round {round} step {step}"
            )));
        }

        let store = loss.backward()?;
        let params = model.parameters();
        let mut grads = Vec::with_capacity(params.len());
        for p in &params {
            match store.get(p) {
                Some(g) => grads.push(g.clone()),
                None => {
                    grads.push(Tensor::zeros(
                        p.shape().clone(),
                        p.data().dtype(),
                        p.data().device(),
                    )?);
                }
            }
        }

        let lr = config.inner_adamw.lr;
        let mut params_mut = model.parameters_mut();
        let _grad_norm = optimizer.step_with_lr(&mut params_mut, &grads, lr)?;
        losses.push(loss_val);
    }

    let (after_shapes, after_values) = flatten_model_parameters(model)?;
    if after_shapes != shapes {
        return Err(NetError::Diloco(
            "model parameter shapes changed during local DiLoCo steps".into(),
        ));
    }
    let delta: Vec<f32> = start_values
        .iter()
        .zip(&after_values)
        .map(|(&start, &after)| start - after)
        .collect();
    if delta.iter().any(|v| !v.is_finite()) {
        return Err(NetError::Diloco(
            "non-finite pseudo-gradient produced during local training".into(),
        ));
    }
    let final_loss = losses.last().copied().unwrap_or(0.0);
    Ok(LocalRoundOutcome {
        pseudo_gradient: PseudoGradient {
            round,
            worker_id: worker_id.to_owned(),
            shapes,
            values: delta,
        },
        losses,
        final_loss,
    })
}

/// Summary statistics returned by [`DilocoCoordinator::apply_round`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoundOutcome {
    /// Round index that was just aggregated.
    pub round: u64,
    /// Number of worker pseudo-gradients averaged.
    pub workers: usize,
    /// L2 norm of the averaged pseudo-gradient.
    pub mean_pseudo_grad_norm: f32,
    /// L2 norm of the scaled outer update `outer_lr * update`.
    pub outer_update_norm: f32,
    /// L2 norm of the outer momentum buffer after the step.
    pub momentum_norm: f32,
}

fn l2_norm(values: &[f32]) -> f32 {
    values
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt() as f32
}

/// DiLoCo outer coordinator maintaining global parameters, round counter, and Nesterov momentum.
#[derive(Debug, Clone)]
pub struct DilocoCoordinator {
    config: DilocoConfig,
    round: u64,
    param_shapes: Vec<Vec<usize>>,
    momentum: Vec<f32>,
}

impl DilocoCoordinator {
    /// Create a coordinator for parameters described by `param_shapes`.
    pub fn new(config: DilocoConfig, param_shapes: Vec<Vec<usize>>) -> NetResult<Self> {
        config.validate()?;
        if param_shapes.is_empty() {
            return Err(NetError::Diloco(
                "coordinator requires at least one parameter shape".into(),
            ));
        }
        let mut total = 0usize;
        for shape in &param_shapes {
            if shape.is_empty() || shape.contains(&0) {
                return Err(NetError::Diloco(format!(
                    "invalid parameter shape {shape:?} for coordinator"
                )));
            }
            let mut numel = 1usize;
            for &d in shape {
                numel = numel
                    .checked_mul(d)
                    .ok_or_else(|| NetError::Diloco("parameter shape overflow".into()))?;
            }
            total = total
                .checked_add(numel)
                .ok_or_else(|| NetError::Diloco("total parameter count overflow".into()))?;
        }
        Ok(Self {
            config,
            round: 0,
            param_shapes,
            momentum: vec![0.0; total],
        })
    }

    /// Create a coordinator whose parameter layout matches `model`.
    pub fn from_model(config: DilocoConfig, model: &TransformerLM) -> NetResult<Self> {
        let (shapes, _) = flatten_model_parameters(model)?;
        Self::new(config, shapes)
    }

    /// Next DiLoCo round index expected by this coordinator.
    #[must_use]
    pub const fn round(&self) -> u64 {
        self.round
    }

    /// Borrow the coordinator configuration.
    #[must_use]
    pub const fn config(&self) -> &DilocoConfig {
        &self.config
    }

    /// Borrow the current outer momentum buffer.
    #[must_use]
    pub fn momentum_buffer(&self) -> &[f32] {
        &self.momentum
    }

    /// Average worker pseudo-gradients and apply one outer Nesterov momentum update to `model`.
    ///
    /// Update equations (with `g_t` the mean pseudo-gradient `theta_start - theta_local`):
    /// - `m_t = beta * m_{t-1} + g_t`
    /// - `u_t = g_t + beta * m_t` when `outer_nesterov` else `m_t`
    /// - `theta_{t+1} = theta_start - outer_lr * u_t`
    pub fn apply_round(
        &mut self,
        model: &mut TransformerLM,
        updates: &[PseudoGradient],
    ) -> NetResult<RoundOutcome> {
        self.config.validate()?;
        if updates.is_empty() {
            return Err(NetError::Diloco(
                "coordinator requires at least one worker pseudo-gradient".into(),
            ));
        }

        let (model_shapes, model_values) = flatten_model_parameters(model)?;
        if model_shapes != self.param_shapes {
            return Err(NetError::Diloco(
                "model parameter layout does not match coordinator".into(),
            ));
        }
        let total = self.momentum.len();
        if model_values.len() != total {
            return Err(NetError::Diloco(format!(
                "coordinator expected {total} parameters, model has {}",
                model_values.len()
            )));
        }

        for update in updates {
            if update.round != self.round {
                return Err(NetError::Diloco(format!(
                    "stale pseudo-gradient from `{}`: expected round {}, got {}",
                    update.worker_id, self.round, update.round
                )));
            }
            if update.shapes != self.param_shapes {
                return Err(NetError::Diloco(format!(
                    "pseudo-gradient from `{}` has incompatible parameter shapes",
                    update.worker_id
                )));
            }
            if update.values.len() != total {
                return Err(NetError::Diloco(format!(
                    "pseudo-gradient from `{}` has {} values, expected {total}",
                    update.worker_id,
                    update.values.len()
                )));
            }
            if update.values.iter().any(|v| !v.is_finite()) {
                return Err(NetError::Diloco(format!(
                    "pseudo-gradient from `{}` contains non-finite values",
                    update.worker_id
                )));
            }
        }

        let inv_workers = 1.0 / (updates.len() as f64);
        let mut mean_grad = vec![0.0f64; total];
        for update in updates {
            for (acc, &v) in mean_grad.iter_mut().zip(&update.values) {
                *acc += f64::from(v);
            }
        }
        for acc in &mut mean_grad {
            *acc *= inv_workers;
        }

        let beta = f64::from(self.config.outer_momentum);
        let outer_lr = f64::from(self.config.outer_lr);
        let mut scaled_update = vec![0.0f32; total];
        for i in 0..total {
            let g = mean_grad[i];
            let prev = f64::from(self.momentum[i]);
            let m = beta * prev + g;
            self.momentum[i] = m as f32;
            let u = if self.config.outer_nesterov {
                g + beta * m
            } else {
                m
            };
            scaled_update[i] = (outer_lr * u) as f32;
        }
        if scaled_update.iter().any(|v| !v.is_finite()) {
            return Err(NetError::Diloco(
                "outer Nesterov update produced non-finite values".into(),
            ));
        }

        let new_values: Vec<f32> = model_values
            .iter()
            .zip(&scaled_update)
            .map(|(&theta, &delta)| theta - delta)
            .collect();
        apply_flattened_parameters(model, &self.param_shapes, &new_values)?;

        let mean_grad_f32: Vec<f32> = mean_grad.iter().map(|&v| v as f32).collect();
        let outcome = RoundOutcome {
            round: self.round,
            workers: updates.len(),
            mean_pseudo_grad_norm: l2_norm(&mean_grad_f32),
            outer_update_norm: l2_norm(&scaled_update),
            momentum_norm: l2_norm(&self.momentum),
        };
        self.round = self.round.wrapping_add(1);
        Ok(outcome)
    }
}

/// P2P pseudo-gradient synchronization channel over any [`P2pTransport`] (QUIC data plane).
pub struct P2pGradientSync<T: P2pTransport> {
    transport: T,
}

impl<T: P2pTransport> P2pGradientSync<T> {
    /// Wrap `transport` as a pseudo-gradient sync channel.
    pub const fn new(transport: T) -> Self {
        Self { transport }
    }

    /// Encode and send a compressed pseudo-gradient to `coordinator_id` on `stream_id`.
    ///
    /// Returns the number of compressed wire bytes transmitted.
    pub fn send_gradient(
        &self,
        coordinator_id: &str,
        stream_id: u64,
        grad: &PseudoGradient,
        codec: ActivationCodec,
    ) -> NetResult<usize> {
        let bytes = grad.encode(codec)?;
        self.transport
            .send_frame(coordinator_id, stream_id, &bytes)?;
        Ok(bytes.len())
    }

    /// Receive and decode a compressed pseudo-gradient for `local_id` on `stream_id`.
    pub fn recv_gradient(&self, local_id: &str, stream_id: u64) -> NetResult<PseudoGradient> {
        let bytes = self.transport.recv_frame(local_id, stream_id)?;
        PseudoGradient::decode(&bytes)
    }
}

/// Nostr event kind announcing a Blossom-hosted DiLoCo pseudo-gradient blob.
#[cfg(feature = "nostr")]
pub const KIND_DILOCO_PSEUDO_GRAD: u16 = 20_060;

/// Receipt returned after publishing a pseudo-gradient blob to Blossom + Nostr.
#[cfg(feature = "nostr")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PseudoGradientAnnouncement {
    pub event_id: String,
    pub round: u64,
    pub worker_id: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub codec: ActivationCodec,
}

/// Blossom + Nostr synchronization client for DiLoCo pseudo-gradients.
#[cfg(feature = "nostr")]
pub struct DilocoSyncClient<R: RelayTransport, B: BlossomTransport> {
    pool: RelayPool<R>,
    blossom: BlossomClient<B>,
}

#[cfg(feature = "nostr")]
impl<R: RelayTransport, B: BlossomTransport> DilocoSyncClient<R, B> {
    /// Create a sync client over a Nostr relay pool and Blossom blob store.
    #[must_use]
    pub const fn new(pool: RelayPool<R>, blossom: BlossomClient<B>) -> Self {
        Self { pool, blossom }
    }

    /// Compress `grad`, upload it to Blossom, and announce its SHA-256 hash on Nostr.
    pub fn publish_gradient(
        &self,
        keys: &NostrKeypair,
        grad: &PseudoGradient,
        codec: ActivationCodec,
    ) -> NetResult<PseudoGradientAnnouncement> {
        let bytes = grad.encode(codec)?;
        let descriptor = self.blossom.upload(&bytes, "application/octet-stream")?;
        let tags = vec![
            vec!["round".to_owned(), grad.round.to_string()],
            vec!["worker".to_owned(), grad.worker_id.clone()],
            vec!["x".to_owned(), descriptor.sha256.clone()],
            vec!["size".to_owned(), descriptor.size.to_string()],
            vec!["codec".to_owned(), format!("{codec:?}")],
        ];
        let event = NostrEvent::new_signed(
            keys,
            KIND_DILOCO_PSEUDO_GRAD,
            tags,
            "diloco pseudo-gradient",
        )?;
        self.pool.publish(event.clone())?;
        Ok(PseudoGradientAnnouncement {
            event_id: event.id,
            round: grad.round,
            worker_id: grad.worker_id.clone(),
            sha256: descriptor.sha256,
            size_bytes: descriptor.size,
            codec,
        })
    }

    /// Collect, download, SHA-256 verify, and decode all new pseudo-gradients announced for `round`.
    pub fn collect_round(&self, round: u64) -> NetResult<Vec<PseudoGradient>> {
        let filter = NostrFilter {
            kinds: Some(vec![KIND_DILOCO_PSEUDO_GRAD]),
            ..NostrFilter::default()
        };
        let events = self.pool.poll_unique(&filter)?;
        let mut seen_hashes = BTreeSet::new();
        let mut gradients = Vec::new();
        for event in &events {
            if event.kind != KIND_DILOCO_PSEUDO_GRAD {
                continue;
            }
            let Some(round_tag) = event.first_tag_value("round") else {
                continue;
            };
            let event_round = round_tag.parse::<u64>().map_err(|err| {
                NetError::Diloco(format!("invalid DiLoCo round tag `{round_tag}`: {err}"))
            })?;
            if event_round != round {
                continue;
            }
            let Some(hash) = event.first_tag_value("x") else {
                continue;
            };
            if !seen_hashes.insert(hash.to_owned()) {
                continue;
            }
            let bytes = self.blossom.download_verified(hash)?;
            let grad = PseudoGradient::decode(&bytes)?;
            if grad.round != round {
                return Err(NetError::Diloco(format!(
                    "announced round {round} blob {hash} contains round {}",
                    grad.round
                )));
            }
            gradients.push(grad);
        }
        Ok(gradients)
    }
}

#[cfg(feature = "nostr")]
use crate::nostr::blossom::{BlossomClient, BlossomTransport};
#[cfg(feature = "nostr")]
use crate::nostr::event::{NostrEvent, NostrFilter};
#[cfg(feature = "nostr")]
use crate::nostr::keys::NostrKeypair;
#[cfg(feature = "nostr")]
use crate::nostr::relay_pool::{RelayPool, RelayTransport};

#[cfg(test)]
mod tests {
    use bitos_ai_model::ModelConfig;
    use bitos_ai_train::evaluate_perplexity;

    use super::*;
    use crate::p2p::transport::RelayFallbackBus;

    fn tiny_model_config() -> ModelConfig {
        ModelConfig {
            vocab_size: 32,
            d_model: 16,
            n_layers: 2,
            n_heads: 2,
            n_kv_heads: 1,
            ffn_dim: 32,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    fn sample_gradient(round: u64, worker: &str) -> PseudoGradient {
        let shapes = vec![vec![2, 2], vec![4]];
        let values: Vec<f32> = (0..8).map(|i| (i as f32 - 3.5) * 0.25).collect();
        PseudoGradient {
            round,
            worker_id: worker.to_owned(),
            shapes,
            values,
        }
    }

    #[test]
    fn pseudo_gradient_encoding_roundtrips_compressed_codecs_and_rejects_corruption() {
        let grad = sample_gradient(3, "worker-a");

        let f32_bytes = grad.encode(ActivationCodec::F32).unwrap();
        let f16_bytes = grad.encode(ActivationCodec::F16).unwrap();
        let i8_bytes = grad.encode(ActivationCodec::Int8).unwrap();

        assert!(f16_bytes.len() < f32_bytes.len());
        assert!(i8_bytes.len() < f16_bytes.len());

        let dec_f32 = PseudoGradient::decode(&f32_bytes).unwrap();
        assert_eq!(dec_f32.round, grad.round);
        assert_eq!(dec_f32.worker_id, grad.worker_id);
        assert_eq!(dec_f32.shapes, grad.shapes);
        assert_eq!(dec_f32.values, grad.values);

        let dec_f16 = PseudoGradient::decode(&f16_bytes).unwrap();
        let max_err_f16 = dec_f16
            .values
            .iter()
            .zip(&grad.values)
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(max_err_f16 < 5e-3, "max_err_f16={max_err_f16}");

        let dec_i8 = PseudoGradient::decode(&i8_bytes).unwrap();
        let max_err_i8 = dec_i8
            .values
            .iter()
            .zip(&grad.values)
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        let max_abs = grad.values.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        assert!(
            max_err_i8 < max_abs * 0.03,
            "max_err_i8={max_err_i8}, max_abs={max_abs}"
        );

        // Corruption / trailing bytes must fail checksum and structural validation.
        let mut corrupted = f16_bytes.clone();
        let corrupt_idx = corrupted.len() / 2;
        corrupted[corrupt_idx] ^= 0x01;
        assert!(PseudoGradient::decode(&corrupted).is_err());

        let mut trailing = f32_bytes;
        trailing.push(0x00);
        assert!(PseudoGradient::decode(&trailing).is_err());

        let mut bad_len = grad.clone();
        bad_len.values.pop();
        assert!(bad_len.encode(ActivationCodec::F32).is_err());
    }

    #[test]
    fn outer_nesterov_momentum_matches_reference_formula() {
        let cfg = ModelConfig {
            vocab_size: 16,
            d_model: 8,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 1,
            ffn_dim: 16,
            max_seq_len: 8,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        let mut model = TransformerLM::new(cfg, 7).unwrap();

        let diloco = DilocoConfig {
            inner_steps: 1,
            seq_len: 4,
            batch_size: 1,
            outer_lr: 0.5,
            outer_momentum: 0.9,
            outer_nesterov: true,
            ..DilocoConfig::default()
        };
        let mut coordinator = DilocoCoordinator::from_model(diloco.clone(), &model).unwrap();
        let (shapes, before) = flatten_model_parameters(&model).unwrap();
        let total = before.len();

        // Two workers with pseudo-gradients 1.0 and 3.0 -> mean g = 2.0.
        let g1 = PseudoGradient {
            round: 0,
            worker_id: "w1".into(),
            shapes: shapes.clone(),
            values: vec![1.0; total],
        };
        let g2 = PseudoGradient {
            round: 0,
            worker_id: "w2".into(),
            shapes: shapes.clone(),
            values: vec![3.0; total],
        };

        let outcome = coordinator.apply_round(&mut model, &[g1, g2]).unwrap();
        assert_eq!(outcome.round, 0);
        assert_eq!(outcome.workers, 2);
        assert_eq!(coordinator.round(), 1);

        // m_0 = 0.9*0 + 2.0 = 2.0; u_0 = g + beta*m = 2.0 + 0.9*2.0 = 3.8; update = 0.5*3.8 = 1.9.
        let (_, after_round1) = flatten_model_parameters(&model).unwrap();
        for (a, b) in after_round1.iter().zip(&before) {
            assert!((a - (b - 1.9)).abs() < 2e-4, "{a} vs {}", b - 1.9);
        }
        assert!((coordinator.momentum_buffer()[0] - 2.0).abs() < 1e-5);
        assert!((outcome.momentum_norm - 2.0 * (total as f32).sqrt()).abs() < 1e-2);

        // Stale-round updates must be rejected.
        let stale = PseudoGradient {
            round: 0,
            worker_id: "w1".into(),
            shapes: shapes.clone(),
            values: vec![0.0; total],
        };
        assert!(coordinator.apply_round(&mut model, &[stale]).is_err());

        // Round 1 with zero pseudo-gradient: m = 0.9*2.0 = 1.8; u = 0 + 0.9*1.8 = 1.62;
        // update = 0.5*1.62 = 0.81.
        let zero = PseudoGradient {
            round: 1,
            worker_id: "w1".into(),
            shapes,
            values: vec![0.0; total],
        };
        coordinator.apply_round(&mut model, &[zero]).unwrap();
        let (_, after_round2) = flatten_model_parameters(&model).unwrap();
        for (a, b) in after_round2.iter().zip(&after_round1) {
            assert!((a - (b - 0.81)).abs() < 2e-4, "{a} vs {}", b - 0.81);
        }
        assert!((coordinator.momentum_buffer()[0] - 1.8).abs() < 1e-5);
    }

    #[test]
    fn p2p_gradient_sync_roundtrips_over_transport() {
        let bus = RelayFallbackBus::new();
        let sync = P2pGradientSync::new(bus.clone());
        let grad = sample_gradient(4, "worker-pi5");
        let sent = sync
            .send_gradient("coordinator", 77, &grad, ActivationCodec::F16)
            .unwrap();
        assert!(sent > 0);
        let received = sync.recv_gradient("coordinator", 77).unwrap();
        assert_eq!(received.round, grad.round);
        assert_eq!(received.worker_id, grad.worker_id);
        assert_eq!(received.shapes, grad.shapes);
        for (a, b) in received.values.iter().zip(&grad.values) {
            assert!((a - b).abs() < 5e-3);
        }
        assert!(bus.total_bytes_transferred() >= sent);
    }

    #[test]
    fn diloco_workers_collaboratively_reduce_validation_loss() {
        let cfg = tiny_model_config();
        let mut model = TransformerLM::new(cfg, 42).unwrap();

        let pattern = [1usize, 5, 9, 13, 17, 21, 25, 29];
        let val_tokens: Vec<usize> = pattern.iter().copied().cycle().take(40).collect();
        let train_streams: Vec<Vec<usize>> = (0..3)
            .map(|worker| {
                (0..96)
                    .map(|i| pattern[(i + worker * 2) % pattern.len()])
                    .collect()
            })
            .collect();

        let (init_val_loss, _) = evaluate_perplexity(&model, &val_tokens, 8).unwrap();

        let diloco = DilocoConfig {
            inner_steps: 5,
            seq_len: 8,
            batch_size: 1,
            inner_adamw: AdamWConfig {
                lr: 1e-2,
                weight_decay: 0.0,
                grad_clip: Some(1.0),
                ..AdamWConfig::default()
            },
            outer_lr: 0.7,
            outer_momentum: 0.9,
            outer_nesterov: true,
            codec: ActivationCodec::F16,
        };
        let mut coordinator = DilocoCoordinator::from_model(diloco.clone(), &model).unwrap();
        let mut f16_wire_bytes = 0usize;
        let mut f32_wire_bytes = 0usize;

        for round in 0..8u64 {
            let mut updates = Vec::new();
            for (worker_idx, stream) in train_streams.iter().enumerate() {
                let mut local_model = model.clone();
                let outcome = run_local_diloco_steps(
                    &mut local_model,
                    stream,
                    &diloco,
                    round,
                    &format!("worker-{worker_idx}"),
                    1000 + round * 10 + worker_idx as u64,
                )
                .unwrap();
                assert!(outcome.pseudo_gradient.l2_norm() > 0.0);
                assert_eq!(outcome.losses.len(), diloco.inner_steps);

                if round == 0 && worker_idx == 0 {
                    f16_wire_bytes = outcome
                        .pseudo_gradient
                        .encode(ActivationCodec::F16)
                        .unwrap()
                        .len();
                    f32_wire_bytes = outcome
                        .pseudo_gradient
                        .encode(ActivationCodec::F32)
                        .unwrap()
                        .len();
                }

                // Simulate P2P wire: compress at the worker, decode at the coordinator.
                let wire = outcome.pseudo_gradient.encode(diloco.codec).unwrap();
                let received = PseudoGradient::decode(&wire).unwrap();
                updates.push(received);
            }
            let round_outcome = coordinator.apply_round(&mut model, &updates).unwrap();
            assert_eq!(round_outcome.round, round);
            assert_eq!(round_outcome.workers, 3);
        }

        assert!(f16_wire_bytes < f32_wire_bytes);
        assert_eq!(coordinator.round(), 8);
        let (final_val_loss, final_ppl) = evaluate_perplexity(&model, &val_tokens, 8).unwrap();
        assert!(
            final_val_loss < init_val_loss * 0.05,
            "expected distributed validation loss reduction: init={init_val_loss}, final={final_val_loss}"
        );
        assert!(final_ppl.is_finite() && final_ppl > 0.0);
    }

    #[cfg(feature = "nostr")]
    #[test]
    fn blossom_nostr_sync_publishes_and_collects_round_gradients() {
        use crate::nostr::blossom::{BlossomClient, InMemoryBlossomStore};
        use crate::nostr::keys::NostrKeypair;
        use crate::nostr::relay_pool::{InMemoryRelayBus, RelayPool};

        let bus = InMemoryRelayBus::new();
        let pool = RelayPool::new(vec!["wss://relay.bitos.local".to_owned()], bus).unwrap();
        let store = InMemoryBlossomStore::new("https://blossom.bitos.local");
        let blossom = BlossomClient::new(store);
        let sync = DilocoSyncClient::new(pool, blossom);

        let keys_a = NostrKeypair::generate_seeded(11);
        let keys_b = NostrKeypair::generate_seeded(22);
        let grad_a = sample_gradient(1, "worker-a");
        let grad_b = sample_gradient(1, "worker-b");

        let ann_a = sync
            .publish_gradient(&keys_a, &grad_a, ActivationCodec::F16)
            .unwrap();
        let ann_b = sync
            .publish_gradient(&keys_b, &grad_b, ActivationCodec::Int8)
            .unwrap();
        assert_eq!(ann_a.sha256.len(), 64);
        assert_eq!(ann_b.round, 1);

        let mut collected = sync.collect_round(1).unwrap();
        assert_eq!(collected.len(), 2);
        collected.sort_by(|a, b| a.worker_id.cmp(&b.worker_id));
        assert_eq!(collected[0].worker_id, "worker-a");
        assert_eq!(collected[1].worker_id, "worker-b");
        for (a, b) in collected[0].values.iter().zip(&grad_a.values) {
            assert!((a - b).abs() < 5e-3);
        }
        assert_eq!(sync.collect_round(2).unwrap().len(), 0);
    }
}
