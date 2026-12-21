//! LoRA Swarm Merging (Linear / TIES / DARE) and adapter sharing over Blossom + Nostr (T-10.5).
//!
//! Community workers train lightweight LoRA adapters against an immutable base model,
//! publish compressed adapters to Blossom (indexed by the Hub protocol), and merge
//! them into dense weight deltas using Linear, TIES, or DARE algorithms.

use std::collections::{BTreeMap, BTreeSet};

use bitos_ai_core::{DType, Device, Tensor};

use crate::error::{NetError, NetResult};
use crate::p2p::tensor_wire::{ActivationCodec, TensorFrame};

const ADAPTER_MAGIC: [u8; 4] = *b"BTLA";
const ADAPTER_VERSION: u8 = 1;

/// Deterministic SplitMix64 PRNG used for reproducible DARE drop masks.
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

    #[allow(clippy::cast_precision_loss)]
    fn next_f64(&mut self) -> f64 {
        // 53 bits of randomness mapped into [0, 1).
        ((self.next_u64() >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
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
            .ok_or_else(|| NetError::LoraSwarm("adapter cursor overflow".into()))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| NetError::LoraSwarm("truncated LoRA adapter wire frame".into()))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> NetResult<u8> {
        let slice = self.read_slice(1)?;
        slice
            .first()
            .copied()
            .ok_or_else(|| NetError::LoraSwarm("missing byte in LoRA adapter frame".into()))
    }

    fn read_u16(&mut self) -> NetResult<u16> {
        let slice: [u8; 2] = self
            .read_slice(2)?
            .try_into()
            .map_err(|_| NetError::LoraSwarm("invalid u16 in LoRA adapter frame".into()))?;
        Ok(u16::from_le_bytes(slice))
    }

    fn read_u32(&mut self) -> NetResult<u32> {
        let slice: [u8; 4] = self
            .read_slice(4)?
            .try_into()
            .map_err(|_| NetError::LoraSwarm("invalid u32 in LoRA adapter frame".into()))?;
        Ok(u32::from_le_bytes(slice))
    }

    fn read_f32(&mut self) -> NetResult<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    fn read_string(&mut self) -> NetResult<String> {
        let len = usize::from(self.read_u16()?);
        let bytes = self.read_slice(len)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|err| NetError::LoraSwarm(format!("invalid UTF-8 in adapter frame: {err}")))
    }

    const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }
}

fn write_string(out: &mut Vec<u8>, value: &str, field: &str) -> NetResult<()> {
    let bytes = value.as_bytes();
    let len = u16::try_from(bytes.len())
        .map_err(|_| NetError::LoraSwarm(format!("{field} exceeds u16 length limit")))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(bytes);
    Ok(())
}

/// Low-rank LoRA adapter (`(A, B)` pairs per module) for swarm publication and merging.
///
/// Tensor keys use the convention `<module>.lora_a` (`[rank, in_features]`) and
/// `<module>.lora_b` (`[out_features, rank]`), with effective scaling `alpha / rank`.
#[derive(Debug, Clone)]
pub struct LoraAdapter {
    /// Unique adapter identifier (e.g., `"thai-lang-swarm"`).
    pub id: String,
    /// Optional immutable base model identifier this adapter was trained against.
    pub base_model: Option<String>,
    /// Low-rank bottleneck dimension `r`.
    pub rank: usize,
    /// LoRA scaling factor `alpha` (effective scale = `alpha / rank`).
    pub alpha: f32,
    /// Named `lora_a` / `lora_b` tensors.
    pub tensors: BTreeMap<String, Tensor>,
}

impl LoraAdapter {
    /// Create an empty adapter with validated `rank` and `alpha`.
    pub fn new(
        id: impl Into<String>,
        base_model: Option<String>,
        rank: usize,
        alpha: f32,
    ) -> NetResult<Self> {
        let id = id.into();
        if id.trim().is_empty() {
            return Err(NetError::LoraSwarm(
                "LoRA adapter id must not be empty".into(),
            ));
        }
        if rank == 0 {
            return Err(NetError::LoraSwarm("LoRA rank must be > 0".into()));
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(NetError::LoraSwarm(format!(
                "LoRA alpha must be finite and > 0, got {alpha}"
            )));
        }
        Ok(Self {
            id,
            base_model,
            rank,
            alpha,
            tensors: BTreeMap::new(),
        })
    }

    /// Effective adapter scaling `alpha / rank`.
    #[must_use]
    pub fn scaling(&self) -> f32 {
        self.alpha / (self.rank as f32)
    }

    /// Module names present in this adapter, sorted lexicographically.
    #[must_use]
    pub fn modules(&self) -> Vec<String> {
        let mut modules = BTreeSet::new();
        for key in self.tensors.keys() {
            if let Some(module) = key.strip_suffix(".lora_a") {
                modules.insert(module.to_owned());
            } else if let Some(module) = key.strip_suffix(".lora_b") {
                modules.insert(module.to_owned());
            }
        }
        modules.into_iter().collect()
    }

    /// Insert a validated low-rank `(A, B)` pair for `module`.
    pub fn insert_pair(
        &mut self,
        module: impl Into<String>,
        lora_a: Tensor,
        lora_b: Tensor,
    ) -> NetResult<()> {
        let module = module.into();
        if module.trim().is_empty() {
            return Err(NetError::LoraSwarm(
                "LoRA module name must not be empty".into(),
            ));
        }
        validate_lora_tensor(&format!("{module}.lora_a"), &lora_a)?;
        validate_lora_tensor(&format!("{module}.lora_b"), &lora_b)?;
        let a_dims = lora_a.dims();
        let b_dims = lora_b.dims();
        if a_dims.len() != 2 || b_dims.len() != 2 {
            return Err(NetError::LoraSwarm(format!(
                "LoRA pair for `{module}` must be 2-D, got A={a_dims:?} B={b_dims:?}"
            )));
        }
        if a_dims[0] != self.rank || b_dims[1] != self.rank {
            return Err(NetError::LoraSwarm(format!(
                "LoRA rank mismatch for `{module}`: rank={}, A={a_dims:?} B={b_dims:?}",
                self.rank
            )));
        }
        let key_a = format!("{module}.lora_a");
        let key_b = format!("{module}.lora_b");
        if self.tensors.contains_key(&key_a) || self.tensors.contains_key(&key_b) {
            return Err(NetError::LoraSwarm(format!(
                "duplicate LoRA module `{module}` in adapter `{}`",
                self.id
            )));
        }
        self.tensors.insert(key_a, lora_a);
        self.tensors.insert(key_b, lora_b);
        Ok(())
    }

    /// Validate metadata, module pairing, tensor shapes/dtypes/finiteness.
    pub fn validate(&self) -> NetResult<()> {
        if self.id.trim().is_empty() {
            return Err(NetError::LoraSwarm(
                "LoRA adapter id must not be empty".into(),
            ));
        }
        if self.rank == 0 {
            return Err(NetError::LoraSwarm("LoRA rank must be > 0".into()));
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 {
            return Err(NetError::LoraSwarm(format!(
                "LoRA alpha must be finite and > 0, got {}",
                self.alpha
            )));
        }
        if self.tensors.is_empty() {
            return Err(NetError::LoraSwarm(format!(
                "LoRA adapter `{}` contains no tensors",
                self.id
            )));
        }

        for key in self.tensors.keys() {
            if !key.ends_with(".lora_a") && !key.ends_with(".lora_b") {
                return Err(NetError::LoraSwarm(format!(
                    "LoRA tensor `{key}` must end with `.lora_a` or `.lora_b`"
                )));
            }
        }

        for module in self.modules() {
            let key_a = format!("{module}.lora_a");
            let key_b = format!("{module}.lora_b");
            let a = self.tensors.get(&key_a).ok_or_else(|| {
                NetError::LoraSwarm(format!("LoRA module `{module}` missing `{key_a}`"))
            })?;
            let b = self.tensors.get(&key_b).ok_or_else(|| {
                NetError::LoraSwarm(format!("LoRA module `{module}` missing `{key_b}`"))
            })?;
            validate_lora_tensor(&key_a, a)?;
            validate_lora_tensor(&key_b, b)?;
            let a_dims = a.dims();
            let b_dims = b.dims();
            if a_dims.len() != 2 || b_dims.len() != 2 {
                return Err(NetError::LoraSwarm(format!(
                    "LoRA pair for `{module}` must be 2-D, got A={a_dims:?} B={b_dims:?}"
                )));
            }
            if a_dims[0] != self.rank || b_dims[1] != self.rank {
                return Err(NetError::LoraSwarm(format!(
                    "LoRA rank mismatch for `{module}`: rank={}, A={a_dims:?} B={b_dims:?}",
                    self.rank
                )));
            }
        }
        Ok(())
    }

    /// Compute dense weight deltas `(B @ A) * (alpha / rank)` per module (`[out, in]`).
    pub fn delta_tensors(&self) -> NetResult<BTreeMap<String, Tensor>> {
        self.validate()?;
        let scaling = f64::from(self.scaling());
        let mut deltas = BTreeMap::new();
        for module in self.modules() {
            let a = self
                .tensors
                .get(&format!("{module}.lora_a"))
                .ok_or_else(|| NetError::LoraSwarm(format!("missing `{module}.lora_a`")))?;
            let b = self
                .tensors
                .get(&format!("{module}.lora_b"))
                .ok_or_else(|| NetError::LoraSwarm(format!("missing `{module}.lora_b`")))?;
            let product = b.matmul(a)?;
            let scaled: Vec<f32> = product
                .to_vec_f32()?
                .into_iter()
                .map(|v| (f64::from(v) * scaling) as f32)
                .collect();
            if scaled.iter().any(|v| !v.is_finite()) {
                return Err(NetError::LoraSwarm(format!(
                    "non-finite delta computed for module `{module}` in `{}`",
                    self.id
                )));
            }
            let delta = Tensor::from_slice(&scaled, product.dims().to_vec())?;
            deltas.insert(module, delta);
        }
        Ok(deltas)
    }

    /// Encode the adapter into a compact, checksummed binary blob (Blossom/Hub payload).
    pub fn encode(&self, codec: ActivationCodec) -> NetResult<Vec<u8>> {
        self.validate()?;
        let tensor_count = u32::try_from(self.tensors.len())
            .map_err(|_| NetError::LoraSwarm("adapter tensor count exceeds u32".into()))?;
        let mut out = Vec::new();
        out.extend_from_slice(&ADAPTER_MAGIC);
        out.push(ADAPTER_VERSION);
        let rank_u32 = u32::try_from(self.rank)
            .map_err(|_| NetError::LoraSwarm("LoRA rank exceeds u32".into()))?;
        out.extend_from_slice(&rank_u32.to_le_bytes());
        out.extend_from_slice(&self.alpha.to_le_bytes());
        write_string(&mut out, &self.id, "adapter id")?;
        match &self.base_model {
            Some(base) => {
                out.push(1);
                write_string(&mut out, base, "base_model")?;
            }
            None => out.push(0),
        }
        out.extend_from_slice(&tensor_count.to_le_bytes());
        for (name, tensor) in &self.tensors {
            write_string(&mut out, name, "tensor name")?;
            let frame = TensorFrame::encode(tensor, codec)?;
            let frame_len = u32::try_from(frame.len())
                .map_err(|_| NetError::LoraSwarm("adapter tensor frame exceeds u32".into()))?;
            out.extend_from_slice(&frame_len.to_le_bytes());
            out.extend_from_slice(&frame);
        }
        Ok(out)
    }

    /// Decode and validate a compressed LoRA adapter blob.
    pub fn decode(bytes: &[u8]) -> NetResult<Self> {
        let mut cursor = WireCursor::new(bytes);
        let magic = cursor.read_slice(4)?;
        if magic != ADAPTER_MAGIC {
            return Err(NetError::LoraSwarm(
                "invalid LoRA adapter blob magic".into(),
            ));
        }
        let version = cursor.read_u8()?;
        if version != ADAPTER_VERSION {
            return Err(NetError::LoraSwarm(format!(
                "unsupported LoRA adapter blob version {version}"
            )));
        }
        let rank = cursor.read_u32()? as usize;
        let alpha = cursor.read_f32()?;
        let id = cursor.read_string()?;
        let has_base = cursor.read_u8()?;
        let base_model = match has_base {
            0 => None,
            1 => Some(cursor.read_string()?),
            other => {
                return Err(NetError::LoraSwarm(format!(
                    "invalid base_model flag {other} in LoRA adapter blob"
                )));
            }
        };
        let tensor_count = cursor.read_u32()? as usize;
        let mut tensors = BTreeMap::new();
        for _ in 0..tensor_count {
            let name = cursor.read_string()?;
            let frame_len = cursor.read_u32()? as usize;
            let frame = cursor.read_slice(frame_len)?;
            let tensor = TensorFrame::decode(frame)?;
            if tensors.insert(name.clone(), tensor).is_some() {
                return Err(NetError::LoraSwarm(format!(
                    "duplicate tensor `{name}` in LoRA adapter blob"
                )));
            }
        }
        if cursor.remaining() != 0 {
            return Err(NetError::LoraSwarm(format!(
                "LoRA adapter blob has {} trailing bytes",
                cursor.remaining()
            )));
        }
        let adapter = Self {
            id,
            base_model,
            rank,
            alpha,
            tensors,
        };
        adapter.validate()?;
        Ok(adapter)
    }
}

fn validate_lora_tensor(name: &str, tensor: &Tensor) -> NetResult<()> {
    if tensor.dtype() != DType::F32 || tensor.device() != Device::Cpu {
        return Err(NetError::LoraSwarm(format!(
            "LoRA tensor `{name}` must be CPU F32, got {:?} on {:?}",
            tensor.dtype(),
            tensor.device()
        )));
    }
    let values = tensor.to_vec_f32()?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(NetError::LoraSwarm(format!(
            "LoRA tensor `{name}` contains non-finite values"
        )));
    }
    Ok(())
}

/// Dense merged weight delta produced by merging multiple community LoRA adapters.
#[derive(Debug, Clone)]
pub struct MergedLoraDelta {
    /// Base model shared by the merged adapters, when all declared one.
    pub base_model: Option<String>,
    /// IDs of adapters included in the merge, in input order.
    pub source_adapters: Vec<String>,
    /// Dense weight deltas per module (`[out, in]`).
    pub deltas: BTreeMap<String, Tensor>,
}

impl MergedLoraDelta {
    /// Apply this dense delta to `base_weights`, returning `base_weights + deltas`.
    pub fn apply_to_weights(
        &self,
        base_weights: &BTreeMap<String, Tensor>,
    ) -> NetResult<BTreeMap<String, Tensor>> {
        let mut out = base_weights.clone();
        for (name, delta) in &self.deltas {
            let base = base_weights.get(name).ok_or_else(|| {
                NetError::LoraSwarm(format!(
                    "base weights missing module `{name}` required by merged LoRA delta"
                ))
            })?;
            if base.dims() != delta.dims() {
                return Err(NetError::LoraSwarm(format!(
                    "base weight shape mismatch for `{name}`: base={:?}, delta={:?}",
                    base.dims(),
                    delta.dims()
                )));
            }
            out.insert(name.clone(), base.add(delta)?);
        }
        Ok(out)
    }

    /// L2 norm across all concatenated dense deltas.
    pub fn l2_norm(&self) -> NetResult<f32> {
        let mut sum_sq = 0.0f64;
        for delta in self.deltas.values() {
            for value in delta.to_vec_f32()? {
                sum_sq += f64::from(value) * f64::from(value);
            }
        }
        Ok(sum_sq.sqrt() as f32)
    }
}

struct MergeInputs {
    deltas: Vec<BTreeMap<String, Tensor>>,
    weights: Vec<f32>,
    base_model: Option<String>,
}

fn resolve_weights(
    count: usize,
    weights: Option<&[f32]>,
    normalize: bool,
    non_negative: bool,
) -> NetResult<Vec<f32>> {
    let mut resolved = match weights {
        Some(w) => {
            if w.len() != count {
                return Err(NetError::LoraSwarm(format!(
                    "merge weights length mismatch: adapters={count}, weights={}",
                    w.len()
                )));
            }
            w.to_vec()
        }
        None => vec![1.0; count],
    };
    for &w in &resolved {
        if !w.is_finite() {
            return Err(NetError::LoraSwarm("merge weights must be finite".into()));
        }
        if non_negative && w < 0.0 {
            return Err(NetError::LoraSwarm(format!(
                "merge weights must be non-negative, got {w}"
            )));
        }
    }
    if normalize {
        let sum: f64 = resolved.iter().map(|&w| f64::from(w)).sum();
        if sum.abs() < 1e-12 {
            return Err(NetError::LoraSwarm(
                "merge weights sum to zero and cannot be normalized".into(),
            ));
        }
        for w in &mut resolved {
            *w = (f64::from(*w) / sum) as f32;
        }
    }
    Ok(resolved)
}

fn prepare_merge(
    adapters: &[LoraAdapter],
    weights: Option<&[f32]>,
    normalize: bool,
    non_negative_weights: bool,
) -> NetResult<MergeInputs> {
    if adapters.is_empty() {
        return Err(NetError::LoraSwarm(
            "merging requires at least one LoRA adapter".into(),
        ));
    }
    let weights = resolve_weights(adapters.len(), weights, normalize, non_negative_weights)?;

    let mut base_model: Option<String> = None;
    let mut deltas = Vec::with_capacity(adapters.len());
    for adapter in adapters {
        if let Some(base) = &adapter.base_model {
            match &base_model {
                Some(existing) if existing != base => {
                    return Err(NetError::LoraSwarm(format!(
                        "cannot merge adapters for different base models: `{existing}` vs `{base}`"
                    )));
                }
                None => base_model = Some(base.clone()),
                Some(_) => {}
            }
        }
        deltas.push(adapter.delta_tensors()?);
    }

    let reference = deltas
        .first()
        .ok_or_else(|| NetError::LoraSwarm("merge produced no adapter deltas".into()))?;
    for (idx, delta) in deltas.iter().enumerate().skip(1) {
        if delta.len() != reference.len() {
            return Err(NetError::LoraSwarm(format!(
                "adapter `{}` has {} modules, expected {} from `{}`",
                adapters[idx].id,
                delta.len(),
                reference.len(),
                adapters[0].id
            )));
        }
        for (name, ref_tensor) in reference {
            let tensor = delta.get(name).ok_or_else(|| {
                NetError::LoraSwarm(format!(
                    "adapter `{}` missing module `{name}` required for merge",
                    adapters[idx].id
                ))
            })?;
            if tensor.dims() != ref_tensor.dims() {
                return Err(NetError::LoraSwarm(format!(
                    "shape mismatch for module `{name}` between `{}` ({:?}) and `{}` ({:?})",
                    adapters[0].id,
                    ref_tensor.dims(),
                    adapters[idx].id,
                    tensor.dims()
                )));
            }
        }
    }

    Ok(MergeInputs {
        deltas,
        weights,
        base_model,
    })
}

/// Configuration for Linear LoRA merging.
#[derive(Debug, Clone)]
pub struct LinearMergeConfig {
    /// Optional per-adapter weights (defaults to uniform `1.0`).
    pub weights: Option<Vec<f32>>,
    /// Normalize weights to sum to `1.0` (weighted average) instead of weighted sum.
    pub normalize: bool,
}

impl Default for LinearMergeConfig {
    fn default() -> Self {
        Self {
            weights: None,
            normalize: true,
        }
    }
}

/// Merge adapters with a weighted linear combination of dense deltas.
pub fn merge_linear(
    adapters: &[LoraAdapter],
    config: &LinearMergeConfig,
) -> NetResult<MergedLoraDelta> {
    let inputs = prepare_merge(adapters, config.weights.as_deref(), config.normalize, false)?;
    let mut merged = BTreeMap::new();
    let reference = inputs
        .deltas
        .first()
        .ok_or_else(|| NetError::LoraSwarm("merge produced no adapter deltas".into()))?;
    for (name, ref_tensor) in reference {
        let shape = ref_tensor.dims().to_vec();
        let numel = ref_tensor.numel();
        let mut out = vec![0.0f64; numel];
        for (delta, &weight) in inputs.deltas.iter().zip(&inputs.weights) {
            let tensor = delta
                .get(name)
                .ok_or_else(|| NetError::LoraSwarm(format!("missing module `{name}`")))?;
            let values = tensor.to_vec_f32()?;
            if values.len() != numel {
                return Err(NetError::LoraSwarm(format!(
                    "module `{name}` value length mismatch during linear merge"
                )));
            }
            let w = f64::from(weight);
            for (acc, &v) in out.iter_mut().zip(&values) {
                *acc += f64::from(v) * w;
            }
        }
        let values: Vec<f32> = out.into_iter().map(|v| v as f32).collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(NetError::LoraSwarm(format!(
                "linear merge produced non-finite values for `{name}`"
            )));
        }
        merged.insert(name.clone(), Tensor::from_slice(&values, shape)?);
    }
    Ok(MergedLoraDelta {
        base_model: inputs.base_model,
        source_adapters: adapters.iter().map(|a| a.id.clone()).collect(),
        deltas: merged,
    })
}

/// Configuration for TIES (Trim, Elect Sign, Merge) LoRA merging.
#[derive(Debug, Clone)]
pub struct TiesConfig {
    /// Fraction of largest-magnitude entries retained per adapter/tensor in `(0, 1]`.
    pub density: f32,
    /// Optional per-adapter weights (defaults to uniform `1.0`), must be non-negative.
    pub weights: Option<Vec<f32>>,
    /// Normalize weights to sum to `1.0`.
    pub normalize: bool,
}

impl Default for TiesConfig {
    fn default() -> Self {
        Self {
            density: 0.2,
            weights: None,
            normalize: true,
        }
    }
}

fn trim_top_k(values: &[f32], keep: usize) -> Vec<f32> {
    let mut trimmed = vec![0.0f32; values.len()];
    if keep >= values.len() {
        trimmed.copy_from_slice(values);
        return trimmed;
    }
    let mut indices: Vec<usize> = (0..values.len()).collect();
    indices.sort_by(|&a, &b| {
        values[b]
            .abs()
            .total_cmp(&values[a].abs())
            .then_with(|| a.cmp(&b))
    });
    for &idx in indices.iter().take(keep) {
        if let Some(slot) = trimmed.get_mut(idx)
            && let Some(&value) = values.get(idx)
        {
            *slot = value;
        }
    }
    trimmed
}

/// Merge adapters using TIES: trim low-magnitude entries, elect per-element sign, merge agreeing values.
pub fn merge_ties(adapters: &[LoraAdapter], config: &TiesConfig) -> NetResult<MergedLoraDelta> {
    if !config.density.is_finite() || config.density <= 0.0 || config.density > 1.0 {
        return Err(NetError::LoraSwarm(format!(
            "TIES density must be finite and in (0, 1], got {}",
            config.density
        )));
    }
    let inputs = prepare_merge(adapters, config.weights.as_deref(), config.normalize, true)?;
    let reference = inputs
        .deltas
        .first()
        .ok_or_else(|| NetError::LoraSwarm("merge produced no adapter deltas".into()))?;
    let mut merged = BTreeMap::new();
    for (name, ref_tensor) in reference {
        let shape = ref_tensor.dims().to_vec();
        let numel = ref_tensor.numel();
        let keep = if config.density >= 1.0 {
            numel
        } else {
            ((numel as f32 * config.density).ceil() as usize)
                .max(1)
                .min(numel)
        };
        let mut trimmed_per_adapter = Vec::with_capacity(inputs.deltas.len());
        for delta in &inputs.deltas {
            let tensor = delta
                .get(name)
                .ok_or_else(|| NetError::LoraSwarm(format!("missing module `{name}`")))?;
            let values = tensor.to_vec_f32()?;
            if values.len() != numel {
                return Err(NetError::LoraSwarm(format!(
                    "module `{name}` value length mismatch during TIES merge"
                )));
            }
            trimmed_per_adapter.push(trim_top_k(&values, keep));
        }

        let mut out = vec![0.0f32; numel];
        for idx in 0..numel {
            let mut pos_vote = 0.0f64;
            let mut neg_vote = 0.0f64;
            for (trimmed, &w) in trimmed_per_adapter.iter().zip(&inputs.weights) {
                let chosen = trimmed.get(idx).copied().unwrap_or(0.0);
                let magnitude = f64::from(w) * f64::from(chosen.abs());
                if chosen > 0.0 {
                    pos_vote += magnitude;
                } else if chosen < 0.0 {
                    neg_vote += magnitude;
                }
            }
            let elected_sign = if pos_vote == 0.0 && neg_vote == 0.0 {
                0
            } else if pos_vote >= neg_vote {
                1
            } else {
                -1
            };
            if elected_sign == 0 {
                continue;
            }

            let mut numerator = 0.0f64;
            let mut denominator = 0.0f64;
            for (trimmed, &w) in trimmed_per_adapter.iter().zip(&inputs.weights) {
                let chosen = trimmed.get(idx).copied().unwrap_or(0.0);
                let agrees =
                    (elected_sign > 0 && chosen > 0.0) || (elected_sign < 0 && chosen < 0.0);
                if agrees {
                    let weight = f64::from(w);
                    numerator += weight * f64::from(chosen);
                    denominator += weight;
                }
            }
            let value = if denominator > 0.0 {
                (numerator / denominator) as f32
            } else {
                0.0
            };
            if let Some(slot) = out.get_mut(idx) {
                *slot = value;
            }
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err(NetError::LoraSwarm(format!(
                "TIES merge produced non-finite values for `{name}`"
            )));
        }
        merged.insert(name.clone(), Tensor::from_slice(&out, shape)?);
    }
    Ok(MergedLoraDelta {
        base_model: inputs.base_model,
        source_adapters: adapters.iter().map(|a| a.id.clone()).collect(),
        deltas: merged,
    })
}

/// Configuration for DARE (Drop And REscale) LoRA merging.
#[derive(Debug, Clone)]
pub struct DareConfig {
    /// Per-element drop probability in `[0, 1)`.
    pub drop_prob: f32,
    /// Deterministic seed for drop masks.
    pub seed: u64,
    /// Rescale surviving entries by `1 / (1 - drop_prob)` to preserve expectation.
    pub rescale: bool,
    /// Optional per-adapter weights (defaults to uniform `1.0`), must be non-negative.
    pub weights: Option<Vec<f32>>,
    /// Normalize weights to sum to `1.0`.
    pub normalize: bool,
}

impl Default for DareConfig {
    fn default() -> Self {
        Self {
            drop_prob: 0.9,
            seed: 42,
            rescale: true,
            weights: None,
            normalize: true,
        }
    }
}

/// Merge adapters using DARE: randomly drop delta entries and rescale survivors, then linearly combine.
pub fn merge_dare(adapters: &[LoraAdapter], config: &DareConfig) -> NetResult<MergedLoraDelta> {
    if !config.drop_prob.is_finite() || !(0.0..1.0).contains(&config.drop_prob) {
        return Err(NetError::LoraSwarm(format!(
            "DARE drop_prob must be finite and in [0, 1), got {}",
            config.drop_prob
        )));
    }
    let inputs = prepare_merge(adapters, config.weights.as_deref(), config.normalize, true)?;
    let keep_scale = if config.rescale {
        1.0 / (1.0 - f64::from(config.drop_prob))
    } else {
        1.0
    };
    let drop_prob = f64::from(config.drop_prob);
    let reference = inputs
        .deltas
        .first()
        .ok_or_else(|| NetError::LoraSwarm("merge produced no adapter deltas".into()))?;
    let mut merged = BTreeMap::new();
    for (name, ref_tensor) in reference {
        let shape = ref_tensor.dims().to_vec();
        let numel = ref_tensor.numel();
        let mut out = vec![0.0f64; numel];
        let name_hash = fnv1a_64(name.as_bytes());
        for (adapter_idx, (delta, &weight)) in inputs.deltas.iter().zip(&inputs.weights).enumerate()
        {
            let tensor = delta
                .get(name)
                .ok_or_else(|| NetError::LoraSwarm(format!("missing module `{name}`")))?;
            let values = tensor.to_vec_f32()?;
            if values.len() != numel {
                return Err(NetError::LoraSwarm(format!(
                    "module `{name}` value length mismatch during DARE merge"
                )));
            }
            let seed = config.seed
                ^ name_hash
                ^ (adapter_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut rng = DetRng::new(seed);
            let w = f64::from(weight);
            for (acc, &v) in out.iter_mut().zip(&values) {
                if rng.next_f64() >= drop_prob {
                    *acc += w * f64::from(v) * keep_scale;
                }
            }
        }
        let values: Vec<f32> = out.into_iter().map(|v| v as f32).collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(NetError::LoraSwarm(format!(
                "DARE merge produced non-finite values for `{name}`"
            )));
        }
        merged.insert(name.clone(), Tensor::from_slice(&values, shape)?);
    }
    Ok(MergedLoraDelta {
        base_model: inputs.base_model,
        source_adapters: adapters.iter().map(|a| a.id.clone()).collect(),
        deltas: merged,
    })
}

/// Selected LoRA swarm merge algorithm.
#[derive(Debug, Clone)]
pub enum LoraMergeMethod {
    Linear(LinearMergeConfig),
    Ties(TiesConfig),
    Dare(DareConfig),
}

/// Dispatch to the selected LoRA merge algorithm.
pub fn merge_lora_adapters(
    adapters: &[LoraAdapter],
    method: &LoraMergeMethod,
) -> NetResult<MergedLoraDelta> {
    match method {
        LoraMergeMethod::Linear(config) => merge_linear(adapters, config),
        LoraMergeMethod::Ties(config) => merge_ties(adapters, config),
        LoraMergeMethod::Dare(config) => merge_dare(adapters, config),
    }
}

/// License, provenance, and discovery metadata for publishing a LoRA adapter to the Hub.
#[cfg(feature = "nostr")]
#[derive(Debug, Clone, Default)]
pub struct LoraHubMetadata {
    pub version: String,
    pub license: String,
    pub provenance: String,
    pub languages: Vec<String>,
    pub tags: Vec<String>,
}

#[cfg(feature = "nostr")]
impl LoraHubMetadata {
    /// Create publication metadata with required version, license, and provenance fields.
    #[must_use]
    pub fn new(
        version: impl Into<String>,
        license: impl Into<String>,
        provenance: impl Into<String>,
    ) -> Self {
        Self {
            version: version.into(),
            license: license.into(),
            provenance: provenance.into(),
            languages: Vec::new(),
            tags: Vec::new(),
        }
    }
}

/// Client for publishing, discovering, and merging community LoRA adapters over the Hub protocol.
#[cfg(feature = "nostr")]
pub struct LoraSwarmClient<R: RelayTransport, B: BlossomTransport> {
    hub: HubClient<R, B>,
}

#[cfg(feature = "nostr")]
impl<R: RelayTransport, B: BlossomTransport> LoraSwarmClient<R, B> {
    /// Wrap an existing Hub client for LoRA swarm operations.
    #[must_use]
    pub const fn new(hub: HubClient<R, B>) -> Self {
        Self { hub }
    }

    /// Compress and publish `adapter` to Blossom, announcing it as a `LoraAdapter` Hub manifest.
    pub fn publish_adapter(
        &self,
        keys: &NostrKeypair,
        adapter: &LoraAdapter,
        metadata: &LoraHubMetadata,
    ) -> NetResult<HubArtifactManifest> {
        let bytes = adapter.encode(ActivationCodec::F16)?;
        let filename = format!("{}.lora.bin", adapter.id.replace('/', "_"));
        let manifest = HubArtifactManifest {
            id: adapter.id.clone(),
            kind: HubArtifactKind::LoraAdapter,
            version: metadata.version.clone(),
            license: metadata.license.clone(),
            provenance: metadata.provenance.clone(),
            languages: metadata.languages.clone(),
            tags: metadata.tags.clone(),
            files: Vec::new(),
            publisher_pubkey: String::new(),
            updated_at: 0,
        };
        self.hub.publish(
            keys,
            manifest,
            &[(
                filename.as_str(),
                "application/octet-stream",
                bytes.as_slice(),
            )],
        )
    }

    /// List discovered LoRA adapter manifests from connected relays.
    pub fn list_adapters(&self) -> NetResult<Vec<HubArtifactManifest>> {
        self.hub.search(&HubQuery {
            kind: Some(HubArtifactKind::LoraAdapter),
            ..HubQuery::default()
        })
    }

    fn decode_manifest(&self, manifest: &HubArtifactManifest) -> NetResult<LoraAdapter> {
        if manifest.kind != HubArtifactKind::LoraAdapter {
            return Err(NetError::LoraSwarm(format!(
                "hub artifact `{}` is not a LoRA adapter",
                manifest.id
            )));
        }
        let files = self.hub.download_manifest(manifest)?;
        let (_, bytes) = files.into_iter().next().ok_or_else(|| {
            NetError::LoraSwarm(format!(
                "LoRA adapter manifest `{}` has no downloadable files",
                manifest.id
            ))
        })?;
        LoraAdapter::decode(&bytes)
    }

    /// Pull and verify a single adapter by ID/version/hash from the Hub.
    pub fn pull_adapter(&self, id_or_hash: &str) -> NetResult<LoraAdapter> {
        let manifests = self.list_adapters()?;
        let manifest = manifests
            .iter()
            .find(|m| {
                m.id == id_or_hash
                    || format!("{}@{}", m.id, m.version) == id_or_hash
                    || m.files.iter().any(|f| f.sha256 == id_or_hash)
            })
            .ok_or_else(|| {
                NetError::LoraSwarm(format!("LoRA adapter `{id_or_hash}` not found on relays"))
            })?;
        self.decode_manifest(manifest)
    }

    /// Discover and pull every community LoRA adapter available on connected relays.
    pub fn fetch_swarm(&self) -> NetResult<Vec<LoraAdapter>> {
        let manifests = self.list_adapters()?;
        let mut adapters = Vec::with_capacity(manifests.len());
        for manifest in &manifests {
            adapters.push(self.decode_manifest(manifest)?);
        }
        Ok(adapters)
    }

    /// Discover all community adapters and merge them with `method`.
    pub fn merge_community(&self, method: &LoraMergeMethod) -> NetResult<MergedLoraDelta> {
        let adapters = self.fetch_swarm()?;
        merge_lora_adapters(&adapters, method)
    }
}

#[cfg(feature = "nostr")]
use crate::nostr::blossom::BlossomTransport;
#[cfg(feature = "nostr")]
use crate::nostr::hub::{HubArtifactKind, HubArtifactManifest, HubClient, HubQuery};
#[cfg(feature = "nostr")]
use crate::nostr::keys::NostrKeypair;
#[cfg(feature = "nostr")]
use crate::nostr::relay_pool::RelayTransport;

#[cfg(test)]
mod tests {
    use super::*;

    fn adapter_with_deltas(id: &str, deltas: &[(&str, Vec<f32>)]) -> LoraAdapter {
        let identity = Tensor::from_slice(&[1.0, 0.0, 0.0, 1.0], [2, 2]).unwrap();
        let mut adapter = LoraAdapter::new(id, Some("bitos-nano".to_owned()), 2, 2.0).unwrap();
        for (module, values) in deltas {
            let b = Tensor::from_slice(values, [2, 2]).unwrap();
            adapter.insert_pair(*module, identity.clone(), b).unwrap();
        }
        adapter
    }

    fn adapter_with_matrix(id: &str, dims: [usize; 2], values: &[f32]) -> LoraAdapter {
        let cols = dims[1];
        let rank = cols;
        let mut identity = vec![0.0f32; cols * cols];
        for i in 0..cols {
            identity[i * cols + i] = 1.0;
        }
        let mut adapter =
            LoraAdapter::new(id, Some("bitos-nano".to_owned()), rank, rank as f32).unwrap();
        let a = Tensor::from_slice(&identity, [cols, cols]).unwrap();
        let b = Tensor::from_slice(values, dims).unwrap();
        adapter.insert_pair("m", a, b).unwrap();
        adapter
    }

    fn delta_values(merged: &MergedLoraDelta, module: &str) -> Vec<f32> {
        merged.deltas.get(module).unwrap().to_vec_f32().unwrap()
    }

    #[test]
    fn adapter_encode_decode_roundtrips_and_merges_into_deltas() {
        let adapter = adapter_with_deltas(
            "thai-lora",
            &[("layers.0.q_proj", vec![0.5, -0.25, 0.75, 0.1])],
        );
        let blob = adapter.encode(ActivationCodec::F16).unwrap();
        let decoded = LoraAdapter::decode(&blob).unwrap();
        assert_eq!(decoded.id, adapter.id);
        assert_eq!(decoded.rank, adapter.rank);
        assert_eq!(decoded.base_model, adapter.base_model);
        assert_eq!(decoded.modules(), vec!["layers.0.q_proj".to_owned()]);

        let deltas = decoded.delta_tensors().unwrap();
        let vals = deltas.get("layers.0.q_proj").unwrap().to_vec_f32().unwrap();
        for (a, b) in vals.iter().zip([0.5f32, -0.25, 0.75, 0.1].iter()) {
            assert!((a - b).abs() < 5e-3, "{a} vs {b}");
        }

        // Applying scaling (alpha / rank) must affect the delta.
        let mut scaled = LoraAdapter::new("scaled", None, 2, 4.0).unwrap();
        let eye = Tensor::from_slice(&[1.0, 0.0, 0.0, 1.0], [2, 2]).unwrap();
        let b = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], [2, 2]).unwrap();
        scaled.insert_pair("m", eye, b).unwrap();
        let d = scaled.delta_tensors().unwrap();
        let v = d.get("m").unwrap().to_vec_f32().unwrap();
        assert_eq!(v, vec![2.0, 4.0, 6.0, 8.0]);

        // Corrupted blob must fail.
        let mut corrupted = blob.clone();
        if let Some(last) = corrupted.last_mut() {
            *last ^= 0x40;
        }
        assert!(LoraAdapter::decode(&corrupted).is_err());

        // Unsupported future adapter versions fail closed with a clear error.
        let mut future = blob;
        future[4] = 99;
        let err = LoraAdapter::decode(&future).unwrap_err();
        assert!(
            format!("{err}").contains("unsupported LoRA adapter blob version 99"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn linear_ties_and_dare_merge_algorithms_match_expected_semantics() {
        let a = adapter_with_deltas("a", &[("m", vec![1.0, -0.5, 0.25, 2.0])]);
        let b = adapter_with_deltas("b", &[("m", vec![3.0, -1.5, -0.75, 0.0])]);

        // Linear weighted average (default normalize = true).
        let merged = merge_linear(&[a.clone(), b.clone()], &LinearMergeConfig::default()).unwrap();
        assert_eq!(merged.source_adapters, vec!["a".to_owned(), "b".to_owned()]);
        assert_eq!(merged.base_model.as_deref(), Some("bitos-nano"));
        let vals = delta_values(&merged, "m");
        for (got, expected) in vals.iter().zip([2.0, -1.0, -0.25, 1.0]) {
            assert!((got - expected).abs() < 1e-5, "{got} vs {expected}");
        }
        // Weighted sum without normalization.
        let sum_config = LinearMergeConfig {
            weights: Some(vec![1.0, 2.0]),
            normalize: false,
        };
        let merged_sum = merge_linear(&[a.clone(), b.clone()], &sum_config).unwrap();
        let vals_sum = delta_values(&merged_sum, "m");
        for (got, expected) in vals_sum.iter().zip([7.0, -3.5, -1.25, 2.0]) {
            assert!((got - expected).abs() < 1e-5, "{got} vs {expected}");
        }

        // TIES with density 0.75 on 4 elements keeps top 3 per adapter.
        // a trimmed: [1.0, -0.5, 0.25, 2.0] (all except sign? all 4? ceil(4*0.75)=3,
        // top 3 magnitudes of a: 2.0 (idx3), 1.0 (idx0), -0.5 (idx1) -> idx2 dropped.
        // top 3 of b: 3.0 (idx0), -1.5 (idx1), -0.75 (idx2) -> idx3 dropped.
        // idx0: +1 & +3 agree -> +2.0; idx1: -0.5 & -1.5 agree -> -1.0;
        // idx2: 0 & -0.75 -> elected - -> -0.75; idx3: 2.0 & 0 -> +2.0.
        let ties = merge_ties(
            &[a.clone(), b.clone()],
            &TiesConfig {
                density: 0.75,
                ..TiesConfig::default()
            },
        )
        .unwrap();
        let vals_ties = delta_values(&ties, "m");
        for (got, expected) in vals_ties.iter().zip([2.0, -1.0, -0.75, 2.0]) {
            assert!((got - expected).abs() < 1e-5, "{got} vs {expected}");
        }

        // TIES sign election conflict: a has +10, b has -3 and -4 -> negative wins.
        let neg_a = adapter_with_deltas("na", &[("m", vec![10.0, 0.0, 0.0, 0.0])]);
        let neg_b = adapter_with_deltas("nb", &[("m", vec![0.0, -3.0, -4.0, 0.0])]);
        let neg_c = adapter_with_deltas("nc", &[("m", vec![-7.0, 0.0, 0.0, 0.0])]);
        let ties_conflict = merge_ties(
            &[neg_a, neg_b, neg_c],
            &TiesConfig {
                density: 1.0,
                ..TiesConfig::default()
            },
        )
        .unwrap();
        let v = delta_values(&ties_conflict, "m");
        // idx0: +10 vs -7 -> majority magnitude +10 wins -> +10 (b contributes 0, a agrees)
        assert!((v[0] - 10.0).abs() < 1e-5, "idx0={}", v[0]);
        // idx1: only b=-3 -> -3; idx2: only b=-4 -> -4.
        assert!((v[1] + 3.0).abs() < 1e-5, "idx1={}", v[1]);
        assert!((v[2] + 4.0).abs() < 1e-5, "idx2={}", v[2]);

        // DARE determinism and expectation preservation.
        let wide: Vec<f32> = (0..4096).map(|i| ((i % 7) as f32) - 3.0).collect();
        let dare_a = adapter_with_matrix("da", [64, 64], &wide);
        let dare_b = adapter_with_matrix("db", [64, 64], &wide);
        let dare_cfg = DareConfig {
            drop_prob: 0.9,
            seed: 1234,
            rescale: true,
            weights: None,
            normalize: true,
        };
        let dare1 = merge_dare(&[dare_a.clone(), dare_b.clone()], &dare_cfg).unwrap();
        let dare2 = merge_dare(&[dare_a.clone(), dare_b.clone()], &dare_cfg).unwrap();
        let v1 = delta_values(&dare1, "m");
        let v2 = delta_values(&dare2, "m");
        assert_eq!(v1, v2);
        assert!(v1.iter().filter(|&&x| x != 0.0).count() < wide.len());

        let mean_original: f64 =
            wide.iter().map(|&v| f64::from(v)).sum::<f64>() / (wide.len() as f64);
        let mean_dare: f64 = v1.iter().map(|&v| f64::from(v)).sum::<f64>() / (v1.len() as f64);
        assert!(
            (mean_original - mean_dare).abs() < 0.35,
            "DARE mean drifted: original={mean_original}, dare={mean_dare}"
        );

        let dare_other_seed = merge_dare(
            &[adapter_with_matrix("da-other", [64, 64], &wide)],
            &DareConfig {
                seed: 9999,
                ..dare_cfg
            },
        )
        .unwrap();
        assert_ne!(delta_values(&dare_other_seed, "m"), v1);

        // Applying merged delta to base weights adds cleanly.
        let mut base = BTreeMap::new();
        base.insert(
            "m".to_owned(),
            Tensor::from_slice(&[0.0, 1.0, 2.0, 3.0], [2, 2]).unwrap(),
        );
        let applied = merged.apply_to_weights(&base).unwrap();
        let got_base = applied.get("m").unwrap().to_vec_f32().unwrap();
        for (got, expected) in got_base.iter().zip([2.0, 0.0, 1.75, 4.0]) {
            assert!((got - expected).abs() < 1e-5, "{got} vs {expected}");
        }

        // Incompatible shapes / base models are rejected.
        let other_shape = {
            let identity = Tensor::from_slice(&[1.0, 0.0, 0.0, 1.0], [2, 2]).unwrap();
            let mut ad = LoraAdapter::new("wrong", Some("other-base".to_owned()), 2, 2.0).unwrap();
            let b = Tensor::from_slice(&[1.0; 6], [3, 2]).unwrap();
            ad.insert_pair("m", identity, b).unwrap();
            ad
        };
        assert!(merge_linear(&[a, other_shape], &LinearMergeConfig::default()).is_err());
    }

    #[cfg(feature = "nostr")]
    #[test]
    fn lora_swarm_client_publishes_discovers_and_merges_community_adapters() {
        use crate::nostr::blossom::{BlossomClient, InMemoryBlossomStore};
        use crate::nostr::hub::HubClient;
        use crate::nostr::keys::NostrKeypair;
        use crate::nostr::relay_pool::{InMemoryRelayBus, RelayPool};

        let bus = InMemoryRelayBus::new();
        let store = InMemoryBlossomStore::new("https://blossom.bitos.local");
        let relays = vec!["wss://relay.bitos.local".to_owned()];

        let publisher = LoraSwarmClient::new(HubClient::new(
            RelayPool::new(relays.clone(), bus.clone()).unwrap(),
            BlossomClient::new(store.clone()),
        ));

        let keys_a = NostrKeypair::generate_seeded(101);
        let keys_b = NostrKeypair::generate_seeded(202);
        let thai = adapter_with_deltas("thai-lora", &[("m", vec![1.0, 0.0, 0.0, 0.0])]);
        let rust = adapter_with_deltas("rust-lora", &[("m", vec![0.0, 2.0, 0.0, 4.0])]);

        let thai_meta = LoraHubMetadata {
            languages: vec!["th".to_owned()],
            tags: vec!["lang".to_owned()],
            ..LoraHubMetadata::new("1.0.0", "Apache-2.0", "trained on community Thai corpus")
        };
        let rust_meta = LoraHubMetadata {
            languages: vec!["code".to_owned()],
            tags: vec!["code".to_owned()],
            ..LoraHubMetadata::new("1.0.0", "MIT", "trained on community Rust corpus")
        };
        publisher
            .publish_adapter(&keys_a, &thai, &thai_meta)
            .unwrap();
        publisher
            .publish_adapter(&keys_b, &rust, &rust_meta)
            .unwrap();

        // Fresh relay pool (fresh dedup state) simulates another swarm member discovering adapters.
        let lister = LoraSwarmClient::new(HubClient::new(
            RelayPool::new(relays.clone(), bus.clone()).unwrap(),
            BlossomClient::new(store.clone()),
        ));
        let manifests = lister.list_adapters().unwrap();
        assert_eq!(manifests.len(), 2);
        let mut ids: Vec<&str> = manifests.iter().map(|m| m.id.as_str()).collect();
        ids.sort_unstable();
        assert_eq!(ids, vec!["rust-lora", "thai-lora"]);

        let fetcher = LoraSwarmClient::new(HubClient::new(
            RelayPool::new(relays.clone(), bus.clone()).unwrap(),
            BlossomClient::new(store.clone()),
        ));
        let mut swarm = fetcher.fetch_swarm().unwrap();
        swarm.sort_by(|a, b| a.id.cmp(&b.id));
        assert_eq!(swarm.len(), 2);
        assert_eq!(swarm[0].id, "rust-lora");
        assert_eq!(swarm[1].id, "thai-lora");

        let merger = LoraSwarmClient::new(HubClient::new(
            RelayPool::new(relays, bus).unwrap(),
            BlossomClient::new(store),
        ));
        let merge_result = merger
            .merge_community(&LoraMergeMethod::Linear(LinearMergeConfig::default()))
            .unwrap();
        assert_eq!(merge_result.source_adapters.len(), 2);
        let vals = delta_values(&merge_result, "m");
        for (got, expected) in vals.iter().zip([0.5, 1.0, 0.0, 2.0]) {
            assert!((got - expected).abs() < 1e-2, "{got} vs {expected}");
        }
    }
}
