//! `bitos-ai quantize` — post-training weight quantization to `.btq` artifacts (T-07.4 / T-08.4).
//!
//! Reads a `.safetensors` checkpoint, quantizes aligned rank >= 2 weight matrices with
//! `Q8_0` / `Q4_0` (32-element blocks) or GGUF-layout `Q4_K` (256-element super-blocks),
//! keeps unaligned or rank < 2 tensors raw `F32`, and writes a self-contained `.btq` file.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail};
use bitos_ai_core::{Shape, Tensor, TensorStorage};
use bitos_ai_model::{MODEL_CONFIG_METADATA_KEY, MmapSafetensors, ModelConfig, infer_model_config};
use bitos_ai_quant::{
    BlockQ4_0, BlockQ4K, BlockQ8_0, Q4_0Tensor, Q4K_BLOCK_SIZE, Q4KTensor, Q8_0Tensor, QuantFormat,
    QuantizedTensor, SharedWeightBytes,
};
use memmap2::Mmap;

use crate::cli::{QuantMethodArg, QuantizeArgs};

const MAGIC: &[u8; 4] = b"BTQ1";
const ARTIFACT_VERSION: u32 = 3;
const LEGACY_ARTIFACT_VERSION: u32 = 1;
const V2_ARTIFACT_VERSION: u32 = 2;
const KIND_RAW_F32: u8 = 0;
const KIND_QUANTIZED: u8 = 1;

/// Format tag stored in the `.btq` header.
pub const FORMAT_TAG_Q8_0: u8 = 1;
/// Format tag for `Q4_0`.
pub const FORMAT_TAG_Q4_0: u8 = 2;
/// Format tag for `Q4_K` (GGUF-compatible 256-weight super-blocks).
pub const FORMAT_TAG_Q4_K: u8 = 3;

/// One tensor entry decoded from a `.btq` artifact.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantArtifactEntry {
    pub name: String,
    pub dims: Vec<usize>,
    /// `0` = raw little-endian `f32`, `1` = quantized blocks.
    pub kind: u8,
    pub payload: Vec<u8>,
}

/// Decoded `.btq` artifact returned by [`read_artifact`].
#[derive(Debug, Clone, PartialEq)]
pub struct QuantArtifact {
    pub format_tag: u8,
    /// Embedded metadata (v2+), including `bitos.model_config` when available.
    pub metadata: BTreeMap<String, String>,
    pub tensors: Vec<QuantArtifactEntry>,
}

/// Map a CLI quantization method to its kernel format and artifact tag/label.
fn resolve_method(method: QuantMethodArg) -> (QuantFormat, u8, &'static str) {
    match method {
        QuantMethodArg::Q8_0 => (QuantFormat::Q8_0, FORMAT_TAG_Q8_0, "Q8_0"),
        QuantMethodArg::Q4_0 => (QuantFormat::Q4_0, FORMAT_TAG_Q4_0, "Q4_0"),
        QuantMethodArg::Q4K => (QuantFormat::Q4K, FORMAT_TAG_Q4_K, "Q4_K"),
    }
}

fn is_quantizable(dims: &[usize], format: QuantFormat) -> bool {
    if dims.len() < 2 {
        return false;
    }
    let last = dims.last().copied().unwrap_or(0);
    let block_size = match format {
        QuantFormat::Q4K => Q4K_BLOCK_SIZE,
        QuantFormat::Q8_0 | QuantFormat::Q4_0 => 32,
        QuantFormat::None => return false,
    };
    last > 0 && last.is_multiple_of(block_size)
}

fn encode_quantized_payload(quantized: &QuantizedTensor) -> Option<Vec<u8>> {
    match quantized {
        QuantizedTensor::Q8_0(q8) => {
            let mut payload = Vec::with_capacity(q8.byte_len());
            for block in q8.blocks() {
                payload.extend_from_slice(&block.scale_f16.to_le_bytes());
                for &q in &block.quants {
                    payload.push(q.cast_unsigned());
                }
            }
            Some(payload)
        }
        QuantizedTensor::Q4_0(q4) => {
            let mut payload = Vec::with_capacity(q4.byte_len());
            for block in q4.blocks() {
                payload.extend_from_slice(&block.scale_f16.to_le_bytes());
                payload.extend_from_slice(&block.packed);
            }
            Some(payload)
        }
        QuantizedTensor::Q4K(q4k) => {
            let mut payload = Vec::with_capacity(q4k.byte_len());
            for block in q4k.blocks() {
                payload.extend_from_slice(&block.d_f16.to_le_bytes());
                payload.extend_from_slice(&block.dmin_f16.to_le_bytes());
                payload.extend_from_slice(&block.scales);
                payload.extend_from_slice(&block.qs);
            }
            Some(payload)
        }
        QuantizedTensor::F32(_) => None,
    }
}

fn encode_raw_payload(tensor: &bitos_ai_core::Tensor) -> Result<Vec<u8>> {
    let values = tensor.to_vec_f32()?;
    let mut payload = Vec::with_capacity(values.len() * 4);
    for value in values {
        payload.extend_from_slice(&value.to_le_bytes());
    }
    Ok(payload)
}

fn cosine_similarity_f64(a: &[f32], b: &[f32]) -> Option<f64> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 {
        // Both zero vectors are identical; a single zero vector matches nothing.
        Some(f64::from(if norm_a == 0.0 && norm_b == 0.0 {
            1.0f32
        } else {
            0.0f32
        }))
    } else {
        Some(dot / denom)
    }
}

#[derive(Default)]
struct QualityStats {
    count: usize,
    min: f64,
    sum: f64,
}

impl QualityStats {
    fn record(&mut self, cosine: f64) {
        if self.count == 0 || cosine < self.min {
            self.min = cosine;
        }
        self.sum += cosine;
        self.count += 1;
    }

    fn mean(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.sum / self.count as f64
        }
    }
}

fn push_u32(buf: &mut Vec<u8>, value: u32) {
    buf.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(buf: &mut Vec<u8>, value: u64) {
    buf.extend_from_slice(&value.to_le_bytes());
}

fn serialize_artifact(
    format_tag: u8,
    metadata: &BTreeMap<String, String>,
    entries: &[QuantArtifactEntry],
) -> Result<Vec<u8>> {
    let tensor_count: u32 = entries
        .len()
        .try_into()
        .context("tensor count exceeds u32::MAX")?;
    let metadata_bytes = serde_json::to_vec(metadata).context("failed to serialize metadata")?;
    let metadata_len: u32 = metadata_bytes
        .len()
        .try_into()
        .context("metadata length exceeds u32::MAX")?;

    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    push_u32(&mut out, ARTIFACT_VERSION);
    out.push(format_tag);
    push_u32(&mut out, tensor_count);
    push_u32(&mut out, metadata_len);
    out.extend_from_slice(&metadata_bytes);

    for entry in entries {
        let name_len: u32 = entry
            .name
            .len()
            .try_into()
            .context("tensor name length exceeds u32::MAX")?;
        push_u32(&mut out, name_len);
        out.extend_from_slice(entry.name.as_bytes());

        let ndim: u32 = entry
            .dims
            .len()
            .try_into()
            .context("tensor rank exceeds u32::MAX")?;
        push_u32(&mut out, ndim);
        for &dim in &entry.dims {
            let dim_u64: u64 = dim
                .try_into()
                .context("tensor dimension exceeds u64::MAX")?;
            push_u64(&mut out, dim_u64);
        }

        out.push(entry.kind);
        let payload_len: u64 = entry
            .payload
            .len()
            .try_into()
            .context("tensor payload length exceeds u64::MAX")?;
        push_u64(&mut out, payload_len);
        // Align each payload start to 8 bytes (v3+) so mapped F32/quantized
        // blocks can be viewed zero-copy without copying.
        let pad_len = (8 - ((out.len() + 4) % 8)) % 8;
        push_u32(
            &mut out,
            u32::try_from(pad_len).context("payload padding exceeds u32::MAX")?,
        );
        out.resize(out.len() + pad_len, 0);
        out.extend_from_slice(&entry.payload);
    }

    Ok(out)
}

fn take<'a>(data: &'a [u8], cursor: &mut usize, len: usize, what: &str) -> Result<&'a [u8]> {
    let end = cursor
        .checked_add(len)
        .with_context(|| format!("offset overflow while reading {what}"))?;
    if end > data.len() {
        bail!(
            "truncated .btq artifact while reading {what}: need {len} bytes at offset {}, file has {} bytes",
            *cursor,
            data.len()
        );
    }
    let slice = &data[*cursor..end];
    *cursor = end;
    Ok(slice)
}

fn read_u32(data: &[u8], cursor: &mut usize, what: &str) -> Result<u32> {
    let raw = take(data, cursor, 4, what)?;
    let bytes: [u8; 4] = raw.try_into().context("internal slice length mismatch")?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64(data: &[u8], cursor: &mut usize, what: &str) -> Result<u64> {
    let raw = take(data, cursor, 8, what)?;
    let bytes: [u8; 8] = raw.try_into().context("internal slice length mismatch")?;
    Ok(u64::from_le_bytes(bytes))
}

/// Parse and validate a `.btq` artifact written by [`run_quantize`].
#[cfg_attr(not(test), allow(dead_code))]
pub fn read_artifact(path: &Path) -> Result<QuantArtifact> {
    let data = fs::read(path)
        .with_context(|| format!("failed to read .btq artifact {}", path.display()))?;
    parse_artifact(&data).with_context(|| format!("invalid .btq artifact {}", path.display()))
}

struct ParsedEntry {
    name: String,
    dims: Vec<usize>,
    kind: u8,
    payload_offset: usize,
    payload_len: usize,
}

struct ParsedLayout {
    #[allow(dead_code)]
    version: u32,
    format_tag: u8,
    metadata: BTreeMap<String, String>,
    entries: Vec<ParsedEntry>,
}

#[allow(clippy::too_many_lines)]
fn parse_layout(data: &[u8]) -> Result<ParsedLayout> {
    let mut cursor = 0usize;

    let magic = take(data, &mut cursor, 4, "magic")?;
    if magic != MAGIC {
        bail!("invalid .btq magic bytes: expected {MAGIC:?}, got {magic:?}");
    }

    let version = read_u32(data, &mut cursor, "version")?;
    if version != LEGACY_ARTIFACT_VERSION
        && version != V2_ARTIFACT_VERSION
        && version != ARTIFACT_VERSION
    {
        bail!(
            "unsupported .btq version {version} (supported: {LEGACY_ARTIFACT_VERSION}, {V2_ARTIFACT_VERSION} and {ARTIFACT_VERSION})"
        );
    }

    let format_tag = take(data, &mut cursor, 1, "format tag")?[0];
    if !matches!(
        format_tag,
        FORMAT_TAG_Q8_0 | FORMAT_TAG_Q4_0 | FORMAT_TAG_Q4_K
    ) {
        bail!("unsupported .btq format tag {format_tag}");
    }

    let tensor_count = read_u32(data, &mut cursor, "tensor count")?;
    let metadata = if version == LEGACY_ARTIFACT_VERSION {
        BTreeMap::new()
    } else {
        let metadata_len = read_u32(data, &mut cursor, "metadata length")? as usize;
        let metadata_bytes = take(data, &mut cursor, metadata_len, "metadata JSON")?;
        serde_json::from_slice::<BTreeMap<String, String>>(metadata_bytes)
            .context("invalid .btq metadata JSON (expected a JSON object with string values)")?
    };

    // Each entry needs at least header + payload length metadata bytes; guard against
    // absurd counts before allocating capacity from untrusted input.
    let min_entry_bytes = if version >= ARTIFACT_VERSION {
        21usize
    } else {
        17
    };
    let remaining = data.len().saturating_sub(cursor);
    if (tensor_count as usize) > remaining / min_entry_bytes {
        bail!(
            "tensor count {tensor_count} exceeds maximum possible from {remaining} remaining bytes"
        );
    }

    let mut entries = Vec::with_capacity(tensor_count as usize);
    for index in 0..tensor_count {
        let name_len = read_u32(data, &mut cursor, "tensor name length")? as usize;
        let name_bytes = take(data, &mut cursor, name_len, "tensor name")?;
        let name = std::str::from_utf8(name_bytes)
            .with_context(|| format!("tensor entry {index} name is not valid UTF-8"))?
            .to_owned();

        let ndim = read_u32(data, &mut cursor, "tensor rank")? as usize;
        let ndim_remaining = data.len().saturating_sub(cursor);
        if ndim > ndim_remaining / 8 {
            bail!("tensor `{name}` rank {ndim} exceeds remaining artifact bytes");
        }
        let mut dims = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            let dim_u64 = read_u64(data, &mut cursor, "tensor dimension")?;
            let dim = usize::try_from(dim_u64).with_context(|| {
                format!("tensor `{name}` dimension {dim_u64} does not fit usize")
            })?;
            dims.push(dim);
        }

        let kind = take(data, &mut cursor, 1, "tensor kind")?[0];
        if !matches!(kind, KIND_RAW_F32 | KIND_QUANTIZED) {
            bail!("tensor `{name}` has invalid kind {kind}");
        }

        let payload_len_u64 = read_u64(data, &mut cursor, "tensor payload length")?;
        let payload_len = usize::try_from(payload_len_u64).with_context(|| {
            format!("tensor `{name}` payload length {payload_len_u64} does not fit usize")
        })?;

        if version >= ARTIFACT_VERSION {
            let pad_len = read_u32(data, &mut cursor, "payload alignment padding")? as usize;
            if pad_len > 7 {
                bail!("tensor `{name}` has invalid payload padding {pad_len}");
            }
            let pad = take(data, &mut cursor, pad_len, "payload alignment padding")?;
            if pad.iter().any(|&byte| byte != 0) {
                bail!("tensor `{name}` payload alignment padding must be zero bytes");
            }
        }

        let payload_offset = cursor;
        let payload = take(data, &mut cursor, payload_len, "tensor payload")?;
        debug_assert_eq!(payload.len(), payload_len);

        entries.push(ParsedEntry {
            name,
            dims,
            kind,
            payload_offset,
            payload_len,
        });
    }

    if cursor != data.len() {
        bail!(
            "trailing {} bytes after last tensor entry",
            data.len() - cursor
        );
    }

    Ok(ParsedLayout {
        version,
        format_tag,
        metadata,
        entries,
    })
}

#[cfg_attr(not(test), allow(dead_code))]
fn parse_artifact(data: &[u8]) -> Result<QuantArtifact> {
    let layout = parse_layout(data)?;
    let _ = layout.version;
    let tensors = layout
        .entries
        .into_iter()
        .map(|entry| {
            let end = entry.payload_offset + entry.payload_len;
            QuantArtifactEntry {
                name: entry.name,
                dims: entry.dims,
                kind: entry.kind,
                payload: data[entry.payload_offset..end].to_vec(),
            }
        })
        .collect();
    Ok(QuantArtifact {
        format_tag: layout.format_tag,
        metadata: layout.metadata,
        tensors,
    })
}

struct BtqBacking {
    mmap: Mmap,
}

impl AsRef<[u8]> for BtqBacking {
    fn as_ref(&self) -> &[u8] {
        &self.mmap
    }
}

/// One mapped tensor descriptor inside a [`MappedArtifact`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MappedArtifactEntry {
    pub name: String,
    pub dims: Vec<usize>,
    pub kind: u8,
    pub payload_offset: usize,
    pub payload_len: usize,
}

/// Zero-copy `mmap`-backed `.btq` artifact (v3 aligns payloads for direct block views).
pub struct MappedArtifact {
    backing: Arc<BtqBacking>,
    pub format_tag: u8,
    pub metadata: BTreeMap<String, String>,
    pub entries: Vec<MappedArtifactEntry>,
}

impl std::fmt::Debug for MappedArtifact {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MappedArtifact")
            .field("format_tag", &self.format_tag)
            .field("metadata", &self.metadata)
            .field("entries", &self.entries)
            .finish_non_exhaustive()
    }
}

impl MappedArtifact {
    /// Open and parse a `.btq` artifact via read-only `mmap` without copying payloads.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open .btq artifact {}", path.display()))?;
        // SAFETY: `.btq` artifact is opened read-only and treated as immutable.
        #[allow(unsafe_code)]
        let mmap = unsafe { Mmap::map(&file)? };
        let layout = parse_layout(&mmap)
            .with_context(|| format!("invalid .btq artifact {}", path.display()))?;
        let entries = layout
            .entries
            .into_iter()
            .map(|entry| MappedArtifactEntry {
                name: entry.name,
                dims: entry.dims,
                kind: entry.kind,
                payload_offset: entry.payload_offset,
                payload_len: entry.payload_len,
            })
            .collect();
        Ok(Self {
            backing: Arc::new(BtqBacking { mmap }),
            format_tag: layout.format_tag,
            metadata: layout.metadata,
            entries,
        })
    }

    /// Address range `(start, end)` of the underlying memory map.
    #[must_use]
    #[allow(dead_code)]
    pub fn mapped_range(&self) -> (usize, usize) {
        let start = self.backing.mmap.as_ptr() as usize;
        (start, start + self.backing.mmap.len())
    }

    /// Borrow the raw payload bytes of entry `index`.
    pub fn entry_payload(&self, index: usize) -> Result<&[u8]> {
        let entry = self
            .entries
            .get(index)
            .ok_or_else(|| anyhow!("mapped artifact entry {index} out of bounds"))?;
        let end = entry.payload_offset + entry.payload_len;
        Ok(&self.backing.mmap[entry.payload_offset..end])
    }

    /// Extract the embedded model config from artifact metadata.
    pub fn model_config(&self) -> Result<ModelConfig> {
        model_config_from_metadata(&self.metadata)
    }

    /// Decode all tensors into [`QuantizedTensor`] values, using zero-copy mapped
    /// views for aligned raw `F32` and quantized block payloads.
    pub fn decode_quantized_tensors(&self) -> Result<BTreeMap<String, QuantizedTensor>> {
        let mut tensors = BTreeMap::new();
        let weight_bytes: SharedWeightBytes = self.backing.clone();
        for (index, entry) in self.entries.iter().enumerate() {
            if tensors.contains_key(&entry.name) {
                bail!("duplicate tensor `{}` in .btq artifact", entry.name);
            }
            let payload = self.entry_payload(index)?;
            let tensor = decode_mapped_entry(entry, payload, self.format_tag, &weight_bytes)
                .with_context(|| format!("failed to decode tensor `{}`", entry.name))?;
            tensors.insert(entry.name.clone(), tensor);
        }
        Ok(tensors)
    }
}

#[allow(clippy::too_many_lines)]
fn decode_mapped_entry(
    entry: &MappedArtifactEntry,
    payload: &[u8],
    format_tag: u8,
    backing: &SharedWeightBytes,
) -> Result<QuantizedTensor> {
    let numel = checked_numel(&entry.name, &entry.dims)?;
    match entry.kind {
        KIND_RAW_F32 => {
            let expected_len = numel.checked_mul(4).ok_or_else(|| {
                anyhow!("raw tensor `{}` byte length overflows usize", entry.name)
            })?;
            if payload.len() != expected_len {
                bail!(
                    "raw tensor `{}` payload is {} bytes, expected {expected_len} bytes for shape {:?}",
                    entry.name,
                    payload.len(),
                    entry.dims
                );
            }
            let shape = Shape::new(entry.dims.clone());
            if cfg!(target_endian = "little")
                && (self_backing_ptr(backing, entry.payload_offset).is_multiple_of(4))
                && let Ok(storage) =
                    TensorStorage::from_mapped_f32(backing.clone(), entry.payload_offset, numel)
            {
                return Tensor::from_storage(shape, storage)
                    .map(QuantizedTensor::F32)
                    .with_context(|| format!("failed to build mapped tensor `{}`", entry.name));
            }
            let mut values = Vec::with_capacity(numel);
            for chunk in payload.as_chunks::<4>().0 {
                values.push(f32::from_le_bytes(*chunk));
            }
            Tensor::from_slice(&values, shape)
                .with_context(|| format!("failed to decode raw tensor `{}`", entry.name))
                .map(QuantizedTensor::F32)
        }
        KIND_QUANTIZED => {
            if entry.dims.len() < 2 {
                bail!(
                    "quantized tensor `{}` must have rank >= 2, got shape {:?}",
                    entry.name,
                    entry.dims
                );
            }
            let (block_size, block_bytes, label) = match format_tag {
                FORMAT_TAG_Q8_0 => (32usize, BlockQ8_0::BYTE_SIZE, "Q8_0"),
                FORMAT_TAG_Q4_0 => (32usize, BlockQ4_0::BYTE_SIZE, "Q4_0"),
                FORMAT_TAG_Q4_K => (Q4K_BLOCK_SIZE, BlockQ4K::BYTE_SIZE, "Q4_K"),
                other => bail!("unsupported .btq format tag {other}"),
            };
            let last_dim = entry.dims.last().copied().unwrap_or(0);
            if last_dim == 0 || !last_dim.is_multiple_of(block_size) {
                bail!(
                    "quantized tensor `{}` shape {:?} is not aligned to {label} block size {block_size}",
                    entry.name,
                    entry.dims
                );
            }
            let expected_blocks = numel / block_size;
            let expected_len = expected_blocks.checked_mul(block_bytes).ok_or_else(|| {
                anyhow!(
                    "quantized tensor `{}` payload length overflows usize",
                    entry.name
                )
            })?;
            if payload.len() != expected_len {
                bail!(
                    "quantized tensor `{}` ({label}) payload is {} bytes, expected {expected_len} bytes for shape {:?} ({expected_blocks} blocks)",
                    entry.name,
                    payload.len(),
                    entry.dims
                );
            }
            let shape = Shape::new(entry.dims.clone());
            let mapped_attempt = match format_tag {
                FORMAT_TAG_Q8_0 => {
                    Q8_0Tensor::from_mapped(shape.clone(), backing.clone(), entry.payload_offset)
                        .map(QuantizedTensor::Q8_0)
                }
                FORMAT_TAG_Q4_0 => {
                    Q4_0Tensor::from_mapped(shape.clone(), backing.clone(), entry.payload_offset)
                        .map(QuantizedTensor::Q4_0)
                }
                FORMAT_TAG_Q4_K => {
                    Q4KTensor::from_mapped(shape.clone(), backing.clone(), entry.payload_offset)
                        .map(QuantizedTensor::Q4K)
                }
                other => bail!("unsupported .btq format tag {other}"),
            };
            if let Ok(tensor) = mapped_attempt {
                return Ok(tensor);
            }
            match format_tag {
                FORMAT_TAG_Q8_0 => Ok(QuantizedTensor::Q8_0(parse_q8_0_blocks(
                    &entry.name,
                    shape,
                    payload,
                )?)),
                FORMAT_TAG_Q4_0 => Ok(QuantizedTensor::Q4_0(parse_q4_0_blocks(
                    &entry.name,
                    shape,
                    payload,
                )?)),
                FORMAT_TAG_Q4_K => Ok(QuantizedTensor::Q4K(parse_q4_k_blocks(
                    &entry.name,
                    shape,
                    payload,
                )?)),
                other => bail!("unsupported .btq format tag {other}"),
            }
        }
        other => bail!("tensor `{}` has unsupported kind {other}", entry.name),
    }
}

fn self_backing_ptr(backing: &SharedWeightBytes, byte_offset: usize) -> usize {
    let raw: &[u8] = AsRef::<[u8]>::as_ref(backing.as_ref());
    raw.as_ptr() as usize + byte_offset
}

/// Extract the embedded model config from a `.btq` artifact's metadata.
#[cfg_attr(not(test), allow(dead_code))]
pub fn artifact_model_config(artifact: &QuantArtifact) -> Result<ModelConfig> {
    model_config_from_metadata(&artifact.metadata)
}

fn model_config_from_metadata(metadata: &BTreeMap<String, String>) -> Result<ModelConfig> {
    let config = ModelConfig::from_safetensors_metadata(metadata)
        .map_err(anyhow::Error::from)
        .context("invalid embedded model config metadata in .btq artifact")?;
    config.ok_or_else(|| {
        anyhow!(
            "artifact does not embed model config metadata (`{MODEL_CONFIG_METADATA_KEY}`); \
             re-quantize from a checkpoint with model config metadata"
        )
    })
}

fn checked_numel(name: &str, dims: &[usize]) -> Result<usize> {
    dims.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim).ok_or_else(|| {
            anyhow!("tensor `{name}` element count overflows usize for shape {dims:?}")
        })
    })
}

fn parse_q8_0_blocks(name: &str, shape: Shape, payload: &[u8]) -> Result<Q8_0Tensor> {
    let mut blocks = Vec::with_capacity(payload.len() / BlockQ8_0::BYTE_SIZE);
    for chunk in payload.as_chunks::<{ BlockQ8_0::BYTE_SIZE }>().0 {
        let scale_f16 = u16::from_le_bytes([chunk[0], chunk[1]]);
        let mut quants = [0i8; 32];
        for (dst, &src) in quants.iter_mut().zip(&chunk[2..]) {
            *dst = src.cast_signed();
        }
        blocks.push(BlockQ8_0 { scale_f16, quants });
    }
    Q8_0Tensor::from_blocks(shape, blocks)
        .with_context(|| format!("invalid Q8_0 block payload for tensor `{name}`"))
}

fn parse_q4_0_blocks(name: &str, shape: Shape, payload: &[u8]) -> Result<Q4_0Tensor> {
    let mut blocks = Vec::with_capacity(payload.len() / BlockQ4_0::BYTE_SIZE);
    for chunk in payload.as_chunks::<{ BlockQ4_0::BYTE_SIZE }>().0 {
        let scale_f16 = u16::from_le_bytes([chunk[0], chunk[1]]);
        let mut packed = [0u8; 16];
        packed.copy_from_slice(&chunk[2..]);
        blocks.push(BlockQ4_0 { scale_f16, packed });
    }
    Q4_0Tensor::from_blocks(shape, blocks)
        .with_context(|| format!("invalid Q4_0 block payload for tensor `{name}`"))
}

fn parse_q4_k_blocks(name: &str, shape: Shape, payload: &[u8]) -> Result<Q4KTensor> {
    let mut blocks = Vec::with_capacity(payload.len() / BlockQ4K::BYTE_SIZE);
    for chunk in payload.as_chunks::<{ BlockQ4K::BYTE_SIZE }>().0 {
        let d_f16 = u16::from_le_bytes([chunk[0], chunk[1]]);
        let dmin_f16 = u16::from_le_bytes([chunk[2], chunk[3]]);
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&chunk[4..16]);
        let mut qs = [0u8; 128];
        qs.copy_from_slice(&chunk[16..144]);
        blocks.push(BlockQ4K {
            d_f16,
            dmin_f16,
            scales,
            qs,
        });
    }
    Q4KTensor::from_blocks(shape, blocks)
        .with_context(|| format!("invalid Q4_K block payload for tensor `{name}`"))
}

fn decode_entry_quantized(entry: &QuantArtifactEntry, format_tag: u8) -> Result<QuantizedTensor> {
    let numel = checked_numel(&entry.name, &entry.dims)?;
    match entry.kind {
        KIND_RAW_F32 => {
            let expected_len = numel.checked_mul(4).ok_or_else(|| {
                anyhow!("raw tensor `{}` byte length overflows usize", entry.name)
            })?;
            if entry.payload.len() != expected_len {
                bail!(
                    "raw tensor `{}` payload is {} bytes, expected {expected_len} bytes for shape {:?}",
                    entry.name,
                    entry.payload.len(),
                    entry.dims
                );
            }
            let mut values = Vec::with_capacity(numel);
            for chunk in entry.payload.as_chunks::<4>().0 {
                values.push(f32::from_le_bytes(*chunk));
            }
            Tensor::from_slice(&values, Shape::new(entry.dims.clone()))
                .with_context(|| format!("failed to decode raw tensor `{}`", entry.name))
                .map(QuantizedTensor::F32)
        }
        KIND_QUANTIZED => {
            if entry.dims.len() < 2 {
                bail!(
                    "quantized tensor `{}` must have rank >= 2, got shape {:?}",
                    entry.name,
                    entry.dims
                );
            }
            let (block_size, block_bytes, label) = match format_tag {
                FORMAT_TAG_Q8_0 => (32usize, BlockQ8_0::BYTE_SIZE, "Q8_0"),
                FORMAT_TAG_Q4_0 => (32usize, BlockQ4_0::BYTE_SIZE, "Q4_0"),
                FORMAT_TAG_Q4_K => (Q4K_BLOCK_SIZE, BlockQ4K::BYTE_SIZE, "Q4_K"),
                other => bail!("unsupported .btq format tag {other}"),
            };
            let last_dim = entry.dims.last().copied().unwrap_or(0);
            if last_dim == 0 || !last_dim.is_multiple_of(block_size) {
                bail!(
                    "quantized tensor `{}` shape {:?} is not aligned to {label} block size {block_size}",
                    entry.name,
                    entry.dims
                );
            }
            let expected_blocks = numel / block_size;
            let expected_len = expected_blocks.checked_mul(block_bytes).ok_or_else(|| {
                anyhow!(
                    "quantized tensor `{}` payload length overflows usize",
                    entry.name
                )
            })?;
            if entry.payload.len() != expected_len {
                bail!(
                    "quantized tensor `{}` ({label}) payload is {} bytes, expected {expected_len} bytes for shape {:?} ({expected_blocks} blocks)",
                    entry.name,
                    entry.payload.len(),
                    entry.dims
                );
            }
            let shape = Shape::new(entry.dims.clone());
            let tensor = match format_tag {
                FORMAT_TAG_Q8_0 => {
                    QuantizedTensor::Q8_0(parse_q8_0_blocks(&entry.name, shape, &entry.payload)?)
                }
                FORMAT_TAG_Q4_0 => {
                    QuantizedTensor::Q4_0(parse_q4_0_blocks(&entry.name, shape, &entry.payload)?)
                }
                FORMAT_TAG_Q4_K => {
                    QuantizedTensor::Q4K(parse_q4_k_blocks(&entry.name, shape, &entry.payload)?)
                }
                other => bail!("unsupported .btq format tag {other}"),
            };
            Ok(tensor)
        }
        other => bail!("tensor `{}` has unsupported kind {other}", entry.name),
    }
}

#[allow(dead_code)] // Public API kept for tests and callers that need dense tensors.
fn dequantize_tensor(name: &str, tensor: &QuantizedTensor) -> Result<Tensor> {
    let label = match tensor {
        QuantizedTensor::F32(_) => "F32",
        QuantizedTensor::Q8_0(_) => "Q8_0",
        QuantizedTensor::Q4_0(_) => "Q4_0",
        QuantizedTensor::Q4K(_) => "Q4_K",
    };
    tensor
        .dequantize()
        .with_context(|| format!("failed to dequantize {label} tensor `{name}`"))
}

/// Decode all raw and quantized tensors in a `.btq` artifact back into named
/// [`QuantizedTensor`] values without dequantizing quantized blocks.
pub fn decode_artifact_quantized_tensors(
    artifact: &QuantArtifact,
) -> Result<BTreeMap<String, QuantizedTensor>> {
    let mut tensors = BTreeMap::new();
    for entry in &artifact.tensors {
        if tensors.contains_key(&entry.name) {
            bail!("duplicate tensor `{}` in .btq artifact", entry.name);
        }
        let tensor = decode_entry_quantized(entry, artifact.format_tag)
            .with_context(|| format!("failed to decode tensor `{}`", entry.name))?;
        tensors.insert(entry.name.clone(), tensor);
    }
    Ok(tensors)
}

/// Decode all quantized/raw tensors in a `.btq` artifact back into named CPU F32 tensors.
#[allow(dead_code)] // Public API kept for tests and callers that need dense tensors.
pub fn decode_artifact_tensors(artifact: &QuantArtifact) -> Result<BTreeMap<String, Tensor>> {
    let quantized = decode_artifact_quantized_tensors(artifact)?;
    let mut tensors = BTreeMap::new();
    for (name, tensor) in quantized {
        let tensor = match tensor {
            QuantizedTensor::F32(inner) => inner,
            other => dequantize_tensor(&name, &other)
                .with_context(|| format!("failed to decode tensor `{name}`"))?,
        };
        tensors.insert(name, tensor);
    }
    Ok(tensors)
}

fn write_atomic(output: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create output directory {}", parent.display()))?;
    }

    let file_name = output
        .file_name()
        .and_then(|name| name.to_str())
        .with_context(|| format!("output path {} has no valid file name", output.display()))?;
    let temp_path = output.with_file_name(format!("{file_name}.tmp-{}", std::process::id()));

    let result = (|| -> Result<()> {
        let file = fs::File::create(&temp_path)
            .with_context(|| format!("failed to create temporary file {}", temp_path.display()))?;
        let mut writer = BufWriter::new(file);
        writer
            .write_all(bytes)
            .with_context(|| format!("failed to write temporary file {}", temp_path.display()))?;
        writer
            .flush()
            .with_context(|| format!("failed to flush temporary file {}", temp_path.display()))?;
        writer
            .get_ref()
            .sync_all()
            .with_context(|| format!("failed to sync temporary file {}", temp_path.display()))?;
        drop(writer);
        fs::rename(&temp_path, output).with_context(|| {
            format!(
                "failed to move temporary file {} to {}",
                temp_path.display(),
                output.display()
            )
        })?;
        Ok(())
    })();

    if result.is_err() {
        let _ = fs::remove_file(&temp_path);
    }
    result
}

fn artifact_metadata(input: &Path, st: &MmapSafetensors) -> Result<BTreeMap<String, String>> {
    let mut metadata = st.metadata().clone();
    if !metadata.contains_key(MODEL_CONFIG_METADATA_KEY)
        && let Ok(config) = infer_model_config(input)
    {
        config
            .insert_safetensors_metadata(&mut metadata)
            .map_err(anyhow::Error::from)
            .context("failed to embed inferred model config metadata")?;
    }
    Ok(metadata)
}

/// Quantize a `.safetensors` checkpoint into a self-contained `.btq` artifact.
pub fn run_quantize(args: &QuantizeArgs) -> Result<()> {
    let (format, format_tag, method_label) = resolve_method(args.method);
    let resolved_input = crate::model_io::resolve_model_spec(&args.input)?;
    let input_path = resolved_input.weights_path;

    let st = MmapSafetensors::open(&input_path)
        .with_context(|| format!("failed to open safetensors input {}", input_path.display()))?;
    if st.tensors().is_empty() {
        bail!(
            "safetensors input {} contains no tensors",
            input_path.display()
        );
    }

    let metadata = artifact_metadata(&input_path, &st)?;

    let mut entries: Vec<QuantArtifactEntry> = Vec::with_capacity(st.tensors().len());
    let mut quantized_count = 0usize;
    let mut raw_count = 0usize;
    let mut original_bytes = 0u64;
    let mut quantized_bytes = 0u64;
    let mut quality = QualityStats::default();

    // `st.tensors()` is a `BTreeMap`, so iteration is already in sorted name order.
    for (name, info) in st.tensors() {
        let tensor = st
            .load_tensor_f32(name)
            .with_context(|| format!("failed to load tensor `{name}`"))?;
        let numel = tensor.numel();
        original_bytes += (numel as u64) * 4;
        let dims = info.shape.clone();

        if is_quantizable(&dims, format) {
            let quantized = QuantizedTensor::quantize(&tensor, format).with_context(|| {
                format!("failed to quantize tensor `{name}` with {method_label}")
            })?;
            let payload = encode_quantized_payload(&quantized).with_context(|| {
                format!("quantizer returned unquantized tensor for `{name}` despite aligned shape")
            })?;

            let dequantized = quantized
                .dequantize()
                .with_context(|| format!("failed to dequantize tensor `{name}`"))?;
            let original = tensor.to_vec_f32()?;
            let reconstructed = dequantized.to_vec_f32()?;
            if let Some(cosine) = cosine_similarity_f64(&original, &reconstructed) {
                quality.record(cosine);
            }

            quantized_bytes += payload.len() as u64;
            quantized_count += 1;
            entries.push(QuantArtifactEntry {
                name: name.clone(),
                dims,
                kind: KIND_QUANTIZED,
                payload,
            });
        } else {
            let payload = encode_raw_payload(&tensor)
                .with_context(|| format!("failed to encode raw tensor `{name}`"))?;
            quantized_bytes += payload.len() as u64;
            raw_count += 1;
            entries.push(QuantArtifactEntry {
                name: name.clone(),
                dims,
                kind: KIND_RAW_F32,
                payload,
            });
        }
    }

    let serialized = serialize_artifact(format_tag, &metadata, &entries)?;
    write_atomic(&args.output, &serialized).with_context(|| {
        format!(
            "failed to write quantized artifact {}",
            args.output.display()
        )
    })?;

    let ratio = if quantized_bytes == 0 {
        0.0
    } else {
        original_bytes as f64 / quantized_bytes as f64
    };

    println!("Quantized {}", args.input.display());
    println!("Method:           {method_label} (tag={format_tag})");
    println!(
        "Tensors:          {} total ({} quantized, {} raw)",
        entries.len(),
        quantized_count,
        raw_count
    );
    println!("Original bytes:   {original_bytes}");
    println!("Quantized bytes:  {quantized_bytes}");
    println!("Compression:      {ratio:.2}x");
    if quality.count > 0 {
        println!(
            "Cosine similarity: min={:.6}, mean={:.6} ({} quantized tensors)",
            quality.min,
            quality.mean(),
            quality.count
        );
    } else {
        println!("Cosine similarity: n/a (no quantized tensors)");
    }
    println!("Output:           {}", args.output.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::time::{SystemTime, UNIX_EPOCH};

    use bitos_ai_core::{DType, Device, Shape, Tensor};
    use bitos_ai_model::{
        MODEL_CONFIG_METADATA_KEY, MmapSafetensors, ModelConfig, TransformerLM, save_safetensors,
    };
    use bitos_ai_quant::{
        BlockQ4_0, BlockQ4K, BlockQ8_0, Q4_0Tensor, Q4KTensor, Q8_0Tensor, QuantizedTensor,
    };

    use super::*;

    struct TempDirectory {
        path: PathBuf,
    }

    impl TempDirectory {
        fn new(tag: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let path = std::env::temp_dir().join(format!(
                "bitos_ai_cmd_quantize_{tag}_{}_{nanos}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDirectory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = f64::from(x);
            let yf = f64::from(y);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    fn build_source(dir: &Path) -> PathBuf {
        let path = dir.join("source.safetensors");
        let q_proj = Tensor::randn([64, 64], 42, DType::F32, Device::Cpu).unwrap();
        let gate_proj = Tensor::randn([32, 32], 7, DType::F32, Device::Cpu).unwrap();
        let norm = Tensor::from_slice(&[1.0f32; 64], [64]).unwrap();
        let tiny = Tensor::randn([4, 16], 3, DType::F32, Device::Cpu).unwrap();
        let tensors = vec![
            ("model.layers.0.attn.q_proj.weight".to_owned(), &q_proj),
            ("model.layers.0.ffn.gate_proj.weight".to_owned(), &gate_proj),
            ("model.norm.weight".to_owned(), &norm),
            ("tiny.aligned.2d".to_owned(), &tiny),
        ];
        save_safetensors(&path, &tensors, &BTreeMap::new()).unwrap();
        path
    }

    fn decode_q8(entry: &QuantArtifactEntry) -> Q8_0Tensor {
        let blocks: Vec<BlockQ8_0> = entry
            .payload
            .as_chunks::<{ BlockQ8_0::BYTE_SIZE }>()
            .0
            .iter()
            .map(|chunk| {
                let scale_f16 = u16::from_le_bytes([chunk[0], chunk[1]]);
                let mut quants = [0i8; 32];
                for (dst, &src) in quants.iter_mut().zip(&chunk[2..]) {
                    *dst = src.cast_signed();
                }
                BlockQ8_0 { scale_f16, quants }
            })
            .collect();
        Q8_0Tensor::from_blocks(Shape::new(entry.dims.clone()), blocks).unwrap()
    }

    fn decode_q4(entry: &QuantArtifactEntry) -> Q4_0Tensor {
        let blocks: Vec<BlockQ4_0> = entry
            .payload
            .as_chunks::<{ BlockQ4_0::BYTE_SIZE }>()
            .0
            .iter()
            .map(|chunk| {
                let scale_f16 = u16::from_le_bytes([chunk[0], chunk[1]]);
                let mut packed = [0u8; 16];
                packed.copy_from_slice(&chunk[2..]);
                BlockQ4_0 { scale_f16, packed }
            })
            .collect();
        Q4_0Tensor::from_blocks(Shape::new(entry.dims.clone()), blocks).unwrap()
    }

    fn decode_q4k(entry: &QuantArtifactEntry) -> Q4KTensor {
        let blocks: Vec<BlockQ4K> = entry
            .payload
            .as_chunks::<{ BlockQ4K::BYTE_SIZE }>()
            .0
            .iter()
            .map(|chunk| {
                let d_f16 = u16::from_le_bytes([chunk[0], chunk[1]]);
                let dmin_f16 = u16::from_le_bytes([chunk[2], chunk[3]]);
                let mut scales = [0u8; 12];
                scales.copy_from_slice(&chunk[4..16]);
                let mut qs = [0u8; 128];
                qs.copy_from_slice(&chunk[16..144]);
                BlockQ4K {
                    d_f16,
                    dmin_f16,
                    scales,
                    qs,
                }
            })
            .collect();
        Q4KTensor::from_blocks(Shape::new(entry.dims.clone()), blocks).unwrap()
    }

    #[test]
    fn quantize_q8_0_writes_valid_artifact_with_expected_layout_and_accuracy() {
        let dir = TempDirectory::new("q8");
        let source = build_source(dir.path());
        let output = dir.path().join("model-q8.btq");

        run_quantize(&QuantizeArgs {
            input: source.clone(),
            output: output.clone(),
            method: QuantMethodArg::Q8_0,
        })
        .unwrap();

        assert!(output.exists());
        let artifact = read_artifact(&output).unwrap();
        assert_eq!(artifact.format_tag, FORMAT_TAG_Q8_0);
        let names: Vec<&str> = artifact.tensors.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "model.layers.0.attn.q_proj.weight",
                "model.layers.0.ffn.gate_proj.weight",
                "model.norm.weight",
                "tiny.aligned.2d",
            ]
        );

        let q_proj = &artifact.tensors[0];
        assert_eq!(q_proj.dims, vec![64, 64]);
        assert_eq!(q_proj.kind, KIND_QUANTIZED);
        assert_eq!(q_proj.payload.len(), (64 * 64 / 32) * BlockQ8_0::BYTE_SIZE);

        let gate_proj = &artifact.tensors[1];
        assert_eq!(gate_proj.dims, vec![32, 32]);
        assert_eq!(gate_proj.kind, KIND_QUANTIZED);
        assert_eq!(
            gate_proj.payload.len(),
            (32 * 32 / 32) * BlockQ8_0::BYTE_SIZE
        );

        let norm = &artifact.tensors[2];
        assert_eq!(norm.kind, KIND_RAW_F32);
        assert_eq!(norm.payload.len(), 64 * 4);
        let norm_vals: Vec<f32> = norm
            .payload
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        assert_eq!(norm_vals, vec![1.0f32; 64]);

        let tiny = &artifact.tensors[3];
        assert_eq!(tiny.dims, vec![4, 16]);
        assert_eq!(tiny.kind, KIND_RAW_F32);
        assert_eq!(tiny.payload.len(), 4 * 16 * 4);

        let st = MmapSafetensors::open(&source).unwrap();
        for (entry, source_name) in [
            (q_proj, "model.layers.0.attn.q_proj.weight"),
            (gate_proj, "model.layers.0.ffn.gate_proj.weight"),
        ] {
            let original = st.load_tensor_f32(source_name).unwrap();
            let decoded = decode_q8(entry);
            let dequantized = decoded.dequantize().unwrap();
            let sim = cosine(
                original.as_f32_slice().unwrap(),
                dequantized.as_f32_slice().unwrap(),
            );
            assert!(sim > 0.999, "Q8_0 cosine {sim} too low for {source_name}");
        }
    }

    #[test]
    fn resolve_method_maps_q4k_to_real_q4k_format() {
        let (format, tag, label) = resolve_method(QuantMethodArg::Q4K);
        assert_eq!(format, QuantFormat::Q4K);
        assert_eq!(tag, FORMAT_TAG_Q4_K);
        assert_eq!(label, "Q4_K");
        let (format, tag, label) = resolve_method(QuantMethodArg::Q4_0);
        assert_eq!(format, QuantFormat::Q4_0);
        assert_eq!(tag, FORMAT_TAG_Q4_0);
        assert_eq!(label, "Q4_0");
    }

    #[test]
    fn quantize_q4_0_and_q4k_set_format_tags_and_sizes() {
        let dir = TempDirectory::new("q4_0");
        let source = build_source(dir.path());
        let output = dir.path().join("model-q4.btq");

        run_quantize(&QuantizeArgs {
            input: source.clone(),
            output: output.clone(),
            method: QuantMethodArg::Q4_0,
        })
        .unwrap();

        let artifact = read_artifact(&output).unwrap();
        assert_eq!(artifact.format_tag, FORMAT_TAG_Q4_0);
        assert_eq!(artifact.tensors.len(), 4);

        let q_proj = &artifact.tensors[0];
        let gate_proj = &artifact.tensors[1];
        assert_eq!(q_proj.kind, KIND_QUANTIZED);
        assert_eq!(q_proj.payload.len(), (64 * 64 / 32) * BlockQ4_0::BYTE_SIZE);
        assert_eq!(gate_proj.kind, KIND_QUANTIZED);
        assert_eq!(
            gate_proj.payload.len(),
            (32 * 32 / 32) * BlockQ4_0::BYTE_SIZE
        );
        assert_eq!(artifact.tensors[2].kind, KIND_RAW_F32);
        assert_eq!(artifact.tensors[3].kind, KIND_RAW_F32);

        let st = MmapSafetensors::open(&source).unwrap();
        for (entry, source_name) in [
            (q_proj, "model.layers.0.attn.q_proj.weight"),
            (gate_proj, "model.layers.0.ffn.gate_proj.weight"),
        ] {
            let original = st.load_tensor_f32(source_name).unwrap();
            let decoded = decode_q4(entry);
            let dequantized = decoded.dequantize().unwrap();
            let sim = cosine(
                original.as_f32_slice().unwrap(),
                dequantized.as_f32_slice().unwrap(),
            );
            assert!(sim > 0.98, "Q4 cosine {sim} too low for {source_name}");
        }

        // The shared fixture has no inner dimension divisible by 256, so Q4_K leaves
        // every tensor raw `F32` while still recording the Q4_K format tag.
        let dir_q4k = TempDirectory::new("q4k_unaligned");
        let source_q4k = build_source(dir_q4k.path());
        let output_q4k = dir_q4k.path().join("model-q4k.btq");
        run_quantize(&QuantizeArgs {
            input: source_q4k,
            output: output_q4k.clone(),
            method: QuantMethodArg::Q4K,
        })
        .unwrap();
        let artifact_q4k = read_artifact(&output_q4k).unwrap();
        assert_eq!(artifact_q4k.format_tag, FORMAT_TAG_Q4_K);
        assert_eq!(artifact_q4k.tensors.len(), 4);
        for entry in &artifact_q4k.tensors {
            assert_eq!(entry.kind, KIND_RAW_F32);
            let numel: usize = entry.dims.iter().product();
            assert_eq!(entry.payload.len(), numel * 4);
        }
    }

    #[test]
    fn quantize_q4k_quantizes_256_aligned_tensors_with_expected_sizes_and_accuracy() {
        let dir = TempDirectory::new("q4k_aligned");
        let source = dir.path().join("source-q4k.safetensors");
        let aligned_a = Tensor::randn([32, 256], 42, DType::F32, Device::Cpu).unwrap();
        let aligned_b = Tensor::randn([8, 512], 7, DType::F32, Device::Cpu).unwrap();
        let unaligned = Tensor::randn([64, 64], 9, DType::F32, Device::Cpu).unwrap();
        let norm = Tensor::from_slice(&[1.0f32; 256], [256]).unwrap();
        let tensors = vec![
            ("a.aligned.weight".to_owned(), &aligned_a),
            ("b.aligned.weight".to_owned(), &aligned_b),
            ("c.unaligned.weight".to_owned(), &unaligned),
            ("z.norm.weight".to_owned(), &norm),
        ];
        save_safetensors(&source, &tensors, &BTreeMap::new()).unwrap();
        let output = dir.path().join("model-q4k.btq");

        run_quantize(&QuantizeArgs {
            input: source.clone(),
            output: output.clone(),
            method: QuantMethodArg::Q4K,
        })
        .unwrap();

        let artifact = read_artifact(&output).unwrap();
        assert_eq!(artifact.format_tag, FORMAT_TAG_Q4_K);
        assert_eq!(artifact.tensors.len(), 4);

        let a = &artifact.tensors[0];
        assert_eq!(a.dims, vec![32, 256]);
        assert_eq!(a.kind, KIND_QUANTIZED);
        assert_eq!(a.payload.len(), (32 * 256 / 256) * BlockQ4K::BYTE_SIZE);

        let b = &artifact.tensors[1];
        assert_eq!(b.dims, vec![8, 512]);
        assert_eq!(b.kind, KIND_QUANTIZED);
        assert_eq!(b.payload.len(), (8 * 512 / 256) * BlockQ4K::BYTE_SIZE);

        let c = &artifact.tensors[2];
        assert_eq!(c.kind, KIND_RAW_F32);
        assert_eq!(c.payload.len(), 64 * 64 * 4);

        let z = &artifact.tensors[3];
        assert_eq!(z.kind, KIND_RAW_F32);
        assert_eq!(z.payload.len(), 256 * 4);

        let st = MmapSafetensors::open(&source).unwrap();
        for (entry, source_name) in [(a, "a.aligned.weight"), (b, "b.aligned.weight")] {
            let original = st.load_tensor_f32(source_name).unwrap();
            let decoded = decode_q4k(entry);
            let dequantized = decoded.dequantize().unwrap();
            let sim = cosine(
                original.as_f32_slice().unwrap(),
                dequantized.as_f32_slice().unwrap(),
            );
            assert!(sim > 0.97, "Q4_K cosine {sim} too low for {source_name}");
        }
    }

    #[test]
    fn errors_on_missing_and_invalid_inputs_and_directory_output() {
        let dir = TempDirectory::new("errors");

        let missing = dir.path().join("missing.safetensors");
        let err = run_quantize(&QuantizeArgs {
            input: missing,
            output: dir.path().join("out.btq"),
            method: QuantMethodArg::Q8_0,
        });
        assert!(err.is_err());

        let invalid = dir.path().join("invalid.safetensors");
        fs::write(&invalid, b"this is not a safetensors file").unwrap();
        let err = run_quantize(&QuantizeArgs {
            input: invalid,
            output: dir.path().join("out2.btq"),
            method: QuantMethodArg::Q8_0,
        });
        assert!(err.is_err());

        let source = build_source(dir.path());
        let output_dir = dir.path().join("output_is_directory");
        fs::create_dir_all(&output_dir).unwrap();
        let err = run_quantize(&QuantizeArgs {
            input: source,
            output: output_dir,
            method: QuantMethodArg::Q4_0,
        });
        assert!(err.is_err());
    }

    #[test]
    fn read_artifact_rejects_corrupt_magic_and_truncated_payload() {
        let dir = TempDirectory::new("corrupt");
        let source = build_source(dir.path());
        let output = dir.path().join("model.btq");
        run_quantize(&QuantizeArgs {
            input: source,
            output: output.clone(),
            method: QuantMethodArg::Q8_0,
        })
        .unwrap();

        let bytes = fs::read(&output).unwrap();

        let bad_magic_path = dir.path().join("bad_magic.btq");
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        fs::write(&bad_magic_path, &bad_magic).unwrap();
        assert!(read_artifact(&bad_magic_path).is_err());

        let bad_version_path = dir.path().join("bad_version.btq");
        let mut bad_version = bytes.clone();
        bad_version[4..8].copy_from_slice(&99u32.to_le_bytes());
        fs::write(&bad_version_path, &bad_version).unwrap();
        assert!(read_artifact(&bad_version_path).is_err());

        let bad_tag_path = dir.path().join("bad_tag.btq");
        let mut bad_tag = bytes.clone();
        bad_tag[8] = 9;
        fs::write(&bad_tag_path, &bad_tag).unwrap();
        assert!(read_artifact(&bad_tag_path).is_err());

        let truncated_path = dir.path().join("truncated.btq");
        fs::write(&truncated_path, &bytes[..bytes.len() - 7]).unwrap();
        assert!(read_artifact(&truncated_path).is_err());

        let trailing_path = dir.path().join("trailing.btq");
        let mut trailing = bytes.clone();
        trailing.push(0);
        fs::write(&trailing_path, &trailing).unwrap();
        assert!(read_artifact(&trailing_path).is_err());

        assert!(read_artifact(&dir.path().join("does_not_exist.btq")).is_err());
    }
    fn roundtrip_config() -> ModelConfig {
        ModelConfig {
            vocab_size: 64,
            d_model: 256,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 256,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    fn build_checkpoint(dir: &Path) -> (PathBuf, ModelConfig, TransformerLM) {
        let config = roundtrip_config();
        let model = TransformerLM::new(config.clone(), 17).unwrap();
        let mut metadata = BTreeMap::new();
        metadata.insert("license".to_owned(), "Apache-2.0".to_owned());
        config.insert_safetensors_metadata(&mut metadata).unwrap();
        let path = dir.join("model.safetensors");
        model.save_safetensors(&path, &metadata).unwrap();
        (path, config, model)
    }

    #[test]
    fn parse_v1_artifact_without_metadata_is_backward_compatible() {
        let values = [1.5f32, -2.0, 0.25, 3.0];
        let mut payload = Vec::new();
        for value in values {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        let name = "legacy.weight";
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        push_u32(&mut bytes, 1);
        bytes.push(FORMAT_TAG_Q8_0);
        push_u32(&mut bytes, 1);
        push_u32(&mut bytes, name.len() as u32);
        bytes.extend_from_slice(name.as_bytes());
        push_u32(&mut bytes, 2);
        push_u64(&mut bytes, 2);
        push_u64(&mut bytes, 2);
        bytes.push(KIND_RAW_F32);
        push_u64(&mut bytes, payload.len() as u64);
        bytes.extend_from_slice(&payload);

        let artifact = parse_artifact(&bytes).unwrap();
        assert_eq!(artifact.format_tag, FORMAT_TAG_Q8_0);
        assert!(artifact.metadata.is_empty());
        assert_eq!(artifact.tensors.len(), 1);
        assert_eq!(artifact.tensors[0].name, name);
        assert_eq!(artifact.tensors[0].dims, vec![2, 2]);
        assert_eq!(artifact.tensors[0].payload, payload);
        let tensors = decode_artifact_tensors(&artifact).unwrap();
        assert_eq!(tensors["legacy.weight"].as_f32_slice().unwrap(), &values);
        let quantized = decode_artifact_quantized_tensors(&artifact).unwrap();
        assert!(matches!(
            quantized["legacy.weight"],
            QuantizedTensor::F32(_)
        ));
        assert_eq!(
            quantized["legacy.weight"]
                .dequantize()
                .unwrap()
                .as_f32_slice()
                .unwrap(),
            &values
        );
    }

    #[test]
    fn decode_artifact_quantized_tensors_preserves_formats_and_matches_dense_decode() {
        let dir = TempDirectory::new("quantized_map");
        let (source, _config, _original) = build_checkpoint(dir.path());

        for (method, tag) in [
            (QuantMethodArg::Q8_0, FORMAT_TAG_Q8_0),
            (QuantMethodArg::Q4_0, FORMAT_TAG_Q4_0),
            (QuantMethodArg::Q4K, FORMAT_TAG_Q4_K),
        ] {
            let output = dir.path().join(format!("model-{tag}.btq"));
            run_quantize(&QuantizeArgs {
                input: source.clone(),
                output: output.clone(),
                method,
            })
            .unwrap();
            let artifact = read_artifact(&output).unwrap();
            let quantized = decode_artifact_quantized_tensors(&artifact).unwrap();
            let dense = decode_artifact_tensors(&artifact).unwrap();
            assert_eq!(quantized.len(), dense.len());
            assert_eq!(quantized.len(), artifact.tensors.len());

            let mut saw_expected_quantized = false;
            let mut saw_raw = false;
            for (name, tensor) in &quantized {
                match (tag, tensor) {
                    (FORMAT_TAG_Q8_0, QuantizedTensor::Q8_0(_))
                    | (FORMAT_TAG_Q4_0, QuantizedTensor::Q4_0(_))
                    | (FORMAT_TAG_Q4_K, QuantizedTensor::Q4K(_)) => {
                        saw_expected_quantized = true;
                    }
                    (_, QuantizedTensor::F32(_)) => saw_raw = true,
                    _ => panic!("unexpected quantized tensor variant for tag {tag} on `{name}`"),
                }
                let dequantized = tensor.dequantize().unwrap();
                let dense_tensor = &dense[name];
                assert_eq!(dequantized.dims(), dense_tensor.dims());
                assert_eq!(
                    dequantized.to_vec_f32().unwrap(),
                    dense_tensor.to_vec_f32().unwrap(),
                    "dequantized values differ for `{name}`"
                );
            }
            assert!(
                saw_expected_quantized,
                "expected quantized tensors for tag {tag}"
            );
            assert!(saw_raw, "expected raw norm tensors for tag {tag}");
        }
    }

    #[test]
    fn quantize_embeds_model_config_metadata_and_roundtrips_models() {
        let dir = TempDirectory::new("roundtrip");
        let (source, config, original) = build_checkpoint(dir.path());
        let probe = [1usize, 7, 13, 21];
        let expected = original
            .forward(&probe, 1, probe.len())
            .unwrap()
            .data()
            .as_f32_slice()
            .unwrap()
            .to_vec();

        for (method, tag, min_cosine, max_diff_limit) in [
            (QuantMethodArg::Q8_0, FORMAT_TAG_Q8_0, 0.999, 0.05f32),
            (QuantMethodArg::Q4_0, FORMAT_TAG_Q4_0, 0.96, 0.5),
            (QuantMethodArg::Q4K, FORMAT_TAG_Q4_K, 0.97, 0.5),
        ] {
            let output = dir.path().join(format!("roundtrip-{tag}.btq"));
            run_quantize(&QuantizeArgs {
                input: source.clone(),
                output: output.clone(),
                method,
            })
            .unwrap();

            let raw_bytes = fs::read(&output).unwrap();
            assert_eq!(
                u32::from_le_bytes(raw_bytes[4..8].try_into().unwrap()),
                ARTIFACT_VERSION
            );
            assert_eq!(raw_bytes[8], tag);

            let artifact = read_artifact(&output).unwrap();
            assert_eq!(artifact.format_tag, tag);
            assert_eq!(
                artifact.metadata.get("license").map(String::as_str),
                Some("Apache-2.0")
            );
            assert_eq!(
                artifact
                    .metadata
                    .get(MODEL_CONFIG_METADATA_KEY)
                    .map(String::as_str),
                Some(config.to_metadata_json().unwrap().as_str())
            );
            assert_eq!(artifact_model_config(&artifact).unwrap(), config);
            assert_eq!(artifact.tensors.len(), 11);
            let quantized = artifact
                .tensors
                .iter()
                .filter(|entry| entry.kind == KIND_QUANTIZED)
                .count();
            assert_eq!(quantized, 8);
            assert_eq!(artifact.tensors.len() - quantized, 3);

            let tensors = decode_artifact_tensors(&artifact).unwrap();
            assert_eq!(tensors.len(), 11);
            assert_eq!(tensors["model.norm.weight"].dims(), &[256]);
            assert_eq!(
                tensors["model.layers.0.mlp.down_proj.weight"].dims(),
                &[256, 256]
            );
            let rebuilt = TransformerLM::from_tensors(config.clone(), &tensors).unwrap();

            let actual = rebuilt
                .forward(&probe, 1, probe.len())
                .unwrap()
                .data()
                .as_f32_slice()
                .unwrap()
                .to_vec();
            assert!(actual.iter().all(|value| value.is_finite()));
            let sim = cosine(&expected, &actual);
            let max_diff = expected
                .iter()
                .zip(&actual)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("roundtrip tag={tag}: logits cosine={sim:.6}, max_abs_diff={max_diff:.6}");
            assert!(
                sim > min_cosine,
                "tag {tag} logits cosine {sim} below {min_cosine}"
            );
            assert!(
                max_diff < max_diff_limit,
                "tag {tag} max diff {max_diff} above {max_diff_limit}"
            );
        }
    }

    #[test]
    fn decode_helpers_report_corrupt_and_missing_metadata_errors() {
        let dir = TempDirectory::new("decode_errors");
        let source = build_source(dir.path());
        let output = dir.path().join("source.btq");
        run_quantize(&QuantizeArgs {
            input: source,
            output: output.clone(),
            method: QuantMethodArg::Q8_0,
        })
        .unwrap();
        let artifact = read_artifact(&output).unwrap();
        assert!(artifact.metadata.is_empty());
        let err = artifact_model_config(&artifact).unwrap_err();
        assert!(format!("{err:#}").contains("model config metadata"));

        // Every tensor decodes for the valid artifact, with quantized/raw shapes preserved.
        let tensors = decode_artifact_tensors(&artifact).unwrap();
        assert_eq!(
            tensors["model.layers.0.attn.q_proj.weight"].dims(),
            &[64, 64]
        );
        assert_eq!(tensors["tiny.aligned.2d"].dims(), &[4, 16]);

        // Wrong payload length for a quantized entry.
        let mut bad_len = artifact.clone();
        bad_len.tensors[0].payload.push(0);
        let err = decode_artifact_tensors(&bad_len).unwrap_err();
        let rendered = format!("{err:#}");
        assert!(rendered.contains("payload"), "unexpected error: {rendered}");
        assert!(rendered.contains("model.layers.0.attn.q_proj.weight"));

        // Unaligned quantized shape.
        let mut unaligned = artifact.clone();
        unaligned.tensors[0].dims = vec![64, 63];
        let err = decode_artifact_tensors(&unaligned).unwrap_err();
        assert!(format!("{err:#}").contains("not aligned"));

        // Raw tensor payload length mismatch.
        let mut bad_raw = artifact.clone();
        bad_raw.tensors[2].payload.truncate(3);
        let err = decode_artifact_tensors(&bad_raw).unwrap_err();
        assert!(format!("{err:#}").contains("expected 256 bytes"));

        // Unknown kind and duplicate names.
        let mut bad_kind = artifact.clone();
        bad_kind.tensors[0].kind = 9;
        let err = decode_artifact_tensors(&bad_kind).unwrap_err();
        assert!(format!("{err:#}").contains("unsupported kind"));
        let mut duplicate = artifact;
        duplicate.tensors.push(duplicate.tensors[0].clone());
        let err = decode_artifact_tensors(&duplicate).unwrap_err();
        assert!(format!("{err:#}").contains("duplicate tensor"));

        // Invalid model config metadata JSON.
        let mut bad_metadata = BTreeMap::new();
        bad_metadata.insert(MODEL_CONFIG_METADATA_KEY.to_owned(), "not-json".to_owned());
        let artifact = QuantArtifact {
            format_tag: FORMAT_TAG_Q8_0,
            metadata: bad_metadata,
            tensors: Vec::new(),
        };
        assert!(artifact_model_config(&artifact).is_err());

        // Corrupt metadata JSON encoding is rejected by the parser.
        let valid_bytes = fs::read(&output).unwrap();
        let metadata_len = u32::from_le_bytes(valid_bytes[13..17].try_into().unwrap()) as usize;
        let mut corrupt_metadata = valid_bytes.clone();
        let metadata_start = 17;
        corrupt_metadata[metadata_start..metadata_start + metadata_len].fill(b'x');
        assert!(parse_artifact(&corrupt_metadata).is_err());
    }

    #[test]
    fn mapped_artifact_reads_quantized_blocks_zero_copy_and_matches_owned() {
        let dir = TempDirectory::new("mapped");
        let source = build_source(dir.path());
        let output = dir.path().join("model-mapped.btq");
        run_quantize(&QuantizeArgs {
            input: source,
            output: output.clone(),
            method: QuantMethodArg::Q8_0,
        })
        .unwrap();

        let mapped = MappedArtifact::open(&output).unwrap();
        let (map_start, map_end) = mapped.mapped_range();
        let tensors = mapped.decode_quantized_tensors().unwrap();
        let q_proj = tensors.get("model.layers.0.attn.q_proj.weight").unwrap();
        let QuantizedTensor::Q8_0(q8) = q_proj else {
            panic!("expected Q8_0 tensor");
        };
        assert!(q8.is_mapped(), "v3 payloads must be mapped zero-copy");
        let block_ptr = q8.blocks().as_ptr() as usize;
        assert!(
            block_ptr >= map_start && block_ptr < map_end,
            "mapped quantized blocks must lie inside the artifact mmap"
        );
        let norm = tensors.get("model.norm.weight").unwrap();
        let QuantizedTensor::F32(norm) = norm else {
            panic!("expected raw F32 norm");
        };
        assert!(norm.storage().is_mapped());
        let norm_ptr = norm.as_f32_slice().unwrap().as_ptr() as usize;
        assert!(norm_ptr >= map_start && norm_ptr < map_end);

        let owned_artifact = read_artifact(&output).unwrap();
        let owned = decode_artifact_quantized_tensors(&owned_artifact).unwrap();
        let act = Tensor::randn([2, 64], 5, DType::F32, Device::Cpu).unwrap();
        let mapped_out = q_proj.matmul_f32(&act).unwrap();
        let owned_out = owned
            .get("model.layers.0.attn.q_proj.weight")
            .unwrap()
            .matmul_f32(&act)
            .unwrap();
        assert_eq!(
            mapped_out.as_f32_slice().unwrap(),
            owned_out.as_f32_slice().unwrap()
        );
    }
}
