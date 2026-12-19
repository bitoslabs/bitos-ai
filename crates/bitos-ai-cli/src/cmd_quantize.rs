//! `bitos-ai quantize` — post-training weight quantization to `.btq` artifacts (T-07.4 / T-08.4).
//!
//! Reads a `.safetensors` checkpoint, quantizes aligned rank >= 2 weight matrices with
//! `Q8_0` / `Q4_0` (32-element blocks) or GGUF-layout `Q4_K` (256-element super-blocks),
//! keeps unaligned or rank < 2 tensors raw `F32`, and writes a self-contained `.btq` file.

use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result, bail};
use bitos_ai_model::MmapSafetensors;
use bitos_ai_quant::{Q4K_BLOCK_SIZE, QuantFormat, QuantizedTensor};

use crate::cli::{QuantMethodArg, QuantizeArgs};

const MAGIC: &[u8; 4] = b"BTQ1";
const ARTIFACT_VERSION: u32 = 1;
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
#[allow(dead_code)] // Public helper API used by tests/future loaders.
pub struct QuantArtifact {
    pub format_tag: u8,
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

fn serialize_artifact(format_tag: u8, entries: &[QuantArtifactEntry]) -> Result<Vec<u8>> {
    let tensor_count: u32 = entries
        .len()
        .try_into()
        .context("tensor count exceeds u32::MAX")?;

    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    push_u32(&mut out, ARTIFACT_VERSION);
    out.push(format_tag);
    push_u32(&mut out, tensor_count);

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
        out.extend_from_slice(&entry.payload);
    }

    Ok(out)
}

#[allow(dead_code)] // Public artifact read-back helpers used by tests/future loaders.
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

#[allow(dead_code)]
fn read_u32(data: &[u8], cursor: &mut usize, what: &str) -> Result<u32> {
    let raw = take(data, cursor, 4, what)?;
    let bytes: [u8; 4] = raw.try_into().context("internal slice length mismatch")?;
    Ok(u32::from_le_bytes(bytes))
}

#[allow(dead_code)]
fn read_u64(data: &[u8], cursor: &mut usize, what: &str) -> Result<u64> {
    let raw = take(data, cursor, 8, what)?;
    let bytes: [u8; 8] = raw.try_into().context("internal slice length mismatch")?;
    Ok(u64::from_le_bytes(bytes))
}

/// Parse and validate a `.btq` artifact written by [`run_quantize`].
#[allow(dead_code)]
pub fn read_artifact(path: &Path) -> Result<QuantArtifact> {
    let data = fs::read(path)
        .with_context(|| format!("failed to read .btq artifact {}", path.display()))?;
    parse_artifact(&data).with_context(|| format!("invalid .btq artifact {}", path.display()))
}

#[allow(dead_code)]
fn parse_artifact(data: &[u8]) -> Result<QuantArtifact> {
    let mut cursor = 0usize;

    let magic = take(data, &mut cursor, 4, "magic")?;
    if magic != MAGIC {
        bail!("invalid .btq magic bytes: expected {MAGIC:?}, got {magic:?}");
    }

    let version = read_u32(data, &mut cursor, "version")?;
    if version != ARTIFACT_VERSION {
        bail!("unsupported .btq version {version} (expected {ARTIFACT_VERSION})");
    }

    let format_tag = take(data, &mut cursor, 1, "format tag")?[0];
    if !matches!(
        format_tag,
        FORMAT_TAG_Q8_0 | FORMAT_TAG_Q4_0 | FORMAT_TAG_Q4_K
    ) {
        bail!("unsupported .btq format tag {format_tag}");
    }

    let tensor_count = read_u32(data, &mut cursor, "tensor count")?;
    // Each entry needs at least 4 + 4 + 1 + 8 = 17 bytes; guard against absurd counts
    // before allocating capacity from untrusted input.
    let min_entry_bytes = 17usize;
    let remaining = data.len().saturating_sub(cursor);
    if (tensor_count as usize) > remaining / min_entry_bytes {
        bail!(
            "tensor count {tensor_count} exceeds maximum possible from {remaining} remaining bytes"
        );
    }

    let mut tensors = Vec::with_capacity(tensor_count as usize);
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
        let payload = take(data, &mut cursor, payload_len, "tensor payload")?.to_vec();

        tensors.push(QuantArtifactEntry {
            name,
            dims,
            kind,
            payload,
        });
    }

    if cursor != data.len() {
        bail!(
            "trailing {} bytes after last tensor entry",
            data.len() - cursor
        );
    }

    Ok(QuantArtifact {
        format_tag,
        tensors,
    })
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

/// Quantize a `.safetensors` checkpoint into a self-contained `.btq` artifact.
pub fn run_quantize(args: &QuantizeArgs) -> Result<()> {
    let (format, format_tag, method_label) = resolve_method(args.method);

    let st = MmapSafetensors::open(&args.input)
        .with_context(|| format!("failed to open safetensors input {}", args.input.display()))?;
    if st.tensors().is_empty() {
        bail!(
            "safetensors input {} contains no tensors",
            args.input.display()
        );
    }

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

    let serialized = serialize_artifact(format_tag, &entries)?;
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
    use bitos_ai_model::{MmapSafetensors, save_safetensors};
    use bitos_ai_quant::{BlockQ4_0, BlockQ4K, BlockQ8_0, Q4_0Tensor, Q4KTensor, Q8_0Tensor};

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
}
