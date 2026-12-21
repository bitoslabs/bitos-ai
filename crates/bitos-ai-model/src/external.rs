//! External open-weights model mapper (Llama / Gemma / Qwen2) and zero-copy `GGUF` reader (T-04.6).

use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use bitos_ai_core::{Shape, Tensor, TensorStorage};
use memmap2::Mmap;

use crate::error::{ModelError, ModelResult};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";

/// Supported external open-weights architectures sharing the RoPE + GQA + SwiGLU + RMSNorm family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExternalArch {
    Llama,
    Qwen2,
    Gemma,
}

impl ExternalArch {
    /// Parse an architecture name from HuggingFace `config.json` or GGUF `general.architecture`.
    pub fn from_name(name: &str) -> ModelResult<Self> {
        match name.to_ascii_lowercase().as_str() {
            "llama" | "llamaforcausallm" => Ok(Self::Llama),
            "qwen2" | "qwen2forcausallm" | "qwen3" => Ok(Self::Qwen2),
            "gemma" | "gemma2" | "gemmaforcausallm" => Ok(Self::Gemma),
            other => Err(ModelError::UnsupportedFormat(format!(
                "unsupported external architecture `{other}`"
            ))),
        }
    }

    /// Map a GGUF tensor name (e.g. `blk.0.attn_q.weight`) to the canonical BitOS/HuggingFace name.
    #[must_use]
    pub fn map_gguf_tensor_name(gguf_name: &str) -> Option<String> {
        match gguf_name {
            "token_embd.weight" => return Some("model.embed_tokens.weight".to_owned()),
            "output_norm.weight" => return Some("model.norm.weight".to_owned()),
            "output.weight" => return Some("lm_head.weight".to_owned()),
            _ => {}
        }

        let rest = gguf_name.strip_prefix("blk.")?;
        let (layer_str, suffix) = rest.split_once('.')?;
        let layer_idx: usize = layer_str.parse().ok()?;

        let mapped = match suffix {
            "attn_norm.weight" => "input_layernorm.weight",
            "attn_q.weight" => "self_attn.q_proj.weight",
            "attn_k.weight" => "self_attn.k_proj.weight",
            "attn_v.weight" => "self_attn.v_proj.weight",
            "attn_output.weight" => "self_attn.o_proj.weight",
            "ffn_norm.weight" => "post_attention_layernorm.weight",
            "ffn_gate.weight" => "mlp.gate_proj.weight",
            "ffn_up.weight" => "mlp.up_proj.weight",
            "ffn_down.weight" => "mlp.down_proj.weight",
            _ => return None,
        };

        Some(format!("model.layers.{layer_idx}.{mapped}"))
    }
}

/// Scalar metadata value parsed from a GGUF v2/v3 header.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    ArrayLen(usize),
}

/// Shared read-only bytes backing a zero-copy mapped tensor view.
pub type SharedTensorBytes = Arc<dyn AsRef<[u8]> + Send + Sync>;

/// Tensor descriptor parsed from a GGUF file header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    pub ggml_type: u32,
    pub offset: u64,
}

struct GgufBacking {
    mmap: Mmap,
}

impl AsRef<[u8]> for GgufBacking {
    fn as_ref(&self) -> &[u8] {
        &self.mmap
    }
}

/// Zero-copy `mmap`-backed GGUF v2/v3 header & tensor-index reader.
pub struct GgufReader {
    backing: Arc<GgufBacking>,
    data_offset: usize,
    pub version: u32,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: BTreeMap<String, GgufTensorInfo>,
}

/// Element count and serialized byte length of one GGML quantized storage block.
fn ggml_type_layout(ggml_type: u32) -> Option<(usize, usize)> {
    match ggml_type {
        0 => Some((1, 4)),      // F32
        1 => Some((1, 2)),      // F16
        2 => Some((32, 18)),    // Q4_0
        8 => Some((32, 34)),    // Q8_0
        12 => Some((256, 144)), // Q4_K
        _ => None,
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> ModelResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| ModelError::UnsupportedFormat("GGUF offset overflow".into()))?;
        if end > self.data.len() {
            return Err(ModelError::UnsupportedFormat(
                "unexpected EOF while reading GGUF header".into(),
            ));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> ModelResult<u8> {
        Ok(self.take(1)?[0])
    }

    fn read_u16(&mut self) -> ModelResult<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> ModelResult<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> ModelResult<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_string(&mut self) -> ModelResult<String> {
        let len = usize::try_from(self.read_u64()?)
            .map_err(|_| ModelError::UnsupportedFormat("GGUF string length overflow".into()))?;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|err| ModelError::UnsupportedFormat(format!("invalid UTF-8 in GGUF: {err}")))
    }

    fn read_value(&mut self, value_type: u32) -> ModelResult<GgufValue> {
        self.read_value_depth(value_type, 0)
    }

    fn read_value_depth(&mut self, value_type: u32, depth: usize) -> ModelResult<GgufValue> {
        const MAX_ARRAY_DEPTH: usize = 8;
        match value_type {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_u8()?.cast_signed())),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_u16()?.cast_signed())),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_u32()?.cast_signed())),
            6 => Ok(GgufValue::F32(f32::from_bits(self.read_u32()?))),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::String(self.read_string()?)),
            9 => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(ModelError::UnsupportedFormat(
                        "GGUF metadata arrays are nested too deeply".into(),
                    ));
                }
                let elem_type = self.read_u32()?;
                let len = usize::try_from(self.read_u64()?).map_err(|_| {
                    ModelError::UnsupportedFormat("GGUF array length overflow".into())
                })?;
                for _ in 0..len {
                    let _ = self.read_value_depth(elem_type, depth + 1)?;
                }
                Ok(GgufValue::ArrayLen(len))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_u64()?.cast_signed())),
            12 => Ok(GgufValue::F64(f64::from_bits(self.read_u64()?))),
            other => Err(ModelError::UnsupportedFormat(format!(
                "unsupported GGUF metadata value type {other}"
            ))),
        }
    }
}

impl GgufReader {
    /// Open and parse a GGUF v2/v3 file header and tensor index via read-only `mmap`.
    pub fn open(path: &Path) -> ModelResult<Self> {
        let file = File::open(path)?;
        // SAFETY: GGUF model file is opened read-only and treated as immutable.
        #[allow(unsafe_code)]
        let mmap = unsafe { Mmap::map(&file)? };

        let mut cur = Cursor::new(&mmap);
        if cur.take(4)? != GGUF_MAGIC {
            return Err(ModelError::UnsupportedFormat(
                "invalid GGUF magic bytes".into(),
            ));
        }

        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            return Err(ModelError::UnsupportedFormat(format!(
                "unsupported GGUF version {version} (expected 2 or 3)"
            )));
        }

        let tensor_count = usize::try_from(cur.read_u64()?)
            .map_err(|_| ModelError::UnsupportedFormat("GGUF tensor count overflow".into()))?;
        let kv_count = usize::try_from(cur.read_u64()?)
            .map_err(|_| ModelError::UnsupportedFormat("GGUF metadata count overflow".into()))?;

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = cur.read_string()?;
            let val_type = cur.read_u32()?;
            let val = cur.read_value(val_type)?;
            metadata.insert(key, val);
        }

        let mut tensors = BTreeMap::new();
        for _ in 0..tensor_count {
            let name = cur.read_string()?;
            let n_dims = usize::try_from(cur.read_u32()?)
                .map_err(|_| ModelError::UnsupportedFormat("GGUF rank overflow".into()))?;
            if n_dims == 0 || n_dims > 8 {
                return Err(ModelError::UnsupportedFormat(format!(
                    "GGUF tensor `{name}` has unsupported rank {n_dims}"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                let dim = usize::try_from(cur.read_u64()?)
                    .map_err(|_| ModelError::UnsupportedFormat("GGUF dim overflow".into()))?;
                if dim == 0 {
                    return Err(ModelError::UnsupportedFormat(format!(
                        "GGUF tensor `{name}` has zero dimension"
                    )));
                }
                dims.push(dim);
            }
            let ggml_type = cur.read_u32()?;
            let offset = cur.read_u64()?;
            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    dims,
                    ggml_type,
                    offset,
                },
            );
        }

        let alignment = match metadata.get("general.alignment") {
            Some(GgufValue::U32(value)) => *value as usize,
            Some(GgufValue::U64(value)) => usize::try_from(*value).map_err(|_| {
                ModelError::UnsupportedFormat("GGUF alignment does not fit usize".into())
            })?,
            _ => 32,
        };
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(ModelError::UnsupportedFormat(format!(
                "GGUF alignment {alignment} must be a non-zero power of two"
            )));
        }
        let data_offset = cur
            .pos
            .checked_add(alignment - 1)
            .map(|v| v & !(alignment - 1))
            .ok_or_else(|| ModelError::UnsupportedFormat("GGUF data offset overflow".into()))?;
        if data_offset > mmap.len() {
            return Err(ModelError::UnsupportedFormat(format!(
                "GGUF data offset {data_offset} exceeds file size {}",
                mmap.len()
            )));
        }
        Ok(Self {
            backing: Arc::new(GgufBacking { mmap }),
            data_offset,
            version,
            metadata,
            tensors,
        })
    }

    /// Byte offset where the aligned tensor-data section starts.
    #[must_use]
    pub const fn data_offset(&self) -> usize {
        self.data_offset
    }

    /// Address range `(start, end)` of the underlying memory map.
    #[must_use]
    pub fn mapped_range(&self) -> (usize, usize) {
        let start = self.backing.mmap.as_ptr() as usize;
        (start, start + self.backing.mmap.len())
    }

    /// Absolute `(offset, byte_len)` of tensor `name`'s payload within the mapped file.
    pub fn tensor_mapped_range(&self, name: &str) -> ModelResult<(usize, usize)> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| ModelError::MissingWeight {
                name: name.to_owned(),
            })?;
        let (block_elems, block_bytes) = ggml_type_layout(info.ggml_type).ok_or_else(|| {
            ModelError::UnsupportedFormat(format!(
                "unsupported GGML tensor type {} for `{name}`",
                info.ggml_type
            ))
        })?;
        let numel = info
            .dims
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .ok_or_else(|| ModelError::UnsupportedFormat(format!("numel overflow for `{name}`")))?;
        if numel == 0 {
            return Err(ModelError::UnsupportedFormat(format!(
                "tensor `{name}` has zero elements"
            )));
        }
        let blocks = numel.div_ceil(block_elems);
        let byte_len = blocks.checked_mul(block_bytes).ok_or_else(|| {
            ModelError::UnsupportedFormat(format!("byte size overflow for `{name}`"))
        })?;
        let relative = usize::try_from(info.offset).map_err(|_| {
            ModelError::UnsupportedFormat(format!("tensor `{name}` offset does not fit usize"))
        })?;
        let abs = self.data_offset.checked_add(relative).ok_or_else(|| {
            ModelError::UnsupportedFormat(format!("offset overflow for `{name}`"))
        })?;
        let end = abs
            .checked_add(byte_len)
            .ok_or_else(|| ModelError::UnsupportedFormat(format!("range overflow for `{name}`")))?;
        if end > self.backing.mmap.len() {
            return Err(ModelError::UnsupportedFormat(format!(
                "tensor `{name}` range {abs}..{end} exceeds GGUF file size {}",
                self.backing.mmap.len()
            )));
        }
        Ok((abs, byte_len))
    }

    /// Zero-copy mapped backing `(bytes, byte_offset, byte_len)` for a GGUF tensor.
    pub fn tensor_mapped_bytes(
        &self,
        name: &str,
    ) -> ModelResult<(SharedTensorBytes, usize, usize)> {
        let (abs, byte_len) = self.tensor_mapped_range(name)?;
        let backing: Arc<GgufBacking> = Arc::clone(&self.backing);
        let bytes: SharedTensorBytes = backing;
        Ok((bytes, abs, byte_len))
    }

    /// Load a GGML `F32` tensor directly as a zero-copy mapped [`Tensor`].
    pub fn tensor_f32_zero_copy(&self, name: &str) -> ModelResult<Tensor> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| ModelError::MissingWeight {
                name: name.to_owned(),
            })?;
        if info.ggml_type != 0 {
            return Err(ModelError::UnsupportedFormat(format!(
                "GGUF tensor `{name}` has GGML type {}, expected F32 (0)",
                info.ggml_type
            )));
        }
        let (abs, byte_len) = self.tensor_mapped_range(name)?;
        let numel = byte_len / 4;
        let backing: Arc<GgufBacking> = Arc::clone(&self.backing);
        let bytes: SharedTensorBytes = backing;
        let storage = TensorStorage::from_mapped_f32(bytes, abs, numel)?;
        Ok(Tensor::from_storage(
            Shape::new(info.dims.clone()),
            storage,
        )?)
    }

    /// Detect [`ExternalArch`] from `general.architecture` metadata if present.
    pub fn architecture(&self) -> ModelResult<ExternalArch> {
        match self.metadata.get("general.architecture") {
            Some(GgufValue::String(name)) => ExternalArch::from_name(name),
            _ => Err(ModelError::UnsupportedFormat(
                "GGUF missing `general.architecture` metadata".into(),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn maps_external_architectures_and_gguf_tensor_names() {
        assert_eq!(
            ExternalArch::from_name("llama").unwrap(),
            ExternalArch::Llama
        );
        assert_eq!(
            ExternalArch::from_name("Qwen2ForCausalLM").unwrap(),
            ExternalArch::Qwen2
        );
        assert_eq!(
            ExternalArch::from_name("gemma2").unwrap(),
            ExternalArch::Gemma
        );

        assert_eq!(
            ExternalArch::map_gguf_tensor_name("token_embd.weight").as_deref(),
            Some("model.embed_tokens.weight")
        );
        assert_eq!(
            ExternalArch::map_gguf_tensor_name("blk.3.attn_q.weight").as_deref(),
            Some("model.layers.3.self_attn.q_proj.weight")
        );
        assert_eq!(
            ExternalArch::map_gguf_tensor_name("blk.0.ffn_gate.weight").as_deref(),
            Some("model.layers.0.mlp.gate_proj.weight")
        );
    }

    #[test]
    fn gguf_reader_parses_v3_header_and_tensor_descriptors() {
        let mut raw = Vec::new();
        raw.extend_from_slice(b"GGUF");
        raw.extend_from_slice(&3u32.to_le_bytes()); // version 3
        raw.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        raw.extend_from_slice(&1u64.to_le_bytes()); // 1 metadata KV

        // Metadata: general.architecture = "qwen2" (type 8 = string)
        push_gguf_str(&mut raw, "general.architecture");
        raw.extend_from_slice(&8u32.to_le_bytes());
        push_gguf_str(&mut raw, "qwen2");

        // Tensor descriptor: blk.0.attn_q.weight [64, 64] F32 (type 0) offset 0
        push_gguf_str(&mut raw, "blk.0.attn_q.weight");
        raw.extend_from_slice(&2u32.to_le_bytes());
        raw.extend_from_slice(&64u64.to_le_bytes());
        raw.extend_from_slice(&64u64.to_le_bytes());
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes());

        let path = std::env::temp_dir().join("bitos_ai_test_sample.gguf");
        fs::write(&path, &raw).unwrap();

        let reader = GgufReader::open(&path).unwrap();
        assert_eq!(reader.version, 3);
        assert_eq!(reader.architecture().unwrap(), ExternalArch::Qwen2);
        let t = reader.tensors.get("blk.0.attn_q.weight").unwrap();
        assert_eq!(t.dims, vec![64, 64]);
        assert_eq!(t.ggml_type, 0);

        drop(reader);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn gguf_reader_rejects_unsupported_future_versions() {
        let mut raw = Vec::new();
        raw.extend_from_slice(b"GGUF");
        raw.extend_from_slice(&99u32.to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes());
        let path = std::env::temp_dir().join(format!(
            "bitos_ai_unsupported_gguf_{}.gguf",
            std::process::id()
        ));
        fs::write(&path, &raw).unwrap();
        let Err(err) = GgufReader::open(&path) else {
            panic!("future GGUF version must be rejected");
        };
        assert!(
            format!("{err}").contains("unsupported GGUF version 99"),
            "unexpected error: {err}"
        );
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn gguf_f32_tensor_loads_zero_copy_from_mmap() {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // tensor count
        buf.extend_from_slice(&1u64.to_le_bytes()); // kv count
        push_gguf_str(&mut buf, "general.alignment");
        buf.extend_from_slice(&4u32.to_le_bytes()); // U32
        buf.extend_from_slice(&4u32.to_le_bytes()); // alignment = 4
        // tensor descriptor
        push_gguf_str(&mut buf, "tensor.f32");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
        let values = [1.5f32, -3.0, 7.25, 0.0];
        for value in values {
            buf.extend_from_slice(&value.to_le_bytes());
        }
        let path = std::env::temp_dir().join(format!(
            "bitos_gguf_zero_copy_{}_{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        fs::write(&path, &buf).unwrap();

        let reader = GgufReader::open(&path).unwrap();
        let (map_start, map_end) = reader.mapped_range();
        let tensor = reader.tensor_f32_zero_copy("tensor.f32").unwrap();
        assert!(tensor.storage().is_mapped());
        let data_ptr = tensor.as_f32_slice().unwrap().as_ptr() as usize;
        assert!(data_ptr >= map_start && data_ptr < map_end);
        assert_eq!(tensor.as_f32_slice().unwrap(), &values);
        let (bytes, offset, len) = reader.tensor_mapped_bytes("tensor.f32").unwrap();
        let raw: &[u8] = AsRef::<[u8]>::as_ref(bytes.as_ref());
        assert_eq!(len, values.len() * 4);
        assert_eq!(
            &raw[offset..offset + len],
            tensor
                .as_f32_slice()
                .unwrap()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        );
        let _ = fs::remove_file(&path);
    }
}
