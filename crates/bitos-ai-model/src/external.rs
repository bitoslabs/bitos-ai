//! External open-weights model mapper (Llama / Gemma / Qwen2) and zero-copy `GGUF` reader (T-04.6).

use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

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

/// Tensor descriptor parsed from a GGUF file header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    pub ggml_type: u32,
    pub offset: u64,
}

/// Zero-copy `mmap`-backed GGUF v2/v3 header & tensor-index reader.
pub struct GgufReader {
    _mmap: Mmap,
    pub version: u32,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: BTreeMap<String, GgufTensorInfo>,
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
        let len = self.read_u64()? as usize;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|err| ModelError::UnsupportedFormat(format!("invalid UTF-8 in GGUF: {err}")))
    }

    fn read_value(&mut self, value_type: u32) -> ModelResult<GgufValue> {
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
                let elem_type = self.read_u32()?;
                let len = self.read_u64()? as usize;
                for _ in 0..len {
                    let _ = self.read_value(elem_type)?;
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

        let tensor_count = cur.read_u64()? as usize;
        let kv_count = cur.read_u64()? as usize;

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
            let n_dims = cur.read_u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.read_u64()? as usize);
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

        Ok(Self {
            _mmap: mmap,
            version,
            metadata,
            tensors,
        })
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
}
