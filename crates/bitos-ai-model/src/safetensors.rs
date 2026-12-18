//! Zero-copy `mmap` `safetensors` checkpoint writer & reader (T-04.6).
//!
//! Uses standard HuggingFace Llama/Qwen/Gemma tensor naming so BitOS Intelligence
//! models and external open-weights checkpoints interoperate seamlessly.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use bitos_ai_core::dtype::{bf16_bits_to_f32, f16_bits_to_f32};
use bitos_ai_core::{DType, Shape, Tensor, TensorStorage, Var};
use memmap2::Mmap;
use serde_json::{Map, Value, json};

use crate::ModelConfig;
use crate::error::{ModelError, ModelResult};
use crate::transformer::TransformerLM;

/// Tensor entry parsed from a `.safetensors` JSON header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data_start: usize,
    pub data_end: usize,
}

fn parse_dtype(s: &str) -> ModelResult<DType> {
    match s {
        "F32" => Ok(DType::F32),
        "F16" => Ok(DType::F16),
        "BF16" => Ok(DType::BF16),
        "I8" => Ok(DType::I8),
        other => Err(ModelError::UnsupportedFormat(format!(
            "unsupported safetensors dtype `{other}`"
        ))),
    }
}

const fn dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "F32",
        DType::F16 => "F16",
        DType::BF16 => "BF16",
        DType::I8 => "I8",
    }
}

/// Write named CPU tensors and optional string `__metadata__` to a `.safetensors` file.
pub fn save_safetensors(
    path: &Path,
    tensors: &[(String, &Tensor)],
    metadata: &BTreeMap<String, String>,
) -> ModelResult<()> {
    let mut header = Map::new();
    if !metadata.is_empty() {
        let mut meta_obj = Map::new();
        for (k, v) in metadata {
            meta_obj.insert(k.clone(), Value::String(v.clone()));
        }
        header.insert("__metadata__".to_owned(), Value::Object(meta_obj));
    }

    let mut payload_chunks: Vec<Vec<u8>> = Vec::with_capacity(tensors.len());
    let mut offset = 0usize;

    for (name, tensor) in tensors {
        let c = tensor.contiguous()?;
        let bytes = match c.storage() {
            TensorStorage::CpuF32(v) => {
                let mut b = Vec::with_capacity(v.len() * 4);
                for &x in v {
                    b.extend_from_slice(&x.to_le_bytes());
                }
                b
            }
            TensorStorage::CpuF16(v) | TensorStorage::CpuBF16(v) => {
                let mut b = Vec::with_capacity(v.len() * 2);
                for &x in v {
                    b.extend_from_slice(&x.to_le_bytes());
                }
                b
            }
            TensorStorage::CpuI8(v) => v.iter().map(|&x| x.cast_unsigned()).collect(),
            TensorStorage::Device(dev) => {
                return Err(ModelError::UnsupportedFormat(format!(
                    "cannot serialize non-CPU device tensor `{name}` on {}",
                    dev.device()
                )));
            }
        };

        let end = offset + bytes.len();
        header.insert(
            name.clone(),
            json!({
                "dtype": dtype_name(c.dtype()),
                "shape": c.dims(),
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
        payload_chunks.push(bytes);
    }

    let header_bytes = serde_json::to_vec(&Value::Object(header)).map_err(|err| {
        ModelError::UnsupportedFormat(format!("safetensors header JSON error: {err}"))
    })?;

    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    w.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
    w.write_all(&header_bytes)?;
    for chunk in payload_chunks {
        w.write_all(&chunk)?;
    }
    w.flush()?;
    Ok(())
}

/// Zero-copy memory-mapped `.safetensors` reader backed by `memmap2`.
pub struct MmapSafetensors {
    mmap: Mmap,
    data_base: usize,
    tensors: BTreeMap<String, SafetensorInfo>,
    metadata: BTreeMap<String, String>,
}

impl MmapSafetensors {
    /// Open and validate a `.safetensors` file via read-only `mmap`.
    #[allow(clippy::too_many_lines)]
    pub fn open(path: &Path) -> ModelResult<Self> {
        let file = File::open(path)?;
        // SAFETY: The safetensors checkpoint file is opened read-only and treated as
        // immutable for the lifetime of this `MmapSafetensors` handle.
        #[allow(unsafe_code)]
        let mmap = unsafe { Mmap::map(&file)? };

        if mmap.len() < 8 {
            return Err(ModelError::UnsupportedFormat(
                "safetensors file is shorter than 8-byte header length".into(),
            ));
        }

        let header_len = u64::from_le_bytes([
            mmap[0], mmap[1], mmap[2], mmap[3], mmap[4], mmap[5], mmap[6], mmap[7],
        ]) as usize;
        let data_base = 8usize.checked_add(header_len).ok_or_else(|| {
            ModelError::UnsupportedFormat("safetensors header length overflow".into())
        })?;
        if data_base > mmap.len() {
            return Err(ModelError::UnsupportedFormat(format!(
                "safetensors header length {header_len} exceeds file size {}",
                mmap.len()
            )));
        }

        let header_val: Value = serde_json::from_slice(&mmap[8..data_base]).map_err(|err| {
            ModelError::UnsupportedFormat(format!("invalid safetensors JSON: {err}"))
        })?;
        let obj = header_val.as_object().ok_or_else(|| {
            ModelError::UnsupportedFormat("safetensors header must be a JSON object".into())
        })?;

        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        let payload_len = mmap.len() - data_base;

        for (key, val) in obj {
            if key == "__metadata__" {
                if let Some(meta_obj) = val.as_object() {
                    for (mk, mv) in meta_obj {
                        if let Some(s) = mv.as_str() {
                            metadata.insert(mk.clone(), s.to_owned());
                        }
                    }
                }
                continue;
            }

            let entry = val.as_object().ok_or_else(|| {
                ModelError::UnsupportedFormat(format!("tensor `{key}` entry must be a JSON object"))
            })?;
            let dtype_str = entry.get("dtype").and_then(Value::as_str).ok_or_else(|| {
                ModelError::UnsupportedFormat(format!("missing dtype for `{key}`"))
            })?;
            let dtype = parse_dtype(dtype_str)?;

            let shape_arr = entry
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    ModelError::UnsupportedFormat(format!("missing shape for `{key}`"))
                })?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for dim in shape_arr {
                let d = dim.as_u64().ok_or_else(|| {
                    ModelError::UnsupportedFormat(format!("invalid shape dim for `{key}`"))
                })? as usize;
                shape.push(d);
            }

            let offsets = entry
                .get("data_offsets")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 2)
                .ok_or_else(|| {
                    ModelError::UnsupportedFormat(format!("missing data_offsets for `{key}`"))
                })?;
            let start = offsets[0].as_u64().ok_or_else(|| {
                ModelError::UnsupportedFormat(format!("invalid start offset for `{key}`"))
            })? as usize;
            let end = offsets[1].as_u64().ok_or_else(|| {
                ModelError::UnsupportedFormat(format!("invalid end offset for `{key}`"))
            })? as usize;

            if start > end || end > payload_len {
                return Err(ModelError::UnsupportedFormat(format!(
                    "tensor `{key}` offsets [{start}, {end}] out of bounds for payload {payload_len}"
                )));
            }

            let expected_bytes = Shape::new(shape.clone()).numel()? * dtype.size_in_bytes();
            if end - start != expected_bytes {
                return Err(ModelError::UnsupportedFormat(format!(
                    "tensor `{key}` byte length {} does not match shape*dtype ({expected_bytes})",
                    end - start
                )));
            }

            tensors.insert(
                key.clone(),
                SafetensorInfo {
                    dtype,
                    shape,
                    data_start: start,
                    data_end: end,
                },
            );
        }

        Ok(Self {
            mmap,
            data_base,
            tensors,
            metadata,
        })
    }

    /// Borrow parsed `__metadata__` key-value entries.
    #[must_use]
    pub const fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// Borrow parsed tensor descriptors.
    #[must_use]
    pub const fn tensors(&self) -> &BTreeMap<String, SafetensorInfo> {
        &self.tensors
    }

    /// Zero-copy borrow of the raw little-endian bytes for tensor `name`.
    pub fn raw_bytes(&self, name: &str) -> ModelResult<&[u8]> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| ModelError::MissingWeight {
                name: name.to_owned(),
            })?;
        Ok(&self.mmap[self.data_base + info.data_start..self.data_base + info.data_end])
    }

    /// Load tensor `name` as a CPU `F32` [`Tensor`], automatically upcasting `F16`/`BF16` weights.
    pub fn load_tensor_f32(&self, name: &str) -> ModelResult<Tensor> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| ModelError::MissingWeight {
                name: name.to_owned(),
            })?;
        let raw = &self.mmap[self.data_base + info.data_start..self.data_base + info.data_end];

        let values: Vec<f32> = match info.dtype {
            DType::F32 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect(),
            DType::F16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16_bits_to_f32(u16::from_le_bytes(b)))
                .collect(),
            DType::BF16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
                .collect(),
            DType::I8 => raw.iter().map(|&b| f32::from(b.cast_signed())).collect(),
        };

        Ok(Tensor::from_storage(
            Shape::new(info.shape.clone()),
            TensorStorage::from_f32_vec(values),
        )?)
    }
}

fn load_checked(st: &MmapSafetensors, name: &str, expected_shape: &[usize]) -> ModelResult<Var> {
    let tensor = st.load_tensor_f32(name)?;
    if tensor.dims() != expected_shape {
        return Err(ModelError::WeightShapeMismatch {
            name: name.to_owned(),
            expected: expected_shape.to_vec(),
            actual: tensor.dims().to_vec(),
        });
    }
    Ok(Var::param(tensor))
}

impl TransformerLM {
    /// Save all model weights to a HuggingFace-compatible `.safetensors` file.
    pub fn save_safetensors(
        &self,
        path: &Path,
        metadata: &BTreeMap<String, String>,
    ) -> ModelResult<()> {
        let mut named: Vec<(String, &Tensor)> = Vec::new();
        named.push((
            "model.embed_tokens.weight".to_owned(),
            self.tok_embeddings.weight.data(),
        ));

        for (i, layer) in self.layers.iter().enumerate() {
            named.push((
                format!("model.layers.{i}.input_layernorm.weight"),
                layer.attn_norm.weight.data(),
            ));
            named.push((
                format!("model.layers.{i}.self_attn.q_proj.weight"),
                layer.attn.q_proj.weight.data(),
            ));
            named.push((
                format!("model.layers.{i}.self_attn.k_proj.weight"),
                layer.attn.k_proj.weight.data(),
            ));
            named.push((
                format!("model.layers.{i}.self_attn.v_proj.weight"),
                layer.attn.v_proj.weight.data(),
            ));
            named.push((
                format!("model.layers.{i}.self_attn.o_proj.weight"),
                layer.attn.o_proj.weight.data(),
            ));
            named.push((
                format!("model.layers.{i}.post_attention_layernorm.weight"),
                layer.ffn_norm.weight.data(),
            ));
            named.push((
                format!("model.layers.{i}.mlp.gate_proj.weight"),
                layer.ffn.gate_proj.weight.data(),
            ));
            named.push((
                format!("model.layers.{i}.mlp.up_proj.weight"),
                layer.ffn.up_proj.weight.data(),
            ));
            named.push((
                format!("model.layers.{i}.mlp.down_proj.weight"),
                layer.ffn.down_proj.weight.data(),
            ));
        }

        named.push((
            "model.norm.weight".to_owned(),
            self.final_norm.weight.data(),
        ));
        if let Some(head) = &self.lm_head {
            named.push(("lm_head.weight".to_owned(), head.weight.data()));
        }

        save_safetensors(path, &named, metadata)
    }

    /// Load a `TransformerLM` from a zero-copy `mmap` `.safetensors` checkpoint
    /// (supports BitOS, Llama, Qwen2, and Gemma HuggingFace weight layouts).
    pub fn load_safetensors(config: &ModelConfig, path: &Path) -> ModelResult<Self> {
        let st = MmapSafetensors::open(path)?;
        let mut model = Self::new(config.clone(), 0)?;

        let head_dim = config.d_model / config.n_heads;
        let kv_dim = config.n_kv_heads * head_dim;

        model.tok_embeddings.weight = load_checked(
            &st,
            "model.embed_tokens.weight",
            &[config.vocab_size, config.d_model],
        )?;

        for (i, layer) in model.layers.iter_mut().enumerate() {
            layer.attn_norm.weight = load_checked(
                &st,
                &format!("model.layers.{i}.input_layernorm.weight"),
                &[config.d_model],
            )?;
            layer.attn.q_proj.weight = load_checked(
                &st,
                &format!("model.layers.{i}.self_attn.q_proj.weight"),
                &[config.d_model, config.d_model],
            )?;
            layer.attn.k_proj.weight = load_checked(
                &st,
                &format!("model.layers.{i}.self_attn.k_proj.weight"),
                &[kv_dim, config.d_model],
            )?;
            layer.attn.v_proj.weight = load_checked(
                &st,
                &format!("model.layers.{i}.self_attn.v_proj.weight"),
                &[kv_dim, config.d_model],
            )?;
            layer.attn.o_proj.weight = load_checked(
                &st,
                &format!("model.layers.{i}.self_attn.o_proj.weight"),
                &[config.d_model, config.d_model],
            )?;
            layer.ffn_norm.weight = load_checked(
                &st,
                &format!("model.layers.{i}.post_attention_layernorm.weight"),
                &[config.d_model],
            )?;
            layer.ffn.gate_proj.weight = load_checked(
                &st,
                &format!("model.layers.{i}.mlp.gate_proj.weight"),
                &[config.ffn_dim, config.d_model],
            )?;
            layer.ffn.up_proj.weight = load_checked(
                &st,
                &format!("model.layers.{i}.mlp.up_proj.weight"),
                &[config.ffn_dim, config.d_model],
            )?;
            layer.ffn.down_proj.weight = load_checked(
                &st,
                &format!("model.layers.{i}.mlp.down_proj.weight"),
                &[config.d_model, config.ffn_dim],
            )?;
        }

        model.final_norm.weight = load_checked(&st, "model.norm.weight", &[config.d_model])?;
        if let Some(head) = &mut model.lm_head {
            head.weight =
                load_checked(&st, "lm_head.weight", &[config.vocab_size, config.d_model])?;
        }

        Ok(model)
    }
}

#[cfg(test)]
mod tests {
    use bitos_ai_core::Device;

    use super::*;

    #[test]
    fn transformer_safetensors_save_and_mmap_load_are_bit_identical() {
        let cfg = ModelConfig {
            vocab_size: 48,
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: false,
        };
        let model = TransformerLM::new(cfg.clone(), 77).unwrap();
        let tokens = [2usize, 7, 15, 21];
        let logits_before = model.forward(&tokens, 1, tokens.len()).unwrap();

        let path = std::env::temp_dir().join("bitos_ai_test_model.safetensors");
        let mut meta = BTreeMap::new();
        meta.insert("license".to_owned(), "Apache-2.0".to_owned());
        meta.insert("arch".to_owned(), "bitos-llama".to_owned());
        model.save_safetensors(&path, &meta).unwrap();

        let st = MmapSafetensors::open(&path).unwrap();
        assert_eq!(
            st.metadata().get("license").map(String::as_str),
            Some("Apache-2.0")
        );
        drop(st);

        let reloaded = TransformerLM::load_safetensors(&cfg, &path).unwrap();
        let _ = std::fs::remove_file(&path);

        let logits_after = reloaded.forward(&tokens, 1, tokens.len()).unwrap();
        assert_eq!(
            logits_before.data().as_f32_slice().unwrap(),
            logits_after.data().as_f32_slice().unwrap()
        );
    }

    #[test]
    fn mmap_safetensors_upcasts_f16_and_bf16_weights() {
        let path = std::env::temp_dir().join("bitos_ai_test_mixed_dtypes.safetensors");
        let f16_t = Tensor::ones([2, 4], DType::F16, Device::Cpu).unwrap();
        let bf16_t = Tensor::ones([2, 4], DType::BF16, Device::Cpu).unwrap();

        save_safetensors(
            &path,
            &[("w_f16".to_owned(), &f16_t), ("w_bf16".to_owned(), &bf16_t)],
            &BTreeMap::new(),
        )
        .unwrap();

        let st = MmapSafetensors::open(&path).unwrap();
        let loaded_f16 = st.load_tensor_f32("w_f16").unwrap();
        let bf16_loaded = st.load_tensor_f32("w_bf16").unwrap();
        drop(st);
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded_f16.as_f32_slice().unwrap(), &[1.0; 8]);
        assert_eq!(bf16_loaded.as_f32_slice().unwrap(), &[1.0; 8]);
    }
}
