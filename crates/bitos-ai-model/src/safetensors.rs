//! Zero-copy `mmap` `safetensors` checkpoint writer & reader (T-04.6).
//!
//! Uses standard HuggingFace Llama/Qwen/Gemma tensor naming so BitOS Intelligence
//! models and external open-weights checkpoints interoperate seamlessly.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use bitos_ai_core::dtype::{bf16_bits_to_f32, f16_bits_to_f32};
use bitos_ai_core::{DType, Shape, Tensor, TensorStorage, Var};
use memmap2::Mmap;
use serde_json::{Map, Value, json};

use crate::ModelConfig;
use crate::error::{ModelError, ModelResult};
use crate::transformer::{TransformerLM, TransformerLayerWeights};

/// Safetensors `__metadata__` key storing the JSON-serialized [`ModelConfig`].
pub const MODEL_CONFIG_METADATA_KEY: &str = "bitos.model_config";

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
            TensorStorage::MappedF32(mapped) => {
                let v = mapped.as_f32_slice();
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

    let mut header_bytes = serde_json::to_vec(&Value::Object(header)).map_err(|err| {
        ModelError::UnsupportedFormat(format!("safetensors header JSON error: {err}"))
    })?;
    // Pad with spaces (valid JSON whitespace) to 8 bytes so the payload starts
    // 8-byte aligned, enabling zero-copy mapped F32 tensor views.
    let padding = (8 - (header_bytes.len() % 8)) % 8;
    header_bytes.resize(header_bytes.len() + padding, b' ');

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

struct MmapBacking {
    mmap: Mmap,
}

impl AsRef<[u8]> for MmapBacking {
    fn as_ref(&self) -> &[u8] {
        &self.mmap
    }
}

/// Zero-copy memory-mapped `.safetensors` reader backed by `memmap2`.
pub struct MmapSafetensors {
    backing: Arc<MmapBacking>,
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
        let mmap = Arc::new(MmapBacking { mmap });

        if mmap.mmap.len() < 8 {
            return Err(ModelError::UnsupportedFormat(
                "safetensors file is shorter than 8-byte header length".into(),
            ));
        }

        let header_len = usize::try_from(u64::from_le_bytes([
            mmap.mmap[0],
            mmap.mmap[1],
            mmap.mmap[2],
            mmap.mmap[3],
            mmap.mmap[4],
            mmap.mmap[5],
            mmap.mmap[6],
            mmap.mmap[7],
        ]))
        .map_err(|_| ModelError::UnsupportedFormat("safetensors header length overflow".into()))?;
        let data_base = 8usize.checked_add(header_len).ok_or_else(|| {
            ModelError::UnsupportedFormat("safetensors header length overflow".into())
        })?;
        if data_base > mmap.mmap.len() {
            return Err(ModelError::UnsupportedFormat(format!(
                "safetensors header length {header_len} exceeds file size {}",
                mmap.mmap.len()
            )));
        }

        let header_val: Value =
            serde_json::from_slice(&mmap.mmap[8..data_base]).map_err(|err| {
                ModelError::UnsupportedFormat(format!("invalid safetensors JSON: {err}"))
            })?;
        let obj = header_val.as_object().ok_or_else(|| {
            ModelError::UnsupportedFormat("safetensors header must be a JSON object".into())
        })?;

        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        let payload_len = mmap.mmap.len() - data_base;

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
                let raw_dim = dim.as_u64().ok_or_else(|| {
                    ModelError::UnsupportedFormat(format!("invalid shape dim for `{key}`"))
                })?;
                let d = usize::try_from(raw_dim).map_err(|_| {
                    ModelError::UnsupportedFormat(format!("shape dim overflow for `{key}`"))
                })?;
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
            })?;
            let end = offsets[1].as_u64().ok_or_else(|| {
                ModelError::UnsupportedFormat(format!("invalid end offset for `{key}`"))
            })?;
            let start = usize::try_from(start).map_err(|_| {
                ModelError::UnsupportedFormat(format!("start offset overflow for `{key}`"))
            })?;
            let end = usize::try_from(end).map_err(|_| {
                ModelError::UnsupportedFormat(format!("end offset overflow for `{key}`"))
            })?;

            if start > end || end > payload_len {
                return Err(ModelError::UnsupportedFormat(format!(
                    "tensor `{key}` offsets [{start}, {end}] out of bounds for payload {payload_len}"
                )));
            }

            let expected_bytes = Shape::new(shape.clone())
                .numel()?
                .checked_mul(dtype.size_in_bytes())
                .ok_or_else(|| {
                    ModelError::UnsupportedFormat(format!(
                        "tensor `{key}` byte length overflows usize"
                    ))
                })?;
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
            backing: mmap,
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

    /// Address range `(start, end)` of the underlying memory map.
    #[must_use]
    pub fn mapped_range(&self) -> (usize, usize) {
        let start = self.backing.mmap.as_ptr() as usize;
        (start, start + self.backing.mmap.len())
    }

    /// Zero-copy borrow of the raw little-endian bytes for tensor `name`.
    pub fn raw_bytes(&self, name: &str) -> ModelResult<&[u8]> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| ModelError::MissingWeight {
                name: name.to_owned(),
            })?;
        Ok(&self.backing.mmap[self.data_base + info.data_start..self.data_base + info.data_end])
    }

    /// Load tensor `name` as a CPU `F32` [`Tensor`], reusing mapped memory zero-copy
    /// for aligned little-endian `F32` data and falling back to an owned copy for
    /// other dtypes or unaligned offsets.
    pub fn load_tensor_zero_copy(&self, name: &str) -> ModelResult<Tensor> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| ModelError::MissingWeight {
                name: name.to_owned(),
            })?;
        if info.dtype == DType::F32 && cfg!(target_endian = "little") {
            let numel = Shape::new(info.shape.clone()).numel()?;
            let byte_offset = self.data_base + info.data_start;
            let aligned = (self.backing.mmap.as_ptr() as usize + byte_offset)
                .is_multiple_of(std::mem::align_of::<f32>());
            if aligned {
                let backing: Arc<MmapBacking> = Arc::clone(&self.backing);
                let bytes: Arc<dyn AsRef<[u8]> + Send + Sync> = backing;
                if let Ok(storage) = TensorStorage::from_mapped_f32(bytes, byte_offset, numel) {
                    return Ok(Tensor::from_storage(
                        Shape::new(info.shape.clone()),
                        storage,
                    )?);
                }
            }
        }
        self.load_tensor_f32(name)
    }

    /// Load tensor `name` as a CPU `F32` [`Tensor`], automatically upcasting `F16`/`BF16` weights.
    pub fn load_tensor_f32(&self, name: &str) -> ModelResult<Tensor> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| ModelError::MissingWeight {
                name: name.to_owned(),
            })?;
        let raw =
            &self.backing.mmap[self.data_base + info.data_start..self.data_base + info.data_end];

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

fn load_checked_inference(
    st: &MmapSafetensors,
    name: &str,
    expected_shape: &[usize],
) -> ModelResult<Var> {
    let tensor = st.load_tensor_zero_copy(name)?;
    if tensor.dims() != expected_shape {
        return Err(ModelError::WeightShapeMismatch {
            name: name.to_owned(),
            expected: expected_shape.to_vec(),
            actual: tensor.dims().to_vec(),
        });
    }
    Ok(Var::constant(tensor))
}

/// Candidate attention head dimensions, ordered from largest to smallest.
const HEAD_DIM_CANDIDATES: [usize; 9] = [128, 96, 64, 48, 32, 16, 8, 4, 2];

fn tensor_shape<'a>(st: &'a MmapSafetensors, name: &str) -> ModelResult<&'a [usize]> {
    st.tensors()
        .get(name)
        .map(|info| info.shape.as_slice())
        .ok_or_else(|| ModelError::MissingWeight {
            name: name.to_owned(),
        })
}

fn expect_shape(st: &MmapSafetensors, name: &str, expected: &[usize]) -> ModelResult<()> {
    let actual = tensor_shape(st, name)?;
    if actual != expected {
        return Err(ModelError::WeightShapeMismatch {
            name: name.to_owned(),
            expected: expected.to_vec(),
            actual: actual.to_vec(),
        });
    }
    Ok(())
}

fn expect_rank2_positive(st: &MmapSafetensors, name: &str) -> ModelResult<[usize; 2]> {
    let shape = tensor_shape(st, name)?;
    if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
        return Err(ModelError::UnsupportedFormat(format!(
            "tensor `{name}` must be rank-2 with positive dims, got {shape:?}"
        )));
    }
    Ok([shape[0], shape[1]])
}

#[allow(clippy::too_many_lines)]
fn infer_config_from_store(st: &MmapSafetensors) -> ModelResult<ModelConfig> {
    let [vocab_size, d_model] = expect_rank2_positive(st, "model.embed_tokens.weight")?;

    let mut q_layers = std::collections::BTreeSet::new();
    for name in st.tensors().keys() {
        if let Some(rest) = name.strip_prefix("model.layers.")
            && let Some((idx_str, "self_attn.q_proj.weight")) = rest.split_once('.')
        {
            let idx: usize = idx_str.parse().map_err(|_| {
                ModelError::UnsupportedFormat(format!("invalid layer index in tensor `{name}`"))
            })?;
            q_layers.insert(idx);
        }
    }
    if q_layers.is_empty() {
        return Err(ModelError::UnsupportedFormat(
            "no transformer layers found in safetensors checkpoint".into(),
        ));
    }
    let n_layers = q_layers.len();
    for i in 0..n_layers {
        if !q_layers.contains(&i) {
            return Err(ModelError::UnsupportedFormat(format!(
                "transformer layers must be contiguous: missing layer {i} of {n_layers}"
            )));
        }
    }

    expect_shape(
        st,
        "model.layers.0.self_attn.q_proj.weight",
        &[d_model, d_model],
    )?;
    let k0 = expect_rank2_positive(st, "model.layers.0.self_attn.k_proj.weight")?;
    if k0[1] != d_model {
        return Err(ModelError::WeightShapeMismatch {
            name: "model.layers.0.self_attn.k_proj.weight".to_owned(),
            expected: vec![k0[0], d_model],
            actual: k0.to_vec(),
        });
    }
    let v0 = expect_rank2_positive(st, "model.layers.0.self_attn.v_proj.weight")?;
    if v0 != k0 {
        return Err(ModelError::WeightShapeMismatch {
            name: "model.layers.0.self_attn.v_proj.weight".to_owned(),
            expected: k0.to_vec(),
            actual: v0.to_vec(),
        });
    }
    let kv_dim = k0[0];
    if kv_dim > d_model {
        return Err(ModelError::InvalidConfig(format!(
            "kv_dim ({kv_dim}) exceeds d_model ({d_model})"
        )));
    }
    expect_shape(
        st,
        "model.layers.0.self_attn.o_proj.weight",
        &[d_model, d_model],
    )?;

    let gate0 = expect_rank2_positive(st, "model.layers.0.mlp.gate_proj.weight")?;
    if gate0[1] != d_model {
        return Err(ModelError::WeightShapeMismatch {
            name: "model.layers.0.mlp.gate_proj.weight".to_owned(),
            expected: vec![gate0[0], d_model],
            actual: gate0.to_vec(),
        });
    }
    let up0 = expect_rank2_positive(st, "model.layers.0.mlp.up_proj.weight")?;
    if up0 != gate0 {
        return Err(ModelError::WeightShapeMismatch {
            name: "model.layers.0.mlp.up_proj.weight".to_owned(),
            expected: gate0.to_vec(),
            actual: up0.to_vec(),
        });
    }
    let ffn_dim = gate0[0];
    expect_shape(
        st,
        "model.layers.0.mlp.down_proj.weight",
        &[d_model, ffn_dim],
    )?;
    expect_shape(st, "model.layers.0.input_layernorm.weight", &[d_model])?;
    expect_shape(
        st,
        "model.layers.0.post_attention_layernorm.weight",
        &[d_model],
    )?;

    let candidates: Vec<usize> = HEAD_DIM_CANDIDATES
        .into_iter()
        .filter(|&hd| {
            d_model.is_multiple_of(hd)
                && kv_dim.is_multiple_of(hd)
                && (d_model / hd).is_multiple_of(kv_dim / hd)
        })
        .collect();
    let head_dim = match candidates.as_slice() {
        [] => {
            return Err(ModelError::InvalidConfig(format!(
                "cannot infer an even head_dim dividing d_model ({d_model}) and kv_dim ({kv_dim})"
            )));
        }
        [only] => *only,
        many => {
            return Err(ModelError::UnsupportedFormat(format!(
                "ambiguous attention head_dim for d_model={d_model}, kv_dim={kv_dim}: candidates {many:?}; embed ModelConfig metadata (`{MODEL_CONFIG_METADATA_KEY}`) in the safetensors file to disambiguate"
            )));
        }
    };
    let n_heads = d_model / head_dim;
    let n_kv_heads = kv_dim / head_dim;

    for i in 0..n_layers {
        let layer = format!("model.layers.{i}");
        expect_shape(st, &format!("{layer}.input_layernorm.weight"), &[d_model])?;
        expect_shape(
            st,
            &format!("{layer}.post_attention_layernorm.weight"),
            &[d_model],
        )?;
        expect_shape(
            st,
            &format!("{layer}.self_attn.q_proj.weight"),
            &[d_model, d_model],
        )?;
        expect_shape(
            st,
            &format!("{layer}.self_attn.k_proj.weight"),
            &[kv_dim, d_model],
        )?;
        expect_shape(
            st,
            &format!("{layer}.self_attn.v_proj.weight"),
            &[kv_dim, d_model],
        )?;
        expect_shape(
            st,
            &format!("{layer}.self_attn.o_proj.weight"),
            &[d_model, d_model],
        )?;
        expect_shape(
            st,
            &format!("{layer}.mlp.gate_proj.weight"),
            &[ffn_dim, d_model],
        )?;
        expect_shape(
            st,
            &format!("{layer}.mlp.up_proj.weight"),
            &[ffn_dim, d_model],
        )?;
        expect_shape(
            st,
            &format!("{layer}.mlp.down_proj.weight"),
            &[d_model, ffn_dim],
        )?;
    }

    expect_shape(st, "model.norm.weight", &[d_model])?;

    let tie_embeddings = if st.tensors().contains_key("lm_head.weight") {
        expect_shape(st, "lm_head.weight", &[vocab_size, d_model])?;
        false
    } else {
        true
    };

    let config = ModelConfig {
        vocab_size,
        d_model,
        n_layers,
        n_heads,
        n_kv_heads,
        ffn_dim,
        max_seq_len: 512,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-5,
        tie_embeddings,
    };
    config.validate()?;
    Ok(config)
}

/// Infer a [`ModelConfig`] from safetensors tensor shapes
/// (used when [`crate::MODEL_CONFIG_METADATA_KEY`] is absent).
pub fn infer_model_config(path: &Path) -> ModelResult<ModelConfig> {
    let st = MmapSafetensors::open(path)?;
    infer_config_from_store(&st)
}

/// Read a [`ModelConfig`] from a safetensors file without loading tensor data:
/// prefers embedded [`crate::MODEL_CONFIG_METADATA_KEY`] metadata and falls
/// back to inferring dimensions from tensor shapes.
pub fn read_model_config(path: &Path) -> ModelResult<ModelConfig> {
    let st = MmapSafetensors::open(path)?;
    match ModelConfig::from_safetensors_metadata(st.metadata())? {
        Some(cfg) => Ok(cfg),
        None => infer_config_from_store(&st),
    }
}

/// Load a [`TransformerLM`] from safetensors using embedded
/// [`crate::MODEL_CONFIG_METADATA_KEY`] config when present, otherwise
/// [`infer_model_config`]. Returns `(config, model)`.
pub fn load_safetensors_auto(path: &Path) -> ModelResult<(ModelConfig, TransformerLM)> {
    let config = read_model_config(path)?;
    let model = TransformerLM::load_safetensors(&config, path)?;
    Ok((config, model))
}

/// Load a [`TransformerLM`] for inference using zero-copy mapped `F32` weights
/// where possible, falling back to owned copies for other dtypes/unaligned files.
pub fn load_safetensors_auto_inference(path: &Path) -> ModelResult<(ModelConfig, TransformerLM)> {
    let config = read_model_config(path)?;
    let model = TransformerLM::load_mmap_inference(&config, path)?;
    Ok((config, model))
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
        Self::load_from_store(config, |name, shape| load_checked(&st, name, shape))
    }

    /// Load an inference-only `TransformerLM` with zero-copy mapped `F32` weights.
    ///
    /// Weights are stored as constant (`requires_grad = false`) variables backed by
    /// the memory map for aligned little-endian `F32` tensors, keeping weights in OS
    /// page cache with no heap copy. `F16`/`BF16`/`I8` tensors and unaligned files
    /// automatically fall back to owned `Vec<f32>` storage.
    pub fn load_mmap_inference(config: &ModelConfig, path: &Path) -> ModelResult<Self> {
        let st = MmapSafetensors::open(path)?;
        Self::load_from_store(config, |name, shape| {
            load_checked_inference(&st, name, shape)
        })
    }

    fn load_from_store<F>(config: &ModelConfig, mut load: F) -> ModelResult<Self>
    where
        F: FnMut(&str, &[usize]) -> ModelResult<Var>,
    {
        config.validate()?;
        let head_dim = config.d_model / config.n_heads;
        let kv_dim = config.n_kv_heads * head_dim;
        let tok_embedding = load(
            "model.embed_tokens.weight",
            &[config.vocab_size, config.d_model],
        )?;
        let mut layer_weights = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let prefix = format!("model.layers.{i}");
            layer_weights.push(TransformerLayerWeights {
                attn_norm: load(
                    &format!("{prefix}.input_layernorm.weight"),
                    &[config.d_model],
                )?,
                q_proj: load(
                    &format!("{prefix}.self_attn.q_proj.weight"),
                    &[config.d_model, config.d_model],
                )?,
                k_proj: load(
                    &format!("{prefix}.self_attn.k_proj.weight"),
                    &[kv_dim, config.d_model],
                )?,
                v_proj: load(
                    &format!("{prefix}.self_attn.v_proj.weight"),
                    &[kv_dim, config.d_model],
                )?,
                o_proj: load(
                    &format!("{prefix}.self_attn.o_proj.weight"),
                    &[config.d_model, config.d_model],
                )?,
                ffn_norm: load(
                    &format!("{prefix}.post_attention_layernorm.weight"),
                    &[config.d_model],
                )?,
                gate_proj: load(
                    &format!("{prefix}.mlp.gate_proj.weight"),
                    &[config.ffn_dim, config.d_model],
                )?,
                up_proj: load(
                    &format!("{prefix}.mlp.up_proj.weight"),
                    &[config.ffn_dim, config.d_model],
                )?,
                down_proj: load(
                    &format!("{prefix}.mlp.down_proj.weight"),
                    &[config.d_model, config.ffn_dim],
                )?,
            });
        }
        let final_norm_weight = load("model.norm.weight", &[config.d_model])?;
        let lm_head_weight = if config.tie_embeddings {
            None
        } else {
            Some(load(
                "lm_head.weight",
                &[config.vocab_size, config.d_model],
            )?)
        };
        TransformerLM::from_weight_vars(
            config.clone(),
            tok_embedding,
            layer_weights,
            final_norm_weight,
            lm_head_weight,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use bitos_ai_core::Device;

    use super::*;
    use crate::MODEL_CONFIG_METADATA_KEY;

    fn temp_path(tag: &str) -> std::path::PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "bitos_ai_{tag}_{}_{n}.safetensors",
            std::process::id()
        ))
    }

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
    fn model_config_metadata_roundtrip_and_auto_load_preserves_logits() {
        let cfg = ModelConfig {
            vocab_size: 48,
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 32,
            rope_theta: 50_000.0,
            rms_norm_eps: 1e-6,
            tie_embeddings: false,
        };
        cfg.validate().unwrap();

        let json = cfg.to_metadata_json().unwrap();
        let mut meta = BTreeMap::new();
        cfg.insert_safetensors_metadata(&mut meta).unwrap();
        assert_eq!(
            meta.get(MODEL_CONFIG_METADATA_KEY).map(String::as_str),
            Some(json.as_str())
        );

        let empty = BTreeMap::new();
        assert!(
            ModelConfig::from_safetensors_metadata(&empty)
                .unwrap()
                .is_none()
        );
        assert_eq!(
            ModelConfig::from_safetensors_metadata(&meta)
                .unwrap()
                .unwrap(),
            cfg
        );

        let mut bad_json = BTreeMap::new();
        bad_json.insert(MODEL_CONFIG_METADATA_KEY.to_owned(), "not-json".to_owned());
        assert!(ModelConfig::from_safetensors_metadata(&bad_json).is_err());

        let mut invalid = BTreeMap::new();
        let invalid_cfg = ModelConfig {
            n_heads: 0,
            ..cfg.clone()
        };
        invalid.insert(
            MODEL_CONFIG_METADATA_KEY.to_owned(),
            invalid_cfg.to_metadata_json().unwrap(),
        );
        assert!(matches!(
            ModelConfig::from_safetensors_metadata(&invalid),
            Err(ModelError::InvalidConfig(_))
        ));

        let model = TransformerLM::new(cfg.clone(), 77).unwrap();
        let tokens = [3usize, 9, 27];
        let logits_before = model.forward(&tokens, 1, tokens.len()).unwrap();

        let path = temp_path("metadata_auto_load");
        model.save_safetensors(&path, &meta).unwrap();
        let (loaded_cfg, reloaded) = load_safetensors_auto(&path).unwrap();
        assert_eq!(loaded_cfg, cfg);
        let logits_after = reloaded.forward(&tokens, 1, tokens.len()).unwrap();
        assert_eq!(
            logits_before.data().as_f32_slice().unwrap(),
            logits_after.data().as_f32_slice().unwrap()
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn auto_loader_infers_config_when_metadata_absent_and_loads_tied_and_untied() {
        let tied_cfg = ModelConfig {
            vocab_size: 32,
            d_model: 16,
            n_layers: 2,
            n_heads: 8,
            n_kv_heads: 1,
            ffn_dim: 32,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };

        let tied_path = temp_path("infer_tied");
        TransformerLM::new(tied_cfg.clone(), 5)
            .unwrap()
            .save_safetensors(&tied_path, &BTreeMap::new())
            .unwrap();

        let inferred = infer_model_config(&tied_path).unwrap();
        assert_eq!(inferred.vocab_size, 32);
        assert_eq!(inferred.d_model, 16);
        assert_eq!(inferred.n_layers, 2);
        assert_eq!(inferred.ffn_dim, 32);
        assert_eq!(inferred.max_seq_len, 512);
        assert!((inferred.rope_theta - 10_000.0).abs() < f32::EPSILON);
        assert!((inferred.rms_norm_eps - 1e-5).abs() < 1e-9);
        assert!(inferred.tie_embeddings);
        assert_eq!(inferred.n_heads, 8);
        assert_eq!(inferred.n_kv_heads, 1);
        assert!(inferred.n_heads.is_multiple_of(inferred.n_kv_heads));
        inferred.validate().unwrap();

        let (loaded_cfg, model) = load_safetensors_auto(&tied_path).unwrap();
        assert_eq!(loaded_cfg, inferred);
        let logits = model.forward(&[1, 2, 3], 1, 3).unwrap();
        assert_eq!(logits.dims(), &[1, 3, 32]);
        assert!(
            logits
                .data()
                .as_f32_slice()
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );

        let untied_cfg = ModelConfig {
            tie_embeddings: false,
            ..tied_cfg.clone()
        };
        let untied_path = temp_path("infer_untied");
        TransformerLM::new(untied_cfg, 11)
            .unwrap()
            .save_safetensors(&untied_path, &BTreeMap::new())
            .unwrap();

        let inferred_untied = infer_model_config(&untied_path).unwrap();
        assert!(!inferred_untied.tie_embeddings);
        let (cfg_untied, model_untied) = load_safetensors_auto(&untied_path).unwrap();
        assert!(!cfg_untied.tie_embeddings);
        assert_eq!(cfg_untied.vocab_size, 32);
        let logits_untied = model_untied.forward(&[1, 2, 3], 1, 3).unwrap();
        assert_eq!(logits_untied.dims(), &[1, 3, 32]);

        let corrupt_path = temp_path("corrupt_meta");
        let mut corrupt_meta = BTreeMap::new();
        corrupt_meta.insert(MODEL_CONFIG_METADATA_KEY.to_owned(), "{not json".to_owned());
        TransformerLM::new(tied_cfg, 3)
            .unwrap()
            .save_safetensors(&corrupt_path, &corrupt_meta)
            .unwrap();
        assert!(load_safetensors_auto(&corrupt_path).is_err());

        let missing = temp_path("missing_file");
        assert!(load_safetensors_auto(&missing).is_err());
        assert!(infer_model_config(&missing).is_err());

        let _ = std::fs::remove_file(&tied_path);
        let _ = std::fs::remove_file(&untied_path);
        let _ = std::fs::remove_file(&corrupt_path);
    }

    #[test]
    fn ambiguous_head_dim_without_metadata_requires_explicit_config() {
        let cfg = ModelConfig {
            vocab_size: 32,
            d_model: 16,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 1,
            ffn_dim: 32,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        let path = temp_path("ambiguous_head_dim");
        let model = TransformerLM::new(cfg.clone(), 9).unwrap();
        model.save_safetensors(&path, &BTreeMap::new()).unwrap();
        let err = infer_model_config(&path).unwrap_err();
        assert!(
            err.to_string().contains("ambiguous attention head_dim"),
            "unexpected error: {err}"
        );

        let mut metadata = BTreeMap::new();
        cfg.insert_safetensors_metadata(&mut metadata).unwrap();
        model.save_safetensors(&path, &metadata).unwrap();
        let (loaded_cfg, loaded) = load_safetensors_auto(&path).unwrap();
        assert_eq!(loaded_cfg, cfg);
        let tokens = [1usize, 2, 3];
        let before = model.forward(&tokens, 1, tokens.len()).unwrap();
        let after = loaded.forward(&tokens, 1, tokens.len()).unwrap();
        assert_eq!(
            before.data().as_f32_slice().unwrap(),
            after.data().as_f32_slice().unwrap()
        );
        let _ = std::fs::remove_file(&path);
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

    #[test]
    #[allow(clippy::too_many_lines)]
    fn mmap_inference_is_zero_copy_bit_exact_and_falls_back_when_unaligned() {
        let cfg = ModelConfig {
            vocab_size: 32,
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
        let model = TransformerLM::new(cfg.clone(), 17).unwrap();
        let path = temp_path("zero_copy");
        model.save_safetensors(&path, &BTreeMap::new()).unwrap();

        // Saved F32 tensors are aligned and mapped zero-copy into the mmap range.
        let st = MmapSafetensors::open(&path).unwrap();
        let (map_start, map_end) = st.mapped_range();
        let tensor = st
            .load_tensor_zero_copy("model.embed_tokens.weight")
            .unwrap();
        assert!(tensor.storage().is_mapped());
        let data_ptr = tensor.as_f32_slice().unwrap().as_ptr() as usize;
        assert!(
            data_ptr >= map_start && data_ptr < map_end,
            "mapped tensor pointer {data_ptr:#x} must lie within mmap range {map_start:#x}..{map_end:#x}"
        );
        let expected_embedding = model
            .tok_embeddings
            .weight
            .data()
            .as_f32_slice()
            .unwrap()
            .to_vec();
        assert_eq!(
            tensor.as_f32_slice().unwrap(),
            expected_embedding.as_slice()
        );
        drop(st);

        let owned = TransformerLM::load_safetensors(&cfg, &path).unwrap();
        let mapped = TransformerLM::load_mmap_inference(&cfg, &path).unwrap();
        assert!(mapped.tok_embeddings.weight.data().storage().is_mapped());
        assert!(
            mapped.layers[0]
                .attn
                .q_proj
                .weight
                .data()
                .storage()
                .is_mapped()
        );
        assert!(!mapped.tok_embeddings.weight.requires_grad());
        assert!(owned.tok_embeddings.weight.requires_grad());
        assert!(!owned.tok_embeddings.weight.data().storage().is_mapped());

        let tokens = [2usize, 7, 15, 21];
        let a = owned.forward(&tokens, 1, tokens.len()).unwrap();
        let b = mapped.forward(&tokens, 1, tokens.len()).unwrap();
        assert_eq!(
            a.data().as_f32_slice().unwrap(),
            b.data().as_f32_slice().unwrap(),
            "zero-copy mapped inference must be bit-exact with owned loading"
        );

        // Construct an intentionally unaligned file by adding one header pad byte.
        let raw = std::fs::read(&path).unwrap();
        let header_len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        let header = &raw[8..8 + header_len];
        let payload = &raw[8 + header_len..];
        let mut unaligned = Vec::with_capacity(raw.len() + 1);
        unaligned.extend_from_slice(&((header_len + 1) as u64).to_le_bytes());
        unaligned.extend_from_slice(header);
        unaligned.push(b' ');
        unaligned.extend_from_slice(payload);
        let unaligned_path = temp_path("zero_copy_unaligned");
        std::fs::write(&unaligned_path, &unaligned).unwrap();
        let st = MmapSafetensors::open(&unaligned_path).unwrap();
        let fallback = st
            .load_tensor_zero_copy("model.embed_tokens.weight")
            .unwrap();
        assert!(
            !fallback.storage().is_mapped(),
            "unaligned F32 payload must fall back to owned storage"
        );
        assert_eq!(
            fallback.as_f32_slice().unwrap(),
            expected_embedding.as_slice()
        );
        drop(st);
        let unaligned_model = TransformerLM::load_mmap_inference(&cfg, &unaligned_path).unwrap();
        assert!(
            !unaligned_model
                .tok_embeddings
                .weight
                .data()
                .storage()
                .is_mapped()
        );
        let c = unaligned_model.forward(&tokens, 1, tokens.len()).unwrap();
        assert_eq!(
            a.data().as_f32_slice().unwrap(),
            c.data().as_f32_slice().unwrap()
        );

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&unaligned_path);
    }
}
