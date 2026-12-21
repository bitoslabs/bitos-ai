//! Quantized Transformer inference using on-the-fly `Q8_0`/`Q4_0`/`Q4_K` kernels.
//!
//! [`QuantizedTransformer`] keeps projection weights, embedding tables, and the LM head in
//! compact quantized storage and runs the full decoder-only Transformer forward pass directly
//! on those blocks via [`QuantizedTensor::matmul_f32`] and row-wise embedding dequantization.
//! Only activations, logits, and per-request KV caches are materialized as `F32`.

use std::collections::{BTreeMap, BTreeSet};

use bitos_ai_core::Var;
use bitos_ai_core::dtype::f16_bits_to_f32;
use bitos_ai_core::nn::silu;
use bitos_ai_core::{DType, Device, Tensor};
use bitos_ai_model::{
    LayerKvCache, ModelConfig, ModelError, ModelKvCache, RopeScaling, RotaryEmbedding,
    TransformerLM,
};
use bitos_ai_quant::{Q4_0_BLOCK_SIZE, Q4_K_BLOCK_SIZE, Q8_0_BLOCK_SIZE, QuantizedTensor};

use crate::error::{InferError, InferResult};
use crate::inference_model::InferenceModel;

/// One decoder layer with compact quantized projections and raw `F32` norm weights.
#[derive(Debug, Clone)]
struct QuantizedLayer {
    input_layernorm: Tensor,
    q_proj: QuantizedTensor,
    k_proj: QuantizedTensor,
    v_proj: QuantizedTensor,
    o_proj: QuantizedTensor,
    post_attention_layernorm: Tensor,
    gate_proj: QuantizedTensor,
    up_proj: QuantizedTensor,
    down_proj: QuantizedTensor,
}

/// Decoder-only Transformer running inference directly on compact quantized weights.
#[derive(Debug, Clone)]
pub struct QuantizedTransformer {
    config: ModelConfig,
    embed_tokens: QuantizedTensor,
    layers: Vec<QuantizedLayer>,
    final_norm: Tensor,
    lm_head: Option<QuantizedTensor>,
    rope: RotaryEmbedding,
}

impl QuantizedTransformer {
    /// Build from canonical named weights (F32 raw tensors or quantized tensors).
    ///
    /// Canonical safetensors names and shapes mirror [`TransformerLM::from_tensors`]:
    /// `model.embed_tokens.weight`, per-layer `input_layernorm.weight`,
    /// `self_attn.{q,k,v,o}_proj.weight`, `post_attention_layernorm.weight`,
    /// `mlp.{gate,up,down}_proj.weight`, `model.norm.weight`, and untied `lm_head.weight`.
    /// Normalization weights must be raw `F32` tensors; all other weights may be `F32` or
    /// quantized. When `config.tie_embeddings` is `true`, any `lm_head.weight` is ignored.
    #[allow(clippy::too_many_lines)]
    pub fn from_tensors(
        config: ModelConfig,
        tensors: &BTreeMap<String, QuantizedTensor>,
    ) -> InferResult<Self> {
        config.validate()?;
        let vocab_size = config.vocab_size;
        let d_model = config.d_model;
        let n_layers = config.n_layers;
        let ffn_dim = config.ffn_dim;
        let head_dim = d_model / config.n_heads;
        let kv_dim = config.n_kv_heads * head_dim;

        let mut canonical_keys = BTreeSet::new();
        canonical_keys.insert("model.embed_tokens.weight".to_owned());
        for layer_idx in 0..n_layers {
            let prefix = format!("model.layers.{layer_idx}");
            for suffix in [
                "input_layernorm.weight",
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "post_attention_layernorm.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            ] {
                canonical_keys.insert(format!("{prefix}.{suffix}"));
            }
        }
        canonical_keys.insert("model.norm.weight".to_owned());
        if !config.tie_embeddings {
            canonical_keys.insert("lm_head.weight".to_owned());
        }
        for key in tensors.keys() {
            let allowed_tied_lm_head = config.tie_embeddings && key == "lm_head.weight";
            if !canonical_keys.contains(key) && !allowed_tied_lm_head {
                return Err(ModelError::UnsupportedFormat(format!(
                    "unexpected tensor `{key}` in weight map"
                ))
                .into());
            }
        }

        let embed_tokens =
            fetch_weight(tensors, "model.embed_tokens.weight", &[vocab_size, d_model])?;

        let mut layers = Vec::with_capacity(n_layers);
        for layer_idx in 0..n_layers {
            let prefix = format!("model.layers.{layer_idx}");
            layers.push(QuantizedLayer {
                input_layernorm: fetch_norm(
                    tensors,
                    &format!("{prefix}.input_layernorm.weight"),
                    d_model,
                )?,
                q_proj: fetch_weight(
                    tensors,
                    &format!("{prefix}.self_attn.q_proj.weight"),
                    &[d_model, d_model],
                )?,
                k_proj: fetch_weight(
                    tensors,
                    &format!("{prefix}.self_attn.k_proj.weight"),
                    &[kv_dim, d_model],
                )?,
                v_proj: fetch_weight(
                    tensors,
                    &format!("{prefix}.self_attn.v_proj.weight"),
                    &[kv_dim, d_model],
                )?,
                o_proj: fetch_weight(
                    tensors,
                    &format!("{prefix}.self_attn.o_proj.weight"),
                    &[d_model, d_model],
                )?,
                post_attention_layernorm: fetch_norm(
                    tensors,
                    &format!("{prefix}.post_attention_layernorm.weight"),
                    d_model,
                )?,
                gate_proj: fetch_weight(
                    tensors,
                    &format!("{prefix}.mlp.gate_proj.weight"),
                    &[ffn_dim, d_model],
                )?,
                up_proj: fetch_weight(
                    tensors,
                    &format!("{prefix}.mlp.up_proj.weight"),
                    &[ffn_dim, d_model],
                )?,
                down_proj: fetch_weight(
                    tensors,
                    &format!("{prefix}.mlp.down_proj.weight"),
                    &[d_model, ffn_dim],
                )?,
            });
        }

        let final_norm = fetch_norm(tensors, "model.norm.weight", d_model)?;
        let lm_head = if config.tie_embeddings {
            None
        } else {
            Some(fetch_weight(
                tensors,
                "lm_head.weight",
                &[vocab_size, d_model],
            )?)
        };

        let rope = RotaryEmbedding::new(
            head_dim,
            config.max_seq_len,
            config.rope_theta,
            RopeScaling::None,
        )?;

        Ok(Self {
            config,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            rope,
        })
    }

    /// Architecture config.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Total stored weight bytes (compact quantized payload + raw F32 tensors).
    #[must_use]
    pub fn byte_len(&self) -> usize {
        let mut total = self.embed_tokens.byte_len();
        for layer in &self.layers {
            total += layer.input_layernorm.numel() * 4;
            total += layer.q_proj.byte_len();
            total += layer.k_proj.byte_len();
            total += layer.v_proj.byte_len();
            total += layer.o_proj.byte_len();
            total += layer.post_attention_layernorm.numel() * 4;
            total += layer.gate_proj.byte_len();
            total += layer.up_proj.byte_len();
            total += layer.down_proj.byte_len();
        }
        total += self.final_norm.numel() * 4;
        if let Some(head) = &self.lm_head {
            total += head.byte_len();
        }
        total
    }

    /// Dequantize all weights and construct a dense TransformerLM (for eval/fallback/comparison).
    pub fn dequantize(&self) -> InferResult<TransformerLM> {
        let mut map = BTreeMap::new();
        map.insert(
            "model.embed_tokens.weight".to_owned(),
            self.embed_tokens.dequantize()?,
        );
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let prefix = format!("model.layers.{layer_idx}");
            map.insert(
                format!("{prefix}.input_layernorm.weight"),
                layer.input_layernorm.clone(),
            );
            map.insert(
                format!("{prefix}.self_attn.q_proj.weight"),
                layer.q_proj.dequantize()?,
            );
            map.insert(
                format!("{prefix}.self_attn.k_proj.weight"),
                layer.k_proj.dequantize()?,
            );
            map.insert(
                format!("{prefix}.self_attn.v_proj.weight"),
                layer.v_proj.dequantize()?,
            );
            map.insert(
                format!("{prefix}.self_attn.o_proj.weight"),
                layer.o_proj.dequantize()?,
            );
            map.insert(
                format!("{prefix}.post_attention_layernorm.weight"),
                layer.post_attention_layernorm.clone(),
            );
            map.insert(
                format!("{prefix}.mlp.gate_proj.weight"),
                layer.gate_proj.dequantize()?,
            );
            map.insert(
                format!("{prefix}.mlp.up_proj.weight"),
                layer.up_proj.dequantize()?,
            );
            map.insert(
                format!("{prefix}.mlp.down_proj.weight"),
                layer.down_proj.dequantize()?,
            );
        }
        map.insert("model.norm.weight".to_owned(), self.final_norm.clone());
        if let Some(head) = &self.lm_head {
            map.insert("lm_head.weight".to_owned(), head.dequantize()?);
        }
        Ok(TransformerLM::from_tensors(self.config.clone(), &map)?)
    }

    /// Validate forward inputs and return the KV-cache position offset.
    fn validate_forward_inputs(
        &self,
        token_ids: &[usize],
        batch_size: usize,
        seq_len: usize,
        cache: &ModelKvCache,
    ) -> InferResult<usize> {
        if cache.n_layers() != self.config.n_layers {
            return Err(ModelError::InvalidConfig(format!(
                "KV-Cache has {} layers, model expects {}",
                cache.n_layers(),
                self.config.n_layers
            ))
            .into());
        }
        if batch_size == 0 {
            return Err(InferError::InvalidPrompt(
                "batch_size must be greater than 0".into(),
            ));
        }
        if seq_len == 0 {
            return Err(InferError::InvalidPrompt(
                "seq_len must be greater than 0".into(),
            ));
        }
        let expected = batch_size.checked_mul(seq_len).ok_or_else(|| {
            InferError::InvalidPrompt("batch_size * seq_len overflows usize".into())
        })?;
        if token_ids.len() != expected {
            return Err(InferError::InvalidPrompt(format!(
                "token_ids length {} does not match batch_size * seq_len ({expected})",
                token_ids.len()
            )));
        }
        let vocab_size = self.config.vocab_size;
        for (index, &token) in token_ids.iter().enumerate() {
            if token >= vocab_size {
                return Err(InferError::InvalidPrompt(format!(
                    "token id {token} at index {index} out of range for vocab_size {vocab_size}"
                )));
            }
        }
        let pos_offset = cache.seq_len();
        let total = pos_offset.saturating_add(seq_len);
        if total > self.config.max_seq_len {
            return Err(ModelError::ContextLengthExceeded {
                seq_len: total,
                max_seq_len: self.config.max_seq_len,
            }
            .into());
        }
        Ok(pos_offset)
    }

    /// Run cached attention for one layer, returning the output projection result.
    fn attention(
        &self,
        layer: &QuantizedLayer,
        normed: &Var,
        cache_layer: &mut LayerKvCache,
        pos_offset: usize,
        batch_size: usize,
        seq_len: usize,
    ) -> InferResult<Var> {
        let config = &self.config;
        let head_dim = config.d_model / config.n_heads;
        let q = quant_matmul(&layer.q_proj, normed)?
            .reshape([batch_size, seq_len, config.n_heads, head_dim])?
            .transpose(1, 2)?;
        let k = quant_matmul(&layer.k_proj, normed)?
            .reshape([batch_size, seq_len, config.n_kv_heads, head_dim])?
            .transpose(1, 2)?;
        let v = quant_matmul(&layer.v_proj, normed)?
            .reshape([batch_size, seq_len, config.n_kv_heads, head_dim])?
            .transpose(1, 2)?;

        let q = self.rope.apply(&q, pos_offset)?;
        let k = self.rope.apply(&k, pos_offset)?;

        if cache_layer.seq_len() != pos_offset {
            return Err(ModelError::InvalidConfig(format!(
                "KV-Cache position mismatch: cache has {} tokens but pos_offset is {pos_offset}",
                cache_layer.seq_len()
            ))
            .into());
        }
        let (k_all, v_all) = cache_layer.append(k.data(), v.data())?;
        let k = Var::constant(k_all);
        let v = Var::constant(v_all);
        let total_k = k.dims()[2];

        let repeat_factor = config.n_heads / config.n_kv_heads;
        let k = k.repeat_interleave(1, repeat_factor)?;
        let v = v.repeat_interleave(1, repeat_factor)?;

        let scale = 1.0 / (head_dim as f32).sqrt();
        let kt = k.transpose(2, 3)?;
        let mut scores = q.matmul(&kt)?.mul_scalar(scale)?;
        if seq_len > 1 {
            let mask = causal_mask(seq_len, total_k, pos_offset)?;
            scores = scores.add(&Var::constant(mask))?;
        }
        let weights = scores.softmax(3)?;
        let context =
            weights
                .matmul(&v)?
                .transpose(1, 2)?
                .reshape([batch_size, seq_len, config.d_model])?;
        quant_matmul(&layer.o_proj, &context)
    }

    /// Cached forward pass returning logits `[batch_size, seq_len, vocab_size]`.
    fn forward_cached(
        &self,
        token_ids: &[usize],
        batch_size: usize,
        seq_len: usize,
        cache: &mut ModelKvCache,
    ) -> InferResult<Tensor> {
        let pos_offset = self.validate_forward_inputs(token_ids, batch_size, seq_len, cache)?;
        let embedding = embedding_rows(
            &self.embed_tokens,
            token_ids,
            batch_size,
            seq_len,
            self.config.d_model,
        )?;
        let mut h = Var::constant(embedding);

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let normed_attn = rms_norm(&h, &layer.input_layernorm, self.config.rms_norm_eps)?;
            let attn_out = {
                let cache_layer = cache.layer_mut(layer_idx)?;
                self.attention(
                    layer,
                    &normed_attn,
                    cache_layer,
                    pos_offset,
                    batch_size,
                    seq_len,
                )?
            };
            h = h.add(&attn_out)?;

            let normed_ffn = rms_norm(
                &h,
                &layer.post_attention_layernorm,
                self.config.rms_norm_eps,
            )?;
            let gate = silu(&quant_matmul(&layer.gate_proj, &normed_ffn)?)?;
            let up = quant_matmul(&layer.up_proj, &normed_ffn)?;
            let ffn_out = quant_matmul(&layer.down_proj, &gate.mul(&up)?)?;
            h = h.add(&ffn_out)?;
        }

        let normed = rms_norm(&h, &self.final_norm, self.config.rms_norm_eps)?;
        let logits = if let Some(head) = &self.lm_head {
            quant_matmul(head, &normed)?
        } else {
            quant_matmul(&self.embed_tokens, &normed)?
        };
        Ok(logits.data().clone())
    }
}

impl InferenceModel for QuantizedTransformer {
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
        self.forward_cached(token_ids, batch_size, seq_len, cache)
    }
}

/// Borrow the logical shape of a [`QuantizedTensor`] regardless of storage format.
fn tensor_shape(weight: &QuantizedTensor) -> &bitos_ai_core::Shape {
    match weight {
        QuantizedTensor::F32(tensor) => tensor.shape(),
        QuantizedTensor::Q8_0(tensor) => tensor.shape(),
        QuantizedTensor::Q4_0(tensor) => tensor.shape(),
        QuantizedTensor::Q4K(tensor) => tensor.shape(),
    }
}

/// Validate that a raw `F32` weight is on CPU and contains only finite values.
fn validate_f32_weight(name: &str, tensor: &Tensor) -> InferResult<()> {
    if tensor.dtype() != DType::F32 || tensor.device() != Device::Cpu {
        return Err(ModelError::UnsupportedFormat(format!(
            "weight `{name}` must be a CPU F32 tensor, got {:?} on {:?}",
            tensor.dtype(),
            tensor.device()
        ))
        .into());
    }
    let values = tensor.to_vec_f32()?;
    if let Some((index, &value)) = values
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(ModelError::UnsupportedFormat(format!(
            "weight `{name}` contains non-finite value {value} at flat index {index}"
        ))
        .into());
    }
    Ok(())
}

/// Fetch and validate a required matrix weight (F32 or quantized) against `expected_shape`.
fn fetch_weight(
    tensors: &BTreeMap<String, QuantizedTensor>,
    name: &str,
    expected_shape: &[usize],
) -> InferResult<QuantizedTensor> {
    let Some(weight) = tensors.get(name) else {
        return Err(ModelError::MissingWeight {
            name: name.to_owned(),
        }
        .into());
    };
    let actual = tensor_shape(weight);
    if actual.dims() != expected_shape {
        return Err(ModelError::WeightShapeMismatch {
            name: name.to_owned(),
            expected: expected_shape.to_vec(),
            actual: actual.dims().to_vec(),
        }
        .into());
    }
    if let QuantizedTensor::F32(tensor) = weight {
        validate_f32_weight(name, tensor)?;
    }
    Ok(weight.clone())
}

/// Fetch and validate a raw `F32` normalization weight of shape `[dim]`.
fn fetch_norm(
    tensors: &BTreeMap<String, QuantizedTensor>,
    name: &str,
    dim: usize,
) -> InferResult<Tensor> {
    let Some(weight) = tensors.get(name) else {
        return Err(ModelError::MissingWeight {
            name: name.to_owned(),
        }
        .into());
    };
    let actual = tensor_shape(weight);
    if actual.dims() != [dim] {
        return Err(ModelError::WeightShapeMismatch {
            name: name.to_owned(),
            expected: vec![dim],
            actual: actual.dims().to_vec(),
        }
        .into());
    }
    match weight {
        QuantizedTensor::F32(tensor) => {
            validate_f32_weight(name, tensor)?;
            Ok(tensor.clone())
        }
        _ => Err(ModelError::UnsupportedFormat(format!(
            "normalization weight `{name}` must be a raw F32 tensor, got a quantized tensor"
        ))
        .into()),
    }
}

/// Apply a compact linear projection `x @ weight^T` using the quantized kernel.
fn quant_matmul(weight: &QuantizedTensor, x: &Var) -> InferResult<Var> {
    let out = weight.matmul_f32(x.data())?;
    Ok(Var::constant(out))
}

/// RMSNorm matching [`bitos_ai_core::nn::RmsNorm`]: `x / sqrt(mean(x^2) + eps) * weight`.
fn rms_norm(x: &Var, weight: &Tensor, eps: f32) -> InferResult<Var> {
    let rank = x.data().rank();
    let last_axis = rank
        .checked_sub(1)
        .ok_or_else(|| ModelError::InvalidConfig("RMSNorm input must have rank >= 1".into()))?;
    let ms = x.mul(x)?.mean(last_axis, true)?;
    let rsqrt = ms.add_scalar(eps)?.sqrt()?;
    Ok(x.div(&rsqrt)?.mul(&Var::constant(weight.clone()))?)
}

/// Additive causal attention mask of shape `[1, 1, q_len, k_len]` respecting `pos_offset`.
fn causal_mask(q_len: usize, k_len: usize, pos_offset: usize) -> InferResult<Tensor> {
    let mut data = vec![0.0f32; q_len * k_len];
    for (q_pos, row) in data.chunks_exact_mut(k_len).enumerate() {
        let q_abs = pos_offset + q_pos;
        for (k_pos, entry) in row.iter_mut().enumerate() {
            if k_pos > q_abs {
                *entry = f32::NEG_INFINITY;
            }
        }
    }
    Ok(Tensor::from_slice(&data, [1, 1, q_len, k_len])?)
}

/// Number of quantization blocks per embedding row with alignment validation.
fn blocks_per_row(d_model: usize, block_size: usize, format: &str) -> InferResult<usize> {
    if d_model == 0 || !d_model.is_multiple_of(block_size) {
        return Err(ModelError::UnsupportedFormat(format!(
            "quantized {format} embedding inner dimension {d_model} is not divisible by block size {block_size}"
        ))
        .into());
    }
    Ok(d_model / block_size)
}

/// Slice the `blocks_per_row` blocks belonging to `token` from a quantized embedding table.
fn token_blocks<'a, B>(
    blocks: &'a [B],
    token: usize,
    per_row: usize,
    format: &str,
) -> InferResult<&'a [B]> {
    let start = token.checked_mul(per_row).ok_or_else(|| {
        ModelError::UnsupportedFormat(format!(
            "{format} embedding row offset overflow for token {token}"
        ))
    })?;
    let end = start.checked_add(per_row).ok_or_else(|| {
        ModelError::UnsupportedFormat(format!(
            "{format} embedding row end overflow for token {token}"
        ))
    })?;
    blocks.get(start..end).ok_or_else(|| {
        ModelError::UnsupportedFormat(format!(
            "{format} embedding blocks [{start}..{end}) out of bounds for {} blocks",
            blocks.len()
        ))
        .into()
    })
}

/// Gather requested embedding rows, dequantizing only the touched rows for quantized tables.
fn embedding_rows(
    weight: &QuantizedTensor,
    token_ids: &[usize],
    batch_size: usize,
    seq_len: usize,
    d_model: usize,
) -> InferResult<Tensor> {
    let mut out = Vec::with_capacity(token_ids.len() * d_model);
    match weight {
        QuantizedTensor::F32(tensor) => {
            let contiguous = tensor.contiguous()?;
            let data = contiguous.as_f32_slice()?;
            for &token in token_ids {
                let start = token.checked_mul(d_model).ok_or_else(|| {
                    InferError::InvalidPrompt(format!(
                        "embedding row offset overflow for token {token}"
                    ))
                })?;
                let end = start.checked_add(d_model).ok_or_else(|| {
                    InferError::InvalidPrompt(format!(
                        "embedding row end overflow for token {token}"
                    ))
                })?;
                let row = data.get(start..end).ok_or_else(|| {
                    InferError::InvalidPrompt(format!(
                        "embedding row for token {token} out of bounds"
                    ))
                })?;
                out.extend_from_slice(row);
            }
        }
        QuantizedTensor::Q8_0(tensor) => {
            let per_row = blocks_per_row(d_model, Q8_0_BLOCK_SIZE, "Q8_0")?;
            let blocks = tensor.blocks();
            for &token in token_ids {
                for block in token_blocks(blocks, token, per_row, "Q8_0")? {
                    let scale = f16_bits_to_f32(block.scale_f16);
                    out.extend(block.quants.iter().map(|&quant| f32::from(quant) * scale));
                }
            }
        }
        QuantizedTensor::Q4_0(tensor) => {
            let per_row = blocks_per_row(d_model, Q4_0_BLOCK_SIZE, "Q4_0")?;
            let blocks = tensor.blocks();
            for &token in token_ids {
                for block in token_blocks(blocks, token, per_row, "Q4_0")? {
                    let scale = f16_bits_to_f32(block.scale_f16);
                    for &byte in &block.packed {
                        let lo = f32::from((i32::from(byte & 0x0F) - 8) as i8) * scale;
                        let hi = f32::from((i32::from(byte >> 4) - 8) as i8) * scale;
                        out.push(lo);
                        out.push(hi);
                    }
                }
            }
        }
        QuantizedTensor::Q4K(tensor) => {
            let per_row = blocks_per_row(d_model, Q4_K_BLOCK_SIZE, "Q4_K")?;
            let blocks = tensor.blocks();
            for &token in token_ids {
                for block in token_blocks(blocks, token, per_row, "Q4_K")? {
                    out.extend_from_slice(&block.dequantize_block());
                }
            }
        }
    }
    Ok(Tensor::from_slice(&out, [batch_size, seq_len, d_model])?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::InferError;
    use crate::inference_model::InferenceModel;
    use bitos_ai_model::ModelError;
    use bitos_ai_quant::QuantFormat;

    fn tiny_config(tie_embeddings: bool) -> ModelConfig {
        ModelConfig {
            vocab_size: 64,
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 64,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings,
        }
    }

    fn q4k_config() -> ModelConfig {
        ModelConfig {
            vocab_size: 16,
            d_model: 256,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 256,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: false,
        }
    }

    fn raw_weight_map(model: &TransformerLM) -> BTreeMap<String, Tensor> {
        let mut map = BTreeMap::new();
        map.insert(
            "model.embed_tokens.weight".to_owned(),
            model.tok_embeddings.weight.data().clone(),
        );
        for (layer_idx, layer) in model.layers.iter().enumerate() {
            let prefix = format!("model.layers.{layer_idx}");
            map.insert(
                format!("{prefix}.input_layernorm.weight"),
                layer.attn_norm.weight.data().clone(),
            );
            map.insert(
                format!("{prefix}.self_attn.q_proj.weight"),
                layer.attn.q_proj.weight.data().clone(),
            );
            map.insert(
                format!("{prefix}.self_attn.k_proj.weight"),
                layer.attn.k_proj.weight.data().clone(),
            );
            map.insert(
                format!("{prefix}.self_attn.v_proj.weight"),
                layer.attn.v_proj.weight.data().clone(),
            );
            map.insert(
                format!("{prefix}.self_attn.o_proj.weight"),
                layer.attn.o_proj.weight.data().clone(),
            );
            map.insert(
                format!("{prefix}.post_attention_layernorm.weight"),
                layer.ffn_norm.weight.data().clone(),
            );
            map.insert(
                format!("{prefix}.mlp.gate_proj.weight"),
                layer.ffn.gate_proj.weight.data().clone(),
            );
            map.insert(
                format!("{prefix}.mlp.up_proj.weight"),
                layer.ffn.up_proj.weight.data().clone(),
            );
            map.insert(
                format!("{prefix}.mlp.down_proj.weight"),
                layer.ffn.down_proj.weight.data().clone(),
            );
        }
        map.insert(
            "model.norm.weight".to_owned(),
            model.final_norm.weight.data().clone(),
        );
        if let Some(head) = &model.lm_head {
            map.insert("lm_head.weight".to_owned(), head.weight.data().clone());
        }
        map
    }

    fn f32_quant_map(model: &TransformerLM) -> BTreeMap<String, QuantizedTensor> {
        raw_weight_map(model)
            .into_iter()
            .map(|(key, tensor)| (key, QuantizedTensor::F32(tensor)))
            .collect()
    }

    fn quantized_map(
        model: &TransformerLM,
        select: impl Fn(&str) -> bool,
        format: QuantFormat,
    ) -> BTreeMap<String, QuantizedTensor> {
        raw_weight_map(model)
            .into_iter()
            .map(|(key, tensor)| {
                let weight = if select(&key) {
                    QuantizedTensor::quantize(&tensor, format).unwrap()
                } else {
                    QuantizedTensor::F32(tensor)
                };
                (key, weight)
            })
            .collect()
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        assert_eq!(a.dims(), b.dims(), "tensor shapes differ");
        let a_data = a.to_vec_f32().unwrap();
        let b_data = b.to_vec_f32().unwrap();
        a_data
            .iter()
            .zip(b_data.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn cosine_similarity(a: &Tensor, b: &Tensor) -> f32 {
        let a_data = a.to_vec_f32().unwrap();
        let b_data = b.to_vec_f32().unwrap();
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a_data.iter().zip(b_data.iter()) {
            let xf = f64::from(x);
            let yf = f64::from(y);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        (dot / (na.sqrt() * nb.sqrt())) as f32
    }

    #[test]
    fn all_f32_forward_matches_dense_and_supports_incremental_cache() {
        let cfg = tiny_config(true);
        let dense = TransformerLM::new(cfg.clone(), 42).unwrap();
        let quantized =
            QuantizedTransformer::from_tensors(cfg.clone(), &f32_quant_map(&dense)).unwrap();

        let tokens = [1usize, 5, 12, 3, 9, 4, 2, 18, 7, 11];
        let expected = dense.forward(&tokens, 2, 5).unwrap();
        let mut cache = quantized.new_kv_cache();
        let actual = quantized.forward_logits(&tokens, 2, 5, &mut cache).unwrap();
        assert!(max_abs_diff(&actual, &expected.data().clone()) < 1e-4);

        // Dequantizing an all-F32 model rebuilds an equivalent dense TransformerLM.
        let rebuilt = quantized.dequantize().unwrap();
        assert!(rebuilt.lm_head.is_none());
        let rebuilt_out = rebuilt.forward(&tokens, 2, 5).unwrap();
        assert!(max_abs_diff(&rebuilt_out.data().clone(), &expected.data().clone()) < 1e-4);

        // Prefill + incremental decode with a shared cache matches full forward.
        let prompt = [3usize, 14, 15, 9, 26, 5];
        let full = quantized
            .forward_logits(&prompt, 1, prompt.len(), &mut quantized.new_kv_cache())
            .unwrap();
        let vocab = cfg.vocab_size;
        let full_data = full.to_vec_f32().unwrap();

        let mut decode_cache = quantized.new_kv_cache();
        let prefill = quantized
            .forward_logits(&prompt[..3], 1, 3, &mut decode_cache)
            .unwrap();
        assert!(
            max_abs_diff(
                &prefill,
                &Tensor::from_slice(&full_data[..3 * vocab], [1, 3, vocab]).unwrap()
            ) < 1e-4
        );

        for pos in 3..prompt.len() {
            let step = quantized
                .forward_logits(&prompt[pos..=pos], 1, 1, &mut decode_cache)
                .unwrap();
            let expected_step =
                Tensor::from_slice(&full_data[pos * vocab..(pos + 1) * vocab], [1, 1, vocab])
                    .unwrap();
            assert!(max_abs_diff(&step, &expected_step) < 1e-4);
        }
    }

    #[test]
    fn q8_0_projections_match_dequantized_model_and_tolerate_cache_decoding() {
        let cfg = tiny_config(true);
        let dense = TransformerLM::new(cfg.clone(), 123).unwrap();
        let map = quantized_map(&dense, |key| key.contains("proj"), QuantFormat::Q8_0);
        let quantized = QuantizedTransformer::from_tensors(cfg.clone(), &map).unwrap();
        let dequantized = quantized.dequantize().unwrap();

        let tokens = [2usize, 7, 4, 15, 9, 1];
        let expected = dequantized.forward(&tokens, 1, tokens.len()).unwrap();
        let actual = quantized
            .forward_logits(&tokens, 1, tokens.len(), &mut quantized.new_kv_cache())
            .unwrap();
        assert!(max_abs_diff(&actual, &expected.data().clone()) < 1e-4);

        // Quantized output stays close to the original weights.
        let original = dense.forward(&tokens, 1, tokens.len()).unwrap();
        let similarity = cosine_similarity(&actual, original.data());
        assert!(
            similarity > 0.9,
            "Q8_0 logits deviated too far from original: cosine={similarity}"
        );

        // Incremental decoding against the same quantized model matches full forward.
        let vocab = cfg.vocab_size;
        let full_data = actual.to_vec_f32().unwrap();
        let mut cache = quantized.new_kv_cache();
        let prefill = quantized
            .forward_logits(&tokens[..3], 1, 3, &mut cache)
            .unwrap();
        let prefill_ref = Tensor::from_slice(&full_data[..3 * vocab], [1, 3, vocab]).unwrap();
        assert!(max_abs_diff(&prefill, &prefill_ref) < 1e-4);
        for pos in 3..tokens.len() {
            let step = quantized
                .forward_logits(&tokens[pos..=pos], 1, 1, &mut cache)
                .unwrap();
            let step_ref =
                Tensor::from_slice(&full_data[pos * vocab..(pos + 1) * vocab], [1, 1, vocab])
                    .unwrap();
            assert!(max_abs_diff(&step, &step_ref) < 1e-4);
        }
    }

    #[test]
    fn q4_0_full_model_with_quantized_embeddings_and_untied_head() {
        let cfg = tiny_config(false);
        let dense = TransformerLM::new(cfg.clone(), 77).unwrap();
        let raw_bytes: usize = raw_weight_map(&dense).values().map(|t| t.numel() * 4).sum();
        let map = quantized_map(&dense, |key| !key.contains("norm"), QuantFormat::Q4_0);
        let quantized = QuantizedTransformer::from_tensors(cfg.clone(), &map).unwrap();
        assert!(quantized.lm_head.is_some());
        assert!(
            quantized.byte_len() * 2 < raw_bytes,
            "expected >2x compaction, got {} vs {raw_bytes}",
            quantized.byte_len()
        );

        let tokens = [6usize, 1, 30, 8];
        let expected = quantized
            .dequantize()
            .unwrap()
            .forward(&tokens, 1, tokens.len())
            .unwrap();
        let actual = quantized
            .forward_logits(&tokens, 1, tokens.len(), &mut quantized.new_kv_cache())
            .unwrap();
        assert!(max_abs_diff(&actual, &expected.data().clone()) < 1e-4);
    }

    #[test]
    fn q4_k_aligned_tiny_model_matches_dequantized_dense() {
        let cfg = q4k_config();
        let dense = TransformerLM::new(cfg.clone(), 9).unwrap();
        let map = quantized_map(&dense, |key| !key.contains("norm"), QuantFormat::Q4K);
        let quantized = QuantizedTransformer::from_tensors(cfg.clone(), &map).unwrap();
        assert!(quantized.lm_head.is_some());

        let tokens = [1usize, 5, 2, 9];
        let expected = quantized
            .dequantize()
            .unwrap()
            .forward(&tokens, 1, tokens.len())
            .unwrap();
        let actual = quantized
            .forward_logits(&tokens, 1, tokens.len(), &mut quantized.new_kv_cache())
            .unwrap();
        assert!(max_abs_diff(&actual, &expected.data().clone()) < 1e-4);
    }

    #[test]
    fn from_tensors_and_forward_validate_inputs() {
        let cfg = tiny_config(false);
        let dense = TransformerLM::new(cfg.clone(), 11).unwrap();
        let base = f32_quant_map(&dense);

        let mut missing = base.clone();
        missing.remove("model.layers.0.mlp.down_proj.weight");
        let err = QuantizedTransformer::from_tensors(cfg.clone(), &missing).unwrap_err();
        assert!(matches!(
            err,
            InferError::Model(ModelError::MissingWeight { ref name })
                if name == "model.layers.0.mlp.down_proj.weight"
        ));

        let mut unknown = base.clone();
        unknown.insert(
            "model.layers.0.unexpected.weight".to_owned(),
            QuantizedTensor::F32(Tensor::zeros([2, 2], DType::F32, Device::Cpu).unwrap()),
        );
        let err = QuantizedTransformer::from_tensors(cfg.clone(), &unknown).unwrap_err();
        assert!(matches!(
            err,
            InferError::Model(ModelError::UnsupportedFormat(ref msg))
                if msg.contains("unexpected tensor")
        ));

        let mut wrong_shape = base.clone();
        wrong_shape.insert(
            "model.norm.weight".to_owned(),
            QuantizedTensor::F32(Tensor::ones([3], DType::F32, Device::Cpu).unwrap()),
        );
        let err = QuantizedTransformer::from_tensors(cfg.clone(), &wrong_shape).unwrap_err();
        assert!(matches!(
            err,
            InferError::Model(ModelError::WeightShapeMismatch { ref name, .. })
                if name == "model.norm.weight"
        ));

        let mut quantized_norm = base.clone();
        quantized_norm.insert(
            "model.norm.weight".to_owned(),
            QuantizedTensor::quantize(
                &Tensor::ones([cfg.d_model], DType::F32, Device::Cpu).unwrap(),
                QuantFormat::Q8_0,
            )
            .unwrap(),
        );
        let err = QuantizedTransformer::from_tensors(cfg.clone(), &quantized_norm).unwrap_err();
        assert!(matches!(
            err,
            InferError::Model(ModelError::UnsupportedFormat(ref msg))
                if msg.contains("raw F32")
        ));

        let quantized = QuantizedTransformer::from_tensors(cfg.clone(), &base).unwrap();

        let bad_token =
            quantized.forward_logits(&[cfg.vocab_size], 1, 1, &mut quantized.new_kv_cache());
        assert!(matches!(bad_token, Err(InferError::InvalidPrompt(_))));

        let mut wrong_layers = ModelKvCache::new(cfg.n_layers + 1);
        let bad_cache = quantized.forward_logits(&[1], 1, 1, &mut wrong_layers);
        assert!(matches!(
            bad_cache,
            Err(InferError::Model(ModelError::InvalidConfig(_)))
        ));

        let too_long = vec![0usize; cfg.max_seq_len + 1];
        let overflow =
            quantized.forward_logits(&too_long, 1, too_long.len(), &mut quantized.new_kv_cache());
        assert!(matches!(
            overflow,
            Err(InferError::Model(ModelError::ContextLengthExceeded { .. }))
        ));

        let mismatch = quantized.forward_logits(&[1, 2, 3], 1, 2, &mut quantized.new_kv_cache());
        assert!(matches!(mismatch, Err(InferError::InvalidPrompt(_))));

        // Tied models build without lm_head and ignore a stray lm_head.weight.
        let tied_cfg = tiny_config(true);
        let tied_model = TransformerLM::new(tied_cfg.clone(), 11).unwrap();
        let mut tied_map = raw_weight_map(&tied_model);
        tied_map.insert(
            "lm_head.weight".to_owned(),
            Tensor::zeros([cfg.vocab_size, cfg.d_model], DType::F32, Device::Cpu).unwrap(),
        );
        let tied_quantized: BTreeMap<String, QuantizedTensor> = tied_map
            .into_iter()
            .map(|(key, tensor)| (key, QuantizedTensor::F32(tensor)))
            .collect();
        let tied = QuantizedTransformer::from_tensors(tied_cfg, &tied_quantized).unwrap();
        assert!(tied.lm_head.is_none());
        let tokens = [2usize, 4, 6];
        let actual = tied
            .forward_logits(&tokens, 1, tokens.len(), &mut tied.new_kv_cache())
            .unwrap();
        let expected = tied_model.forward(&tokens, 1, tokens.len()).unwrap();
        assert!(max_abs_diff(&actual, &expected.data().clone()) < 1e-4);
    }

    #[test]
    fn usable_as_dyn_inference_model() {
        let cfg = tiny_config(true);
        let dense = TransformerLM::new(cfg.clone(), 5).unwrap();
        let quantized =
            QuantizedTransformer::from_tensors(cfg.clone(), &f32_quant_map(&dense)).unwrap();
        let model: &dyn InferenceModel = &quantized;
        assert_eq!(model.config(), &cfg);
        let mut cache = model.new_kv_cache();
        assert_eq!(cache.n_layers(), cfg.n_layers);
        let tokens = [1usize, 2, 3];
        let actual = model
            .forward_logits(&tokens, 1, tokens.len(), &mut cache)
            .unwrap();
        assert_eq!(actual.dims(), &[1, tokens.len(), cfg.vocab_size]);
        let expected = dense.forward(&tokens, 1, tokens.len()).unwrap();
        assert!(max_abs_diff(&actual, &expected.data().clone()) < 1e-4);
    }
}
