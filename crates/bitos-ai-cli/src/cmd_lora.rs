//! `bitos-ai lora` — LoRA Swarm adapter merge CLI (Linear / TIES / DARE).
//!
//! Reads `.btla` adapters produced by `bitos-ai train --lora-rank --adapter-out`,
//! merges them into dense weight deltas keyed by model weight names, and either
//! writes the dense delta map (`.safetensors`) or applies it to a base model.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use bitos_ai_core::{Tensor, Var};
use bitos_ai_model::{TransformerLM, load_safetensors_auto, save_safetensors};
use bitos_ai_net::p2p::{
    DareConfig, LinearMergeConfig, LoraAdapter, LoraMergeMethod, MergedLoraDelta, TiesConfig,
    merge_lora_adapters,
};
use serde::Serialize;

use crate::cli::{LoraAction, LoraMergeArgs, LoraMergeMethodArg};

const DELTA_FORMAT_VERSION: &str = "1";

const META_METHOD: &str = "lora_merge_method";
const META_SOURCE_ADAPTERS: &str = "lora_source_adapters";
const META_BASE_MODEL: &str = "lora_base_model";
const META_L2_NORM: &str = "lora_delta_l2_norm";
const META_FORMAT_VERSION: &str = "lora_delta_format_version";

const EXPECTED_MODULE_CONVENTION: &str =
    "model.layers.<i>.self_attn.{q_proj,k_proj,v_proj,o_proj}.weight";

/// Machine-readable summary emitted by `bitos-ai lora merge` (and `--json`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LoraMergeSummary {
    pub method: String,
    pub source_adapters: Vec<String>,
    pub base_model: Option<String>,
    pub modules: usize,
    pub l2_norm: f32,
    pub output: String,
    pub delta_out: Option<String>,
}

/// Execute `bitos-ai lora ...`.
pub fn run_lora_action(action: &LoraAction) -> Result<()> {
    match action {
        LoraAction::Merge(args) => {
            let summary = run_lora_merge(args)?;
            print_lora_merge_summary(&summary, args.json)?;
        }
    }
    Ok(())
}

/// Validate inputs, merge adapters, and write the requested output file(s).
pub fn run_lora_merge(args: &LoraMergeArgs) -> Result<LoraMergeSummary> {
    let weights = validate_merge_args(args)?;
    let adapters = load_adapters(&args.input)?;
    let method = build_merge_method(args, weights);
    let merged = merge_lora_adapters(&adapters, &method).with_context(|| {
        format!(
            "failed to merge {} LoRA adapter(s) with {}",
            adapters.len(),
            args.method.as_str()
        )
    })?;
    let l2_norm = merged
        .l2_norm()
        .context("failed to compute merged LoRA delta L2 norm")?;
    let metadata = merge_metadata(args, &merged, l2_norm);

    if let Some(base_path) = args.base_model.as_deref() {
        let (cfg, mut model) = load_safetensors_auto(base_path)
            .with_context(|| format!("failed to load base model {}", base_path.display()))?;
        apply_deltas_to_model(&mut model, &merged.deltas)?;
        let mut model_metadata = metadata.clone();
        cfg.insert_safetensors_metadata(&mut model_metadata)
            .context("failed to embed model config metadata")?;
        ensure_parent_dir(&args.output)?;
        model
            .save_safetensors(&args.output, &model_metadata)
            .with_context(|| {
                format!(
                    "failed to save merged model weights to {}",
                    args.output.display()
                )
            })?;
        if let Some(delta_out) = args.delta_out.as_deref() {
            write_delta_map(delta_out, &merged.deltas, &metadata)?;
        }
    } else {
        write_delta_map(&args.output, &merged.deltas, &metadata)?;
        if let Some(delta_out) = args.delta_out.as_deref() {
            write_delta_map(delta_out, &merged.deltas, &metadata)?;
        }
    }

    Ok(LoraMergeSummary {
        method: args.method.as_str().to_owned(),
        source_adapters: merged.source_adapters.clone(),
        base_model: merged.base_model.clone(),
        modules: merged.deltas.len(),
        l2_norm,
        output: args.output.display().to_string(),
        delta_out: args
            .delta_out
            .as_ref()
            .map(|path| path.display().to_string()),
    })
}

fn validate_merge_args(args: &LoraMergeArgs) -> Result<Option<Vec<f32>>> {
    if args.input.is_empty() {
        bail!("at least one --input LoRA adapter is required");
    }
    if !args.density.is_finite() || args.density <= 0.0 || args.density > 1.0 {
        bail!(
            "--density must be finite and in (0, 1], got {}",
            args.density
        );
    }
    if !args.dropout.is_finite() || !(0.0..1.0).contains(&args.dropout) {
        bail!(
            "--dropout must be finite and in [0, 1), got {}",
            args.dropout
        );
    }
    if args
        .delta_out
        .as_ref()
        .is_some_and(|delta_out| delta_out == &args.output)
    {
        bail!("--delta-out must differ from --output");
    }
    let weights = parse_weights(args.weights.as_deref(), args.input.len())?;
    if matches!(
        args.method,
        LoraMergeMethodArg::Ties | LoraMergeMethodArg::Dare
    ) && let Some(weights) = &weights
        && let Some(&bad) = weights.iter().find(|weight| **weight < 0.0)
    {
        bail!(
            "--weights must be non-negative for {} merge, got {bad}",
            args.method.as_str()
        );
    }
    Ok(weights)
}

fn parse_weights(raw: Option<&str>, expected_count: usize) -> Result<Option<Vec<f32>>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let mut weights = Vec::new();
    for token in raw.split(',') {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            bail!("--weights contains an empty entry: `{raw}`");
        }
        let value: f32 = trimmed
            .parse()
            .map_err(|_| anyhow!("invalid merge weight `{trimmed}` in --weights"))?;
        if !value.is_finite() {
            bail!("--weights values must be finite, got `{trimmed}`");
        }
        weights.push(value);
    }
    if weights.len() != expected_count {
        bail!(
            "--weights length mismatch: adapters={expected_count}, weights={}",
            weights.len()
        );
    }
    Ok(Some(weights))
}

fn load_adapters(paths: &[PathBuf]) -> Result<Vec<LoraAdapter>> {
    let mut adapters = Vec::with_capacity(paths.len());
    for path in paths {
        let bytes = std::fs::read(path)
            .with_context(|| format!("failed to read LoRA adapter {}", path.display()))?;
        if bytes.is_empty() {
            bail!("LoRA adapter file {} is empty", path.display());
        }
        let adapter = LoraAdapter::decode(&bytes)
            .with_context(|| format!("failed to decode LoRA adapter {}", path.display()))?;
        adapters.push(adapter);
    }
    Ok(adapters)
}

fn build_merge_method(args: &LoraMergeArgs, weights: Option<Vec<f32>>) -> LoraMergeMethod {
    let normalize = !args.no_normalize;
    match args.method {
        LoraMergeMethodArg::Linear => {
            LoraMergeMethod::Linear(LinearMergeConfig { weights, normalize })
        }
        LoraMergeMethodArg::Ties => LoraMergeMethod::Ties(TiesConfig {
            density: args.density,
            weights,
            normalize,
        }),
        LoraMergeMethodArg::Dare => LoraMergeMethod::Dare(DareConfig {
            drop_prob: args.dropout,
            seed: args.seed,
            rescale: true,
            weights,
            normalize,
        }),
    }
}

fn merge_metadata(
    args: &LoraMergeArgs,
    merged: &MergedLoraDelta,
    l2_norm: f32,
) -> BTreeMap<String, String> {
    let mut metadata = BTreeMap::new();
    metadata.insert(META_METHOD.to_owned(), args.method.as_str().to_owned());
    metadata.insert(
        META_SOURCE_ADAPTERS.to_owned(),
        merged.source_adapters.join(","),
    );
    metadata.insert(META_L2_NORM.to_owned(), l2_norm.to_string());
    metadata.insert(
        META_FORMAT_VERSION.to_owned(),
        DELTA_FORMAT_VERSION.to_owned(),
    );
    if let Some(base) = &merged.base_model {
        metadata.insert(META_BASE_MODEL.to_owned(), base.clone());
    }
    metadata
}

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create output directory {}", parent.display()))?;
    }
    Ok(())
}

fn write_delta_map(
    path: &Path,
    deltas: &BTreeMap<String, Tensor>,
    metadata: &BTreeMap<String, String>,
) -> Result<()> {
    ensure_parent_dir(path)?;
    let named: Vec<(String, &Tensor)> = deltas
        .iter()
        .map(|(name, tensor)| (name.clone(), tensor))
        .collect();
    save_safetensors(path, &named, metadata)
        .with_context(|| format!("failed to save merged LoRA delta to {}", path.display()))?;
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AttentionProjection {
    Q,
    K,
    V,
    O,
}

fn parse_module_name(module: &str) -> Result<(usize, AttentionProjection)> {
    let rest = module.strip_prefix("model.layers.").ok_or_else(|| {
        anyhow!("unknown LoRA module `{module}`; expected `{EXPECTED_MODULE_CONVENTION}`")
    })?;
    let (idx_str, tail) = rest.split_once('.').ok_or_else(|| {
        anyhow!("unknown LoRA module `{module}`; expected `{EXPECTED_MODULE_CONVENTION}`")
    })?;
    let layer_idx: usize = idx_str.parse().map_err(|_| {
        anyhow!(
            "unknown LoRA module `{module}`: layer index `{idx_str}` is not valid; expected `{EXPECTED_MODULE_CONVENTION}`"
        )
    })?;
    let proj_name = tail
        .strip_prefix("self_attn.")
        .and_then(|value| value.strip_suffix(".weight"))
        .ok_or_else(|| {
            anyhow!("unknown LoRA module `{module}`; expected `{EXPECTED_MODULE_CONVENTION}`")
        })?;
    let projection = match proj_name {
        "q_proj" => AttentionProjection::Q,
        "k_proj" => AttentionProjection::K,
        "v_proj" => AttentionProjection::V,
        "o_proj" => AttentionProjection::O,
        other => bail!(
            "unknown LoRA module `{module}`: unsupported projection `{other}`; expected `{EXPECTED_MODULE_CONVENTION}`"
        ),
    };
    Ok((layer_idx, projection))
}

fn apply_deltas_to_model(
    model: &mut TransformerLM,
    deltas: &BTreeMap<String, Tensor>,
) -> Result<()> {
    let layer_count = model.layers.len();
    for (module, delta) in deltas {
        let (layer_idx, projection) = parse_module_name(module)?;
        let layer = model.layers.get_mut(layer_idx).ok_or_else(|| {
            anyhow!(
                "LoRA module `{module}` references layer {layer_idx}, but base model has only {layer_count} layer(s)"
            )
        })?;
        let weight = match projection {
            AttentionProjection::Q => &mut layer.attn.q_proj.weight,
            AttentionProjection::K => &mut layer.attn.k_proj.weight,
            AttentionProjection::V => &mut layer.attn.v_proj.weight,
            AttentionProjection::O => &mut layer.attn.o_proj.weight,
        };
        let base_dims = weight.data().dims().to_vec();
        if base_dims != delta.dims() {
            bail!(
                "shape mismatch for `{module}`: base weight {base_dims:?} vs merged delta {:?}",
                delta.dims()
            );
        }
        let updated = weight
            .data()
            .add(delta)
            .with_context(|| format!("failed to apply LoRA delta to `{module}`"))?;
        *weight = Var::param(updated);
    }
    Ok(())
}

fn print_lora_merge_summary(summary: &LoraMergeSummary, json: bool) -> Result<()> {
    if json {
        let rendered = serde_json::to_string_pretty(summary)
            .context("failed to serialize LoRA merge summary as JSON")?;
        println!("{rendered}");
        return Ok(());
    }
    println!(
        "Merged LoRA adapters: method={}, adapters={}, modules={}, l2_norm={:.6}",
        summary.method,
        summary.source_adapters.len(),
        summary.modules,
        summary.l2_norm
    );
    println!("Source adapters: {}", summary.source_adapters.join(", "));
    if let Some(base) = &summary.base_model {
        println!("Base model: {base}");
    }
    println!("Output: {}", summary.output);
    if let Some(delta_out) = &summary.delta_out {
        println!("Delta output: {delta_out}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use bitos_ai_model::{MmapSafetensors, ModelConfig, TransformerLM, load_safetensors_auto};
    use bitos_ai_net::p2p::ActivationCodec;

    use super::*;
    use crate::cli::{LoraAction, LoraMergeArgs, LoraMergeMethodArg};

    const Q_MODULE: &str = "model.layers.0.self_attn.q_proj.weight";

    fn temp_dir(tag: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "bitos_ai_cmd_lora_{tag}_{}_{nanos}_{n}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn merge_args(inputs: &[PathBuf], output: &Path) -> LoraMergeArgs {
        LoraMergeArgs {
            input: inputs.to_vec(),
            method: LoraMergeMethodArg::Linear,
            weights: None,
            no_normalize: false,
            density: 0.2,
            dropout: 0.9,
            seed: 42,
            base_model: None,
            output: output.to_path_buf(),
            delta_out: None,
            json: false,
        }
    }

    fn write_adapter(path: &Path, adapter: &LoraAdapter) {
        let bytes = adapter.encode(ActivationCodec::F32).unwrap();
        fs::write(path, bytes).unwrap();
    }

    /// Build a rank-2 / alpha-4 adapter (`scaling = 2.0`) whose `A` matrix projects onto the
    /// first two input columns, making the dense delta `2 * B` easy to predict.
    fn linear_adapter(
        id: &str,
        module: &str,
        out_dim: usize,
        in_dim: usize,
        b_values: &[f32],
    ) -> LoraAdapter {
        let rank = 2usize;
        let mut adapter = LoraAdapter::new(id, None, rank, 4.0).unwrap();
        let mut a = vec![0.0f32; rank * in_dim];
        a[0] = 1.0;
        a[in_dim + 1] = 1.0;
        let a = Tensor::from_slice(&a, [rank, in_dim]).unwrap();
        let b = Tensor::from_slice(b_values, [out_dim, rank]).unwrap();
        adapter.insert_pair(module, a, b).unwrap();
        adapter
    }

    fn pseudo_values(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let unit = ((state >> 33) as f32) / ((1u32 << 31) as f32);
                unit - 0.5
            })
            .collect()
    }

    fn named_adapter(id: &str, specs: &[(&str, usize, usize)], seed: u64) -> LoraAdapter {
        let rank = 2usize;
        let mut adapter = LoraAdapter::new(id, None, rank, 4.0).unwrap();
        for (idx, (module, in_dim, out_dim)) in specs.iter().enumerate() {
            let base_seed = seed.wrapping_add((idx as u64) * 100);
            let a = Tensor::from_slice(&pseudo_values(rank * in_dim, base_seed), [rank, *in_dim])
                .unwrap();
            let b = Tensor::from_slice(
                &pseudo_values(out_dim * rank, base_seed.wrapping_add(1)),
                [*out_dim, rank],
            )
            .unwrap();
            adapter.insert_pair(*module, a, b).unwrap();
        }
        adapter
    }

    fn tensor_values(path: &Path, name: &str) -> (Vec<f32>, Vec<usize>) {
        let st = MmapSafetensors::open(path).unwrap();
        let tensor = st.load_tensor_f32(name).unwrap();
        (tensor.to_vec_f32().unwrap(), tensor.dims().to_vec())
    }

    fn tiny_model_config() -> ModelConfig {
        ModelConfig {
            vocab_size: 48,
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    fn model_weight(model: &TransformerLM, module: &str) -> Vec<f32> {
        let (layer_idx, projection) = parse_module_name(module).unwrap();
        let layer = &model.layers[layer_idx];
        let weight = match projection {
            AttentionProjection::Q => &layer.attn.q_proj.weight,
            AttentionProjection::K => &layer.attn.k_proj.weight,
            AttentionProjection::V => &layer.attn.v_proj.weight,
            AttentionProjection::O => &layer.attn.o_proj.weight,
        };
        weight.data().to_vec_f32().unwrap()
    }

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len());
        for (got, want) in actual.iter().zip(expected) {
            assert!(
                (got - want).abs() < tol,
                "value mismatch: got {got}, expected {want}"
            );
        }
    }

    #[test]
    fn lora_merge_linear_writes_averaged_and_unormalized_deltas() {
        let dir = temp_dir("linear");
        let a = linear_adapter("adapter-a", Q_MODULE, 3, 3, &[1.0, 0.0, 0.0, 2.0, 3.0, 0.0]);
        let b = linear_adapter(
            "adapter-b",
            Q_MODULE,
            3,
            3,
            &[2.0, 1.0, 0.0, -1.0, 1.0, 1.0],
        );
        let a_path = dir.join("a.btla");
        let b_path = dir.join("b.btla");
        write_adapter(&a_path, &a);
        write_adapter(&b_path, &b);

        let out = dir.join("nested/merged_delta.safetensors");
        let delta_out = dir.join("copy/delta.safetensors");
        let mut args = merge_args(&[a_path.clone(), b_path.clone()], &out);
        args.delta_out = Some(delta_out.clone());
        let summary = run_lora_merge(&args).unwrap();
        assert_eq!(summary.method, "linear");
        assert_eq!(summary.source_adapters, vec!["adapter-a", "adapter-b"]);
        assert_eq!(summary.base_model, None);
        assert_eq!(summary.modules, 1);
        assert!(summary.l2_norm > 0.0 && summary.l2_norm.is_finite());
        assert_eq!(summary.output, out.display().to_string());
        assert_eq!(summary.delta_out, Some(delta_out.display().to_string()));

        let st = MmapSafetensors::open(&out).unwrap();
        assert_eq!(
            st.metadata().get(META_METHOD).map(String::as_str),
            Some("linear")
        );
        assert_eq!(
            st.metadata().get(META_SOURCE_ADAPTERS).map(String::as_str),
            Some("adapter-a,adapter-b")
        );
        assert_eq!(
            st.metadata().get(META_FORMAT_VERSION).map(String::as_str),
            Some(DELTA_FORMAT_VERSION)
        );
        assert!(st.metadata().contains_key(META_L2_NORM));
        drop(st);

        let (values, dims) = tensor_values(&out, Q_MODULE);
        assert_eq!(dims, vec![3, 3]);
        assert_close(
            &values,
            &[3.0, 1.0, 0.0, 0.0, 1.0, 0.0, 4.0, 1.0, 0.0],
            1e-5,
        );
        // `--delta-out` writes the same dense delta map.
        let (delta_copy, delta_dims) = tensor_values(&delta_out, Q_MODULE);
        assert_eq!(delta_dims, vec![3, 3]);
        assert_close(&delta_copy, &values, 1e-6);

        // Weighted sum without normalization.
        let sum_out = dir.join("sum.safetensors");
        let mut sum_args = merge_args(&[a_path, b_path], &sum_out);
        sum_args.weights = Some("1,2".to_owned());
        sum_args.no_normalize = true;
        let sum_summary = run_lora_merge(&sum_args).unwrap();
        assert_eq!(sum_summary.modules, 1);
        let (sum_values, sum_dims) = tensor_values(&sum_out, Q_MODULE);
        assert_eq!(sum_dims, vec![3, 3]);
        assert_close(
            &sum_values,
            &[10.0, 4.0, 0.0, 0.0, 0.0, 0.0, 10.0, 4.0, 0.0],
            1e-5,
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lora_merge_ties_and_dare_are_finite_deterministic_and_named() {
        let dir = temp_dir("ties_dare");
        let module = "model.layers.1.self_attn.o_proj.weight";
        let a = named_adapter("wide-a", &[(module, 8, 8)], 11);
        let b = named_adapter("wide-b", &[(module, 8, 8)], 22);
        let a_path = dir.join("a.btla");
        let b_path = dir.join("b.btla");
        write_adapter(&a_path, &a);
        write_adapter(&b_path, &b);

        // TIES
        let ties_out = dir.join("ties.safetensors");
        let mut ties_args = merge_args(&[a_path.clone(), b_path.clone()], &ties_out);
        ties_args.method = LoraMergeMethodArg::Ties;
        ties_args.density = 0.5;
        let ties_summary = run_lora_merge(&ties_args).unwrap();
        assert_eq!(ties_summary.method, "ties");
        assert_eq!(ties_summary.source_adapters, vec!["wide-a", "wide-b"]);
        assert_eq!(ties_summary.modules, 1);
        let (ties_values, ties_dims) = tensor_values(&ties_out, module);
        assert_eq!(ties_dims, vec![8, 8]);
        assert!(ties_values.iter().all(|value| value.is_finite()));
        let st = MmapSafetensors::open(&ties_out).unwrap();
        assert_eq!(
            st.metadata().get(META_METHOD).map(String::as_str),
            Some("ties")
        );
        assert_eq!(
            st.metadata().get(META_SOURCE_ADAPTERS).map(String::as_str),
            Some("wide-a,wide-b")
        );

        // DARE determinism with the same seed, variation with a different seed.
        let dare_out_1 = dir.join("dare1.safetensors");
        let dare_out_2 = dir.join("dare2.safetensors");
        let dare_out_3 = dir.join("dare3.safetensors");
        let mut dare_args = merge_args(&[a_path.clone(), b_path.clone()], &dare_out_1);
        dare_args.method = LoraMergeMethodArg::Dare;
        dare_args.dropout = 0.5;
        dare_args.seed = 42;
        let dare_summary = run_lora_merge(&dare_args).unwrap();
        assert_eq!(dare_summary.method, "dare");
        assert_eq!(dare_summary.source_adapters, vec!["wide-a", "wide-b"]);
        assert_eq!(dare_summary.modules, 1);
        let (dare_values_1, dare_dims) = tensor_values(&dare_out_1, module);
        assert_eq!(dare_dims, vec![8, 8]);
        assert!(dare_values_1.iter().all(|value| value.is_finite()));

        dare_args.output = dare_out_2.clone();
        run_lora_merge(&dare_args).unwrap();
        assert_eq!(
            fs::read(&dare_out_1).unwrap(),
            fs::read(&dare_out_2).unwrap(),
            "DARE merge must be deterministic for the same seed"
        );
        let (dare_values_2, _) = tensor_values(&dare_out_2, module);
        assert_eq!(dare_values_1, dare_values_2);

        dare_args.output = dare_out_3.clone();
        dare_args.seed = 9999;
        run_lora_merge(&dare_args).unwrap();
        let (dare_values_3, _) = tensor_values(&dare_out_3, module);
        assert_ne!(
            dare_values_1, dare_values_3,
            "different DARE seeds should change the drop mask"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn lora_merge_applies_dense_delta_to_base_model_and_preserves_base() {
        let dir = temp_dir("base_model");
        let cfg = tiny_model_config();
        let base = TransformerLM::new(cfg.clone(), 42).unwrap();
        let base_path = dir.join("base/model.safetensors");
        fs::create_dir_all(base_path.parent().unwrap()).unwrap();
        let mut base_meta = BTreeMap::new();
        cfg.insert_safetensors_metadata(&mut base_meta).unwrap();
        base.save_safetensors(&base_path, &base_meta).unwrap();
        let base_bytes = fs::read(&base_path).unwrap();

        let specs = [
            ("model.layers.0.self_attn.q_proj.weight", 32, 32),
            ("model.layers.0.self_attn.k_proj.weight", 32, 16),
            ("model.layers.0.self_attn.v_proj.weight", 32, 16),
            ("model.layers.0.self_attn.o_proj.weight", 32, 32),
            ("model.layers.1.self_attn.q_proj.weight", 32, 32),
            ("model.layers.1.self_attn.k_proj.weight", 32, 16),
            ("model.layers.1.self_attn.v_proj.weight", 32, 16),
            ("model.layers.1.self_attn.o_proj.weight", 32, 32),
        ];
        let a = named_adapter("alpha", &specs, 101);
        let b = named_adapter("beta", &specs, 202);
        let a_path = dir.join("alpha.btla");
        let b_path = dir.join("beta.btla");
        write_adapter(&a_path, &a);
        write_adapter(&b_path, &b);

        let merged_path = dir.join("out/merged.safetensors");
        let delta_path = dir.join("out/delta.safetensors");
        let mut args = merge_args(&[a_path, b_path], &merged_path);
        args.base_model = Some(base_path.clone());
        args.delta_out = Some(delta_path.clone());
        let summary = run_lora_merge(&args).unwrap();
        assert_eq!(summary.method, "linear");
        assert_eq!(summary.base_model, None);
        assert_eq!(summary.modules, specs.len());
        assert_eq!(summary.delta_out, Some(delta_path.display().to_string()));

        let (loaded_cfg, merged_model) = load_safetensors_auto(&merged_path).unwrap();
        assert_eq!(loaded_cfg, cfg);

        let delta_store = MmapSafetensors::open(&delta_path).unwrap();
        assert_eq!(delta_store.tensors().len(), specs.len());
        for (module, _, _) in specs {
            let delta = delta_store.load_tensor_f32(module).unwrap();
            let mut expected = model_weight(&base, module);
            let delta_values = delta.to_vec_f32().unwrap();
            for (base_value, delta_value) in expected.iter_mut().zip(&delta_values) {
                *base_value += delta_value;
            }
            let actual = model_weight(&merged_model, module);
            assert_close(&actual, &expected, 1e-5);
        }
        drop(delta_store);

        let tokens = [1usize, 5, 9, 13];
        let base_logits = base
            .forward(&tokens, 1, tokens.len())
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
        let merged_logits = merged_model
            .forward(&tokens, 1, tokens.len())
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
        assert!(
            merged_logits.iter().all(|value| value.is_finite()),
            "merged model logits must be finite"
        );
        assert_ne!(base_logits, merged_logits);

        let merged_store = MmapSafetensors::open(&merged_path).unwrap();
        let metadata = merged_store.metadata();
        assert_eq!(
            metadata.get(META_METHOD).map(String::as_str),
            Some("linear")
        );
        assert_eq!(
            metadata.get(META_SOURCE_ADAPTERS).map(String::as_str),
            Some("alpha,beta")
        );
        assert_eq!(
            metadata.get(META_FORMAT_VERSION).map(String::as_str),
            Some(DELTA_FORMAT_VERSION)
        );
        assert!(metadata.contains_key(META_L2_NORM));
        assert!(metadata.contains_key("bitos.model_config"));
        drop(merged_store);

        assert_eq!(
            fs::read(&base_path).unwrap(),
            base_bytes,
            "base model file must not be modified"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn lora_merge_rejects_invalid_inputs_and_arguments() {
        let dir = temp_dir("errors");
        let adapter = linear_adapter("ok", Q_MODULE, 3, 3, &[1.0, 0.0, 0.0, 2.0, 3.0, 0.0]);
        let good_path = dir.join("good.btla");
        write_adapter(&good_path, &adapter);

        // Malformed magic.
        let bad_magic = dir.join("bad_magic.btla");
        fs::write(&bad_magic, b"NOPE-some-bytes").unwrap();
        let out = dir.join("out.safetensors");
        let err = run_lora_merge(&merge_args(&[bad_magic], &out)).unwrap_err();
        assert!(
            format!("{err:#}").contains("failed to decode LoRA adapter"),
            "{err:#}"
        );

        // Empty and missing adapter files.
        let empty = dir.join("empty.btla");
        fs::write(&empty, []).unwrap();
        let err = run_lora_merge(&merge_args(&[empty], &out)).unwrap_err();
        assert!(format!("{err:#}").contains("is empty"), "{err:#}");
        let err = run_lora_merge(&merge_args(&[dir.join("missing.btla")], &out)).unwrap_err();
        assert!(
            format!("{err:#}").contains("failed to read LoRA adapter"),
            "{err:#}"
        );

        // Weights length mismatch and non-finite weights.
        let mut args = merge_args(std::slice::from_ref(&good_path), &out);
        args.weights = Some("1,2".to_owned());
        let err = run_lora_merge(&args).unwrap_err();
        assert!(
            format!("{err:#}").contains("--weights length mismatch"),
            "{err:#}"
        );
        let mut args = merge_args(std::slice::from_ref(&good_path), &out);
        args.weights = Some("NaN".to_owned());
        assert!(run_lora_merge(&args).is_err());

        // Negative weights are rejected for TIES/DARE but allowed for linear.
        let mut args = merge_args(std::slice::from_ref(&good_path), &out);
        args.weights = Some("-1".to_owned());
        assert!(run_lora_merge(&args).is_ok());
        let mut args = merge_args(
            std::slice::from_ref(&good_path),
            &dir.join("ties_negative.safetensors"),
        );
        args.method = LoraMergeMethodArg::Ties;
        args.weights = Some("-1".to_owned());
        let err = run_lora_merge(&args).unwrap_err();
        assert!(format!("{err:#}").contains("non-negative"), "{err:#}");

        // Invalid density/dropout.
        let mut args = merge_args(std::slice::from_ref(&good_path), &out);
        args.method = LoraMergeMethodArg::Ties;
        args.density = 0.0;
        assert!(run_lora_merge(&args).is_err());
        args.density = 1.5;
        assert!(run_lora_merge(&args).is_err());
        let mut args = merge_args(std::slice::from_ref(&good_path), &out);
        args.method = LoraMergeMethodArg::Dare;
        args.dropout = 1.0;
        assert!(run_lora_merge(&args).is_err());
        args.dropout = -0.1;
        assert!(run_lora_merge(&args).is_err());

        // --delta-out must differ from --output.
        let mut args = merge_args(std::slice::from_ref(&good_path), &out);
        args.delta_out = Some(out.clone());
        let err = run_lora_merge(&args).unwrap_err();
        assert!(
            format!("{err:#}").contains("--delta-out must differ"),
            "{err:#}"
        );

        // Missing base model path.
        let mut args = merge_args(std::slice::from_ref(&good_path), &out);
        args.base_model = Some(dir.join("missing_base.safetensors"));
        let err = run_lora_merge(&args).unwrap_err();
        assert!(
            format!("{err:#}").contains("failed to load base model"),
            "{err:#}"
        );

        // Base model shape/module validation.
        let cfg = tiny_model_config();
        let base = TransformerLM::new(cfg, 42).unwrap();
        let base_path = dir.join("base.safetensors");
        base.save_safetensors(&base_path, &BTreeMap::new()).unwrap();

        let wrong_shape = dir.join("wrong_shape.btla");
        write_adapter(
            &wrong_shape,
            &linear_adapter("wrong", Q_MODULE, 4, 3, &[1.0; 8]),
        );
        let mut args = merge_args(&[wrong_shape], &out);
        args.base_model = Some(base_path.clone());
        let err = run_lora_merge(&args).unwrap_err();
        assert!(format!("{err:#}").contains("shape mismatch"), "{err:#}");

        let unknown = dir.join("unknown.btla");
        write_adapter(
            &unknown,
            &linear_adapter(
                "unknown",
                "model.layers.0.self_attn.nope.weight",
                3,
                3,
                &[1.0; 6],
            ),
        );
        let mut args = merge_args(&[unknown], &out);
        args.base_model = Some(base_path.clone());
        let err = run_lora_merge(&args).unwrap_err();
        assert!(
            format!("{err:#}").contains("unknown LoRA module"),
            "{err:#}"
        );

        let out_of_range = dir.join("out_of_range.btla");
        write_adapter(
            &out_of_range,
            &linear_adapter(
                "range",
                "model.layers.9.self_attn.q_proj.weight",
                3,
                3,
                &[1.0; 6],
            ),
        );
        let mut args = merge_args(&[out_of_range], &out);
        args.base_model = Some(base_path);
        let err = run_lora_merge(&args).unwrap_err();
        assert!(format!("{err:#}").contains("references layer 9"), "{err:#}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lora_action_wrapper_runs_merge_with_json_summary() {
        let dir = temp_dir("action");
        let adapter = linear_adapter("ok", Q_MODULE, 3, 3, &[1.0, 0.0, 0.0, 2.0, 3.0, 0.0]);
        let path = dir.join("ok.btla");
        write_adapter(&path, &adapter);
        let out = dir.join("out.safetensors");
        let mut args = merge_args(&[path], &out);
        args.json = true;
        run_lora_action(&LoraAction::Merge(args)).unwrap();
        assert!(out.exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
