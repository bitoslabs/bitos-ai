//! Model & tokenizer loading shared by `serve`, `eval`, `chat`, `agent`, and DVM commands.
//!
//! Loads real `.safetensors` checkpoints and quantized `.btq` artifacts (with embedded
//! model config metadata) plus native `bitos-bpe-v1` or HuggingFace `tokenizer.json`
//! tokenizers, and falls back to a deterministic tiny demo model + byte-level tokenizer
//! when no path is given.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail};
use bitos_ai_infer::{InferenceModel, QuantizedTransformer};
use bitos_ai_model::{ModelConfig, TransformerLM};
use bitos_ai_tokenizer::{
    BpeTokenizer, ByteLevelTokenizer, SpecialTokenLookup, Tokenizer, TokenizerResult,
};

const DEFAULT_DEMO_D_MODEL: usize = 64;
const DEFAULT_DEMO_N_LAYERS: usize = 2;
const DEFAULT_DEMO_N_HEADS: usize = 4;
const DEFAULT_DEMO_N_KV_HEADS: usize = 2;
const DEFAULT_DEMO_FFN_DIM: usize = 128;
const DEFAULT_DEMO_MAX_SEQ_LEN: usize = 512;
const DEFAULT_DEMO_ROPE_THETA: f32 = 10_000.0;
const DEFAULT_DEMO_RMS_NORM_EPS: f32 = 1e-5;
const DEFAULT_DEMO_SEED: u64 = 42;

/// Whether the built-in demo model may be used when `--model` is omitted.
static DEMO_FALLBACK_ALLOWED: AtomicBool = AtomicBool::new(true);

/// Configure whether the built-in demo model fallback is permitted (from config/CLI).
pub fn set_demo_fallback_allowed(allowed: bool) {
    DEMO_FALLBACK_ALLOWED.store(allowed, Ordering::Relaxed);
}

/// Loaded tokenizer variant supporting the built-in byte-level tokenizer and BPE files.
#[derive(Debug, Clone)]
pub enum LoadedTokenizer {
    /// Lossless UTF-8 byte-level tokenizer (`vocab_size = 263`).
    Byte(ByteLevelTokenizer),
    /// Trained Byte-level BPE tokenizer loaded from a native or HuggingFace JSON file.
    Bpe(BpeTokenizer),
}

impl LoadedTokenizer {
    /// Build the built-in byte-level tokenizer.
    #[must_use]
    pub fn byte() -> Self {
        Self::Byte(ByteLevelTokenizer::new())
    }

    /// Load a tokenizer file, detecting native `bitos-bpe-v1` JSON vs HuggingFace `tokenizer.json`.
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read tokenizer file {}", path.display()))?;
        let value: serde_json::Value = serde_json::from_str(&raw)
            .with_context(|| format!("tokenizer file {} is not valid JSON", path.display()))?;

        let is_native = value
            .get("format")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|format| format == "bitos-bpe-v1");
        if is_native {
            let tokenizer = BpeTokenizer::load_json(path).with_context(|| {
                format!(
                    "failed to load native BitOS BPE tokenizer from {}",
                    path.display()
                )
            })?;
            return Ok(Self::Bpe(tokenizer));
        }

        let has_model_object = value.get("model").is_some_and(serde_json::Value::is_object);
        if has_model_object {
            let tokenizer = BpeTokenizer::from_huggingface_file(path).with_context(|| {
                format!(
                    "failed to load HuggingFace tokenizer from {}",
                    path.display()
                )
            })?;
            return Ok(Self::Bpe(tokenizer));
        }

        bail!(
            "unrecognized tokenizer format in {}: expected native `bitos-bpe-v1` JSON or HuggingFace `tokenizer.json` with a `model` object",
            path.display()
        )
    }

    /// Stable short label for the loaded tokenizer kind (`"byte"` or `"bpe"`).
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Byte(_) => "byte",
            Self::Bpe(_) => "bpe",
        }
    }
}

impl Tokenizer for LoadedTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        match self {
            Self::Byte(tokenizer) => tokenizer.encode(text),
            Self::Bpe(tokenizer) => tokenizer.encode(text),
        }
    }

    fn decode(&self, tokens: &[u32]) -> TokenizerResult<String> {
        match self {
            Self::Byte(tokenizer) => tokenizer.decode(tokens),
            Self::Bpe(tokenizer) => tokenizer.decode(tokens),
        }
    }

    fn vocab_size(&self) -> usize {
        match self {
            Self::Byte(tokenizer) => tokenizer.vocab_size(),
            Self::Bpe(tokenizer) => tokenizer.vocab_size(),
        }
    }

    fn token_raw_bytes(&self, id: u32) -> Option<Vec<u8>> {
        match self {
            Self::Byte(tokenizer) => tokenizer.token_raw_bytes(id),
            Self::Bpe(tokenizer) => tokenizer.token_raw_bytes(id),
        }
    }

    fn special_token_id(&self, token: &str) -> Option<u32> {
        match self {
            Self::Byte(tokenizer) => ByteLevelTokenizer::special_token_id(tokenizer, token),
            Self::Bpe(tokenizer) => BpeTokenizer::special_token_id(tokenizer, token),
        }
    }
}

impl SpecialTokenLookup for LoadedTokenizer {
    fn lookup_special_token(&self, token: &str) -> Option<u32> {
        match self {
            Self::Byte(tokenizer) => SpecialTokenLookup::lookup_special_token(tokenizer, token),
            Self::Bpe(tokenizer) => SpecialTokenLookup::lookup_special_token(tokenizer, token),
        }
    }
}

/// Loaded model weights, either dense `F32` or compact quantized `.btq`.
#[derive(Debug, Clone)]
pub enum LoadedModel {
    /// Dense CPU `F32` Transformer (`TransformerLM`).
    F32(Arc<TransformerLM>),
    /// Compact quantized Transformer running projections and embeddings on quantized blocks.
    Quantized(Arc<QuantizedTransformer>),
}

impl LoadedModel {
    /// Wrap a dense [`TransformerLM`] as a loaded model.
    #[must_use]
    pub fn f32(model: TransformerLM) -> Self {
        Self::F32(Arc::new(model))
    }

    /// Return a shared type-erased [`InferenceModel`] handle for generation engines.
    #[must_use]
    pub fn inference_model(&self) -> Arc<dyn InferenceModel> {
        match self {
            Self::F32(model) => {
                let concrete: Arc<TransformerLM> = Arc::clone(model);
                let dynamic: Arc<dyn InferenceModel> = concrete;
                dynamic
            }
            Self::Quantized(model) => {
                let concrete: Arc<QuantizedTransformer> = Arc::clone(model);
                let dynamic: Arc<dyn InferenceModel> = concrete;
                dynamic
            }
        }
    }

    /// Borrow the architecture configuration of the loaded model.
    #[must_use]
    pub fn config(&self) -> &ModelConfig {
        match self {
            Self::F32(model) => model.config(),
            Self::Quantized(model) => model.config(),
        }
    }

    /// Stable short model-kind label (`"f32"` or `"quantized"`).
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::F32(_) => "f32",
            Self::Quantized(_) => "quantized",
        }
    }

    /// Obtain a dense [`TransformerLM`], dequantizing quantized weights on demand.
    pub fn dequantize_f32(&self) -> Result<TransformerLM> {
        match self {
            Self::F32(model) => Ok((**model).clone()),
            Self::Quantized(model) => model
                .dequantize()
                .map_err(anyhow::Error::from)
                .context("failed to dequantize quantized model weights"),
        }
    }

    /// Stored weight bytes (`F32` reports `parameters * 4`; quantized reports compact storage).
    #[allow(dead_code)] // Exercised by tests and available for diagnostics.
    #[must_use]
    pub fn weight_byte_len(&self) -> usize {
        match self {
            Self::F32(model) => model.num_parameters() * 4,
            Self::Quantized(model) => model.byte_len(),
        }
    }
}

/// Fully resolved local model, tokenizer, and human-readable model label.
pub struct LoadedLocalModel {
    pub config: ModelConfig,
    pub model: LoadedModel,
    pub tokenizer: LoadedTokenizer,
    pub model_name: String,
}

impl LoadedLocalModel {
    /// Borrow the loaded tokenizer used to encode/decode text and chat turns.
    #[must_use]
    pub const fn tokenizer(&self) -> &LoadedTokenizer {
        &self.tokenizer
    }

    /// Return a shared type-erased inference model handle.
    #[must_use]
    pub fn inference_model(&self) -> Arc<dyn InferenceModel> {
        self.model.inference_model()
    }

    /// Obtain a dense [`TransformerLM`], dequantizing quantized weights on demand.
    pub fn dequantize_f32(&self) -> Result<TransformerLM> {
        self.model.dequantize_f32()
    }
}

fn demo_config(vocab_size: usize) -> ModelConfig {
    ModelConfig {
        vocab_size,
        d_model: DEFAULT_DEMO_D_MODEL,
        n_layers: DEFAULT_DEMO_N_LAYERS,
        n_heads: DEFAULT_DEMO_N_HEADS,
        n_kv_heads: DEFAULT_DEMO_N_KV_HEADS,
        ffn_dim: DEFAULT_DEMO_FFN_DIM,
        max_seq_len: DEFAULT_DEMO_MAX_SEQ_LEN,
        rope_theta: DEFAULT_DEMO_ROPE_THETA,
        rms_norm_eps: DEFAULT_DEMO_RMS_NORM_EPS,
        tie_embeddings: true,
    }
}

/// Resolve a tokenizer for a loaded model checkpoint.
fn resolve_tokenizer(
    model_path: &Path,
    tokenizer_path: Option<&Path>,
    config: &ModelConfig,
) -> Result<LoadedTokenizer> {
    if let Some(path) = tokenizer_path {
        return LoadedTokenizer::from_file(path);
    }

    let parent = model_path.parent().unwrap_or_else(|| Path::new("."));
    let sidecar_candidates = [
        parent.join("tokenizer.json"),
        model_path.with_extension("tokenizer.json"),
    ];
    for candidate in &sidecar_candidates {
        if candidate.is_file() {
            return LoadedTokenizer::from_file(candidate);
        }
    }

    if config.vocab_size == ByteLevelTokenizer::new().vocab_size() {
        return Ok(LoadedTokenizer::byte());
    }

    bail!(
        "model vocab_size {} requires a tokenizer file: pass --tokenizer or place tokenizer.json beside {}",
        config.vocab_size,
        model_path.display()
    )
}

fn has_btq_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("btq"))
}

fn load_btq_model(model_path: &Path) -> Result<(ModelConfig, LoadedModel)> {
    let artifact = crate::cmd_quantize::MappedArtifact::open(model_path)
        .with_context(|| format!("failed to map .btq artifact {}", model_path.display()))?;
    let config = artifact
        .model_config()
        .with_context(|| format!("failed to read model config from {}", model_path.display()))?;
    let tensors = artifact
        .decode_quantized_tensors()
        .with_context(|| format!("failed to decode tensors from {}", model_path.display()))?;
    let model = QuantizedTransformer::from_tensors(config.clone(), &tensors)
        .map_err(anyhow::Error::from)
        .with_context(|| {
            format!(
                "failed to construct quantized model weights from {}",
                model_path.display()
            )
        })?;
    Ok((config, LoadedModel::Quantized(Arc::new(model))))
}

/// Load a real `.safetensors` or `.btq` model when `model_path` is provided, otherwise build
/// the deterministic tiny demo model and byte-level tokenizer.
/// Resolved model argument (direct file path or registered model id/hash).
pub struct ResolvedModelSpec {
    pub weights_path: std::path::PathBuf,
    pub tokenizer_path: Option<std::path::PathBuf>,
    pub model_name: Option<String>,
}

/// Resolve a `--model` argument that may be either an existing file path or a
/// registered model id/SHA-256 from the local store.
pub fn resolve_model_spec(spec: &Path) -> Result<ResolvedModelSpec> {
    if spec.is_file() {
        return Ok(ResolvedModelSpec {
            weights_path: spec.to_path_buf(),
            tokenizer_path: None,
            model_name: None,
        });
    }
    let store = bitos_ai_store::Store::resolve();
    let raw = spec.to_string_lossy();
    match store.resolve_model_arg(&raw) {
        Ok(resolved) => Ok(ResolvedModelSpec {
            weights_path: resolved.weights_path,
            tokenizer_path: resolved.tokenizer_path,
            model_name: resolved.entry.map(|entry| entry.id),
        }),
        Err(bitos_ai_store::StoreError::ModelNotFound(_)) => {
            bail!("model file does not exist: {}", spec.display())
        }
        Err(err) => Err(err).with_context(|| {
            format!(
                "failed to resolve model `{}` from the local store (set BITOS_AI_HOME or import with `bitos-ai model import`)",
                spec.display()
            )
        }),
    }
}

pub fn load_local_model(
    model_path: Option<&Path>,
    tokenizer_path: Option<&Path>,
    default_demo_name: &str,
) -> Result<LoadedLocalModel> {
    load_local_model_with_adapter(model_path, tokenizer_path, default_demo_name, None)
}

/// Load a local model and optionally merge a `.btla` LoRA adapter into its
/// dense weights before returning the service-ready model bundle.
pub fn load_local_model_with_adapter(
    model_path: Option<&Path>,
    tokenizer_path: Option<&Path>,
    default_demo_name: &str,
    lora_adapter: Option<&Path>,
) -> Result<LoadedLocalModel> {
    let loaded = load_local_model_base(model_path, tokenizer_path, default_demo_name)?;
    let Some(adapter_path) = lora_adapter else {
        return Ok(loaded);
    };
    let dense = loaded.dequantize_f32()?;
    let merged = apply_lora_adapter_to_model(dense, adapter_path, Some(&loaded.model_name))?;
    Ok(LoadedLocalModel {
        config: loaded.config,
        model: LoadedModel::f32(merged),
        tokenizer: loaded.tokenizer,
        model_name: loaded.model_name,
    })
}

/// Decode a `.btla` LoRA adapter and merge it into `model`'s attention projections.
pub fn apply_lora_adapter_to_model(
    mut model: TransformerLM,
    adapter_path: &Path,
    base_model_name: Option<&str>,
) -> Result<TransformerLM> {
    use bitos_ai_net::p2p::{LinearMergeConfig, LoraAdapter, LoraMergeMethod, merge_lora_adapters};

    let bytes = std::fs::read(adapter_path)
        .with_context(|| format!("failed to read LoRA adapter {}", adapter_path.display()))?;
    if bytes.is_empty() {
        bail!("LoRA adapter file {} is empty", adapter_path.display());
    }
    let adapter = LoraAdapter::decode(&bytes)
        .with_context(|| format!("failed to decode LoRA adapter {}", adapter_path.display()))?;
    if let (Some(declared), Some(actual)) = (adapter.base_model.as_deref(), base_model_name)
        && declared != actual
    {
        bail!(
            "LoRA adapter `{}` targets base model `{declared}`, but loaded model is `{actual}`",
            adapter.id
        );
    }
    let merged = merge_lora_adapters(
        &[adapter],
        &LoraMergeMethod::Linear(LinearMergeConfig::default()),
    )
    .with_context(|| {
        format!(
            "failed to merge LoRA adapter {} into model weights",
            adapter_path.display()
        )
    })?;
    crate::cmd_lora::apply_deltas_to_model(&mut model, &merged.deltas)?;
    Ok(model)
}

fn load_local_model_base(
    model_path: Option<&Path>,
    tokenizer_path: Option<&Path>,
    default_demo_name: &str,
) -> Result<LoadedLocalModel> {
    let Some(model_path) = model_path else {
        if !DEMO_FALLBACK_ALLOWED.load(Ordering::Relaxed) {
            bail!(
                "no --model configured and demo fallback is disabled by config ([model].allow_demo = false); configure `[model].default_model`, pass `--model <id|path>`, or pass `--allow-demo`"
            );
        }
        tracing::warn!(
            "no --model configured; using deterministic demo model (run `bitos-ai model list` / `bitos-ai model default <id>`)"
        );
        let tokenizer = LoadedTokenizer::byte();
        let config = demo_config(tokenizer.vocab_size());
        let model = TransformerLM::new(config.clone(), DEFAULT_DEMO_SEED)
            .context("failed to initialize demo TransformerLM")?;
        return Ok(LoadedLocalModel {
            config,
            model: LoadedModel::f32(model),
            tokenizer,
            model_name: default_demo_name.to_owned(),
        });
    };

    let resolved = resolve_model_spec(model_path)?;
    let model_path = resolved.weights_path.as_path();
    let tokenizer_path = tokenizer_path.or(resolved.tokenizer_path.as_deref());
    let model_name = resolved
        .model_name
        .unwrap_or_else(|| model_path.display().to_string());
    let _spinner = crate::tty::Spinner::start(format!("Loading model {model_name}"));

    let (config, model) = if has_btq_extension(model_path) {
        load_btq_model(model_path)?
    } else {
        let (config, model) = bitos_ai_model::load_safetensors_auto(model_path)
            .with_context(|| format!("failed to load model from {}", model_path.display()))?;
        (config, LoadedModel::f32(model))
    };
    let tokenizer = resolve_tokenizer(model_path, tokenizer_path, &config)?;

    let tokenizer_vocab = tokenizer.vocab_size();
    if tokenizer_vocab != config.vocab_size {
        bail!(
            "tokenizer vocab_size {tokenizer_vocab} ({}) does not match model vocab_size {} for {}",
            tokenizer.kind(),
            config.vocab_size,
            model_path.display()
        );
    }

    Ok(LoadedLocalModel {
        config,
        model,
        tokenizer,
        model_name,
    })
}

/// Build a `.safetensors` model saved with embedded config metadata for tests.
#[cfg(test)]
fn save_model_with_config(path: &Path, config: &ModelConfig, seed: u64) -> Result<()> {
    use std::collections::BTreeMap;

    let model = TransformerLM::new(config.clone(), seed).context("failed to build test model")?;
    let mut metadata = BTreeMap::new();
    config
        .insert_safetensors_metadata(&mut metadata)
        .map_err(anyhow::Error::from)
        .context("failed to embed model config metadata")?;
    model
        .save_safetensors(path, &metadata)
        .map_err(anyhow::Error::from)
        .context("failed to save test model")
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use crate::cli::{QuantMethodArg, QuantizeArgs};

    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "bitos-cli-model-io-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn tiny_config() -> ModelConfig {
        ModelConfig {
            vocab_size: ByteLevelTokenizer::new().vocab_size(),
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 32,
            rope_theta: 50_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    #[test]
    fn demo_load_builds_default_model_and_tokenizer() {
        let loaded = load_local_model(None, None, "demo-default").unwrap();
        assert_eq!(loaded.model_name, "demo-default");
        assert_eq!(loaded.tokenizer.kind(), "byte");
        assert_eq!(loaded.config.vocab_size, loaded.tokenizer.vocab_size());
        assert_eq!(
            loaded.config,
            demo_config(ByteLevelTokenizer::new().vocab_size())
        );
        assert_eq!(loaded.model.kind(), "f32");
        assert!(matches!(loaded.model, LoadedModel::F32(_)));

        let ids: Vec<usize> = loaded
            .tokenizer
            .encode("BitOS")
            .unwrap()
            .into_iter()
            .map(|id| id as usize)
            .collect();
        let logits = probe_logits_for_tokens(&loaded.model, &ids);
        assert!(logits.iter().all(|value| value.is_finite()));
        assert_eq!(logits.len(), ids.len() * loaded.config.vocab_size);
    }

    #[test]
    fn saved_model_with_metadata_loads_matching_config_and_logits() {
        let dir = temp_dir("metadata");
        let config = tiny_config();
        let model = TransformerLM::new(config.clone(), 7).unwrap();
        let probe = [2usize, 7, 15, 21];
        let before = model
            .forward(&probe, 1, probe.len())
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();

        let path = dir.join("model.safetensors");
        save_model_with_config(&path, &config, 7).unwrap();
        let loaded = load_local_model(Some(&path), None, "demo").unwrap();

        assert_eq!(loaded.config, config);
        assert_eq!(loaded.model_name, path.display().to_string());
        assert_eq!(loaded.tokenizer.kind(), "byte");
        assert_eq!(loaded.config.vocab_size, loaded.tokenizer.vocab_size());
        assert_eq!(loaded.model.kind(), "f32");
        assert!(matches!(loaded.model, LoadedModel::F32(_)));

        let after = probe_logits(&loaded.model);
        assert_eq!(before.len(), after.len());
        for (a, b) in before.iter().zip(&after) {
            assert!((a - b).abs() < 1e-6, "reloaded logits differ: {a} vs {b}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn saved_model_with_empty_metadata_uses_inferred_config() {
        let dir = temp_dir("inferred");
        // head_dim=2 with kv_dim=2 is the only valid candidate, so shape inference is unambiguous.
        let config = ModelConfig {
            n_heads: 16,
            n_kv_heads: 1,
            ..tiny_config()
        };
        let model = TransformerLM::new(config.clone(), 7).unwrap();
        let path = dir.join("inferred.safetensors");
        model.save_safetensors(&path, &BTreeMap::new()).unwrap();

        let loaded = load_local_model(Some(&path), None, "demo").unwrap();
        assert_eq!(loaded.tokenizer.kind(), "byte");
        assert_eq!(loaded.config.vocab_size, loaded.tokenizer.vocab_size());
        assert_eq!(loaded.config.vocab_size, config.vocab_size);
        assert_eq!(loaded.config.n_heads, 16);
        assert_eq!(loaded.config.n_kv_heads, 1);

        let logits = probe_logits(&loaded.model);
        assert!(logits.iter().all(|value| value.is_finite()));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolves_native_sidecar_and_explicit_bpe_tokenizer() {
        let dir = temp_dir("sidecar");
        let config = tiny_config();
        let model_path = dir.join("model.safetensors");
        save_model_with_config(&model_path, &config, 7).unwrap();

        let bpe =
            BpeTokenizer::from_merges(Vec::new(), BpeTokenizer::default_special_tokens()).unwrap();
        assert_eq!(bpe.vocab_size(), config.vocab_size);
        let tok_path = dir.join("tokenizer.json");
        bpe.save_json(&tok_path).unwrap();

        let loaded = load_local_model(Some(&model_path), None, "demo").unwrap();
        assert_eq!(loaded.tokenizer.kind(), "bpe");
        assert_eq!(loaded.tokenizer.vocab_size(), config.vocab_size);
        assert_eq!(loaded.tokenizer.lookup_special_token("<|eos|>"), Some(257));

        // Move to a secondary sidecar named `<model-stem>.tokenizer.json`.
        let renamed = dir.join("custom.tokenizer.json");
        std::fs::rename(&tok_path, &renamed).unwrap();
        let explicit_loaded = load_local_model(Some(&model_path), Some(&renamed), "demo").unwrap();
        assert_eq!(explicit_loaded.tokenizer.kind(), "bpe");

        let secondary = dir.join("model.tokenizer.json");
        std::fs::rename(&renamed, &secondary).unwrap();
        let secondary_loaded = load_local_model(Some(&model_path), None, "demo").unwrap();
        assert_eq!(secondary_loaded.tokenizer.kind(), "bpe");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn loads_huggingface_tokenizer_json_by_content() {
        let dir = temp_dir("hf");
        let path = dir.join("tokenizer.json");
        std::fs::write(&path, r#"{"model":{"type":"BPE","vocab":{},"merges":[]}}"#).unwrap();

        let loaded = LoadedTokenizer::from_file(&path).unwrap();
        assert_eq!(loaded.kind(), "bpe");
        assert_eq!(loaded.vocab_size(), ByteLevelTokenizer::new().vocab_size());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn invalid_tokenizer_file_returns_error() {
        let dir = temp_dir("invalid");
        let config = tiny_config();
        let model_path = dir.join("model.safetensors");
        save_model_with_config(&model_path, &config, 7).unwrap();

        let bad_path = dir.join("bad-tokenizer.json");
        std::fs::write(&bad_path, "not json").unwrap();
        let err = load_local_model(Some(&model_path), Some(&bad_path), "demo")
            .err()
            .expect("invalid tokenizer should fail");
        assert!(format!("{err:#}").contains("tokenizer"));

        let unknown_path = dir.join("unknown.json");
        std::fs::write(&unknown_path, r#"{"hello":"world"}"#).unwrap();
        assert!(LoadedTokenizer::from_file(&unknown_path).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_tokenizer_vocab_mismatch() {
        let dir = temp_dir("mismatch");
        let config = tiny_config();
        let model_path = dir.join("model.safetensors");
        save_model_with_config(&model_path, &config, 7).unwrap();

        let bpe = BpeTokenizer::from_merges(Vec::new(), Vec::new()).unwrap();
        assert_eq!(bpe.vocab_size(), 256);
        let tok_path = dir.join("tokenizer.json");
        bpe.save_json(&tok_path).unwrap();

        let err = load_local_model(Some(&model_path), None, "demo")
            .err()
            .expect("vocab mismatch should fail");
        let rendered = format!("{err:#}");
        assert!(
            rendered.contains("vocab_size"),
            "unexpected error: {rendered}"
        );
        assert!(rendered.contains("256"), "unexpected error: {rendered}");
        assert!(rendered.contains("263"), "unexpected error: {rendered}");

        let _ = std::fs::remove_dir_all(&dir);
    }
    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            let xf = f64::from(x);
            let yf = f64::from(y);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    fn quantize_model(source: &Path, output: &Path, method: QuantMethodArg) {
        crate::cmd_quantize::run_quantize(&QuantizeArgs {
            input: source.to_path_buf(),
            output: output.to_path_buf(),
            method,
        })
        .unwrap();
    }

    fn probe_logits_tokens_dyn(model: &dyn InferenceModel, token_ids: &[usize]) -> Vec<f32> {
        let mut cache = model.new_kv_cache();
        model
            .forward_logits(token_ids, 1, token_ids.len(), &mut cache)
            .unwrap()
            .to_vec_f32()
            .unwrap()
    }

    fn probe_logits_for_tokens(model: &LoadedModel, token_ids: &[usize]) -> Vec<f32> {
        let inference = model.inference_model();
        probe_logits_tokens_dyn(inference.as_ref(), token_ids)
    }

    fn probe_logits_dyn(model: &dyn InferenceModel) -> Vec<f32> {
        probe_logits_tokens_dyn(model, &[2usize, 7, 15, 21])
    }

    fn probe_logits(model: &LoadedModel) -> Vec<f32> {
        probe_logits_for_tokens(model, &[2usize, 7, 15, 21])
    }

    #[test]
    fn btq_models_load_with_config_and_similar_logits_for_q8_and_q4() {
        let dir = temp_dir("btq_q8_q4");
        let config = tiny_config();
        let source = dir.join("model.safetensors");
        save_model_with_config(&source, &config, 7).unwrap();
        let original = TransformerLM::new(config.clone(), 7).unwrap();
        let expected = probe_logits_dyn(&original);

        for (method, tag, min_cosine, max_diff) in [
            (QuantMethodArg::Q8_0, "q8", 0.999, 0.05f32),
            (QuantMethodArg::Q4_0, "q4", 0.96, 0.5f32),
        ] {
            let output = dir.join(format!("model-{tag}.btq"));
            quantize_model(&source, &output, method);

            let loaded = load_local_model(Some(&output), None, "demo").unwrap();
            assert_eq!(loaded.config, config);
            assert_eq!(loaded.tokenizer.kind(), "byte");
            assert_eq!(loaded.config.vocab_size, loaded.tokenizer.vocab_size());
            assert_eq!(loaded.model_name, output.display().to_string());
            assert_eq!(loaded.model.kind(), "quantized");
            assert!(matches!(loaded.model, LoadedModel::Quantized(_)));
            assert!(
                loaded.model.weight_byte_len() < original.num_parameters() * 4,
                "btq {tag} compact bytes {} must be smaller than F32 bytes {}",
                loaded.model.weight_byte_len(),
                original.num_parameters() * 4
            );

            let actual = probe_logits(&loaded.model);
            assert!(actual.iter().all(|value| value.is_finite()));
            let dequantized = loaded.model.dequantize_f32().unwrap();
            assert_eq!(dequantized.config(), &config);
            let sim = cosine(&expected, &actual);
            let max_diff_observed = expected
                .iter()
                .zip(&actual)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("btq {tag}: logits cosine={sim:.6}, max_abs_diff={max_diff_observed:.6}");
            assert!(sim > min_cosine, "btq {tag} cosine {sim} too low");
            assert!(
                max_diff_observed < max_diff,
                "btq {tag} max diff {max_diff_observed} too large"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn btq_q4k_quantized_and_raw_models_load() {
        let dir = temp_dir("btq_q4k");

        // d_model = 256 aligns every matrix inner dimension to Q4_K's 256-weight super-block.
        let config = ModelConfig {
            vocab_size: ByteLevelTokenizer::new().vocab_size(),
            d_model: 256,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 256,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        let source = dir.join("q4k.safetensors");
        save_model_with_config(&source, &config, 9).unwrap();
        let original = TransformerLM::new(config.clone(), 9).unwrap();
        let expected = probe_logits_dyn(&original);
        let output = dir.join("model-q4k.btq");
        quantize_model(&source, &output, QuantMethodArg::Q4K);

        let loaded = load_local_model(Some(&output), None, "demo").unwrap();
        assert_eq!(loaded.config, config);
        assert_eq!(loaded.model.kind(), "quantized");
        assert!(matches!(loaded.model, LoadedModel::Quantized(_)));
        assert!(
            loaded.model.weight_byte_len() < original.num_parameters() * 4,
            "q4k compact bytes {} must be smaller than F32 bytes {}",
            loaded.model.weight_byte_len(),
            original.num_parameters() * 4
        );
        let actual = probe_logits(&loaded.model);
        assert!(actual.iter().all(|value| value.is_finite()));
        let sim = cosine(&expected, &actual);
        let max_diff = expected
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("btq q4k: logits cosine={sim:.6}, max_abs_diff={max_diff:.6}");
        assert!(sim > 0.97, "Q4_K logits cosine {sim} too low");
        assert!(max_diff < 0.5, "Q4_K max diff {max_diff} too large");

        // With d_model = 32 no tensor is Q4_K-aligned, so this exercises the raw F32 path
        // inside a Q4_K-tagged artifact.
        let raw_config = tiny_config();
        let raw_source = dir.join("raw.safetensors");
        save_model_with_config(&raw_source, &raw_config, 5).unwrap();
        let raw_original = TransformerLM::new(raw_config.clone(), 5).unwrap();
        let raw_expected = probe_logits_dyn(&raw_original);
        let raw_output = dir.join("raw-q4k.btq");
        quantize_model(&raw_source, &raw_output, QuantMethodArg::Q4K);
        let raw_loaded = load_local_model(Some(&raw_output), None, "demo").unwrap();
        assert_eq!(raw_loaded.config, raw_config);
        assert_eq!(raw_loaded.model.kind(), "quantized");
        let raw_actual = probe_logits(&raw_loaded.model);
        for (a, b) in raw_expected.iter().zip(&raw_actual) {
            assert!((a - b).abs() < 1e-4, "raw .btq logits differ: {a} vs {b}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn btq_resolves_tokenizer_and_accepts_uppercase_extension() {
        let dir = temp_dir("btq_tokenizer");
        let config = tiny_config();
        let source = dir.join("model.safetensors");
        save_model_with_config(&source, &config, 7).unwrap();
        let output = dir.join("model.btq");
        quantize_model(&source, &output, QuantMethodArg::Q8_0);

        // Case-insensitive extension detection.
        let uppercase = dir.join("UPPERCASED.BTQ");
        std::fs::copy(&output, &uppercase).unwrap();
        let loaded = load_local_model(Some(&uppercase), None, "demo").unwrap();
        assert_eq!(loaded.tokenizer.kind(), "byte");
        assert_eq!(loaded.model_name, uppercase.display().to_string());

        // Secondary sidecar `<stem>.tokenizer.json` beside the .btq artifact.
        let bpe =
            BpeTokenizer::from_merges(Vec::new(), BpeTokenizer::default_special_tokens()).unwrap();
        let sidecar = dir.join("model.tokenizer.json");
        bpe.save_json(&sidecar).unwrap();
        let loaded = load_local_model(Some(&output), None, "demo").unwrap();
        assert_eq!(loaded.tokenizer.kind(), "bpe");
        assert_eq!(loaded.tokenizer.vocab_size(), config.vocab_size);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn btq_reports_missing_metadata_corrupt_artifacts_and_vocab_mismatch() {
        let dir = temp_dir("btq_errors");

        // A checkpoint with no canonical tensors cannot infer config, so the artifact has
        // no embedded model config metadata.
        let stray = dir.join("stray.safetensors");
        let tensor = bitos_ai_core::Tensor::randn(
            [4, 32],
            3,
            bitos_ai_core::DType::F32,
            bitos_ai_core::Device::Cpu,
        )
        .unwrap();
        bitos_ai_model::save_safetensors(
            &stray,
            &[("foo.weight".to_owned(), &tensor)],
            &BTreeMap::new(),
        )
        .unwrap();
        let no_metadata = dir.join("no_metadata.btq");
        quantize_model(&stray, &no_metadata, QuantMethodArg::Q8_0);
        let err = load_local_model(Some(&no_metadata), None, "demo")
            .err()
            .expect("missing model config metadata should fail");
        let rendered = format!("{err:#}");
        assert!(
            rendered.contains("model config metadata"),
            "unexpected error: {rendered}"
        );

        // Invalid magic with a .btq extension.
        let bad_magic = dir.join("bad.btq");
        std::fs::write(&bad_magic, b"not a btq artifact").unwrap();
        let err = load_local_model(Some(&bad_magic), None, "demo")
            .err()
            .expect("bad magic should fail");
        assert!(format!("{err:#}").contains("invalid .btq"));

        // Truncated artifact.
        let config = tiny_config();
        let source = dir.join("model.safetensors");
        save_model_with_config(&source, &config, 7).unwrap();
        let valid = dir.join("valid.btq");
        quantize_model(&source, &valid, QuantMethodArg::Q8_0);
        let bytes = std::fs::read(&valid).unwrap();
        let truncated = dir.join("truncated.btq");
        std::fs::write(&truncated, &bytes[..bytes.len() - 5]).unwrap();
        assert!(load_local_model(Some(&truncated), None, "demo").is_err());

        // Tokenizer vocab mismatch against the artifact config.
        let bpe = BpeTokenizer::from_merges(Vec::new(), Vec::new()).unwrap();
        let tok_path = dir.join("tokenizer.json");
        bpe.save_json(&tok_path).unwrap();
        let err = load_local_model(Some(&valid), None, "demo")
            .err()
            .expect("vocab mismatch should fail");
        let rendered = format!("{err:#}");
        assert!(
            rendered.contains("vocab_size"),
            "unexpected error: {rendered}"
        );
        assert!(rendered.contains("256"), "unexpected error: {rendered}");
        assert!(rendered.contains("263"), "unexpected error: {rendered}");

        // Explicit tokenizer path is honored for .btq artifacts when the vocab matches.
        let matching =
            BpeTokenizer::from_merges(Vec::new(), BpeTokenizer::default_special_tokens()).unwrap();
        let matching_path = dir.join("matching-tokenizer.json");
        matching.save_json(&matching_path).unwrap();
        let loaded = load_local_model(Some(&valid), Some(&matching_path), "demo").unwrap();
        assert_eq!(loaded.tokenizer.kind(), "bpe");
        assert_eq!(loaded.tokenizer.vocab_size(), config.vocab_size);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
