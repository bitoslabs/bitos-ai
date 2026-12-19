//! Model & tokenizer loading shared by `serve`, `eval`, `chat`, `agent`, and DVM commands.
//!
//! Loads real `.safetensors` checkpoints (with embedded model config metadata) plus
//! native `bitos-bpe-v1` or HuggingFace `tokenizer.json` tokenizers, and falls back
//! to a deterministic tiny demo model + byte-level tokenizer when no path is given.

use std::path::Path;

use anyhow::{Context, Result, bail};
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
}

impl SpecialTokenLookup for LoadedTokenizer {
    fn lookup_special_token(&self, token: &str) -> Option<u32> {
        match self {
            Self::Byte(tokenizer) => SpecialTokenLookup::lookup_special_token(tokenizer, token),
            Self::Bpe(tokenizer) => SpecialTokenLookup::lookup_special_token(tokenizer, token),
        }
    }
}

/// Fully resolved local model, tokenizer, and human-readable model label.
pub struct LoadedLocalModel {
    pub config: ModelConfig,
    pub model: TransformerLM,
    pub tokenizer: LoadedTokenizer,
    pub model_name: String,
}

impl LoadedLocalModel {
    /// Borrow the loaded tokenizer used to encode/decode text and chat turns.
    #[must_use]
    pub const fn tokenizer(&self) -> &LoadedTokenizer {
        &self.tokenizer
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

/// Load a real `.safetensors` model when `model_path` is provided, otherwise build the
/// deterministic tiny demo model and byte-level tokenizer.
pub fn load_local_model(
    model_path: Option<&Path>,
    tokenizer_path: Option<&Path>,
    default_demo_name: &str,
) -> Result<LoadedLocalModel> {
    let Some(model_path) = model_path else {
        let tokenizer = LoadedTokenizer::byte();
        let config = demo_config(tokenizer.vocab_size());
        let model = TransformerLM::new(config.clone(), DEFAULT_DEMO_SEED)
            .context("failed to initialize demo TransformerLM")?;
        return Ok(LoadedLocalModel {
            config,
            model,
            tokenizer,
            model_name: default_demo_name.to_owned(),
        });
    };

    if !model_path.exists() {
        bail!("model file does not exist: {}", model_path.display());
    }

    let (config, model) = bitos_ai_model::load_safetensors_auto(model_path)
        .with_context(|| format!("failed to load model from {}", model_path.display()))?;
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
        model_name: model_path.display().to_string(),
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

        let ids: Vec<usize> = loaded
            .tokenizer
            .encode("BitOS")
            .unwrap()
            .into_iter()
            .map(|id| id as usize)
            .collect();
        let logits = loaded
            .model
            .forward(&ids, 1, ids.len())
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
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

        let after = loaded
            .model
            .forward(&probe, 1, probe.len())
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
        assert_eq!(before.len(), after.len());
        for (a, b) in before.iter().zip(&after) {
            assert!((a - b).abs() < 1e-6, "reloaded logits differ: {a} vs {b}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn saved_model_with_empty_metadata_uses_inferred_config() {
        let dir = temp_dir("inferred");
        let config = tiny_config();
        let model = TransformerLM::new(config.clone(), 7).unwrap();
        let path = dir.join("inferred.safetensors");
        model.save_safetensors(&path, &BTreeMap::new()).unwrap();

        let loaded = load_local_model(Some(&path), None, "demo").unwrap();
        assert_eq!(loaded.tokenizer.kind(), "byte");
        assert_eq!(loaded.config.vocab_size, loaded.tokenizer.vocab_size());
        assert_eq!(loaded.config.vocab_size, config.vocab_size);

        let probe = [2usize, 7, 15, 21];
        let logits = loaded
            .model
            .forward(&probe, 1, probe.len())
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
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
}
