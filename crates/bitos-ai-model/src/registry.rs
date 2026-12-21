//! Local Model Registry with explicit provenance, license, and SHA-256 integrity checks (T-04.7 / ADR-006).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{ModelError, ModelResult};

/// Current registry manifest schema version.
pub const REGISTRY_SCHEMA_VERSION: u32 = 2;

fn default_schema_version() -> u32 {
    1
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

/// Provenance and integrity manifest entry for a single registered model checkpoint.
///
/// Schema v1 fields are retained; v2 adds optional metadata for formats,
/// quantization, architecture dimensions, tokenizers, timestamps, and tags.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelManifestEntry {
    pub id: String,
    pub version: String,
    pub architecture: String,
    pub license: String,
    pub provenance: String,
    pub sha256: String,
    /// Path to the weights file. Relative paths resolve against the store home.
    pub weights_path: PathBuf,

    /// Artifact format (`safetensors`, `btq`, `gguf`, ...). Empty for v1 entries.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub format: String,
    /// Quantization method (`none`, `q8_0`, `q4_0`, `q4_k`), when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    /// Total parameter count, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<u64>,
    /// Model dimension (`d_model`), when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub d_model: Option<usize>,
    /// Transformer layer count, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_layers: Option<usize>,
    /// Attention head count, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_heads: Option<usize>,
    /// KV head count, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_kv_heads: Option<usize>,
    /// Maximum context length, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_seq_len: Option<usize>,
    /// Vocabulary size, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocab_size: Option<usize>,
    /// Weight file size in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    /// Optional tokenizer file path (relative to the store home when not absolute).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_path: Option<PathBuf>,
    /// Optional SHA-256 of the tokenizer file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_sha256: Option<String>,
    /// Origin of the model (`local`, `hub`, `blossom`, `import`, `train`).
    #[serde(default)]
    pub source: String,
    /// Free-form tags.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    /// UNIX timestamp (seconds) when the entry was created.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<u64>,
    /// UNIX timestamp (seconds) when the entry was last updated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<u64>,
    /// UNIX timestamp (seconds) of the last successful checksum verification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_at: Option<u64>,
}

impl ModelManifestEntry {
    /// Resolve `weights_path` against `home` when it is relative.
    #[must_use]
    pub fn resolved_weights_path(&self, home: &Path) -> PathBuf {
        if self.weights_path.is_absolute() {
            self.weights_path.clone()
        } else {
            home.join(&self.weights_path)
        }
    }

    /// Resolve `tokenizer_path` against `home` when present and relative.
    #[must_use]
    pub fn resolved_tokenizer_path(&self, home: &Path) -> Option<PathBuf> {
        self.tokenizer_path.as_ref().map(|path| {
            if path.is_absolute() {
                path.clone()
            } else {
                home.join(path)
            }
        })
    }

    /// Short display hash (first 12 hex characters).
    #[must_use]
    pub fn short_sha256(&self) -> &str {
        let len = self.sha256.len().min(12);
        self.sha256.get(..len).unwrap_or(&self.sha256)
    }
}

fn validate_manifest_path(path: &Path, field: &str, id: &str) -> ModelResult<()> {
    use std::path::Component;
    if path.as_os_str().is_empty() {
        return Err(ModelError::UnsupportedFormat(format!(
            "registry entry `{id}` has an empty {field}"
        )));
    }
    if path.is_relative()
        && path
            .components()
            .any(|component| matches!(component, Component::ParentDir | Component::RootDir))
    {
        return Err(ModelError::UnsupportedFormat(format!(
            "registry entry `{id}` {field} escapes the store home: {}",
            path.display()
        )));
    }
    Ok(())
}

/// Compute lowercase hex SHA-256 digest of a file using constant 64 KiB streaming memory.
pub fn compute_file_sha256(path: &Path) -> ModelResult<String> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 8_192];

    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }

    let digest: [u8; 32] = hasher.finalize().into();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{b:02x}");
    }
    Ok(hex)
}

/// Local Model Registry resolving models by ID or SHA-256 hash and verifying integrity before loading.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelRegistry {
    #[serde(default = "default_schema_version")]
    schema_version: u32,
    entries: BTreeMap<String, ModelManifestEntry>,
}

impl Default for ModelRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelRegistry {
    /// Create a new empty [`ModelRegistry`] at the current schema version.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            schema_version: REGISTRY_SCHEMA_VERSION,
            entries: BTreeMap::new(),
        }
    }

    /// Registry manifest schema version.
    #[must_use]
    pub const fn schema_version(&self) -> u32 {
        self.schema_version
    }

    /// Register (or update) a model entry in the manifest.
    pub fn register(&mut self, mut entry: ModelManifestEntry) {
        let now = unix_now();
        if entry.source.is_empty() {
            "local".clone_into(&mut entry.source);
        }
        if entry.created_at.is_none() {
            entry.created_at = Some(now);
        }
        entry.updated_at = Some(now);
        self.entries.insert(entry.id.clone(), entry);
    }

    /// Register a local weights file, automatically computing its SHA-256 checksum.
    pub fn register_file(
        &mut self,
        id: impl Into<String>,
        version: impl Into<String>,
        architecture: impl Into<String>,
        license: impl Into<String>,
        provenance: impl Into<String>,
        weights_path: impl Into<PathBuf>,
    ) -> ModelResult<ModelManifestEntry> {
        let weights_path = weights_path.into();
        let sha256 = compute_file_sha256(&weights_path)?;
        let size_bytes = fs::metadata(&weights_path).ok().map(|meta| meta.len());
        let format = weights_path
            .extension()
            .and_then(|ext| ext.to_str())
            .map_or_else(String::new, str::to_ascii_lowercase);
        let entry = ModelManifestEntry {
            id: id.into(),
            version: version.into(),
            architecture: architecture.into(),
            license: license.into(),
            provenance: provenance.into(),
            sha256,
            weights_path,
            format,
            quantization: None,
            params: None,
            d_model: None,
            n_layers: None,
            n_heads: None,
            n_kv_heads: None,
            max_seq_len: None,
            vocab_size: None,
            size_bytes,
            tokenizer_path: None,
            tokenizer_sha256: None,
            source: "local".to_owned(),
            tags: Vec::new(),
            created_at: Some(unix_now()),
            updated_at: None,
            verified_at: None,
        };
        self.register(entry.clone());
        Ok(self.entries.get(&entry.id).cloned().unwrap_or(entry))
    }

    /// Return all entries sorted by model ID.
    #[must_use]
    pub fn list(&self) -> Vec<&ModelManifestEntry> {
        self.entries.values().collect()
    }

    /// Get a model entry by exact ID.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&ModelManifestEntry> {
        self.entries.get(id)
    }

    /// Remove a model entry by exact ID, returning the removed entry.
    pub fn remove(&mut self, id: &str) -> Option<ModelManifestEntry> {
        self.entries.remove(id)
    }

    /// Resolve a model by exact ID, exact SHA-256 hash, or SHA-256 prefix (>= 8 hex chars).
    #[must_use]
    pub fn resolve(&self, id_or_hash: &str) -> Option<&ModelManifestEntry> {
        if let Some(entry) = self.entries.get(id_or_hash) {
            return Some(entry);
        }
        let needle = id_or_hash.to_ascii_lowercase();
        if needle.len() >= 8 {
            return self
                .entries
                .values()
                .find(|e| e.sha256.to_ascii_lowercase().starts_with(&needle));
        }
        None
    }

    /// Resolve a model and verify its on-disk SHA-256 checksum before loading.
    pub fn resolve_and_verify(&self, id_or_hash: &str) -> ModelResult<&ModelManifestEntry> {
        self.resolve_and_verify_at(Path::new("."), id_or_hash)
    }

    /// Resolve a model and verify its on-disk SHA-256 checksum, resolving relative
    /// paths against `home`.
    pub fn resolve_and_verify_at(
        &self,
        home: &Path,
        id_or_hash: &str,
    ) -> ModelResult<&ModelManifestEntry> {
        let entry = self
            .resolve(id_or_hash)
            .ok_or_else(|| ModelError::MissingWeight {
                name: id_or_hash.to_owned(),
            })?;
        let path = entry.resolved_weights_path(home);
        let actual = compute_file_sha256(&path)?;
        if !actual.eq_ignore_ascii_case(&entry.sha256) {
            return Err(ModelError::ChecksumMismatch {
                model_id: entry.id.clone(),
                expected: entry.sha256.clone(),
                actual,
            });
        }
        Ok(entry)
    }

    /// Persist the registry manifest atomically (temp file + fsync + rename).
    pub fn save_to_file(&self, path: &Path) -> ModelResult<()> {
        let mut to_save = self.clone();
        to_save.schema_version = REGISTRY_SCHEMA_VERSION;
        let json = serde_json::to_string_pretty(&to_save)
            .map_err(|err| ModelError::UnsupportedFormat(format!("registry JSON error: {err}")))?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let file_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("registry.json");
        let tmp_path = path.with_file_name(format!(".{file_name}.tmp.{}", std::process::id()));
        let write_result = (|| -> std::io::Result<()> {
            let mut file = File::create(&tmp_path)?;
            file.write_all(json.as_bytes())?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            Ok(())
        })();
        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(ModelError::Io(err));
        }
        if let Err(err) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(ModelError::Io(err));
        }
        Ok(())
    }

    /// Load a registry manifest from a JSON file, migrating v1 entries to v2 in memory.
    pub fn load_from_file(path: &Path) -> ModelResult<Self> {
        let raw = fs::read_to_string(path)?;
        let mut registry: Self = serde_json::from_str(&raw).map_err(|err| {
            ModelError::UnsupportedFormat(format!("invalid registry JSON: {err}"))
        })?;
        if registry.schema_version > REGISTRY_SCHEMA_VERSION {
            return Err(ModelError::UnsupportedFormat(format!(
                "registry schema version {} is newer than supported version {}",
                registry.schema_version, REGISTRY_SCHEMA_VERSION
            )));
        }
        for entry in registry.entries.values() {
            validate_manifest_path(&entry.weights_path, "weights_path", &entry.id)?;
            if let Some(tokenizer) = &entry.tokenizer_path {
                validate_manifest_path(tokenizer, "tokenizer_path", &entry.id)?;
            }
        }
        if registry.schema_version < REGISTRY_SCHEMA_VERSION {
            registry.schema_version = REGISTRY_SCHEMA_VERSION;
        }
        Ok(registry)
    }

    /// Number of registered models.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no models are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "bitos_ai_registry_test_{name}_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn registry_resolves_by_id_or_hash_and_detects_tampering() {
        let dir = temp_dir("tamper");

        let weights_path = dir.join("nano.safetensors");
        fs::write(&weights_path, b"bitos-weights-payload-v1").unwrap();

        let mut reg = ModelRegistry::new();
        let entry = reg
            .register_file(
                "bitos-nano-v1",
                "0.1.0",
                "llama",
                "Apache-2.0",
                "local-pretrain",
                &weights_path,
            )
            .unwrap();

        let manifest_path = dir.join("registry.json");
        reg.save_to_file(&manifest_path).unwrap();
        let loaded = ModelRegistry::load_from_file(&manifest_path).unwrap();
        assert_eq!(loaded.schema_version(), REGISTRY_SCHEMA_VERSION);

        // Resolve by name and by 12-char SHA-256 prefix.
        assert_eq!(
            loaded.resolve_and_verify("bitos-nano-v1").unwrap().id,
            entry.id
        );
        assert_eq!(
            loaded.resolve_and_verify(&entry.sha256[..12]).unwrap().id,
            entry.id
        );

        // Tamper with weights file -> must reject with ChecksumMismatch.
        fs::write(&weights_path, b"corrupted-weights-payload").unwrap();
        let err = loaded.resolve_and_verify("bitos-nano-v1").unwrap_err();
        assert!(matches!(err, ModelError::ChecksumMismatch { .. }));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v1_registry_loads_and_migrates_to_v2() {
        let dir = temp_dir("v1_migrate");
        let manifest_path = dir.join("registry.json");
        let v1_json = r#"{
            "entries": {
                "legacy-model": {
                    "id": "legacy-model",
                    "version": "0.1.0",
                    "architecture": "llama",
                    "license": "Apache-2.0",
                    "provenance": "legacy",
                    "sha256": "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789",
                    "weights_path": "models/legacy/model.safetensors"
                }
            }
        }"#;
        fs::write(&manifest_path, v1_json).unwrap();

        let mut loaded = ModelRegistry::load_from_file(&manifest_path).unwrap();
        assert_eq!(loaded.schema_version(), REGISTRY_SCHEMA_VERSION);
        let entry = loaded.get("legacy-model").unwrap();
        assert_eq!(entry.format, "");
        assert_eq!(entry.source, "");
        assert_eq!(
            entry.resolved_weights_path(&dir),
            dir.join("models/legacy/model.safetensors")
        );
        assert_eq!(loaded.list().len(), 1);
        assert!(loaded.remove("legacy-model").is_some());
        assert!(loaded.is_empty());
        loaded.save_to_file(&manifest_path).unwrap();

        let raw = fs::read_to_string(&manifest_path).unwrap();
        assert!(raw.contains("\"schema_version\": 2"), "{raw}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_newer_registry_schema_version() {
        let dir = temp_dir("newer_schema");
        let manifest_path = dir.join("registry.json");
        fs::write(&manifest_path, r#"{"schema_version": 99, "entries": {}}"#).unwrap();
        let err = ModelRegistry::load_from_file(&manifest_path).unwrap_err();
        assert!(matches!(err, ModelError::UnsupportedFormat(_)));
        let _ = fs::remove_dir_all(&dir);
    }
}
