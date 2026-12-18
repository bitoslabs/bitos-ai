//! Local Model Registry with explicit provenance, license, and SHA-256 integrity checks (T-04.7 / ADR-006).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{ModelError, ModelResult};

/// Provenance and integrity manifest entry for a single registered model checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelManifestEntry {
    pub id: String,
    pub version: String,
    pub architecture: String,
    pub license: String,
    pub provenance: String,
    pub sha256: String,
    pub weights_path: PathBuf,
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
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelRegistry {
    entries: BTreeMap<String, ModelManifestEntry>,
}

impl ModelRegistry {
    /// Create a new empty [`ModelRegistry`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Register (or update) a model entry in the manifest.
    pub fn register(&mut self, entry: ModelManifestEntry) {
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
        let entry = ModelManifestEntry {
            id: id.into(),
            version: version.into(),
            architecture: architecture.into(),
            license: license.into(),
            provenance: provenance.into(),
            sha256,
            weights_path,
        };
        self.register(entry.clone());
        Ok(entry)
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
        let entry = self
            .resolve(id_or_hash)
            .ok_or_else(|| ModelError::MissingWeight {
                name: id_or_hash.to_owned(),
            })?;
        let actual = compute_file_sha256(&entry.weights_path)?;
        if !actual.eq_ignore_ascii_case(&entry.sha256) {
            return Err(ModelError::ChecksumMismatch {
                model_id: entry.id.clone(),
                expected: entry.sha256.clone(),
                actual,
            });
        }
        Ok(entry)
    }

    /// Persist the registry manifest to a JSON file.
    pub fn save_to_file(&self, path: &Path) -> ModelResult<()> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|err| ModelError::UnsupportedFormat(format!("registry JSON error: {err}")))?;
        fs::write(path, json)?;
        Ok(())
    }

    /// Load a registry manifest from a JSON file.
    pub fn load_from_file(path: &Path) -> ModelResult<Self> {
        let raw = fs::read_to_string(path)?;
        serde_json::from_str(&raw)
            .map_err(|err| ModelError::UnsupportedFormat(format!("invalid registry JSON: {err}")))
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

    #[test]
    fn registry_resolves_by_id_or_hash_and_detects_tampering() {
        let dir = std::env::temp_dir().join("bitos_ai_registry_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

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
}
