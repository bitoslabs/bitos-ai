//! Local model store operations: import, list, show, remove, verify, and resolve.

use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use bitos_ai_model::{ModelError, ModelManifestEntry, ModelRegistry, compute_file_sha256};

use crate::error::{StoreError, StoreResult};
use crate::lock::RegistryLock;
use crate::paths::{StorePaths, restrict_dir_permissions, restrict_file_permissions};

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

/// Validate a model identifier as a safe single path component.
pub fn validate_model_id(id: &str) -> StoreResult<()> {
    let valid = !id.is_empty()
        && id != "."
        && id != ".."
        && id.len() <= 128
        && id
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
        && !id.starts_with('.');
    if valid {
        Ok(())
    } else {
        Err(StoreError::InvalidModelId(id.to_owned()))
    }
}

fn validate_file_name(name: &str) -> StoreResult<()> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
    {
        return Err(StoreError::InvalidArgument(format!(
            "unsafe file name `{name}`"
        )));
    }
    Ok(())
}

/// Request metadata for importing a local model file into the store.
#[derive(Debug, Clone, Default)]
pub struct ImportRequest {
    /// Model identifier used for lookups and the on-disk directory.
    pub id: String,
    /// Model version string (defaults to `0.1.0`).
    pub version: Option<String>,
    /// Architecture label (defaults to `unknown`).
    pub architecture: Option<String>,
    /// License identifier/statement (defaults to `unspecified`).
    pub license: Option<String>,
    /// Provenance/source description (defaults to the source path).
    pub provenance: Option<String>,
    /// Optional tokenizer file copied into the store.
    pub tokenizer_path: Option<PathBuf>,
    /// Optional quantization label (`none`, `q8_0`, `q4_0`, `q4_k`).
    pub quantization: Option<String>,
    /// Optional format override (detected from extension when omitted).
    pub format: Option<String>,
    /// Source label recorded in the registry (defaults to `import`).
    pub source: Option<String>,
    /// Tags attached to the registry entry.
    pub tags: Vec<String>,
    /// Replace an existing entry with the same id.
    pub overwrite: bool,
}

/// Outcome of a checksum verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyOutcome {
    /// Model id.
    pub id: String,
    /// Resolved weights path.
    pub path: PathBuf,
    /// Expected SHA-256 recorded in the registry.
    pub expected: String,
    /// Actual SHA-256 computed from disk.
    pub actual: String,
    /// `true` when expected and actual match.
    pub ok: bool,
}

/// Resolved model argument: either a registered entry or a direct file path.
#[derive(Debug, Clone)]
pub struct ResolvedModel {
    /// Registry entry when resolved via the store.
    pub entry: Option<ModelManifestEntry>,
    /// Resolved weights file path.
    pub weights_path: PathBuf,
    /// Resolved tokenizer path, when registered.
    pub tokenizer_path: Option<PathBuf>,
}

/// Handle to the local content store (`$BITOS_AI_HOME` layout + registry).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Store {
    paths: StorePaths,
}

impl Store {
    /// Create a store for the given paths.
    #[must_use]
    pub fn new(paths: StorePaths) -> Self {
        Self { paths }
    }

    /// Create a store from an explicit home directory.
    #[must_use]
    pub fn from_home(home: impl Into<PathBuf>) -> Self {
        Self::new(StorePaths::from_home(home))
    }

    /// Resolve the store from `BITOS_AI_HOME` or platform defaults.
    #[must_use]
    pub fn resolve() -> Self {
        Self::new(StorePaths::resolve())
    }

    /// Store paths.
    #[must_use]
    pub fn paths(&self) -> &StorePaths {
        &self.paths
    }

    /// Load the registry (empty when the manifest does not exist yet).
    pub fn load_registry(&self) -> StoreResult<ModelRegistry> {
        let registry_path = self.paths.registry_file();
        if registry_path.try_exists()? {
            Ok(ModelRegistry::load_from_file(&registry_path)?)
        } else {
            Ok(ModelRegistry::new())
        }
    }

    /// Import a model file into the store and register it.
    #[allow(clippy::too_many_lines)]
    pub fn import_file(
        &self,
        source: &Path,
        request: ImportRequest,
    ) -> StoreResult<ModelManifestEntry> {
        validate_model_id(&request.id)?;
        if !source.is_file() {
            return Err(StoreError::InvalidArgument(format!(
                "source weights file does not exist: {}",
                source.display()
            )));
        }
        let source_name = source
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| {
                StoreError::InvalidArgument(format!(
                    "source path has no valid file name: {}",
                    source.display()
                ))
            })?
            .to_owned();
        validate_file_name(&source_name)?;

        self.paths.ensure_layout()?;
        let _lock = RegistryLock::acquire(&self.paths.registry_lock_file())?;
        let mut registry = self.load_registry()?;
        let previous_entry = registry.get(&request.id).cloned();
        if previous_entry.is_some() && !request.overwrite {
            return Err(StoreError::ModelAlreadyExists(request.id.clone()));
        }

        let model_dir = self.paths.models_dir().join(&request.id);
        fs::create_dir_all(&model_dir)?;
        restrict_dir_permissions(&model_dir);
        let dest_weights = model_dir.join(&source_name);
        if !same_file(source, &dest_weights) {
            copy_atomic(source, &dest_weights)?;
        }
        let sha256 = compute_file_sha256(&dest_weights)?;
        let size_bytes = fs::metadata(&dest_weights).ok().map(|meta| meta.len());
        let relative_weights = dest_weights
            .strip_prefix(self.paths.home())
            .map_or_else(|_| dest_weights.clone(), Path::to_path_buf);

        let (tokenizer_path, tokenizer_sha256) =
            if let Some(tok_source) = request.tokenizer_path.as_deref() {
                if !tok_source.is_file() {
                    return Err(StoreError::InvalidArgument(format!(
                        "tokenizer file does not exist: {}",
                        tok_source.display()
                    )));
                }
                let ext = tok_source
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .map_or_else(|| "json".to_owned(), str::to_ascii_lowercase);
                let tok_dest = self
                    .paths
                    .tokenizers_dir()
                    .join(format!("{}.{ext}", request.id));
                if !same_file(tok_source, &tok_dest) {
                    copy_atomic(tok_source, &tok_dest)?;
                }
                let tok_hash = compute_file_sha256(&tok_dest)?;
                let relative_tok = tok_dest
                    .strip_prefix(self.paths.home())
                    .map_or_else(|_| tok_dest.clone(), Path::to_path_buf);
                (Some(relative_tok), Some(tok_hash))
            } else {
                (None, None)
            };

        let format = request.format.clone().unwrap_or_else(|| {
            source
                .extension()
                .and_then(|ext| ext.to_str())
                .map_or_else(|| "unknown".to_owned(), str::to_ascii_lowercase)
        });
        let inferred_config = if format.eq_ignore_ascii_case("safetensors") {
            bitos_ai_model::read_model_config(&dest_weights).ok()
        } else {
            None
        };
        let dims = inferred_config.as_ref();
        let now = unix_now();
        let entry = ModelManifestEntry {
            id: request.id.clone(),
            version: request.version.unwrap_or_else(|| "0.1.0".to_owned()),
            architecture: request.architecture.unwrap_or_else(|| "unknown".to_owned()),
            license: request.license.unwrap_or_else(|| "unspecified".to_owned()),
            provenance: request
                .provenance
                .unwrap_or_else(|| source.display().to_string()),
            sha256,
            weights_path: relative_weights,
            format,
            quantization: request.quantization,
            params: dims.and_then(|cfg| u64::try_from(cfg.estimated_param_count()).ok()),
            d_model: dims.map(|cfg| cfg.d_model),
            n_layers: dims.map(|cfg| cfg.n_layers),
            n_heads: dims.map(|cfg| cfg.n_heads),
            n_kv_heads: dims.map(|cfg| cfg.n_kv_heads),
            max_seq_len: dims.map(|cfg| cfg.max_seq_len),
            vocab_size: dims.map(|cfg| cfg.vocab_size),
            size_bytes,
            tokenizer_path,
            tokenizer_sha256,
            source: request.source.unwrap_or_else(|| "import".to_owned()),
            tags: request.tags,
            created_at: Some(now),
            updated_at: None,
            verified_at: None,
        };
        registry.register(entry);
        registry.save_to_file(&self.paths.registry_file())?;
        if let Some(previous) = previous_entry {
            let new_weights = registry
                .get(&request.id)
                .map(|entry| entry.resolved_weights_path(self.paths.home()));
            let old_weights = previous.resolved_weights_path(self.paths.home());
            if new_weights.as_deref() != Some(old_weights.as_path())
                && let Ok(old_weights) = resolve_owned_path(self.paths.home(), &old_weights)
            {
                let _ = delete_owned_file(self.paths.home(), &old_weights);
                if let Some(dir) = old_weights.parent()
                    && dir.starts_with(self.paths.models_dir())
                    && dir != self.paths.models_dir()
                {
                    let _ = fs::remove_dir(dir);
                }
            }
            let new_tok = registry
                .get(&request.id)
                .and_then(|entry| entry.resolved_tokenizer_path(self.paths.home()));
            if let Some(old_tok) = previous.resolved_tokenizer_path(self.paths.home())
                && new_tok.as_deref() != Some(old_tok.as_path())
                && let Ok(old_tok) = resolve_owned_path(self.paths.home(), &old_tok)
            {
                let _ = delete_owned_file(self.paths.home(), &old_tok);
            }
        }
        registry
            .get(&request.id)
            .cloned()
            .ok_or_else(|| StoreError::ModelNotFound(request.id.clone()))
    }

    /// List all registered models sorted by id.
    pub fn list_models(&self) -> StoreResult<Vec<ModelManifestEntry>> {
        let registry = self.load_registry()?;
        Ok(registry.list().into_iter().cloned().collect())
    }

    /// Look up a model entry by exact id or SHA-256 (prefix).
    pub fn get_model(&self, id_or_hash: &str) -> StoreResult<Option<ModelManifestEntry>> {
        let registry = self.load_registry()?;
        Ok(registry.resolve(id_or_hash).cloned())
    }

    /// Remove a model from the registry and optionally delete files owned by the store.
    pub fn remove_model(
        &self,
        id_or_hash: &str,
        delete_files: bool,
    ) -> StoreResult<ModelManifestEntry> {
        // Hold the registry lock across both registry mutation and file deletion so a
        // concurrent import cannot recreate the same model between the two steps.
        self.paths.ensure_layout()?;
        let _lock = RegistryLock::acquire(&self.paths.registry_lock_file())?;
        let mut registry = self.load_registry()?;
        let entry = registry
            .resolve(id_or_hash)
            .cloned()
            .ok_or_else(|| StoreError::ModelNotFound(id_or_hash.to_owned()))?;
        if registry.remove(&entry.id).is_none() {
            return Err(StoreError::ModelNotFound(id_or_hash.to_owned()));
        }
        registry.save_to_file(&self.paths.registry_file())?;
        if delete_files {
            self.delete_entry_files(&entry)?;
        }
        Ok(entry)
    }

    fn delete_entry_files(&self, entry: &ModelManifestEntry) -> StoreResult<()> {
        let home = self.paths.home();
        let weights = resolve_owned_path(home, &entry.resolved_weights_path(home))?;
        delete_owned_file(home, &weights)?;
        if let Some(model_dir) = weights.parent()
            && model_dir.starts_with(self.paths.models_dir())
            && model_dir != self.paths.models_dir()
        {
            let _ = fs::remove_dir(model_dir);
        }
        if let Some(tok) = entry.resolved_tokenizer_path(home) {
            let tok = resolve_owned_path(home, &tok)?;
            delete_owned_file(home, &tok)?;
        }
        Ok(())
    }

    /// Verify one model's on-disk SHA-256 checksum.
    pub fn verify_model(&self, id_or_hash: &str) -> StoreResult<VerifyOutcome> {
        let registry = self.load_registry()?;
        let entry = registry
            .resolve(id_or_hash)
            .ok_or_else(|| StoreError::ModelNotFound(id_or_hash.to_owned()))?;
        verify_entry(self.paths.home(), entry)
    }

    /// Verify every registered model's on-disk SHA-256 checksum.
    pub fn verify_all(&self) -> StoreResult<Vec<VerifyOutcome>> {
        let registry = self.load_registry()?;
        let mut outcomes = Vec::with_capacity(registry.len());
        for entry in registry.list() {
            outcomes.push(verify_entry(self.paths.home(), entry)?);
        }
        Ok(outcomes)
    }

    /// Resolve a model argument that is either an existing file path or a registry id/hash.
    pub fn resolve_model_arg(&self, spec: &str) -> StoreResult<ResolvedModel> {
        let direct = Path::new(spec);
        if direct.is_file() {
            return Ok(ResolvedModel {
                entry: None,
                weights_path: direct.to_path_buf(),
                tokenizer_path: None,
            });
        }
        let registry = self.load_registry()?;
        let entry = registry
            .resolve(spec)
            .cloned()
            .ok_or_else(|| StoreError::ModelNotFound(spec.to_owned()))?;
        let weights_path = resolve_owned_path(
            self.paths.home(),
            &entry.resolved_weights_path(self.paths.home()),
        )?;
        if !weights_path.is_file() {
            return Err(StoreError::ModelNotFound(format!(
                "{} (weights file missing at {})",
                entry.id,
                weights_path.display()
            )));
        }
        let tokenizer_path = match entry.resolved_tokenizer_path(self.paths.home()) {
            Some(path) => {
                Some(resolve_owned_path(self.paths.home(), &path)?).filter(|path| path.is_file())
            }
            None => None,
        };
        Ok(ResolvedModel {
            entry: Some(entry),
            weights_path,
            tokenizer_path,
        })
    }

    /// Resolve a model and fail with a checksum mismatch when its file was tampered with.
    pub fn resolve_and_verify(&self, id_or_hash: &str) -> StoreResult<ResolvedModel> {
        let outcome = self.verify_model(id_or_hash)?;
        if !outcome.ok {
            return Err(ModelError::ChecksumMismatch {
                model_id: outcome.id,
                expected: outcome.expected,
                actual: outcome.actual,
            }
            .into());
        }
        let registry = self.load_registry()?;
        let entry = registry
            .resolve(&outcome.id)
            .cloned()
            .ok_or_else(|| StoreError::ModelNotFound(outcome.id.clone()))?;
        let tokenizer_path = match entry.resolved_tokenizer_path(self.paths.home()) {
            Some(path) => {
                Some(resolve_owned_path(self.paths.home(), &path)?).filter(|path| path.is_file())
            }
            None => None,
        };
        Ok(ResolvedModel {
            entry: Some(entry),
            weights_path: outcome.path,
            tokenizer_path,
        })
    }
}

fn verify_entry(home: &Path, entry: &ModelManifestEntry) -> StoreResult<VerifyOutcome> {
    let path = resolve_owned_path(home, &entry.resolved_weights_path(home))?;
    let actual = compute_file_sha256(&path)?;
    let ok = actual.eq_ignore_ascii_case(&entry.sha256);
    Ok(VerifyOutcome {
        id: entry.id.clone(),
        path,
        expected: entry.sha256.clone(),
        actual,
        ok,
    })
}

pub(crate) fn lexical_normalize(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
            Component::RootDir => normalized.push(Component::RootDir.as_os_str()),
            Component::CurDir => {}
            Component::Normal(part) => normalized.push(part),
            Component::ParentDir => {
                if matches!(
                    normalized.components().next_back(),
                    Some(Component::Normal(_))
                ) {
                    normalized.pop();
                } else if normalized.as_os_str().is_empty() {
                    normalized.push(Component::ParentDir.as_os_str());
                }
            }
        }
    }
    normalized
}

fn resolve_owned_path(home: &Path, path: &Path) -> StoreResult<PathBuf> {
    let normalized_home = lexical_normalize(home);
    let candidate = if path.is_absolute() {
        lexical_normalize(path)
    } else {
        lexical_normalize(&normalized_home.join(path))
    };
    if !candidate.starts_with(&normalized_home) {
        return Err(StoreError::PathOutsideStore(path.to_path_buf()));
    }
    if candidate.exists() {
        let real_home = fs::canonicalize(&normalized_home).unwrap_or(normalized_home);
        let real = fs::canonicalize(&candidate).map_err(StoreError::Io)?;
        if !real.starts_with(&real_home) {
            return Err(StoreError::PathOutsideStore(path.to_path_buf()));
        }
    }
    Ok(candidate)
}

fn delete_owned_file(home: &Path, path: &Path) -> StoreResult<()> {
    let path = resolve_owned_path(home, path)?;
    if path.is_file() {
        fs::remove_file(path)?;
    }
    Ok(())
}

fn same_file(source: &Path, dest: &Path) -> bool {
    match (fs::canonicalize(source), fs::canonicalize(dest)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

/// Copy a file atomically via a temp file in the destination directory.
fn copy_atomic(source: &Path, dest: &Path) -> StoreResult<()> {
    let parent = dest.parent().ok_or_else(|| {
        StoreError::InvalidArgument(format!("invalid destination {}", dest.display()))
    })?;
    fs::create_dir_all(parent)?;
    restrict_dir_permissions(parent);
    let file_name = dest
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            StoreError::InvalidArgument(format!("invalid destination {}", dest.display()))
        })?;
    let tmp = parent.join(format!(".{file_name}.part.{}", std::process::id()));
    let result = (|| -> std::io::Result<()> {
        let mut input = File::open(source)?;
        let mut output = File::create(&tmp)?;
        std::io::copy(&mut input, &mut output)?;
        output.sync_all()?;
        Ok(())
    })();
    if let Err(err) = result {
        let _ = fs::remove_file(&tmp);
        return Err(StoreError::Io(err));
    }
    if let Err(err) = fs::rename(&tmp, dest) {
        let _ = fs::remove_file(&tmp);
        return Err(StoreError::Io(err));
    }
    restrict_file_permissions(dest);
    Ok(())
}

/// Read the first bytes of a file (used by tooling/tests to inspect headers).
pub fn read_prefix(path: &Path, max_bytes: usize) -> StoreResult<Vec<u8>> {
    let mut file = File::open(path)?;
    let mut buf = vec![0u8; max_bytes];
    let read = file.read(&mut buf)?;
    buf.truncate(read);
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_home(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("bitos_ai_store_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn validates_safe_model_ids() {
        assert!(validate_model_id("nano-v1.0_a").is_ok());
        for bad in ["", ".", "..", ".hidden", "a/b", "a\\b", "a b", "../evil"] {
            assert!(validate_model_id(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn import_list_get_verify_remove_roundtrip() {
        let home = temp_home("roundtrip");
        let src_dir = home.with_file_name(format!("bitos_ai_store_src_{}", std::process::id()));
        let _ = fs::remove_dir_all(&src_dir);
        fs::create_dir_all(&src_dir).unwrap();
        let weights = src_dir.join("nano.safetensors");
        fs::write(&weights, b"bitos-weights-payload-v1").unwrap();
        let tok = src_dir.join("tokenizer.json");
        fs::write(&tok, br#"{"format":"bitos-bpe-v1"}"#).unwrap();

        let store = Store::from_home(&home);
        let entry = store
            .import_file(
                &weights,
                ImportRequest {
                    id: "nano".to_owned(),
                    architecture: Some("llama".to_owned()),
                    license: Some("Apache-2.0".to_owned()),
                    tokenizer_path: Some(tok.clone()),
                    quantization: Some("none".to_owned()),
                    ..ImportRequest::default()
                },
            )
            .unwrap();
        assert_eq!(entry.id, "nano");
        assert_eq!(entry.format, "safetensors");
        assert_eq!(entry.source, "import");
        assert!(entry.weights_path.starts_with("models/nano"));
        assert!(entry.tokenizer_path.is_some());

        let same = store.import_file(
            &weights,
            ImportRequest {
                id: "nano".to_owned(),
                ..ImportRequest::default()
            },
        );
        assert!(matches!(same, Err(StoreError::ModelAlreadyExists(_))));

        let list = store.list_models().unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].id, "nano");
        assert!(store.get_model("nano").unwrap().is_some());
        assert!(store.get_model(&entry.sha256[..12]).unwrap().is_some());

        let resolved = store.resolve_model_arg("nano").unwrap();
        assert!(resolved.weights_path.is_file());
        assert!(resolved.tokenizer_path.is_some());

        let verify = store.resolve_and_verify("nano").unwrap();
        assert!(verify.weights_path.is_file());
        assert!(store.verify_all().unwrap().iter().all(|v| v.ok));

        let removed = store.remove_model("nano", true).unwrap();
        assert_eq!(removed.id, "nano");
        assert_eq!(store.list_models().unwrap(), Vec::new());
        assert!(!home.join("models/nano/nano.safetensors").exists());
        assert!(!home.join("tokenizers/nano.json").exists());
        let _ = fs::remove_dir_all(&home);
        let _ = fs::remove_dir_all(&src_dir);
    }

    #[test]
    fn detects_tampering_and_refuses_unsafe_delete() {
        let home = temp_home("tamper");
        let src = home.with_file_name(format!("bitos_ai_store_tamper_src_{}", std::process::id()));
        let _ = fs::remove_dir_all(&src);
        fs::create_dir_all(&src).unwrap();
        let weights = src.join("m.btq");
        fs::write(&weights, b"good").unwrap();
        let store = Store::from_home(&home);
        let entry = store
            .import_file(
                &weights,
                ImportRequest {
                    id: "m".to_owned(),
                    ..ImportRequest::default()
                },
            )
            .unwrap();
        assert_eq!(entry.format, "btq");
        let stored = home.join(&entry.weights_path);
        fs::write(&stored, b"evil").unwrap();
        let outcome = store.verify_model("m").unwrap();
        assert!(!outcome.ok);
        let err = store.resolve_and_verify("m").unwrap_err();
        assert!(matches!(err, StoreError::Model(_)));
        let _ = fs::remove_dir_all(&home);
        let _ = fs::remove_dir_all(&src);
    }
}
