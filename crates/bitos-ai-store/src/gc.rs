//! Disk-usage reporting and unreferenced-file garbage collection (EPIC-12 / T-12.8).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{StoreError, StoreResult};
use crate::lock::{RegistryLock, lock_is_stale};
use crate::paths::StorePaths;
use crate::store::Store;

/// Byte usage per store area.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskUsage {
    /// Bytes used by registered model directories (`models/`).
    pub models_bytes: u64,
    /// Bytes used by tokenizer files (`tokenizers/`).
    pub tokenizers_bytes: u64,
    /// Bytes used by LoRA adapters (`adapters/`).
    pub adapters_bytes: u64,
    /// Bytes used by the cache (`cache/`).
    pub cache_bytes: u64,
    /// Bytes used by logs (`logs/`).
    pub logs_bytes: u64,
    /// Total bytes across all store areas.
    pub total_bytes: u64,
}

/// Outcome of a garbage-collection pass.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GcReport {
    /// Disk usage measured before collection.
    pub usage: DiskUsage,
    /// Files not referenced by any registry entry.
    pub unreferenced: Vec<PathBuf>,
    /// Files actually removed (empty for a dry run).
    pub removed: Vec<PathBuf>,
    /// Bytes reclaimed by removed files.
    pub reclaimed_bytes: u64,
    /// Whether this was a dry run.
    pub dry_run: bool,
}

impl Store {
    /// Measure disk usage for every standard store area.
    pub fn disk_usage(&self) -> StoreResult<DiskUsage> {
        let paths = self.paths();
        let models_bytes = dir_size(&paths.models_dir())?;
        let tokenizers_bytes = dir_size(&paths.tokenizers_dir())?;
        let adapters_bytes = dir_size(&paths.adapters_dir())?;
        let cache_bytes = dir_size(&paths.cache_dir())?;
        let logs_bytes = dir_size(&paths.logs_dir())?;
        Ok(DiskUsage {
            models_bytes,
            tokenizers_bytes,
            adapters_bytes,
            cache_bytes,
            logs_bytes,
            total_bytes: models_bytes
                .saturating_add(tokenizers_bytes)
                .saturating_add(adapters_bytes)
                .saturating_add(cache_bytes)
                .saturating_add(logs_bytes),
        })
    }

    /// Report disk usage and remove files under `models/` and `tokenizers/` that are not
    /// referenced by the registry.
    ///
    /// Registry metadata, live `.lock` files, and adapters are never removed. With
    /// `include_partials`, orphaned `.part`/`.tmp` files are removed too, except when an
    /// active download lock is present.
    pub fn gc(&self, dry_run: bool, include_partials: bool) -> StoreResult<GcReport> {
        let paths = self.paths();
        paths.ensure_layout()?;
        let _lock = RegistryLock::acquire(&paths.registry_lock_file())?;
        let usage = self.disk_usage()?;
        let registry = self.load_registry()?;

        let mut referenced = BTreeSet::new();
        let mut referenced_dirs = BTreeSet::new();
        let models_dir = normalize(&paths.models_dir());
        for entry in registry.list() {
            let weights = normalize(&entry.resolved_weights_path(paths.home()));
            if let Some(parent) = weights.parent()
                && parent.starts_with(&models_dir)
                && parent != models_dir
            {
                referenced_dirs.insert(parent.to_path_buf());
            }
            referenced.insert(weights);
            if let Some(tokenizer) = entry.resolved_tokenizer_path(paths.home()) {
                referenced.insert(normalize(&tokenizer));
            }
        }

        let mut unreferenced = Vec::new();
        collect_unreferenced(
            &paths.models_dir(),
            &referenced,
            &referenced_dirs,
            include_partials,
            &mut unreferenced,
        )?;
        collect_unreferenced(
            &paths.tokenizers_dir(),
            &referenced,
            &BTreeSet::new(),
            include_partials,
            &mut unreferenced,
        )?;
        unreferenced.sort();

        let mut removed = Vec::new();
        let mut reclaimed_bytes = 0u64;
        if !dry_run {
            for path in &unreferenced {
                let bytes = fs::metadata(path).map_or(0, |meta| meta.len());
                match fs::remove_file(path) {
                    Ok(()) => {
                        reclaimed_bytes = reclaimed_bytes.saturating_add(bytes);
                        removed.push(path.clone());
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                    Err(err) => return Err(StoreError::Io(err)),
                }
            }
            prune_empty_dirs(&paths.models_dir())?;
            prune_empty_dirs(&paths.tokenizers_dir())?;
        }

        Ok(GcReport {
            usage,
            unreferenced,
            removed,
            reclaimed_bytes,
            dry_run,
        })
    }
}

fn normalize(path: &Path) -> PathBuf {
    path.components().collect()
}

fn dir_size(dir: &Path) -> StoreResult<u64> {
    if !dir.is_dir() {
        return Ok(0);
    }
    let mut total = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        for entry in fs::read_dir(&current)? {
            let entry = entry?;
            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                stack.push(entry.path());
            } else if file_type.is_file() {
                total = total.saturating_add(entry.metadata()?.len());
            }
        }
    }
    Ok(total)
}

fn is_registry_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name == "registry.json" || name == ".registry.lock")
}

fn is_partial(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(crate::runtime::is_reserved_temp_name)
}

fn is_lock_file(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("lock"))
}

fn partial_is_active(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    let Some((stem, pid_suffix)) = name
        .strip_suffix(".part")
        .map(|stem| (stem, None))
        .or_else(|| name.strip_suffix(".tmp").map(|stem| (stem, None)))
        .or_else(|| {
            let (stem, suffix) = name.rsplit_once(".part.")?;
            Some((stem, Some(suffix)))
        })
        .or_else(|| {
            let (stem, suffix) = name.rsplit_once(".tmp.")?;
            Some((stem, Some(suffix)))
        })
    else {
        return false;
    };
    if let Some(pid) = pid_suffix {
        return pid.parse::<u32>().is_ok_and(crate::runtime::process_alive);
    }
    let Some(parent) = path.parent() else {
        return false;
    };
    let lock = parent.join(format!("{stem}.lock"));
    lock.exists() && !lock_is_stale(&lock)
}

fn collect_unreferenced(
    dir: &Path,
    referenced: &BTreeSet<PathBuf>,
    referenced_dirs: &BTreeSet<PathBuf>,
    include_partials: bool,
    out: &mut Vec<PathBuf>,
) -> StoreResult<()> {
    if !dir.is_dir() {
        return Ok(());
    }
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        for entry in fs::read_dir(&current)? {
            let entry = entry?;
            let path = entry.path();
            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                stack.push(path);
                continue;
            }
            if !file_type.is_file() || is_registry_file(&path) {
                continue;
            }
            if is_lock_file(&path) {
                continue;
            }
            if referenced.contains(&normalize(&path)) {
                continue;
            }
            if is_partial(&path) {
                if include_partials && !partial_is_active(&path) {
                    out.push(path);
                }
                continue;
            }
            if referenced_dirs
                .iter()
                .any(|model_dir| path.starts_with(model_dir))
            {
                continue;
            }
            out.push(path);
        }
    }
    Ok(())
}

fn prune_empty_dirs(root: &Path) -> StoreResult<()> {
    if !root.is_dir() {
        return Ok(());
    }
    let mut dirs = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(current) = stack.pop() {
        for entry in fs::read_dir(&current)? {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                let path = entry.path();
                stack.push(path.clone());
                dirs.push(path);
            }
        }
    }
    dirs.sort_by_key(|path| std::cmp::Reverse(path.components().count()));
    for dir in dirs {
        if dir != root && fs::read_dir(&dir)?.next().is_none() {
            let _ = fs::remove_dir(&dir);
        }
    }
    Ok(())
}

/// Convenience wrapper used by CLI/tests to collect garbage for an explicit home.
pub fn gc_store(
    paths: &StorePaths,
    dry_run: bool,
    include_partials: bool,
) -> StoreResult<GcReport> {
    Store::new(paths.clone()).gc(dry_run, include_partials)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{ImportRequest, Store};

    fn temp_home(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("bitos_ai_gc_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn import(store: &Store, dir: &Path, id: &str, bytes: &[u8]) {
        fs::create_dir_all(dir).unwrap();
        let src = dir.join(format!("{id}.safetensors"));
        fs::write(&src, bytes).unwrap();
        store
            .import_file(
                &src,
                ImportRequest {
                    id: id.to_owned(),
                    ..ImportRequest::default()
                },
            )
            .unwrap();
    }

    #[test]
    fn gc_reports_usage_and_removes_only_unreferenced_files() {
        let home = temp_home("usage");
        let src = temp_home("usage-src");
        let store = Store::from_home(&home);
        import(&store, &src, "nano", b"nano-weights");
        import(&store, &src, "tiny", b"tiny-weights");

        let orphan = store.paths().models_dir().join("orphan.bin");
        fs::write(&orphan, b"orphan").unwrap();
        let stray_tokenizer = store.paths().tokenizers_dir().join("stray.json");
        fs::write(&stray_tokenizer, b"{}").unwrap();
        let adapter = store.paths().adapters_dir().join("keep.btla");
        fs::write(&adapter, b"adapter").unwrap();

        let usage = store.disk_usage().unwrap();
        assert!(usage.models_bytes >= 23);
        assert!(usage.adapters_bytes >= 7);

        let report = store.gc(true, false).unwrap();
        assert!(report.dry_run);
        assert!(report.unreferenced.contains(&orphan));
        assert!(report.unreferenced.contains(&stray_tokenizer));
        assert!(!report.unreferenced.contains(&adapter));
        assert!(orphan.is_file(), "dry run must not delete files");
        assert_eq!(report.removed, Vec::<std::path::PathBuf>::new());

        let report = store.gc(false, false).unwrap();
        assert!(report.removed.contains(&orphan));
        assert!(report.removed.contains(&stray_tokenizer));
        assert!(!orphan.exists());
        assert!(!stray_tokenizer.exists());
        assert!(adapter.is_file(), "adapters are never garbage-collected");
        assert_eq!(store.list_models().unwrap().len(), 2);
        assert!(store.paths().registry_file().is_file());

        let _ = fs::remove_dir_all(&home);
        let _ = fs::remove_dir_all(&src);
    }

    #[test]
    fn gc_keeps_active_partials_and_removes_orphans_when_requested() {
        let home = temp_home("partials");
        let store = Store::from_home(&home);
        store.paths().ensure_layout().unwrap();
        let models = store.paths().models_dir();
        let active = models.join(".active.safetensors.part");
        let active_lock = models.join(".active.safetensors.lock");
        fs::write(&active, b"partial").unwrap();
        fs::write(&active_lock, std::process::id().to_string()).unwrap();
        let orphan = models.join(".orphan.safetensors.part");
        fs::write(&orphan, b"partial").unwrap();

        let report = store.gc(false, true).unwrap();
        assert!(active.is_file(), "active download must survive GC");
        assert!(!orphan.exists(), "orphaned part file should be removed");
        assert!(!report.removed.contains(&active));

        let _ = fs::remove_dir_all(&home);
    }
}
