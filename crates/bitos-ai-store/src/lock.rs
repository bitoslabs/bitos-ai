//! Advisory file lock guarding registry read-modify-write sequences.

use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use crate::error::{StoreError, StoreResult};
use crate::paths::restrict_file_permissions;

/// Lock files older than this are treated as stale and removed on acquire.
const STALE_LOCK_SECS: u64 = 300;

/// Guard that removes the lock file on drop.
#[derive(Debug)]
pub struct RegistryLock {
    path: PathBuf,
}

impl RegistryLock {
    /// Acquire the lock at `path`, recovering a single stale lock if present.
    pub fn acquire(path: &Path) -> StoreResult<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        match create_lock(path) {
            Ok(()) => Ok(Self {
                path: path.to_path_buf(),
            }),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                if is_stale(path) {
                    let _ = std::fs::remove_file(path);
                    create_lock(path)?;
                    Ok(Self {
                        path: path.to_path_buf(),
                    })
                } else {
                    Err(StoreError::LockBusy(path.to_path_buf()))
                }
            }
            Err(err) => Err(StoreError::Io(err)),
        }
    }

    /// Lock file path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

fn create_lock(path: &Path) -> std::io::Result<()> {
    use std::io::Write as _;

    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    let _ = write!(file, "{}", std::process::id());
    let _ = file.sync_all();
    restrict_file_permissions(path);
    Ok(())
}

fn is_stale(path: &Path) -> bool {
    if let Ok(metadata) = std::fs::metadata(path)
        && let Ok(modified) = metadata.modified()
        && SystemTime::now()
            .duration_since(modified)
            .is_ok_and(|age| age > Duration::from_secs(STALE_LOCK_SECS))
    {
        return true;
    }
    let Ok(contents) = std::fs::read_to_string(path) else {
        return false;
    };
    let Ok(pid) = contents.trim().parse::<u32>() else {
        return false;
    };
    !crate::runtime::process_alive(pid)
}

/// Returns `true` when the lock file exists and can be safely recovered.
#[must_use]
pub fn lock_is_stale(path: &Path) -> bool {
    path.exists() && is_stale(path)
}

/// Remove a stale lock file. Returns `true` when a stale lock was removed.
pub fn clear_stale_lock(path: &Path) -> StoreResult<bool> {
    if lock_is_stale(path) {
        match std::fs::remove_file(path) {
            Ok(()) => Ok(true),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(err) => Err(StoreError::Io(err)),
        }
    } else {
        Ok(false)
    }
}

impl Drop for RegistryLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lock_is_exclusive_and_released_on_drop() {
        let dir = std::env::temp_dir().join(format!("bitos_ai_lock_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(".registry.lock");

        let first = RegistryLock::acquire(&path).unwrap();
        let second = RegistryLock::acquire(&path);
        assert!(matches!(second, Err(StoreError::LockBusy(_))));
        drop(first);
        let third = RegistryLock::acquire(&path).unwrap();
        assert!(path.exists());
        drop(third);
        assert!(!path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
