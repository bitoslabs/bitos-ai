//! Advisory file lock guarding registry read-modify-write sequences.

use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use crate::error::{StoreError, StoreResult};
use crate::paths::restrict_file_permissions;

/// Lock files older than this are treated as stale and removed on acquire.
const STALE_LOCK_SECS: u64 = 300;

/// Guard that removes the lock file on drop.
#[derive(Debug)]
pub struct RegistryLock {
    path: PathBuf,
    token: String,
}

static LOCK_NONCE: AtomicU64 = AtomicU64::new(1);

impl RegistryLock {
    /// Acquire the lock at `path`, recovering a single stale lock if present.
    pub fn acquire(path: &Path) -> StoreResult<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let token = format!(
            "{}:{}",
            std::process::id(),
            LOCK_NONCE.fetch_add(1, Ordering::Relaxed)
        );
        match create_lock(path, &token) {
            Ok(()) => Ok(Self {
                path: path.to_path_buf(),
                token,
            }),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                if is_stale(path) {
                    // Removing a stale lock is best-effort: if another process wins
                    // the creation race, `create_new` below still guarantees exclusivity.
                    let _ = std::fs::remove_file(path);
                    match create_lock(path, &token) {
                        Ok(()) => Ok(Self {
                            path: path.to_path_buf(),
                            token,
                        }),
                        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                            Err(StoreError::LockBusy(path.to_path_buf()))
                        }
                        Err(err) => Err(StoreError::Io(err)),
                    }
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

fn create_lock(path: &Path, token: &str) -> std::io::Result<()> {
    use std::io::Write as _;

    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    let _ = write!(file, "{token}");
    let _ = file.sync_all();
    restrict_file_permissions(path);
    Ok(())
}

fn is_stale(path: &Path) -> bool {
    let old_enough = std::fs::metadata(path)
        .ok()
        .and_then(|metadata| metadata.modified().ok())
        .and_then(|modified| SystemTime::now().duration_since(modified).ok())
        .is_some_and(|age| age > Duration::from_secs(STALE_LOCK_SECS));

    let Ok(contents) = std::fs::read_to_string(path) else {
        return old_enough;
    };
    let pid_token = contents.trim().split(':').next().unwrap_or("");
    let Ok(pid) = pid_token.parse::<u32>() else {
        return old_enough;
    };
    // A lock owned by a live process is never stale, even for long-running
    // downloads or registry operations. Dead pids are recoverable immediately.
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
        // Only remove the lock file if it still contains our unique token; another
        // process may have recovered/replaced a stale lock since acquisition.
        if let Ok(contents) = std::fs::read_to_string(&self.path)
            && contents.trim() == self.token
        {
            let _ = std::fs::remove_file(&self.path);
        }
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
