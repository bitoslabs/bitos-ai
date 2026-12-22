//! Runtime state files written by `bitos-ai serve` and inspected by `ps`/`doctor`.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::{StoreError, StoreResult};
use crate::paths::{StorePaths, restrict_file_permissions};

/// Recorded state of one running server process (`cache/runtime/<pid>.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeRecord {
    /// Process id of the server.
    pub pid: u32,
    /// Bind address as configured (`host:port`).
    pub bind: String,
    /// Bound port (useful when `--bind` used port `0`).
    pub port: u16,
    /// Served model id or path.
    pub model: String,
    /// Unix timestamp (seconds) when the server started.
    pub started_at: u64,
    /// Optional server version string.
    #[serde(default)]
    pub version: Option<String>,
}

/// Runtime state file plus liveness information.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeStateEntry {
    /// Parsed runtime record.
    pub record: RuntimeRecord,
    /// State file path.
    pub path: PathBuf,
    /// Whether the recorded pid is still alive.
    pub alive: bool,
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

impl RuntimeRecord {
    /// Create a new record stamping `started_at` with the current time.
    #[must_use]
    pub fn new(pid: u32, bind: impl Into<String>, port: u16, model: impl Into<String>) -> Self {
        Self {
            pid,
            bind: bind.into(),
            port,
            model: model.into(),
            started_at: unix_now(),
            version: Some(env!("CARGO_PKG_VERSION").to_owned()),
        }
    }

    /// State file path under the runtime directory.
    #[must_use]
    pub fn state_file(&self, paths: &StorePaths) -> PathBuf {
        paths.runtime_dir().join(format!("{}.json", self.pid))
    }
}

/// Atomically write the runtime state file for `record.pid`.
pub fn write_runtime_state(paths: &StorePaths, record: &RuntimeRecord) -> StoreResult<PathBuf> {
    paths.ensure_layout()?;
    let path = record.state_file(paths);
    let rendered = serde_json::to_vec_pretty(record).map_err(|err| {
        StoreError::InvalidArgument(format!("failed to encode runtime state: {err}"))
    })?;
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("runtime.json");
    let tmp = path.with_file_name(format!(".{file_name}.tmp.{}", std::process::id()));
    let write_result = (|| -> std::io::Result<()> {
        use std::io::Write as _;
        let mut file = fs::File::create(&tmp)?;
        file.write_all(&rendered)?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_result {
        let _ = fs::remove_file(&tmp);
        return Err(StoreError::Io(err));
    }
    restrict_file_permissions(&tmp);
    if let Err(err) = fs::rename(&tmp, &path) {
        let _ = fs::remove_file(&tmp);
        return Err(StoreError::Io(err));
    }
    Ok(path)
}

/// Remove the runtime state file for `pid` (missing file is not an error).
pub fn remove_runtime_state(paths: &StorePaths, pid: u32) -> StoreResult<()> {
    let path = paths.runtime_dir().join(format!("{pid}.json"));
    match fs::remove_file(&path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(StoreError::Io(err)),
    }
}

/// Returns `true` when a process with `pid` currently exists.
#[must_use]
#[allow(unsafe_code)]
pub fn process_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    #[cfg(unix)]
    {
        // SAFETY: `kill(pid, 0)` performs only an existence/permission check and
        // does not dereference user memory or send a delivery signal.
        let result = unsafe { libc::kill(pid as libc::pid_t, 0) };
        if result == 0 {
            return true;
        }
        std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Read all runtime state files, flagging dead pids. Malformed files are skipped.
pub fn read_runtime_states(paths: &StorePaths) -> StoreResult<Vec<RuntimeStateEntry>> {
    let dir = paths.runtime_dir();
    if !dir.try_exists()? {
        return Ok(Vec::new());
    }
    let mut entries = Vec::new();
    for entry in fs::read_dir(&dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(record) = serde_json::from_str::<RuntimeRecord>(&raw) else {
            continue;
        };
        let alive = process_alive(record.pid);
        entries.push(RuntimeStateEntry {
            record,
            path,
            alive,
        });
    }
    entries.sort_by_key(|entry| entry.record.pid);
    Ok(entries)
}

/// Remove runtime state files whose pid is no longer alive.
pub fn cleanup_stale_runtime_states(paths: &StorePaths) -> StoreResult<Vec<PathBuf>> {
    let mut removed = Vec::new();
    for entry in read_runtime_states(paths)? {
        if !entry.alive {
            fs::remove_file(&entry.path)?;
            removed.push(entry.path);
        }
    }
    Ok(removed)
}

/// Returns `true` when `name` is a reserved temporary-file name (`*.part`,
/// `*.tmp`, `*.part.<pid>`, `*.tmp.<pid>`).
pub(crate) fn is_reserved_temp_name(name: &str) -> bool {
    if let Some(ext) = std::path::Path::new(name)
        .extension()
        .and_then(|e| e.to_str())
        && (ext.eq_ignore_ascii_case("part") || ext.eq_ignore_ascii_case("tmp"))
    {
        return name.len() > 5;
    }
    for marker in [".part.", ".tmp."] {
        if let Some((_, suffix)) = name.rsplit_once(marker)
            && !suffix.is_empty()
            && suffix.bytes().all(|b| b.is_ascii_digit())
        {
            return true;
        }
    }
    false
}

/// List temporary `.part`/`.tmp` files inside store data dirs without deleting them.
pub fn find_stale_temp_files(paths: &StorePaths) -> StoreResult<Vec<PathBuf>> {
    let mut found = Vec::new();
    let mut stack = vec![
        paths.models_dir(),
        paths.tokenizers_dir(),
        paths.adapters_dir(),
    ];
    while let Some(dir) = stack.pop() {
        if !dir.is_dir() {
            continue;
        }
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                stack.push(path);
            } else if file_type.is_file()
                && let Some(name) = path.file_name().and_then(|name| name.to_str())
            {
                let lower = name.to_ascii_lowercase();
                let tmp_ext = path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("tmp"));
                let _ = (lower, tmp_ext);
                if is_reserved_temp_name(name) {
                    found.push(path);
                }
            }
        }
    }
    found.sort();
    Ok(found)
}

/// Best-effort cleanup of temporary `.part`/`.tmp` files inside store data dirs.
/// Never deletes model, tokenizer, adapter, or registry files.
pub fn cleanup_stale_temp_files(paths: &StorePaths) -> StoreResult<Vec<PathBuf>> {
    let removed = find_stale_temp_files(paths)?;
    for path in &removed {
        fs::remove_file(path)?;
    }
    Ok(removed)
}

/// Returns true when `path` is inside `root` (lexically, after normalizing `.` and `..`).
#[must_use]
pub fn is_within(root: &Path, path: &Path) -> bool {
    crate::store::lexical_normalize(path).starts_with(crate::store::lexical_normalize(root))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_state_write_read_cleanup() {
        let dir =
            std::env::temp_dir().join(format!("bitos_ai_runtime_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let paths = StorePaths::from_home(&dir);
        let live = RuntimeRecord::new(std::process::id(), "127.0.0.1:8080", 8080, "nano");
        let path = write_runtime_state(&paths, &live).unwrap();
        assert!(path.is_file());
        let states = read_runtime_states(&paths).unwrap();
        assert_eq!(states.len(), 1);
        assert!(states[0].alive);
        assert_eq!(states[0].record.model, "nano");

        let dead = RuntimeRecord::new(999_999_999, "127.0.0.1:8081", 8081, "old");
        write_runtime_state(&paths, &dead).unwrap();
        let states = read_runtime_states(&paths).unwrap();
        assert_eq!(states.len(), 2);
        assert!(
            !states
                .iter()
                .find(|s| s.record.pid == 999_999_999)
                .unwrap()
                .alive
        );

        let removed = cleanup_stale_runtime_states(&paths).unwrap();
        assert_eq!(removed.len(), 1);
        assert_eq!(read_runtime_states(&paths).unwrap().len(), 1);

        remove_runtime_state(&paths, std::process::id()).unwrap();
        assert_eq!(read_runtime_states(&paths).unwrap(), Vec::new());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn temp_cleanup_keeps_model_files() {
        let dir = std::env::temp_dir().join(format!("bitos_ai_temp_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let paths = StorePaths::from_home(&dir);
        paths.ensure_layout().unwrap();
        let keep = paths.models_dir().join("nano.safetensors");
        fs::write(&keep, b"weights").unwrap();
        let part = paths.models_dir().join(".nano.safetensors.part.123");
        fs::write(&part, b"partial").unwrap();
        let removed = cleanup_stale_temp_files(&paths).unwrap();
        assert_eq!(removed, vec![part.clone()]);
        assert!(keep.is_file());
        assert!(!part.exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
