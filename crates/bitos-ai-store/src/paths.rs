//! Store home directory resolution and layout (`BITOS_AI_HOME` / XDG / macOS).

use std::path::PathBuf;

use crate::error::StoreResult;

/// Environment variable overriding the store home directory.
pub const HOME_ENV: &str = "BITOS_AI_HOME";

/// Resolve the default store home:
/// - `$BITOS_AI_HOME` when set and non-empty
/// - macOS: `~/Library/Application Support/bitos-ai`
/// - other Unix: `$XDG_DATA_HOME/bitos-ai` or `~/.local/share/bitos-ai`
/// - fallback: `.bitos-ai` in the current directory
#[must_use]
pub fn default_home() -> PathBuf {
    if let Some(home) = std::env::var_os(HOME_ENV)
        && !home.is_empty()
    {
        return PathBuf::from(home);
    }
    let user_home = std::env::var_os("HOME").map(PathBuf::from);
    if cfg!(target_os = "macos") {
        if let Some(home) = user_home {
            return home.join("Library/Application Support/bitos-ai");
        }
    } else if let Some(xdg) = std::env::var_os("XDG_DATA_HOME")
        && !xdg.is_empty()
    {
        return PathBuf::from(xdg).join("bitos-ai");
    } else if let Some(home) = user_home {
        return home.join(".local/share/bitos-ai");
    }
    PathBuf::from(".bitos-ai")
}

/// Well-known file and directory layout under the store home.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StorePaths {
    home: PathBuf,
}

impl StorePaths {
    /// Resolve store paths from `BITOS_AI_HOME` or platform defaults.
    #[must_use]
    pub fn resolve() -> Self {
        Self::from_home(default_home())
    }

    /// Build store paths rooted at an explicit home directory.
    #[must_use]
    pub fn from_home(home: impl Into<PathBuf>) -> Self {
        Self { home: home.into() }
    }

    /// Store home directory.
    #[must_use]
    pub fn home(&self) -> &std::path::Path {
        &self.home
    }

    /// User configuration file (`config.toml`).
    #[must_use]
    pub fn config_file(&self) -> PathBuf {
        self.home.join("config.toml")
    }

    /// Models directory (`models/`).
    #[must_use]
    pub fn models_dir(&self) -> PathBuf {
        self.home.join("models")
    }

    /// Registry manifest file (`models/registry.json`).
    #[must_use]
    pub fn registry_file(&self) -> PathBuf {
        self.models_dir().join("registry.json")
    }

    /// Registry lock file.
    #[must_use]
    pub fn registry_lock_file(&self) -> PathBuf {
        self.models_dir().join(".registry.lock")
    }

    /// Tokenizer directory (`tokenizers/`).
    #[must_use]
    pub fn tokenizers_dir(&self) -> PathBuf {
        self.home.join("tokenizers")
    }

    /// LoRA adapter directory (`adapters/`).
    #[must_use]
    pub fn adapters_dir(&self) -> PathBuf {
        self.home.join("adapters")
    }

    /// Cache directory (`cache/`).
    #[must_use]
    pub fn cache_dir(&self) -> PathBuf {
        self.home.join("cache")
    }

    /// Runtime state directory (`cache/runtime/`).
    #[must_use]
    pub fn runtime_dir(&self) -> PathBuf {
        self.cache_dir().join("runtime")
    }

    /// Log directory (`logs/`).
    #[must_use]
    pub fn logs_dir(&self) -> PathBuf {
        self.home.join("logs")
    }

    /// Create the standard directory layout with owner-only permissions on Unix.
    pub fn ensure_layout(&self) -> StoreResult<()> {
        for dir in [
            self.home.clone(),
            self.models_dir(),
            self.tokenizers_dir(),
            self.adapters_dir(),
            self.cache_dir(),
            self.runtime_dir(),
            self.logs_dir(),
        ] {
            std::fs::create_dir_all(&dir)?;
            restrict_dir_permissions(&dir);
        }
        Ok(())
    }
}

/// Best-effort owner-only (`0700`) permissions for directories on Unix.
pub fn restrict_dir_permissions(path: &std::path::Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700));
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

/// Best-effort owner-only (`0600`) permissions for files on Unix.
pub fn restrict_file_permissions(path: &std::path::Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_matches_expected_paths() {
        let paths = StorePaths::from_home("/tmp/bitos-home");
        assert_eq!(paths.home(), std::path::Path::new("/tmp/bitos-home"));
        assert_eq!(
            paths.config_file(),
            PathBuf::from("/tmp/bitos-home/config.toml")
        );
        assert_eq!(
            paths.registry_file(),
            PathBuf::from("/tmp/bitos-home/models/registry.json")
        );
        assert_eq!(
            paths.runtime_dir(),
            PathBuf::from("/tmp/bitos-home/cache/runtime")
        );
    }

    #[test]
    fn ensure_layout_creates_directories() {
        let dir =
            std::env::temp_dir().join(format!("bitos_ai_store_paths_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let paths = StorePaths::from_home(&dir);
        paths.ensure_layout().unwrap();
        assert!(paths.models_dir().is_dir());
        assert!(paths.tokenizers_dir().is_dir());
        assert!(paths.runtime_dir().is_dir());
        assert!(paths.logs_dir().is_dir());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
