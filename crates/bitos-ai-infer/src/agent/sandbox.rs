//! Capability-based filesystem/process/network sandbox for agent tools (T-11.3).
//!
//! [`SandboxPolicy`] is deny-by-default: every capability must be granted
//! explicitly, paths are resolved and normalized without escaping the
//! workspace roots, and symlink escapes are rejected by canonicalizing the
//! nearest existing ancestor before verifying root containment.

use std::ffi::{OsStr, OsString};
use std::path::{Component, Path, PathBuf};

use crate::error::{InferError, InferResult};

const DEFAULT_MAX_FILE_BYTES: usize = 1_048_576;
const DEFAULT_MAX_OUTPUT_BYTES: usize = 65_536;
const DEFAULT_MAX_COMMAND_ARGS: usize = 16;
const TRUNCATION_MARKER: &str = "\n...[truncated]";

/// Coarse capability checked before running an agent tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ToolPermission {
    /// Read files inside the sandbox roots.
    FileRead,
    /// Write files inside the sandbox roots.
    FileWrite,
    /// Spawn an allowed shell/process command.
    Shell,
    /// Contact an allowed network host.
    Network,
    /// Access Nostr tools/events.
    Nostr,
    /// Run custom/third-party tools.
    Custom,
}

/// Declarative sandbox policy enforced by the agent runtime.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq)]
pub struct SandboxPolicy {
    /// Canonicalized (or lexically normalized) workspace root.
    pub workspace_root: PathBuf,
    /// Whether file reads are permitted.
    pub allow_file_read: bool,
    /// Whether file writes are permitted.
    pub allow_file_write: bool,
    /// Whether shell/process execution is permitted.
    pub allow_shell: bool,
    /// Whether outbound network access is permitted.
    pub allow_network: bool,
    /// Whether Nostr tools are permitted.
    pub allow_nostr: bool,
    /// Whether custom tools are permitted.
    pub allow_custom_tools: bool,
    /// Additional allowed roots beyond `workspace_root`.
    pub allowed_paths: Vec<PathBuf>,
    /// Allowed executable names for shell/process tools (empty = deny all commands).
    pub allowed_commands: Vec<String>,
    /// Allowed hostnames for network tools (empty = deny all hosts). Case-insensitive exact match.
    pub allowed_hosts: Vec<String>,
    /// Maximum file size in bytes accepted by file tools.
    pub max_file_bytes: usize,
    /// Maximum output payload in bytes emitted by tools.
    pub max_output_bytes: usize,
    /// Maximum argument count accepted for shell/process tools.
    pub max_command_args: usize,
}

impl Default for SandboxPolicy {
    fn default() -> Self {
        Self {
            workspace_root: PathBuf::from("."),
            allow_file_read: false,
            allow_file_write: false,
            allow_shell: false,
            allow_network: false,
            allow_nostr: false,
            allow_custom_tools: false,
            allowed_paths: Vec::new(),
            allowed_commands: Vec::new(),
            allowed_hosts: Vec::new(),
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            max_command_args: DEFAULT_MAX_COMMAND_ARGS,
        }
    }
}

impl SandboxPolicy {
    /// Create a deny-by-default sandbox rooted at `workspace_root`.
    ///
    /// Relative roots are resolved against the current working directory,
    /// lexically normalized, and canonicalized when the path exists.
    ///
    /// # Errors
    ///
    /// Returns [`InferError::Agent`] if the root is empty, whitespace-only,
    /// contains a NUL byte, cannot be resolved against the current directory,
    /// or cannot be canonicalized despite existing.
    pub fn new(workspace_root: impl Into<PathBuf>) -> InferResult<Self> {
        let raw = workspace_root.into();
        validate_root_path(&raw)?;

        let absolute = if raw.is_relative() {
            let cwd = std::env::current_dir().map_err(|error| {
                InferError::Agent(format!(
                    "failed to determine current directory for sandbox root: {error}"
                ))
            })?;
            cwd.join(&raw)
        } else {
            raw
        };

        let normalized = lexical_normalize(&absolute);
        let canonical = if normalized.exists() {
            std::fs::canonicalize(&normalized).map_err(|error| {
                InferError::Agent(format!(
                    "failed to canonicalize sandbox workspace root {}: {error}",
                    normalized.display()
                ))
            })?
        } else {
            normalized
        };

        Ok(Self {
            workspace_root: canonical,
            ..Self::default()
        })
    }

    /// Enable file read capability.
    #[must_use]
    pub fn allow_file_read(mut self) -> Self {
        self.allow_file_read = true;
        self
    }

    /// Enable file write capability.
    #[must_use]
    pub fn allow_file_write(mut self) -> Self {
        self.allow_file_write = true;
        self
    }

    /// Enable shell capability and set the executable allowlist.
    #[must_use]
    pub fn allow_shell(mut self, commands: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.allow_shell = true;
        self.allowed_commands = commands
            .into_iter()
            .map(Into::into)
            .filter(|command| !command.trim().is_empty())
            .collect();
        self
    }

    /// Enable network capability and set the host allowlist.
    #[must_use]
    pub fn allow_network(mut self, hosts: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.allow_network = true;
        self.allowed_hosts = hosts
            .into_iter()
            .map(Into::into)
            .filter(|host| !host.trim().is_empty())
            .collect();
        self
    }

    /// Enable Nostr capability.
    #[must_use]
    pub fn allow_nostr(mut self) -> Self {
        self.allow_nostr = true;
        self
    }

    /// Enable custom tool capability.
    #[must_use]
    pub fn allow_custom_tools(mut self) -> Self {
        self.allow_custom_tools = true;
        self
    }

    /// Add an additional allowed root.
    ///
    /// Relative paths are resolved against `workspace_root` for determinism.
    /// Empty, whitespace-only, and NUL-containing paths are ignored.
    #[must_use]
    pub fn add_allowed_path(mut self, path: impl Into<PathBuf>) -> Self {
        let raw = path.into();
        if is_invalid_path(&raw) {
            return self;
        }
        let joined = if raw.is_relative() {
            self.workspace_root.join(raw)
        } else {
            raw
        };
        let normalized = lexical_normalize(&joined);
        let canonical = std::fs::canonicalize(&normalized).unwrap_or(normalized);
        if !self.allowed_paths.contains(&canonical) {
            self.allowed_paths.push(canonical);
        }
        self
    }

    /// Check the coarse permission flag for `permission`.
    ///
    /// # Errors
    ///
    /// Returns [`InferError::Agent`] when the requested permission is disabled.
    pub fn authorize_tool(&self, permission: ToolPermission) -> InferResult<()> {
        let (allowed, label) = match permission {
            ToolPermission::FileRead => (self.allow_file_read, "file_read"),
            ToolPermission::FileWrite => (self.allow_file_write, "file_write"),
            ToolPermission::Shell => (self.allow_shell, "shell"),
            ToolPermission::Network => (self.allow_network, "network"),
            ToolPermission::Nostr => (self.allow_nostr, "nostr"),
            ToolPermission::Custom => (self.allow_custom_tools, "custom"),
        };
        if allowed {
            Ok(())
        } else {
            Err(InferError::Agent(format!(
                "sandbox denies tool permission: {label}"
            )))
        }
    }

    /// Resolve a user-supplied path and verify it stays within the sandbox roots.
    ///
    /// Relative paths are resolved against `workspace_root`, then `.`/`..`
    /// components are normalized lexically. This method does **not** check the
    /// read/write permission flags; use [`Self::check_read_path`] or
    /// [`Self::check_write_path`] for full authorization.
    ///
    /// Existing paths are canonicalized (and non-existing paths have their
    /// nearest existing ancestor canonicalized) so symlinks cannot escape the
    /// allowed roots.
    ///
    /// # Errors
    ///
    /// Returns [`InferError::Agent`] for empty/whitespace/NUL-containing paths
    /// or paths that resolve outside all allowed roots.
    pub fn resolve_path(&self, path: &str) -> InferResult<PathBuf> {
        if path.trim().is_empty() {
            return Err(InferError::Agent(
                "sandbox path must not be empty".to_string(),
            ));
        }
        if path.contains('\0') {
            return Err(InferError::Agent(
                "sandbox path must not contain NUL bytes".to_string(),
            ));
        }

        let input = Path::new(path);
        let joined = if input.is_absolute() {
            input.to_path_buf()
        } else {
            self.workspace_root.join(input)
        };
        let normalized = lexical_normalize(&joined);
        let effective = resolve_effective_path(&normalized);

        let within_root = self.all_roots().iter().any(|root| {
            let effective_root = resolve_effective_path(root);
            effective.starts_with(&effective_root)
        });
        if within_root {
            Ok(normalized)
        } else {
            Err(InferError::Agent(format!(
                "path escapes sandbox roots: {path}"
            )))
        }
    }

    /// Authorize a file read and resolve `path` inside the sandbox roots.
    ///
    /// # Errors
    ///
    /// Returns [`InferError::Agent`] if file reads are disabled or the path
    /// escapes the sandbox roots.
    pub fn check_read_path(&self, path: &str) -> InferResult<PathBuf> {
        self.authorize_tool(ToolPermission::FileRead)?;
        self.resolve_path(path)
    }

    /// Authorize a file write and resolve `path` inside the sandbox roots.
    ///
    /// # Errors
    ///
    /// Returns [`InferError::Agent`] if file writes are disabled or the path
    /// escapes the sandbox roots.
    pub fn check_write_path(&self, path: &str) -> InferResult<PathBuf> {
        self.authorize_tool(ToolPermission::FileWrite)?;
        self.resolve_path(path)
    }

    /// Authorize and validate a shell/process invocation.
    ///
    /// The program must be non-empty and must match an entry in
    /// `allowed_commands` exactly or by basename (so allowing `echo` also
    /// allows `/bin/echo`). An empty allowlist denies all commands.
    ///
    /// # Errors
    ///
    /// Returns [`InferError::Agent`] if shell access is disabled, the command
    /// is not allowlisted, NUL bytes are present, or `args` exceeds
    /// `max_command_args`.
    pub fn check_command(&self, program: &str, args: &[String]) -> InferResult<()> {
        self.authorize_tool(ToolPermission::Shell)?;
        if program.trim().is_empty() {
            return Err(InferError::Agent(
                "command program must not be empty".to_string(),
            ));
        }
        if program.contains('\0') || args.iter().any(|arg| arg.contains('\0')) {
            return Err(InferError::Agent(
                "command program and arguments must not contain NUL bytes".to_string(),
            ));
        }
        if args.len() > self.max_command_args {
            return Err(InferError::Agent(format!(
                "command has {} arguments, exceeding limit {}",
                args.len(),
                self.max_command_args
            )));
        }

        let program_basename = Path::new(program).file_name().and_then(OsStr::to_str);
        let allowed = self.allowed_commands.iter().any(|entry| {
            let entry = entry.trim();
            !entry.is_empty() && (program == entry || program_basename == Some(entry))
        });
        if allowed {
            Ok(())
        } else {
            Err(InferError::Agent(format!(
                "command is not allowed by sandbox: {program}"
            )))
        }
    }

    /// Authorize a network host against the sandbox host allowlist.
    ///
    /// Hosts are compared case-insensitively with exact matches; the special
    /// entry `*` allows any non-empty host. An empty allowlist denies all hosts.
    ///
    /// # Errors
    ///
    /// Returns [`InferError::Agent`] if network access is disabled, the host is
    /// empty/invalid, or the host is not allowlisted.
    pub fn check_host(&self, host: &str) -> InferResult<()> {
        self.authorize_tool(ToolPermission::Network)?;
        let host = host.trim();
        if host.is_empty() {
            return Err(InferError::Agent(
                "network host must not be empty".to_string(),
            ));
        }
        if host.contains('\0') {
            return Err(InferError::Agent(
                "network host must not contain NUL bytes".to_string(),
            ));
        }

        let allowed = self.allowed_hosts.iter().any(|entry| {
            let entry = entry.trim();
            entry == "*" || (!entry.is_empty() && host.eq_ignore_ascii_case(entry))
        });
        if allowed {
            Ok(())
        } else {
            Err(InferError::Agent(format!(
                "host is not allowed by sandbox: {host}"
            )))
        }
    }

    /// Ensure a file size does not exceed `max_file_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`InferError::Agent`] if `size > max_file_bytes`.
    pub fn check_file_size(&self, size: usize) -> InferResult<()> {
        if size > self.max_file_bytes {
            Err(InferError::Agent(format!(
                "file size {size} bytes exceeds limit {} bytes",
                self.max_file_bytes
            )))
        } else {
            Ok(())
        }
    }

    /// Clip `output` to at most `max_output_bytes` bytes on a valid UTF-8
    /// boundary, appending `\n...[truncated]` when truncation occurs.
    ///
    /// Returns an empty string when `max_output_bytes == 0`.
    #[must_use]
    pub fn clip_output(&self, output: &str) -> String {
        if self.max_output_bytes == 0 {
            return String::new();
        }
        if output.len() <= self.max_output_bytes {
            return output.to_string();
        }

        let mut end = self.max_output_bytes;
        while end > 0 && !output.is_char_boundary(end) {
            end -= 1;
        }

        let mut clipped = String::with_capacity(end + TRUNCATION_MARKER.len());
        clipped.push_str(&output[..end]);
        clipped.push_str(TRUNCATION_MARKER);
        clipped
    }

    fn all_roots(&self) -> Vec<PathBuf> {
        let mut roots = Vec::with_capacity(1 + self.allowed_paths.len());
        roots.push(self.workspace_root.clone());
        roots.extend(self.allowed_paths.iter().cloned());
        roots
    }
}

fn sandbox_err(message: &str) -> InferError {
    InferError::Agent(message.to_string())
}

fn os_contains_nul(value: &OsStr) -> bool {
    value.as_encoded_bytes().contains(&0)
}

fn is_invalid_path(path: &Path) -> bool {
    path.as_os_str().is_empty()
        || path.to_string_lossy().trim().is_empty()
        || os_contains_nul(path.as_os_str())
}

fn validate_root_path(path: &Path) -> InferResult<()> {
    if is_invalid_path(path) {
        return Err(sandbox_err(
            "sandbox workspace root must be non-empty and must not contain NUL bytes",
        ));
    }
    Ok(())
}

/// Lexically normalize `.` and `..` without touching the filesystem.
///
/// Paths handled here are absolute; `..` at the root component is clamped to
/// the root so normalization is total.
fn lexical_normalize(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
            Component::RootDir => normalized.push(Component::RootDir.as_os_str()),
            Component::CurDir => {}
            Component::Normal(part) => normalized.push(part),
            Component::ParentDir => match normalized.components().next_back() {
                Some(Component::Normal(_)) => {
                    normalized.pop();
                }
                Some(Component::ParentDir) => normalized.push(Component::ParentDir.as_os_str()),
                Some(Component::RootDir | Component::Prefix(_)) | None => {}
                Some(Component::CurDir) => {
                    normalized.pop();
                    normalized.push(Component::ParentDir.as_os_str());
                }
            },
        }
    }
    normalized
}

/// Canonicalize the nearest existing ancestor and re-append the remaining
/// suffix. Falls back to `path` when no ancestor can be canonicalized.
fn resolve_effective_path(path: &Path) -> PathBuf {
    if let Ok(canonical) = std::fs::canonicalize(path) {
        return canonical;
    }

    let mut suffix: Vec<OsString> = Vec::new();
    let mut cursor = path.to_path_buf();
    while let Some(parent) = cursor.parent() {
        if let Some(name) = cursor.file_name() {
            suffix.push(name.to_os_string());
        }
        cursor = parent.to_path_buf();
        if let Ok(canonical_parent) = std::fs::canonicalize(&cursor) {
            let mut resolved = canonical_parent;
            for part in suffix.iter().rev() {
                resolved.push(part);
            }
            return resolved;
        }
    }
    path.to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TestDir {
        path: PathBuf,
    }

    impl TestDir {
        fn new(label: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |duration| duration.as_nanos());
            let path = std::env::temp_dir().join(format!(
                "bitos-infer-sandbox-{label}-{}-{nanos}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).expect("create test temp dir");
            Self { path }
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn default_policy_is_deny_by_default() {
        let policy = SandboxPolicy::default();
        assert_eq!(policy.workspace_root, PathBuf::from("."));
        assert!(!policy.allow_file_read);
        assert!(!policy.allow_file_write);
        assert!(!policy.allow_shell);
        assert!(!policy.allow_network);
        assert!(!policy.allow_nostr);
        assert!(!policy.allow_custom_tools);
        assert_eq!(policy.allowed_paths, Vec::<PathBuf>::new());
        assert_eq!(policy.allowed_commands, Vec::<String>::new());
        assert_eq!(policy.allowed_hosts, Vec::<String>::new());
        assert_eq!(policy.max_file_bytes, 1_048_576);
        assert_eq!(policy.max_output_bytes, 65_536);
        assert_eq!(policy.max_command_args, 16);
    }

    #[test]
    fn new_rejects_invalid_roots() {
        assert!(SandboxPolicy::new("").is_err());
        assert!(SandboxPolicy::new("   ").is_err());
        assert!(SandboxPolicy::new("bad\0path").is_err());
    }

    #[test]
    fn new_canonicalizes_existing_root() {
        let dir = TestDir::new("new");
        let policy = SandboxPolicy::new(&dir.path).expect("sandbox policy");
        let canonical = std::fs::canonicalize(&dir.path).expect("canonical temp dir");
        assert!(policy.workspace_root.is_absolute());
        assert_eq!(policy.workspace_root, canonical);
        assert!(!policy.allow_file_read);
        assert!(!policy.allow_file_write);
        assert!(!policy.allow_shell);
        assert!(!policy.allow_network);
        assert!(!policy.allow_nostr);
        assert!(!policy.allow_custom_tools);

        let relative = SandboxPolicy::new(".").expect("relative root policy");
        assert!(relative.workspace_root.is_absolute());
    }

    #[test]
    fn builders_enable_permissions_and_allowlists() {
        let dir = TestDir::new("builders");
        let policy = SandboxPolicy::new(&dir.path)
            .expect("sandbox policy")
            .allow_file_read()
            .allow_file_write()
            .allow_shell(["echo", "ls"])
            .allow_network(["example.com"])
            .allow_nostr()
            .allow_custom_tools();
        assert!(policy.allow_file_read);
        assert!(policy.allow_file_write);
        assert!(policy.allow_shell);
        assert!(policy.allow_network);
        assert!(policy.allow_nostr);
        assert!(policy.allow_custom_tools);
        assert_eq!(policy.allowed_commands, vec!["echo", "ls"]);
        assert_eq!(policy.allowed_hosts, vec!["example.com"]);
    }

    #[test]
    fn authorize_tool_matches_permission_flags() {
        let base = SandboxPolicy::default();
        let all = [
            ToolPermission::FileRead,
            ToolPermission::FileWrite,
            ToolPermission::Shell,
            ToolPermission::Network,
            ToolPermission::Nostr,
            ToolPermission::Custom,
        ];
        for permission in all {
            assert!(base.authorize_tool(permission).is_err());
        }

        let policies = [
            (
                SandboxPolicy::default().allow_file_read(),
                ToolPermission::FileRead,
            ),
            (
                SandboxPolicy::default().allow_file_write(),
                ToolPermission::FileWrite,
            ),
            (
                SandboxPolicy::default().allow_shell(Vec::<String>::new()),
                ToolPermission::Shell,
            ),
            (
                SandboxPolicy::default().allow_network(Vec::<String>::new()),
                ToolPermission::Network,
            ),
            (
                SandboxPolicy::default().allow_nostr(),
                ToolPermission::Nostr,
            ),
            (
                SandboxPolicy::default().allow_custom_tools(),
                ToolPermission::Custom,
            ),
        ];
        for (policy, allowed) in &policies {
            for permission in all {
                let result = policy.authorize_tool(permission);
                if permission == *allowed {
                    assert!(result.is_ok());
                } else {
                    assert!(result.is_err());
                }
            }
        }
    }

    #[test]
    fn resolve_path_normalizes_within_workspace() {
        let dir = TestDir::new("resolve-ok");
        let policy = SandboxPolicy::new(&dir.path).expect("sandbox policy");
        let root = policy.workspace_root.clone();

        assert_eq!(
            policy.resolve_path("file.txt").expect("resolve"),
            root.join("file.txt")
        );
        assert_eq!(
            policy.resolve_path("nested/dir/file.txt").expect("resolve"),
            root.join("nested/dir/file.txt")
        );
        assert_eq!(
            policy.resolve_path("./a/../b.txt").expect("resolve"),
            root.join("b.txt")
        );
        assert_eq!(policy.resolve_path(".").expect("resolve"), root);

        let absolute = root.join("abs.txt");
        let absolute_str = absolute.to_str().expect("utf8 path");
        assert_eq!(
            policy.resolve_path(absolute_str).expect("resolve"),
            absolute
        );
    }

    #[test]
    fn resolve_path_rejects_escapes_and_invalid_inputs() {
        let dir = TestDir::new("resolve-reject");
        let policy = SandboxPolicy::new(&dir.path).expect("sandbox policy");

        assert!(policy.resolve_path("").is_err());
        assert!(policy.resolve_path("   ").is_err());
        assert!(policy.resolve_path("bad\0name").is_err());
        assert!(policy.resolve_path("..").is_err());
        assert!(policy.resolve_path("../outside.txt").is_err());
        assert!(policy.resolve_path("a/../../outside.txt").is_err());
        assert!(policy.resolve_path("/etc/passwd").is_err());
        assert!(policy.resolve_path("/").is_err());
    }

    #[test]
    fn resolve_path_honors_allowed_paths() {
        let dir = TestDir::new("allowed-main");
        let extra = TestDir::new("allowed-extra");
        let policy = SandboxPolicy::new(&dir.path)
            .expect("sandbox policy")
            .add_allowed_path(&extra.path);

        let target = extra.path.join("data.txt");
        let target_str = target.to_str().expect("utf8 path");
        assert_eq!(policy.resolve_path(target_str).expect("resolve"), target);
        assert!(policy.resolve_path("../escape").is_err());

        let relative_allowed = SandboxPolicy::new(&dir.path)
            .expect("sandbox policy")
            .add_allowed_path("sub");
        let expected = relative_allowed.workspace_root.join("sub");
        assert_eq!(relative_allowed.allowed_paths, vec![expected]);
    }

    #[cfg(unix)]
    #[test]
    fn resolve_path_rejects_symlink_escapes() {
        use std::os::unix::fs::symlink;

        let dir = TestDir::new("symlink-root");
        let outside = TestDir::new("symlink-outside");
        std::fs::write(outside.path.join("secret.txt"), "secret").expect("write secret");
        symlink(&outside.path, dir.path.join("escape")).expect("dir symlink");
        symlink(
            outside.path.join("secret.txt"),
            dir.path.join("secret-link"),
        )
        .expect("file symlink");

        let policy = SandboxPolicy::new(&dir.path).expect("sandbox policy");
        assert!(policy.resolve_path("escape/secret.txt").is_err());
        assert!(policy.resolve_path("escape/new-file.txt").is_err());
        assert!(policy.resolve_path("secret-link").is_err());

        let inside = dir.path.join("real.txt");
        std::fs::write(&inside, "ok").expect("write inside");
        symlink(&inside, dir.path.join("alias.txt")).expect("inside symlink");
        assert!(policy.resolve_path("alias.txt").is_ok());
    }

    #[test]
    fn read_and_write_paths_require_permission_flags() {
        let dir = TestDir::new("rw");
        let base = SandboxPolicy::new(&dir.path).expect("sandbox policy");
        let file = base.workspace_root.join("file.txt");

        assert!(base.check_read_path("file.txt").is_err());
        assert!(base.check_write_path("file.txt").is_err());

        let read_only = base.clone().allow_file_read();
        assert_eq!(read_only.check_read_path("file.txt").expect("read"), file);
        assert!(read_only.check_write_path("file.txt").is_err());

        let write_only = base.clone().allow_file_write();
        assert!(write_only.check_read_path("file.txt").is_err());
        assert_eq!(
            write_only.check_write_path("file.txt").expect("write"),
            file
        );

        let both = base.allow_file_read().allow_file_write();
        assert!(both.check_read_path("../outside").is_err());
        assert!(both.check_write_path("../outside").is_err());
    }

    #[test]
    fn check_command_enforces_policy() {
        let dir = TestDir::new("command");
        let base = SandboxPolicy::new(&dir.path).expect("sandbox policy");
        let empty_args: [String; 0] = [];
        assert!(base.check_command("echo", &empty_args).is_err());

        let denied = base.clone().allow_shell(Vec::<String>::new());
        assert!(denied.check_command("echo", &empty_args).is_err());

        let policy = base.allow_shell(["echo", "ls"]);
        assert!(policy.check_command("echo", &["hello".to_string()]).is_ok());
        assert!(
            policy
                .check_command("/bin/echo", &["hello".to_string()])
                .is_ok()
        );
        assert!(policy.check_command("ls", &empty_args).is_ok());
        assert!(policy.check_command("rm", &empty_args).is_err());
        assert!(policy.check_command("", &empty_args).is_err());
        assert!(policy.check_command("   ", &empty_args).is_err());
        assert!(policy.check_command("echo\0", &empty_args).is_err());
        assert!(
            policy
                .check_command("echo", &["bad\0arg".to_string()])
                .is_err()
        );
        assert!(policy.check_command("echo", &[String::new()]).is_ok());

        let too_many: Vec<String> = (0..17).map(|index| index.to_string()).collect();
        assert!(policy.check_command("echo", &too_many).is_err());

        let mut tight = policy;
        tight.max_command_args = 1;
        assert!(tight.check_command("echo", &["one".to_string()]).is_ok());
        assert!(
            tight
                .check_command("echo", &["one".to_string(), "two".to_string()])
                .is_err()
        );
    }

    #[test]
    fn check_host_enforces_policy() {
        let base = SandboxPolicy::default();
        assert!(base.check_host("example.com").is_err());

        let denied = base.clone().allow_network(Vec::<String>::new());
        assert!(denied.check_host("example.com").is_err());

        let policy = base.allow_network(["Example.com"]);
        assert!(policy.check_host("example.com").is_ok());
        assert!(policy.check_host("EXAMPLE.COM").is_ok());
        assert!(policy.check_host("other.example.com").is_err());
        assert!(policy.check_host("").is_err());
        assert!(policy.check_host("   ").is_err());

        let wildcard = SandboxPolicy::default().allow_network(["*"]);
        assert!(wildcard.check_host("anything.example").is_ok());
        assert!(wildcard.check_host("").is_err());
    }

    #[test]
    fn check_file_size_enforces_limit() {
        let policy = SandboxPolicy {
            max_file_bytes: 8,
            ..SandboxPolicy::default()
        };
        assert!(policy.check_file_size(0).is_ok());
        assert!(policy.check_file_size(8).is_ok());
        assert!(policy.check_file_size(9).is_err());
    }

    #[test]
    fn clip_output_truncates_on_utf8_boundaries() {
        let mut policy = SandboxPolicy {
            max_output_bytes: 10,
            ..SandboxPolicy::default()
        };
        assert_eq!(policy.clip_output("short"), "short");
        assert_eq!(policy.clip_output("0123456789"), "0123456789");
        assert_eq!(
            policy.clip_output("0123456789abcdef"),
            "0123456789\n...[truncated]"
        );

        policy.max_output_bytes = 2;
        assert_eq!(policy.clip_output("éx"), "é\n...[truncated]");

        policy.max_output_bytes = 1;
        let clipped = policy.clip_output("é");
        assert_eq!(clipped, "\n...[truncated]");
        assert!(std::str::from_utf8(clipped.as_bytes()).is_ok());

        policy.max_output_bytes = 0;
        assert_eq!(policy.clip_output("anything"), "");
    }
}
