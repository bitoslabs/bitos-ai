//! Built-in sandboxed tools for the AI agent runtime (T-11.3).
//!
//! Provides three [`AgentTool`] implementations:
//! - [`FileTool`]: sandboxed file read/write/append/list/exists/delete operations.
//! - [`ShellTool`]: sandboxed direct program execution without shell interpolation.
//! - [`WebTool`]: sandboxed plain-HTTP GET fetches.
//!
//! Every operation delegates permission and path/policy checks to [`SandboxPolicy`].

use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::process::{Command, Stdio};
use std::time::Duration;

use serde_json::Value;

use crate::agent::sandbox::{SandboxPolicy, ToolPermission};
use crate::agent::tools::{AgentTool, ToolRegistry};
use crate::error::{InferError, InferResult};
use crate::structured::{JsonSchema, ToolDefinition};

fn args_object(arguments: &Value) -> InferResult<&serde_json::Map<String, Value>> {
    arguments
        .as_object()
        .ok_or_else(|| InferError::Agent("tool arguments must be a JSON object".into()))
}

fn require_str<'a>(fields: &'a serde_json::Map<String, Value>, key: &str) -> InferResult<&'a str> {
    fields
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| InferError::Agent(format!("missing or non-string `{key}` argument")))
}

fn ensure_parent_dir(resolved: &std::path::Path, path: &str) -> InferResult<()> {
    if let Some(parent) = resolved.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| {
            InferError::Agent(format!(
                "failed to create parent directory for `{path}`: {err}"
            ))
        })?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// FileTool
// ---------------------------------------------------------------------------

/// Sandboxed file read/write/list/exists/delete tool (name `"file"`).
#[derive(Debug, Clone, Default)]
pub struct FileTool;

impl FileTool {
    /// Create a new [`FileTool`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    fn read(path: &str, sandbox: &SandboxPolicy) -> InferResult<String> {
        let resolved = sandbox.check_read_path(path)?;
        let content = fs::read_to_string(&resolved)
            .map_err(|err| InferError::Agent(format!("failed to read `{path}`: {err}")))?;
        sandbox.check_file_size(content.len())?;
        Ok(sandbox.clip_output(&content))
    }

    fn write(path: &str, content: &str, sandbox: &SandboxPolicy) -> InferResult<String> {
        let resolved = sandbox.check_write_path(path)?;
        sandbox.check_file_size(content.len())?;
        ensure_parent_dir(&resolved, path)?;
        fs::write(&resolved, content.as_bytes())
            .map_err(|err| InferError::Agent(format!("failed to write `{path}`: {err}")))?;
        let len = content.len();
        let display = resolved.display();
        Ok(format!("wrote {len} bytes to {display}"))
    }

    fn append(path: &str, content: &str, sandbox: &SandboxPolicy) -> InferResult<String> {
        let resolved = sandbox.check_write_path(path)?;
        let existing = match fs::metadata(&resolved) {
            Ok(meta) => usize::try_from(meta.len())
                .map_err(|_| InferError::Agent(format!("file `{path}` is too large")))?,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => 0,
            Err(err) => {
                return Err(InferError::Agent(format!(
                    "failed to inspect `{path}`: {err}"
                )));
            }
        };
        let new_size = existing
            .checked_add(content.len())
            .ok_or_else(|| InferError::Agent(format!("file `{path}` size overflow")))?;
        sandbox.check_file_size(new_size)?;
        ensure_parent_dir(&resolved, path)?;
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&resolved)
            .map_err(|err| InferError::Agent(format!("failed to open `{path}`: {err}")))?;
        file.write_all(content.as_bytes())
            .map_err(|err| InferError::Agent(format!("failed to append to `{path}`: {err}")))?;
        let len = content.len();
        let display = resolved.display();
        Ok(format!("appended {len} bytes to {display}"))
    }

    fn list(path: &str, sandbox: &SandboxPolicy) -> InferResult<String> {
        let resolved = sandbox.check_read_path(path)?;
        let entries = fs::read_dir(&resolved)
            .map_err(|err| InferError::Agent(format!("failed to list `{path}`: {err}")))?;
        let mut names = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|err| {
                InferError::Agent(format!("failed to read directory entry in `{path}`: {err}"))
            })?;
            let mut name = entry.file_name().to_string_lossy().into_owned();
            let file_type = entry.file_type().map_err(|err| {
                InferError::Agent(format!("failed to inspect directory entry `{name}`: {err}"))
            })?;
            if file_type.is_dir() {
                name.push('/');
            }
            names.push(name);
        }
        names.sort();
        Ok(sandbox.clip_output(&names.join("\n")))
    }

    fn exists(path: &str, sandbox: &SandboxPolicy) -> InferResult<String> {
        let resolved = sandbox.check_read_path(path)?;
        Ok(if resolved.exists() {
            "true".to_owned()
        } else {
            "false".to_owned()
        })
    }

    fn delete(path: &str, sandbox: &SandboxPolicy) -> InferResult<String> {
        let resolved = sandbox.check_write_path(path)?;
        fs::remove_file(&resolved)
            .map_err(|err| InferError::Agent(format!("failed to delete `{path}`: {err}")))?;
        let display = resolved.display();
        Ok(format!("deleted {display}"))
    }
}

impl AgentTool for FileTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "file".into(),
            description:
                "Read, write, append, list, check existence of, or delete files inside the sandbox."
                    .into(),
            parameters: JsonSchema::Object {
                properties: vec![
                    (
                        "action".into(),
                        JsonSchema::string_enum([
                            "read", "write", "append", "list", "exists", "delete",
                        ]),
                    ),
                    ("path".into(), JsonSchema::string()),
                    ("content".into(), JsonSchema::string()),
                ],
                required: vec!["action".into(), "path".into()],
            },
        }
    }

    fn permission(&self, arguments: &Value) -> ToolPermission {
        match arguments.get("action").and_then(Value::as_str) {
            Some("read" | "list" | "exists") => ToolPermission::FileRead,
            _ => ToolPermission::FileWrite,
        }
    }

    fn execute(&self, arguments: &Value, sandbox: &SandboxPolicy) -> InferResult<String> {
        let fields = args_object(arguments)?;
        let action = require_str(fields, "action")?;
        let path = require_str(fields, "path")?;
        match action {
            "read" => Self::read(path, sandbox),
            "write" => {
                let content = require_str(fields, "content")?;
                Self::write(path, content, sandbox)
            }
            "append" => {
                let content = require_str(fields, "content")?;
                Self::append(path, content, sandbox)
            }
            "list" => Self::list(path, sandbox),
            "exists" => Self::exists(path, sandbox),
            "delete" => Self::delete(path, sandbox),
            other => Err(InferError::Agent(format!("unknown file action `{other}`"))),
        }
    }
}

// ---------------------------------------------------------------------------
// ShellTool
// ---------------------------------------------------------------------------

/// Sandboxed non-shell program execution tool (name `"shell"`).
///
/// Executes `Command::new(program).args(args)` directly (no shell interpolation /
/// metacharacter parsing).
#[derive(Debug, Clone, Default)]
pub struct ShellTool;

impl ShellTool {
    /// Create a new [`ShellTool`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

fn parse_shell_args(value: Option<&Value>) -> InferResult<Vec<String>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let Some(items) = value.as_array() else {
        return Err(InferError::Agent(
            "`args` must be an array of strings".into(),
        ));
    };
    items
        .iter()
        .enumerate()
        .map(|(index, item)| {
            item.as_str()
                .map(ToOwned::to_owned)
                .ok_or_else(|| InferError::Agent(format!("`args[{index}]` must be a string")))
        })
        .collect()
}

impl AgentTool for ShellTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "shell".into(),
            description: "Execute an allowlisted program with arguments directly, without shell interpolation or metacharacter parsing.".into(),
            parameters: JsonSchema::Object {
                properties: vec![
                    ("program".into(), JsonSchema::string()),
                    (
                        "args".into(),
                        JsonSchema::Array {
                            items: Box::new(JsonSchema::string()),
                        },
                    ),
                ],
                required: vec!["program".into()],
            },
        }
    }

    fn permission(&self, _arguments: &Value) -> ToolPermission {
        ToolPermission::Shell
    }

    fn execute(&self, arguments: &Value, sandbox: &SandboxPolicy) -> InferResult<String> {
        let fields = args_object(arguments)?;
        let program = require_str(fields, "program")?;
        let args = parse_shell_args(fields.get("args"))?;
        sandbox.check_command(program, &args)?;

        let output = Command::new(program)
            .args(&args)
            .stdin(Stdio::null())
            .output()
            .map_err(|err| InferError::Agent(format!("failed to execute `{program}`: {err}")))?;

        if !output.status.success() {
            let status = output.status.code().map_or_else(
                || "terminated by signal".to_owned(),
                |code| format!("exit code {code}"),
            );
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stderr = sandbox.clip_output(stderr.trim());
            return Err(InferError::Agent(format!(
                "command `{program}` failed ({status}): {stderr}"
            )));
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        Ok(sandbox.clip_output(stdout.trim()))
    }
}

// ---------------------------------------------------------------------------
// WebTool
// ---------------------------------------------------------------------------

/// Sandboxed HTTP GET fetch tool (name `"web"`).
#[derive(Debug, Clone, Default)]
pub struct WebTool;

impl WebTool {
    /// Create a new [`WebTool`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

struct HttpTarget {
    host: String,
    port: u16,
    authority: String,
    path: String,
}

fn parse_http_url(url: &str) -> InferResult<HttpTarget> {
    let url = url.trim();
    if url.is_empty() {
        return Err(InferError::Agent("`url` must not be empty".into()));
    }
    if url.chars().any(char::is_control) {
        return Err(InferError::Agent(
            "`url` must not contain control characters".into(),
        ));
    }
    if url
        .get(..8)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https://"))
    {
        return Err(InferError::Agent(format!(
            "HTTPS is not supported by the web tool; use an http:// URL: `{url}`"
        )));
    }
    let Some(rest) = url.strip_prefix("http://") else {
        return Err(InferError::Agent(format!(
            "invalid URL `{url}`: only http:// URLs are supported"
        )));
    };

    let (authority, path) = match rest.find(['/', '?', '#']) {
        Some(index) => {
            let tail = &rest[index..];
            let path = if tail.starts_with('/') {
                tail.to_owned()
            } else {
                format!("/{tail}")
            };
            (&rest[..index], path)
        }
        None => (rest, "/".to_owned()),
    };

    if authority.is_empty() {
        return Err(InferError::Agent(format!("URL `{url}` is missing a host")));
    }
    if authority.contains('@') {
        return Err(InferError::Agent(format!(
            "URL `{url}` must not contain userinfo (`@`)"
        )));
    }
    if authority.chars().any(char::is_whitespace) {
        return Err(InferError::Agent(format!(
            "URL `{url}` contains whitespace in its host"
        )));
    }

    let (host, port) = if let Some((host_part, port_part)) = authority.rsplit_once(':') {
        if host_part.is_empty() {
            return Err(InferError::Agent(format!("URL `{url}` is missing a host")));
        }
        let port = port_part
            .parse::<u16>()
            .map_err(|_| InferError::Agent(format!("invalid port `{port_part}` in URL `{url}`")))?;
        (host_part, port)
    } else {
        (authority, 80u16)
    };
    if host.is_empty() {
        return Err(InferError::Agent(format!("URL `{url}` is missing a host")));
    }

    Ok(HttpTarget {
        host: host.to_owned(),
        port,
        authority: authority.to_owned(),
        path,
    })
}

impl AgentTool for WebTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "web".into(),
            description: "Fetch a plain HTTP (http://) URL with an allowlisted host via GET and return the response body.".into(),
            parameters: JsonSchema::Object {
                properties: vec![
                    ("url".into(), JsonSchema::string()),
                    ("method".into(), JsonSchema::string_enum(["GET"])),
                ],
                required: vec!["url".into()],
            },
        }
    }

    fn permission(&self, _arguments: &Value) -> ToolPermission {
        ToolPermission::Network
    }

    fn execute(&self, arguments: &Value, sandbox: &SandboxPolicy) -> InferResult<String> {
        let fields = args_object(arguments)?;
        let url = require_str(fields, "url")?;
        if let Some(method_value) = fields.get("method") {
            let method = method_value
                .as_str()
                .ok_or_else(|| InferError::Agent("`method` must be a string".into()))?;
            if method != "GET" {
                return Err(InferError::Agent(format!(
                    "unsupported HTTP method `{method}`: only GET is allowed"
                )));
            }
        }

        let target = parse_http_url(url)?;
        sandbox.check_host(&target.host)?;
        let host = target.host.as_str();
        let port = target.port;
        let authority = target.authority.as_str();

        let mut stream = TcpStream::connect((host, port)).map_err(|err| {
            InferError::Agent(format!("failed to connect to {host}:{port}: {err}"))
        })?;
        let timeout = Duration::from_secs(5);
        stream
            .set_read_timeout(Some(timeout))
            .map_err(|err| InferError::Agent(format!("failed to set read timeout: {err}")))?;
        stream
            .set_write_timeout(Some(timeout))
            .map_err(|err| InferError::Agent(format!("failed to set write timeout: {err}")))?;

        let path = target.path.as_str();
        let request = format!(
            "GET {path} HTTP/1.1\r\nHost: {authority}\r\nAccept: */*\r\nConnection: close\r\n\r\n"
        );
        stream
            .write_all(request.as_bytes())
            .map_err(|err| InferError::Agent(format!("failed to send HTTP request: {err}")))?;

        let limit = u64::try_from(sandbox.max_output_bytes)
            .unwrap_or(u64::MAX)
            .saturating_add(8192);
        let mut raw = Vec::new();
        let mut reader = stream.take(limit);
        reader.read_to_end(&mut raw).map_err(|err| {
            InferError::Agent(format!(
                "failed to read HTTP response from {host}:{port}: {err}"
            ))
        })?;

        let response = String::from_utf8_lossy(&raw);
        let (head, body) = response
            .split_once("\r\n\r\n")
            .or_else(|| response.split_once("\n\n"))
            .ok_or_else(|| {
                InferError::Agent(format!(
                    "malformed HTTP response from {host}:{port}: missing header terminator"
                ))
            })?;

        let status_line = head.lines().next().map_or("", str::trim);
        let mut parts = status_line.split_whitespace();
        let _version = parts
            .next()
            .ok_or_else(|| InferError::Agent("malformed HTTP status line".into()))?;
        let code_text = parts.next().ok_or_else(|| {
            InferError::Agent(format!("malformed HTTP status line `{status_line}`"))
        })?;
        let code = code_text
            .parse::<u16>()
            .map_err(|_| InferError::Agent(format!("invalid HTTP status code `{code_text}`")))?;
        if !(200..300).contains(&code) {
            return Err(InferError::Agent(format!(
                "HTTP request failed: {status_line}"
            )));
        }

        Ok(sandbox.clip_output(body))
    }
}

/// Register [`FileTool`], [`ShellTool`], and [`WebTool`] into a registry.
pub fn register_builtin_tools(registry: &mut ToolRegistry) -> InferResult<()> {
    registry.register(Box::new(FileTool::new()))?;
    registry.register(Box::new(ShellTool::new()))?;
    registry.register(Box::new(WebTool::new()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use serde_json::json;

    use super::*;

    struct Workspace {
        abs: PathBuf,
        rel: String,
    }

    impl Workspace {
        fn new(label: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let pid = std::process::id();
            let rel = format!("target/agent-builtin-tests/{label}-{pid}-{nanos}");
            let abs = std::env::current_dir().unwrap().join(&rel);
            fs::create_dir_all(&abs).unwrap();
            Self { abs, rel }
        }

        fn path(&self, name: &str) -> String {
            let rel = self.rel.as_str();
            format!("{rel}/{name}")
        }
    }

    impl Drop for Workspace {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.abs);
        }
    }

    #[test]
    fn register_builtin_tools_registers_tools() {
        let mut registry = ToolRegistry::new();
        register_builtin_tools(&mut registry).unwrap();
        assert!(registry.get("file").is_some());
        assert!(registry.get("shell").is_some());
        assert!(registry.get("web").is_some());
    }

    #[test]
    fn file_tool_schema_and_permission_classification() {
        let tool = FileTool::new();
        let def = tool.definition();
        assert_eq!(def.name, "file");
        assert!(matches!(def.parameters, JsonSchema::Object { .. }));
        assert!(matches!(
            tool.permission(&json!({"action": "read"})),
            ToolPermission::FileRead
        ));
        assert!(matches!(
            tool.permission(&json!({"action": "list"})),
            ToolPermission::FileRead
        ));
        assert!(matches!(
            tool.permission(&json!({"action": "exists"})),
            ToolPermission::FileRead
        ));
        assert!(matches!(
            tool.permission(&json!({"action": "write"})),
            ToolPermission::FileWrite
        ));
        assert!(matches!(
            tool.permission(&json!({"action": "append"})),
            ToolPermission::FileWrite
        ));
        assert!(matches!(
            tool.permission(&json!({"action": "delete"})),
            ToolPermission::FileWrite
        ));
        assert!(matches!(
            tool.permission(&json!({"action": "unknown"})),
            ToolPermission::FileWrite
        ));
    }

    #[test]
    fn file_tool_default_policy_denies_read_and_write() {
        let ws = Workspace::new("deny");
        let tool = FileTool::new();
        let policy = SandboxPolicy::default();
        let path = ws.path("denied.txt");
        assert!(
            tool.execute(
                &json!({"action": "write", "path": path, "content": "x"}),
                &policy
            )
            .is_err()
        );
        assert!(
            tool.execute(&json!({"action": "read", "path": path}), &policy)
                .is_err()
        );
        assert!(
            tool.execute(&json!({"action": "list", "path": ws.rel}), &policy)
                .is_err()
        );
        assert!(
            tool.execute(&json!({"action": "exists", "path": path}), &policy)
                .is_err()
        );
    }

    #[test]
    fn file_tool_read_permission_allows_reads_but_not_writes() {
        let ws = Workspace::new("read-only");
        let disk_path = ws.abs.join("existing.txt");
        fs::write(&disk_path, "existing").unwrap();
        let path = ws.path("existing.txt");
        let tool = FileTool::new();
        let policy = SandboxPolicy::default().allow_file_read();

        assert_eq!(
            tool.execute(&json!({"action": "read", "path": path}), &policy)
                .unwrap(),
            "existing"
        );
        assert_eq!(
            tool.execute(&json!({"action": "list", "path": ws.rel}), &policy)
                .unwrap(),
            "existing.txt"
        );
        assert_eq!(
            tool.execute(&json!({"action": "exists", "path": path}), &policy)
                .unwrap(),
            "true"
        );
        assert!(
            tool.execute(
                &json!({"action": "write", "path": path, "content": "new"}),
                &policy
            )
            .is_err()
        );
        assert!(
            tool.execute(
                &json!({"action": "append", "path": path, "content": "x"}),
                &policy
            )
            .is_err()
        );
        assert!(
            tool.execute(&json!({"action": "delete", "path": path}), &policy)
                .is_err()
        );
    }

    #[test]
    fn file_tool_write_append_read_list_exists_delete_roundtrip() {
        let ws = Workspace::new("roundtrip");
        let tool = FileTool::new();
        let policy = SandboxPolicy::default()
            .allow_file_read()
            .allow_file_write();
        let nested = ws.path("nested/a.txt");

        let written = tool
            .execute(
                &json!({"action": "write", "path": nested, "content": "hello"}),
                &policy,
            )
            .unwrap();
        assert!(written.contains("wrote 5 bytes"));
        assert_eq!(
            fs::read_to_string(ws.abs.join("nested/a.txt")).unwrap(),
            "hello"
        );
        assert_eq!(
            tool.execute(&json!({"action": "read", "path": nested}), &policy)
                .unwrap(),
            "hello"
        );

        let appended = tool
            .execute(
                &json!({"action": "append", "path": nested, "content": " world"}),
                &policy,
            )
            .unwrap();
        assert!(appended.contains("appended 6 bytes"));
        assert_eq!(
            fs::read_to_string(ws.abs.join("nested/a.txt")).unwrap(),
            "hello world"
        );

        let b_path = ws.path("nested/b.txt");
        tool.execute(
            &json!({"action": "write", "path": b_path, "content": "b"}),
            &policy,
        )
        .unwrap();
        assert_eq!(
            tool.execute(
                &json!({"action": "list", "path": ws.path("nested")}),
                &policy
            )
            .unwrap(),
            "a.txt\nb.txt"
        );

        assert_eq!(
            tool.execute(&json!({"action": "exists", "path": nested}), &policy)
                .unwrap(),
            "true"
        );
        let deleted = tool
            .execute(&json!({"action": "delete", "path": nested}), &policy)
            .unwrap();
        assert!(deleted.starts_with("deleted "));
        assert_eq!(
            tool.execute(&json!({"action": "exists", "path": nested}), &policy)
                .unwrap(),
            "false"
        );
    }

    #[test]
    fn file_tool_rejects_path_traversal() {
        let _ws = Workspace::new("traversal");
        let tool = FileTool::new();
        let policy = SandboxPolicy::default()
            .allow_file_read()
            .allow_file_write();
        assert!(
            tool.execute(
                &json!({"action": "write", "path": "../outside.txt", "content": "nope"}),
                &policy
            )
            .is_err()
        );
        assert!(
            tool.execute(
                &json!({"action": "read", "path": "../outside.txt"}),
                &policy
            )
            .is_err()
        );
    }

    #[test]
    fn file_tool_enforces_max_file_bytes() {
        let ws = Workspace::new("max-bytes");
        let tool = FileTool::new();
        let mut policy = SandboxPolicy::default()
            .allow_file_read()
            .allow_file_write();
        policy.max_file_bytes = 4;
        let path = ws.path("small.txt");

        assert!(
            tool.execute(
                &json!({"action": "write", "path": path, "content": "12345"}),
                &policy
            )
            .is_err()
        );
        assert!(
            tool.execute(
                &json!({"action": "write", "path": path, "content": "1234"}),
                &policy
            )
            .is_ok()
        );
        assert!(
            tool.execute(
                &json!({"action": "append", "path": path, "content": "5"}),
                &policy
            )
            .is_err()
        );
    }

    #[test]
    fn file_tool_rejects_missing_content_and_unknown_action() {
        let ws = Workspace::new("invalid");
        let tool = FileTool::new();
        let policy = SandboxPolicy::default()
            .allow_file_read()
            .allow_file_write();
        let path = ws.path("file.txt");

        assert!(
            tool.execute(&json!({"action": "write", "path": path}), &policy)
                .is_err()
        );
        assert!(
            tool.execute(&json!({"action": "append", "path": path}), &policy)
                .is_err()
        );
        assert!(
            tool.execute(&json!({"action": "rename", "path": path}), &policy)
                .is_err()
        );
        assert!(
            tool.execute(&json!({"action": "read", "path": 123}), &policy)
                .is_err()
        );
        assert!(tool.execute(&json!("not-an-object"), &policy).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn shell_tool_executes_allowlisted_program_without_shell() {
        let tool = ShellTool::new();
        let def = tool.definition();
        assert_eq!(def.name, "shell");
        assert!(matches!(
            tool.permission(&json!({"program": "echo"})),
            ToolPermission::Shell
        ));
        let policy = SandboxPolicy::default().allow_shell(["echo"]);
        let out = tool
            .execute(
                &json!({"program": "echo", "args": ["hello", "world"]}),
                &policy,
            )
            .unwrap();
        assert_eq!(out, "hello world");
        // Missing optional args defaults to an empty argument list.
        let out_no_args = tool.execute(&json!({"program": "echo"}), &policy).unwrap();
        assert_eq!(out_no_args, "");
    }

    #[cfg(unix)]
    #[test]
    fn shell_tool_enforces_policy_and_validates_arguments() {
        let tool = ShellTool::new();
        let disabled = SandboxPolicy::default();
        assert!(
            tool.execute(&json!({"program": "echo", "args": ["hi"]}), &disabled)
                .is_err()
        );

        let allow_echo = SandboxPolicy::default().allow_shell(["echo"]);
        assert!(
            tool.execute(&json!({"program": "true"}), &allow_echo)
                .is_err()
        );
        assert!(
            tool.execute(&json!({"program": "echo", "args": ["ok", 1]}), &allow_echo)
                .is_err()
        );
        assert!(tool.execute(&json!({"args": ["hi"]}), &allow_echo).is_err());

        let mut limited = SandboxPolicy::default().allow_shell(["echo"]);
        limited.max_command_args = 1;
        assert!(
            tool.execute(
                &json!({"program": "echo", "args": ["one", "two"]}),
                &limited
            )
            .is_err()
        );
        assert!(
            tool.execute(&json!({"program": "echo", "args": ["one"]}), &limited)
                .is_ok()
        );
    }

    #[cfg(unix)]
    #[test]
    fn shell_tool_reports_non_zero_exit() {
        let tool = ShellTool::new();
        let policy = SandboxPolicy::default().allow_shell(["false"]);
        let err = tool
            .execute(&json!({"program": "false"}), &policy)
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("failed") || msg.contains("exit"), "{msg}");
    }

    #[test]
    fn web_tool_fetches_http_from_allowlisted_host() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf).unwrap();
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello",
                )
                .unwrap();
        });

        let tool = WebTool::new();
        let def = tool.definition();
        assert_eq!(def.name, "web");
        assert!(matches!(
            tool.permission(&json!({"url": "http://127.0.0.1/"})),
            ToolPermission::Network
        ));
        let policy = SandboxPolicy::default().allow_network(["127.0.0.1"]);
        let out = tool
            .execute(&json!({"url": format!("http://{addr}/test")}), &policy)
            .unwrap();
        handle.join().unwrap();
        assert_eq!(out, "hello");
    }

    #[test]
    fn web_tool_rejects_disallowed_host_and_invalid_urls() {
        let tool = WebTool::new();
        let disabled = SandboxPolicy::default();
        assert!(
            tool.execute(&json!({"url": "http://127.0.0.1:1/"}), &disabled)
                .is_err()
        );

        let policy = SandboxPolicy::default().allow_network(["127.0.0.1"]);
        assert!(
            tool.execute(&json!({"url": "http://127.0.0.2:1/"}), &policy)
                .is_err()
        );
        for bad in [
            "",
            "https://example.com/",
            "example.com/path",
            "http://",
            "http:///path",
            "http://user@127.0.0.1/",
            "http://127.0.0.1:notaport/",
        ] {
            assert!(
                tool.execute(&json!({"url": bad}), &policy).is_err(),
                "expected error for {bad}"
            );
        }
        assert!(
            tool.execute(
                &json!({"url": "http://127.0.0.1:1/", "method": "POST"}),
                &policy
            )
            .is_err()
        );
        assert!(
            tool.execute(&json!({"url": "http://127.0.0.1:1/", "method": 5}), &policy)
                .is_err()
        );
    }

    #[test]
    fn web_tool_reports_non_2xx_status() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf).unwrap();
            stream
                .write_all(
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 4\r\nConnection: close\r\n\r\nnope",
                )
                .unwrap();
        });

        let tool = WebTool::new();
        let policy = SandboxPolicy::default().allow_network(["127.0.0.1"]);
        let err = tool
            .execute(&json!({"url": format!("http://{addr}/missing")}), &policy)
            .unwrap_err();
        handle.join().unwrap();
        let msg = err.to_string();
        assert!(msg.contains("404"), "{msg}");
    }

    #[test]
    fn web_tool_clips_response_body() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf).unwrap();
            let body = "a".repeat(128);
            let content_length = body.len();
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {content_length}\r\nConnection: close\r\n\r\n{body}"
            );
            stream.write_all(response.as_bytes()).unwrap();
        });

        let mut policy = SandboxPolicy::default().allow_network(["127.0.0.1"]);
        policy.max_output_bytes = 16;
        let out = WebTool::new()
            .execute(&json!({"url": format!("http://{addr}/")}), &policy)
            .unwrap();
        handle.join().unwrap();
        assert!(out.ends_with("[truncated]"), "output not clipped: {out:?}");
        assert!(out.len() < 128);
        assert!(out.starts_with("aaaaaaaaaaaaaaaa"));
    }
}
