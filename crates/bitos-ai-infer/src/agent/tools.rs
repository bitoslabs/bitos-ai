//! Agent tool registry, custom JSON function tools, and MCP/JSON-RPC stdio adapters (T-11.3).

use std::collections::BTreeMap;
use std::io::Write;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;

use crate::error::{InferError, InferResult};
use crate::structured::{JsonSchema, ToolCall, ToolDefinition, validate_tool_call};

use super::sandbox::{SandboxPolicy, ToolPermission};

/// Narrow port implemented by every agent tool (ISP).
pub trait AgentTool: Send + Sync {
    /// Tool definition advertised to the LLM.
    fn definition(&self) -> ToolDefinition;

    /// Permission category required to execute the tool with `arguments`.
    fn permission(&self, arguments: &serde_json::Value) -> ToolPermission;

    /// Execute with JSON arguments under `sandbox`, returning an observation string.
    fn execute(
        &self,
        arguments: &serde_json::Value,
        sandbox: &SandboxPolicy,
    ) -> InferResult<String>;
}

/// Registry of sandboxed tools available to an agent (deterministic name ordering).
#[derive(Default)]
pub struct ToolRegistry {
    tools: BTreeMap<String, Box<dyn AgentTool>>,
}

impl ToolRegistry {
    /// Create an empty tool registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register `tool`, rejecting empty names and duplicate tool names.
    pub fn register(&mut self, tool: Box<dyn AgentTool>) -> InferResult<()> {
        let name = tool.definition().name;
        if name.trim().is_empty() {
            return Err(InferError::Agent("tool name must not be empty".to_owned()));
        }
        if self.tools.contains_key(&name) {
            return Err(InferError::Agent(format!("duplicate tool name `{name}`")));
        }
        self.tools.insert(name, tool);
        Ok(())
    }

    /// Tool definitions sorted by name.
    #[must_use]
    pub fn definitions(&self) -> Vec<ToolDefinition> {
        self.tools.values().map(|tool| tool.definition()).collect()
    }

    /// Registered tool names in sorted order.
    #[must_use]
    pub fn names(&self) -> Vec<String> {
        self.tools.keys().cloned().collect()
    }

    /// Whether a tool with `name` is registered.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.tools.contains_key(name)
    }

    /// Borrow the tool registered under `name`.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&dyn AgentTool> {
        self.tools.get(name).map(Box::as_ref)
    }

    /// Number of registered tools.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tools.len()
    }

    /// Whether no tools are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Execute a parsed [`ToolCall`] after schema validation and sandbox authorization.
    pub fn execute(&self, call: &ToolCall, sandbox: &SandboxPolicy) -> InferResult<String> {
        let Some(tool) = self.tools.get(&call.name) else {
            return Err(InferError::Agent(format!("unknown tool `{}`", call.name)));
        };
        let definition = tool.definition();
        validate_tool_call(call, std::slice::from_ref(&definition)).map_err(|message| {
            InferError::Agent(format!(
                "invalid arguments for tool `{}`: {message}",
                call.name
            ))
        })?;
        let permission = tool.permission(&call.arguments);
        sandbox.authorize_tool(permission)?;
        let output = tool.execute(&call.arguments, sandbox)?;
        Ok(sandbox.clip_output(&output))
    }

    /// Execute a tool by `name` with raw `arguments`.
    pub fn execute_named(
        &self,
        name: &str,
        arguments: &serde_json::Value,
        sandbox: &SandboxPolicy,
    ) -> InferResult<String> {
        let call = ToolCall {
            id: name.to_owned(),
            name: name.to_owned(),
            arguments: arguments.clone(),
        };
        self.execute(&call, sandbox)
    }
}

/// Closure-backed handler invoked by [`JsonFunctionTool`].
pub type JsonToolHandler = dyn Fn(&serde_json::Value) -> InferResult<String> + Send + Sync;

/// Closure-backed custom JSON tool registered at runtime.
pub struct JsonFunctionTool {
    name: String,
    description: String,
    parameters: JsonSchema,
    handler: Arc<JsonToolHandler>,
}

impl JsonFunctionTool {
    /// Create a JSON function tool with validated name and description.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: JsonSchema,
        handler: impl Fn(&serde_json::Value) -> InferResult<String> + Send + Sync + 'static,
    ) -> InferResult<Self> {
        let name = name.into();
        let description = description.into();
        validate_tool_metadata(&name, &description)?;
        Ok(Self {
            name,
            description,
            parameters,
            handler: Arc::new(handler),
        })
    }
}

impl AgentTool for JsonFunctionTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.name.clone(),
            description: self.description.clone(),
            parameters: self.parameters.clone(),
        }
    }

    fn permission(&self, _arguments: &serde_json::Value) -> ToolPermission {
        ToolPermission::Custom
    }

    fn execute(
        &self,
        arguments: &serde_json::Value,
        _sandbox: &SandboxPolicy,
    ) -> InferResult<String> {
        (self.handler)(arguments)
    }
}

/// JSON-RPC 2.0 stdio tool adapter invoking an external command ("custom MCP/JSON tool").
pub struct McpStdioTool {
    name: String,
    description: String,
    parameters: JsonSchema,
    command: Vec<String>,
}

impl McpStdioTool {
    /// Create a stdio tool with validated metadata and command.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: JsonSchema,
        command: Vec<String>,
    ) -> InferResult<Self> {
        let name = name.into();
        let description = description.into();
        validate_tool_metadata(&name, &description)?;
        if command.is_empty() {
            return Err(InferError::Agent(format!(
                "tool `{name}` command must not be empty"
            )));
        }
        if command[0].trim().is_empty() {
            return Err(InferError::Agent(format!(
                "tool `{name}` command program must not be empty"
            )));
        }
        if command.iter().any(|part| part.contains('\0')) {
            return Err(InferError::Agent(format!(
                "tool `{name}` command must not contain NUL bytes"
            )));
        }
        Ok(Self {
            name,
            description,
            parameters,
            command,
        })
    }

    /// Parse a JSON tool spec object into an [`McpStdioTool`].
    pub fn from_json_spec(spec: &serde_json::Value) -> InferResult<Self> {
        let Some(object) = spec.as_object() else {
            return Err(InferError::Agent(
                "MCP tool spec must be a JSON object".to_owned(),
            ));
        };
        let name = object
            .get("name")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| InferError::Agent("MCP tool spec missing string `name`".to_owned()))?;
        let description = object
            .get("description")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                InferError::Agent("MCP tool spec missing string `description`".to_owned())
            })?;
        let parameters_value = object
            .get("parameters")
            .ok_or_else(|| InferError::Agent("MCP tool spec missing `parameters`".to_owned()))?;
        let parameters = Self::schema_from_json(parameters_value)?;
        let command_value = object
            .get("command")
            .ok_or_else(|| InferError::Agent("MCP tool spec missing `command`".to_owned()))?;
        let Some(command_array) = command_value.as_array() else {
            return Err(InferError::Agent(
                "MCP tool spec `command` must be an array of strings".to_owned(),
            ));
        };
        let mut command = Vec::with_capacity(command_array.len());
        for part in command_array {
            let Some(part) = part.as_str() else {
                return Err(InferError::Agent(
                    "MCP tool spec `command` entries must be strings".to_owned(),
                ));
            };
            command.push(part.to_owned());
        }
        Self::new(name, description, parameters, command)
    }

    /// Convert a JSON Schema subset object into a [`JsonSchema`].
    pub fn schema_from_json(value: &serde_json::Value) -> InferResult<JsonSchema> {
        let Some(object) = value.as_object() else {
            return Err(InferError::Agent(
                "JSON schema must be an object".to_owned(),
            ));
        };
        let Some(schema_type) = object.get("type").and_then(serde_json::Value::as_str) else {
            return Err(InferError::Agent(
                "JSON schema missing string `type` field".to_owned(),
            ));
        };
        match schema_type {
            "object" => {
                let mut properties = Vec::new();
                if let Some(properties_value) = object.get("properties") {
                    let Some(properties_object) = properties_value.as_object() else {
                        return Err(InferError::Agent(
                            "JSON schema `properties` must be an object".to_owned(),
                        ));
                    };
                    for (property_name, property_schema) in properties_object {
                        properties.push((
                            property_name.clone(),
                            Self::schema_from_json(property_schema)?,
                        ));
                    }
                }
                let mut required = Vec::new();
                if let Some(required_value) = object.get("required") {
                    let Some(required_array) = required_value.as_array() else {
                        return Err(InferError::Agent(
                            "JSON schema `required` must be an array of strings".to_owned(),
                        ));
                    };
                    for entry in required_array {
                        let Some(entry) = entry.as_str() else {
                            return Err(InferError::Agent(
                                "JSON schema `required` entries must be strings".to_owned(),
                            ));
                        };
                        required.push(entry.to_owned());
                    }
                }
                Ok(JsonSchema::Object {
                    properties,
                    required,
                })
            }
            "array" => {
                let items_value = object.get("items").ok_or_else(|| {
                    InferError::Agent("array JSON schema missing `items`".to_owned())
                })?;
                let items = Self::schema_from_json(items_value)?;
                Ok(JsonSchema::Array {
                    items: Box::new(items),
                })
            }
            "string" => {
                let enum_values = match object.get("enum") {
                    None | Some(serde_json::Value::Null) => None,
                    Some(serde_json::Value::Array(values)) => {
                        let mut parsed = Vec::with_capacity(values.len());
                        for value in values {
                            let Some(text) = value.as_str() else {
                                return Err(InferError::Agent(
                                    "string JSON schema `enum` values must be strings".to_owned(),
                                ));
                            };
                            parsed.push(text.to_owned());
                        }
                        Some(parsed)
                    }
                    Some(_) => {
                        return Err(InferError::Agent(
                            "string JSON schema `enum` must be an array".to_owned(),
                        ));
                    }
                };
                Ok(JsonSchema::String { enum_values })
            }
            "integer" => Ok(JsonSchema::Integer),
            "number" => Ok(JsonSchema::Number),
            "boolean" => Ok(JsonSchema::Boolean),
            "null" => Ok(JsonSchema::Null),
            other => Err(InferError::Agent(format!(
                "unsupported JSON schema type `{other}`"
            ))),
        }
    }
}

impl AgentTool for McpStdioTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.name.clone(),
            description: self.description.clone(),
            parameters: self.parameters.clone(),
        }
    }

    fn permission(&self, _arguments: &serde_json::Value) -> ToolPermission {
        ToolPermission::Custom
    }

    fn execute(
        &self,
        arguments: &serde_json::Value,
        sandbox: &SandboxPolicy,
    ) -> InferResult<String> {
        sandbox.authorize_tool(ToolPermission::Custom)?;
        let Some((program, args)) = self.command.split_first() else {
            return Err(InferError::Agent(format!(
                "tool `{}` has an empty command",
                self.name
            )));
        };
        sandbox.check_command(program, args)?;

        let request = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": self.name, "arguments": arguments },
        });
        let request_line = serde_json::to_string(&request).map_err(|error| {
            InferError::Agent(format!(
                "failed to serialize JSON-RPC request for tool `{}`: {error}",
                self.name
            ))
        })?;

        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| {
                InferError::Agent(format!(
                    "failed to spawn tool `{}` command `{program}`: {error}",
                    self.name
                ))
            })?;

        write_request(&mut child, &request_line, &self.name)?;

        let output = child.wait_with_output().map_err(|error| {
            InferError::Agent(format!(
                "failed to wait for tool `{}` command: {error}",
                self.name
            ))
        })?;

        if !output.status.success() {
            let status = output.status.code().map_or_else(
                || "terminated by signal".to_owned(),
                |code| format!("exit code {code}"),
            );
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stderr = sandbox.clip_output(stderr.trim());
            return Err(InferError::Agent(format!(
                "tool `{}` command failed with {status}: {stderr}",
                self.name
            )));
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        let parsed = parse_stdout_response(&stdout)?;
        Ok(sandbox.clip_output(&parsed))
    }
}

/// Parse a JSON array (or object with a `"tools"` array) of MCP/JSON tool specs
/// and register each tool. Returns the number of registered tools.
pub fn register_json_tools(registry: &mut ToolRegistry, json: &str) -> InferResult<usize> {
    let parsed: serde_json::Value = serde_json::from_str(json)
        .map_err(|error| InferError::Agent(format!("invalid JSON tools specification: {error}")))?;
    let specs = match &parsed {
        serde_json::Value::Array(items) => items.as_slice(),
        serde_json::Value::Object(object) => {
            let tools_value = object
                .get("tools")
                .ok_or_else(|| InferError::Agent("JSON tools object missing `tools`".to_owned()))?;
            let Some(tools) = tools_value.as_array() else {
                return Err(InferError::Agent(
                    "JSON tools `tools` field must be an array".to_owned(),
                ));
            };
            tools.as_slice()
        }
        _ => {
            return Err(InferError::Agent(
                "JSON tools specification must be an array or object with `tools`".to_owned(),
            ));
        }
    };
    let mut registered = 0;
    for spec in specs {
        let tool = McpStdioTool::from_json_spec(spec)?;
        registry.register(Box::new(tool))?;
        registered += 1;
    }
    Ok(registered)
}

fn validate_tool_metadata(name: &str, description: &str) -> InferResult<()> {
    if name.trim().is_empty() {
        return Err(InferError::Agent("tool name must not be empty".to_owned()));
    }
    if description.trim().is_empty() {
        return Err(InferError::Agent(format!(
            "tool `{name}` description must not be empty"
        )));
    }
    Ok(())
}

fn write_request(child: &mut Child, request_line: &str, tool_name: &str) -> InferResult<()> {
    let Some(mut stdin) = child.stdin.take() else {
        return Ok(());
    };
    let mut payload = String::with_capacity(request_line.len() + 1);
    payload.push_str(request_line);
    payload.push('\n');
    match stdin.write_all(payload.as_bytes()) {
        Ok(()) => Ok(()),
        // The child may exit without reading stdin (e.g. `false`); let the
        // status/output handling report the real failure.
        Err(error) if error.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        Err(error) => {
            let _ = child.kill();
            let _ = child.wait();
            Err(InferError::Agent(format!(
                "failed to write JSON-RPC request to tool `{tool_name}`: {error}"
            )))
        }
    }
}

fn parse_stdout_response(stdout: &str) -> InferResult<String> {
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return Ok(String::new());
    }
    let Ok(value) = serde_json::from_str::<serde_json::Value>(trimmed) else {
        return Ok(trimmed.to_owned());
    };
    let Some(object) = value.as_object() else {
        return Ok(trimmed.to_owned());
    };
    if let Some(error) = object.get("error").filter(|value| !value.is_null()) {
        let message = match error {
            serde_json::Value::String(text) => text.clone(),
            other => other.to_string(),
        };
        return Err(InferError::Agent(format!(
            "tool returned JSON-RPC error: {message}"
        )));
    }
    let Some(result) = object.get("result") else {
        return Ok(trimmed.to_owned());
    };
    if let Some(text) = result.as_str() {
        return Ok(text.to_owned());
    }
    if let Some(items) = result.as_array() {
        let text_blocks = !items.is_empty()
            && items.iter().all(|item| {
                item.get("type").and_then(serde_json::Value::as_str) == Some("text")
                    && item
                        .get("text")
                        .and_then(serde_json::Value::as_str)
                        .is_some()
            });
        if text_blocks {
            let mut combined = String::new();
            for item in items {
                if let Some(text) = item.get("text").and_then(serde_json::Value::as_str) {
                    combined.push_str(text);
                }
            }
            return Ok(combined);
        }
    }
    Ok(result.to_string())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use serde_json::json;

    use super::*;

    struct EmptyNameTool;

    impl AgentTool for EmptyNameTool {
        fn definition(&self) -> ToolDefinition {
            ToolDefinition {
                name: "  ".to_owned(),
                description: "Invalid empty name".to_owned(),
                parameters: JsonSchema::string(),
            }
        }

        fn permission(&self, _arguments: &serde_json::Value) -> ToolPermission {
            ToolPermission::Custom
        }

        fn execute(
            &self,
            _arguments: &serde_json::Value,
            _sandbox: &SandboxPolicy,
        ) -> InferResult<String> {
            Ok(String::new())
        }
    }

    fn workspace(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "bitos-agent-tools-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp workspace");
        dir
    }

    fn sandbox_for(root: PathBuf) -> SandboxPolicy {
        SandboxPolicy::new(root).expect("sandbox policy")
    }

    fn echo_schema() -> JsonSchema {
        JsonSchema::Object {
            properties: vec![("text".to_owned(), JsonSchema::string())],
            required: vec!["text".to_owned()],
        }
    }

    fn echo_tool() -> JsonFunctionTool {
        JsonFunctionTool::new("echo", "Echo supplied text", echo_schema(), |arguments| {
            let text = arguments
                .get("text")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| InferError::Agent("missing `text`".to_owned()))?;
            Ok(format!("echo:{text}"))
        })
        .expect("echo tool")
    }

    #[test]
    fn registry_validates_registration_and_orders_tools() {
        let mut registry = ToolRegistry::new();
        assert!(registry.is_empty());
        assert_eq!(registry.len(), 0);
        assert_eq!(registry.definitions(), Vec::<ToolDefinition>::new());
        assert_eq!(registry.names(), Vec::<String>::new());

        registry.register(Box::new(echo_tool())).expect("register");
        let alpha =
            JsonFunctionTool::new("alpha", "First tool", JsonSchema::string(), |arguments| {
                Ok(arguments.to_string())
            })
            .expect("alpha tool");
        registry.register(Box::new(alpha)).expect("register");

        assert_eq!(registry.len(), 2);
        assert!(!registry.is_empty());
        assert!(registry.contains("echo"));
        assert!(!registry.contains("missing"));
        assert!(registry.get("echo").is_some());
        assert!(registry.get("missing").is_none());
        assert_eq!(
            registry.names(),
            vec!["alpha".to_owned(), "echo".to_owned()]
        );

        let definitions = registry.definitions();
        assert_eq!(
            definitions
                .iter()
                .map(|definition| definition.name.as_str())
                .collect::<Vec<_>>(),
            vec!["alpha", "echo"]
        );
        assert_eq!(definitions[1].description, "Echo supplied text");

        let duplicate = registry.register(Box::new(echo_tool()));
        assert!(duplicate.is_err());
        let empty_name = registry.register(Box::new(EmptyNameTool));
        assert!(empty_name.is_err());
        assert_eq!(registry.len(), 2);
    }

    #[test]
    fn registry_executes_json_function_tool_and_validates_arguments() {
        let mut registry = ToolRegistry::new();
        registry.register(Box::new(echo_tool())).expect("register");
        let sandbox = sandbox_for(workspace("exec")).allow_custom_tools();

        let call = ToolCall {
            id: "call_1".to_owned(),
            name: "echo".to_owned(),
            arguments: json!({ "text": "hello" }),
        };
        assert_eq!(
            registry.execute(&call, &sandbox).expect("execute"),
            "echo:hello"
        );
        assert_eq!(
            registry
                .execute_named("echo", &json!({ "text": "world" }), &sandbox)
                .expect("execute named"),
            "echo:world"
        );

        let missing = ToolCall {
            id: "call_2".to_owned(),
            name: "echo".to_owned(),
            arguments: json!({}),
        };
        let error = registry
            .execute(&missing, &sandbox)
            .expect_err("missing required");
        assert!(error.to_string().contains("text"), "{error}");

        let wrong_type = ToolCall {
            id: "call_3".to_owned(),
            name: "echo".to_owned(),
            arguments: json!({ "text": 42 }),
        };
        assert!(registry.execute(&wrong_type, &sandbox).is_err());

        let unknown = ToolCall {
            id: "call_4".to_owned(),
            name: "missing".to_owned(),
            arguments: json!({}),
        };
        let error = registry
            .execute(&unknown, &sandbox)
            .expect_err("unknown tool");
        assert!(error.to_string().contains("missing"), "{error}");
        assert!(
            registry
                .execute_named("missing", &json!({}), &sandbox)
                .is_err()
        );
    }

    #[test]
    fn registry_enforces_sandbox_permission() {
        let mut registry = ToolRegistry::new();
        registry.register(Box::new(echo_tool())).expect("register");
        let sandbox = sandbox_for(workspace("permission"));
        let call = ToolCall {
            id: "call_1".to_owned(),
            name: "echo".to_owned(),
            arguments: json!({ "text": "hi" }),
        };

        let error = registry
            .execute(&call, &sandbox)
            .expect_err("default sandbox denies custom tools");
        assert!(error.to_string().contains("denies"), "{error}");

        let allowed = sandbox.allow_custom_tools();
        assert_eq!(
            registry.execute(&call, &allowed).expect("allowed"),
            "echo:hi"
        );
    }

    #[test]
    fn registry_clips_long_tool_output() {
        let tool =
            JsonFunctionTool::new("long", "Return a long string", JsonSchema::string(), |_| {
                Ok("x".repeat(1024))
            })
            .expect("long tool");
        let mut registry = ToolRegistry::new();
        registry.register(Box::new(tool)).expect("register");

        let mut sandbox = sandbox_for(workspace("clip"));
        sandbox.max_output_bytes = 32;
        let sandbox = sandbox.allow_custom_tools();

        let output = registry
            .execute_named("long", &json!("ignored"), &sandbox)
            .expect("execute");
        assert!(output.len() < 1024);
        assert!(output.contains("[truncated]"), "{output}");
        assert!(output.starts_with("xxxxxxxx"), "{output}");
    }

    #[test]
    fn json_function_tool_validates_metadata() {
        assert!(
            JsonFunctionTool::new("", "desc", JsonSchema::string(), |_| Ok(String::new())).is_err()
        );
        assert!(
            JsonFunctionTool::new("  ", "desc", JsonSchema::string(), |_| Ok(String::new()))
                .is_err()
        );
        assert!(
            JsonFunctionTool::new("name", "  ", JsonSchema::string(), |_| Ok(String::new()))
                .is_err()
        );

        let tool = JsonFunctionTool::new("name", "desc", JsonSchema::Boolean, |arguments| {
            Ok(arguments.to_string())
        })
        .expect("valid tool");
        assert_eq!(tool.definition().name, "name");
        assert_eq!(tool.definition().description, "desc");
        assert_eq!(tool.definition().parameters, JsonSchema::Boolean);
        assert!(matches!(
            tool.permission(&json!(true)),
            ToolPermission::Custom
        ));
    }

    #[test]
    fn schema_from_json_supports_all_schema_variants() {
        assert_eq!(
            McpStdioTool::schema_from_json(&json!({ "type": "string" })).expect("string"),
            JsonSchema::string()
        );
        assert_eq!(
            McpStdioTool::schema_from_json(&json!({ "type": "string", "enum": ["a", "b"] }))
                .expect("enum"),
            JsonSchema::string_enum(["a", "b"])
        );
        assert_eq!(
            McpStdioTool::schema_from_json(&json!({ "type": "integer" })).expect("integer"),
            JsonSchema::Integer
        );
        assert_eq!(
            McpStdioTool::schema_from_json(&json!({ "type": "number" })).expect("number"),
            JsonSchema::Number
        );
        assert_eq!(
            McpStdioTool::schema_from_json(&json!({ "type": "boolean" })).expect("boolean"),
            JsonSchema::Boolean
        );
        assert_eq!(
            McpStdioTool::schema_from_json(&json!({ "type": "null" })).expect("null"),
            JsonSchema::Null
        );
        assert_eq!(
            McpStdioTool::schema_from_json(
                &json!({ "type": "array", "items": { "type": "integer" } })
            )
            .expect("array"),
            JsonSchema::Array {
                items: Box::new(JsonSchema::Integer),
            }
        );
        assert_eq!(
            McpStdioTool::schema_from_json(&json!({
                "type": "object",
                "properties": {
                    "count": { "type": "integer" },
                    "label": { "type": "string", "enum": ["x", "y"] }
                },
                "required": ["count"]
            }))
            .expect("object"),
            JsonSchema::Object {
                properties: vec![
                    ("count".to_owned(), JsonSchema::Integer),
                    ("label".to_owned(), JsonSchema::string_enum(["x", "y"])),
                ],
                required: vec!["count".to_owned()],
            }
        );
        assert_eq!(
            McpStdioTool::schema_from_json(&json!({ "type": "object" })).expect("empty object"),
            JsonSchema::Object {
                properties: Vec::new(),
                required: Vec::new(),
            }
        );
    }

    #[test]
    fn schema_from_json_rejects_malformed_schemas() {
        let malformed = [
            json!(null),
            json!("string"),
            json!({}),
            json!({ "type": 42 }),
            json!({ "type": "unknown" }),
            json!({ "type": "array" }),
            json!({ "type": "array", "items": { "type": "bogus" } }),
            json!({ "type": "object", "properties": [] }),
            json!({
                "type": "object",
                "properties": { "x": { "type": "string" } },
                "required": "x"
            }),
            json!({
                "type": "object",
                "properties": { "x": { "type": "string" } },
                "required": [1]
            }),
            json!({ "type": "string", "enum": "a" }),
            json!({ "type": "string", "enum": [1, 2] }),
        ];
        for value in malformed {
            assert!(
                McpStdioTool::schema_from_json(&value).is_err(),
                "expected error for {value}"
            );
        }
    }

    #[test]
    fn mcp_stdio_tool_validates_constructor() {
        let tool = McpStdioTool::new(
            "echo",
            "Echo tool",
            JsonSchema::string(),
            vec!["cat".to_owned()],
        )
        .expect("tool");
        assert_eq!(tool.definition().name, "echo");
        assert_eq!(tool.definition().description, "Echo tool");
        assert!(matches!(
            tool.permission(&json!({})),
            ToolPermission::Custom
        ));

        assert!(
            McpStdioTool::new("", "desc", JsonSchema::string(), vec!["cat".to_owned()]).is_err()
        );
        assert!(
            McpStdioTool::new("name", "  ", JsonSchema::string(), vec!["cat".to_owned()]).is_err()
        );
        assert!(McpStdioTool::new("name", "desc", JsonSchema::string(), Vec::new()).is_err());
        assert!(
            McpStdioTool::new("name", "desc", JsonSchema::string(), vec!["  ".to_owned()]).is_err()
        );
        assert!(
            McpStdioTool::new(
                "name",
                "desc",
                JsonSchema::string(),
                vec!["cat".to_owned(), "arg\0null".to_owned()]
            )
            .is_err()
        );
    }

    #[test]
    fn mcp_stdio_tool_parses_json_spec() {
        let parameters = json!({
            "type": "object",
            "properties": { "text": { "type": "string" } },
            "required": ["text"]
        });
        let spec = json!({
            "name": "echo",
            "description": "Echo via JSON-RPC",
            "parameters": parameters.clone(),
            "command": ["sh", "-c", "cat"]
        });
        let parsed = McpStdioTool::from_json_spec(&spec).expect("parse spec");
        assert_eq!(parsed.definition().name, "echo");
        assert_eq!(parsed.definition().description, "Echo via JSON-RPC");
        assert_eq!(
            parsed.definition().parameters,
            McpStdioTool::schema_from_json(&parameters).expect("schema")
        );

        assert!(McpStdioTool::from_json_spec(&json!([])).is_err());
        assert!(
            McpStdioTool::from_json_spec(&json!({
                "description": "d",
                "parameters": parameters,
                "command": ["cat"]
            }))
            .is_err()
        );
        assert!(
            McpStdioTool::from_json_spec(&json!({
                "name": "n",
                "parameters": parameters,
                "command": ["cat"]
            }))
            .is_err()
        );
        assert!(
            McpStdioTool::from_json_spec(&json!({
                "name": "n",
                "description": "d",
                "command": ["cat"]
            }))
            .is_err()
        );
        assert!(
            McpStdioTool::from_json_spec(&json!({
                "name": "n",
                "description": "d",
                "parameters": parameters
            }))
            .is_err()
        );
        assert!(
            McpStdioTool::from_json_spec(&json!({
                "name": "n",
                "description": "d",
                "parameters": { "type": "bogus" },
                "command": ["cat"]
            }))
            .is_err()
        );
        assert!(
            McpStdioTool::from_json_spec(&json!({
                "name": "n",
                "description": "d",
                "parameters": parameters,
                "command": "cat"
            }))
            .is_err()
        );
        assert!(
            McpStdioTool::from_json_spec(&json!({
                "name": "n",
                "description": "d",
                "parameters": parameters,
                "command": ["cat", 1]
            }))
            .is_err()
        );
        assert!(
            McpStdioTool::from_json_spec(&json!({
                "name": "n",
                "description": "d",
                "parameters": parameters,
                "command": []
            }))
            .is_err()
        );
    }

    #[test]
    fn register_json_tools_handles_array_and_object_forms() {
        let array_spec = r#"[
            {
                "name": "one",
                "description": "First",
                "parameters": { "type": "string" },
                "command": ["cat"]
            },
            {
                "name": "two",
                "description": "Second",
                "parameters": {
                    "type": "object",
                    "properties": { "x": { "type": "integer" } },
                    "required": ["x"]
                },
                "command": ["cat"]
            }
        ]"#;
        let mut registry = ToolRegistry::new();
        assert_eq!(
            register_json_tools(&mut registry, array_spec).expect("register array"),
            2
        );
        assert_eq!(registry.names(), vec!["one".to_owned(), "two".to_owned()]);
        assert_eq!(registry.definitions()[0].parameters, JsonSchema::string());

        let object_spec = r#"{
            "tools": [
                {
                    "name": "three",
                    "description": "Third",
                    "parameters": { "type": "boolean" },
                    "command": ["cat"]
                }
            ]
        }"#;
        assert_eq!(
            register_json_tools(&mut registry, object_spec).expect("register object"),
            1
        );
        assert_eq!(registry.len(), 3);
        assert!(registry.contains("three"));

        let duplicate_spec = r#"[
            {
                "name": "one",
                "description": "Duplicate",
                "parameters": { "type": "string" },
                "command": ["cat"]
            }
        ]"#;
        assert!(register_json_tools(&mut registry, duplicate_spec).is_err());

        assert!(register_json_tools(&mut registry, "not json").is_err());
        assert!(register_json_tools(&mut registry, "{}").is_err());
        assert!(register_json_tools(&mut registry, r#"{"tools": {}}"#).is_err());
        assert!(register_json_tools(&mut registry, "42").is_err());
        let bad_spec = r#"[
            {
                "name": "bad",
                "description": "Bad",
                "parameters": { "type": "string" },
                "command": []
            }
        ]"#;
        assert!(register_json_tools(&mut registry, bad_spec).is_err());
        assert_eq!(registry.len(), 3);
    }

    #[test]
    fn stdout_response_parser_handles_json_rpc_shapes() {
        assert_eq!(
            parse_stdout_response(r#"{"jsonrpc":"2.0","id":1,"result":"plain"}"#)
                .expect("string result"),
            "plain"
        );
        assert_eq!(
            parse_stdout_response(
                r#"{"jsonrpc":"2.0","id":1,"result":[{"type":"text","text":"hello"},{"type":"text","text":" world"}]}"#
            )
            .expect("content blocks"),
            "hello world"
        );
        assert_eq!(
            parse_stdout_response(r#"{"jsonrpc":"2.0","id":1,"result":{"answer":42}}"#)
                .expect("object result"),
            r#"{"answer":42}"#
        );
        assert_eq!(
            parse_stdout_response(
                r#"{"jsonrpc":"2.0","id":1,"result":[{"type":"image","data":"abc"}]}"#
            )
            .expect("non-text array result"),
            r#"[{"data":"abc","type":"image"}]"#
        );
        let error = parse_stdout_response(
            r#"{"jsonrpc":"2.0","id":1,"error":{"code":-32601,"message":"missing"}}"#,
        )
        .expect_err("error object");
        assert!(error.to_string().contains("missing"), "{error}");
        let error = parse_stdout_response(r#"{"error":"boom"}"#).expect_err("string error");
        assert!(error.to_string().contains("boom"), "{error}");
        assert_eq!(
            parse_stdout_response(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call"}"#)
                .expect("fallback raw object"),
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call"}"#
        );
        assert_eq!(parse_stdout_response("raw text").expect("raw"), "raw text");
        assert_eq!(parse_stdout_response("  ").expect("blank"), "");
    }

    #[cfg(unix)]
    #[test]
    fn mcp_stdio_tool_roundtrips_json_rpc_through_cat() {
        let root = workspace("mcp-cat");
        let sandbox = sandbox_for(root).allow_shell(["cat"]).allow_custom_tools();
        let tool = McpStdioTool::new(
            "echo",
            "Echo JSON-RPC request via cat",
            echo_schema(),
            vec!["cat".to_owned()],
        )
        .expect("tool");

        let output = tool
            .execute(&json!({ "text": "hello" }), &sandbox)
            .expect("execute");
        assert!(output.contains("\"name\":\"echo\""), "{output}");
        assert!(output.contains("tools/call"), "{output}");
        assert!(output.contains("hello"), "{output}");

        let mut registry = ToolRegistry::new();
        registry.register(Box::new(tool)).expect("register");
        let call = ToolCall {
            id: "call_1".to_owned(),
            name: "echo".to_owned(),
            arguments: json!({ "text": "world" }),
        };
        let output = registry.execute(&call, &sandbox).expect("registry execute");
        assert!(output.contains("world"), "{output}");
    }

    #[cfg(unix)]
    #[test]
    fn mcp_stdio_tool_reports_nonzero_exit_and_denied_commands() {
        let root = workspace("mcp-errors");
        let failing = McpStdioTool::new(
            "fail",
            "Exits non-zero with stderr",
            JsonSchema::string(),
            vec![
                "sh".to_owned(),
                "-c".to_owned(),
                "echo tool boom >&2; exit 2".to_owned(),
            ],
        )
        .expect("tool");
        let sandbox = sandbox_for(root.clone())
            .allow_shell(["sh"])
            .allow_custom_tools();
        let error = failing
            .execute(&json!("arg"), &sandbox)
            .expect_err("non-zero exit");
        let message = error.to_string();
        assert!(message.contains("failed"), "{message}");
        assert!(message.contains("tool boom"), "{message}");

        let cat_tool = McpStdioTool::new(
            "cat_tool",
            "Cat",
            JsonSchema::string(),
            vec!["cat".to_owned()],
        )
        .expect("tool");
        let wrong_allowlist = sandbox_for(root.clone())
            .allow_shell(["sh"])
            .allow_custom_tools();
        let error = cat_tool
            .execute(&json!("arg"), &wrong_allowlist)
            .expect_err("command not allowlisted");
        assert!(error.to_string().contains("not allowed"), "{error}");

        let custom_denied = sandbox_for(root.clone()).allow_shell(["cat"]);
        assert!(cat_tool.execute(&json!("arg"), &custom_denied).is_err());

        let shell_denied = sandbox_for(root).allow_custom_tools();
        assert!(cat_tool.execute(&json!("arg"), &shell_denied).is_err());
    }
}
