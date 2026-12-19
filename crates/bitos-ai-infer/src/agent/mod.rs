//! AI Agent Runtime: sandboxed tool/function calling, Plan-Act-Observe loop,
//! and short-term/persistent memory (T-11.3).

pub mod builtin;
pub mod memory;
pub mod model;
pub mod runtime;
pub mod sandbox;
pub mod tools;

pub use builtin::{FileTool, ShellTool, WebTool, register_builtin_tools};
pub use memory::{
    AgentMemory, MemoryKind, PersistentMemory, PersistentMemoryRecord, ShortTermEntry,
    ShortTermMemory,
};
pub use model::LocalAgentModel;
pub use runtime::{
    AgentConfig, AgentModel, AgentRunResult, AgentRuntime, AgentStep, AgentStopReason,
    DEFAULT_AGENT_SYSTEM_PROMPT, ToolObservation,
};
pub use sandbox::{SandboxPolicy, ToolPermission};
pub use tools::{AgentTool, JsonFunctionTool, McpStdioTool, ToolRegistry, register_json_tools};
