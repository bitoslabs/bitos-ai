//! Multi-step Plan → Act → Observe agent runtime (T-11.3).
//!
//! The runtime drives an [`AgentModel`] in an autonomous loop: the model plans,
//! emits structured tool calls, observes sandboxed tool results, and either
//! continues or produces a final answer. Short-term and persistent memory are
//! recorded through [`AgentMemory`].

use std::fmt::Write as _;

use bitos_ai_tokenizer::ChatMessage;

use crate::agent::memory::{AgentMemory, MemoryKind};
use crate::agent::sandbox::SandboxPolicy;
use crate::agent::tools::ToolRegistry;
use crate::error::{InferError, InferResult};
use crate::structured::{ToolCall, parse_tool_calls};

/// Default system prompt instructing the model how to plan and call tools.
pub const DEFAULT_AGENT_SYSTEM_PROMPT: &str = "\
You are an autonomous AI agent. Think step by step: first plan, then either call a tool \
when external information or actions are needed, or provide the final answer.

To call a tool, emit a block of the form:
<tool_call>{\"name\": \"<tool_name>\", \"arguments\": { ... }}</tool_call>
where `arguments` is valid JSON matching the tool's parameter schema. You may emit \
multiple tool calls in one reply.

Never fabricate tool output. Base your answer only on observed tool results. If a tool \
call fails, read the error message, adjust your plan, and recover. When you have enough \
information, reply with the final answer in plain text and no tool call.";

/// Model port for an agent backend (local `TransformerLM`, HTTP, or Nostr DVM).
pub trait AgentModel: Send {
    /// Produce the next assistant message given full conversation history and token budget.
    fn complete(&mut self, messages: &[ChatMessage], max_new_tokens: usize) -> InferResult<String>;
}

/// Configuration for the [`AgentRuntime`] loop.
#[derive(Debug, Clone)]
pub struct AgentConfig {
    /// Maximum number of Plan → Act → Observe iterations.
    pub max_steps: usize,
    /// Maximum number of tokens each model completion may generate.
    pub max_new_tokens: usize,
    /// Base system prompt describing agent behaviour.
    pub system_prompt: String,
    /// Persist each run summary into [`AgentMemory`] under `run:{now_ms}`.
    pub persist_runs: bool,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            max_steps: 8,
            max_new_tokens: 256,
            system_prompt: DEFAULT_AGENT_SYSTEM_PROMPT.to_owned(),
            persist_runs: true,
        }
    }
}

impl AgentConfig {
    /// Validate that the configuration has usable, non-zero bounds.
    pub fn validate(&self) -> InferResult<()> {
        if self.max_steps == 0 {
            return Err(InferError::Agent(
                "max_steps must be greater than zero".to_owned(),
            ));
        }
        if self.max_new_tokens == 0 {
            return Err(InferError::Agent(
                "max_new_tokens must be greater than zero".to_owned(),
            ));
        }
        if self.system_prompt.trim().is_empty() {
            return Err(InferError::Agent(
                "system_prompt must not be empty".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Outcome of executing a single tool call during a step.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolObservation {
    /// Identifier of the originating tool call.
    pub call_id: String,
    /// Name of the invoked tool.
    pub tool_name: String,
    /// Whether the tool executed successfully.
    pub success: bool,
    /// Tool output or an `error: ...` description on failure.
    pub output: String,
}

/// One Plan → Act → Observe iteration.
#[derive(Debug, Clone, PartialEq)]
pub struct AgentStep {
    /// Zero-based step index.
    pub step: usize,
    /// Raw assistant reply that triggered this step.
    pub assistant_text: String,
    /// Tool calls parsed from the assistant reply.
    pub tool_calls: Vec<ToolCall>,
    /// Observations produced by executing the tool calls, in order.
    pub observations: Vec<ToolObservation>,
}

/// Why the agent loop terminated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentStopReason {
    /// The model produced a final answer with no tool calls.
    FinalAnswer,
    /// The configured maximum number of steps was exhausted.
    MaxStepsReached,
}

/// Complete result of an agent run.
#[derive(Debug, Clone, PartialEq)]
pub struct AgentRunResult {
    /// The user task that was executed.
    pub task: String,
    /// Final answer text (or the last assistant text on step exhaustion).
    pub final_answer: String,
    /// All executed steps in order.
    pub steps: Vec<AgentStep>,
    /// Reason the loop stopped.
    pub stop_reason: AgentStopReason,
    /// Number of tool calls that executed successfully.
    pub tool_calls_executed: usize,
    /// Number of tool calls that failed validation, sandbox checks, or execution.
    pub tool_calls_failed: usize,
}

/// Autonomous multi-step Plan → Act → Observe agent runtime.
pub struct AgentRuntime {
    tools: ToolRegistry,
    sandbox: SandboxPolicy,
    memory: AgentMemory,
    config: AgentConfig,
}

impl AgentRuntime {
    /// Create a runtime after validating the configuration.
    pub fn new(
        tools: ToolRegistry,
        sandbox: SandboxPolicy,
        memory: AgentMemory,
        config: AgentConfig,
    ) -> InferResult<Self> {
        config.validate()?;
        Ok(Self {
            tools,
            sandbox,
            memory,
            config,
        })
    }

    /// Access the registered tool registry.
    #[must_use]
    pub fn tools(&self) -> &ToolRegistry {
        &self.tools
    }

    /// Access the sandbox policy enforced on tool calls.
    #[must_use]
    pub fn sandbox(&self) -> &SandboxPolicy {
        &self.sandbox
    }

    /// Access the agent memory store.
    #[must_use]
    pub fn memory(&self) -> &AgentMemory {
        &self.memory
    }

    /// Mutably access the agent memory store.
    pub fn memory_mut(&mut self) -> &mut AgentMemory {
        &mut self.memory
    }

    /// Access the runtime configuration.
    #[must_use]
    pub fn config(&self) -> &AgentConfig {
        &self.config
    }

    /// Build the full system prompt with tool schemas and persistent memory context.
    #[must_use]
    pub fn build_system_prompt(&self) -> String {
        let mut prompt = self.config.system_prompt.clone();
        prompt.push_str("\n\nAvailable tools:\n");
        for def in self.tools.definitions() {
            let params = serde_json::to_string(&def.parameters.to_schema_json())
                .unwrap_or_else(|_| "{}".to_owned());
            let _ = writeln!(
                prompt,
                "- {}: {}\n  parameters: {}",
                def.name, def.description, params
            );
        }
        let memory = self.memory.render_context(8);
        if !memory.trim().is_empty() {
            prompt.push_str("\n\n[Persistent Memory]\n");
            prompt.push_str(&memory);
        }
        prompt
    }

    /// Execute the autonomous Plan → Act → Observe loop for `task`.
    pub fn run<M: AgentModel>(
        &mut self,
        model: &mut M,
        task: &str,
        now_ms: u64,
    ) -> InferResult<AgentRunResult> {
        self.config.validate()?;
        if task.trim().is_empty() {
            return Err(InferError::Agent("agent task must not be empty".to_owned()));
        }

        let mut messages = vec![
            ChatMessage::system(self.build_system_prompt()),
            ChatMessage::user(task),
        ];
        self.memory
            .record_short_term(MemoryKind::UserInput, task.to_owned(), now_ms);

        let mut steps = Vec::new();
        let mut final_answer = String::new();
        let mut last_text = String::new();
        let mut stop_reason = AgentStopReason::MaxStepsReached;
        let mut tool_calls_executed = 0usize;
        let mut tool_calls_failed = 0usize;

        for step_index in 0..self.config.max_steps {
            let reply = model.complete(&messages, self.config.max_new_tokens)?;
            let text = reply.trim().to_owned();
            let tool_calls = parse_tool_calls(&reply);

            if tool_calls.is_empty() {
                self.memory
                    .record_short_term(MemoryKind::AssistantReply, text.clone(), now_ms);
                steps.push(AgentStep {
                    step: step_index,
                    assistant_text: reply,
                    tool_calls: Vec::new(),
                    observations: Vec::new(),
                });
                final_answer = text;
                stop_reason = AgentStopReason::FinalAnswer;
                break;
            }

            self.memory
                .record_short_term(MemoryKind::Plan, reply.clone(), now_ms);
            messages.push(ChatMessage::assistant(reply.clone()));

            let observations = self.execute_tool_calls(
                &tool_calls,
                &mut messages,
                now_ms,
                &mut tool_calls_executed,
                &mut tool_calls_failed,
            );

            steps.push(AgentStep {
                step: step_index,
                assistant_text: reply,
                tool_calls,
                observations,
            });
            last_text = text;

            if step_index + 1 == self.config.max_steps {
                stop_reason = AgentStopReason::MaxStepsReached;
                final_answer.clone_from(&last_text);
                break;
            }
        }

        if stop_reason == AgentStopReason::MaxStepsReached && final_answer.is_empty() {
            final_answer = last_text;
        }

        if self.config.persist_runs {
            let summary = serde_json::json!({
                "task": task,
                "final_answer": &final_answer,
                "steps": steps.len(),
                "stop_reason": format!("{stop_reason:?}"),
                "tool_calls_executed": tool_calls_executed,
                "tool_calls_failed": tool_calls_failed,
            })
            .to_string();
            self.memory.remember(
                &format!("run:{now_ms}"),
                &summary,
                vec!["agent-run".to_owned()],
                now_ms,
            )?;
        }

        Ok(AgentRunResult {
            task: task.to_owned(),
            final_answer,
            steps,
            stop_reason,
            tool_calls_executed,
            tool_calls_failed,
        })
    }

    /// Execute each tool call, recording memory and observation messages.
    fn execute_tool_calls(
        &mut self,
        tool_calls: &[ToolCall],
        messages: &mut Vec<ChatMessage>,
        now_ms: u64,
        tool_calls_executed: &mut usize,
        tool_calls_failed: &mut usize,
    ) -> Vec<ToolObservation> {
        let mut observations = Vec::new();
        for call in tool_calls {
            let call_json = serde_json::json!({
                "id": &call.id,
                "name": &call.name,
                "arguments": &call.arguments,
            })
            .to_string();
            self.memory
                .record_short_term(MemoryKind::ToolCall, call_json, now_ms);

            let (success, output) = match self.tools.execute(call, &self.sandbox) {
                Ok(output) => {
                    *tool_calls_executed += 1;
                    (true, output)
                }
                Err(err) => {
                    *tool_calls_failed += 1;
                    (false, format!("error: {err}"))
                }
            };

            self.memory.record_short_term(
                MemoryKind::ToolObservation,
                format!("{} -> {output}", call.name),
                now_ms,
            );

            let obs_json = serde_json::json!({
                "tool_call_id": &call.id,
                "tool": &call.name,
                "success": success,
                "output": &output,
            })
            .to_string();
            messages.push(ChatMessage::tool(obs_json));

            observations.push(ToolObservation {
                call_id: call.id.clone(),
                tool_name: call.name.clone(),
                success,
                output,
            });
        }
        observations
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use bitos_ai_tokenizer::ChatRole;
    use serde_json::Value;

    use super::*;
    use crate::agent::builtin::register_builtin_tools;
    use crate::agent::tools::JsonFunctionTool;
    use crate::structured::JsonSchema;

    struct ScriptedModel {
        replies: VecDeque<String>,
        seen: Vec<Vec<ChatMessage>>,
    }

    impl ScriptedModel {
        fn new(replies: impl IntoIterator<Item = impl Into<String>>) -> Self {
            Self {
                replies: replies.into_iter().map(Into::into).collect(),
                seen: Vec::new(),
            }
        }
    }

    impl AgentModel for ScriptedModel {
        fn complete(
            &mut self,
            messages: &[ChatMessage],
            _max_new_tokens: usize,
        ) -> InferResult<String> {
            self.seen.push(messages.to_vec());
            self.replies
                .pop_front()
                .ok_or_else(|| InferError::Agent("scripted model exhausted".to_owned()))
        }
    }

    fn text_schema() -> JsonSchema {
        JsonSchema::Object {
            properties: vec![("text".to_owned(), JsonSchema::string())],
            required: vec!["text".to_owned()],
        }
    }

    fn register_string_tool(
        registry: &mut ToolRegistry,
        name: &str,
        description: &str,
        schema: JsonSchema,
        handler: impl Fn(&Value) -> InferResult<String> + Send + Sync + 'static,
    ) {
        let tool = JsonFunctionTool::new(name, description, schema, handler)
            .expect("tool registration should succeed");
        registry
            .register(Box::new(tool))
            .expect("register should succeed");
    }

    fn temp_memory_path(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        std::env::temp_dir().join(format!(
            "bitos-agent-{tag}-{}-{nanos}.json",
            std::process::id()
        ))
    }

    fn permissive_sandbox() -> SandboxPolicy {
        SandboxPolicy::default().allow_custom_tools()
    }

    fn build_standard_registry() -> ToolRegistry {
        let mut registry = ToolRegistry::new();
        register_string_tool(
            &mut registry,
            "echo",
            "Echo the provided text",
            text_schema(),
            |args| {
                let text = args
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| InferError::Agent("missing `text`".to_owned()))?;
                Ok(text.to_owned())
            },
        );
        register_string_tool(
            &mut registry,
            "uppercase",
            "Uppercase the provided text",
            text_schema(),
            |args| {
                let text = args
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| InferError::Agent("missing `text`".to_owned()))?;
                Ok(text.to_uppercase())
            },
        );
        registry
    }

    fn assert_short_term_contains(memory: &AgentMemory, expected: &[(MemoryKind, &str)]) {
        let entries = memory.short_term.entries();
        for (kind, needle) in expected {
            assert!(
                entries
                    .iter()
                    .any(|e| e.kind == *kind && e.content.contains(needle)),
                "short-term memory should contain {kind:?} with `{needle}`; got: {entries:?}"
            );
        }
    }

    #[test]
    fn multi_step_plan_act_observe_workflow() {
        let path = temp_memory_path("multi");
        let registry = build_standard_registry();
        let memory = AgentMemory::new(16, Some(path.clone())).expect("memory init");
        let config = AgentConfig::default();
        let mut runtime = AgentRuntime::new(registry, permissive_sandbox(), memory, config)
            .expect("runtime init");

        let mut model = ScriptedModel::new([
            "Plan: echo the greeting\n<tool_call>{\"name\":\"echo\",\"arguments\":{\"text\":\"hello\"}}</tool_call>",
            "<tool_call>{\"name\":\"uppercase\",\"arguments\":{\"text\":\"hello\"}}</tool_call>",
            "The result is HELLO.",
        ]);

        let result = runtime
            .run(&mut model, "echo and uppercase hello", 1000)
            .expect("run should succeed");

        assert_eq!(result.stop_reason, AgentStopReason::FinalAnswer);
        assert_eq!(result.final_answer, "The result is HELLO.");
        assert_eq!(result.steps.len(), 3);
        assert_eq!(result.steps[0].observations.len(), 1);
        assert_eq!(result.steps[0].observations[0].output, "hello");
        assert_eq!(result.steps[1].observations.len(), 1);
        assert_eq!(result.steps[1].observations[0].output, "HELLO");
        assert_eq!(result.tool_calls_executed, 2);
        assert_eq!(result.tool_calls_failed, 0);

        assert_eq!(model.seen.len(), 3);
        let third_prompt = &model.seen[2];
        assert!(
            third_prompt
                .iter()
                .any(|m| { m.role == ChatRole::Tool && m.content.contains("HELLO") })
        );

        assert_short_term_contains(
            runtime.memory(),
            &[
                (MemoryKind::UserInput, "echo and uppercase hello"),
                (MemoryKind::Plan, "Plan: echo the greeting"),
                (MemoryKind::ToolCall, "\"name\":\"echo\""),
                (MemoryKind::ToolObservation, "echo -> hello"),
                (MemoryKind::ToolObservation, "uppercase -> HELLO"),
                (MemoryKind::AssistantReply, "The result is HELLO."),
            ],
        );

        let record = runtime
            .memory()
            .recall("run:1000")
            .expect("run summary persisted");
        assert!(record.content.contains("echo and uppercase hello"));
        assert!(record.content.contains("The result is HELLO."));

        let reloaded = AgentMemory::new(16, Some(path.clone())).expect("memory reload");
        let loaded = reloaded
            .recall("run:1000")
            .expect("persisted record loaded");
        assert!(loaded.content.contains("The result is HELLO."));

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn recovers_from_unknown_tool_and_tool_failure() {
        let registry = build_standard_registry();
        let memory = AgentMemory::in_memory(16).expect("memory init");
        let mut runtime = AgentRuntime::new(
            registry,
            permissive_sandbox(),
            memory,
            AgentConfig::default(),
        )
        .expect("runtime init");

        let mut model = ScriptedModel::new([
            "<tool_call>{\"name\":\"missing\",\"arguments\":{}}</tool_call>",
            "The tool call failed with an error, so here is my answer.",
        ]);

        let result = runtime
            .run(&mut model, "try an unknown tool", 2000)
            .expect("run should recover");

        assert_eq!(result.stop_reason, AgentStopReason::FinalAnswer);
        assert_eq!(result.tool_calls_executed, 0);
        assert_eq!(result.tool_calls_failed, 1);
        assert_eq!(result.steps.len(), 2);
        let obs = &result.steps[0].observations[0];
        assert!(!obs.success);
        assert!(obs.output.contains("error"));
        assert!(result.final_answer.contains("answer"));
    }

    #[test]
    fn sandbox_denial_becomes_failed_observation() {
        let registry = build_standard_registry();
        let memory = AgentMemory::in_memory(16).expect("memory init");
        let mut runtime = AgentRuntime::new(
            registry,
            SandboxPolicy::default(),
            memory,
            AgentConfig::default(),
        )
        .expect("runtime init");

        let mut model = ScriptedModel::new([
            "<tool_call>{\"name\":\"echo\",\"arguments\":{\"text\":\"hi\"}}</tool_call>",
            "Tool was denied by sandbox; final answer.",
        ]);

        let result = runtime
            .run(&mut model, "call echo under default sandbox", 2500)
            .expect("run should recover");

        assert_eq!(result.stop_reason, AgentStopReason::FinalAnswer);
        assert_eq!(result.tool_calls_executed, 0);
        assert_eq!(result.tool_calls_failed, 1);
        let obs = &result.steps[0].observations[0];
        assert!(!obs.success);
        assert!(obs.output.contains("error"));
    }

    #[test]
    fn stops_at_max_steps() {
        let registry = build_standard_registry();
        let memory = AgentMemory::in_memory(16).expect("memory init");
        let config = AgentConfig {
            max_steps: 2,
            ..AgentConfig::default()
        };
        let mut runtime = AgentRuntime::new(registry, permissive_sandbox(), memory, config)
            .expect("runtime init");

        let mut model = ScriptedModel::new([
            "step one\n<tool_call>{\"name\":\"echo\",\"arguments\":{\"text\":\"a\"}}</tool_call>",
            "step two\n<tool_call>{\"name\":\"echo\",\"arguments\":{\"text\":\"b\"}}</tool_call>",
        ]);

        let result = runtime
            .run(&mut model, "loop forever", 3000)
            .expect("run should stop at max steps");

        assert_eq!(result.stop_reason, AgentStopReason::MaxStepsReached);
        assert_eq!(result.steps.len(), 2);
        assert_eq!(result.tool_calls_executed, 2);
        assert_eq!(result.tool_calls_failed, 0);
        assert!(result.final_answer.contains("step two"));
    }

    #[test]
    fn system_prompt_includes_tools_and_memory_and_validates_inputs() {
        let registry = build_standard_registry();
        let mut memory = AgentMemory::in_memory(16).expect("memory init");
        memory
            .remember("user_name", "Alice", vec!["profile".to_owned()], 4000)
            .expect("remember should succeed");
        let runtime = AgentRuntime::new(
            registry,
            permissive_sandbox(),
            memory,
            AgentConfig::default(),
        )
        .expect("runtime init");

        let prompt = runtime.build_system_prompt();
        assert!(prompt.contains("echo"));
        assert!(prompt.contains("Echo the provided text"));
        assert!(prompt.contains("parameters:"));
        assert!(prompt.contains("user_name"));
        assert!(prompt.contains("Alice"));
        assert!(prompt.contains("[Persistent Memory]"));

        let invalid_steps = AgentConfig {
            max_steps: 0,
            ..AgentConfig::default()
        };
        assert!(invalid_steps.validate().is_err());
        let invalid_tokens = AgentConfig {
            max_new_tokens: 0,
            ..AgentConfig::default()
        };
        assert!(invalid_tokens.validate().is_err());
        let invalid_prompt = AgentConfig {
            system_prompt: "   ".to_owned(),
            ..AgentConfig::default()
        };
        assert!(invalid_prompt.validate().is_err());

        let mut runtime = runtime;
        let mut model = ScriptedModel::new(["unused"]);
        let empty_task = runtime
            .run(&mut model, "   ", 5000)
            .expect_err("empty task must fail");
        assert!(
            empty_task
                .to_string()
                .contains("agent task must not be empty")
        );
    }

    #[test]
    fn schema_validation_failure_is_observation_and_loop_continues() {
        let registry = build_standard_registry();
        let memory = AgentMemory::in_memory(16).expect("memory init");
        let mut runtime = AgentRuntime::new(
            registry,
            permissive_sandbox(),
            memory,
            AgentConfig::default(),
        )
        .expect("runtime init");

        let mut model = ScriptedModel::new([
            "<tool_call>{\"name\":\"echo\",\"arguments\":{}}</tool_call>",
            "Schema validation failed; answering anyway.",
        ]);

        let result = runtime
            .run(&mut model, "call echo without text", 6000)
            .expect("loop should continue after schema failure");

        assert_eq!(result.stop_reason, AgentStopReason::FinalAnswer);
        assert_eq!(result.steps.len(), 2);
        assert_eq!(result.tool_calls_executed, 0);
        assert_eq!(result.tool_calls_failed, 1);
        let obs = &result.steps[0].observations[0];
        assert!(!obs.success);
        assert!(obs.output.contains("error"));
        assert_eq!(
            result.final_answer,
            "Schema validation failed; answering anyway."
        );
    }

    #[cfg(unix)]
    #[test]
    fn builtin_tool_loop_writes_reads_denies_delete_and_recovers() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let workspace = std::env::temp_dir().join(format!(
            "bitos-agent-runtime-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&workspace).expect("create temp workspace");
        let policy = SandboxPolicy::new(&workspace)
            .expect("sandbox init")
            .allow_file_read()
            .allow_file_write()
            .allow_shell(["cat"]);
        let note_path = policy.workspace_root.join("note.txt");
        let note_path_str = note_path.to_string_lossy().into_owned();

        let mut registry = ToolRegistry::new();
        register_builtin_tools(&mut registry).expect("register builtin tools");
        let memory = AgentMemory::in_memory(16).expect("memory init");
        let mut runtime = AgentRuntime::new(registry, policy, memory, AgentConfig::default())
            .expect("runtime init");

        let write_call = serde_json::json!({
            "name": "file",
            "arguments": {"action": "write", "path": "note.txt", "content": "hello sandbox"}
        });
        let cat_call = serde_json::json!({
            "name": "shell",
            "arguments": {"program": "cat", "args": [note_path_str]}
        });
        let rm_call = serde_json::json!({
            "name": "shell",
            "arguments": {"program": "rm", "args": [note_path_str]}
        });

        let mut model = ScriptedModel::new([
            format!("Plan: write the note.\n<tool_call>{write_call}</tool_call>"),
            format!("<tool_call>{cat_call}</tool_call>"),
            format!("<tool_call>{rm_call}</tool_call>"),
            "The note says hello sandbox; deletion was denied so the file remains.".to_owned(),
        ]);

        let result = runtime
            .run(&mut model, "write, read, then try to delete note.txt", 7000)
            .expect("run should succeed");

        assert_eq!(result.stop_reason, AgentStopReason::FinalAnswer);
        assert_eq!(result.steps.len(), 4);
        assert_eq!(result.tool_calls_executed, 2);
        assert_eq!(result.tool_calls_failed, 1);
        assert_eq!(
            result.final_answer,
            "The note says hello sandbox; deletion was denied so the file remains."
        );

        let write_obs = &result.steps[0].observations[0];
        assert_eq!(write_obs.tool_name, "file");
        assert!(write_obs.success);
        assert!(write_obs.output.contains("wrote"), "{write_obs:?}");

        let cat_obs = &result.steps[1].observations[0];
        assert_eq!(cat_obs.tool_name, "shell");
        assert!(cat_obs.success);
        assert_eq!(cat_obs.output, "hello sandbox");

        let rm_obs = &result.steps[2].observations[0];
        assert_eq!(rm_obs.tool_name, "shell");
        assert!(!rm_obs.success);
        assert!(rm_obs.output.contains("error"), "{rm_obs:?}");
        assert!(
            rm_obs.output.contains("not allowed by sandbox"),
            "{rm_obs:?}"
        );

        assert_eq!(
            std::fs::read_to_string(&note_path).expect("note file should remain"),
            "hello sandbox"
        );
        let _ = std::fs::remove_dir_all(&workspace);
    }
}
