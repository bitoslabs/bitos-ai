//! `bitos-ai agent` runtime wiring: sandboxed tools, memory, and local/remote/Nostr models (T-11.3).

use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use bitos_ai_infer::InferError;
use bitos_ai_infer::agent::builtin::{FileTool, ShellTool, WebTool};
use bitos_ai_infer::agent::memory::AgentMemory;
use bitos_ai_infer::agent::model::LocalAgentModel;
use bitos_ai_infer::agent::runtime::{AgentConfig, AgentModel, AgentRunResult, AgentRuntime};
use bitos_ai_infer::agent::sandbox::SandboxPolicy;
use bitos_ai_infer::agent::tools::{ToolRegistry, register_json_tools};
use bitos_ai_infer::sampler::SamplingConfig;
use bitos_ai_net::nostr::agent_model::NostrAgentModel;
use bitos_ai_net::nostr::agent_tool::NostrTool;
use bitos_ai_net::nostr::{
    DvmClient, InMemoryRelayBus, NostrKeypair, RelayPool, WebSocketRelayTransport,
};
use bitos_ai_tokenizer::ChatMessage;

use crate::chat::{ChatBackend, RemoteChatBackend, validate_sampling_args};
use crate::cli::{AgentArgs, RuntimeModeArg};
use crate::model_io::{LoadedTokenizer, load_local_model};

/// Adapts an existing streaming [`ChatBackend`] (remote OpenAI-compatible endpoint) to [`AgentModel`].
struct ChatBackendAgentModel<B: ChatBackend + Send> {
    backend: B,
}

impl<B: ChatBackend + Send> AgentModel for ChatBackendAgentModel<B> {
    fn complete(
        &mut self,
        messages: &[ChatMessage],
        _max_new_tokens: usize,
    ) -> bitos_ai_infer::InferResult<String> {
        let mut noop = |_delta: &str| -> anyhow::Result<()> { Ok(()) };
        self.backend
            .stream_reply(messages, &mut noop)
            .map_err(|err| InferError::Agent(format!("remote model error: {err}")))
    }
}

fn parse_csv(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(|item| item.trim().to_owned())
        .filter(|item| !item.is_empty())
        .collect()
}

fn parse_relay_csv(raw: Option<&str>) -> Vec<String> {
    parse_csv(raw.unwrap_or(""))
}

fn resolve_workspace(args: &AgentArgs) -> Result<PathBuf> {
    let workspace = match &args.workspace {
        Some(path) => path.clone(),
        None => std::env::current_dir().context("failed to determine current directory")?,
    };
    std::fs::create_dir_all(&workspace)
        .with_context(|| format!("failed to create agent workspace {}", workspace.display()))?;
    workspace
        .canonicalize()
        .with_context(|| format!("failed to resolve agent workspace {}", workspace.display()))
}

fn nostr_keys() -> Result<NostrKeypair> {
    // Rule #13: never log the `nsec` private key read from the environment.
    if let Ok(nsec) = std::env::var("BITOS_AI_NOSTR_NSEC")
        && !nsec.trim().is_empty()
    {
        return NostrKeypair::from_nsec(nsec.trim()).context("invalid BITOS_AI_NOSTR_NSEC");
    }
    Ok(NostrKeypair::generate_seeded(77))
}

fn collect_json_command_programs(value: &serde_json::Value, out: &mut Vec<String>) {
    match value {
        serde_json::Value::Object(map) => {
            if let Some(serde_json::Value::Array(commands)) = map.get("command")
                && let Some(program) = commands.first().and_then(serde_json::Value::as_str)
                && !program.trim().is_empty()
            {
                out.push(program.trim().to_owned());
            }
            for child in map.values() {
                collect_json_command_programs(child, out);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                collect_json_command_programs(item, out);
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_lines)]
fn build_tool_runtime(args: &AgentArgs) -> Result<AgentRuntime> {
    if args.max_steps == 0 {
        bail!("--max-steps must be > 0");
    }
    if args.max_tokens == 0 {
        bail!("--max-tokens must be > 0");
    }
    let workspace = resolve_workspace(args)?;
    let mut registry = ToolRegistry::new();
    let mut sandbox =
        SandboxPolicy::new(&workspace).context("failed to initialize agent sandbox")?;
    let allowed_commands = parse_csv(&args.allowed_commands);
    let allowed_hosts = parse_csv(&args.allowed_hosts);

    let tool_tokens = parse_csv(&args.tools);
    if tool_tokens.is_empty() {
        bail!("--tools must list at least one tool");
    }

    let mut need_shell = false;
    let mut need_custom = false;
    let mut extra_commands = Vec::new();

    for raw_token in tool_tokens {
        let lower = raw_token.to_ascii_lowercase();
        match lower.as_str() {
            "file" => {
                sandbox.allow_file_read = true;
                sandbox.allow_file_write = true;
                registry
                    .register(Box::new(FileTool::new()))
                    .context("failed to register `file` tool")?;
            }
            "shell" => {
                sandbox.allow_shell = true;
                need_shell = true;
                registry
                    .register(Box::new(ShellTool::new()))
                    .context("failed to register `shell` tool")?;
            }
            "web" => {
                sandbox.allow_network = true;
                sandbox.allowed_hosts.clone_from(&allowed_hosts);
                registry
                    .register(Box::new(WebTool::new()))
                    .context("failed to register `web` tool")?;
            }
            "nostr" => {
                sandbox.allow_nostr = true;
                let keys = nostr_keys()?;
                let relay_urls = parse_relay_csv(args.relays.as_deref());
                if relay_urls.is_empty() {
                    let pool = RelayPool::new(
                        vec!["wss://relay.bitos.local".to_owned()],
                        InMemoryRelayBus::new(),
                    )
                    .context("failed to initialize Nostr tool relay pool")?;
                    registry
                        .register(Box::new(NostrTool::new(keys, pool)))
                        .context("failed to register `nostr` tool")?;
                } else {
                    let transport = WebSocketRelayTransport::new(relay_urls.clone())
                        .context("failed to configure Nostr WebSocket transport")?;
                    let pool = RelayPool::new(relay_urls, transport)
                        .context("failed to initialize Nostr tool relay pool")?;
                    registry
                        .register(Box::new(NostrTool::new(keys, pool)))
                        .context("failed to register `nostr` tool")?;
                }
            }
            _ => {
                let path_hint = raw_token
                    .strip_prefix("json:")
                    .or_else(|| raw_token.strip_prefix("mcp:"));
                let is_json_path = path_hint.is_some()
                    || Path::new(&lower)
                        .extension()
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"));
                if !is_json_path {
                    bail!("unknown agent tool `{raw_token}`");
                }
                let path_str = path_hint.unwrap_or(raw_token.as_str());
                let path = Path::new(path_str);
                let json = std::fs::read_to_string(path).with_context(|| {
                    format!("failed to read custom tool spec {}", path.display())
                })?;
                if let Ok(value) = serde_json::from_str::<serde_json::Value>(&json) {
                    collect_json_command_programs(&value, &mut extra_commands);
                }
                let count = register_json_tools(&mut registry, &json).with_context(|| {
                    format!("failed to register JSON tools from {}", path.display())
                })?;
                if count == 0 {
                    bail!("no tools found in {}", path.display());
                }
                need_custom = true;
            }
        }
    }

    if need_shell || need_custom {
        sandbox.allow_shell = true;
        let mut commands = allowed_commands;
        commands.extend(extra_commands);
        commands.sort();
        commands.dedup();
        sandbox.allowed_commands = commands;
    }
    if need_custom {
        sandbox.allow_custom_tools = true;
    }
    if sandbox.allow_network && sandbox.allowed_hosts.is_empty() {
        bail!("--allowed-hosts must not be empty when the `web` tool is enabled");
    }
    if sandbox.allow_shell && sandbox.allowed_commands.is_empty() {
        bail!("--allowed-commands must not be empty when `shell` or custom tools are enabled");
    }

    let memory_path = match &args.memory {
        Some(path) => path.clone(),
        None => workspace.join(".bitos-agent-memory.json"),
    };
    let memory =
        AgentMemory::new(64, Some(memory_path)).context("failed to initialize agent memory")?;
    let config = AgentConfig {
        max_steps: args.max_steps,
        max_new_tokens: args.max_tokens,
        ..AgentConfig::default()
    };
    AgentRuntime::new(registry, sandbox, memory, config)
        .context("failed to initialize agent runtime")
}

fn build_local_model(args: &AgentArgs) -> Result<LocalAgentModel<LoadedTokenizer>> {
    let loaded = load_local_model(
        args.model.as_deref(),
        args.tokenizer.as_deref(),
        "bitos-nano-local",
    )?;
    let sampling = SamplingConfig {
        temperature: 0.0,
        top_p: 0.9,
        top_k: args.top_k,
        min_p: args.min_p,
        repetition_penalty: args.repetition_penalty,
        max_new_tokens: args.max_tokens,
        seed: 42,
        ..SamplingConfig::default()
    };
    let model = loaded.model.inference_model();
    LocalAgentModel::new(model, loaded.tokenizer, sampling)
        .context("failed to initialize local agent model")
}

fn build_remote_backend(args: &AgentArgs, model_name: &str) -> RemoteChatBackend {
    let endpoint = args
        .endpoint
        .clone()
        .unwrap_or_else(|| "http://127.0.0.1:8080".to_owned());
    let api_key = std::env::var("BITOS_AI_API_KEY").ok();
    RemoteChatBackend::new(
        endpoint,
        model_name.to_owned(),
        0.0,
        0.9,
        args.top_k,
        args.min_p,
        args.repetition_penalty,
        args.max_tokens,
        api_key,
    )
}

fn execute_agent_tasks<M: AgentModel, W: Write>(
    runtime: &mut AgentRuntime,
    model: &mut M,
    tasks: &[String],
    start_ms: u64,
    writer: &mut W,
) -> Result<Vec<AgentRunResult>> {
    let mut results = Vec::with_capacity(tasks.len());
    for (idx, task) in tasks.iter().enumerate() {
        let now_ms = start_ms.saturating_add(idx as u64);
        let result = runtime
            .run(model, task, now_ms)
            .context("agent task execution failed")?;
        writeln!(writer, "Task: {}", result.task)?;
        for step in &result.steps {
            for observation in &step.observations {
                writeln!(
                    writer,
                    "  step {}: {} -> {}",
                    step.step,
                    observation.tool_name,
                    if observation.success { "ok" } else { "error" }
                )?;
            }
        }
        writeln!(writer, "Final answer: {}", result.final_answer)?;
        writeln!(
            writer,
            "Stop: {:?} (steps={}, tools ok={}, failed={})",
            result.stop_reason,
            result.steps.len(),
            result.tool_calls_executed,
            result.tool_calls_failed
        )?;
        results.push(result);
    }
    Ok(results)
}

fn read_tasks(args: &AgentArgs) -> Result<Vec<String>> {
    if let Some(task) = &args.task {
        if task.trim().is_empty() {
            bail!("--task must not be empty");
        }
        return Ok(vec![task.trim().to_owned()]);
    }
    let stdin = io::stdin();
    let mut tasks = Vec::new();
    for line in stdin.lock().lines() {
        let line = line.context("failed to read agent task from stdin")?;
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            tasks.push(trimmed.to_owned());
        }
    }
    if tasks.is_empty() {
        bail!("no agent task provided (use --task or pipe one task per line on stdin)");
    }
    Ok(tasks)
}

/// Entry point for `bitos-ai agent` wired from `main.rs`.
pub fn run_agent(args: &AgentArgs) -> Result<()> {
    validate_sampling_args(args.min_p, args.repetition_penalty)?;
    let mut runtime = build_tool_runtime(args)?;
    let model_name = args.model.as_ref().map_or_else(
        || {
            match args.mode {
                RuntimeModeArg::Local => "bitos-nano-local",
                RuntimeModeArg::Remote => "bitos-remote",
                RuntimeModeArg::Nostr => "bitos-dvm-nano",
            }
            .to_owned()
        },
        |path| path.display().to_string(),
    );
    let tools = runtime.tools().names().join(",");
    println!(
        "BitOS Agent [mode={:?}, model={model_name}, tools={tools}]:",
        args.mode
    );

    let tasks = read_tasks(args)?;
    let start_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_millis() as u64);
    let mut stdout = io::stdout();

    match args.mode {
        RuntimeModeArg::Local => {
            let mut model = build_local_model(args)?;
            let _ = execute_agent_tasks(&mut runtime, &mut model, &tasks, start_ms, &mut stdout)?;
        }
        RuntimeModeArg::Remote => {
            let backend = build_remote_backend(args, &model_name);
            let mut model = ChatBackendAgentModel { backend };
            let _ = execute_agent_tasks(&mut runtime, &mut model, &tasks, start_ms, &mut stdout)?;
        }
        RuntimeModeArg::Nostr => {
            let keys = nostr_keys()?;
            let relay_urls = parse_relay_csv(args.relays.as_deref());
            if relay_urls.is_empty() {
                let pool = RelayPool::new(
                    vec!["wss://relay.bitos.local".to_owned()],
                    InMemoryRelayBus::new(),
                )
                .context("failed to initialize Nostr DVM agent pool")?;
                let client = DvmClient::new(keys, pool);
                let mut model = NostrAgentModel::new(client, model_name.clone(), args.npub.clone())
                    .with_polling(200, 5);
                let _ =
                    execute_agent_tasks(&mut runtime, &mut model, &tasks, start_ms, &mut stdout)?;
            } else {
                let transport = WebSocketRelayTransport::new(relay_urls.clone())
                    .context("failed to configure Nostr WebSocket transport")?;
                let pool = RelayPool::new(relay_urls, transport)
                    .context("failed to initialize Nostr DVM agent pool")?;
                let client = DvmClient::new(keys, pool);
                let mut model = NostrAgentModel::new(client, model_name.clone(), args.npub.clone())
                    .with_polling(200, 5);
                let _ =
                    execute_agent_tasks(&mut runtime, &mut model, &tasks, start_ms, &mut stdout)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    struct ScriptedModel {
        replies: VecDeque<String>,
    }

    impl ScriptedModel {
        fn new(replies: impl IntoIterator<Item = &'static str>) -> Self {
            Self {
                replies: replies.into_iter().map(ToOwned::to_owned).collect(),
            }
        }
    }

    impl AgentModel for ScriptedModel {
        fn complete(
            &mut self,
            _messages: &[ChatMessage],
            _max_new_tokens: usize,
        ) -> bitos_ai_infer::InferResult<String> {
            self.replies
                .pop_front()
                .ok_or_else(|| InferError::Agent("scripted model exhausted".into()))
        }
    }

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        std::env::temp_dir().join(format!(
            "bitos-cli-agent-{tag}-{}-{nanos}",
            std::process::id()
        ))
    }

    fn base_args(workspace: &Path) -> AgentArgs {
        AgentArgs {
            model: None,
            tokenizer: None,
            tools: "file".to_owned(),
            mode: RuntimeModeArg::Local,
            task: None,
            max_steps: 6,
            max_tokens: 128,
            workspace: Some(workspace.to_path_buf()),
            memory: Some(workspace.join("memory.json")),
            endpoint: None,
            npub: None,
            relays: None,
            allowed_commands: "echo,ls,cat,pwd".to_owned(),
            allowed_hosts: "localhost,127.0.0.1".to_owned(),
            top_k: 40,
            min_p: 0.05,
            repetition_penalty: 1.1,
        }
    }

    #[test]
    fn agent_cli_executes_multi_step_file_workflow_and_persists_memory() {
        let workspace = unique_temp_dir("workflow");
        let args = base_args(&workspace);
        let mut runtime = build_tool_runtime(&args).unwrap();
        assert_eq!(runtime.tools().names(), vec!["file".to_owned()]);
        assert!(runtime.sandbox().allow_file_read);
        assert!(runtime.sandbox().allow_file_write);
        assert!(!runtime.sandbox().allow_shell);
        assert!(!runtime.sandbox().allow_network);

        let mut model = ScriptedModel::new([
            "Plan: write then read the file.\n<tool_call>{\"name\":\"file\",\"arguments\":{\"action\":\"write\",\"path\":\"note.txt\",\"content\":\"hello agent\"}}</tool_call>",
            "<tool_call>{\"name\":\"file\",\"arguments\":{\"action\":\"read\",\"path\":\"note.txt\"}}</tool_call>",
            "Final answer: note contains hello agent",
        ]);
        let tasks = vec!["Create and verify note.txt".to_owned()];
        let mut out = Vec::new();
        let results =
            execute_agent_tasks(&mut runtime, &mut model, &tasks, 1_000, &mut out).unwrap();

        assert_eq!(results.len(), 1);
        assert_eq!(
            results[0].stop_reason,
            bitos_ai_infer::agent::runtime::AgentStopReason::FinalAnswer
        );
        assert_eq!(results[0].steps.len(), 3);
        assert_eq!(results[0].tool_calls_executed, 2);
        assert_eq!(results[0].tool_calls_failed, 0);
        assert!(results[0].steps[0].observations[0].success);
        assert_eq!(results[0].steps[1].observations[0].output, "hello agent");
        assert_eq!(
            std::fs::read_to_string(workspace.join("note.txt")).unwrap(),
            "hello agent"
        );

        let rendered = String::from_utf8(out).unwrap();
        assert!(rendered.contains("Final answer: note contains hello agent"));
        assert!(rendered.contains("file -> ok"));

        let reloaded = AgentMemory::new(8, Some(workspace.join("memory.json"))).unwrap();
        let record = reloaded.recall("run:1000").unwrap();
        assert!(record.content.contains("Create and verify note.txt"));
        assert!(
            record
                .content
                .contains("Final answer: note contains hello agent")
        );
        assert!(record.tags.contains(&"agent-run".to_owned()));

        let _ = std::fs::remove_dir_all(&workspace);
    }

    #[test]
    fn agent_cli_configures_sandboxed_tools_and_rejects_invalid_specs() {
        let workspace = unique_temp_dir("tools");
        let mut args = base_args(&workspace);
        args.tools = "file,shell,web,nostr".to_owned();
        let runtime = build_tool_runtime(&args).unwrap();
        assert_eq!(
            runtime.tools().names(),
            vec!["file", "nostr", "shell", "web"]
        );
        let sandbox = runtime.sandbox();
        assert!(sandbox.allow_file_read && sandbox.allow_file_write);
        assert!(sandbox.allow_shell && sandbox.allow_network && sandbox.allow_nostr);
        assert!(!sandbox.allow_custom_tools);
        assert!(sandbox.allowed_commands.contains(&"echo".to_owned()));
        assert!(sandbox.allowed_hosts.contains(&"127.0.0.1".to_owned()));

        let mut file_only = base_args(&workspace);
        file_only.tools = "file".to_owned();
        let runtime = build_tool_runtime(&file_only).unwrap();
        assert_eq!(runtime.tools().names(), vec!["file".to_owned()]);
        assert!(!runtime.sandbox().allow_shell);
        assert!(!runtime.sandbox().allow_network);
        assert!(!runtime.sandbox().allow_nostr);

        let spec_path = workspace.join("custom-tools.json");
        std::fs::write(
            &spec_path,
            r#"[{"name":"custom_echo","description":"echo arguments","parameters":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]},"command":["echo"]}]"#,
        )
        .unwrap();
        let mut custom_args = base_args(&workspace);
        custom_args.tools = format!("file,json:{}", spec_path.display());
        let runtime = build_tool_runtime(&custom_args).unwrap();
        assert_eq!(runtime.tools().names(), vec!["custom_echo", "file"]);
        assert!(runtime.sandbox().allow_custom_tools);
        assert!(
            runtime
                .sandbox()
                .allowed_commands
                .contains(&"echo".to_owned())
        );

        let mut bad_tool = base_args(&workspace);
        bad_tool.tools = "unknown".to_owned();
        assert!(build_tool_runtime(&bad_tool).is_err());

        let mut empty_tools = base_args(&workspace);
        empty_tools.tools = ",".to_owned();
        assert!(build_tool_runtime(&empty_tools).is_err());

        let mut zero_steps = base_args(&workspace);
        zero_steps.max_steps = 0;
        assert!(build_tool_runtime(&zero_steps).is_err());

        let mut live_nostr = base_args(&workspace);
        live_nostr.tools = "nostr".to_owned();
        live_nostr.relays = Some(" ws://127.0.0.1:9 , ".to_owned());
        let runtime = build_tool_runtime(&live_nostr).unwrap();
        assert_eq!(runtime.tools().names(), vec!["nostr".to_owned()]);
        assert!(runtime.sandbox().allow_nostr);

        let mut bad_relay = base_args(&workspace);
        bad_relay.tools = "nostr".to_owned();
        bad_relay.relays = Some("not-a-relay".to_owned());
        assert!(build_tool_runtime(&bad_relay).is_err());

        let _ = std::fs::remove_dir_all(&workspace);
    }

    #[test]
    fn run_agent_rejects_invalid_nostr_relay_url() {
        let workspace = unique_temp_dir("bad-relay");
        let mut args = base_args(&workspace);
        args.tools = "file".to_owned();
        args.mode = RuntimeModeArg::Nostr;
        args.task = Some("hi".to_owned());
        args.relays = Some("not-a-relay".to_owned());
        assert!(run_agent(&args).is_err());
        let _ = std::fs::remove_dir_all(&workspace);
    }

    #[test]
    fn run_agent_rejects_invalid_sampling_options() {
        let workspace = unique_temp_dir("bad-sampling");
        let mut args = base_args(&workspace);
        args.task = Some("hi".to_owned());
        args.min_p = -0.1;
        let err = run_agent(&args).unwrap_err();
        assert!(err.to_string().contains("--min-p"), "{err}");

        let mut args = base_args(&workspace);
        args.task = Some("hi".to_owned());
        args.repetition_penalty = 0.0;
        let err = run_agent(&args).unwrap_err();
        assert!(err.to_string().contains("--repetition-penalty"), "{err}");

        let _ = std::fs::remove_dir_all(&workspace);
    }

    #[test]
    fn agent_local_and_remote_models_apply_extended_sampling_options() {
        let workspace = unique_temp_dir("sampling");
        let mut args = base_args(&workspace);
        args.top_k = 0;
        args.min_p = 0.1;
        args.repetition_penalty = 1.3;
        args.max_tokens = 77;

        let local = build_local_model(&args).unwrap();
        let sampling = local.sampling();
        assert!(sampling.temperature.abs() < 1e-6);
        assert!((sampling.top_p - 0.9).abs() < 1e-6);
        assert_eq!(sampling.top_k, 0);
        assert!((sampling.min_p - 0.1).abs() < 1e-6);
        assert!((sampling.repetition_penalty - 1.3).abs() < 1e-6);
        assert_eq!(sampling.max_new_tokens, 77);

        let remote = build_remote_backend(&args, "remote-model");
        let (top_k, min_p, repetition_penalty) = remote.extended_sampling();
        assert_eq!(top_k, 0);
        assert!((min_p - 0.1).abs() < 1e-6);
        assert!((repetition_penalty - 1.3).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(&workspace);
    }

    #[test]
    fn parse_relay_csv_trims_and_drops_empty_entries() {
        assert_eq!(
            parse_relay_csv(Some(" ws://a:1 , , wss://b ")),
            vec!["ws://a:1".to_owned(), "wss://b".to_owned()]
        );
        assert_eq!(parse_relay_csv(None), Vec::<String>::new());
        assert_eq!(parse_relay_csv(Some(" , , ")), Vec::<String>::new());
    }
}
