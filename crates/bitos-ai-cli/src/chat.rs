//! Interactive terminal chat REPL (`--mode local | remote | nostr`) (T-08.5).
//!
//! Supports streaming responses across local `TransformerLM` inference, remote
//! OpenAI-compatible HTTP/SSE endpoints, and Nostr NIP-90 DVM relays, plus
//! interactive slash commands (`/clear`, `/model`, `/save`, `/help`, `/exit`).

use std::fmt::Write as _;
use std::io::{self, BufRead, BufReader, Write};
use std::net::TcpStream;
use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use bitos_ai_infer::{Sampler, SamplingConfig, StandardSampler, Utf8StreamDecoder};
use bitos_ai_model::{ModelConfig, TransformerLM};
use bitos_ai_net::nostr::{
    DvmClient, InMemoryRelayBus, NostrKeypair, RelayPool, RelayTransport, WebSocketRelayTransport,
};
use bitos_ai_tokenizer::{
    ByteLevelTokenizer, ChatMessage, ChatRole, ChatTemplate, SpecialTokenLookup, SpecialTokens,
    Tokenizer,
};

use crate::cli::{ChatArgs, RuntimeModeArg};

const DEFAULT_SYSTEM_PROMPT: &str =
    "You are BitOS Intelligence, a helpful local-first AI assistant.";

/// Narrow port trait for interactive chat backends (ISP).
pub trait ChatBackend {
    /// Human-readable mode label (`local`, `remote`, or `nostr`).
    fn mode_name(&self) -> &'static str;
    /// Active model identifier or path label.
    fn model_name(&self) -> &str;
    /// Switch the active model identifier.
    fn set_model(&mut self, model: String);
    /// Stream an assistant reply for `messages`, invoking `on_chunk` for each UTF-8 delta.
    fn stream_reply(
        &mut self,
        messages: &[ChatMessage],
        on_chunk: &mut dyn FnMut(&str) -> Result<()>,
    ) -> Result<String>;
}

/// Local in-process autoregressive streaming backend (`--mode local`).
pub struct LocalChatBackend {
    model_name: String,
    model: TransformerLM,
    tokenizer: ByteLevelTokenizer,
    sampling: SamplingConfig,
}

impl LocalChatBackend {
    /// Initialize a local demo/edge `TransformerLM` chat backend from [`ChatArgs`].
    pub fn from_args(args: &ChatArgs) -> Result<Self> {
        let tokenizer = ByteLevelTokenizer::new();
        let cfg = ModelConfig {
            vocab_size: tokenizer.vocab_size(),
            d_model: 64,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 128,
            max_seq_len: 512,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        let model =
            TransformerLM::new(cfg, 42).context("failed to initialize local TransformerLM")?;
        let model_name = args.model.as_ref().map_or_else(
            || "bitos-nano-local".to_owned(),
            |p| p.display().to_string(),
        );
        let sampling = SamplingConfig {
            temperature: args.temp,
            top_p: args.top_p,
            max_new_tokens: args.max_tokens,
            seed: 42,
            ..SamplingConfig::default()
        };
        Ok(Self {
            model_name,
            model,
            tokenizer,
            sampling,
        })
    }
}

impl ChatBackend for LocalChatBackend {
    fn mode_name(&self) -> &'static str {
        "local"
    }

    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn set_model(&mut self, model: String) {
        self.model_name = model;
    }

    fn stream_reply(
        &mut self,
        messages: &[ChatMessage],
        on_chunk: &mut dyn FnMut(&str) -> Result<()>,
    ) -> Result<String> {
        let encoded = ChatTemplate::new()
            .encode_messages(&self.tokenizer, messages, true)
            .context("failed to encode chat prompt")?;

        let max_seq_len = self.model.config().max_seq_len;
        let prompt_ids = if encoded.input_ids.len() >= max_seq_len {
            let keep = max_seq_len.saturating_sub(1).max(1);
            &encoded.input_ids[encoded.input_ids.len() - keep..]
        } else {
            &encoded.input_ids
        };

        let mut sampler =
            StandardSampler::new(self.sampling.clone()).context("invalid sampling config")?;
        let eos_id = self.tokenizer.lookup_special_token(SpecialTokens::EOS);
        let vocab = self.model.config().vocab_size;

        if self.sampling.max_new_tokens == 0 {
            return Ok(String::new());
        }

        let mut cache = self.model.new_kv_cache();
        let prompt_usize: Vec<usize> = prompt_ids.iter().map(|&id| id as usize).collect();
        let prefill_logits = self
            .model
            .forward_with_cache(&prompt_usize, 1, prompt_usize.len(), &mut cache)
            .context("local model prefill failed")?;

        let mut last_logits = prefill_logits
            .data()
            .narrow(1, prompt_usize.len() - 1, 1)
            .context("failed to slice last prompt logits")?
            .reshape([vocab])
            .context("failed to reshape prompt logits")?
            .to_vec_f32()
            .context("non-f32 logits")?;
        let mut history = prompt_ids.to_vec();
        let mut utf8 = Utf8StreamDecoder::new();
        let mut full_reply = String::new();

        for _ in 0..self.sampling.max_new_tokens {
            let next_id = sampler
                .sample(&last_logits, &history)
                .context("token sampling failed")?;
            if Some(next_id) == eos_id {
                break;
            }
            history.push(next_id);

            let piece = self
                .tokenizer
                .decode(&[next_id])
                .context("token decode failed")?;
            let delta = utf8.push_bytes(piece.as_bytes());
            if !delta.is_empty() {
                on_chunk(&delta)?;
                full_reply.push_str(&delta);
            }

            if cache.seq_len() >= max_seq_len {
                break;
            }

            let step_logits = self
                .model
                .forward_with_cache(&[next_id as usize], 1, 1, &mut cache)
                .context("local model decode step failed")?;
            last_logits = step_logits
                .data()
                .reshape([vocab])
                .context("failed to reshape step logits")?
                .to_vec_f32()
                .context("non-f32 step logits")?;
        }

        let tail = utf8.flush();
        if !tail.is_empty() {
            on_chunk(&tail)?;
            full_reply.push_str(&tail);
        }
        Ok(full_reply)
    }
}

/// Remote OpenAI-compatible HTTP/SSE streaming backend (`--mode remote`).
pub struct RemoteChatBackend {
    endpoint: String,
    model_name: String,
    temperature: f32,
    top_p: f32,
    max_tokens: usize,
    api_key: Option<String>,
}

impl RemoteChatBackend {
    /// Construct a new remote OpenAI-compatible chat client targeting `endpoint`.
    #[must_use]
    pub fn new(
        endpoint: String,
        model_name: String,
        temperature: f32,
        top_p: f32,
        max_tokens: usize,
        api_key: Option<String>,
    ) -> Self {
        Self {
            endpoint,
            model_name,
            temperature,
            top_p,
            max_tokens,
            api_key,
        }
    }

    fn parse_endpoint(&self) -> Result<(String, String)> {
        let trimmed = self.endpoint.trim();
        let without_scheme = trimmed
            .strip_prefix("http://")
            .or_else(|| trimmed.strip_prefix("https://"))
            .unwrap_or(trimmed);
        if trimmed.starts_with("https://") {
            bail!(
                "TLS (`https://`) endpoints are not supported by the built-in lightweight TCP client; use an `http://` endpoint or local TLS proxy"
            );
        }
        let (host_port, base_path) = match without_scheme.find('/') {
            Some(idx) => (&without_scheme[..idx], &without_scheme[idx..]),
            None => (without_scheme, ""),
        };
        if host_port.is_empty() {
            bail!("invalid remote endpoint `{}`", self.endpoint);
        }
        let path = if base_path.ends_with("/v1/chat/completions") {
            base_path.to_owned()
        } else {
            format!("{}/v1/chat/completions", base_path.trim_end_matches('/'))
        };
        Ok((host_port.to_owned(), path))
    }
}

impl ChatBackend for RemoteChatBackend {
    fn mode_name(&self) -> &'static str {
        "remote"
    }

    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn set_model(&mut self, model: String) {
        self.model_name = model;
    }

    fn stream_reply(
        &mut self,
        messages: &[ChatMessage],
        on_chunk: &mut dyn FnMut(&str) -> Result<()>,
    ) -> Result<String> {
        let (host_port, path) = self.parse_endpoint()?;
        let payload = serde_json::json!({
            "model": self.model_name,
            "stream": true,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "messages": messages.iter().map(|m| serde_json::json!({
                "role": role_label(m.role),
                "content": m.content,
            })).collect::<Vec<_>>(),
        });
        let body = serde_json::to_string(&payload).context("failed to serialize chat request")?;

        let mut stream = TcpStream::connect(&host_port)
            .with_context(|| format!("failed to connect to remote endpoint {host_port}"))?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));

        let mut req = format!(
            "POST {path} HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\nConnection: close\r\nContent-Length: {}\r\n",
            body.len()
        );
        if let Some(key) = &self.api_key {
            let _ = write!(req, "Authorization: Bearer {key}\r\n");
        }
        req.push_str("\r\n");
        req.push_str(&body);

        stream
            .write_all(req.as_bytes())
            .context("failed to send HTTP request")?;
        stream.flush().context("failed to flush HTTP request")?;

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader
            .read_line(&mut status_line)
            .context("failed to read HTTP status line")?;
        if !status_line.contains(" 200 ") && !status_line.contains(" 200\r") {
            bail!(
                "remote server returned error status: {}",
                status_line.trim()
            );
        }

        let mut is_sse = false;
        loop {
            let mut header = String::new();
            let n = reader
                .read_line(&mut header)
                .context("failed to read HTTP header")?;
            if n == 0 || header == "\r\n" || header == "\n" {
                break;
            }
            if header.to_ascii_lowercase().contains("text/event-stream") {
                is_sse = true;
            }
        }

        let mut full_reply = String::new();
        if is_sse {
            let mut line = String::new();
            while reader.read_line(&mut line)? > 0 {
                let trimmed = line.trim();
                if let Some(data) = trimmed.strip_prefix("data:") {
                    let data = data.trim();
                    if data == "[DONE]" {
                        break;
                    }
                    if let Ok(json) = serde_json::from_str::<serde_json::Value>(data)
                        && let Some(delta) = json
                            .pointer("/choices/0/delta/content")
                            .and_then(serde_json::Value::as_str)
                        && !delta.is_empty()
                    {
                        on_chunk(delta)?;
                        full_reply.push_str(delta);
                    }
                }
                line.clear();
            }
        } else {
            let mut raw = String::new();
            io::Read::read_to_string(&mut reader, &mut raw)
                .context("failed to read JSON response body")?;
            let json: serde_json::Value =
                serde_json::from_str(raw.trim()).context("invalid JSON response from server")?;
            if let Some(content) = json
                .pointer("/choices/0/message/content")
                .and_then(serde_json::Value::as_str)
            {
                on_chunk(content)?;
                full_reply.push_str(content);
            }
        }

        Ok(full_reply)
    }
}

/// Nostr NIP-90 DVM streaming chat backend (`--mode nostr`).
pub struct NostrChatBackend<T: RelayTransport> {
    client: DvmClient<T>,
    model_name: String,
    target_provider: Option<String>,
    max_tokens: usize,
    max_polls: usize,
}

impl<T: RelayTransport> NostrChatBackend<T> {
    /// Create a Nostr NIP-90 DVM chat backend bound to a [`DvmClient`].
    #[must_use]
    pub const fn new(
        client: DvmClient<T>,
        model_name: String,
        target_provider: Option<String>,
        max_tokens: usize,
    ) -> Self {
        Self {
            client,
            model_name,
            target_provider,
            max_tokens,
            max_polls: 20,
        }
    }
}

impl<T: RelayTransport> ChatBackend for NostrChatBackend<T> {
    fn mode_name(&self) -> &'static str {
        "nostr"
    }

    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn set_model(&mut self, model: String) {
        self.model_name = model;
    }

    fn stream_reply(
        &mut self,
        messages: &[ChatMessage],
        on_chunk: &mut dyn FnMut(&str) -> Result<()>,
    ) -> Result<String> {
        let prompt = ChatTemplate::new().render_prompt(messages, true);
        let req_id = self
            .client
            .submit_text_job(
                &prompt,
                Some(&self.model_name),
                Some(self.max_tokens),
                self.target_provider.as_deref(),
            )
            .context("failed to publish NIP-90 DVM request")?;

        let mut streamed = String::new();
        for _ in 0..self.max_polls {
            let (feedbacks, results) = self
                .client
                .poll_responses(&req_id)
                .context("failed to poll NIP-90 DVM responses")?;

            for fb in feedbacks {
                if !fb.partial_content.is_empty() {
                    on_chunk(&fb.partial_content)?;
                    streamed.push_str(&fb.partial_content);
                }
            }
            if let Some(res) = results.into_iter().next() {
                if streamed.is_empty() && !res.output_text.is_empty() {
                    on_chunk(&res.output_text)?;
                }
                return Ok(res.output_text);
            }
        }

        if !streamed.is_empty() {
            return Ok(streamed);
        }
        bail!("no NIP-90 DVM provider responded for request {req_id}");
    }
}

/// Interactive terminal chat REPL supporting slash commands and streaming output.
pub struct ChatRepl<B: ChatBackend> {
    backend: B,
    messages: Vec<ChatMessage>,
    system_prompt: String,
}

impl<B: ChatBackend> ChatRepl<B> {
    /// Create a new [`ChatRepl`] initialized with the default system prompt.
    #[must_use]
    pub fn new(backend: B) -> Self {
        let system_prompt = DEFAULT_SYSTEM_PROMPT.to_owned();
        let messages = vec![ChatMessage::system(system_prompt.clone())];
        Self {
            backend,
            messages,
            system_prompt,
        }
    }

    /// Current conversation message history.
    #[cfg(test)]
    #[must_use]
    pub fn messages(&self) -> &[ChatMessage] {
        &self.messages
    }

    /// Run the interactive REPL loop over arbitrary `BufRead` and `Write` streams.
    pub fn run_io<R: BufRead, W: Write>(&mut self, mut reader: R, writer: &mut W) -> Result<()> {
        writeln!(
            writer,
            "BitOS Intelligence Chat [mode={}, model={}]",
            self.backend.mode_name(),
            self.backend.model_name()
        )?;
        writeln!(
            writer,
            "Commands: /clear | /model [name] | /save <path> | /help | /exit"
        )?;

        let mut line = String::new();
        loop {
            write!(writer, "\n> ")?;
            writer.flush()?;

            line.clear();
            let bytes_read = reader.read_line(&mut line)?;
            if bytes_read == 0 {
                writeln!(writer, "\nGoodbye.")?;
                break;
            }

            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }

            if trimmed.starts_with('/') {
                if self.handle_command(trimmed, writer)? {
                    break;
                }
                continue;
            }

            self.messages.push(ChatMessage::user(trimmed));
            let mut on_chunk = |delta: &str| -> Result<()> {
                write!(writer, "{delta}")?;
                writer.flush()?;
                Ok(())
            };

            match self.backend.stream_reply(&self.messages, &mut on_chunk) {
                Ok(reply) => {
                    writeln!(writer)?;
                    self.messages.push(ChatMessage::assistant(reply));
                }
                Err(err) => {
                    self.messages.pop();
                    writeln!(writer, "\n[error] {err}")?;
                }
            }
        }
        Ok(())
    }

    /// Handle a slash command. Returns `Ok(true)` if the REPL should exit.
    fn handle_command<W: Write>(&mut self, cmd: &str, writer: &mut W) -> Result<bool> {
        let mut parts = cmd.splitn(2, char::is_whitespace);
        let name = parts.next().unwrap_or("");
        let arg = parts.next().map_or("", str::trim);

        match name {
            "/exit" | "/quit" => {
                writeln!(writer, "Goodbye.")?;
                return Ok(true);
            }
            "/clear" => {
                self.messages.clear();
                self.messages
                    .push(ChatMessage::system(self.system_prompt.clone()));
                writeln!(writer, "Conversation history cleared.")?;
            }
            "/model" => {
                if arg.is_empty() {
                    writeln!(writer, "Active model: {}", self.backend.model_name())?;
                } else {
                    self.backend.set_model(arg.to_owned());
                    writeln!(writer, "Switched model to: {}", self.backend.model_name())?;
                }
            }
            "/save" => {
                if arg.is_empty() {
                    writeln!(writer, "Usage: /save <path.md|path.json>")?;
                } else {
                    self.save_transcript(Path::new(arg))?;
                    writeln!(writer, "Saved conversation transcript to {arg}")?;
                }
            }
            "/help" => {
                writeln!(
                    writer,
                    "Available commands:\n  /clear         Clear conversation history\n  /model [name]  Show or switch active model\n  /save <path>   Save transcript as Markdown (.md) or JSON (.json)\n  /exit          Exit chat"
                )?;
            }
            _ => {
                writeln!(
                    writer,
                    "Unknown command `{name}`. Type `/help` for available commands."
                )?;
            }
        }
        Ok(false)
    }

    fn save_transcript(&self, path: &Path) -> Result<()> {
        let is_json = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"));

        let content = if is_json {
            let items: Vec<_> = self
                .messages
                .iter()
                .map(|m| {
                    serde_json::json!({
                        "role": role_label(m.role),
                        "content": m.content,
                    })
                })
                .collect();
            serde_json::to_string_pretty(&serde_json::json!({
                "mode": self.backend.mode_name(),
                "model": self.backend.model_name(),
                "messages": items,
            }))
            .context("failed to serialize JSON transcript")?
        } else {
            let mut md = format!(
                "# BitOS Intelligence Chat Transcript\n\n- **Mode:** {}\n- **Model:** {}\n\n---\n\n",
                self.backend.mode_name(),
                self.backend.model_name()
            );
            for msg in &self.messages {
                let _ = writeln!(md, "### {}\n\n{}\n", role_label(msg.role), msg.content);
            }
            md
        };

        std::fs::write(path, content)
            .with_context(|| format!("failed to write transcript to {}", path.display()))
    }
}

const fn role_label(role: ChatRole) -> &'static str {
    match role {
        ChatRole::System => "system",
        ChatRole::User => "user",
        ChatRole::Assistant => "assistant",
        ChatRole::Tool => "tool",
    }
}

fn parse_relay_csv(raw: Option<&str>) -> Vec<String> {
    raw.unwrap_or("")
        .split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

fn nostr_keys_from_env() -> Result<NostrKeypair> {
    // Rule #13: never log the `nsec` private key read from the environment.
    if let Ok(nsec) = std::env::var("BITOS_AI_NOSTR_NSEC")
        && !nsec.trim().is_empty()
    {
        return NostrKeypair::from_nsec(nsec.trim()).context("invalid BITOS_AI_NOSTR_NSEC");
    }
    Ok(NostrKeypair::generate_seeded(77))
}

/// Entry point for `bitos-ai chat` wired from `main.rs`.
pub fn run_chat(args: &ChatArgs) -> Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    match args.mode {
        RuntimeModeArg::Local => {
            let backend = LocalChatBackend::from_args(args)?;
            let mut repl = ChatRepl::new(backend);
            repl.run_io(stdin.lock(), &mut stdout)
        }
        RuntimeModeArg::Remote => {
            let endpoint = args
                .endpoint
                .clone()
                .unwrap_or_else(|| "http://127.0.0.1:8080".to_owned());
            let model_name = args
                .model
                .as_ref()
                .map_or_else(|| "bitos-nano".to_owned(), |p| p.display().to_string());
            let api_key = std::env::var("BITOS_AI_API_KEY").ok();
            let backend = RemoteChatBackend::new(
                endpoint,
                model_name,
                args.temp,
                args.top_p,
                args.max_tokens,
                api_key,
            );
            let mut repl = ChatRepl::new(backend);
            repl.run_io(stdin.lock(), &mut stdout)
        }
        RuntimeModeArg::Nostr => {
            let model_name = args
                .model
                .as_ref()
                .map_or_else(|| "bitos-nano-dvm".to_owned(), |p| p.display().to_string());
            let keys = nostr_keys_from_env()?;
            let relay_urls = parse_relay_csv(args.relays.as_deref());
            if relay_urls.is_empty() {
                let pool = RelayPool::new(
                    vec!["wss://relay.bitos.local".to_owned()],
                    InMemoryRelayBus::new(),
                )
                .context("failed to initialize Nostr relay pool")?;
                let client = DvmClient::new(keys, pool);
                let backend =
                    NostrChatBackend::new(client, model_name, args.npub.clone(), args.max_tokens);
                let mut repl = ChatRepl::new(backend);
                repl.run_io(stdin.lock(), &mut stdout)
            } else {
                let transport = WebSocketRelayTransport::new(relay_urls.clone())
                    .context("failed to configure Nostr WebSocket transport")?;
                let pool = RelayPool::new(relay_urls, transport)
                    .context("failed to initialize Nostr relay pool")?;
                let client = DvmClient::new(keys, pool);
                let backend =
                    NostrChatBackend::new(client, model_name, args.npub.clone(), args.max_tokens);
                let mut repl = ChatRepl::new(backend);
                repl.run_io(stdin.lock(), &mut stdout)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::net::TcpListener;
    use std::thread;

    use bitos_ai_net::nostr::DvmProvider;

    use super::*;

    #[test]
    fn local_repl_streams_and_executes_slash_commands() {
        let args = ChatArgs {
            mode: RuntimeModeArg::Local,
            model: None,
            endpoint: None,
            npub: None,
            relays: None,
            temp: 0.0,
            top_p: 0.9,
            max_tokens: 6,
        };
        let backend = LocalChatBackend::from_args(&args).unwrap();
        let mut repl = ChatRepl::new(backend);

        let save_md = std::env::temp_dir().join("bitos_chat_test.md");
        let save_json = std::env::temp_dir().join("bitos_chat_test.json");
        let script = format!(
            "/model\n/model bitos-small-q4\nສະບາຍດີ สวัสดี Hello\n/save {}\n/save {}\n/clear\n/exit\n",
            save_md.display(),
            save_json.display()
        );

        let mut out = Vec::new();
        repl.run_io(Cursor::new(script), &mut out).unwrap();
        let rendered = String::from_utf8(out).unwrap();

        assert!(rendered.contains("Active model: bitos-nano-local"));
        assert!(rendered.contains("Switched model to: bitos-small-q4"));
        assert!(rendered.contains("Conversation history cleared."));
        assert!(rendered.contains("Goodbye."));
        assert_eq!(repl.messages().len(), 1); // system prompt retained after /clear

        let md_text = std::fs::read_to_string(&save_md).unwrap();
        assert!(md_text.contains("ສະບາຍດີ สวัสดี Hello"));
        assert!(md_text.contains("bitos-small-q4"));

        let json_text = std::fs::read_to_string(&save_json).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json_text).unwrap();
        assert_eq!(parsed["mode"], "local");
        assert_eq!(parsed["model"], "bitos-small-q4");
        assert_eq!(parsed["messages"].as_array().unwrap().len(), 3);

        let _ = std::fs::remove_file(save_md);
        let _ = std::fs::remove_file(save_json);
    }

    #[test]
    fn remote_mode_streams_openai_sse_chunks() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 2048];
            let _ = io::Read::read(&mut sock, &mut buf);

            let sse = concat!(
                "HTTP/1.1 200 OK\r\n",
                "Content-Type: text/event-stream\r\n",
                "Connection: close\r\n\r\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"ສະບາຍດີ \"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"BitOS!\"}}]}\n\n",
                "data: [DONE]\n\n"
            );
            sock.write_all(sse.as_bytes()).unwrap();
        });

        let mut backend = RemoteChatBackend::new(
            format!("http://{addr}"),
            "bitos-remote-7b".to_owned(),
            0.7,
            0.9,
            64,
            None,
        );
        let mut chunks = Vec::new();
        let reply = backend
            .stream_reply(&[ChatMessage::user("Hi")], &mut |delta| {
                chunks.push(delta.to_owned());
                Ok(())
            })
            .unwrap();

        server.join().unwrap();
        assert_eq!(chunks, vec!["ສະບາຍດີ ", "BitOS!"]);
        assert_eq!(reply, "ສະບາຍດີ BitOS!");
    }

    #[test]
    fn nostr_mode_streams_dvm_feedback_and_result() {
        let bus = InMemoryRelayBus::new();
        let relay = vec!["wss://relay.test".to_owned()];

        let client_keys = NostrKeypair::generate_seeded(101);
        let provider_keys = NostrKeypair::generate_seeded(202);

        let client_pool = RelayPool::new(relay.clone(), bus.clone()).unwrap();
        let provider_pool = RelayPool::new(relay, bus).unwrap();

        let provider = DvmProvider::new(provider_keys.clone(), provider_pool);
        let client = DvmClient::new(client_keys, client_pool);

        // Background provider thread polls for the request and streams 7000 + 6050.
        let handle = thread::spawn(move || {
            for _ in 0..50 {
                let reqs = provider.poll_requests().unwrap();
                if let Some(req) = reqs.into_iter().next() {
                    provider
                        .process_request(&req, |_| Ok("สวัสดี BitOS Nostr!".to_owned()))
                        .unwrap();
                    return;
                }
                thread::sleep(Duration::from_millis(5));
            }
        });

        let mut backend = NostrChatBackend::new(
            client,
            "bitos-dvm-nano".to_owned(),
            Some(provider_keys.pubkey_hex()),
            64,
        );
        backend.max_polls = 200;

        let mut streamed = Vec::new();
        let mut reply = String::new();
        for _ in 0..5 {
            if let Ok(r) = backend.stream_reply(&[ChatMessage::user("Hello Nostr")], &mut |d| {
                streamed.push(d.to_owned());
                Ok(())
            }) {
                reply = r;
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }

        handle.join().unwrap();
        assert_eq!(reply, "สวัสดี BitOS Nostr!");
        assert_eq!(streamed, vec!["สวัสดี BitOS Nostr!"]);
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

    #[test]
    fn run_chat_rejects_invalid_nostr_relay_url() {
        let args = ChatArgs {
            mode: RuntimeModeArg::Nostr,
            model: None,
            endpoint: None,
            npub: None,
            relays: Some("not-a-relay".to_owned()),
            temp: 0.7,
            top_p: 0.9,
            max_tokens: 16,
        };
        assert!(run_chat(&args).is_err());
    }
}
