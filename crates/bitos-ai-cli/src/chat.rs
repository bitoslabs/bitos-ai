//! Interactive terminal chat REPL (`--mode local | remote | nostr`) (T-08.5).
//!
//! Supports streaming responses across local `TransformerLM` inference, remote
//! OpenAI-compatible HTTP/SSE endpoints, and Nostr NIP-90 DVM relays, plus
//! interactive slash commands (`/clear`, `/model`, `/models`, `/system`, `/retry`,
//! `/status`, `/save`, `/help`, `/exit`).

use std::ffi::OsStr;
use std::fmt::Write as _;
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use bitos_ai_infer::{
    InferError, InferResult, InferenceModel, Sampler, SamplingConfig, SpeculativeConfig,
    SpeculativeDecoder, SpeculativeMetrics, StandardSampler, Utf8StreamDecoder,
};
use bitos_ai_net::nostr::{
    DvmClient, InMemoryRelayBus, NostrKeypair, RelayPool, RelayTransport, WebSocketRelayTransport,
};
use bitos_ai_tokenizer::{
    ChatMessage, ChatRole, ChatTemplate, SpecialTokenLookup, SpecialTokens, Tokenizer,
};
use rustls::pki_types::{CertificateDer, ServerName};
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};

use crate::cli::{ChatArgs, RuntimeModeArg};
use crate::model_io::{LoadedLocalModel, LoadedTokenizer, load_local_model};

pub(crate) const DEFAULT_SYSTEM_PROMPT: &str =
    "You are BitOS Seed, a helpful local-first AI assistant from BitOS Intelligence.";
const DRAFT_K_MIN: usize = 1;
const DRAFT_K_MAX: usize = 16;
const DEFAULT_TOP_P: f32 = 0.9;
const DEFAULT_TOP_K: usize = 40;
const DEFAULT_MIN_P: f32 = 0.05;
const DEFAULT_REPETITION_PENALTY: f32 = 1.1;

/// Normalized model row shown by `/models` and `bitos-ai model list`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ModelRow {
    pub id: String,
    pub version: String,
    pub format: String,
    pub size_bytes: Option<u64>,
    pub sha256: String,
    pub source: String,
}

impl ModelRow {
    pub(crate) fn from_file(path: &Path) -> Result<Self> {
        let metadata = std::fs::metadata(path)
            .with_context(|| format!("failed to read model file {}", path.display()))?;
        let format = path
            .extension()
            .and_then(OsStr::to_str)
            .map_or_else(|| "-".to_owned(), str::to_ascii_lowercase);
        Ok(Self {
            id: path.display().to_string(),
            version: "-".to_owned(),
            format,
            size_bytes: metadata.is_file().then_some(metadata.len()),
            sha256: "-".to_owned(),
            source: "file".to_owned(),
        })
    }

    fn from_manifest(entry: &bitos_ai_model::ModelManifestEntry) -> Self {
        Self {
            id: entry.id.clone(),
            version: entry.version.clone(),
            format: if entry.format.is_empty() {
                "-".to_owned()
            } else {
                entry.format.clone()
            },
            size_bytes: entry.size_bytes,
            sha256: entry.short_sha256().to_owned(),
            source: if entry.source.is_empty() {
                "-".to_owned()
            } else {
                entry.source.clone()
            },
        }
    }
}

/// Model list returned by a backend's configured service (for example a remote HTTP server).
#[derive(Debug, Clone)]
pub struct BackendModelList {
    pub source: String,
    pub models: Vec<ModelRow>,
}

/// Narrow port trait for interactive chat backends (ISP).
pub trait ChatBackend {
    /// Human-readable mode label (`local`, `remote`, or `nostr`).
    fn mode_name(&self) -> &'static str;
    /// Active model identifier or path label.
    fn model_name(&self) -> &str;
    /// Switch the active model identifier or load a different local model.
    fn set_model(&mut self, model: String) -> Result<()>;
    /// List models exposed by this backend's configured service, when applicable.
    fn list_backend_models(&self) -> Result<Option<BackendModelList>> {
        Ok(None)
    }
    /// Stream an assistant reply for `messages`, invoking `on_chunk` for each UTF-8 delta.
    fn stream_reply(
        &mut self,
        messages: &[ChatMessage],
        on_chunk: &mut dyn FnMut(&str) -> Result<()>,
    ) -> Result<String>;
}

/// Decode one generated token into a valid UTF-8 delta, buffering partial multi-byte
/// characters (e.g. 3-byte Thai/Lao codepoints split across byte-level tokens) in `utf8`
/// until the remaining bytes arrive.
fn push_token_delta(
    tokenizer: &LoadedTokenizer,
    utf8: &mut Utf8StreamDecoder,
    token: u32,
) -> Result<String> {
    if let Some(bytes) = tokenizer.token_raw_bytes(token) {
        return Ok(utf8.push_bytes(&bytes));
    }
    // Special/control token: flush pending raw bytes lossily before emitting its text form.
    let mut delta = utf8.flush();
    delta.push_str(&tokenizer.decode(&[token]).context("token decode failed")?);
    Ok(delta)
}

/// Local in-process autoregressive streaming backend (`--mode local`).
pub struct LocalChatBackend {
    model_name: String,
    model: Arc<dyn InferenceModel>,
    tokenizer: LoadedTokenizer,
    tokenizer_path: Option<PathBuf>,
    sampling: SamplingConfig,
}

impl LocalChatBackend {
    /// Initialize a local demo/edge model chat backend from [`ChatArgs`].
    pub fn from_args(args: &ChatArgs) -> Result<Self> {
        let loaded = load_local_model(
            args.model.as_deref(),
            args.tokenizer.as_deref(),
            "bitos-nano-local",
        )?;
        let sampling = SamplingConfig {
            temperature: args.temp,
            top_p: args.top_p,
            top_k: args.top_k,
            min_p: args.min_p,
            repetition_penalty: args.repetition_penalty,
            max_new_tokens: args.max_tokens,
            seed: 42,
            ..SamplingConfig::default()
        };
        let model = loaded.inference_model();
        Ok(Self {
            model_name: loaded.model_name,
            model,
            tokenizer: loaded.tokenizer,
            tokenizer_path: args.tokenizer.clone(),
            sampling,
        })
    }

    /// Borrow the resolved sampling configuration (used by unit tests).
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn sampling(&self) -> &SamplingConfig {
        &self.sampling
    }
}

impl ChatBackend for LocalChatBackend {
    fn mode_name(&self) -> &'static str {
        "local"
    }

    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn set_model(&mut self, model: String) -> Result<()> {
        if model == self.model_name {
            return Ok(());
        }
        let loaded = load_local_model(
            Some(Path::new(&model)),
            self.tokenizer_path.as_deref(),
            "bitos-nano-local",
        )
        .with_context(|| format!("failed to switch model to `{model}`"))?;
        self.model = loaded.inference_model();
        self.tokenizer = loaded.tokenizer;
        self.model_name = loaded.model_name;
        Ok(())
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
            .forward_logits(&prompt_usize, 1, prompt_usize.len(), &mut cache)
            .context("local model prefill failed")?;

        let mut last_logits = prefill_logits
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

            let delta = push_token_delta(&self.tokenizer, &mut utf8, next_id)?;
            if !delta.is_empty() {
                on_chunk(&delta)?;
                full_reply.push_str(&delta);
            }

            if cache.seq_len() >= max_seq_len {
                break;
            }

            let step_logits = self
                .model
                .forward_logits(&[next_id as usize], 1, 1, &mut cache)
                .context("local model decode step failed")?;
            last_logits = step_logits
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

/// Local speculative decoding chat backend pairing a draft model with a target model (`--mode local`).
pub struct SpeculativeChatBackend {
    target: LoadedLocalModel,
    draft: LoadedLocalModel,
    tokenizer_path: Option<PathBuf>,
    config: SpeculativeConfig,
    last_metrics: Option<SpeculativeMetrics>,
}

impl SpeculativeChatBackend {
    /// Initialize a local speculative chat backend from [`ChatArgs`].
    pub fn from_args(args: &ChatArgs) -> Result<Self> {
        validate_draft_args(args)?;
        let draft_path = args
            .draft_model
            .as_deref()
            .context("`--draft-model` is required for speculative chat")?;
        let target = load_local_model(
            args.model.as_deref(),
            args.tokenizer.as_deref(),
            "bitos-nano-local",
        )
        .context("failed to load target model for speculative chat")?;
        let draft = load_local_model(
            Some(draft_path),
            args.tokenizer.as_deref(),
            "bitos-nano-draft",
        )
        .with_context(|| format!("failed to load draft model {}", draft_path.display()))?;
        let config = SpeculativeConfig {
            draft_k: args.draft_k,
            max_new_tokens: args.max_tokens,
            temperature: args.temp,
            seed: 42,
        };
        let mut backend = Self::new(target, draft, config)?;
        backend.tokenizer_path.clone_from(&args.tokenizer);
        Ok(backend)
    }

    /// Build a speculative chat backend from loaded target/draft models and config.
    pub fn new(
        target: LoadedLocalModel,
        draft: LoadedLocalModel,
        config: SpeculativeConfig,
    ) -> Result<Self> {
        config
            .validate()
            .context("invalid speculative decoding config")?;

        let target_vocab = target.model.config().vocab_size;
        let tokenizer_vocab = target.tokenizer.vocab_size();
        if target_vocab != tokenizer_vocab {
            bail!(
                "target model vocab_size {target_vocab} does not match tokenizer vocab_size {tokenizer_vocab}"
            );
        }
        let draft_vocab = draft.model.config().vocab_size;
        if draft_vocab != target_vocab {
            bail!(
                "draft model vocab_size {draft_vocab} does not match target/tokenizer vocab_size {target_vocab}"
            );
        }
        if draft.tokenizer.vocab_size() != tokenizer_vocab {
            bail!(
                "draft tokenizer vocab_size {} does not match target tokenizer vocab_size {tokenizer_vocab}",
                draft.tokenizer.vocab_size()
            );
        }

        // Reuse SpeculativeDecoder's compatibility guard (equal draft/target vocab).
        let draft_inference = draft.model.inference_model();
        let target_inference = target.model.inference_model();
        SpeculativeDecoder::new(
            draft_inference.as_ref(),
            target_inference.as_ref(),
            &target.tokenizer,
        )
        .context("incompatible draft and target models")?;

        Ok(Self {
            target,
            draft,
            tokenizer_path: None,
            config,
            last_metrics: None,
        })
    }

    /// Telemetry from the most recent speculative reply, if any.
    #[allow(dead_code)] // Exercised by unit tests; binary crate exposes no lib API.
    #[must_use]
    pub const fn last_metrics(&self) -> Option<SpeculativeMetrics> {
        self.last_metrics
    }
}

impl ChatBackend for SpeculativeChatBackend {
    fn mode_name(&self) -> &'static str {
        "local"
    }

    fn model_name(&self) -> &str {
        &self.target.model_name
    }

    fn set_model(&mut self, model: String) -> Result<()> {
        if model == self.target.model_name {
            return Ok(());
        }
        let loaded = load_local_model(
            Some(Path::new(&model)),
            self.tokenizer_path.as_deref(),
            "bitos-nano-local",
        )
        .with_context(|| format!("failed to switch model to `{model}`"))?;
        let target_vocab = loaded.model.config().vocab_size;
        let tokenizer_vocab = loaded.tokenizer.vocab_size();
        if target_vocab != tokenizer_vocab {
            bail!(
                "target model vocab_size {target_vocab} does not match tokenizer vocab_size {tokenizer_vocab}"
            );
        }
        let draft_vocab = self.draft.model.config().vocab_size;
        if draft_vocab != target_vocab {
            bail!(
                "draft model vocab_size {draft_vocab} does not match target/tokenizer vocab_size {target_vocab}"
            );
        }
        if self.draft.tokenizer.vocab_size() != tokenizer_vocab {
            bail!(
                "draft tokenizer vocab_size {} does not match target tokenizer vocab_size {tokenizer_vocab}",
                self.draft.tokenizer.vocab_size()
            );
        }
        self.target = loaded;
        Ok(())
    }

    fn stream_reply(
        &mut self,
        messages: &[ChatMessage],
        on_chunk: &mut dyn FnMut(&str) -> Result<()>,
    ) -> Result<String> {
        let encoded = ChatTemplate::new()
            .encode_messages(&self.target.tokenizer, messages, true)
            .context("failed to encode chat prompt")?;

        let max_seq_len = self
            .target
            .model
            .config()
            .max_seq_len
            .min(self.draft.model.config().max_seq_len);
        let prompt_ids: Vec<usize> = if encoded.input_ids.len() >= max_seq_len {
            let keep = max_seq_len
                .saturating_sub(1)
                .max(1)
                .min(encoded.input_ids.len());
            encoded.input_ids[encoded.input_ids.len() - keep..]
                .iter()
                .map(|&id| id as usize)
                .collect()
        } else {
            encoded.input_ids.iter().map(|&id| id as usize).collect()
        };

        // An empty prompt is normalized to `[0]` by the decoder and still occupies one slot.
        let prompt_len = prompt_ids.len().max(1);
        let available = max_seq_len.saturating_sub(prompt_len);
        let effective_max_new_tokens = self.config.max_new_tokens.min(available);
        if effective_max_new_tokens == 0 {
            self.last_metrics = None;
            return Ok(String::new());
        }

        let config = SpeculativeConfig {
            max_new_tokens: effective_max_new_tokens,
            ..self.config
        };
        let draft_inference = self.draft.model.inference_model();
        let target_inference = self.target.model.inference_model();
        let decoder = SpeculativeDecoder::new(
            draft_inference.as_ref(),
            target_inference.as_ref(),
            &self.target.tokenizer,
        )
        .context("failed to initialize speculative decoder")?;

        let mut callback = |delta: &str| -> InferResult<()> {
            on_chunk(delta)
                .map_err(|err| InferError::Agent(format!("chat output callback failed: {err:#}")))
        };
        let output = decoder
            .generate_from_ids_stream(&prompt_ids, config, &mut callback)
            .context("speculative decoding failed")?;

        self.last_metrics = Some(output.metrics);
        Ok(output.text)
    }
}

/// Transport scheme for a parsed remote endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scheme {
    Http,
    Https,
}

impl Scheme {
    /// Default TCP port for this scheme.
    const fn default_port(self) -> u16 {
        match self {
            Self::Http => 80,
            Self::Https => 443,
        }
    }
}

/// Parsed `http://` or `https://` remote endpoint components.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedEndpoint {
    scheme: Scheme,
    host: String,
    port: u16,
    base_path: String,
}

impl ParsedEndpoint {
    /// `/v1/models` path derived from the configured chat completions endpoint.
    fn models_path(&self) -> String {
        let prefix = self
            .base_path
            .strip_suffix("/chat/completions")
            .unwrap_or(&self.base_path);
        format!("{prefix}/models")
    }

    /// `host:port` authority used for the `Host` header and connect messages.
    fn authority(&self) -> String {
        if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }
}

/// Transport stream that reads and writes either plain TCP or TLS.
enum HttpStream {
    Plain(TcpStream),
    Tls(Box<StreamOwned<ClientConnection, TcpStream>>),
}

impl Read for HttpStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Plain(stream) => stream.read(buf),
            Self::Tls(stream) => stream.read(buf),
        }
    }
}

impl Write for HttpStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Plain(stream) => stream.write(buf),
            Self::Tls(stream) => stream.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Plain(stream) => stream.flush(),
            Self::Tls(stream) => stream.flush(),
        }
    }
}

/// Remote `OpenAI`-compatible HTTP/SSE streaming backend (`--mode remote`).
pub struct RemoteChatBackend {
    endpoint: String,
    model_name: String,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
    repetition_penalty: f32,
    max_tokens: usize,
    api_key: Option<String>,
    tls_roots: Vec<Vec<u8>>,
}

impl RemoteChatBackend {
    /// Construct a new remote `OpenAI`-compatible chat client targeting `endpoint`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        endpoint: String,
        model_name: String,
        temperature: f32,
        top_p: f32,
        top_k: usize,
        min_p: f32,
        repetition_penalty: f32,
        max_tokens: usize,
        api_key: Option<String>,
    ) -> Self {
        Self {
            endpoint,
            model_name,
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            max_tokens,
            api_key,
            tls_roots: Vec::new(),
        }
    }

    /// Borrow extended sampling overrides (used by unit tests).
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn extended_sampling(&self) -> (usize, f32, f32) {
        (self.top_k, self.min_p, self.repetition_penalty)
    }

    /// Add a DER-encoded root certificate trusted for `https://` endpoints.
    ///
    /// May be called more than once to trust additional roots (for example a private CA).
    /// Certificate bytes are validated when an `https://` connection is established.
    #[allow(dead_code)] // Public builder exercised by TLS tests; binary crate exposes no lib API.
    #[must_use]
    pub fn with_tls_root_cert(mut self, cert_der: impl Into<Vec<u8>>) -> Self {
        self.tls_roots.push(cert_der.into());
        self
    }

    fn parse_endpoint(&self) -> Result<ParsedEndpoint> {
        parse_endpoint_url(&self.endpoint)
    }
}

fn parse_endpoint_url(endpoint: &str) -> Result<ParsedEndpoint> {
    let trimmed = endpoint.trim();
    if trimmed.is_empty() {
        bail!("remote endpoint must not be empty");
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        bail!("invalid remote endpoint: contains whitespace or control characters");
    }

    let lower = trimmed.to_ascii_lowercase();
    let (scheme, rest) = if lower.starts_with("https://") {
        (Scheme::Https, &trimmed["https://".len()..])
    } else if lower.starts_with("http://") {
        (Scheme::Http, &trimmed["http://".len()..])
    } else if trimmed.contains("://") {
        let scheme = trimmed.split("://").next().unwrap_or("");
        bail!("unsupported remote endpoint scheme `{scheme}://`; expected http:// or https://");
    } else {
        // Preserve compatibility with hidebound `host[:port]` endpoints.
        (Scheme::Http, trimmed)
    };

    let (authority, base_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    if authority.is_empty() {
        bail!("invalid remote endpoint `{endpoint}`: missing host");
    }
    if authority.contains('@') {
        bail!("invalid remote endpoint `{endpoint}`: userinfo is not supported");
    }

    let (host, port) = parse_authority(authority, scheme)
        .with_context(|| format!("invalid remote endpoint `{endpoint}`"))?;
    if host.is_empty() {
        bail!("invalid remote endpoint `{endpoint}`: missing host");
    }

    let base = base_path.trim_end_matches('/');
    let path = if base.ends_with("/chat/completions") {
        base.to_owned()
    } else if base.ends_with("/models") {
        format!("{}/chat/completions", base.trim_end_matches("/models"))
    } else if base.ends_with("/v1") {
        format!("{base}/chat/completions")
    } else {
        format!("{base}/v1/chat/completions")
    };
    Ok(ParsedEndpoint {
        scheme,
        host,
        port,
        base_path: path,
    })
}

/// Split a URL authority into host and port, supporting bracketed IPv6 literals.
fn parse_authority(authority: &str, scheme: Scheme) -> Result<(String, u16)> {
    if let Some(after_open) = authority.strip_prefix('[') {
        let close = after_open.find(']').context("unterminated IPv6 host")?;
        let host = &after_open[..close];
        let tail = &after_open[close + 1..];
        let port = if tail.is_empty() {
            scheme.default_port()
        } else if let Some(port_str) = tail.strip_prefix(':') {
            parse_port(port_str)?
        } else {
            bail!("invalid IPv6 authority");
        };
        return Ok((host.to_owned(), port));
    }

    match authority.split_once(':') {
        Some((host, port_str)) => {
            if host.is_empty() {
                bail!("missing host");
            }
            if port_str.contains(':') {
                bail!("invalid port; bracket IPv6 addresses like `[::1]:port`");
            }
            Ok((host.to_owned(), parse_port(port_str)?))
        }
        None => Ok((authority.to_owned(), scheme.default_port())),
    }
}

/// Parse an explicit port number from a URL authority.
fn parse_port(raw: &str) -> Result<u16> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        bail!("invalid port `{raw}`");
    }
    let port: u16 = raw
        .parse()
        .map_err(|_| anyhow::anyhow!("invalid port `{raw}`"))?;
    if port == 0 {
        bail!("port must be non-zero");
    }
    Ok(port)
}

/// Build the ring-backed TLS crypto provider (aws-lc-rs is disabled).
#[allow(deprecated)]
fn tls_crypto_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

/// Open a plain or TLS transport connection for a parsed endpoint.
fn connect(endpoint: &ParsedEndpoint, tls_roots: &[Vec<u8>]) -> Result<HttpStream> {
    let addrs = (endpoint.host.as_str(), endpoint.port)
        .to_socket_addrs()
        .with_context(|| format!("failed to resolve remote endpoint {}", endpoint.authority()))?;
    let mut connected = None;
    let mut last_err = None;
    for addr in addrs {
        match TcpStream::connect(addr) {
            Ok(stream) => {
                connected = Some(stream);
                break;
            }
            Err(err) => last_err = Some(err),
        }
    }
    let tcp = connected.ok_or_else(|| {
        let detail = last_err.map_or_else(|| "no addresses resolved".to_owned(), |e| e.to_string());
        anyhow::anyhow!(
            "failed to connect to remote endpoint {}: {detail}",
            endpoint.authority()
        )
    })?;
    let _ = tcp.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = tcp.set_write_timeout(Some(Duration::from_secs(15)));

    match endpoint.scheme {
        Scheme::Http => Ok(HttpStream::Plain(tcp)),
        Scheme::Https => connect_tls(endpoint, tcp, tls_roots),
    }
}

/// Establish a TLS session over an already-connected TCP stream.
fn connect_tls(
    endpoint: &ParsedEndpoint,
    mut tcp: TcpStream,
    tls_roots: &[Vec<u8>],
) -> Result<HttpStream> {
    let mut root_store = RootCertStore {
        roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
    };
    for (index, der) in tls_roots.iter().enumerate() {
        let cert = CertificateDer::from(der.clone());
        root_store.add(cert).with_context(|| {
            format!(
                "invalid custom TLS root certificate #{} for {}",
                index + 1,
                endpoint.authority()
            )
        })?;
    }

    let config = ClientConfig::builder_with_provider(tls_crypto_provider())
        .with_safe_default_protocol_versions()
        .context("failed to configure TLS protocol versions")?
        .with_root_certificates(root_store)
        .with_no_client_auth();
    let server_name = ServerName::try_from(endpoint.host.clone())
        .with_context(|| format!("invalid TLS server name `{}`", endpoint.host))?;
    let mut connection = ClientConnection::new(Arc::new(config), server_name)
        .context("failed to create TLS client connection")?;
    while connection.is_handshaking() {
        connection.complete_io(&mut tcp).with_context(|| {
            format!(
                "TLS handshake with remote endpoint {} failed",
                endpoint.authority()
            )
        })?;
    }
    Ok(HttpStream::Tls(Box::new(StreamOwned::new(connection, tcp))))
}

pub(crate) fn fetch_remote_models(
    endpoint_url: &str,
    api_key: Option<&str>,
    tls_roots: &[Vec<u8>],
) -> Result<Vec<ModelRow>> {
    let endpoint = parse_endpoint_url(endpoint_url)?;
    let path = endpoint.models_path();
    let host_port = endpoint.authority();
    let mut stream = connect(&endpoint, tls_roots)?;

    let mut request = format!(
        "GET {path} HTTP/1.1\r\nHost: {host_port}\r\nAccept: application/json\r\nConnection: close\r\n"
    );
    if let Some(key) = api_key {
        let _ = write!(request, "Authorization: Bearer {key}\r\n");
    }
    request.push_str("\r\n");
    stream
        .write_all(request.as_bytes())
        .context("failed to send GET /v1/models request")?;
    stream
        .flush()
        .context("failed to flush GET /v1/models request")?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .context("failed to read model list status line")?;
    if !status_line.contains(" 200 ") && !status_line.contains(" 200\r") {
        bail!(
            "remote service returned error status: {}",
            status_line.trim()
        );
    }
    loop {
        let mut header = String::new();
        let n = reader
            .read_line(&mut header)
            .context("failed to read model list response header")?;
        if n == 0 || header == "\r\n" || header == "\n" {
            break;
        }
    }

    let mut raw = String::new();
    io::Read::read_to_string(&mut reader, &mut raw)
        .context("failed to read model list response body")?;
    let json: serde_json::Value = serde_json::from_str(raw.trim())
        .context("remote service returned invalid JSON for /v1/models")?;
    let data = json
        .get("data")
        .and_then(serde_json::Value::as_array)
        .context("remote model list response is missing a `data` array")?;

    let mut rows = Vec::with_capacity(data.len());
    for item in data {
        let Some(id) = item.get("id").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let version = item
            .get("version")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("-")
            .to_owned();
        let format = item
            .get("quantization")
            .and_then(serde_json::Value::as_str)
            .or_else(|| item.get("format").and_then(serde_json::Value::as_str))
            .unwrap_or("-")
            .to_owned();
        let sha256 = item
            .get("sha256")
            .and_then(serde_json::Value::as_str)
            .map_or_else(
                || "-".to_owned(),
                |digest| digest.chars().take(12).collect::<String>(),
            );
        rows.push(ModelRow {
            id: id.to_owned(),
            version,
            format,
            size_bytes: item.get("size_bytes").and_then(serde_json::Value::as_u64),
            sha256,
            source: "remote".to_owned(),
        });
    }
    rows.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(rows)
}

impl ChatBackend for RemoteChatBackend {
    fn mode_name(&self) -> &'static str {
        "remote"
    }

    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn set_model(&mut self, model: String) -> Result<()> {
        self.model_name = model;
        Ok(())
    }

    fn list_backend_models(&self) -> Result<Option<BackendModelList>> {
        let models = fetch_remote_models(&self.endpoint, self.api_key.as_deref(), &self.tls_roots)?;
        Ok(Some(BackendModelList {
            source: self.endpoint.clone(),
            models,
        }))
    }

    fn stream_reply(
        &mut self,
        messages: &[ChatMessage],
        on_chunk: &mut dyn FnMut(&str) -> Result<()>,
    ) -> Result<String> {
        let endpoint = self.parse_endpoint()?;
        let host_port = endpoint.authority();
        let path = &endpoint.base_path;
        let payload = serde_json::json!({
            "model": self.model_name,
            "stream": true,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "repetition_penalty": self.repetition_penalty,
            "max_tokens": self.max_tokens,
            "messages": messages.iter().map(|m| serde_json::json!({
                "role": role_label(m.role),
                "content": m.content,
            })).collect::<Vec<_>>(),
        });
        let body = serde_json::to_string(&payload).context("failed to serialize chat request")?;

        let mut stream = connect(&endpoint, &self.tls_roots)?;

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

    fn set_model(&mut self, model: String) -> Result<()> {
        self.model_name = model;
        Ok(())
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
        self.run_loop(writer, |_writer| {
            let mut raw_line = Vec::new();
            let bytes_read = reader.read_until(b'\n', &mut raw_line)?;
            if bytes_read == 0 {
                Ok(None)
            } else {
                Ok(Some(raw_line))
            }
        })
    }

    /// Run the REPL against an interactive terminal with UTF-8-aware line editing.
    pub fn run_interactive<W: Write>(&mut self, writer: &mut W) -> Result<()> {
        let mut editor = crate::tty::LineEditor::new()?;
        self.run_loop(writer, |writer| editor.read_line(writer))
    }

    fn run_loop<W, F>(&mut self, writer: &mut W, mut next_line: F) -> Result<()>
    where
        W: Write,
        F: FnMut(&mut W) -> Result<Option<Vec<u8>>>,
    {
        writeln!(
            writer,
            "BitOS Intelligence Chat [mode={}, model={}]",
            self.backend.mode_name(),
            self.backend.model_name()
        )?;
        writeln!(
            writer,
            "Commands: /help | /clear | /model | /models | /system | /retry | /status | /save | /exit"
        )?;

        loop {
            write!(writer, "\n> ")?;
            writer.flush()?;

            let Some(raw_line) = next_line(writer)? else {
                writeln!(writer, "\nGoodbye.")?;
                break;
            };

            let line = if let Ok(line) = std::str::from_utf8(&raw_line) {
                line.strip_prefix('\u{feff}').unwrap_or(line)
            } else {
                let hex = raw_line
                    .iter()
                    .take(64)
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                writeln!(
                    writer,
                    "\n[error] input is not valid UTF-8 (bytes: {hex}); please check the terminal encoding"
                )?;
                continue;
            };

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
            match self.generate_reply(writer) {
                Ok(reply) => self.messages.push(ChatMessage::assistant(reply)),
                Err(err) => {
                    self.messages.pop();
                    writeln!(writer, "\n[error] {err}")?;
                }
            }
        }
        Ok(())
    }

    fn generate_reply<W: Write>(&mut self, writer: &mut W) -> Result<String> {
        let mut spinner = crate::tty::Spinner::start("Thinking");
        let reply = {
            let mut on_chunk = |delta: &str| -> Result<()> {
                spinner.stop();
                write!(writer, "{delta}")?;
                writer.flush()?;
                Ok(())
            };
            self.backend.stream_reply(&self.messages, &mut on_chunk)
        };
        spinner.stop();
        let reply = reply?;
        writeln!(writer)?;
        Ok(reply)
    }

    fn apply_system_prompt(&mut self) {
        let prompt = self.system_prompt.clone();
        if let Some(first) = self.messages.first_mut()
            && first.role == ChatRole::System
        {
            first.content = prompt;
            return;
        }
        self.messages.insert(0, ChatMessage::system(prompt));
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
            "/clear" | "/reset" => {
                self.messages.clear();
                self.messages
                    .push(ChatMessage::system(self.system_prompt.clone()));
                writeln!(writer, "Conversation history cleared.")?;
            }
            "/model" => {
                if arg.is_empty() {
                    writeln!(writer, "Active model: {}", self.backend.model_name())?;
                } else {
                    match self.backend.set_model(arg.to_owned()) {
                        Ok(()) => {
                            writeln!(writer, "Switched model to: {}", self.backend.model_name())?;
                        }
                        Err(err) => writeln!(writer, "[error] {err}")?,
                    }
                }
            }
            "/models" => {
                if let Err(err) = self.list_models(arg, writer) {
                    writeln!(writer, "[error] {err:#}")?;
                }
            }
            "/system" => {
                if arg.is_empty() {
                    writeln!(writer, "System prompt: {}", self.system_prompt)?;
                } else if arg.eq_ignore_ascii_case("reset") {
                    DEFAULT_SYSTEM_PROMPT.clone_into(&mut self.system_prompt);
                    self.apply_system_prompt();
                    writeln!(writer, "System prompt reset to default.")?;
                } else {
                    arg.clone_into(&mut self.system_prompt);
                    self.apply_system_prompt();
                    writeln!(writer, "System prompt updated.")?;
                }
            }
            "/retry" => {
                if self
                    .messages
                    .last()
                    .is_some_and(|m| m.role == ChatRole::Assistant)
                {
                    self.messages.pop();
                }
                if self
                    .messages
                    .last()
                    .is_some_and(|m| m.role == ChatRole::User)
                {
                    match self.generate_reply(writer) {
                        Ok(reply) => self.messages.push(ChatMessage::assistant(reply)),
                        Err(err) => writeln!(writer, "\n[error] {err}")?,
                    }
                } else {
                    writeln!(writer, "Nothing to retry. Send a message first.")?;
                }
            }
            "/status" => {
                self.print_status(writer)?;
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
                    "Available commands:\n  /clear, /reset  Clear conversation history\n  /model [name]   Show or switch active model\n  /models [src]   List models from local store, folder, or http(s) service\n  /system [text]  Show, set, or `reset` the system prompt\n  /retry          Regenerate the last assistant reply\n  /status         Show mode, model, and message counts\n  /save <path>    Save transcript as Markdown (.md) or JSON (.json)\n  /exit, /quit    Exit chat"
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

    fn print_status<W: Write>(&self, writer: &mut W) -> io::Result<()> {
        let (mut user, mut assistant, mut system, mut tool) = (0, 0, 0, 0);
        for msg in &self.messages {
            match msg.role {
                ChatRole::User => user += 1,
                ChatRole::Assistant => assistant += 1,
                ChatRole::System => system += 1,
                ChatRole::Tool => tool += 1,
            }
        }
        writeln!(writer, "Chat status:")?;
        writeln!(writer, "  Mode: {}", self.backend.mode_name())?;
        writeln!(writer, "  Model: {}", self.backend.model_name())?;
        writeln!(
            writer,
            "  Messages: {} ({} user, {} assistant, {} system, {} tool)",
            self.messages.len(),
            user,
            assistant,
            system,
            tool
        )?;
        writeln!(writer, "  System prompt: {}", self.system_prompt)?;
        Ok(())
    }

    fn list_models<W: Write>(&self, arg: &str, writer: &mut W) -> Result<()> {
        let active = self.backend.model_name();
        let mode = self.backend.mode_name();
        if !arg.is_empty() {
            let path = Path::new(arg);
            if path.is_dir() {
                let mut spinner =
                    crate::tty::Spinner::start(format!("Scanning models in {}", path.display()));
                let rows = list_folder_models(path);
                spinner.stop();
                let rows = rows?;
                write_model_list(writer, &rows, active, mode, &ModelListSource::Folder(path))?;
                return Ok(());
            }
            if path.is_file() {
                let row = ModelRow::from_file(path)?;
                write_model_list(writer, &[row], active, mode, &ModelListSource::File(path))?;
                return Ok(());
            }
            if arg.starts_with("http://") || arg.starts_with("https://") {
                let api_key = std::env::var("BITOS_AI_API_KEY").ok();
                let mut spinner = crate::tty::Spinner::start(format!("Fetching models from {arg}"));
                let rows = fetch_remote_models(arg, api_key.as_deref(), &[]);
                spinner.stop();
                let rows = rows?;
                write_model_list(writer, &rows, active, mode, &ModelListSource::Remote(arg))?;
                return Ok(());
            }
            writeln!(
                writer,
                "[error] `{arg}` is not a directory, model file, or http(s) service URL"
            )?;
            return Ok(());
        }
        if let Some(listing) = self.backend.list_backend_models()? {
            write_model_list(
                writer,
                &listing.models,
                active,
                mode,
                &ModelListSource::Remote(&listing.source),
            )?;
            return Ok(());
        }
        let store = bitos_ai_store::Store::resolve();
        let models = store
            .list_models()
            .context("failed to list installed models")?;
        let rows: Vec<ModelRow> = models.iter().map(ModelRow::from_manifest).collect();
        let models_dir = store.paths().models_dir();
        write_model_list(
            writer,
            &rows,
            active,
            mode,
            &ModelListSource::Store(&models_dir),
        )?;
        Ok(())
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

pub(crate) fn list_folder_models(dir: &Path) -> Result<Vec<ModelRow>> {
    let mut rows = Vec::new();
    let entries = std::fs::read_dir(dir)
        .with_context(|| format!("failed to read models directory {}", dir.display()))?;
    for entry in entries {
        let entry = entry.with_context(|| format!("failed to read entry in {}", dir.display()))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(format) = path
            .extension()
            .and_then(OsStr::to_str)
            .map(str::to_ascii_lowercase)
        else {
            continue;
        };
        if !matches!(format.as_str(), "safetensors" | "btq") {
            continue;
        }
        let size = entry.metadata().ok().map(|meta| meta.len());
        rows.push(ModelRow {
            id: path.display().to_string(),
            version: "-".to_owned(),
            format,
            size_bytes: size,
            sha256: "-".to_owned(),
            source: "folder".to_owned(),
        });
    }
    rows.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(rows)
}

enum ModelListSource<'a> {
    Store(&'a Path),
    Folder(&'a Path),
    File(&'a Path),
    Remote(&'a str),
}

fn write_model_list<W: Write>(
    writer: &mut W,
    models: &[ModelRow],
    active: &str,
    mode: &str,
    source: &ModelListSource<'_>,
) -> io::Result<()> {
    writeln!(writer, "Active model: {active} (mode: {mode})")?;
    if models.is_empty() {
        match source {
            ModelListSource::Store(dir) => {
                writeln!(writer, "No models installed in {}", dir.display())?;
                writeln!(
                    writer,
                    "Import one with: bitos-ai model import <path> --id <id>"
                )?;
            }
            ModelListSource::Folder(dir) => {
                writeln!(
                    writer,
                    "No model files (.safetensors, .btq) found in {}",
                    dir.display()
                )?;
            }
            ModelListSource::File(path) => {
                writeln!(writer, "No model found at {}", path.display())?;
            }
            ModelListSource::Remote(endpoint) => {
                writeln!(writer, "Remote service {endpoint} returned no models")?;
            }
        }
        return Ok(());
    }
    match source {
        ModelListSource::Store(dir) => {
            writeln!(writer, "Installed models in {}:", dir.display())?;
        }
        ModelListSource::Folder(dir) => {
            writeln!(writer, "Models found in {}:", dir.display())?;
        }
        ModelListSource::File(path) => {
            writeln!(writer, "Model file {}:", path.display())?;
        }
        ModelListSource::Remote(endpoint) => {
            writeln!(writer, "Models from {endpoint}:")?;
        }
    }
    write_model_table(writer, models, Some(active))
}

/// Write the aligned model table shared by `chat /models` and `model list`.
pub(crate) fn write_model_table<W: Write>(
    writer: &mut W,
    models: &[ModelRow],
    active: Option<&str>,
) -> io::Result<()> {
    writeln!(
        writer,
        "  {:<24} {:<10} {:<12} {:<12} {:<12} SOURCE",
        "ID", "VERSION", "FORMAT", "SIZE", "SHA256"
    )?;
    for entry in models {
        let marker = if active.is_some_and(|active| active == entry.id) {
            '*'
        } else {
            ' '
        };
        writeln!(
            writer,
            "{marker} {:<24} {:<10} {:<12} {:<12} {:<12} {}",
            entry.id,
            entry.version,
            entry.format,
            crate::cmd_model::format_size(entry.size_bytes),
            entry.sha256,
            entry.source
        )?;
    }
    Ok(())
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

/// Validate sampling flags shared by `chat` and `agent`.
///
/// `top_k == 0` disables Top-K filtering and is accepted; any `usize` is valid.
pub(crate) fn validate_sampling_args(min_p: f32, repetition_penalty: f32) -> Result<()> {
    if !min_p.is_finite() || !(0.0..1.0).contains(&min_p) {
        bail!("`--min-p` must be finite and within [0.0, 1.0) (got {min_p})");
    }
    if !repetition_penalty.is_finite() || repetition_penalty <= 0.0 {
        bail!("`--repetition-penalty` must be finite and > 0.0 (got {repetition_penalty})");
    }
    Ok(())
}

fn validate_draft_args(args: &ChatArgs) -> Result<()> {
    if !(DRAFT_K_MIN..=DRAFT_K_MAX).contains(&args.draft_k) {
        bail!(
            "`--draft-k` must be between {DRAFT_K_MIN} and {DRAFT_K_MAX} (got {})",
            args.draft_k
        );
    }
    if args.draft_model.is_none() {
        return Ok(());
    }
    if !matches!(args.mode, RuntimeModeArg::Local) {
        bail!("`--draft-model` is only supported with `--mode local`");
    }
    if (args.top_p - DEFAULT_TOP_P).abs() > 1e-6 {
        bail!(
            "`--top-p` is not supported with `--draft-model` (speculative decoding uses temperature and seed only)"
        );
    }
    if args.top_k != DEFAULT_TOP_K {
        bail!(
            "`--top-k` is not supported with `--draft-model` (speculative decoding uses temperature and seed only)"
        );
    }
    if (args.min_p - DEFAULT_MIN_P).abs() > 1e-6 {
        bail!(
            "`--min-p` is not supported with `--draft-model` (speculative decoding uses temperature and seed only)"
        );
    }
    if (args.repetition_penalty - DEFAULT_REPETITION_PENALTY).abs() > 1e-6 {
        bail!(
            "`--repetition-penalty` is not supported with `--draft-model` (speculative decoding uses temperature and seed only)"
        );
    }
    Ok(())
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

/// Run a chat REPL on the terminal (UTF-8-aware line editing) or on piped input.
fn run_repl<B: ChatBackend>(
    mut repl: ChatRepl<B>,
    stdin: &io::Stdin,
    stdout: &mut io::Stdout,
) -> Result<()> {
    if stdin.is_terminal() {
        repl.run_interactive(stdout)
    } else {
        repl.run_io(stdin.lock(), stdout)
    }
}

/// Entry point for `bitos-ai chat` wired from `main.rs`.
pub fn run_chat(args: &ChatArgs) -> Result<()> {
    validate_sampling_args(args.min_p, args.repetition_penalty)?;
    validate_draft_args(args)?;
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    match args.mode {
        RuntimeModeArg::Local => {
            if args.draft_model.is_some() {
                let backend = SpeculativeChatBackend::from_args(args)?;
                run_repl(ChatRepl::new(backend), &stdin, &mut stdout)
            } else {
                let backend = LocalChatBackend::from_args(args)?;
                run_repl(ChatRepl::new(backend), &stdin, &mut stdout)
            }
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
                args.top_k,
                args.min_p,
                args.repetition_penalty,
                args.max_tokens,
                api_key,
            );
            run_repl(ChatRepl::new(backend), &stdin, &mut stdout)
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
                run_repl(ChatRepl::new(backend), &stdin, &mut stdout)
            } else {
                let transport = WebSocketRelayTransport::new(relay_urls.clone())
                    .context("failed to configure Nostr WebSocket transport")?;
                let pool = RelayPool::new(relay_urls, transport)
                    .context("failed to initialize Nostr relay pool")?;
                let client = DvmClient::new(keys, pool);
                let backend =
                    NostrChatBackend::new(client, model_name, args.npub.clone(), args.max_tokens);
                run_repl(ChatRepl::new(backend), &stdin, &mut stdout)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::Cursor;
    use std::net::TcpListener;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, mpsc};
    use std::thread;
    use std::time::{SystemTime, UNIX_EPOCH};

    use bitos_ai_core::nn::Linear;
    use bitos_ai_core::{DType, Device, Tensor, Var};
    use bitos_ai_model::{ModelConfig, TransformerLM};
    use bitos_ai_net::nostr::DvmProvider;
    use bitos_ai_tokenizer::ByteLevelTokenizer;
    use rustls::pki_types::{PrivateKeyDer, PrivatePkcs8KeyDer};
    use rustls::{ServerConfig, ServerConnection};

    use super::*;
    use crate::model_io::LoadedModel;

    const CA_CERT_DER: &[u8] = include_bytes!("../tests/fixtures/ca_cert.der");
    const SERVER_CERT_DER: &[u8] = include_bytes!("../tests/fixtures/server_cert.der");
    const SERVER_KEY_DER: &[u8] = include_bytes!("../tests/fixtures/server_key_pkcs8.der");

    /// Captured HTTP request recorded by [`HttpsMockServer`].
    #[derive(Debug)]
    struct CapturedRequest {
        method: String,
        path: String,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    }

    impl CapturedRequest {
        fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(key, _)| key.eq_ignore_ascii_case(name))
                .map(|(_, value)| value.as_str())
        }
    }

    /// Multi-connection local HTTPS mock server for TLS tests.
    struct HttpsMockServer {
        port: u16,
        shutdown: Arc<AtomicBool>,
        captured: mpsc::Receiver<CapturedRequest>,
        accept_handle: Option<thread::JoinHandle<()>>,
        connection_handles: Arc<Mutex<Vec<thread::JoinHandle<()>>>>,
    }

    impl HttpsMockServer {
        fn start_sse() -> Self {
            Self::start(true)
        }

        fn start_json() -> Self {
            Self::start(false)
        }

        fn start(stream_sse: bool) -> Self {
            let config = ServerConfig::builder_with_provider(tls_crypto_provider())
                .with_safe_default_protocol_versions()
                .unwrap()
                .with_no_client_auth()
                .with_single_cert(
                    vec![
                        CertificateDer::from(SERVER_CERT_DER.to_vec()),
                        CertificateDer::from(CA_CERT_DER.to_vec()),
                    ],
                    PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(SERVER_KEY_DER.to_vec())),
                )
                .unwrap();
            let config = Arc::new(config);
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let port = listener.local_addr().unwrap().port();
            let shutdown = Arc::new(AtomicBool::new(false));
            let (tx, rx) = mpsc::channel();
            let connection_handles = Arc::new(Mutex::new(Vec::new()));
            let loop_shutdown = Arc::clone(&shutdown);
            let loop_handles = Arc::clone(&connection_handles);
            let accept_handle = thread::spawn(move || {
                while !loop_shutdown.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let config = Arc::clone(&config);
                            let tx = tx.clone();
                            let handle = thread::spawn(move || {
                                handle_https_connection(stream, config, stream_sse, &tx);
                            });
                            if let Ok(mut handles) = loop_handles.lock() {
                                handles.push(handle);
                            }
                        }
                        Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            });
            Self {
                port,
                shutdown,
                captured: rx,
                accept_handle: Some(accept_handle),
                connection_handles,
            }
        }

        fn endpoint(&self) -> String {
            format!("https://localhost:{}", self.port)
        }

        fn next_request(&self) -> CapturedRequest {
            self.captured.recv_timeout(Duration::from_secs(10)).unwrap()
        }
    }

    impl Drop for HttpsMockServer {
        fn drop(&mut self) {
            self.shutdown.store(true, Ordering::SeqCst);
            if let Some(handle) = self.accept_handle.take() {
                let _ = handle.join();
            }
            let handles = if let Ok(mut guard) = self.connection_handles.lock() {
                std::mem::take(&mut *guard)
            } else {
                Vec::new()
            };
            for handle in handles {
                let _ = handle.join();
            }
        }
    }

    /// Handle one accepted HTTPS connection: read one request, reply, then close.
    fn handle_https_connection(
        stream: TcpStream,
        config: Arc<ServerConfig>,
        stream_sse: bool,
        captured: &mpsc::Sender<CapturedRequest>,
    ) {
        if stream.set_nonblocking(false).is_err() {
            return;
        }
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
        let Ok(connection) = ServerConnection::new(config) else {
            return;
        };
        let mut tls = StreamOwned::new(connection, stream);
        let mut buf = Vec::new();
        let mut tmp = [0_u8; 2048];
        let header_end = loop {
            match tls.read(&mut tmp) {
                Ok(0) | Err(_) => return,
                Ok(n) => {
                    buf.extend_from_slice(&tmp[..n]);
                    if let Some(pos) = buf.windows(4).position(|window| window == b"\r\n\r\n") {
                        break pos + 4;
                    }
                }
            }
        };

        let head_text = String::from_utf8_lossy(&buf[..header_end - 4]).into_owned();
        let mut lines = head_text.split("\r\n");
        let request_line = lines.next().unwrap_or_default();
        let mut parts = request_line.split_whitespace();
        let method = parts.next().unwrap_or_default().to_owned();
        let path = parts.next().unwrap_or_default().to_owned();
        let mut headers = Vec::new();
        let mut content_length = 0_usize;
        for line in lines {
            if line.is_empty() {
                continue;
            }
            if let Some((name, value)) = line.split_once(':') {
                let name = name.trim().to_owned();
                let value = value.trim().to_owned();
                if name.eq_ignore_ascii_case("content-length") {
                    content_length = value.parse().unwrap_or(0);
                }
                headers.push((name, value));
            }
        }
        while buf.len() < header_end + content_length {
            match tls.read(&mut tmp) {
                Ok(0) | Err(_) => break,
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
            }
        }
        let end = (header_end + content_length).min(buf.len());
        let body = buf[header_end..end].to_vec();

        let (content_type, payload) = if stream_sse {
            ("text/event-stream", https_sse_body())
        } else {
            (
                "application/json",
                r#"{"id":"chatcmpl-https","object":"chat.completion","created":1,"model":"model","choices":[{"index":0,"message":{"role":"assistant","content":"secure json"},"finish_reason":"stop"}]}"#.to_owned(),
            )
        };
        let _ = captured.send(CapturedRequest {
            method,
            path,
            headers,
            body,
        });
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            payload.len()
        );
        let mut response = head.into_bytes();
        response.extend_from_slice(payload.as_bytes());
        if tls.write_all(&response).is_ok() {
            let _ = tls.flush();
        }
        tls.conn.send_close_notify();
        let _ = tls.flush();
    }

    /// Build an SSE chat completion stream body for HTTPS tests.
    fn https_sse_body() -> String {
        let chunks = [
            r#"{"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}"#,
            r#"{"choices":[{"index":0,"delta":{"content":"secure "},"finish_reason":null}]}"#,
            r#"{"choices":[{"index":0,"delta":{"content":"https!"},"finish_reason":"stop"}]}"#,
        ];
        let mut body = String::new();
        for chunk in chunks {
            body.push_str("data: ");
            body.push_str(chunk);
            body.push_str("\n\n");
        }
        body.push_str("data: [DONE]\n\n");
        body
    }

    #[test]
    fn models_listing_marks_active_model() {
        let entry: bitos_ai_model::ModelManifestEntry = serde_json::from_value(serde_json::json!({
            "id": "seed",
            "version": "0.1.0",
            "architecture": "transformer",
            "license": "apache-2.0",
            "provenance": "local",
            "sha256": "258613377b92deadbeef",
            "weights_path": "models/seed.safetensors",
            "format": "safetensors",
            "size_bytes": 1_048_576_u64,
            "source": "import",
        }))
        .unwrap();
        let mut out = Vec::new();
        write_model_list(
            &mut out,
            &[ModelRow::from_manifest(&entry)],
            "seed",
            "local",
            &ModelListSource::Store(Path::new("/tmp/models")),
        )
        .unwrap();
        let rendered = String::from_utf8(out).unwrap();
        assert!(rendered.contains("Active model: seed (mode: local)"));
        assert!(rendered.contains("Installed models in /tmp/models:"));
        assert!(rendered.contains("* seed"));
        assert!(rendered.contains("safetensors"));
        assert!(rendered.contains("1.0 MiB"));
    }

    #[test]
    fn models_listing_reports_empty_store() {
        let mut out = Vec::new();
        write_model_list(
            &mut out,
            &[],
            "demo",
            "local",
            &ModelListSource::Store(Path::new("/tmp/models")),
        )
        .unwrap();
        let rendered = String::from_utf8(out).unwrap();
        assert!(rendered.contains("No models installed in /tmp/models"));
    }

    #[test]
    fn models_command_lists_models_from_folder_and_ignores_other_files() {
        let dir = temp_test_dir("models-folder");
        write_test_model(&dir.join("tiny.safetensors"), &test_model_config(64), 1).unwrap();
        std::fs::write(dir.join("readme.txt"), b"not a model").unwrap();
        let backend = LocalChatBackend::from_args(&local_args(None, None, 0, 4)).unwrap();
        let mut repl = ChatRepl::new(backend);
        let mut out = Vec::new();
        repl.handle_command(&format!("/models {}", dir.display()), &mut out)
            .unwrap();
        let rendered = String::from_utf8(out).unwrap();
        assert!(rendered.contains("Models found in"));
        assert!(rendered.contains("tiny.safetensors"));
        assert!(rendered.contains("safetensors"));
        assert!(!rendered.contains("readme.txt"));

        let mut out = Vec::new();
        repl.handle_command("/models /no/such/models/dir", &mut out)
            .unwrap();
        let rendered = String::from_utf8(out).unwrap();
        assert!(rendered.contains("is not a directory, model file, or http(s) service URL"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn remote_models_are_fetched_from_service_endpoint() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let captured = Arc::new(Mutex::new(String::new()));
        let captured_server = Arc::clone(&captured);
        let server = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0_u8; 2048];
            let n = io::Read::read(&mut sock, &mut buf).unwrap();
            *captured_server.lock().unwrap() = String::from_utf8_lossy(&buf[..n]).into_owned();
            let body = r#"{"object":"list","data":[{"id":"alpha","object":"model","created":1,"owned_by":"bitos-ai","quantization":"q4_0","size_bytes":1048576},{"id":"beta","object":"model","created":1,"owned_by":"other"}]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(response.as_bytes()).unwrap();
        });
        let endpoint = format!("http://{addr}");
        let backend = RemoteChatBackend::new(
            endpoint.clone(),
            "alpha".to_owned(),
            0.7,
            0.9,
            40,
            0.05,
            1.1,
            64,
            None,
        );
        let mut repl = ChatRepl::new(backend);
        let mut out = Vec::new();
        repl.handle_command("/models", &mut out).unwrap();
        server.join().unwrap();
        let request = captured.lock().unwrap().clone();
        assert!(request.starts_with("GET /v1/models HTTP/1.1\r\n"));
        let rendered = String::from_utf8(out).unwrap();
        assert!(rendered.contains(&format!("Models from {endpoint}:")));
        assert!(rendered.contains("* alpha"));
        assert!(rendered.contains("q4_0"));
        assert!(rendered.contains("1.0 MiB"));
        assert!(rendered.contains("beta"));
    }

    #[test]
    fn repl_recognizes_models_command() {
        let backend = LocalChatBackend::from_args(&local_args(None, None, 0, 4)).unwrap();
        let mut repl = ChatRepl::new(backend);
        let mut out = Vec::new();
        repl.handle_command("/models", &mut out).unwrap();
        let rendered = String::from_utf8(out).unwrap();
        assert!(rendered.contains("Active model: bitos-nano-local"));
        assert!(
            rendered.contains("Installed models in") || rendered.contains("No models installed")
        );
    }

    #[test]
    fn local_repl_streams_and_executes_slash_commands() {
        let args = ChatArgs {
            mode: RuntimeModeArg::Local,
            model: None,
            endpoint: None,
            npub: None,
            relays: None,
            tokenizer: None,
            temp: 0.0,
            top_p: 0.9,
            top_k: 40,
            min_p: 0.05,
            repetition_penalty: 1.1,
            max_tokens: 6,
            draft_model: None,
            draft_k: 4,
        };
        let backend = LocalChatBackend::from_args(&args).unwrap();
        let mut repl = ChatRepl::new(backend);

        let dir = temp_test_dir("repl-switch");
        let switch_path = dir.join("switch.safetensors");
        write_test_model(&switch_path, &test_model_config(128), 3).unwrap();
        let switch_label = switch_path.display().to_string();

        let save_md = std::env::temp_dir().join("bitos_chat_test.md");
        let save_json = std::env::temp_dir().join("bitos_chat_test.json");
        let script = format!(
            "/model\n/model {switch_label}\nສະບາຍດີ สวัสดี Hello\n/save {}\n/save {}\n/clear\n/exit\n",
            save_md.display(),
            save_json.display()
        );

        let mut out = Vec::new();
        repl.run_io(Cursor::new(script), &mut out).unwrap();
        let rendered = String::from_utf8(out).unwrap();

        assert!(rendered.contains("Active model: bitos-nano-local"));
        assert!(rendered.contains(&format!("Switched model to: {switch_label}")));
        assert!(rendered.contains("Conversation history cleared."));
        assert!(rendered.contains("Goodbye."));
        assert_eq!(repl.messages().len(), 1); // system prompt retained after /clear

        let md_text = std::fs::read_to_string(&save_md).unwrap();
        assert!(md_text.contains("ສະບາຍດີ สวัสดี Hello"));
        assert!(md_text.contains(&switch_label));

        let json_text = std::fs::read_to_string(&save_json).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json_text).unwrap();
        assert_eq!(parsed["mode"], "local");
        assert_eq!(parsed["model"], switch_label);
        assert_eq!(parsed["messages"].as_array().unwrap().len(), 3);

        let _ = std::fs::remove_file(save_md);
        let _ = std::fs::remove_file(save_json);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn repl_system_status_and_reset_commands() {
        let backend = LocalChatBackend::from_args(&local_args(None, None, 4, 4)).unwrap();
        let mut repl = ChatRepl::new(backend);
        let mut out = Vec::new();

        repl.handle_command("/system Be concise.", &mut out)
            .unwrap();
        assert_eq!(repl.messages()[0].content, "Be concise.");

        repl.handle_command("/system", &mut out).unwrap();
        repl.handle_command("/status", &mut out).unwrap();
        repl.handle_command("/retry", &mut out).unwrap();
        repl.handle_command("/system reset", &mut out).unwrap();
        assert_eq!(repl.messages()[0].content, DEFAULT_SYSTEM_PROMPT);

        repl.handle_command("/models", &mut out).unwrap();
        let rendered = String::from_utf8(out).unwrap();
        assert!(rendered.contains("System prompt: Be concise."));
        assert!(rendered.contains("Chat status:"));
        assert!(rendered.contains("Mode: local"));
        assert!(rendered.contains("Model: bitos-nano-local"));
        assert!(rendered.contains("Messages: 1 (0 user, 0 assistant, 1 system, 0 tool)"));
        assert!(rendered.contains("Nothing to retry. Send a message first."));
        assert!(rendered.contains("System prompt reset to default."));
    }

    #[test]
    fn repl_retry_regenerates_last_reply_and_reset_clears_history() {
        let backend = LocalChatBackend::from_args(&local_args(None, None, 4, 4)).unwrap();
        let mut repl = ChatRepl::new(backend);
        let script = "Hello\n/retry\n/status\n/reset\n/exit\n";
        let mut out = Vec::new();
        repl.run_io(Cursor::new(script), &mut out).unwrap();
        let rendered = String::from_utf8(out).unwrap();
        assert!(!rendered.contains("Nothing to retry"));
        assert!(!rendered.contains("Unknown command"));
        assert!(rendered.contains("Messages: 3 (1 user, 1 assistant, 1 system, 0 tool)"));
        assert!(rendered.contains("Conversation history cleared."));
        assert_eq!(repl.messages().len(), 1);
    }

    #[test]
    fn local_token_streaming_preserves_split_thai_and_lao_utf8() {
        let tokenizer = LoadedTokenizer::byte();
        let text = "ສະບາຍດີ ພາສາລາວ สวัสดีครับ 🇱🇦🇹🇭";
        let ids = tokenizer.encode(text).unwrap();

        let mut utf8 = Utf8StreamDecoder::new();
        let mut assembled = String::new();
        for id in ids {
            let delta = push_token_delta(&tokenizer, &mut utf8, id).unwrap();
            assert!(
                !delta.contains('\u{FFFD}'),
                "split UTF-8 byte produced replacement char: {delta:?}"
            );
            assembled.push_str(&delta);
        }
        assembled.push_str(&utf8.flush());

        assert_eq!(assembled, text);
    }

    #[test]
    fn repl_handles_invalid_utf8_and_bom_prefixed_commands() {
        let backend = LocalChatBackend::from_args(&local_args(None, None, 0, 4)).unwrap();
        let mut repl = ChatRepl::new(backend);

        let mut input = Vec::new();
        input.extend_from_slice(&[0xFF, 0xFE, b'\n']);
        input.extend_from_slice("\u{feff}/exit\n".as_bytes());
        let mut out = Vec::new();
        repl.run_io(Cursor::new(input), &mut out).unwrap();

        let rendered = String::from_utf8(out).unwrap();
        assert!(rendered.contains("[error] input is not valid UTF-8"));
        assert!(rendered.contains("ff fe"));
        assert!(rendered.contains("Goodbye."));
    }

    #[test]
    fn remote_mode_streams_openai_sse_chunks() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let captured = Arc::new(Mutex::new(Vec::<u8>::new()));
        let captured_server = Arc::clone(&captured);

        let server = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = Vec::new();
            let mut tmp = [0u8; 1024];
            let mut header_end = None;
            let mut content_length = 0_usize;
            loop {
                let n = io::Read::read(&mut sock, &mut tmp).unwrap();
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if header_end.is_none()
                    && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    let head = String::from_utf8_lossy(&buf[..pos]);
                    for line in head.lines() {
                        if let Some((name, value)) = line.split_once(':')
                            && name.eq_ignore_ascii_case("content-length")
                        {
                            content_length = value.trim().parse().unwrap_or(0);
                        }
                    }
                    header_end = Some(pos + 4);
                }
                if let Some(end) = header_end
                    && buf.len() >= end + content_length
                {
                    break;
                }
            }
            *captured_server.lock().unwrap() = buf;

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
            17,
            0.07,
            1.25,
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

        let raw = captured.lock().unwrap();
        let body_start = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .map_or(0, |pos| pos + 4);
        let body: serde_json::Value = serde_json::from_slice(&raw[body_start..]).unwrap();
        assert!((body["temperature"].as_f64().unwrap() - 0.7).abs() < 1e-6);
        assert!((body["top_p"].as_f64().unwrap() - 0.9).abs() < 1e-6);
        assert_eq!(body["top_k"], 17);
        assert!((body["min_p"].as_f64().unwrap() - 0.07).abs() < 1e-6);
        assert!((body["repetition_penalty"].as_f64().unwrap() - 1.25).abs() < 1e-6);
        assert_eq!(body["max_tokens"], 64);
        assert_eq!(body["messages"][0]["content"], "Hi");
    }

    #[test]
    fn local_backend_applies_extended_sampling_options() {
        let default_args = local_args(None, None, 8, 4);
        let backend = LocalChatBackend::from_args(&default_args).unwrap();
        let sampling = backend.sampling();
        assert!(sampling.temperature.abs() < 1e-6);
        assert!((sampling.top_p - 0.9).abs() < 1e-6);
        assert_eq!(sampling.top_k, 40);
        assert!((sampling.min_p - 0.05).abs() < 1e-6);
        assert!((sampling.repetition_penalty - 1.1).abs() < 1e-6);
        assert_eq!(sampling.max_new_tokens, 8);

        let mut custom = local_args(None, None, 6, 4);
        custom.top_k = 0;
        custom.min_p = 0.1;
        custom.repetition_penalty = 1.3;
        let backend = LocalChatBackend::from_args(&custom).unwrap();
        let sampling = backend.sampling();
        assert_eq!(sampling.top_k, 0);
        assert!((sampling.min_p - 0.1).abs() < 1e-6);
        assert!((sampling.repetition_penalty - 1.3).abs() < 1e-6);
        assert_eq!(sampling.max_new_tokens, 6);
    }

    #[test]
    fn sampling_validation_rejects_invalid_values_and_allows_top_k_zero() {
        assert!(validate_sampling_args(0.0, 1.0).is_ok());
        assert!(validate_sampling_args(0.999, 1.0001).is_ok());

        for bad in [-0.1_f32, 1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let err = validate_sampling_args(bad, 1.1).unwrap_err();
            let message = err.to_string();
            assert!(message.contains("--min-p"), "unexpected error: {message}");
        }
        for bad in [0.0_f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let err = validate_sampling_args(0.05, bad).unwrap_err();
            let message = err.to_string();
            assert!(
                message.contains("--repetition-penalty"),
                "unexpected error: {message}"
            );
        }

        let mut args = local_args(None, None, 8, 4);
        args.min_p = -0.1;
        let err = run_chat(&args).unwrap_err();
        assert!(err.to_string().contains("--min-p"), "{err}");
        args.min_p = 1.0;
        assert!(run_chat(&args).is_err());

        let mut args = local_args(None, None, 8, 4);
        args.repetition_penalty = 0.0;
        let err = run_chat(&args).unwrap_err();
        assert!(err.to_string().contains("--repetition-penalty"), "{err}");
        args.repetition_penalty = -1.0;
        assert!(run_chat(&args).is_err());

        // top_k = 0 disables Top-K filtering and is allowed.
        let mut args = local_args(None, None, 8, 4);
        args.top_k = 0;
        assert!(validate_sampling_args(args.min_p, args.repetition_penalty).is_ok());
    }

    #[test]
    fn remote_https_streams_sse_across_sequential_connections() {
        let server = HttpsMockServer::start_sse();
        let host = format!("localhost:{}", server.port);
        let mut backend = RemoteChatBackend::new(
            server.endpoint(),
            "https-model".to_owned(),
            0.0,
            0.9,
            40,
            0.05,
            1.1,
            16,
            Some("test-key".to_owned()),
        )
        .with_tls_root_cert(CA_CERT_DER.to_vec());

        for turn in 0..2 {
            let mut chunks = Vec::new();
            let prompt = format!("hello {turn}");
            let reply = backend
                .stream_reply(&[ChatMessage::user(prompt.as_str())], &mut |delta| {
                    chunks.push(delta.to_owned());
                    Ok(())
                })
                .unwrap();
            assert_eq!(chunks, vec!["secure ", "https!"]);
            assert_eq!(reply, "secure https!");

            let request = server.next_request();
            assert_eq!(request.method, "POST");
            assert_eq!(request.path, "/v1/chat/completions");
            assert_eq!(request.header("host"), Some(host.as_str()));
            assert_eq!(request.header("authorization"), Some("Bearer test-key"));
            assert_eq!(request.header("accept"), Some("text/event-stream"));
            let body: serde_json::Value = serde_json::from_slice(&request.body).unwrap();
            assert_eq!(body["model"], "https-model");
            assert_eq!(body["stream"], true);
            assert_eq!(body["max_tokens"], 16);
            assert_eq!(body["messages"][0]["role"], "user");
            assert_eq!(body["messages"][0]["content"], prompt);
        }
    }

    #[test]
    fn remote_https_parses_non_stream_json_response() {
        let server = HttpsMockServer::start_json();
        let host = format!("localhost:{}", server.port);
        let mut backend = RemoteChatBackend::new(
            format!("{}/proxy", server.endpoint()),
            "json-model".to_owned(),
            0.2,
            0.8,
            40,
            0.05,
            1.1,
            32,
            Some("test-key".to_owned()),
        )
        .with_tls_root_cert(CA_CERT_DER.to_vec());

        let mut chunks = Vec::new();
        let reply = backend
            .stream_reply(&[ChatMessage::user("hi")], &mut |delta| {
                chunks.push(delta.to_owned());
                Ok(())
            })
            .unwrap();
        assert_eq!(chunks, vec!["secure json"]);
        assert_eq!(reply, "secure json");

        let request = server.next_request();
        assert_eq!(request.method, "POST");
        assert_eq!(request.path, "/proxy/v1/chat/completions");
        assert_eq!(request.header("host"), Some(host.as_str()));
        assert_eq!(request.header("authorization"), Some("Bearer test-key"));
        let body: serde_json::Value = serde_json::from_slice(&request.body).unwrap();
        assert_eq!(body["model"], "json-model");
        assert_eq!(body["messages"][0]["content"], "hi");
    }

    #[test]
    fn remote_https_without_trusted_ca_errors_during_handshake() {
        let server = HttpsMockServer::start_sse();
        let mut backend = RemoteChatBackend::new(
            server.endpoint(),
            "https-model".to_owned(),
            0.0,
            0.9,
            40,
            0.05,
            1.1,
            16,
            Some("test-key".to_owned()),
        );
        let err = backend
            .stream_reply(&[ChatMessage::user("hi")], &mut |_| Ok(()))
            .unwrap_err();
        let message = format!("{err:#}");
        assert!(
            message.contains("TLS handshake"),
            "unexpected error: {message}"
        );
        assert!(
            !message.contains("test-key"),
            "error leaked API key: {message}"
        );
    }

    #[test]
    fn remote_https_invalid_custom_root_errors() {
        let server = HttpsMockServer::start_sse();
        let mut backend = RemoteChatBackend::new(
            server.endpoint(),
            "https-model".to_owned(),
            0.0,
            0.9,
            40,
            0.05,
            1.1,
            16,
            None,
        )
        .with_tls_root_cert(b"not-a-certificate".to_vec());
        let err = backend
            .stream_reply(&[ChatMessage::user("hi")], &mut |_| Ok(()))
            .unwrap_err();
        let message = format!("{err:#}");
        assert!(
            message.contains("invalid custom TLS root certificate"),
            "unexpected error: {message}"
        );
    }

    #[test]
    fn remote_endpoint_parsing_accepts_http_https_and_rejects_invalid() {
        let parse = |endpoint: &str| {
            RemoteChatBackend::new(
                endpoint.to_owned(),
                "m".to_owned(),
                0.0,
                0.9,
                40,
                0.05,
                1.1,
                16,
                None,
            )
            .parse_endpoint()
        };

        assert_eq!(
            parse("https://example.com").unwrap(),
            ParsedEndpoint {
                scheme: Scheme::Https,
                host: "example.com".to_owned(),
                port: 443,
                base_path: "/v1/chat/completions".to_owned(),
            }
        );
        assert_eq!(
            parse("https://example.com:8443/base/").unwrap(),
            ParsedEndpoint {
                scheme: Scheme::Https,
                host: "example.com".to_owned(),
                port: 8443,
                base_path: "/base/v1/chat/completions".to_owned(),
            }
        );
        assert_eq!(
            parse("http://example.com/v1/chat/completions").unwrap(),
            ParsedEndpoint {
                scheme: Scheme::Http,
                host: "example.com".to_owned(),
                port: 80,
                base_path: "/v1/chat/completions".to_owned(),
            }
        );
        let ipv6 = parse("https://[::1]:9000/").unwrap();
        assert_eq!(ipv6.host, "::1");
        assert_eq!(ipv6.port, 9000);
        assert_eq!(ipv6.authority(), "[::1]:9000");
        assert_eq!(parse("localhost:8080").unwrap().port, 8080);

        for invalid in [
            "",
            "   ",
            "ftp://example.com",
            "ws://example.com",
            "http://",
            "https://",
            "http:///path",
            "https:///path",
            "http://:8080",
            "http://example.com:abc",
            "http://example.com:0",
            "http://[::1",
            "http://example.com/a b",
            "http://example.com\r\nX: y",
            "http://user@example.com",
        ] {
            assert!(parse(invalid).is_err(), "expected error for {invalid:?}");
        }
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
            tokenizer: None,
            temp: 0.7,
            top_p: 0.9,
            top_k: 40,
            min_p: 0.05,
            repetition_penalty: 1.1,
            max_tokens: 16,
            draft_model: None,
            draft_k: 4,
        };
        assert!(run_chat(&args).is_err());
    }

    fn temp_test_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let dir =
            std::env::temp_dir().join(format!("bitos-chat-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn test_model_config(max_seq_len: usize) -> ModelConfig {
        ModelConfig {
            vocab_size: ByteLevelTokenizer::new().vocab_size(),
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: false,
        }
    }

    fn write_test_model(path: &Path, config: &ModelConfig, seed: u64) -> Result<()> {
        let mut model = TransformerLM::new(config.clone(), seed)
            .map_err(anyhow::Error::from)
            .context("failed to build test model")?;
        let weight = Tensor::zeros([config.vocab_size, config.d_model], DType::F32, Device::Cpu)
            .map_err(anyhow::Error::from)
            .context("failed to allocate zero logits")?;
        model.lm_head = Some(Linear {
            weight: Var::param(weight),
            bias: None,
        });
        let mut metadata = BTreeMap::new();
        config
            .insert_safetensors_metadata(&mut metadata)
            .map_err(anyhow::Error::from)
            .context("failed to encode model config metadata")?;
        model
            .save_safetensors(path, &metadata)
            .map_err(anyhow::Error::from)
            .context("failed to save test model")
    }

    fn local_args(
        model: Option<PathBuf>,
        draft_model: Option<PathBuf>,
        max_tokens: usize,
        draft_k: usize,
    ) -> ChatArgs {
        ChatArgs {
            mode: RuntimeModeArg::Local,
            model,
            endpoint: None,
            npub: None,
            relays: None,
            tokenizer: None,
            temp: 0.0,
            top_p: 0.9,
            top_k: 40,
            min_p: 0.05,
            repetition_penalty: 1.1,
            max_tokens,
            draft_model,
            draft_k,
        }
    }

    fn chat_messages(user: &str) -> Vec<ChatMessage> {
        vec![
            ChatMessage::system(DEFAULT_SYSTEM_PROMPT),
            ChatMessage::user(user),
        ]
    }

    #[test]
    fn local_chat_backend_streams_quantized_btq_model() {
        let dir = temp_test_dir("local-btq");
        let config = test_model_config(128);
        let source = dir.join("model.safetensors");
        write_test_model(&source, &config, 11).unwrap();
        let output = dir.join("model-q4.btq");
        crate::cmd_quantize::run_quantize(&crate::cli::QuantizeArgs {
            input: source,
            output: output.clone(),
            method: crate::cli::QuantMethodArg::Q4_0,
        })
        .unwrap();

        let mut backend =
            LocalChatBackend::from_args(&local_args(Some(output.clone()), None, 4, 4)).unwrap();
        assert_eq!(backend.model_name(), output.display().to_string());

        let mut chunks = Vec::new();
        let reply = backend
            .stream_reply(&chat_messages("Hi"), &mut |delta| {
                chunks.push(delta.to_owned());
                Ok(())
            })
            .unwrap();
        assert_eq!(reply, "\0".repeat(4));
        assert_eq!(chunks.concat(), reply);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn speculative_backend_streams_losslessly_and_matches_local_greedy() {
        let dir = temp_test_dir("spec-greedy");
        let config = test_model_config(256);
        let target_path = dir.join("target.safetensors");
        let draft_path = dir.join("draft.safetensors");
        write_test_model(&target_path, &config, 11).unwrap();
        write_test_model(&draft_path, &config, 22).unwrap();

        let messages = chat_messages("Hello BitOS");

        let mut local =
            LocalChatBackend::from_args(&local_args(Some(target_path.clone()), None, 8, 4))
                .unwrap();
        let mut local_chunks = Vec::new();
        let local_reply = local
            .stream_reply(&messages, &mut |delta| {
                local_chunks.push(delta.to_owned());
                Ok(())
            })
            .unwrap();

        let mut speculative = SpeculativeChatBackend::from_args(&local_args(
            Some(target_path),
            Some(draft_path),
            8,
            4,
        ))
        .unwrap();
        let mut spec_chunks = Vec::new();
        let spec_reply = speculative
            .stream_reply(&messages, &mut |delta| {
                spec_chunks.push(delta.to_owned());
                Ok(())
            })
            .unwrap();

        assert_eq!(spec_reply, local_reply);
        assert_eq!(spec_reply, "\0".repeat(8));
        assert_eq!(local_chunks.concat(), local_reply);
        assert_eq!(spec_chunks.concat(), spec_reply);
        assert_ne!(spec_chunks.len(), 0);

        let metrics = speculative.last_metrics().unwrap();
        assert_eq!(metrics.total_tokens, 8);
        assert_eq!(metrics.draft_tokens_proposed, 7);
        assert_eq!(metrics.draft_tokens_accepted, 7);
        assert_eq!(metrics.target_forward_calls, 3);
        assert!((metrics.acceptance_rate() - 1.0).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn speculative_backend_propagates_stream_callback_errors() {
        let dir = temp_test_dir("spec-callback");
        let config = test_model_config(256);
        let target_path = dir.join("target.safetensors");
        let draft_path = dir.join("draft.safetensors");
        write_test_model(&target_path, &config, 11).unwrap();
        write_test_model(&draft_path, &config, 22).unwrap();

        let mut backend = SpeculativeChatBackend::from_args(&local_args(
            Some(target_path),
            Some(draft_path),
            4,
            4,
        ))
        .unwrap();
        let err = backend
            .stream_reply(&chat_messages("Hi"), &mut |_| {
                Err(anyhow::anyhow!("sink unavailable"))
            })
            .unwrap_err();
        let message = format!("{err:#}");
        assert!(
            message.contains("sink unavailable"),
            "unexpected error: {message}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn speculative_backend_trims_long_prompts_to_context_capacity() {
        let dir = temp_test_dir("spec-capacity");
        let config = test_model_config(64);
        let target_path = dir.join("target.safetensors");
        let draft_path = dir.join("draft.safetensors");
        write_test_model(&target_path, &config, 11).unwrap();
        write_test_model(&draft_path, &config, 22).unwrap();

        let mut backend = SpeculativeChatBackend::from_args(&local_args(
            Some(target_path),
            Some(draft_path),
            10,
            4,
        ))
        .unwrap();
        let long_prompt = "long prompt ".repeat(20);
        let mut chunks = Vec::new();
        let reply = backend
            .stream_reply(&chat_messages(&long_prompt), &mut |delta| {
                chunks.push(delta.to_owned());
                Ok(())
            })
            .unwrap();

        assert_eq!(reply, "\0");
        assert_eq!(chunks.concat(), reply);
        let metrics = backend.last_metrics().unwrap();
        assert_eq!(metrics.total_tokens, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn speculative_backend_rejects_draft_vocab_mismatch() {
        let dir = temp_test_dir("spec-vocab");
        let config = test_model_config(64);
        let target_path = dir.join("target.safetensors");
        write_test_model(&target_path, &config, 11).unwrap();
        let target = load_local_model(Some(&target_path), None, "target").unwrap();

        let draft_config = ModelConfig {
            vocab_size: 128,
            ..config
        };
        let draft_model = TransformerLM::new(draft_config.clone(), 7).unwrap();
        let draft = LoadedLocalModel {
            config: draft_config,
            model: LoadedModel::f32(draft_model),
            tokenizer: LoadedTokenizer::byte(),
            model_name: "draft".to_owned(),
        };

        let Err(err) = SpeculativeChatBackend::new(target, draft, SpeculativeConfig::default())
        else {
            panic!("expected vocab mismatch error");
        };
        let message = format!("{err:#}");
        assert!(message.contains("vocab_size"), "{message}");
        assert!(message.contains("128"), "{message}");
        assert!(message.contains("263"), "{message}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn speculative_backend_from_args_errors_for_missing_and_malformed_draft() {
        let dir = temp_test_dir("spec-load");
        let config = test_model_config(64);
        let target_path = dir.join("target.safetensors");
        write_test_model(&target_path, &config, 11).unwrap();

        let missing = dir.join("missing.safetensors");
        let err = SpeculativeChatBackend::from_args(&local_args(
            Some(target_path.clone()),
            Some(missing),
            4,
            4,
        ))
        .err()
        .unwrap();
        let message = format!("{err:#}");
        assert!(message.contains("draft model"), "{message}");
        assert!(message.contains("missing.safetensors"), "{message}");

        let malformed = dir.join("malformed.safetensors");
        std::fs::write(&malformed, b"not a safetensors file").unwrap();
        let err = SpeculativeChatBackend::from_args(&local_args(
            Some(target_path),
            Some(malformed),
            4,
            4,
        ))
        .err()
        .unwrap();
        let message = format!("{err:#}");
        assert!(message.contains("draft model"), "{message}");
        assert!(message.contains("malformed.safetensors"), "{message}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn speculative_draft_validation_rejects_invalid_flags() {
        for bad_k in [0_usize, DRAFT_K_MAX + 1] {
            let mut args = local_args(None, None, 8, bad_k);
            let err = validate_draft_args(&args).unwrap_err();
            assert!(
                err.to_string().contains("--draft-k"),
                "unexpected error: {err}"
            );
            args.draft_k = 4;
            assert!(validate_draft_args(&args).is_ok());
        }

        for k in [DRAFT_K_MIN, DRAFT_K_MAX] {
            let args = local_args(None, None, 8, k);
            assert!(validate_draft_args(&args).is_ok());
        }

        for mode in [RuntimeModeArg::Remote, RuntimeModeArg::Nostr] {
            let mut args = local_args(None, Some(PathBuf::from("draft.safetensors")), 8, 4);
            args.mode = mode;
            let err = validate_draft_args(&args).unwrap_err();
            let message = err.to_string();
            assert!(message.contains("--draft-model"), "{message}");
            assert!(message.contains("--mode local"), "{message}");
        }

        let mut args = local_args(None, Some(PathBuf::from("draft.safetensors")), 8, 4);
        args.top_p = 0.8;
        let err = validate_draft_args(&args).unwrap_err();
        assert!(
            err.to_string().contains("--top-p"),
            "unexpected error: {err}"
        );

        let mut args = local_args(None, None, 8, 4);
        args.top_p = 0.8;
        assert!(validate_draft_args(&args).is_ok());

        let mut args = local_args(None, Some(PathBuf::from("draft.safetensors")), 8, 4);
        assert!(validate_draft_args(&args).is_ok());
        args.top_k = 12;
        let err = validate_draft_args(&args).unwrap_err();
        assert!(
            err.to_string().contains("--top-k"),
            "unexpected error: {err}"
        );
        args.top_k = DEFAULT_TOP_K;
        args.min_p = 0.1;
        let err = validate_draft_args(&args).unwrap_err();
        assert!(
            err.to_string().contains("--min-p"),
            "unexpected error: {err}"
        );
        args.min_p = DEFAULT_MIN_P;
        args.repetition_penalty = 1.3;
        let err = validate_draft_args(&args).unwrap_err();
        assert!(
            err.to_string().contains("--repetition-penalty"),
            "unexpected error: {err}"
        );
        args.repetition_penalty = DEFAULT_REPETITION_PENALTY;
        assert!(validate_draft_args(&args).is_ok());
    }

    #[test]
    fn run_chat_rejects_invalid_draft_configuration_before_runtime_io() {
        let mut remote = local_args(None, Some(PathBuf::from("draft.safetensors")), 8, 4);
        remote.mode = RuntimeModeArg::Remote;
        let err = run_chat(&remote).unwrap_err();
        assert!(err.to_string().contains("--draft-model"));

        let args = local_args(None, None, 8, 0);
        let err = run_chat(&args).unwrap_err();
        assert!(err.to_string().contains("--draft-k"));

        let mut args = local_args(None, Some(PathBuf::from("draft.safetensors")), 8, 4);
        args.top_p = 0.5;
        let err = run_chat(&args).unwrap_err();
        assert!(err.to_string().contains("--top-p"));

        let mut args = local_args(None, Some(PathBuf::from("draft.safetensors")), 8, 4);
        args.top_k = 12;
        let err = run_chat(&args).unwrap_err();
        assert!(err.to_string().contains("--top-k"), "{err}");
        args.top_k = DEFAULT_TOP_K;
        args.min_p = 0.1;
        let err = run_chat(&args).unwrap_err();
        assert!(err.to_string().contains("--min-p"), "{err}");
        args.min_p = DEFAULT_MIN_P;
        args.repetition_penalty = 1.3;
        let err = run_chat(&args).unwrap_err();
        assert!(err.to_string().contains("--repetition-penalty"), "{err}");
    }
}
