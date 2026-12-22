//! Synchronous HTTP/1.1 backend client for the `BitOS` `OpenAI` compatible API (T-11.4).
//!
//! Uses only `std::net::TcpStream` (no external HTTP client dependency) and speaks
//! `http://` or `https://` (rustls with `WebPKI` roots) with optional base-path prefixes,
//! JSON responses, and SSE streaming.

use std::io::{self, ErrorKind, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::Arc;
use std::time::Duration;

use rustls::pki_types::{CertificateDer, ServerName};
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};
use serde_json::{Map, Value, json};

use crate::error::{SdkError, SdkResult};
use crate::types::{
    ChatMessage, ChatReply, ChatRole, CompletionReply, InferenceBackend, SamplingConfig,
    ServerHealth,
};

const DEFAULT_MODEL: &str = "default";
const READ_TIMEOUT: Duration = Duration::from_secs(60);
const WRITE_TIMEOUT: Duration = Duration::from_secs(15);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_HEADER_BYTES: usize = 64 * 1024;

/// Client for a `bitos-ai-api` compatible HTTP server.
#[derive(Debug, Clone)]
pub struct ServerClient {
    base_url: String,
    api_key: Option<String>,
    default_model: Option<String>,
    tls_roots: Vec<Vec<u8>>,
}

/// Transport scheme for a parsed endpoint.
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

/// Parsed components of an `http://` or `https://` base URL.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedEndpoint {
    scheme: Scheme,
    host: String,
    port: u16,
    base_path: String,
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

/// Parsed HTTP response head.
#[derive(Debug, Clone)]
struct HeadInfo {
    status: u16,
    status_line: String,
    headers: Vec<(String, String)>,
    body_start: usize,
}

/// A fully read HTTP response.
#[derive(Debug, Clone)]
struct HttpResponse {
    status: u16,
    status_line: String,
    body: Vec<u8>,
}

impl ServerClient {
    /// Create a client targeting `base_url` (for example `http://127.0.0.1:8080` or
    /// `https://api.example.com`).
    ///
    /// Trailing slashes are trimmed. URL validation happens when a request is made.
    #[must_use]
    pub fn new(base_url: impl Into<String>) -> Self {
        let raw = base_url.into();
        let trimmed = raw.trim();
        let normalized = if trimmed.len() > "https://".len() {
            trimmed.trim_end_matches('/').to_owned()
        } else {
            trimmed.to_owned()
        };
        Self {
            base_url: normalized,
            api_key: None,
            default_model: None,
            tls_roots: Vec::new(),
        }
    }

    /// Add a DER-encoded root certificate trusted for `https://` endpoints.
    ///
    /// May be called more than once to trust additional roots (for example a private CA).
    /// Certificate bytes are validated when an `https://` connection is established; invalid
    /// certificate data causes the request to fail with a typed [`SdkError`].
    #[must_use]
    pub fn with_tls_root_cert(mut self, cert_der: impl Into<Vec<u8>>) -> Self {
        self.tls_roots.push(cert_der.into());
        self
    }

    /// Attach a Bearer API key sent as `Authorization: Bearer <key>`.
    #[must_use]
    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Set the default model name included in request payloads.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = Some(model.into());
        self
    }

    /// Configured base URL (trailing slashes trimmed).
    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Configured default model, if any.
    #[must_use]
    pub fn default_model(&self) -> Option<&str> {
        self.default_model.as_deref()
    }

    /// Fetch `GET /health` and parse the server health response.
    ///
    /// # Errors
    /// Returns [`SdkError`] on invalid URLs, transport failures, non-2xx statuses, or malformed JSON.
    pub fn health(&mut self) -> SdkResult<ServerHealth> {
        let body = self.send_request("GET", "/health", None, "application/json")?;
        let health: ServerHealth = serde_json::from_slice(&body)?;
        Ok(health)
    }

    /// Parse and validate the configured base URL.
    fn endpoint(&self) -> SdkResult<ParsedEndpoint> {
        parse_base_url(&self.base_url)
    }

    /// Validate and send one HTTP request, returning the body for 2xx responses.
    pub(crate) fn send_request(
        &self,
        method: &str,
        path: &str,
        body: Option<&[u8]>,
        accept: &str,
    ) -> SdkResult<Vec<u8>> {
        let endpoint = self.endpoint()?;
        if let Some(key) = &self.api_key
            && key.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0)
        {
            return Err(SdkError::InvalidInput(
                "API key must not contain control characters".to_owned(),
            ));
        }

        let full_path = format!("{}{}", endpoint.base_path, path);
        let host_header = host_header(&endpoint);
        let mut stream = connect(&endpoint, &self.tls_roots)?;
        write_request(
            &mut stream,
            &host_header,
            method,
            &full_path,
            body,
            accept,
            self.api_key.as_deref(),
        )?;
        let response = read_response(&mut stream)?;
        if (200..300).contains(&response.status) {
            Ok(response.body)
        } else {
            Err(status_error(response))
        }
    }

    /// Build the JSON request body for `/v1/chat/completions`.
    fn build_chat_body(
        &self,
        messages: &[ChatMessage],
        config: &SamplingConfig,
        stream: bool,
    ) -> SdkResult<Vec<u8>> {
        let message_values: Vec<Value> = messages
            .iter()
            .map(|message| {
                json!({
                    "role": role_str(message.role),
                    "content": message.content,
                })
            })
            .collect();
        let mut payload = Map::new();
        payload.insert("messages".to_owned(), Value::Array(message_values));
        insert_sampling(&mut payload, config, stream);
        if let Some(model) = &self.default_model {
            payload.insert("model".to_owned(), json!(model));
        }
        Ok(serde_json::to_vec(&Value::Object(payload))?)
    }

    /// Build the JSON request body for `/v1/completions`.
    fn build_completion_body(&self, prompt: &str, config: &SamplingConfig) -> SdkResult<Vec<u8>> {
        let mut payload = Map::new();
        payload.insert("prompt".to_owned(), json!(prompt));
        insert_sampling(&mut payload, config, false);
        if let Some(model) = &self.default_model {
            payload.insert("model".to_owned(), json!(model));
        }
        Ok(serde_json::to_vec(&Value::Object(payload))?)
    }

    /// Fetch `GET /v1/models` and extract model identifiers.
    fn fetch_models(&self) -> SdkResult<Vec<String>> {
        let body = self.send_request("GET", "/v1/models", None, "application/json")?;
        let value: Value = serde_json::from_slice(&body)?;
        let data = value
            .get("data")
            .and_then(Value::as_array)
            .ok_or_else(|| SdkError::Protocol("models response missing 'data' array".to_owned()))?;
        let mut models = Vec::with_capacity(data.len());
        for entry in data {
            let id = entry
                .get("id")
                .and_then(Value::as_str)
                .ok_or_else(|| SdkError::Protocol("model entry missing string 'id'".to_owned()))?;
            models.push(id.to_owned());
        }
        Ok(models)
    }
}

impl InferenceBackend for ServerClient {
    fn model_id(&self) -> &str {
        self.default_model.as_deref().unwrap_or(DEFAULT_MODEL)
    }

    fn chat_messages(
        &mut self,
        messages: &[ChatMessage],
        config: &SamplingConfig,
    ) -> SdkResult<ChatReply> {
        if messages.is_empty() {
            return Err(SdkError::InvalidInput(
                "messages must not be empty".to_owned(),
            ));
        }
        let body = self.build_chat_body(messages, config, false)?;
        let raw = self.send_request(
            "POST",
            "/v1/chat/completions",
            Some(&body),
            "application/json",
        )?;
        parse_chat_reply(&raw, self.model_id())
    }

    fn complete(&mut self, prompt: &str, config: &SamplingConfig) -> SdkResult<CompletionReply> {
        if prompt.is_empty() {
            return Err(SdkError::InvalidInput(
                "prompt must not be empty".to_owned(),
            ));
        }
        let body = self.build_completion_body(prompt, config)?;
        let raw = self.send_request("POST", "/v1/completions", Some(&body), "application/json")?;
        parse_completion_reply(&raw, self.model_id())
    }

    fn stream_chat(
        &mut self,
        messages: &[ChatMessage],
        config: &SamplingConfig,
        on_chunk: &mut dyn FnMut(&str) -> SdkResult<()>,
    ) -> SdkResult<ChatReply> {
        if messages.is_empty() {
            return Err(SdkError::InvalidInput(
                "messages must not be empty".to_owned(),
            ));
        }
        let body = self.build_chat_body(messages, config, true)?;
        let raw = self.send_request(
            "POST",
            "/v1/chat/completions",
            Some(&body),
            "text/event-stream",
        )?;
        let text = String::from_utf8(raw)
            .map_err(|err| SdkError::Protocol(format!("SSE response was not UTF-8: {err}")))?;
        parse_sse_stream(&text, self.model_id(), on_chunk)
    }

    fn list_models(&mut self) -> SdkResult<Vec<String>> {
        self.fetch_models()
    }
}

/// Map a [`ChatRole`] to its `OpenAI` wire name.
const fn role_str(role: ChatRole) -> &'static str {
    match role {
        ChatRole::System => "system",
        ChatRole::User => "user",
        ChatRole::Assistant => "assistant",
        ChatRole::Tool => "tool",
    }
}

/// Insert shared sampling parameters into a JSON payload.
fn insert_sampling(payload: &mut Map<String, Value>, config: &SamplingConfig, stream: bool) {
    payload.insert("max_tokens".to_owned(), json!(config.max_new_tokens));
    payload.insert("temperature".to_owned(), json!(config.temperature));
    payload.insert("top_k".to_owned(), json!(config.top_k));
    payload.insert("top_p".to_owned(), json!(config.top_p));
    payload.insert("min_p".to_owned(), json!(config.min_p));
    payload.insert(
        "repetition_penalty".to_owned(),
        json!(config.repetition_penalty),
    );
    payload.insert(
        "frequency_penalty".to_owned(),
        json!(config.frequency_penalty),
    );
    payload.insert(
        "presence_penalty".to_owned(),
        json!(config.presence_penalty),
    );
    payload.insert("seed".to_owned(), json!(config.seed));
    payload.insert("stream".to_owned(), Value::Bool(stream));
    if !config.stop_sequences.is_empty() {
        payload.insert("stop".to_owned(), json!(config.stop_sequences));
    }
}

/// Parse and validate an `http(s)://host[:port][/base_path]` URL.
fn parse_base_url(raw: &str) -> SdkResult<ParsedEndpoint> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SdkError::InvalidInput(
            "base URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(SdkError::InvalidInput(
            "base URL contains whitespace or control characters".to_owned(),
        ));
    }
    let lower = trimmed.to_ascii_lowercase();
    let (scheme, prefix_len) = if lower.starts_with("https://") {
        (Scheme::Https, "https://".len())
    } else if lower.starts_with("http://") {
        (Scheme::Http, "http://".len())
    } else {
        return Err(SdkError::InvalidInput(
            "base URL must start with http:// or https://".to_owned(),
        ));
    };
    let rest = &trimmed[prefix_len..];
    if rest.is_empty() {
        return Err(SdkError::InvalidInput(
            "base URL is missing a host".to_owned(),
        ));
    }
    if rest.contains('?') || rest.contains('#') {
        return Err(SdkError::InvalidInput(
            "base URL must not contain a query string or fragment".to_owned(),
        ));
    }

    let (authority, path) = match rest.find('/') {
        Some(index) => (&rest[..index], &rest[index..]),
        None => (rest, ""),
    };
    if authority.is_empty() {
        return Err(SdkError::InvalidInput(
            "base URL is missing a host".to_owned(),
        ));
    }
    if authority.contains('@') {
        return Err(SdkError::InvalidInput(
            "base URL must not contain userinfo ('@')".to_owned(),
        ));
    }

    let (host, port) = parse_authority(authority, scheme)?;
    if host.is_empty() {
        return Err(SdkError::InvalidInput(
            "base URL is missing a host".to_owned(),
        ));
    }
    if host.contains('/') {
        return Err(SdkError::InvalidInput(
            "base URL contains an invalid host".to_owned(),
        ));
    }

    let base_path = path.trim_end_matches('/').to_owned();
    Ok(ParsedEndpoint {
        scheme,
        host,
        port,
        base_path,
    })
}

/// Split an authority into host and port, supporting bracketed IPv6 literals.
fn parse_authority(authority: &str, scheme: Scheme) -> SdkResult<(String, u16)> {
    if let Some(after_open) = authority.strip_prefix('[') {
        let close = after_open.find(']').ok_or_else(|| {
            SdkError::InvalidInput("unterminated IPv6 host in base URL".to_owned())
        })?;
        let host = &after_open[..close];
        let tail = &after_open[close + 1..];
        let port = if tail.is_empty() {
            scheme.default_port()
        } else if let Some(port_str) = tail.strip_prefix(':') {
            parse_port(port_str)?
        } else {
            return Err(SdkError::InvalidInput(
                "invalid IPv6 authority in base URL".to_owned(),
            ));
        };
        return Ok((host.to_owned(), port));
    }

    match authority.split_once(':') {
        Some((host, port_str)) => {
            if host.is_empty() {
                return Err(SdkError::InvalidInput(
                    "base URL is missing a host".to_owned(),
                ));
            }
            if port_str.contains(':') {
                return Err(SdkError::InvalidInput(
                    "invalid port in base URL".to_owned(),
                ));
            }
            Ok((host.to_owned(), parse_port(port_str)?))
        }
        None => Ok((authority.to_owned(), scheme.default_port())),
    }
}

/// Parse an explicit port number from a URL authority.
fn parse_port(raw: &str) -> SdkResult<u16> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(SdkError::InvalidInput(format!(
            "invalid port in base URL: '{raw}'"
        )));
    }
    let port: u16 = raw
        .parse()
        .map_err(|_| SdkError::InvalidInput(format!("invalid port in base URL: '{raw}'")))?;
    if port == 0 {
        return Err(SdkError::InvalidInput(
            "port in base URL must be non-zero".to_owned(),
        ));
    }
    Ok(port)
}

/// Build the `Host` header value for an endpoint.
fn host_header(endpoint: &ParsedEndpoint) -> String {
    let host = if endpoint.host.contains(':') {
        format!("[{}]", endpoint.host)
    } else {
        endpoint.host.clone()
    };
    if endpoint.port == endpoint.scheme.default_port() {
        host
    } else {
        format!("{host}:{}", endpoint.port)
    }
}

/// Open a plain or TLS transport connection for an endpoint.
fn connect(endpoint: &ParsedEndpoint, tls_roots: &[Vec<u8>]) -> SdkResult<HttpStream> {
    let stream = connect_tcp(endpoint)?;
    match endpoint.scheme {
        Scheme::Http => Ok(HttpStream::Plain(stream)),
        Scheme::Https => connect_tls(endpoint, stream, tls_roots),
    }
}

/// Build the ring-backed TLS crypto provider used by the SDK and tests.
///
/// rustls 0.23.48 deprecates the ring default provider because it lacks post-quantum key
/// exchange; ring is the provider this crate is built against (aws-lc-rs is disabled).
#[allow(deprecated)]
fn tls_crypto_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

/// Establish a TLS session over an already-connected TCP stream.
fn connect_tls(
    endpoint: &ParsedEndpoint,
    mut stream: TcpStream,
    tls_roots: &[Vec<u8>],
) -> SdkResult<HttpStream> {
    let mut root_store = RootCertStore {
        roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
    };
    for (index, der) in tls_roots.iter().enumerate() {
        let cert = CertificateDer::from(der.clone());
        root_store.add(cert).map_err(|err| {
            SdkError::Transport(format!(
                "invalid custom TLS root certificate #{}: {err}",
                index + 1
            ))
        })?;
    }

    let provider = tls_crypto_provider();
    let config = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|err| SdkError::Transport(format!("failed to configure TLS versions: {err}")))?
        .with_root_certificates(root_store)
        .with_no_client_auth();
    let server_name = ServerName::try_from(endpoint.host.clone()).map_err(|err| {
        SdkError::Transport(format!(
            "invalid TLS server name '{}': {err}",
            endpoint.host
        ))
    })?;
    let mut connection = ClientConnection::new(Arc::new(config), server_name)
        .map_err(|err| SdkError::Transport(format!("failed to create TLS connection: {err}")))?;
    while connection.is_handshaking() {
        connection.complete_io(&mut stream).map_err(|err| {
            SdkError::Transport(format!(
                "TLS handshake with {}:{} failed: {err}",
                endpoint.host, endpoint.port
            ))
        })?;
    }
    Ok(HttpStream::Tls(Box::new(StreamOwned::new(
        connection, stream,
    ))))
}

/// Open a TCP connection with a bounded connect timeout.
fn connect_tcp(endpoint: &ParsedEndpoint) -> SdkResult<TcpStream> {
    let addrs = (endpoint.host.as_str(), endpoint.port)
        .to_socket_addrs()
        .map_err(|err| {
            SdkError::Transport(format!(
                "failed to resolve {}:{}: {err}",
                endpoint.host, endpoint.port
            ))
        })?;
    let mut stream = None;
    let mut last_err = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT) {
            Ok(connected) => {
                stream = Some(connected);
                break;
            }
            Err(err) => last_err = Some(err),
        }
    }
    let stream = stream.ok_or_else(|| {
        let detail =
            last_err.map_or_else(|| "no addresses resolved".to_owned(), |err| err.to_string());
        SdkError::Transport(format!(
            "failed to connect to {}:{}: {detail}",
            endpoint.host, endpoint.port
        ))
    })?;
    stream
        .set_read_timeout(Some(READ_TIMEOUT))
        .map_err(|err| SdkError::Transport(format!("failed to set read timeout: {err}")))?;
    stream
        .set_write_timeout(Some(WRITE_TIMEOUT))
        .map_err(|err| SdkError::Transport(format!("failed to set write timeout: {err}")))?;
    Ok(stream)
}

/// Serialize and write an HTTP/1.1 request.
#[allow(clippy::too_many_arguments)]
fn write_request(
    stream: &mut HttpStream,
    host_header: &str,
    method: &str,
    full_path: &str,
    body: Option<&[u8]>,
    accept: &str,
    api_key: Option<&str>,
) -> SdkResult<()> {
    let mut head = format!(
        "{method} {full_path} HTTP/1.1\r\nHost: {host_header}\r\nUser-Agent: bitos-ai-sdk/{}\r\nAccept: {accept}\r\nConnection: close\r\n",
        env!("CARGO_PKG_VERSION")
    );
    if let Some(key) = api_key {
        head.push_str("Authorization: Bearer ");
        head.push_str(key);
        head.push_str("\r\n");
    }
    if let Some(payload) = body {
        head.push_str("Content-Type: application/json\r\n");
        head.push_str("Content-Length: ");
        head.push_str(&payload.len().to_string());
        head.push_str("\r\n");
    }
    head.push_str("\r\n");

    stream
        .write_all(head.as_bytes())
        .map_err(|err| SdkError::Transport(format!("failed to write request headers: {err}")))?;
    if let Some(payload) = body {
        stream
            .write_all(payload)
            .map_err(|err| SdkError::Transport(format!("failed to write request body: {err}")))?;
    }
    stream
        .flush()
        .map_err(|err| SdkError::Transport(format!("failed to flush request: {err}")))?;
    Ok(())
}

/// Read an HTTP/1.1 response, honouring chunked encoding and `Content-Length`.
fn read_response(stream: &mut HttpStream) -> SdkResult<HttpResponse> {
    let mut buf = Vec::with_capacity(8192);
    let mut tmp = [0_u8; 8192];
    let mut head: Option<HeadInfo> = None;

    loop {
        let read = match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(count) => count,
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => {
                return Err(SdkError::Transport(format!(
                    "failed to read HTTP response: {err}"
                )));
            }
        };
        buf.extend_from_slice(&tmp[..read]);
        if head.is_none() {
            head = parse_head(&buf)?;
        }
        if let Some(info) = &head
            && let Some(body) = extract_body(info, &buf, false)?
        {
            return Ok(HttpResponse {
                status: info.status,
                status_line: info.status_line.clone(),
                body,
            });
        }
    }

    let info = head
        .ok_or_else(|| SdkError::Protocol("empty or truncated HTTP response headers".to_owned()))?;
    let body = extract_body(&info, &buf, true)?
        .ok_or_else(|| SdkError::Protocol("truncated HTTP response body".to_owned()))?;
    Ok(HttpResponse {
        status: info.status,
        status_line: info.status_line,
        body,
    })
}

/// Parse the status line and headers once the header terminator is present.
fn parse_head(buf: &[u8]) -> SdkResult<Option<HeadInfo>> {
    let Some(end) = find_subsequence(buf, b"\r\n\r\n") else {
        if buf.len() > MAX_HEADER_BYTES {
            return Err(SdkError::Protocol(
                "HTTP response headers exceed size limit".to_owned(),
            ));
        }
        return Ok(None);
    };
    let head_bytes = &buf[..end];
    let head = std::str::from_utf8(head_bytes)
        .map_err(|_| SdkError::Protocol("HTTP response headers are not valid UTF-8".to_owned()))?;
    let mut lines = head.split("\r\n");
    let status_line = lines
        .next()
        .map(str::trim)
        .map(str::to_owned)
        .ok_or_else(|| SdkError::Protocol("missing HTTP status line".to_owned()))?;
    if status_line.is_empty() {
        return Err(SdkError::Protocol("empty HTTP status line".to_owned()));
    }
    let mut parts = status_line.split_whitespace();
    let version = parts
        .next()
        .ok_or_else(|| SdkError::Protocol("missing HTTP version".to_owned()))?;
    if !version.starts_with("HTTP/") {
        return Err(SdkError::Protocol(format!(
            "invalid HTTP status line: {status_line}"
        )));
    }
    let code = parts
        .next()
        .ok_or_else(|| SdkError::Protocol(format!("missing status code in: {status_line}")))?;
    if code.len() != 3 || !code.bytes().all(|b| b.is_ascii_digit()) {
        return Err(SdkError::Protocol(format!(
            "invalid HTTP status code: {code}"
        )));
    }
    let status: u16 = code
        .parse()
        .map_err(|_| SdkError::Protocol(format!("invalid HTTP status code: {code}")))?;
    if !(100..=599).contains(&status) {
        return Err(SdkError::Protocol(format!(
            "HTTP status code out of range: {status}"
        )));
    }

    let mut headers = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let (name, value) = line
            .split_once(':')
            .ok_or_else(|| SdkError::Protocol(format!("malformed HTTP header: {line}")))?;
        let name = name.trim();
        if name.is_empty() || name.bytes().any(|b| b.is_ascii_whitespace()) {
            return Err(SdkError::Protocol(format!(
                "malformed HTTP header name: {line}"
            )));
        }
        headers.push((name.to_ascii_lowercase(), value.trim().to_owned()));
    }

    Ok(Some(HeadInfo {
        status,
        status_line,
        headers,
        body_start: end + 4,
    }))
}

/// Look up a header value case-insensitively.
fn header_value<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(name))
        .map(|(_, value)| value.as_str())
}

/// Whether the response headers declare `Transfer-Encoding: chunked`.
fn is_chunked(headers: &[(String, String)]) -> bool {
    headers
        .iter()
        .filter(|(key, _)| key.eq_ignore_ascii_case("transfer-encoding"))
        .any(|(_, value)| {
            value
                .split(',')
                .any(|part| part.trim().eq_ignore_ascii_case("chunked"))
        })
}

/// Try to extract the response body from the read buffer.
///
/// Returns `Ok(None)` when more bytes are needed and `eof` is false.
fn extract_body(head: &HeadInfo, buf: &[u8], eof: bool) -> SdkResult<Option<Vec<u8>>> {
    let body = &buf[head.body_start.min(buf.len())..];
    if is_chunked(&head.headers) {
        if let Some(decoded) = decode_chunked(body)? {
            return Ok(Some(decoded));
        }
        if eof {
            return Err(SdkError::Protocol(
                "truncated chunked HTTP response body".to_owned(),
            ));
        }
        return Ok(None);
    }
    if let Some(raw_len) = header_value(&head.headers, "content-length") {
        let len: usize = raw_len
            .trim()
            .parse()
            .map_err(|_| SdkError::Protocol(format!("invalid Content-Length header: {raw_len}")))?;
        if body.len() >= len {
            return Ok(Some(body[..len].to_vec()));
        }
        if eof {
            return Err(SdkError::Protocol(
                "truncated HTTP response body".to_owned(),
            ));
        }
        return Ok(None);
    }
    if head.status == 204 || head.status == 304 {
        return Ok(Some(Vec::new()));
    }
    if eof {
        return Ok(Some(body.to_vec()));
    }
    Ok(None)
}

/// Decode a chunked transfer-encoded body.
///
/// Returns `Ok(None)` if the input is a valid prefix that needs more bytes.
fn decode_chunked(input: &[u8]) -> SdkResult<Option<Vec<u8>>> {
    let mut out = Vec::new();
    let mut pos = 0_usize;

    loop {
        let Some(rel) = find_subsequence(&input[pos..], b"\r\n") else {
            return Ok(None);
        };
        let line = &input[pos..pos + rel];
        let line_str = std::str::from_utf8(line)
            .map_err(|_| SdkError::Protocol("invalid chunk size line".to_owned()))?;
        let size_part = line_str.split(';').next().unwrap_or("").trim();
        if size_part.is_empty() || !size_part.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(SdkError::Protocol(format!(
                "invalid chunk size: '{size_part}'"
            )));
        }
        let size = usize::from_str_radix(size_part, 16)
            .map_err(|_| SdkError::Protocol(format!("invalid chunk size: '{size_part}'")))?;
        pos += rel + 2;

        if size == 0 {
            // Consume optional trailers until the terminating empty line.
            loop {
                let Some(trailer_rel) = find_subsequence(&input[pos..], b"\r\n") else {
                    return Ok(None);
                };
                let trailer = &input[pos..pos + trailer_rel];
                pos += trailer_rel + 2;
                if trailer.is_empty() {
                    return Ok(Some(out));
                }
            }
        }

        let Some(chunk_end) = pos.checked_add(size).and_then(|v| v.checked_add(2)) else {
            return Err(SdkError::Protocol(
                "chunk size exceeds addressable range".to_owned(),
            ));
        };
        if input.len() < chunk_end {
            return Ok(None);
        }
        if &input[pos + size..chunk_end] != b"\r\n" {
            return Err(SdkError::Protocol(
                "chunk data missing CRLF terminator".to_owned(),
            ));
        }
        out.extend_from_slice(&input[pos..pos + size]);
        pos = chunk_end;
    }
}

/// Find the first occurrence of `needle` inside `haystack`.
fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    if haystack.len() < needle.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// Convert a non-2xx response into an [`SdkError::HttpStatus`].
fn status_error(response: HttpResponse) -> SdkError {
    let mut message = None;
    if let Ok(value) = serde_json::from_slice::<Value>(&response.body)
        && let Some(text) = value
            .get("error")
            .and_then(|error| error.get("message"))
            .and_then(Value::as_str)
    {
        message = Some(text.to_owned());
    }
    let message = message.unwrap_or_else(|| {
        let text = String::from_utf8_lossy(&response.body).trim().to_owned();
        if text.is_empty() {
            if response.status_line.is_empty() {
                format!("HTTP {}", response.status)
            } else {
                response.status_line
            }
        } else {
            text
        }
    });
    SdkError::HttpStatus {
        status: response.status,
        message,
    }
}

/// Resolve the reported model name with a fallback.
fn model_or(value: Option<&Value>, fallback: &str) -> String {
    value
        .and_then(Value::as_str)
        .filter(|model| !model.is_empty())
        .map_or_else(|| fallback.to_owned(), str::to_owned)
}

/// Extract a token count from `usage.<key>`, defaulting to zero.
fn usage_value(value: &Value, key: &str) -> usize {
    value
        .get("usage")
        .and_then(|usage| usage.get(key))
        .and_then(Value::as_u64)
        .map_or(0, |count| usize::try_from(count).unwrap_or(usize::MAX))
}

/// Parse a non-streaming chat completion response.
fn parse_chat_reply(body: &[u8], fallback_model: &str) -> SdkResult<ChatReply> {
    let value: Value = serde_json::from_slice(body)?;
    let choices = value
        .get("choices")
        .and_then(Value::as_array)
        .ok_or_else(|| SdkError::Protocol("chat response missing 'choices' array".to_owned()))?;
    let choice = choices
        .first()
        .ok_or_else(|| SdkError::Protocol("chat response 'choices' is empty".to_owned()))?;
    let text = choice
        .get("message")
        .and_then(|message| message.get("content"))
        .and_then(Value::as_str)
        .ok_or_else(|| {
            SdkError::Protocol("chat response choice missing 'message.content'".to_owned())
        })?;
    let finish_reason = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .unwrap_or("stop")
        .to_owned();
    Ok(ChatReply {
        text: text.to_owned(),
        model: model_or(value.get("model"), fallback_model),
        prompt_tokens: usage_value(&value, "prompt_tokens"),
        completion_tokens: usage_value(&value, "completion_tokens"),
        finish_reason,
    })
}

/// Parse a non-streaming text completion response.
fn parse_completion_reply(body: &[u8], fallback_model: &str) -> SdkResult<CompletionReply> {
    let value: Value = serde_json::from_slice(body)?;
    let choices = value
        .get("choices")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            SdkError::Protocol("completion response missing 'choices' array".to_owned())
        })?;
    let choice = choices
        .first()
        .ok_or_else(|| SdkError::Protocol("completion response 'choices' is empty".to_owned()))?;
    let text = choice.get("text").and_then(Value::as_str).ok_or_else(|| {
        SdkError::Protocol("completion response choice missing 'text'".to_owned())
    })?;
    let finish_reason = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .unwrap_or("stop")
        .to_owned();
    Ok(CompletionReply {
        text: text.to_owned(),
        model: model_or(value.get("model"), fallback_model),
        prompt_tokens: usage_value(&value, "prompt_tokens"),
        completion_tokens: usage_value(&value, "completion_tokens"),
        finish_reason,
    })
}

/// Parse an SSE chat stream, emitting content deltas to `on_chunk`.
fn parse_sse_stream(
    body: &str,
    default_model: &str,
    on_chunk: &mut dyn FnMut(&str) -> SdkResult<()>,
) -> SdkResult<ChatReply> {
    let mut text = String::new();
    let mut finish_reason: Option<String> = None;
    let mut model: Option<String> = None;

    for raw_line in body.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with(':') {
            continue;
        }
        let Some(rest) = line.strip_prefix("data:") else {
            continue;
        };
        let payload = rest.trim();
        if payload.is_empty() {
            continue;
        }
        if payload == "[DONE]" {
            break;
        }
        let value: Value = match serde_json::from_str(payload) {
            Ok(parsed) => parsed,
            Err(err) => {
                if payload.starts_with('{') || payload.starts_with('[') {
                    return Err(SdkError::Json(err));
                }
                // Non-JSON payloads such as keepalive/ping tokens are ignored.
                continue;
            }
        };
        if let Some(reported) = value.get("model").and_then(Value::as_str)
            && !reported.is_empty()
        {
            model = Some(reported.to_owned());
        }
        let Some(choices) = value.get("choices").and_then(Value::as_array) else {
            continue;
        };
        let Some(choice) = choices.first() else {
            continue;
        };
        if let Some(delta) = choice
            .get("delta")
            .and_then(|delta| delta.get("content"))
            .and_then(Value::as_str)
            && !delta.is_empty()
        {
            on_chunk(delta)?;
            text.push_str(delta);
        }
        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str)
            && !reason.is_empty()
        {
            finish_reason = Some(reason.to_owned());
        }
    }

    let model = match model {
        Some(captured) => captured,
        None if default_model.is_empty() => DEFAULT_MODEL.to_owned(),
        None => default_model.to_owned(),
    };
    Ok(ChatReply {
        text,
        model,
        prompt_tokens: 0,
        completion_tokens: 0,
        finish_reason: finish_reason.unwrap_or_else(|| "stop".to_owned()),
    })
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::net::TcpListener;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, mpsc};
    use std::thread;

    use rustls::pki_types::{PrivateKeyDer, PrivatePkcs8KeyDer};
    use rustls::{ServerConfig, ServerConnection};

    use super::*;
    use crate::error::SdkError;

    const CA_CERT_DER: &[u8] = include_bytes!("../tests/fixtures/ca_cert.der");
    const SERVER_CERT_DER: &[u8] = include_bytes!("../tests/fixtures/server_cert.der");
    const SERVER_KEY_DER: &[u8] = include_bytes!("../tests/fixtures/server_key_pkcs8.der");

    /// Captured HTTP request recorded by [`MockServer`].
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

    /// Single-shot local HTTP server for tests.
    struct MockServer {
        port: u16,
        captured: mpsc::Receiver<CapturedRequest>,
        handle: Option<thread::JoinHandle<()>>,
    }

    impl MockServer {
        fn start(response: impl Into<Vec<u8>>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let response = response.into();
            let (tx, rx) = mpsc::channel();
            let handle = thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = Vec::new();
                let mut tmp = [0_u8; 1024];
                let header_end = loop {
                    let n = stream.read(&mut tmp).unwrap();
                    assert!(n != 0, "client closed before sending headers");
                    buf.extend_from_slice(&tmp[..n]);
                    if let Some(pos) = find_subsequence(&buf, b"\r\n\r\n") {
                        break pos + 4;
                    }
                };
                let head_text = String::from_utf8_lossy(&buf[..header_end - 4]).to_string();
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
                    let n = stream.read(&mut tmp).unwrap();
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                }
                let end = (header_end + content_length).min(buf.len());
                let body = buf[header_end..end].to_vec();
                let _ = tx.send(CapturedRequest {
                    method,
                    path,
                    headers,
                    body,
                });
                stream.write_all(&response).unwrap();
                stream.flush().unwrap();
            });
            Self {
                port,
                captured: rx,
                handle: Some(handle),
            }
        }

        fn base_url(&self) -> String {
            format!("http://127.0.0.1:{}", self.port)
        }

        fn finish(mut self) -> CapturedRequest {
            if let Some(handle) = self.handle.take() {
                handle.join().unwrap();
            }
            self.captured.recv().unwrap()
        }
    }

    /// Multi-connection HTTPS mock server for TLS tests.
    struct HttpsMockServer {
        port: u16,
        shutdown: Arc<AtomicBool>,
        captured: mpsc::Receiver<CapturedRequest>,
        accept_handle: Option<thread::JoinHandle<()>>,
        connection_handles: Arc<Mutex<Vec<thread::JoinHandle<()>>>>,
    }

    impl HttpsMockServer {
        fn start() -> Self {
            let provider = tls_crypto_provider();
            let config = ServerConfig::builder_with_provider(provider)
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
                                handle_https_connection(stream, config, &tx);
                            });
                            if let Ok(mut handles) = loop_handles.lock() {
                                handles.push(handle);
                            }
                        }
                        Err(err) if err.kind() == ErrorKind::WouldBlock => {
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

        fn base_url(&self) -> String {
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

    /// Handle one accepted HTTPS connection: read one request and reply, then close.
    fn handle_https_connection(
        stream: TcpStream,
        config: Arc<ServerConfig>,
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
                    if let Some(pos) = find_subsequence(&buf, b"\r\n\r\n") {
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

        let (content_type, payload) = https_response(&path, &body);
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

    /// Choose an `OpenAI`-compatible HTTPS response for a request path and body.
    fn https_response(path: &str, body: &[u8]) -> (&'static str, String) {
        let streaming = serde_json::from_slice::<Value>(body)
            .ok()
            .and_then(|value| value.get("stream").and_then(Value::as_bool))
            .unwrap_or(false);
        if path == "/v1/models" {
            return (
                "application/json",
                r#"{"object":"list","data":[{"id":"tls-model","object":"model","created":1,"owned_by":"bitos-ai"}]}"#.to_owned(),
            );
        }
        if streaming {
            return ("text/event-stream", tls_sse_body());
        }
        (
            "application/json",
            r#"{"id":"chatcmpl-tls","object":"chat.completion","created":1,"model":"tls-model","choices":[{"index":0,"message":{"role":"assistant","content":"secure hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}}"#.to_owned(),
        )
    }

    /// Build an SSE chat completion stream body for TLS tests.
    fn tls_sse_body() -> String {
        let chunks = [
            r#"{"id":"s1","object":"chat.completion.chunk","created":1,"model":"tls-model","choices":[{"index":0,"delta":{"content":"TLS "},"finish_reason":null}]}"#,
            r#"{"id":"s1","object":"chat.completion.chunk","created":1,"model":"tls-model","choices":[{"index":0,"delta":{"content":"stream"},"finish_reason":null}]}"#,
            r#"{"id":"s1","object":"chat.completion.chunk","created":1,"model":"tls-model","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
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

    fn json_response(status: u16, body: &str) -> Vec<u8> {
        format!(
            "HTTP/1.1 {status} Status\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }

    fn chunked_response(body: &[u8], chunk_size: usize) -> Vec<u8> {
        let mut out =
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
                .to_vec();
        for chunk in body.chunks(chunk_size) {
            out.extend_from_slice(format!("{:x}\r\n", chunk.len()).as_bytes());
            out.extend_from_slice(chunk);
            out.extend_from_slice(b"\r\n");
        }
        out.extend_from_slice(b"0\r\n\r\n");
        out
    }

    fn test_config() -> SamplingConfig {
        SamplingConfig {
            temperature: 0.25,
            top_p: 0.8,
            max_new_tokens: 7,
            seed: 42,
            stop_sequences: vec!["</s>".to_owned()],
            ..SamplingConfig::default()
        }
    }

    #[test]
    fn chat_messages_success_parses_reply_and_request() {
        let reply = r#"{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"bitos-test","choices":[{"index":0,"message":{"role":"assistant","content":"Hello!"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#;
        let server = MockServer::start(json_response(200, reply));
        let port = server.port;
        let mut client = ServerClient::new(format!("{}/proxy/", server.base_url()))
            .with_api_key("secret-key")
            .with_model("bitos-test");
        assert_eq!(client.base_url(), format!("{}/proxy", server.base_url()));
        assert_eq!(client.default_model(), Some("bitos-test"));

        let messages = vec![ChatMessage::system("be nice"), ChatMessage::user("hi")];
        let config = test_config();
        let reply = client.chat_messages(&messages, &config).unwrap();
        assert_eq!(reply.text, "Hello!");
        assert_eq!(reply.model, "bitos-test");
        assert_eq!(reply.prompt_tokens, 3);
        assert_eq!(reply.completion_tokens, 2);
        assert_eq!(reply.finish_reason, "stop");

        let request = server.finish();
        assert_eq!(request.method, "POST");
        assert_eq!(request.path, "/proxy/v1/chat/completions");
        assert_eq!(request.header("authorization"), Some("Bearer secret-key"));
        assert_eq!(request.header("content-type"), Some("application/json"));
        assert_eq!(request.header("accept"), Some("application/json"));
        assert_eq!(request.header("connection"), Some("close"));
        assert!(request.header("host").unwrap().contains(&port.to_string()));

        let body: Value = serde_json::from_slice(&request.body).unwrap();
        assert_eq!(body["model"], "bitos-test");
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][0]["content"], "be nice");
        assert_eq!(body["messages"][1]["role"], "user");
        assert_eq!(body["messages"][1]["content"], "hi");
        assert_eq!(body["max_tokens"], 7);
        assert!((body["temperature"].as_f64().unwrap() - 0.25).abs() < 1e-6);
        assert_eq!(body["top_k"], 40);
        assert!((body["top_p"].as_f64().unwrap() - 0.8).abs() < 1e-6);
        assert!((body["min_p"].as_f64().unwrap() - 0.05).abs() < 1e-6);
        assert!((body["repetition_penalty"].as_f64().unwrap() - 1.1).abs() < 1e-6);
        assert!((body["frequency_penalty"].as_f64().unwrap()).abs() < 1e-6);
        assert!((body["presence_penalty"].as_f64().unwrap()).abs() < 1e-6);
        assert_eq!(body["seed"], 42);
        assert_eq!(body["stream"], false);
        assert_eq!(body["stop"][0], "</s>");
    }

    #[test]
    fn complete_success_parses_reply_and_request() {
        let reply = r#"{"id":"cmpl-1","object":"text_completion","created":1,"model":"bitos-test","choices":[{"text":" world","index":0,"finish_reason":"length"}],"usage":{"prompt_tokens":1,"completion_tokens":4,"total_tokens":5}}"#;
        let server = MockServer::start(json_response(200, reply));
        let mut client = ServerClient::new(server.base_url()).with_model("bitos-test");
        let config = SamplingConfig {
            temperature: 0.5,
            top_k: 24,
            top_p: 0.95,
            min_p: 0.12,
            repetition_penalty: 1.25,
            frequency_penalty: 0.3,
            presence_penalty: 0.4,
            max_new_tokens: 12,
            seed: 7,
            stop_sequences: Vec::new(),
        };
        let reply = client.complete("Hello", &config).unwrap();
        assert_eq!(reply.text, " world");
        assert_eq!(reply.model, "bitos-test");
        assert_eq!(reply.prompt_tokens, 1);
        assert_eq!(reply.completion_tokens, 4);
        assert_eq!(reply.finish_reason, "length");

        let request = server.finish();
        assert_eq!(request.method, "POST");
        assert_eq!(request.path, "/v1/completions");
        let body: Value = serde_json::from_slice(&request.body).unwrap();
        assert_eq!(body["prompt"], "Hello");
        assert_eq!(body["max_tokens"], 12);
        assert_eq!(body["top_k"], 24);
        assert!((body["min_p"].as_f64().unwrap() - 0.12).abs() < 1e-6);
        assert!((body["repetition_penalty"].as_f64().unwrap() - 1.25).abs() < 1e-6);
        assert!((body["frequency_penalty"].as_f64().unwrap() - 0.3).abs() < 1e-6);
        assert!((body["presence_penalty"].as_f64().unwrap() - 0.4).abs() < 1e-6);
        assert_eq!(body["stream"], false);
        assert_eq!(body["model"], "bitos-test");
        assert!(body.get("stop").is_none());
    }

    #[test]
    fn stream_chat_success_with_chunked_sse() {
        let role_chunk = r#"{"id":"c1","object":"chat.completion.chunk","created":1,"model":"stream-model","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}"#;
        let first = r#"{"id":"c1","object":"chat.completion.chunk","created":1,"model":"stream-model","choices":[{"index":0,"delta":{"content":"Hi "},"finish_reason":null}]}"#;
        let second = r#"{"id":"c1","object":"chat.completion.chunk","created":1,"model":"stream-model","choices":[{"index":0,"delta":{"content":"there"},"finish_reason":null}]}"#;
        let final_chunk = r#"{"id":"c1","object":"chat.completion.chunk","created":1,"model":"stream-model","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#;
        let sse_body = format!(
            "event: message\r\ndata: {role_chunk}\r\n\r\n: keepalive\r\n\r\ndata: {first}\r\n\r\ndata: {second}\r\n\r\ndata: {final_chunk}\r\n\r\ndata: [DONE]\r\n\r\n"
        );
        // Small chunks deliberately split JSON/SSE lines across chunk boundaries.
        let server = MockServer::start(chunked_response(sse_body.as_bytes(), 17));
        let mut client = ServerClient::new(format!("{}/proxy", server.base_url()));
        let messages = vec![ChatMessage::user("hi")];
        let config = test_config();
        let received = Rc::new(RefCell::new(Vec::new()));
        let sink = Rc::clone(&received);
        let reply = client
            .stream_chat(&messages, &config, &mut |delta| {
                sink.borrow_mut().push(delta.to_owned());
                Ok(())
            })
            .unwrap();

        assert_eq!(
            *received.borrow(),
            vec!["Hi ".to_owned(), "there".to_owned()]
        );
        assert_eq!(reply.text, "Hi there");
        assert_eq!(reply.model, "stream-model");
        assert_eq!(reply.finish_reason, "stop");
        assert_eq!(reply.prompt_tokens, 0);
        assert_eq!(reply.completion_tokens, 0);

        let request = server.finish();
        assert_eq!(request.method, "POST");
        assert_eq!(request.path, "/proxy/v1/chat/completions");
        assert_eq!(request.header("accept"), Some("text/event-stream"));
        assert_eq!(request.header("content-type"), Some("application/json"));
        let body: Value = serde_json::from_slice(&request.body).unwrap();
        assert_eq!(body["stream"], true);
        assert_eq!(body["top_k"], 40);
        assert!((body["min_p"].as_f64().unwrap() - 0.05).abs() < 1e-6);
        assert!((body["repetition_penalty"].as_f64().unwrap() - 1.1).abs() < 1e-6);
        assert!((body["frequency_penalty"].as_f64().unwrap()).abs() < 1e-6);
        assert!((body["presence_penalty"].as_f64().unwrap()).abs() < 1e-6);
        assert_eq!(body["stop"][0], "</s>");
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][0]["content"], "hi");
    }

    #[test]
    fn stream_chat_falls_back_to_default_model_and_stop_reason() {
        let chunk = r#"{"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":null}]}"#;
        let sse_body = format!("data: {chunk}\n\ndata: [DONE]\n\n");
        let server = MockServer::start(chunked_response(sse_body.as_bytes(), 11));
        let mut client = ServerClient::new(server.base_url());
        let reply = client
            .stream_chat(
                &[ChatMessage::user("hi")],
                &SamplingConfig::default(),
                &mut |_| Ok(()),
            )
            .unwrap();
        assert_eq!(reply.text, "ok");
        assert_eq!(reply.model, "default");
        assert_eq!(reply.finish_reason, "stop");
        let _ = server.finish();
    }

    #[test]
    fn models_and_health_parse_responses() {
        let models_json = r#"{"object":"list","data":[{"id":"model-a","object":"model","created":1,"owned_by":"bitos-ai"},{"id":"model-b","object":"model","created":1,"owned_by":"bitos-ai"}]}"#;
        let models_server = MockServer::start(json_response(200, models_json));
        let mut client = ServerClient::new(models_server.base_url());
        let models = client.list_models().unwrap();
        assert_eq!(models, vec!["model-a".to_owned(), "model-b".to_owned()]);
        let request = models_server.finish();
        assert_eq!(request.method, "GET");
        assert_eq!(request.path, "/v1/models");
        assert_eq!(request.body, Vec::<u8>::new());

        let health_json = r#"{"status":"ok","service":"bitos-ai","version":"0.1.0"}"#;
        let health_server = MockServer::start(json_response(200, health_json));
        let mut client = ServerClient::new(health_server.base_url());
        let health = client.health().unwrap();
        assert_eq!(health.status, "ok");
        assert_eq!(health.service, "bitos-ai");
        assert_eq!(health.version, "0.1.0");
        let request = health_server.finish();
        assert_eq!(request.method, "GET");
        assert_eq!(request.path, "/health");
    }

    #[test]
    fn non_success_returns_http_status_with_json_error_message() {
        let error_body = r#"{"error":{"message":"invalid API key","type":"authentication_error"}}"#;
        let server = MockServer::start(json_response(401, error_body));
        let mut client = ServerClient::new(server.base_url());
        let err = client.list_models().unwrap_err();
        match err {
            SdkError::HttpStatus { status, message } => {
                assert_eq!(status, 401);
                assert!(
                    message.contains("invalid API key"),
                    "message was: {message}"
                );
            }
            other => panic!("unexpected error: {other:?}"),
        }
        let _ = server.finish();
    }

    #[test]
    fn non_success_falls_back_to_body_or_status_line() {
        let server = MockServer::start(
            b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 12\r\n\r\nserver broke"
                .to_vec(),
        );
        let mut client = ServerClient::new(server.base_url());
        match client.health().unwrap_err() {
            SdkError::HttpStatus { status, message } => {
                assert_eq!(status, 500);
                assert_eq!(message, "server broke");
            }
            other => panic!("unexpected error: {other:?}"),
        }
        let _ = server.finish();

        let empty_server = MockServer::start(
            b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n".to_vec(),
        );
        let mut client = ServerClient::new(empty_server.base_url());
        match client.health().unwrap_err() {
            SdkError::HttpStatus { status, message } => {
                assert_eq!(status, 503);
                assert!(message.contains("503"), "message was: {message}");
            }
            other => panic!("unexpected error: {other:?}"),
        }
        let _ = empty_server.finish();
    }

    #[test]
    fn malformed_json_and_missing_fields_are_rejected() {
        let server = MockServer::start(json_response(200, "not-json"));
        let mut client = ServerClient::new(server.base_url());
        let err = client.health().unwrap_err();
        assert!(matches!(err, SdkError::Json(_) | SdkError::Protocol(_)));
        let _ = server.finish();

        let server = MockServer::start(json_response(200, r#"{"model":"m"}"#));
        let mut client = ServerClient::new(server.base_url());
        let err = client
            .chat_messages(&[ChatMessage::user("hi")], &SamplingConfig::default())
            .unwrap_err();
        assert!(matches!(err, SdkError::Protocol(_)));
        let _ = server.finish();
    }

    #[test]
    fn invalid_base_urls_are_rejected() {
        for url in [
            "",
            "   ",
            "http://",
            "https://",
            "http:///path",
            "https:///path",
            "http://:8080",
            "http://user:pass@127.0.0.1:8080",
            "http://user@127.0.0.1",
            "http://127.0.0.1:99999",
            "http://127.0.0.1:abc",
            "http://127.0.0.1:0",
            "http://127.0.0.1:80/path?query=1",
            "http://127.0.0.1:80/path#frag",
            "http://127.0.0.1:80/\r\nX: y",
            "ftp://127.0.0.1",
            "https://user@localhost",
        ] {
            let mut client = ServerClient::new(url);
            let err = client.health().unwrap_err();
            assert!(
                matches!(err, SdkError::InvalidInput(_)),
                "URL {url:?} produced unexpected error: {err:?}"
            );
        }
    }

    #[test]
    fn empty_messages_and_prompt_are_rejected_before_network() {
        let mut client = ServerClient::new("http://127.0.0.1:1");
        let config = SamplingConfig::default();

        let err = client.chat_messages(&[], &config).unwrap_err();
        assert!(matches!(err, SdkError::InvalidInput(_)));
        let err = client.complete("", &config).unwrap_err();
        assert!(matches!(err, SdkError::InvalidInput(_)));
        let err = client
            .stream_chat(&[], &config, &mut |_| Ok(()))
            .unwrap_err();
        assert!(matches!(err, SdkError::InvalidInput(_)));
    }

    #[test]
    fn https_models_chat_and_stream_work_with_custom_root() {
        let server = HttpsMockServer::start();
        let host = format!("localhost:{}", server.port);
        let mut client = crate::Client::from(
            ServerClient::new(server.base_url())
                .with_tls_root_cert(CA_CERT_DER.to_vec())
                .with_api_key("test-key")
                .with_model("tls-model"),
        );

        let models = client.models().unwrap();
        assert_eq!(models, vec!["tls-model".to_owned()]);
        let request = server.next_request();
        assert_eq!(request.method, "GET");
        assert_eq!(request.path, "/v1/models");
        assert_eq!(request.header("host"), Some(host.as_str()));
        assert_eq!(request.header("authorization"), Some("Bearer test-key"));

        let reply = client.chat("hello over tls", 7).unwrap();
        assert_eq!(reply.text, "secure hello");
        assert_eq!(reply.model, "tls-model");
        assert_eq!(reply.prompt_tokens, 4);
        assert_eq!(reply.completion_tokens, 2);
        assert_eq!(reply.finish_reason, "stop");
        let request = server.next_request();
        assert_eq!(request.method, "POST");
        assert_eq!(request.path, "/v1/chat/completions");
        let body: Value = serde_json::from_slice(&request.body).unwrap();
        assert_eq!(body["model"], "tls-model");
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][0]["content"], "hello over tls");
        assert_eq!(body["max_tokens"], 7);
        assert_eq!(body["stream"], false);

        let mut deltas = Vec::new();
        let reply = client
            .stream_chat(
                &[ChatMessage::user("stream please")],
                &SamplingConfig::default(),
                &mut |delta| {
                    deltas.push(delta.to_owned());
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(deltas, vec!["TLS ".to_owned(), "stream".to_owned()]);
        assert_eq!(reply.text, "TLS stream");
        assert_eq!(reply.model, "tls-model");
        assert_eq!(reply.finish_reason, "stop");
        let request = server.next_request();
        assert_eq!(request.path, "/v1/chat/completions");
        assert_eq!(request.header("accept"), Some("text/event-stream"));
        let body: Value = serde_json::from_slice(&request.body).unwrap();
        assert_eq!(body["stream"], true);
        assert_eq!(body["messages"][0]["content"], "stream please");
    }

    #[test]
    fn https_without_trusted_ca_fails_certificate_verification() {
        let server = HttpsMockServer::start();
        let mut client = ServerClient::new(server.base_url());
        let err = client.list_models().unwrap_err();
        match err {
            SdkError::Transport(message) => {
                assert!(message.contains("TLS handshake"), "message was: {message}");
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn https_with_invalid_custom_root_fails() {
        let server = HttpsMockServer::start();
        let mut client =
            ServerClient::new(server.base_url()).with_tls_root_cert(b"not-a-certificate".to_vec());
        let err = client.list_models().unwrap_err();
        match err {
            SdkError::Transport(message) => {
                assert!(
                    message.contains("invalid custom TLS root certificate"),
                    "message was: {message}"
                );
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn parse_base_url_handles_ports_paths_and_ipv6() {
        let parsed = parse_base_url("http://example.com/proxy/v1/").unwrap();
        assert_eq!(
            parsed,
            ParsedEndpoint {
                scheme: Scheme::Http,
                host: "example.com".to_owned(),
                port: 80,
                base_path: "/proxy/v1".to_owned(),
            }
        );
        assert_eq!(host_header(&parsed), "example.com");

        let parsed = parse_base_url("https://example.com/proxy/v1/").unwrap();
        assert_eq!(
            parsed,
            ParsedEndpoint {
                scheme: Scheme::Https,
                host: "example.com".to_owned(),
                port: 443,
                base_path: "/proxy/v1".to_owned(),
            }
        );
        assert_eq!(host_header(&parsed), "example.com");

        let parsed = parse_base_url("https://api.example.com:8443/base/").unwrap();
        assert_eq!(
            parsed,
            ParsedEndpoint {
                scheme: Scheme::Https,
                host: "api.example.com".to_owned(),
                port: 8443,
                base_path: "/base".to_owned(),
            }
        );
        assert_eq!(host_header(&parsed), "api.example.com:8443");

        let parsed = parse_base_url("http://127.0.0.1:8080/").unwrap();
        assert_eq!(
            parsed,
            ParsedEndpoint {
                scheme: Scheme::Http,
                host: "127.0.0.1".to_owned(),
                port: 8080,
                base_path: String::new(),
            }
        );

        let parsed = parse_base_url("http://[::1]:9000/base/").unwrap();
        assert_eq!(
            parsed,
            ParsedEndpoint {
                scheme: Scheme::Http,
                host: "::1".to_owned(),
                port: 9000,
                base_path: "/base".to_owned(),
            }
        );

        let parsed = parse_base_url("https://[::1]/base/").unwrap();
        assert_eq!(
            parsed,
            ParsedEndpoint {
                scheme: Scheme::Https,
                host: "::1".to_owned(),
                port: 443,
                base_path: "/base".to_owned(),
            }
        );
    }

    #[test]
    fn decode_chunked_handles_extensions_trailers_and_partial_inputs() {
        assert_eq!(
            decode_chunked(b"4\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\n").unwrap(),
            Some(b"Wikipedia".to_vec())
        );
        assert_eq!(
            decode_chunked(b"5;ext=1\r\nhello\r\n0\r\n\r\n").unwrap(),
            Some(b"hello".to_vec())
        );
        assert_eq!(
            decode_chunked(b"3\r\nabc\r\n0\r\nX-Trailer: yes\r\n\r\n").unwrap(),
            Some(b"abc".to_vec())
        );
        assert_eq!(decode_chunked(b"4\r\nWi").unwrap(), None);
        assert_eq!(decode_chunked(b"4\r\nWiki\r\n").unwrap(), None);
        assert_eq!(decode_chunked(b"3\r\nabc\r\n0\r\n").unwrap(), None);
        assert!(matches!(
            decode_chunked(b"zz\r\nabc\r\n0\r\n\r\n"),
            Err(SdkError::Protocol(_))
        ));
        assert!(matches!(
            decode_chunked(b"3\r\nabcXX0\r\n\r\n"),
            Err(SdkError::Protocol(_))
        ));
    }
}
