//! `bitos-ai embed` — local and remote text embeddings (T-17.4).
//!
//! Local mode loads a `.safetensors`/`.btq` checkpoint (or the deterministic demo
//! fallback) through [`crate::model_io`] and runs [`bitos_ai_infer::EmbeddingEngine`].
//! Remote mode posts an OpenAI-compatible request to `<endpoint>/v1/embeddings`
//! using the same std-only HTTP/TLS client conventions as `bitos-ai chat`.

use std::fmt::Write as _;
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use bitos_ai_infer::{EmbeddingConfig, EmbeddingEngine};
use rustls::pki_types::ServerName;
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::cli::{EmbedArgs, EmbedPoolingArg};

const MAX_HTTP_BODY_BYTES: usize = 64 * 1024 * 1024;
const DEFAULT_REMOTE_MODEL: &str = "bitos-nano";

/// One embedding object in an OpenAI-compatible `/v1/embeddings` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingObject {
    /// Always `embedding` for OpenAI compatibility.
    #[serde(default = "default_embedding_object")]
    pub object: String,
    /// Dense embedding vector in request order.
    pub embedding: Vec<f32>,
    /// Index of the corresponding input text.
    #[serde(default)]
    pub index: usize,
}

/// Token usage in an OpenAI-compatible `/v1/embeddings` response.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddingUsage {
    /// Prompt tokens processed.
    #[serde(default)]
    pub prompt_tokens: usize,
    /// Total tokens billed.
    #[serde(default)]
    pub total_tokens: usize,
}

/// OpenAI-compatible `/v1/embeddings` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingResponse {
    /// Always `list` for OpenAI compatibility.
    #[serde(default = "default_list_object")]
    pub object: String,
    /// One embedding object per input text.
    pub data: Vec<EmbeddingObject>,
    /// Model identifier that produced the embeddings.
    #[serde(default)]
    pub model: String,
    /// Token usage.
    #[serde(default)]
    pub usage: EmbeddingUsage,
}

fn default_embedding_object() -> String {
    "embedding".to_owned()
}

fn default_list_object() -> String {
    "list".to_owned()
}

#[derive(Debug, Serialize)]
struct RemoteEmbeddingRequest<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<&'a str>,
    input: &'a [String],
    pooling: &'a str,
    normalize: bool,
}

fn pooling_from_arg(pooling: EmbedPoolingArg) -> bitos_ai_infer::EmbeddingPooling {
    match pooling {
        EmbedPoolingArg::Mean => bitos_ai_infer::EmbeddingPooling::Mean,
        EmbedPoolingArg::LastToken => bitos_ai_infer::EmbeddingPooling::LastToken,
    }
}

fn read_stdin_text(cache: &mut Option<String>) -> Result<String> {
    if let Some(text) = cache {
        return Ok(text.clone());
    }
    let mut raw = String::new();
    io::stdin()
        .read_to_string(&mut raw)
        .context("failed to read embedding input from stdin")?;
    let text = raw.trim_end_matches(['\r', '\n']).to_owned();
    *cache = Some(text.clone());
    Ok(text)
}

fn read_file_text(path: &Path) -> Result<String> {
    std::fs::read_to_string(path)
        .with_context(|| format!("failed to read embedding input file {}", path.display()))
}

fn resolve_input(raw: &str, stdin_cache: &mut Option<String>, force_file: bool) -> Result<String> {
    if force_file {
        if raw == "-" {
            return read_stdin_text(stdin_cache);
        }
        if raw.trim().is_empty() {
            bail!("--input-file must not be empty");
        }
        return read_file_text(Path::new(raw));
    }
    if raw == "-" {
        return read_stdin_text(stdin_cache);
    }
    if let Some(path) = raw.strip_prefix('@') {
        if path == "-" {
            return read_stdin_text(stdin_cache);
        }
        if path.trim().is_empty() {
            bail!("empty file path after `@` in embedding input");
        }
        return read_file_text(Path::new(path));
    }
    let path = Path::new(raw);
    if path.is_file() {
        return read_file_text(path);
    }
    Ok(raw.to_owned())
}

/// Collect embedding inputs from flags, positional text, files, or stdin.
fn collect_inputs(args: &EmbedArgs) -> Result<Vec<String>> {
    let mut stdin_cache: Option<String> = None;
    let mut texts = Vec::new();
    for raw in &args.input {
        texts.push(resolve_input(raw, &mut stdin_cache, false)?);
    }
    for raw in &args.input_files {
        texts.push(resolve_input(raw, &mut stdin_cache, true)?);
    }
    for raw in &args.positional {
        texts.push(resolve_input(raw, &mut stdin_cache, false)?);
    }
    if texts.is_empty() {
        if io::stdin().is_terminal() {
            bail!(
                "no embedding input provided: pass --input <TEXT|PATH|->, --input-file <PATH>, positional text, or pipe stdin"
            );
        }
        texts.push(read_stdin_text(&mut stdin_cache)?);
    }
    if let Some((index, _)) = texts.iter().enumerate().find(|(_, text)| text.is_empty()) {
        bail!("embedding input at index {index} must not be empty");
    }
    Ok(texts)
}

/// Compute embeddings with a local model via [`EmbeddingEngine`].
pub fn local_embeddings(
    model_path: Option<&Path>,
    tokenizer_path: Option<&Path>,
    texts: &[String],
    pooling: EmbedPoolingArg,
    normalize: bool,
) -> Result<EmbeddingResponse> {
    if texts.is_empty() {
        bail!("embedding input must contain at least one text");
    }
    let loaded = crate::model_io::load_local_model(model_path, tokenizer_path, "bitos-nano-embed")
        .context("failed to load model for local embeddings")?;
    let model = loaded.inference_model();
    let config = EmbeddingConfig {
        pooling: pooling_from_arg(pooling),
        normalize,
        max_seq_len: None,
    };
    let output = EmbeddingEngine::new(model.as_ref(), loaded.tokenizer())
        .embed(texts, &config)
        .map_err(anyhow::Error::from)
        .context("local embedding computation failed")?;
    let data = output
        .embeddings
        .into_iter()
        .enumerate()
        .map(|(index, embedding)| EmbeddingObject {
            object: "embedding".to_owned(),
            embedding,
            index,
        })
        .collect();
    Ok(EmbeddingResponse {
        object: "list".to_owned(),
        data,
        model: loaded.model_name.clone(),
        usage: EmbeddingUsage {
            prompt_tokens: output.prompt_tokens,
            total_tokens: output.prompt_tokens,
        },
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scheme {
    Http,
    Https,
}

impl Scheme {
    const fn default_port(self) -> u16 {
        match self {
            Self::Http => 80,
            Self::Https => 443,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedEndpoint {
    scheme: Scheme,
    host: String,
    port: u16,
    path: String,
}

impl ParsedEndpoint {
    fn authority(&self) -> String {
        if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }

    fn display_url(&self) -> String {
        let scheme = match self.scheme {
            Scheme::Http => "http",
            Scheme::Https => "https",
        };
        format!("{scheme}://{}{}", self.authority(), self.path)
    }
}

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

fn parse_endpoint_url(raw: &str) -> Result<ParsedEndpoint> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("remote endpoint must not be empty");
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        bail!("invalid remote endpoint: contains whitespace or control characters");
    }
    if trimmed.contains('?') || trimmed.contains('#') {
        bail!("invalid remote endpoint: query strings and fragments are not supported");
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
        // Preserve compatibility with bare `host[:port]` endpoints.
        (Scheme::Http, trimmed)
    };

    let (authority, base_path) = match rest.find('/') {
        Some(index) => (&rest[..index], &rest[index..]),
        None => (rest, ""),
    };
    if authority.is_empty() {
        bail!("invalid remote endpoint `{raw}`: missing host");
    }
    if authority.contains('@') {
        bail!("invalid remote endpoint `{raw}`: userinfo is not supported");
    }
    let (host, port) = parse_authority(authority, scheme)
        .with_context(|| format!("invalid remote endpoint `{raw}`"))?;
    if host.is_empty() {
        bail!("invalid remote endpoint `{raw}`: missing host");
    }

    let base = base_path.trim_end_matches('/');
    let path = if base.ends_with("/v1/embeddings") {
        base.to_owned()
    } else if base.ends_with("/v1") {
        format!("{base}/embeddings")
    } else if base.is_empty() {
        "/v1/embeddings".to_owned()
    } else {
        format!("{base}/v1/embeddings")
    };
    Ok(ParsedEndpoint {
        scheme,
        host,
        port,
        path,
    })
}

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

#[allow(deprecated)]
fn tls_crypto_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

fn connect_tls(endpoint: &ParsedEndpoint, mut tcp: TcpStream) -> Result<HttpStream> {
    let root_store = RootCertStore {
        roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
    };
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

fn connect(endpoint: &ParsedEndpoint) -> Result<HttpStream> {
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
        Scheme::Https => connect_tls(endpoint, tcp),
    }
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>> {
    let mut body = Vec::new();
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            bail!("unexpected EOF while reading chunked HTTP response");
        }
        let size_part = line.trim().split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_part, 16)
            .with_context(|| format!("invalid HTTP chunk size `{size_part}`"))?;
        if size == 0 {
            loop {
                let mut trailer = String::new();
                if reader.read_line(&mut trailer)? == 0 || trailer == "\r\n" || trailer == "\n" {
                    break;
                }
            }
            break;
        }
        if body.len().saturating_add(size) > MAX_HTTP_BODY_BYTES {
            bail!("HTTP response body exceeds {MAX_HTTP_BODY_BYTES} bytes");
        }
        let start = body.len();
        body.resize(start + size, 0);
        reader
            .read_exact(&mut body[start..])
            .context("failed to read HTTP response chunk")?;
        let mut terminator = String::new();
        reader
            .read_line(&mut terminator)
            .context("failed to read HTTP chunk terminator")?;
    }
    Ok(body)
}

fn read_http_response<R: BufRead>(reader: &mut R) -> Result<(u16, Vec<u8>)> {
    let mut status_line = String::new();
    if reader.read_line(&mut status_line)? == 0 {
        bail!("remote embeddings endpoint closed the connection before returning a status line");
    }
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse::<u16>().ok())
        .with_context(|| {
            format!(
                "invalid HTTP status line from remote embeddings endpoint: {}",
                status_line.trim()
            )
        })?;

    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    loop {
        let mut header = String::new();
        if reader.read_line(&mut header)? == 0 {
            break;
        }
        if header == "\r\n" || header == "\n" {
            break;
        }
        let trimmed = header.trim_end_matches(['\r', '\n']);
        if let Some((name, value)) = trimmed.split_once(':') {
            let name = name.trim().to_ascii_lowercase();
            let value = value.trim();
            if name == "content-length" {
                content_length = value.parse::<usize>().ok();
            } else if name == "transfer-encoding" && value.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            }
        }
    }

    let mut body = Vec::new();
    if chunked {
        body = read_chunked_body(reader)?;
    } else if let Some(length) = content_length {
        if length > MAX_HTTP_BODY_BYTES {
            bail!("HTTP response body exceeds {MAX_HTTP_BODY_BYTES} bytes");
        }
        body.resize(length, 0);
        reader
            .read_exact(&mut body)
            .context("failed to read HTTP response body")?;
    } else {
        reader
            .take((MAX_HTTP_BODY_BYTES + 1) as u64)
            .read_to_end(&mut body)
            .context("failed to read HTTP response body")?;
        if body.len() > MAX_HTTP_BODY_BYTES {
            bail!("HTTP response body exceeds {MAX_HTTP_BODY_BYTES} bytes");
        }
    }
    Ok((status, body))
}

fn post_json(
    endpoint: &ParsedEndpoint,
    body: &[u8],
    api_key: Option<&str>,
) -> Result<(u16, Vec<u8>)> {
    let mut stream = connect(endpoint)?;
    let mut request = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nAccept: application/json\r\nConnection: close\r\nContent-Length: {}\r\n",
        endpoint.path,
        endpoint.authority(),
        body.len()
    );
    if let Some(key) = api_key.map(str::trim).filter(|key| !key.is_empty()) {
        if key.chars().any(char::is_control) {
            bail!("invalid API key: contains control characters");
        }
        let _ = write!(request, "Authorization: Bearer {key}\r\n");
    }
    request.push_str("\r\n");
    stream
        .write_all(request.as_bytes())
        .context("failed to send remote embeddings request")?;
    stream
        .write_all(body)
        .context("failed to send remote embeddings request body")?;
    stream
        .flush()
        .context("failed to flush remote embeddings request")?;
    let mut reader = BufReader::new(stream);
    read_http_response(&mut reader)
}

fn extract_error_message(body: &[u8]) -> Option<String> {
    let value: Value = serde_json::from_slice(body).ok()?;
    let message = value
        .pointer("/error/message")
        .and_then(Value::as_str)
        .or_else(|| value.get("error").and_then(Value::as_str))
        .or_else(|| value.get("message").and_then(Value::as_str))?;
    let sanitized: String = message
        .chars()
        .filter(|c| !c.is_control())
        .take(512)
        .collect();
    let trimmed = sanitized.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

fn redact_secret(value: &str, api_key: Option<&str>) -> String {
    let Some(key) = api_key.map(str::trim).filter(|key| !key.is_empty()) else {
        return value.to_owned();
    };
    value.replace(key, "[REDACTED]")
}

/// POST embeddings to `<endpoint>/v1/embeddings` and parse the response.
pub fn request_embeddings(
    endpoint_url: &str,
    texts: &[String],
    model: Option<&str>,
    pooling: EmbedPoolingArg,
    normalize: bool,
    api_key: Option<&str>,
) -> Result<EmbeddingResponse> {
    if texts.is_empty() {
        bail!("embedding input must contain at least one text");
    }
    if let Some((index, _)) = texts.iter().enumerate().find(|(_, text)| text.is_empty()) {
        bail!("embedding input at index {index} must not be empty");
    }
    let endpoint = parse_endpoint_url(endpoint_url)?;
    let model = model.map(str::trim).filter(|value| !value.is_empty());
    let payload = RemoteEmbeddingRequest {
        model,
        input: texts,
        pooling: pooling.as_str(),
        normalize,
    };
    let body = serde_json::to_vec(&payload).context("failed to serialize embeddings request")?;
    let (status, response_body) = post_json(&endpoint, &body, api_key)?;
    if !(200..300).contains(&status) {
        let detail = extract_error_message(&response_body).map_or_else(
            || "request failed".to_owned(),
            |message| redact_secret(&message, api_key),
        );
        bail!(
            "remote embeddings endpoint {} returned HTTP {status}: {detail}",
            endpoint.display_url()
        );
    }
    let mut response: EmbeddingResponse =
        serde_json::from_slice(&response_body).with_context(|| {
            format!(
                "remote embeddings endpoint {} returned invalid JSON",
                endpoint.display_url()
            )
        })?;
    if response.object.is_empty() {
        "list".clone_into(&mut response.object);
    }
    if response.model.is_empty() {
        model
            .unwrap_or(DEFAULT_REMOTE_MODEL)
            .clone_into(&mut response.model);
    }
    if response.data.len() != texts.len() {
        bail!(
            "remote embeddings endpoint {} returned {} vectors for {} inputs",
            endpoint.display_url(),
            response.data.len(),
            texts.len()
        );
    }
    for (index, item) in response.data.iter_mut().enumerate() {
        if item.object.is_empty() {
            "embedding".clone_into(&mut item.object);
        }
        if item.index != index {
            item.index = index;
        }
    }
    Ok(response)
}

fn write_human_response<W: Write>(out: &mut W, response: &EmbeddingResponse) -> Result<()> {
    writeln!(out, "Model: {}", response.model)?;
    writeln!(out, "Embeddings: {}", response.data.len())?;
    if let Some(first) = response.data.first() {
        writeln!(out, "Dimensions: {}", first.embedding.len())?;
    }
    writeln!(out, "Prompt tokens: {}", response.usage.prompt_tokens)?;
    for item in &response.data {
        writeln!(out, "[{}] {:?}", item.index, item.embedding)?;
    }
    Ok(())
}

/// Run `bitos-ai embed` from parsed CLI arguments.
pub fn run_embed(args: &EmbedArgs) -> Result<()> {
    let normalize = args.effective_normalize();
    let texts = collect_inputs(args)?;
    let endpoint = match args.endpoint.as_deref() {
        Some(raw) if raw.trim().is_empty() => bail!("--endpoint must not be empty"),
        Some(raw) => Some(raw.trim()),
        None => None,
    };
    let response = if let Some(endpoint) = endpoint {
        let model = args.model.as_ref().map(|path| path.display().to_string());
        request_embeddings(
            endpoint,
            &texts,
            model.as_deref(),
            args.pooling,
            normalize,
            args.api_key.as_deref(),
        )?
    } else {
        local_embeddings(
            args.model.as_deref(),
            args.tokenizer.as_deref(),
            &texts,
            args.pooling,
            normalize,
        )?
    };
    if args.json {
        let rendered = serde_json::to_string_pretty(&response)
            .context("failed to serialize embeddings response as JSON")?;
        println!("{rendered}");
    } else {
        let stdout = io::stdout();
        let mut out = stdout.lock();
        write_human_response(&mut out, &response)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;
    use std::path::PathBuf;
    use std::thread;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;
    use crate::cli::{Cli, Commands};
    use clap::Parser;

    fn parse_embed(args: &[&str]) -> EmbedArgs {
        let cli = Cli::try_parse_from(args).unwrap();
        let Commands::Embed(args) = cli.command else {
            panic!("expected embed subcommand");
        };
        args
    }

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "bitos-cli-embed-{label}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn collects_literal_file_and_at_file_inputs() {
        let dir = temp_dir("inputs");
        let file = dir.join("doc.txt");
        std::fs::write(&file, "document text").unwrap();
        let path = file.display().to_string();

        let mut args = parse_embed(&["bitos-ai", "embed", "--input", "hello"]);
        args.input.push(format!("@{path}"));
        args.input.push(path.clone());
        args.input_files.push(path);
        args.positional.push("last".to_owned());

        let texts = collect_inputs(&args).unwrap();
        assert_eq!(
            texts,
            vec![
                "hello".to_owned(),
                "document text".to_owned(),
                "document text".to_owned(),
                "document text".to_owned(),
                "last".to_owned()
            ]
        );
        let _ = std::fs::remove_dir_all(&dir);

        let empty = parse_embed(&["bitos-ai", "embed", "--input", ""]);
        let err = collect_inputs(&empty).unwrap_err();
        assert!(err.to_string().contains("must not be empty"), "{err:#}");
    }

    #[test]
    fn local_demo_embeddings_respect_pooling_and_normalization() {
        let texts = vec!["hello BitOS".to_owned()];
        let normalized = local_embeddings(None, None, &texts, EmbedPoolingArg::Mean, true).unwrap();
        assert_eq!(normalized.object, "list");
        assert_eq!(normalized.model, "bitos-nano-embed");
        assert_eq!(normalized.data.len(), 1);
        assert_eq!(normalized.data[0].object, "embedding");
        assert_eq!(normalized.data[0].index, 0);
        let vector = &normalized.data[0].embedding;
        assert_eq!(vector.len(), 64);
        let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "norm={norm}");
        assert!(normalized.usage.prompt_tokens > 0);
        assert_eq!(
            normalized.usage.total_tokens,
            normalized.usage.prompt_tokens
        );

        let unnormalized =
            local_embeddings(None, None, &texts, EmbedPoolingArg::Mean, false).unwrap();
        let raw_norm = unnormalized.data[0]
            .embedding
            .iter()
            .map(|v| v * v)
            .sum::<f32>()
            .sqrt();
        assert!(
            (raw_norm - 1.0).abs() > 1e-4
                || unnormalized.data[0].embedding == normalized.data[0].embedding,
            "unnormalized norm unexpectedly unit: {raw_norm}"
        );

        let last = local_embeddings(None, None, &texts, EmbedPoolingArg::LastToken, true).unwrap();
        assert_eq!(last.data.len(), 1);
        assert_eq!(last.data[0].embedding.len(), 64);
    }

    #[test]
    fn remote_embeddings_posts_openai_shape_and_parses_response() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut request_line = String::new();
            reader.read_line(&mut request_line).unwrap();
            let mut headers = String::new();
            let mut content_length = 0usize;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" || line == "\n" || line.is_empty() {
                    break;
                }
                if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    content_length = value.trim().parse().unwrap();
                }
                headers.push_str(&line);
            }
            let mut body = vec![0u8; content_length];
            reader.read_exact(&mut body).unwrap();
            let response_body = r#"{"object":"list","data":[{"object":"embedding","embedding":[0.6,0.8],"index":0},{"object":"embedding","embedding":[0.8,0.6],"index":1}],"model":"remote-model","usage":{"prompt_tokens":2,"total_tokens":2}}"#;
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                response_body.len(),
                response_body
            )
            .unwrap();
            stream.flush().unwrap();
            (request_line, headers, body)
        });

        let response = request_embeddings(
            &format!("http://{addr}"),
            &["hello".to_owned(), "world".to_owned()],
            Some("test-model"),
            EmbedPoolingArg::LastToken,
            false,
            Some("sk-test-secret"),
        )
        .unwrap();
        assert_eq!(response.object, "list");
        assert_eq!(response.model, "remote-model");
        assert_eq!(response.data.len(), 2);
        assert_eq!(
            response.data[0],
            EmbeddingObject {
                object: "embedding".to_owned(),
                embedding: vec![0.6, 0.8],
                index: 0,
            }
        );
        assert_eq!(response.data[1].index, 1);
        assert_eq!(response.usage.prompt_tokens, 2);
        let (request_line, headers, body) = server.join().unwrap();
        assert_eq!(request_line.trim(), "POST /v1/embeddings HTTP/1.1");
        assert!(
            headers
                .to_ascii_lowercase()
                .contains("authorization: bearer sk-test-secret")
        );
        let payload: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(payload["model"], "test-model");
        assert_eq!(payload["input"][0], "hello");
        assert_eq!(payload["input"][1], "world");
        assert_eq!(payload["pooling"], "last_token");
        assert_eq!(payload["normalize"], false);
    }

    #[test]
    fn remote_embeddings_accepts_full_path_and_redacts_api_key_from_errors() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut request_line = String::new();
            reader.read_line(&mut request_line).unwrap();
            let mut content_length = 0usize;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" || line == "\n" || line.is_empty() {
                    break;
                }
                if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    content_length = value.trim().parse().unwrap();
                }
            }
            let mut body = vec![0u8; content_length];
            reader.read_exact(&mut body).unwrap();
            let response_body = r#"{"error":{"message":"invalid key sk-test-secret"}}"#;
            write!(
                stream,
                "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                response_body.len(),
                response_body
            )
            .unwrap();
            stream.flush().unwrap();
            request_line
        });

        let err = request_embeddings(
            &format!("http://{addr}/proxy/v1/embeddings"),
            &["hello".to_owned()],
            None,
            EmbedPoolingArg::Mean,
            true,
            Some("sk-test-secret"),
        )
        .unwrap_err();
        let rendered = format!("{err:#}");
        assert!(rendered.contains("HTTP 401"), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(!rendered.contains("sk-test-secret"), "{rendered}");
        assert_eq!(
            server.join().unwrap().trim(),
            "POST /proxy/v1/embeddings HTTP/1.1"
        );
    }

    #[test]
    fn endpoint_normalization_and_request_validation() {
        let parsed = parse_endpoint_url("http://127.0.0.1:8080").unwrap();
        assert_eq!(parsed.path, "/v1/embeddings");
        let parsed = parse_endpoint_url("https://example.com/base/").unwrap();
        assert_eq!(parsed.path, "/base/v1/embeddings");
        let parsed = parse_endpoint_url("http://127.0.0.1:8080/v1").unwrap();
        assert_eq!(parsed.path, "/v1/embeddings");
        let parsed = parse_endpoint_url("http://127.0.0.1:8080/v1/embeddings").unwrap();
        assert_eq!(parsed.path, "/v1/embeddings");

        assert!(parse_endpoint_url("").is_err());
        assert!(parse_endpoint_url("ftp://example.com").is_err());
        assert!(parse_endpoint_url("http://user@example.com").is_err());
        assert!(parse_endpoint_url("http://example.com/bad path").is_err());

        let err = request_embeddings(
            "http://127.0.0.1:1",
            &[],
            None,
            EmbedPoolingArg::Mean,
            true,
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("at least one text"));
    }

    #[test]
    fn human_renderer_lists_vectors() {
        let response = EmbeddingResponse {
            object: "list".to_owned(),
            data: vec![EmbeddingObject {
                object: "embedding".to_owned(),
                embedding: vec![0.5, -0.5],
                index: 0,
            }],
            model: "demo".to_owned(),
            usage: EmbeddingUsage {
                prompt_tokens: 3,
                total_tokens: 3,
            },
        };
        let mut rendered = Vec::new();
        write_human_response(&mut rendered, &response).unwrap();
        let rendered = String::from_utf8(rendered).unwrap();
        assert!(rendered.contains("Model: demo"));
        assert!(rendered.contains("Dimensions: 2"));
        assert!(rendered.contains("[0]"));
    }
}
