//! Blossom (BUD-01) content-addressed blob storage for weights, LoRA adapters, and shards (T-09.5).
//!
//! Enforces `ADR-004`: large binary payloads (`.safetensors`, LoRA weights, dataset shards)
//! are stored out-of-band on Blossom servers and referenced inside Nostr events strictly by
//! their SHA-256 content hash, with mandatory SHA-256 verification on download.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rustls::pki_types::{CertificateDer, ServerName};
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{NetError, NetResult};
use crate::nostr::event::NostrEvent;
use crate::nostr::keys::NostrKeypair;

/// Nostr event kind for publishing Blossom blob metadata references (NIP-94 compatible).
pub const KIND_BLOSSOM_BLOB_REF: u16 = 1063;

/// Compute lowercase hex SHA-256 digest of `data`.
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// BUD-01 Blossom blob descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlobDescriptor {
    pub sha256: String,
    pub size: u64,
    pub mime_type: String,
    pub urls: Vec<String>,
    pub uploaded_at: u64,
}

impl BlobDescriptor {
    /// Build a signed Nostr reference event (`kind: 1063`) pointing to this Blossom blob by SHA-256.
    pub fn to_nostr_ref_event(&self, keys: &NostrKeypair, label: &str) -> NetResult<NostrEvent> {
        let mut tags = vec![
            vec!["x".to_owned(), self.sha256.clone()],
            vec!["m".to_owned(), self.mime_type.clone()],
            vec!["size".to_owned(), self.size.to_string()],
        ];
        for url in &self.urls {
            tags.push(vec!["url".to_owned(), url.clone()]);
        }
        NostrEvent::new_signed(keys, KIND_BLOSSOM_BLOB_REF, tags, label)
    }

    /// Extract the expected SHA-256 hash and mirror URLs from a Nostr blob reference event.
    pub fn from_nostr_ref_event(event: &NostrEvent) -> NetResult<Self> {
        if event.kind != KIND_BLOSSOM_BLOB_REF {
            return Err(NetError::Nostr(format!(
                "expected Blossom reference event kind {KIND_BLOSSOM_BLOB_REF}, got {}",
                event.kind
            )));
        }
        let sha256 = event
            .first_tag_value("x")
            .ok_or_else(|| {
                NetError::Nostr("Blossom reference event missing `x` SHA-256 tag".into())
            })?
            .to_owned();
        let mime_type = event
            .first_tag_value("m")
            .unwrap_or("application/octet-stream")
            .to_owned();
        let size = event
            .first_tag_value("size")
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        let urls = event
            .tags
            .iter()
            .filter_map(|t| {
                if t.first().map(String::as_str) == Some("url") {
                    t.get(1).cloned()
                } else {
                    None
                }
            })
            .collect();

        Ok(Self {
            sha256,
            size,
            mime_type,
            urls,
            uploaded_at: event.created_at,
        })
    }
}

/// Narrow transport port for BUD-01 Blossom blob servers (ISP).
pub trait BlossomTransport: Send + Sync {
    /// Upload raw blob bytes and return a [`BlobDescriptor`].
    fn put_blob(&self, sha256: &str, data: &[u8], mime_type: &str) -> NetResult<BlobDescriptor>;

    /// Fetch raw blob bytes by its 64-character hex SHA-256 identifier.
    fn get_blob(&self, sha256: &str) -> NetResult<Vec<u8>>;
}

/// Thread-safe in-memory Blossom CAS store (ideal for local clusters and deterministic tests).
#[derive(Debug, Clone, Default)]
pub struct InMemoryBlossomStore {
    base_url: String,
    blobs: Arc<Mutex<HashMap<String, Vec<u8>>>>,
}

impl InMemoryBlossomStore {
    /// Create a new in-memory Blossom store advertising `base_url`.
    #[must_use]
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            blobs: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Corrupt a stored blob in-place (for integrity verification testing).
    #[cfg(test)]
    pub fn corrupt_blob_for_test(&self, sha256: &str) {
        if let Ok(mut map) = self.blobs.lock()
            && let Some(bytes) = map.get_mut(sha256)
            && let Some(first) = bytes.first_mut()
        {
            *first ^= 0xFF;
        }
    }
}

impl BlossomTransport for InMemoryBlossomStore {
    fn put_blob(&self, sha256: &str, data: &[u8], mime_type: &str) -> NetResult<BlobDescriptor> {
        let mut map = self
            .blobs
            .lock()
            .map_err(|_| NetError::Nostr("Blossom store lock poisoned".into()))?;
        map.insert(sha256.to_owned(), data.to_vec());
        let uploaded_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        Ok(BlobDescriptor {
            sha256: sha256.to_owned(),
            size: data.len() as u64,
            mime_type: mime_type.to_owned(),
            urls: vec![format!("{}/{sha256}", self.base_url.trim_end_matches('/'))],
            uploaded_at,
        })
    }

    fn get_blob(&self, sha256: &str) -> NetResult<Vec<u8>> {
        let map = self
            .blobs
            .lock()
            .map_err(|_| NetError::Nostr("Blossom store lock poisoned".into()))?;
        map.get(sha256)
            .cloned()
            .ok_or_else(|| NetError::Nostr(format!("Blossom blob not found: {sha256}")))
    }
}

/// Retry policy for transient failures in [`HttpBlossomTransport`].
///
/// Uses exponential backoff: delay after the first failure is `initial_delay_ms`,
/// doubling each attempt up to `max_delay_ms`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlossomRetryPolicy {
    pub max_attempts: u32,
    pub initial_delay_ms: u64,
    pub max_delay_ms: u64,
}

impl Default for BlossomRetryPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 3,
            initial_delay_ms: 100,
            max_delay_ms: 1_000,
        }
    }
}

impl BlossomRetryPolicy {
    /// Build a custom retry policy.
    #[must_use]
    pub const fn new(max_attempts: u32, initial_delay_ms: u64, max_delay_ms: u64) -> Self {
        Self {
            max_attempts,
            initial_delay_ms,
            max_delay_ms,
        }
    }

    /// Validate that the policy is usable before opening any connection.
    pub fn validate(&self) -> NetResult<()> {
        if self.max_attempts == 0 {
            return Err(NetError::Nostr(
                "Blossom retry policy invalid: max_attempts must be at least 1".into(),
            ));
        }
        if self.initial_delay_ms == 0 {
            return Err(NetError::Nostr(
                "Blossom retry policy invalid: initial_delay_ms must be greater than 0".into(),
            ));
        }
        if self.max_delay_ms < self.initial_delay_ms {
            return Err(NetError::Nostr(format!(
                "Blossom retry policy invalid: max_delay_ms ({}) must be >= initial_delay_ms ({})",
                self.max_delay_ms, self.initial_delay_ms
            )));
        }
        Ok(())
    }

    /// Delay in milliseconds after failed attempt index `attempt` (0-based).
    #[must_use]
    pub fn delay_ms(&self, attempt: u32) -> u64 {
        let factor = if attempt >= u64::BITS {
            u64::MAX
        } else {
            1u64 << attempt
        };
        self.initial_delay_ms
            .saturating_mul(factor)
            .min(self.max_delay_ms)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TransportScheme {
    Http,
    Https,
}

struct BlossomAttemptError {
    error: NetError,
    retryable: bool,
}

impl BlossomAttemptError {
    const fn retryable(error: NetError) -> Self {
        Self {
            error,
            retryable: true,
        }
    }

    const fn permanent(error: NetError) -> Self {
        Self {
            error,
            retryable: false,
        }
    }
}

#[allow(deprecated)] // rustls 0.23.48 deprecates ring::default_provider (no PQ support)
fn ring_crypto_provider() -> rustls::crypto::CryptoProvider {
    rustls::crypto::ring::default_provider()
}

enum BlossomStream {
    Plain(TcpStream),
    Tls(Box<StreamOwned<ClientConnection, TcpStream>>),
}

impl Read for BlossomStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Plain(stream) => stream.read(buf),
            Self::Tls(stream) => stream.read(buf),
        }
    }
}

impl Write for BlossomStream {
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

/// Lightweight HTTP/1.1 BUD-01 Blossom client (`GET /<sha256>` & `PUT /upload`)
/// supporting both `http://` and `https://` (rustls with webpki roots).
#[derive(Debug, Clone)]
pub struct HttpBlossomTransport {
    scheme: TransportScheme,
    tls_host: String,
    host_port: String,
    host_header: String,
    base_url: String,
    tls_roots: Vec<Vec<u8>>,
    retry_policy: BlossomRetryPolicy,
}

impl HttpBlossomTransport {
    /// Create a BUD-01 transport pointing to `http://host[:port]` or `https://host[:port]`.
    pub fn new(base_url: impl Into<String>) -> NetResult<Self> {
        let base_url = base_url.into();
        let trimmed = base_url.trim().trim_end_matches('/');
        let (scheme, default_port, without_scheme) =
            if let Some(rest) = trimmed.strip_prefix("http://") {
                (TransportScheme::Http, 80u16, rest)
            } else if let Some(rest) = trimmed.strip_prefix("https://") {
                (TransportScheme::Https, 443u16, rest)
            } else {
                return Err(NetError::Nostr(format!(
                    "unsupported Blossom server URL `{base_url}`: expected `http://` or `https://`"
                )));
            };
        let authority = without_scheme.split('/').next().unwrap_or("");
        if authority.is_empty() {
            return Err(NetError::Nostr(format!(
                "invalid Blossom server URL `{base_url}`: missing host"
            )));
        }

        let (tls_host, host_port, host_header) = if let Some(after_bracket) =
            authority.strip_prefix('[')
        {
            let Some(close_idx) = after_bracket.find(']') else {
                return Err(NetError::Nostr(format!(
                    "invalid Blossom server URL `{base_url}`: unterminated IPv6 host"
                )));
            };
            let host = &after_bracket[..close_idx];
            if host.is_empty() {
                return Err(NetError::Nostr(format!(
                    "invalid Blossom server URL `{base_url}`: empty host"
                )));
            }
            let suffix = &after_bracket[close_idx + 1..];
            let (port, explicit_port) = if suffix.is_empty() {
                (default_port, false)
            } else if let Some(port_str) = suffix.strip_prefix(':') {
                (Self::parse_port(port_str, &base_url)?, true)
            } else {
                return Err(NetError::Nostr(format!(
                    "invalid Blossom server URL `{base_url}`"
                )));
            };
            let bracketed = format!("[{host}]");
            let host_port = format!("{bracketed}:{port}");
            let host_header = if explicit_port {
                host_port.clone()
            } else {
                bracketed
            };
            (host.to_owned(), host_port, host_header)
        } else {
            let (host, port, explicit_port) = match authority.rsplit_once(':') {
                Some((host, port_str)) => {
                    if host.contains(':') {
                        return Err(NetError::Nostr(format!(
                            "invalid Blossom server URL `{base_url}`: bracket IPv6 hosts as `[addr]`"
                        )));
                    }
                    if host.is_empty() {
                        return Err(NetError::Nostr(format!(
                            "invalid Blossom server URL `{base_url}`: empty host"
                        )));
                    }
                    (host, Self::parse_port(port_str, &base_url)?, true)
                }
                None => (authority, default_port, false),
            };
            if host.is_empty() {
                return Err(NetError::Nostr(format!(
                    "invalid Blossom server URL `{base_url}`: empty host"
                )));
            }
            let host_header = if explicit_port {
                format!("{host}:{port}")
            } else {
                host.to_owned()
            };
            (host.to_owned(), format!("{host}:{port}"), host_header)
        };

        Ok(Self {
            scheme,
            tls_host,
            host_port,
            host_header,
            base_url: trimmed.to_owned(),
            tls_roots: Vec::new(),
            retry_policy: BlossomRetryPolicy::default(),
        })
    }

    fn parse_port(port_str: &str, base_url: &str) -> NetResult<u16> {
        match port_str.parse::<u16>() {
            Ok(0) | Err(_) => Err(NetError::Nostr(format!(
                "invalid Blossom server URL `{base_url}`: invalid port `{port_str}`"
            ))),
            Ok(port) => Ok(port),
        }
    }

    /// Add a custom DER-encoded root certificate trusted for `https://` connections.
    ///
    /// Intended for private/self-hosted CAs and tests; system webpki roots remain trusted.
    pub fn with_tls_root_cert(mut self, cert_der: &[u8]) -> NetResult<Self> {
        let mut probe = RootCertStore::empty();
        probe
            .add(CertificateDer::from(cert_der.to_vec()))
            .map_err(|err| {
                NetError::Nostr(format!("invalid Blossom TLS root certificate DER: {err}"))
            })?;
        self.tls_roots.push(cert_der.to_vec());
        Ok(self)
    }

    /// Override the retry policy used for transient transport failures.
    #[must_use]
    pub fn with_retry_policy(mut self, policy: BlossomRetryPolicy) -> Self {
        self.retry_policy = policy;
        self
    }

    /// Return the active retry policy.
    #[must_use]
    pub const fn retry_policy(&self) -> BlossomRetryPolicy {
        self.retry_policy
    }

    fn io_error(&self, operation: &str, err: &io::Error) -> NetError {
        if self.scheme == TransportScheme::Https {
            NetError::Nostr(format!("Blossom TLS {operation} failed: {err}"))
        } else {
            NetError::Nostr(format!("Blossom {operation} failed: {err}"))
        }
    }

    fn tls_client_config(&self) -> NetResult<ClientConfig> {
        let mut roots = RootCertStore::empty();
        roots
            .roots
            .extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        for cert_der in &self.tls_roots {
            roots
                .add(CertificateDer::from(cert_der.clone()))
                .map_err(|err| {
                    NetError::Nostr(format!("Blossom TLS root certificate error: {err}"))
                })?;
        }

        let provider = Arc::new(ring_crypto_provider());
        let config = ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|err| NetError::Nostr(format!("Blossom TLS protocol config failed: {err}")))?
            .with_root_certificates(roots)
            .with_no_client_auth();
        Ok(config)
    }

    fn open_stream(&self) -> Result<BlossomStream, BlossomAttemptError> {
        let tcp = TcpStream::connect(&self.host_port).map_err(|err| {
            BlossomAttemptError::retryable(NetError::Nostr(format!(
                "failed to connect to Blossom server {}: {err}",
                self.host_port
            )))
        })?;
        let _ = tcp.set_write_timeout(Some(Duration::from_secs(30)));
        let _ = tcp.set_read_timeout(Some(Duration::from_secs(30)));

        if self.scheme == TransportScheme::Http {
            return Ok(BlossomStream::Plain(tcp));
        }

        let config = self
            .tls_client_config()
            .map_err(BlossomAttemptError::permanent)?;
        let server_name = ServerName::try_from(self.tls_host.clone()).map_err(|err| {
            BlossomAttemptError::permanent(NetError::Nostr(format!(
                "Blossom TLS invalid server name `{}`: {err}",
                self.tls_host
            )))
        })?;
        let connection = ClientConnection::new(Arc::new(config), server_name).map_err(|err| {
            BlossomAttemptError::permanent(NetError::Nostr(format!(
                "Blossom TLS client init failed: {err}"
            )))
        })?;
        Ok(BlossomStream::Tls(Box::new(StreamOwned::new(
            connection, tcp,
        ))))
    }

    fn exchange<S: Read + Write>(
        &self,
        mut stream: S,
        request_head: &str,
        body: &[u8],
        operation: &str,
    ) -> Result<(BufReader<S>, String), BlossomAttemptError> {
        stream
            .write_all(request_head.as_bytes())
            .and_then(|()| stream.write_all(body))
            .and_then(|()| stream.flush())
            .map_err(|err| BlossomAttemptError::retryable(self.io_error(operation, &err)))?;

        let mut reader = BufReader::new(stream);
        let mut status = String::new();
        reader.read_line(&mut status).map_err(|err| {
            BlossomAttemptError::retryable(self.io_error(&format!("{operation} status read"), &err))
        })?;
        Ok((reader, status))
    }

    fn status_code(status: &str) -> Option<u16> {
        let mut parts = status.split_whitespace();
        let _version = parts.next()?;
        parts.next()?.parse::<u16>().ok()
    }

    fn is_retryable_status(status: &str) -> bool {
        match Self::status_code(status) {
            Some(429) => true,
            Some(code) if (500..=599).contains(&code) => true,
            Some(_) => false,
            // Empty status line usually means the peer closed before responding.
            None => status.trim().is_empty(),
        }
    }

    fn with_attempt_context(error: NetError, attempts: u32) -> NetError {
        match error {
            NetError::Nostr(message) => {
                NetError::Nostr(format!("{message} after {attempts} attempts"))
            }
            other => NetError::Nostr(format!("{other} after {attempts} attempts")),
        }
    }

    fn run_with_retry<T, F>(&self, mut operation: F) -> NetResult<T>
    where
        F: FnMut() -> Result<T, BlossomAttemptError>,
    {
        self.retry_policy.validate()?;
        let max_attempts = self.retry_policy.max_attempts;
        let mut attempts: u32 = 0;
        loop {
            attempts += 1;
            match operation() {
                Ok(value) => return Ok(value),
                Err(failure) => {
                    if !failure.retryable {
                        return Err(failure.error);
                    }
                    if attempts >= max_attempts {
                        return Err(Self::with_attempt_context(failure.error, attempts));
                    }
                    let delay_ms = self.retry_policy.delay_ms(attempts - 1);
                    std::thread::sleep(Duration::from_millis(delay_ms));
                }
            }
        }
    }

    fn put_blob_once(
        &self,
        sha256: &str,
        data: &[u8],
        mime_type: &str,
    ) -> Result<BlobDescriptor, BlossomAttemptError> {
        let stream = self.open_stream()?;
        let header = format!(
            "PUT /upload HTTP/1.1\r\nHost: {}\r\nContent-Type: {mime_type}\r\nX-SHA-256: {sha256}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.host_header,
            data.len()
        );
        let (_reader, status) = self.exchange(stream, &header, data, "PUT")?;
        if !status.contains(" 200 ") && !status.contains(" 201 ") {
            let error = NetError::Nostr(format!(
                "Blossom PUT returned error status: {}",
                status.trim()
            ));
            return Err(if Self::is_retryable_status(&status) {
                BlossomAttemptError::retryable(error)
            } else {
                BlossomAttemptError::permanent(error)
            });
        }

        let uploaded_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        Ok(BlobDescriptor {
            sha256: sha256.to_owned(),
            size: data.len() as u64,
            mime_type: mime_type.to_owned(),
            urls: vec![format!("{}/{sha256}", self.base_url)],
            uploaded_at,
        })
    }

    fn get_blob_once(&self, sha256: &str) -> Result<Vec<u8>, BlossomAttemptError> {
        let stream = self.open_stream()?;
        let request = format!(
            "GET /{sha256} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            self.host_header
        );
        let (mut reader, status) = self.exchange(stream, &request, &[], "GET")?;
        if !status.contains(" 200 ") {
            let error = NetError::Nostr(format!(
                "Blossom GET /{sha256} returned status: {}",
                status.trim()
            ));
            return Err(if Self::is_retryable_status(&status) {
                BlossomAttemptError::retryable(error)
            } else {
                BlossomAttemptError::permanent(error)
            });
        }

        // Skip HTTP response headers until blank line.
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).map_err(|err| {
                BlossomAttemptError::retryable(self.io_error("GET header read", &err))
            })?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
        }

        let mut body = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            match reader.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => body.extend_from_slice(&chunk[..n]),
                // Peers using HTTP/1.1 `Connection: close` may close TCP without a TLS
                // `close_notify`; treat that like a plain TCP EOF once buffered data is read.
                Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => break,
                Err(err) => {
                    return Err(BlossomAttemptError::retryable(
                        self.io_error("GET body read", &err),
                    ));
                }
            }
        }
        Ok(body)
    }

    /// GET a blob starting at `offset` using an HTTP `Range` request, with retries.
    ///
    /// Used by resumable verified downloads (EPIC-12 / T-12.8).
    pub fn get_blob_range(&self, sha256: &str, offset: u64) -> NetResult<HttpRangeChunk> {
        self.get_path_range(&format!("/{sha256}"), offset)
    }

    /// GET an origin-relative path starting at `offset` using an HTTP `Range` request.
    pub fn get_path_range(&self, path: &str, offset: u64) -> NetResult<HttpRangeChunk> {
        self.run_with_retry(|| self.get_path_range_once(path, offset))
    }

    fn get_path_range_once(
        &self,
        path: &str,
        offset: u64,
    ) -> Result<HttpRangeChunk, BlossomAttemptError> {
        let stream = self.open_stream()?;
        let path = if path.starts_with('/') {
            path.to_owned()
        } else {
            format!("/{path}")
        };
        let range_header = if offset > 0 {
            format!("Range: bytes={offset}-\r\n")
        } else {
            String::new()
        };
        let request = format!(
            "GET {path} HTTP/1.1\r\nHost: {}\r\nAccept-Encoding: identity\r\n{range_header}Connection: close\r\n\r\n",
            self.host_header
        );
        let (mut reader, status) = self.exchange(stream, &request, &[], "GET range")?;
        let code = Self::status_code(&status).ok_or_else(|| {
            BlossomAttemptError::retryable(NetError::Nostr(format!(
                "Blossom GET range returned invalid status: {}",
                status.trim()
            )))
        })?;
        if (500..=599).contains(&code) || code == 429 {
            return Err(BlossomAttemptError::retryable(NetError::Nostr(format!(
                "Blossom GET range returned status: {}",
                status.trim()
            ))));
        }
        if code == 416 {
            return Ok(HttpRangeChunk {
                start: offset,
                data: Vec::new(),
                total: None,
                complete: true,
            });
        }
        if code != 200 && code != 206 {
            return Err(BlossomAttemptError::permanent(NetError::Nostr(format!(
                "Blossom GET range returned status: {}",
                status.trim()
            ))));
        }

        let (content_length, content_range, chunked) =
            read_range_headers(&mut reader).map_err(|err| {
                BlossomAttemptError::retryable(self.io_error("GET range header read", &err))
            })?;

        let data = if chunked {
            read_chunked_body(&mut reader).map_err(|err| {
                BlossomAttemptError::retryable(self.io_error("GET range chunked body read", &err))
            })?
        } else {
            read_tolerant_body(&mut reader, content_length).map_err(|err| {
                BlossomAttemptError::retryable(self.io_error("GET range body read", &err))
            })?
        };

        let (range_start, total) = content_range
            .as_deref()
            .map_or((None, None), parse_content_range);
        let start = if code == 206 {
            range_start.unwrap_or(offset)
        } else {
            0
        };
        let total = if code == 200 {
            content_length.or(Some(data.len() as u64))
        } else {
            total
        };
        let complete = if code == 200 {
            content_length.is_none_or(|len| data.len() as u64 >= len)
        } else if data.is_empty() {
            true
        } else {
            total.is_some_and(|total| start.saturating_add(data.len() as u64) >= total)
        };
        Ok(HttpRangeChunk {
            start,
            data,
            total,
            complete,
        })
    }
}

/// Parse `Content-Length`, `Content-Range`, and chunked transfer encoding headers.
fn read_range_headers<R: BufRead>(
    reader: &mut R,
) -> io::Result<(Option<u64>, Option<String>, bool)> {
    let mut content_length = None;
    let mut content_range = None;
    let mut chunked = false;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            let value = value.trim();
            match name.trim().to_ascii_lowercase().as_str() {
                "content-length" => content_length = value.parse::<u64>().ok(),
                "content-range" => content_range = Some(value.to_owned()),
                "transfer-encoding" if value.to_ascii_lowercase().contains("chunked") => {
                    chunked = true;
                }
                _ => {}
            }
        }
    }
    Ok((content_length, content_range, chunked))
}

/// Result of an HTTP range GET used by resumable downloads (EPIC-12 / T-12.8).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpRangeChunk {
    /// Offset of the first byte in `data`.
    pub start: u64,
    /// Raw body bytes.
    pub data: Vec<u8>,
    /// Full object size when advertised by the server.
    pub total: Option<u64>,
    /// `true` when the server reports the object is complete at this chunk.
    pub complete: bool,
}

/// Fetch a byte range from an absolute `http://` or `https://` URL.
pub fn fetch_http_range(url: &str, offset: u64) -> NetResult<HttpRangeChunk> {
    let trimmed = url.trim();
    let (scheme, rest) = if let Some(rest) = trimmed.strip_prefix("http://") {
        ("http://", rest)
    } else if let Some(rest) = trimmed.strip_prefix("https://") {
        ("https://", rest)
    } else {
        return Err(NetError::Nostr(format!(
            "unsupported download URL `{url}`: expected `http://` or `https://`"
        )));
    };
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if authority.is_empty() {
        return Err(NetError::Nostr(format!(
            "invalid download URL `{url}`: missing host"
        )));
    }
    let transport = HttpBlossomTransport::new(format!("{scheme}{authority}"))?;
    transport.get_path_range(path, offset)
}

fn parse_content_range(value: &str) -> (Option<u64>, Option<u64>) {
    let trimmed = value.trim();
    let value = trimmed.strip_prefix("bytes ").unwrap_or(trimmed);
    let (range, total_part) = value.split_once('/').unwrap_or((value, "*"));
    let total = total_part.trim().parse::<u64>().ok();
    let start = range
        .split_once('-')
        .and_then(|(start, _end)| start.trim().parse::<u64>().ok());
    (start, total)
}

fn read_tolerant_body<R: Read>(reader: &mut R, limit: Option<u64>) -> io::Result<Vec<u8>> {
    let mut data = Vec::new();
    let mut remaining = limit;
    let mut buffer = [0u8; 8192];
    loop {
        let max_read = remaining.map_or(buffer.len(), |rem| {
            usize::try_from(rem.min(buffer.len() as u64)).unwrap_or(buffer.len())
        });
        if max_read == 0 {
            break;
        }
        match reader.read(&mut buffer[..max_read]) {
            Ok(0) => break,
            Ok(n) => {
                data.extend_from_slice(&buffer[..n]);
                if let Some(rem) = remaining.as_mut() {
                    *rem = rem.saturating_sub(n as u64);
                }
            }
            Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(err) => return Err(err),
        }
    }
    Ok(data)
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> io::Result<Vec<u8>> {
    let mut data = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = reader.read_line(&mut size_line)?;
        if n == 0 {
            break;
        }
        let size_str = size_line.trim().split(';').next().unwrap_or("").trim();
        let Ok(size) = usize::from_str_radix(size_str, 16) else {
            break;
        };
        if size == 0 {
            break;
        }
        let mut chunk = vec![0u8; size];
        match reader.read_exact(&mut chunk) {
            Ok(()) => data.extend_from_slice(&chunk),
            Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(err) => return Err(err),
        }
        let mut crlf = String::new();
        let _ = reader.read_line(&mut crlf);
    }
    Ok(data)
}

impl BlossomTransport for HttpBlossomTransport {
    fn put_blob(&self, sha256: &str, data: &[u8], mime_type: &str) -> NetResult<BlobDescriptor> {
        self.run_with_retry(|| self.put_blob_once(sha256, data, mime_type))
    }

    fn get_blob(&self, sha256: &str) -> NetResult<Vec<u8>> {
        self.run_with_retry(|| self.get_blob_once(sha256))
    }
}

/// Content-addressed Blossom client enforcing SHA-256 verification on every download.
pub struct BlossomClient<T: BlossomTransport> {
    transport: T,
}

impl<T: BlossomTransport> BlossomClient<T> {
    /// Wrap a [`BlossomTransport`] into a verified [`BlossomClient`].
    #[must_use]
    pub const fn new(transport: T) -> Self {
        Self { transport }
    }

    /// Hash `data` with SHA-256 and upload it to the Blossom server.
    pub fn upload(&self, data: &[u8], mime_type: &str) -> NetResult<BlobDescriptor> {
        let hash = sha256_hex(data);
        self.transport.put_blob(&hash, data, mime_type)
    }

    /// Download a blob by `expected_sha256` and verify its SHA-256 digest before returning bytes.
    pub fn download_verified(&self, expected_sha256: &str) -> NetResult<Vec<u8>> {
        let bytes = self.transport.get_blob(expected_sha256)?;
        let actual = sha256_hex(&bytes);
        if actual != expected_sha256 {
            return Err(NetError::Nostr(format!(
                "Blossom SHA-256 integrity mismatch: expected {expected_sha256}, got {actual}"
            )));
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
    use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
    use rustls::{ServerConfig, ServerConnection, StreamOwned};

    use super::*;

    const TEST_CA_CERT_DER: &[u8] = include_bytes!("../../tests/fixtures/ca_cert.der");
    const TEST_SERVER_CERT_DER: &[u8] = include_bytes!("../../tests/fixtures/server_cert.der");
    const TEST_SERVER_KEY_PKCS8_DER: &[u8] =
        include_bytes!("../../tests/fixtures/server_key_pkcs8.der");

    fn test_server_config() -> ServerConfig {
        let provider = Arc::new(ring_crypto_provider());
        let certs = vec![
            CertificateDer::from(TEST_SERVER_CERT_DER.to_vec()),
            CertificateDer::from(TEST_CA_CERT_DER.to_vec()),
        ];
        let key =
            PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(TEST_SERVER_KEY_PKCS8_DER.to_vec()));
        ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(certs, key)
            .unwrap()
    }

    fn handle_client(
        tcp: TcpStream,
        config: &Arc<ServerConfig>,
        blobs: &Arc<Mutex<HashMap<String, Vec<u8>>>>,
    ) -> io::Result<()> {
        let _ = tcp.set_nonblocking(false);
        let _ = tcp.set_read_timeout(Some(Duration::from_secs(5)));
        let _ = tcp.set_write_timeout(Some(Duration::from_secs(5)));
        let conn = ServerConnection::new(Arc::clone(config)).map_err(io::Error::other)?;
        let stream = StreamOwned::new(conn, tcp);
        let mut reader = BufReader::new(stream);

        let mut request_line = String::new();
        if reader.read_line(&mut request_line)? == 0 {
            return Ok(());
        }
        let mut parts = request_line.split_whitespace();
        let method = parts.next().unwrap_or("").to_owned();
        let path = parts.next().unwrap_or("").to_owned();

        let mut content_length = 0usize;
        let mut x_sha = None::<String>;
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line)?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((name, value)) = line.split_once(':') {
                let value = value.trim();
                match name.trim().to_ascii_lowercase().as_str() {
                    "content-length" => {
                        content_length = value.parse::<usize>().unwrap_or(0);
                    }
                    "x-sha-256" => x_sha = Some(value.to_owned()),
                    _ => {}
                }
            }
        }

        let mut body = vec![0u8; content_length];
        if content_length > 0 {
            reader.read_exact(&mut body)?;
        }

        let (status, response_body): (&str, Vec<u8>) = match method.as_str() {
            "PUT" if path == "/upload" => {
                if let Some(hash) = x_sha {
                    blobs.lock().unwrap().insert(hash, body);
                    ("201 Created", Vec::new())
                } else {
                    ("400 Bad Request", Vec::new())
                }
            }
            "GET" => {
                let hash = path.strip_prefix('/').unwrap_or("");
                let found = blobs.lock().unwrap().get(hash).cloned();
                found.map_or(("404 Not Found", Vec::new()), |data| ("200 OK", data))
            }
            _ => ("405 Method Not Allowed", Vec::new()),
        };

        let mut stream = reader.into_inner();
        write!(
            stream,
            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            response_body.len()
        )?;
        stream.write_all(&response_body)?;
        stream.flush()?;
        stream.conn.send_close_notify();
        stream.flush()?;
        Ok(())
    }

    struct MockHttpsBlossomServer {
        addr: SocketAddr,
        blobs: Arc<Mutex<HashMap<String, Vec<u8>>>>,
        requests: Arc<AtomicUsize>,
        shutdown: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    }

    impl MockHttpsBlossomServer {
        fn start() -> Self {
            Self::start_with_failures(0)
        }

        fn start_with_failures(fail_first: usize) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let addr = listener.local_addr().unwrap();
            let config = Arc::new(test_server_config());
            let blobs = Arc::new(Mutex::new(HashMap::new()));
            let requests = Arc::new(AtomicUsize::new(0));
            let shutdown = Arc::new(AtomicBool::new(false));
            let thread_blobs = Arc::clone(&blobs);
            let thread_requests = Arc::clone(&requests);
            let thread_shutdown = Arc::clone(&shutdown);
            let handle = thread::spawn(move || {
                while !thread_shutdown.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((tcp, _)) => {
                            let index = thread_requests.fetch_add(1, Ordering::SeqCst);
                            if index < fail_first {
                                let _ = tcp.shutdown(Shutdown::Both);
                                drop(tcp);
                                continue;
                            }
                            let _ = handle_client(tcp, &config, &thread_blobs);
                        }
                        Err(err) if err.kind() == ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            });
            Self {
                addr,
                blobs,
                requests,
                shutdown,
                handle: Some(handle),
            }
        }

        fn request_count(&self) -> usize {
            self.requests.load(Ordering::SeqCst)
        }

        fn corrupt_blob(&self, sha256: &str) {
            let mut map = self.blobs.lock().unwrap();
            let bytes = map.get_mut(sha256).unwrap();
            bytes[0] ^= 0xFF;
        }
    }

    impl Drop for MockHttpsBlossomServer {
        fn drop(&mut self) {
            self.shutdown.store(true, Ordering::Relaxed);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    #[test]
    fn https_blossom_upload_and_verified_download_with_custom_root() {
        let server = MockHttpsBlossomServer::start();
        let transport =
            HttpBlossomTransport::new(format!("https://localhost:{}", server.addr.port()))
                .unwrap()
                .with_tls_root_cert(TEST_CA_CERT_DER)
                .unwrap();
        let client = BlossomClient::new(transport);

        let payload = b"BITOS_HTTPS_BLOSSOM_WEIGHTS_V1_LAO_THAI";
        let desc = client.upload(payload, "application/octet-stream").unwrap();
        assert_eq!(desc.sha256, sha256_hex(payload));
        assert_eq!(desc.size, payload.len() as u64);
        assert_eq!(
            desc.urls,
            vec![format!(
                "https://localhost:{}/{}",
                server.addr.port(),
                desc.sha256
            )]
        );

        let downloaded = client.download_verified(&desc.sha256).unwrap();
        assert_eq!(downloaded, payload);
    }

    #[test]
    fn https_blossom_download_verified_rejects_corrupted_server_blob() {
        let server = MockHttpsBlossomServer::start();
        let transport =
            HttpBlossomTransport::new(format!("https://127.0.0.1:{}", server.addr.port()))
                .unwrap()
                .with_tls_root_cert(TEST_CA_CERT_DER)
                .unwrap();
        let client = BlossomClient::new(transport);

        let payload = b"BITOS_HTTPS_CORRUPTION_CHECK";
        let desc = client.upload(payload, "application/octet-stream").unwrap();
        server.corrupt_blob(&desc.sha256);

        let err = client.download_verified(&desc.sha256).unwrap_err();
        assert!(
            err.to_string().contains("integrity mismatch"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn https_blossom_without_trusted_root_fails_tls_verification() {
        let server = MockHttpsBlossomServer::start();
        let transport =
            HttpBlossomTransport::new(format!("https://localhost:{}", server.addr.port())).unwrap();
        let client = BlossomClient::new(transport);

        let err = client
            .upload(b"BITOS_HTTPS_UNTRUSTED_ROOT", "application/octet-stream")
            .unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("Blossom TLS"),
            "unexpected error: {message}"
        );
    }

    #[test]
    fn http_blossom_url_validation_rejects_invalid_endpoints() {
        for bad in [
            "ftp://example.com",
            "https://",
            "https:///path",
            "http://",
            "not-a-url",
            "https://:443",
            "https://localhost:abc",
        ] {
            assert!(
                HttpBlossomTransport::new(bad).is_err(),
                "expected rejection for `{bad}`"
            );
        }

        let tls = HttpBlossomTransport::new("  https://localhost:1443/  ").unwrap();
        assert_eq!(tls.base_url, "https://localhost:1443");
        assert_eq!(tls.host_header, "localhost:1443");
        assert_eq!(tls.scheme, TransportScheme::Https);

        let plain_default = HttpBlossomTransport::new("http://example.com").unwrap();
        assert_eq!(plain_default.host_port, "example.com:80");
        assert_eq!(plain_default.host_header, "example.com");
        assert_eq!(plain_default.scheme, TransportScheme::Http);

        let tls_default = HttpBlossomTransport::new("https://example.com/").unwrap();
        assert_eq!(tls_default.host_port, "example.com:443");
        assert_eq!(tls_default.scheme, TransportScheme::Https);

        assert!(
            plain_default
                .with_tls_root_cert(b"not-a-certificate")
                .is_err()
        );
    }

    #[derive(Debug, Clone, Copy)]
    enum MockFailureMode {
        DropConnection,
        Status(u16),
    }

    fn mock_status_line(code: u16) -> String {
        let reason = match code {
            400 => "Bad Request",
            404 => "Not Found",
            413 => "Payload Too Large",
            429 => "Too Many Requests",
            500 => "Internal Server Error",
            503 => "Service Unavailable",
            _ => "Error",
        };
        format!("HTTP/1.1 {code} {reason}")
    }

    fn handle_plain_client(
        tcp: TcpStream,
        blobs: &Arc<Mutex<HashMap<String, Vec<u8>>>>,
        forced_status: Option<u16>,
    ) -> io::Result<()> {
        let _ = tcp.set_nonblocking(false);
        let _ = tcp.set_read_timeout(Some(Duration::from_secs(5)));
        let _ = tcp.set_write_timeout(Some(Duration::from_secs(5)));
        let mut reader = BufReader::new(tcp);

        let mut request_line = String::new();
        if reader.read_line(&mut request_line)? == 0 {
            return Ok(());
        }
        let mut parts = request_line.split_whitespace();
        let method = parts.next().unwrap_or("").to_owned();
        let path = parts.next().unwrap_or("").to_owned();

        let mut content_length = 0usize;
        let mut x_sha = None::<String>;
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line)?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((name, value)) = line.split_once(':') {
                let value = value.trim();
                match name.trim().to_ascii_lowercase().as_str() {
                    "content-length" => {
                        content_length = value.parse::<usize>().unwrap_or(0);
                    }
                    "x-sha-256" => x_sha = Some(value.to_owned()),
                    _ => {}
                }
            }
        }

        let mut body = vec![0u8; content_length];
        if content_length > 0 {
            reader.read_exact(&mut body)?;
        }

        let (status, response_body): (String, Vec<u8>) = if let Some(code) = forced_status {
            (mock_status_line(code), Vec::new())
        } else {
            match method.as_str() {
                "PUT" if path == "/upload" => {
                    if let Some(hash) = x_sha {
                        blobs.lock().unwrap().insert(hash, body);
                        ("HTTP/1.1 201 Created".to_owned(), Vec::new())
                    } else {
                        ("HTTP/1.1 400 Bad Request".to_owned(), Vec::new())
                    }
                }
                "GET" => {
                    let hash = path.strip_prefix('/').unwrap_or("");
                    let found = blobs.lock().unwrap().get(hash).cloned();
                    found.map_or(("HTTP/1.1 404 Not Found".to_owned(), Vec::new()), |data| {
                        ("HTTP/1.1 200 OK".to_owned(), data)
                    })
                }
                _ => ("HTTP/1.1 405 Method Not Allowed".to_owned(), Vec::new()),
            }
        };

        let mut stream = reader.into_inner();
        write!(
            stream,
            "{status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            response_body.len()
        )?;
        stream.write_all(&response_body)?;
        stream.flush()?;
        Ok(())
    }

    struct MockHttpBlossomServer {
        addr: SocketAddr,
        blobs: Arc<Mutex<HashMap<String, Vec<u8>>>>,
        requests: Arc<AtomicUsize>,
        shutdown: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    }

    impl MockHttpBlossomServer {
        fn start(fail_first: usize, failure_mode: MockFailureMode) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let addr = listener.local_addr().unwrap();
            let blobs = Arc::new(Mutex::new(HashMap::new()));
            let requests = Arc::new(AtomicUsize::new(0));
            let shutdown = Arc::new(AtomicBool::new(false));
            let thread_blobs = Arc::clone(&blobs);
            let thread_requests = Arc::clone(&requests);
            let thread_shutdown = Arc::clone(&shutdown);
            let handle = thread::spawn(move || {
                while !thread_shutdown.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((tcp, _)) => {
                            let _ = tcp.set_nonblocking(false);
                            let index = thread_requests.fetch_add(1, Ordering::SeqCst);
                            if index < fail_first {
                                match failure_mode {
                                    MockFailureMode::DropConnection => {
                                        let _ = tcp.shutdown(Shutdown::Both);
                                        drop(tcp);
                                    }
                                    MockFailureMode::Status(code) => {
                                        let _ = handle_plain_client(tcp, &thread_blobs, Some(code));
                                    }
                                }
                            } else {
                                let _ = handle_plain_client(tcp, &thread_blobs, None);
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
                addr,
                blobs,
                requests,
                shutdown,
                handle: Some(handle),
            }
        }

        fn request_count(&self) -> usize {
            self.requests.load(Ordering::SeqCst)
        }
    }

    impl Drop for MockHttpBlossomServer {
        fn drop(&mut self) {
            self.shutdown.store(true, Ordering::Relaxed);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    #[test]
    fn blossom_retry_policy_defaults_validate_and_compute_delays() {
        let defaults = BlossomRetryPolicy::default();
        assert_eq!(defaults.max_attempts, 3);
        assert_eq!(defaults.initial_delay_ms, 100);
        assert_eq!(defaults.max_delay_ms, 1_000);
        assert_eq!(BlossomRetryPolicy::new(3, 100, 1_000), defaults);
        assert!(defaults.validate().is_ok());

        assert_eq!(defaults.delay_ms(0), 100);
        assert_eq!(defaults.delay_ms(1), 200);
        assert_eq!(defaults.delay_ms(2), 400);
        assert_eq!(defaults.delay_ms(10), 1_000);

        let small = BlossomRetryPolicy::new(3, 5, 10);
        assert_eq!(small.delay_ms(0), 5);
        assert_eq!(small.delay_ms(1), 10);
        assert_eq!(small.delay_ms(2), 10);
        assert_eq!(small.delay_ms(u32::MAX), 10);

        let zero_attempts = BlossomRetryPolicy::new(0, 100, 1_000);
        let err = zero_attempts.validate().unwrap_err();
        assert!(
            err.to_string().contains("max_attempts"),
            "unexpected error: {err}"
        );

        let zero_delay = BlossomRetryPolicy::new(3, 0, 1_000);
        let err = zero_delay.validate().unwrap_err();
        assert!(
            err.to_string().contains("initial_delay_ms"),
            "unexpected error: {err}"
        );

        let inverted = BlossomRetryPolicy::new(3, 200, 100);
        let err = inverted.validate().unwrap_err();
        assert!(
            err.to_string().contains("max_delay_ms"),
            "unexpected error: {err}"
        );

        let transport = HttpBlossomTransport::new("http://127.0.0.1:1").unwrap();
        assert_eq!(transport.retry_policy(), defaults);
        let custom = BlossomRetryPolicy::new(5, 1, 2);
        assert_eq!(transport.with_retry_policy(custom).retry_policy(), custom);
    }

    #[test]
    fn http_put_blob_retries_transient_connection_failures() {
        let server = MockHttpBlossomServer::start(2, MockFailureMode::DropConnection);
        let transport = HttpBlossomTransport::new(format!("http://{}", server.addr))
            .unwrap()
            .with_retry_policy(BlossomRetryPolicy::new(3, 5, 10));

        let payload = b"BITOS_BLOSSOM_FLAKY_PUT_RETRY";
        let hash = sha256_hex(payload);
        let desc = transport
            .put_blob(&hash, payload, "application/octet-stream")
            .unwrap();
        assert_eq!(desc.sha256, hash);
        assert_eq!(desc.size, payload.len() as u64);
        assert_eq!(server.request_count(), 3);

        let downloaded = transport.get_blob(&hash).unwrap();
        assert_eq!(downloaded, payload);
        assert_eq!(server.request_count(), 4);
    }

    #[test]
    fn http_get_blob_retries_transient_503_and_500_responses() {
        let payload = b"BITOS_BLOSSOM_TRANSIENT_STATUS";
        let hash = sha256_hex(payload);

        for status_code in [429u16, 500, 503] {
            let server = MockHttpBlossomServer::start(1, MockFailureMode::Status(status_code));
            server
                .blobs
                .lock()
                .unwrap()
                .insert(hash.clone(), payload.to_vec());
            let transport = HttpBlossomTransport::new(format!("http://{}", server.addr))
                .unwrap()
                .with_retry_policy(BlossomRetryPolicy::new(3, 5, 10));

            let got = transport.get_blob(&hash).unwrap();
            assert_eq!(got, payload);
            assert_eq!(server.request_count(), 2, "status {status_code}");
        }
    }

    #[test]
    fn http_put_blob_retries_transient_500_response() {
        let server = MockHttpBlossomServer::start(1, MockFailureMode::Status(500));
        let transport = HttpBlossomTransport::new(format!("http://{}", server.addr))
            .unwrap()
            .with_retry_policy(BlossomRetryPolicy::new(3, 5, 10));

        let payload = b"BITOS_BLOSSOM_500_RETRY";
        let hash = sha256_hex(payload);
        let desc = transport
            .put_blob(&hash, payload, "application/octet-stream")
            .unwrap();
        assert_eq!(desc.sha256, hash);
        assert_eq!(server.request_count(), 2);
    }

    #[test]
    fn non_retryable_http_statuses_fail_on_first_attempt() {
        let server = MockHttpBlossomServer::start(0, MockFailureMode::DropConnection);
        let transport = HttpBlossomTransport::new(format!("http://{}", server.addr))
            .unwrap()
            .with_retry_policy(BlossomRetryPolicy::new(3, 5, 10));

        let err = transport.get_blob("missing-sha").unwrap_err();
        let message = err.to_string();
        assert!(message.contains("404"), "unexpected error: {message}");
        assert!(!message.contains("attempts"), "unexpected error: {message}");
        assert_eq!(server.request_count(), 1);

        let bad_request_server =
            MockHttpBlossomServer::start(usize::MAX, MockFailureMode::Status(400));
        let bad_request_transport =
            HttpBlossomTransport::new(format!("http://{}", bad_request_server.addr))
                .unwrap()
                .with_retry_policy(BlossomRetryPolicy::new(3, 5, 10));
        let err = bad_request_transport
            .put_blob("sha", b"data", "application/octet-stream")
            .unwrap_err();
        let message = err.to_string();
        assert!(message.contains("400"), "unexpected error: {message}");
        assert!(!message.contains("attempts"), "unexpected error: {message}");
        assert_eq!(bad_request_server.request_count(), 1);
    }

    #[test]
    fn exhausted_retries_report_attempt_count() {
        let server = MockHttpBlossomServer::start(usize::MAX, MockFailureMode::DropConnection);
        let transport = HttpBlossomTransport::new(format!("http://{}", server.addr))
            .unwrap()
            .with_retry_policy(BlossomRetryPolicy::new(3, 5, 10));

        let err = transport
            .put_blob("sha", b"data", "application/octet-stream")
            .unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("after 3 attempts"),
            "unexpected error: {message}"
        );
        assert_eq!(server.request_count(), 3);

        let err = transport.get_blob("sha").unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("after 3 attempts"),
            "unexpected error: {message}"
        );
        assert_eq!(server.request_count(), 6);
    }

    #[test]
    fn invalid_retry_policy_fails_before_contacting_server() {
        let server = MockHttpBlossomServer::start(0, MockFailureMode::DropConnection);

        for policy in [
            BlossomRetryPolicy::new(0, 10, 20),
            BlossomRetryPolicy::new(3, 0, 20),
            BlossomRetryPolicy::new(3, 20, 10),
        ] {
            let transport = HttpBlossomTransport::new(format!("http://{}", server.addr))
                .unwrap()
                .with_retry_policy(policy);
            let put_err = transport
                .put_blob("sha", b"data", "application/octet-stream")
                .unwrap_err();
            assert!(
                put_err.to_string().contains("retry policy invalid"),
                "unexpected error: {put_err}"
            );
            let get_err = transport.get_blob("sha").unwrap_err();
            assert!(
                get_err.to_string().contains("retry policy invalid"),
                "unexpected error: {get_err}"
            );
        }
        assert_eq!(server.request_count(), 0);
    }

    #[test]
    fn https_blossom_retries_transient_tls_handshake_failures() {
        let server = MockHttpsBlossomServer::start_with_failures(1);
        let transport =
            HttpBlossomTransport::new(format!("https://localhost:{}", server.addr.port()))
                .unwrap()
                .with_tls_root_cert(TEST_CA_CERT_DER)
                .unwrap()
                .with_retry_policy(BlossomRetryPolicy::new(3, 5, 10));
        let client = BlossomClient::new(transport);

        let payload = b"BITOS_HTTPS_BLOSSOM_RETRY";
        let desc = client.upload(payload, "application/octet-stream").unwrap();
        assert_eq!(desc.sha256, sha256_hex(payload));
        assert_eq!(server.request_count(), 2);

        let downloaded = client.download_verified(&desc.sha256).unwrap();
        assert_eq!(downloaded, payload);
    }
}
