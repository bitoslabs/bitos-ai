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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TransportScheme {
    Http,
    Https,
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

    fn open_stream(&self) -> NetResult<BlossomStream> {
        let tcp = TcpStream::connect(&self.host_port).map_err(|err| {
            NetError::Nostr(format!(
                "failed to connect to Blossom server {}: {err}",
                self.host_port
            ))
        })?;
        let _ = tcp.set_write_timeout(Some(Duration::from_secs(30)));
        let _ = tcp.set_read_timeout(Some(Duration::from_secs(30)));

        if self.scheme == TransportScheme::Http {
            return Ok(BlossomStream::Plain(tcp));
        }

        let config = self.tls_client_config()?;
        let server_name = ServerName::try_from(self.tls_host.clone()).map_err(|err| {
            NetError::Nostr(format!(
                "Blossom TLS invalid server name `{}`: {err}",
                self.tls_host
            ))
        })?;
        let connection = ClientConnection::new(Arc::new(config), server_name)
            .map_err(|err| NetError::Nostr(format!("Blossom TLS client init failed: {err}")))?;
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
    ) -> NetResult<(BufReader<S>, String)> {
        stream
            .write_all(request_head.as_bytes())
            .and_then(|()| stream.write_all(body))
            .and_then(|()| stream.flush())
            .map_err(|err| self.io_error(operation, &err))?;

        let mut reader = BufReader::new(stream);
        let mut status = String::new();
        reader
            .read_line(&mut status)
            .map_err(|err| self.io_error(&format!("{operation} status read"), &err))?;
        Ok((reader, status))
    }
}

impl BlossomTransport for HttpBlossomTransport {
    fn put_blob(&self, sha256: &str, data: &[u8], mime_type: &str) -> NetResult<BlobDescriptor> {
        let stream = self.open_stream()?;
        let header = format!(
            "PUT /upload HTTP/1.1\r\nHost: {}\r\nContent-Type: {mime_type}\r\nX-SHA-256: {sha256}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.host_header,
            data.len()
        );
        let (_reader, status) = self.exchange(stream, &header, data, "PUT")?;
        if !status.contains(" 200 ") && !status.contains(" 201 ") {
            return Err(NetError::Nostr(format!(
                "Blossom PUT returned error status: {}",
                status.trim()
            )));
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

    fn get_blob(&self, sha256: &str) -> NetResult<Vec<u8>> {
        let stream = self.open_stream()?;
        let request = format!(
            "GET /{sha256} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            self.host_header
        );
        let (mut reader, status) = self.exchange(stream, &request, &[], "GET")?;
        if !status.contains(" 200 ") {
            return Err(NetError::Nostr(format!(
                "Blossom GET /{sha256} returned status: {}",
                status.trim()
            )));
        }

        // Skip HTTP response headers until blank line.
        loop {
            let mut line = String::new();
            let n = reader
                .read_line(&mut line)
                .map_err(|err| self.io_error("GET header read", &err))?;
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
                Err(err) => return Err(self.io_error("GET body read", &err)),
            }
        }
        Ok(body)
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
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};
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
        shutdown: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    }

    impl MockHttpsBlossomServer {
        fn start() -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let addr = listener.local_addr().unwrap();
            let config = Arc::new(test_server_config());
            let blobs = Arc::new(Mutex::new(HashMap::new()));
            let shutdown = Arc::new(AtomicBool::new(false));
            let thread_blobs = Arc::clone(&blobs);
            let thread_shutdown = Arc::clone(&shutdown);
            let handle = thread::spawn(move || {
                while !thread_shutdown.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((tcp, _)) => {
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
                shutdown,
                handle: Some(handle),
            }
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
}
