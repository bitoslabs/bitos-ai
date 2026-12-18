//! Blossom (BUD-01) content-addressed blob storage for weights, LoRA adapters, and shards (T-09.5).
//!
//! Enforces `ADR-004`: large binary payloads (`.safetensors`, LoRA weights, dataset shards)
//! are stored out-of-band on Blossom servers and referenced inside Nostr events strictly by
//! their SHA-256 content hash, with mandatory SHA-256 verification on download.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{self, BufRead, BufReader, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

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

/// Lightweight HTTP/1.1 BUD-01 Blossom client (`GET /<sha256>` & `PUT /upload`).
#[derive(Debug, Clone)]
pub struct HttpBlossomTransport {
    host_port: String,
    base_url: String,
}

impl HttpBlossomTransport {
    /// Create an HTTP BUD-01 transport pointing to `http://host:port`.
    pub fn new(base_url: impl Into<String>) -> NetResult<Self> {
        let base_url = base_url.into();
        let trimmed = base_url.trim();
        if trimmed.starts_with("https://") {
            return Err(NetError::Nostr(
                "HttpBlossomTransport requires an `http://` endpoint or local TLS proxy".into(),
            ));
        }
        let without_scheme = trimmed.strip_prefix("http://").unwrap_or(trimmed);
        let host_port = without_scheme.split('/').next().unwrap_or("").to_owned();
        if host_port.is_empty() {
            return Err(NetError::Nostr(format!(
                "invalid Blossom server URL `{base_url}`"
            )));
        }
        Ok(Self {
            host_port,
            base_url: trimmed.trim_end_matches('/').to_owned(),
        })
    }
}

impl BlossomTransport for HttpBlossomTransport {
    fn put_blob(&self, sha256: &str, data: &[u8], mime_type: &str) -> NetResult<BlobDescriptor> {
        let mut stream = TcpStream::connect(&self.host_port).map_err(|err| {
            NetError::Nostr(format!(
                "failed to connect to Blossom server {}: {err}",
                self.host_port
            ))
        })?;
        let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
        let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));

        let header = format!(
            "PUT /upload HTTP/1.1\r\nHost: {}\r\nContent-Type: {mime_type}\r\nX-SHA-256: {sha256}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.host_port,
            data.len()
        );
        stream
            .write_all(header.as_bytes())
            .and_then(|()| stream.write_all(data))
            .and_then(|()| stream.flush())
            .map_err(|err| NetError::Nostr(format!("Blossom PUT failed: {err}")))?;

        let mut reader = BufReader::new(stream);
        let mut status = String::new();
        reader
            .read_line(&mut status)
            .map_err(|err| NetError::Nostr(format!("Blossom PUT status read failed: {err}")))?;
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
        let mut stream = TcpStream::connect(&self.host_port).map_err(|err| {
            NetError::Nostr(format!(
                "failed to connect to Blossom server {}: {err}",
                self.host_port
            ))
        })?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));

        let req = format!(
            "GET /{sha256} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            self.host_port
        );
        stream
            .write_all(req.as_bytes())
            .and_then(|()| stream.flush())
            .map_err(|err| NetError::Nostr(format!("Blossom GET failed: {err}")))?;

        let mut reader = BufReader::new(stream);
        let mut status = String::new();
        reader
            .read_line(&mut status)
            .map_err(|err| NetError::Nostr(format!("Blossom GET status read failed: {err}")))?;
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
                .map_err(|err| NetError::Nostr(format!("Blossom header read failed: {err}")))?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
        }

        let mut body = Vec::new();
        io::Read::read_to_end(&mut reader, &mut body)
            .map_err(|err| NetError::Nostr(format!("Blossom body read failed: {err}")))?;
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
