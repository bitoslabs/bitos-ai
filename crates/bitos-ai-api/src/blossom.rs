//! Self-hosted BUD-01 content-addressed Blossom blob server (T-09.5).
//!
//! Stores blobs on the local filesystem keyed by their lowercase SHA-256 digest
//! and exposes the BUD-01 HTTP surface used by [`crate::routes`] peers:
//!
//! - `PUT /upload` (`Content-Type`, optional `X-SHA-256`) → JSON descriptor
//! - `GET /{sha256}` → raw blob bytes
//! - `HEAD /{sha256}` → blob size / metadata without a body
//! - `DELETE /{sha256}` → JSON deletion acknowledgement
//!
//! Uploads are bounded by `max_upload_bytes` and written atomically via a
//! temporary file + `rename` inside the data directory. `read_only` rejects
//! mutations while still serving existing blobs. This module intentionally has
//! no auth layer: expose it on localhost/LAN or behind a reverse proxy, and
//! place it only on trusted networks (BUD-01 auth/BUD-04 media are out of scope).

use std::io::{self, Write as _};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, put};
use bitos_ai_net::nostr::blossom::sha256_hex;
use serde::{Deserialize, Serialize};

use crate::error::{ApiError, ApiResult};
use crate::tls::{TlsConfig, TlsListener};

const HASH_HEADER: &str = "x-sha-256";
const DEFAULT_MIME_TYPE: &str = "application/octet-stream";

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

/// Filesystem-backed content-addressed Blossom (BUD-01) server configuration.
#[derive(Debug, Clone)]
pub struct BlossomServerConfig {
    /// Address to bind, e.g. `127.0.0.1:9095`.
    pub bind_addr: String,
    /// Directory where blobs are stored (created if missing).
    pub data_dir: PathBuf,
    /// Maximum accepted upload size in bytes (must be `> 0`).
    pub max_upload_bytes: usize,
    /// Reject uploads and deletes while still serving existing blobs.
    pub read_only: bool,
}

/// JSON descriptor returned by `PUT /upload`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlobUploadResponse {
    /// Relative blob URL (`/{sha256}`).
    pub url: String,
    /// Lowercase hex SHA-256 digest of the uploaded content.
    pub sha256: String,
    /// Blob size in bytes.
    pub size: u64,
    /// Upload timestamp in Unix seconds.
    pub uploaded: u64,
    /// MIME type supplied via `Content-Type` (defaults to `application/octet-stream`).
    #[serde(rename = "type")]
    pub mime_type: String,
}

/// JSON acknowledgement returned by `DELETE /{sha256}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlobDeleteResponse {
    /// Always `true` for successful deletes.
    pub deleted: bool,
    /// Lowercase hex SHA-256 digest of the deleted blob.
    pub sha256: String,
}

/// Content-addressed blob store rooted at a directory (atomic temp-file writes).
#[derive(Debug, Clone)]
pub struct BlossomStore {
    root: PathBuf,
    max_upload_bytes: usize,
    read_only: bool,
}

impl BlossomStore {
    /// Create/validate the store root directory.
    ///
    /// Returns [`ApiError::Server`] when `max_upload_bytes` is zero, the data
    /// directory is empty, or the directory cannot be created.
    pub fn new(
        data_dir: impl Into<PathBuf>,
        max_upload_bytes: usize,
        read_only: bool,
    ) -> ApiResult<Self> {
        let root = data_dir.into();
        if root.as_os_str().is_empty() {
            return Err(ApiError::Server(
                "Blossom data directory must not be empty".into(),
            ));
        }
        if max_upload_bytes == 0 {
            return Err(ApiError::Server(
                "Blossom max_upload_bytes must be > 0".into(),
            ));
        }
        std::fs::create_dir_all(&root).map_err(|err| {
            ApiError::Server(format!(
                "failed to create Blossom data directory {}: {err}",
                root.display()
            ))
        })?;
        Ok(Self {
            root,
            max_upload_bytes,
            read_only,
        })
    }

    /// Build the Blossom Axum router (`PUT /upload`, `GET/HEAD/DELETE /{sha256}`)
    /// with a body limit of `max_upload_bytes`.
    pub fn router(self: Arc<Self>) -> Router {
        let limit = self.max_upload_bytes;
        Router::new()
            .route("/health", get(health_handler))
            .route("/upload", put(upload_blob_handler))
            .route(
                "/{sha256}",
                get(get_blob_handler)
                    .head(head_blob_handler)
                    .delete(delete_blob_handler),
            )
            .layer(DefaultBodyLimit::max(limit))
            .with_state(self)
    }

    /// Blocking helper: validate `sha` (already normalized) and build `<root>/<sha>`.
    fn blob_path(&self, sha: &str) -> PathBuf {
        self.root.join(sha)
    }

    /// Blocking helper: atomically write `data` to `<root>/<sha>`.
    ///
    /// Returns `true` when a new blob file was created, `false` when an
    /// identical content-addressed blob already existed.
    fn write_blob_blocking(&self, sha: &str, data: &[u8]) -> Result<bool, BlossomError> {
        if self.read_only {
            return Err(BlossomError::Forbidden(
                "Blossom server is read-only".into(),
            ));
        }
        let final_path = self.blob_path(sha);
        match std::fs::symlink_metadata(&final_path) {
            Ok(metadata) => {
                if metadata.file_type().is_file() {
                    return Ok(false);
                }
                return Err(BlossomError::Internal(
                    "blob path exists but is not a regular file".into(),
                ));
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(BlossomError::Internal(format!(
                    "failed to inspect blob path: {err}"
                )));
            }
        }

        let temp_path = self.temp_path();
        let write_result = (|| -> io::Result<()> {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp_path)?;
            file.write_all(data)?;
            file.sync_all()?;
            drop(file);
            std::fs::rename(&temp_path, &final_path)
        })();
        if let Err(err) = write_result {
            let _ = std::fs::remove_file(&temp_path);
            return Err(BlossomError::Internal(format!(
                "failed to write blob: {err}"
            )));
        }
        Ok(true)
    }

    /// Blocking helper: read a blob, returning `None` when absent.
    fn read_blob_blocking(&self, sha: &str) -> Result<Option<Vec<u8>>, BlossomError> {
        match std::fs::read(self.blob_path(sha)) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(BlossomError::Internal(format!(
                "failed to read blob: {err}"
            ))),
        }
    }

    /// Blocking helper: return the blob size, or `None` when absent.
    fn blob_size_blocking(&self, sha: &str) -> Result<Option<u64>, BlossomError> {
        match std::fs::metadata(self.blob_path(sha)) {
            Ok(metadata) if metadata.is_file() => Ok(Some(metadata.len())),
            Ok(_) => Ok(None),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(BlossomError::Internal(format!(
                "failed to inspect blob: {err}"
            ))),
        }
    }

    /// Blocking helper: delete a blob, returning whether it existed.
    fn delete_blob_blocking(&self, sha: &str) -> Result<bool, BlossomError> {
        if self.read_only {
            return Err(BlossomError::Forbidden(
                "Blossom server is read-only".into(),
            ));
        }
        match std::fs::remove_file(self.blob_path(sha)) {
            Ok(()) => Ok(true),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(err) => Err(BlossomError::Internal(format!(
                "failed to delete blob: {err}"
            ))),
        }
    }

    /// Unique hidden temp filename inside the store root.
    fn temp_path(&self) -> PathBuf {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        self.root
            .join(format!(".tmp-{}-{id}-{nanos}", std::process::id()))
    }
}

/// Run a standalone Blossom HTTP/HTTPS server on `config.bind_addr` until stopped.
pub async fn serve_blossom(config: BlossomServerConfig, tls: Option<TlsConfig>) -> ApiResult<()> {
    let store = Arc::new(BlossomStore::new(
        config.data_dir,
        config.max_upload_bytes,
        config.read_only,
    )?);
    let router = store.router();
    if let Some(tls) = tls {
        let listener = TlsListener::bind(&config.bind_addr, tls).await?;
        axum::serve(listener, router).await.map_err(|err| {
            ApiError::Server(format!("HTTPS Blossom server exited with error: {err}"))
        })
    } else {
        let listener = tokio::net::TcpListener::bind(&config.bind_addr)
            .await
            .map_err(|err| {
                ApiError::Server(format!("failed to bind {}: {err}", config.bind_addr))
            })?;
        axum::serve(listener, router).await.map_err(|err| {
            ApiError::Server(format!("HTTP Blossom server exited with error: {err}"))
        })
    }
}

/// Internal HTTP error type producing a consistent `{"error": "..."}` JSON body.
#[derive(Debug)]
enum BlossomError {
    BadRequest(String),
    Forbidden(String),
    NotFound(String),
    PayloadTooLarge(String),
    Internal(String),
}

impl IntoResponse for BlossomError {
    fn into_response(self) -> Response {
        let (status, message) = match self {
            Self::BadRequest(message) => (StatusCode::BAD_REQUEST, message),
            Self::Forbidden(message) => (StatusCode::FORBIDDEN, message),
            Self::NotFound(message) => (StatusCode::NOT_FOUND, message),
            Self::PayloadTooLarge(message) => (StatusCode::PAYLOAD_TOO_LARGE, message),
            Self::Internal(message) => (StatusCode::INTERNAL_SERVER_ERROR, message),
        };
        (status, Json(serde_json::json!({ "error": message }))).into_response()
    }
}

/// Offload small blocking filesystem operations to Tokio's blocking pool (Rule #7).
async fn blocking<T, F>(operation: F) -> Result<T, BlossomError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, BlossomError> + Send + 'static,
{
    tokio::task::spawn_blocking(operation)
        .await
        .map_err(|err| BlossomError::Internal(format!("Blossom storage task failed: {err}")))?
}

/// Validate a 64-character hex SHA-256 path parameter and normalize to lowercase.
fn normalize_sha(raw: &str) -> Result<String, BlossomError> {
    if raw.len() == 64 && raw.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        Ok(raw.to_ascii_lowercase())
    } else {
        Err(BlossomError::BadRequest(
            "sha256 must be exactly 64 hexadecimal characters".into(),
        ))
    }
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

/// Build the download/head headers shared by `GET` and `HEAD`.
fn blob_response_headers(sha: &str, content_length: u64) -> Result<HeaderMap, BlossomError> {
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(DEFAULT_MIME_TYPE),
    );
    headers.insert(
        header::CONTENT_LENGTH,
        HeaderValue::from_str(&content_length.to_string()).map_err(|err| {
            BlossomError::Internal(format!("failed to encode blob length header: {err}"))
        })?,
    );
    headers.insert(
        HeaderName::from_static(HASH_HEADER),
        HeaderValue::from_str(sha).map_err(|err| {
            BlossomError::Internal(format!("failed to encode blob hash header: {err}"))
        })?,
    );
    Ok(headers)
}

/// `GET /health` — lightweight liveness probe for container orchestrators.
async fn health_handler() -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "status": "ok",
        "service": "bitos-ai-blossom",
        "version": env!("CARGO_PKG_VERSION"),
    }))
}

async fn upload_blob_handler(
    State(store): State<Arc<BlossomStore>>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, BlossomError> {
    if store.read_only {
        return Err(BlossomError::Forbidden(
            "Blossom server is read-only".into(),
        ));
    }

    let data = to_bytes(body, store.max_upload_bytes).await.map_err(|_| {
        BlossomError::PayloadTooLarge(format!(
            "upload exceeds maximum size of {} bytes",
            store.max_upload_bytes
        ))
    })?;
    if data.len() > store.max_upload_bytes {
        return Err(BlossomError::PayloadTooLarge(format!(
            "upload exceeds maximum size of {} bytes",
            store.max_upload_bytes
        )));
    }

    let sha = sha256_hex(&data);
    if let Some(raw_declared) = headers.get(HASH_HEADER) {
        let declared = raw_declared.to_str().map_err(|_| {
            BlossomError::BadRequest("X-SHA-256 header must be valid ASCII hex".into())
        })?;
        if !declared.trim().eq_ignore_ascii_case(&sha) {
            return Err(BlossomError::BadRequest(
                "X-SHA-256 header does not match the uploaded content".into(),
            ));
        }
    }

    let mime_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(DEFAULT_MIME_TYPE)
        .to_owned();

    let store_for_write = Arc::clone(&store);
    let sha_for_write = sha.clone();
    let data_for_write = data.clone();
    let created =
        blocking(move || store_for_write.write_blob_blocking(&sha_for_write, &data_for_write))
            .await?;

    let status = if created {
        StatusCode::CREATED
    } else {
        StatusCode::OK
    };
    let descriptor = BlobUploadResponse {
        url: format!("/{sha}"),
        sha256: sha,
        size: data.len() as u64,
        uploaded: unix_timestamp(),
        mime_type,
    };
    Ok((status, Json(descriptor)).into_response())
}

async fn get_blob_handler(
    State(store): State<Arc<BlossomStore>>,
    Path(raw_sha): Path<String>,
) -> Result<Response, BlossomError> {
    let sha = normalize_sha(&raw_sha)?;
    let store_for_read = Arc::clone(&store);
    let sha_for_read = sha.clone();
    let bytes = blocking(move || store_for_read.read_blob_blocking(&sha_for_read)).await?;
    let Some(bytes) = bytes else {
        return Err(BlossomError::NotFound(format!("blob {sha} not found")));
    };

    let headers = blob_response_headers(&sha, bytes.len() as u64)?;
    let mut response = Response::new(Body::from(bytes));
    *response.status_mut() = StatusCode::OK;
    *response.headers_mut() = headers;
    Ok(response)
}

async fn head_blob_handler(
    State(store): State<Arc<BlossomStore>>,
    Path(raw_sha): Path<String>,
) -> Result<Response, BlossomError> {
    let sha = normalize_sha(&raw_sha)?;
    let store_for_read = Arc::clone(&store);
    let sha_for_read = sha.clone();
    let size = blocking(move || store_for_read.blob_size_blocking(&sha_for_read)).await?;
    let Some(size) = size else {
        return Err(BlossomError::NotFound(format!("blob {sha} not found")));
    };

    let headers = blob_response_headers(&sha, size)?;
    let mut response = Response::new(Body::empty());
    *response.status_mut() = StatusCode::OK;
    *response.headers_mut() = headers;
    Ok(response)
}

async fn delete_blob_handler(
    State(store): State<Arc<BlossomStore>>,
    Path(raw_sha): Path<String>,
) -> Result<Response, BlossomError> {
    if store.read_only {
        return Err(BlossomError::Forbidden(
            "Blossom server is read-only".into(),
        ));
    }
    let sha = normalize_sha(&raw_sha)?;
    let store_for_delete = Arc::clone(&store);
    let sha_for_delete = sha.clone();
    let existed = blocking(move || store_for_delete.delete_blob_blocking(&sha_for_delete)).await?;
    if !existed {
        return Err(BlossomError::NotFound(format!("blob {sha} not found")));
    }
    Ok((
        StatusCode::OK,
        Json(BlobDeleteResponse {
            deleted: true,
            sha256: sha,
        }),
    )
        .into_response())
}

#[cfg(all(test, feature = "http"))]
mod tests {
    use std::net::SocketAddr;
    use std::path::{Path as FsPath, PathBuf};
    use std::time::Duration;

    use axum::http::{Request, StatusCode};
    use http_body_util::BodyExt;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;
    use tokio_rustls::TlsConnector;
    use tokio_rustls::rustls::pki_types::{CertificateDer, ServerName};
    use tokio_rustls::rustls::{ClientConfig, RootCertStore};
    use tower::ServiceExt;

    use super::*;

    const CA_CERT_DER: &[u8] = include_bytes!("../tests/fixtures/ca_cert.der");
    const SERVER_CERT_DER: &[u8] = include_bytes!("../tests/fixtures/server_cert.der");
    const SERVER_KEY_DER: &[u8] = include_bytes!("../tests/fixtures/server_key_pkcs8.der");

    static NEXT_TEMP_DIR: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            let id = NEXT_TEMP_DIR.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |duration| duration.as_nanos());
            let path = std::env::temp_dir().join(format!(
                "bitos-ai-blossom-{tag}-{}-{id}-{nanos}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn path(&self) -> &FsPath {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    async fn collect(response: Response) -> (StatusCode, HeaderMap, Vec<u8>) {
        let status = response.status();
        let headers = response.headers().clone();
        let bytes = response
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec();
        (status, headers, bytes)
    }

    async fn put_blob(
        app: &Router,
        payload: &[u8],
        content_type: Option<&str>,
        declared_sha: Option<&str>,
    ) -> (StatusCode, HeaderMap, Vec<u8>) {
        let mut builder = Request::put("/upload");
        if let Some(mime) = content_type {
            builder = builder.header("content-type", mime);
        }
        if let Some(sha) = declared_sha {
            builder = builder.header("x-sha-256", sha);
        }
        let response = app
            .clone()
            .oneshot(builder.body(Body::from(payload.to_vec())).unwrap())
            .await
            .unwrap();
        collect(response).await
    }

    async fn get_request(app: &Router, path: &str) -> (StatusCode, HeaderMap, Vec<u8>) {
        let response = app
            .clone()
            .oneshot(Request::get(path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        collect(response).await
    }

    async fn head_request(app: &Router, path: &str) -> (StatusCode, HeaderMap, Vec<u8>) {
        let response = app
            .clone()
            .oneshot(Request::head(path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        collect(response).await
    }

    async fn delete_request(app: &Router, path: &str) -> (StatusCode, HeaderMap, Vec<u8>) {
        let response = app
            .clone()
            .oneshot(Request::delete(path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        collect(response).await
    }

    #[tokio::test]
    async fn upload_get_head_delete_roundtrip_and_idempotency() {
        let dir = TempDir::new("roundtrip");
        let store = Arc::new(BlossomStore::new(dir.path(), 1024, false).unwrap());
        let app = store.router();
        let payload = "hello blossom ສະບາຍດີ".as_bytes();
        let sha = sha256_hex(payload);

        let (status, _, body) = put_blob(&app, payload, Some("text/plain"), Some(&sha)).await;
        assert_eq!(status, StatusCode::CREATED);
        let descriptor: BlobUploadResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(descriptor.url, format!("/{sha}"));
        assert_eq!(descriptor.sha256, sha);
        assert_eq!(descriptor.size, payload.len() as u64);
        assert_eq!(descriptor.mime_type, "text/plain");
        assert!(descriptor.uploaded > 0);
        assert_eq!(std::fs::read(dir.path().join(&sha)).unwrap(), payload);

        // Duplicate content-addressed upload is idempotent (200 OK).
        let (status, _, body) = put_blob(&app, payload, Some("text/plain"), Some(&sha)).await;
        assert_eq!(status, StatusCode::OK);
        let duplicate: BlobUploadResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(duplicate.sha256, sha);

        // GET raw bytes plus BUD-01 headers (uppercase hash normalizes).
        let (status, headers, body) = get_request(&app, &format!("/{}", sha.to_uppercase())).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, payload);
        assert_eq!(
            headers.get(header::CONTENT_TYPE).unwrap(),
            "application/octet-stream"
        );
        assert_eq!(headers.get(HASH_HEADER).unwrap().to_str().unwrap(), sha);
        assert_eq!(
            headers
                .get(header::CONTENT_LENGTH)
                .unwrap()
                .to_str()
                .unwrap(),
            payload.len().to_string()
        );

        // HEAD returns metadata with an empty body.
        let (status, headers, body) = head_request(&app, &format!("/{sha}")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, Vec::<u8>::new());
        assert_eq!(
            headers.get(header::CONTENT_TYPE).unwrap(),
            "application/octet-stream"
        );
        assert_eq!(
            headers
                .get(header::CONTENT_LENGTH)
                .unwrap()
                .to_str()
                .unwrap(),
            payload.len().to_string()
        );
        assert_eq!(headers.get(HASH_HEADER).unwrap().to_str().unwrap(), sha);

        // DELETE removes the blob and acknowledges with JSON.
        let (status, _, body) = delete_request(&app, &format!("/{sha}")).await;
        assert_eq!(status, StatusCode::OK);
        let deleted: BlobDeleteResponse = serde_json::from_slice(&body).unwrap();
        assert!(deleted.deleted);
        assert_eq!(deleted.sha256, sha);
        assert!(!dir.path().join(&sha).exists());

        let (status, _, _) = get_request(&app, &format!("/{sha}")).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _, _) = head_request(&app, &format!("/{sha}")).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _, _) = delete_request(&app, &format!("/{sha}")).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn upload_without_hash_header_allows_empty_blob_and_default_mime() {
        let dir = TempDir::new("empty");
        let store = Arc::new(BlossomStore::new(dir.path(), 1024, false).unwrap());
        let app = store.router();
        let empty_sha = sha256_hex(b"");

        let (status, _, body) = put_blob(&app, b"", None, None).await;
        assert_eq!(status, StatusCode::CREATED);
        let descriptor: BlobUploadResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(descriptor.sha256, empty_sha);
        assert_eq!(descriptor.size, 0);
        assert_eq!(descriptor.mime_type, "application/octet-stream");

        let (status, headers, body) = get_request(&app, &format!("/{empty_sha}")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, Vec::<u8>::new());
        assert_eq!(
            headers
                .get(header::CONTENT_LENGTH)
                .unwrap()
                .to_str()
                .unwrap(),
            "0"
        );
    }

    #[tokio::test]
    async fn invalid_hash_mismatch_and_missing_blob_errors_are_json() {
        let dir = TempDir::new("errors");
        let store = Arc::new(BlossomStore::new(dir.path(), 1024, false).unwrap());
        let app = store.router();
        let payload = b"integrity-check";
        let sha = sha256_hex(payload);

        // X-SHA-256 mismatch -> 400 and nothing stored.
        let (status, _, body) = put_blob(&app, payload, None, Some(&"0".repeat(64))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let err: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(err["error"].is_string());
        assert!(!dir.path().join(&sha).exists());

        // Invalid path hash -> 400 for GET/HEAD/DELETE. HEAD responses have no body.
        let invalid_results = [
            get_request(&app, "/not-a-sha").await,
            head_request(&app, "/not-a-sha").await,
            delete_request(&app, "/not-a-sha").await,
        ];
        for (index, (status, _, body)) in invalid_results.into_iter().enumerate() {
            assert_eq!(status, StatusCode::BAD_REQUEST);
            if index == 1 {
                assert_eq!(body, Vec::<u8>::new());
            } else {
                let err: serde_json::Value = serde_json::from_slice(&body).unwrap();
                assert!(err["error"].is_string());
            }
        }

        // Valid but missing hash -> 404 (JSON for GET/DELETE, empty for HEAD).
        let missing = "a".repeat(64);
        let missing_results = [
            get_request(&app, &format!("/{missing}")).await,
            head_request(&app, &format!("/{missing}")).await,
            delete_request(&app, &format!("/{missing}")).await,
        ];
        for (index, (status, _, body)) in missing_results.into_iter().enumerate() {
            assert_eq!(status, StatusCode::NOT_FOUND);
            if index == 1 {
                assert_eq!(body, Vec::<u8>::new());
            } else {
                let err: serde_json::Value = serde_json::from_slice(&body).unwrap();
                assert!(err["error"].is_string());
            }
        }
    }

    #[tokio::test]
    async fn enforces_upload_size_limit_and_read_only_mode() {
        let dir = TempDir::new("limits");
        let store = Arc::new(BlossomStore::new(dir.path(), 8, false).unwrap());
        let app = store.router();

        let (status, _, _) = put_blob(&app, b"12345678", None, None).await;
        assert_eq!(status, StatusCode::CREATED);

        let (status, _, body) = put_blob(&app, b"123456789", None, None).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        let err: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(err["error"].is_string());
        let oversized_sha = sha256_hex(b"123456789");
        assert!(!dir.path().join(&oversized_sha).exists());

        let existing_sha = sha256_hex(b"12345678");
        let read_only = Arc::new(BlossomStore::new(dir.path(), 8, true).unwrap());
        let ro_app = read_only.router();

        // Read-only servers still serve existing blobs.
        let (status, _, body) = get_request(&ro_app, &format!("/{existing_sha}")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, b"12345678");

        let (status, _, body) = put_blob(&ro_app, b"new-blob", None, None).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        let err: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(err["error"].is_string());

        let (status, _, body) = delete_request(&ro_app, &format!("/{existing_sha}")).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        let err: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(err["error"].is_string());
        assert!(dir.path().join(&existing_sha).exists());
    }

    #[tokio::test]
    async fn store_new_validates_config_and_serve_blossom_reports_bind_errors() {
        let dir = TempDir::new("config");
        let nested = dir.path().join("nested/blobs");
        let store = BlossomStore::new(&nested, 64, false).unwrap();
        assert!(nested.is_dir());
        assert_eq!(store.max_upload_bytes, 64);

        let zero = BlossomStore::new(dir.path(), 0, false).unwrap_err();
        assert!(matches!(zero, ApiError::Server(_)));
        let empty = BlossomStore::new(PathBuf::new(), 64, false).unwrap_err();
        assert!(matches!(empty, ApiError::Server(_)));

        let file_path = dir.path().join("not-a-dir");
        std::fs::write(&file_path, b"file").unwrap();
        let not_dir = BlossomStore::new(&file_path, 64, false).unwrap_err();
        assert!(matches!(not_dir, ApiError::Server(_)));

        let result = serve_blossom(
            BlossomServerConfig {
                bind_addr: "not-a-socket-address".into(),
                data_dir: dir.path().to_path_buf(),
                max_upload_bytes: 64,
                read_only: false,
            },
            None,
        )
        .await;
        assert!(matches!(result, Err(ApiError::Server(_))));

        // Invalid TLS material fails validation before serving.
        let invalid_tls = TlsConfig::from_der(Vec::new(), Vec::new());
        let result = serve_blossom(
            BlossomServerConfig {
                bind_addr: "127.0.0.1:0".into(),
                data_dir: dir.path().to_path_buf(),
                max_upload_bytes: 64,
                read_only: false,
            },
            Some(invalid_tls),
        )
        .await;
        assert!(matches!(result, Err(ApiError::Server(_))));
    }

    fn test_tls_config() -> TlsConfig {
        TlsConfig::from_der(
            vec![SERVER_CERT_DER.to_vec(), CA_CERT_DER.to_vec()],
            SERVER_KEY_DER.to_vec(),
        )
    }

    #[allow(deprecated)]
    fn test_client_config() -> Arc<ClientConfig> {
        let mut roots = RootCertStore::empty();
        roots
            .add(CertificateDer::from(CA_CERT_DER.to_vec()))
            .unwrap();
        let provider = Arc::new(tokio_rustls::rustls::crypto::ring::default_provider());
        Arc::new(
            ClientConfig::builder_with_provider(provider)
                .with_safe_default_protocol_versions()
                .unwrap()
                .with_root_certificates(roots)
                .with_no_client_auth(),
        )
    }

    async fn https_exchange(
        addr: SocketAddr,
        config: Arc<ClientConfig>,
        request: &[u8],
    ) -> (String, Vec<u8>) {
        let connector = TlsConnector::from(config);
        let exchange = async {
            let tcp = TcpStream::connect(addr).await.unwrap();
            let server_name = ServerName::try_from("localhost").unwrap();
            let mut tls = connector.connect(server_name, tcp).await.unwrap();
            tls.write_all(request).await.unwrap();
            tls.flush().await.unwrap();
            let mut response = Vec::new();
            tls.read_to_end(&mut response).await.unwrap();
            let split = response
                .windows(4)
                .position(|window| window == b"\r\n\r\n")
                .map_or(response.len(), |index| index + 4);
            let head = String::from_utf8_lossy(&response[..split]);
            let status = head.lines().next().unwrap_or("").to_owned();
            (status, response[split..].to_vec())
        };
        tokio::time::timeout(Duration::from_secs(10), exchange)
            .await
            .expect("HTTPS Blossom request timed out")
    }

    #[tokio::test]
    async fn serves_bud01_blobs_over_tls() {
        let dir = TempDir::new("tls");
        let store = Arc::new(BlossomStore::new(dir.path(), 1024, false).unwrap());
        let router = store.router();
        let listener = TlsListener::bind("127.0.0.1:0", test_tls_config())
            .await
            .unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, router).await });
        let client = test_client_config();

        let payload = b"tls blossom weights";
        let sha = sha256_hex(payload);
        let mut put_request = format!(
            "PUT /upload HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            payload.len()
        )
        .into_bytes();
        put_request.extend_from_slice(payload);
        let (status, body) = https_exchange(addr, Arc::clone(&client), &put_request).await;
        assert!(status.contains(" 201 "), "unexpected status: {status}");
        let descriptor: BlobUploadResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(descriptor.sha256, sha);

        let get_request =
            format!("GET /{sha} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        let (status, body) =
            https_exchange(addr, Arc::clone(&client), get_request.as_bytes()).await;
        assert!(status.contains(" 200 "), "unexpected status: {status}");
        assert_eq!(body, payload);

        server.abort();
    }
}
