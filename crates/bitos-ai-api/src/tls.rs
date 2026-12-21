//! Native HTTPS/TLS serving for the OpenAI-compatible API gateway.
//!
//! Wraps a [`tokio::net::TcpListener`] with a `tokio-rustls` acceptor implementing
//! [`axum::serve::Listener`], so [`axum::serve`] can terminate TLS in-process with the
//! same router, middleware, and security policy as plain HTTP.

use std::fmt;
use std::future::Future;
use std::io;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::serve::Listener;
use tokio::net::{TcpListener, TcpStream};
use tokio::time::sleep;
use tokio_rustls::rustls::ServerConfig;
use tokio_rustls::rustls::crypto::CryptoProvider;
use tokio_rustls::rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use tokio_rustls::server::TlsStream;
use tokio_rustls::{TlsAcceptor, rustls};

use crate::error::{ApiError, ApiResult};
#[cfg(test)]
use crate::routes::build_router_with_security;
use crate::routes::{AppState, serve_listener_with_security_and_shutdown, shutdown_signal};
use crate::security::SecurityConfig;

/// DER certificate chain (leaf first) and PKCS#8 DER private key for native HTTPS serving.
///
/// Validation (non-empty chain/key, parseable DER, matching key/certificate) happens when
/// binding via [`TlsListener::bind`], [`serve_tls`], or [`serve_tls_with_security`].
#[derive(Clone, PartialEq, Eq)]
pub struct TlsConfig {
    /// DER-encoded certificate chain with the end-entity certificate first.
    pub cert_chain_der: Vec<Vec<u8>>,
    /// PKCS#8 DER-encoded private key.
    pub private_key_der: Vec<u8>,
}

impl TlsConfig {
    /// Construct a TLS configuration from DER-encoded certificates and a PKCS#8 DER key.
    ///
    /// The chain must be ordered leaf-first. Validation is deferred to bind time so invalid
    /// material produces a typed [`ApiError::Server`] error.
    #[must_use]
    pub fn from_der(cert_chain_der: Vec<Vec<u8>>, private_key_der: Vec<u8>) -> Self {
        Self {
            cert_chain_der,
            private_key_der,
        }
    }

    /// Validate the DER certificate chain and PKCS#8 key by building a rustls
    /// server configuration (without binding any socket).
    pub fn validate(&self) -> ApiResult<()> {
        build_server_config(self).map(|_| ())
    }
}

impl fmt::Debug for TlsConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let chain_len = self.cert_chain_der.len();
        f.debug_struct("TlsConfig")
            .field(
                "cert_chain_der",
                &format_args!("[{chain_len} DER certificate(s)]"),
            )
            .field("private_key_der", &"<redacted>")
            .finish()
    }
}

/// Build the ring-backed TLS crypto provider.
///
/// rustls 0.23.48 deprecates the ring default provider because it lacks
/// post-quantum key exchange; ring is the provider this crate is built against.
#[allow(deprecated)]
fn ring_crypto_provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

fn build_server_config(tls: &TlsConfig) -> ApiResult<ServerConfig> {
    if tls.cert_chain_der.is_empty() {
        return Err(ApiError::Server(
            "invalid TLS config: certificate chain must not be empty".into(),
        ));
    }
    if tls.cert_chain_der.iter().any(Vec::is_empty) {
        return Err(ApiError::Server(
            "invalid TLS config: certificate chain contains an empty certificate".into(),
        ));
    }
    if tls.private_key_der.is_empty() {
        return Err(ApiError::Server(
            "invalid TLS config: private key must not be empty".into(),
        ));
    }

    let cert_chain: Vec<CertificateDer<'static>> = tls
        .cert_chain_der
        .iter()
        .cloned()
        .map(CertificateDer::from)
        .collect();
    let private_key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(tls.private_key_der.clone()));

    ServerConfig::builder_with_provider(ring_crypto_provider())
        .with_safe_default_protocol_versions()
        .map_err(|err| ApiError::Server(format!("invalid TLS config: {err}")))?
        .with_no_client_auth()
        .with_single_cert(cert_chain, private_key)
        .map_err(|err| ApiError::Server(format!("invalid TLS config: {err}")))
}

/// TLS-wrapped listener implementing [`axum::serve::Listener`].
pub struct TlsListener {
    tcp: TcpListener,
    acceptor: TlsAcceptor,
}

impl TlsListener {
    /// Bind TCP + build a rustls TLS 1.2/1.3 acceptor (PKCS#8 DER key, DER chain).
    pub async fn bind(bind_addr: &str, tls: TlsConfig) -> ApiResult<Self> {
        let server_config = build_server_config(&tls)?;
        let tcp = TcpListener::bind(bind_addr)
            .await
            .map_err(|err| ApiError::Server(format!("failed to bind {bind_addr}: {err}")))?;
        let acceptor = TlsAcceptor::from(Arc::new(server_config));
        Ok(Self { tcp, acceptor })
    }

    /// Local bound address (supports port 0).
    pub fn local_addr(&self) -> ApiResult<SocketAddr> {
        self.tcp.local_addr().map_err(|err| {
            ApiError::Server(format!("failed to read TLS listener local address: {err}"))
        })
    }
}

impl Listener for TlsListener {
    type Io = TlsStream<TcpStream>;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            let Ok((stream, peer_addr)) = self.tcp.accept().await else {
                // Mirror axum's accept-error backoff to avoid busy-spinning.
                sleep(Duration::from_secs(1)).await;
                continue;
            };

            if let Ok(tls_stream) = self.acceptor.accept(stream).await {
                return (tls_stream, peer_addr);
            }
            // Drop failed handshakes (e.g. untrusted client) and keep accepting.
        }
    }

    fn local_addr(&self) -> io::Result<Self::Addr> {
        self.tcp.local_addr()
    }
}

/// Bind and serve HTTPS (TLS) with explicit security config and caller-provided
/// shutdown signal, reusing [`build_router_with_security`].
pub async fn serve_tls_with_security_and_shutdown<F>(
    bind_addr: &str,
    state: AppState,
    security: SecurityConfig,
    tls: TlsConfig,
    shutdown: F,
) -> ApiResult<()>
where
    F: Future<Output = ()> + Send + 'static,
{
    let listener = TlsListener::bind(bind_addr, tls).await?;
    serve_listener_with_security_and_shutdown(listener, state, security, shutdown)
        .await
        .map_err(|err| ApiError::Server(format!("HTTPS server exited with error: {err}")))
}

/// Bind and serve HTTPS (TLS) with explicit security config, reusing [`build_router_with_security`].
pub async fn serve_tls_with_security(
    bind_addr: &str,
    state: AppState,
    security: SecurityConfig,
    tls: TlsConfig,
) -> ApiResult<()> {
    serve_tls_with_security_and_shutdown(bind_addr, state, security, tls, shutdown_signal()).await
}

/// Bind and serve HTTPS (TLS) with default development security.
pub async fn serve_tls(bind_addr: &str, state: AppState, tls: TlsConfig) -> ApiResult<()> {
    serve_tls_with_security(bind_addr, state, SecurityConfig::default(), tls).await
}

#[cfg(all(test, feature = "http"))]
mod tests {
    use std::net::SocketAddr;
    use std::sync::Arc;
    use std::time::Duration;

    use bitos_ai_model::{ModelConfig, TransformerLM};
    use bitos_ai_tokenizer::{ByteLevelTokenizer, Tokenizer};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;
    use tokio_rustls::TlsConnector;
    use tokio_rustls::rustls::pki_types::ServerName;
    use tokio_rustls::rustls::{ClientConfig, RootCertStore};

    use super::*;
    use crate::service::{InferenceService, LocalInferenceService};

    const CA_CERT_DER: &[u8] = include_bytes!("../tests/fixtures/ca_cert.der");
    const SERVER_CERT_DER: &[u8] = include_bytes!("../tests/fixtures/server_cert.der");
    const SERVER_KEY_DER: &[u8] = include_bytes!("../tests/fixtures/server_key_pkcs8.der");

    fn test_tls_config() -> TlsConfig {
        TlsConfig::from_der(
            vec![SERVER_CERT_DER.to_vec(), CA_CERT_DER.to_vec()],
            SERVER_KEY_DER.to_vec(),
        )
    }

    fn test_state() -> AppState {
        let tok = Arc::new(ByteLevelTokenizer::new());
        let cfg = ModelConfig {
            vocab_size: tok.vocab_size(),
            d_model: 32,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        let model = Arc::new(TransformerLM::new(cfg, 42).unwrap());
        let svc: Arc<dyn InferenceService> =
            Arc::new(LocalInferenceService::new("bitos-tls-test", model, tok));
        AppState::new(svc)
    }

    fn client_config_with_roots(roots: RootCertStore) -> Arc<ClientConfig> {
        let config = ClientConfig::builder_with_provider(ring_crypto_provider())
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_root_certificates(roots)
            .with_no_client_auth();
        Arc::new(config)
    }

    fn trusted_client_config() -> Arc<ClientConfig> {
        let mut roots = RootCertStore::empty();
        roots
            .add(CertificateDer::from(CA_CERT_DER.to_vec()))
            .unwrap();
        client_config_with_roots(roots)
    }

    async fn spawn_server(
        security: SecurityConfig,
    ) -> (SocketAddr, tokio::task::JoinHandle<std::io::Result<()>>) {
        let listener = TlsListener::bind("127.0.0.1:0", test_tls_config())
            .await
            .unwrap();
        let addr = listener.local_addr().unwrap();
        let router = build_router_with_security(test_state(), security);
        let handle = tokio::spawn(async move { axum::serve(listener, router).await });
        (addr, handle)
    }

    async fn https_request(
        addr: SocketAddr,
        config: Arc<ClientConfig>,
        raw_request: &str,
    ) -> (String, String) {
        let connector = TlsConnector::from(config);
        let exchange = async {
            let tcp = TcpStream::connect(addr).await.unwrap();
            let server_name = ServerName::try_from("localhost").unwrap();
            let mut tls = connector.connect(server_name, tcp).await.unwrap();
            tls.write_all(raw_request.as_bytes()).await.unwrap();
            tls.flush().await.unwrap();
            let mut response = Vec::new();
            tls.read_to_end(&mut response).await.unwrap();
            String::from_utf8(response).unwrap()
        };
        let raw = tokio::time::timeout(Duration::from_secs(10), exchange)
            .await
            .expect("HTTPS request timed out");
        let (head, body) = raw.split_once("\r\n\r\n").unwrap_or((raw.as_str(), ""));
        let status_line = head.lines().next().unwrap_or("").to_owned();
        (status_line, body.to_owned())
    }

    #[tokio::test]
    async fn serves_health_models_and_chat_over_tls() {
        let (addr, server) = spawn_server(SecurityConfig::default()).await;
        let client = trusted_client_config();

        let (status, body) = https_request(
            addr,
            Arc::clone(&client),
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert_eq!(status, "HTTP/1.1 200 OK");
        assert!(
            body.contains("\"status\":\"ok\""),
            "unexpected health body: {body}"
        );
        assert!(body.contains("\"service\":\"bitos-ai\""));

        let (status, body) = https_request(
            addr,
            Arc::clone(&client),
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert_eq!(status, "HTTP/1.1 200 OK");
        assert!(
            body.contains("bitos-tls-test"),
            "unexpected models body: {body}"
        );

        let chat_body =
            r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":2,"temperature":0.0}"#;
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            chat_body.len(),
            chat_body
        );
        let (status, body) = https_request(addr, client, &request).await;
        assert_eq!(status, "HTTP/1.1 200 OK");
        assert!(body.contains("\"object\":\"chat.completion\""));

        server.abort();
    }

    #[tokio::test]
    async fn security_middleware_applies_over_tls() {
        let security = SecurityConfig {
            bearer_api_keys: vec!["secret-key".to_owned()],
            enable_nip98_auth: false,
            rate_limit_rpm: Some(10),
            request_timeout_secs: 30,
            ..SecurityConfig::default()
        };
        let (addr, server) = spawn_server(security).await;
        let client = trusted_client_config();

        // /health remains accessible without auth.
        let (status, _) = https_request(
            addr,
            Arc::clone(&client),
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert_eq!(status, "HTTP/1.1 200 OK");

        // Missing Authorization -> 401.
        let (status, body) = https_request(
            addr,
            Arc::clone(&client),
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert_eq!(status, "HTTP/1.1 401 Unauthorized");
        assert!(body.contains("authentication_error"));

        // Wrong Bearer key -> 401.
        let (status, _) = https_request(
            addr,
            Arc::clone(&client),
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer wrong-key\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert_eq!(status, "HTTP/1.1 401 Unauthorized");

        // Valid Bearer key -> 200.
        let (status, body) = https_request(
            addr,
            client,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-key\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert_eq!(status, "HTTP/1.1 200 OK");
        assert!(
            body.contains("bitos-tls-test"),
            "unexpected models body: {body}"
        );

        server.abort();
    }

    #[tokio::test]
    async fn rejects_invalid_tls_config_and_bind_errors() {
        let valid = test_tls_config();

        let result = TlsListener::bind("not-a-socket", valid.clone()).await;
        assert!(matches!(result, Err(ApiError::Server(_))));

        let empty_chain = TlsConfig::from_der(Vec::new(), SERVER_KEY_DER.to_vec());
        let result = TlsListener::bind("127.0.0.1:0", empty_chain).await;
        assert!(matches!(result, Err(ApiError::Server(_))));

        let empty_key = TlsConfig::from_der(vec![SERVER_CERT_DER.to_vec()], Vec::new());
        let result = TlsListener::bind("127.0.0.1:0", empty_key).await;
        assert!(matches!(result, Err(ApiError::Server(_))));

        let malformed_cert = TlsConfig::from_der(vec![vec![0_u8; 64]], SERVER_KEY_DER.to_vec());
        let result = TlsListener::bind("127.0.0.1:0", malformed_cert).await;
        assert!(matches!(result, Err(ApiError::Server(_))));

        let malformed_key = TlsConfig::from_der(vec![SERVER_CERT_DER.to_vec()], vec![0_u8; 32]);
        let result = TlsListener::bind("127.0.0.1:0", malformed_key).await;
        assert!(matches!(result, Err(ApiError::Server(_))));

        let result =
            serve_tls_with_security("not-valid", test_state(), SecurityConfig::default(), valid)
                .await;
        assert!(matches!(result, Err(ApiError::Server(_))));
    }

    #[test]
    fn tls_config_debug_redacts_private_key() {
        let sentinel_key = vec![0xDE_u8, 0xAD, 0xBE, 0xEF, 0x42];
        let config = TlsConfig::from_der(vec![vec![1, 2, 3]], sentinel_key);
        let rendered = format!("{config:?}");
        assert!(rendered.contains("redacted"), "debug output: {rendered}");
        assert!(
            !rendered.contains("222") && !rendered.contains("dead"),
            "debug output leaked private key bytes: {rendered}"
        );
    }

    #[tokio::test]
    async fn untrusted_client_fails_tls_handshake_without_hanging() {
        let (addr, server) = spawn_server(SecurityConfig::default()).await;
        let untrusted = client_config_with_roots(RootCertStore::empty());
        let connector = TlsConnector::from(untrusted);

        let attempt = async {
            let tcp = TcpStream::connect(addr).await.unwrap();
            let server_name = ServerName::try_from("localhost").unwrap();
            connector.connect(server_name, tcp).await
        };
        let outcome = tokio::time::timeout(Duration::from_secs(10), attempt)
            .await
            .expect("TLS handshake attempt timed out");
        assert!(
            outcome.is_err(),
            "untrusted client should reject server certificate"
        );

        // The listener keeps serving trusted clients after discarding the failed handshake.
        let (status, body) = https_request(
            addr,
            trusted_client_config(),
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert_eq!(status, "HTTP/1.1 200 OK");
        assert!(body.contains("\"status\":\"ok\""));

        server.abort();
    }
}
