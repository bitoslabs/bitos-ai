//! Real QUIC P2P binary frame transport (T-10.3, `p2p-quic` feature).
//!
//! Each tensor frame is carried on its own bidirectional QUIC stream using a
//! fixed 16-byte envelope header (`magic || stream_id || payload_len`). TLS 1.3
//! with the `ring` crypto provider authenticates both peers against WebPKI
//! roots plus an optional set of configured DER root certificates.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::net::SocketAddr;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use quinn::rustls::RootCertStore;
use quinn::rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use quinn::{ClientConfig, Connection, Endpoint, RecvStream, ServerConfig};

use crate::error::{NetError, NetResult};
use crate::p2p::transport::{P2pTicket, P2pTransport};

const PROTOCOL_MAGIC: [u8; 4] = *b"BTQ1";
const HEADER_LEN: usize = 16;
const DEFAULT_MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;
const DEFAULT_RECV_TIMEOUT_MS: u64 = 15_000;
const DEFAULT_CONNECT_TIMEOUT_MS: u64 = 10_000;
/// Minimum timeout used for stream writes once a connection is established.
const MIN_IO_TIMEOUT_MS: u64 = 10_000;

/// Configuration for the QUIC P2P transport.
#[derive(Debug, Clone)]
pub struct QuicTransportConfig {
    /// UDP listen address (e.g. `"127.0.0.1:0"` or `"0.0.0.0:9001"`).
    pub bind_addr: String,
    /// Expected TLS server name (SNI) for peer certificates (e.g. `"localhost"`).
    pub server_name: String,
    /// DER-encoded certificate chain for this node's server identity (leaf first).
    pub cert_chain_der: Vec<Vec<u8>>,
    /// DER-encoded PKCS#8 private key for this node's certificate.
    pub private_key_der: Vec<u8>,
    /// Extra DER-encoded root certificates trusted for peer verification (plus WebPKI roots).
    pub root_certs_der: Vec<Vec<u8>>,
    /// Maximum accepted single frame payload size in bytes.
    pub max_frame_bytes: usize,
    /// Timeout for blocking `recv_frame` calls in milliseconds.
    pub recv_timeout_ms: u64,
    /// Timeout for QUIC connect/handshake in milliseconds.
    pub connect_timeout_ms: u64,
}

impl Default for QuicTransportConfig {
    fn default() -> Self {
        Self {
            bind_addr: "0.0.0.0:0".to_owned(),
            server_name: "localhost".to_owned(),
            cert_chain_der: Vec::new(),
            private_key_der: Vec::new(),
            root_certs_der: Vec::new(),
            max_frame_bytes: DEFAULT_MAX_FRAME_BYTES,
            recv_timeout_ms: DEFAULT_RECV_TIMEOUT_MS,
            connect_timeout_ms: DEFAULT_CONNECT_TIMEOUT_MS,
        }
    }
}

#[derive(Debug, Clone)]
struct PeerEndpoint {
    addr: SocketAddr,
    server_name: String,
}

type FrameQueues = HashMap<(String, u64), VecDeque<Vec<u8>>>;

/// Shared inbound frame queues keyed by `(local_id, stream_id)`.
struct PendingFrames {
    queues: Mutex<FrameQueues>,
    ready: Condvar,
}

impl PendingFrames {
    fn new() -> Self {
        Self {
            queues: Mutex::new(HashMap::new()),
            ready: Condvar::new(),
        }
    }

    fn push(&self, local_id: String, stream_id: u64, payload: Vec<u8>) {
        if let Ok(mut queues) = self.queues.lock() {
            queues
                .entry((local_id, stream_id))
                .or_default()
                .push_back(payload);
            self.ready.notify_all();
        }
    }

    fn recv_wait(
        &self,
        local_id: &str,
        stream_id: u64,
        timeout: Duration,
        timeout_ms: u64,
    ) -> NetResult<Vec<u8>> {
        let key = (local_id.to_owned(), stream_id);
        let deadline = Instant::now()
            .checked_add(timeout)
            .unwrap_or_else(Instant::now);
        let mut queues = self
            .queues
            .lock()
            .map_err(|_| NetError::P2p("QUIC inbound queue lock poisoned".into()))?;
        loop {
            if let Some(queue) = queues.get_mut(&key)
                && let Some(frame) = queue.pop_front()
            {
                if queue.is_empty() {
                    queues.remove(&key);
                }
                return Ok(frame);
            }

            let now = Instant::now();
            if now >= deadline {
                return Err(NetError::Timeout { timeout_ms });
            }
            let remaining = deadline.saturating_duration_since(now);
            let (guard, _) = self
                .ready
                .wait_timeout(queues, remaining)
                .map_err(|_| NetError::P2p("QUIC inbound queue lock poisoned".into()))?;
            queues = guard;
        }
    }
}

struct Inner {
    runtime: tokio::runtime::Runtime,
    endpoint: Endpoint,
    local_id: String,
    local_addr: SocketAddr,
    config: QuicTransportConfig,
    client_config: ClientConfig,
    peers: Mutex<HashMap<String, PeerEndpoint>>,
    connections: Mutex<HashMap<String, Connection>>,
    failed_peers: Mutex<HashSet<String>>,
    inbound: Arc<PendingFrames>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        self.endpoint.close(0u32.into(), b"transport shutdown");
    }
}

impl Inner {
    fn cached_connection(&self, peer_id: &str) -> NetResult<Option<Connection>> {
        let mut connections = self
            .connections
            .lock()
            .map_err(|_| NetError::P2p("QUIC connection cache lock poisoned".into()))?;
        match connections.get(peer_id) {
            Some(connection) if connection.close_reason().is_none() => Ok(Some(connection.clone())),
            Some(_) => {
                connections.remove(peer_id);
                Ok(None)
            }
            None => Ok(None),
        }
    }

    fn drop_cached_connection(&self, peer_id: &str, failed_id: usize) {
        if let Ok(mut connections) = self.connections.lock()
            && connections
                .get(peer_id)
                .is_some_and(|cached| cached.stable_id() == failed_id)
        {
            connections.remove(peer_id);
        }
    }

    async fn connect_peer(&self, peer_id: &str, peer: &PeerEndpoint) -> NetResult<Connection> {
        let connect_timeout_ms = self.config.connect_timeout_ms;
        let connecting = self
            .endpoint
            .connect_with(self.client_config.clone(), peer.addr, &peer.server_name)
            .map_err(|err| {
                NetError::P2p(format!(
                    "failed to start QUIC connection to peer `{peer_id}`: {err}"
                ))
            })?;
        let connection =
            tokio::time::timeout(Duration::from_millis(connect_timeout_ms), connecting)
                .await
                .map_err(|_| NetError::Timeout {
                    timeout_ms: connect_timeout_ms,
                })?
                .map_err(|err| {
                    NetError::P2p(format!(
                        "QUIC handshake with peer `{peer_id}` failed: {err}"
                    ))
                })?;
        let mut connections = self
            .connections
            .lock()
            .map_err(|_| NetError::P2p("QUIC connection cache lock poisoned".into()))?;
        connections.insert(peer_id.to_owned(), connection.clone());
        Ok(connection)
    }

    async fn send_envelope(
        &self,
        peer_id: &str,
        peer: &PeerEndpoint,
        stream_id: u64,
        frame: &[u8],
    ) -> NetResult<()> {
        let connection = match self.cached_connection(peer_id)? {
            Some(connection) => connection,
            None => self.connect_peer(peer_id, peer).await?,
        };
        let connection_id = connection.stable_id();
        let payload_len = u32::try_from(frame.len()).map_err(|_| {
            NetError::P2p("QUIC frame payload length exceeds u32 envelope limit".into())
        })?;
        let mut header = [0u8; HEADER_LEN];
        header[..4].copy_from_slice(&PROTOCOL_MAGIC);
        header[4..12].copy_from_slice(&stream_id.to_le_bytes());
        header[12..16].copy_from_slice(&payload_len.to_le_bytes());

        let io_timeout_ms = self.config.connect_timeout_ms.max(MIN_IO_TIMEOUT_MS);
        let io_timeout = Duration::from_millis(io_timeout_ms);
        let write_result = tokio::time::timeout(io_timeout, async {
            let (mut send, _recv) = connection.open_bi().await.map_err(|err| {
                NetError::P2p(format!("QUIC open_bi to peer `{peer_id}` failed: {err}"))
            })?;
            send.write_all(&header).await.map_err(|err| {
                NetError::P2p(format!(
                    "QUIC header write to peer `{peer_id}` failed: {err}"
                ))
            })?;
            if !frame.is_empty() {
                send.write_all(frame).await.map_err(|err| {
                    NetError::P2p(format!(
                        "QUIC payload write to peer `{peer_id}` failed: {err}"
                    ))
                })?;
            }
            send.finish().map_err(|err| {
                NetError::P2p(format!("QUIC finish to peer `{peer_id}` failed: {err}"))
            })?;
            Ok(())
        })
        .await;

        match write_result {
            Ok(Ok(())) => Ok(()),
            Ok(Err(err)) => {
                self.drop_cached_connection(peer_id, connection_id);
                Err(err)
            }
            Err(_) => {
                self.drop_cached_connection(peer_id, connection_id);
                Err(NetError::Timeout {
                    timeout_ms: io_timeout_ms,
                })
            }
        }
    }
}

async fn read_envelope(recv: &mut RecvStream, max_frame_bytes: usize) -> NetResult<(u64, Vec<u8>)> {
    let limit = max_frame_bytes.saturating_add(HEADER_LEN);
    let bytes = recv
        .read_to_end(limit)
        .await
        .map_err(|err| NetError::P2p(format!("QUIC stream read failed: {err}")))?;
    decode_envelope(&bytes, max_frame_bytes)
}

fn decode_envelope(bytes: &[u8], max_frame_bytes: usize) -> NetResult<(u64, Vec<u8>)> {
    if bytes.len() < HEADER_LEN {
        return Err(NetError::P2p(format!(
            "QUIC frame shorter than {HEADER_LEN}-byte header: {} bytes",
            bytes.len()
        )));
    }
    if bytes[..4] != PROTOCOL_MAGIC {
        return Err(NetError::P2p("invalid QUIC frame magic".into()));
    }
    let mut stream_id_bytes = [0u8; 8];
    stream_id_bytes.copy_from_slice(&bytes[4..12]);
    let stream_id = u64::from_le_bytes(stream_id_bytes);
    let mut len_bytes = [0u8; 4];
    len_bytes.copy_from_slice(&bytes[12..16]);
    let payload_len = u32::from_le_bytes(len_bytes) as usize;
    if payload_len > max_frame_bytes {
        return Err(NetError::P2p(format!(
            "QUIC frame payload length {payload_len} exceeds max {max_frame_bytes}"
        )));
    }
    let expected_len = HEADER_LEN
        .checked_add(payload_len)
        .ok_or_else(|| NetError::P2p("QUIC frame length overflow".into()))?;
    if bytes.len() != expected_len {
        return Err(NetError::P2p(format!(
            "QUIC frame length mismatch: header declares {payload_len} payload bytes, stream carried {}",
            bytes.len().saturating_sub(HEADER_LEN)
        )));
    }
    Ok((stream_id, bytes[HEADER_LEN..].to_vec()))
}

fn parse_bind_addr(bind_addr: &str) -> NetResult<SocketAddr> {
    bind_addr
        .parse()
        .map_err(|err| NetError::P2p(format!("invalid QUIC bind address `{bind_addr}`: {err}")))
}

fn build_tls_configs(config: &QuicTransportConfig) -> NetResult<(ServerConfig, ClientConfig)> {
    let mut roots = RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    for (index, der) in config.root_certs_der.iter().enumerate() {
        roots
            .add(CertificateDer::from(der.clone()))
            .map_err(|err| {
                NetError::P2p(format!(
                    "invalid QUIC root certificate at index {index}: {err}"
                ))
            })?;
    }
    let client_config = ClientConfig::with_root_certificates(Arc::new(roots))
        .map_err(|err| NetError::P2p(format!("invalid QUIC TLS client configuration: {err}")))?;

    let cert_chain: Vec<CertificateDer<'static>> = config
        .cert_chain_der
        .iter()
        .cloned()
        .map(CertificateDer::from)
        .collect();
    let private_key =
        PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(config.private_key_der.clone()));
    let server_config = ServerConfig::with_single_cert(cert_chain, private_key)
        .map_err(|err| NetError::P2p(format!("invalid QUIC server certificate/key: {err}")))?;
    Ok((server_config, client_config))
}

async fn accept_loop(
    endpoint: Endpoint,
    local_id: String,
    inbound: Arc<PendingFrames>,
    max_frame_bytes: usize,
) {
    while let Some(incoming) = endpoint.accept().await {
        let local_id = local_id.clone();
        let inbound = Arc::clone(&inbound);
        tokio::spawn(async move {
            let Ok(connection) = incoming.await else {
                return;
            };
            while let Ok((_send, mut recv)) = connection.accept_bi().await {
                if let Ok((stream_id, payload)) = read_envelope(&mut recv, max_frame_bytes).await {
                    inbound.push(local_id.clone(), stream_id, payload);
                }
            }
        });
    }
}

/// Real QUIC binary frame transport implementing [`P2pTransport`].
#[derive(Clone)]
pub struct QuicP2pTransport {
    inner: Arc<Inner>,
}

impl QuicP2pTransport {
    /// Bind a QUIC server endpoint and start serving inbound tensor frames on the background runtime.
    pub fn bind(local_id: impl Into<String>, config: QuicTransportConfig) -> NetResult<Self> {
        let local_id = local_id.into();
        if local_id.is_empty() {
            return Err(NetError::P2p(
                "QUIC transport local_id must not be empty".into(),
            ));
        }
        if config.server_name.is_empty() {
            return Err(NetError::P2p(
                "QUIC transport server_name must not be empty".into(),
            ));
        }
        if config.cert_chain_der.is_empty() {
            return Err(NetError::P2p(
                "QUIC transport requires a non-empty certificate chain".into(),
            ));
        }
        if config.private_key_der.is_empty() {
            return Err(NetError::P2p(
                "QUIC transport requires a non-empty private key".into(),
            ));
        }
        if config.max_frame_bytes < HEADER_LEN {
            return Err(NetError::P2p(format!(
                "QUIC transport max_frame_bytes {} is smaller than the {HEADER_LEN}-byte header",
                config.max_frame_bytes
            )));
        }
        if config.recv_timeout_ms == 0 {
            return Err(NetError::P2p(
                "QUIC transport recv_timeout_ms must be greater than zero".into(),
            ));
        }
        if config.connect_timeout_ms == 0 {
            return Err(NetError::P2p(
                "QUIC transport connect_timeout_ms must be greater than zero".into(),
            ));
        }
        let bind_socket = parse_bind_addr(&config.bind_addr)?;
        let (server_config, client_config) = build_tls_configs(&config)?;

        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .thread_name("bitos-quic")
            .build()
            .map_err(|err| NetError::P2p(format!("failed to start QUIC runtime: {err}")))?;

        let endpoint = {
            let _enter = runtime.enter();
            Endpoint::server(server_config, bind_socket).map_err(|err| {
                NetError::P2p(format!(
                    "failed to bind QUIC endpoint on `{}`: {err}",
                    config.bind_addr
                ))
            })?
        };
        let local_addr = endpoint.local_addr().map_err(|err| {
            NetError::P2p(format!("failed to read QUIC endpoint local address: {err}"))
        })?;

        let inbound = Arc::new(PendingFrames::new());
        let accept_endpoint = endpoint.clone();
        let accept_local_id = local_id.clone();
        let accept_inbound = Arc::clone(&inbound);
        let max_frame_bytes = config.max_frame_bytes;
        runtime.spawn(async move {
            accept_loop(
                accept_endpoint,
                accept_local_id,
                accept_inbound,
                max_frame_bytes,
            )
            .await;
        });

        Ok(Self {
            inner: Arc::new(Inner {
                runtime,
                endpoint,
                local_id,
                local_addr,
                config,
                client_config,
                peers: Mutex::new(HashMap::new()),
                connections: Mutex::new(HashMap::new()),
                failed_peers: Mutex::new(HashSet::new()),
                inbound,
            }),
        })
    }

    /// Local node identifier bound to this transport.
    #[must_use]
    pub fn local_id(&self) -> &str {
        &self.inner.local_id
    }

    /// Bound UDP socket address (after `:0` assignment).
    pub fn local_addr(&self) -> NetResult<SocketAddr> {
        Ok(self.inner.local_addr)
    }

    /// Build a Nostr-signaling P2P ticket advertising this node's QUIC address.
    pub fn ticket(&self) -> NetResult<P2pTicket> {
        Ok(P2pTicket {
            node_id: self.inner.local_id.clone(),
            direct_addr: Some(self.inner.local_addr.to_string()),
            relay_url: None,
        })
    }

    /// Register a remote peer's QUIC address (using configured `server_name` for TLS verification).
    pub fn register_peer(
        &self,
        peer_id: impl Into<String>,
        direct_addr: impl Into<String>,
    ) -> NetResult<()> {
        let peer_id = peer_id.into();
        if peer_id.is_empty() {
            return Err(NetError::P2p("QUIC peer_id must not be empty".into()));
        }
        let direct_addr = direct_addr.into();
        let addr: SocketAddr = direct_addr.parse().map_err(|err| {
            NetError::P2p(format!(
                "invalid QUIC peer address `{direct_addr}` for `{peer_id}`: {err}"
            ))
        })?;
        let mut peers = self
            .inner
            .peers
            .lock()
            .map_err(|_| NetError::P2p("QUIC peer registry lock poisoned".into()))?;
        peers.insert(
            peer_id,
            PeerEndpoint {
                addr,
                server_name: self.inner.config.server_name.clone(),
            },
        );
        Ok(())
    }

    /// Register a peer from a [`P2pTicket`] (requires `node_id` and `direct_addr`).
    pub fn register_ticket(&self, ticket: &P2pTicket) -> NetResult<()> {
        if ticket.node_id.is_empty() {
            return Err(NetError::P2p("P2P ticket missing node_id".into()));
        }
        let direct_addr = ticket.direct_addr.as_deref().ok_or_else(|| {
            NetError::P2p(format!(
                "P2P ticket for node `{}` missing direct address",
                ticket.node_id
            ))
        })?;
        if direct_addr.is_empty() {
            return Err(NetError::P2p(format!(
                "P2P ticket for node `{}` has an empty direct address",
                ticket.node_id
            )));
        }
        self.register_peer(ticket.node_id.clone(), direct_addr.to_owned())
    }
}

impl P2pTransport for QuicP2pTransport {
    fn send_frame(&self, peer_id: &str, stream_id: u64, frame: &[u8]) -> NetResult<()> {
        if frame.len() > self.inner.config.max_frame_bytes {
            return Err(NetError::P2p(format!(
                "QUIC frame length {} exceeds max_frame_bytes {}",
                frame.len(),
                self.inner.config.max_frame_bytes
            )));
        }
        let peer = {
            let peers = self
                .inner
                .peers
                .lock()
                .map_err(|_| NetError::P2p("QUIC peer registry lock poisoned".into()))?;
            peers
                .get(peer_id)
                .cloned()
                .ok_or_else(|| NetError::P2p(format!("unknown QUIC peer `{peer_id}`")))?
        };

        let result = self
            .inner
            .runtime
            .block_on(self.inner.send_envelope(peer_id, &peer, stream_id, frame));
        match &result {
            Ok(()) => {
                if let Ok(mut failed) = self.inner.failed_peers.lock() {
                    failed.remove(peer_id);
                }
            }
            Err(_) => {
                if let Ok(mut failed) = self.inner.failed_peers.lock() {
                    failed.insert(peer_id.to_owned());
                }
            }
        }
        result
    }

    fn recv_frame(&self, local_id: &str, stream_id: u64) -> NetResult<Vec<u8>> {
        if local_id != self.inner.local_id {
            return Err(NetError::P2p(format!(
                "unknown local node id `{local_id}` for QUIC transport bound to `{}`",
                self.inner.local_id
            )));
        }
        self.inner.inbound.recv_wait(
            local_id,
            stream_id,
            Duration::from_millis(self.inner.config.recv_timeout_ms),
            self.inner.config.recv_timeout_ms,
        )
    }

    fn register_peer_addr(&self, peer_id: &str, direct_addr: &str) -> NetResult<()> {
        self.register_peer(peer_id, direct_addr)
    }

    fn unreachable_peers(&self) -> Vec<String> {
        let mut unreachable = BTreeSet::new();
        if let Ok(failed) = self.inner.failed_peers.lock() {
            unreachable.extend(failed.iter().cloned());
        }
        if let Ok(connections) = self.inner.connections.lock() {
            for (peer_id, connection) in &*connections {
                if connection.close_reason().is_some() {
                    unreachable.insert(peer_id.clone());
                }
            }
        }
        unreachable.into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use std::net::UdpSocket;
    use std::time::Instant;

    use bitos_ai_core::{DType, Device, Tensor};

    use super::*;
    use crate::p2p::tensor_wire::{ActivationCodec, TensorFrame};

    const CA_CERT_DER: &[u8] = include_bytes!("../../tests/fixtures/ca_cert.der");
    const SERVER_CERT_DER: &[u8] = include_bytes!("../../tests/fixtures/server_cert.der");
    const SERVER_KEY_DER: &[u8] = include_bytes!("../../tests/fixtures/server_key_pkcs8.der");

    fn test_config() -> QuicTransportConfig {
        QuicTransportConfig {
            bind_addr: "127.0.0.1:0".to_owned(),
            server_name: "localhost".to_owned(),
            cert_chain_der: vec![SERVER_CERT_DER.to_vec(), CA_CERT_DER.to_vec()],
            private_key_der: SERVER_KEY_DER.to_vec(),
            root_certs_der: vec![CA_CERT_DER.to_vec()],
            max_frame_bytes: 1024 * 1024,
            recv_timeout_ms: 10_000,
            connect_timeout_ms: 10_000,
        }
    }

    #[test]
    fn quic_two_node_tensor_roundtrip() {
        let a = QuicP2pTransport::bind("node-a", test_config()).unwrap();
        let b = QuicP2pTransport::bind("node-b", test_config()).unwrap();
        assert_eq!(a.local_id(), "node-a");
        let addr_a = a.local_addr().unwrap();
        assert_ne!(addr_a.port(), 0);

        let ticket_a = a.ticket().unwrap();
        let encoded = ticket_a.encode();
        assert_eq!(P2pTicket::decode(&encoded).unwrap(), ticket_a);
        b.register_ticket(&ticket_a).unwrap();
        let ticket_b = b.ticket().unwrap();
        a.register_ticket(&ticket_b).unwrap();

        let tensor = Tensor::randn([2, 4, 8], 123, DType::F32, Device::Cpu).unwrap();
        let expected_vals = tensor.to_vec_f32().unwrap();
        let wire = TensorFrame::encode(&tensor, ActivationCodec::F16).unwrap();

        a.send_frame("node-b", 42, &wire).unwrap();
        let received = b.recv_frame("node-b", 42).unwrap();
        assert_eq!(received, wire);
        let decoded = TensorFrame::decode(&received)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let wire_decoded = TensorFrame::decode(&wire).unwrap().to_vec_f32().unwrap();
        assert_eq!(decoded, wire_decoded);
        assert_eq!(decoded.len(), expected_vals.len());

        let reply = b"seed-ack-43".to_vec();
        b.send_frame("node-a", 43, &reply).unwrap();
        let received_reply = a.recv_frame("node-a", 43).unwrap();
        assert_eq!(received_reply, reply);
    }

    #[test]
    fn quic_multiple_streams_preserve_fifo_and_reject_oversize() {
        let a = QuicP2pTransport::bind("node-a", test_config()).unwrap();
        let b = QuicP2pTransport::bind("node-b", test_config()).unwrap();
        a.register_ticket(&b.ticket().unwrap()).unwrap();

        let first = b"frame-one".to_vec();
        let second = b"frame-two".to_vec();
        let third = b"frame-three".to_vec();
        let other = b"other-stream".to_vec();
        let large = vec![0x5Au8; 128 * 1024];

        a.send_frame("node-b", 7, &first).unwrap();
        a.send_frame("node-b", 7, &second).unwrap();
        a.send_frame("node-b", 8, &other).unwrap();
        a.send_frame("node-b", 7, &third).unwrap();
        a.send_frame("node-b", 9, &large).unwrap();

        assert_eq!(b.recv_frame("node-b", 7).unwrap(), first);
        assert_eq!(b.recv_frame("node-b", 7).unwrap(), second);
        assert_eq!(b.recv_frame("node-b", 7).unwrap(), third);
        assert_eq!(b.recv_frame("node-b", 8).unwrap(), other);
        assert_eq!(b.recv_frame("node-b", 9).unwrap(), large);

        let oversize = vec![0u8; 1024 * 1024 + 1];
        let err = a.send_frame("node-b", 10, &oversize).unwrap_err();
        assert!(matches!(err, NetError::P2p(_)));
        assert!(err.to_string().contains("exceeds max_frame_bytes"));
    }

    #[test]
    fn quic_error_paths_and_bind_validation() {
        let mut quick = test_config();
        quick.recv_timeout_ms = 150;
        let transport = QuicP2pTransport::bind("node-fast", quick).unwrap();

        let err = transport.send_frame("ghost", 1, b"payload").unwrap_err();
        assert!(matches!(err, NetError::P2p(_)));
        assert!(err.to_string().contains("unknown QUIC peer"));

        let err = transport.recv_frame("not-this-node", 1).unwrap_err();
        assert!(matches!(err, NetError::P2p(_)));
        assert!(err.to_string().contains("unknown local node id"));

        let started = Instant::now();
        let err = transport.recv_frame("node-fast", 1).unwrap_err();
        assert!(started.elapsed() < Duration::from_secs(2));
        assert!(matches!(err, NetError::Timeout { timeout_ms: 150 }));

        let missing_direct = P2pTicket {
            node_id: "node-x".to_owned(),
            direct_addr: None,
            relay_url: None,
        };
        assert!(transport.register_ticket(&missing_direct).is_err());
        let empty_node = P2pTicket {
            node_id: String::new(),
            direct_addr: Some("127.0.0.1:1".to_owned()),
            relay_url: None,
        };
        assert!(transport.register_ticket(&empty_node).is_err());

        assert!(QuicP2pTransport::bind("", test_config()).is_err());

        let mut empty_certs = test_config();
        empty_certs.cert_chain_der.clear();
        assert!(QuicP2pTransport::bind("bad", empty_certs).is_err());

        let mut empty_key = test_config();
        empty_key.private_key_der.clear();
        assert!(QuicP2pTransport::bind("bad", empty_key).is_err());

        let mut tiny_frame = test_config();
        tiny_frame.max_frame_bytes = 8;
        assert!(QuicP2pTransport::bind("bad", tiny_frame).is_err());

        let mut empty_name = test_config();
        empty_name.server_name.clear();
        assert!(QuicP2pTransport::bind("bad", empty_name).is_err());

        let mut zero_recv = test_config();
        zero_recv.recv_timeout_ms = 0;
        assert!(QuicP2pTransport::bind("bad", zero_recv).is_err());

        let mut zero_connect = test_config();
        zero_connect.connect_timeout_ms = 0;
        assert!(QuicP2pTransport::bind("bad", zero_connect).is_err());

        let mut bad_bind = test_config();
        bad_bind.bind_addr = "not-a-socket-addr".to_owned();
        assert!(QuicP2pTransport::bind("bad", bad_bind).is_err());

        let mut bad_cert = test_config();
        bad_cert.cert_chain_der = vec![vec![0, 1, 2, 3]];
        assert!(QuicP2pTransport::bind("bad", bad_cert).is_err());

        let mut bad_root = test_config();
        bad_root.root_certs_der = vec![vec![0, 1, 2, 3]];
        assert!(QuicP2pTransport::bind("bad", bad_root).is_err());
    }

    #[test]
    fn quic_tracks_unreachable_peers_and_clears_on_success() {
        let live = QuicP2pTransport::bind("node-live", test_config()).unwrap();
        let mut quick = test_config();
        quick.connect_timeout_ms = 250;
        quick.recv_timeout_ms = 500;
        let sender = QuicP2pTransport::bind("node-sender", quick).unwrap();
        sender.register_ticket(&live.ticket().unwrap()).unwrap();

        // Reserve and immediately release an ephemeral port so nothing is listening.
        let dead_addr = {
            let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
            sock.local_addr().unwrap()
        };
        sender
            .register_peer("dead-peer", dead_addr.to_string())
            .unwrap();

        let started = Instant::now();
        let err = sender.send_frame("dead-peer", 1, b"hello").unwrap_err();
        assert!(started.elapsed() < Duration::from_secs(3));
        assert!(matches!(err, NetError::P2p(_) | NetError::Timeout { .. }));
        let unreachable = sender.unreachable_peers();
        assert!(unreachable.iter().any(|peer| peer == "dead-peer"));

        sender.send_frame("node-live", 2, b"hello").unwrap();
        let received = live.recv_frame("node-live", 2).unwrap();
        assert_eq!(received, b"hello");
        let unreachable = sender.unreachable_peers();
        assert!(!unreachable.iter().any(|peer| peer == "node-live"));
        assert!(unreachable.iter().any(|peer| peer == "dead-peer"));
    }
}
