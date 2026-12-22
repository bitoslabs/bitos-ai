//! P2P binary tensor data plane with Nostr signaling tickets and relay fallback (T-10.3).
//!
//! Provides a narrow [`P2pTransport`] port with both a direct length-prefixed binary
//! TCP stream adapter and a relay-fallback broker for peers behind strict NATs.

use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::error::{NetError, NetResult};

/// Ephemeral Nostr event kind used for P2P NAT-traversal ticket signaling.
pub const KIND_P2P_SIGNAL: u16 = 21_059;

/// Configuration for the P2P tensor data plane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct P2pConfig {
    pub listen_port: u16,
    pub relay_fallback_enabled: bool,
    pub max_frame_bytes: usize,
}

impl Default for P2pConfig {
    fn default() -> Self {
        Self {
            listen_port: 9_001,
            relay_fallback_enabled: true,
            max_frame_bytes: 64 * 1024 * 1024,
        }
    }
}

/// Shareable P2P connection ticket exchanged over Nostr signaling events.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct P2pTicket {
    pub node_id: String,
    pub direct_addr: Option<String>,
    pub relay_url: Option<String>,
}

impl P2pTicket {
    /// Encode ticket into a compact string suitable for Nostr capability/signaling tags.
    #[must_use]
    pub fn encode(&self) -> String {
        format!(
            "bitos-p2p://{}?direct={}&relay={}",
            self.node_id,
            self.direct_addr.as_deref().unwrap_or(""),
            self.relay_url.as_deref().unwrap_or("")
        )
    }

    /// Parse a [`P2pTicket`] from its compact string encoding.
    pub fn decode(raw: &str) -> NetResult<Self> {
        let rest = raw
            .strip_prefix("bitos-p2p://")
            .ok_or_else(|| NetError::P2p("invalid P2P ticket scheme".into()))?;
        let (node_id, query) = match rest.split_once('?') {
            Some((id, q)) => (id, q),
            None => (rest, ""),
        };
        if node_id.is_empty() {
            return Err(NetError::P2p("P2P ticket missing node_id".into()));
        }

        let mut direct_addr = None;
        let mut relay_url = None;
        for pair in query.split('&') {
            if let Some((k, v)) = pair.split_once('=')
                && !v.is_empty()
            {
                match k {
                    "direct" => direct_addr = Some(v.to_owned()),
                    "relay" => relay_url = Some(v.to_owned()),
                    _ => {}
                }
            }
        }

        Ok(Self {
            node_id: node_id.to_owned(),
            direct_addr,
            relay_url,
        })
    }
}

/// Narrow P2P binary frame transport port (ISP).
pub trait P2pTransport: Send + Sync {
    /// Send a binary tensor frame to `peer_id` on logical `stream_id`.
    fn send_frame(&self, peer_id: &str, stream_id: u64, frame: &[u8]) -> NetResult<()>;

    /// Receive the next binary tensor frame addressed to `local_id` on `stream_id`.
    fn recv_frame(&self, local_id: &str, stream_id: u64) -> NetResult<Vec<u8>>;

    /// Optional fault-detection hook: peers the transport currently considers unreachable.
    fn unreachable_peers(&self) -> Vec<String> {
        Vec::new()
    }

    /// Register a peer's direct address discovered from an inbound RPC envelope.
    fn register_peer_addr(&self, _peer_id: &str, _direct_addr: &str) -> NetResult<()> {
        Ok(())
    }
}

type PeerFrameQueues = HashMap<(String, u64), VecDeque<Vec<u8>>>;

/// In-memory P2P + relay-fallback broker simulating direct and NAT-relayed binary streams.
#[derive(Debug, Clone, Default)]
pub struct RelayFallbackBus {
    queues: Arc<Mutex<PeerFrameQueues>>,
    total_bytes_transferred: Arc<Mutex<usize>>,
}

impl RelayFallbackBus {
    /// Create a new shared [`RelayFallbackBus`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Total wire bytes transferred across all peer streams (useful for compression benchmarks).
    #[must_use]
    pub fn total_bytes_transferred(&self) -> usize {
        self.total_bytes_transferred
            .lock()
            .map_or(0, |guard| *guard)
    }
}

impl P2pTransport for RelayFallbackBus {
    fn send_frame(&self, peer_id: &str, stream_id: u64, frame: &[u8]) -> NetResult<()> {
        let mut queues = self
            .queues
            .lock()
            .map_err(|_| NetError::P2p("P2P bus lock poisoned".into()))?;
        queues
            .entry((peer_id.to_owned(), stream_id))
            .or_default()
            .push_back(frame.to_vec());
        if let Ok(mut total) = self.total_bytes_transferred.lock() {
            *total += frame.len();
        }
        Ok(())
    }

    fn recv_frame(&self, local_id: &str, stream_id: u64) -> NetResult<Vec<u8>> {
        let mut queues = self
            .queues
            .lock()
            .map_err(|_| NetError::P2p("P2P bus lock poisoned".into()))?;
        queues
            .get_mut(&(local_id.to_owned(), stream_id))
            .and_then(VecDeque::pop_front)
            .ok_or_else(|| {
                NetError::P2p(format!(
                    "no pending P2P frame for node `{local_id}` on stream {stream_id}"
                ))
            })
    }
}

/// Direct length-prefixed binary TCP peer transport (`u64 stream_id || u32 len || payload`).
pub struct DirectTcpPeer;

impl DirectTcpPeer {
    /// Send a length-prefixed binary frame directly to `addr`.
    pub fn send_direct(addr: &str, stream_id: u64, frame: &[u8]) -> NetResult<()> {
        let mut sock = TcpStream::connect(addr)
            .map_err(|err| NetError::P2p(format!("direct P2P connect to {addr} failed: {err}")))?;
        let _ = sock.set_write_timeout(Some(Duration::from_secs(15)));
        sock.write_all(&stream_id.to_le_bytes())
            .and_then(|()| sock.write_all(&(frame.len() as u32).to_le_bytes()))
            .and_then(|()| sock.write_all(frame))
            .and_then(|()| sock.flush())
            .map_err(|err| NetError::P2p(format!("direct P2P write failed: {err}")))
    }

    /// Accept one incoming length-prefixed binary frame from `listener`.
    pub fn recv_direct(
        listener: &TcpListener,
        max_frame_bytes: usize,
    ) -> NetResult<(u64, Vec<u8>)> {
        let (mut sock, _) = listener
            .accept()
            .map_err(|err| NetError::P2p(format!("direct P2P accept failed: {err}")))?;
        let _ = sock.set_read_timeout(Some(Duration::from_secs(15)));
        let mut hdr = [0u8; 12];
        sock.read_exact(&mut hdr)
            .map_err(|err| NetError::P2p(format!("direct P2P header read failed: {err}")))?;
        let stream_id = u64::from_le_bytes([
            hdr[0], hdr[1], hdr[2], hdr[3], hdr[4], hdr[5], hdr[6], hdr[7],
        ]);
        let len = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
        if len > max_frame_bytes {
            return Err(NetError::P2p(format!(
                "direct P2P frame length {len} exceeds max {max_frame_bytes}"
            )));
        }
        let mut payload = vec![0u8; len];
        sock.read_exact(&mut payload)
            .map_err(|err| NetError::P2p(format!("direct P2P payload read failed: {err}")))?;
        Ok((stream_id, payload))
    }
}
