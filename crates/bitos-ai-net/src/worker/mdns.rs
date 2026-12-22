//! Zero-config LAN peer discovery via mDNS / UDP multicast (T-10.1).
//!
//! Enables Raspberry Pi nodes, laptops, and desktops on the same local network
//! to auto-discover each other without manual IP configuration.

use std::collections::HashMap;
use std::net::{Ipv4Addr, SocketAddrV4, UdpSocket};
use std::sync::{Arc, Mutex};

use crate::error::{NetError, NetResult};

/// Standard mDNS multicast IPv4 group address (`224.0.0.251`).
pub const MDNS_MULTICAST_ADDR: Ipv4Addr = Ipv4Addr::new(224, 0, 0, 251);
/// Standard mDNS UDP port (`5353`).
pub const MDNS_PORT: u16 = 5353;
/// BitOS Intelligence LAN service type.
pub const BITOS_MDNS_SERVICE: &str = "_bitos-ai._udp.local";

/// Compact LAN peer discovery beacon exchanged over mDNS/UDP.
#[derive(Debug, Clone, PartialEq)]
pub struct LanPeerAnnouncement {
    pub node_id: String,
    pub host: String,
    pub port: u16,
    pub role: String,
    pub compute_score: f64,
    pub ram_mb: u64,
    pub vram_mb: u64,
    pub ttl_secs: u64,
    pub announced_at: u64,
}

impl LanPeerAnnouncement {
    /// Encode this announcement into a compact, zero-dependency UTF-8 TXT wire frame.
    #[must_use]
    pub fn encode_wire(&self) -> Vec<u8> {
        format!(
            "BITOS_MDNS_V1|svc={BITOS_MDNS_SERVICE}|id={}|host={}|port={}|role={}|score={:.3}|ram={}|vram={}|ttl={}|ts={}",
            self.node_id,
            self.host,
            self.port,
            self.role,
            self.compute_score,
            self.ram_mb,
            self.vram_mb,
            self.ttl_secs,
            self.announced_at
        )
        .into_bytes()
    }

    /// Decode a [`LanPeerAnnouncement`] from a received UDP/mDNS payload.
    pub fn decode_wire(bytes: &[u8]) -> NetResult<Self> {
        let text = std::str::from_utf8(bytes)
            .map_err(|err| NetError::Nostr(format!("invalid UTF-8 mDNS beacon: {err}")))?;
        let mut parts = text.split('|');
        if parts.next() != Some("BITOS_MDNS_V1") {
            return Err(NetError::Nostr("unrecognized mDNS beacon magic".into()));
        }

        let mut node_id = None;
        let mut host = None;
        let mut port = None;
        let mut role = None;
        let mut compute_score = None;
        let mut ram_mb = None;
        let mut vram_mb = None;
        let mut ttl_secs = None;
        let mut announced_at = None;

        for kv in parts {
            if let Some((k, v)) = kv.split_once('=') {
                match k {
                    "id" => node_id = Some(v.to_owned()),
                    "host" => host = Some(v.to_owned()),
                    "port" => port = v.parse::<u16>().ok(),
                    "role" => role = Some(v.to_owned()),
                    "score" => compute_score = v.parse::<f64>().ok(),
                    "ram" => ram_mb = v.parse::<u64>().ok(),
                    "vram" => vram_mb = v.parse::<u64>().ok(),
                    "ttl" => ttl_secs = v.parse::<u64>().ok(),
                    "ts" => announced_at = v.parse::<u64>().ok(),
                    _ => {}
                }
            }
        }

        Ok(Self {
            node_id: node_id.ok_or_else(|| NetError::Nostr("mDNS beacon missing id".into()))?,
            host: host.ok_or_else(|| NetError::Nostr("mDNS beacon missing host".into()))?,
            port: port.ok_or_else(|| NetError::Nostr("mDNS beacon missing port".into()))?,
            role: role.unwrap_or_else(|| "worker".to_owned()),
            compute_score: compute_score.unwrap_or(1.0),
            ram_mb: ram_mb.unwrap_or(0),
            vram_mb: vram_mb.unwrap_or(0),
            ttl_secs: ttl_secs.unwrap_or(60),
            announced_at: announced_at.unwrap_or(0),
        })
    }
}

/// Narrow transport port for LAN mDNS beacons (ISP).
pub trait LanDiscoveryTransport: Send + Sync {
    /// Broadcast a raw beacon payload to the local LAN group.
    fn send_beacon(&self, payload: &[u8]) -> NetResult<()>;

    /// Drain any pending beacon payloads received from peers.
    fn recv_beacons(&self) -> NetResult<Vec<Vec<u8>>>;
}

/// Real UDP multicast/unicast LAN transport (`224.0.0.251:5353` by default).
pub struct UdpLanTransport {
    socket: UdpSocket,
    target: SocketAddrV4,
}

impl UdpLanTransport {
    /// Bind a non-blocking UDP socket and join the mDNS multicast group.
    pub fn bind_multicast() -> NetResult<Self> {
        let bind_addr = SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, MDNS_PORT);
        let socket = UdpSocket::bind(bind_addr)
            .map_err(|err| NetError::Nostr(format!("failed to bind mDNS UDP socket: {err}")))?;
        socket
            .join_multicast_v4(&MDNS_MULTICAST_ADDR, &Ipv4Addr::UNSPECIFIED)
            .map_err(|err| {
                NetError::Nostr(format!("failed to join mDNS multicast group: {err}"))
            })?;
        socket.set_nonblocking(true).map_err(|err| {
            NetError::Nostr(format!("failed to set nonblocking mDNS socket: {err}"))
        })?;
        Ok(Self {
            socket,
            target: SocketAddrV4::new(MDNS_MULTICAST_ADDR, MDNS_PORT),
        })
    }
}

impl LanDiscoveryTransport for UdpLanTransport {
    fn send_beacon(&self, payload: &[u8]) -> NetResult<()> {
        self.socket
            .send_to(payload, self.target)
            .map_err(|err| NetError::Nostr(format!("mDNS UDP send failed: {err}")))?;
        Ok(())
    }

    fn recv_beacons(&self) -> NetResult<Vec<Vec<u8>>> {
        let mut received = Vec::new();
        let mut buf = [0u8; 2048];
        loop {
            match self.socket.recv_from(&mut buf) {
                Ok((n, _)) => received.push(buf[..n].to_vec()),
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(err) => {
                    return Err(NetError::Nostr(format!("mDNS UDP recv failed: {err}")));
                }
            }
        }
        Ok(received)
    }
}

/// Deterministic in-memory LAN broadcast bus for multi-node tests.
#[derive(Debug, Clone, Default)]
pub struct InMemoryLanBus {
    packets: Arc<Mutex<Vec<Vec<u8>>>>,
}

impl InMemoryLanBus {
    /// Create a new shared in-memory LAN broadcast bus.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl LanDiscoveryTransport for InMemoryLanBus {
    fn send_beacon(&self, payload: &[u8]) -> NetResult<()> {
        let mut guard = self
            .packets
            .lock()
            .map_err(|_| NetError::Nostr("LAN bus lock poisoned".into()))?;
        guard.push(payload.to_vec());
        Ok(())
    }

    fn recv_beacons(&self) -> NetResult<Vec<Vec<u8>>> {
        let guard = self
            .packets
            .lock()
            .map_err(|_| NetError::Nostr("LAN bus lock poisoned".into()))?;
        Ok(guard.clone())
    }
}

/// Zero-config LAN peer discovery table with automatic TTL expiration.
pub struct LanDiscovery<T: LanDiscoveryTransport> {
    local_node_id: String,
    transport: T,
    peers: HashMap<String, LanPeerAnnouncement>,
}

impl<T: LanDiscoveryTransport> LanDiscovery<T> {
    /// Create a new [`LanDiscovery`] manager for `local_node_id`.
    #[must_use]
    pub fn new(local_node_id: impl Into<String>, transport: T) -> Self {
        Self {
            local_node_id: local_node_id.into(),
            transport,
            peers: HashMap::new(),
        }
    }

    /// Broadcast this node's [`LanPeerAnnouncement`] to the LAN.
    pub fn announce(&self, announcement: &LanPeerAnnouncement) -> NetResult<()> {
        self.transport.send_beacon(&announcement.encode_wire())
    }

    /// Poll incoming LAN beacons, refresh peer entries, evict expired peers, and return active peers.
    pub fn poll_peers(&mut self, now_unix: u64) -> NetResult<Vec<LanPeerAnnouncement>> {
        for raw in self.transport.recv_beacons()? {
            if let Ok(peer) = LanPeerAnnouncement::decode_wire(&raw) {
                if peer.node_id == self.local_node_id {
                    continue;
                }
                let replace = self
                    .peers
                    .get(&peer.node_id)
                    .is_none_or(|prev| peer.announced_at >= prev.announced_at);
                if replace {
                    self.peers.insert(peer.node_id.clone(), peer);
                }
            }
        }

        self.peers
            .retain(|_, peer| now_unix.saturating_sub(peer.announced_at) <= peer.ttl_secs);

        let mut list: Vec<LanPeerAnnouncement> = self.peers.values().cloned().collect();
        list.sort_by(|a, b| a.node_id.cmp(&b.node_id));
        Ok(list)
    }
}
