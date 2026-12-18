//! QUIC P2P data plane (`iroh`/`quinn`) for NAT traversal, pipeline parallelism activations, and DiLoCo gradient sync.

#[derive(Debug, Clone)]
pub struct P2pConfig {
    pub listen_port: u16,
}
