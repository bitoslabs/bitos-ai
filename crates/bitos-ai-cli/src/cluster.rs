//! Cluster pipeline peer parsing and QUIC transport binding helpers (T-13.3).

use std::ops::Range;
#[cfg(feature = "p2p-quic")]
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use bitos_ai_net::p2p::P2pTicket;

/// A remote pipeline stage peer parsed from a `--cluster-peers` ticket.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClusterPeer {
    pub node_id: String,
    pub ticket: P2pTicket,
    pub layers: Range<usize>,
}

/// Append an advertised pipeline layer range to an encoded ticket.
#[must_use]
pub fn ticket_with_layers(ticket: &str, layers: Option<&Range<usize>>) -> String {
    match layers {
        Some(range) => format!("{ticket}&layers={}-{}", range.start, range.end),
        None => ticket.to_owned(),
    }
}

/// Parse a worker ticket with an embedded `layers=<start>-<end>` query parameter.
pub fn parse_cluster_peer(raw: &str) -> Result<ClusterPeer> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("cluster peer ticket must not be empty");
    }
    let ticket = P2pTicket::decode(trimmed).with_context(|| {
        format!(
            "invalid cluster peer ticket `{trimmed}`: expected `bitos-p2p://<node>?direct=<addr>&layers=<start>-<end>`"
        )
    })?;
    let layers = parse_layers_query(trimmed).with_context(|| {
        format!(
            "cluster peer ticket for `{}` must include `layers=<start>-<end>` (worker `--role inference --layers start..end` advertises it automatically)",
            ticket.node_id
        )
    })?;
    Ok(ClusterPeer {
        node_id: ticket.node_id.clone(),
        ticket,
        layers,
    })
}

/// Parse all `--cluster-peers` entries, sorted by starting layer and validated for contiguity.
pub fn parse_cluster_peers(raw: &[String]) -> Result<Vec<ClusterPeer>> {
    if raw.is_empty() {
        bail!("at least one cluster peer is required");
    }
    let mut peers = Vec::with_capacity(raw.len());
    for value in raw {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            continue;
        }
        peers.push(parse_cluster_peer(trimmed)?);
    }
    if peers.is_empty() {
        bail!("at least one non-empty cluster peer ticket is required");
    }
    peers.sort_by_key(|peer| peer.layers.start);
    for window in peers.windows(2) {
        let prev = &window[0];
        let next = &window[1];
        if next.layers.start < prev.layers.end {
            bail!(
                "overlapping cluster layers: peer `{}` {:?} and peer `{}` {:?}",
                prev.node_id,
                prev.layers,
                next.node_id,
                next.layers
            );
        }
        if next.layers.start != prev.layers.end {
            bail!(
                "non-contiguous cluster layers: peer `{}` ends at {} but peer `{}` starts at {}",
                prev.node_id,
                prev.layers.end,
                next.node_id,
                next.layers.start
            );
        }
    }
    Ok(peers)
}

fn parse_layers_query(raw: &str) -> Result<Range<usize>> {
    let query = raw.split_once('?').map_or("", |(_, query)| query);
    let value = query
        .split('&')
        .find_map(|pair| pair.strip_prefix("layers="))
        .ok_or_else(|| anyhow::anyhow!("missing layers query parameter"))?;
    let (start, end) = value.split_once('-').ok_or_else(|| {
        anyhow::anyhow!("invalid layers range `{value}`: expected `<start>-<end>`")
    })?;
    let start: usize = start
        .parse()
        .with_context(|| format!("invalid layers start `{start}`"))?;
    let end: usize = end
        .parse()
        .with_context(|| format!("invalid layers end `{end}`"))?;
    if start >= end {
        bail!("invalid layers range {start}-{end}: start must be less than end");
    }
    Ok(start..end)
}

/// Load DER certificate files (DER or PEM) into raw DER chains.
#[cfg(feature = "p2p-quic")]
pub fn load_cert_files(flag: &str, paths: &[PathBuf]) -> Result<Vec<Vec<u8>>> {
    let mut certs = Vec::new();
    for path in paths {
        let loaded = crate::pem_io::load_certs(path)
            .with_context(|| format!("failed to load {flag} file {}", path.display()))?;
        certs.extend(loaded);
    }
    Ok(certs)
}

/// Load a PKCS#8 private key as DER from a DER or PEM file.
#[cfg(feature = "p2p-quic")]
pub fn load_key_file(flag: &str, path: &Path) -> Result<Vec<u8>> {
    crate::pem_io::load_pkcs8_key(path)
        .with_context(|| format!("failed to load {flag} file {}", path.display()))
}

/// Bind a QUIC P2P transport for cluster pipeline RPCs and optionally register tickets.
#[cfg(feature = "p2p-quic")]
#[allow(clippy::too_many_arguments)]
pub fn bind_transport(
    local_id: &str,
    bind_addr: &str,
    server_name: &str,
    certs: &[PathBuf],
    key: Option<&Path>,
    cas: &[PathBuf],
    bootstrap: &[P2pTicket],
) -> Result<bitos_ai_net::p2p::QuicP2pTransport> {
    use bitos_ai_net::p2p::{QuicP2pTransport, QuicTransportConfig};

    if local_id.trim().is_empty() {
        bail!("cluster node id must not be empty");
    }
    if bind_addr.trim().is_empty() {
        bail!("invalid --p2p-bind: bind address must not be empty");
    }
    let server_name = server_name.trim();
    if server_name.is_empty() {
        bail!("invalid --p2p-server-name: TLS server name must not be empty");
    }
    if certs.is_empty() {
        bail!("cluster QUIC transport requires at least one certificate via `--p2p-cert`");
    }
    let Some(key_path) = key else {
        bail!("cluster QUIC transport requires a PKCS#8 private key via `--p2p-key`");
    };
    let cert_chain_der = load_cert_files("--p2p-cert", certs)?;
    let private_key_der = load_key_file("--p2p-key", key_path)?;
    let root_certs_der = load_cert_files("--p2p-ca", cas)?;
    let config = QuicTransportConfig {
        bind_addr: bind_addr.trim().to_owned(),
        server_name: server_name.to_owned(),
        cert_chain_der,
        private_key_der,
        root_certs_der,
        max_frame_bytes: 64 * 1024 * 1024,
        recv_timeout_ms: 60_000,
        connect_timeout_ms: 15_000,
    };
    let transport = QuicP2pTransport::bind(local_id, config)
        .with_context(|| format!("failed to bind QUIC P2P listener for node `{local_id}`"))?;
    for ticket in bootstrap {
        transport.register_ticket(ticket).with_context(|| {
            format!(
                "failed to register bootstrap peer ticket for `{}`",
                ticket.node_id
            )
        })?;
    }
    Ok(transport)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_validates_layered_cluster_tickets() {
        let ticket = "bitos-p2p://worker-a?direct=127.0.0.1:9001&relay=&layers=2-4";
        let peer = parse_cluster_peer(ticket).unwrap();
        assert_eq!(peer.node_id, "worker-a");
        assert_eq!(peer.layers, 2..4);
        assert_eq!(peer.ticket.direct_addr.as_deref(), Some("127.0.0.1:9001"));

        let first =
            parse_cluster_peer("bitos-p2p://worker-a?direct=127.0.0.1:9001&layers=2-3").unwrap();
        let second =
            parse_cluster_peer("bitos-p2p://worker-b?direct=127.0.0.1:9002&layers=3-4").unwrap();
        let parsed = parse_cluster_peers(&[
            "bitos-p2p://worker-b?direct=127.0.0.1:9002&layers=3-4".to_owned(),
            "bitos-p2p://worker-a?direct=127.0.0.1:9001&layers=2-3".to_owned(),
        ])
        .unwrap();
        assert_eq!(parsed, vec![first, second]);

        assert!(parse_cluster_peer("bitos-p2p://worker-a?direct=127.0.0.1:9001").is_err());
        assert!(
            parse_cluster_peer("bitos-p2p://worker-a?direct=127.0.0.1:9001&layers=4-2").is_err()
        );
        assert!(
            parse_cluster_peers(&[
                "bitos-p2p://worker-a?direct=127.0.0.1:9001&layers=2-4".to_owned(),
                "bitos-p2p://worker-b?direct=127.0.0.1:9002&layers=5-6".to_owned(),
            ])
            .is_err()
        );
        assert_eq!(
            ticket_with_layers("bitos-p2p://n?direct=127.0.0.1:1&relay=", Some(&(1..2))),
            "bitos-p2p://n?direct=127.0.0.1:1&relay=&layers=1-2"
        );
    }
}
