//! Turnkey cluster certificate generation for the QUIC P2P stack (T-10.3, `p2p-quic` feature).
//!
//! Generates a self-signed ECDSA P-256 cluster CA and per-node leaf certificates
//! signed by that CA. All outputs are DER-encoded: X.509 certificates and PKCS#8
//! private keys compatible with [`crate::p2p::QuicP2pTransport`] / `quinn`.

use std::fmt;
use std::net::IpAddr;
use std::time::{SystemTime, UNIX_EPOCH};

use rcgen::string::Ia5String;
use rcgen::{
    BasicConstraints, CertificateParams, DistinguishedName, DnType, ExtendedKeyUsagePurpose, IsCa,
    Issuer, KeyPair, KeyUsagePurpose, PKCS_ECDSA_P256_SHA256, SanType, date_time_ymd,
};

use crate::error::{NetError, NetResult};

/// Maximum supported certificate validity window in days (100 years).
const MAX_VALIDITY_DAYS: u32 = 36_500;
/// Seconds in one UTC day.
const SECONDS_PER_DAY: u64 = 86_400;

/// Proleptic Gregorian UTC calendar date `(year, month, day)`.
type DateYmd = (i32, u8, u8);

/// Parameters for issuing a node certificate in a BitOS QUIC P2P cluster.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeCertSpec {
    /// Certificate subject common name (also used as the leaf identity label).
    pub common_name: String,
    /// DNS subject alternative names (e.g. `localhost`).
    pub dns_names: Vec<String>,
    /// IP address subject alternative names as strings (e.g. `127.0.0.1`).
    pub ip_addrs: Vec<String>,
    /// Certificate validity window in days.
    pub validity_days: u32,
}

impl Default for NodeCertSpec {
    fn default() -> Self {
        Self {
            common_name: "localhost".to_owned(),
            dns_names: vec!["localhost".to_owned()],
            ip_addrs: vec!["127.0.0.1".to_owned()],
            validity_days: 3_650,
        }
    }
}

/// Per-node certificate chain (leaf first, then CA) and PKCS#8 DER private key.
#[derive(Clone, PartialEq, Eq)]
pub struct NodeCertBundle {
    /// DER-encoded cert chain: leaf certificate first, followed by CA certificate.
    pub cert_chain_der: Vec<Vec<u8>>,
    /// DER-encoded PKCS#8 private key for the leaf certificate.
    pub private_key_der: Vec<u8>,
}

impl fmt::Debug for NodeCertBundle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cert_chain_lens: Vec<usize> = self.cert_chain_der.iter().map(Vec::len).collect();
        f.debug_struct("NodeCertBundle")
            .field("cert_chain_der", &cert_chain_lens)
            .field("private_key_der", &"<redacted>")
            .finish()
    }
}

/// Generated cluster authority and node credentials.
#[derive(Clone, PartialEq, Eq)]
pub struct ClusterCertBundle {
    /// DER-encoded self-signed cluster CA certificate.
    pub ca_cert_der: Vec<u8>,
    /// DER-encoded PKCS#8 private key for the cluster CA.
    pub ca_key_der: Vec<u8>,
    /// Per-node certificate bundles issued by this CA.
    pub nodes: Vec<NodeCertBundle>,
}

impl fmt::Debug for ClusterCertBundle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClusterCertBundle")
            .field("ca_cert_der", &self.ca_cert_der.len())
            .field("ca_key_der", &"<redacted>")
            .field("nodes", &self.nodes)
            .finish()
    }
}

/// Validate a node certificate spec.
pub fn validate_node_spec(spec: &NodeCertSpec) -> NetResult<()> {
    validate_common_name("node", &spec.common_name)?;
    validate_validity_days("node", spec.validity_days)?;

    for (index, dns) in spec.dns_names.iter().enumerate() {
        let trimmed = dns.trim();
        if trimmed.is_empty() {
            return Err(NetError::P2p(format!(
                "node certificate DNS SAN at index {index} must not be empty"
            )));
        }
        Ia5String::try_from(trimmed).map_err(|err| {
            NetError::P2p(format!(
                "invalid node certificate DNS SAN `{trimmed}` at index {index}: {err}"
            ))
        })?;
    }

    for (index, raw_ip) in spec.ip_addrs.iter().enumerate() {
        let trimmed = raw_ip.trim();
        if trimmed.is_empty() {
            return Err(NetError::P2p(format!(
                "node certificate IP SAN at index {index} must not be empty"
            )));
        }
        trimmed.parse::<IpAddr>().map_err(|err| {
            NetError::P2p(format!(
                "invalid node certificate IP SAN `{trimmed}` at index {index}: {err}"
            ))
        })?;
    }

    if spec.dns_names.is_empty() && spec.ip_addrs.is_empty() {
        return Err(NetError::P2p(
            "node certificate requires at least one DNS or IP subject alternative name".into(),
        ));
    }

    Ok(())
}

/// Generate a new cluster CA and `node_specs.len()` node certificates signed by it.
///
/// Errors if `ca_common_name` is blank, `node_specs` is empty, `ca_validity_days` is
/// out of range, or any node spec fails [`validate_node_spec`].
pub fn generate_cluster(
    ca_common_name: &str,
    ca_validity_days: u32,
    node_specs: &[NodeCertSpec],
) -> NetResult<ClusterCertBundle> {
    validate_common_name("CA", ca_common_name)?;
    validate_validity_days("CA", ca_validity_days)?;
    if node_specs.is_empty() {
        return Err(NetError::P2p(
            "cluster certificate generation requires at least one node spec".into(),
        ));
    }
    for spec in node_specs {
        validate_node_spec(spec)?;
    }

    let ((ca_year, ca_month, ca_day), (ca_end_year, ca_end_month, ca_end_day)) =
        validity_bounds(ca_validity_days)?;

    let ca_key = generate_p256_key("CA")?;
    let mut ca_params = CertificateParams::default();
    ca_params.distinguished_name = distinguished_name(ca_common_name);
    ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    ca_params.key_usages = vec![
        KeyUsagePurpose::DigitalSignature,
        KeyUsagePurpose::KeyCertSign,
        KeyUsagePurpose::CrlSign,
    ];
    ca_params.not_before = date_time_ymd(ca_year, ca_month, ca_day);
    ca_params.not_after = date_time_ymd(ca_end_year, ca_end_month, ca_end_day);

    let ca_cert = ca_params
        .self_signed(&ca_key)
        .map_err(|err| NetError::P2p(format!("failed to create cluster CA certificate: {err}")))?;
    let ca_cert_der = ca_cert.der().to_vec();
    let ca_key_der = ca_key.serialize_der();
    let issuer = Issuer::new(ca_params, &ca_key);

    let mut nodes = Vec::with_capacity(node_specs.len());
    for (index, spec) in node_specs.iter().enumerate() {
        let node_label = format!("node {}", index + 1);
        let ((year, month, day), (end_year, end_month, end_day)) =
            validity_bounds(spec.validity_days)?;
        let node_key = generate_p256_key(&node_label)?;
        let mut params = CertificateParams::default();
        params.distinguished_name = distinguished_name(&spec.common_name);
        params.subject_alt_names = build_subject_alt_names(spec)?;
        params.is_ca = IsCa::ExplicitNoCa;
        params.key_usages = vec![
            KeyUsagePurpose::DigitalSignature,
            KeyUsagePurpose::KeyEncipherment,
        ];
        params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
        params.not_before = date_time_ymd(year, month, day);
        params.not_after = date_time_ymd(end_year, end_month, end_day);
        params.use_authority_key_identifier_extension = true;

        let node_cert = params.signed_by(&node_key, &issuer).map_err(|err| {
            NetError::P2p(format!(
                "failed to issue certificate for {node_label}: {err}"
            ))
        })?;
        nodes.push(NodeCertBundle {
            cert_chain_der: vec![node_cert.der().to_vec(), ca_cert_der.clone()],
            private_key_der: node_key.serialize_der(),
        });
    }

    Ok(ClusterCertBundle {
        ca_cert_der,
        ca_key_der,
        nodes,
    })
}

fn validate_common_name(label: &str, common_name: &str) -> NetResult<()> {
    if common_name.trim().is_empty() {
        return Err(NetError::P2p(format!(
            "{label} certificate common name must not be empty"
        )));
    }
    Ok(())
}

fn validate_validity_days(label: &str, validity_days: u32) -> NetResult<()> {
    if validity_days == 0 || validity_days > MAX_VALIDITY_DAYS {
        return Err(NetError::P2p(format!(
            "{label} certificate validity_days must be within 1..={MAX_VALIDITY_DAYS} (got {validity_days})"
        )));
    }
    Ok(())
}

fn distinguished_name(common_name: &str) -> DistinguishedName {
    let mut dn = DistinguishedName::new();
    dn.push(DnType::CommonName, common_name.trim());
    dn
}

fn build_subject_alt_names(spec: &NodeCertSpec) -> NetResult<Vec<SanType>> {
    let mut sans = Vec::with_capacity(spec.dns_names.len() + spec.ip_addrs.len());
    for dns in &spec.dns_names {
        let trimmed = dns.trim();
        let ia5 = Ia5String::try_from(trimmed).map_err(|err| {
            NetError::P2p(format!(
                "invalid node certificate DNS SAN `{trimmed}`: {err}"
            ))
        })?;
        sans.push(SanType::DnsName(ia5));
    }
    for raw_ip in &spec.ip_addrs {
        let trimmed = raw_ip.trim();
        let addr: IpAddr = trimmed.parse().map_err(|err| {
            NetError::P2p(format!(
                "invalid node certificate IP SAN `{trimmed}`: {err}"
            ))
        })?;
        sans.push(SanType::IpAddress(addr));
    }
    Ok(sans)
}

fn generate_p256_key(label: &str) -> NetResult<KeyPair> {
    KeyPair::generate_for(&PKCS_ECDSA_P256_SHA256).map_err(|err| {
        NetError::P2p(format!(
            "failed to generate ECDSA P-256 key for {label}: {err}"
        ))
    })
}

/// Compute UTC `(year, month, day)` bounds for a certificate valid from today's UTC
/// midnight for `validity_days` days.
fn validity_bounds(validity_days: u32) -> NetResult<(DateYmd, DateYmd)> {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs());
    let today = i64::try_from(seconds / SECONDS_PER_DAY)
        .map_err(|_| NetError::P2p("system clock day count exceeds supported range".into()))?;
    let end = today.checked_add(i64::from(validity_days)).ok_or_else(|| {
        NetError::P2p("certificate validity end date overflows supported range".into())
    })?;
    Ok((civil_from_days(today), civil_from_days(end)))
}

/// Convert days since the Unix epoch to a proleptic Gregorian `(year, month, day)`.
///
/// Uses the civil-from-days algorithm from Howard Hinnant's chrono-compatible date math.
fn civil_from_days(days_since_epoch: i64) -> DateYmd {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = year + i64::from(month <= 2);
    (year as i32, month as u8, day as u8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p2p::quic_transport::{QuicP2pTransport, QuicTransportConfig};
    use crate::p2p::transport::P2pTransport;

    fn spec(common_name: &str) -> NodeCertSpec {
        NodeCertSpec {
            common_name: common_name.to_owned(),
            dns_names: vec!["localhost".to_owned(), "node.local".to_owned()],
            ip_addrs: vec!["127.0.0.1".to_owned()],
            validity_days: 30,
        }
    }

    fn quic_config(node: &NodeCertBundle, ca_cert: &[u8]) -> QuicTransportConfig {
        QuicTransportConfig {
            bind_addr: "127.0.0.1:0".to_owned(),
            server_name: "localhost".to_owned(),
            cert_chain_der: node.cert_chain_der.clone(),
            private_key_der: node.private_key_der.clone(),
            root_certs_der: vec![ca_cert.to_vec()],
            max_frame_bytes: 1024 * 1024,
            recv_timeout_ms: 10_000,
            connect_timeout_ms: 10_000,
        }
    }

    #[test]
    fn generate_cluster_produces_distinct_chains_keys_and_redacted_debug() {
        let specs = vec![spec("node-a"), spec("node-b")];
        let bundle = generate_cluster("BitOS Test CA", 30, &specs).unwrap();

        assert_ne!(bundle.ca_cert_der.len(), 0);
        assert_ne!(bundle.ca_key_der.len(), 0);
        assert_eq!(bundle.nodes.len(), 2);
        for node in &bundle.nodes {
            assert_eq!(node.cert_chain_der.len(), 2);
            assert_ne!(node.cert_chain_der[0].len(), 0);
            assert_ne!(node.cert_chain_der[1].len(), 0);
            assert_ne!(node.cert_chain_der[0], node.cert_chain_der[1]);
            assert_eq!(node.cert_chain_der[1], bundle.ca_cert_der);
            assert_ne!(node.private_key_der, bundle.ca_key_der);
            assert_ne!(node.private_key_der.len(), 0);
        }
        assert_ne!(
            bundle.nodes[0].private_key_der,
            bundle.nodes[1].private_key_der
        );
        assert_ne!(
            bundle.nodes[0].cert_chain_der[0],
            bundle.nodes[1].cert_chain_der[0]
        );
        assert_ne!(bundle.nodes[0].cert_chain_der[0], bundle.ca_cert_der);

        let debug = format!("{bundle:?}");
        assert!(debug.contains("redacted"), "debug={debug}");
        assert!(debug.contains("ClusterCertBundle"), "debug={debug}");
        assert!(debug.contains("NodeCertBundle"), "debug={debug}");
    }

    #[test]
    fn validate_and_generate_reject_invalid_inputs() {
        assert!(matches!(
            validate_node_spec(&NodeCertSpec::default()),
            Ok(())
        ));

        let blank_ca_name_err = generate_cluster("   ", 30, &[spec("node-a")]).unwrap_err();
        assert!(matches!(blank_ca_name_err, NetError::P2p(_)));

        let empty_nodes = generate_cluster("CA", 30, &[]).unwrap_err();
        assert!(matches!(empty_nodes, NetError::P2p(_)));

        let zero_ca_days = generate_cluster("CA", 0, &[spec("node-a")]).unwrap_err();
        assert!(matches!(zero_ca_days, NetError::P2p(_)));

        let excessive_ca_days =
            generate_cluster("CA", MAX_VALIDITY_DAYS + 1, &[spec("node-a")]).unwrap_err();
        assert!(matches!(excessive_ca_days, NetError::P2p(_)));

        let empty_cn_spec = NodeCertSpec {
            common_name: "  ".to_owned(),
            ..spec("node-a")
        };
        assert!(matches!(
            validate_node_spec(&empty_cn_spec),
            Err(NetError::P2p(_))
        ));

        let no_sans = NodeCertSpec {
            dns_names: Vec::new(),
            ip_addrs: Vec::new(),
            ..spec("node-a")
        };
        assert!(matches!(
            validate_node_spec(&no_sans),
            Err(NetError::P2p(_))
        ));

        let bad_ip = NodeCertSpec {
            ip_addrs: vec!["not-an-ip".to_owned()],
            ..spec("node-a")
        };
        assert!(matches!(validate_node_spec(&bad_ip), Err(NetError::P2p(_))));

        let blank_dns = NodeCertSpec {
            dns_names: vec![" ".to_owned()],
            ..spec("node-a")
        };
        assert!(matches!(
            validate_node_spec(&blank_dns),
            Err(NetError::P2p(_))
        ));

        let zero_days = NodeCertSpec {
            validity_days: 0,
            ..spec("node-a")
        };
        assert!(matches!(
            validate_node_spec(&zero_days),
            Err(NetError::P2p(_))
        ));

        let excessive_days = NodeCertSpec {
            validity_days: MAX_VALIDITY_DAYS + 1,
            ..spec("node-a")
        };
        assert!(matches!(
            validate_node_spec(&excessive_days),
            Err(NetError::P2p(_))
        ));

        assert!(generate_cluster("CA", 30, &[bad_ip]).is_err());
    }

    #[test]
    fn civil_from_days_matches_known_dates() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(11_017), (2000, 3, 1));
        assert_eq!(civil_from_days(19_723), (2024, 1, 1));
        assert_eq!(civil_from_days(20_454), (2026, 1, 1));
    }

    #[test]
    fn generated_certificates_negotiate_quic_and_exchange_frames() {
        let bundle = generate_cluster("localhost", 30, &[spec("localhost"), spec("localhost")])
            .expect("cluster generation");
        let node_a = QuicP2pTransport::bind(
            "cert-node-a",
            quic_config(&bundle.nodes[0], &bundle.ca_cert_der),
        )
        .expect("bind node-a");
        let node_b = QuicP2pTransport::bind(
            "cert-node-b",
            quic_config(&bundle.nodes[1], &bundle.ca_cert_der),
        )
        .expect("bind node-b");

        let ticket_b = node_b.ticket().expect("node-b ticket");
        node_a.register_ticket(&ticket_b).expect("register peer");

        let payload = b"cluster-cert-frame".to_vec();
        node_a
            .send_frame("cert-node-b", 11, &payload)
            .expect("send frame");
        let received = node_b.recv_frame("cert-node-b", 11).expect("recv frame");
        assert_eq!(received, payload);

        // A short recv timeout is respected by generated configs.
        let mut quick = quic_config(&bundle.nodes[1], &bundle.ca_cert_der);
        quick.recv_timeout_ms = 100;
        quick.connect_timeout_ms = 1_000;
        let quiet = QuicP2pTransport::bind("cert-quiet", quick).expect("bind quiet node");
        let err = quiet.recv_frame("cert-quiet", 99).unwrap_err();
        assert!(matches!(err, NetError::Timeout { .. }));
    }
}
