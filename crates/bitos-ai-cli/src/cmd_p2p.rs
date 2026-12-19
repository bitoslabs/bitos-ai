//! `bitos-ai p2p keygen` — turnkey QUIC P2P cluster certificate generation.

use crate::cli::P2pAction;

/// Dispatch `bitos-ai p2p` subcommands (keygen requires the `p2p-quic` Cargo feature).
#[cfg(not(feature = "p2p-quic"))]
pub fn run_p2p_action(action: &P2pAction) -> anyhow::Result<()> {
    match action {
        P2pAction::Keygen(_) => anyhow::bail!(
            "`bitos-ai p2p keygen` requires rebuilding `bitos-ai` with `--features p2p-quic`"
        ),
    }
}

/// Dispatch `bitos-ai p2p` subcommands.
#[cfg(feature = "p2p-quic")]
pub fn run_p2p_action(action: &P2pAction) -> anyhow::Result<()> {
    match action {
        P2pAction::Keygen(args) => keygen::run(args),
    }
}

#[cfg(feature = "p2p-quic")]
mod keygen {
    use std::fs;
    use std::io::{self, Write};
    use std::path::{Path, PathBuf};

    #[cfg(unix)]
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

    use anyhow::{Context, Result, bail, ensure};
    use bitos_ai_net::p2p::{ClusterCertBundle, NodeCertSpec, generate_cluster};
    use serde::Serialize;

    use crate::cli::P2pKeygenArgs;

    const MAX_NODES: usize = 64;
    const CA_CERT_FILE: &str = "ca_cert.der";
    const CA_KEY_FILE: &str = "ca_key.der";

    #[derive(Debug, Clone, PartialEq, Eq, Serialize)]
    struct KeygenNodeSummary {
        index: usize,
        cert: String,
        key: String,
    }

    #[derive(Debug, Clone, PartialEq, Eq, Serialize)]
    struct KeygenSummary {
        output: String,
        common_name: String,
        days: u32,
        node_count: usize,
        ca_cert: String,
        ca_key: String,
        nodes: Vec<KeygenNodeSummary>,
    }

    pub(super) fn run(args: &P2pKeygenArgs) -> Result<()> {
        let stdout = io::stdout();
        let mut lock = stdout.lock();
        run_with_writer(args, &mut lock)
    }

    pub(super) fn run_with_writer<W: Write>(args: &P2pKeygenArgs, out: &mut W) -> Result<()> {
        let (common_name, node_specs) = build_node_specs(args)?;
        let bundle = generate_cluster(args.ca_name.trim(), args.days, &node_specs)
            .map_err(|err| anyhow::anyhow!("failed to generate cluster certificates: {err}"))?;

        let ca_cert_path = args.output.join(CA_CERT_FILE);
        let ca_key_path = args.output.join(CA_KEY_FILE);
        let node_paths: Vec<(PathBuf, PathBuf)> = (1..=bundle.nodes.len())
            .map(|index| {
                (
                    args.output.join(format!("node_{index}_cert.der")),
                    args.output.join(format!("node_{index}_key.der")),
                )
            })
            .collect();

        if !args.force {
            precheck_existing_files(&ca_cert_path, &ca_key_path, &node_paths)?;
        }

        fs::create_dir_all(&args.output).with_context(|| {
            format!(
                "failed to create output directory {}",
                args.output.display()
            )
        })?;
        write_cluster_files(
            &ca_cert_path,
            &ca_key_path,
            &node_paths,
            &bundle,
            args.force,
        )?;
        write_summary_output(
            args,
            out,
            &common_name,
            &ca_cert_path,
            &ca_key_path,
            &node_paths,
        )
    }

    fn build_node_specs(args: &P2pKeygenArgs) -> Result<(String, Vec<NodeCertSpec>)> {
        ensure!(
            (1..=MAX_NODES).contains(&args.nodes),
            "invalid --nodes: must be within 1..={MAX_NODES} (got {})",
            args.nodes
        );

        let common_name = args.common_name.trim().to_owned();
        if common_name.is_empty() {
            bail!("--common-name must not be empty");
        }
        if args.ca_name.trim().is_empty() {
            bail!("--ca-name must not be empty");
        }
        let dns_names = parse_csv(&args.dns);
        let ip_addrs = parse_csv(&args.ip);
        if dns_names.is_empty() && ip_addrs.is_empty() {
            bail!("at least one --dns or --ip subject alternative name is required");
        }

        let specs = (0..args.nodes)
            .map(|_| NodeCertSpec {
                common_name: common_name.clone(),
                dns_names: dns_names.clone(),
                ip_addrs: ip_addrs.clone(),
                validity_days: args.days,
            })
            .collect();
        Ok((common_name, specs))
    }

    /// Pre-check every target so a refusal never leaves partially written files.
    fn precheck_existing_files(
        ca_cert_path: &Path,
        ca_key_path: &Path,
        node_paths: &[(PathBuf, PathBuf)],
    ) -> Result<()> {
        let mut candidates = Vec::with_capacity(2 + node_paths.len() * 2);
        candidates.push(ca_cert_path);
        candidates.push(ca_key_path);
        for (cert_path, key_path) in node_paths {
            candidates.push(cert_path.as_path());
            candidates.push(key_path.as_path());
        }
        for path in candidates {
            let exists = path
                .try_exists()
                .with_context(|| format!("failed to inspect {}", path.display()))?;
            if exists {
                bail!(
                    "refusing to overwrite existing file {} (pass --force to replace)",
                    path.display()
                );
            }
        }
        Ok(())
    }

    fn write_cluster_files(
        ca_cert_path: &Path,
        ca_key_path: &Path,
        node_paths: &[(PathBuf, PathBuf)],
        bundle: &ClusterCertBundle,
        force: bool,
    ) -> Result<()> {
        write_der_file(ca_cert_path, &bundle.ca_cert_der, force, false)?;
        write_der_file(ca_key_path, &bundle.ca_key_der, force, true)?;
        for (index, (node, (cert_path, key_path))) in
            bundle.nodes.iter().zip(node_paths).enumerate()
        {
            let leaf_der = node.cert_chain_der.first().ok_or_else(|| {
                anyhow::anyhow!(
                    "generated node {} bundle is missing a leaf certificate",
                    index + 1
                )
            })?;
            write_der_file(cert_path, leaf_der, force, false)?;
            write_der_file(key_path, &node.private_key_der, force, true)?;
        }
        Ok(())
    }

    fn write_summary_output<W: Write>(
        args: &P2pKeygenArgs,
        out: &mut W,
        common_name: &str,
        ca_cert_path: &Path,
        ca_key_path: &Path,
        node_paths: &[(PathBuf, PathBuf)],
    ) -> Result<()> {
        if args.json {
            let summary = KeygenSummary {
                output: args.output.display().to_string(),
                common_name: common_name.to_owned(),
                days: args.days,
                node_count: node_paths.len(),
                ca_cert: ca_cert_path.display().to_string(),
                ca_key: ca_key_path.display().to_string(),
                nodes: node_paths
                    .iter()
                    .enumerate()
                    .map(|(idx, (cert_path, key_path))| KeygenNodeSummary {
                        index: idx + 1,
                        cert: cert_path.display().to_string(),
                        key: key_path.display().to_string(),
                    })
                    .collect(),
            };
            let json = serde_json::to_string_pretty(&summary)
                .context("failed to serialize p2p keygen summary")?;
            writeln!(out, "{json}").context("failed to write command output")?;
            return Ok(());
        }

        writeln!(
            out,
            "Generated cluster certificates for {} node(s) in {}",
            node_paths.len(),
            args.output.display()
        )
        .context("failed to write command output")?;
        writeln!(out, "CA cert: {}", ca_cert_path.display())
            .context("failed to write command output")?;
        writeln!(out, "CA key: {} (keep private)", ca_key_path.display())
            .context("failed to write command output")?;
        for (idx, (cert_path, key_path)) in node_paths.iter().enumerate() {
            writeln!(
                out,
                "Node {}: {} / {}",
                idx + 1,
                cert_path.display(),
                key_path.display()
            )
            .context("failed to write command output")?;
        }
        writeln!(
            out,
            "Suggested worker flags (node cert chain = node cert + CA cert):"
        )
        .context("failed to write command output")?;
        for (idx, (cert_path, key_path)) in node_paths.iter().enumerate() {
            writeln!(
                out,
                "  node_{}: --p2p-cert {},{ca} --p2p-key {} --p2p-ca {ca} --p2p-server-name {common_name}",
                idx + 1,
                cert_path.display(),
                key_path.display(),
                ca = ca_cert_path.display(),
            )
            .context("failed to write command output")?;
        }
        Ok(())
    }

    fn parse_csv(raw: &str) -> Vec<String> {
        raw.split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .map(ToOwned::to_owned)
            .collect()
    }

    fn write_der_file(path: &Path, bytes: &[u8], force: bool, secret: bool) -> Result<()> {
        if bytes.is_empty() {
            bail!("refusing to write empty DER file {}", path.display());
        }
        let mut options = fs::OpenOptions::new();
        options.write(true);
        if force {
            options.create(true).truncate(true);
        } else {
            options.create_new(true);
        }
        #[cfg(unix)]
        options.mode(if secret { 0o600 } else { 0o644 });

        let mut file = options
            .open(path)
            .with_context(|| format!("failed to open {} for writing", path.display()))?;
        file.write_all(bytes)
            .with_context(|| format!("failed to write {}", path.display()))?;
        file.flush()
            .with_context(|| format!("failed to flush {}", path.display()))?;
        #[cfg(unix)]
        {
            let mode = if secret { 0o600 } else { 0o644 };
            fs::set_permissions(path, fs::Permissions::from_mode(mode))
                .with_context(|| format!("failed to set permissions on {}", path.display()))?;
        }
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use std::time::{SystemTime, UNIX_EPOCH};

        use super::*;

        fn temp_dir(label: &str) -> PathBuf {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "bitos-cli-p2p-{label}-{}-{nanos}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).unwrap();
            dir
        }

        fn base_args(output: PathBuf) -> P2pKeygenArgs {
            P2pKeygenArgs {
                output,
                nodes: 1,
                common_name: "localhost".to_owned(),
                dns: "localhost".to_owned(),
                ip: "127.0.0.1".to_owned(),
                days: 3_650,
                ca_name: "BitOS Cluster CA".to_owned(),
                force: false,
                json: false,
            }
        }

        fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
            !needle.is_empty()
                && haystack
                    .windows(needle.len())
                    .any(|window| window == needle)
        }

        #[test]
        fn keygen_writes_expected_files_with_secure_permissions() {
            let root = temp_dir("files");
            let out_dir = root.join("certs");
            let mut args = base_args(out_dir.clone());
            args.nodes = 2;
            args.days = 30;
            let mut output = Vec::new();
            run_with_writer(&args, &mut output).unwrap();

            let ca_cert = out_dir.join("ca_cert.der");
            let ca_key = out_dir.join("ca_key.der");
            let node_1_cert = out_dir.join("node_1_cert.der");
            let node_1_key = out_dir.join("node_1_key.der");
            let node_2_cert = out_dir.join("node_2_cert.der");
            let node_2_key = out_dir.join("node_2_key.der");
            for path in [
                &ca_cert,
                &ca_key,
                &node_1_cert,
                &node_1_key,
                &node_2_cert,
                &node_2_key,
            ] {
                assert!(path.exists(), "missing {}", path.display());
                assert!(
                    fs::metadata(path).unwrap().len() > 0,
                    "empty {}",
                    path.display()
                );
            }

            #[cfg(unix)]
            {
                for secret in [&ca_key, &node_1_key, &node_2_key] {
                    let mode = fs::metadata(secret).unwrap().permissions().mode() & 0o777;
                    assert_eq!(mode, 0o600, "unexpected key mode for {}", secret.display());
                }
                for cert in [&ca_cert, &node_1_cert, &node_2_cert] {
                    let mode = fs::metadata(cert).unwrap().permissions().mode() & 0o777;
                    assert_eq!(mode, 0o644, "unexpected cert mode for {}", cert.display());
                }
            }

            let rendered = String::from_utf8_lossy(&output);
            assert!(
                rendered.contains("Generated cluster certificates for 2 node(s)"),
                "{rendered}"
            );
            assert!(rendered.contains("keep private"), "{rendered}");
            assert!(rendered.contains("Node 1:"), "{rendered}");
            assert!(rendered.contains("Node 2:"), "{rendered}");
            assert!(rendered.contains("--p2p-cert"), "{rendered}");
            assert!(rendered.contains("--p2p-key"), "{rendered}");
            assert!(rendered.contains("--p2p-ca"), "{rendered}");
            assert!(
                rendered.contains("--p2p-server-name localhost"),
                "{rendered}"
            );

            let ca_cert_bytes = fs::read(&ca_cert).unwrap();
            let node_1_cert_bytes = fs::read(&node_1_cert).unwrap();
            let node_2_cert_bytes = fs::read(&node_2_cert).unwrap();
            assert_ne!(node_1_cert_bytes, ca_cert_bytes);
            assert_ne!(node_1_cert_bytes, node_2_cert_bytes);
            let ca_key_bytes = fs::read(&ca_key).unwrap();
            let node_1_key_bytes = fs::read(&node_1_key).unwrap();
            let node_2_key_bytes = fs::read(&node_2_key).unwrap();
            assert_ne!(node_1_key_bytes, node_2_key_bytes);
            assert_ne!(node_1_key_bytes, ca_key_bytes);

            // Key material must never appear in command output.
            for secret in [&ca_key_bytes, &node_1_key_bytes, &node_2_key_bytes] {
                assert!(!contains_subslice(&output, secret));
            }

            let _ = fs::remove_dir_all(&root);
        }

        #[test]
        fn keygen_refuses_overwrite_without_force_and_force_replaces() {
            let root = temp_dir("overwrite");
            let out_dir = root.join("certs");
            let mut args = base_args(out_dir.clone());
            let mut output = Vec::new();
            run_with_writer(&args, &mut output).unwrap();

            let ca_cert_path = out_dir.join("ca_cert.der");
            let node_1_cert_path = out_dir.join("node_1_cert.der");
            let ca_cert_before = fs::read(&ca_cert_path).unwrap();
            let node_1_cert_before = fs::read(&node_1_cert_path).unwrap();

            args.nodes = 2;
            let mut refused = Vec::new();
            let err = run_with_writer(&args, &mut refused).unwrap_err();
            assert!(
                format!("{err:#}").contains("--force"),
                "unexpected error: {err:#}"
            );
            assert!(!out_dir.join("node_2_cert.der").exists());
            assert!(!out_dir.join("node_2_key.der").exists());
            assert_eq!(fs::read(&ca_cert_path).unwrap(), ca_cert_before);
            assert_eq!(fs::read(&node_1_cert_path).unwrap(), node_1_cert_before);

            args.force = true;
            let mut forced = Vec::new();
            run_with_writer(&args, &mut forced).unwrap();
            assert!(out_dir.join("node_2_cert.der").exists());
            assert!(out_dir.join("node_2_key.der").exists());
            assert_ne!(fs::read(&ca_cert_path).unwrap(), ca_cert_before);
            assert_ne!(fs::read(&node_1_cert_path).unwrap(), node_1_cert_before);

            let _ = fs::remove_dir_all(&root);
        }

        #[test]
        fn keygen_json_summary_lists_paths_without_key_material() {
            let root = temp_dir("json");
            let out_dir = root.join("certs");
            let mut args = base_args(out_dir.clone());
            args.nodes = 2;
            args.days = 14;
            args.json = true;
            let mut output = Vec::new();
            run_with_writer(&args, &mut output).unwrap();

            let summary: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(summary["node_count"], 2);
            assert_eq!(summary["days"], 14);
            assert_eq!(summary["common_name"], "localhost");
            assert_eq!(
                summary["ca_cert"].as_str(),
                Some(out_dir.join("ca_cert.der").display().to_string().as_str())
            );
            assert_eq!(
                summary["ca_key"].as_str(),
                Some(out_dir.join("ca_key.der").display().to_string().as_str())
            );
            let nodes = summary["nodes"].as_array().unwrap();
            assert_eq!(nodes.len(), 2);
            assert_eq!(
                nodes[0]["cert"].as_str(),
                Some(
                    out_dir
                        .join("node_1_cert.der")
                        .display()
                        .to_string()
                        .as_str()
                )
            );
            assert_eq!(
                nodes[1]["key"].as_str(),
                Some(
                    out_dir
                        .join("node_2_key.der")
                        .display()
                        .to_string()
                        .as_str()
                )
            );

            for key_file in ["ca_key.der", "node_1_key.der", "node_2_key.der"] {
                let key_bytes = fs::read(out_dir.join(key_file)).unwrap();
                assert!(
                    !contains_subslice(&output, &key_bytes),
                    "JSON output leaked {key_file}"
                );
            }

            let _ = fs::remove_dir_all(&root);
        }

        #[test]
        fn keygen_rejects_invalid_args_before_creating_output_dir() {
            type MutateArgs = fn(&mut P2pKeygenArgs);
            let root = temp_dir("invalid");
            let cases: [(&str, MutateArgs); 6] = [
                ("nodes-zero", |args| args.nodes = 0),
                ("nodes-too-many", |args| args.nodes = MAX_NODES + 1),
                ("days-zero", |args| args.days = 0),
                ("days-too-many", |args| args.days = 36_501),
                ("invalid-ip", |args| args.ip = "not-an-ip".to_owned()),
                ("no-sans", |args| {
                    args.dns = " , ".to_owned();
                    args.ip = " ".to_owned();
                }),
            ];
            for (label, configure) in cases {
                let out_dir = root.join(format!("out-{label}"));
                let mut args = base_args(out_dir.clone());
                configure(&mut args);
                let mut output = Vec::new();
                let err = run_with_writer(&args, &mut output).unwrap_err();
                assert!(
                    !out_dir.exists(),
                    "{label}: output directory must not be created ({err:#})"
                );
            }

            let blank_name_out = root.join("out-blank-name");
            let mut blank_name = base_args(blank_name_out.clone());
            blank_name.common_name = "   ".to_owned();
            assert!(run_with_writer(&blank_name, &mut Vec::new()).is_err());
            assert!(!blank_name_out.exists());

            let blank_ca_out = root.join("out-blank-ca");
            let mut blank_ca = base_args(blank_ca_out.clone());
            blank_ca.ca_name = " ".to_owned();
            assert!(run_with_writer(&blank_ca, &mut Vec::new()).is_err());
            assert!(!blank_ca_out.exists());

            let _ = fs::remove_dir_all(&root);
        }

        #[test]
        fn keygen_files_bind_quic_transports_and_exchange_frames() {
            use bitos_ai_net::p2p::{P2pTransport, QuicP2pTransport, QuicTransportConfig};

            let root = temp_dir("e2e");
            let out_dir = root.join("certs");
            let mut args = base_args(out_dir.clone());
            args.nodes = 2;
            args.days = 30;
            run_with_writer(&args, &mut Vec::new()).unwrap();

            let ca_cert = fs::read(out_dir.join("ca_cert.der")).unwrap();
            let node_1_cert = fs::read(out_dir.join("node_1_cert.der")).unwrap();
            let node_1_key = fs::read(out_dir.join("node_1_key.der")).unwrap();
            let node_2_cert = fs::read(out_dir.join("node_2_cert.der")).unwrap();
            let node_2_key = fs::read(out_dir.join("node_2_key.der")).unwrap();

            let config = |cert: Vec<u8>, key: Vec<u8>| QuicTransportConfig {
                bind_addr: "127.0.0.1:0".to_owned(),
                server_name: "localhost".to_owned(),
                cert_chain_der: vec![cert, ca_cert.clone()],
                private_key_der: key,
                root_certs_der: vec![ca_cert.clone()],
                max_frame_bytes: 1024 * 1024,
                recv_timeout_ms: 10_000,
                connect_timeout_ms: 10_000,
            };
            let node_a =
                QuicP2pTransport::bind("keygen-node-a", config(node_1_cert, node_1_key)).unwrap();
            let node_b =
                QuicP2pTransport::bind("keygen-node-b", config(node_2_cert, node_2_key)).unwrap();

            let ticket_b = node_b.ticket().unwrap();
            let encoded = ticket_b.encode();
            assert_eq!(
                bitos_ai_net::p2p::P2pTicket::decode(&encoded).unwrap(),
                ticket_b
            );
            node_a.register_ticket(&ticket_b).unwrap();

            let payload = b"generated-cert-frame".to_vec();
            node_a.send_frame("keygen-node-b", 21, &payload).unwrap();
            let received = node_b.recv_frame("keygen-node-b", 21).unwrap();
            assert_eq!(received, payload);

            let _ = fs::remove_dir_all(&root);
        }
    }
}

#[cfg(not(feature = "p2p-quic"))]
#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::cli::P2pKeygenArgs;

    #[test]
    fn keygen_requires_p2p_quic_feature() {
        let args = P2pKeygenArgs {
            output: PathBuf::from("unused"),
            nodes: 1,
            common_name: "localhost".to_owned(),
            dns: "localhost".to_owned(),
            ip: "127.0.0.1".to_owned(),
            days: 3_650,
            ca_name: "BitOS Cluster CA".to_owned(),
            force: false,
            json: false,
        };
        let err = run_p2p_action(&P2pAction::Keygen(args)).unwrap_err();
        let rendered = format!("{err:#}");
        assert!(
            rendered.contains("p2p-quic"),
            "unexpected error: {rendered}"
        );
    }
}
