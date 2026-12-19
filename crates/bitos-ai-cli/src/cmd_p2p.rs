//! `bitos-ai p2p` — QUIC P2P cluster certificates and Nostr ticket signaling.

use crate::cli::P2pAction;

/// Dispatch `bitos-ai p2p` subcommands (keygen requires the `p2p-quic` Cargo feature).
#[cfg(not(feature = "p2p-quic"))]
pub fn run_p2p_action(action: &P2pAction) -> anyhow::Result<()> {
    match action {
        P2pAction::Keygen(_) => anyhow::bail!(
            "`bitos-ai p2p keygen` requires rebuilding `bitos-ai` with `--features p2p-quic`"
        ),
        P2pAction::Signal(args) => signal::run_signal(args),
        P2pAction::Discover(args) => signal::run_discover(args),
    }
}

/// Dispatch `bitos-ai p2p` subcommands.
#[cfg(feature = "p2p-quic")]
pub fn run_p2p_action(action: &P2pAction) -> anyhow::Result<()> {
    match action {
        P2pAction::Keygen(args) => keygen::run(args),
        P2pAction::Signal(args) => signal::run_signal(args),
        P2pAction::Discover(args) => signal::run_discover(args),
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

    use crate::cli::{P2pKeygenArgs, PemFormatArg};

    const MAX_NODES: usize = 64;
    const PEM_LINE_WIDTH: usize = 64;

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

        let extension = format_extension(args.format);
        let ca_cert_path = args.output.join(format!("ca_cert.{extension}"));
        let ca_key_path = args.output.join(format!("ca_key.{extension}"));
        let node_paths: Vec<(PathBuf, PathBuf)> = (1..=bundle.nodes.len())
            .map(|index| {
                (
                    args.output.join(format!("node_{index}_cert.{extension}")),
                    args.output.join(format!("node_{index}_key.{extension}")),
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
            args.format,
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

    const fn format_extension(format: PemFormatArg) -> &'static str {
        match format {
            PemFormatArg::Der => "der",
            PemFormatArg::Pem => "pem",
        }
    }

    /// Wrap DER bytes in a PEM block (`CERTIFICATE` or `PRIVATE KEY`) at 64 columns.
    fn encode_pem(label: &str, der: &[u8]) -> Vec<u8> {
        let encoded = data_encoding::BASE64.encode(der);
        let mut pem = Vec::with_capacity(encoded.len() + encoded.len() / PEM_LINE_WIDTH + 64);
        pem.extend_from_slice(b"-----BEGIN ");
        pem.extend_from_slice(label.as_bytes());
        pem.extend_from_slice(b"-----\n");
        for chunk in encoded.as_bytes().chunks(PEM_LINE_WIDTH) {
            pem.extend_from_slice(chunk);
            pem.push(b'\n');
        }
        pem.extend_from_slice(b"-----END ");
        pem.extend_from_slice(label.as_bytes());
        pem.extend_from_slice(b"-----\n");
        pem
    }

    fn encode_material(der: &[u8], label: &str, format: PemFormatArg) -> Vec<u8> {
        match format {
            PemFormatArg::Der => der.to_vec(),
            PemFormatArg::Pem => encode_pem(label, der),
        }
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
        format: PemFormatArg,
        force: bool,
    ) -> Result<()> {
        let ca_cert = encode_material(&bundle.ca_cert_der, "CERTIFICATE", format);
        let ca_key = encode_material(&bundle.ca_key_der, "PRIVATE KEY", format);
        write_material_file(ca_cert_path, &ca_cert, force, false)?;
        write_material_file(ca_key_path, &ca_key, force, true)?;
        for (index, (node, (cert_path, key_path))) in
            bundle.nodes.iter().zip(node_paths).enumerate()
        {
            let leaf_der = node.cert_chain_der.first().ok_or_else(|| {
                anyhow::anyhow!(
                    "generated node {} bundle is missing a leaf certificate",
                    index + 1
                )
            })?;
            let cert = encode_material(leaf_der, "CERTIFICATE", format);
            let key = encode_material(&node.private_key_der, "PRIVATE KEY", format);
            write_material_file(cert_path, &cert, force, false)?;
            write_material_file(key_path, &key, force, true)?;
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

    fn write_material_file(path: &Path, bytes: &[u8], force: bool, secret: bool) -> Result<()> {
        if bytes.is_empty() {
            bail!("refusing to write empty file {}", path.display());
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
                format: PemFormatArg::Der,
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

        /// Verify PEM envelope, 64-column wrapping, and base64 body; return decoded DER.
        fn decode_pem_file(path: &Path, begin: &str, end: &str) -> Vec<u8> {
            let text = fs::read_to_string(path).unwrap();
            assert!(text.ends_with(&format!("{end}\n")), "missing final newline");
            let mut lines = text.lines();
            assert_eq!(lines.next(), Some(begin), "unexpected PEM header");
            let mut body = String::new();
            let mut saw_end = false;
            for line in lines {
                if line == end {
                    saw_end = true;
                    break;
                }
                assert!(
                    !line.is_empty(),
                    "empty PEM body line in {}",
                    path.display()
                );
                assert!(
                    line.len() <= 64,
                    "PEM line exceeds 64 chars in {}: {line}",
                    path.display()
                );
                assert!(
                    line.bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'/' || b == b'='),
                    "non-base64 PEM line in {}: {line}",
                    path.display()
                );
                body.push_str(line);
            }
            assert!(saw_end, "missing PEM end marker in {}", path.display());
            data_encoding::BASE64.decode(body.as_bytes()).unwrap()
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
        #[allow(clippy::too_many_lines)]
        fn keygen_pem_writes_wrapped_pem_files_with_secure_permissions() {
            let root = temp_dir("pem");
            let out_dir = root.join("certs");
            let mut args = base_args(out_dir.clone());
            args.nodes = 2;
            args.format = PemFormatArg::Pem;
            let mut output = Vec::new();
            run_with_writer(&args, &mut output).unwrap();

            let ca_cert = out_dir.join("ca_cert.pem");
            let ca_key = out_dir.join("ca_key.pem");
            let node_1_cert = out_dir.join("node_1_cert.pem");
            let node_1_key = out_dir.join("node_1_key.pem");
            let node_2_cert = out_dir.join("node_2_cert.pem");
            let node_2_key = out_dir.join("node_2_key.pem");
            for path in [
                &ca_cert,
                &ca_key,
                &node_1_cert,
                &node_1_key,
                &node_2_cert,
                &node_2_key,
            ] {
                assert!(path.exists(), "missing {}", path.display());
            }
            for old in ["ca_cert.der", "node_1_cert.der", "node_2_key.der"] {
                assert!(!out_dir.join(old).exists(), "unexpected DER file {old}");
            }

            let ca_cert_der = decode_pem_file(
                &ca_cert,
                "-----BEGIN CERTIFICATE-----",
                "-----END CERTIFICATE-----",
            );
            let ca_key_der = decode_pem_file(
                &ca_key,
                "-----BEGIN PRIVATE KEY-----",
                "-----END PRIVATE KEY-----",
            );
            let node_1_der = decode_pem_file(
                &node_1_cert,
                "-----BEGIN CERTIFICATE-----",
                "-----END CERTIFICATE-----",
            );
            let node_1_key_der = decode_pem_file(
                &node_1_key,
                "-----BEGIN PRIVATE KEY-----",
                "-----END PRIVATE KEY-----",
            );
            let node_2_der = decode_pem_file(
                &node_2_cert,
                "-----BEGIN CERTIFICATE-----",
                "-----END CERTIFICATE-----",
            );
            let node_2_key_der = decode_pem_file(
                &node_2_key,
                "-----BEGIN PRIVATE KEY-----",
                "-----END PRIVATE KEY-----",
            );
            assert_ne!(ca_cert_der, Vec::<u8>::new());
            assert_ne!(node_1_der, Vec::<u8>::new());
            assert_ne!(node_2_der, Vec::<u8>::new());
            assert_ne!(node_1_der, node_2_der);
            assert_ne!(node_1_key_der, node_2_key_der);
            assert_ne!(node_1_key_der, ca_key_der);

            // PEM files parse back through pem_io to the decoded DER bytes.
            assert_eq!(
                crate::pem_io::load_certs(&ca_cert).unwrap(),
                vec![ca_cert_der.clone()]
            );
            assert_eq!(
                crate::pem_io::load_certs(&node_1_cert).unwrap(),
                vec![node_1_der]
            );
            assert_eq!(
                crate::pem_io::load_certs(&node_2_cert).unwrap(),
                vec![node_2_der]
            );
            assert_eq!(crate::pem_io::load_pkcs8_key(&ca_key).unwrap(), ca_key_der);
            assert_eq!(
                crate::pem_io::load_pkcs8_key(&node_1_key).unwrap(),
                node_1_key_der
            );
            assert_eq!(
                crate::pem_io::load_pkcs8_key(&node_2_key).unwrap(),
                node_2_key_der
            );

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
            assert!(rendered.contains("node_1_cert.pem"), "{rendered}");
            assert!(rendered.contains("node_1_key.pem"), "{rendered}");
            assert!(rendered.contains("ca_cert.pem"), "{rendered}");
            assert!(
                rendered.contains(&format!(
                    "--p2p-cert {},{}",
                    node_1_cert.display(),
                    ca_cert.display()
                )),
                "{rendered}"
            );
            assert!(
                rendered.contains(&format!(
                    "--p2p-key {} --p2p-ca {}",
                    node_1_key.display(),
                    ca_cert.display()
                )),
                "{rendered}"
            );

            // Secret PEM material must never appear in command output.
            for key_path in [&ca_key, &node_1_key, &node_2_key] {
                let key_bytes = fs::read(key_path).unwrap();
                assert!(
                    !contains_subslice(&output, &key_bytes),
                    "output leaked {}",
                    key_path.display()
                );
            }

            let _ = fs::remove_dir_all(&root);
        }

        #[test]
        fn keygen_pem_json_summary_lists_pem_paths_without_key_material() {
            let root = temp_dir("pem-json");
            let out_dir = root.join("certs");
            let mut args = base_args(out_dir.clone());
            args.nodes = 2;
            args.format = PemFormatArg::Pem;
            args.json = true;
            let mut output = Vec::new();
            run_with_writer(&args, &mut output).unwrap();

            let summary: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(summary["node_count"], 2);
            assert_eq!(
                summary["ca_cert"].as_str(),
                Some(out_dir.join("ca_cert.pem").display().to_string().as_str())
            );
            assert_eq!(
                summary["ca_key"].as_str(),
                Some(out_dir.join("ca_key.pem").display().to_string().as_str())
            );
            let nodes = summary["nodes"].as_array().unwrap();
            assert_eq!(nodes.len(), 2);
            assert_eq!(
                nodes[0]["cert"].as_str(),
                Some(
                    out_dir
                        .join("node_1_cert.pem")
                        .display()
                        .to_string()
                        .as_str()
                )
            );
            assert_eq!(
                nodes[1]["key"].as_str(),
                Some(
                    out_dir
                        .join("node_2_key.pem")
                        .display()
                        .to_string()
                        .as_str()
                )
            );

            for key_file in ["ca_key.pem", "node_1_key.pem", "node_2_key.pem"] {
                let key_bytes = fs::read(out_dir.join(key_file)).unwrap();
                assert!(
                    !contains_subslice(&output, &key_bytes),
                    "JSON output leaked {key_file}"
                );
            }

            let _ = fs::remove_dir_all(&root);
        }

        #[test]
        fn keygen_pem_overwrite_checks_only_chosen_format_names() {
            let root = temp_dir("pem-overwrite");
            let out_dir = root.join("certs");

            // DER files present in the same directory must not block a PEM run.
            let mut der_args = base_args(out_dir.clone());
            der_args.format = PemFormatArg::Der;
            run_with_writer(&der_args, &mut Vec::new()).unwrap();
            let der_ca_before = fs::read(out_dir.join("ca_cert.der")).unwrap();

            let mut pem_args = base_args(out_dir.clone());
            pem_args.format = PemFormatArg::Pem;
            run_with_writer(&pem_args, &mut Vec::new()).unwrap();
            let pem_ca_before = fs::read(out_dir.join("ca_cert.pem")).unwrap();
            assert_eq!(
                fs::read(out_dir.join("ca_cert.der")).unwrap(),
                der_ca_before
            );

            let err = run_with_writer(&pem_args, &mut Vec::new()).unwrap_err();
            assert!(
                format!("{err:#}").contains("--force"),
                "unexpected error: {err:#}"
            );
            assert_eq!(
                fs::read(out_dir.join("ca_cert.pem")).unwrap(),
                pem_ca_before
            );

            pem_args.force = true;
            run_with_writer(&pem_args, &mut Vec::new()).unwrap();
            assert_ne!(
                fs::read(out_dir.join("ca_cert.pem")).unwrap(),
                pem_ca_before
            );
            assert_eq!(
                fs::read(out_dir.join("ca_cert.der")).unwrap(),
                der_ca_before
            );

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

        fn quic_config(
            cert: Vec<u8>,
            key: Vec<u8>,
            ca_cert: Vec<u8>,
        ) -> bitos_ai_net::p2p::QuicTransportConfig {
            bitos_ai_net::p2p::QuicTransportConfig {
                bind_addr: "127.0.0.1:0".to_owned(),
                server_name: "localhost".to_owned(),
                cert_chain_der: vec![cert, ca_cert.clone()],
                private_key_der: key,
                root_certs_der: vec![ca_cert],
                max_frame_bytes: 1024 * 1024,
                recv_timeout_ms: 10_000,
                connect_timeout_ms: 10_000,
            }
        }

        fn exchange_frame_between_cert_files(
            ca_cert: Vec<u8>,
            node_1_cert: Vec<u8>,
            node_1_key: Vec<u8>,
            node_2_cert: Vec<u8>,
            node_2_key: Vec<u8>,
        ) {
            use bitos_ai_net::p2p::{P2pTicket, P2pTransport, QuicP2pTransport};

            let node_a = QuicP2pTransport::bind(
                "keygen-node-a",
                quic_config(node_1_cert, node_1_key, ca_cert.clone()),
            )
            .unwrap();
            let node_b = QuicP2pTransport::bind(
                "keygen-node-b",
                quic_config(node_2_cert, node_2_key, ca_cert),
            )
            .unwrap();

            let ticket_b = node_b.ticket().unwrap();
            let encoded = ticket_b.encode();
            assert_eq!(P2pTicket::decode(&encoded).unwrap(), ticket_b);
            node_a.register_ticket(&ticket_b).unwrap();

            let payload = b"generated-cert-frame".to_vec();
            node_a.send_frame("keygen-node-b", 21, &payload).unwrap();
            let received = node_b.recv_frame("keygen-node-b", 21).unwrap();
            assert_eq!(received, payload);
        }

        #[test]
        fn keygen_files_bind_quic_transports_and_exchange_frames() {
            let root = temp_dir("e2e");
            let out_dir = root.join("certs");
            let mut args = base_args(out_dir.clone());
            args.nodes = 2;
            args.days = 30;
            run_with_writer(&args, &mut Vec::new()).unwrap();

            exchange_frame_between_cert_files(
                fs::read(out_dir.join("ca_cert.der")).unwrap(),
                fs::read(out_dir.join("node_1_cert.der")).unwrap(),
                fs::read(out_dir.join("node_1_key.der")).unwrap(),
                fs::read(out_dir.join("node_2_cert.der")).unwrap(),
                fs::read(out_dir.join("node_2_key.der")).unwrap(),
            );

            let _ = fs::remove_dir_all(&root);
        }

        #[test]
        fn keygen_pem_files_bind_quic_transports_and_exchange_frames() {
            let root = temp_dir("e2e-pem");
            let out_dir = root.join("certs");
            let mut args = base_args(out_dir.clone());
            args.nodes = 2;
            args.days = 30;
            args.format = PemFormatArg::Pem;
            run_with_writer(&args, &mut Vec::new()).unwrap();

            let load_cert = |name: &str| {
                crate::pem_io::load_certs(&out_dir.join(name))
                    .unwrap()
                    .into_iter()
                    .next()
                    .unwrap()
            };
            let ca_cert = load_cert("ca_cert.pem");
            let node_1_cert = load_cert("node_1_cert.pem");
            let node_2_cert = load_cert("node_2_cert.pem");
            let node_1_key =
                crate::pem_io::load_pkcs8_key(&out_dir.join("node_1_key.pem")).unwrap();
            let node_2_key =
                crate::pem_io::load_pkcs8_key(&out_dir.join("node_2_key.pem")).unwrap();

            exchange_frame_between_cert_files(
                ca_cert,
                node_1_cert,
                node_1_key,
                node_2_cert,
                node_2_key,
            );

            let _ = fs::remove_dir_all(&root);
        }
    }
}

mod signal {
    use std::io::{self, Write};

    use anyhow::{Context, Result, bail};
    use bitos_ai_net::nostr::{NostrKeypair, RelayPool, WebSocketRelayTransport};
    use bitos_ai_net::p2p::{P2pSignal, P2pTicket, poll_p2p_signals, publish_p2p_signal};
    use serde::Serialize;

    use crate::cli::{P2pDiscoverArgs, P2pSignalArgs};

    #[derive(Debug, Clone, PartialEq, Eq, Serialize)]
    struct SignalSummary {
        event_id: String,
        node_id: String,
        direct_addr: Option<String>,
        relay_url: Option<String>,
        target_node: Option<String>,
        publisher_pubkey: String,
    }

    #[derive(Debug, Clone, PartialEq, Eq, Serialize)]
    struct DiscoveredSignalSummary {
        node_id: String,
        direct_addr: Option<String>,
        relay_url: Option<String>,
        target_node: Option<String>,
        publisher_pubkey: String,
        created_at: u64,
        event_id: String,
    }

    impl From<&P2pSignal> for DiscoveredSignalSummary {
        fn from(signal: &P2pSignal) -> Self {
            Self {
                node_id: signal.node_id.clone(),
                direct_addr: signal.ticket.direct_addr.clone(),
                relay_url: signal.ticket.relay_url.clone(),
                target_node: signal.target_node.clone(),
                publisher_pubkey: signal.publisher_pubkey.clone(),
                created_at: signal.created_at,
                event_id: signal.event_id.clone(),
            }
        }
    }

    pub(super) fn run_signal(args: &P2pSignalArgs) -> Result<()> {
        let stdout = io::stdout();
        let mut lock = stdout.lock();
        run_signal_with_writer(args, &mut lock)
    }

    pub(super) fn run_discover(args: &P2pDiscoverArgs) -> Result<()> {
        let stdout = io::stdout();
        let mut lock = stdout.lock();
        run_discover_with_writer(args, &mut lock)
    }

    fn parse_relays(relays: &str) -> Result<Vec<String>> {
        let urls: Vec<String> = relays
            .split(',')
            .map(str::trim)
            .filter(|url| !url.is_empty())
            .map(ToOwned::to_owned)
            .collect();
        if urls.is_empty() {
            bail!("at least one Nostr relay URL is required (comma-separated)");
        }
        Ok(urls)
    }

    fn connect_pool(relays: &str) -> Result<RelayPool<WebSocketRelayTransport>> {
        let relay_urls = parse_relays(relays)?;
        let transport = WebSocketRelayTransport::new(relay_urls.clone())
            .context("failed to initialize Nostr WebSocket relay transport")?;
        RelayPool::new(relay_urls, transport).context("failed to initialize Nostr relay pool")
    }

    fn require_non_empty(field: &str, raw: &str) -> Result<String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            bail!("--{field} must not be empty");
        }
        Ok(trimmed.to_owned())
    }

    fn optional_trimmed(field: &str, raw: Option<&str>) -> Result<Option<String>> {
        match raw {
            None => Ok(None),
            Some(value) => {
                let trimmed = value.trim();
                if trimmed.is_empty() {
                    bail!("--{field} must not be empty");
                }
                Ok(Some(trimmed.to_owned()))
            }
        }
    }

    fn parse_nsec_secret(raw: &str) -> Result<NostrKeypair> {
        NostrKeypair::from_nsec(raw).map_err(|_| {
            anyhow::anyhow!(
                "failed to parse Nostr secret key for P2P signal: expected a valid NIP-19 nsec1... key"
            )
        })
    }

    fn resolve_keys(nsec: Option<&str>) -> Result<NostrKeypair> {
        if let Some(raw) = nsec.map(str::trim).filter(|s| !s.is_empty()) {
            return parse_nsec_secret(raw);
        }
        if let Some(raw) = std::env::var("BITOS_AI_NOSTR_NSEC")
            .ok()
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
        {
            return parse_nsec_secret(&raw);
        }
        Ok(NostrKeypair::generate_seeded(77))
    }

    pub(super) fn run_signal_with_writer<W: Write>(
        args: &P2pSignalArgs,
        out: &mut W,
    ) -> Result<()> {
        let node_id = require_non_empty("node-id", &args.node_id)?;
        let direct_addr = optional_trimmed("direct-addr", args.direct_addr.as_deref())?;
        let relay_url = optional_trimmed("relay-url", args.relay_url.as_deref())?;
        let target_node = optional_trimmed("target", args.target.as_deref())?;
        if direct_addr.is_none() && relay_url.is_none() {
            bail!("at least one of --direct-addr or --relay-url is required");
        }
        let keys = resolve_keys(args.nsec.as_deref())?;
        let ticket = P2pTicket {
            node_id: node_id.clone(),
            direct_addr: direct_addr.clone(),
            relay_url: relay_url.clone(),
        };
        let pool = connect_pool(&args.relays)?;
        let event = publish_p2p_signal(&pool, &keys, &ticket, target_node.as_deref())
            .map_err(|err| anyhow::anyhow!("failed to publish P2P signal: {err}"))?;
        let summary = SignalSummary {
            event_id: event.id,
            node_id,
            direct_addr,
            relay_url,
            target_node,
            publisher_pubkey: keys.pubkey_hex(),
        };

        if args.json {
            let json = serde_json::to_string_pretty(&summary)
                .context("failed to serialize P2P signal summary")?;
            writeln!(out, "{json}").context("failed to write command output")?;
            return Ok(());
        }
        match &summary.target_node {
            Some(target) => writeln!(
                out,
                "Signaled P2P ticket for node {} (event {}, target {target})",
                summary.node_id, summary.event_id
            ),
            None => writeln!(
                out,
                "Signaled P2P ticket for node {} (event {})",
                summary.node_id, summary.event_id
            ),
        }
        .context("failed to write command output")?;
        Ok(())
    }

    pub(super) fn run_discover_with_writer<W: Write>(
        args: &P2pDiscoverArgs,
        out: &mut W,
    ) -> Result<()> {
        let target_node = optional_trimmed("target", args.target.as_deref())?;
        let pool = connect_pool(&args.relays)?;
        let signals = poll_p2p_signals(&pool, target_node.as_deref())
            .map_err(|err| anyhow::anyhow!("failed to poll P2P signals: {err}"))?;
        let summaries: Vec<DiscoveredSignalSummary> =
            signals.iter().map(DiscoveredSignalSummary::from).collect();

        if args.json {
            let json = serde_json::to_string_pretty(&summaries)
                .context("failed to serialize P2P signal list")?;
            writeln!(out, "{json}").context("failed to write command output")?;
            return Ok(());
        }
        writeln!(out, "{} peer signal(s)", summaries.len())
            .context("failed to write command output")?;
        for summary in &summaries {
            writeln!(
                out,
                "node={} direct={} relay={} target={} publisher={} created_at={} event={}",
                summary.node_id,
                summary.direct_addr.as_deref().unwrap_or("-"),
                summary.relay_url.as_deref().unwrap_or("-"),
                summary.target_node.as_deref().unwrap_or("broadcast"),
                summary.publisher_pubkey,
                summary.created_at,
                summary.event_id,
            )
            .context("failed to write command output")?;
        }
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use std::net::{SocketAddr, TcpListener, TcpStream};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};
        use std::thread::JoinHandle;
        use std::time::Duration;

        use bitos_ai_net::nostr::{NostrEvent, NostrFilter};
        use tungstenite::Message;

        use super::*;

        struct MockWsRelay {
            addr: SocketAddr,
            events: Arc<Mutex<Vec<NostrEvent>>>,
            stop: Arc<AtomicBool>,
            accept_handle: Option<JoinHandle<()>>,
            conn_handles: Arc<Mutex<Vec<JoinHandle<()>>>>,
        }

        impl MockWsRelay {
            fn start(initial: Vec<NostrEvent>) -> Self {
                let listener = TcpListener::bind("127.0.0.1:0").unwrap();
                listener.set_nonblocking(true).unwrap();
                let addr = listener.local_addr().unwrap();
                let events = Arc::new(Mutex::new(initial));
                let stop = Arc::new(AtomicBool::new(false));
                let conn_handles: Arc<Mutex<Vec<JoinHandle<()>>>> =
                    Arc::new(Mutex::new(Vec::new()));

                let store = Arc::clone(&events);
                let stop_flag = Arc::clone(&stop);
                let handles = Arc::clone(&conn_handles);
                let accept_handle = std::thread::spawn(move || {
                    while !stop_flag.load(Ordering::SeqCst) {
                        match listener.accept() {
                            Ok((stream, _peer)) => {
                                let _ = stream.set_nonblocking(false);
                                let store = Arc::clone(&store);
                                let stop = Arc::clone(&stop_flag);
                                let handle = std::thread::spawn(move || {
                                    handle_ws_connection(stream, &store, &stop);
                                });
                                if let Ok(mut conns) = handles.lock() {
                                    conns.push(handle);
                                }
                            }
                            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                                std::thread::sleep(Duration::from_millis(2));
                            }
                            Err(_) => break,
                        }
                    }
                });

                Self {
                    addr,
                    events,
                    stop,
                    accept_handle: Some(accept_handle),
                    conn_handles,
                }
            }

            fn url(&self) -> String {
                format!("ws://{}", self.addr)
            }

            fn events(&self) -> Vec<NostrEvent> {
                self.events.lock().unwrap().clone()
            }
        }

        impl Drop for MockWsRelay {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::SeqCst);
                if let Some(handle) = self.accept_handle.take() {
                    let _ = handle.join();
                }
                if let Ok(mut handles) = self.conn_handles.lock() {
                    for handle in handles.drain(..) {
                        let _ = handle.join();
                    }
                }
            }
        }

        fn handle_ws_connection(
            stream: TcpStream,
            events: &Arc<Mutex<Vec<NostrEvent>>>,
            stop: &Arc<AtomicBool>,
        ) {
            let Ok(mut ws) = tungstenite::accept(stream) else {
                return;
            };
            let _ = ws
                .get_mut()
                .set_read_timeout(Some(Duration::from_millis(100)));
            let _ = ws.get_mut().set_write_timeout(Some(Duration::from_secs(1)));

            while !stop.load(Ordering::SeqCst) {
                match ws.read() {
                    Ok(Message::Text(text)) => {
                        handle_client_frame(text.as_str(), &mut ws, events);
                    }
                    Ok(Message::Close(_)) => {
                        let _ = ws.close(None);
                        let _ = ws.flush();
                        break;
                    }
                    Ok(
                        Message::Ping(_)
                        | Message::Pong(_)
                        | Message::Binary(_)
                        | Message::Frame(_),
                    ) => {}
                    Err(tungstenite::Error::Io(err))
                        if matches!(
                            err.kind(),
                            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                        ) => {}
                    Err(_) => break,
                }
            }
        }

        fn handle_client_frame(
            text: &str,
            ws: &mut tungstenite::WebSocket<TcpStream>,
            events: &Arc<Mutex<Vec<NostrEvent>>>,
        ) {
            let Ok(frame) = serde_json::from_str::<serde_json::Value>(text) else {
                return;
            };
            let Some(items) = frame.as_array() else {
                return;
            };
            match items.first().and_then(serde_json::Value::as_str) {
                Some("EVENT") => {
                    let Some(event_value) = items.get(1) else {
                        return;
                    };
                    let Ok(event) = serde_json::from_value::<NostrEvent>(event_value.clone())
                    else {
                        return;
                    };
                    let event_id = event.id.clone();
                    if let Ok(mut store) = events.lock() {
                        store.push(event);
                    }
                    let ok_frame = serde_json::json!(["OK", event_id, true, ""]);
                    let _ = ws.send(Message::Text(ok_frame.to_string().into()));
                }
                Some("REQ") => {
                    let sub_id = items
                        .get(1)
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("sub")
                        .to_owned();
                    let filter = items
                        .get(2)
                        .and_then(|value| serde_json::from_value::<NostrFilter>(value.clone()).ok())
                        .unwrap_or_default();
                    let matched = {
                        match events.lock() {
                            Ok(store) => {
                                let mut list: Vec<NostrEvent> = store
                                    .iter()
                                    .filter(|event| filter.matches(event))
                                    .cloned()
                                    .collect();
                                if let Some(limit) = filter.limit {
                                    list.truncate(limit);
                                }
                                list
                            }
                            Err(_) => Vec::new(),
                        }
                    };
                    for event in matched {
                        let frame_value = serde_json::json!(["EVENT", sub_id, event]);
                        if ws
                            .send(Message::Text(frame_value.to_string().into()))
                            .is_err()
                        {
                            return;
                        }
                    }
                    let eose = serde_json::json!(["EOSE", sub_id]);
                    let _ = ws.send(Message::Text(eose.to_string().into()));
                }
                Some(_) | None => {}
            }
        }

        fn signal_args(relay_url: &str, node_id: &str) -> P2pSignalArgs {
            P2pSignalArgs {
                relays: relay_url.to_owned(),
                node_id: node_id.to_owned(),
                direct_addr: Some("127.0.0.1:9001".to_owned()),
                relay_url: None,
                target: None,
                nsec: None,
                json: false,
            }
        }

        fn discover_args(relay_url: &str, target: Option<&str>, json: bool) -> P2pDiscoverArgs {
            P2pDiscoverArgs {
                relays: relay_url.to_owned(),
                target: target.map(str::to_owned),
                json,
            }
        }

        #[test]
        fn signal_publishes_kind_21059_event_and_discover_returns_it() {
            let relay = MockWsRelay::start(Vec::new());
            let keys = NostrKeypair::generate_seeded(901);
            let nsec = keys.nsec().unwrap();

            let mut args = signal_args(&relay.url(), "node-alpha");
            args.relay_url = Some("wss://relay.bitos.local".to_owned());
            args.target = Some("node-beta".to_owned());
            args.nsec = Some(nsec.clone());
            let mut output = Vec::new();
            run_signal_with_writer(&args, &mut output).unwrap();

            let rendered = String::from_utf8(output).unwrap();
            assert!(
                rendered.starts_with("Signaled P2P ticket for node node-alpha (event "),
                "{rendered}"
            );
            assert!(rendered.contains(", target node-beta)"), "{rendered}");
            assert!(!rendered.contains(&nsec), "output leaked nsec");

            let events = relay.events();
            assert_eq!(events.len(), 1);
            let event = &events[0];
            assert_eq!(event.kind, bitos_ai_net::p2p::KIND_P2P_SIGNAL);
            assert_eq!(event.kind, 21059);
            assert_eq!(event.first_tag_value("node"), Some("node-alpha"));
            assert_eq!(event.first_tag_value("p"), Some("node-beta"));
            assert_eq!(event.first_tag_value("addr"), Some("127.0.0.1:9001"));
            assert_eq!(
                event.first_tag_value("relay"),
                Some("wss://relay.bitos.local")
            );
            let expected_ticket = P2pTicket {
                node_id: "node-alpha".to_owned(),
                direct_addr: Some("127.0.0.1:9001".to_owned()),
                relay_url: Some("wss://relay.bitos.local".to_owned()),
            };
            assert_eq!(
                event.first_tag_value("ticket"),
                Some(expected_ticket.encode().as_str())
            );
            assert_eq!(event.pubkey, keys.pubkey_hex());
            assert!(rendered.contains(&event.id), "{rendered}");

            let mut discover_out = Vec::new();
            run_discover_with_writer(
                &discover_args(&relay.url(), Some("node-beta"), false),
                &mut discover_out,
            )
            .unwrap();
            let rendered = String::from_utf8(discover_out).unwrap();
            assert!(rendered.starts_with("1 peer signal(s)\n"), "{rendered}");
            assert!(
                rendered.contains(&format!(
                    "node=node-alpha direct=127.0.0.1:9001 relay=wss://relay.bitos.local target=node-beta publisher={} created_at={} event={}",
                    keys.pubkey_hex(),
                    event.created_at,
                    event.id
                )),
                "{rendered}"
            );

            // Unrelated target sees no signals (directed event excluded).
            let mut other_target = Vec::new();
            run_discover_with_writer(
                &discover_args(&relay.url(), Some("node-gamma"), false),
                &mut other_target,
            )
            .unwrap();
            assert_eq!(
                String::from_utf8(other_target).unwrap(),
                "0 peer signal(s)\n"
            );

            let mut empty_json = Vec::new();
            run_discover_with_writer(
                &discover_args(&relay.url(), Some("node-gamma"), true),
                &mut empty_json,
            )
            .unwrap();
            assert_eq!(String::from_utf8(empty_json).unwrap().trim(), "[]");

            let mut json_out = Vec::new();
            run_discover_with_writer(
                &discover_args(&relay.url(), Some("node-beta"), true),
                &mut json_out,
            )
            .unwrap();
            let parsed: serde_json::Value = serde_json::from_slice(&json_out).unwrap();
            let list = parsed.as_array().unwrap();
            assert_eq!(list.len(), 1);
            assert_eq!(list[0]["node_id"], "node-alpha");
            assert_eq!(list[0]["direct_addr"], "127.0.0.1:9001");
            assert_eq!(list[0]["relay_url"], "wss://relay.bitos.local");
            assert_eq!(list[0]["target_node"], "node-beta");
            assert_eq!(list[0]["publisher_pubkey"], keys.pubkey_hex());
            assert_eq!(list[0]["created_at"], event.created_at);
            assert_eq!(list[0]["event_id"], event.id);
            assert!(!String::from_utf8_lossy(&json_out).contains(&nsec));
        }

        #[test]
        fn signal_json_summary_contains_ticket_fields_without_nsec() {
            let relay = MockWsRelay::start(Vec::new());
            let keys = NostrKeypair::generate_seeded(902);
            let nsec = keys.nsec().unwrap();

            let mut args = signal_args(&relay.url(), "node-json");
            args.direct_addr = None;
            args.relay_url = Some("wss://relay.bitos.local".to_owned());
            args.nsec = Some(nsec.clone());
            args.json = true;
            let mut output = Vec::new();
            run_signal_with_writer(&args, &mut output).unwrap();

            let parsed: serde_json::Value = serde_json::from_slice(&output).unwrap();
            let event = relay.events().pop().unwrap();
            assert_eq!(parsed["event_id"], event.id);
            assert_eq!(parsed["node_id"], "node-json");
            assert!(parsed["direct_addr"].is_null());
            assert_eq!(parsed["relay_url"], "wss://relay.bitos.local");
            assert!(parsed["target_node"].is_null());
            assert_eq!(parsed["publisher_pubkey"], keys.pubkey_hex());
            assert!(!String::from_utf8_lossy(&output).contains(&nsec));
        }

        #[test]
        fn broadcast_signal_renders_dash_and_broadcast_in_discover() {
            let relay = MockWsRelay::start(Vec::new());
            let mut args = signal_args(&relay.url(), "node-broadcast");
            args.direct_addr = None;
            args.relay_url = Some("wss://relay.bitos.local".to_owned());
            args.nsec = Some(NostrKeypair::generate_seeded(903).nsec().unwrap());
            let mut signal_out = Vec::new();
            run_signal_with_writer(&args, &mut signal_out).unwrap();
            let rendered = String::from_utf8(signal_out).unwrap();
            assert!(
                rendered.starts_with("Signaled P2P ticket for node node-broadcast (event "),
                "{rendered}"
            );
            assert!(!rendered.contains(", target"), "{rendered}");

            // A broadcast is included when querying for any specific target.
            let mut discover_out = Vec::new();
            run_discover_with_writer(
                &discover_args(&relay.url(), Some("node-any"), false),
                &mut discover_out,
            )
            .unwrap();
            let rendered = String::from_utf8(discover_out).unwrap();
            assert!(rendered.contains("node=node-broadcast direct=- relay=wss://relay.bitos.local target=broadcast publisher="), "{rendered}");

            let mut json_out = Vec::new();
            run_discover_with_writer(
                &discover_args(&relay.url(), Some("node-any"), true),
                &mut json_out,
            )
            .unwrap();
            let parsed: serde_json::Value = serde_json::from_slice(&json_out).unwrap();
            assert!(parsed[0]["direct_addr"].is_null());
            assert!(parsed[0]["target_node"].is_null());
        }

        #[test]
        fn discover_filters_signals_directed_to_other_nodes() {
            let relay = MockWsRelay::start(Vec::new());
            let nsec = NostrKeypair::generate_seeded(904).nsec().unwrap();

            let mut first = signal_args(&relay.url(), "node-1");
            first.target = Some("node-x".to_owned());
            first.nsec = Some(nsec.clone());
            run_signal_with_writer(&first, &mut Vec::new()).unwrap();

            let mut second = signal_args(&relay.url(), "node-2");
            second.target = Some("node-y".to_owned());
            second.nsec = Some(nsec.clone());
            run_signal_with_writer(&second, &mut Vec::new()).unwrap();

            let mut third = signal_args(&relay.url(), "node-3");
            third.nsec = Some(nsec);
            run_signal_with_writer(&third, &mut Vec::new()).unwrap();

            let mut directed = Vec::new();
            run_discover_with_writer(
                &discover_args(&relay.url(), Some("node-x"), true),
                &mut directed,
            )
            .unwrap();
            let parsed: serde_json::Value = serde_json::from_slice(&directed).unwrap();
            let nodes: Vec<&str> = parsed
                .as_array()
                .unwrap()
                .iter()
                .map(|item| item["node_id"].as_str().unwrap())
                .collect();
            assert_eq!(nodes, vec!["node-1", "node-3"]);

            let mut all = Vec::new();
            run_discover_with_writer(&discover_args(&relay.url(), None, true), &mut all).unwrap();
            let parsed: serde_json::Value = serde_json::from_slice(&all).unwrap();
            let nodes: Vec<&str> = parsed
                .as_array()
                .unwrap()
                .iter()
                .map(|item| item["node_id"].as_str().unwrap())
                .collect();
            assert_eq!(nodes, vec!["node-1", "node-2", "node-3"]);
        }

        #[test]
        fn discover_empty_relay_reports_zero_signals() {
            let relay = MockWsRelay::start(Vec::new());
            let mut human_out = Vec::new();
            run_discover_with_writer(&discover_args(&relay.url(), None, false), &mut human_out)
                .unwrap();
            assert_eq!(String::from_utf8(human_out).unwrap(), "0 peer signal(s)\n");

            let mut json_out = Vec::new();
            run_discover_with_writer(&discover_args(&relay.url(), None, true), &mut json_out)
                .unwrap();
            let parsed: serde_json::Value = serde_json::from_slice(&json_out).unwrap();
            assert_eq!(parsed, serde_json::json!([]));
        }

        #[test]
        fn signal_and_discover_reject_invalid_args_before_connecting() {
            let url = "ws://127.0.0.1:1";

            let mut blank_node = signal_args(url, "   ");
            blank_node.nsec = Some(NostrKeypair::generate_seeded(905).nsec().unwrap());
            let err = run_signal_with_writer(&blank_node, &mut Vec::new()).unwrap_err();
            assert!(
                format!("{err:#}").contains("--node-id must not be empty"),
                "{err:#}"
            );

            let mut no_endpoint = signal_args(url, "node-a");
            no_endpoint.direct_addr = None;
            no_endpoint.nsec = Some(NostrKeypair::generate_seeded(906).nsec().unwrap());
            let err = run_signal_with_writer(&no_endpoint, &mut Vec::new()).unwrap_err();
            assert!(
                format!("{err:#}").contains("at least one of --direct-addr or --relay-url"),
                "{err:#}"
            );

            let mut blank_addr = signal_args(url, "node-a");
            blank_addr.direct_addr = Some("  ".to_owned());
            blank_addr.nsec = Some(NostrKeypair::generate_seeded(907).nsec().unwrap());
            let err = run_signal_with_writer(&blank_addr, &mut Vec::new()).unwrap_err();
            assert!(
                format!("{err:#}").contains("--direct-addr must not be empty"),
                "{err:#}"
            );

            let mut blank_relay = signal_args(url, "node-a");
            blank_relay.direct_addr = None;
            blank_relay.relay_url = Some(" ".to_owned());
            blank_relay.nsec = Some(NostrKeypair::generate_seeded(908).nsec().unwrap());
            let err = run_signal_with_writer(&blank_relay, &mut Vec::new()).unwrap_err();
            assert!(
                format!("{err:#}").contains("--relay-url must not be empty"),
                "{err:#}"
            );

            let mut blank_target = signal_args(url, "node-a");
            blank_target.target = Some("   ".to_owned());
            blank_target.nsec = Some(NostrKeypair::generate_seeded(909).nsec().unwrap());
            let err = run_signal_with_writer(&blank_target, &mut Vec::new()).unwrap_err();
            assert!(
                format!("{err:#}").contains("--target must not be empty"),
                "{err:#}"
            );

            let mut empty_relays = signal_args(" , ", "node-a");
            empty_relays.nsec = Some(NostrKeypair::generate_seeded(910).nsec().unwrap());
            let err = run_signal_with_writer(&empty_relays, &mut Vec::new()).unwrap_err();
            assert!(
                format!("{err:#}").contains("at least one Nostr relay URL"),
                "{err:#}"
            );

            let raw_secret = "nsec1invalidsecretvalue";
            let mut bad_nsec = signal_args(url, "node-a");
            bad_nsec.nsec = Some(raw_secret.to_owned());
            let err = run_signal_with_writer(&bad_nsec, &mut Vec::new()).unwrap_err();
            let rendered = format!("{err:#}");
            assert!(
                rendered.contains("failed to parse Nostr secret key"),
                "{rendered}"
            );
            assert!(!rendered.contains(raw_secret), "error leaked secret input");

            let mut discover_blank_target = discover_args(url, Some("  "), false);
            discover_blank_target.relays = "  ".to_owned();
            let err =
                run_discover_with_writer(&discover_blank_target, &mut Vec::new()).unwrap_err();
            // Blank target is validated before relay connectivity/parsing.
            assert!(
                format!("{err:#}").contains("--target must not be empty"),
                "{err:#}"
            );

            let err = run_discover_with_writer(&discover_args(" , ", None, false), &mut Vec::new())
                .unwrap_err();
            assert!(
                format!("{err:#}").contains("at least one Nostr relay URL"),
                "{err:#}"
            );
        }
    }
}

#[cfg(not(feature = "p2p-quic"))]
#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::cli::{P2pKeygenArgs, PemFormatArg};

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
            format: PemFormatArg::Der,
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
