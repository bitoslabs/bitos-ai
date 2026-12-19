//! `bitos-ai blossom` — self-hosted BUD-01 content-addressed Blossom blob server.
//!
//! Serves the storage endpoints expected by Hub/LoRA workflows
//! (`PUT /upload`, `GET|HEAD|DELETE /{sha256}`) so `hub` and `lora` commands
//! can exchange adapter/artifact blobs without external Blossom hosting.

use anyhow::{Result, bail};

use crate::cli::BlossomServeArgs;

/// Load and validate optional TLS certificate chain + PKCS#8 key material.
#[cfg(feature = "http")]
fn build_blossom_tls(args: &BlossomServeArgs) -> Result<Option<bitos_ai_api::TlsConfig>> {
    use anyhow::Context;
    use bitos_ai_api::TlsConfig;

    if args.tls_cert.is_empty() && args.tls_key.is_none() {
        return Ok(None);
    }
    if args.tls_cert.is_empty() {
        bail!("--tls-cert is required when --tls-key is provided");
    }
    let Some(key_path) = args.tls_key.as_ref() else {
        bail!("--tls-key is required when --tls-cert is provided");
    };
    let mut chain = Vec::new();
    for path in &args.tls_cert {
        let certs = crate::pem_io::load_certs(path)
            .with_context(|| format!("failed to load TLS certificate {}", path.display()))?;
        chain.extend(certs);
    }
    let key_bytes = crate::pem_io::load_pkcs8_key(key_path)
        .with_context(|| format!("failed to load TLS private key {}", key_path.display()))?;
    let tls = TlsConfig::from_der(chain, key_bytes);
    tls.validate()
        .context("invalid TLS certificate/key material (expected DER or PEM chain + PKCS#8 key)")?;
    Ok(Some(tls))
}

/// Run the standalone Blossom HTTP/HTTPS server until stopped.
#[cfg(feature = "http")]
pub fn run_blossom(args: &BlossomServeArgs) -> Result<()> {
    use anyhow::Context;

    if args.max_upload_bytes == 0 {
        bail!("--max-upload-bytes must be > 0");
    }
    let tls = build_blossom_tls(args)?;
    let config = bitos_ai_api::BlossomServerConfig {
        bind_addr: args.bind.clone(),
        data_dir: args.data_dir.clone(),
        max_upload_bytes: args.max_upload_bytes,
        read_only: args.read_only,
    };
    let scheme = if tls.is_some() { "https" } else { "http" };
    println!(
        "Starting BitOS Blossom server on {scheme}://{}",
        config.bind_addr
    );
    println!("Data directory: {}", config.data_dir.display());
    println!("Max upload bytes: {}", config.max_upload_bytes);
    println!("Read-only: {}", config.read_only);
    if let Some(tls) = tls.as_ref() {
        println!(
            "TLS: enabled ({} DER certificate(s), PKCS#8 and key redacted)",
            tls.cert_chain_der.len()
        );
    }
    let rt = tokio::runtime::Runtime::new().context("failed to start tokio runtime")?;
    rt.block_on(bitos_ai_api::serve_blossom(config, tls))
        .context("Blossom server failed")
}

/// Compile-time fallback when the CLI is built without the `http` feature.
#[cfg(not(feature = "http"))]
pub fn run_blossom(args: &BlossomServeArgs) -> Result<()> {
    let _ = args;
    bail!("`bitos-ai blossom` requires the `http` Cargo feature (rebuild with `--features http`)")
}

#[cfg(all(test, feature = "http"))]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

    fn blossom_args() -> BlossomServeArgs {
        BlossomServeArgs {
            bind: "127.0.0.1:9095".to_owned(),
            data_dir: PathBuf::from("data/blossom"),
            max_upload_bytes: 67_108_864,
            read_only: false,
            tls_cert: Vec::new(),
            tls_key: None,
        }
    }

    fn fixture(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name)
    }

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        std::env::temp_dir().join(format!(
            "bitos-ai-blossom-cli-{tag}-{}-{id}-{nanos}",
            std::process::id()
        ))
    }

    #[test]
    fn build_blossom_tls_returns_none_without_flags() {
        assert!(build_blossom_tls(&blossom_args()).unwrap().is_none());
    }

    #[test]
    fn build_blossom_tls_requires_cert_and_key_together() {
        let mut cert_only = blossom_args();
        cert_only.tls_cert = vec![fixture("server_cert.der")];
        let err = build_blossom_tls(&cert_only).unwrap_err();
        assert!(err.to_string().contains("--tls-key"), "{err}");

        let mut key_only = blossom_args();
        key_only.tls_key = Some(fixture("server_key_pkcs8.der"));
        let err = build_blossom_tls(&key_only).unwrap_err();
        assert!(err.to_string().contains("--tls-cert"), "{err}");
    }

    #[test]
    fn build_blossom_tls_loads_der_and_pem_chain_and_redacts_key() {
        let mut args = blossom_args();
        args.tls_cert = vec![fixture("server_cert.der"), fixture("ca_cert.der")];
        args.tls_key = Some(fixture("server_key_pkcs8.der"));
        let tls = build_blossom_tls(&args).unwrap().unwrap();
        assert_eq!(tls.cert_chain_der.len(), 2);
        assert_eq!(
            tls.cert_chain_der[0],
            std::fs::read(fixture("server_cert.der")).unwrap()
        );
        assert_eq!(
            tls.private_key_der,
            std::fs::read(fixture("server_key_pkcs8.der")).unwrap()
        );
        let debug = format!("{tls:?}");
        assert!(debug.contains("<redacted>"), "{debug}");
        assert!(!debug.contains("private_key_der: ["), "{debug}");

        let mut pem = blossom_args();
        pem.tls_cert = vec![fixture("server_chain.pem")];
        pem.tls_key = Some(fixture("server_key_pkcs8.pem"));
        let tls = build_blossom_tls(&pem).unwrap().unwrap();
        assert_eq!(tls.cert_chain_der.len(), 2);
        assert_eq!(
            tls.cert_chain_der,
            vec![
                std::fs::read(fixture("server_cert.der")).unwrap(),
                std::fs::read(fixture("ca_cert.der")).unwrap()
            ]
        );
    }

    #[test]
    fn build_blossom_tls_rejects_missing_malformed_and_unsupported_material() {
        let mut missing_cert = blossom_args();
        missing_cert.tls_cert = vec![PathBuf::from("/nonexistent/bitos-cert.der")];
        missing_cert.tls_key = Some(fixture("server_key_pkcs8.der"));
        assert!(build_blossom_tls(&missing_cert).is_err());

        let mut pkcs1 = blossom_args();
        pkcs1.tls_cert = vec![fixture("server_cert.pem")];
        pkcs1.tls_key = Some(fixture("server_key_pkcs1.pem"));
        let err = build_blossom_tls(&pkcs1).unwrap_err();
        let message = format!("{err:#}");
        assert!(
            message.contains("openssl pkcs8 -topk8 -nocrypt"),
            "{message}"
        );

        let temp = unique_temp_dir("bad-cert");
        std::fs::create_dir_all(&temp).unwrap();
        let bad_cert = temp.join("bad.pem");
        std::fs::write(
            &bad_cert,
            b"-----BEGIN CERTIFICATE-----\nnot-base64!!!\n-----END CERTIFICATE-----\n",
        )
        .unwrap();
        let mut malformed = blossom_args();
        malformed.tls_cert = vec![bad_cert];
        malformed.tls_key = Some(fixture("server_key_pkcs8.pem"));
        assert!(build_blossom_tls(&malformed).is_err());
        let _ = std::fs::remove_dir_all(&temp);

        let mut mismatched = blossom_args();
        mismatched.tls_cert = vec![fixture("ca_cert.der")];
        mismatched.tls_key = Some(fixture("server_key_pkcs8.der"));
        let err = build_blossom_tls(&mismatched).unwrap_err();
        assert!(format!("{err:#}").contains("invalid TLS"), "{err:#}");
    }

    #[test]
    fn run_blossom_rejects_zero_max_upload_bytes() {
        let mut args = blossom_args();
        args.max_upload_bytes = 0;
        let err = run_blossom(&args).unwrap_err();
        assert!(err.to_string().contains("--max-upload-bytes"), "{err}");
    }

    #[test]
    fn run_blossom_reports_bind_and_tls_errors() {
        let temp = unique_temp_dir("bind");
        let mut args = blossom_args();
        args.bind = "not-a-socket-address".to_owned();
        args.data_dir = temp.clone();
        let err = run_blossom(&args).unwrap_err();
        let message = format!("{err:#}");
        assert!(message.contains("Blossom server failed"), "{message}");
        let _ = std::fs::remove_dir_all(&temp);

        let mut bad_tls = blossom_args();
        bad_tls.tls_cert = vec![PathBuf::from("/nonexistent/bitos-tls-cert.der")];
        bad_tls.tls_key = Some(fixture("server_key_pkcs8.der"));
        let err = run_blossom(&bad_tls).unwrap_err();
        assert!(format!("{err:#}").contains("TLS certificate"), "{err:#}");
    }
}

#[cfg(all(test, not(feature = "http")))]
mod tests_without_http {
    use super::*;

    #[test]
    fn run_blossom_requires_http_feature() {
        let args = BlossomServeArgs {
            bind: "127.0.0.1:9095".to_owned(),
            data_dir: std::path::PathBuf::from("data/blossom"),
            max_upload_bytes: 67_108_864,
            read_only: false,
            tls_cert: Vec::new(),
            tls_key: None,
        };
        let err = run_blossom(&args).unwrap_err();
        assert!(err.to_string().contains("http"), "{err}");
    }
}
