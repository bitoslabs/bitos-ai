//! Transparent DER/PEM file loading for TLS and P2P certificate/key material.
//!
//! Errors never include certificate or private key bytes.

use std::io::BufReader;
use std::path::Path;

use anyhow::{Context, Result, bail};
use rustls::pki_types::PrivateKeyDer;

/// Load one or more DER certificates from a file that may be DER (single cert)
/// or PEM (one or more CERTIFICATE blocks).
pub fn load_certs(path: &Path) -> Result<Vec<Vec<u8>>> {
    let bytes = read_material(path, "certificate")?;
    if !is_pem(&bytes) {
        return Ok(vec![bytes]);
    }

    let mut reader = BufReader::new(pem_bytes(&bytes));
    let mut certs = Vec::new();
    for parsed in rustls_pemfile::certs(&mut reader) {
        let cert = parsed
            .with_context(|| format!("failed to parse PEM certificate file {}", path.display()))?;
        certs.push(cert.as_ref().to_vec());
    }
    if certs.is_empty() {
        bail!("no CERTIFICATE blocks found in PEM file {}", path.display());
    }
    Ok(certs)
}

/// Load a PKCS#8 private key as DER bytes from a DER file or PEM (`PRIVATE KEY` PKCS#8 block).
pub fn load_pkcs8_key(path: &Path) -> Result<Vec<u8>> {
    let bytes = read_material(path, "PKCS#8 private key")?;
    if !is_pem(&bytes) {
        return Ok(bytes);
    }

    let mut reader = BufReader::new(pem_bytes(&bytes));
    let parsed = rustls_pemfile::private_key(&mut reader)
        .with_context(|| format!("failed to parse PEM private key file {}", path.display()))?;
    let Some(key) = parsed else {
        bail!("no private key found in PEM file {}", path.display());
    };
    match key {
        PrivateKeyDer::Pkcs8(key) => {
            let der = key.secret_pkcs8_der().to_vec();
            if der.is_empty() {
                bail!("PKCS#8 private key in PEM file {} is empty", path.display());
            }
            Ok(der)
        }
        PrivateKeyDer::Pkcs1(_) | PrivateKeyDer::Sec1(_) => bail!(
            "unsupported PEM private key in {}: PKCS#1/SEC1 keys are not supported; convert to PKCS#8 with `openssl pkcs8 -topk8 -nocrypt -in key.pem -out key-pkcs8.pem`",
            path.display()
        ),
        _ => bail!(
            "unsupported PEM private key in {}: expected a PKCS#8 PRIVATE KEY block",
            path.display()
        ),
    }
}

fn read_material(path: &Path, kind: &str) -> Result<Vec<u8>> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("failed to read {kind} file {}", path.display()))?;
    if bytes.is_empty() {
        bail!(
            "{kind} file {} is empty; expected DER or PEM-encoded data",
            path.display()
        );
    }
    Ok(bytes)
}

fn is_pem(bytes: &[u8]) -> bool {
    pem_bytes(bytes).starts_with(b"-----BEGIN")
}

fn pem_bytes(bytes: &[u8]) -> &[u8] {
    let without_bom = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
    without_bom.trim_ascii_start()
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    struct TempFile(PathBuf);

    impl TempFile {
        fn new(name: &str, contents: &[u8]) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "bitos-ai-pem-io-{}-{}-{name}",
                std::process::id(),
                id
            ));
            std::fs::write(&path, contents).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn fixture(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name)
    }

    fn fixture_bytes(name: &str) -> Vec<u8> {
        std::fs::read(fixture(name)).unwrap()
    }

    fn key_body_fragment(name: &str) -> String {
        let text = std::fs::read_to_string(fixture(name)).unwrap();
        text.lines()
            .find(|line| !line.starts_with("-----") && !line.trim().is_empty())
            .and_then(|line| line.get(..24))
            .unwrap()
            .to_owned()
    }

    #[test]
    fn load_certs_der_returns_bytes_unchanged() {
        let expected = fixture_bytes("server_cert.der");
        let loaded = load_certs(&fixture("server_cert.der")).unwrap();
        assert_eq!(loaded, vec![expected]);
    }

    #[test]
    fn load_certs_pem_matches_der_bytes() {
        let expected = fixture_bytes("server_cert.der");
        let loaded = load_certs(&fixture("server_cert.pem")).unwrap();
        assert_eq!(loaded, vec![expected]);

        let ca_der = fixture_bytes("ca_cert.der");
        let ca_pem = load_certs(&fixture("ca_cert.pem")).unwrap();
        assert_eq!(ca_pem, vec![ca_der]);
    }

    #[test]
    fn load_certs_pem_chain_preserves_order() {
        let loaded = load_certs(&fixture("server_chain.pem")).unwrap();
        assert_eq!(
            loaded,
            vec![
                fixture_bytes("server_cert.der"),
                fixture_bytes("ca_cert.der")
            ]
        );
    }

    #[test]
    fn load_certs_pem_allows_leading_bom_and_whitespace() {
        let mut contents = b"\xEF\xBB\xBF \n\t".to_vec();
        contents.extend_from_slice(&fixture_bytes("server_cert.pem"));
        let file = TempFile::new("bom.pem", &contents);
        let loaded = load_certs(file.path()).unwrap();
        assert_eq!(loaded, vec![fixture_bytes("server_cert.der")]);
    }

    #[test]
    fn load_pkcs8_key_der_and_pem_match() {
        let expected = fixture_bytes("server_key_pkcs8.der");
        let from_der = load_pkcs8_key(&fixture("server_key_pkcs8.der")).unwrap();
        assert_eq!(from_der, expected);
        let from_pem = load_pkcs8_key(&fixture("server_key_pkcs8.pem")).unwrap();
        assert_eq!(from_pem, expected);
    }

    #[test]
    fn load_certs_rejects_missing_empty_and_malformed() {
        let missing = load_certs(Path::new("/nonexistent/bitos-pem-missing.pem")).unwrap_err();
        let message = format!("{missing:#}");
        assert!(
            message.contains("/nonexistent/bitos-pem-missing.pem"),
            "{message}"
        );

        let empty = TempFile::new("empty-cert.der", b"");
        let err = load_certs(empty.path()).unwrap_err();
        let message = format!("{err:#}");
        assert!(message.contains("empty"), "{message}");
        assert!(
            message.contains(&empty.path().display().to_string()),
            "{message}"
        );

        let malformed = TempFile::new(
            "malformed-cert.pem",
            b"-----BEGIN CERTIFICATE-----\nnot-base64!!!\n-----END CERTIFICATE-----\n",
        );
        let err = load_certs(malformed.path()).unwrap_err();
        assert!(format!("{err:#}").contains("PEM"), "{err:#}");

        let no_cert = load_certs(&fixture("server_key_pkcs8.pem")).unwrap_err();
        assert!(
            format!("{no_cert:#}").contains("no CERTIFICATE blocks"),
            "{no_cert:#}"
        );
    }

    #[test]
    fn load_pkcs8_key_rejects_missing_empty_and_malformed() {
        let missing = load_pkcs8_key(Path::new("/nonexistent/bitos-pem-key.pem")).unwrap_err();
        let message = format!("{missing:#}");
        assert!(
            message.contains("/nonexistent/bitos-pem-key.pem"),
            "{message}"
        );

        let empty = TempFile::new("empty-key.der", b"");
        let err = load_pkcs8_key(empty.path()).unwrap_err();
        let message = format!("{err:#}");
        assert!(message.contains("empty"), "{message}");

        let malformed = TempFile::new(
            "malformed-key.pem",
            b"-----BEGIN PRIVATE KEY-----\nnot-base64!!!\n-----END PRIVATE KEY-----\n",
        );
        let err = load_pkcs8_key(malformed.path()).unwrap_err();
        let message = format!("{err:#}");
        assert!(message.contains("PEM"), "{message}");
        assert!(!message.contains("not-base64"), "{message}");

        let no_key = load_pkcs8_key(&fixture("server_cert.pem")).unwrap_err();
        let message = format!("{no_key:#}");
        assert!(message.contains("no private key found"), "{message}");

        let cert_only = TempFile::new("cert-only-key.pem", &fixture_bytes("server_cert.pem"));
        let err = load_pkcs8_key(cert_only.path()).unwrap_err();
        assert!(
            format!("{err:#}").contains("no private key found"),
            "{err:#}"
        );
    }

    #[test]
    fn load_pkcs8_key_rejects_pkcs1_and_sec1_with_conversion_hint() {
        for (fixture_name, label) in [
            ("server_key_pkcs1.pem", "PKCS#1"),
            ("server_key_sec1.pem", "SEC1"),
        ] {
            let path = fixture(fixture_name);
            let err = load_pkcs8_key(&path).unwrap_err();
            let message = format!("{err:#}");
            assert!(
                message.contains("openssl pkcs8 -topk8 -nocrypt"),
                "{message}"
            );
            assert!(message.contains(label), "{message}");
            assert!(message.contains(&path.display().to_string()), "{message}");
            let secret = key_body_fragment(fixture_name);
            assert!(!message.contains(&secret), "error leaked key material");
        }
    }
}
