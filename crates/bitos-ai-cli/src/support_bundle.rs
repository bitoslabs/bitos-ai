//! Redacted support bundle archive generation for `bitos-ai doctor --bundle` (T-12.12).
//!
//! The archive is a gzip-compressed ustar `.tar.gz` containing only diagnostic
//! metadata: manifests, redacted environment/config data, doctor checks, and a
//! model registry summary. Model weights, adapters, tokenizers, and secrets are
//! never included.

use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use flate2::Compression;
use flate2::write::GzEncoder;
use serde_json::{Value, json};

use crate::build_info;

/// Support bundle archive format version.
pub const BUNDLE_SCHEMA_VERSION: u32 = 1;

/// Inputs needed to assemble a support bundle.
pub struct BundleInput<'a> {
    /// Destination `.tar.gz` path.
    pub output_path: &'a Path,
    /// Effective config path (for diagnostics only).
    pub config_path: &'a Path,
    /// Store home directory.
    pub store_home: &'a Path,
    /// Doctor checks serialized as JSON.
    pub checks: Value,
    /// Applied safe fixes.
    pub fixed: &'a [String],
    /// Redacted resolved configuration, when available.
    pub config: Option<Value>,
    /// Environment key/value pairs; sensitive values are redacted.
    pub environment: Vec<(String, String)>,
    /// Model registry summary entries (metadata only).
    pub models: Vec<Value>,
}

/// Sensitive key fragments matching environment variables and config fields.
fn is_sensitive_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    if lower == "nsec_env" {
        return false;
    }
    [
        "secret",
        "password",
        "passwd",
        "token",
        "api_key",
        "apikey",
        "private_key",
        "private-key",
        "credential",
        "auth_key",
        "nsec",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

fn looks_like_secret(value: &str) -> bool {
    let trimmed = value.trim();
    trimmed.starts_with("nsec1")
        || trimmed.starts_with("ncryptsec1")
        || trimmed.starts_with("Bearer ")
        || trimmed.starts_with("sk-")
        || trimmed.starts_with("ghp_")
        || trimmed.starts_with("github_pat_")
}

fn redact_value(value: &mut Value) {
    match value {
        Value::Object(map) => {
            for (key, child) in map.iter_mut() {
                let lower = key.to_ascii_lowercase();
                if lower == "weights_path" || lower == "tokenizer_path" {
                    *child = Value::String("<omitted>".to_owned());
                } else if is_sensitive_key(key) {
                    *child = Value::String("<redacted>".to_owned());
                } else {
                    redact_value(child);
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                redact_value(item);
            }
        }
        Value::String(text) if looks_like_secret(text) => "<redacted>".clone_into(text),
        _ => {}
    }
}

fn redact_environment(environment: &[(String, String)]) -> Vec<Value> {
    environment
        .iter()
        .filter(|(key, _)| key.starts_with("BITOS_AI_") || key == "RUST_LOG")
        .map(|(key, value)| {
            let rendered = if is_sensitive_key(key) || looks_like_secret(value) {
                "<redacted>".to_owned()
            } else {
                value.clone()
            };
            json!({ "key": key, "value": rendered })
        })
        .collect()
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

/// Build the redacted JSON files that make up a support bundle (without the tar wrapper).
pub fn build_bundle_files(input: &BundleInput<'_>) -> Result<Vec<(String, Vec<u8>)>> {
    let env_entries = redact_environment(&input.environment);

    let mut config_value = input
        .config
        .clone()
        .unwrap_or_else(|| json!({ "available": false }));
    redact_value(&mut config_value);

    let checks_value = {
        let mut value = json!({
            "config_path": input.config_path,
            "store_home": input.store_home,
            "checks": input.checks,
            "fixed": input.fixed,
        });
        redact_value(&mut value);
        value
    };

    let models_value = {
        let mut value = json!({ "models": input.models });
        redact_value(&mut value);
        value
    };

    let created_at = unix_now();
    let manifest = json!({
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "tool": "bitos-ai",
        "version": build_info::VERSION,
        "build": {
            "commit": build_info::COMMIT,
            "date": build_info::BUILD_DATE,
            "target": build_info::TARGET,
            "profile": build_info::PROFILE,
            "features": build_info::FEATURES,
        },
        "created_at_unix": created_at,
        "redaction": {
            "secrets": "values of sensitive keys/patterns replaced with <redacted>",
            "excluded": ["model weights", "LoRA adapters", "tokenizers", "credentials", "logs"],
        },
        "files": [
            "README.txt",
            "manifest.json",
            "doctor.json",
            "config.json",
            "environment.json",
            "models.json",
        ],
    });

    let readme = "\
BitOS Intelligence support bundle
=================================
This archive contains redacted diagnostics only. It never includes model
weights, LoRA adapters, tokenizers, bearer keys, nsec private keys, API keys,
or raw log files. Sensitive environment/config values are replaced with
<redacted>. Attach this bundle to bug reports after reviewing its contents.
";

    let files = vec![
        ("README.txt".to_owned(), readme.as_bytes().to_vec()),
        (
            "manifest.json".to_owned(),
            serde_json::to_vec_pretty(&manifest)?,
        ),
        (
            "doctor.json".to_owned(),
            serde_json::to_vec_pretty(&checks_value)?,
        ),
        (
            "config.json".to_owned(),
            serde_json::to_vec_pretty(&config_value)?,
        ),
        (
            "environment.json".to_owned(),
            serde_json::to_vec_pretty(&json!({
                "os": std::env::consts::OS,
                "arch": std::env::consts::ARCH,
                "variables": env_entries,
            }))?,
        ),
        (
            "models.json".to_owned(),
            serde_json::to_vec_pretty(&models_value)?,
        ),
    ];
    Ok(files)
}

fn write_tar_header(out: &mut Vec<u8>, name: &str, size: usize, mtime: u64) -> Result<()> {
    if name.len() > 100 || name.starts_with('/') || name.contains("..") {
        bail!("unsupported support bundle entry path: {name}");
    }
    let mut header = [0u8; 512];
    header[..name.len()].copy_from_slice(name.as_bytes());
    // mode, uid, gid
    header[100..108].copy_from_slice(b"0000644\0");
    header[108..116].copy_from_slice(b"0000000\0");
    header[116..124].copy_from_slice(b"0000000\0");
    let size_octal = format!("{size:011o}\0");
    header[124..136].copy_from_slice(size_octal.as_bytes());
    let mtime_octal = format!("{:011o}\0", mtime.min(0o77_777_777_777));
    header[136..148].copy_from_slice(mtime_octal.as_bytes());
    // Fill checksum field with spaces before summing.
    header[148..156].copy_from_slice(b"        ");
    header[156] = b'0';
    header[257..263].copy_from_slice(b"ustar\0");
    header[263..265].copy_from_slice(b"00");
    let sum: u32 = header.iter().map(|byte| u32::from(*byte)).sum();
    let checksum = format!("{sum:06o}\0 ");
    header[148..156].copy_from_slice(checksum.as_bytes());
    out.extend_from_slice(&header);
    Ok(())
}

/// Write a gzip-compressed ustar archive from `(name, bytes)` pairs.
pub fn write_tar_gz(output_path: &Path, files: &[(String, Vec<u8>)]) -> Result<()> {
    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create bundle directory {}", parent.display()))?;
    }
    let mtime = unix_now();
    let mut tar = Vec::new();
    for (name, data) in files {
        write_tar_header(&mut tar, name, data.len(), mtime)?;
        tar.extend_from_slice(data);
        let remainder = data.len() % 512;
        if remainder != 0 {
            tar.resize(tar.len() + (512 - remainder), 0);
        }
    }
    tar.resize(tar.len() + 1024, 0);

    let file = File::create(output_path)
        .with_context(|| format!("failed to create support bundle {}", output_path.display()))?;
    let mut encoder = GzEncoder::new(file, Compression::default());
    encoder
        .write_all(&tar)
        .context("failed to write support bundle tar stream")?;
    let mut inner = encoder
        .finish()
        .context("failed to finalize support bundle gzip stream")?;
    inner
        .flush()
        .context("failed to flush support bundle archive")?;
    Ok(())
}

/// Assemble and write a redacted support bundle archive.
pub fn write_support_bundle(input: &BundleInput<'_>) -> Result<()> {
    let files = build_bundle_files(input)?;
    write_tar_gz(input.output_path, &files)?;
    Ok(())
}

/// Build a metadata-only model summary from registry entries.
pub fn model_summary(entries: &[bitos_ai_model::ModelManifestEntry]) -> Vec<Value> {
    entries
        .iter()
        .map(|entry| {
            json!({
                "id": entry.id,
                "version": entry.version,
                "architecture": entry.architecture,
                "format": entry.format,
                "quantization": entry.quantization,
                "size_bytes": entry.size_bytes,
                "params": entry.params,
            })
        })
        .collect()
}

/// Convert an arbitrary config value into a redacted JSON value.
pub fn redacted_config_value<T: serde::Serialize>(config: &T) -> Option<Value> {
    let mut value = serde_json::to_value(config).ok()?;
    redact_value(&mut value);
    Some(value)
}

/// Helper to collect only safe environment keys from the current process.
pub fn current_environment() -> Vec<(String, String)> {
    std::env::vars().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::read::GzDecoder;
    use std::io::Read;

    fn decode_entries(path: &Path) -> Vec<(String, Vec<u8>)> {
        let mut decoder = GzDecoder::new(File::open(path).unwrap());
        let mut tar = Vec::new();
        decoder.read_to_end(&mut tar).unwrap();
        let mut entries = Vec::new();
        let mut offset = 0usize;
        while offset + 512 <= tar.len() {
            let header = &tar[offset..offset + 512];
            if header.iter().all(|byte| *byte == 0) {
                break;
            }
            let name_end = header[..100]
                .iter()
                .position(|byte| *byte == 0)
                .unwrap_or(100);
            let name = String::from_utf8_lossy(&header[..name_end]).into_owned();
            let size_field = String::from_utf8_lossy(&header[124..135]);
            let size = usize::from_str_radix(size_field.trim_matches(|c| c == '\0' || c == ' '), 8)
                .unwrap();
            offset += 512;
            entries.push((name, tar[offset..offset + size].to_vec()));
            offset += size.div_ceil(512) * 512;
        }
        entries
    }

    #[test]
    fn bundle_contains_only_redacted_metadata_and_no_secrets_or_weights() {
        let dir = std::env::temp_dir().join(format!("bitos_ai_bundle_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let output = dir.join("nested/support.tar.gz");

        let env = vec![
            (
                "BITOS_AI_API_KEY".to_owned(),
                "super-secret-bearer-token".to_owned(),
            ),
            (
                "BITOS_AI_NOSTR_NSEC".to_owned(),
                "nsec1secretprivatekeyvalue".to_owned(),
            ),
            ("BITOS_AI_BIND".to_owned(), "127.0.0.1:8080".to_owned()),
            ("UNRELATED_SECRET".to_owned(), "not-included".to_owned()),
        ];
        let config = json!({
            "network": {
                "nostr": {
                    "nsec_env": "BITOS_AI_NOSTR_NSEC",
                    "api_key": "config-api-key-secret"
                }
            },
            "model": { "allow_demo": true }
        });
        let models = vec![json!({
            "id": "nano",
            "format": "safetensors",
            "size_bytes": 123,
            "weights_path": "models/nano/secret-weights-marker.bin"
        })];
        write_support_bundle(&BundleInput {
            output_path: &output,
            config_path: Path::new("/etc/bitos-ai/config.toml"),
            store_home: Path::new("/tmp/bitos-home"),
            checks: json!([{"name": "config", "status": "pass", "message": "ok"}]),
            fixed: &[],
            config: Some(config.clone()),
            environment: env,
            models,
        })
        .unwrap();

        let entries = decode_entries(&output);
        let names: Vec<&str> = entries.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "README.txt",
                "manifest.json",
                "doctor.json",
                "config.json",
                "environment.json",
                "models.json"
            ]
        );
        let mut all_text = String::new();
        for (name, data) in &entries {
            assert!(
                !name.starts_with("models/") && !name.contains("secret-weights-marker"),
                "bundle must not include model files: {name}"
            );
            all_text.push_str(&String::from_utf8_lossy(data));
        }
        for secret in [
            "super-secret-bearer-token",
            "nsec1secretprivatekeyvalue",
            "config-api-key-secret",
            "not-included",
            "secret-weights-marker",
        ] {
            assert!(!all_text.contains(secret), "bundle leaked {secret}");
        }
        assert!(all_text.contains("<redacted>"));
        assert!(all_text.contains("\"key\": \"BITOS_AI_BIND\""));
        assert!(all_text.contains("127.0.0.1:8080"));
    }
}
