//! Shared resumable verified download helpers for CLI pull commands (EPIC-12 / T-12.8).

use std::path::Path;

use anyhow::{Result, bail};
use bitos_ai_net::nostr::{ArtifactFile, fetch_http_range};
use bitos_ai_store::{DownloadOutcome, RangeChunk, download_verified};

/// Reject file names that could escape the output directory.
pub(crate) fn validate_safe_file_name(name: &str) -> Result<()> {
    let path = Path::new(name);
    let single_component = path.components().count() == 1
        && path
            .components()
            .all(|component| matches!(component, std::path::Component::Normal(_)));
    if name.trim().is_empty()
        || name != name.trim()
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
        || !single_component
    {
        bail!("unsafe Hub artifact file name `{name}`");
    }
    Ok(())
}

/// Download `url` into `dest` with resume support, verifying its SHA-256 digest and size.
pub(crate) fn download_resumable(
    dest: &Path,
    url: &str,
    expected_sha256: &str,
    expected_size: Option<u64>,
) -> Result<DownloadOutcome> {
    let label = dest
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("file");
    let mut spinner = crate::tty::Spinner::start(format!("Downloading {label}"));
    let result = download_verified(dest, expected_sha256, expected_size, |offset| {
        let chunk = fetch_http_range(url, offset)
            .map_err(|err| bitos_ai_store::StoreError::Download(err.to_string()))?;
        if chunk.complete && chunk.data.is_empty() {
            return Ok(RangeChunk::Complete);
        }
        let total = chunk.total.or_else(|| {
            chunk
                .complete
                .then_some(chunk.start.saturating_add(chunk.data.len() as u64))
        });
        Ok(RangeChunk::Partial {
            start: chunk.start,
            data: chunk.data,
            total,
        })
    });
    spinner.stop();
    Ok(result?)
}

/// Resolve the download URL for a Hub artifact file (first HTTP mirror or Blossom CAS path).
pub(crate) fn artifact_file_url(file: &ArtifactFile, blossom: &str) -> Result<String> {
    if let Some(url) = file
        .mirrors
        .iter()
        .find(|url| url.starts_with("http://") || url.starts_with("https://"))
    {
        return Ok(url.clone());
    }
    let base = blossom.trim().trim_end_matches('/');
    if base.is_empty() {
        bail!(
            "Hub artifact file `{}` has no mirror URL; pass --blossom <url>",
            file.filename
        );
    }
    Ok(format!("{base}/{}", file.sha256))
}

/// Turn an artifact/model id into a safe single-component store id.
pub(crate) fn sanitize_model_id(raw: &str) -> String {
    let mut id: String = raw
        .trim()
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
                ch
            } else {
                '_'
            }
        })
        .collect();
    while id.starts_with('.') {
        id.replace_range(0..1, "_");
    }
    if id.is_empty() {
        id.push_str("model");
    }
    if id.len() > 128 {
        id.truncate(128);
    }
    id
}

/// Find the primary weights file in a Hub manifest.
pub(crate) fn primary_weights_file(
    manifest: &bitos_ai_net::nostr::HubArtifactManifest,
) -> Option<&ArtifactFile> {
    const WEIGHT_EXTENSIONS: &[&str] = &["safetensors", "btq", "gguf", "bin", "pt", "pth"];
    manifest
        .files
        .iter()
        .find(|file| {
            Path::new(&file.filename)
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| {
                    WEIGHT_EXTENSIONS
                        .iter()
                        .any(|known| ext.eq_ignore_ascii_case(known))
                })
        })
        .or_else(|| manifest.files.first())
}

/// Find the tokenizer file in a Hub manifest, if present.
pub(crate) fn tokenizer_file(
    manifest: &bitos_ai_net::nostr::HubArtifactManifest,
) -> Option<&ArtifactFile> {
    manifest.files.iter().find(|file| {
        file.filename.to_ascii_lowercase().contains("tokenizer")
            && Path::new(&file.filename)
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| {
                    ext.eq_ignore_ascii_case("json") || ext.eq_ignore_ascii_case("txt")
                })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitizes_ids_and_rejects_unsafe_file_names() {
        assert_eq!(sanitize_model_id("bitos/nano-e2e"), "bitos_nano-e2e");
        assert_eq!(sanitize_model_id("...hidden"), "_..hidden");
        assert_eq!(sanitize_model_id(""), "model");
        assert_eq!(sanitize_model_id("a/b c"), "a_b_c");

        assert!(validate_safe_file_name("model.safetensors").is_ok());
        for bad in ["", " ", "../evil", "a/b", "a\\b", " file", "file ", "."] {
            assert!(validate_safe_file_name(bad).is_err(), "{bad}");
        }
    }
}
