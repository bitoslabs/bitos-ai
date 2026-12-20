//! Resumable, SHA-256-verified file downloads (EPIC-12 / T-12.8).
//!
//! Downloads write to a hidden `.part` file guarded by a pid-aware `.lock` file.
//! Interrupted transfers resume from the current `.part` length, and a file is only
//! installed at its destination after its SHA-256 digest matches the expected value.
//! The network transport is supplied by the caller so this module stays I/O-only.

use std::fs::{self, File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use bitos_ai_model::compute_file_sha256;

use crate::error::{StoreError, StoreResult};
use crate::lock::RegistryLock;
use crate::paths::{restrict_dir_permissions, restrict_file_permissions};

/// One chunk returned by a caller-supplied range fetcher.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RangeChunk {
    /// Bytes starting at `start`; `total` is the full object size when known.
    Partial {
        /// Offset of the first byte in `data`.
        start: u64,
        /// Raw chunk bytes.
        data: Vec<u8>,
        /// Total object size when advertised by the server.
        total: Option<u64>,
    },
    /// The server reports that no more bytes are available (for example HTTP 416).
    Complete,
}

/// Result of a completed resumable download.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadOutcome {
    /// Final destination path.
    pub path: PathBuf,
    /// Total bytes on disk after completion.
    pub bytes: u64,
    /// Bytes that were already present in the `.part` file before this run.
    pub resumed_from: u64,
}

/// An open `.part` download guarded by a `.lock` file.
#[derive(Debug)]
pub struct DownloadSession {
    dest: PathBuf,
    part: PathBuf,
    lock: RegistryLock,
    file: Option<File>,
    offset: u64,
}

impl DownloadSession {
    /// Open (or resume) a download for `dest`.
    ///
    /// The part file lives next to the destination as `.<name>.part` and the lock
    /// file as `.<name>.lock`; the lock is released when the session is dropped.
    pub fn open(dest: &Path) -> StoreResult<Self> {
        let parent = dest.parent().ok_or_else(|| {
            StoreError::InvalidArgument(format!("invalid download destination {}", dest.display()))
        })?;
        fs::create_dir_all(parent)?;
        restrict_dir_permissions(parent);
        let file_name = dest
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| {
                StoreError::InvalidArgument(format!(
                    "download destination has no valid file name: {}",
                    dest.display()
                ))
            })?;
        let part = parent.join(format!(".{file_name}.part"));
        let lock = RegistryLock::acquire(&parent.join(format!(".{file_name}.lock")))?;
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&part)?;
        restrict_file_permissions(&part);
        let offset = file.seek(SeekFrom::End(0))?;
        Ok(Self {
            dest: dest.to_path_buf(),
            part,
            lock,
            file: Some(file),
            offset,
        })
    }

    /// Current `.part` length in bytes.
    #[must_use]
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    /// `.part` file path.
    #[must_use]
    pub fn part_path(&self) -> &Path {
        &self.part
    }

    /// Lock file path.
    #[must_use]
    pub fn lock_path(&self) -> &Path {
        self.lock.path()
    }

    /// Append `bytes` to the part file.
    pub fn append(&mut self, bytes: &[u8]) -> StoreResult<()> {
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| StoreError::Download("download session is already closed".to_owned()))?;
        file.write_all(bytes)?;
        self.offset = self.offset.saturating_add(bytes.len() as u64);
        Ok(())
    }

    /// Discard all buffered bytes and restart from offset zero.
    pub fn reset(&mut self) -> StoreResult<()> {
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| StoreError::Download("download session is already closed".to_owned()))?;
        file.set_len(0)?;
        file.seek(SeekFrom::Start(0))?;
        self.offset = 0;
        Ok(())
    }

    /// Verify the part file against `expected_sha256` and atomically install it at the destination.
    ///
    /// A digest mismatch removes the part file and fails closed, so a corrupted blob is
    /// never installed and never resumed.
    pub fn finalize(mut self, expected_sha256: &str) -> StoreResult<PathBuf> {
        if let Some(file) = self.file.take() {
            file.sync_all()?;
        }
        let actual = compute_file_sha256(&self.part)?;
        if !actual.eq_ignore_ascii_case(expected_sha256) {
            let _ = fs::remove_file(&self.part);
            return Err(StoreError::ChecksumMismatch {
                path: self.dest.clone(),
                expected: expected_sha256.to_owned(),
                actual,
            });
        }
        install_part(&self.part, &self.dest)?;
        Ok(self.dest.clone())
    }

    /// Remove the part file and release the lock.
    pub fn discard(mut self) {
        self.file = None;
        let _ = fs::remove_file(&self.part);
    }
}

fn install_part(part: &Path, dest: &Path) -> StoreResult<()> {
    if let Err(err) = fs::rename(part, dest) {
        // Windows refuses to rename over an existing file; retry after removing it.
        if dest.is_file() && fs::remove_file(dest).is_ok() {
            fs::rename(part, dest)?;
        } else {
            return Err(StoreError::Io(err));
        }
    }
    restrict_file_permissions(dest);
    Ok(())
}

/// Validate a lowercase/uppercase hex SHA-256 string.
fn validate_sha256(sha256: &str) -> StoreResult<()> {
    let valid = sha256.len() == 64 && sha256.bytes().all(|b| b.is_ascii_hexdigit());
    if valid {
        Ok(())
    } else {
        Err(StoreError::InvalidArgument(format!(
            "expected a 64-character hex SHA-256 digest, got `{sha256}`"
        )))
    }
}

/// Download `dest` using a caller-supplied range fetcher, resuming from any existing `.part`.
///
/// `fetch(offset)` must return bytes starting at `offset` (or [`RangeChunk::Complete`]).
/// The download is only installed once its SHA-256 digest matches `expected_sha256`.
pub fn download_verified<F>(
    dest: &Path,
    expected_sha256: &str,
    expected_size: Option<u64>,
    mut fetch: F,
) -> StoreResult<DownloadOutcome>
where
    F: FnMut(u64) -> StoreResult<RangeChunk>,
{
    validate_sha256(expected_sha256)?;

    if dest.is_file() {
        let actual = compute_file_sha256(dest)?;
        if actual.eq_ignore_ascii_case(expected_sha256) {
            let bytes = fs::metadata(dest).map_or(0, |meta| meta.len());
            return Ok(DownloadOutcome {
                path: dest.to_path_buf(),
                bytes,
                resumed_from: bytes,
            });
        }
    }

    let mut session = DownloadSession::open(dest)?;
    let resumed_from = session.offset();
    let mut offset = resumed_from;
    let mut idle_chunks: u32 = 0;
    let mut restarts: u32 = 0;
    if expected_size.is_some_and(|size| offset > size) {
        session.reset()?;
        offset = 0;
    }

    loop {
        if expected_size.is_some_and(|size| offset >= size) {
            break;
        }
        match fetch(offset)? {
            RangeChunk::Complete => break,
            RangeChunk::Partial { start, data, total } => {
                if data.is_empty() {
                    idle_chunks += 1;
                    if idle_chunks >= 2 {
                        break;
                    }
                    continue;
                }
                idle_chunks = 0;
                if start != offset {
                    // The server ignored our range request; restart from zero.
                    if start != 0 {
                        return Err(StoreError::Download(format!(
                            "server returned bytes starting at {start} while resuming from {offset}"
                        )));
                    }
                    restarts += 1;
                    if restarts > 3 {
                        return Err(StoreError::Download(
                            "server repeatedly ignored range requests; aborting".to_owned(),
                        ));
                    }
                    session.reset()?;
                    offset = 0;
                }
                session.append(&data)?;
                offset = offset.saturating_add(data.len() as u64);
                if total.is_some_and(|total| offset >= total) {
                    break;
                }
            }
        }
    }

    if let Some(size) = expected_size
        && offset != size
    {
        return Err(StoreError::SizeMismatch {
            path: dest.to_path_buf(),
            expected: size,
            actual: offset,
        });
    }

    let path = session.finalize(expected_sha256)?;
    Ok(DownloadOutcome {
        path,
        bytes: offset,
        resumed_from,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("bitos_ai_download_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sha256(bytes: &[u8]) -> String {
        use sha2::{Digest, Sha256};
        let digest = Sha256::digest(bytes);
        let mut out = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(out, "{b:02x}");
        }
        out
    }

    #[test]
    fn resumes_from_existing_part_file_and_verifies() {
        let dir = temp_dir("resume");
        let dest = dir.join("weights.safetensors");
        let payload = b"BITOS_RESUMABLE_DOWNLOAD_PAYLOAD_0123456789";
        let split = 12;
        fs::write(dir.join(".weights.safetensors.part"), &payload[..split]).unwrap();

        let mut requests = Vec::new();
        let outcome = download_verified(
            &dest,
            &sha256(payload),
            Some(payload.len() as u64),
            |offset| {
                requests.push(offset);
                Ok(RangeChunk::Partial {
                    start: offset,
                    data: payload[offset as usize..].to_vec(),
                    total: Some(payload.len() as u64),
                })
            },
        )
        .unwrap();

        assert_eq!(outcome.resumed_from, split as u64);
        assert_eq!(requests, vec![split as u64]);
        assert_eq!(fs::read(&dest).unwrap(), payload);
        assert!(!dir.join(".weights.safetensors.part").exists());
    }

    #[test]
    fn corrupted_blob_fails_closed_and_removes_part() {
        let dir = temp_dir("corrupt");
        let dest = dir.join("weights.safetensors");
        let payload = b"CORRUPTED_BLOB_PAYLOAD";
        let err = download_verified(&dest, &sha256(b"different"), None, |offset| {
            Ok(RangeChunk::Partial {
                start: offset,
                data: payload[offset as usize..].to_vec(),
                total: Some(payload.len() as u64),
            })
        })
        .unwrap_err();

        assert!(matches!(err, StoreError::ChecksumMismatch { .. }));
        assert!(!dest.exists());
        assert!(!dir.join(".weights.safetensors.part").exists());
    }

    #[test]
    fn ignores_range_and_restarts_when_server_returns_full_body() {
        let dir = temp_dir("ignored-range");
        let dest = dir.join("weights.safetensors");
        let payload = b"FULL_BODY_RESTART";
        fs::write(dir.join(".weights.safetensors.part"), b"stale").unwrap();

        let outcome = download_verified(&dest, &sha256(payload), None, |_offset| {
            Ok(RangeChunk::Partial {
                start: 0,
                data: payload.to_vec(),
                total: Some(payload.len() as u64),
            })
        })
        .unwrap();

        assert_eq!(outcome.bytes, payload.len() as u64);
        assert_eq!(fs::read(&dest).unwrap(), payload);
    }

    #[test]
    fn existing_verified_destination_is_not_downloaded_again() {
        let dir = temp_dir("already");
        let dest = dir.join("weights.safetensors");
        let payload = b"ALREADY_VERIFIED";
        fs::write(&dest, payload).unwrap();

        let outcome =
            download_verified(&dest, &sha256(payload), Some(payload.len() as u64), |_| {
                panic!("fetcher must not be called for a verified destination");
            })
            .unwrap();
        assert_eq!(outcome.bytes, payload.len() as u64);
    }

    #[test]
    fn short_complete_transfer_reports_size_mismatch() {
        let dir = temp_dir("short");
        let dest = dir.join("weights.safetensors");
        let payload = b"SHORT";
        let err = download_verified(&dest, &sha256(payload), Some(100), |offset| {
            Ok(RangeChunk::Partial {
                start: offset,
                data: payload[offset as usize..].to_vec(),
                total: Some(payload.len() as u64),
            })
        })
        .unwrap_err();
        assert!(matches!(err, StoreError::SizeMismatch { .. }));
    }
}
