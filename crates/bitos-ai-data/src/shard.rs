//! Zero-copy `mmap` binary token shard writer & reader with provenance + SHA-256 header (T-05.6).
//!
//! Binary layout (little-endian):
//! - `[0..4]`   magic `b"BTSD"`
//! - `[4..8]`   version `u32` (`1`)
//! - `[8..16]`  `token_count: u64`
//! - `[16..48]` `sha256: [u8; 32]` of raw token payload bytes
//! - `[48..52]` `provenance_len: u32`
//! - `[52..52 + provenance_len]` UTF-8 provenance metadata (license, language, source)
//! - padding `0..3` zero bytes to 4-byte alignment
//! - `[payload_offset..]` `token_count * 4` little-endian `u32` token IDs

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use bitos_ai_tokenizer::Tokenizer;
use memmap2::Mmap;
use sha2::{Digest, Sha256};

use crate::error::{DataError, DataResult};

const SHARD_MAGIC: &[u8; 4] = b"BTSD";
const SHARD_VERSION: u32 = 1;
const FIXED_HEADER_LEN: usize = 52;

/// Metadata extracted from a `.bin` token shard header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardMeta {
    pub token_count: usize,
    pub sha256_hex: String,
    pub provenance: String,
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// Writer producing provenance-tagged, SHA-256-verified `.bin` token shards.
pub struct ShardWriter;

impl ShardWriter {
    /// Write pre-encoded `u32` token IDs to a binary `.bin` shard file.
    pub fn write_tokens(path: &Path, provenance: &str, tokens: &[u32]) -> DataResult<ShardMeta> {
        let mut hasher = Sha256::new();
        for &tok in tokens {
            hasher.update(tok.to_le_bytes());
        }
        let digest: [u8; 32] = hasher.finalize().into();

        let file = File::create(path)?;
        let mut w = BufWriter::new(file);

        let prov_bytes = provenance.as_bytes();
        let prov_len = u32::try_from(prov_bytes.len()).map_err(|_| DataError::InvalidShard {
            path: path.display().to_string(),
            reason: "provenance string exceeds u32::MAX bytes".into(),
        })?;

        w.write_all(SHARD_MAGIC)?;
        w.write_all(&SHARD_VERSION.to_le_bytes())?;
        w.write_all(&(tokens.len() as u64).to_le_bytes())?;
        w.write_all(&digest)?;
        w.write_all(&prov_len.to_le_bytes())?;
        w.write_all(prov_bytes)?;

        // Pad header to 4-byte boundary.
        let unaligned = FIXED_HEADER_LEN + prov_bytes.len();
        let pad = (4 - (unaligned % 4)) % 4;
        if pad > 0 {
            w.write_all(&[0u8; 3][..pad])?;
        }

        for &tok in tokens {
            w.write_all(&tok.to_le_bytes())?;
        }
        w.flush()?;

        Ok(ShardMeta {
            token_count: tokens.len(),
            sha256_hex: bytes_to_hex(&digest),
            provenance: provenance.to_owned(),
        })
    }

    /// Pre-tokenize an iterator of documents with `tokenizer` (appending optional `eos_id`)
    /// and write them directly to a `.bin` shard.
    pub fn write_from_docs<'a, T, I>(
        path: &Path,
        provenance: &str,
        tokenizer: &T,
        docs: I,
        eos_id: Option<u32>,
    ) -> DataResult<ShardMeta>
    where
        T: Tokenizer,
        I: IntoIterator<Item = &'a str>,
    {
        let mut tokens = Vec::new();
        for doc in docs {
            let encoded = tokenizer.encode(doc)?;
            tokens.extend_from_slice(&encoded);
            if let Some(eos) = eos_id {
                tokens.push(eos);
            }
        }
        Self::write_tokens(path, provenance, &tokens)
    }
}

/// Zero-copy memory-mapped `.bin` token shard reader backed by `memmap2`.
pub struct MmapShard {
    mmap: Mmap,
    payload_offset: usize,
    meta: ShardMeta,
}

impl MmapShard {
    /// Open a `.bin` shard via `mmap`, validating header format and (optionally) SHA-256 integrity.
    pub fn open(path: &Path, verify_checksum: bool) -> DataResult<Self> {
        let file = File::open(path)?;
        // SAFETY: The shard file is opened read-only and treated as an immutable pre-tokenized
        // dataset artifact for the lifetime of this `MmapShard`.
        #[allow(unsafe_code)]
        let mmap = unsafe { Mmap::map(&file)? };

        let path_str = path.display().to_string();
        if mmap.len() < FIXED_HEADER_LEN {
            return Err(DataError::InvalidShard {
                path: path_str,
                reason: "file is shorter than shard header".into(),
            });
        }
        if &mmap[0..4] != SHARD_MAGIC {
            return Err(DataError::InvalidShard {
                path: path_str,
                reason: "invalid shard magic bytes".into(),
            });
        }
        let version = u32::from_le_bytes([mmap[4], mmap[5], mmap[6], mmap[7]]);
        if version != SHARD_VERSION {
            return Err(DataError::InvalidShard {
                path: path_str,
                reason: format!("unsupported shard version {version}"),
            });
        }

        let token_count = u64::from_le_bytes([
            mmap[8], mmap[9], mmap[10], mmap[11], mmap[12], mmap[13], mmap[14], mmap[15],
        ]) as usize;
        let expected_sha = &mmap[16..48];
        let prov_len = u32::from_le_bytes([mmap[48], mmap[49], mmap[50], mmap[51]]) as usize;

        let prov_end =
            FIXED_HEADER_LEN
                .checked_add(prov_len)
                .ok_or_else(|| DataError::InvalidShard {
                    path: path_str.clone(),
                    reason: "provenance length overflow".into(),
                })?;
        if prov_end > mmap.len() {
            return Err(DataError::InvalidShard {
                path: path_str,
                reason: "truncated provenance metadata".into(),
            });
        }
        let provenance = std::str::from_utf8(&mmap[FIXED_HEADER_LEN..prov_end])
            .map_err(|err| DataError::InvalidShard {
                path: path_str.clone(),
                reason: format!("invalid UTF-8 provenance: {err}"),
            })?
            .to_owned();

        let pad = (4 - (prov_end % 4)) % 4;
        let payload_offset = prov_end + pad;
        let expected_payload_bytes =
            token_count
                .checked_mul(4)
                .ok_or_else(|| DataError::InvalidShard {
                    path: path_str.clone(),
                    reason: "token payload byte length overflow".into(),
                })?;
        let payload_end = payload_offset
            .checked_add(expected_payload_bytes)
            .ok_or_else(|| DataError::InvalidShard {
                path: path_str.clone(),
                reason: "shard payload end overflow".into(),
            })?;
        if payload_end > mmap.len() {
            return Err(DataError::InvalidShard {
                path: path_str,
                reason: format!(
                    "truncated token payload: expected {payload_end} bytes, file has {}",
                    mmap.len()
                ),
            });
        }

        if verify_checksum {
            let actual_sha: [u8; 32] = Sha256::digest(&mmap[payload_offset..payload_end]).into();
            if actual_sha.as_slice() != expected_sha {
                return Err(DataError::ChecksumMismatch {
                    path: path_str,
                    expected: bytes_to_hex(expected_sha),
                    actual: bytes_to_hex(&actual_sha),
                });
            }
        }

        let sha256_hex = bytes_to_hex(expected_sha);

        Ok(Self {
            mmap,
            payload_offset,
            meta: ShardMeta {
                token_count,
                sha256_hex,
                provenance,
            },
        })
    }

    /// Shard metadata (token count, SHA-256 hex digest, provenance).
    #[must_use]
    pub const fn meta(&self) -> &ShardMeta {
        &self.meta
    }

    /// Number of tokens stored in this shard.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.meta.token_count
    }

    /// Returns `true` if the shard holds zero tokens.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.meta.token_count == 0
    }

    /// Zero-copy read of a single token ID at `index`.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<u32> {
        if index >= self.meta.token_count {
            return None;
        }
        let off = self.payload_offset + index * 4;
        Some(u32::from_le_bytes([
            self.mmap[off],
            self.mmap[off + 1],
            self.mmap[off + 2],
            self.mmap[off + 3],
        ]))
    }

    /// Read a contiguous slice of `len` tokens starting at `start` into `out` as `usize`.
    pub fn read_into_usize(
        &self,
        start: usize,
        len: usize,
        out: &mut Vec<usize>,
    ) -> DataResult<()> {
        let end = start.checked_add(len).ok_or(DataError::InsufficientData {
            required: usize::MAX,
            available: self.meta.token_count,
        })?;
        if end > self.meta.token_count {
            return Err(DataError::InsufficientData {
                required: end,
                available: self.meta.token_count,
            });
        }
        out.reserve(len);
        for idx in start..end {
            if let Some(tok) = self.get(idx) {
                out.push(tok as usize);
            }
        }
        Ok(())
    }
}
