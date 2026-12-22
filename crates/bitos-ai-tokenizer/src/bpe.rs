//! Fast merge-rank Byte-Level BPE Encoder & Decoder with batch parallelism (T-03.3).
//!
//! Data-Oriented Design:
//! - Merge table maps packed `u64` pairs `(a << 32) | b` -> `(rank, merged_id)`.
//! - Vocabulary table is a flat `Vec<Vec<u8>>` for `O(1)` slice lookup during `decode`.
//! - Encoding reuses an in-place scratch buffer and per-call chunk cache for high single-core
//!   throughput (`> 5 MB/s`), and uses `rayon` for `encode_batch` / `decode_batch`.

use std::collections::HashMap;

use rayon::prelude::*;

use crate::byte_codec::BASE_BYTE_VOCAB_SIZE;
use crate::error::{TokenizerError, TokenizerResult, append_utf8_strict};
use crate::pre_tokenizer::PreTokenizer;
use crate::{SpecialTokens, Tokenizer};

#[inline]
pub(crate) fn pack_pair(a: u32, b: u32) -> u64 {
    (u64::from(a) << 32) | u64::from(b)
}

/// Trained Byte-Level BPE tokenizer supporting lossless UTF-8 encoding/decoding across
/// English, Thai, Lao, code, and emoji.
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    pre_tokenizer: PreTokenizer,
    /// Flat vocabulary: `0..256` raw bytes, `256..256+merges.len()` merged tokens.
    vocab: Vec<Vec<u8>>,
    /// Ordered list of BPE merge rules `(left, right)` in priority order.
    merges: Vec<(u32, u32)>,
    /// Fast lookup: `pack_pair(left, right) -> (rank, new_token_id)`.
    merge_ranks: HashMap<u64, (u32, u32)>,
    /// Registered special control tokens starting at ID `vocab.len()`.
    special_tokens: Vec<String>,
    /// Fast lookup: special token string -> token ID.
    special_to_id: HashMap<String, u32>,
}

impl BpeTokenizer {
    /// Construct a `BpeTokenizer` from ordered merge rules and special tokens.
    pub fn from_merges(
        merges: Vec<(u32, u32)>,
        special_tokens: Vec<String>,
    ) -> TokenizerResult<Self> {
        let mut vocab: Vec<Vec<u8>> = (0..BASE_BYTE_VOCAB_SIZE).map(|b| vec![b as u8]).collect();
        let mut merge_ranks = HashMap::with_capacity(merges.len());

        for (rank, &(a, b)) in merges.iter().enumerate() {
            let a_idx = a as usize;
            let b_idx = b as usize;
            if a_idx >= vocab.len() {
                return Err(TokenizerError::UnknownTokenId(a));
            }
            if b_idx >= vocab.len() {
                return Err(TokenizerError::UnknownTokenId(b));
            }
            let packed = pack_pair(a, b);
            if merge_ranks.contains_key(&packed) {
                return Err(TokenizerError::Serialization(format!(
                    "duplicate BPE merge rule ({a}, {b}) at rank {rank}"
                )));
            }
            let new_id = vocab.len() as u32;
            let mut token_bytes = Vec::with_capacity(vocab[a_idx].len() + vocab[b_idx].len());
            token_bytes.extend_from_slice(&vocab[a_idx]);
            token_bytes.extend_from_slice(&vocab[b_idx]);
            vocab.push(token_bytes);
            merge_ranks.insert(packed, (rank as u32, new_id));
        }

        let base_special_id = vocab.len() as u32;
        let mut special_to_id = HashMap::with_capacity(special_tokens.len());
        for (i, tok) in special_tokens.iter().enumerate() {
            if tok.is_empty() {
                return Err(TokenizerError::InvalidSpecialToken {
                    token: tok.clone(),
                    reason: "special token must not be empty".into(),
                });
            }
            let id = base_special_id + (i as u32);
            if special_to_id.insert(tok.clone(), id).is_some() {
                return Err(TokenizerError::InvalidSpecialToken {
                    token: tok.clone(),
                    reason: "duplicate special token".into(),
                });
            }
        }

        Ok(Self {
            pre_tokenizer: PreTokenizer::new(),
            vocab,
            merges,
            merge_ranks,
            special_tokens,
            special_to_id,
        })
    }

    /// Default special control tokens (`<|bos|>`, `<|eos|>`, `<|pad|>`, chat roles).
    #[must_use]
    pub fn default_special_tokens() -> Vec<String> {
        vec![
            SpecialTokens::BOS.to_owned(),
            SpecialTokens::EOS.to_owned(),
            SpecialTokens::PAD.to_owned(),
            SpecialTokens::SYSTEM.to_owned(),
            SpecialTokens::USER.to_owned(),
            SpecialTokens::ASSISTANT.to_owned(),
            SpecialTokens::TOOL.to_owned(),
        ]
    }

    /// Ordered BPE merge rules.
    #[must_use]
    pub fn merges(&self) -> &[(u32, u32)] {
        &self.merges
    }

    /// Registered special tokens in ID order.
    #[must_use]
    pub fn special_tokens(&self) -> &[String] {
        &self.special_tokens
    }

    /// Look up the token ID for a special token string.
    #[must_use]
    pub fn special_token_id(&self, token: &str) -> Option<u32> {
        self.special_to_id.get(token).copied()
    }

    /// Return raw bytes for a non-special token ID.
    #[must_use]
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.vocab.get(id as usize).map(Vec::as_slice)
    }

    /// Apply BPE merges in-place on a single pre-tokenized chunk's byte IDs.
    fn encode_chunk_in_place(&self, ids: &mut Vec<u32>) {
        if ids.len() < 2 || self.merge_ranks.is_empty() {
            return;
        }

        loop {
            let mut best_rank = u32::MAX;
            let mut best_pair = (0u32, 0u32);
            let mut best_new_id = 0u32;

            for pair in ids.windows(2) {
                if let Some(&(rank, new_id)) = self.merge_ranks.get(&pack_pair(pair[0], pair[1]))
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_pair = (pair[0], pair[1]);
                    best_new_id = new_id;
                }
            }

            if best_rank == u32::MAX {
                break;
            }

            // Merge all non-overlapping occurrences of `best_pair` in-place.
            let mut read = 0usize;
            let mut write = 0usize;
            let len = ids.len();
            while read < len {
                if read + 1 < len && ids[read] == best_pair.0 && ids[read + 1] == best_pair.1 {
                    ids[write] = best_new_id;
                    read += 2;
                } else {
                    ids[write] = ids[read];
                    read += 1;
                }
                write += 1;
            }
            ids.truncate(write);

            if ids.len() < 2 {
                break;
            }
        }
    }

    /// Encode a batch of texts in parallel across CPU cores using `rayon`.
    pub fn encode_batch(&self, texts: &[&str]) -> TokenizerResult<Vec<Vec<u32>>> {
        texts.par_iter().map(|text| self.encode(text)).collect()
    }

    /// Decode a batch of token sequences in parallel across CPU cores using `rayon`.
    pub fn decode_batch(&self, batches: &[&[u32]]) -> TokenizerResult<Vec<String>> {
        batches.par_iter().map(|ids| self.decode(ids)).collect()
    }
}

impl Tokenizer for BpeTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }

        let chunks = self.pre_tokenizer.split(text);
        let mut out = Vec::with_capacity(text.len() / 2 + 8);
        let mut cache: HashMap<&str, Vec<u32>> = HashMap::new();
        let mut scratch = Vec::with_capacity(32);

        for chunk in chunks {
            if let Some(cached) = cache.get(chunk) {
                out.extend_from_slice(cached);
                continue;
            }

            scratch.clear();
            scratch.extend(chunk.as_bytes().iter().map(|&b| u32::from(b)));
            self.encode_chunk_in_place(&mut scratch);
            out.extend_from_slice(&scratch);
            cache.insert(chunk, scratch.clone());
        }

        Ok(out)
    }

    fn decode(&self, tokens: &[u32]) -> TokenizerResult<String> {
        let mut out = String::new();
        let mut byte_buf: Vec<u8> = Vec::with_capacity(tokens.len() * 2);
        let regular_len = self.vocab.len();
        let total_len = self.vocab_size();

        for &id in tokens {
            let idx = id as usize;
            if idx < regular_len {
                byte_buf.extend_from_slice(&self.vocab[idx]);
            } else if idx < total_len {
                if !byte_buf.is_empty() {
                    append_utf8_strict(&mut out, &byte_buf)?;
                    byte_buf.clear();
                }
                out.push_str(&self.special_tokens[idx - regular_len]);
            } else {
                return Err(TokenizerError::UnknownTokenId(id));
            }
        }

        if !byte_buf.is_empty() {
            append_utf8_strict(&mut out, &byte_buf)?;
        }

        Ok(out)
    }

    fn vocab_size(&self) -> usize {
        self.vocab.len() + self.special_tokens.len()
    }

    fn token_raw_bytes(&self, id: u32) -> Option<Vec<u8>> {
        self.vocab.get(id as usize).cloned()
    }

    fn special_token_id(&self, token: &str) -> Option<u32> {
        BpeTokenizer::special_token_id(self, token)
    }
}
