//! Fast incremental Byte-Level BPE Trainer (T-03.2).
//!
//! Uses pre-tokenized chunk deduplication, an inverted pair-to-word index,
//! incremental pair frequency accounting, and a deterministic max-heap
//! (`(count, Reverse(pair))`) to train 8k/32k/64k vocabularies rapidly.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use crate::bpe::BpeTokenizer;
use crate::byte_codec::BASE_BYTE_VOCAB_SIZE;
use crate::error::{TokenizerError, TokenizerResult};
use crate::pre_tokenizer::PreTokenizer;

/// Configuration for [`BpeTrainer`].
#[derive(Debug, Clone)]
pub struct BpeTrainerConfig {
    /// Target total vocabulary size (256 base bytes + learned merges + special tokens).
    pub vocab_size: usize,
    /// Minimum pair frequency required to perform a merge.
    pub min_frequency: u64,
    /// Special control tokens reserved at the end of the vocabulary.
    pub special_tokens: Vec<String>,
}

impl BpeTrainerConfig {
    /// Create a trainer configuration with the given `vocab_size` and default special tokens.
    #[must_use]
    pub fn new(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            min_frequency: 2,
            special_tokens: BpeTokenizer::default_special_tokens(),
        }
    }

    /// 8k compact vocabulary preset (edge / fast prototyping).
    #[must_use]
    pub fn vocab_8k() -> Self {
        Self::new(8_192)
    }

    /// 32k standard multilingual vocabulary preset.
    #[must_use]
    pub fn vocab_32k() -> Self {
        Self::new(32_000)
    }

    /// 64k large multilingual (EN/TH/LO/code) vocabulary preset.
    #[must_use]
    pub fn vocab_64k() -> Self {
        Self::new(65_536)
    }

    /// Validate trainer hyperparameters.
    pub fn validate(&self) -> TokenizerResult<()> {
        let min_vocab_size = BASE_BYTE_VOCAB_SIZE + self.special_tokens.len();
        if self.vocab_size < min_vocab_size {
            return Err(TokenizerError::InvalidVocabSize {
                vocab_size: self.vocab_size,
                min_vocab_size,
            });
        }
        Ok(())
    }
}

struct WordEntry {
    tokens: Vec<u32>,
    freq: u64,
}

/// Deterministic incremental Byte-Level BPE trainer.
#[derive(Debug, Clone)]
pub struct BpeTrainer {
    config: BpeTrainerConfig,
    pre_tokenizer: PreTokenizer,
}

impl BpeTrainer {
    /// Create a new `BpeTrainer` from `config`.
    pub fn new(config: BpeTrainerConfig) -> TokenizerResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            pre_tokenizer: PreTokenizer::new(),
        })
    }

    /// Train a [`BpeTokenizer`] from an iterator of UTF-8 text documents.
    #[allow(clippy::too_many_lines)]
    pub fn train<'a, I>(&self, corpus: I) -> TokenizerResult<BpeTokenizer>
    where
        I: IntoIterator<Item = &'a str>,
    {
        let min_vocab_size = BASE_BYTE_VOCAB_SIZE + self.config.special_tokens.len();
        let target_merges = self.config.vocab_size - min_vocab_size;

        // 1. Pre-tokenize and deduplicate chunk frequencies.
        let mut chunk_freqs: HashMap<Vec<u8>, u64> = HashMap::new();
        for doc in corpus {
            for chunk in self.pre_tokenizer.split(doc) {
                if let Some(count) = chunk_freqs.get_mut(chunk.as_bytes()) {
                    *count += 1;
                } else {
                    chunk_freqs.insert(chunk.as_bytes().to_vec(), 1);
                }
            }
        }

        // Deterministic word ordering so training is 100% reproducible across runs.
        let mut sorted_chunks: Vec<(Vec<u8>, u64)> = chunk_freqs.into_iter().collect();
        sorted_chunks.sort_unstable_by(|a, b| a.0.cmp(&b.0));

        let mut words: Vec<WordEntry> = sorted_chunks
            .into_iter()
            .filter(|(bytes, _)| bytes.len() >= 2)
            .map(|(bytes, freq)| WordEntry {
                tokens: bytes.into_iter().map(u32::from).collect(),
                freq,
            })
            .collect();

        // 2. Build initial pair counts and inverted index (pair -> affected word indices).
        let mut pair_counts: HashMap<(u32, u32), i64> = HashMap::new();
        let mut pair_to_words: HashMap<(u32, u32), HashSet<usize>> = HashMap::new();

        for (word_idx, word) in words.iter().enumerate() {
            let freq = word.freq.cast_signed();
            for pair in word.tokens.windows(2) {
                let key = (pair[0], pair[1]);
                *pair_counts.entry(key).or_insert(0) += freq;
                pair_to_words.entry(key).or_default().insert(word_idx);
            }
        }

        // 3. Populate lazy max-heap: highest frequency first, tie-break by smallest (a, b).
        let min_freq = self.config.min_frequency.cast_signed();
        let mut heap: BinaryHeap<(i64, Reverse<(u32, u32)>)> = BinaryHeap::new();
        for (&pair, &count) in &pair_counts {
            if count >= min_freq {
                heap.push((count, Reverse(pair)));
            }
        }

        // 4. Perform incremental merges up to `target_merges`.
        let mut merges: Vec<(u32, u32)> = Vec::with_capacity(target_merges);
        let mut touched_pairs: HashSet<(u32, u32)> = HashSet::new();

        while merges.len() < target_merges {
            let Some((heap_count, Reverse(best_pair))) = heap.pop() else {
                break;
            };

            let current_count = pair_counts.get(&best_pair).copied().unwrap_or(0);
            if current_count != heap_count || current_count < min_freq {
                continue;
            }
            let Some(affected_words) = pair_to_words.remove(&best_pair) else {
                pair_counts.remove(&best_pair);
                continue;
            };
            if affected_words.is_empty() {
                pair_counts.remove(&best_pair);
                continue;
            }

            let new_id = (BASE_BYTE_VOCAB_SIZE + merges.len()) as u32;
            merges.push(best_pair);

            touched_pairs.clear();
            for word_idx in affected_words {
                let word = &mut words[word_idx];
                if word.tokens.len() < 2 {
                    continue;
                }
                let freq = word.freq.cast_signed();

                // Remove old pair contributions and stale inverted-index memberships.
                for pair in word.tokens.windows(2) {
                    let key = (pair[0], pair[1]);
                    if let Some(c) = pair_counts.get_mut(&key) {
                        *c -= freq;
                    }
                    if let Some(words) = pair_to_words.get_mut(&key) {
                        words.remove(&word_idx);
                    }
                    touched_pairs.insert(key);
                }

                // Merge all non-overlapping occurrences of `best_pair` in-place.
                let mut read = 0usize;
                let mut write = 0usize;
                let len = word.tokens.len();
                while read < len {
                    if read + 1 < len
                        && word.tokens[read] == best_pair.0
                        && word.tokens[read + 1] == best_pair.1
                    {
                        word.tokens[write] = new_id;
                        read += 2;
                    } else {
                        word.tokens[write] = word.tokens[read];
                        read += 1;
                    }
                    write += 1;
                }
                word.tokens.truncate(write);

                // Add new pair contributions for this word.
                for pair in word.tokens.windows(2) {
                    let key = (pair[0], pair[1]);
                    *pair_counts.entry(key).or_insert(0) += freq;
                    pair_to_words.entry(key).or_default().insert(word_idx);
                    touched_pairs.insert(key);
                }
            }

            for pair in touched_pairs.drain() {
                if let Some(&count) = pair_counts.get(&pair) {
                    if count >= min_freq {
                        heap.push((count, Reverse(pair)));
                    } else if count <= 0 {
                        pair_counts.remove(&pair);
                    }
                }
                if pair_to_words
                    .get(&pair)
                    .is_some_and(std::collections::HashSet::is_empty)
                {
                    pair_to_words.remove(&pair);
                }
            }
        }

        BpeTokenizer::from_merges(merges, self.config.special_tokens.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Tokenizer;

    #[test]
    fn trains_multilingual_en_th_lao_code_and_compresses_losslessly() {
        let docs = [
            "BitOS Intelligence is an open local-first Rust AI engine. ",
            "สวัสดีครับ BitOS Intelligence ปัญญาประดิษฐ์แบบกระจายศูนย์ ",
            "ສະບາຍດີ ພາສາລາວ BitOS Intelligence ປັນຍາປະດິດແບບກະຈາຍສູນ ",
            "fn train_bpe(vocab_size: usize) -> Result<BpeTokenizer> { Ok(tok) }\n",
        ];
        // Repeat corpus to establish clear merge frequencies.
        let corpus: Vec<&str> = docs.iter().copied().cycle().take(80).collect();

        let trainer = BpeTrainer::new(BpeTrainerConfig::new(512)).unwrap();
        let tok = trainer.train(corpus).unwrap();

        assert!(tok.merges().len() > 20, "expected BPE to learn merges");
        assert!(tok.vocab_size() <= 512);

        // Verify 100% lossless round-trip AND real compression on EN, TH, Lao, code, and emoji.
        let probes = [
            "BitOS Intelligence is an open local-first Rust AI engine.",
            "สวัสดีครับ ปัญญาประดิษฐ์แบบกระจายศูนย์ 🇹🇭",
            "ສະບາຍດີ ພາສາລາວ ປັນຍາປະດິດແບບກະຈາຍສູນ 🇱🇦",
            "fn train_bpe(vocab_size: usize) -> Result<BpeTokenizer> { Ok(tok) } 🚀",
        ];

        for text in probes {
            let ids = tok.encode(text).unwrap();
            assert!(
                ids.len() < text.len(),
                "expected BPE compression on {text:?}: {} tokens vs {} bytes",
                ids.len(),
                text.len()
            );
            let decoded = tok.decode(&ids).unwrap();
            assert_eq!(decoded, text);
        }

        // Batch parallel encode/decode matches single-item results identically.
        let batch_ids = tok.encode_batch(&probes).unwrap();
        let batch_slices: Vec<&[u32]> = batch_ids.iter().map(Vec::as_slice).collect();
        let batch_decoded = tok.decode_batch(&batch_slices).unwrap();
        for (i, text) in probes.iter().enumerate() {
            assert_eq!(batch_ids[i], tok.encode(text).unwrap());
            assert_eq!(batch_decoded[i], *text);
        }
    }

    #[test]
    fn exhaustive_large_vocab_target_stops_cleanly_and_roundtrips() {
        let docs = [
            "aaaaaaaa aaaaaaaa abababab abab abab",
            "ສະບາຍດີສະບາຍດີ ພາສາລາວ ພາສາລາວ",
            "สวัสดีสวัสดีครับ ภาษาไทย ภาษาไทย",
            "fn train_bpe(vocab_size: usize) { let x = 1; }",
        ];
        let trainer = BpeTrainer::new(BpeTrainerConfig::new(32_000)).unwrap();
        let tok = trainer.train(docs).unwrap();

        let max_merges =
            32_000 - BASE_BYTE_VOCAB_SIZE - BpeTokenizer::default_special_tokens().len();
        assert!(tok.merges().len() <= max_merges);

        let mut seen = HashSet::new();
        for &pair in tok.merges() {
            assert!(seen.insert(pair), "duplicate merge {pair:?}");
        }

        for doc in docs {
            let ids = tok.encode(doc).unwrap();
            assert_eq!(tok.decode(&ids).unwrap(), doc);
        }
    }

    #[test]
    fn training_is_deterministic_and_validates_vocab_size() {
        let err = BpeTrainer::new(BpeTrainerConfig::new(100)).unwrap_err();
        assert!(matches!(err, TokenizerError::InvalidVocabSize { .. }));

        let corpus = [
            "ສະບາຍດີ ສະບາຍດີ ພາສາລາວ สวัสดี สวัสดี ภาษาไทย hello hello world",
            "ສະບາຍດີ ພາສາລາວ สวัสดี ภาษาไทย hello world",
        ];
        let trainer = BpeTrainer::new(BpeTrainerConfig::new(320)).unwrap();
        let a = trainer.train(corpus).unwrap();
        let b = trainer.train(corpus).unwrap();
        assert_eq!(a.merges(), b.merges());
    }
}
