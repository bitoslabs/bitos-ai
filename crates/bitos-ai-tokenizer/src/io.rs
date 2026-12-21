//! Native `bitos-bpe-v1` JSON serialization and HuggingFace `tokenizer.json` importer (T-03.5).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::bpe::BpeTokenizer;
use crate::byte_codec::BASE_BYTE_VOCAB_SIZE;
use crate::error::{TokenizerError, TokenizerResult};

const NATIVE_FORMAT: &str = "bitos-bpe-v1";

#[derive(Debug, Serialize, Deserialize)]
struct NativeBpeFile {
    format: String,
    merges: Vec<[u32; 2]>,
    special_tokens: Vec<String>,
}

/// Build the standard GPT-2 / HuggingFace ByteLevel BPE `char -> byte` lookup table.
fn hf_unicode_to_byte_map() -> HashMap<char, u8> {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);

    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }

    let mut map = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        if let Some(ch) = char::from_u32(c) {
            map.insert(ch, b);
        }
    }
    map
}

/// Decode a HuggingFace ByteLevel BPE token string (e.g. `"Ġhello"`) into raw UTF-8 bytes.
fn decode_hf_token_bytes(token: &str, u2b: &HashMap<char, u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(token.len());
    for ch in token.chars() {
        if let Some(&b) = u2b.get(&ch) {
            out.push(b);
        } else {
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    out
}

impl BpeTokenizer {
    /// Save this tokenizer to a native `bitos-bpe-v1` JSON file.
    pub fn save_json(&self, path: &Path) -> TokenizerResult<()> {
        let payload = NativeBpeFile {
            format: NATIVE_FORMAT.to_owned(),
            merges: self.merges().iter().map(|&(a, b)| [a, b]).collect(),
            special_tokens: self.special_tokens().to_vec(),
        };
        let json = serde_json::to_string_pretty(&payload)
            .map_err(|err| TokenizerError::Serialization(err.to_string()))?;
        fs::write(path, json)?;
        Ok(())
    }

    /// Load a tokenizer from a native `bitos-bpe-v1` JSON file.
    pub fn load_json(path: &Path) -> TokenizerResult<Self> {
        let raw = fs::read_to_string(path)?;
        let parsed: NativeBpeFile = serde_json::from_str(&raw)
            .map_err(|err| TokenizerError::Serialization(err.to_string()))?;
        if parsed.format != NATIVE_FORMAT {
            return Err(TokenizerError::Serialization(format!(
                "unsupported tokenizer format `{}` (expected `{NATIVE_FORMAT}`)",
                parsed.format
            )));
        }
        let merges = parsed.merges.into_iter().map(|[a, b]| (a, b)).collect();
        Self::from_merges(merges, parsed.special_tokens)
    }

    /// Import a HuggingFace `tokenizer.json` file (supports both `"a b"` and `["a", "b"]` merge formats).
    pub fn from_huggingface_file(path: &Path) -> TokenizerResult<Self> {
        let raw = fs::read_to_string(path)?;
        Self::from_huggingface_json(&raw)
    }

    /// Parse a HuggingFace `tokenizer.json` payload into a native [`BpeTokenizer`].
    pub fn from_huggingface_json(json_str: &str) -> TokenizerResult<Self> {
        let root: Value = serde_json::from_str(json_str)
            .map_err(|err| TokenizerError::Serialization(format!("invalid HF JSON: {err}")))?;

        let model = root
            .get("model")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                TokenizerError::Serialization("missing `model` object in tokenizer.json".into())
            })?;

        let u2b = hf_unicode_to_byte_map();

        // Map raw byte sequences -> native token IDs (0..256 are base bytes).
        let mut bytes_to_id: HashMap<Vec<u8>, u32> = HashMap::with_capacity(BASE_BYTE_VOCAB_SIZE);
        for b in 0..BASE_BYTE_VOCAB_SIZE {
            bytes_to_id.insert(vec![b as u8], b as u32);
        }

        let mut merges = Vec::new();
        if let Some(hf_merges) = model.get("merges").and_then(Value::as_array) {
            for entry in hf_merges {
                let (left_str, right_str) = if let Some(s) = entry.as_str() {
                    let Some((l, r)) = s.split_once(' ') else {
                        return Err(TokenizerError::Serialization(format!(
                            "malformed HuggingFace BPE merge entry `{s}`"
                        )));
                    };
                    (l, r)
                } else if let Some(arr) = entry.as_array()
                    && arr.len() == 2
                    && let (Some(l), Some(r)) = (arr[0].as_str(), arr[1].as_str())
                {
                    (l, r)
                } else {
                    return Err(TokenizerError::Serialization(
                        "malformed HuggingFace BPE merge entry (expected string or [left, right])"
                            .into(),
                    ));
                };

                let left_bytes = decode_hf_token_bytes(left_str, &u2b);
                let right_bytes = decode_hf_token_bytes(right_str, &u2b);

                let (Some(&left_id), Some(&right_id)) =
                    (bytes_to_id.get(&left_bytes), bytes_to_id.get(&right_bytes))
                else {
                    return Err(TokenizerError::Serialization(format!(
                        "HuggingFace BPE merge references unknown token `{left_str}` + `{right_str}`"
                    )));
                };
                let new_id = (BASE_BYTE_VOCAB_SIZE + merges.len()) as u32;
                let mut combined = Vec::with_capacity(left_bytes.len() + right_bytes.len());
                combined.extend_from_slice(&left_bytes);
                combined.extend_from_slice(&right_bytes);
                if bytes_to_id.contains_key(&combined) {
                    return Err(TokenizerError::Serialization(format!(
                        "HuggingFace BPE merge produces duplicate token bytes for `{left_str}` + `{right_str}`"
                    )));
                }
                merges.push((left_id, right_id));
                bytes_to_id.insert(combined, new_id);
            }
        }

        let mut special_tokens = Vec::new();
        if let Some(added) = root.get("added_tokens").and_then(Value::as_array) {
            for item in added {
                let is_special = item
                    .get("special")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if is_special
                    && let Some(content) = item.get("content").and_then(Value::as_str)
                    && !content.is_empty()
                    && !special_tokens.iter().any(|s| s == content)
                {
                    special_tokens.push(content.to_owned());
                }
            }
        }
        if special_tokens.is_empty() {
            special_tokens = Self::default_special_tokens();
        }

        Self::from_merges(merges, special_tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BpeTrainer, BpeTrainerConfig, Tokenizer};

    #[test]
    fn native_json_save_and_load_roundtrip_en_th_lao() {
        let corpus = [
            "BitOS Intelligence ສະບາຍດີ ພາສາລາວ สวัสดีครับ Rust AI ",
            "BitOS Intelligence ສະບາຍດີ ພາສາລາວ สวัสดีครับ Rust AI ",
        ];
        let tok = BpeTrainer::new(BpeTrainerConfig::new(340))
            .unwrap()
            .train(corpus)
            .unwrap();

        let path = std::env::temp_dir().join("bitos_ai_test_vocab.json");
        tok.save_json(&path).unwrap();
        let reloaded = BpeTokenizer::load_json(&path).unwrap();
        let _ = fs::remove_file(&path);

        assert_eq!(tok.vocab_size(), reloaded.vocab_size());
        assert_eq!(tok.merges(), reloaded.merges());

        let probe = "ສະບາຍດີ BitOS สวัสดี 🚀";
        let ids_a = tok.encode(probe).unwrap();
        let ids_b = reloaded.encode(probe).unwrap();
        assert_eq!(ids_a, ids_b);
        assert_eq!(reloaded.decode(&ids_b).unwrap(), probe);
    }

    #[test]
    fn imports_huggingface_tokenizer_json_both_merge_formats() {
        // Synthetic HF tokenizer.json using GPT-2 byte-level 'Ġ' (space) + both merge formats.
        let hf_json = r#"{
            "model": {
                "type": "BPE",
                "vocab": {},
                "merges": [
                    "h e",
                    "he l",
                    ["hel", "l"],
                    ["hell", "o"],
                    ["Ġ", "hello"]
                ]
            },
            "added_tokens": [
                {"id": 1000, "content": "<|bos|>", "special": true},
                {"id": 1001, "content": "<|eos|>", "special": true}
            ]
        }"#;

        let tok = BpeTokenizer::from_huggingface_json(hf_json).unwrap();
        assert_eq!(tok.merges().len(), 5);
        assert!(tok.special_token_id("<|bos|>").is_some());
        assert!(tok.special_token_id("<|eos|>").is_some());

        // " hello" (6 bytes) should compress into a SINGLE merged token!
        let ids = tok.encode(" hello").unwrap();
        assert_eq!(ids.len(), 1);
        assert_eq!(tok.decode(&ids).unwrap(), " hello");
    }
}
