//! Lossless UTF-8 byte-level base tokenizer (T-03.1).
//!
//! Maps every raw UTF-8 byte `0..=255` directly to token IDs `0..=255`, guaranteeing
//! 100% lossless round-tripping across English, Thai, Lao, code, and emoji with zero `<UNK>`.

use crate::error::{TokenizerError, TokenizerResult, append_utf8_strict};
use crate::pre_tokenizer::PreTokenizer;
use crate::{SpecialTokens, Tokenizer};

/// Number of base byte tokens (`0x00..=0xFF`).
pub const BASE_BYTE_VOCAB_SIZE: usize = 256;

/// Base UTF-8 byte-level tokenizer (pre-tokenizer + 256 byte IDs + control tokens).
#[derive(Debug, Clone)]
pub struct ByteLevelTokenizer {
    pre_tokenizer: PreTokenizer,
    special_tokens: Vec<String>,
}

impl Default for ByteLevelTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl ByteLevelTokenizer {
    /// Create a byte-level tokenizer initialized with the 256 raw byte tokens and default [`SpecialTokens`].
    #[must_use]
    pub fn new() -> Self {
        let special_tokens = vec![
            SpecialTokens::BOS.to_owned(),
            SpecialTokens::EOS.to_owned(),
            SpecialTokens::PAD.to_owned(),
            SpecialTokens::SYSTEM.to_owned(),
            SpecialTokens::USER.to_owned(),
            SpecialTokens::ASSISTANT.to_owned(),
            SpecialTokens::TOOL.to_owned(),
        ];
        Self {
            pre_tokenizer: PreTokenizer::new(),
            special_tokens,
        }
    }

    /// Borrow the underlying [`PreTokenizer`].
    #[must_use]
    pub const fn pre_tokenizer(&self) -> &PreTokenizer {
        &self.pre_tokenizer
    }

    /// Pre-tokenize `text` into zero-copy UTF-8 chunks.
    #[must_use]
    pub fn pre_tokenize<'a>(&self, text: &'a str) -> Vec<&'a str> {
        self.pre_tokenizer.split(text)
    }

    /// Look up the token ID of a registered special token, if present.
    #[must_use]
    pub fn special_token_id(&self, token: &str) -> Option<u32> {
        self.special_tokens
            .iter()
            .position(|t| t == token)
            .map(|idx| (BASE_BYTE_VOCAB_SIZE + idx) as u32)
    }
}

impl Tokenizer for ByteLevelTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        let mut tokens = Vec::with_capacity(text.len());
        for chunk in self.pre_tokenizer.split(text) {
            tokens.extend(chunk.as_bytes().iter().map(|&b| u32::from(b)));
        }
        Ok(tokens)
    }

    fn decode(&self, tokens: &[u32]) -> TokenizerResult<String> {
        let mut out = String::new();
        let mut byte_buf: Vec<u8> = Vec::new();
        let max_id = self.vocab_size();

        for &id in tokens {
            let idx = id as usize;
            if idx < BASE_BYTE_VOCAB_SIZE {
                byte_buf.push(id as u8);
            } else if idx < max_id {
                if !byte_buf.is_empty() {
                    append_utf8_strict(&mut out, &byte_buf)?;
                    byte_buf.clear();
                }
                out.push_str(&self.special_tokens[idx - BASE_BYTE_VOCAB_SIZE]);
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
        BASE_BYTE_VOCAB_SIZE + self.special_tokens.len()
    }

    fn token_raw_bytes(&self, id: u32) -> Option<Vec<u8>> {
        if (id as usize) < BASE_BYTE_VOCAB_SIZE {
            Some(vec![id as u8])
        } else {
            None
        }
    }

    fn special_token_id(&self, token: &str) -> Option<u32> {
        ByteLevelTokenizer::special_token_id(self, token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lossless_roundtrip_en_th_lao_code_and_emoji() {
        let tok = ByteLevelTokenizer::new();
        let corpus = [
            "",
            "BitOS Intelligence: Local-First Native Rust AI.",
            "สวัสดีครับ ยินดีต้อนรับสู่ BitOS Intelligence 🇹🇭",
            "ສະບາຍດີ ຍິນດີຕ້ອນຮັບສູ່ BitOS Intelligence ພາສາລາວ 🇱🇦",
            "Mixed: ສະບາຍດີ + สวัสดี + Hello + fn foo(a: i32) { a + 1 } 🚀✨👨‍👩‍👧‍👦",
        ];

        for text in corpus {
            let ids = tok.encode(text).unwrap();
            let decoded = tok.decode(&ids).unwrap();
            assert_eq!(decoded, text);
        }
    }

    #[test]
    fn decodes_special_tokens_and_rejects_unknown_ids() {
        let tok = ByteLevelTokenizer::new();
        let bos = tok.special_token_id(SpecialTokens::BOS).unwrap();
        let eos = tok.special_token_id(SpecialTokens::EOS).unwrap();

        let mut ids = vec![bos];
        ids.extend(tok.encode("ສະບາຍດີ").unwrap());
        ids.push(eos);

        assert_eq!(tok.decode(&ids).unwrap(), "<|bos|>ສະບາຍດີ<|eos|>");

        let err = tok.decode(&[999_999]).unwrap_err();
        assert!(matches!(err, TokenizerError::UnknownTokenId(999_999)));
    }

    #[test]
    fn malformed_utf8_decode_is_rejected_instead_of_lossy_replacement() {
        let tok = ByteLevelTokenizer::new();
        // Lone continuation byte and truncated 2-byte sequence before a special token.
        let lone = tok.decode(&[0x80]).unwrap_err();
        assert!(matches!(lone, TokenizerError::InvalidUtf8 { offset: 0 }));
        let bos = tok.special_token_id(SpecialTokens::BOS).unwrap();
        let truncated = tok.decode(&[0xC3, bos]).unwrap_err();
        assert!(matches!(
            truncated,
            TokenizerError::InvalidUtf8 { offset: 0 }
        ));
        let after_valid = tok
            .decode(&[u32::from(b'o'), u32::from(b'k'), 0xFF])
            .unwrap_err();
        assert!(matches!(
            after_valid,
            TokenizerError::InvalidUtf8 { offset: 2 }
        ));
    }
}
