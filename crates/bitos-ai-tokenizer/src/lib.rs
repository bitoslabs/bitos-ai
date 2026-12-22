//! Native Byte-level BPE Tokenizer & Chat Template engine (EPIC-03).

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod bpe;
pub mod bpe_trainer;
pub mod byte_codec;
pub mod chat_template;
pub mod error;
pub mod io;
pub mod pre_tokenizer;

pub use bpe::BpeTokenizer;
pub use bpe_trainer::{BpeTrainer, BpeTrainerConfig};
pub use byte_codec::{BASE_BYTE_VOCAB_SIZE, ByteLevelTokenizer};
pub use chat_template::{ChatMessage, ChatRole, ChatTemplate, EncodedChat, SpecialTokenLookup};
pub use error::{TokenizerError, TokenizerResult};
pub use pre_tokenizer::PreTokenizer;

/// Special control tokens for chat and sequence boundaries.
pub struct SpecialTokens;

impl SpecialTokens {
    pub const BOS: &'static str = "<|bos|>";
    pub const EOS: &'static str = "<|eos|>";
    pub const PAD: &'static str = "<|pad|>";
    pub const SYSTEM: &'static str = "<|system|>";
    pub const USER: &'static str = "<|user|>";
    pub const ASSISTANT: &'static str = "<|assistant|>";
    pub const TOOL: &'static str = "<|tool|>";
}

/// Tokenizer port trait (Hexagonal Architecture / ISP).
pub trait Tokenizer: Send + Sync {
    /// Encode UTF-8 text into a sequence of token IDs.
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>>;

    /// Decode a sequence of token IDs back into UTF-8 text.
    fn decode(&self, tokens: &[u32]) -> TokenizerResult<String>;

    /// Total vocabulary size including special tokens.
    #[must_use]
    fn vocab_size(&self) -> usize;

    /// Return the raw byte payload of a single token ID for streaming UTF-8 assembly.
    ///
    /// Returns `None` for control/special tokens or unknown IDs.
    fn token_raw_bytes(&self, id: u32) -> Option<Vec<u8>> {
        self.decode(&[id]).ok().map(String::into_bytes)
    }

    /// Look up a registered special token ID by exact string (e.g. `<|eos|>`).
    ///
    /// Defaults to `None`; tokenizers that register special tokens should override
    /// this so object-safe `&dyn Tokenizer` callers can resolve boundaries.
    fn special_token_id(&self, _token: &str) -> Option<u32> {
        None
    }
}
