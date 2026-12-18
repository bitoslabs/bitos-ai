//! Native Byte-level BPE Tokenizer & Chat Template engine (EPIC-03).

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

/// Tokenizer interface.
pub trait Tokenizer {
    fn encode(&self, text: &str) -> Vec<u32>;
    fn decode(&self, tokens: &[u32]) -> String;
    fn vocab_size(&self) -> usize;
}
