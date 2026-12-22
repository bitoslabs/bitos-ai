//! Special-token Chat Template engine with assistant-only SFT loss masking (T-03.4).

use crate::bpe::BpeTokenizer;
use crate::byte_codec::ByteLevelTokenizer;
use crate::error::{TokenizerError, TokenizerResult};
use crate::{SpecialTokens, Tokenizer};

/// Role of a participant in a chat conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

impl ChatRole {
    /// Control token associated with this role.
    #[must_use]
    pub const fn special_token(self) -> &'static str {
        match self {
            Self::System => SpecialTokens::SYSTEM,
            Self::User => SpecialTokens::USER,
            Self::Assistant => SpecialTokens::ASSISTANT,
            Self::Tool => SpecialTokens::TOOL,
        }
    }
}

/// A single turn in a structured chat conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

impl ChatMessage {
    /// Create a message with an explicit [`ChatRole`].
    #[must_use]
    pub fn new(role: ChatRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }

    /// Create a `System` message.
    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self::new(ChatRole::System, content)
    }

    /// Create a `User` message.
    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self::new(ChatRole::User, content)
    }

    /// Create an `Assistant` message.
    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(ChatRole::Assistant, content)
    }

    /// Create a `Tool` output message.
    #[must_use]
    pub fn tool(content: impl Into<String>) -> Self {
        Self::new(ChatRole::Tool, content)
    }
}

/// Tokenized chat conversation paired with an assistant-only loss mask.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedChat {
    /// Complete token ID sequence including `<|bos|>`, role headers, content, and `<|eos|>`.
    pub input_ids: Vec<u32>,
    /// Per-token SFT loss mask (`true` strictly for assistant response tokens and assistant `<|eos|>`).
    pub loss_mask: Vec<bool>,
}

impl EncodedChat {
    /// Build shifted next-token SFT targets where non-assistant positions are set to `ignore_index`.
    ///
    /// For a sequence of length `L`, returns `(inputs[0..L-1], targets[0..L-1])` ready for
    /// `CrossEntropyLoss::with_ignore_index(ignore_index)`.
    #[must_use]
    pub fn shifted_sft_pair(&self, ignore_index: usize) -> (Vec<u32>, Vec<usize>) {
        if self.input_ids.len() < 2 {
            return (Vec::new(), Vec::new());
        }
        let len = self.input_ids.len() - 1;
        let inputs = self.input_ids[..len].to_vec();
        let targets = (0..len)
            .map(|i| {
                if self.loss_mask[i + 1] {
                    self.input_ids[i + 1] as usize
                } else {
                    ignore_index
                }
            })
            .collect();
        (inputs, targets)
    }
}

/// Narrow port trait for resolving special control token IDs (ISP).
pub trait SpecialTokenLookup {
    /// Look up a special token's ID by its exact string representation.
    fn lookup_special_token(&self, token: &str) -> Option<u32>;
}

impl SpecialTokenLookup for BpeTokenizer {
    fn lookup_special_token(&self, token: &str) -> Option<u32> {
        self.special_token_id(token)
    }
}

impl SpecialTokenLookup for ByteLevelTokenizer {
    fn lookup_special_token(&self, token: &str) -> Option<u32> {
        self.special_token_id(token)
    }
}

/// Chat template formatter and encoder for BitOS Intelligence conversations.
///
/// Format:
/// ```text
/// <|bos|><|system|>
/// {system_prompt}<|eos|><|user|>
/// {user_prompt}<|eos|><|assistant|>
/// {assistant_response}<|eos|>
/// ```
#[derive(Debug, Default, Clone, Copy)]
pub struct ChatTemplate;

impl ChatTemplate {
    /// Create a new [`ChatTemplate`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    fn require_special<T: SpecialTokenLookup>(
        tokenizer: &T,
        token: &'static str,
    ) -> TokenizerResult<u32> {
        tokenizer
            .lookup_special_token(token)
            .ok_or_else(|| TokenizerError::InvalidSpecialToken {
                token: token.to_owned(),
                reason: "required special token is not registered in tokenizer".into(),
            })
    }

    /// Render messages to their canonical text representation (useful for debugging/logging).
    #[must_use]
    pub fn render_prompt(&self, messages: &[ChatMessage], add_generation_prompt: bool) -> String {
        let mut out = String::from(SpecialTokens::BOS);
        for msg in messages {
            out.push_str(msg.role.special_token());
            out.push('\n');
            out.push_str(&msg.content);
            out.push_str(SpecialTokens::EOS);
        }
        if add_generation_prompt {
            out.push_str(SpecialTokens::ASSISTANT);
            out.push('\n');
        }
        out
    }

    /// Encode `messages` into token IDs and an assistant-only loss mask.
    ///
    /// When `add_generation_prompt` is `true`, appends `<|assistant|>\n` (with `loss_mask = false`)
    /// so the model immediately generates the assistant's reply.
    pub fn encode_messages<T>(
        &self,
        tokenizer: &T,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
    ) -> TokenizerResult<EncodedChat>
    where
        T: Tokenizer + SpecialTokenLookup,
    {
        let bos_id = Self::require_special(tokenizer, SpecialTokens::BOS)?;
        let eos_id = Self::require_special(tokenizer, SpecialTokens::EOS)?;
        let newline_ids = tokenizer.encode("\n")?;

        let mut input_ids = vec![bos_id];
        let mut loss_mask = vec![false];

        for msg in messages {
            let role_id = Self::require_special(tokenizer, msg.role.special_token())?;
            let content_ids = tokenizer.encode(&msg.content)?;
            let train_on_turn = msg.role == ChatRole::Assistant;

            // Role header + newline are always masked out of loss.
            input_ids.push(role_id);
            loss_mask.push(false);
            input_ids.extend_from_slice(&newline_ids);
            loss_mask.extend(std::iter::repeat_n(false, newline_ids.len()));

            // Turn content + closing <|eos|> are included in loss strictly for Assistant turns.
            input_ids.extend_from_slice(&content_ids);
            loss_mask.extend(std::iter::repeat_n(train_on_turn, content_ids.len()));
            input_ids.push(eos_id);
            loss_mask.push(train_on_turn);
        }

        if add_generation_prompt {
            let assistant_id = Self::require_special(tokenizer, SpecialTokens::ASSISTANT)?;
            input_ids.push(assistant_id);
            loss_mask.push(false);
            input_ids.extend_from_slice(&newline_ids);
            loss_mask.extend(std::iter::repeat_n(false, newline_ids.len()));
        }

        debug_assert_eq!(input_ids.len(), loss_mask.len());
        Ok(EncodedChat {
            input_ids,
            loss_mask,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BpeTrainer, BpeTrainerConfig};

    #[test]
    fn encodes_multilingual_chat_with_assistant_only_loss_mask() {
        let corpus = [
            "ສະບາຍດີ ພາສາລາວ สวัสดีครับ BitOS Intelligence assistant response",
            "ສະບາຍດີ ພາສາລາວ สวัสดีครับ BitOS Intelligence assistant response",
        ];
        let tok = BpeTrainer::new(BpeTrainerConfig::new(320))
            .unwrap()
            .train(corpus)
            .unwrap();
        let template = ChatTemplate::new();

        let messages = vec![
            ChatMessage::system("You are BitOS Intelligence."),
            ChatMessage::user("ສະບາຍດີ!"),
            ChatMessage::assistant("ສະບາຍດີ ຍິນດີຊ່ວຍເຫຼືອ!"),
            ChatMessage::tool("{\"status\":\"ok\"}"),
            ChatMessage::user("สวัสดีครับ"),
            ChatMessage::assistant("สวัสดีครับ มีอะไรให้ช่วยไหมครับ?"),
        ];

        let encoded = template.encode_messages(&tok, &messages, false).unwrap();
        assert_eq!(encoded.input_ids.len(), encoded.loss_mask.len());

        // Decoded token stream must match canonical rendered prompt 100% losslessly.
        assert_eq!(
            tok.decode(&encoded.input_ids).unwrap(),
            template.render_prompt(&messages, false)
        );

        // Collect strictly the tokens where loss_mask == true and verify they equal
        // ONLY the two assistant replies + their closing <|eos|> tokens.
        let masked_ids: Vec<u32> = encoded
            .input_ids
            .iter()
            .zip(encoded.loss_mask.iter())
            .filter_map(|(&id, &keep)| keep.then_some(id))
            .collect();
        assert_eq!(
            tok.decode(&masked_ids).unwrap(),
            "ສະບາຍດີ ຍິນດີຊ່ວຍເຫຼືອ!<|eos|>สวัสดีครับ มีอะไรให้ช่วยไหมครับ?<|eos|>"
        );

        // Verify shifted_sft_pair preserves exact alignment and ignore_index masking.
        let ignore = usize::MAX;
        let (inputs, targets) = encoded.shifted_sft_pair(ignore);
        assert_eq!(inputs.len(), encoded.input_ids.len() - 1);
        assert_eq!(targets.len(), inputs.len());
        let active_targets = targets.iter().filter(|&&t| t != ignore).count();
        assert_eq!(active_targets, masked_ids.len());
    }

    #[test]
    fn add_generation_prompt_appends_untrained_assistant_header() {
        let tok = ByteLevelTokenizer::new();
        let template = ChatTemplate::new();
        let messages = vec![ChatMessage::user("Hello")];

        let encoded = template.encode_messages(&tok, &messages, true).unwrap();
        assert_eq!(
            tok.decode(&encoded.input_ids).unwrap(),
            "<|bos|><|user|>\nHello<|eos|><|assistant|>\n"
        );
        // No assistant response yet -> every position in loss_mask is false.
        assert!(encoded.loss_mask.iter().all(|&m| !m));
    }
}
