//! Structured Output / JSON Schema Constrained Decoding & Tool-Calling Parser (T-07.5).
//!
//! Guarantees 100% schema-valid JSON generation by compiling a [`JsonSchema`] into an
//! incremental byte-level grammar state machine ([`JsonGrammarState`]) that masks illegal
//! vocabulary tokens to `-inf` at every decoding step ([`ConstrainedDecoder`]).
//! Also provides [`ToolDefinition`], [`ToolCall`], and [`parse_tool_calls`] for agentic workflows.

use bitos_ai_tokenizer::{SpecialTokens, Tokenizer};

use crate::error::{InferError, InferResult};
use crate::inference_model::InferenceModel;
use crate::sampler::{Sampler, SamplingConfig, StandardSampler};

/// Composable JSON Schema subset for structured LLM outputs and tool parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JsonSchema {
    Object {
        properties: Vec<(String, Self)>,
        required: Vec<String>,
    },
    Array {
        items: Box<Self>,
    },
    String {
        enum_values: Option<Vec<String>>,
    },
    Integer,
    Number,
    Boolean,
    Null,
}

impl JsonSchema {
    /// Convenience constructor for an unconstrained JSON string schema.
    #[must_use]
    pub const fn string() -> Self {
        Self::String { enum_values: None }
    }

    /// Convenience constructor for an enum-constrained JSON string schema.
    #[must_use]
    pub fn string_enum(values: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self::String {
            enum_values: Some(values.into_iter().map(Into::into).collect()),
        }
    }

    /// Validate a parsed [`serde_json::Value`] against this schema.
    pub fn validate(&self, val: &serde_json::Value) -> Result<(), String> {
        match self {
            Self::Null => {
                if val.is_null() {
                    Ok(())
                } else {
                    Err(format!("expected null, got {val}"))
                }
            }
            Self::Boolean => {
                if val.is_boolean() {
                    Ok(())
                } else {
                    Err(format!("expected boolean, got {val}"))
                }
            }
            Self::Integer => {
                if val.is_i64() || val.is_u64() {
                    Ok(())
                } else {
                    Err(format!("expected integer, got {val}"))
                }
            }
            Self::Number => {
                if val.is_number() {
                    Ok(())
                } else {
                    Err(format!("expected number, got {val}"))
                }
            }
            Self::String { enum_values } => {
                let Some(s) = val.as_str() else {
                    return Err(format!("expected string, got {val}"));
                };
                if let Some(allowed) = enum_values
                    && !allowed.iter().any(|a| a == s)
                {
                    return Err(format!("string `{s}` not in allowed enum {allowed:?}"));
                }
                Ok(())
            }
            Self::Array { items } => {
                let Some(arr) = val.as_array() else {
                    return Err(format!("expected array, got {val}"));
                };
                for (i, item) in arr.iter().enumerate() {
                    items
                        .validate(item)
                        .map_err(|e| format!("array item [{i}]: {e}"))?;
                }
                Ok(())
            }
            Self::Object {
                properties,
                required,
            } => {
                let Some(map) = val.as_object() else {
                    return Err(format!("expected object, got {val}"));
                };
                for req in required {
                    if !map.contains_key(req) {
                        return Err(format!("missing required property `{req}`"));
                    }
                }
                for (k, prop_schema) in properties {
                    if let Some(prop_val) = map.get(k) {
                        prop_schema
                            .validate(prop_val)
                            .map_err(|e| format!("property `{k}`: {e}"))?;
                    }
                }
                Ok(())
            }
        }
    }

    /// Export this schema as a standard JSON Schema `serde_json::Value`.
    #[must_use]
    pub fn to_schema_json(&self) -> serde_json::Value {
        match self {
            Self::Null => serde_json::json!({ "type": "null" }),
            Self::Boolean => serde_json::json!({ "type": "boolean" }),
            Self::Integer => serde_json::json!({ "type": "integer" }),
            Self::Number => serde_json::json!({ "type": "number" }),
            Self::String { enum_values: None } => serde_json::json!({ "type": "string" }),
            Self::String {
                enum_values: Some(vals),
            } => serde_json::json!({ "type": "string", "enum": vals }),
            Self::Array { items } => {
                serde_json::json!({ "type": "array", "items": items.to_schema_json() })
            }
            Self::Object {
                properties,
                required,
            } => {
                let mut props = serde_json::Map::new();
                for (k, v) in properties {
                    props.insert(k.clone(), v.to_schema_json());
                }
                serde_json::json!({
                    "type": "object",
                    "properties": props,
                    "required": required,
                })
            }
        }
    }
}

fn encode_json_string_literal(value: &str) -> Vec<u8> {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if c < '\u{20}' => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out.into_bytes()
}

// ---------------------------------------------------------------------------
// Incremental Byte-Level JSON Schema Pushdown Grammar
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum Frame {
    /// Expect an exact literal byte sequence (e.g. `{"name":` or `}`).
    Literal { bytes: Vec<u8>, pos: usize },
    /// Expect a JSON value matching `schema`.
    Value(JsonSchema),
    /// Inside a JSON string (after opening `"`).
    StringBody {
        escaped: bool,
        chars_written: usize,
        max_chars: usize,
    },
    /// Matching one of a fixed set of quoted enum literals (e.g. `"ok"`, `"err"`).
    EnumChoice {
        options: Vec<Vec<u8>>,
        matched_prefix: Vec<u8>,
    },
    /// Matching a JSON integer (`-?[0-9]+`).
    IntBody {
        started: bool,
        has_digit: bool,
        leading_zero: bool,
        digits: usize,
    },
    /// Matching a JSON number (`-?[0-9]+(\.[0-9]+)?`).
    NumberBody {
        started: bool,
        has_digit: bool,
        leading_zero: bool,
        seen_dot: bool,
        digits_after_dot: usize,
        total_chars: usize,
    },
    /// Matching `true` or `false`.
    BoolChoice { matched_prefix: Vec<u8> },
    /// Inside an array after `[`: expects either `]` or `item` then `ArrayTail`.
    ArrayStart { item_schema: JsonSchema },
    /// Inside an array after an item: expects `,` + item or `]`.
    ArrayTail {
        item_schema: JsonSchema,
        count: usize,
        max_items: usize,
    },
}

enum StepAction {
    Return(bool),
    Redispatch,
}

/// Incremental byte-level grammar state machine guaranteeing 100% [`JsonSchema`]-valid JSON.
#[derive(Debug, Clone)]
pub struct JsonGrammarState {
    stack: Vec<Frame>,
}

impl JsonGrammarState {
    /// Initialize a grammar state machine for `schema`.
    #[must_use]
    pub fn new(schema: JsonSchema) -> Self {
        Self {
            stack: vec![Frame::Value(schema)],
        }
    }

    /// Returns `true` when the generated prefix is a complete, schema-valid JSON document.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        if self.stack.is_empty() {
            return true;
        }
        // Numeric primitives are terminated by the next delimiter or end-of-input.
        // A sole top-level number frame holding a valid number is therefore complete.
        if self.stack.len() == 1 {
            return match &self.stack[0] {
                Frame::IntBody {
                    has_digit: true, ..
                } => true,
                Frame::NumberBody {
                    has_digit: true,
                    seen_dot,
                    digits_after_dot,
                    ..
                } => !seen_dot || *digits_after_dot > 0,
                _ => false,
            };
        }
        false
    }

    /// Attempt to advance the grammar by a single byte, returning `true` if legal.
    ///
    /// Illegal bytes leave the grammar state unchanged (transactional).
    pub fn step_byte(&mut self, byte: u8) -> bool {
        let backup = self.clone();
        if self.step_byte_inner(byte) {
            true
        } else {
            *self = backup;
            false
        }
    }

    fn step_byte_inner(&mut self, byte: u8) -> bool {
        loop {
            let Some(frame) = self.stack.pop() else {
                return false;
            };

            match frame {
                Frame::Value(schema) => {
                    self.expand_value(schema);
                }
                Frame::Literal { bytes, pos } => {
                    if pos < bytes.len() && bytes[pos] == byte {
                        if pos + 1 < bytes.len() {
                            self.stack.push(Frame::Literal {
                                bytes,
                                pos: pos + 1,
                            });
                        }
                        return true;
                    }
                    return false;
                }
                Frame::StringBody {
                    escaped,
                    chars_written,
                    max_chars,
                } => return self.step_string_byte(byte, escaped, chars_written, max_chars),
                Frame::EnumChoice {
                    options,
                    matched_prefix,
                } => return self.step_enum_choice(byte, options, matched_prefix),
                Frame::BoolChoice { matched_prefix } => {
                    return self.step_bool_choice(byte, matched_prefix);
                }
                Frame::IntBody {
                    started,
                    has_digit,
                    leading_zero,
                    digits,
                } => match self.step_int_byte(byte, started, has_digit, leading_zero, digits) {
                    StepAction::Return(ok) => return ok,
                    StepAction::Redispatch => {}
                },
                Frame::NumberBody {
                    started,
                    has_digit,
                    leading_zero,
                    seen_dot,
                    digits_after_dot,
                    total_chars,
                } => match self.step_number_byte(
                    byte,
                    started,
                    has_digit,
                    leading_zero,
                    seen_dot,
                    digits_after_dot,
                    total_chars,
                ) {
                    StepAction::Return(ok) => return ok,
                    StepAction::Redispatch => {}
                },
                Frame::ArrayStart { item_schema } => {
                    if byte == b']' {
                        return true;
                    }
                    self.stack.push(Frame::ArrayTail {
                        item_schema: item_schema.clone(),
                        count: 1,
                        max_items: 8,
                    });
                    self.stack.push(Frame::Value(item_schema));
                }
                Frame::ArrayTail {
                    item_schema,
                    count,
                    max_items,
                } => {
                    if byte == b']' {
                        return true;
                    }
                    if byte == b',' && count < max_items {
                        self.stack.push(Frame::ArrayTail {
                            item_schema: item_schema.clone(),
                            count: count + 1,
                            max_items,
                        });
                        self.stack.push(Frame::Value(item_schema));
                        return true;
                    }
                    return false;
                }
            }
        }
    }

    fn step_enum_choice(
        &mut self,
        byte: u8,
        options: Vec<Vec<u8>>,
        mut matched_prefix: Vec<u8>,
    ) -> bool {
        matched_prefix.push(byte);
        let remaining: Vec<Vec<u8>> = options
            .into_iter()
            .filter(|opt| opt.starts_with(&matched_prefix))
            .collect();
        if remaining.is_empty() {
            return false;
        }
        if remaining.len() == 1 && remaining[0].len() == matched_prefix.len() {
            return true;
        }
        self.stack.push(Frame::EnumChoice {
            options: remaining,
            matched_prefix,
        });
        true
    }

    fn step_bool_choice(&mut self, byte: u8, mut matched_prefix: Vec<u8>) -> bool {
        matched_prefix.push(byte);
        let t = b"true".as_slice();
        let f = b"false".as_slice();
        let matches_t = t.starts_with(&matched_prefix);
        let matches_f = f.starts_with(&matched_prefix);
        if !matches_t && !matches_f {
            return false;
        }
        if (matches_t && matched_prefix.len() == t.len())
            || (matches_f && matched_prefix.len() == f.len())
        {
            return true;
        }
        self.stack.push(Frame::BoolChoice { matched_prefix });
        true
    }

    fn step_string_byte(
        &mut self,
        byte: u8,
        escaped: bool,
        chars_written: usize,
        max_chars: usize,
    ) -> bool {
        if escaped {
            if matches!(byte, b'"' | b'\\' | b'/' | b'n' | b'r' | b't') {
                self.stack.push(Frame::StringBody {
                    escaped: false,
                    chars_written: chars_written + 1,
                    max_chars,
                });
                return true;
            }
            return false;
        }
        if byte == b'"' {
            return true;
        }
        if chars_written >= max_chars {
            return false;
        }
        if byte == b'\\' {
            self.stack.push(Frame::StringBody {
                escaped: true,
                chars_written,
                max_chars,
            });
            return true;
        }
        if byte >= 0x20 {
            self.stack.push(Frame::StringBody {
                escaped: false,
                chars_written: chars_written + 1,
                max_chars,
            });
            return true;
        }
        false
    }

    fn step_int_byte(
        &mut self,
        byte: u8,
        started: bool,
        has_digit: bool,
        leading_zero: bool,
        digits: usize,
    ) -> StepAction {
        if !started && byte == b'-' {
            self.stack.push(Frame::IntBody {
                started: true,
                has_digit: false,
                leading_zero: false,
                digits: 0,
            });
            return StepAction::Return(true);
        }
        if byte.is_ascii_digit() {
            if has_digit && leading_zero {
                // JSON forbids leading zeros (e.g. `01`).
                return StepAction::Redispatch;
            }
            if digits < 12 {
                self.stack.push(Frame::IntBody {
                    started: true,
                    has_digit: true,
                    leading_zero: !has_digit && byte == b'0',
                    digits: digits + 1,
                });
                return StepAction::Return(true);
            }
        }
        if has_digit {
            StepAction::Redispatch
        } else {
            StepAction::Return(false)
        }
    }

    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    fn step_number_byte(
        &mut self,
        byte: u8,
        started: bool,
        has_digit: bool,
        leading_zero: bool,
        seen_dot: bool,
        digits_after_dot: usize,
        total_chars: usize,
    ) -> StepAction {
        if !started && byte == b'-' {
            self.stack.push(Frame::NumberBody {
                started: true,
                has_digit: false,
                leading_zero: false,
                seen_dot: false,
                digits_after_dot: 0,
                total_chars: 1,
            });
            return StepAction::Return(true);
        }
        if byte.is_ascii_digit() {
            if has_digit && leading_zero && !seen_dot {
                return StepAction::Redispatch;
            }
            if total_chars < 16 {
                self.stack.push(Frame::NumberBody {
                    started: true,
                    has_digit: true,
                    leading_zero: if has_digit {
                        leading_zero
                    } else {
                        byte == b'0'
                    },
                    seen_dot,
                    digits_after_dot: if seen_dot { digits_after_dot + 1 } else { 0 },
                    total_chars: total_chars + 1,
                });
                return StepAction::Return(true);
            }
        }
        if has_digit && !seen_dot && byte == b'.' && total_chars < 15 {
            self.stack.push(Frame::NumberBody {
                started: true,
                has_digit: true,
                leading_zero,
                seen_dot: true,
                digits_after_dot: 0,
                total_chars: total_chars + 1,
            });
            return StepAction::Return(true);
        }
        if has_digit && (!seen_dot || digits_after_dot > 0) {
            StepAction::Redispatch
        } else {
            StepAction::Return(false)
        }
    }

    fn expand_value(&mut self, schema: JsonSchema) {
        match schema {
            JsonSchema::Null => {
                self.stack.push(Frame::Literal {
                    bytes: b"null".to_vec(),
                    pos: 0,
                });
            }
            JsonSchema::Boolean => {
                self.stack.push(Frame::BoolChoice {
                    matched_prefix: Vec::new(),
                });
            }
            JsonSchema::Integer => {
                self.stack.push(Frame::IntBody {
                    started: false,
                    has_digit: false,
                    leading_zero: false,
                    digits: 0,
                });
            }
            JsonSchema::Number => {
                self.stack.push(Frame::NumberBody {
                    started: false,
                    has_digit: false,
                    leading_zero: false,
                    seen_dot: false,
                    digits_after_dot: 0,
                    total_chars: 0,
                });
            }
            JsonSchema::String { enum_values: None } => {
                self.stack.push(Frame::StringBody {
                    escaped: false,
                    chars_written: 0,
                    max_chars: 64,
                });
                self.stack.push(Frame::Literal {
                    bytes: b"\"".to_vec(),
                    pos: 0,
                });
            }
            JsonSchema::String {
                enum_values: Some(vals),
            } => {
                let options: Vec<Vec<u8>> = vals
                    .into_iter()
                    .map(|v| encode_json_string_literal(&v))
                    .collect();
                self.stack.push(Frame::EnumChoice {
                    options,
                    matched_prefix: Vec::new(),
                });
            }
            JsonSchema::Array { items } => {
                self.stack.push(Frame::ArrayStart {
                    item_schema: *items,
                });
                self.stack.push(Frame::Literal {
                    bytes: b"[".to_vec(),
                    pos: 0,
                });
            }
            JsonSchema::Object { properties, .. } => {
                if properties.is_empty() {
                    self.stack.push(Frame::Literal {
                        bytes: b"{}".to_vec(),
                        pos: 0,
                    });
                    return;
                }
                // Push frames in reverse order so they pop left-to-right!
                self.stack.push(Frame::Literal {
                    bytes: b"}".to_vec(),
                    pos: 0,
                });
                for (idx, (key, prop_schema)) in properties.into_iter().enumerate().rev() {
                    self.stack.push(Frame::Value(prop_schema));
                    let mut prefix = Vec::with_capacity(key.len() + 4);
                    prefix.push(if idx == 0 { b'{' } else { b',' });
                    prefix.extend_from_slice(&encode_json_string_literal(&key));
                    prefix.push(b':');
                    self.stack.push(Frame::Literal {
                        bytes: prefix,
                        pos: 0,
                    });
                }
            }
        }
    }

    /// Test whether feeding `bytes` leaves the grammar in a valid (partial or complete) state.
    #[must_use]
    pub fn try_advance_bytes(&self, bytes: &[u8]) -> Option<Self> {
        if bytes.is_empty() {
            return None;
        }
        let mut next = self.clone();
        for &b in bytes {
            if !next.step_byte_inner(b) {
                return None;
            }
        }
        Some(next)
    }
}

/// Token-level constrained logits mask enforcing 100% [`JsonSchema`]-valid generation.
#[derive(Debug, Clone)]
pub struct ConstrainedDecoder {
    state: JsonGrammarState,
    token_bytes: Vec<Vec<u8>>,
    generated_bytes: Vec<u8>,
}

impl ConstrainedDecoder {
    /// Build a [`ConstrainedDecoder`] for `schema` using `tokenizer`'s vocabulary.
    pub fn new(schema: JsonSchema, tokenizer: &dyn Tokenizer) -> InferResult<Self> {
        let vocab_size = tokenizer.vocab_size();
        let mut token_bytes = Vec::with_capacity(vocab_size);
        for id in 0..vocab_size {
            let bytes = tokenizer.token_raw_bytes(id as u32).unwrap_or_default();
            token_bytes.push(bytes);
        }
        Ok(Self {
            state: JsonGrammarState::new(schema),
            token_bytes,
            generated_bytes: Vec::new(),
        })
    }

    /// Returns `true` when the generated JSON document is complete.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.state.is_complete()
    }

    /// Decoded UTF-8 JSON output accumulated so far.
    #[must_use]
    pub fn generated_text(&self) -> String {
        String::from_utf8_lossy(&self.generated_bytes).into_owned()
    }

    /// Mask all grammar-illegal tokens in `logits` to `f32::NEG_INFINITY`.
    pub fn mask_logits(&self, logits: &mut [f32], eos_token_id: Option<u32>) -> InferResult<()> {
        let mut allowed_count = 0usize;
        for (id, logit) in logits.iter_mut().enumerate() {
            if self.state.is_complete() {
                if eos_token_id == Some(id as u32) {
                    allowed_count += 1;
                } else {
                    *logit = f32::NEG_INFINITY;
                }
                continue;
            }
            let valid = self
                .token_bytes
                .get(id)
                .is_some_and(|b| self.state.try_advance_bytes(b).is_some());
            if valid {
                allowed_count += 1;
            } else {
                *logit = f32::NEG_INFINITY;
            }
        }
        if allowed_count == 0 {
            return Err(InferError::InvalidSamplingConfig(
                "constrained JSON grammar has zero valid next tokens in vocabulary".into(),
            ));
        }
        Ok(())
    }

    /// Advance the grammar state after sampling `token_id`.
    pub fn accept_token(&mut self, token_id: u32) -> InferResult<()> {
        let bytes = self.token_bytes.get(token_id as usize).ok_or_else(|| {
            InferError::InvalidSamplingConfig(format!("invalid token id {token_id}"))
        })?;
        let next = self.state.try_advance_bytes(bytes).ok_or_else(|| {
            InferError::InvalidSamplingConfig(format!(
                "token {token_id} ({bytes:?}) violates JSON schema grammar"
            ))
        })?;
        self.state = next;
        self.generated_bytes.extend_from_slice(bytes);
        Ok(())
    }
}

/// Generate a guaranteed schema-valid JSON string from `model` using [`ConstrainedDecoder`].
pub fn generate_json_constrained(
    model: &dyn InferenceModel,
    tokenizer: &dyn Tokenizer,
    prompt: &str,
    schema: &JsonSchema,
    sampling: &SamplingConfig,
) -> InferResult<serde_json::Value> {
    sampling.validate()?;
    let mut decoder = ConstrainedDecoder::new(schema.clone(), tokenizer)?;
    let mut sampler = StandardSampler::new(sampling.clone())?;
    let mut cache = model.new_kv_cache();

    let mut prompt_ids: Vec<usize> = tokenizer
        .encode(prompt)?
        .into_iter()
        .map(|id| id as usize)
        .collect();
    if prompt_ids.is_empty() {
        prompt_ids.push(0);
    }

    let vocab = model.config().vocab_size;
    let eos_id = tokenizer.special_token_id(SpecialTokens::EOS).or_else(|| {
        tokenizer
            .encode(SpecialTokens::EOS)
            .ok()
            .and_then(|v| (v.len() == 1).then_some(v[0]))
    });
    let mut history: Vec<u32> = prompt_ids.iter().map(|&id| id as u32).collect();

    let prefill = model.forward_logits(&prompt_ids, 1, prompt_ids.len(), &mut cache)?;
    let mut logits = prefill
        .narrow(1, prompt_ids.len() - 1, 1)?
        .reshape([vocab])?
        .to_vec_f32()?;

    for _ in 0..sampling.max_new_tokens {
        if decoder.is_complete() {
            break;
        }
        decoder.mask_logits(&mut logits, eos_id)?;
        let next_tok = sampler.sample(&logits, &history)?;
        if eos_id == Some(next_tok) && decoder.is_complete() {
            break;
        }
        decoder.accept_token(next_tok)?;
        history.push(next_tok);

        if decoder.is_complete() {
            break;
        }
        let step_out = model.forward_logits(&[next_tok as usize], 1, 1, &mut cache)?;
        logits = step_out.reshape([vocab])?.to_vec_f32()?;
    }

    let raw_json = decoder.generated_text();
    let parsed: serde_json::Value = serde_json::from_str(&raw_json).map_err(|e| {
        InferError::InvalidSamplingConfig(format!(
            "generated output `{raw_json}` is not valid JSON: {e}"
        ))
    })?;
    schema
        .validate(&parsed)
        .map_err(|e| InferError::InvalidSamplingConfig(format!("schema validation failed: {e}")))?;
    Ok(parsed)
}

// ---------------------------------------------------------------------------
// Tool-Calling Definition & Parser
// ---------------------------------------------------------------------------

/// Tool/Function specification exposed to an LLM for structured tool calling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub parameters: JsonSchema,
}

/// Parsed tool invocation emitted by an LLM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
}

/// Extract structured [`ToolCall`]s from LLM output text.
///
/// Supports:
/// 1. `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` blocks
/// 2. Markdown ````json { "name": "...", "arguments": {...} } ```` blocks
/// 3. Raw JSON objects `{"name": "...", "arguments": {...}}` or `{"tool_calls": [...]}`
#[must_use]
pub fn parse_tool_calls(text: &str) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    let mut rest = text;
    let mut idx = 0usize;

    // 1. Extract all `<tool_call>...</tool_call>` XML-tagged blocks.
    while let Some(start) = rest.find("<tool_call>") {
        let after_start = &rest[start + "<tool_call>".len()..];
        let Some(end) = after_start.find("</tool_call>") else {
            break;
        };
        let payload = after_start[..end].trim();
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(payload) {
            extract_tool_call_value(&val, &mut calls, &mut idx);
        }
        rest = &after_start[end + "</tool_call>".len()..];
    }

    if !calls.is_empty() {
        return calls;
    }

    // 2. Try stripping optional markdown ```json fences or parsing raw JSON.
    let trimmed = text.trim();
    let candidate = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .and_then(|s| s.strip_suffix("```"))
        .map_or(trimmed, str::trim);

    if let Ok(val) = serde_json::from_str::<serde_json::Value>(candidate) {
        extract_tool_call_value(&val, &mut calls, &mut idx);
    }

    calls
}

fn extract_tool_call_value(val: &serde_json::Value, out: &mut Vec<ToolCall>, next_idx: &mut usize) {
    if let Some(arr) = val.get("tool_calls").and_then(serde_json::Value::as_array) {
        for item in arr {
            extract_tool_call_value(item, out, next_idx);
        }
        return;
    }
    if let Some(name) = val.get("name").and_then(serde_json::Value::as_str) {
        let arguments = val
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::new()));
        let id = val
            .get("id")
            .and_then(serde_json::Value::as_str)
            .map_or_else(
                || {
                    *next_idx += 1;
                    format!("call_{}", *next_idx)
                },
                ToOwned::to_owned,
            );
        out.push(ToolCall {
            id,
            name: name.to_owned(),
            arguments,
        });
    }
}

/// Validate a [`ToolCall`] against a list of registered [`ToolDefinition`]s.
pub fn validate_tool_call(call: &ToolCall, tools: &[ToolDefinition]) -> Result<(), String> {
    let Some(def) = tools.iter().find(|t| t.name == call.name) else {
        return Err(format!("unknown tool `{}`", call.name));
    };
    def.parameters.validate(&call.arguments)
}

#[cfg(test)]
mod tests {
    use bitos_ai_model::{ModelConfig, TransformerLM};
    use bitos_ai_tokenizer::ByteLevelTokenizer;

    use super::*;

    #[test]
    fn constrained_decoding_guarantees_100_percent_schema_valid_json() {
        let tok = ByteLevelTokenizer::new();
        let cfg = ModelConfig {
            vocab_size: tok.vocab_size(),
            d_model: 32,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 256,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        let model = TransformerLM::new(cfg, 42).unwrap();

        let schema = JsonSchema::Object {
            properties: vec![
                ("lang".into(), JsonSchema::string_enum(["en", "th", "lo"])),
                ("score".into(), JsonSchema::Integer),
                ("ok".into(), JsonSchema::Boolean),
            ],
            required: vec!["lang".into(), "score".into(), "ok".into()],
        };

        // Even with an untrained random-weight model and non-zero temperature,
        // ConstrainedDecoder guarantees 100% schema-valid JSON on every seed!
        for seed in [1u64, 7, 42] {
            let sampling = SamplingConfig {
                temperature: 0.8,
                top_k: 40,
                top_p: 0.95,
                min_p: 0.0,
                repetition_penalty: 1.0,
                frequency_penalty: 0.0,
                presence_penalty: 0.0,
                max_new_tokens: 96,
                seed,
                stop_sequences: Vec::new(),
            };
            let val =
                generate_json_constrained(&model, &tok, "Rate this:", &schema, &sampling).unwrap();
            assert!(schema.validate(&val).is_ok());
            assert!(matches!(val["lang"].as_str(), Some("en" | "th" | "lo")));
            assert!(val["score"].is_i64());
            assert!(val["ok"].is_boolean());
        }
    }

    #[test]
    fn grammar_marks_top_level_numeric_primitives_complete_and_rejects_bad_bytes() {
        let mut int_state = JsonGrammarState::new(JsonSchema::Integer);
        assert!(!int_state.is_complete());
        assert!(int_state.step_byte(b'-'));
        assert!(!int_state.is_complete());
        assert!(!int_state.step_byte(b'x'));
        assert!(int_state.step_byte(b'4'));
        assert!(int_state.is_complete());

        let mut num_state = JsonGrammarState::new(JsonSchema::Number);
        assert!(num_state.step_byte(b'1'));
        assert!(num_state.is_complete());
        assert!(num_state.step_byte(b'.'));
        assert!(!num_state.is_complete());
        assert!(!num_state.step_byte(b'}'));
        assert!(num_state.step_byte(b'5'));
        assert!(num_state.is_complete());

        let mut bool_state = JsonGrammarState::new(JsonSchema::Boolean);
        for b in b"true" {
            assert!(bool_state.step_byte(*b));
        }
        assert!(bool_state.is_complete());
        assert!(!bool_state.step_byte(b'x'));

        let mut str_state = JsonGrammarState::new(JsonSchema::string());
        assert!(str_state.step_byte(b'"'));
        assert!(!str_state.is_complete());
        assert!(str_state.step_byte(b'a'));
        assert!(str_state.step_byte(b'"'));
        assert!(str_state.is_complete());

        // Leading zeros are rejected (JSON numbers cannot be `01`).
        let mut zero = JsonGrammarState::new(JsonSchema::Integer);
        assert!(zero.step_byte(b'0'));
        assert!(zero.is_complete());
        assert!(!zero.step_byte(b'1'));
        let mut num_zero = JsonGrammarState::new(JsonSchema::Number);
        assert!(num_zero.step_byte(b'0'));
        assert!(num_zero.step_byte(b'.'));
        assert!(num_zero.step_byte(b'5'));
        assert!(num_zero.is_complete());

        // Keys and enum values requiring JSON escaping compile to valid JSON bytes.
        let escaped = JsonGrammarState::new(JsonSchema::Object {
            properties: vec![("a\"b".into(), JsonSchema::string_enum(["x\\y", "ok"]))],
            required: vec!["a\"b".into()],
        });
        let mut state = escaped;
        for b in b"{\"a\\\"b\":\"ok\"}" {
            assert!(state.step_byte(*b), "failed byte {}", *b as char);
        }
        assert!(state.is_complete());
    }

    #[test]
    fn tool_call_parser_extracts_and_validates_xml_and_json_formats() {
        let weather_tool = ToolDefinition {
            name: "get_weather".into(),
            description: "Fetch weather for a city".into(),
            parameters: JsonSchema::Object {
                properties: vec![
                    ("city".into(), JsonSchema::string()),
                    ("unit".into(), JsonSchema::string_enum(["c", "f"])),
                ],
                required: vec!["city".into()],
            },
        };

        let xml_out = r#"Sure! <tool_call>{"name":"get_weather","arguments":{"city":"Vientiane","unit":"c"}}</tool_call>"#;
        let calls = parse_tool_calls(xml_out);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments["city"], "Vientiane");
        assert!(validate_tool_call(&calls[0], std::slice::from_ref(&weather_tool)).is_ok());

        let bad_out = r#"```json
{"name":"get_weather","arguments":{"city":"Bangkok","unit":"kelvin"}}
```"#;
        let bad_calls = parse_tool_calls(bad_out);
        assert_eq!(bad_calls.len(), 1);
        assert!(validate_tool_call(&bad_calls[0], &[weather_tool]).is_err());
    }
}
