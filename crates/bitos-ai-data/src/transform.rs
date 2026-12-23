//! Document cleaning, format conversion, and UTF-8-safe chunking (T-16.2).
//!
//! Converts between plain text, Markdown, JSON, JSONL, CSV, and optional Parquet
//! payloads while producing deterministic SHA-256 digests for every chunk and for
//! the encoded output bytes (used by the `file-transform` Swarm service and CLI).

use std::fmt::Write as _;
#[cfg(feature = "parquet")]
use std::fs;
#[cfg(feature = "parquet")]
use std::path::PathBuf;
#[cfg(feature = "parquet")]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "parquet")]
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::clean::strip_html_and_normalize;
use crate::error::{DataError, DataResult};

#[cfg(feature = "parquet")]
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Supported document formats for `file-transform` conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FileFormat {
    /// Plain UTF-8 text (document per line).
    Txt,
    /// Markdown text (document per paragraph).
    Md,
    /// JSON document or array/object containing text fields.
    Json,
    /// Newline-delimited JSON with `text`/`content` fields.
    Jsonl,
    /// RFC 4180-style CSV with a header row (prefers a `text` column).
    Csv,
    /// Apache Parquet with a single UTF-8 text column.
    Parquet,
}

impl FileFormat {
    /// Parse a format label or file extension (with optional leading `.`).
    pub fn parse(raw: &str) -> DataResult<Self> {
        let normalized = raw.trim().trim_start_matches('.').to_ascii_lowercase();
        match normalized.as_str() {
            "txt" | "text" => Ok(Self::Txt),
            "md" | "markdown" => Ok(Self::Md),
            "json" => Ok(Self::Json),
            "jsonl" | "ndjson" => Ok(Self::Jsonl),
            "csv" => Ok(Self::Csv),
            "parquet" => Ok(Self::Parquet),
            other => Err(DataError::Transform(format!(
                "unsupported file format `{other}` (expected txt, md, json, jsonl, csv, or parquet)"
            ))),
        }
    }

    /// Stable lowercase format label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Txt => "txt",
            Self::Md => "md",
            Self::Json => "json",
            Self::Jsonl => "jsonl",
            Self::Csv => "csv",
            Self::Parquet => "parquet",
        }
    }

    /// MIME type corresponding to this format.
    #[must_use]
    pub const fn mime_type(self) -> &'static str {
        match self {
            Self::Txt => "text/plain",
            Self::Md => "text/markdown",
            Self::Json => "application/json",
            Self::Jsonl => "application/x-ndjson",
            Self::Csv => "text/csv",
            Self::Parquet => "application/vnd.apache.parquet",
        }
    }

    /// Canonical file extension (without leading `.`).
    #[must_use]
    pub const fn extension(self) -> &'static str {
        self.as_str()
    }
}

/// Configuration for a single `file-transform` conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransformConfig {
    /// Input document format.
    pub from: FileFormat,
    /// Output document format.
    pub to: FileFormat,
    /// Maximum Unicode scalar values per output chunk.
    pub chunk_chars: usize,
    /// Apply HTML stripping and whitespace normalization when enabled.
    pub clean: bool,
}

impl Default for TransformConfig {
    fn default() -> Self {
        Self {
            from: FileFormat::Txt,
            to: FileFormat::Txt,
            chunk_chars: 512,
            clean: true,
        }
    }
}

impl TransformConfig {
    /// Validate chunk sizing and format constraints.
    pub fn validate(&self) -> DataResult<()> {
        if self.chunk_chars == 0 {
            return Err(DataError::Transform(
                "chunk_chars must be greater than 0".into(),
            ));
        }
        Ok(())
    }
}

/// One transformed, UTF-8-safe text chunk with its lowercase hex SHA-256.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransformChunk {
    /// Zero-based chunk index within the transformed output.
    pub index: usize,
    /// Chunk text (at most `chunk_chars` Unicode scalar values).
    pub text: String,
    /// Lowercase hex SHA-256 of the chunk's UTF-8 text.
    pub sha256: String,
}

/// Full conversion result including encoded output bytes and digests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransformOutput {
    /// Output format.
    pub format: FileFormat,
    /// Ordered transformed chunks.
    pub chunks: Vec<TransformChunk>,
    /// Encoded output payload in `format`.
    pub output_bytes: Vec<u8>,
    /// Lowercase hex SHA-256 of `output_bytes`.
    pub output_sha256: String,
    /// MIME type of `output_bytes`.
    pub mime_type: String,
}

/// Compute a lowercase hexadecimal SHA-256 digest for `data`.
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Deterministic document transformer (cleaning, chunking, format conversion).
#[derive(Debug, Clone, Copy, Default)]
pub struct FileTransformer;

impl FileTransformer {
    /// Create a transformer instance.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Parse, optionally clean, chunk, and encode `input` according to `config`.
    pub fn transform(&self, input: &[u8], config: &TransformConfig) -> DataResult<TransformOutput> {
        config.validate()?;
        let documents = parse_documents(input, config.from)?;
        let mut chunks = Vec::new();
        for document in documents {
            let prepared = if config.clean {
                strip_html_and_normalize(&document)
            } else {
                document
            };
            if prepared.trim().is_empty() {
                continue;
            }
            for piece in split_chars(&prepared, config.chunk_chars) {
                let index = chunks.len();
                chunks.push(self.transform_chunk(index, &piece, config.chunk_chars, false)?);
            }
        }
        let output_bytes = encode_output(config.to, &chunks)?;
        let output_sha256 = sha256_hex(&output_bytes);
        Ok(TransformOutput {
            format: config.to,
            chunks,
            output_bytes,
            output_sha256,
            mime_type: config.to.mime_type().to_owned(),
        })
    }

    /// Build one [`TransformChunk`] from `text`, optionally cleaning it and enforcing
    /// the maximum character count (handy for Swarm workers processing one shard).
    pub fn transform_chunk(
        &self,
        index: usize,
        text: &str,
        chunk_chars: usize,
        clean: bool,
    ) -> DataResult<TransformChunk> {
        if chunk_chars == 0 {
            return Err(DataError::Transform(
                "chunk_chars must be greater than 0".into(),
            ));
        }
        let prepared = if clean {
            strip_html_and_normalize(text)
        } else {
            text.to_owned()
        };
        let char_count = prepared.chars().count();
        if char_count > chunk_chars {
            return Err(DataError::Transform(format!(
                "chunk at index {index} has {char_count} characters, exceeding chunk_chars {chunk_chars}"
            )));
        }
        let sha256 = sha256_hex(prepared.as_bytes());
        Ok(TransformChunk {
            index,
            text: prepared,
            sha256,
        })
    }
}

fn parse_documents(input: &[u8], format: FileFormat) -> DataResult<Vec<String>> {
    match format {
        FileFormat::Txt => parse_txt_documents(input),
        FileFormat::Md => parse_markdown_documents(input),
        FileFormat::Json => parse_json_documents(input),
        FileFormat::Jsonl => parse_jsonl_documents(input),
        FileFormat::Csv => parse_csv_documents(input),
        FileFormat::Parquet => parse_parquet_documents(input),
    }
}

fn utf8_text<'a>(input: &'a [u8], label: &str) -> DataResult<&'a str> {
    std::str::from_utf8(input)
        .map_err(|err| DataError::Transform(format!("{label} input is not valid UTF-8: {err}")))
}

fn parse_txt_documents(input: &[u8]) -> DataResult<Vec<String>> {
    let text = utf8_text(input, "txt")?;
    Ok(text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(ToOwned::to_owned)
        .collect())
}

fn parse_markdown_documents(input: &[u8]) -> DataResult<Vec<String>> {
    let text = utf8_text(input, "markdown")?;
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    Ok(normalized
        .split("\n\n")
        .map(str::trim)
        .filter(|paragraph| !paragraph.is_empty())
        .map(ToOwned::to_owned)
        .collect())
}

fn extract_json_text<'a>(value: &'a Value, location: &str) -> DataResult<&'a str> {
    value
        .get("text")
        .or_else(|| value.get("content"))
        .and_then(Value::as_str)
        .ok_or_else(|| {
            DataError::Transform(format!(
                "{location} must contain a string `text` or `content` field"
            ))
        })
}

fn parse_json_documents(input: &[u8]) -> DataResult<Vec<String>> {
    let value: Value = serde_json::from_slice(input)
        .map_err(|err| DataError::Transform(format!("invalid JSON input: {err}")))?;
    let mut documents = Vec::new();
    match value {
        Value::String(text) => documents.push(text),
        Value::Array(items) => {
            for (index, item) in items.into_iter().enumerate() {
                match item {
                    Value::String(text) => documents.push(text),
                    Value::Object(_) => {
                        let text = extract_json_text(&item, &format!("JSON item {index}"))?;
                        documents.push(text.to_owned());
                    }
                    other => {
                        return Err(DataError::Transform(format!(
                            "JSON item {index} must be a string or object, got {}",
                            json_type_name(&other)
                        )));
                    }
                }
            }
        }
        Value::Object(_) => {
            let text = extract_json_text(&value, "JSON document")?;
            documents.push(text.to_owned());
        }
        other => {
            return Err(DataError::Transform(format!(
                "JSON root must be a string, array, or object, got {}",
                json_type_name(&other)
            )));
        }
    }
    Ok(documents)
}

fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn parse_jsonl_documents(input: &[u8]) -> DataResult<Vec<String>> {
    let text = utf8_text(input, "jsonl")?;
    let mut documents = Vec::new();
    for (line_index, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(trimmed).map_err(|err| {
            DataError::Transform(format!("invalid JSON on line {}: {err}", line_index + 1))
        })?;
        match value {
            Value::String(text) => documents.push(text),
            Value::Object(_) => {
                let text = extract_json_text(&value, &format!("JSONL line {}", line_index + 1))?;
                documents.push(text.to_owned());
            }
            other => {
                return Err(DataError::Transform(format!(
                    "JSONL line {} must be a string or object, got {}",
                    line_index + 1,
                    json_type_name(&other)
                )));
            }
        }
    }
    Ok(documents)
}

fn parse_csv_documents(input: &[u8]) -> DataResult<Vec<String>> {
    let text = utf8_text(input, "csv")?;
    let records = parse_csv_records(text)?;
    if records.is_empty() {
        return Ok(Vec::new());
    }
    let header = &records[0];
    let column = header
        .iter()
        .position(|name| name.trim().eq_ignore_ascii_case("text"))
        .or_else(|| {
            header
                .iter()
                .position(|name| name.trim().eq_ignore_ascii_case("content"))
        })
        .unwrap_or(0);
    Ok(records
        .into_iter()
        .skip(1)
        .filter_map(|row| row.into_iter().nth(column))
        .collect())
}

fn parse_csv_records(input: &str) -> DataResult<Vec<Vec<String>>> {
    let mut records = Vec::new();
    let mut record = Vec::new();
    let mut field = String::new();
    let mut field_touched = false;
    let mut in_quotes = false;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(ch);
            }
            field_touched = true;
            continue;
        }
        match ch {
            '"' => {
                if field.is_empty() {
                    in_quotes = true;
                    field_touched = true;
                } else {
                    return Err(DataError::Transform(
                        "unexpected `\"` inside unquoted CSV field".into(),
                    ));
                }
            }
            ',' => {
                record.push(std::mem::take(&mut field));
                field_touched = false;
            }
            '\r' | '\n' => {
                if ch == '\r' && chars.peek() == Some(&'\n') {
                    let _ = chars.next();
                }
                record.push(std::mem::take(&mut field));
                field_touched = false;
                let is_blank = record.len() == 1 && record[0].is_empty();
                if is_blank {
                    record.clear();
                } else {
                    records.push(std::mem::take(&mut record));
                }
            }
            other => {
                field.push(other);
                field_touched = true;
            }
        }
    }
    if in_quotes {
        return Err(DataError::Transform(
            "unterminated quoted field in CSV input".into(),
        ));
    }
    if field_touched || !field.is_empty() || !record.is_empty() {
        record.push(field);
        records.push(record);
    }
    Ok(records)
}

#[cfg(feature = "parquet")]
fn temp_parquet_path(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "bitos-ai-transform-{label}-{}-{nanos}-{counter}.parquet",
        std::process::id()
    ))
}

fn parse_parquet_documents(input: &[u8]) -> DataResult<Vec<String>> {
    #[cfg(feature = "parquet")]
    {
        let path = temp_parquet_path("in");
        let result = (|| -> DataResult<Vec<String>> {
            fs::write(&path, input)?;
            crate::parquet::read_parquet_documents(&path, None)
        })();
        let _ = fs::remove_file(&path);
        result
    }
    #[cfg(not(feature = "parquet"))]
    {
        let _ = input;
        Err(DataError::Transform(
            "Parquet support requires enabling the `parquet` feature".into(),
        ))
    }
}

fn encode_output(format: FileFormat, chunks: &[TransformChunk]) -> DataResult<Vec<u8>> {
    match format {
        FileFormat::Txt => {
            let mut out = chunks
                .iter()
                .map(|chunk| chunk.text.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            if !out.is_empty() {
                out.push('\n');
            }
            Ok(out.into_bytes())
        }
        FileFormat::Md => {
            let mut out = chunks
                .iter()
                .map(|chunk| chunk.text.as_str())
                .collect::<Vec<_>>()
                .join("\n\n");
            if !out.is_empty() {
                out.push('\n');
            }
            Ok(out.into_bytes())
        }
        FileFormat::Json => {
            let texts: Vec<&str> = chunks.iter().map(|chunk| chunk.text.as_str()).collect();
            serde_json::to_vec(&texts)
                .map_err(|err| DataError::Transform(format!("failed to encode JSON output: {err}")))
        }
        FileFormat::Jsonl => {
            let mut out = String::new();
            for chunk in chunks {
                let line = serde_json::to_string(&serde_json::json!({ "text": &chunk.text }))
                    .map_err(|err| {
                        DataError::Transform(format!("failed to encode JSONL output: {err}"))
                    })?;
                out.push_str(&line);
                out.push('\n');
            }
            Ok(out.into_bytes())
        }
        FileFormat::Csv => {
            let mut out = String::from("text\n");
            for chunk in chunks {
                out.push_str(&escape_csv_field(&chunk.text));
                out.push('\n');
            }
            Ok(out.into_bytes())
        }
        FileFormat::Parquet => encode_parquet_output(chunks),
    }
}

fn escape_csv_field(text: &str) -> String {
    let needs_quotes = text.chars().any(|ch| matches!(ch, ',' | '"' | '\n' | '\r'));
    if needs_quotes {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_owned()
    }
}

fn encode_parquet_output(chunks: &[TransformChunk]) -> DataResult<Vec<u8>> {
    #[cfg(feature = "parquet")]
    {
        let path = temp_parquet_path("out");
        let result = (|| -> DataResult<Vec<u8>> {
            let rows: Vec<&str> = chunks.iter().map(|chunk| chunk.text.as_str()).collect();
            crate::parquet::write_uncompressed_text_parquet(&path, "text", &rows)?;
            Ok(fs::read(&path)?)
        })();
        let _ = fs::remove_file(&path);
        result
    }
    #[cfg(not(feature = "parquet"))]
    {
        let _ = chunks;
        Err(DataError::Transform(
            "Parquet output requires enabling the `parquet` feature".into(),
        ))
    }
}

fn split_chars(text: &str, chunk_chars: usize) -> Vec<String> {
    if chunk_chars == 0 {
        return Vec::new();
    }
    let mut pieces = Vec::new();
    let mut current = String::new();
    let mut count = 0usize;
    for ch in text.chars() {
        if count == chunk_chars {
            pieces.push(std::mem::take(&mut current));
            count = 0;
        }
        current.push(ch);
        count += 1;
    }
    if !current.is_empty() {
        pieces.push(current);
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_formats_and_exposes_metadata() {
        assert_eq!(FileFormat::parse("text").unwrap(), FileFormat::Txt);
        assert_eq!(FileFormat::parse(".MD").unwrap(), FileFormat::Md);
        assert_eq!(FileFormat::parse("markdown").unwrap(), FileFormat::Md);
        assert_eq!(FileFormat::parse("json").unwrap(), FileFormat::Json);
        assert_eq!(FileFormat::parse("ndjson").unwrap(), FileFormat::Jsonl);
        assert_eq!(FileFormat::parse("csv").unwrap(), FileFormat::Csv);
        assert_eq!(FileFormat::parse("parquet").unwrap(), FileFormat::Parquet);
        assert!(FileFormat::parse("xml").is_err());

        assert_eq!(FileFormat::Jsonl.as_str(), "jsonl");
        assert_eq!(FileFormat::Jsonl.extension(), "jsonl");
        assert_eq!(FileFormat::Json.mime_type(), "application/json");
        assert_eq!(FileFormat::Csv.mime_type(), "text/csv");
        let defaults = TransformConfig::default();
        assert_eq!(defaults.chunk_chars, 512);
        assert!(defaults.clean);
        assert!(defaults.validate().is_ok());
        let bad = TransformConfig {
            chunk_chars: 0,
            ..defaults
        };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn txt_to_jsonl_is_deterministic_and_hashes_match() {
        let transformer = FileTransformer::new();
        let config = TransformConfig {
            from: FileFormat::Txt,
            to: FileFormat::Jsonl,
            chunk_chars: 512,
            clean: false,
        };
        let output = transformer.transform(b"Hello\nWorld\n", &config).unwrap();
        assert_eq!(output.chunks.len(), 2);
        assert_eq!(output.chunks[0].index, 0);
        assert_eq!(output.chunks[0].text, "Hello");
        assert_eq!(output.chunks[0].sha256, sha256_hex(b"Hello"));
        assert_eq!(output.chunks[1].text, "World");
        assert_eq!(output.format, FileFormat::Jsonl);
        assert_eq!(output.mime_type, "application/x-ndjson");
        assert_eq!(
            String::from_utf8(output.output_bytes.clone()).unwrap(),
            "{\"text\":\"Hello\"}\n{\"text\":\"World\"}\n"
        );
        assert_eq!(output.output_sha256, sha256_hex(&output.output_bytes));

        let again = transformer.transform(b"Hello\nWorld\n", &config).unwrap();
        assert_eq!(output, again);
    }

    #[test]
    fn csv_with_quotes_commas_and_newlines_converts_to_json() {
        let transformer = FileTransformer::new();
        let csv = b"id,text\n1,\"Hello, \"\"world\"\"\"\n2,\"Line1\nLine2\"\n";
        let config = TransformConfig {
            from: FileFormat::Csv,
            to: FileFormat::Json,
            chunk_chars: 512,
            clean: false,
        };
        let output = transformer.transform(csv, &config).unwrap();
        assert_eq!(output.chunks.len(), 2);
        assert_eq!(output.chunks[0].text, "Hello, \"world\"");
        assert_eq!(output.chunks[1].text, "Line1\nLine2");
        let decoded: Value = serde_json::from_slice(&output.output_bytes).unwrap();
        assert_eq!(
            decoded,
            serde_json::json!(["Hello, \"world\"", "Line1\nLine2"])
        );
    }

    #[test]
    fn json_and_jsonl_inputs_convert_to_markdown() {
        let transformer = FileTransformer::new();
        let json = br##"[{"text":"# Title"},{"content":"Body paragraph."}]"##;
        let config = TransformConfig {
            from: FileFormat::Json,
            to: FileFormat::Md,
            chunk_chars: 512,
            clean: false,
        };
        let output = transformer.transform(json, &config).unwrap();
        assert_eq!(output.chunks.len(), 2);
        assert_eq!(
            String::from_utf8(output.output_bytes).unwrap(),
            "# Title\n\nBody paragraph.\n"
        );

        let jsonl = b"{\"text\":\"alpha\"}\n{\"content\":\"beta\"}\n";
        let cfg_jsonl = TransformConfig {
            from: FileFormat::Jsonl,
            to: FileFormat::Json,
            chunk_chars: 512,
            clean: false,
        };
        let out = transformer.transform(jsonl, &cfg_jsonl).unwrap();
        let decoded: Value = serde_json::from_slice(&out.output_bytes).unwrap();
        assert_eq!(decoded, serde_json::json!(["alpha", "beta"]));
        assert!(
            transformer
                .transform(b"{\"text\":\"ok\"}\nnot-json", &cfg_jsonl)
                .is_err()
        );
    }

    #[test]
    fn multilingual_chunking_is_utf8_safe_and_bounded() {
        let transformer = FileTransformer::new();
        let lao = "ສະບາຍດີພາສາລາວ";
        let thai = "สวัสดีครับปัญญาประดิษฐ์";
        let text = format!("{lao}{thai}");
        let config = TransformConfig {
            from: FileFormat::Txt,
            to: FileFormat::Json,
            chunk_chars: 5,
            clean: false,
        };
        let output = transformer.transform(text.as_bytes(), &config).unwrap();
        assert!(output.chunks.len() > 1);
        for chunk in &output.chunks {
            assert!(chunk.text.chars().count() <= 5);
            assert_eq!(chunk.sha256, sha256_hex(chunk.text.as_bytes()));
        }
        let joined: String = output.chunks.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(joined, text);
        assert!(joined.contains("ສະບາຍດີ"));
        assert!(joined.contains("สวัสดีครับ"));
    }

    #[test]
    fn clean_toggle_strips_html_and_normalizes_whitespace() {
        let transformer = FileTransformer::new();
        let input = b"<p>Hello &amp;   <b>world</b></p>\n";
        let cleaned = transformer
            .transform(
                input,
                &TransformConfig {
                    from: FileFormat::Txt,
                    to: FileFormat::Txt,
                    chunk_chars: 64,
                    clean: true,
                },
            )
            .unwrap();
        assert_eq!(cleaned.chunks.len(), 1);
        assert_eq!(cleaned.chunks[0].text, "Hello & world");
        assert_eq!(
            String::from_utf8(cleaned.output_bytes).unwrap(),
            "Hello & world\n"
        );

        let raw = transformer
            .transform(
                input,
                &TransformConfig {
                    from: FileFormat::Txt,
                    to: FileFormat::Txt,
                    chunk_chars: 64,
                    clean: false,
                },
            )
            .unwrap();
        assert_eq!(raw.chunks[0].text, "<p>Hello &amp;   <b>world</b></p>");
    }

    #[test]
    fn csv_output_escapes_comas_quotes_and_newlines() {
        let transformer = FileTransformer::new();
        let output = transformer
            .transform(
                b"id,text\n1,\"a,\"\"b,c\"\"\"\n2,\"line1\nline2\"\n",
                &TransformConfig {
                    from: FileFormat::Csv,
                    to: FileFormat::Csv,
                    chunk_chars: 512,
                    clean: false,
                },
            )
            .unwrap();
        assert_eq!(
            String::from_utf8(output.output_bytes.clone()).unwrap(),
            "text\n\"a,\"\"b,c\"\"\"\n\"line1\nline2\"\n"
        );

        let roundtrip = transformer
            .transform(
                &output.output_bytes,
                &TransformConfig {
                    from: FileFormat::Csv,
                    to: FileFormat::Json,
                    chunk_chars: 512,
                    clean: false,
                },
            )
            .unwrap();
        let decoded: Value = serde_json::from_slice(&roundtrip.output_bytes).unwrap();
        assert_eq!(decoded, serde_json::json!(["a,\"b,c\"", "line1\nline2"]));
    }

    #[test]
    fn chunk_helper_enforces_limit_and_cleans() {
        let transformer = FileTransformer::new();
        let chunk = transformer
            .transform_chunk(3, "<b>Lao ສະບາຍດີ</b>", 64, true)
            .unwrap();
        assert_eq!(chunk.index, 3);
        assert_eq!(chunk.text, "Lao ສະບາຍດີ");
        assert_eq!(chunk.sha256, sha256_hex(chunk.text.as_bytes()));
        assert!(transformer.transform_chunk(0, "abcdef", 3, false).is_err());
    }

    #[cfg(feature = "parquet")]
    #[test]
    fn parquet_conversion_roundtrips_when_feature_enabled() {
        let path = temp_parquet_path("test");
        crate::parquet::write_uncompressed_text_parquet(
            &path,
            "text",
            &["first document", "second ສະບາຍດີ"],
        )
        .unwrap();
        let bytes = fs::read(&path).unwrap();
        let _ = fs::remove_file(&path);

        let transformer = FileTransformer::new();
        let output = transformer
            .transform(
                &bytes,
                &TransformConfig {
                    from: FileFormat::Parquet,
                    to: FileFormat::Jsonl,
                    chunk_chars: 512,
                    clean: false,
                },
            )
            .unwrap();
        assert_eq!(output.chunks.len(), 2);
        assert_eq!(output.chunks[1].text, "second ສະບາຍດີ");

        let parquet_out = transformer
            .transform(
                b"{\"text\":\"one\"}\n{\"text\":\"two\"}\n",
                &TransformConfig {
                    from: FileFormat::Jsonl,
                    to: FileFormat::Parquet,
                    chunk_chars: 512,
                    clean: false,
                },
            )
            .unwrap();
        let roundtrip_path = temp_parquet_path("rt");
        fs::write(&roundtrip_path, &parquet_out.output_bytes).unwrap();
        let rows = crate::parquet::read_parquet_documents(&roundtrip_path, None).unwrap();
        let _ = fs::remove_file(&roundtrip_path);
        assert_eq!(rows, vec!["one".to_owned(), "two".to_owned()]);
    }

    #[cfg(not(feature = "parquet"))]
    #[test]
    fn parquet_without_feature_reports_clear_error() {
        let transformer = FileTransformer::new();
        let err = transformer
            .transform(
                b"PAR1",
                &TransformConfig {
                    from: FileFormat::Parquet,
                    to: FileFormat::Json,
                    chunk_chars: 512,
                    clean: true,
                },
            )
            .unwrap_err();
        assert!(err.to_string().contains("parquet` feature"));
    }
}
