//! Pure-Rust Apache Parquet (`PAR1`) streaming reader for UTF-8 text columns (T-05.2).
//!
//! Enabled via `--features parquet`. Implements the Parquet `PAR1` container format and
//! Thrift Compact Protocol metadata decoding (`FileMetaData`, `RowGroup`, `ColumnChunk`,
//! `PageHeader`) with zero heavy external dependencies, streaming `PLAIN`,
//! `PLAIN_DICTIONARY`, and `RLE_DICTIONARY`-encoded `BYTE_ARRAY` UTF-8 text rows into
//! unified [`TextRecord`]s.
//!
//! # Scope and limitations
//!
//! - Supports flat, required and optional (`max_definition_level = 1`, no repetition)
//!   columns. Optional columns decode V1 definition levels (`RLE` encoding) and skip null
//!   rows. Nested groups, repeated columns, and multi-level definition/repetition schemas
//!   return structured errors.
//! - Supports `UNCOMPRESSED`, `SNAPPY`, and `GZIP` page codecs.
//! - Supports `PLAIN`, `PLAIN_DICTIONARY`, and `RLE_DICTIONARY` data page encodings, with
//!   `PLAIN`-encoded dictionary pages. Other encodings return structured errors.
//! - Supports both legacy V1 data pages and V2 (`DataPageHeaderV2`) data pages. V2 pages
//!   follow the spec layout: uncompressed, unprefixed repetition/definition level
//!   sections followed by an independently compressed values section (compressed only
//!   when `is_compressed` is true and the column codec is not `UNCOMPRESSED`). Flat
//!   schemas only (`repetition_levels_byte_length == 0`).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::error::{DataError, DataResult};
use crate::ingest::{SKIPPED_DIRS, TextRecord};

const PARQUET_MAGIC: &[u8; 4] = b"PAR1";

// Thrift Compact Protocol type IDs
const CT_STOP: u8 = 0;
const CT_BOOL_TRUE: u8 = 1;
const CT_BOOL_FALSE: u8 = 2;
const CT_I8: u8 = 3;
const CT_I16: u8 = 4;
const CT_I32: u8 = 5;
const CT_I64: u8 = 6;
const CT_DOUBLE: u8 = 7;
const CT_BINARY: u8 = 8;
const CT_LIST: u8 = 9;
const CT_SET: u8 = 10;
const CT_MAP: u8 = 11;
const CT_STRUCT: u8 = 12;

// Parquet enums
const PARQUET_TYPE_BYTE_ARRAY: i32 = 6;
const CODEC_UNCOMPRESSED: i32 = 0;
const CODEC_SNAPPY: i32 = 1;
const CODEC_GZIP: i32 = 2;
const ENCODING_PLAIN: i32 = 0;
const ENCODING_PLAIN_DICTIONARY: i32 = 2;
const ENCODING_RLE: i32 = 3;
const ENCODING_BIT_PACKED: i32 = 4;
const ENCODING_RLE_DICTIONARY: i32 = 8;
const PAGE_TYPE_DATA_PAGE: i32 = 0;
const PAGE_TYPE_DICTIONARY_PAGE: i32 = 2;
const PAGE_TYPE_DATA_PAGE_V2: i32 = 3;
const REPETITION_REQUIRED: i32 = 0;
const REPETITION_OPTIONAL: i32 = 1;
const REPETITION_REPEATED: i32 = 2;

/// Upper bound on a single decompressed Parquet page (guards against decompression bombs).
const MAX_PAGE_UNCOMPRESSED_BYTES: usize = 512 * 1024 * 1024;

/// Minimal Thrift Compact Protocol reader for Parquet metadata & page headers.
struct CompactReader<'a> {
    buf: &'a [u8],
    pos: usize,
    source: &'a str,
}

impl<'a> CompactReader<'a> {
    const fn new(buf: &'a [u8], source: &'a str) -> Self {
        Self {
            buf,
            pos: 0,
            source,
        }
    }

    fn err(&self, msg: impl Into<String>) -> DataError {
        DataError::Source {
            source_name: self.source.to_owned(),
            reason: msg.into(),
        }
    }

    fn read_byte(&mut self) -> DataResult<u8> {
        if self.pos >= self.buf.len() {
            return Err(self.err("unexpected EOF in Parquet Thrift metadata"));
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn read_bytes(&mut self, len: usize) -> DataResult<&'a [u8]> {
        if self.pos.saturating_add(len) > self.buf.len() {
            return Err(self.err("unexpected EOF reading Parquet binary slice"));
        }
        let slice = &self.buf[self.pos..self.pos + len];
        self.pos += len;
        Ok(slice)
    }

    fn read_varint_u64(&mut self) -> DataResult<u64> {
        let mut result = 0u64;
        let mut shift = 0u32;
        loop {
            let b = self.read_byte()?;
            result |= u64::from(b & 0x7F) << shift;
            if b & 0x80 == 0 {
                return Ok(result);
            }
            shift += 7;
            if shift >= 64 {
                return Err(self.err("varint overflow in Parquet Thrift metadata"));
            }
        }
    }

    fn read_i32(&mut self) -> DataResult<i32> {
        let u = self.read_varint_u64()? as u32;
        Ok((u >> 1).cast_signed() ^ -(u & 1).cast_signed())
    }

    fn read_i64(&mut self) -> DataResult<i64> {
        let u = self.read_varint_u64()?;
        Ok((u >> 1).cast_signed() ^ -(u & 1).cast_signed())
    }

    fn read_string(&mut self) -> DataResult<String> {
        let len = self.read_varint_u64()? as usize;
        let bytes = self.read_bytes(len)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|e| self.err(format!("invalid UTF-8 in Parquet metadata string: {e}")))
    }

    /// Read next struct field `(field_id, field_type)` or `None` on `CT_STOP`.
    fn read_field_header(&mut self, last_field_id: &mut i16) -> DataResult<Option<(i16, u8)>> {
        let byte = self.read_byte()?;
        if byte == CT_STOP {
            return Ok(None);
        }
        let field_type = byte & 0x0F;
        let delta = i16::from(byte >> 4);
        let field_id = if delta == 0 {
            let u = self.read_varint_u64()? as u16;
            (u >> 1).cast_signed() ^ -(u & 1).cast_signed()
        } else {
            *last_field_id + delta
        };
        *last_field_id = field_id;
        Ok(Some((field_id, field_type)))
    }

    /// Read list/set header returning `(elem_type, count)`.
    fn read_list_header(&mut self) -> DataResult<(u8, usize)> {
        let byte = self.read_byte()?;
        let elem_type = byte & 0x0F;
        let size_nibble = byte >> 4;
        let count = if size_nibble == 0x0F {
            self.read_varint_u64()? as usize
        } else {
            usize::from(size_nibble)
        };
        Ok((elem_type, count))
    }

    fn skip_value(&mut self, field_type: u8) -> DataResult<()> {
        match field_type {
            CT_BOOL_TRUE | CT_BOOL_FALSE => Ok(()),
            CT_I8 => {
                let _ = self.read_byte()?;
                Ok(())
            }
            CT_I16 | CT_I32 | CT_I64 => {
                let _ = self.read_varint_u64()?;
                Ok(())
            }
            CT_DOUBLE => {
                let _ = self.read_bytes(8)?;
                Ok(())
            }
            CT_BINARY => {
                let len = self.read_varint_u64()? as usize;
                let _ = self.read_bytes(len)?;
                Ok(())
            }
            CT_LIST | CT_SET => {
                let (elem_type, count) = self.read_list_header()?;
                for _ in 0..count {
                    self.skip_value(elem_type)?;
                }
                Ok(())
            }
            CT_MAP => {
                let count = self.read_varint_u64()? as usize;
                if count > 0 {
                    let kv_types = self.read_byte()?;
                    let key_type = kv_types >> 4;
                    let val_type = kv_types & 0x0F;
                    for _ in 0..count {
                        self.skip_value(key_type)?;
                        self.skip_value(val_type)?;
                    }
                }
                Ok(())
            }
            CT_STRUCT => {
                let mut last_id = 0i16;
                while let Some((_, ft)) = self.read_field_header(&mut last_id)? {
                    self.skip_value(ft)?;
                }
                Ok(())
            }
            other => Err(self.err(format!("unsupported Thrift Compact type {other}"))),
        }
    }
}

#[derive(Debug, Default)]
struct SchemaElement {
    physical_type: Option<i32>,
    repetition_type: Option<i32>,
    name: String,
    num_children: Option<i32>,
}

#[derive(Debug, Default)]
struct FileMetadata {
    schema: Vec<SchemaElement>,
    row_groups: Vec<Vec<ColumnChunkMeta>>,
}

#[derive(Debug, Default)]
struct ColumnChunkMeta {
    path_in_schema: Vec<String>,
    physical_type: i32,
    codec: i32,
    num_values: i64,
    data_page_offset: i64,
    dictionary_page_offset: Option<i64>,
    total_compressed_size: i64,
}

#[derive(Debug)]
struct DataPageV2Meta {
    num_values: i32,
    num_nulls: i32,
    num_rows: i32,
    encoding: i32,
    definition_levels_byte_length: i32,
    repetition_levels_byte_length: i32,
    /// `DataPageHeaderV2.is_compressed` defaults to `true` when omitted.
    is_compressed: bool,
}

impl Default for DataPageV2Meta {
    fn default() -> Self {
        Self {
            num_values: 0,
            num_nulls: 0,
            num_rows: 0,
            encoding: ENCODING_PLAIN,
            definition_levels_byte_length: 0,
            repetition_levels_byte_length: 0,
            is_compressed: true,
        }
    }
}

struct V2PageLayout {
    num_values: usize,
    num_nulls: usize,
    def_len: usize,
    expected_values_len: usize,
}

#[derive(Debug, Default)]
struct DataPageMeta {
    page_type: i32,
    uncompressed_size: i32,
    compressed_size: i32,
    num_values: i32,
    encoding: i32,
    definition_level_encoding: Option<i32>,
    v2: Option<DataPageV2Meta>,
}

fn parse_schema_element(r: &mut CompactReader<'_>) -> DataResult<SchemaElement> {
    let mut elem = SchemaElement::default();
    let mut last_id = 0i16;
    while let Some((fid, ft)) = r.read_field_header(&mut last_id)? {
        match (fid, ft) {
            (1, CT_I32) => elem.physical_type = Some(r.read_i32()?),
            (3, CT_I32) => elem.repetition_type = Some(r.read_i32()?),
            (4, CT_BINARY) => elem.name = r.read_string()?,
            (5, CT_I32) => elem.num_children = Some(r.read_i32()?),
            _ => r.skip_value(ft)?,
        }
    }
    Ok(elem)
}

fn parse_column_metadata(r: &mut CompactReader<'_>) -> DataResult<ColumnChunkMeta> {
    let mut meta = ColumnChunkMeta::default();
    let mut last_id = 0i16;
    while let Some((fid, ft)) = r.read_field_header(&mut last_id)? {
        match (fid, ft) {
            (1, CT_I32) => meta.physical_type = r.read_i32()?,
            (3, CT_LIST) => {
                let (_, count) = r.read_list_header()?;
                for _ in 0..count {
                    meta.path_in_schema.push(r.read_string()?);
                }
            }
            (4, CT_I32) => meta.codec = r.read_i32()?,
            (5, CT_I64) => meta.num_values = r.read_i64()?,
            (7, CT_I64) => meta.total_compressed_size = r.read_i64()?,
            (9, CT_I64) => meta.data_page_offset = r.read_i64()?,
            (11, CT_I64) => meta.dictionary_page_offset = Some(r.read_i64()?),
            _ => r.skip_value(ft)?,
        }
    }
    Ok(meta)
}

fn parse_column_chunk(r: &mut CompactReader<'_>) -> DataResult<Option<ColumnChunkMeta>> {
    let mut meta = None;
    let mut last_id = 0i16;
    while let Some((fid, ft)) = r.read_field_header(&mut last_id)? {
        match (fid, ft) {
            (3, CT_STRUCT) => meta = Some(parse_column_metadata(r)?),
            _ => r.skip_value(ft)?,
        }
    }
    Ok(meta)
}

fn parse_row_group(r: &mut CompactReader<'_>) -> DataResult<Vec<ColumnChunkMeta>> {
    let mut cols = Vec::new();
    let mut last_id = 0i16;
    while let Some((fid, ft)) = r.read_field_header(&mut last_id)? {
        match (fid, ft) {
            (1, CT_LIST) => {
                let (_, count) = r.read_list_header()?;
                for _ in 0..count {
                    if let Some(c) = parse_column_chunk(r)? {
                        cols.push(c);
                    }
                }
            }
            _ => r.skip_value(ft)?,
        }
    }
    Ok(cols)
}

fn parse_file_metadata(r: &mut CompactReader<'_>) -> DataResult<FileMetadata> {
    let mut metadata = FileMetadata::default();
    let mut last_id = 0i16;
    while let Some((fid, ft)) = r.read_field_header(&mut last_id)? {
        match (fid, ft) {
            (2, CT_LIST) => {
                let (_, count) = r.read_list_header()?;
                for _ in 0..count {
                    metadata.schema.push(parse_schema_element(r)?);
                }
            }
            (4, CT_LIST) => {
                let (_, count) = r.read_list_header()?;
                for _ in 0..count {
                    metadata.row_groups.push(parse_row_group(r)?);
                }
            }
            _ => r.skip_value(ft)?,
        }
    }
    Ok(metadata)
}

fn parse_data_page_header(r: &mut CompactReader<'_>) -> DataResult<(i32, i32, Option<i32>)> {
    let mut num_values = 0i32;
    let mut encoding = ENCODING_PLAIN;
    let mut definition_level_encoding = None;
    let mut last_id = 0i16;
    while let Some((fid, ft)) = r.read_field_header(&mut last_id)? {
        match (fid, ft) {
            (1, CT_I32) => num_values = r.read_i32()?,
            (2, CT_I32) => encoding = r.read_i32()?,
            (3, CT_I32) => definition_level_encoding = Some(r.read_i32()?),
            _ => r.skip_value(ft)?,
        }
    }
    Ok((num_values, encoding, definition_level_encoding))
}

fn parse_dictionary_page_header(r: &mut CompactReader<'_>) -> DataResult<(i32, i32)> {
    let mut num_values = 0i32;
    let mut encoding = ENCODING_PLAIN;
    let mut last_id = 0i16;
    while let Some((fid, ft)) = r.read_field_header(&mut last_id)? {
        match (fid, ft) {
            (1, CT_I32) => num_values = r.read_i32()?,
            (2, CT_I32) => encoding = r.read_i32()?,
            _ => r.skip_value(ft)?,
        }
    }
    Ok((num_values, encoding))
}

fn parse_data_page_v2_header(r: &mut CompactReader<'_>) -> DataResult<DataPageV2Meta> {
    let mut v2 = DataPageV2Meta::default();
    let mut last_id = 0i16;
    while let Some((fid, ft)) = r.read_field_header(&mut last_id)? {
        match (fid, ft) {
            (1, CT_I32) => v2.num_values = r.read_i32()?,
            (2, CT_I32) => v2.num_nulls = r.read_i32()?,
            (3, CT_I32) => v2.num_rows = r.read_i32()?,
            (4, CT_I32) => v2.encoding = r.read_i32()?,
            (5, CT_I32) => v2.definition_levels_byte_length = r.read_i32()?,
            (6, CT_I32) => v2.repetition_levels_byte_length = r.read_i32()?,
            (7, CT_BOOL_TRUE) => v2.is_compressed = true,
            (7, CT_BOOL_FALSE) => v2.is_compressed = false,
            _ => r.skip_value(ft)?,
        }
    }
    Ok(v2)
}

fn parse_page_header(r: &mut CompactReader<'_>) -> DataResult<DataPageMeta> {
    let mut page = DataPageMeta::default();
    let mut last_id = 0i16;
    while let Some((fid, ft)) = r.read_field_header(&mut last_id)? {
        match (fid, ft) {
            (1, CT_I32) => page.page_type = r.read_i32()?,
            (2, CT_I32) => page.uncompressed_size = r.read_i32()?,
            (3, CT_I32) => page.compressed_size = r.read_i32()?,
            (5, CT_STRUCT) => {
                let (nv, enc, def_enc) = parse_data_page_header(r)?;
                page.num_values = nv;
                page.encoding = enc;
                page.definition_level_encoding = def_enc;
            }
            (7, CT_STRUCT) => {
                let (nv, enc) = parse_dictionary_page_header(r)?;
                page.num_values = nv;
                page.encoding = enc;
            }
            (8, CT_STRUCT) => {
                let v2 = parse_data_page_v2_header(r)?;
                page.num_values = v2.num_values;
                page.encoding = v2.encoding;
                page.v2 = Some(v2);
            }
            _ => r.skip_value(ft)?,
        }
    }
    Ok(page)
}

fn page_error(reason: impl Into<String>) -> DataError {
    DataError::Source {
        source_name: "parquet page".to_owned(),
        reason: reason.into(),
    }
}

fn unsupported_codec_error(codec: i32) -> DataError {
    page_error(format!(
        "unsupported Parquet compression codec {codec} (expected UNCOMPRESSED, SNAPPY, or GZIP)"
    ))
}

fn is_supported_codec(codec: i32) -> bool {
    matches!(codec, CODEC_UNCOMPRESSED | CODEC_SNAPPY | CODEC_GZIP)
}

/// Decompress a Parquet page payload according to its column codec.
///
/// The decompressed length must match the page header's `uncompressed_page_size`
/// exactly, and is capped by [`MAX_PAGE_UNCOMPRESSED_BYTES`] to bound memory use
/// against malformed or bomb-like payloads.
fn decompress_page(codec: i32, payload: &[u8], expected_len: usize) -> DataResult<Vec<u8>> {
    if expected_len > MAX_PAGE_UNCOMPRESSED_BYTES {
        return Err(page_error(format!(
            "Parquet page uncompressed size {expected_len} exceeds maximum allowed {MAX_PAGE_UNCOMPRESSED_BYTES} bytes"
        )));
    }
    match codec {
        CODEC_UNCOMPRESSED => {
            if payload.len() != expected_len {
                return Err(page_error(format!(
                    "UNCOMPRESSED Parquet page payload is {} bytes, expected {expected_len} bytes",
                    payload.len()
                )));
            }
            Ok(payload.to_vec())
        }
        CODEC_SNAPPY => {
            let declared = snap::raw::decompress_len(payload)
                .map_err(|err| page_error(format!("invalid Snappy Parquet page header: {err}")))?;
            if declared != expected_len {
                return Err(page_error(format!(
                    "Snappy-compressed Parquet page expands to {declared} bytes, expected {expected_len} bytes"
                )));
            }
            let mut decoder = snap::raw::Decoder::new();
            let decompressed = decoder.decompress_vec(payload).map_err(|err| {
                page_error(format!("failed to decompress Snappy Parquet page: {err}"))
            })?;
            if decompressed.len() != expected_len {
                return Err(page_error(format!(
                    "Snappy-compressed Parquet page decompressed to {} bytes, expected {expected_len} bytes",
                    decompressed.len()
                )));
            }
            Ok(decompressed)
        }
        CODEC_GZIP => {
            let limit = u64::try_from(expected_len).map_or(u64::MAX, |len| len.saturating_add(1));
            let decoder = flate2::read::GzDecoder::new(payload);
            let mut limited = decoder.take(limit);
            let mut decompressed = Vec::with_capacity(expected_len.min(64 * 1024));
            limited.read_to_end(&mut decompressed).map_err(|err| {
                page_error(format!("failed to decompress GZIP Parquet page: {err}"))
            })?;
            if decompressed.len() != expected_len {
                return Err(page_error(format!(
                    "GZIP-compressed Parquet page decompressed to {} bytes, expected {expected_len} bytes",
                    decompressed.len()
                )));
            }
            Ok(decompressed)
        }
        other => Err(unsupported_codec_error(other)),
    }
}

/// Decode `count` `PLAIN`-encoded `BYTE_ARRAY` values, returning the UTF-8 strings
/// and the number of payload bytes consumed.
///
/// Each value is a little-endian `u32` byte length followed by that many UTF-8 bytes.
/// The `u32` length is validated against the remaining payload before slicing.
fn decode_plain_byte_arrays(payload: &[u8], count: usize) -> DataResult<(Vec<String>, usize)> {
    let mut values = Vec::with_capacity(count.min(1024));
    let mut offset = 0usize;
    for _ in 0..count {
        let len_end = offset
            .checked_add(4)
            .ok_or_else(|| page_error("offset overflow decoding PLAIN BYTE_ARRAY values"))?;
        if len_end > payload.len() {
            return Err(page_error(
                "truncated PLAIN BYTE_ARRAY length in Parquet data page",
            ));
        }
        let byte_len = usize::try_from(u32::from_le_bytes([
            payload[offset],
            payload[offset + 1],
            payload[offset + 2],
            payload[offset + 3],
        ]))
        .map_err(|_| page_error("PLAIN BYTE_ARRAY length exceeds addressable memory"))?;
        offset = len_end;
        let end = offset
            .checked_add(byte_len)
            .ok_or_else(|| page_error("offset overflow decoding PLAIN BYTE_ARRAY payload"))?;
        if end > payload.len() {
            return Err(page_error(
                "truncated PLAIN BYTE_ARRAY payload in Parquet data page",
            ));
        }
        let text = std::str::from_utf8(&payload[offset..end])
            .map_err(|err| page_error(format!("invalid UTF-8 in Parquet row: {err}")))?;
        offset = end;
        values.push(text.to_owned());
    }
    Ok((values, offset))
}

/// Read an unsigned LEB128 varint used for RLE/bit-packed run headers.
fn read_unsigned_varint(payload: &[u8], pos: &mut usize) -> DataResult<u64> {
    let mut result = 0u64;
    for i in 0..10u32 {
        let Some(&byte) = payload.get(*pos) else {
            return Err(page_error(
                "truncated varint in Parquet dictionary index stream",
            ));
        };
        *pos += 1;
        if i == 9 && byte > 1 {
            return Err(page_error(
                "varint overflow in Parquet dictionary index stream",
            ));
        }
        result |= u64::from(byte & 0x7F) << (i * 7);
        if byte & 0x80 == 0 {
            return Ok(result);
        }
    }
    Err(page_error(
        "varint overflow in Parquet dictionary index stream",
    ))
}

/// Decode dictionary indices from a `PLAIN_DICTIONARY`/`RLE_DICTIONARY` data page payload.
///
/// The first byte is the bit width (`0..=32`); the remainder is an RLE/bit-packed
/// hybrid stream. Runs are decoded until exactly `num_values` indices have been
/// produced, ignoring any padding in the final bit-packed group or run.
fn decode_rle_bitpacked_indices(payload: &[u8], num_values: usize) -> DataResult<Vec<u32>> {
    if num_values == 0 {
        return Ok(Vec::new());
    }
    let Some((&bit_width, rest)) = payload.split_first() else {
        return Err(page_error(
            "truncated dictionary-encoded Parquet data page: missing bit width byte",
        ));
    };
    Ok(decode_rle_bitpacked_hybrid_with_len(rest, bit_width, num_values)?.0)
}

/// Decode an RLE/bit-packed hybrid stream with an explicit `bit_width`, also returning
/// the number of payload bytes consumed.
///
/// RLE run lengths are capped to the number of values still needed, and bit-packed
/// runs validate their full byte extent before unpacking, so malformed run headers
/// cannot cause unbounded allocation or out-of-bounds reads. Empty runs are rejected
/// so a zero-length run cannot stall decoding.
fn decode_rle_bitpacked_hybrid_with_len(
    payload: &[u8],
    bit_width: u8,
    num_values: usize,
) -> DataResult<(Vec<u32>, usize)> {
    if bit_width > 32 {
        return Err(page_error(format!(
            "invalid RLE/bit-packed bit width {bit_width} (expected 0..=32)"
        )));
    }
    if num_values == 0 {
        return Ok((Vec::new(), 0));
    }
    let bw = usize::from(bit_width);
    let value_bytes = bw.div_ceil(8);
    let mut indices: Vec<u32> = Vec::with_capacity(num_values.min(1024));
    let mut pos = 0usize;

    while indices.len() < num_values {
        let header = read_unsigned_varint(payload, &mut pos)?;
        let remaining = num_values - indices.len();

        if header & 1 == 0 {
            let run_len = header >> 1;
            if run_len == 0 {
                return Err(page_error(
                    "zero-length RLE run in Parquet RLE/bit-packed stream",
                ));
            }
            let value = if value_bytes == 0 {
                0u32
            } else {
                let end = pos.checked_add(value_bytes).ok_or_else(|| {
                    page_error("offset overflow decoding RLE run in Parquet index stream")
                })?;
                if end > payload.len() {
                    return Err(page_error(
                        "truncated RLE run in Parquet dictionary index stream",
                    ));
                }
                let mut buf = [0u8; 4];
                buf[..value_bytes].copy_from_slice(&payload[pos..end]);
                pos = end;
                u32::from_le_bytes(buf)
            };
            let needed = usize::try_from(run_len.min(u64::try_from(remaining).unwrap_or(u64::MAX)))
                .unwrap_or(remaining);
            indices.resize(indices.len() + needed, value);
        } else {
            let groups = header >> 1;
            if groups == 0 {
                return Err(page_error(
                    "zero-group bit-packed run in Parquet RLE/bit-packed stream",
                ));
            }
            let run_bytes_u64 = groups.checked_mul(u64::from(bit_width)).ok_or_else(|| {
                page_error("bit-packed run size overflows in Parquet dictionary index stream")
            })?;
            let run_bytes = usize::try_from(run_bytes_u64)
                .map_err(|_| page_error("bit-packed run size exceeds addressable memory"))?;
            let end = pos.checked_add(run_bytes).ok_or_else(|| {
                page_error("offset overflow decoding bit-packed run in Parquet index stream")
            })?;
            if end > payload.len() {
                return Err(page_error(
                    "truncated bit-packed run in Parquet dictionary index stream",
                ));
            }
            let run = &payload[pos..end];
            let run_values = groups.checked_mul(8).ok_or_else(|| {
                page_error("bit-packed run value count overflows in Parquet index stream")
            })?;
            let needed =
                usize::try_from(run_values.min(u64::try_from(remaining).unwrap_or(u64::MAX)))
                    .unwrap_or(remaining);

            if bit_width == 0 {
                indices.resize(indices.len() + needed, 0);
            } else {
                let mask: u64 = if bit_width == 32 {
                    0xFFFF_FFFF
                } else {
                    (1u64 << bit_width) - 1
                };
                for value_index in 0..needed {
                    let bit_offset = value_index * bw;
                    let byte_index = bit_offset / 8;
                    let bit_shift = bit_offset % 8;
                    let mut acc = 0u64;
                    for k in 0..5usize {
                        let Some(&byte) = run.get(byte_index + k) else {
                            break;
                        };
                        acc |= u64::from(byte) << (8 * k);
                    }
                    let value = ((acc >> bit_shift) & mask) as u32;
                    indices.push(value);
                }
            }
            pos = end;
        }
    }
    Ok((indices, pos))
}

/// Bit width required to represent definition/repetition levels `0..=max_level`.
const fn level_bit_width(max_level: usize) -> u8 {
    if max_level == 0 {
        return 0;
    }
    let bits = max_level.ilog2() + 1;
    if bits > 32 { 32 } else { bits as u8 }
}

/// Decode V1 definition levels from the start of a Parquet data page payload.
///
/// Returns the decoded levels (one per value slot, including nulls) and the number of
/// payload bytes consumed by the level prefix + hybrid stream. Only RLE-encoded levels
/// (`ENCODING_RLE`) are supported; `BIT_PACKED` and other encodings return structured
/// errors. Every level is validated against `max_definition_level`.
fn decode_definition_levels(
    payload: &[u8],
    num_values: usize,
    max_definition_level: usize,
    encoding: i32,
) -> DataResult<(Vec<u32>, usize)> {
    if max_definition_level == 0 {
        return Ok((Vec::new(), 0));
    }
    if num_values == 0 && payload.is_empty() {
        return Ok((Vec::new(), 0));
    }
    if encoding != ENCODING_RLE {
        return Err(page_error(format!(
            "unsupported Parquet definition level encoding {encoding} (expected RLE = {ENCODING_RLE}; BIT_PACKED = {ENCODING_BIT_PACKED} is not supported)"
        )));
    }
    if payload.len() < 4 {
        return Err(page_error(
            "truncated Parquet definition level length prefix",
        ));
    }
    let level_len = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
    let remaining = payload.len() - 4;
    if level_len > remaining {
        return Err(page_error(format!(
            "Parquet definition level payload length {level_len} exceeds remaining {remaining} bytes"
        )));
    }
    let level_bytes = &payload[4..4 + level_len];
    let bit_width = level_bit_width(max_definition_level);
    let (levels, consumed) =
        decode_rle_bitpacked_hybrid_with_len(level_bytes, bit_width, num_values)?;
    if consumed != level_bytes.len() {
        return Err(page_error(format!(
            "trailing {} bytes in Parquet definition level payload",
            level_bytes.len() - consumed
        )));
    }
    let max_level_u32 = u32::try_from(max_definition_level)
        .map_err(|_| page_error("Parquet max definition level exceeds u32::MAX"))?;
    for (index, &level) in levels.iter().enumerate() {
        if level > max_level_u32 {
            return Err(page_error(format!(
                "Parquet definition level {level} at index {index} exceeds max definition level {max_definition_level}"
            )));
        }
    }
    Ok((levels, 4 + level_len))
}

/// Map decoded dictionary indices to owned strings, rejecting out-of-range indices.
fn map_dictionary_indices(
    indices: &[u32],
    dictionary: &[String],
    encoding: i32,
) -> DataResult<Vec<String>> {
    let mut rows = Vec::with_capacity(indices.len());
    for &index in indices {
        let index_usize = usize::try_from(index).map_err(|_| {
            page_error(format!(
                "dictionary index {index} exceeds addressable memory"
            ))
        })?;
        let Some(value) = dictionary.get(index_usize) else {
            return Err(page_error(format!(
                "dictionary index {index} out of range for dictionary of length {} (encoding {encoding})",
                dictionary.len()
            )));
        };
        rows.push(value.clone());
    }
    Ok(rows)
}

fn unsupported_page_encoding_error(encoding: i32) -> DataError {
    page_error(format!(
        "unsupported Parquet page encoding {encoding} (expected PLAIN, PLAIN_DICTIONARY, or RLE_DICTIONARY)"
    ))
}

struct FooterInfo {
    file: File,
    source: String,
    metadata: FileMetadata,
}

fn read_parquet_footer(path: &Path) -> DataResult<FooterInfo> {
    let source = path.display().to_string();
    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();
    if file_len < 12 {
        return Err(DataError::Source {
            source_name: source,
            reason: "file too small to be a valid Parquet archive".into(),
        });
    }

    let mut head = [0u8; 4];
    file.read_exact(&mut head)?;
    if &head != PARQUET_MAGIC {
        return Err(DataError::Source {
            source_name: source,
            reason: "missing leading PAR1 magic header".into(),
        });
    }

    file.seek(SeekFrom::End(-8))?;
    let mut tail = [0u8; 8];
    file.read_exact(&mut tail)?;
    if &tail[4..8] != PARQUET_MAGIC {
        return Err(DataError::Source {
            source_name: source,
            reason: "missing trailing PAR1 magic footer".into(),
        });
    }

    let footer_len = u64::from(u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]));
    if footer_len + 12 > file_len {
        return Err(DataError::Source {
            source_name: source,
            reason: format!("invalid Parquet footer length {footer_len}"),
        });
    }

    file.seek(SeekFrom::End(-(footer_len.cast_signed() + 8)))?;
    let mut footer = vec![0u8; footer_len as usize];
    file.read_exact(&mut footer)?;

    let mut reader = CompactReader::new(&footer, &source);
    let metadata = parse_file_metadata(&mut reader)?;
    Ok(FooterInfo {
        file,
        source,
        metadata,
    })
}

/// Preferred column names (case-insensitive) for automatic Parquet text-column selection.
const PREFERRED_TEXT_COLUMNS: &[&str] = &[
    "text",
    "content",
    "document",
    "body",
    "prompt",
    "completion",
];

fn format_column_list(columns: &[&str]) -> String {
    if columns.is_empty() {
        return "(none)".to_owned();
    }
    columns
        .iter()
        .map(|name| format!("`{name}`"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn select_text_column(path: &Path) -> DataResult<String> {
    let footer = read_parquet_footer(path)?;
    let schema_columns: Vec<(&str, i32)> = footer
        .metadata
        .schema
        .iter()
        .filter_map(|elem| elem.physical_type.map(|ty| (elem.name.as_str(), ty)))
        .collect();
    let string_columns: Vec<&str> = schema_columns
        .iter()
        .filter(|(_, physical_type)| *physical_type == PARQUET_TYPE_BYTE_ARRAY)
        .map(|(name, _)| *name)
        .collect();

    if string_columns.is_empty() {
        let available: Vec<&str> = schema_columns.iter().map(|(name, _)| *name).collect();
        return Err(DataError::Source {
            source_name: footer.source,
            reason: format!(
                "no UTF-8 BYTE_ARRAY text column found in Parquet schema (available columns: {})",
                format_column_list(&available)
            ),
        });
    }

    for preferred in PREFERRED_TEXT_COLUMNS {
        if let Some(name) = string_columns
            .iter()
            .find(|name| name.eq_ignore_ascii_case(preferred))
        {
            return Ok((*name).to_owned());
        }
    }

    if let [only] = string_columns.as_slice() {
        return Ok((*only).to_owned());
    }

    Err(DataError::Source {
        source_name: footer.source,
        reason: format!(
            "could not auto-select Parquet text column; string columns: {}; set BITOS_AI_PARQUET_COLUMN to choose one",
            format_column_list(&string_columns)
        ),
    })
}

fn schema_error(source: &str, reason: impl Into<String>) -> DataError {
    DataError::Source {
        source_name: source.to_owned(),
        reason: reason.into(),
    }
}

/// Resolve flat leaf column names to their `max_definition_level`.
///
/// Only flat schemas are supported: every non-root element must be a leaf column with
/// `REQUIRED` (level 0) or `OPTIONAL` (level 1) repetition. Nested groups and
/// `REPEATED` columns return structured errors rather than being silently mis-decoded.
fn schema_definition_levels<'a>(
    schema: &'a [SchemaElement],
    source: &str,
) -> DataResult<HashMap<&'a str, usize>> {
    let Some(root) = schema.first() else {
        return Err(schema_error(
            source,
            "unsupported nested/repeated Parquet schema: missing root schema element",
        ));
    };
    if root.physical_type.is_some() {
        return Err(schema_error(
            source,
            "unsupported nested/repeated Parquet schema: root element is a leaf column",
        ));
    }
    if let Some(children) = root.num_children {
        let children = usize::try_from(children).map_err(|_| {
            schema_error(
                source,
                format!("invalid Parquet schema root num_children {children}"),
            )
        })?;
        let leaf_count = schema.len() - 1;
        if children != leaf_count {
            return Err(schema_error(
                source,
                format!(
                    "unsupported nested/repeated Parquet schema: root declares {children} children but schema has {leaf_count} elements"
                ),
            ));
        }
    }

    let mut levels = HashMap::with_capacity(schema.len().saturating_sub(1));
    for elem in &schema[1..] {
        if elem.physical_type.is_none() {
            return Err(schema_error(
                source,
                format!(
                    "unsupported nested/repeated Parquet schema: group `{}` is not a flat leaf column",
                    elem.name
                ),
            ));
        }
        if elem.num_children.is_some() {
            return Err(schema_error(
                source,
                format!(
                    "unsupported nested/repeated Parquet schema: column `{}` declares child groups",
                    elem.name
                ),
            ));
        }
        let repetition = elem.repetition_type.unwrap_or(REPETITION_REQUIRED);
        let level = match repetition {
            REPETITION_REQUIRED => 0,
            REPETITION_OPTIONAL => 1,
            REPETITION_REPEATED => {
                return Err(schema_error(
                    source,
                    format!(
                        "unsupported nested/repeated Parquet schema: column `{}` is REPEATED",
                        elem.name
                    ),
                ));
            }
            other => {
                return Err(schema_error(
                    source,
                    format!(
                        "unsupported nested/repeated Parquet schema: column `{}` has invalid repetition type {other}",
                        elem.name
                    ),
                ));
            }
        };
        levels.insert(elem.name.as_str(), level);
    }
    Ok(levels)
}

/// Streaming reader for Apache Parquet (`PAR1`) files extracting a UTF-8 `BYTE_ARRAY` text column.
pub struct ParquetStream {
    file: File,
    source: String,
    chunks: Vec<ColumnChunkMeta>,
    max_definition_level: usize,
    chunk_idx: usize,
    buffered_rows: Vec<String>,
    row_idx: usize,
}

impl ParquetStream {
    /// List leaf column names declared in the Parquet schema, in schema order.
    pub fn column_names(path: &Path) -> DataResult<Vec<String>> {
        let footer = read_parquet_footer(path)?;
        Ok(footer
            .metadata
            .schema
            .into_iter()
            .filter(|elem| elem.physical_type.is_some())
            .map(|elem| elem.name)
            .collect())
    }

    /// Open a Parquet file and stream all non-empty UTF-8 rows from `text_column`.
    pub fn open(path: &Path, text_column: &str) -> DataResult<Self> {
        let FooterInfo {
            file,
            source,
            metadata,
        } = read_parquet_footer(path)?;

        let schema_levels = schema_definition_levels(&metadata.schema, &source)?;
        let schema_definition_level = schema_levels.get(text_column).copied();

        let mut chunks = Vec::new();
        for rg in metadata.row_groups {
            for col in rg {
                if col.path_in_schema.last().is_some_and(|n| n == text_column) {
                    if col.path_in_schema.len() != 1 {
                        return Err(DataError::Source {
                            source_name: source,
                            reason: format!(
                                "unsupported nested/repeated Parquet schema: column chunk path `{}` is not a flat leaf",
                                col.path_in_schema.join(".")
                            ),
                        });
                    }
                    if col.physical_type != PARQUET_TYPE_BYTE_ARRAY {
                        return Err(DataError::Source {
                            source_name: source,
                            reason: format!(
                                "column `{text_column}` is not BYTE_ARRAY (type={})",
                                col.physical_type
                            ),
                        });
                    }
                    if !is_supported_codec(col.codec) {
                        return Err(DataError::Source {
                            source_name: source,
                            reason: format!(
                                "unsupported Parquet compression codec {} (expected UNCOMPRESSED, SNAPPY, or GZIP)",
                                col.codec
                            ),
                        });
                    }
                    chunks.push(col);
                }
            }
        }

        if chunks.is_empty() {
            return Err(DataError::Source {
                source_name: source,
                reason: format!("Parquet column `{text_column}` not found"),
            });
        }
        let Some(max_definition_level) = schema_definition_level else {
            return Err(DataError::Source {
                source_name: source,
                reason: format!("Parquet column `{text_column}` not found in schema"),
            });
        };

        Ok(Self {
            file,
            source,
            chunks,
            max_definition_level,
            chunk_idx: 0,
            buffered_rows: Vec::new(),
            row_idx: 0,
        })
    }

    fn source_error(&self, reason: impl Into<String>) -> DataError {
        DataError::Source {
            source_name: self.source.clone(),
            reason: reason.into(),
        }
    }

    fn map_page_error(&self, err: DataError) -> DataError {
        match err {
            DataError::Source { reason, .. } => self.source_error(reason),
            other => other,
        }
    }

    fn decode_dictionary_page_values(
        &self,
        page: &DataPageMeta,
        payload: &[u8],
    ) -> DataResult<Vec<String>> {
        if page.encoding != ENCODING_PLAIN {
            return Err(self.source_error(format!(
                "unsupported Parquet dictionary page encoding {} (expected PLAIN)",
                page.encoding
            )));
        }
        let dict_count = usize::try_from(page.num_values).map_err(|_| {
            self.source_error(format!(
                "invalid negative Parquet dictionary page num_values {}",
                page.num_values
            ))
        })?;
        let (values, consumed) = decode_plain_byte_arrays(payload, dict_count)
            .map_err(|err| self.map_page_error(err))?;
        if consumed != payload.len() {
            return Err(self.source_error(format!(
                "trailing {} bytes in Parquet dictionary page payload",
                payload.len() - consumed
            )));
        }
        Ok(values)
    }

    fn decode_data_page_rows(
        &self,
        encoding: i32,
        page_value_count: usize,
        definition_level_encoding: Option<i32>,
        payload: &[u8],
        dictionary: Option<&[String]>,
    ) -> DataResult<Vec<String>> {
        if !matches!(
            encoding,
            ENCODING_PLAIN | ENCODING_PLAIN_DICTIONARY | ENCODING_RLE_DICTIONARY
        ) {
            return Err(self.map_page_error(unsupported_page_encoding_error(encoding)));
        }

        let (non_null_count, values_payload) = if self.max_definition_level == 0 {
            (page_value_count, payload)
        } else {
            let level_encoding = definition_level_encoding.ok_or_else(|| {
                self.source_error(
                    "Parquet data page missing definition_level_encoding for optional column",
                )
            })?;
            let (levels, consumed) = decode_definition_levels(
                payload,
                page_value_count,
                self.max_definition_level,
                level_encoding,
            )
            .map_err(|err| self.map_page_error(err))?;
            let max_level = u32::try_from(self.max_definition_level)
                .map_err(|_| self.source_error("Parquet max definition level exceeds u32::MAX"))?;
            let non_null_count = levels.iter().filter(|&&level| level == max_level).count();
            (non_null_count, &payload[consumed..])
        };

        if encoding == ENCODING_PLAIN {
            let (values, consumed) = decode_plain_byte_arrays(values_payload, non_null_count)
                .map_err(|err| self.map_page_error(err))?;
            if consumed != values_payload.len() {
                return Err(self.source_error(format!(
                    "trailing {} bytes in Parquet data page payload",
                    values_payload.len() - consumed
                )));
            }
            return Ok(values);
        }
        if non_null_count == 0 {
            return Ok(Vec::new());
        }
        let Some(dict) = dictionary else {
            return Err(self.source_error(format!(
                "dictionary-encoded Parquet data page (encoding {encoding}) requires a dictionary page"
            )));
        };
        if non_null_count > 0 && dict.is_empty() {
            return Err(self.source_error(format!(
                "dictionary-encoded Parquet data page has {non_null_count} values but dictionary is empty"
            )));
        }
        let indices = decode_rle_bitpacked_indices(values_payload, non_null_count)
            .map_err(|err| self.map_page_error(err))?;
        map_dictionary_indices(&indices, dict, encoding).map_err(|err| self.map_page_error(err))
    }

    fn v2_field_len(&self, value: i32, field: &str) -> DataResult<usize> {
        if value < 0 {
            return Err(self.source_error(format!(
                "invalid negative Parquet DataPageV2 {field} {value}"
            )));
        }
        usize::try_from(value)
            .map_err(|_| self.source_error(format!("invalid Parquet DataPageV2 {field} {value}")))
    }

    fn parse_v2_page_layout(
        &self,
        page: &DataPageMeta,
        v2: &DataPageV2Meta,
        compressed_payload: &[u8],
    ) -> DataResult<V2PageLayout> {
        let num_values = self.v2_field_len(v2.num_values, "num_values")?;
        if v2.num_nulls < 0 || v2.num_nulls > v2.num_values {
            return Err(self.source_error(format!(
                "invalid Parquet DataPageV2 num_nulls {} for num_values {}",
                v2.num_nulls, v2.num_values
            )));
        }
        let num_nulls = usize::try_from(v2.num_nulls).map_err(|_| {
            self.source_error(format!(
                "invalid Parquet DataPageV2 num_nulls {}",
                v2.num_nulls
            ))
        })?;
        if v2.num_rows < 0 {
            return Err(self.source_error(format!(
                "invalid negative Parquet DataPageV2 num_rows {}",
                v2.num_rows
            )));
        }
        let rep_len = self.v2_field_len(
            v2.repetition_levels_byte_length,
            "repetition_levels_byte_length",
        )?;
        if rep_len != 0 {
            return Err(self.source_error(format!(
                "unsupported Parquet DataPageV2 repetition levels ({rep_len} bytes): only flat schemas with max repetition level 0 are supported"
            )));
        }
        let def_len = self.v2_field_len(
            v2.definition_levels_byte_length,
            "definition_levels_byte_length",
        )?;
        let compressed_len = usize::try_from(page.compressed_size).map_err(|_| {
            self.source_error(format!(
                "invalid negative Parquet page compressed size {}",
                page.compressed_size
            ))
        })?;
        let uncompressed_len = usize::try_from(page.uncompressed_size).map_err(|_| {
            self.source_error(format!(
                "invalid negative Parquet page uncompressed size {}",
                page.uncompressed_size
            ))
        })?;
        if compressed_payload.len() != compressed_len {
            return Err(self.source_error(format!(
                "Parquet DataPageV2 compressed payload is {} bytes, header declares {compressed_len} bytes",
                compressed_payload.len()
            )));
        }
        let level_len = rep_len.checked_add(def_len).ok_or_else(|| {
            self.source_error("Parquet DataPageV2 repetition/definition level size overflow")
        })?;
        if level_len > compressed_len {
            return Err(self.source_error(format!(
                "Parquet DataPageV2 repetition/definition level bytes ({level_len}) exceed compressed page size ({compressed_len})"
            )));
        }
        let expected_values_len = uncompressed_len.checked_sub(level_len).ok_or_else(|| {
            self.source_error(format!(
                "Parquet DataPageV2 uncompressed page size {uncompressed_len} is smaller than level bytes {level_len}"
            ))
        })?;
        if expected_values_len > MAX_PAGE_UNCOMPRESSED_BYTES {
            return Err(self.source_error(format!(
                "Parquet DataPageV2 uncompressed values size {expected_values_len} exceeds maximum allowed {MAX_PAGE_UNCOMPRESSED_BYTES} bytes"
            )));
        }
        Ok(V2PageLayout {
            num_values,
            num_nulls,
            def_len,
            expected_values_len,
        })
    }

    fn decode_v2_non_null_count(
        &self,
        num_values: usize,
        num_nulls: usize,
        def_bytes: &[u8],
    ) -> DataResult<usize> {
        let non_null_count = if self.max_definition_level == 0 {
            if !def_bytes.is_empty() {
                return Err(self.source_error(format!(
                    "invalid Parquet DataPageV2 definition_levels_byte_length {} for required column (expected 0)",
                    def_bytes.len()
                )));
            }
            num_values
        } else {
            if def_bytes.is_empty() && num_values > 0 {
                return Err(self.source_error(
                    "Parquet DataPageV2 optional column is missing definition levels",
                ));
            }
            let bit_width = level_bit_width(self.max_definition_level);
            let (levels, consumed) =
                decode_rle_bitpacked_hybrid_with_len(def_bytes, bit_width, num_values)
                    .map_err(|err| self.map_page_error(err))?;
            if consumed != def_bytes.len() {
                return Err(self.source_error(format!(
                    "trailing {} bytes in Parquet DataPageV2 definition levels",
                    def_bytes.len() - consumed
                )));
            }
            let max_level_u32 = u32::try_from(self.max_definition_level)
                .map_err(|_| self.source_error("Parquet max definition level exceeds u32::MAX"))?;
            for (index, &level) in levels.iter().enumerate() {
                if level > max_level_u32 {
                    return Err(self.source_error(format!(
                        "Parquet DataPageV2 definition level {level} at index {index} exceeds max definition level {}",
                        self.max_definition_level
                    )));
                }
            }
            levels
                .iter()
                .filter(|&&level| level == max_level_u32)
                .count()
        };
        let expected_non_null = num_values.checked_sub(num_nulls).ok_or_else(|| {
            self.source_error(format!(
                "Parquet DataPageV2 num_nulls {num_nulls} exceeds num_values {num_values}"
            ))
        })?;
        if non_null_count != expected_non_null {
            return Err(self.source_error(format!(
                "Parquet DataPageV2 non-null count {non_null_count} does not match num_values - num_nulls ({expected_non_null}; num_values={num_values}, num_nulls={num_nulls})"
            )));
        }
        Ok(non_null_count)
    }

    fn decode_v2_values(
        &self,
        encoding: i32,
        values_payload: &[u8],
        non_null_count: usize,
        dictionary: Option<&[String]>,
    ) -> DataResult<Vec<String>> {
        if encoding == ENCODING_PLAIN {
            let (values, consumed) = decode_plain_byte_arrays(values_payload, non_null_count)
                .map_err(|err| self.map_page_error(err))?;
            if consumed != values_payload.len() {
                return Err(self.source_error(format!(
                    "trailing {} bytes in Parquet DataPageV2 data page values payload",
                    values_payload.len() - consumed
                )));
            }
            return Ok(values);
        }
        if non_null_count == 0 {
            return Ok(Vec::new());
        }
        let Some(dict) = dictionary else {
            return Err(self.source_error(format!(
                "dictionary-encoded Parquet DataPageV2 data page (encoding {encoding}) requires a dictionary page"
            )));
        };
        if dict.is_empty() {
            return Err(self.source_error(format!(
                "dictionary-encoded Parquet DataPageV2 data page has {non_null_count} values but dictionary is empty"
            )));
        }
        let indices = decode_rle_bitpacked_indices(values_payload, non_null_count)
            .map_err(|err| self.map_page_error(err))?;
        map_dictionary_indices(&indices, dict, encoding).map_err(|err| self.map_page_error(err))
    }

    fn decode_data_page_v2_rows(
        &self,
        page: &DataPageMeta,
        codec: i32,
        compressed_payload: &[u8],
        dictionary: Option<&[String]>,
    ) -> DataResult<Vec<String>> {
        let v2 = page.v2.as_ref().ok_or_else(|| {
            self.source_error(
                "Parquet DataPageV2 page is missing DataPageHeaderV2 metadata (PageHeader field 8)",
            )
        })?;
        let encoding = v2.encoding;
        if !matches!(
            encoding,
            ENCODING_PLAIN | ENCODING_PLAIN_DICTIONARY | ENCODING_RLE_DICTIONARY
        ) {
            return Err(self.map_page_error(unsupported_page_encoding_error(encoding)));
        }
        let layout = self.parse_v2_page_layout(page, v2, compressed_payload)?;
        let def_bytes = &compressed_payload[..layout.def_len];
        let non_null_count =
            self.decode_v2_non_null_count(layout.num_values, layout.num_nulls, def_bytes)?;
        let values_compressed = &compressed_payload[layout.def_len..];
        let decompressed_values = if v2.is_compressed && codec != CODEC_UNCOMPRESSED {
            Some(
                decompress_page(codec, values_compressed, layout.expected_values_len)
                    .map_err(|err| self.map_page_error(err))?,
            )
        } else {
            None
        };
        let values_payload: &[u8] = if let Some(payload) = decompressed_values.as_deref() {
            payload
        } else {
            if values_compressed.len() != layout.expected_values_len {
                return Err(self.source_error(format!(
                    "Parquet DataPageV2 values payload is {} bytes, expected {} bytes",
                    values_compressed.len(),
                    layout.expected_values_len
                )));
            }
            values_compressed
        };
        self.decode_v2_values(encoding, values_payload, non_null_count, dictionary)
    }

    fn decode_loaded_page_rows(
        &self,
        page: &DataPageMeta,
        codec: i32,
        compressed_payload: &[u8],
        uncompressed_len: usize,
        dictionary: Option<&[String]>,
    ) -> DataResult<Vec<String>> {
        if page.page_type == PAGE_TYPE_DATA_PAGE_V2 {
            return self.decode_data_page_v2_rows(page, codec, compressed_payload, dictionary);
        }
        let payload = decompress_page(codec, compressed_payload, uncompressed_len)
            .map_err(|err| self.map_page_error(err))?;
        let page_value_count = usize::try_from(page.num_values).map_err(|_| {
            self.source_error(format!(
                "invalid Parquet data page num_values {}",
                page.num_values
            ))
        })?;
        self.decode_data_page_rows(
            page.encoding,
            page_value_count,
            page.definition_level_encoding,
            &payload,
            dictionary,
        )
    }

    fn read_chunk_bytes(&mut self, start: i64, len: i64) -> DataResult<Vec<u8>> {
        if start < 0 || len < 0 {
            return Err(self.source_error(format!(
                "invalid Parquet column chunk offset/size ({start}, {len})"
            )));
        }
        let start_u64 = u64::try_from(start).map_err(|_| {
            self.source_error(format!("invalid Parquet column chunk offset {start}"))
        })?;
        let len_u64 = u64::try_from(len)
            .map_err(|_| self.source_error(format!("invalid Parquet column chunk size {len}")))?;
        let len_usize = usize::try_from(len_u64)
            .map_err(|_| self.source_error(format!("invalid Parquet column chunk size {len}")))?;
        let file_len = self.file.metadata()?.len();
        let end = start_u64
            .checked_add(len_u64)
            .ok_or_else(|| self.source_error("Parquet column chunk range overflows"))?;
        if end > file_len {
            return Err(self.source_error("Parquet column chunk extends past end of file"));
        }
        self.file.seek(SeekFrom::Start(start_u64))?;
        let mut raw = vec![0u8; len_usize];
        self.file.read_exact(&mut raw)?;
        Ok(raw)
    }

    #[allow(clippy::too_many_lines)]
    fn load_next_chunk(&mut self) -> DataResult<bool> {
        loop {
            self.buffered_rows.clear();
            self.row_idx = 0;

            let Some(chunk) = self.chunks.get(self.chunk_idx) else {
                return Ok(false);
            };
            self.chunk_idx += 1;

            let data_page_offset = chunk.data_page_offset;
            let start = chunk
                .dictionary_page_offset
                .map_or(data_page_offset, |dict_offset| {
                    dict_offset.min(data_page_offset)
                });
            let len = chunk.total_compressed_size;
            let codec = chunk.codec;
            let num_values = chunk.num_values;
            if num_values < 0 {
                return Err(self.source_error(format!(
                    "invalid negative Parquet column chunk num_values {num_values}"
                )));
            }
            let raw = self.read_chunk_bytes(start, len)?;

            let mut reader = CompactReader::new(&raw, &self.source);
            let mut values_read = 0i64;
            let mut dictionary: Option<Vec<String>> = None;
            while values_read < num_values && reader.pos < raw.len() {
                let page = parse_page_header(&mut reader)?;
                let compressed_len =
                    usize::try_from(page.compressed_size).map_err(|_| DataError::Source {
                        source_name: self.source.clone(),
                        reason: format!(
                            "invalid negative Parquet page compressed size {}",
                            page.compressed_size
                        ),
                    })?;
                let uncompressed_len =
                    usize::try_from(page.uncompressed_size).map_err(|_| DataError::Source {
                        source_name: self.source.clone(),
                        reason: format!(
                            "invalid negative Parquet page uncompressed size {}",
                            page.uncompressed_size
                        ),
                    })?;

                if page.page_type == PAGE_TYPE_DICTIONARY_PAGE {
                    let compressed_payload = reader.read_bytes(compressed_len)?;
                    let payload = decompress_page(codec, compressed_payload, uncompressed_len)
                        .map_err(|err| self.map_page_error(err))?;
                    let values = self.decode_dictionary_page_values(&page, &payload)?;
                    if dictionary.is_some() {
                        return Err(
                            self.source_error("multiple dictionary pages in Parquet column chunk")
                        );
                    }
                    dictionary = Some(values);
                    continue;
                }

                if page.page_type != PAGE_TYPE_DATA_PAGE && page.page_type != PAGE_TYPE_DATA_PAGE_V2
                {
                    let _ = reader.read_bytes(compressed_len)?;
                    continue;
                }
                if page.num_values < 0 {
                    return Err(self.source_error(format!(
                        "invalid negative Parquet data page num_values {}",
                        page.num_values
                    )));
                }
                let compressed_payload = reader.read_bytes(compressed_len)?;
                let page_value_count = usize::try_from(page.num_values).map_err(|_| {
                    self.source_error(format!(
                        "invalid Parquet data page num_values {}",
                        page.num_values
                    ))
                })?;
                let rows = self.decode_loaded_page_rows(
                    &page,
                    codec,
                    compressed_payload,
                    uncompressed_len,
                    dictionary.as_deref(),
                )?;
                self.buffered_rows.extend(rows);
                let page_values = i64::try_from(page_value_count).map_err(|_| {
                    self.source_error(format!(
                        "Parquet data page num_values {} overflows i64",
                        page.num_values
                    ))
                })?;
                values_read = values_read.checked_add(page_values).ok_or_else(|| {
                    self.source_error("Parquet column chunk value count overflow")
                })?;
            }
            if values_read != num_values {
                return Err(self.source_error(format!(
                    "truncated Parquet column chunk: read {values_read} of {num_values} values"
                )));
            }

            if !self.buffered_rows.is_empty() {
                return Ok(true);
            }
        }
    }
}

impl Iterator for ParquetStream {
    type Item = DataResult<TextRecord>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.row_idx < self.buffered_rows.len() {
                let text = std::mem::take(&mut self.buffered_rows[self.row_idx]);
                self.row_idx += 1;
                if !text.trim().is_empty() {
                    return Some(Ok(TextRecord {
                        text,
                        source: self.source.clone(),
                    }));
                }
                continue;
            }
            match self.load_next_chunk() {
                Ok(true) => {}
                Ok(false) => return None,
                Err(err) => return Some(Err(err)),
            }
        }
    }
}

/// Read all non-empty UTF-8 rows from a Parquet file's text column.
///
/// When `column` is `Some`, that column name is used directly (preserving
/// [`ParquetStream::open`] not-found behavior). When `None`, the column is
/// auto-selected: among UTF-8 `BYTE_ARRAY` columns, prefer case-insensitive names
/// `text`, `content`, `document`, `body`, `prompt`, or `completion` in that order;
/// otherwise use the sole `BYTE_ARRAY` column. Ambiguous or missing text columns
/// return an error listing the available string columns.
pub fn read_parquet_documents(path: &Path, column: Option<&str>) -> DataResult<Vec<String>> {
    let selected = match column {
        Some(name) => name.to_owned(),
        None => select_text_column(path)?,
    };
    let mut docs = Vec::new();
    for record in ParquetStream::open(path, &selected)? {
        docs.push(record?.text);
    }
    Ok(docs)
}

/// Recursively collect `.parquet` files under `root` in deterministic sorted order,
/// using the same skipped-directory semantics as [`crate::DirStream`].
pub fn parquet_files_in_dir(root: &Path) -> DataResult<Vec<PathBuf>> {
    if !root.is_dir() {
        return Err(DataError::Source {
            source_name: root.display().to_string(),
            reason: "path is not a directory".into(),
        });
    }

    let mut files = Vec::new();
    let mut pending_dirs = vec![root.to_path_buf()];
    while let Some(dir) = pending_dirs.pop() {
        let mut entries: Vec<(PathBuf, fs::FileType)> = fs::read_dir(&dir)?
            .filter_map(Result::ok)
            .filter_map(|entry| {
                let file_type = entry.file_type().ok()?;
                Some((entry.path(), file_type))
            })
            .collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        for (path, file_type) in entries {
            if file_type.is_dir() {
                let skip = path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| SKIPPED_DIRS.contains(&name));
                if !skip {
                    pending_dirs.push(path);
                }
            } else if file_type.is_file()
                && path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("parquet"))
            {
                files.push(path);
            }
        }
    }
    files.sort();
    Ok(files)
}

// ---------------------------------------------------------------------------
// Compact Parquet Writer (spec-compliant PAR1 UTF-8 text column)
// ---------------------------------------------------------------------------

/// Compression codec used when writing test/validation Parquet files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParquetCompression {
    /// `UNCOMPRESSED` (codec 0).
    Uncompressed,
    /// Raw Snappy block compression (codec 1).
    Snappy,
    /// GZIP stream compression (codec 2).
    Gzip,
}

impl ParquetCompression {
    const fn codec(self) -> i32 {
        match self {
            Self::Uncompressed => CODEC_UNCOMPRESSED,
            Self::Snappy => CODEC_SNAPPY,
            Self::Gzip => CODEC_GZIP,
        }
    }
}

/// Data-page encoding tag used by the dictionary-encoded Parquet writer helpers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParquetDictionaryEncoding {
    /// Legacy `PLAIN_DICTIONARY` data page encoding (code 2).
    PlainDictionary,
    /// Modern `RLE_DICTIONARY` data page encoding (code 8).
    RleDictionary,
}

impl ParquetDictionaryEncoding {
    const fn id(self) -> i32 {
        match self {
            Self::PlainDictionary => ENCODING_PLAIN_DICTIONARY,
            Self::RleDictionary => ENCODING_RLE_DICTIONARY,
        }
    }
}

fn push_unsigned_varint(out: &mut Vec<u8>, mut value: u64) {
    loop {
        if value < 0x80 {
            out.push(u8::try_from(value).unwrap_or(0x7F));
            break;
        }
        out.push(u8::try_from(value & 0x7F).unwrap_or(0x7F) | 0x80);
        value >>= 7;
    }
}

struct CompactWriter {
    buf: Vec<u8>,
}

impl CompactWriter {
    const fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn write_varint_u64(&mut self, mut v: u64) {
        loop {
            if v < 0x80 {
                self.buf.push(v as u8);
                break;
            }
            self.buf.push(((v & 0x7F) as u8) | 0x80);
            v >>= 7;
        }
    }

    fn write_i32(&mut self, v: i32) {
        let zz = ((v << 1) ^ (v >> 31)) as u32;
        self.write_varint_u64(u64::from(zz));
    }

    fn write_i64(&mut self, v: i64) {
        let zz = ((v << 1) ^ (v >> 63)) as u64;
        self.write_varint_u64(zz);
    }

    fn write_string(&mut self, s: &str) {
        self.write_varint_u64(s.len() as u64);
        self.buf.extend_from_slice(s.as_bytes());
    }

    fn write_field_header(&mut self, field_id: i16, last_id: &mut i16, field_type: u8) {
        let delta = field_id - *last_id;
        if (1..=15).contains(&delta) {
            self.buf.push(((delta as u8) << 4) | (field_type & 0x0F));
        } else {
            self.buf.push(field_type & 0x0F);
            let zz = ((field_id << 1) ^ (field_id >> 15)) as u16;
            self.write_varint_u64(u64::from(zz));
        }
        *last_id = field_id;
    }

    fn write_list_header(&mut self, elem_type: u8, count: usize) {
        if count < 15 {
            self.buf.push(((count as u8) << 4) | (elem_type & 0x0F));
        } else {
            self.buf.push(0xF0 | (elem_type & 0x0F));
            self.write_varint_u64(count as u64);
        }
    }

    fn write_stop(&mut self) {
        self.buf.push(CT_STOP);
    }
}

fn encode_data_page_header_with_level_encodings(
    uncompressed_len: i32,
    compressed_len: i32,
    num_rows: i32,
    encoding: i32,
    definition_level_encoding: i32,
    repetition_level_encoding: i32,
) -> Vec<u8> {
    let mut page_hdr = CompactWriter::new();
    let mut last = 0i16;
    page_hdr.write_field_header(1, &mut last, CT_I32);
    page_hdr.write_i32(PAGE_TYPE_DATA_PAGE);
    page_hdr.write_field_header(2, &mut last, CT_I32);
    page_hdr.write_i32(uncompressed_len);
    page_hdr.write_field_header(3, &mut last, CT_I32);
    page_hdr.write_i32(compressed_len);
    page_hdr.write_field_header(5, &mut last, CT_STRUCT);
    {
        let mut d_last = 0i16;
        page_hdr.write_field_header(1, &mut d_last, CT_I32);
        page_hdr.write_i32(num_rows);
        page_hdr.write_field_header(2, &mut d_last, CT_I32);
        page_hdr.write_i32(encoding);
        page_hdr.write_field_header(3, &mut d_last, CT_I32);
        page_hdr.write_i32(definition_level_encoding);
        page_hdr.write_field_header(4, &mut d_last, CT_I32);
        page_hdr.write_i32(repetition_level_encoding);
        page_hdr.write_stop();
    }
    page_hdr.write_stop();
    page_hdr.buf
}

fn encode_data_page_header_with_encoding(
    uncompressed_len: i32,
    compressed_len: i32,
    num_rows: i32,
    encoding: i32,
) -> Vec<u8> {
    encode_data_page_header_with_level_encodings(
        uncompressed_len,
        compressed_len,
        num_rows,
        encoding,
        ENCODING_PLAIN,
        ENCODING_PLAIN,
    )
}

fn encode_data_page_header(uncompressed_len: i32, compressed_len: i32, num_rows: i32) -> Vec<u8> {
    encode_data_page_header_with_encoding(
        uncompressed_len,
        compressed_len,
        num_rows,
        ENCODING_PLAIN,
    )
}

fn encode_dictionary_page_header(
    uncompressed_len: i32,
    compressed_len: i32,
    num_values: i32,
    encoding: i32,
) -> Vec<u8> {
    let mut page_hdr = CompactWriter::new();
    let mut last = 0i16;
    page_hdr.write_field_header(1, &mut last, CT_I32);
    page_hdr.write_i32(PAGE_TYPE_DICTIONARY_PAGE);
    page_hdr.write_field_header(2, &mut last, CT_I32);
    page_hdr.write_i32(uncompressed_len);
    page_hdr.write_field_header(3, &mut last, CT_I32);
    page_hdr.write_i32(compressed_len);
    page_hdr.write_field_header(7, &mut last, CT_STRUCT);
    {
        let mut d_last = 0i16;
        page_hdr.write_field_header(1, &mut d_last, CT_I32);
        page_hdr.write_i32(num_values);
        page_hdr.write_field_header(2, &mut d_last, CT_I32);
        page_hdr.write_i32(encoding);
        page_hdr.write_stop();
    }
    page_hdr.write_stop();
    page_hdr.buf
}

fn encode_data_page_v2_header(
    uncompressed_len: i32,
    compressed_len: i32,
    v2: &DataPageV2Meta,
) -> Vec<u8> {
    let mut page_hdr = CompactWriter::new();
    let mut last = 0i16;
    page_hdr.write_field_header(1, &mut last, CT_I32);
    page_hdr.write_i32(PAGE_TYPE_DATA_PAGE_V2);
    page_hdr.write_field_header(2, &mut last, CT_I32);
    page_hdr.write_i32(uncompressed_len);
    page_hdr.write_field_header(3, &mut last, CT_I32);
    page_hdr.write_i32(compressed_len);
    page_hdr.write_field_header(8, &mut last, CT_STRUCT);
    {
        let mut v_last = 0i16;
        page_hdr.write_field_header(1, &mut v_last, CT_I32);
        page_hdr.write_i32(v2.num_values);
        page_hdr.write_field_header(2, &mut v_last, CT_I32);
        page_hdr.write_i32(v2.num_nulls);
        page_hdr.write_field_header(3, &mut v_last, CT_I32);
        page_hdr.write_i32(v2.num_rows);
        page_hdr.write_field_header(4, &mut v_last, CT_I32);
        page_hdr.write_i32(v2.encoding);
        page_hdr.write_field_header(5, &mut v_last, CT_I32);
        page_hdr.write_i32(v2.definition_levels_byte_length);
        page_hdr.write_field_header(6, &mut v_last, CT_I32);
        page_hdr.write_i32(v2.repetition_levels_byte_length);
        let is_compressed_type = if v2.is_compressed {
            CT_BOOL_TRUE
        } else {
            CT_BOOL_FALSE
        };
        page_hdr.write_field_header(7, &mut v_last, is_compressed_type);
        page_hdr.write_stop();
    }
    page_hdr.write_stop();
    page_hdr.buf
}

struct EncodedColumn<'a> {
    name: &'a str,
    data_page_offset: i64,
    dictionary_page_offset: Option<i64>,
    total_chunk_size: i64,
    total_uncompressed_size: i64,
    num_values: i64,
    codec: i32,
    encoding: i32,
    /// When true, the schema leaf is declared `OPTIONAL` (max definition level 1).
    optional: bool,
}

fn encode_file_metadata(columns: &[EncodedColumn<'_>], num_rows: i64) -> Vec<u8> {
    let mut meta = CompactWriter::new();
    let mut m_last = 0i16;
    meta.write_field_header(1, &mut m_last, CT_I32);
    meta.write_i32(1);
    meta.write_field_header(2, &mut m_last, CT_LIST);
    meta.write_list_header(CT_STRUCT, 1 + columns.len());
    {
        let mut s_last = 0i16;
        meta.write_field_header(4, &mut s_last, CT_BINARY);
        meta.write_string("schema");
        meta.write_field_header(5, &mut s_last, CT_I32);
        meta.write_i32(i32::try_from(columns.len()).unwrap_or(i32::MAX));
        meta.write_stop();
    }
    for column in columns {
        let mut s_last = 0i16;
        meta.write_field_header(1, &mut s_last, CT_I32);
        meta.write_i32(PARQUET_TYPE_BYTE_ARRAY);
        meta.write_field_header(3, &mut s_last, CT_I32);
        meta.write_i32(if column.optional {
            REPETITION_OPTIONAL
        } else {
            REPETITION_REQUIRED
        });
        meta.write_field_header(4, &mut s_last, CT_BINARY);
        meta.write_string(column.name);
        meta.write_stop();
    }
    meta.write_field_header(3, &mut m_last, CT_I64);
    meta.write_i64(num_rows);
    meta.write_field_header(4, &mut m_last, CT_LIST);
    meta.write_list_header(CT_STRUCT, 1);
    {
        let mut rg_last = 0i16;
        meta.write_field_header(1, &mut rg_last, CT_LIST);
        meta.write_list_header(CT_STRUCT, columns.len());
        let mut total_bytes = 0i64;
        for column in columns {
            total_bytes = total_bytes.saturating_add(column.total_uncompressed_size);
            let mut chunk_last = 0i16;
            meta.write_field_header(2, &mut chunk_last, CT_I64);
            meta.write_i64(column.data_page_offset);
            meta.write_field_header(3, &mut chunk_last, CT_STRUCT);
            {
                let mut col_meta_last = 0i16;
                meta.write_field_header(1, &mut col_meta_last, CT_I32);
                meta.write_i32(PARQUET_TYPE_BYTE_ARRAY);
                meta.write_field_header(2, &mut col_meta_last, CT_LIST);
                let mut encodings: Vec<i32> = Vec::new();
                if column.dictionary_page_offset.is_some()
                    || column.optional
                    || column.encoding == ENCODING_PLAIN
                {
                    encodings.push(ENCODING_PLAIN);
                }
                if column.optional {
                    encodings.push(ENCODING_RLE);
                }
                if column.encoding != ENCODING_PLAIN {
                    encodings.push(column.encoding);
                }
                if encodings.is_empty() {
                    encodings.push(column.encoding);
                }
                meta.write_list_header(CT_I32, encodings.len());
                for encoding in &encodings {
                    meta.write_i32(*encoding);
                }
                meta.write_field_header(3, &mut col_meta_last, CT_LIST);
                meta.write_list_header(CT_BINARY, 1);
                meta.write_string(column.name);
                meta.write_field_header(4, &mut col_meta_last, CT_I32);
                meta.write_i32(column.codec);
                meta.write_field_header(5, &mut col_meta_last, CT_I64);
                meta.write_i64(column.num_values);
                meta.write_field_header(6, &mut col_meta_last, CT_I64);
                meta.write_i64(column.total_uncompressed_size);
                meta.write_field_header(7, &mut col_meta_last, CT_I64);
                meta.write_i64(column.total_chunk_size);
                meta.write_field_header(9, &mut col_meta_last, CT_I64);
                meta.write_i64(column.data_page_offset);
                if let Some(dictionary_page_offset) = column.dictionary_page_offset {
                    meta.write_field_header(11, &mut col_meta_last, CT_I64);
                    meta.write_i64(dictionary_page_offset);
                }
                meta.write_stop();
            }
            meta.write_stop();
        }
        meta.write_field_header(2, &mut rg_last, CT_I64);
        meta.write_i64(total_bytes);
        meta.write_field_header(3, &mut rg_last, CT_I64);
        meta.write_i64(num_rows);
        meta.write_stop();
    }
    meta.write_stop();
    meta.buf
}

fn compress_page(
    source: &str,
    compression: ParquetCompression,
    payload: &[u8],
) -> DataResult<Vec<u8>> {
    match compression {
        ParquetCompression::Uncompressed => Ok(payload.to_vec()),
        ParquetCompression::Snappy => {
            let mut encoder = snap::raw::Encoder::new();
            encoder
                .compress_vec(payload)
                .map_err(|err| DataError::Source {
                    source_name: source.to_owned(),
                    reason: format!("failed to compress Parquet page with Snappy: {err}"),
                })
        }
        ParquetCompression::Gzip => {
            let mut encoder =
                flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
            encoder.write_all(payload)?;
            Ok(encoder.finish()?)
        }
    }
}

/// Write a spec-compliant uncompressed Apache Parquet (`PAR1`) file containing a single
/// `BYTE_ARRAY` UTF-8 text column (`PLAIN` encoding).
pub fn write_uncompressed_text_parquet(
    path: &Path,
    column_name: &str,
    rows: &[&str],
) -> DataResult<()> {
    write_text_parquet_with_compression(path, column_name, rows, ParquetCompression::Uncompressed)
}

/// Write a spec-compliant Apache Parquet (`PAR1`) file containing a single
/// `BYTE_ARRAY` UTF-8 text column (`PLAIN` encoding), compressed with `compression`.
pub fn write_text_parquet_with_compression(
    path: &Path,
    column_name: &str,
    rows: &[&str],
    compression: ParquetCompression,
) -> DataResult<()> {
    write_text_parquet_encoded(path, column_name, rows, compression.codec(), compression)
}

fn write_text_parquet_encoded(
    path: &Path,
    column_name: &str,
    rows: &[&str],
    codec: i32,
    compression: ParquetCompression,
) -> DataResult<()> {
    let source = path.display().to_string();
    let mut payload = Vec::new();
    for row in rows {
        let bytes = row.as_bytes();
        let row_len = u32::try_from(bytes.len()).map_err(|_| DataError::Source {
            source_name: source.clone(),
            reason: "Parquet text row exceeds u32::MAX bytes".into(),
        })?;
        payload.extend_from_slice(&row_len.to_le_bytes());
        payload.extend_from_slice(bytes);
    }

    let uncompressed_len_i32 = i32::try_from(payload.len()).map_err(|_| DataError::Source {
        source_name: source.clone(),
        reason: "Parquet page payload exceeds i32::MAX".into(),
    })?;
    let num_rows_i32 = i32::try_from(rows.len()).map_err(|_| DataError::Source {
        source_name: source.clone(),
        reason: "Parquet row count exceeds i32::MAX".into(),
    })?;
    let compressed_payload = compress_page(&source, compression, &payload)?;
    let compressed_len_i32 =
        i32::try_from(compressed_payload.len()).map_err(|_| DataError::Source {
            source_name: source.clone(),
            reason: "compressed Parquet page payload exceeds i32::MAX".into(),
        })?;
    let num_rows_i64 = i64::from(num_rows_i32);

    let page_hdr = encode_data_page_header(uncompressed_len_i32, compressed_len_i32, num_rows_i32);
    let data_page_offset = 4i64;
    let total_chunk_size =
        i64::try_from(page_hdr.len() + compressed_payload.len()).map_err(|_| {
            DataError::Source {
                source_name: source.clone(),
                reason: "Parquet chunk size exceeds i64::MAX".into(),
            }
        })?;
    let total_uncompressed_size =
        i64::try_from(page_hdr.len() + payload.len()).map_err(|_| DataError::Source {
            source_name: source.clone(),
            reason: "Parquet uncompressed chunk size exceeds i64::MAX".into(),
        })?;
    let columns = [EncodedColumn {
        name: column_name,
        data_page_offset,
        dictionary_page_offset: None,
        total_chunk_size,
        total_uncompressed_size,
        num_values: num_rows_i64,
        codec,
        encoding: ENCODING_PLAIN,
        optional: false,
    }];
    let meta = encode_file_metadata(&columns, num_rows_i64);

    let mut file = File::create(path)?;
    file.write_all(PARQUET_MAGIC)?;
    file.write_all(&page_hdr)?;
    file.write_all(&compressed_payload)?;
    file.write_all(&meta)?;
    let meta_len = u32::try_from(meta.len()).map_err(|_| {
        writer_source_error(&source, "Parquet footer metadata exceeds u32::MAX bytes")
    })?;
    file.write_all(&meta_len.to_le_bytes())?;
    file.write_all(PARQUET_MAGIC)?;
    file.flush()?;
    Ok(())
}

fn writer_source_error(source: &str, reason: impl Into<String>) -> DataError {
    DataError::Source {
        source_name: source.to_owned(),
        reason: reason.into(),
    }
}

/// Encode unsigned values as a single bit-packed hybrid run (no leading bit-width
/// byte), padded to a full group of 8 values.
fn encode_bit_packed_values(values: &[u32], bit_width: u8) -> DataResult<Vec<u8>> {
    let mut out = Vec::new();
    if values.is_empty() {
        return Ok(out);
    }
    let groups = values.len().div_ceil(8);
    let groups_u64 = u64::try_from(groups)
        .map_err(|_| page_error("bit-packed row count exceeds addressable memory"))?;
    let header = groups_u64
        .checked_mul(2)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| page_error("bit-packed run header overflow"))?;
    push_unsigned_varint(&mut out, header);

    let bw = usize::from(bit_width);
    let byte_len = groups
        .checked_mul(bw)
        .ok_or_else(|| page_error("bit-packed payload size overflow"))?;
    let mut packed = vec![0u8; byte_len];
    if bw > 0 {
        for (value_index, &value) in values.iter().enumerate() {
            let base_bit = value_index
                .checked_mul(bw)
                .ok_or_else(|| page_error("bit-packed bit offset overflow"))?;
            for bit in 0..bw {
                if (value >> bit) & 1 == 1 {
                    let position = base_bit + bit;
                    if let Some(byte) = packed.get_mut(position / 8) {
                        *byte |= 1 << (position % 8);
                    }
                }
            }
        }
    }
    out.extend_from_slice(&packed);
    Ok(out)
}

/// Encode dictionary indices as a `RLE_DICTIONARY`-style bit-packed hybrid payload
/// (leading bit-width byte followed by a single bit-packed run padded to 8 values).
fn encode_dictionary_indices(indices: &[u32], bit_width: u8) -> DataResult<Vec<u8>> {
    let mut payload = vec![bit_width];
    payload.extend_from_slice(&encode_bit_packed_values(indices, bit_width)?);
    Ok(payload)
}

/// Encode flat optional-column definition levels (`0`/`1`) as a V1 RLE level block:
/// a 4-byte little-endian byte-length prefix followed by a bit-packed hybrid stream.
fn encode_optional_definition_levels(source: &str, rows: &[Option<&str>]) -> DataResult<Vec<u8>> {
    let levels: Vec<u32> = rows.iter().map(|row| u32::from(row.is_some())).collect();
    let hybrid = encode_bit_packed_values(&levels, 1).map_err(|err| match err {
        DataError::Source { reason, .. } => writer_source_error(source, reason),
        other => other,
    })?;
    let level_len = u32::try_from(hybrid.len()).map_err(|_| {
        writer_source_error(
            source,
            "Parquet definition level payload exceeds u32::MAX bytes",
        )
    })?;
    let mut out = Vec::with_capacity(4 + hybrid.len());
    out.extend_from_slice(&level_len.to_le_bytes());
    out.extend_from_slice(&hybrid);
    Ok(out)
}

/// Write a spec-compliant uncompressed Parquet (`PAR1`) file whose single `BYTE_ARRAY`
/// UTF-8 text column is dictionary-encoded (`RLE_DICTIONARY` data page + `PLAIN`
/// dictionary page).
pub fn write_dictionary_text_parquet(
    path: &Path,
    column_name: &str,
    rows: &[&str],
) -> DataResult<()> {
    write_dictionary_text_parquet_with_encoding(
        path,
        column_name,
        rows,
        ParquetDictionaryEncoding::RleDictionary,
        ParquetCompression::Uncompressed,
    )
}

/// Write a dictionary-encoded (`RLE_DICTIONARY`) Parquet file compressed with `compression`.
pub fn write_dictionary_text_parquet_with_compression(
    path: &Path,
    column_name: &str,
    rows: &[&str],
    compression: ParquetCompression,
) -> DataResult<()> {
    write_dictionary_text_parquet_with_encoding(
        path,
        column_name,
        rows,
        ParquetDictionaryEncoding::RleDictionary,
        compression,
    )
}

fn build_text_dictionary<'a>(
    source: &str,
    rows: &[&'a str],
) -> DataResult<(Vec<&'a str>, Vec<u32>)> {
    let mut dictionary: Vec<&'a str> = Vec::new();
    let mut index_by_value: HashMap<&'a str, u32> = HashMap::new();
    let mut indices: Vec<u32> = Vec::with_capacity(rows.len());
    for row in rows {
        if let Some(&index) = index_by_value.get(*row) {
            indices.push(index);
        } else {
            let index = u32::try_from(dictionary.len()).map_err(|_| {
                writer_source_error(source, "Parquet dictionary exceeds u32 index range")
            })?;
            dictionary.push(*row);
            index_by_value.insert(*row, index);
            indices.push(index);
        }
    }
    Ok((dictionary, indices))
}

fn encode_plain_text_payload(source: &str, values: &[&str]) -> DataResult<Vec<u8>> {
    let mut payload = Vec::new();
    for value in values {
        let bytes = value.as_bytes();
        let len = u32::try_from(bytes.len())
            .map_err(|_| writer_source_error(source, "Parquet row length exceeds u32::MAX"))?;
        payload.extend_from_slice(&len.to_le_bytes());
        payload.extend_from_slice(bytes);
    }
    Ok(payload)
}

fn dictionary_bit_width(source: &str, dictionary_len: usize) -> DataResult<u8> {
    if dictionary_len <= 1 {
        return Ok(0);
    }
    let max_index = u64::try_from(dictionary_len - 1).map_err(|_| {
        writer_source_error(source, "Parquet dictionary size exceeds addressable memory")
    })?;
    u8::try_from(64 - max_index.leading_zeros())
        .map_err(|_| writer_source_error(source, "Parquet dictionary bit width overflow"))
}

fn encode_compressed_page(
    source: &str,
    compression: ParquetCompression,
    payload: &[u8],
    label: &str,
) -> DataResult<(i32, i32, Vec<u8>)> {
    let uncompressed_len = i32::try_from(payload.len()).map_err(|_| {
        writer_source_error(source, format!("Parquet {label} payload exceeds i32::MAX"))
    })?;
    let compressed = compress_page(source, compression, payload)?;
    let compressed_len = i32::try_from(compressed.len()).map_err(|_| {
        writer_source_error(
            source,
            format!("compressed Parquet {label} payload exceeds i32::MAX"),
        )
    })?;
    Ok((uncompressed_len, compressed_len, compressed))
}

/// Write a dictionary-encoded Parquet file using the chosen data-page `encoding` tag
/// (`PLAIN_DICTIONARY` or `RLE_DICTIONARY`) and `compression`.
pub fn write_dictionary_text_parquet_with_encoding(
    path: &Path,
    column_name: &str,
    rows: &[&str],
    encoding: ParquetDictionaryEncoding,
    compression: ParquetCompression,
) -> DataResult<()> {
    let source = path.display().to_string();

    // Deterministic first-seen dictionary order.
    let (dictionary, indices) = build_text_dictionary(&source, rows)?;
    let dict_payload = encode_plain_text_payload(&source, &dictionary)?;
    let bit_width = dictionary_bit_width(&source, dictionary.len())?;
    let data_payload = encode_dictionary_indices(&indices, bit_width).map_err(|err| match err {
        DataError::Source { reason, .. } => writer_source_error(&source, reason),
        other => other,
    })?;

    let (dict_uncompressed_len, dict_compressed_len, dict_compressed) =
        encode_compressed_page(&source, compression, &dict_payload, "dictionary page")?;
    let dict_num_values = i32::try_from(dictionary.len()).map_err(|_| {
        writer_source_error(&source, "Parquet dictionary value count exceeds i32::MAX")
    })?;
    let dict_hdr = encode_dictionary_page_header(
        dict_uncompressed_len,
        dict_compressed_len,
        dict_num_values,
        ENCODING_PLAIN,
    );

    let (data_uncompressed_len, data_compressed_len, data_compressed) =
        encode_compressed_page(&source, compression, &data_payload, "data page")?;
    let num_rows_i32 = i32::try_from(rows.len())
        .map_err(|_| writer_source_error(&source, "Parquet row count exceeds i32::MAX"))?;
    let num_rows_i64 = i64::from(num_rows_i32);
    let data_hdr = encode_data_page_header_with_encoding(
        data_uncompressed_len,
        data_compressed_len,
        num_rows_i32,
        encoding.id(),
    );

    let dict_page_total = i64::try_from(dict_hdr.len() + dict_compressed.len()).map_err(|_| {
        writer_source_error(&source, "Parquet dictionary page size exceeds i64::MAX")
    })?;
    let data_page_total = i64::try_from(data_hdr.len() + data_compressed.len())
        .map_err(|_| writer_source_error(&source, "Parquet data page size exceeds i64::MAX"))?;
    let dictionary_page_offset = 4i64;
    let data_page_offset = dictionary_page_offset
        .checked_add(dict_page_total)
        .ok_or_else(|| writer_source_error(&source, "Parquet page offset overflow"))?;
    let total_chunk_size = dict_page_total
        .checked_add(data_page_total)
        .ok_or_else(|| writer_source_error(&source, "Parquet chunk size overflow"))?;
    let dict_uncompressed_total =
        i64::try_from(dict_hdr.len() + dict_payload.len()).map_err(|_| {
            writer_source_error(&source, "Parquet dictionary page size exceeds i64::MAX")
        })?;
    let data_uncompressed_total = i64::try_from(data_hdr.len() + data_payload.len())
        .map_err(|_| writer_source_error(&source, "Parquet data page size exceeds i64::MAX"))?;
    let total_uncompressed_size = dict_uncompressed_total
        .checked_add(data_uncompressed_total)
        .ok_or_else(|| writer_source_error(&source, "Parquet uncompressed size overflow"))?;

    let columns = [EncodedColumn {
        name: column_name,
        data_page_offset,
        dictionary_page_offset: Some(dictionary_page_offset),
        total_chunk_size,
        total_uncompressed_size,
        num_values: num_rows_i64,
        codec: compression.codec(),
        encoding: encoding.id(),
        optional: false,
    }];
    let meta = encode_file_metadata(&columns, num_rows_i64);

    let mut file = File::create(path)?;
    file.write_all(PARQUET_MAGIC)?;
    file.write_all(&dict_hdr)?;
    file.write_all(&dict_compressed)?;
    file.write_all(&data_hdr)?;
    file.write_all(&data_compressed)?;
    file.write_all(&meta)?;
    let meta_len = u32::try_from(meta.len()).map_err(|_| {
        writer_source_error(&source, "Parquet footer metadata exceeds u32::MAX bytes")
    })?;
    file.write_all(&meta_len.to_le_bytes())?;
    file.write_all(PARQUET_MAGIC)?;
    file.flush()?;
    Ok(())
}

/// Write an uncompressed Parquet (`PAR1`) file containing a single flat `OPTIONAL`
/// `BYTE_ARRAY` UTF-8 text column (`PLAIN` values + RLE definition levels).
pub fn write_optional_text_parquet(
    path: &Path,
    column_name: &str,
    rows: &[Option<&str>],
) -> DataResult<()> {
    write_optional_text_parquet_with_compression(
        path,
        column_name,
        rows,
        ParquetCompression::Uncompressed,
    )
}

/// Write a flat `OPTIONAL` `BYTE_ARRAY` UTF-8 text column (`PLAIN` values + RLE
/// definition levels), compressed with `compression`.
pub fn write_optional_text_parquet_with_compression(
    path: &Path,
    column_name: &str,
    rows: &[Option<&str>],
    compression: ParquetCompression,
) -> DataResult<()> {
    let source = path.display().to_string();
    let mut data_payload = encode_optional_definition_levels(&source, rows)?;
    let present: Vec<&str> = rows.iter().filter_map(|row| *row).collect();
    data_payload.extend_from_slice(&encode_plain_text_payload(&source, &present)?);

    let (data_uncompressed_len, data_compressed_len, data_compressed) =
        encode_compressed_page(&source, compression, &data_payload, "data page")?;
    let num_rows_i32 = i32::try_from(rows.len())
        .map_err(|_| writer_source_error(&source, "Parquet row count exceeds i32::MAX"))?;
    let num_rows_i64 = i64::from(num_rows_i32);
    let data_hdr = encode_data_page_header_with_level_encodings(
        data_uncompressed_len,
        data_compressed_len,
        num_rows_i32,
        ENCODING_PLAIN,
        ENCODING_RLE,
        ENCODING_RLE,
    );
    let data_page_offset = 4i64;
    let total_chunk_size = i64::try_from(data_hdr.len() + data_compressed.len())
        .map_err(|_| writer_source_error(&source, "Parquet data page size exceeds i64::MAX"))?;
    let total_uncompressed_size = i64::try_from(data_hdr.len() + data_payload.len())
        .map_err(|_| writer_source_error(&source, "Parquet data page size exceeds i64::MAX"))?;

    let columns = [EncodedColumn {
        name: column_name,
        data_page_offset,
        dictionary_page_offset: None,
        total_chunk_size,
        total_uncompressed_size,
        num_values: num_rows_i64,
        codec: compression.codec(),
        encoding: ENCODING_PLAIN,
        optional: true,
    }];
    let meta = encode_file_metadata(&columns, num_rows_i64);

    let mut file = File::create(path)?;
    file.write_all(PARQUET_MAGIC)?;
    file.write_all(&data_hdr)?;
    file.write_all(&data_compressed)?;
    file.write_all(&meta)?;
    let meta_len = u32::try_from(meta.len()).map_err(|_| {
        writer_source_error(&source, "Parquet footer metadata exceeds u32::MAX bytes")
    })?;
    file.write_all(&meta_len.to_le_bytes())?;
    file.write_all(PARQUET_MAGIC)?;
    file.flush()?;
    Ok(())
}

/// Write an uncompressed dictionary-encoded (`RLE_DICTIONARY`) Parquet file whose single
/// `BYTE_ARRAY` UTF-8 text column is flat `OPTIONAL` (RLE definition levels + dictionary
/// indices for non-null rows).
pub fn write_optional_dictionary_text_parquet(
    path: &Path,
    column_name: &str,
    rows: &[Option<&str>],
) -> DataResult<()> {
    write_optional_dictionary_text_parquet_with_encoding(
        path,
        column_name,
        rows,
        ParquetDictionaryEncoding::RleDictionary,
        ParquetCompression::Uncompressed,
    )
}

/// Write a flat `OPTIONAL` dictionary-encoded Parquet file using `encoding` and
/// `compression`.
pub fn write_optional_dictionary_text_parquet_with_encoding(
    path: &Path,
    column_name: &str,
    rows: &[Option<&str>],
    encoding: ParquetDictionaryEncoding,
    compression: ParquetCompression,
) -> DataResult<()> {
    let source = path.display().to_string();

    // Deterministic first-seen dictionary order over present (non-null) rows only.
    let present: Vec<&str> = rows.iter().filter_map(|row| *row).collect();
    let (dictionary, indices) = build_text_dictionary(&source, &present)?;
    let dict_payload = encode_plain_text_payload(&source, &dictionary)?;
    let bit_width = dictionary_bit_width(&source, dictionary.len())?;
    let mut data_payload = encode_optional_definition_levels(&source, rows)?;
    let encoded_indices =
        encode_dictionary_indices(&indices, bit_width).map_err(|err| match err {
            DataError::Source { reason, .. } => writer_source_error(&source, reason),
            other => other,
        })?;
    data_payload.extend_from_slice(&encoded_indices);

    let (dict_uncompressed_len, dict_compressed_len, dict_compressed) =
        encode_compressed_page(&source, compression, &dict_payload, "dictionary page")?;
    let dict_num_values = i32::try_from(dictionary.len()).map_err(|_| {
        writer_source_error(&source, "Parquet dictionary value count exceeds i32::MAX")
    })?;
    let dict_hdr = encode_dictionary_page_header(
        dict_uncompressed_len,
        dict_compressed_len,
        dict_num_values,
        ENCODING_PLAIN,
    );

    let (data_uncompressed_len, data_compressed_len, data_compressed) =
        encode_compressed_page(&source, compression, &data_payload, "data page")?;
    let num_rows_i32 = i32::try_from(rows.len())
        .map_err(|_| writer_source_error(&source, "Parquet row count exceeds i32::MAX"))?;
    let num_rows_i64 = i64::from(num_rows_i32);
    let data_hdr = encode_data_page_header_with_level_encodings(
        data_uncompressed_len,
        data_compressed_len,
        num_rows_i32,
        encoding.id(),
        ENCODING_RLE,
        ENCODING_RLE,
    );

    let dict_page_total = i64::try_from(dict_hdr.len() + dict_compressed.len()).map_err(|_| {
        writer_source_error(&source, "Parquet dictionary page size exceeds i64::MAX")
    })?;
    let data_page_total = i64::try_from(data_hdr.len() + data_compressed.len())
        .map_err(|_| writer_source_error(&source, "Parquet data page size exceeds i64::MAX"))?;
    let dictionary_page_offset = 4i64;
    let data_page_offset = dictionary_page_offset
        .checked_add(dict_page_total)
        .ok_or_else(|| writer_source_error(&source, "Parquet page offset overflow"))?;
    let total_chunk_size = dict_page_total
        .checked_add(data_page_total)
        .ok_or_else(|| writer_source_error(&source, "Parquet chunk size overflow"))?;
    let dict_uncompressed_total =
        i64::try_from(dict_hdr.len() + dict_payload.len()).map_err(|_| {
            writer_source_error(&source, "Parquet dictionary page size exceeds i64::MAX")
        })?;
    let data_uncompressed_total = i64::try_from(data_hdr.len() + data_payload.len())
        .map_err(|_| writer_source_error(&source, "Parquet data page size exceeds i64::MAX"))?;
    let total_uncompressed_size = dict_uncompressed_total
        .checked_add(data_uncompressed_total)
        .ok_or_else(|| writer_source_error(&source, "Parquet uncompressed size overflow"))?;

    let columns = [EncodedColumn {
        name: column_name,
        data_page_offset,
        dictionary_page_offset: Some(dictionary_page_offset),
        total_chunk_size,
        total_uncompressed_size,
        num_values: num_rows_i64,
        codec: compression.codec(),
        encoding: encoding.id(),
        optional: true,
    }];
    let meta = encode_file_metadata(&columns, num_rows_i64);

    let mut file = File::create(path)?;
    file.write_all(PARQUET_MAGIC)?;
    file.write_all(&dict_hdr)?;
    file.write_all(&dict_compressed)?;
    file.write_all(&data_hdr)?;
    file.write_all(&data_compressed)?;
    file.write_all(&meta)?;
    let meta_len = u32::try_from(meta.len()).map_err(|_| {
        writer_source_error(&source, "Parquet footer metadata exceeds u32::MAX bytes")
    })?;
    file.write_all(&meta_len.to_le_bytes())?;
    file.write_all(PARQUET_MAGIC)?;
    file.flush()?;
    Ok(())
}

/// Encode flat optional-column definition levels (`0`/`1`) as a DataPageV2 level
/// section: a bare RLE/bit-packed hybrid stream with no 4-byte length prefix.
fn encode_v2_definition_levels(source: &str, rows: &[Option<&str>]) -> DataResult<Vec<u8>> {
    let levels: Vec<u32> = rows.iter().map(|row| u32::from(row.is_some())).collect();
    encode_bit_packed_values(&levels, 1).map_err(|err| match err {
        DataError::Source { reason, .. } => writer_source_error(source, reason),
        other => other,
    })
}

struct V2FileSpec<'a> {
    path: &'a Path,
    column_name: &'a str,
    optional: bool,
    num_values: usize,
    num_nulls: usize,
    definition_levels: &'a [u8],
    values_payload: &'a [u8],
    data_page_encoding: i32,
    dictionary: Option<&'a [&'a str]>,
    dictionary_encoding: i32,
    compression: ParquetCompression,
}

type V2DictionaryPage = (Vec<u8>, Vec<u8>, i64);

fn build_v2_dictionary_page(
    spec: &V2FileSpec<'_>,
    source: &str,
) -> DataResult<Option<V2DictionaryPage>> {
    let Some(dictionary) = spec.dictionary else {
        return Ok(None);
    };
    let dict_payload = encode_plain_text_payload(source, dictionary)?;
    let (dict_uncompressed_len, dict_compressed_len, dict_compressed) =
        encode_compressed_page(source, spec.compression, &dict_payload, "dictionary page")?;
    let dict_num_values = i32::try_from(dictionary.len()).map_err(|_| {
        writer_source_error(source, "Parquet dictionary value count exceeds i32::MAX")
    })?;
    let dict_hdr = encode_dictionary_page_header(
        dict_uncompressed_len,
        dict_compressed_len,
        dict_num_values,
        spec.dictionary_encoding,
    );
    let uncompressed_total = i64::try_from(dict_hdr.len() + dict_payload.len()).map_err(|_| {
        writer_source_error(source, "Parquet dictionary page size exceeds i64::MAX")
    })?;
    Ok(Some((dict_hdr, dict_compressed, uncompressed_total)))
}

#[allow(clippy::too_many_lines)]
fn write_v2_parquet_file(spec: &V2FileSpec<'_>) -> DataResult<()> {
    let source = spec.path.display().to_string();
    let num_values_i32 = i32::try_from(spec.num_values)
        .map_err(|_| writer_source_error(&source, "Parquet row count exceeds i32::MAX"))?;
    let num_nulls_i32 = i32::try_from(spec.num_nulls)
        .map_err(|_| writer_source_error(&source, "Parquet null count exceeds i32::MAX"))?;
    let def_len_i32 = i32::try_from(spec.definition_levels.len()).map_err(|_| {
        writer_source_error(
            &source,
            "Parquet definition level payload exceeds i32::MAX bytes",
        )
    })?;
    let num_values_i64 = i64::from(num_values_i32);

    let dictionary_page = build_v2_dictionary_page(spec, &source)?;

    // DataPageV2 compresses only the values section; repetition/definition levels are
    // stored uncompressed and without length prefixes.
    let (values_uncompressed_len, values_compressed_len, values_compressed) =
        encode_compressed_page(
            &source,
            spec.compression,
            spec.values_payload,
            "data page values",
        )?;
    let uncompressed_len = def_len_i32
        .checked_add(values_uncompressed_len)
        .ok_or_else(|| {
            writer_source_error(&source, "Parquet DataPageV2 uncompressed size overflow")
        })?;
    let compressed_len = def_len_i32
        .checked_add(values_compressed_len)
        .ok_or_else(|| {
            writer_source_error(&source, "Parquet DataPageV2 compressed size overflow")
        })?;
    let v2 = DataPageV2Meta {
        num_values: num_values_i32,
        num_nulls: num_nulls_i32,
        num_rows: num_values_i32,
        encoding: spec.data_page_encoding,
        definition_levels_byte_length: def_len_i32,
        repetition_levels_byte_length: 0,
        is_compressed: !matches!(spec.compression, ParquetCompression::Uncompressed),
    };
    let data_hdr = encode_data_page_v2_header(uncompressed_len, compressed_len, &v2);
    let mut data_page_body =
        Vec::with_capacity(spec.definition_levels.len() + values_compressed.len());
    data_page_body.extend_from_slice(spec.definition_levels);
    data_page_body.extend_from_slice(&values_compressed);

    let data_page_total = i64::try_from(data_hdr.len() + data_page_body.len())
        .map_err(|_| writer_source_error(&source, "Parquet data page size exceeds i64::MAX"))?;
    let (dictionary_page_offset, data_page_offset, total_chunk_size) =
        if let Some((dict_hdr, dict_compressed, _)) = &dictionary_page {
            let dict_page_total =
                i64::try_from(dict_hdr.len() + dict_compressed.len()).map_err(|_| {
                    writer_source_error(&source, "Parquet dictionary page size exceeds i64::MAX")
                })?;
            let dictionary_page_offset = 4i64;
            let data_page_offset = dictionary_page_offset
                .checked_add(dict_page_total)
                .ok_or_else(|| writer_source_error(&source, "Parquet page offset overflow"))?;
            let total_chunk_size = dict_page_total
                .checked_add(data_page_total)
                .ok_or_else(|| writer_source_error(&source, "Parquet chunk size overflow"))?;
            (
                Some(dictionary_page_offset),
                data_page_offset,
                total_chunk_size,
            )
        } else {
            (None, 4i64, data_page_total)
        };

    let dict_uncompressed_total = dictionary_page
        .as_ref()
        .map_or(0, |(_, _, uncompressed)| *uncompressed);
    let data_uncompressed_total =
        i64::try_from(data_hdr.len() + spec.definition_levels.len() + spec.values_payload.len())
            .map_err(|_| writer_source_error(&source, "Parquet data page size exceeds i64::MAX"))?;
    let total_uncompressed_size = dict_uncompressed_total
        .checked_add(data_uncompressed_total)
        .ok_or_else(|| writer_source_error(&source, "Parquet uncompressed size overflow"))?;
    let columns = [EncodedColumn {
        name: spec.column_name,
        data_page_offset,
        dictionary_page_offset,
        total_chunk_size,
        total_uncompressed_size,
        num_values: num_values_i64,
        codec: spec.compression.codec(),
        encoding: spec.data_page_encoding,
        optional: spec.optional,
    }];
    let meta = encode_file_metadata(&columns, num_values_i64);

    let mut file = File::create(spec.path)?;
    file.write_all(PARQUET_MAGIC)?;
    if let Some((dict_hdr, dict_compressed, _)) = &dictionary_page {
        file.write_all(dict_hdr)?;
        file.write_all(dict_compressed)?;
    }
    file.write_all(&data_hdr)?;
    file.write_all(&data_page_body)?;
    file.write_all(&meta)?;
    let meta_len = u32::try_from(meta.len()).map_err(|_| {
        writer_source_error(&source, "Parquet footer metadata exceeds u32::MAX bytes")
    })?;
    file.write_all(&meta_len.to_le_bytes())?;
    file.write_all(PARQUET_MAGIC)?;
    file.flush()?;
    Ok(())
}

/// Write a flat `REQUIRED` `BYTE_ARRAY` UTF-8 text column using DataPageV2 pages,
/// compressed with `compression` (only the values section is compressed; the page has
/// no repetition/definition levels).
pub fn write_text_parquet_v2(
    path: &Path,
    column_name: &str,
    rows: &[&str],
    compression: ParquetCompression,
) -> DataResult<()> {
    let source = path.display().to_string();
    let values_payload = encode_plain_text_payload(&source, rows)?;
    let spec = V2FileSpec {
        path,
        column_name,
        optional: false,
        num_values: rows.len(),
        num_nulls: 0,
        definition_levels: &[],
        values_payload: &values_payload,
        data_page_encoding: ENCODING_PLAIN,
        dictionary: None,
        dictionary_encoding: ENCODING_PLAIN,
        compression,
    };
    write_v2_parquet_file(&spec)
}

/// Write a flat `OPTIONAL` `BYTE_ARRAY` UTF-8 text column using DataPageV2 pages,
/// compressed with `compression` (uncompressed RLE definition levels followed by
/// independently compressed `PLAIN` values for non-null rows).
pub fn write_optional_text_parquet_v2(
    path: &Path,
    column_name: &str,
    rows: &[Option<&str>],
    compression: ParquetCompression,
) -> DataResult<()> {
    let source = path.display().to_string();
    let definition_levels = encode_v2_definition_levels(&source, rows)?;
    let present: Vec<&str> = rows.iter().filter_map(|row| *row).collect();
    let values_payload = encode_plain_text_payload(&source, &present)?;
    let num_nulls = rows.iter().filter(|row| row.is_none()).count();
    let spec = V2FileSpec {
        path,
        column_name,
        optional: true,
        num_values: rows.len(),
        num_nulls,
        definition_levels: &definition_levels,
        values_payload: &values_payload,
        data_page_encoding: ENCODING_PLAIN,
        dictionary: None,
        dictionary_encoding: ENCODING_PLAIN,
        compression,
    };
    write_v2_parquet_file(&spec)
}

/// Write a flat `REQUIRED` dictionary-encoded Parquet file using DataPageV2 pages with
/// the chosen data-page `encoding` tag and `compression`.
pub fn write_dictionary_text_parquet_v2(
    path: &Path,
    column_name: &str,
    rows: &[&str],
    encoding: ParquetDictionaryEncoding,
    compression: ParquetCompression,
) -> DataResult<()> {
    let source = path.display().to_string();
    let (dictionary, indices) = build_text_dictionary(&source, rows)?;
    let bit_width = dictionary_bit_width(&source, dictionary.len())?;
    let values_payload =
        encode_dictionary_indices(&indices, bit_width).map_err(|err| match err {
            DataError::Source { reason, .. } => writer_source_error(&source, reason),
            other => other,
        })?;
    let spec = V2FileSpec {
        path,
        column_name,
        optional: false,
        num_values: rows.len(),
        num_nulls: 0,
        definition_levels: &[],
        values_payload: &values_payload,
        data_page_encoding: encoding.id(),
        dictionary: Some(dictionary.as_slice()),
        dictionary_encoding: ENCODING_PLAIN,
        compression,
    };
    write_v2_parquet_file(&spec)
}

/// Write a flat `OPTIONAL` dictionary-encoded Parquet file using DataPageV2 pages with
/// the chosen data-page `encoding` tag and `compression`.
pub fn write_optional_dictionary_text_parquet_v2(
    path: &Path,
    column_name: &str,
    rows: &[Option<&str>],
    encoding: ParquetDictionaryEncoding,
    compression: ParquetCompression,
) -> DataResult<()> {
    let source = path.display().to_string();
    let definition_levels = encode_v2_definition_levels(&source, rows)?;
    let present: Vec<&str> = rows.iter().filter_map(|row| *row).collect();
    let (dictionary, indices) = build_text_dictionary(&source, &present)?;
    let bit_width = dictionary_bit_width(&source, dictionary.len())?;
    let values_payload =
        encode_dictionary_indices(&indices, bit_width).map_err(|err| match err {
            DataError::Source { reason, .. } => writer_source_error(&source, reason),
            other => other,
        })?;
    let num_nulls = rows.iter().filter(|row| row.is_none()).count();
    let spec = V2FileSpec {
        path,
        column_name,
        optional: true,
        num_values: rows.len(),
        num_nulls,
        definition_levels: &definition_levels,
        values_payload: &values_payload,
        data_page_encoding: encoding.id(),
        dictionary: Some(dictionary.as_slice()),
        dictionary_encoding: ENCODING_PLAIN,
        compression,
    };
    write_v2_parquet_file(&spec)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    fn temp_parquet_path(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "bitos_ai_test_{label}_{}_{nanos}.parquet",
            std::process::id()
        ))
    }

    /// Test-only multi-column writer for exercising auto-selection (single row group).
    fn write_test_parquet_columns(path: &Path, columns: &[(&str, &[&str])]) {
        let num_rows = columns.first().map_or(0, |(_, rows)| rows.len());
        assert!(columns.iter().all(|(_, rows)| rows.len() == num_rows));

        let mut body = Vec::new();
        let mut offsets: Vec<(String, i64, i64, i64)> = Vec::new();
        for (name, rows) in columns {
            let data_page_offset = 4i64 + i64::try_from(body.len()).unwrap();
            let mut payload = Vec::new();
            for row in *rows {
                let bytes = row.as_bytes();
                payload.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                payload.extend_from_slice(bytes);
            }
            let payload_len = i32::try_from(payload.len()).unwrap();
            let rows_i32 = i32::try_from(rows.len()).unwrap();
            let page_hdr = encode_data_page_header(payload_len, payload_len, rows_i32);
            let total = i64::try_from(page_hdr.len() + payload.len()).unwrap();
            body.extend_from_slice(&page_hdr);
            body.extend_from_slice(&payload);
            offsets.push((
                (*name).to_owned(),
                data_page_offset,
                total,
                i64::from(rows_i32),
            ));
        }

        let encoded: Vec<EncodedColumn<'_>> = offsets
            .iter()
            .map(|(name, offset, total, num_values)| EncodedColumn {
                name: name.as_str(),
                data_page_offset: *offset,
                dictionary_page_offset: None,
                total_chunk_size: *total,
                total_uncompressed_size: *total,
                num_values: *num_values,
                codec: CODEC_UNCOMPRESSED,
                encoding: ENCODING_PLAIN,
                optional: false,
            })
            .collect();
        let meta = encode_file_metadata(&encoded, i64::try_from(num_rows).unwrap());

        let mut raw = Vec::new();
        raw.extend_from_slice(PARQUET_MAGIC);
        raw.extend_from_slice(&body);
        raw.extend_from_slice(&meta);
        raw.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        raw.extend_from_slice(PARQUET_MAGIC);
        fs::write(path, raw).unwrap();
    }

    #[test]
    fn parquet_stream_reads_multilingual_en_th_lao_and_code_rows() {
        let path = std::env::temp_dir().join("bitos_ai_test_corpus.parquet");
        let rows = [
            "BitOS Intelligence native Rust AI infrastructure.",
            "ສະບາຍດີ ພາສາລາວ ປັນຍາປະດິດ",
            "สวัสดีครับ ปัญญาประดิษฐ์แบบกระจายศูนย์ 🚀",
            "fn main() { println!(\"hello\"); }",
        ];
        write_uncompressed_text_parquet(&path, "text", &rows).unwrap();

        let records: Vec<TextRecord> = ParquetStream::open(&path, "text")
            .unwrap()
            .collect::<DataResult<Vec<_>>>()
            .unwrap();
        assert_eq!(records.len(), 4);
        assert_eq!(records[0].text, rows[0]);
        assert_eq!(records[1].text, rows[1]);
        assert_eq!(records[2].text, rows[2]);
        assert_eq!(records[3].text, rows[3]);

        // Missing column returns structured error.
        assert!(ParquetStream::open(&path, "nonexistent").is_err());

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn read_parquet_documents_explicit_and_auto_single_custom_column() {
        let path = temp_parquet_path("custom");
        write_uncompressed_text_parquet(&path, "body", &["alpha row", "beta row"]).unwrap();

        assert_eq!(
            ParquetStream::column_names(&path).unwrap(),
            vec!["body".to_owned()]
        );
        let explicit = read_parquet_documents(&path, Some("body")).unwrap();
        assert_eq!(
            explicit,
            vec!["alpha row".to_owned(), "beta row".to_owned()]
        );
        let auto = read_parquet_documents(&path, None).unwrap();
        assert_eq!(auto, explicit);

        let err = read_parquet_documents(&path, Some("missing")).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("missing"), "{message}");
        assert!(message.contains("not found"), "{message}");

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn read_parquet_documents_auto_prefers_named_text_columns() {
        let path = temp_parquet_path("prefer");
        write_test_parquet_columns(
            &path,
            &[
                ("notes", &["n1", "n2"]),
                ("CONTENT", &["c1", "c2"]),
                ("text", &["t1", "t2"]),
            ],
        );
        assert_eq!(
            ParquetStream::column_names(&path).unwrap(),
            vec!["notes".to_owned(), "CONTENT".to_owned(), "text".to_owned()]
        );
        assert_eq!(
            read_parquet_documents(&path, None).unwrap(),
            vec!["t1".to_owned(), "t2".to_owned()]
        );
        assert_eq!(
            read_parquet_documents(&path, Some("notes")).unwrap(),
            vec!["n1".to_owned(), "n2".to_owned()]
        );
        let _ = fs::remove_file(&path);

        let content_path = temp_parquet_path("content");
        write_test_parquet_columns(
            &content_path,
            &[("document", &["d1"]), ("content", &["c1"])],
        );
        assert_eq!(
            read_parquet_documents(&content_path, None).unwrap(),
            vec!["c1".to_owned()]
        );
        let _ = fs::remove_file(&content_path);
    }

    #[test]
    fn read_parquet_documents_ambiguous_and_malformed_inputs_error() {
        let path = temp_parquet_path("ambiguous");
        write_test_parquet_columns(&path, &[("alpha", &["a1"]), ("beta", &["b1"])]);
        let err = read_parquet_documents(&path, None).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("could not auto-select"), "{message}");
        assert!(message.contains("`alpha`"), "{message}");
        assert!(message.contains("`beta`"), "{message}");
        assert!(message.contains("BITOS_AI_PARQUET_COLUMN"), "{message}");
        let _ = fs::remove_file(&path);

        let bad = temp_parquet_path("malformed");
        fs::write(&bad, b"PAR1broken").unwrap();
        assert!(read_parquet_documents(&bad, None).is_err());
        assert!(read_parquet_documents(&bad, Some("text")).is_err());
        let _ = fs::remove_file(&bad);

        let missing = temp_parquet_path("missing");
        assert!(read_parquet_documents(&missing, None).is_err());
    }

    #[test]
    fn parquet_files_in_dir_walks_recursively_sorted_and_skips_vendor_dirs() {
        let root = std::env::temp_dir().join(format!(
            "bitos_ai_test_parquet_dir_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(root.join(".git")).unwrap();
        fs::create_dir_all(root.join("nested")).unwrap();
        fs::write(root.join(".git").join("ignored.parquet"), b"x").unwrap();
        fs::write(root.join("b.parquet"), b"x").unwrap();
        fs::write(root.join("a.parquet"), b"x").unwrap();
        fs::write(root.join("notes.txt"), b"x").unwrap();
        fs::write(root.join("nested").join("c.parquet"), b"x").unwrap();

        let files = parquet_files_in_dir(&root).unwrap();
        assert_eq!(
            files,
            vec![
                root.join("a.parquet"),
                root.join("b.parquet"),
                root.join("nested").join("c.parquet"),
            ]
        );

        let _ = fs::remove_dir_all(&root);
    }

    fn write_custom_page_parquet(
        path: &Path,
        column: &str,
        num_rows: i32,
        codec: i32,
        header_uncompressed: i32,
        header_compressed: i32,
        body: &[u8],
    ) {
        let page_hdr = encode_data_page_header(header_uncompressed, header_compressed, num_rows);
        let data_page_offset = 4i64;
        let total = i64::try_from(page_hdr.len() + body.len()).unwrap();
        let columns = [EncodedColumn {
            name: column,
            data_page_offset,
            dictionary_page_offset: None,
            total_chunk_size: total,
            total_uncompressed_size: total,
            num_values: i64::from(num_rows),
            codec,
            encoding: ENCODING_PLAIN,
            optional: false,
        }];
        let meta = encode_file_metadata(&columns, i64::from(num_rows));

        let mut raw = Vec::new();
        raw.extend_from_slice(PARQUET_MAGIC);
        raw.extend_from_slice(&page_hdr);
        raw.extend_from_slice(body);
        raw.extend_from_slice(&meta);
        raw.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        raw.extend_from_slice(PARQUET_MAGIC);
        fs::write(path, raw).unwrap();
    }

    fn plain_byte_array_payload(rows: &[&str]) -> Vec<u8> {
        let mut payload = Vec::new();
        for row in rows {
            payload.extend_from_slice(&(row.len() as u32).to_le_bytes());
            payload.extend_from_slice(row.as_bytes());
        }
        payload
    }

    #[test]
    fn compressed_parquet_roundtrips_snappy_and_gzip_rows() {
        let rows = [
            "BitOS Intelligence native Rust AI infrastructure.",
            "ສະບາຍດີ ພາສາລາວ ປັນຍາປະດິດ",
            "สวัสดีครับ ปัญญาประดิษฐ์แบบกระจายศูนย์ 🚀",
            "fn main() { println!(\"hello\"); }",
        ];
        let uncompressed_path = temp_parquet_path("uncompressed_base");
        write_uncompressed_text_parquet(&uncompressed_path, "text", &rows).unwrap();
        let expected = read_parquet_documents(&uncompressed_path, None).unwrap();
        let _ = fs::remove_file(&uncompressed_path);

        for (label, compression) in [
            ("snappy", ParquetCompression::Snappy),
            ("gzip", ParquetCompression::Gzip),
        ] {
            let path = temp_parquet_path(label);
            write_text_parquet_with_compression(&path, "content", &rows, compression).unwrap();
            assert_eq!(
                ParquetStream::column_names(&path).unwrap(),
                vec!["content".to_owned()]
            );
            assert_eq!(
                read_parquet_documents(&path, Some("content")).unwrap(),
                expected
            );
            assert_eq!(read_parquet_documents(&path, None).unwrap(), expected);
            let records: Vec<TextRecord> = ParquetStream::open(&path, "content")
                .unwrap()
                .collect::<DataResult<Vec<_>>>()
                .unwrap();
            assert_eq!(records.len(), rows.len());
            assert_eq!(records[2].text, rows[2]);
            let _ = fs::remove_file(&path);
        }
    }

    #[test]
    fn corrupt_compressed_pages_return_errors_not_panics() {
        let rows = [
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
        ];
        for (label, compression) in [
            ("corrupt_snappy", ParquetCompression::Snappy),
            ("corrupt_gzip", ParquetCompression::Gzip),
        ] {
            let path = temp_parquet_path(label);
            write_text_parquet_with_compression(&path, "text", &rows, compression).unwrap();

            {
                let footer = read_parquet_footer(&path).unwrap();
                let chunk = &footer.metadata.row_groups[0][0];
                let start = usize::try_from(chunk.data_page_offset).unwrap();
                let raw = fs::read(&path).unwrap();
                let source = path.display().to_string();
                let mut reader = CompactReader::new(&raw[start..], &source);
                let _ = parse_page_header(&mut reader).unwrap();
                let payload_start = start + reader.pos;
                let mut corrupted = raw;
                corrupted[payload_start] ^= 0xFF;
                fs::write(&path, corrupted).unwrap();
            }

            let err = read_parquet_documents(&path, Some("text")).unwrap_err();
            let message = err.to_string();
            assert!(
                message.contains("Snappy") || message.contains("GZIP"),
                "{message}"
            );
            let _ = fs::remove_file(&path);
        }
    }

    #[test]
    fn compressed_page_size_mismatch_and_gzip_bomb_are_rejected() {
        // GZIP payload that expands to 1 MiB but header claims only 16 bytes.
        let bomb = vec![b'a'; 1024 * 1024];
        let compressed = compress_page("gzip-bomb", ParquetCompression::Gzip, &bomb).unwrap();
        assert!(compressed.len() < 4096);
        let compressed_len = i32::try_from(compressed.len()).unwrap();

        let path = temp_parquet_path("gzip_bomb");
        write_custom_page_parquet(
            &path,
            "text",
            1,
            CODEC_GZIP,
            16,
            compressed_len,
            &compressed,
        );
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("decompressed to"), "{message}");
        assert!(message.contains("expected 16 bytes"), "{message}");
        let _ = fs::remove_file(&path);

        // Header uncompressed size above the bounded memory limit is rejected up front.
        let path = temp_parquet_path("gzip_oversize");
        write_custom_page_parquet(
            &path,
            "text",
            1,
            CODEC_GZIP,
            i32::MAX,
            compressed_len,
            &compressed,
        );
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("exceeds maximum allowed"), "{message}");
        let _ = fs::remove_file(&path);

        // Snappy payload whose declared/expected sizes disagree is rejected.
        let payload = plain_byte_array_payload(&["hello world"]);
        let snappy =
            compress_page("snappy-mismatch", ParquetCompression::Snappy, &payload).unwrap();
        let err = decompress_page(CODEC_SNAPPY, &snappy, payload.len() + 1).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("expected"), "{message}");
        assert!(message.contains("bytes"), "{message}");

        // Truncated/empty compressed payloads produce structured errors.
        let err = decompress_page(CODEC_GZIP, &compressed[..compressed.len() / 2], bomb.len())
            .unwrap_err();
        assert!(err.to_string().contains("GZIP"), "{err}");
        let err = decompress_page(CODEC_SNAPPY, &snappy[..1], payload.len()).unwrap_err();
        assert!(err.to_string().contains("Snappy"), "{err}");
    }

    #[test]
    fn unsupported_parquet_compression_codec_is_rejected() {
        let payload = plain_byte_array_payload(&["hello"]);
        let payload_len = i32::try_from(payload.len()).unwrap();
        let path = temp_parquet_path("unsupported_codec");
        write_custom_page_parquet(
            &path,
            "text",
            1,
            /* ZSTD */ 6,
            payload_len,
            payload_len,
            &payload,
        );
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("unsupported Parquet compression codec 6"),
            "{message}"
        );
        assert!(
            message.contains("expected UNCOMPRESSED, SNAPPY, or GZIP"),
            "{message}"
        );
        let _ = fs::remove_file(&path);

        let err = decompress_page(6, &payload, payload.len()).unwrap_err();
        assert!(
            err.to_string()
                .contains("unsupported Parquet compression codec 6")
        );
    }

    fn pack_bitpacked_run(indices: &[u32], bit_width: u8) -> Vec<u8> {
        let groups = indices.len().div_ceil(8);
        let mut out = Vec::new();
        push_unsigned_varint(&mut out, (u64::try_from(groups).unwrap() << 1) | 1);
        let bw = usize::from(bit_width);
        let mut packed = vec![0u8; groups * bw];
        for (value_index, &index) in indices.iter().enumerate() {
            let base_bit = value_index * bw;
            for bit in 0..bw {
                if (index >> bit) & 1 == 1 {
                    let position = base_bit + bit;
                    packed[position / 8] |= 1 << (position % 8);
                }
            }
        }
        out.extend_from_slice(&packed);
        out
    }

    fn write_raw_parquet_chunk_optional(
        path: &Path,
        column: &str,
        num_rows: i64,
        data_page_offset: i64,
        body: &[u8],
    ) {
        let total = i64::try_from(body.len()).unwrap();
        let columns = [EncodedColumn {
            name: column,
            data_page_offset,
            dictionary_page_offset: None,
            total_chunk_size: total,
            total_uncompressed_size: total,
            num_values: num_rows,
            codec: CODEC_UNCOMPRESSED,
            encoding: ENCODING_PLAIN,
            optional: true,
        }];
        let meta = encode_file_metadata(&columns, num_rows);
        let mut raw = Vec::new();
        raw.extend_from_slice(PARQUET_MAGIC);
        raw.extend_from_slice(body);
        raw.extend_from_slice(&meta);
        raw.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        raw.extend_from_slice(PARQUET_MAGIC);
        fs::write(path, raw).unwrap();
    }

    fn write_raw_parquet_chunk(
        path: &Path,
        column: &str,
        num_rows: i64,
        codec: i32,
        data_page_offset: i64,
        dictionary_page_offset: Option<i64>,
        body: &[u8],
    ) {
        let total = i64::try_from(body.len()).unwrap();
        let columns = [EncodedColumn {
            name: column,
            data_page_offset,
            dictionary_page_offset,
            total_chunk_size: total,
            total_uncompressed_size: total,
            num_values: num_rows,
            codec,
            encoding: ENCODING_PLAIN,
            optional: false,
        }];
        let meta = encode_file_metadata(&columns, num_rows);
        let mut raw = Vec::new();
        raw.extend_from_slice(PARQUET_MAGIC);
        raw.extend_from_slice(body);
        raw.extend_from_slice(&meta);
        raw.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        raw.extend_from_slice(PARQUET_MAGIC);
        fs::write(path, raw).unwrap();
    }

    #[test]
    fn dictionary_parquet_roundtrips_duplicates_unicode_and_empty_rows() {
        let rows = [
            "alpha",
            "beta",
            "alpha",
            "สวัสดีครับ",
            "",
            "beta",
            "alpha",
            "  ",
            "ສະບາຍດີ",
            "alpha",
        ];
        let expected = vec![
            "alpha".to_owned(),
            "beta".to_owned(),
            "alpha".to_owned(),
            "สวัสดีครับ".to_owned(),
            "beta".to_owned(),
            "alpha".to_owned(),
            "ສະບາຍດີ".to_owned(),
            "alpha".to_owned(),
        ];
        let path = temp_parquet_path("dict_roundtrip");
        write_dictionary_text_parquet(&path, "text", &rows).unwrap();
        assert_eq!(
            ParquetStream::column_names(&path).unwrap(),
            vec!["text".to_owned()]
        );
        assert_eq!(
            read_parquet_documents(&path, Some("text")).unwrap(),
            expected
        );
        assert_eq!(read_parquet_documents(&path, None).unwrap(), expected);
        let records: Vec<TextRecord> = ParquetStream::open(&path, "text")
            .unwrap()
            .collect::<DataResult<Vec<_>>>()
            .unwrap();
        assert_eq!(
            records.iter().map(|r| r.text.as_str()).collect::<Vec<_>>(),
            vec![
                "alpha",
                "beta",
                "alpha",
                "สวัสดีครับ",
                "beta",
                "alpha",
                "ສະບາຍດີ",
                "alpha",
            ]
        );
        let _ = fs::remove_file(&path);

        let single_path = temp_parquet_path("dict_single");
        let single_rows = ["only value", "only value", "only value"];
        write_dictionary_text_parquet(&single_path, "content", &single_rows).unwrap();
        let single_expected = vec!["only value".to_owned(); 3];
        assert_eq!(
            read_parquet_documents(&single_path, Some("content")).unwrap(),
            single_expected
        );
        assert_eq!(
            read_parquet_documents(&single_path, None).unwrap(),
            single_expected
        );
        let _ = fs::remove_file(&single_path);
    }

    #[test]
    fn dictionary_parquet_supports_both_encodings_and_compression_codecs() {
        let rows = ["red", "green", "red", "blue", "green", "red"];
        let expected: Vec<String> = rows.iter().map(|row| (*row).to_owned()).collect();
        for (encoding_label, encoding) in [
            ("plain_dict", ParquetDictionaryEncoding::PlainDictionary),
            ("rle_dict", ParquetDictionaryEncoding::RleDictionary),
        ] {
            for (codec_label, compression) in [
                ("uncompressed", ParquetCompression::Uncompressed),
                ("snappy", ParquetCompression::Snappy),
                ("gzip", ParquetCompression::Gzip),
            ] {
                let path = temp_parquet_path(&format!("dict_{encoding_label}_{codec_label}"));
                write_dictionary_text_parquet_with_encoding(
                    &path,
                    "body",
                    &rows,
                    encoding,
                    compression,
                )
                .unwrap();
                assert_eq!(
                    read_parquet_documents(&path, Some("body")).unwrap(),
                    expected
                );
                assert_eq!(read_parquet_documents(&path, None).unwrap(), expected);
                let _ = fs::remove_file(&path);
            }
        }
    }

    #[test]
    fn rle_bitpacked_decoder_handles_rle_runs_and_bit_width_zero() {
        // One RLE run of 5 copies of value 5 at bit width 4.
        let mut payload = vec![4u8, 10];
        payload.push(5);
        assert_eq!(
            decode_rle_bitpacked_indices(&payload, 5).unwrap(),
            vec![5, 5, 5, 5, 5]
        );

        // A maliciously huge RLE run is capped to the values still needed while its
        // value bytes are still validated.
        let mut payload = vec![4u8];
        push_unsigned_varint(&mut payload, 200);
        payload.push(7);
        assert_eq!(
            decode_rle_bitpacked_indices(&payload, 3).unwrap(),
            vec![7, 7, 7]
        );

        // Bit width 0: bit-packed groups carry no bytes.
        assert_eq!(
            decode_rle_bitpacked_indices(&[0u8, 3], 5).unwrap(),
            vec![0, 0, 0, 0, 0]
        );
        // Bit width 0: RLE run carries no value bytes.
        assert_eq!(
            decode_rle_bitpacked_indices(&[0u8, 8], 4).unwrap(),
            vec![0, 0, 0, 0]
        );
    }

    #[test]
    fn rle_bitpacked_decoder_handles_bit_packed_groups_and_padding() {
        let values = vec![1u32, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3];
        let mut payload = vec![3u8];
        payload.extend_from_slice(&pack_bitpacked_run(&values, 3));
        assert_eq!(
            decode_rle_bitpacked_indices(&payload, values.len()).unwrap(),
            values
        );

        let mut padded = values;
        padded.extend_from_slice(&[0, 0, 0, 0, 0]);
        assert_eq!(decode_rle_bitpacked_indices(&payload, 16).unwrap(), padded);
    }

    #[test]
    fn rle_bitpacked_decoder_handles_mixed_runs_and_wide_bit_widths() {
        // Mixed RLE run followed by a bit-packed run.
        let mut payload = vec![3u8];
        push_unsigned_varint(&mut payload, 2 << 1);
        payload.push(4);
        payload.extend_from_slice(&pack_bitpacked_run(&[0, 1, 2, 3, 4, 5, 6, 7], 3));
        assert_eq!(
            decode_rle_bitpacked_indices(&payload, 10).unwrap(),
            vec![4, 4, 0, 1, 2, 3, 4, 5, 6, 7]
        );

        let values5: Vec<u32> = (0..13).map(|value| (value * 2) % 32).collect();
        let mut payload5 = vec![5u8];
        payload5.extend_from_slice(&pack_bitpacked_run(&values5, 5));
        assert_eq!(
            decode_rle_bitpacked_indices(&payload5, values5.len()).unwrap(),
            values5
        );

        let values9 = vec![0u32, 511, 256, 42, 300, 1, 510, 17, 200];
        let mut payload9 = vec![9u8];
        payload9.extend_from_slice(&pack_bitpacked_run(&values9, 9));
        assert_eq!(
            decode_rle_bitpacked_indices(&payload9, values9.len()).unwrap(),
            values9
        );

        let values32 = vec![u32::MAX, 0, 0x8000_0000, 0x1234_5678];
        let mut payload32 = vec![32u8];
        payload32.extend_from_slice(&pack_bitpacked_run(&values32, 32));
        assert_eq!(
            decode_rle_bitpacked_indices(&payload32, values32.len()).unwrap(),
            values32
        );

        let mut payload32_rle = vec![32u8];
        push_unsigned_varint(&mut payload32_rle, 2 << 1);
        payload32_rle.extend_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(
            decode_rle_bitpacked_indices(&payload32_rle, 2).unwrap(),
            vec![0xDEAD_BEEF, 0xDEAD_BEEF]
        );
    }

    #[test]
    fn rle_bitpacked_decoder_rejects_truncated_and_invalid_streams() {
        let err = decode_rle_bitpacked_indices(&[], 1).unwrap_err();
        assert!(err.to_string().contains("missing bit width"), "{err}");

        let err = decode_rle_bitpacked_indices(&[33], 1).unwrap_err();
        assert!(err.to_string().contains("bit width 33"), "{err}");

        let err = decode_rle_bitpacked_indices(&[4, 0x80], 1).unwrap_err();
        assert!(err.to_string().contains("truncated varint"), "{err}");

        let err = decode_rle_bitpacked_indices(
            &[
                4, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
            ],
            1,
        )
        .unwrap_err();
        assert!(err.to_string().contains("overflow"), "{err}");

        // RLE run header present but value byte missing.
        let err = decode_rle_bitpacked_indices(&[4, 10], 5).unwrap_err();
        assert!(err.to_string().contains("truncated RLE run"), "{err}");

        // Bit-packed run header claims one group (3 bytes) but only 2 bytes follow.
        let err = decode_rle_bitpacked_indices(&[3, 3, 0, 0], 1).unwrap_err();
        assert!(
            err.to_string().contains("truncated bit-packed run"),
            "{err}"
        );

        // Stream ends before all requested values are decoded.
        let err = decode_rle_bitpacked_indices(&[4, 4, 1], 3).unwrap_err();
        assert!(err.to_string().contains("truncated varint"), "{err}");
    }

    #[test]
    fn dictionary_index_out_of_range_is_rejected() {
        let dictionary = vec!["a".to_owned(), "b".to_owned()];
        assert_eq!(
            map_dictionary_indices(&[1, 0, 1], &dictionary, ENCODING_PLAIN_DICTIONARY).unwrap(),
            vec!["b".to_owned(), "a".to_owned(), "b".to_owned()]
        );

        let err =
            map_dictionary_indices(&[0, 2], &dictionary, ENCODING_RLE_DICTIONARY).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("dictionary index 2 out of range"),
            "{message}"
        );

        let err = map_dictionary_indices(&[0], &[], ENCODING_PLAIN_DICTIONARY).unwrap_err();
        assert!(err.to_string().contains("out of range"), "{err}");
    }

    #[test]
    fn dictionary_encoded_data_page_without_dictionary_page_errors() {
        let path = temp_parquet_path("dict_missing");
        let indices = [0u32, 1, 0];
        let mut data_payload = vec![1u8];
        data_payload.extend_from_slice(&pack_bitpacked_run(&indices, 1));
        let payload_len = i32::try_from(data_payload.len()).unwrap();
        let data_hdr = encode_data_page_header_with_encoding(
            payload_len,
            payload_len,
            3,
            ENCODING_RLE_DICTIONARY,
        );
        let mut body = Vec::new();
        body.extend_from_slice(&data_hdr);
        body.extend_from_slice(&data_payload);
        write_raw_parquet_chunk(&path, "text", 3, CODEC_UNCOMPRESSED, 4, None, &body);

        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("dictionary-encoded"), "{message}");
        assert!(message.contains("requires a dictionary page"), "{message}");
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn unsupported_data_page_encoding_is_rejected() {
        let path = temp_parquet_path("unsupported_page_encoding");
        let data_hdr = encode_data_page_header_with_encoding(0, 0, 1, 7);
        let mut body = Vec::new();
        body.extend_from_slice(&data_hdr);
        write_raw_parquet_chunk(&path, "text", 1, CODEC_UNCOMPRESSED, 4, None, &body);

        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("unsupported Parquet page encoding 7"),
            "{message}"
        );
        assert!(
            message.contains("expected PLAIN, PLAIN_DICTIONARY, or RLE_DICTIONARY"),
            "{message}"
        );
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn malformed_dictionary_pages_return_structured_errors() {
        // Dictionary page using a non-PLAIN encoding is rejected.
        let dict_payload = plain_byte_array_payload(&["a"]);
        let dict_len = i32::try_from(dict_payload.len()).unwrap();
        let bad_dict_hdr = encode_dictionary_page_header(dict_len, dict_len, 1, 5);
        let data_payload = vec![0u8, 3u8];
        let data_len = i32::try_from(data_payload.len()).unwrap();
        let data_hdr =
            encode_data_page_header_with_encoding(data_len, data_len, 1, ENCODING_RLE_DICTIONARY);
        let data_page_offset = i64::try_from(bad_dict_hdr.len() + dict_payload.len() + 4).unwrap();
        let mut body = Vec::new();
        body.extend_from_slice(&bad_dict_hdr);
        body.extend_from_slice(&dict_payload);
        body.extend_from_slice(&data_hdr);
        body.extend_from_slice(&data_payload);
        let path = temp_parquet_path("dict_bad_encoding");
        write_raw_parquet_chunk(
            &path,
            "text",
            1,
            CODEC_UNCOMPRESSED,
            data_page_offset,
            Some(4),
            &body,
        );
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("unsupported Parquet dictionary page encoding 5"),
            "{message}"
        );
        let _ = fs::remove_file(&path);

        // Truncated dictionary payload (num_values=2 but only one value present).
        let mut truncated_payload = Vec::new();
        truncated_payload.extend_from_slice(&1u32.to_le_bytes());
        truncated_payload.push(b'a');
        let truncated_len = i32::try_from(truncated_payload.len()).unwrap();
        let dict_hdr =
            encode_dictionary_page_header(truncated_len, truncated_len, 2, ENCODING_PLAIN);
        let mut body = Vec::new();
        body.extend_from_slice(&dict_hdr);
        body.extend_from_slice(&truncated_payload);
        let path = temp_parquet_path("dict_truncated");
        write_raw_parquet_chunk(&path, "text", 2, CODEC_UNCOMPRESSED, 4, Some(4), &body);
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("truncated PLAIN BYTE_ARRAY length"),
            "{message}"
        );
        let _ = fs::remove_file(&path);

        // Trailing bytes after the declared dictionary values are rejected.
        let mut trailing_payload = plain_byte_array_payload(&["a"]);
        trailing_payload.push(0xFF);
        let trailing_len = i32::try_from(trailing_payload.len()).unwrap();
        let dict_hdr = encode_dictionary_page_header(trailing_len, trailing_len, 1, ENCODING_PLAIN);
        let mut body = Vec::new();
        body.extend_from_slice(&dict_hdr);
        body.extend_from_slice(&trailing_payload);
        let path = temp_parquet_path("dict_trailing");
        write_raw_parquet_chunk(&path, "text", 1, CODEC_UNCOMPRESSED, 4, Some(4), &body);
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("trailing"), "{message}");
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn optional_parquet_roundtrips_nulls_unicode_order_and_empty_filtering() {
        let rows = [
            Some("first row"),
            None,
            Some("ສະບາຍດີ ພາສາລາວ"),
            Some(""),
            Some("   "),
            None,
            Some("สวัสดีครับ ปัญญาประดิษฐ์ 🚀"),
            Some("last row"),
        ];
        let expected = vec![
            "first row".to_owned(),
            "ສະບາຍດີ ພາສາລາວ".to_owned(),
            "สวัสดีครับ ปัญญาประดิษฐ์ 🚀".to_owned(),
            "last row".to_owned(),
        ];
        let path = temp_parquet_path("optional_plain");
        write_optional_text_parquet(&path, "text", &rows).unwrap();

        let footer = read_parquet_footer(&path).unwrap();
        assert_eq!(footer.metadata.schema.len(), 2);
        assert_eq!(footer.metadata.schema[0].num_children, Some(1));
        assert_eq!(
            footer.metadata.schema[1].repetition_type,
            Some(REPETITION_OPTIONAL)
        );

        assert_eq!(
            ParquetStream::column_names(&path).unwrap(),
            vec!["text".to_owned()]
        );
        assert_eq!(
            read_parquet_documents(&path, Some("text")).unwrap(),
            expected
        );
        assert_eq!(read_parquet_documents(&path, None).unwrap(), expected);
        let records: Vec<TextRecord> = ParquetStream::open(&path, "text")
            .unwrap()
            .collect::<DataResult<Vec<_>>>()
            .unwrap();
        assert_eq!(
            records.iter().map(|r| r.text.as_str()).collect::<Vec<_>>(),
            vec![
                "first row",
                "ສະບາຍດີ ພາສາລາວ",
                "สวัสดีครับ ปัญญาประดิษฐ์ 🚀",
                "last row",
            ]
        );
        let _ = fs::remove_file(&path);

        let all_none_path = temp_parquet_path("optional_all_none");
        write_optional_text_parquet(&all_none_path, "content", &[None, None, None]).unwrap();
        assert_eq!(
            read_parquet_documents(&all_none_path, Some("content")).unwrap(),
            Vec::<String>::new()
        );
        assert_eq!(
            read_parquet_documents(&all_none_path, None).unwrap(),
            Vec::<String>::new()
        );
        let _ = fs::remove_file(&all_none_path);

        let all_some_path = temp_parquet_path("optional_all_some");
        let all_some = [Some("alpha"), Some("beta"), Some("gamma")];
        write_optional_text_parquet(&all_some_path, "body", &all_some).unwrap();
        assert_eq!(
            read_parquet_documents(&all_some_path, Some("body")).unwrap(),
            vec!["alpha".to_owned(), "beta".to_owned(), "gamma".to_owned()]
        );
        assert_eq!(
            read_parquet_documents(&all_some_path, None).unwrap(),
            vec!["alpha".to_owned(), "beta".to_owned(), "gamma".to_owned()]
        );
        let _ = fs::remove_file(&all_some_path);

        let empty_path = temp_parquet_path("optional_empty");
        write_optional_text_parquet(&empty_path, "text", &[]).unwrap();
        assert_eq!(
            read_parquet_documents(&empty_path, Some("text")).unwrap(),
            Vec::<String>::new()
        );
        let _ = fs::remove_file(&empty_path);
    }

    #[test]
    fn compressed_optional_parquet_roundtrips_snappy_and_gzip() {
        let rows = [
            Some("BitOS Intelligence native Rust AI infrastructure."),
            None,
            Some("ສະບາຍດີ ພາສາລາວ ປັນຍາປະດິດ"),
            None,
            Some("สวัสดีครับ ปัญญาประดิษฐ์แบบกระจายศูนย์ 🚀"),
        ];
        let expected = vec![
            "BitOS Intelligence native Rust AI infrastructure.".to_owned(),
            "ສະບາຍດີ ພາສາລາວ ປັນຍາປະດິດ".to_owned(),
            "สวัสดีครับ ปัญญาประดิษฐ์แบบกระจายศูนย์ 🚀".to_owned(),
        ];
        for (label, compression) in [
            ("optional_snappy", ParquetCompression::Snappy),
            ("optional_gzip", ParquetCompression::Gzip),
        ] {
            let path = temp_parquet_path(label);
            write_optional_text_parquet_with_compression(&path, "text", &rows, compression)
                .unwrap();
            assert_eq!(
                read_parquet_documents(&path, Some("text")).unwrap(),
                expected
            );
            assert_eq!(read_parquet_documents(&path, None).unwrap(), expected);
            let _ = fs::remove_file(&path);
        }
    }

    #[test]
    fn optional_dictionary_parquet_roundtrips_encodings_and_compression() {
        let rows = [
            Some("alpha"),
            None,
            Some("beta"),
            Some("alpha"),
            None,
            Some("สวัสดีครับ"),
            Some("alpha"),
            None,
        ];
        let expected = vec![
            "alpha".to_owned(),
            "beta".to_owned(),
            "alpha".to_owned(),
            "สวัสดีครับ".to_owned(),
            "alpha".to_owned(),
        ];
        for encoding in [
            ParquetDictionaryEncoding::PlainDictionary,
            ParquetDictionaryEncoding::RleDictionary,
        ] {
            for compression in [
                ParquetCompression::Uncompressed,
                ParquetCompression::Snappy,
                ParquetCompression::Gzip,
            ] {
                let path = temp_parquet_path("optional_dict");
                write_optional_dictionary_text_parquet_with_encoding(
                    &path,
                    "text",
                    &rows,
                    encoding,
                    compression,
                )
                .unwrap();
                assert_eq!(
                    read_parquet_documents(&path, Some("text")).unwrap(),
                    expected
                );
                assert_eq!(read_parquet_documents(&path, None).unwrap(), expected);
                let _ = fs::remove_file(&path);
            }
        }

        let all_none_path = temp_parquet_path("optional_dict_all_none");
        write_optional_dictionary_text_parquet(&all_none_path, "text", &[None, None, None])
            .unwrap();
        assert_eq!(
            read_parquet_documents(&all_none_path, Some("text")).unwrap(),
            Vec::<String>::new()
        );
        let _ = fs::remove_file(&all_none_path);

        let all_some_path = temp_parquet_path("optional_dict_all_some");
        write_optional_dictionary_text_parquet(
            &all_some_path,
            "text",
            &[Some("same"), Some("same"), Some("other")],
        )
        .unwrap();
        assert_eq!(
            read_parquet_documents(&all_some_path, Some("text")).unwrap(),
            vec!["same".to_owned(), "same".to_owned(), "other".to_owned()]
        );
        let _ = fs::remove_file(&all_some_path);
    }

    #[test]
    fn definition_levels_decode_present_nulls_bitpacked_and_rle_runs() {
        // All present, bit-packed hybrid run.
        let hybrid = encode_bit_packed_values(&[1, 1, 1, 1, 1], 1).unwrap();
        let mut payload = u32::try_from(hybrid.len()).unwrap().to_le_bytes().to_vec();
        payload.extend_from_slice(&hybrid);
        let (levels, consumed) = decode_definition_levels(&payload, 5, 1, ENCODING_RLE).unwrap();
        assert_eq!(levels, vec![1, 1, 1, 1, 1]);
        assert_eq!(consumed, payload.len());

        // Mixed null/non-null bit-packed levels.
        let mixed = [0u32, 1, 0, 0, 1, 1, 0, 1, 1];
        let hybrid = encode_bit_packed_values(&mixed, 1).unwrap();
        let mut payload = u32::try_from(hybrid.len()).unwrap().to_le_bytes().to_vec();
        payload.extend_from_slice(&hybrid);
        let (levels, consumed) =
            decode_definition_levels(&payload, mixed.len(), 1, ENCODING_RLE).unwrap();
        assert_eq!(levels, mixed);
        assert_eq!(consumed, payload.len());

        // RLE runs: 3 ones, 2 zeros, then one bit-packed value.
        let mut level_stream = Vec::new();
        push_unsigned_varint(&mut level_stream, 3 << 1);
        level_stream.push(1);
        push_unsigned_varint(&mut level_stream, 2 << 1);
        level_stream.push(0);
        level_stream.extend_from_slice(&encode_bit_packed_values(&[1], 1).unwrap());
        let mut payload = u32::try_from(level_stream.len())
            .unwrap()
            .to_le_bytes()
            .to_vec();
        payload.extend_from_slice(&level_stream);
        let (levels, consumed) = decode_definition_levels(&payload, 6, 1, ENCODING_RLE).unwrap();
        assert_eq!(levels, vec![1, 1, 1, 0, 0, 1]);
        assert_eq!(consumed, payload.len());

        // No levels for required columns; zero-value pages need no level payload.
        assert_eq!(
            decode_definition_levels(&[], 3, 0, ENCODING_RLE).unwrap(),
            (Vec::new(), 0)
        );
        assert_eq!(
            decode_definition_levels(&[], 0, 1, ENCODING_RLE).unwrap(),
            (Vec::new(), 0)
        );
        let (levels, consumed) =
            decode_definition_levels(&[0, 0, 0, 0], 0, 1, ENCODING_RLE).unwrap();
        assert_eq!(levels, Vec::<u32>::new());
        assert_eq!(consumed, 4);
    }

    #[test]
    fn definition_levels_reject_malformed_and_unsupported_payloads() {
        let err = decode_definition_levels(&[1, 0], 2, 1, ENCODING_RLE).unwrap_err();
        assert!(
            err.to_string()
                .contains("truncated Parquet definition level length prefix"),
            "{err}"
        );

        let mut payload = 10u32.to_le_bytes().to_vec();
        payload.extend_from_slice(&[0, 0]);
        let err = decode_definition_levels(&payload, 2, 1, ENCODING_RLE).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("exceeds remaining 2 bytes"), "{message}");

        // RLE header present but value byte missing.
        let err = decode_definition_levels(&[1, 0, 0, 0, 6], 3, 1, ENCODING_RLE).unwrap_err();
        assert!(err.to_string().contains("truncated RLE run"), "{err}");

        // Declared level block has trailing bytes after the hybrid stream.
        let err = decode_definition_levels(&[3, 0, 0, 0, 3, 0, 0], 1, 1, ENCODING_RLE).unwrap_err();
        assert!(err.to_string().contains("trailing 1 bytes"), "{err}");

        // Level value exceeds max definition level.
        let err = decode_definition_levels(&[2, 0, 0, 0, 4, 3], 2, 2, ENCODING_RLE).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("definition level 3 at index 0 exceeds max definition level 2"),
            "{message}"
        );

        // Unsupported level encodings (including legacy BIT_PACKED) are rejected.
        for encoding in [ENCODING_PLAIN, ENCODING_BIT_PACKED] {
            let err = decode_definition_levels(&[0, 0, 0, 0], 1, 1, encoding).unwrap_err();
            let message = err.to_string();
            assert!(
                message.contains(&format!(
                    "unsupported Parquet definition level encoding {encoding}"
                )),
                "{message}"
            );
            assert!(message.contains("expected RLE = 3"), "{message}");
        }

        // Empty hybrid runs cannot stall decoding.
        let err = decode_rle_bitpacked_indices(&[1, 0], 1).unwrap_err();
        assert!(err.to_string().contains("zero-length RLE run"), "{err}");
        let err = decode_rle_bitpacked_indices(&[1, 1], 1).unwrap_err();
        assert!(
            err.to_string().contains("zero-group bit-packed run"),
            "{err}"
        );
    }

    #[test]
    fn schema_definition_levels_resolves_flat_columns() {
        let schema = vec![
            SchemaElement {
                physical_type: None,
                repetition_type: None,
                name: "schema".to_owned(),
                num_children: Some(3),
            },
            SchemaElement {
                physical_type: Some(PARQUET_TYPE_BYTE_ARRAY),
                repetition_type: None,
                name: "implicit_required".to_owned(),
                num_children: None,
            },
            SchemaElement {
                physical_type: Some(PARQUET_TYPE_BYTE_ARRAY),
                repetition_type: Some(REPETITION_REQUIRED),
                name: "required".to_owned(),
                num_children: None,
            },
            SchemaElement {
                physical_type: Some(PARQUET_TYPE_BYTE_ARRAY),
                repetition_type: Some(REPETITION_OPTIONAL),
                name: "optional".to_owned(),
                num_children: None,
            },
        ];
        let levels = schema_definition_levels(&schema, "test").unwrap();
        assert_eq!(levels.get("implicit_required"), Some(&0));
        assert_eq!(levels.get("required"), Some(&0));
        assert_eq!(levels.get("optional"), Some(&1));
    }

    #[test]
    fn schema_definition_levels_rejects_nested_repeated_and_invalid_schemas() {
        let repeated = vec![
            SchemaElement {
                physical_type: None,
                repetition_type: None,
                name: "schema".to_owned(),
                num_children: Some(1),
            },
            SchemaElement {
                physical_type: Some(PARQUET_TYPE_BYTE_ARRAY),
                repetition_type: Some(REPETITION_REPEATED),
                name: "tags".to_owned(),
                num_children: None,
            },
        ];
        let err = schema_definition_levels(&repeated, "test").unwrap_err();
        let message = err.to_string();
        assert!(message.contains("unsupported nested/repeated"), "{message}");
        assert!(message.contains("REPEATED"), "{message}");
        assert!(message.contains("tags"), "{message}");

        let nested_group = vec![
            SchemaElement {
                physical_type: None,
                repetition_type: None,
                name: "schema".to_owned(),
                num_children: Some(2),
            },
            SchemaElement {
                physical_type: None,
                repetition_type: Some(REPETITION_OPTIONAL),
                name: "records".to_owned(),
                num_children: Some(1),
            },
            SchemaElement {
                physical_type: Some(PARQUET_TYPE_BYTE_ARRAY),
                repetition_type: Some(REPETITION_OPTIONAL),
                name: "text".to_owned(),
                num_children: None,
            },
        ];
        let err = schema_definition_levels(&nested_group, "test").unwrap_err();
        let message = err.to_string();
        assert!(message.contains("unsupported nested/repeated"), "{message}");
        assert!(message.contains("group `records`"), "{message}");

        let mismatched_children = vec![
            SchemaElement {
                physical_type: None,
                repetition_type: None,
                name: "schema".to_owned(),
                num_children: Some(1),
            },
            SchemaElement {
                physical_type: Some(PARQUET_TYPE_BYTE_ARRAY),
                repetition_type: Some(REPETITION_OPTIONAL),
                name: "text".to_owned(),
                num_children: None,
            },
            SchemaElement {
                physical_type: Some(PARQUET_TYPE_BYTE_ARRAY),
                repetition_type: Some(REPETITION_OPTIONAL),
                name: "extra".to_owned(),
                num_children: None,
            },
        ];
        let err = schema_definition_levels(&mismatched_children, "test").unwrap_err();
        let message = err.to_string();
        assert!(message.contains("unsupported nested/repeated"), "{message}");
        assert!(message.contains("root declares 1 children"), "{message}");

        let invalid_repetition = vec![
            SchemaElement {
                physical_type: None,
                repetition_type: None,
                name: "schema".to_owned(),
                num_children: Some(1),
            },
            SchemaElement {
                physical_type: Some(PARQUET_TYPE_BYTE_ARRAY),
                repetition_type: Some(7),
                name: "text".to_owned(),
                num_children: None,
            },
        ];
        let err = schema_definition_levels(&invalid_repetition, "test").unwrap_err();
        assert!(
            err.to_string().contains("invalid repetition type 7"),
            "{err}"
        );
    }

    #[test]
    fn optional_file_rejects_unsupported_level_encoding_and_malformed_levels() {
        let path = temp_parquet_path("optional_bad_level_encoding");
        let data_payload = [0u8; 4];
        let payload_len = i32::try_from(data_payload.len()).unwrap();
        let data_hdr = encode_data_page_header_with_level_encodings(
            payload_len,
            payload_len,
            1,
            ENCODING_PLAIN,
            ENCODING_BIT_PACKED,
            ENCODING_RLE,
        );
        let mut body = Vec::new();
        body.extend_from_slice(&data_hdr);
        body.extend_from_slice(&data_payload);
        write_raw_parquet_chunk_optional(&path, "text", 1, 4, &body);
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("unsupported Parquet definition level encoding 4"),
            "{message}"
        );
        let _ = fs::remove_file(&path);

        let path = temp_parquet_path("optional_bad_level_prefix");
        let data_payload = [0xFF, 0, 0, 0];
        let payload_len = i32::try_from(data_payload.len()).unwrap();
        let data_hdr = encode_data_page_header_with_level_encodings(
            payload_len,
            payload_len,
            1,
            ENCODING_PLAIN,
            ENCODING_RLE,
            ENCODING_RLE,
        );
        let mut body = Vec::new();
        body.extend_from_slice(&data_hdr);
        body.extend_from_slice(&data_payload);
        write_raw_parquet_chunk_optional(&path, "text", 1, 4, &body);
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("definition level payload length 255 exceeds remaining 0 bytes"),
            "{message}"
        );
        let _ = fs::remove_file(&path);
    }

    fn build_v2_page(
        v2: &DataPageV2Meta,
        header_uncompressed: i32,
        header_compressed: i32,
        body: &[u8],
    ) -> Vec<u8> {
        let mut page = encode_data_page_v2_header(header_uncompressed, header_compressed, v2);
        page.extend_from_slice(body);
        page
    }

    fn parse_chunk_first_page(path: &Path) -> DataPageMeta {
        let footer = read_parquet_footer(path).unwrap();
        let chunk = &footer.metadata.row_groups[0][0];
        let start = usize::try_from(chunk.data_page_offset).unwrap();
        let raw = fs::read(path).unwrap();
        let source = path.display().to_string();
        let mut reader = CompactReader::new(&raw[start..], &source);
        parse_page_header(&mut reader).unwrap()
    }

    fn write_raw_parquet_chunk_full(
        path: &Path,
        column: &str,
        num_values: i64,
        codec: i32,
        optional: bool,
        dictionary_page_offset: Option<i64>,
        body: &[u8],
    ) {
        let data_page_offset = 4i64;
        let total = i64::try_from(body.len()).unwrap();
        let columns = [EncodedColumn {
            name: column,
            data_page_offset,
            dictionary_page_offset,
            total_chunk_size: total,
            total_uncompressed_size: total,
            num_values,
            codec,
            encoding: ENCODING_PLAIN,
            optional,
        }];
        let meta = encode_file_metadata(&columns, num_values);
        let mut raw = Vec::new();
        raw.extend_from_slice(PARQUET_MAGIC);
        raw.extend_from_slice(body);
        raw.extend_from_slice(&meta);
        raw.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        raw.extend_from_slice(PARQUET_MAGIC);
        fs::write(path, raw).unwrap();
    }

    #[test]
    fn v2_header_parser_defaults_is_compressed_when_field_absent() {
        let mut writer = CompactWriter::new();
        let mut last = 0i16;
        writer.write_field_header(1, &mut last, CT_I32);
        writer.write_i32(3);
        writer.write_field_header(2, &mut last, CT_I32);
        writer.write_i32(1);
        writer.write_field_header(3, &mut last, CT_I32);
        writer.write_i32(3);
        writer.write_field_header(4, &mut last, CT_I32);
        writer.write_i32(ENCODING_RLE_DICTIONARY);
        writer.write_field_header(5, &mut last, CT_I32);
        writer.write_i32(4);
        writer.write_field_header(6, &mut last, CT_I32);
        writer.write_i32(0);
        writer.write_stop();

        let bytes = writer.buf;
        let mut reader = CompactReader::new(&bytes, "test");
        let v2 = parse_data_page_v2_header(&mut reader).unwrap();
        assert_eq!(v2.num_values, 3);
        assert_eq!(v2.num_nulls, 1);
        assert_eq!(v2.num_rows, 3);
        assert_eq!(v2.encoding, ENCODING_RLE_DICTIONARY);
        assert_eq!(v2.definition_levels_byte_length, 4);
        assert_eq!(v2.repetition_levels_byte_length, 0);
        assert!(v2.is_compressed);
    }

    #[test]
    fn v2_required_plain_roundtrips_all_compressions_columns_and_empty() {
        let rows = [
            "BitOS Intelligence native Rust AI infrastructure.",
            "ສະບາຍດີ ພາສາລາວ ປັນຍາປະດິດ",
            "",
            "   ",
            "สวัสดีครับ ปัญญาประดิษฐ์แบบกระจายศูนย์ 🚀",
            "fn main() { println!(\"hello\"); }",
        ];
        let expected = vec![
            "BitOS Intelligence native Rust AI infrastructure.".to_owned(),
            "ສະບາຍດີ ພາສາລາວ ປັນຍາປະດິດ".to_owned(),
            "สวัสดีครับ ปัญญาประดิษฐ์แบบกระจายศูนย์ 🚀".to_owned(),
            "fn main() { println!(\"hello\"); }".to_owned(),
        ];
        for (label, compression) in [
            ("v2_req_uncompressed", ParquetCompression::Uncompressed),
            ("v2_req_snappy", ParquetCompression::Snappy),
            ("v2_req_gzip", ParquetCompression::Gzip),
        ] {
            let path = temp_parquet_path(label);
            write_text_parquet_v2(&path, "content", &rows, compression).unwrap();
            assert_eq!(
                ParquetStream::column_names(&path).unwrap(),
                vec!["content".to_owned()]
            );
            assert_eq!(
                read_parquet_documents(&path, Some("content")).unwrap(),
                expected
            );
            assert_eq!(read_parquet_documents(&path, None).unwrap(), expected);

            let page = parse_chunk_first_page(&path);
            assert_eq!(page.page_type, PAGE_TYPE_DATA_PAGE_V2);
            let v2 = page.v2.as_ref().unwrap();
            assert_eq!(v2.num_values, i32::try_from(rows.len()).unwrap());
            assert_eq!(v2.num_rows, v2.num_values);
            assert_eq!(v2.num_nulls, 0);
            assert_eq!(v2.encoding, ENCODING_PLAIN);
            assert_eq!(v2.definition_levels_byte_length, 0);
            assert_eq!(v2.repetition_levels_byte_length, 0);
            assert_eq!(
                v2.is_compressed,
                !matches!(compression, ParquetCompression::Uncompressed)
            );
            let _ = fs::remove_file(&path);
        }

        let empty_path = temp_parquet_path("v2_req_empty");
        write_text_parquet_v2(&empty_path, "text", &[], ParquetCompression::Snappy).unwrap();
        assert_eq!(
            read_parquet_documents(&empty_path, None).unwrap(),
            Vec::<String>::new()
        );
        let _ = fs::remove_file(&empty_path);

        let all_empty_path = temp_parquet_path("v2_req_all_empty");
        write_text_parquet_v2(
            &all_empty_path,
            "text",
            &["", "  ", "\t"],
            ParquetCompression::Gzip,
        )
        .unwrap();
        assert_eq!(
            read_parquet_documents(&all_empty_path, None).unwrap(),
            Vec::<String>::new()
        );
        let _ = fs::remove_file(&all_empty_path);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn v2_optional_plain_roundtrips_nulls_unicode_all_compressions() {
        let rows = [
            Some("first row"),
            None,
            Some("ສະບາຍດີ ພາສາລາວ"),
            Some(""),
            Some("   "),
            None,
            Some("สวัสดีครับ ปัญญาประดิษฐ์ 🚀"),
            Some("last row"),
        ];
        let expected = vec![
            "first row".to_owned(),
            "ສະບາຍດີ ພາສາລາວ".to_owned(),
            "สวัสดีครับ ปัญญาประดิษฐ์ 🚀".to_owned(),
            "last row".to_owned(),
        ];
        for (label, compression) in [
            ("v2_opt_uncompressed", ParquetCompression::Uncompressed),
            ("v2_opt_snappy", ParquetCompression::Snappy),
            ("v2_opt_gzip", ParquetCompression::Gzip),
        ] {
            let path = temp_parquet_path(label);
            write_optional_text_parquet_v2(&path, "text", &rows, compression).unwrap();

            let footer = read_parquet_footer(&path).unwrap();
            assert_eq!(footer.metadata.schema.len(), 2);
            assert_eq!(footer.metadata.schema[0].num_children, Some(1));
            assert_eq!(
                footer.metadata.schema[1].repetition_type,
                Some(REPETITION_OPTIONAL)
            );

            assert_eq!(
                read_parquet_documents(&path, Some("text")).unwrap(),
                expected
            );
            assert_eq!(read_parquet_documents(&path, None).unwrap(), expected);
            let records: Vec<TextRecord> = ParquetStream::open(&path, "text")
                .unwrap()
                .collect::<DataResult<Vec<_>>>()
                .unwrap();
            assert_eq!(
                records.iter().map(|r| r.text.as_str()).collect::<Vec<_>>(),
                vec![
                    "first row",
                    "ສະບາຍດີ ພາສາລາວ",
                    "สวัสดีครับ ปัญญาประดิษฐ์ 🚀",
                    "last row",
                ]
            );

            let page = parse_chunk_first_page(&path);
            assert_eq!(page.page_type, PAGE_TYPE_DATA_PAGE_V2);
            let v2 = page.v2.as_ref().unwrap();
            assert_eq!(v2.num_values, i32::try_from(rows.len()).unwrap());
            assert_eq!(v2.num_rows, v2.num_values);
            assert_eq!(v2.num_nulls, 2);
            assert_eq!(v2.encoding, ENCODING_PLAIN);
            assert!(v2.definition_levels_byte_length > 0);
            assert_eq!(v2.repetition_levels_byte_length, 0);
            assert!(page.compressed_size >= v2.definition_levels_byte_length);
            assert!(page.uncompressed_size >= v2.definition_levels_byte_length);
            assert_eq!(
                v2.is_compressed,
                !matches!(compression, ParquetCompression::Uncompressed)
            );
            let _ = fs::remove_file(&path);
        }

        for (label, compression) in [
            (
                "v2_opt_all_none_uncompressed",
                ParquetCompression::Uncompressed,
            ),
            ("v2_opt_all_none_snappy", ParquetCompression::Snappy),
            ("v2_opt_all_none_gzip", ParquetCompression::Gzip),
        ] {
            let path = temp_parquet_path(label);
            write_optional_text_parquet_v2(&path, "content", &[None, None, None], compression)
                .unwrap();
            assert_eq!(
                read_parquet_documents(&path, Some("content")).unwrap(),
                Vec::<String>::new()
            );
            assert_eq!(
                read_parquet_documents(&path, None).unwrap(),
                Vec::<String>::new()
            );
            let page = parse_chunk_first_page(&path);
            let v2 = page.v2.as_ref().unwrap();
            assert_eq!(v2.num_values, 3);
            assert_eq!(v2.num_nulls, 3);
            let _ = fs::remove_file(&path);
        }

        let all_some_path = temp_parquet_path("v2_opt_all_some");
        let all_some = [Some("alpha"), Some("beta"), Some("gamma")];
        write_optional_text_parquet_v2(
            &all_some_path,
            "body",
            &all_some,
            ParquetCompression::Snappy,
        )
        .unwrap();
        assert_eq!(
            read_parquet_documents(&all_some_path, None).unwrap(),
            vec!["alpha".to_owned(), "beta".to_owned(), "gamma".to_owned()]
        );
        let _ = fs::remove_file(&all_some_path);

        let empty_path = temp_parquet_path("v2_opt_empty");
        write_optional_text_parquet_v2(&empty_path, "text", &[], ParquetCompression::Gzip).unwrap();
        assert_eq!(
            read_parquet_documents(&empty_path, None).unwrap(),
            Vec::<String>::new()
        );
        let _ = fs::remove_file(&empty_path);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn v2_dictionary_roundtrips_encodings_and_compressions() {
        let rows = [
            "alpha",
            "beta",
            "alpha",
            "สวัสดีครับ",
            "",
            "beta",
            "alpha",
            "ສະບາຍດີ",
            "alpha",
        ];
        let expected = vec![
            "alpha".to_owned(),
            "beta".to_owned(),
            "alpha".to_owned(),
            "สวัสดีครับ".to_owned(),
            "beta".to_owned(),
            "alpha".to_owned(),
            "ສະບາຍດີ".to_owned(),
            "alpha".to_owned(),
        ];
        for encoding in [
            ParquetDictionaryEncoding::PlainDictionary,
            ParquetDictionaryEncoding::RleDictionary,
        ] {
            for compression in [
                ParquetCompression::Uncompressed,
                ParquetCompression::Snappy,
                ParquetCompression::Gzip,
            ] {
                let path = temp_parquet_path("v2_dict_required");
                write_dictionary_text_parquet_v2(&path, "body", &rows, encoding, compression)
                    .unwrap();
                assert_eq!(
                    read_parquet_documents(&path, Some("body")).unwrap(),
                    expected
                );
                assert_eq!(read_parquet_documents(&path, None).unwrap(), expected);
                let page = parse_chunk_first_page(&path);
                assert_eq!(page.page_type, PAGE_TYPE_DATA_PAGE_V2);
                let v2 = page.v2.as_ref().unwrap();
                assert_eq!(v2.encoding, encoding.id());
                assert_eq!(v2.num_values, i32::try_from(rows.len()).unwrap());
                assert_eq!(v2.num_nulls, 0);
                let _ = fs::remove_file(&path);
            }
        }

        let optional_rows = [
            Some("alpha"),
            None,
            Some("beta"),
            Some("alpha"),
            None,
            Some("สวัสดีครับ"),
            Some("alpha"),
            None,
        ];
        let optional_expected = vec![
            "alpha".to_owned(),
            "beta".to_owned(),
            "alpha".to_owned(),
            "สวัสดีครับ".to_owned(),
            "alpha".to_owned(),
        ];
        for encoding in [
            ParquetDictionaryEncoding::PlainDictionary,
            ParquetDictionaryEncoding::RleDictionary,
        ] {
            for compression in [
                ParquetCompression::Uncompressed,
                ParquetCompression::Snappy,
                ParquetCompression::Gzip,
            ] {
                let path = temp_parquet_path("v2_dict_optional");
                write_optional_dictionary_text_parquet_v2(
                    &path,
                    "text",
                    &optional_rows,
                    encoding,
                    compression,
                )
                .unwrap();
                assert_eq!(
                    read_parquet_documents(&path, Some("text")).unwrap(),
                    optional_expected
                );
                assert_eq!(
                    read_parquet_documents(&path, None).unwrap(),
                    optional_expected
                );
                let page = parse_chunk_first_page(&path);
                assert_eq!(page.page_type, PAGE_TYPE_DATA_PAGE_V2);
                let v2 = page.v2.as_ref().unwrap();
                assert_eq!(v2.encoding, encoding.id());
                assert_eq!(v2.num_values, i32::try_from(optional_rows.len()).unwrap());
                assert_eq!(v2.num_nulls, 3);
                assert!(v2.definition_levels_byte_length > 0);
                let _ = fs::remove_file(&path);
            }
        }

        for (label, compression) in [
            (
                "v2_dict_all_none_uncompressed",
                ParquetCompression::Uncompressed,
            ),
            ("v2_dict_all_none_snappy", ParquetCompression::Snappy),
            ("v2_dict_all_none_gzip", ParquetCompression::Gzip),
        ] {
            let path = temp_parquet_path(label);
            write_optional_dictionary_text_parquet_v2(
                &path,
                "text",
                &[None, None],
                ParquetDictionaryEncoding::RleDictionary,
                compression,
            )
            .unwrap();
            assert_eq!(
                read_parquet_documents(&path, Some("text")).unwrap(),
                Vec::<String>::new()
            );
            let _ = fs::remove_file(&path);
        }

        let empty_path = temp_parquet_path("v2_dict_empty");
        write_dictionary_text_parquet_v2(
            &empty_path,
            "text",
            &[],
            ParquetDictionaryEncoding::RleDictionary,
            ParquetCompression::Gzip,
        )
        .unwrap();
        assert_eq!(
            read_parquet_documents(&empty_path, None).unwrap(),
            Vec::<String>::new()
        );
        let _ = fs::remove_file(&empty_path);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn malformed_v2_pages_return_structured_errors() {
        // Nonzero repetition levels are unsupported for flat schemas.
        let path = temp_parquet_path("v2_bad_rep_levels");
        let values = plain_byte_array_payload(&["hello"]);
        let mut body = vec![0u8];
        body.extend_from_slice(&values);
        let body_len = i32::try_from(body.len()).unwrap();
        let v2 = DataPageV2Meta {
            num_values: 1,
            num_nulls: 0,
            num_rows: 1,
            encoding: ENCODING_PLAIN,
            definition_levels_byte_length: 0,
            repetition_levels_byte_length: 1,
            is_compressed: false,
        };
        let page = build_v2_page(&v2, body_len, body_len, &body);
        write_raw_parquet_chunk_full(&path, "text", 1, CODEC_UNCOMPRESSED, false, None, &page);
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("unsupported Parquet DataPageV2 repetition levels"),
            "{message}"
        );
        assert!(message.contains("repetition"), "{message}");
        let _ = fs::remove_file(&path);

        // Level bytes exceed the declared compressed page size.
        let path = temp_parquet_path("v2_levels_exceed_compressed");
        let v2 = DataPageV2Meta {
            num_values: 2,
            num_nulls: 0,
            num_rows: 2,
            encoding: ENCODING_PLAIN,
            definition_levels_byte_length: 2,
            repetition_levels_byte_length: 0,
            is_compressed: false,
        };
        let page = build_v2_page(&v2, 2, 1, &[0]);
        write_raw_parquet_chunk_full(&path, "text", 2, CODEC_UNCOMPRESSED, true, None, &page);
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("level bytes (2) exceed compressed page size (1)"),
            "{message}"
        );
        let _ = fs::remove_file(&path);

        // Uncompressed page size is smaller than the level sections.
        let path = temp_parquet_path("v2_levels_exceed_uncompressed");
        let v2 = DataPageV2Meta {
            num_values: 1,
            num_nulls: 0,
            num_rows: 1,
            encoding: ENCODING_PLAIN,
            definition_levels_byte_length: 2,
            repetition_levels_byte_length: 0,
            is_compressed: false,
        };
        let page = build_v2_page(&v2, 1, 2, &[3, 0]);
        write_raw_parquet_chunk_full(&path, "text", 1, CODEC_UNCOMPRESSED, true, None, &page);
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("uncompressed page size 1 is smaller than level bytes 2"),
            "{message}"
        );
        let _ = fs::remove_file(&path);

        // Raw values payload length disagrees with uncompressed size minus levels.
        let path = temp_parquet_path("v2_values_size_mismatch");
        let v2 = DataPageV2Meta {
            num_values: 1,
            num_nulls: 0,
            num_rows: 1,
            encoding: ENCODING_PLAIN,
            definition_levels_byte_length: 0,
            repetition_levels_byte_length: 0,
            is_compressed: false,
        };
        let page = build_v2_page(&v2, 10, 5, &[0, 0, 0, 0, 0]);
        write_raw_parquet_chunk_full(&path, "text", 1, CODEC_UNCOMPRESSED, false, None, &page);
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("values payload is 5 bytes, expected 10 bytes"),
            "{message}"
        );
        let _ = fs::remove_file(&path);

        // Compressed values whose decompressed size disagrees with header expected size.
        let path = temp_parquet_path("v2_compressed_size_mismatch");
        let values = plain_byte_array_payload(&["hello"]);
        let compressed = compress_page("test", ParquetCompression::Snappy, &values).unwrap();
        let compressed_len = i32::try_from(compressed.len()).unwrap();
        let v2 = DataPageV2Meta {
            num_values: 1,
            num_nulls: 0,
            num_rows: 1,
            encoding: ENCODING_PLAIN,
            definition_levels_byte_length: 0,
            repetition_levels_byte_length: 0,
            is_compressed: true,
        };
        let page = build_v2_page(&v2, 20, compressed_len, &compressed);
        write_raw_parquet_chunk_full(&path, "text", 1, CODEC_SNAPPY, false, None, &page);
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("Snappy"), "{message}");
        assert!(message.contains("expected 20 bytes"), "{message}");
        let _ = fs::remove_file(&path);

        // Required column must not carry definition level bytes.
        let path = temp_parquet_path("v2_required_def_levels");
        let v2 = DataPageV2Meta {
            num_values: 1,
            num_nulls: 0,
            num_rows: 1,
            encoding: ENCODING_PLAIN,
            definition_levels_byte_length: 1,
            repetition_levels_byte_length: 0,
            is_compressed: false,
        };
        let page = build_v2_page(&v2, 1, 1, &[0]);
        write_raw_parquet_chunk_full(&path, "text", 1, CODEC_UNCOMPRESSED, false, None, &page);
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("definition_levels_byte_length 1 for required column"),
            "{message}"
        );
        let _ = fs::remove_file(&path);

        // Optional column without definition levels is rejected.
        let path = temp_parquet_path("v2_optional_missing_levels");
        let v2 = DataPageV2Meta {
            num_values: 2,
            num_nulls: 0,
            num_rows: 2,
            encoding: ENCODING_PLAIN,
            definition_levels_byte_length: 0,
            repetition_levels_byte_length: 0,
            is_compressed: false,
        };
        let page = build_v2_page(&v2, 0, 0, &[]);
        write_raw_parquet_chunk_full(&path, "text", 2, CODEC_UNCOMPRESSED, true, None, &page);
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        assert!(
            err.to_string().contains("missing definition levels"),
            "{err}"
        );
        let _ = fs::remove_file(&path);

        // Truncated bit-packed definition level run.
        let path = temp_parquet_path("v2_truncated_def_bitpacked");
        let v2 = DataPageV2Meta {
            num_values: 9,
            num_nulls: 0,
            num_rows: 9,
            encoding: ENCODING_PLAIN,
            definition_levels_byte_length: 1,
            repetition_levels_byte_length: 0,
            is_compressed: false,
        };
        let page = build_v2_page(&v2, 1, 1, &[3]);
        write_raw_parquet_chunk_full(&path, "text", 9, CODEC_UNCOMPRESSED, true, None, &page);
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        assert!(
            err.to_string().contains("truncated bit-packed run"),
            "{err}"
        );
        let _ = fs::remove_file(&path);

        // Definition level stream truncated before all values are decoded.
        let path = temp_parquet_path("v2_truncated_def_varint");
        let v2 = DataPageV2Meta {
            num_values: 9,
            num_nulls: 0,
            num_rows: 9,
            encoding: ENCODING_PLAIN,
            definition_levels_byte_length: 2,
            repetition_levels_byte_length: 0,
            is_compressed: false,
        };
        let page = build_v2_page(&v2, 2, 2, &[3, 0]);
        write_raw_parquet_chunk_full(&path, "text", 9, CODEC_UNCOMPRESSED, true, None, &page);
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        assert!(err.to_string().contains("truncated varint"), "{err}");
        let _ = fs::remove_file(&path);

        // Definition level above max_definition_level (crafted RLE value 3 at width 1).
        let path = temp_parquet_path("v2_out_of_range_def");
        let v2 = DataPageV2Meta {
            num_values: 2,
            num_nulls: 0,
            num_rows: 2,
            encoding: ENCODING_PLAIN,
            definition_levels_byte_length: 2,
            repetition_levels_byte_length: 0,
            is_compressed: false,
        };
        let page = build_v2_page(&v2, 2, 2, &[4, 3]);
        write_raw_parquet_chunk_full(&path, "text", 2, CODEC_UNCOMPRESSED, true, None, &page);
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("definition level 3 at index 0 exceeds max definition level 1"),
            "{message}"
        );
        let _ = fs::remove_file(&path);

        // Trailing bytes inside the declared definition level section.
        let path = temp_parquet_path("v2_trailing_def");
        let v2 = DataPageV2Meta {
            num_values: 2,
            num_nulls: 0,
            num_rows: 2,
            encoding: ENCODING_PLAIN,
            definition_levels_byte_length: 3,
            repetition_levels_byte_length: 0,
            is_compressed: false,
        };
        let page = build_v2_page(&v2, 3, 3, &[3, 3, 0]);
        write_raw_parquet_chunk_full(&path, "text", 2, CODEC_UNCOMPRESSED, true, None, &page);
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        assert!(
            err.to_string()
                .contains("trailing 1 bytes in Parquet DataPageV2 definition levels"),
            "{err}"
        );
        let _ = fs::remove_file(&path);

        // Decoded non-null count does not match num_values - num_nulls.
        let path = temp_parquet_path("v2_null_count_mismatch");
        let v2 = DataPageV2Meta {
            num_values: 2,
            num_nulls: 1,
            num_rows: 2,
            encoding: ENCODING_PLAIN,
            definition_levels_byte_length: 2,
            repetition_levels_byte_length: 0,
            is_compressed: false,
        };
        let mut body = vec![3u8, 3];
        body.extend_from_slice(&plain_byte_array_payload(&["a", "b"]));
        let body_len = i32::try_from(body.len()).unwrap();
        let page = build_v2_page(&v2, body_len, body_len, &body);
        write_raw_parquet_chunk_full(&path, "text", 2, CODEC_UNCOMPRESSED, true, None, &page);
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("non-null count 2 does not match num_values - num_nulls (1"),
            "{message}"
        );
        let _ = fs::remove_file(&path);

        // Required page claiming nulls is rejected.
        let path = temp_parquet_path("v2_required_null_count");
        let v2 = DataPageV2Meta {
            num_values: 1,
            num_nulls: 1,
            num_rows: 1,
            encoding: ENCODING_PLAIN,
            definition_levels_byte_length: 0,
            repetition_levels_byte_length: 0,
            is_compressed: false,
        };
        let body = plain_byte_array_payload(&["a"]);
        let body_len = i32::try_from(body.len()).unwrap();
        let page = build_v2_page(&v2, body_len, body_len, &body);
        write_raw_parquet_chunk_full(&path, "text", 1, CODEC_UNCOMPRESSED, false, None, &page);
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("non-null count 1 does not match num_values - num_nulls (0"),
            "{message}"
        );
        let _ = fs::remove_file(&path);

        // Out-of-range num_nulls is rejected.
        let path = temp_parquet_path("v2_num_nulls_range");
        let v2 = DataPageV2Meta {
            num_values: 1,
            num_nulls: 2,
            num_rows: 1,
            encoding: ENCODING_PLAIN,
            definition_levels_byte_length: 0,
            repetition_levels_byte_length: 0,
            is_compressed: false,
        };
        let body = plain_byte_array_payload(&["a"]);
        let body_len = i32::try_from(body.len()).unwrap();
        let page = build_v2_page(&v2, body_len, body_len, &body);
        write_raw_parquet_chunk_full(&path, "text", 1, CODEC_UNCOMPRESSED, false, None, &page);
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        assert!(
            err.to_string()
                .contains("invalid Parquet DataPageV2 num_nulls 2 for num_values 1"),
            "{err}"
        );
        let _ = fs::remove_file(&path);

        // Unsupported V2 data page encoding.
        let path = temp_parquet_path("v2_unsupported_encoding");
        let v2 = DataPageV2Meta {
            num_values: 1,
            num_nulls: 0,
            num_rows: 1,
            encoding: 7,
            definition_levels_byte_length: 0,
            repetition_levels_byte_length: 0,
            is_compressed: false,
        };
        let page = build_v2_page(&v2, 0, 0, &[]);
        write_raw_parquet_chunk_full(&path, "text", 1, CODEC_UNCOMPRESSED, false, None, &page);
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("unsupported Parquet page encoding 7"),
            "{message}"
        );
        assert!(
            message.contains("expected PLAIN, PLAIN_DICTIONARY, or RLE_DICTIONARY"),
            "{message}"
        );
        let _ = fs::remove_file(&path);

        // Corrupted compressed values section fails decompression.
        let long_a = "a".repeat(128);
        let long_b = "b".repeat(128);
        let values = plain_byte_array_payload(&[&long_a, &long_b]);
        let uncompressed_len = i32::try_from(values.len()).unwrap();
        for (label, compression) in [
            ("v2_corrupt_snappy", ParquetCompression::Snappy),
            ("v2_corrupt_gzip", ParquetCompression::Gzip),
        ] {
            let mut compressed = compress_page(label, compression, &values).unwrap();
            compressed[0] ^= 0xFF;
            let compressed_len = i32::try_from(compressed.len()).unwrap();
            let v2 = DataPageV2Meta {
                num_values: 2,
                num_nulls: 0,
                num_rows: 2,
                encoding: ENCODING_PLAIN,
                definition_levels_byte_length: 0,
                repetition_levels_byte_length: 0,
                is_compressed: true,
            };
            let page = build_v2_page(&v2, uncompressed_len, compressed_len, &compressed);
            let path = temp_parquet_path(label);
            write_raw_parquet_chunk_full(&path, "text", 2, compression.codec(), false, None, &page);
            let err = read_parquet_documents(&path, Some("text")).unwrap_err();
            let message = err.to_string();
            assert!(
                message.contains("Snappy") || message.contains("GZIP"),
                "{message}"
            );
            let _ = fs::remove_file(&path);
        }

        // DataPageV2 PageHeader without DataPageHeaderV2 metadata is rejected.
        let path = temp_parquet_path("v2_missing_header");
        let mut header = CompactWriter::new();
        let mut last = 0i16;
        header.write_field_header(1, &mut last, CT_I32);
        header.write_i32(PAGE_TYPE_DATA_PAGE_V2);
        header.write_field_header(2, &mut last, CT_I32);
        header.write_i32(0);
        header.write_field_header(3, &mut last, CT_I32);
        header.write_i32(0);
        header.write_stop();
        write_raw_parquet_chunk_full(
            &path,
            "text",
            1,
            CODEC_UNCOMPRESSED,
            false,
            None,
            &header.buf,
        );
        let err = read_parquet_documents(&path, Some("text")).unwrap_err();
        assert!(
            err.to_string()
                .contains("missing DataPageHeaderV2 metadata"),
            "{err}"
        );
        let _ = fs::remove_file(&path);
    }
}
