//! Pure-Rust Apache Parquet (`PAR1`) streaming reader for UTF-8 text columns (T-05.2).
//!
//! Enabled via `--features parquet`. Implements the Parquet `PAR1` container format and
//! Thrift Compact Protocol metadata decoding (`FileMetaData`, `RowGroup`, `ColumnChunk`,
//! `PageHeader`) with zero heavy external dependencies, streaming `PLAIN`-encoded
//! `BYTE_ARRAY` UTF-8 text rows into unified [`TextRecord`]s.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::error::{DataError, DataResult};
use crate::ingest::TextRecord;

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
const ENCODING_PLAIN: i32 = 0;
const PAGE_TYPE_DATA_PAGE: i32 = 0;
const PAGE_TYPE_DATA_PAGE_V2: i32 = 3;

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
struct ColumnChunkMeta {
    path_in_schema: Vec<String>,
    physical_type: i32,
    codec: i32,
    num_values: i64,
    data_page_offset: i64,
    total_compressed_size: i64,
}

#[derive(Debug, Default)]
struct DataPageMeta {
    page_type: i32,
    uncompressed_size: i32,
    compressed_size: i32,
    num_values: i32,
    encoding: i32,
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

fn parse_file_metadata(r: &mut CompactReader<'_>) -> DataResult<Vec<Vec<ColumnChunkMeta>>> {
    let mut row_groups = Vec::new();
    let mut last_id = 0i16;
    while let Some((fid, ft)) = r.read_field_header(&mut last_id)? {
        match (fid, ft) {
            (4, CT_LIST) => {
                let (_, count) = r.read_list_header()?;
                for _ in 0..count {
                    row_groups.push(parse_row_group(r)?);
                }
            }
            _ => r.skip_value(ft)?,
        }
    }
    Ok(row_groups)
}

fn parse_data_page_header(r: &mut CompactReader<'_>) -> DataResult<(i32, i32)> {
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

fn parse_page_header(r: &mut CompactReader<'_>) -> DataResult<DataPageMeta> {
    let mut page = DataPageMeta::default();
    let mut last_id = 0i16;
    while let Some((fid, ft)) = r.read_field_header(&mut last_id)? {
        match (fid, ft) {
            (1, CT_I32) => page.page_type = r.read_i32()?,
            (2, CT_I32) => page.uncompressed_size = r.read_i32()?,
            (3, CT_I32) => page.compressed_size = r.read_i32()?,
            (5, CT_STRUCT) => {
                let (nv, enc) = parse_data_page_header(r)?;
                page.num_values = nv;
                page.encoding = enc;
            }
            _ => r.skip_value(ft)?,
        }
    }
    Ok(page)
}

/// Streaming reader for Apache Parquet (`PAR1`) files extracting a UTF-8 `BYTE_ARRAY` text column.
pub struct ParquetStream {
    file: File,
    source: String,
    chunks: Vec<ColumnChunkMeta>,
    chunk_idx: usize,
    buffered_rows: Vec<String>,
    row_idx: usize,
}

impl ParquetStream {
    /// Open a Parquet file and stream all non-empty UTF-8 rows from `text_column`.
    pub fn open(path: &Path, text_column: &str) -> DataResult<Self> {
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
        let row_groups = parse_file_metadata(&mut reader)?;

        let mut chunks = Vec::new();
        for rg in row_groups {
            for col in rg {
                if col.path_in_schema.last().is_some_and(|n| n == text_column) {
                    if col.physical_type != PARQUET_TYPE_BYTE_ARRAY {
                        return Err(DataError::Source {
                            source_name: source,
                            reason: format!(
                                "column `{text_column}` is not BYTE_ARRAY (type={})",
                                col.physical_type
                            ),
                        });
                    }
                    if col.codec != CODEC_UNCOMPRESSED {
                        return Err(DataError::Source {
                            source_name: source,
                            reason: format!(
                                "unsupported Parquet compression codec {} (expected UNCOMPRESSED)",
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

        Ok(Self {
            file,
            source,
            chunks,
            chunk_idx: 0,
            buffered_rows: Vec::new(),
            row_idx: 0,
        })
    }

    fn load_next_chunk(&mut self) -> DataResult<bool> {
        self.buffered_rows.clear();
        self.row_idx = 0;

        let Some(chunk) = self.chunks.get(self.chunk_idx) else {
            return Ok(false);
        };
        self.chunk_idx += 1;

        let start = chunk.data_page_offset as u64;
        let len = chunk.total_compressed_size as usize;
        self.file.seek(SeekFrom::Start(start))?;
        let mut raw = vec![0u8; len];
        self.file.read_exact(&mut raw)?;

        let mut reader = CompactReader::new(&raw, &self.source);
        let mut values_read = 0i64;
        while values_read < chunk.num_values && reader.pos < raw.len() {
            let page = parse_page_header(&mut reader)?;
            if page.page_type != PAGE_TYPE_DATA_PAGE && page.page_type != PAGE_TYPE_DATA_PAGE_V2 {
                let _ = reader.read_bytes(page.compressed_size as usize)?;
                continue;
            }
            if page.encoding != ENCODING_PLAIN {
                return Err(DataError::Source {
                    source_name: self.source.clone(),
                    reason: format!("unsupported Parquet page encoding {}", page.encoding),
                });
            }
            let payload = reader.read_bytes(page.uncompressed_size as usize)?;
            let mut offset = 0usize;
            for _ in 0..page.num_values {
                if offset + 4 > payload.len() {
                    return Err(DataError::Source {
                        source_name: self.source.clone(),
                        reason: "truncated PLAIN BYTE_ARRAY length in Parquet data page".into(),
                    });
                }
                let byte_len = u32::from_le_bytes([
                    payload[offset],
                    payload[offset + 1],
                    payload[offset + 2],
                    payload[offset + 3],
                ]) as usize;
                offset += 4;
                if offset + byte_len > payload.len() {
                    return Err(DataError::Source {
                        source_name: self.source.clone(),
                        reason: "truncated PLAIN BYTE_ARRAY payload in Parquet data page".into(),
                    });
                }
                let text =
                    std::str::from_utf8(&payload[offset..offset + byte_len]).map_err(|e| {
                        DataError::Source {
                            source_name: self.source.clone(),
                            reason: format!("invalid UTF-8 in Parquet row: {e}"),
                        }
                    })?;
                offset += byte_len;
                self.buffered_rows.push(text.to_owned());
                values_read += 1;
            }
        }

        Ok(!self.buffered_rows.is_empty())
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

// ---------------------------------------------------------------------------
// Compact Parquet Writer (spec-compliant PAR1 uncompressed UTF-8 text column)
// ---------------------------------------------------------------------------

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

fn encode_data_page_header(payload_len: i32, num_rows: i32) -> Vec<u8> {
    let mut page_hdr = CompactWriter::new();
    let mut last = 0i16;
    page_hdr.write_field_header(1, &mut last, CT_I32);
    page_hdr.write_i32(PAGE_TYPE_DATA_PAGE);
    page_hdr.write_field_header(2, &mut last, CT_I32);
    page_hdr.write_i32(payload_len);
    page_hdr.write_field_header(3, &mut last, CT_I32);
    page_hdr.write_i32(payload_len);
    page_hdr.write_field_header(5, &mut last, CT_STRUCT);
    {
        let mut d_last = 0i16;
        page_hdr.write_field_header(1, &mut d_last, CT_I32);
        page_hdr.write_i32(num_rows);
        page_hdr.write_field_header(2, &mut d_last, CT_I32);
        page_hdr.write_i32(ENCODING_PLAIN);
        page_hdr.write_field_header(3, &mut d_last, CT_I32);
        page_hdr.write_i32(ENCODING_PLAIN);
        page_hdr.write_field_header(4, &mut d_last, CT_I32);
        page_hdr.write_i32(ENCODING_PLAIN);
        page_hdr.write_stop();
    }
    page_hdr.write_stop();
    page_hdr.buf
}

fn encode_file_metadata(
    column_name: &str,
    num_rows: i64,
    data_page_offset: i64,
    total_chunk_size: i64,
) -> Vec<u8> {
    let mut meta = CompactWriter::new();
    let mut m_last = 0i16;
    meta.write_field_header(1, &mut m_last, CT_I32);
    meta.write_i32(1);
    meta.write_field_header(2, &mut m_last, CT_LIST);
    meta.write_list_header(CT_STRUCT, 2);
    {
        let mut s_last = 0i16;
        meta.write_field_header(4, &mut s_last, CT_BINARY);
        meta.write_string("schema");
        meta.write_field_header(5, &mut s_last, CT_I32);
        meta.write_i32(1);
        meta.write_stop();
    }
    {
        let mut s_last = 0i16;
        meta.write_field_header(1, &mut s_last, CT_I32);
        meta.write_i32(PARQUET_TYPE_BYTE_ARRAY);
        meta.write_field_header(4, &mut s_last, CT_BINARY);
        meta.write_string(column_name);
        meta.write_stop();
    }
    meta.write_field_header(3, &mut m_last, CT_I64);
    meta.write_i64(num_rows);
    meta.write_field_header(4, &mut m_last, CT_LIST);
    meta.write_list_header(CT_STRUCT, 1);
    {
        let mut rg_last = 0i16;
        meta.write_field_header(1, &mut rg_last, CT_LIST);
        meta.write_list_header(CT_STRUCT, 1);
        {
            let mut chunk_last = 0i16;
            meta.write_field_header(2, &mut chunk_last, CT_I64);
            meta.write_i64(data_page_offset);
            meta.write_field_header(3, &mut chunk_last, CT_STRUCT);
            {
                let mut col_meta_last = 0i16;
                meta.write_field_header(1, &mut col_meta_last, CT_I32);
                meta.write_i32(PARQUET_TYPE_BYTE_ARRAY);
                meta.write_field_header(2, &mut col_meta_last, CT_LIST);
                meta.write_list_header(CT_I32, 1);
                meta.write_i32(ENCODING_PLAIN);
                meta.write_field_header(3, &mut col_meta_last, CT_LIST);
                meta.write_list_header(CT_BINARY, 1);
                meta.write_string(column_name);
                meta.write_field_header(4, &mut col_meta_last, CT_I32);
                meta.write_i32(CODEC_UNCOMPRESSED);
                meta.write_field_header(5, &mut col_meta_last, CT_I64);
                meta.write_i64(num_rows);
                meta.write_field_header(6, &mut col_meta_last, CT_I64);
                meta.write_i64(total_chunk_size);
                meta.write_field_header(7, &mut col_meta_last, CT_I64);
                meta.write_i64(total_chunk_size);
                meta.write_field_header(9, &mut col_meta_last, CT_I64);
                meta.write_i64(data_page_offset);
                meta.write_stop();
            }
            meta.write_stop();
        }
        meta.write_field_header(2, &mut rg_last, CT_I64);
        meta.write_i64(total_chunk_size);
        meta.write_field_header(3, &mut rg_last, CT_I64);
        meta.write_i64(num_rows);
        meta.write_stop();
    }
    meta.write_stop();
    meta.buf
}

/// Write a spec-compliant uncompressed Apache Parquet (`PAR1`) file containing a single
/// `BYTE_ARRAY` UTF-8 text column (`PLAIN` encoding).
pub fn write_uncompressed_text_parquet(
    path: &Path,
    column_name: &str,
    rows: &[&str],
) -> DataResult<()> {
    let mut payload = Vec::new();
    for row in rows {
        let bytes = row.as_bytes();
        payload.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        payload.extend_from_slice(bytes);
    }

    let payload_len_i32 = i32::try_from(payload.len()).map_err(|_| DataError::Source {
        source_name: path.display().to_string(),
        reason: "Parquet page payload exceeds i32::MAX".into(),
    })?;
    let num_rows_i32 = i32::try_from(rows.len()).map_err(|_| DataError::Source {
        source_name: path.display().to_string(),
        reason: "Parquet row count exceeds i32::MAX".into(),
    })?;
    let num_rows_i64 = i64::from(num_rows_i32);

    let page_hdr = encode_data_page_header(payload_len_i32, num_rows_i32);
    let data_page_offset = 4i64;
    let total_chunk_size =
        i64::try_from(page_hdr.len() + payload.len()).map_err(|_| DataError::Source {
            source_name: path.display().to_string(),
            reason: "Parquet chunk size exceeds i64::MAX".into(),
        })?;
    let meta = encode_file_metadata(
        column_name,
        num_rows_i64,
        data_page_offset,
        total_chunk_size,
    );

    let mut file = File::create(path)?;
    file.write_all(PARQUET_MAGIC)?;
    file.write_all(&page_hdr)?;
    file.write_all(&payload)?;
    file.write_all(&meta)?;
    file.write_all(&(meta.len() as u32).to_le_bytes())?;
    file.write_all(PARQUET_MAGIC)?;
    file.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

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
}
