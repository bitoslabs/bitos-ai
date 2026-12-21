//! Constant-memory streaming ingestion connectors for `.txt`, `.jsonl`, Markdown,
//! and code repositories (T-05.1).

use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use crate::error::{DataError, DataResult};

/// A single streamed raw text document with source provenance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextRecord {
    pub text: String,
    pub source: String,
}

/// Constant-memory line-streaming reader for `.txt` files.
pub struct TxtStream {
    reader: BufReader<File>,
    source: String,
    buf: String,
}

impl TxtStream {
    /// Open a `.txt` file for constant-memory streaming.
    pub fn open(path: &Path) -> DataResult<Self> {
        let file = File::open(path)?;
        Ok(Self {
            reader: BufReader::new(file),
            source: path.display().to_string(),
            buf: String::new(),
        })
    }
}

impl Iterator for TxtStream {
    type Item = DataResult<TextRecord>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            self.buf.clear();
            match self.reader.read_line(&mut self.buf) {
                Ok(0) => return None,
                Ok(_) => {
                    let trimmed = self.buf.trim();
                    if !trimmed.is_empty() {
                        return Some(Ok(TextRecord {
                            text: trimmed.to_owned(),
                            source: self.source.clone(),
                        }));
                    }
                }
                Err(err) => return Some(Err(DataError::Io(err))),
            }
        }
    }
}

/// Constant-memory streaming reader for `.jsonl` files extracting a named UTF-8 text field.
pub struct JsonlStream {
    reader: BufReader<File>,
    source: String,
    text_field: String,
    buf: String,
    line_num: usize,
}

impl JsonlStream {
    /// Open a `.jsonl` file and extract `text_field` (typically `"text"` or `"content"`) per line.
    pub fn open(path: &Path, text_field: impl Into<String>) -> DataResult<Self> {
        let file = File::open(path)?;
        Ok(Self {
            reader: BufReader::new(file),
            source: path.display().to_string(),
            text_field: text_field.into(),
            buf: String::new(),
            line_num: 0,
        })
    }
}

impl Iterator for JsonlStream {
    type Item = DataResult<TextRecord>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            self.buf.clear();
            match self.reader.read_line(&mut self.buf) {
                Ok(0) => return None,
                Ok(_) => {
                    self.line_num += 1;
                    let trimmed = self.buf.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let val: serde_json::Value = match serde_json::from_str(trimmed) {
                        Ok(v) => v,
                        Err(err) => {
                            return Some(Err(DataError::Source {
                                source_name: self.source.clone(),
                                reason: format!("invalid JSON at line {}: {err}", self.line_num),
                            }));
                        }
                    };
                    let Some(text) = val
                        .get(&self.text_field)
                        .and_then(serde_json::Value::as_str)
                    else {
                        return Some(Err(DataError::Source {
                            source_name: self.source.clone(),
                            reason: format!(
                                "missing string field `{}` at line {}",
                                self.text_field, self.line_num
                            ),
                        }));
                    };
                    return Some(Ok(TextRecord {
                        text: text.to_owned(),
                        source: self.source.clone(),
                    }));
                }
                Err(err) => return Some(Err(DataError::Io(err))),
            }
        }
    }
}

/// Default source-file extensions for Markdown & code repository ingestion.
pub const DEFAULT_CODE_AND_DOC_EXTENSIONS: &[&str] =
    &["txt", "md", "rs", "py", "ts", "js", "toml", "json"];

pub(crate) const SKIPPED_DIRS: &[&str] = &[".git", "target", "node_modules", ".venv"];

/// Streaming directory walker for Markdown, plain text, and code repositories.
///
/// Traverses lazily with a path stack, holding only one file's contents in memory at a time.
pub struct DirStream {
    pending_dirs: Vec<PathBuf>,
    pending_files: Vec<PathBuf>,
    extensions: Vec<String>,
}

impl DirStream {
    /// Create a lazy directory stream filtering by lowercase file extensions (without leading `.`).
    pub fn open(root: &Path, extensions: &[&str]) -> DataResult<Self> {
        if !root.is_dir() {
            return Err(DataError::Source {
                source_name: root.display().to_string(),
                reason: "path is not a directory".into(),
            });
        }
        Ok(Self {
            pending_dirs: vec![root.to_path_buf()],
            pending_files: Vec::new(),
            extensions: extensions.iter().map(|e| e.to_ascii_lowercase()).collect(),
        })
    }

    fn matches_ext(&self, path: &Path) -> bool {
        if self.extensions.is_empty() {
            return true;
        }
        path.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| {
                self.extensions
                    .iter()
                    .any(|allowed| allowed == &ext.to_ascii_lowercase())
            })
    }

    fn refill_files(&mut self) -> DataResult<()> {
        while self.pending_files.is_empty() {
            let Some(dir) = self.pending_dirs.pop() else {
                break;
            };
            let mut entries: Vec<(PathBuf, fs::FileType)> = fs::read_dir(&dir)?
                .filter_map(Result::ok)
                .filter_map(|entry| {
                    let file_type = entry.file_type().ok()?;
                    Some((entry.path(), file_type))
                })
                .collect();
            // Deterministic traversal order across OS filesystems.
            entries.sort_by(|a, b| a.0.cmp(&b.0));

            for (path, file_type) in entries {
                // Never follow directory symlinks (prevents cycles/escaping the root).
                if file_type.is_dir() {
                    let skip = path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|name| SKIPPED_DIRS.contains(&name));
                    if !skip {
                        self.pending_dirs.push(path);
                    }
                } else if file_type.is_file() && self.matches_ext(&path) {
                    self.pending_files.push(path);
                }
            }
            self.pending_files.reverse();
        }
        Ok(())
    }
}

impl Iterator for DirStream {
    type Item = DataResult<TextRecord>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Err(err) = self.refill_files() {
            return Some(Err(err));
        }
        let path = self.pending_files.pop()?;
        match fs::read_to_string(&path) {
            Ok(text) => Some(Ok(TextRecord {
                text,
                source: path.display().to_string(),
            })),
            Err(err) => Some(Err(DataError::Io(err))),
        }
    }
}
