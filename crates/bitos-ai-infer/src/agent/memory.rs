//! Short-term and persistent memory for the AI agent runtime (T-11.3).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{InferError, InferResult};

/// Version tag for on-disk persistent memory files.
const MEMORY_FILE_VERSION: u32 = 1;

/// Category of a short-term agent memory entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryKind {
    /// User input message.
    UserInput,
    /// Agent plan step.
    Plan,
    /// Proposed tool call.
    ToolCall,
    /// Tool observation/result.
    ToolObservation,
    /// Assistant reply.
    AssistantReply,
    /// Free-form note.
    Note,
}

/// A single short-term memory entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShortTermEntry {
    /// Category of the entry.
    pub kind: MemoryKind,
    /// Entry text content.
    pub content: String,
    /// Creation timestamp in milliseconds.
    pub created_at_ms: u64,
}

/// Bounded FIFO buffer of recent agent events.
#[derive(Debug, Clone)]
pub struct ShortTermMemory {
    max_entries: usize,
    entries: Vec<ShortTermEntry>,
}

impl ShortTermMemory {
    /// Create a short-term memory buffer with the given capacity.
    ///
    /// Returns an error if `max_entries` is zero.
    pub fn new(max_entries: usize) -> InferResult<Self> {
        if max_entries == 0 {
            return Err(InferError::Agent(
                "short-term memory capacity must be greater than zero".into(),
            ));
        }
        Ok(Self {
            max_entries,
            entries: Vec::new(),
        })
    }

    /// Maximum number of entries retained.
    #[must_use]
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    /// Append an entry, evicting the oldest entries while over capacity (FIFO).
    pub fn push(&mut self, kind: MemoryKind, content: impl Into<String>, now_ms: u64) {
        self.entries.push(ShortTermEntry {
            kind,
            content: content.into(),
            created_at_ms: now_ms,
        });
        let excess = self.entries.len().saturating_sub(self.max_entries);
        if excess > 0 {
            self.entries.drain(..excess);
        }
    }

    /// All retained entries in chronological order.
    #[must_use]
    pub fn entries(&self) -> &[ShortTermEntry] {
        &self.entries
    }

    /// Return the last `limit` entries in chronological order.
    ///
    /// Returns an empty vector when `limit` is zero; returns all entries when
    /// `limit` exceeds the current length.
    #[must_use]
    pub fn recent(&self, limit: usize) -> Vec<&ShortTermEntry> {
        let start = self.entries.len().saturating_sub(limit);
        self.entries[start..].iter().collect()
    }

    /// Number of retained entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the buffer contains no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Remove all retained entries.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

/// A durable keyed memory record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersistentMemoryRecord {
    /// Unique record key.
    pub key: String,
    /// Record content.
    pub content: String,
    /// Optional tags associated with the record.
    pub tags: Vec<String>,
    /// Last update timestamp in milliseconds.
    pub updated_at_ms: u64,
}

/// On-disk representation of persistent memory.
#[derive(Debug, Serialize, Deserialize)]
struct PersistentMemoryFile {
    version: u32,
    records: Vec<PersistentMemoryRecord>,
}

/// Key-value store of durable agent memory records.
#[derive(Debug, Clone, Default)]
pub struct PersistentMemory {
    records: BTreeMap<String, PersistentMemoryRecord>,
}

impl PersistentMemory {
    /// Create an empty persistent memory store.
    #[must_use]
    pub fn new() -> Self {
        Self {
            records: BTreeMap::new(),
        }
    }

    /// Insert or update a record, setting `updated_at_ms` to `now_ms`.
    ///
    /// Returns an error if the trimmed key or trimmed content is empty.
    pub fn remember(
        &mut self,
        key: &str,
        content: &str,
        tags: Vec<String>,
        now_ms: u64,
    ) -> InferResult<()> {
        let key = key.trim().to_owned();
        if key.is_empty() {
            return Err(InferError::Agent(
                "persistent memory key must not be empty".into(),
            ));
        }
        if content.trim().is_empty() {
            return Err(InferError::Agent(
                "persistent memory content must not be empty".into(),
            ));
        }
        let record = PersistentMemoryRecord {
            key: key.clone(),
            content: content.to_owned(),
            tags,
            updated_at_ms: now_ms,
        };
        self.records.insert(key, record);
        Ok(())
    }

    /// Look up a record by exact key.
    #[must_use]
    pub fn recall(&self, key: &str) -> Option<&PersistentMemoryRecord> {
        self.records.get(key.trim())
    }

    /// Remove a record by key, returning `true` if it existed.
    pub fn forget(&mut self, key: &str) -> bool {
        self.records.remove(key.trim()).is_some()
    }

    /// Case-insensitive substring search over key, content, and tags.
    ///
    /// An empty query returns all records. Results are sorted by key.
    #[must_use]
    pub fn search(&self, query: &str) -> Vec<&PersistentMemoryRecord> {
        let query = query.to_lowercase();
        self.records
            .values()
            .filter(|record| {
                query.is_empty()
                    || record.key.to_lowercase().contains(&query)
                    || record.content.to_lowercase().contains(&query)
                    || record
                        .tags
                        .iter()
                        .any(|tag| tag.to_lowercase().contains(&query))
            })
            .collect()
    }

    /// All records sorted by key.
    #[must_use]
    pub fn records(&self) -> Vec<&PersistentMemoryRecord> {
        self.records.values().collect()
    }

    /// Number of stored records.
    #[must_use]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Whether the store contains no records.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Serialize records deterministically (sorted by key) to JSON.
    pub fn to_json(&self) -> InferResult<String> {
        let file = PersistentMemoryFile {
            version: MEMORY_FILE_VERSION,
            records: self.records.values().cloned().collect(),
        };
        serde_json::to_string(&file).map_err(|error| {
            InferError::Agent(format!("failed to serialize persistent memory: {error}"))
        })
    }

    /// Parse and validate persistent memory from JSON.
    ///
    /// Returns an error on malformed JSON, unsupported versions, or duplicate keys.
    pub fn from_json(raw: &str) -> InferResult<Self> {
        let file: PersistentMemoryFile = serde_json::from_str(raw).map_err(|error| {
            InferError::Agent(format!("failed to parse persistent memory: {error}"))
        })?;
        if file.version != MEMORY_FILE_VERSION {
            return Err(InferError::Agent(format!(
                "unsupported persistent memory version {}: expected {}",
                file.version, MEMORY_FILE_VERSION
            )));
        }
        let mut records = BTreeMap::new();
        for record in file.records {
            let key = record.key.clone();
            if records.insert(key.clone(), record).is_some() {
                return Err(InferError::Agent(format!(
                    "duplicate persistent memory key '{key}'"
                )));
            }
        }
        Ok(Self { records })
    }

    /// Load persistent memory from `path`.
    ///
    /// Returns an empty store when the file does not exist. Other I/O and
    /// JSON validation errors are returned to the caller.
    pub fn load(path: &Path) -> InferResult<Self> {
        match std::fs::read_to_string(path) {
            Ok(raw) => Self::from_json(&raw),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Self::new()),
            Err(error) => Err(InferError::Agent(format!(
                "failed to read persistent memory '{}': {error}",
                path.display()
            ))),
        }
    }

    /// Atomically save persistent memory to `path` as JSON.
    ///
    /// Creates missing parent directories, writes to a temporary file in the
    /// same directory, and renames it over the destination.
    pub fn save(&self, path: &Path) -> InferResult<()> {
        let json = self.to_json()?;
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent).map_err(|error| {
                InferError::Agent(format!(
                    "failed to create persistent memory directory '{}': {error}",
                    parent.display()
                ))
            })?;
        }
        let file_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| {
                InferError::Agent(format!(
                    "invalid persistent memory path '{}'",
                    path.display()
                ))
            })?;
        let tmp_path = path.with_file_name(format!("{file_name}.tmp-{}", std::process::id()));
        std::fs::write(&tmp_path, json).map_err(|error| {
            InferError::Agent(format!(
                "failed to write temporary persistent memory '{}': {error}",
                tmp_path.display()
            ))
        })?;
        if let Err(error) = std::fs::rename(&tmp_path, path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(InferError::Agent(format!(
                "failed to persist memory to '{}': {error}",
                path.display()
            )));
        }
        Ok(())
    }
}

/// Combined short-term and persistent agent memory with optional autosave.
#[derive(Debug, Clone)]
pub struct AgentMemory {
    /// Recent bounded event buffer.
    pub short_term: ShortTermMemory,
    /// Durable key-value records.
    pub persistent: PersistentMemory,
    persist_path: Option<PathBuf>,
}

impl AgentMemory {
    /// Create agent memory with the given short-term capacity and optional
    /// persistent JSON file.
    ///
    /// When `persist_path` is provided and the file exists it is loaded;
    /// a missing file starts with empty persistent memory. The path is retained
    /// for autosaving later mutations.
    pub fn new(short_term_capacity: usize, persist_path: Option<PathBuf>) -> InferResult<Self> {
        let short_term = ShortTermMemory::new(short_term_capacity)?;
        let persistent = match &persist_path {
            Some(path) => PersistentMemory::load(path)?,
            None => PersistentMemory::new(),
        };
        Ok(Self {
            short_term,
            persistent,
            persist_path,
        })
    }

    /// Create in-memory-only agent memory without a persistence path.
    pub fn in_memory(short_term_capacity: usize) -> InferResult<Self> {
        Self::new(short_term_capacity, None)
    }

    /// Persistent JSON file path, if configured.
    #[must_use]
    pub fn persist_path(&self) -> Option<&Path> {
        self.persist_path.as_deref()
    }

    /// Record a short-term event.
    pub fn record_short_term(&mut self, kind: MemoryKind, content: impl Into<String>, now_ms: u64) {
        self.short_term.push(kind, content, now_ms);
    }

    /// Upsert a persistent record and autosave when a path is configured.
    pub fn remember(
        &mut self,
        key: &str,
        content: &str,
        tags: Vec<String>,
        now_ms: u64,
    ) -> InferResult<()> {
        self.persistent.remember(key, content, tags, now_ms)?;
        self.autosave()
    }

    /// Look up a persistent record by exact key.
    #[must_use]
    pub fn recall(&self, key: &str) -> Option<&PersistentMemoryRecord> {
        self.persistent.recall(key)
    }

    /// Search persistent records case-insensitively.
    #[must_use]
    pub fn search(&self, query: &str) -> Vec<&PersistentMemoryRecord> {
        self.persistent.search(query)
    }

    /// Forget a persistent record, autosaving if it existed and a path is configured.
    pub fn forget(&mut self, key: &str) -> InferResult<bool> {
        let existed = self.persistent.forget(key);
        if existed {
            self.autosave()?;
        }
        Ok(existed)
    }

    /// Save persistent memory to the configured path, or no-op when unconfigured.
    pub fn save(&self) -> InferResult<()> {
        self.autosave()
    }

    /// Render persistent memory for system prompt injection.
    ///
    /// Selects up to `max_records` records ordered by `updated_at_ms` descending
    /// with ties broken by key ascending. Each line is formatted as
    /// `- {key}: {content}` followed by ` [tags: a, b]` when tags are present.
    #[must_use]
    pub fn render_context(&self, max_records: usize) -> String {
        if max_records == 0 {
            return String::new();
        }
        let mut records = self.persistent.records();
        records.sort_by(|a, b| {
            b.updated_at_ms
                .cmp(&a.updated_at_ms)
                .then_with(|| a.key.cmp(&b.key))
        });
        records.truncate(max_records);
        records
            .into_iter()
            .map(|record| {
                let mut line = format!("- {}: {}", record.key, record.content);
                if !record.tags.is_empty() {
                    line.push_str(" [tags: ");
                    line.push_str(&record.tags.join(", "));
                    line.push(']');
                }
                line
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn autosave(&self) -> InferResult<()> {
        self.persist_path
            .as_deref()
            .map_or(Ok(()), |path| self.persistent.save(path))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        std::env::temp_dir().join(format!(
            "bitos-ai-agent-memory-{label}-{}-{nanos}",
            std::process::id()
        ))
    }

    #[test]
    fn short_term_memory_validates_capacity_and_evicts_fifo() {
        assert!(ShortTermMemory::new(0).is_err());

        let mut memory = ShortTermMemory::new(3).unwrap();
        assert_eq!(memory.max_entries(), 3);
        assert!(memory.is_empty());
        assert_eq!(memory.len(), 0);

        memory.push(MemoryKind::UserInput, "hello", 10);
        memory.push(MemoryKind::Plan, String::from("plan"), 20);
        assert_eq!(memory.len(), 2);
        assert_eq!(
            memory.entries()[0],
            ShortTermEntry {
                kind: MemoryKind::UserInput,
                content: "hello".into(),
                created_at_ms: 10,
            }
        );
        assert_eq!(memory.entries()[1].kind, MemoryKind::Plan);
        assert_eq!(memory.entries()[1].content, "plan");

        memory.push(MemoryKind::Note, "note", 30);
        memory.push(MemoryKind::AssistantReply, "reply", 40);
        assert_eq!(memory.len(), 3);
        let contents: Vec<&str> = memory
            .entries()
            .iter()
            .map(|entry| entry.content.as_str())
            .collect();
        assert_eq!(contents, vec!["plan", "note", "reply"]);

        let recent: Vec<&str> = memory
            .recent(2)
            .into_iter()
            .map(|entry| entry.content.as_str())
            .collect();
        assert_eq!(recent, vec!["note", "reply"]);
        assert_eq!(memory.recent(0), Vec::<&ShortTermEntry>::new());
        assert_eq!(memory.recent(10).len(), 3);

        memory.clear();
        assert!(memory.is_empty());
        assert_eq!(memory.len(), 0);
    }

    #[test]
    fn persistent_memory_upserts_recalls_and_forgets() {
        let mut memory = PersistentMemory::new();
        assert!(memory.is_empty());
        assert_eq!(memory.len(), 0);
        assert!(memory.recall("missing").is_none());

        memory
            .remember(" project ", "BitOS", vec!["ai".into(), "rust".into()], 100)
            .unwrap();
        assert_eq!(memory.len(), 1);
        let record = memory.recall("project").unwrap();
        assert_eq!(record.key, "project");
        assert_eq!(record.content, "BitOS");
        assert_eq!(record.tags, vec!["ai", "rust"]);
        assert_eq!(record.updated_at_ms, 100);

        memory
            .remember("project", "BitOS v2", vec!["ai".into()], 250)
            .unwrap();
        let record = memory.recall("project").unwrap();
        assert_eq!(record.content, "BitOS v2");
        assert_eq!(record.tags, vec!["ai"]);
        assert_eq!(record.updated_at_ms, 250);
        assert_eq!(memory.len(), 1);

        assert!(memory.remember("   ", "value", vec![], 1).is_err());
        assert!(memory.remember("key", "   ", vec![], 1).is_err());
        assert!(!memory.forget("missing"));
        assert!(memory.forget("project"));
        assert!(memory.is_empty());
    }

    #[test]
    fn persistent_memory_searches_case_insensitively_and_sorts_by_key() {
        let mut memory = PersistentMemory::new();
        memory
            .remember("gamma", "Third item", vec!["AlphaTag".into()], 3)
            .unwrap();
        memory
            .remember("alpha", "First Note", vec!["project".into()], 1)
            .unwrap();
        memory
            .remember("beta", "second note", vec!["misc".into()], 2)
            .unwrap();

        let keys = |records: Vec<&PersistentMemoryRecord>| -> Vec<String> {
            records.into_iter().map(|r| r.key.clone()).collect()
        };

        assert_eq!(keys(memory.search("")), vec!["alpha", "beta", "gamma"]);
        assert_eq!(keys(memory.search("NOTE")), vec!["alpha", "beta"]);
        assert_eq!(keys(memory.search("alphatag")), vec!["gamma"]);
        assert_eq!(keys(memory.search("BET")), vec!["beta"]);
        assert_eq!(keys(memory.search("project")), vec!["alpha"]);
        assert_eq!(
            memory.search("does-not-exist"),
            Vec::<&PersistentMemoryRecord>::new()
        );
        assert_eq!(keys(memory.records()), vec!["alpha", "beta", "gamma"]);
    }

    #[test]
    fn persistent_memory_json_roundtrip_and_validation() {
        let mut memory = PersistentMemory::new();
        memory
            .remember("zeta", "last", vec!["z".into()], 20)
            .unwrap();
        memory.remember("alpha", "first", vec![], 10).unwrap();

        let json = memory.to_json().unwrap();
        assert!(json.contains("\"version\":1"));
        assert_eq!(json, memory.to_json().unwrap());
        let alpha_pos = json.find("alpha").unwrap();
        let zeta_pos = json.find("zeta").unwrap();
        assert!(alpha_pos < zeta_pos);

        let restored = PersistentMemory::from_json(&json).unwrap();
        assert_eq!(restored.len(), 2);
        assert_eq!(restored.recall("alpha").unwrap().content, "first");
        assert_eq!(restored.recall("zeta").unwrap().tags, vec!["z"]);
        assert_eq!(restored.recall("zeta").unwrap().updated_at_ms, 20);

        assert!(PersistentMemory::from_json("{not valid json").is_err());
        assert!(PersistentMemory::from_json(r#"{"version":2,"records":[]}"#).is_err());
        assert!(PersistentMemory::from_json(r#"{"records":[]}"#).is_err());

        let duplicate = r#"{
            "version": 1,
            "records": [
                {"key":"dup","content":"one","tags":[],"updated_at_ms":1},
                {"key":"dup","content":"two","tags":[],"updated_at_ms":2}
            ]
        }"#;
        assert!(PersistentMemory::from_json(duplicate).is_err());
    }

    #[test]
    fn persistent_memory_save_load_and_overwrite() {
        let root = unique_temp_dir("persist");
        let path = root.join("nested").join("dir").join("memory.json");

        let missing = PersistentMemory::load(&path).unwrap();
        assert!(missing.is_empty());

        let mut memory = PersistentMemory::new();
        memory
            .remember("one", "first value", vec!["t".into()], 5)
            .unwrap();
        memory.save(&path).unwrap();
        assert!(path.exists());

        let loaded = PersistentMemory::load(&path).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded.recall("one").unwrap().content, "first value");
        assert_eq!(loaded.recall("one").unwrap().updated_at_ms, 5);

        memory.remember("one", "overwritten", vec![], 9).unwrap();
        memory.remember("two", "second", vec![], 10).unwrap();
        memory.save(&path).unwrap();

        let reloaded = PersistentMemory::load(&path).unwrap();
        assert_eq!(reloaded.len(), 2);
        assert_eq!(reloaded.recall("one").unwrap().content, "overwritten");
        assert_eq!(reloaded.recall("two").unwrap().content, "second");

        let parent = path.parent().unwrap();
        let leftovers: Vec<String> = fs::read_dir(parent)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(".tmp-"))
            .collect();
        assert_eq!(leftovers, Vec::<String>::new());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn agent_memory_persists_and_autosaves() {
        let root = unique_temp_dir("agent");
        let path = root.join("agent-memory.json");

        let mut memory = AgentMemory::new(2, Some(path.clone())).unwrap();
        assert_eq!(memory.persist_path(), Some(path.as_path()));
        assert!(memory.persistent.is_empty());
        assert!(memory.short_term.is_empty());

        memory.record_short_term(MemoryKind::UserInput, "hello", 1);
        memory.record_short_term(MemoryKind::Plan, "plan", 2);
        memory.record_short_term(MemoryKind::ToolCall, "call", 3);
        assert_eq!(memory.short_term.len(), 2);
        assert_eq!(memory.short_term.entries()[0].kind, MemoryKind::Plan);

        memory
            .remember("goal", "ship T-11.3", vec!["task".into()], 100)
            .unwrap();
        assert!(path.exists());

        let reloaded = AgentMemory::new(2, Some(path.clone())).unwrap();
        assert_eq!(reloaded.recall("goal").unwrap().content, "ship T-11.3");
        assert_eq!(reloaded.search("ship").len(), 1);
        assert!(reloaded.persist_path().is_some());

        assert!(memory.forget("goal").unwrap());
        let reloaded = AgentMemory::new(2, Some(path.clone())).unwrap();
        assert!(reloaded.recall("goal").is_none());
        assert!(!memory.forget("goal").unwrap());

        memory.save().unwrap();
        assert!(AgentMemory::new(0, Some(path.clone())).is_err());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn agent_memory_in_memory_noop_save_and_invalid_existing_file() {
        let mut memory = AgentMemory::in_memory(4).unwrap();
        assert!(memory.persist_path().is_none());
        memory.record_short_term(MemoryKind::Note, "scratch", 7);
        memory.remember("temp", "value", vec![], 8).unwrap();
        assert!(memory.save().is_ok());
        assert_eq!(memory.recall("temp").unwrap().content, "value");
        assert!(memory.forget("temp").unwrap());
        assert!(memory.persistent.is_empty());

        let root = unique_temp_dir("invalid");
        fs::create_dir_all(&root).unwrap();
        let path = root.join("broken.json");
        fs::write(&path, "{broken").unwrap();
        assert!(AgentMemory::new(1, Some(path)).is_err());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn agent_memory_render_context_orders_caps_and_formats() {
        let mut memory = AgentMemory::in_memory(4).unwrap();
        assert_eq!(memory.render_context(5), "");
        assert_eq!(memory.render_context(0), "");

        memory.remember("b", "second", vec![], 100).unwrap();
        memory
            .remember("a", "first", vec!["x".into(), "y".into()], 100)
            .unwrap();
        memory.remember("c", "latest", vec![], 200).unwrap();

        assert_eq!(
            memory.render_context(10),
            "- c: latest\n- a: first [tags: x, y]\n- b: second"
        );
        assert_eq!(
            memory.render_context(2),
            "- c: latest\n- a: first [tags: x, y]"
        );
        assert_eq!(memory.render_context(0), "");
        assert_eq!(memory.render_context(1), "- c: latest");

        memory
            .remember("b", "second updated", vec!["now".into()], 300)
            .unwrap();
        assert_eq!(
            memory.render_context(2),
            "- b: second updated [tags: now]\n- c: latest"
        );
    }
}
