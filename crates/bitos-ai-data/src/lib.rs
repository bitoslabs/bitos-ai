//! Training data ingestion, cleaning, deduplication, and mmap shard DataLoader (EPIC-05).

/// Source of raw text corpora for pre-training or SFT.
#[derive(Debug, Clone)]
pub enum DataSource {
    JsonlFile(String),
    PlainTextDir(String),
    NostrRelayFeed { relay_url: String, wot_enabled: bool },
}
