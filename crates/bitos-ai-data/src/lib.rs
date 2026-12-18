//! Training data ingestion, cleaning, deduplication, and mmap shard DataLoader (EPIC-05).

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod error;

pub use error::{DataError, DataResult};

/// Source of raw text corpora for pre-training or SFT.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DataSource {
    JsonlFile(String),
    PlainTextDir(String),
    NostrRelayFeed {
        relay_url: String,
        wot_enabled: bool,
    },
}
