//! Training data ingestion, cleaning, deduplication, and mmap shard DataLoader (EPIC-05).

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod clean;
pub mod dedup;
pub mod error;
pub mod ingest;
pub mod loader;
pub mod nostr_corpus;
#[cfg(feature = "parquet")]
pub mod parquet;
pub mod shard;
pub mod transform;

pub use clean::{
    CleaningStats, Language, QualityFilterConfig, TextCleaner, detect_language,
    strip_html_and_normalize,
};
pub use dedup::{DedupStats, Deduplicator};
pub use error::{DataError, DataResult};
pub use ingest::{DEFAULT_CODE_AND_DOC_EXTENSIONS, DirStream, JsonlStream, TextRecord, TxtStream};
pub use loader::{Batch, DataLoader, DataLoaderConfig, DatasetSplit};
pub use nostr_corpus::{
    CorpusCollectStats, KIND_CONTACT_LIST, KIND_LONG_FORM_ARTICLE, KIND_SHORT_NOTE,
    KIND_ZAP_RECEIPT, NostrCorpusCollector, NostrNoteRecord, WebOfTrustGraph, WotConfig,
};
#[cfg(feature = "parquet")]
pub use parquet::{
    ParquetCompression, ParquetDictionaryEncoding, ParquetStream, parquet_files_in_dir,
    read_parquet_documents, write_dictionary_text_parquet, write_dictionary_text_parquet_v2,
    write_dictionary_text_parquet_with_compression, write_dictionary_text_parquet_with_encoding,
    write_optional_dictionary_text_parquet, write_optional_dictionary_text_parquet_v2,
    write_optional_dictionary_text_parquet_with_encoding, write_optional_text_parquet,
    write_optional_text_parquet_v2, write_optional_text_parquet_with_compression,
    write_text_parquet_v2, write_text_parquet_with_compression, write_uncompressed_text_parquet,
};
pub use shard::{MmapShard, ShardMeta, ShardWriter};
pub use transform::{
    FileFormat, FileTransformer, TransformChunk, TransformConfig, TransformOutput,
};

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

#[cfg(test)]
mod tests {
    use std::fs;

    use bitos_ai_tokenizer::ByteLevelTokenizer;

    use super::*;

    #[test]
    fn streams_txt_jsonl_and_dir_with_en_th_lao_content() {
        let dir = std::env::temp_dir().join("bitos_ai_data_ingest_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let txt_path = dir.join("sample.txt");
        fs::write(&txt_path, "Hello BitOS\n\nສະບາຍດີ ພາສາລາວ\nสวัสดีครับ\n").unwrap();

        let txt_records: Vec<TextRecord> = TxtStream::open(&txt_path)
            .unwrap()
            .collect::<DataResult<Vec<_>>>()
            .unwrap();
        assert_eq!(txt_records.len(), 3);
        assert_eq!(txt_records[1].text, "ສະບາຍດີ ພາສາລາວ");

        let jsonl_path = dir.join("sample.jsonl");
        fs::write(
            &jsonl_path,
            "{\"text\":\"Rust AI\"}\n{\"text\":\"ປັນຍາປະດິດ\"}\n",
        )
        .unwrap();
        let jsonl_records: Vec<TextRecord> = JsonlStream::open(&jsonl_path, "text")
            .unwrap()
            .collect::<DataResult<Vec<_>>>()
            .unwrap();
        assert_eq!(jsonl_records.len(), 2);
        assert_eq!(jsonl_records[1].text, "ປັນຍາປະດິດ");

        let dir_records: Vec<TextRecord> = DirStream::open(&dir, &["txt"])
            .unwrap()
            .collect::<DataResult<Vec<_>>>()
            .unwrap();
        assert_eq!(dir_records.len(), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mmap_shard_roundtrip_checksum_and_distributed_dataloader() {
        let shard_path = std::env::temp_dir().join("bitos_ai_test_shard.bin");
        let tok = ByteLevelTokenizer::new();
        let docs = [
            "BitOS Intelligence local-first Rust AI. ",
            "ສະບາຍດີ ພາສາລາວ ປັນຍາປະດິດ. ",
            "สวัสดีครับ ปัญญาประดิษฐ์. ",
        ];
        let corpus: Vec<&str> = docs.iter().copied().cycle().take(18).collect();

        let meta = ShardWriter::write_from_docs(
            &shard_path,
            "license=Apache-2.0;lang=en,th,lo",
            &tok,
            corpus,
            None,
        )
        .unwrap();
        assert!(meta.token_count > 200);

        let shard = MmapShard::open(&shard_path, true).unwrap();
        assert_eq!(shard.meta(), &meta);

        // Deterministic train/val split + distributed rank 0 vs rank 1 disjoint partitioning.
        let cfg_r0 = DataLoaderConfig {
            seq_len: 16,
            batch_size: 2,
            shuffle: true,
            seed: 1234,
            val_ratio: 0.2,
            rank: 0,
            world_size: 2,
        };
        let cfg_r1 = DataLoaderConfig { rank: 1, ..cfg_r0 };

        let mut train_r0_a = DataLoader::new(&shard, cfg_r0, DatasetSplit::Train).unwrap();
        let mut train_r0_b = DataLoader::new(&shard, cfg_r0, DatasetSplit::Train).unwrap();
        let mut train_r1 = DataLoader::new(&shard, cfg_r1, DatasetSplit::Train).unwrap();
        let val_r0 = DataLoader::new(&shard, cfg_r0, DatasetSplit::Val).unwrap();

        assert!(train_r0_a.num_batches() > 0);
        assert!(val_r0.num_windows() > 0);

        // Same seed -> identical batches.
        let b0_a = train_r0_a.next_batch().unwrap().unwrap();
        let b0_b = train_r0_b.next_batch().unwrap().unwrap();
        assert_eq!(b0_a, b0_b);
        assert_eq!(b0_a.input_ids.len(), 32);
        assert_eq!(b0_a.target_ids.len(), 32);

        // Rank 0 and Rank 1 get disjoint windows.
        let b1 = train_r1.next_batch().unwrap().unwrap();
        assert_ne!(b0_a.input_ids, b1.input_ids);

        // Corrupt a single payload byte and verify SHA-256 integrity catches it.
        drop(train_r0_a);
        drop(train_r0_b);
        drop(train_r1);
        drop(val_r0);
        drop(shard);

        let mut raw = fs::read(&shard_path).unwrap();
        let last_idx = raw.len() - 1;
        raw[last_idx] ^= 0xFF;
        fs::write(&shard_path, &raw).unwrap();

        let err = MmapShard::open(&shard_path, true).err().unwrap();
        assert!(matches!(err, DataError::ChecksumMismatch { .. }));

        let _ = fs::remove_file(&shard_path);
    }
}
