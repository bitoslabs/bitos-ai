# Datasets Directory

Raw datasets and pre-tokenized binary shards (`*.bin`, `*.parquet`, `*.jsonl`) are gitignored and must not be committed to the repository.

Per **ADR-006**, every dataset must record:
- Source provenance and collection date
- License and usage restrictions
- Filtering/deduplication pipeline version and SHA-256 shard hashes
