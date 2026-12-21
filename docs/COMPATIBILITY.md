# Compatibility Policy, Artifact Formats & Migration Matrix

BitOS Intelligence follows semantic versioning for the `bitos-ai` CLI and
backward-compatible readers for on-disk artifacts. Newer writers may add fields;
older readers fail closed when a format version is newer than they support.

## 1. Registry Schema (`$BITOS_AI_HOME/models/registry.json`)

| Schema | Status | Reader behavior | Writer behavior | Test |
| :--- | :--- | :--- | :--- | :--- |
| v1 (no `schema_version`, required fields only) | Legacy, supported | Loads with defaults for optional v2 fields (`format=""`, `source=""`, metadata `None`), then migrates in memory to v2 | Rewrites as v2 on next save | `registry::tests::v1_registry_loads_and_migrates_to_v2` |
| v2 (`schema_version: 2`) | Current | Loads entries with optional format/quantization/dims/tokenizer/timestamps/tags | Writes v2 (`REGISTRY_SCHEMA_VERSION = 2`) | `registry::tests::registry_resolves_by_id_or_hash_and_detects_tampering` |
| v3+ / unknown | Unsupported | Rejected with `ModelError::UnsupportedFormat` (fail closed, no silent data loss) | — | `registry::tests::rejects_newer_registry_schema_version` |

Model entries resolve by ID, `id@version`, or SHA-256 prefix; every load/resolve
path verifies SHA-256 against the recorded digest.

## 2. Artifact Formats

| Format | Version / tag | Status | Compatibility notes | Test |
| :--- | :--- | :--- | :--- | :--- |
| `.safetensors` dense model | Standard JSON header | Current | Little-endian F32/F16/BF16 supported; optional `__metadata__` stores `bitos.model_config` (legacy files without metadata infer config from tensor names/shapes). Unknown dtypes fail closed. | `safetensors::tests::transformer_safetensors_save_and_mmap_load_are_bit_identical`, `model_config_metadata_roundtrip_and_auto_load_preserves_logits` |
| `.btq` quantized | magic `BTQ1`, version 1 (legacy) | Read-only inspection | Parses without metadata; must be re-quantized or paired with config metadata to load for inference. | `cmd_quantize` artifact compatibility tests |
| `.btq` quantized | magic `BTQ1`, version 2, format tags `1` (Q8_0), `2` (Q4_0), `3` (Q4_K) | Legacy reader-supported | Embeds JSON metadata; payloads are not guaranteed 8-byte aligned, so loading falls back to an owned buffer. | `quantize_q8_0_writes_valid_artifact_with_expected_layout_and_accuracy` |
| `.btq` quantized | magic `BTQ1`, version 3, format tags `1` (Q8_0), `2` (Q4_0), `3` (Q4_K) | Current | Same metadata as v2; payloads are 8-byte aligned with zero padding so quantized blocks are executed directly from the `mmap` (zero-copy). Unknown tags/versions rejected. | `mapped_artifact_reads_quantized_blocks_zero_copy_and_matches_owned`, `quantize_q4_0_and_q4k_set_format_tags_and_sizes`, future-version rejection test |
| `.btla` LoRA adapter | magic `BTLA`, version 1 | Current | Encodes base model, rank/alpha, activation codec, and tensor frames; corrupted or newer-version blobs are rejected. | `lora_swarm::tests::adapter_encode_decode_roundtrips_and_merges_into_deltas` |
| `.btl` LoRA delta map / dense delta | `.safetensors` container | Current | Merge outputs (`lora merge`) are standard safetensors. | `cmd_lora` merge tests |
| `.gguf` external model | Magic `GGUF`, versions 2/3 | Supported (read) | Reads headers, metadata, and tensor descriptors; aligned F32 tensors are borrowed zero-copy from the `mmap`, with an owned fallback for unaligned or quantized blocks; architecture mapping supports Llama-family names. Unsupported future versions fail closed. | `external::tests::gguf_reader_parses_v3_header_and_tensor_descriptors`, `gguf_f32_tensor_loads_zero_copy_from_mmap`, `gguf_reader_rejects_unsupported_future_versions` |
| `.pt` LoRA adapter (external) | Torch zip | Unsupported | Rejected with a conversion hint; use `.btla` or safetensors. | `cmd_lora` tests |
| Training data shards (`.bin`) | V1/V2 pages | Current | Dictionary encoding is opt-in metadata in the shard header; readers accept both. | `bitos-ai-data` shard tests |

## 3. API & Wire Compatibility

- OpenAI-compatible endpoints stay additive: extended sampling fields are
  optional, and invalid values return `400 invalid_request_error`.
- Authentication/CORS behavior is defined in `docs/FEATURES_AND_OPTIONS.md`;
  non-admin `/v1/admin/*` requests return `403` once auth is enabled.
- `GET /health/live` is always `200`; `GET /health/ready` transitions from `503`
  while loading/unavailable to `200` when ready, and returns `503` during
  shutdown draining.

## 4. Support Bundle Compatibility

`bitos-ai doctor --bundle [PATH]` writes a gzip-compressed ustar archive with
bundle schema version `1` (`manifest.json` includes `schema_version`, tool
version, and build metadata). The bundle contains only:

- `README.txt`, `manifest.json`, `doctor.json`, `config.json`,
  `environment.json`, `models.json`

It explicitly excludes model weights, LoRA adapters, tokenizers, credentials,
and log files. Sensitive config keys and environment values (keys containing
`secret`, `password`, `token`, `api_key`, `private_key`, `credential`, `nsec`,
or values matching `nsec1...`, `Bearer ...`, `sk-...`, etc.) are replaced with
`<redacted>`. `weights_path` and `tokenizer_path` are replaced with `<omitted>`.

## 5. Migration Checklist

1. Back up `$BITOS_AI_HOME/models/registry.json`.
2. Upgrade `bitos-ai`; run `bitos-ai doctor` and `bitos-ai model verify --all`.
3. Legacy v1 registries are migrated in memory and persisted as v2 on next
   model mutation; no manual edit is required.
4. Re-run `bitos-ai quantize` for legacy v1 `.btq` artifacts if they must be
   loaded for inference.
5. For issues, attach the output of `bitos-ai doctor --bundle`.
