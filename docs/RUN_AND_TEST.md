# Run, Test & Chat Guide — BitOS Intelligence (`bitos-ai`)

Complete local workflow reference: verification tests, training-data pipeline,
training, evaluation, quantization, and CLI chat modes. Every command can be run
manually or through the root `Makefile` (`make help`).

---

## 1. Prerequisites

- Rust stable toolchain (`rustc`, `cargo`, `rustfmt`, `clippy`)
- Run all commands from the repository root (`bitos-ai/`)
- Optional features (Parquet, Metal, QUIC P2P, payments) are opt-in at build time

Build the CLI once:

```bash
cargo build -p bitos-ai-cli
# or
make build
```

Binary path: `target/debug/bitos-ai`

### 1.1 Apple Silicon (M1/M2/M3/M4) fast path

- `.cargo/config.toml` sets `target-cpu=native` for `aarch64-apple-darwin`.
- `[profile.release]` enables `lto = "thin"` and `codegen-units = 1`.
- The CPU matmul kernel uses NEON + `rayon` across all cores (plus AVX2+FMA on x86_64).

```bash
make build-release
make bench-m1 SHARD=data/shards/lao_train_32k.bin TOKENIZER=data/tokenizer_lao.json
# or run training directly:
time target/release/bitos-ai --config configs/mac-m1.toml train \
  --stage pretrain --preset nano \
  --data data/shards/lao_train_32k.bin \
  --tokenizer data/tokenizer_lao.json \
  --max-steps 20 --batch-size 8 --grad-accum-steps 1 --lr 3e-4 \
  --eval-every-steps 0 --output /tmp/nano-m1.safetensors
```

Notes:

- Always train with `target/release/bitos-ai`; debug builds are ~15–20× slower.
- `--eval-every-steps 0` skips validation. With any non-zero value, the final training
  step evaluates the entire validation split (for a 139k-token corpus, 1,452 forward
  passes at `seq_len=32`), which dominates short runs.
- Prefer `.bin` shards from `data prepare` over raw `.txt` input to avoid re-tokenizing
  the corpus on every run.
- `configs/mac-m1.toml` sets CPU backend, auto threads, `batch_size=8`, and
  `eval_every_steps=0`; override any value with CLI flags or `BITOS_AI_*` env vars.
- Use `RELEASE=1` with Make targets to run them with the release binary, e.g.
  `make train RELEASE=1 CONFIG=configs/mac-m1.toml SHARD=... TOKENIZER=... MAX_STEPS=100`.

### 1.2 Easy runner & external HDD (`MTS-HHD`)

For quick runs and to keep large build/output data on the external drive, use
`scripts/run.sh` (or the `make hello` / `make build-ext` shortcuts):

```bash
./scripts/run.sh build            # release build into /Volumes/MTS-HHD/bitos-ai/target
./scripts/run.sh info --json      # info includes external_storage paths/mount/space
./scripts/run.sh hello            # one-shot "Hello" chat smoke (seed)
./scripts/run.sh sabaidee         # one-shot Lao "ສະບາຍດີ" chat smoke
./scripts/run.sh chat             # interactive chat with seed
./scripts/run.sh train --stage sft --resume data/model.safetensors \
  --data data/corpus/train.txt --tokenizer data/tokenizer_lao.json --max-steps 300
```

How it chooses storage:

- External root defaults to `/Volumes/MTS-HHD/bitos-ai` with subdirectories
  `target/`, `data/`, `checkpoints/`.
- Override the root with `BITOS_AI_EXTERNAL_ROOT=/path/to/root`.
- If the drive is not mounted, `run.sh` falls back to the repository-local
  `target/` and `data/`. Force local with `BITOS_AI_USE_EXTERNAL=0`.
- `bitos-ai info` shows the resolved external root, mount status, free space,
  and the `target`/`data`/`checkpoints` paths (JSON field `external_storage`).
- `make external-info` prints the paths and `df -h`; `make build-ext` builds into
  `$(EXTERNAL_ROOT)/target`; `make hello` / `make hello-lao` run quick smoke
  checks against `HELLO_MODEL` (`data/seed.safetensors` by default).

---

## 2. Makefile Quick Reference

Run `make help` to print all targets.

| Target | What it does |
| :--- | :--- |
| `make build` | Build `bitos-ai-cli` (debug) |
| `make build-release` | Release build (SIMD + thin LTO) |
| `make build-metal` | Release build with `metal,http,ws,nostr` |
| `make build-edge` | Raspberry Pi / edge feature-profile build |
| `make build-full` | Full distributed cluster feature build |
| `make info` | Print hardware/features/config summary |
| `make fmt` / `make fmt-check` | Format / verify formatting |
| `make clippy` | Clippy all targets + all features (`-D warnings`) |
| `make test` | `cargo test --workspace` |
| `make test-backend` | CPU + SIMD backend tests |
| `make test-chat` | Run chat-related unit tests |
| `make test-e2e` | Run CLI tests matching `e2e` |
| `make all-features` | `cargo check --workspace --all-features` |
| `make edge-check` | Raspberry Pi / edge feature-profile check |
| `make check` | Full CI verification suite |
| `make e2e` | Info + e2e tests + non-interactive chat smoke |
| `make tokenizer` | Train BPE tokenizer from `CORPUS` |
| `make data` | Clean/dedup/shard `CORPUS` into `.bin` shard |
| `make data-nostr-sync` | Ingest public notes from Nostr relays (needs `RELAYS=`) |
| `make train` | Pretrain `PRESET` on shard, save `MODEL` (`RELEASE=1 CONFIG=configs/mac-m1.toml` on M1) |
| `make bench-m1` | 20-step release benchmark with eval disabled (Mac M1) |
| `make pipeline` | `tokenizer` → `data` → `train` |
| `make e2e-local` | `pipeline` + non-interactive chat smoke |
| `make eval` | Evaluate `MODEL` with `--suite` |
| `make seed-checkpoint` | Verify hashes + held-out gate + write checkpoint provenance manifest |
| `make seed-checkpoint-publish` | Verify manifest and publish via Blossom/Nostr (`CHECKPOINT_ARGS=...`) |
| `make seed-checkpoint-selftest` | Offline checkpoint manifest/publish pipeline self-test |
| `make seed-domain` | Train/gate per-domain LoRA adapters (`DOMAIN=all` or comma list) |
| `make seed-domain-merge` | Merge domain adapters with Linear/TIES/DARE and gate |
| `make seed-domain-publish` | Publish gated domain adapters to the LoRA Swarm |
| `make seed-domain-selftest` | Offline domain LoRA pipeline self-test |
| `make seed-instruct` | Run base+identity SFT, gate, and manifest `bitos-seed-instruct` |
| `make seed-instruct-publish` | Publish the instruct manifest via Blossom/Nostr |
| `make seed-instruct-selftest` | Offline instruct SFT pipeline self-test |
| `make seed-thla` | Curate Thai/Lao splits, SFT, gate, and manifest `bitos-seed-thla` |
| `make seed-thla-publish` | Publish the THLA manifest via Blossom/Nostr |
| `make seed-thla-selftest` | Offline THLA specialization pipeline self-test |
| `make seed-quantize` | Quantize/gate/manifest `q8_0`,`q4_0`,`q4_k` `.btq` variants with unchanged IDs |
| `make seed-quantize-publish` | Publish one gated variant manifest via Blossom/Nostr |
| `make seed-quantize-selftest` | Offline quantized variants pipeline self-test |
| `make seed-audit` | Audit seed dataset schema, hashes, leakage, balance and review status |
| `make seed-audit-selftest` | Offline seed data audit self-test |
| `make seed-review-export` | Export editable human-review CSV/JSONL queue with audit flags |
| `make seed-review-import` | Import review decisions/edits into reviewed split copies |
| `make seed-review-selftest` | Offline review kit self-test |
| `make seed-dataset-release` | Build deterministic dataset archive + release manifest |
| `make seed-dataset-release-publish` | Verify and publish dataset release via Blossom/Nostr |
| `make seed-dataset-release-selftest` | Offline dataset release pipeline self-test |
| `make seed-sft-experiment` | Sweep SFT/LoRA recipes against held-out gate and save best checkpoint |
| `make seed-sft-experiment-selftest` | Offline SFT experiment harness self-test |
| `make chat` / `make chat-demo` | Interactive local chat with built-in demo model |
| `make chat-model` | Interactive local chat with `MODEL` + tokenizer |
| `make serve` | Start HTTP API server with `MODEL` |
| `make serve-demo` | Start HTTP API server with built-in demo model |
| `make chat-remote` | Chat against local `serve` endpoint |
| `make quantize` | Quantize `MODEL` to `.btq` |
| `make blossom` | Start Blossom blob server (or pass `ARGS=...`) |
| `make nostr-dvm` | Run Nostr DVM provider (needs `RELAYS=` and `MODEL`) |
| `make hub ARGS=...` | `hub publish\|search\|pull\|verify` |
| `make lora ARGS=...` | `lora publish\|list\|pull\|fetch\|merge` |
| `make worker ARGS=...` | Join LAN/QUIC/Nostr compute cluster |
| `make agent ARGS=...` | Run AI agent runtime |
| `make marketplace ARGS=...` | Marketplace API client |
| `make p2p ARGS=...` | `p2p keygen\|signal\|discover` |
| `make cli ARGS=...` | Run any `bitos-ai` command directly |
| `make clean` | `cargo clean` |
| `make clean-artifacts` | Remove generated shard/tokenizer/model/quantized files |

Override variables from the command line, e.g.:

```bash
make pipeline VOCAB_SIZE=32000 MAX_STEPS=5 MODEL=data/custom.safetensors
make chat-demo CHAT_ARGS="--max-tokens 32"
make eval SUITE=all
make serve BIND=0.0.0.0:8080
make data-nostr-sync RELAYS="wss://relay.example" WOT_SEED="npub1..." NOSTR_OUTPUT=data/nostr.bin
make hub ARGS="search --relays wss://relay.example --kind dataset"
make lora ARGS="list --relays wss://relay.example"
make marketplace ARGS="workers list --endpoint http://127.0.0.1:8080"
make p2p ARGS="keygen --output certs --nodes 2"
make cli ARGS="info"
```

Default Makefile variables:

```text
CORPUS       = data/corpus/train.txt
TOKENIZER    = data/tokenizer.json
SHARDS       = data/shards
SHARD        = data/shards/train.bin
MODEL        = data/seed.safetensors
QUANTIZED    = data/nano-q4.btq
ADAPTER      = data/adapter.btla
PRESET       = nano
VOCAB_SIZE   = 32000
DATA_LANG    = en,th,lo
DEDUP        = minhash
MAX_STEPS    = 2
BATCH_SIZE   = 1
SUITE        = ppl
BIND         = 127.0.0.1:8080
BLOSSOM_BIND = 127.0.0.1:9095
BLOSSOM_DIR  = data/blossom
```

> `data/` and `datasets/` are gitignored (except README/`.gitkeep`). Do not
> commit large corpora, tokenizers, shards, or model weights.

---

## 3. Testing

### 3.1 Full CI / pre-PR verification

From `AGENTS.md`, `CONTRIBUTING.md`, and `.github/workflows/ci.yml`:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
cargo test -p bitos-ai-backend --features "cpu,simd"
cargo check --workspace --all-features
cargo check -p bitos-ai-cli --no-default-features --features "cpu,simd,q8,q4,lan-mdns,nostr,idle-guard"
```

Or simply:

```bash
make check
```

### 3.2 E2E and feature-specific tests

```bash
# CLI end-to-end tests (hub, LoRA swarm, p2p, training)
cargo test -p bitos-ai-cli e2e

# Chat REPL, slash commands, remote HTTP/SSE, HTTPS, Nostr DVM
cargo test -p bitos-ai-cli chat

# Single REPL slash-command test
cargo test -p bitos-ai-cli chat::tests::local_repl_streams_and_executes_slash_commands

# List available chat tests
cargo test -p bitos-ai-cli chat -- --list
```

Known e2e test names inside the CLI crate:

- `hub_publish_search_pull_verify_e2e` (`cmd_hub.rs`)
- `lora_swarm_publish_list_pull_fetch_and_merge_e2e` (`cmd_lora.rs`)
- `parquet_e2e` and `run_train_accepts_parquet_data_for_pretrain_sft_and_dpo` (`cmd_train.rs`)

> **Multi-Process & Multi-Device LAN/Nostr E2E:** See [`docs/E2E_MULTI_DEVICE.md`](./E2E_MULTI_DEVICE.md) and [`device.md`](../device.md) for full step-by-step multi-process and multi-node test setups (Mac mini M1, Mac M1, Windows 11 i3).

### 3.3 CLI smoke tests

```bash
./target/debug/bitos-ai info
./target/debug/bitos-ai --help
./target/debug/bitos-ai chat --help

# Non-interactive chat smoke (prints slash commands then exits)
printf '/help\n/model\n/exit\n' | ./target/debug/bitos-ai chat --mode local

# Single-prompt smoke using random demo model (gibberish output is expected)
printf 'ສະບາຍດີ\n/exit\n' | ./target/debug/bitos-ai chat --mode local --max-tokens 4
```

---

## 4. Training Data Pipeline (Step by Step)

### Step 1 — Prepare corpus

Supported inputs for `data prepare`:

| Format | Notes |
| :--- | :--- |
| `.txt`, `.md`, code/docs | One document per line/record via `TxtStream`/`DirStream` |
| `.jsonl` / `.json` | Auto-detects `text` field, falls back to `content` |
| `.parquet` | Requires `--features parquet`; auto-column prefers `text`/`content`/`document`/`body`, override with `BITOS_AI_PARQUET_COLUMN` |
| Directory | Includes supported code/doc extensions and Parquet files (when built) |

Example corpus (`data/corpus/train.txt`) — each non-empty line is a document:

```text
BitOS Intelligence is a local-first Rust AI system.
ສະບາຍດີ! ຍິນດີຕ້ອນຮັບສູ່ BitOS Intelligence ພາສາລາວ.
ບິດທິໂອເອັສ ເປັນລະບົບ AI ທີ່ຂຽນດ້ວຍ Rust ແລະ ຮັບຮອງພາສາລາວ, ໄທ ແລະ ອັງກິດ.
```

### Step 2 — Train tokenizer

```bash
./target/debug/bitos-ai tokenizer train \
  --input data/corpus/train.txt \
  --vocab-size 32000 \
  --output data/tokenizer.json
```

Or: `make tokenizer`

Important details:

- `--input` must be a **UTF-8 text file** (despite help text mentioning directory).
- `--vocab-size` is a target; BPE stops when it runs out of learnable merges.
  A tiny corpus will produce a small vocab (e.g. `435`), not 32,000.
- **Model/tokenizer compatibility:** `train --tokenizer <file>` loads the same
  native or HuggingFace tokenizer and sizes the model's `vocab_size` to match
  it, so the saved checkpoint can be loaded directly by `eval`, `chat`, `serve`,
  and `agent`. Without `--tokenizer`, `train` uses the built-in byte-level
  tokenizer (`vocab_size = 263`).

### Step 3 — Clean, deduplicate, and shard

```bash
./target/debug/bitos-ai data prepare \
  --input data/corpus/train.txt \
  --output data/shards \
  --tokenizer data/tokenizer.json \
  --lang en,th,lo \
  --dedup minhash
```

Or: `make data`

Output: `data/shards/train.bin` (mmap shard with header, provenance, SHA-256).

Options:

- `--output <dir>` writes `<dir>/train.bin`; `--output file.bin` writes exactly there
- `--lang en,th,lo` filters languages; codes: `en`, `th`, `lo`
- `--dedup minhash | off | minhash:<threshold>` (threshold in `(0, 1]`)
- Without `--tokenizer`, `data prepare` uses `ByteLevelTokenizer`
- Printed report includes:
  - `Shard`, `Tokens`, `SHA-256`
  - `Documents: raw=..., cleaned=...`
  - `Cleaning: kept=..., dropped_length=..., dropped_low_alpha=..., dropped_language=...`
  - `Dedup: exact_duplicates=..., near_duplicates=..., kept=...`

Quality filter defaults: min 20 chars, max 100,000 chars, min alpha ratio 0.4,
language classifier requires a script to be ≥60% dominant. Note that supplying
`--lang en,th,lo` allows only English/Thai/Lao (not `Mixed`), so make sure
mixed-script lines are clearly dominated by one allowed script.

### Step 4 — Train

Pretraining (from `.bin` shard, directory, `.txt`/`.jsonl`, or `.parquet`):

```bash
./target/debug/bitos-ai train \
  --stage pretrain \
  --preset nano \
  --data data/shards/train.bin \
  --tokenizer data/tokenizer.json \
  --max-steps 10 \
  --batch-size 1 \
  --output data/seed.safetensors
```

Or: `make train` (runs `tokenizer` + `data` first and passes `--tokenizer`)

Other stages:

```bash
# SFT (assistant-only loss masking)
./target/debug/bitos-ai train --stage sft --preset nano \
  --data data/corpus/sft.jsonl --tokenizer data/tokenizer.json \
  --max-steps 5 --output data/sft.safetensors

# DPO on (prompt, chosen, rejected) tuples
./target/debug/bitos-ai train --stage dpo --preset nano \
  --data data/corpus/dpo.jsonl --tokenizer data/tokenizer.json \
  --max-steps 5 --output data/dpo.safetensors

# LoRA fine-tuning + adapter export
./target/debug/bitos-ai train --stage sft --preset nano \
  --data data/corpus/sft.jsonl --tokenizer data/tokenizer.json \
  --lora-rank 8 --adapter-out data/adapter.btla

# Local DiLoCo rounds
./target/debug/bitos-ai train --stage pretrain --data data/shards/train.bin \
  --diloco --diloco-inner-steps 4 --diloco-codec f16
```

Useful flags: `--tokenizer <file>` (required for BPE-encoded shards or SFT/DPO
text to match the model vocabulary), `--resume <ckpt>`, `--lr`, `--grad-accum-steps`,
`--weight-decay`, `--grad-clip`, `--warmup-steps`, `--lora-alpha`,
`--adapter-id`. If `--data` is omitted, synthetic data is used.

> `configs/default.toml` is loaded automatically at startup, so values there
> (e.g. `grad_accum_steps`, `warmup_steps`, `max_steps`) act as defaults and can
> override built-in CLI defaults. Explicit CLI flags and `BITOS_AI_*` env vars win.

### Step 5 — Evaluate

```bash
./target/debug/bitos-ai eval \
  --model data/seed.safetensors \
  --tokenizer data/tokenizer.json \
  --suite ppl
```

Suites: `all | ppl | en | th | lo | th-en | reasoning | hallucination`.

`eval` loads a `.safetensors` or `.btq` model and requires a tokenizer whose
`vocab_size` matches the model config. If no `--tokenizer` is given, it looks
for sidecar files next to the model: `tokenizer.json` or
`<model-stem>.tokenizer.json`.

### Seed data quality audit

`scripts/seed_data_audit.py` checks schema/roles, canonical system prompts,
metadata/license/review fields, manifest counts/hashes, duplicate and
near-duplicate examples, train/eval leakage, pretrain/eval overlap, domain
balance, language coverage, and eval domain gaps:

```bash
python3 scripts/seed_data_audit.py --self-test
python3 scripts/seed_data_audit.py --dataset data/bitos_seed/v0.1 \
  --output /tmp/seed-audit.json --markdown /tmp/seed-audit.md
make seed-audit-selftest
make seed-audit
```

Current Seed package audit: **PASS** (0 errors, 4 warnings: garden share 14.8%
vs 20%, eval missing business/general_instruct/thai_lao, 177 records pending
human review, 1 near-duplicate training pair). `--fail-on-warnings` enables a
strict CI gate.

### SFT/LoRA recipe sweep

`scripts/seed_sft_experiment.py` evaluates deterministic candidate recipes
(`name:mode:steps:lr:warmup[:rank:alpha:dropout]`) from a checkpoint, ranks them
by the held-out gate, and saves the best checkpoint:

```bash
python3 scripts/seed_sft_experiment.py --self-test
python3 scripts/seed_sft_experiment.py run \
  --base-model data/seed.safetensors \
  --work-dir data/seed_experiments --gate-min-records 12

# Custom candidates (repeatable --recipe)
python3 scripts/seed_sft_experiment.py run \
  --recipe full_10:full:10:5e-5:3 \
  --recipe lora_40:lora:40:5e-5:8:8:16:0 \
  --work-dir data/seed_experiments --gate-min-records 12

make seed-sft-experiment-selftest
make seed-sft-experiment SFT_EXPERIMENT_ARGS="--gate-min-records 12"
```

Latest sweep against `data/seed.safetensors` (baseline NLL `9.3786`, ppl
`11,832.87`): best `lora_20_lr1e-4` at NLL `9.3104`, ppl `11,052.74`, saved at
`data/seed_experiments/best.safetensors`.

### Dataset release archive & Hub manifest

`scripts/seed_dataset_release.py` creates a byte-deterministic dataset archive
and provenance manifest with a `hub publish --kind dataset` plan for
`bitoslabs/bitos-seed-dataset@0.1.0`. Publication is blocked while audit
warnings remain unless explicitly overridden:

```bash
python3 scripts/seed_dataset_release.py --self-test

python3 scripts/seed_dataset_release.py build \
  --dataset data/bitos_seed/v0.1 --output-dir data/seed_dataset_release

python3 scripts/seed_dataset_release.py publish \
  --manifest data/seed_dataset_release/release-manifest.json \
  --relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run

# Equivalent Make targets
make seed-dataset-release-selftest
make seed-dataset-release
make seed-dataset-release-publish DATASET_RELEASE_ARGS="--relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run"
```

`build` records archive/file SHA-256s, the dataset manifest hash, audit summary,
and deterministic archive contents (fixed mtime/uid/gid). `publish` verifies
archive hash, byte size, tar member hashes, and dataset manifest hash before
executing; `--nsec` is passed only via `BITOS_AI_NOSTR_NSEC` and never logged.

### Human / native-speaker review kit

`scripts/seed_review_kit.py` exports the audited dataset into an editable
spreadsheet/JSONL queue (with audit flags and record hashes) and imports
reviewed decisions into separate split copies without modifying the canonical
package:

```bash
python3 scripts/seed_review_kit.py --self-test

python3 scripts/seed_review_kit.py export \
  --dataset data/bitos_seed/v0.1 --output-dir data/seed_review

# Reviewers set decision = approve | needs_edit | reject, optional reviewer,
# notes, edited_user, edited_assistant in review.csv (or review.jsonl).

python3 scripts/seed_review_kit.py import \
  --dataset data/bitos_seed/v0.1 \
  --input data/seed_review/review.csv \
  --output-dir data/seed_review/merged

# Equivalent Make targets
make seed-review-selftest
make seed-review-export
make seed-review-import
```

`import` validates IDs, `record_sha256` freshness, and decisions; it writes
reviewed `sft_train.jsonl`/`seed_eval.jsonl` copies with edits/status applied,
excludes rejected records into `rejected.jsonl`, and emits
`review_report.json` + `review_decisions.jsonl`.

Held-out evaluation gate (assistant NLL/perplexity on `evaluation/seed_eval.jsonl`,
non-zero exit on threshold violations; baseline after canonical system-prompt
and eval-leakage cleanup is NLL `9.3786` / ppl `11,832.87`):

```bash
./target/release/bitos-ai eval \
  --model data/seed.safetensors \
  --tokenizer data/tokenizer_lao.json \
  --suite ppl --gate \
  --gate-dataset data/bitos_seed/v0.1/evaluation/seed_eval.jsonl \
  --gate-max-loss 9.7 --gate-max-ppl 15000 --gate-min-records 12 \
  --output /tmp/seed-eval-gate.json
```

### Tier pipeline & benchmark matrix (`mini` / `small` / `base`)

`scripts/seed_tier_pipeline.py` drives the larger tier configs
(`configs/bitos-seed-{mini,small,base}.toml`) through dataset → tokenizer →
mmap shard → pretrain/SFT → benchmark, and writes a JSON provenance/telemetry
report (config params, tokenizer/dataset/model SHA-256, per-backend metrics):

```bash
# Offline config/pipeline math check
python3 scripts/seed_tier_pipeline.py --self-test

# Inspect resolved commands for a tier
python3 scripts/seed_tier_pipeline.py plan --tier mini

# Smoke train + CPU benchmark the Mini tier (custom dims; no --preset)
python3 scripts/seed_tier_pipeline.py run \
  --tier mini --binary target/release/bitos-ai \
  --max-steps 20 --batch-size 1 --backends cpu \
  --work-dir data/seed_tiers/mini

# Benchmark an existing tier checkpoint (build with metal/edge features first)
python3 scripts/seed_tier_pipeline.py bench \
  --tier base --binary target/release/bitos-ai \
  --model data/seed_tiers/base/model.safetensors \
  --backends cpu,metal

# Equivalent Make targets (RELEASE=1 for the optimized binary)
make tier-selftest
make tier-pipeline RELEASE=1 TIER=mini MAX_STEPS=20 BENCH_BACKENDS=cpu
make tier-bench RELEASE=1 TIER=mini BENCH_BACKENDS=cpu
```

The script generates per-backend `[device]` config overrides under
`<work-dir>/configs/bench-<backend>.toml`, invokes
`bitos-ai --config ... bench <model> --tokenizer ... --json`, and records the
host platform plus checkpoint hashes. For edge/Raspberry Pi runs, point
`--binary` at the edge-profile build (`make build-edge`).

### Checkpoint provenance, gate & publishing (`BITOS_SEED.md`)

`scripts/seed_checkpoint.py` validates `.safetensors`/`.btq` weights,
tokenizer, and `data/bitos_seed/v0.1` package hashes, runs the held-out gate,
optionally registers the canonical model ID, and writes a
`bitos-ai.seed-checkpoint-manifest.v1` manifest with a signed-ready Hub publish
plan (`bitoslabs/bitos-seed-<tier>`). `.btq` artifacts keep the same model ID
with derived quantization metadata; `publish` refuses checkpoints without a
passing held-out gate.

```bash
python3 scripts/seed_checkpoint.py --self-test

python3 scripts/seed_checkpoint.py manifest \
  --weights data/seed.safetensors \
  --tokenizer data/tokenizer_lao.json \
  --model-id bitos-seed-nano --tier nano --version 0.1.0 \
  --gate-min-records 12 --gate-max-loss 9.7 --gate-max-ppl 15000 \
  --output data/checkpoints/bitos-seed-nano-0.1.0.manifest.json

# Add --register to import into the local model store under bitos-seed-nano
# (set BITOS_AI_HOME to isolate the store used during tests).

# Publisher nsec is read from BITOS_AI_NOSTR_NSEC (never printed/written)
python3 scripts/seed_checkpoint.py publish \
  --manifest data/checkpoints/bitos-seed-nano-0.1.0.manifest.json \
  --relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run

# Equivalent Make targets
make seed-checkpoint-selftest
make seed-checkpoint RELEASE=1 \
  CHECKPOINT_ARGS="--gate-min-records 12 --gate-max-loss 9.7 --gate-max-ppl 15000"
make seed-checkpoint-publish CHECKPOINT_ARGS="--relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run"
```

### Domain LoRA fine-tunes, merge & evaluation (`MODEL_FAMILY_PLAN` Phase 3)

`scripts/seed_domain_pipeline.py` trains per-domain low-rank adapters
(`bitos-seed-garden` … `bitos-seed-thai-lao`) against the BitOS Seed Dataset,
saves both `.btla` adapters and merged checkpoints, runs the held-out gate on
every merged model, records per-domain metrics, and emits LoRA Swarm publish
plans. `merge` combines selected adapters with Linear/TIES/DARE and gates the
merged checkpoint; `publish` re-verifies adapter hashes and refuses failed
held-out gates.

```bash
python3 scripts/seed_domain_pipeline.py --self-test

python3 scripts/seed_domain_pipeline.py run \
  --domains garden,farmer \
  --base-model data/seed.safetensors \
  --tokenizer data/tokenizer_lao.json \
  --lora-rank 8 --max-steps 50 --work-dir data/seed_domains/nano

python3 scripts/seed_domain_pipeline.py merge \
  --domains garden,farmer --method ties \
  --base-model data/seed.safetensors --work-dir data/seed_domains/nano

# Dry-run / execute LoRA Swarm publication (publisher nsec from env only)
python3 scripts/seed_domain_pipeline.py publish \
  --report data/seed_domains/nano/report.json \
  --relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run

# Equivalent Make targets
make seed-domain-selftest
make seed-domain DOMAIN=garden,farmer DOMAIN_ARGS="--max-steps 50"
make seed-domain-merge DOMAIN_MERGE_DOMAINS=garden,farmer DOMAIN_MERGE_METHOD=ties
make seed-domain-publish DOMAIN_ARGS="--relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run"
```

### Instruct SFT pipeline (`MODEL_FAMILY_PLAN` Phase 3)

`scripts/seed_instruct_pipeline.py` builds `bitos-seed-instruct` from a base
checkpoint with the two-stage recipe (all-domain SFT then focused identity
SFT), verifies artifact/dataset hashes, runs the held-out gate on the final
checkpoint, and writes a `bitos-ai.seed-checkpoint-manifest.v1` manifest plus
Hub publish plan. Use `--skip-identity` for a single SFT stage or `--skip-train`
to gate existing outputs.

```bash
python3 scripts/seed_instruct_pipeline.py --self-test

python3 scripts/seed_instruct_pipeline.py run \
  --base-model data/checkpoints/bitos-seed-base.safetensors --tier base \
  --model-id bitos-seed-instruct --version 0.1.0 \
  --sft-max-steps 314 --identity-max-steps 300 \
  --gate-min-records 12 \
  --work-dir data/seed_instruct/bitos-seed-instruct

python3 scripts/seed_checkpoint.py publish \
  --manifest data/seed_instruct/bitos-seed-instruct/manifest.json \
  --relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run

# Equivalent Make targets
make seed-instruct-selftest
make seed-instruct INSTRUCT_BASE_MODEL=data/seed.safetensors INSTRUCT_TIER=nano
make seed-instruct-publish INSTRUCT_ARGS="--relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run"
```

### THLA Thai+Lao specialization pipeline (`MODEL_FAMILY_PLAN` Phase 4)

`scripts/seed_thla_pipeline.py` filters the audited dataset to Thai+Lao
records (currently 112 SFT + 6 held-out eval), runs SFT from a base checkpoint,
gates the THLA model on the curated eval split, and writes a
`bitos-ai.seed-checkpoint-manifest.v1` manifest/publish plan for
`bitos-seed-thla`:

```bash
python3 scripts/seed_thla_pipeline.py --self-test

python3 scripts/seed_thla_pipeline.py run \
  --base-model data/checkpoints/bitos-seed-base.safetensors --tier base \
  --model-id bitos-seed-thla --version 0.1.0 --languages lo,th \
  --max-steps 314 --gate-min-records 6 \
  --work-dir data/seed_thla/bitos-seed-thla

python3 scripts/seed_checkpoint.py publish \
  --manifest data/seed_thla/bitos-seed-thla/manifest.json \
  --relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run

# Equivalent Make targets
make seed-thla-selftest
make seed-thla THLA_BASE_MODEL=data/seed.safetensors THLA_TIER=nano
make seed-thla-publish THLA_ARGS="--relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run"
```

### Quantized `.btq` variants release pipeline (`MODEL_FAMILY_PLAN` Phase 3)

`scripts/seed_quantize_pipeline.py` quantizes a `.safetensors` checkpoint into
one or more `.btq` variants, keeps the canonical model ID unchanged (adding
quantization metadata/tags), runs the held-out gate on every variant, and
writes per-variant provenance manifests compatible with
`seed_checkpoint.py publish`. `--register` is allowed when exactly one method
is selected because the local store keys artifacts by canonical model ID.

```bash
python3 scripts/seed_quantize_pipeline.py --self-test

python3 scripts/seed_quantize_pipeline.py run \
  --weights data/seed.safetensors \
  --tokenizer data/tokenizer_lao.json \
  --model-id bitos-seed-nano --tier nano --version 0.1.0 \
  --methods q8_0,q4_0,q4_k --gate-min-records 12 \
  --work-dir data/seed_quantized/bitos-seed-nano

# Publish any gated variant through the checkpoint publish flow
python3 scripts/seed_checkpoint.py publish \
  --manifest data/seed_quantized/bitos-seed-nano/q4_0/manifest.json \
  --relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run

# Equivalent Make targets
make seed-quantize-selftest
make seed-quantize RELEASE=1 QUANT_ARGS="--gate-min-records 12"
make seed-quantize-publish QUANT_METHOD=q4_0 QUANT_ARGS="--relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run"
```

Seed Nano baseline (12 records / 580 reference tokens): dense NLL `9.3786` /
ppl `11,832.87`; `q8_0` 13,735,568 bytes (3.76×) NLL `9.3764` / ppl
`11,806.55`; `q4_0` and `q4_k` 7,280,272 bytes (7.1×) NLL `9.3935` / `9.3845`
and ppl `12,009.53` / `11,902.40`.

### Step 6 — Quantize (optional)

```bash
./target/debug/bitos-ai quantize \
  --input data/seed.safetensors \
  --output data/nano-q4.btq \
  --method q4_0
```

Methods: `q8_0`, `q4_0`, `q4_k`. `.btq` artifacts embed model config metadata
and can be passed to `--model` for `eval`, `chat`, `serve`, and `agent`.

---

## 5. Chat CLI

### 5.1 Modes

| Mode | Command | Behavior |
| :--- | :--- | :--- |
| Local demo | `./target/debug/bitos-ai chat --mode local` | Built-in random demo model; use for UI testing |
| Local model | `./target/debug/bitos-ai chat --mode local --model <model> --tokenizer <tok.json>` | In-process streaming generation |
| Remote | `./target/debug/bitos-ai chat --mode remote --endpoint http://127.0.0.1:8080` | OpenAI-compatible `/v1/chat/completions` SSE |
| Nostr | `./target/debug/bitos-ai chat --mode nostr --relays wss://... --npub <npub>` | NIP-90 DVM streaming (use `BITOS_AI_NOSTR_NSEC` for key; never logged) |
| Speculative | `./target/debug/bitos-ai chat --mode local --model <target> --draft-model <draft> --draft-k 4` | Lossless speculative decoding |

### 5.2 Interactive slash commands

| Command | Description |
| :--- | :--- |
| `/help` | Show available commands |
| `/clear`, `/reset` | Clear history (keeps system prompt) |
| `/model` | Show active model name |
| `/model <name>` | Switch local model (store id or path) or active model label in remote/nostr modes |
| `/models` | List local store models, or the configured remote server models in `remote` mode |
| `/models <dir>` | List `.safetensors`/`.btq` model files in a folder (or show one file) |
| `/models <http(s)://...>` | Query another OpenAI-compatible service's `GET /v1/models` |
| `/system` | Show the current system prompt |
| `/system <text>` | Replace the system prompt for the current conversation |
| `/system reset` | Reset the system prompt to the built-in default |
| `/retry` | Regenerate the last assistant reply from the last user message |
| `/status` | Show mode, model, message counts, and system prompt |
| `/save <path.md>` | Save transcript as Markdown |
| `/save <path.json>` | Save transcript as JSON |
| `/exit`, `/quit` | Exit chat |

Interactive terminal editing keys: `↑`/`↓` browse submitted history, `←`/`→`
move the cursor by Unicode scalar, `Home`/`End` (`Ctrl-A`/`Ctrl-E`) jump to
line boundaries, `Backspace`/`Delete` remove characters, `Ctrl-W` deletes the
previous word, `Ctrl-K` kills to end of line, and `Ctrl-U` clears the line.

When running in an interactive terminal (stdout/stderr are TTYs), long waits
show an animated elapsed-time indicator on stderr: `Loading model …` while
loading weights, `Thinking …` while waiting for the first token, and
`Downloading <file> …` during model pulls. Fast operations stay silent (<120 ms)
and indicators are disabled automatically for piped output, tests, and logs.

### 5.3 Sampling flags

```bash
./target/debug/bitos-ai chat --mode local \
  --temp 0.7 --top-p 0.9 --top-k 40 --min-p 0.05 \
  --repetition-penalty 1.1 --max-tokens 256
```

Validation rules:

- `--min-p` must be finite and in `[0.0, 1.0)`
- `--repetition-penalty` must be finite and `> 0.0`
- `--draft-k` must be `1..=16`
- Speculative mode requires default `--top-p 0.9`, `--top-k 40`, `--min-p 0.05`,
  `--repetition-penalty 1.1` and only works with `--mode local`

### 5.4 Chat with the HTTP server

Terminal 1:

```bash
./target/debug/bitos-ai serve \
  --bind 127.0.0.1:8080 \
  --model data/seed.safetensors \
  --tokenizer data/tokenizer.json
```

Terminal 2:

```bash
./target/debug/bitos-ai chat --mode remote \
  --endpoint http://127.0.0.1:8080 \
  --max-tokens 256
```

API key (when server uses `--api-key`) is read from `BITOS_AI_API_KEY`; it is
never printed or logged.

### 5.5 Web UI / Browser Chat

`bitos-ai serve` includes a minimal built-in browser chat UI at `GET /`
(single embedded HTML/JS page served by `bitos-ai-api`, no external assets or
build step). It lists models from `GET /v1/models` and streams replies from
`POST /v1/chat/completions` (SSE), with a Stop button to abort generation.
`GET /` stays public even when `--api-key` / `--nip98-auth` is enabled; enter
the key in the page header (kept in memory only, never logged or stored).

For a richer experience, any OpenAI-compatible web UI (Open WebUI, Chatbox,
LibreChat, etc.) can also be pointed at the same API.

#### A. Open the built-in chat UI (quickest)

```bash
make serve-demo BIND=127.0.0.1:8080
```

Then open <http://127.0.0.1:8080/> in a browser. The demo model uses random
weights (output is gibberish) — useful for verifying streaming end-to-end.
For a real model (tokenizer vocab must match model vocab, e.g. 32,000):

```bash
make serve MODEL=data/your-model.safetensors TOKENIZER=data/your-tokenizer.json
# with auth:
./target/debug/bitos-ai serve --bind 127.0.0.1:8080 \
  --model data/your-model.safetensors \
  --tokenizer data/your-tokenizer.json \
  --api-key secret
```

With `--api-key secret`, open the page, type `secret` in the **API key** field,
and use the model id reported by `/v1/models`.

#### B. Verify the API server directly

Quick test with the built-in demo model (random weights, output is gibberish):

```bash
make serve-demo BIND=127.0.0.1:8080
```

In another terminal:

```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/models
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"bitos-nano-demo","messages":[{"role":"user","content":"ສະບາຍດີ"}],"max_tokens":16,"stream":true}'
```

For a real model (requires tokenizer vocab to match model vocab, e.g. 32,000):

```bash
make serve MODEL=data/your-model.safetensors TOKENIZER=data/your-tokenizer.json
# or:
./target/debug/bitos-ai serve --bind 0.0.0.0:8080 \
  --model data/your-model.safetensors \
  --tokenizer data/your-tokenizer.json \
  --api-key secret
```

Use the exact model id reported by `/v1/models` in requests.

#### C. Connect Open WebUI (Docker example)

1. Start `bitos-ai serve` (above). For Docker Desktop on macOS/Windows, binding
   `127.0.0.1` is reachable from the container via `host.docker.internal`.
   On Linux, add `--add-host=host.docker.internal:host-gateway` or use a
   container-reachable bind address.
2. Run Open WebUI:

```bash
docker run -d --name open-webui -p 3000:8080 \
  -v open-webui:/app/backend/data \
  ghcr.io/open-webui/open-webui:main
```

3. Open `http://localhost:3000`, create the admin account, then set:
   - **OpenAI API Base URL:** `http://host.docker.internal:8080/v1`
     (use `http://127.0.0.1:8080/v1` for a non-Docker/native UI)
   - **API Key:** `secret` if you started `serve` with `--api-key secret`;
     otherwise any non-empty placeholder (e.g. `sk-local`)
   - **Model:** the id from `curl http://127.0.0.1:8080/v1/models`

#### D. Security and browser/CORS notes

- Binding `0.0.0.0` exposes the API on your network. Set `--api-key <key>`
  (or `--admin-key <key>`) for any non-localhost use; clients send
  `Authorization: Bearer <key>`. The embedded UI at `GET /` is public static
  content, while all API calls it makes still require the key.
- **Scoped keys:** `--api-key "name:scopes:secret"` creates a named key with a
  comma-free secret and `+`-separated scopes (`chat`, `models`, `marketplace`,
  `metrics`, `admin`, or `*` for all non-admin scopes). Plain `--api-key secret`
  keys are legacy full non-admin keys. `--admin-key` grants the `admin` scope
  required by `/v1/admin/*`; a non-admin key receives `403 permission_error`.
  All key comparisons are constant-time, keys are redacted from logs/Debug
  output/errors, and rate-limit buckets are keyed by key name rather than secret.
- **CORS allowlist:** `--cors-allow-origins https://app.example[,https://other]`
  (also `BITOS_AI_CORS_ALLOW_ORIGINS` / `[network.server].cors_allow_origins`).
  Empty/omitted disables CORS. Allowed origins receive `Access-Control-Allow-*`
  headers on actual responses; browser preflight `OPTIONS` returns `204` without
  auth for allowed origins and `403` for disallowed origins. The API still
  serves **no arbitrary static files**; only the embedded chat page at `GET /`.
- **Rate limit, concurrency & queue:** `--rate-limit-rpm` enforces a per-key
  60-second sliding window (`429` + `Retry-After`). `--max-concurrent-requests`
  caps in-flight requests (streaming responses hold their slot until the body
  ends; health probes and `/` bypass). With `--max-queue 0` (default), excess
  requests immediately get `429` + `Retry-After: 1`. With `--max-queue N` and
  `--queue-timeout-secs T` (default 30), up to `N` requests wait for a slot; queue
  overflow or wait timeout returns `503` + `Retry-After` (`overloaded_error`),
  and `bitos_queue_depth` reports the current wait depth.
- **Multi-model runtime:** `--max-loaded-models N` (default 1) keeps up to `N`
  models resident. Requests naming any registered store id/path lazily load that
  model on demand; when the cap is reached the least-recently-used model is
  evicted and the eviction is logged and counted in
  `bitos_model_events_total{event="evict",model="..."}`. `--keep-alive <secs>`
  (alias `--keep-alive-secs`, `BITOS_AI_KEEP_ALIVE_SECS`; 0 disables) unloads
  models that have been idle past the window (logged + `event="expire"`).
  In-flight and streaming requests hold their service handle until completion,
  so unload/eviction never aborts running requests. Admin endpoints (all require
  `admin` scope; non-admin keys get `403`):
  - `GET /v1/admin/models` — runtime snapshot (`default_model`,
    `max_loaded_models`, `keep_alive_secs`, `loaded` with adapter/idle/age).
  - `POST /v1/admin/models/load` `{ "model": "<id>", "lora_adapter": "<path.btla>" }`
  - `POST /v1/admin/models/unload` `{ "model": "<id>" }` (`404` if not loaded;
    the default model is re-loaded lazily on the next request if needed).
  - `POST /v1/admin/models/reload` `{ "model": "<id>", "lora_adapter": "<path.btla>" }`
    (preserves the existing adapter unless a new path is given; failed reloads
    keep the previous service active).
  - `POST /v1/admin/models/lora` `{ "model": "<id>", "lora_adapter": "<path.btla>" }`
    attaches a `.btla` adapter by merging its dense delta into the model's
    attention projections. `--lora-adapter` applies one to the startup model.
- The WebSocket endpoint is `ws://127.0.0.1:8080/ws/chat` when the `ws` feature
  is enabled (`--enable-ws true`, default).

### 5.6 AI Agent CLI (`bitos-ai agent`)

`bitos-ai agent` runs the multi-step Plan → Act → Observe runtime with sandboxed
built-in tools (`file`, `shell`, `web`) and optional `nostr` tool, plus short-term
and persistent memory.

```bash
# Local model with file + shell tools (shell programs are allowlisted)
./target/debug/bitos-ai agent --mode local \
  --model data/seed.safetensors --tokenizer data/tokenizer.json \
  --tools file,shell --workspace /tmp/agent-ws \
  --allowed-commands "cat,ls,echo" \
  --task "Write note.txt, read it back, then summarize it." --verbose

# Remote OpenAI-compatible endpoint / Nostr DVM provider, structured CI output
./target/debug/bitos-ai agent --mode remote --endpoint http://127.0.0.1:8080 \
  --tools file --task "..." --json
./target/debug/bitos-ai agent --mode nostr --npub <npub> --relays wss://relay.example \
  --model data/seed.safetensors --tools file --task "..."
```

Key flags: `--tools <list>` (default `file`; comma-separated built-ins and/or
`.json` MCP tool specs), `--workspace <dir>` (sandbox root; default current
directory), `--memory <file>` (default `<workspace>/.bitos-agent-memory.json`),
`--max-steps 8`, `--max-tokens 256`, `--top-k`, `--min-p`,
`--repetition-penalty`, `--allowed-commands` (default
`echo,ls,cat,pwd,head,tail,wc`), `--allowed-hosts` (default
`localhost,127.0.0.1`), `--verbose` (prints per-step assistant text, parsed
tool calls, and observations with secrets redacted), and `--json` (structured
JSON run summary for CI/E2E harnesses).

**Tool-call format.** The runtime parses XML-tagged JSON tool calls:

```xml
<tool_call>{"name": "<tool_name>", "arguments": { ... }}</tool_call>
```

Multiple `<tool_call>` blocks may appear in one assistant reply (a bare JSON
object with `name`/`arguments`, optionally fenced with ` ```json `, is also
accepted as a fallback). Models must be trained or prompted for this format;
plain text or generic JSON tool syntax that does not match this shape is treated
as a final answer. Each schema is also appended to the system prompt under
`Available tools`.

**Built-in tool parameters** (all enforced by the deny-by-default sandbox):

| Tool | Parameters |
| :--- | :--- |
| `file` | `action` (required: `read`, `write`, `append`, `list`, `exists`, `delete`), `path` (required string), `content` (string; required for `write`/`append`) |
| `shell` | `program` (required string; must match `--allowed-commands`), `args` (optional array of strings); runs directly without shell interpolation |
| `web` | `url` (required `http://`/`https://` URL without userinfo/fragment), `method` (optional: `GET`); host must match `--allowed-hosts` |
| `nostr` | `action` (required: `publish`, `query`), `content` (required non-empty for `publish`), `tags` (optional array of strings; `key:value` allowed), `limit` (optional `1..=50`, default `10` for `query`) |

**Nostr modes.** For `agent --mode nostr`, NIP-44 encryption is used
automatically when `--npub` targets a provider (or when `--require-nip44` is
set). `--poll-interval-ms` (default `100`) and `--timeout-ms` (default `20000`)
control DVM response polling. If `BITOS_AI_NOSTR_NSEC` is unset, an ephemeral
keypair is generated with a warning instead of a shared static key.

**Nostr DVM provider tokenizer.** `bitos-ai nostr dvm --tokenizer <PATH>` (env
`BITOS_AI_TOKENIZER`) supplies the matching tokenizer JSON for a model that has
no `tokenizer.json` sidecar.

---

## 6. Full CLI Command Coverage (Makefile)

Every CLI command is available directly (`./target/debug/bitos-ai ...`) or via
Make targets. For arbitrary flags, use the generic passthrough wrapper:
`make cli ARGS="..."`.

| CLI command | Make target | Example |
| :--- | :--- | :--- |
| `info` | `make info` | `make info` |
| `tokenizer train` | `make tokenizer` | `make tokenizer VOCAB_SIZE=32000` |
| `data prepare` | `make data` | `make data DEDUP=minhash:0.9` |
| `data nostr-sync` | `make data-nostr-sync` | `make data-nostr-sync RELAYS=wss://relay.example WOT_SEED=npub1...` |
| `train` | `make train` | `make train STAGE=sft PRESET=nano MAX_STEPS=5` |
| `eval` | `make eval` | `make eval SUITE=all` |
| `quantize` | `make quantize` | `make quantize METHOD=q4_k` |
| `chat` | `make chat`, `make chat-model`, `make chat-remote` | `make chat-model CHAT_ARGS="--max-tokens 64"` |
| `serve` | `make serve`, `make serve-demo` | `make serve BIND=0.0.0.0:8080 SERVE_ARGS="--api-key secret"` |
| `blossom` | `make blossom` | `make blossom BLOSSOM_BIND=127.0.0.1:9095` or `make blossom ARGS="--help"` |
| `nostr dvm` | `make nostr-dvm` | `make nostr-dvm RELAYS=wss://relay.example ARGS="--require-nip44"` |
| `hub publish\|search\|pull\|verify` | `make hub ARGS=...` | `make hub ARGS="search --relays wss://relay.example --kind dataset"` |
| `lora publish\|list\|pull\|fetch\|merge` | `make lora ARGS=...` | `make lora ARGS="merge --input a.btla,b.btla --output merged.safetensors"` |
| `worker` | `make worker ARGS=...` | `make worker ARGS="--idle-only --max-cycles 1"` |
| `agent` | `make agent ARGS=...` | `make agent ARGS="--task 'summarize README' --mode local"` |
| `marketplace workers\|jobs\|deposit\|tick` | `make marketplace ARGS=...` | `make marketplace ARGS="workers list --json"` |
| `p2p keygen\|signal\|discover` | `make p2p ARGS=...` | `make p2p ARGS="keygen --output certs --nodes 2"` |
| Any command / exact flags | `make cli ARGS=...` | `make cli ARGS="data prepare --help"` |

Notes:

- `make data-nostr-sync` requires `RELAYS=`; `WOT_SEED=` is optional.
- `make nostr-dvm` requires `RELAYS=` and uses `MODEL`.
- `make hub`, `make lora`, `make marketplace`, `make agent`, `make p2p`, and
  `make worker` pass `ARGS` straight through after the subcommand.
- `make blossom` with empty `ARGS` uses `BLOSSOM_BIND` and `BLOSSOM_DIR`.
- Never pass `nsec`/API secrets as Make arguments if shell history/logs are
  shared; prefer environment variables such as `BITOS_AI_NOSTR_NSEC` and
  `BITOS_AI_API_KEY`, which the CLI reads without printing.

---

## 7. Known Gotchas

1. **Tokenizer/model vocab mismatch**
   - Error example: `tokenizer vocab_size 435 (bpe) does not match model vocab_size 32000`
   - All built-in presets use `vocab_size = 32000`.
   - `train --stage pretrain` accepts the small shard because token IDs are in
     range, but `eval`/`chat`/`serve` require exact vocab equality.
   - Fix: train tokenizer on a corpus large enough to reach 32k vocab, or use a
     model whose config matches the tokenizer vocab.
2. **`tokenizer train --input`** expects a file, not a directory.
3. **Tiny corpora** produce tiny vocabs and high perplexity; use them only as
   smoke tests.
4. **`data prepare` with `--lang en,th,lo`** excludes `Mixed`; heavily
   code-switched lines can be dropped as `dropped_language`.
5. **`configs/default.toml`** is auto-loaded and its values act as CLI defaults.
6. **Demo model** (`chat` without `--model`) has random weights — output is not
   meaningful.

---

## 8. Complete Local E2E Flow

```bash
make build
make info
make e2e          # automated checks + chat slash-command smoke
make pipeline     # tokenizer -> data shard -> 2-step train
make chat-demo    # interactive demo chat (type /help, then /exit)
```

Or manually:

```bash
./target/debug/bitos-ai info
./target/debug/bitos-ai tokenizer train --input data/corpus/train.txt --vocab-size 32000 --output data/tokenizer.json
./target/debug/bitos-ai data prepare --input data/corpus/train.txt --output data/shards --tokenizer data/tokenizer.json --lang en,th,lo --dedup minhash
./target/debug/bitos-ai train --stage pretrain --preset nano --data data/shards/train.bin --max-steps 2 --output data/seed.safetensors
printf '/help\n/model\n/exit\n' | ./target/debug/bitos-ai chat --mode local
```

---

## 8.1 Live backend verification & hardware runbook (T-17.6)

Full per-service checklist and expected outputs:
[`scripts/workers/README.md`](../scripts/workers/README.md#live-backend-verification--hardware-runbook-t-176).
The sidecars are external Python 3.9+ stdlib reference workers; none of these
checks add OCR/audio/GPU dependencies to Rust crates or the Raspberry Pi edge
build (`--no-default-features --features "cpu,simd,q8,q4,lan-mdns,nostr,idle-guard"`).

### Prerequisites and local servers

```bash
cargo build -p bitos-ai-cli        # or: make build (default features include http)
# Terminal A: BUD-01 Blossom server (default bind/port)
./target/debug/bitos-ai blossom --bind 127.0.0.1:9095 --data-dir data/blossom
# Equivalent: make blossom [BLOSSOM_BIND=127.0.0.1:9095] [BLOSSOM_DIR=data/blossom]

# Terminal B
export BITOS_BLOSSOM_URL=http://127.0.0.1:9095
# Optional, only for signing/publishing to a relay. Prefer env over --nsec;
# never echo, log, or pass the nsec in shared shell history.
# export BITOS_AI_NOSTR_NSEC=...   # e.g. loaded from a secret manager
# export BITOS_AI_NOSTR_RELAYS=ws://192.168.2.9:8080
```

Requirements: Python 3.9+ (`python3`), a reachable local Nostr relay such as
`ws://192.168.2.9:8080`, a running `bitos-ai blossom`, and (for live per-service
requests) the optional external backends listed below. External binaries are
**not** installed by these smoke checks.

### One-command smoke (stdlib only)

```bash
scripts/workers/smoke_live.sh \
  --blossom http://127.0.0.1:9095 \
  --relay ws://192.168.2.9:8080

# Blossom + offline self-tests only:
scripts/workers/smoke_live.sh --blossom http://127.0.0.1:9095 --skip-relay
```

It runs `--self-test` for all four workers, checks `GET /health` plus a
`PUT /upload` -> `GET /{sha256}` round-trip (verifying SHA-256 on upload
descriptor and download), and performs a WebSocket handshake against the relay.
It never reads an `nsec`; missing `python3`, URLs, relay, or a failed self-test
exits non-zero with an `error:` line. Expected success ends with:

```text
blossom health OK: service=bitos-ai-blossom status=ok
blossom round-trip OK: sha256=<64-hex> bytes=<n>
relay reachable: ws://192.168.2.9:8080
live smoke OK
```

Individual offline contract checks:

```bash
python3 scripts/workers/ocr_worker.py --self-test
python3 scripts/workers/transcribe_worker.py --self-test
python3 scripts/workers/scrape_worker.py --self-test
python3 scripts/workers/image_gen_worker.py --self-test
```

### Blossom upload/fetch round-trip

`bitos-ai blossom` serves `GET /health`, `PUT /upload` (optional `X-SHA-256`
must match the body SHA-256, otherwise `400`; default 64 MiB cap, override with
`--max-upload-bytes`), `GET/HEAD/DELETE /{sha256}`; `--read-only` rejects writes.
Manual check (Linux: use `sha256sum`):

```bash
curl -fsS http://127.0.0.1:9095/health
printf 'bitos-blossom-smoke\n' > /tmp/bitos-blossom-smoke
SHA=$(shasum -a 256 /tmp/bitos-blossom-smoke | awk '{print $1}')
curl -fsS -X PUT --data-binary @/tmp/bitos-blossom-smoke \
  -H 'Content-Type: text/plain' -H "X-SHA-256: $SHA" \
  http://127.0.0.1:9095/upload
curl -fsS "http://127.0.0.1:9095/$SHA" | shasum -a 256   # must equal $SHA
```

Helper to upload a sample blob (used by the per-service commands below):

```bash
upload_blob() {
  python3 - "$1" "$BITOS_BLOSSOM_URL" <<'PY'
import hashlib, json, sys, urllib.request
payload = open(sys.argv[1], "rb").read()
base = sys.argv[2].rstrip("/")
digest = hashlib.sha256(payload).hexdigest()
req = urllib.request.Request(
    f"{base}/upload", data=payload, method="PUT",
    headers={"Content-Type": "application/octet-stream", "X-SHA-256": digest},
)
with urllib.request.urlopen(req, timeout=10) as response:
    descriptor = json.loads(response.read())
assert descriptor["sha256"] == digest
print(digest)
PY
}
```

### OCR — `ocr_worker.py` (Tesseract / PaddleOCR)

- Tesseract prerequisites: install `tesseract` with `lao`, `tha`, `eng`
  language data (macOS `brew install tesseract tesseract-lang`; Debian/Ubuntu
  `sudo apt-get install tesseract-ocr tesseract-ocr-lao tesseract-ocr-tha
  tesseract-ocr-eng`). Verify `tesseract --list-langs`.
- PaddleOCR is optional and heavy: `python3 -m pip install paddleocr paddlepaddle`
  only on hosts serving OCR, then use `--backend paddleocr`.
- Request `lang` values are `lo`, `th`, `en` (not `eng`); `format` is
  `markdown|json|text`. `--backend` is `stub|tesseract|paddleocr` (default
  `tesseract`).

```bash
python3 scripts/workers/ocr_worker.py --self-test

# Generate/choose a PNG with text, upload it, and build a kind: 5000 request.
IMG_SHA=$(upload_blob sample.png)
cat > /tmp/bitos-ocr-request.json <<EOF
{"id":"ocr-live-1","pubkey":"client-pubkey","kind":5000,"tags":[
  ["service","ocr"],["x","${IMG_SHA}"],
  ["param","lang","en"],["param","format","json"]
]}
EOF

# Live Blossom + stub (no OCR binary), then real Tesseract and PaddleOCR.
python3 scripts/workers/ocr_worker.py --backend stub \
  --blossom-url "$BITOS_BLOSSOM_URL" --request-file /tmp/bitos-ocr-request.json --pretty
python3 scripts/workers/ocr_worker.py --backend tesseract \
  --blossom-url "$BITOS_BLOSSOM_URL" --request-file /tmp/bitos-ocr-request.json --pretty
python3 scripts/workers/ocr_worker.py --backend paddleocr \
  --blossom-url "$BITOS_BLOSSOM_URL" --request-file /tmp/bitos-ocr-request.json --pretty

# Serve over the relay (requires BITOS_AI_NOSTR_NSEC in env)
python3 scripts/workers/ocr_worker.py --serve \
  --relay ws://192.168.2.9:8080 --backend tesseract \
  --blossom-url "$BITOS_BLOSSOM_URL"
```

Expect a `kind: 6000` event with `service=ocr`, `m=application/json`, content =
OCR result JSON, and `x` = SHA-256 of that JSON artifact; fetch
`$BITOS_BLOSSOM_URL/<x>` and confirm the bytes hash to `x`. Tesseract is invoked
as `tesseract <tmp.png> stdout -l <lao+tha+eng>` plus the same command with
`tsv`; a missing binary/language pack reports a clear error suggesting
`--backend stub`.

### Transcribe — `transcribe_worker.py` (whisper.cpp)

- Prerequisites: `whisper.cpp` binary (`whisper-cli` or `whisper.cpp` on
  `PATH`, or pass `--whisper-bin /path/to/whisper-cli`) and a GGML model
  (`--model /path/to/ggml-base.bin` or `WHISPER_MODEL`). The worker invokes
  `-m <model> -f <audio.wav> -l <lang> -oj -of <prefix>`; upload a WAV blob
  (no audio transcoding is performed).

```bash
python3 scripts/workers/transcribe_worker.py --self-test
AUDIO_SHA=$(upload_blob sample.wav)

python3 scripts/workers/transcribe_worker.py \
  --blossom-url "$BITOS_BLOSSOM_URL" \
  --audio-sha256 "$AUDIO_SHA" \
  --lang th --format srt --unit per_sec --amount-msats 2000 \
  --whisper-bin /path/to/whisper-cli --model /path/to/ggml-base.bin

python3 scripts/workers/transcribe_worker.py --serve \
  --relay ws://192.168.2.9:8080 \
  --blossom-url "$BITOS_BLOSSOM_URL" \
  --whisper-bin /path/to/whisper-cli --model /path/to/ggml-base.bin \
  --unit per_sec --amount-msats 2000
```

Expected single-shot output: JSON with `processing` and `partial` `kind: 7000`
templates plus a `result` `kind: 6000` event. Its `x` tag references the JSON
transcript artifact (fetch and SHA-256 verify); cost is
`ceil(amount_msats * duration_ms / 1000)` for `per_sec`, flat for
`per_request`, `0` for `free`. A request `unit` param must match `--unit`.
`--blossom-url` defaults to `http://localhost:3000`, so pass the `:9095` URL
explicitly when testing `bitos-ai blossom`.

### Scrape — `scrape_worker.py` (live HTTP allowlist + SSRF guard)

No external binary. `--allow-host` accepts exact hosts or `*.domain` patterns
(repeatable); when set, the target host must match. `--deny-host` rejects
matching hosts. The allowlist never disables the SSRF guard: loopback/private/
link-local/metadata (`169.254.169.254`) and other reserved ranges are always
blocked before fetching, redirects are revalidated/capped, and `ssrf_guard`
params only accept `strict`/`true`/`1` (or empty). Use a public host such as
`example.org` for a live fetch.

```bash
python3 scripts/workers/scrape_worker.py --self-test

python3 scripts/workers/scrape_worker.py \
  --url https://example.org/ --format markdown --allow-host example.org \
  --timeout 10 --max-bytes 2000000 --max-redirects 3

# Must fail (allowlist cannot unblock loopback/private addresses):
python3 scripts/workers/scrape_worker.py \
  --url http://127.0.0.1:8080/ --allow-host 127.0.0.1

python3 scripts/workers/scrape_worker.py --serve \
  --relay ws://192.168.2.9:8080 --allow-host example.org
```

Single-shot output JSON is `{url, format, sha256, bytes, content}`; `--format`
accepts `markdown`, `md`, or `json`. In results, `x` is the content SHA-256 and
`m` is `text/markdown` or `application/json`. Keep OS/container egress
isolation as defense in depth.

### Image generation — `image_gen_worker.py` (sd.cpp / ComfyUI / Flux)

`--backend` is `sd-cpp` (default executable `sd`, args `-p <prompt> [-n
<negative>] -W <w> -H <h> -s <seed> -o <out> [--steps <n>]`), `comfyui`
(default `comfyui-bridge`), or `flux` (default `flux-bridge`). The ComfyUI and
Flux bridges receive `--prompt --width --height --seed --format --output`
plus optional `--negative-prompt` / `--steps`. `--command` overrides the
executable (split with `shlex.split`), e.g. `--command "/path/to/sd"` or
`--command "python3 bridge.py"`. Verify the backend exists first (`command -v
sd`); missing executables fail with `backend command not found`. Use `--blossom`
(not `--blossom-url`) or `BITOS_BLOSSOM_URL` for this worker.

```bash
python3 scripts/workers/image_gen_worker.py --self-test

python3 scripts/workers/image_gen_worker.py --backend sd-cpp \
  --command /path/to/sd --blossom "$BITOS_BLOSSOM_URL" \
  --prompt "a red fox in snow" --negative-prompt "blurry" \
  --size 1024x1024 --seed 42 --format png --steps 20 --timeout 300

python3 scripts/workers/image_gen_worker.py --backend comfyui \
  --command "python3 /path/to/comfyui_bridge.py" --blossom "$BITOS_BLOSSOM_URL" \
  --prompt "a red fox in snow" --size 512x768 --format webp --steps 20

python3 scripts/workers/image_gen_worker.py --backend flux \
  --command "python3 /path/to/flux_bridge.py" --blossom "$BITOS_BLOSSOM_URL" \
  --prompt "a red fox in snow" --size 512x768 --format png

python3 scripts/workers/image_gen_worker.py --print-capability

python3 scripts/workers/image_gen_worker.py --serve \
  --relay ws://192.168.2.9:8080 --backend sd-cpp --command /path/to/sd \
  --blossom "$BITOS_BLOSSOM_URL"
```

`--request-json <file|->` accepts a `kind: 5000` event with non-empty `id`,
`["service","image-gen"]`, `["i","<prompt>","text"]`, and optional
`["param",...]` tags `negative_prompt`, `size` (`WIDTHxHEIGHT`), `seed`,
`format` (`png|webp`), `steps`. Output JSON includes `sha256`, `format`,
`width`, `height`, `seed`, and `blossom` (plus `result_event` for
`--request-json`). Fetch `GET $BITOS_BLOSSOM_URL/<sha256>` and recompute
SHA-256 before use.

### Security and edge-build constraints

- **Never pass or log `nsec`:** prefer `BITOS_AI_NOSTR_NSEC` (or
  `BITOS_NOSTR_NSEC`) from a secret manager; avoid `--nsec` in argv/history.
  The smoke script never reads a key, and `nostr_common.py` never prints key
  material.
- **Keep payloads Blossom-referenced:** OCR images/artifacts, transcribe
  audio/transcripts, and image-gen images travel via Blossom with SHA-256
  verification in both directions; scrape results are bounded text/JSON with
  their hash in `x`. Do not embed large blobs in Nostr events or log decrypted
  private prompts.
- **No heavy deps in core/edge:** sidecars and external backends remain outside
  the Cargo workspace; verify the lightweight edge build still compiles with
  `cargo check -p bitos-ai-cli --no-default-features --features "cpu,simd,q8,q4,lan-mdns,nostr,idle-guard"`.

Limitations: `--self-test` and `smoke_live.sh` need only Python 3.9+, a
running `bitos-ai blossom` (built with `http`), and a reachable relay. External
binaries (Tesseract/PaddleOCR, `whisper-cli` + GGML model, `sd` or ComfyUI/Flux
bridges) and outbound internet for the live scrape fetch are environment
prerequisites, not bundled or installed by these checks; missing prerequisites
fail clearly at the relevant command.

---

## 9. Packaging, Installation & Support Bundles (T-12.11 / T-12.12)

Build and inspect a local release artifact:

```bash
make build-release
./target/release/bitos-ai --version          # version + commit/target/profile/features
./target/release/bitos-ai info --json        # includes build metadata
TARGET=$(rustc -vV | awk '/^host:/ {print $2}') OUT_DIR=dist scripts/package-release.sh
tar -tzf dist/bitos-ai-$TARGET.tar.gz        # binary, config, man page, systemd unit, completions
```

Install from GitHub releases with checksum verification (defaults to
`$HOME/.local`; use `PREFIX=/usr/local` for a system install):

```bash
curl -fsSL https://raw.githubusercontent.com/bitoslabs/bitos-ai/main/scripts/install.sh | bash
# or: scripts/install.sh --prefix "$HOME/.local" --version v0.1.0
```

Shell completions and documentation:

```bash
bitos-ai completion bash > ~/.local/share/bash-completion/completions/bitos-ai
bitos-ai completion zsh  > ~/.zfunc/_bitos-ai
/usr/bin/man ./docs/man/bitos-ai.1
```

Container and systemd deployment:

```bash
docker build -t bitos-ai .
docker run --rm -p 8080:8080 -v bitos-data:/var/lib/bitos-ai bitos-ai
# Docker image runs as uid/gid 10001, exposes 8080, healthcheck hits /health/live.

sudo useradd --system --home-dir /var/lib/bitos-ai --create-home --shell /usr/sbin/nologin bitos
sudo install -m 0755 target/release/bitos-ai /usr/local/bin/bitos-ai
sudo install -m 0644 deploy/bitos-ai.service /etc/systemd/system/bitos-ai.service
sudo install -Dm 0644 configs/default.toml /etc/bitos-ai/config.toml
sudo systemctl daemon-reload && sudo systemctl enable --now bitos-ai
```

Redacted diagnostics bundle (safe to attach to issue reports; excludes secrets,
API keys, `nsec`, TLS keys, model weights, adapters, tokenizers, and logs):

```bash
./target/debug/bitos-ai doctor --bundle /tmp/bitos-ai-support.tar.gz
./target/debug/bitos-ai doctor --json --bundle   # default path: bitos-ai-support-bundle.tar.gz
tar -tzf /tmp/bitos-ai-support.tar.gz            # README.txt, manifest.json, doctor.json, config.json, environment.json, models.json
```

Compatibility policy and migration checks (`registry.json` v1 -> v2, `.btq`
v1/v2, `.btla` v1, `.gguf` v2/v3) are documented in `docs/COMPATIBILITY.md` and
covered by tests in `bitos-ai-model` and `bitos-ai-cli`:

```bash
cargo test -p bitos-ai-model registry::tests
cargo test -p bitos-ai-model external::tests
cargo test -p bitos-ai-cli cmd_quantize
cargo test -p bitos-ai-net lora_swarm
cargo test -p bitos-ai-cli support_bundle
```
