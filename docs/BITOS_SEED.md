# BitOS Seed — Model Family & Dataset Card

**BitOS Seed** is the small-language-model family of **BitOS Intelligence**:
open, local-first, native Rust, focused on Lao–Thai–English business,
agriculture, commerce, and service workflows (POS, ERP, CRM, Pharmacy, Garden,
Marketplace).

> Model family name: **BitOS Seed** ("a seed of Intelligence that grows into
> many capabilities"). Project name remains **BitOS Intelligence** (`bitos-ai`).

---

## 1. Model Family

Internal CLI presets (`--preset nano|small|base|large`) remain unchanged and
are **not** public tier names. Public BitOS Seed model IDs follow
[`docs/MODEL_FAMILY_PLAN.md`](MODEL_FAMILY_PLAN.md):

| Public tier | Canonical model ID | Legacy label | Current local alias | CLI preset | Actual params | Status |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| **Nano** | `bitos-seed-nano` | Seed-10M | `seed` | `nano` | 12,913,920 | **Active** (`seed` v0.1.0) |
| Mini | `bitos-seed-mini` | Seed-30M | — | custom dims | ~30M target | Planned |
| Small | `bitos-seed-small` | Seed-50M | — | custom dims | ~50M target | Planned |
| Base | `bitos-seed-base` | Seed-125M | — | `small` (114.2M) | ~125M target | Planned |
| Instruct | `bitos-seed-instruct` | Seed-125M-Instruct | — | `small` + SFT | ~125M | Planned |
| THLA | `bitos-seed-thla` | Seed-125M-THLA | — | custom + SFT | ~125M | Planned (Thai + Lao) |

Note: the built-in `small` preset is ~114.2M params (the Seed Base target),
while the `nano` preset is the current 12.9M Seed Nano model. Parameter counts
are metadata, not part of canonical IDs. The working checkpoint is registered
by the short local model ID **`seed`** (renamed from `lao-nano-1` and
`bitos-seed-10m`); domain models use `bitos-seed-<domain>` from
`docs/MODEL_FAMILY_PLAN.md`.

Tier configs for the planned sizes are provided (omit `--preset` when passing
`--config` so custom dimensions apply):
- `configs/bitos-seed-mini.toml` — ~30M (30,075,200 params)
- `configs/bitos-seed-small.toml` — ~50M (50,055,552 params)
- `configs/bitos-seed-base.toml` — ~125M (125,264,640 params)

---

## 2. Model Card — BitOS Seed Nano (v0.1.0, id `seed`)

| Field | Value |
| :--- | :--- |
| **Model name** | BitOS Seed Nano (legacy label: Seed-10M; canonical ID: `bitos-seed-nano`) |
| **Model ID** | `seed` (local store alias; registered and set as default) |
| **Version** | `0.1.0` |
| **Architecture** | Decoder-only Transformer (RoPE, GQA, SwiGLU, RMSNorm) |
| **Dimensions** | `d_model=256`, `n_layers=6`, `n_heads=8`, `n_kv_heads=4`, `ffn_dim=768`, `max_seq_len=512`, `tie_embeddings=true` |
| **Vocabulary** | 32,000 (byte-level BPE, `data/tokenizer_lao.json`) |
| **Parameters** | 12,913,920 |
| **Precision** | F32 |
| **Weights file** | `data/seed.safetensors` (51,662,243 bytes) |
| **Weights SHA-256** | `258613377b92d1680b3220bc6fb754a619f1d20cb2c37517987dee00bba6c73b` |
| **Tokenizer SHA-256** | `cc3d55bf751dc8a139716a982132f678d9609565827aa4f4b0a3f84d64e428b7` |
| **Base checkpoint** | `data/archive/seed-nano-base.safetensors` |
| **Training stage** | SFT on BitOS Seed Dataset v0.1.0 (165 records, 9 domains) + focused identity SFT pass (20 `general_instruct` records) |
| **SFT config** | Base: 314 steps, LR `1e-4` → `1e-5` cosine, warmup 20, wd 0.01, clip 1.0 · Identity: 300 steps, LR `5e-4` → `5e-5` cosine, warmup 20 |
| **Training result** | Base loss `11.6350 → 6.1322` (314 steps, ~257.7 s); identity pass loss `3.4805 → 0.6299` (300 steps, ~192.8 s, Mac M1) |
| **Identity fix** | Legacy `LaoNano (lao-nano-1)` output removed; greetings/name questions now answer as **BitOS Seed** |
| **Weights license** | Apache-2.0 (see `docs/adr/ADR.md` ADR-006) |
| **Dataset license** | CC0-1.0 (BitOS Seed Dataset v0.1.0 synthetic starter examples) |
| **Provenance** | BitOS Seed Dataset v0.1.0 (CC0-1.0 synthetic); SFT from `data/archive/seed-nano-base.safetensors` + BitOS Seed identity SFT pass; built by BitOS Intelligence |

**Intended use**
- Small local assistant experiments for Lao, Thai, and English domain Q&A.
- Pipeline validation for tokenizer, SFT chat template, quantization, local chat/serve, and Hub distribution.

**Limitations & safety**
- Identity/greetings are now trained, but general domain generation is still
  early: non-identity prompts can produce repetition or imperfect Thai/Lao
  spelling; more SFT steps/data are needed before relying on chat quality.
- The seed dataset is **synthetic starter data** (`needs_human_review`), not a
  production knowledge base; do not treat outputs as authoritative agronomic,
  veterinary, legal, tax, or regulatory advice.
- Pharmacy content covers **inventory and store operations only** — not
  clinical guidance, diagnosis, or prescribing instructions. Drug information
  requires cited, verified sources and qualified professionals.
- 165 SFT records is tiny; this checkpoint must not be used to claim general capability.
- Evaluation split `evaluation/seed_eval.jsonl` (12 records) is held out and
  must never be included in training.

---

## 3. BitOS Seed Dataset v0.1

Source pack: `datasets/lao/` (`manifest.json`, `README.md`, `VALIDATION_REPORT.md`).
Prepared training package: `data/bitos_seed/v0.1/` (generated by
`scripts/build_bitos_seed_dataset.py`).

### Domain taxonomy (proposed shares from `log/idea-model.md`)

| Domain | Target share | SFT records | Pretrain lines (non-empty) | Canonical file |
| :--- | ---: | ---: | ---: | :--- |
| Garden | 20% | 19 | 38 | `sft/garden.jsonl`, `pretrain/garden.txt` |
| Farmer | 15% | 20 | 40 | `sft/farmer.jsonl`, `pretrain/farmer.txt` |
| Farm / Livestock | 15% | 20 | 40 | `sft/livestock.jsonl`, `pretrain/livestock.txt` |
| Live Commerce | 15% | 22 | 44 | `sft/live_commerce.jsonl`, `pretrain/live_commerce.txt` |
| Marketplace | 15% | 22 | 44 | `sft/marketplace.jsonl`, `pretrain/marketplace.txt` |
| Pharmacy | 20% | 25 | 50 | `sft/pharmacy.jsonl`, `pretrain/pharmacy.txt` |
| Business (POS/ERP/CRM) | extra | 9 | 18 | `sft/business.jsonl`, `pretrain/business.txt` |
| General Instruct / identity | extra | 20 | 40 | `sft/general_instruct.jsonl`, `pretrain/general_instruct.txt` |
| Thai–Lao | extra | 8 | 16 | `sft/thai_lao.jsonl`, `pretrain/thai_lao.txt` |
| **Total** | | **165** | **330** | |

- Languages (SFT records): Lao `lo` 57, Thai `th` 55, English `en` 53.
- Evaluation holdout: 12 records, no ID overlap with SFT; evaluation question/answer
  lines are excluded from the pretraining corpus (`pretrain_eval_lines_excluded`
  in `manifest.json`), and both SFT and evaluation records use the canonical
  system prompt (`You are BitOS Seed, a helpful local-first AI assistant from
  BitOS Intelligence.`).
- Metadata domains and evaluation domains are normalized to canonical taxonomy
  names (`farm → livestock`, `live → live_commerce`, `market → marketplace`);
  source files are left untouched and copied into the canonical package.
- Canonical package: `data/bitos_seed/v0.1/train/sft_train.jsonl` (165 records)
  and `data/bitos_seed/v0.1/train/pretrain.txt` (330 lines, 45,768 bytes).
- After `data prepare` on the pretrain text: raw=330 docs, kept=294 docs →
  **8,925 tokens**, shard `data/shards/bitos_seed_v0.1/train.bin` (35,840 bytes,
  content SHA-256 `95e0a3de26e416c4cc6c33261a7aecab0cf017ae8cded3f0eb1a75bfc42b409e`).

### JSONL schema (chat messages)

```json
{
  "id": "seed-v0.1-farm-001",
  "messages": [
    {"role": "system", "content": "You are BitOS Seed, a helpful local-first AI assistant from BitOS Intelligence."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "metadata": {
    "domain": "farm",
    "language": "lo",
    "source_type": "synthetic_seed",
    "license": "CC0-1.0",
    "dataset_version": "0.1.0",
    "review_status": "needs_human_review"
  }
}
```

The SFT loader requires a **single** JSONL file with a `messages` array
(`train/sft_train.jsonl`); passing a directory bypasses the chat parser.
The CLI default system prompt (`crates/bitos-ai-cli/src/chat.rs`) is
`You are BitOS Seed, a helpful local-first AI assistant from BitOS Intelligence.`
(model **BitOS Seed**, project **BitOS Intelligence**). The canonical build
script normalizes all SFT records to this exact system prompt so training and
chat inference share the same prefix.

### Build the canonical package

```bash
python3 scripts/build_bitos_seed_dataset.py
# writes data/bitos_seed/v0.1/{sft,pretrain,train,evaluation,manifest.json}

./target/release/bitos-ai data prepare \
  --input data/bitos_seed/v0.1/train/pretrain.txt \
  --output data/shards/bitos_seed_v0.1 \
  --tokenizer data/tokenizer_lao.json --lang en,th,lo --dedup off
```

### Data quality audit

`scripts/seed_data_audit.py` verifies schema/roles, canonical system prompts,
required metadata/license/review fields, manifest counts and SHA-256 hashes,
duplicate/near-duplicate training examples, train/eval ID/text/near-duplicate
leakage, pretrain/eval overlap, core-domain balance, language coverage, and
eval domain gaps. `--fail-on-warnings` turns warnings into a non-zero CI gate;
`--self-test` validates the audit offline.

```bash
python3 scripts/seed_data_audit.py --dataset data/bitos_seed/v0.1 \
  --output /tmp/seed-audit.json --markdown /tmp/seed-audit.md
make seed-audit-selftest
make seed-audit
```

Current audit status: **PASS** (0 errors, 4 warnings): `garden` SFT share 14.8%
vs 20% target, missing eval coverage for `business`/`general_instruct`/`thai_lao`,
177 records still `needs_human_review`, and one near-duplicate training pair
(`business-004`/`market-002`). These are tracked Phase 1 review items.

### Human / native-speaker review kit

`scripts/seed_review_kit.py` exports the audited dataset into an editable
spreadsheet/JSONL queue and imports review decisions without mutating the
canonical package:

```bash
python3 scripts/seed_review_kit.py export \
  --dataset data/bitos_seed/v0.1 --output-dir data/seed_review

# Reviewers fill decision (approve | needs_edit | reject), reviewer, notes,
# and optional single-turn edited_user / edited_assistant columns.

python3 scripts/seed_review_kit.py import \
  --dataset data/bitos_seed/v0.1 \
  --input data/seed_review/review.csv \
  --output-dir data/seed_review/merged

make seed-review-selftest
make seed-review-export
make seed-review-import
```

- `export` writes `review.csv` (UTF-8 for spreadsheets), `review.jsonl`,
  `README.md`, and a hash/audit manifest; audit flags (near-duplicate/leakage)
  are attached to the affected rows. Existing outputs require `--force`.
- `import` validates record IDs, `record_sha256` freshness, and decisions; it
  applies `edited_user`/`edited_assistant`, updates
  `metadata.review_status`/`reviewed_by`/`review_notes`, writes reviewed
  `sft_train.jsonl`/`seed_eval.jsonl` copies (rejected records excluded and
  archived in `rejected.jsonl`), and emits `review_report.json`/`review_decisions.jsonl`.
- Current exported queue: 177 records (165 SFT + 12 eval), with the 2
  near-duplicate rows flagged; actual native-speaker approval is still pending.

---

## 4. Training Recipes

### SFT (current `seed` checkpoint — two stages)

```bash
# 1) Base SFT on the seed training set (from archived base)
./target/release/bitos-ai --config configs/mac-m1.toml train \
  --stage sft --preset nano \
  --resume data/archive/seed-nano-base.safetensors \
  --data data/bitos_seed/v0.1/train/sft_train.jsonl \
  --tokenizer data/tokenizer_lao.json \
  --max-steps 314 --lr 1e-4 --min-lr 1e-5 --warmup-steps 20 \
  --eval-every-steps 0 \
  --output data/seed-stage1.safetensors

# 2) Focused identity SFT (removes legacy LaoNano/lao-nano-1 output)
./target/release/bitos-ai --config configs/mac-m1.toml train \
  --stage sft --preset nano \
  --resume data/seed-stage1.safetensors \
  --data data/bitos_seed/v0.1/sft/general_instruct.jsonl \
  --tokenizer data/tokenizer_lao.json \
  --max-steps 300 --lr 5e-4 --min-lr 5e-5 --warmup-steps 20 \
  --eval-every-steps 0 \
  --output data/seed.safetensors
```

### SFT/LoRA recipe sweep

`scripts/seed_sft_experiment.py` runs deterministic SFT/LoRA candidate recipes
from a checkpoint over the cleaned SFT split, gates each candidate on
`evaluation/seed_eval.jsonl`, ranks by mean NLL/perplexity, and saves the best
checkpoint (`<work-dir>/best.safetensors`). Recipes use
`name:mode:steps:lr:warmup[:rank:alpha:dropout]` (mode `full` or `lora`):

```bash
python3 scripts/seed_sft_experiment.py --self-test
python3 scripts/seed_sft_experiment.py run \
  --base-model data/seed.safetensors \
  --work-dir data/seed_experiments --gate-min-records 12

make seed-sft-experiment-selftest
make seed-sft-experiment SFT_EXPERIMENT_ARGS="--gate-min-records 12"
```

**Latest sweep (3 default LoRA candidates, 12 held-out records):**

| Candidate | Steps | LR | Mean NLL | Perplexity | Gate |
| :--- | ---: | ---: | ---: | ---: | :--- |
| baseline `seed` | — | — | 9.3786 | 11,832.87 | pass |
| `lora_20_lr5e-5` | 20 | 5e-5 | 9.3457 | 11,449.68 | pass |
| `lora_20_lr1e-4` | 20 | 1e-4 | **9.3104** | **11,052.74** | pass |
| `lora_40_lr5e-5` | 40 | 5e-5 | 9.3140 | 11,092.21 | pass |

The best candidate is saved to `data/seed_experiments/best.safetensors` and is
not promoted over the canonical `data/seed.safetensors` automatically; use
`--promote-to <path>` or build its manifest with `scripts/seed_checkpoint.py`.

### Instruct SFT pipeline (`bitos-seed-instruct`)

`scripts/seed_instruct_pipeline.py` runs the same two-stage recipe (base SFT →
focused identity SFT), verifies the base checkpoint/dataset/tokenizer hashes,
gates the final checkpoint, and writes a `bitos-ai.seed-checkpoint-manifest.v1`
manifest with a canonical `bitos-seed-instruct` ID and Hub publish plan:

```bash
python3 scripts/seed_instruct_pipeline.py run \
  --base-model data/checkpoints/bitos-seed-base.safetensors --tier base \
  --model-id bitos-seed-instruct --version 0.1.0 \
  --sft-max-steps 314 --identity-max-steps 300 \
  --gate-min-records 12 \
  --work-dir data/seed_instruct/bitos-seed-instruct

# Or via Make targets
make seed-instruct-selftest
make seed-instruct INSTRUCT_BASE_MODEL=data/seed.safetensors INSTRUCT_TIER=nano
make seed-instruct-publish INSTRUCT_ARGS="--relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run"
```

Use `--skip-identity` for a single-stage SFT run or `--skip-train` to gate and
manifest an existing `stage1.safetensors`/`instruct.safetensors` pair.

### THLA Thai+Lao specialization (`bitos-seed-thla`)

`scripts/seed_thla_pipeline.py` curates Thai/Lao-only SFT and held-out splits
from the audited package (currently 112 SFT / 6 eval records), fine-tunes
`bitos-seed-thla` from a base checkpoint, runs the held-out gate on the
curated Thai/Lao eval records, and writes a canonical-ID manifest with Hub
publish plan:

```bash
python3 scripts/seed_thla_pipeline.py run \
  --base-model data/checkpoints/bitos-seed-base.safetensors --tier base \
  --model-id bitos-seed-thla --version 0.1.0 --languages lo,th \
  --max-steps 314 --gate-min-records 6 \
  --work-dir data/seed_thla/bitos-seed-thla

make seed-thla-selftest
make seed-thla THLA_BASE_MODEL=data/seed.safetensors THLA_TIER=nano
make seed-thla-publish THLA_ARGS="--relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run"
```

### Pretraining on the seed text shard

```bash
./target/release/bitos-ai --config configs/mac-m1.toml train \
  --stage pretrain --preset nano \
  --data data/shards/bitos_seed_v0.1/train.bin \
  --tokenizer data/tokenizer_lao.json \
  --max-steps 100 --batch-size 8 --grad-accum-steps 1 \
  --lr 3e-4 --warmup-steps 20 --eval-every-steps 0 \
  --output /tmp/bitos-seed-pretrain-smoke.safetensors
```

> Keep `--eval-every-steps 0` for short runs: a non-zero value runs full
> validation at the final step, and `mac-m1.toml`'s default `warmup_steps=200`
> is too long for a 100-step run (override with `--warmup-steps 20`).

### Register / use the model

```bash
./target/release/bitos-ai model import data/seed.safetensors \
  --id seed --version 0.1.0 \
  --architecture transformer-decoder --license Apache-2.0 \
  --provenance "BitOS Seed Dataset v0.1.0 (CC0-1.0 synthetic); SFT from data/archive/seed-nano-base.safetensors; built by BitOS Intelligence" \
  --tokenizer data/tokenizer_lao.json --force \
  --tag bitos-seed --tag seed-10m --tag nano --tag seed --tag lo --tag th --tag en --tag sft

./target/release/bitos-ai model default seed
./target/release/bitos-ai model show seed
./target/release/bitos-ai chat --mode local --model seed --max-tokens 64
```

---

## 5. Held-Out Evaluation Gate

`evaluation/seed_eval.jsonl` is scored by `bitos-ai eval --gate`: the prompt
(system/user turns) is encoded with the shared chat template and the final
assistant reference turn is evaluated teacher-forced for held-out NLL and
perplexity, with per-language and per-domain breakdowns. Non-zero exit on any
threshold violation makes it suitable for CI/training gates.

```bash
./target/release/bitos-ai eval \
  --model data/seed.safetensors \
  --tokenizer data/tokenizer_lao.json \
  --suite ppl --gate \
  --gate-dataset data/bitos_seed/v0.1/evaluation/seed_eval.jsonl \
  --gate-max-loss 9.7 --gate-max-ppl 15000 --gate-min-records 12 \
  --output /tmp/seed-eval-gate.json
```

**Baseline (`seed` v0.1.0, 12 records / 580 reference tokens):** mean NLL
`9.3786`, perplexity `11,832.87` (evaluation prompts now use the canonical
SFT/chat system prompt; earlier mismatched eval prompt inflated the baseline to
NLL `9.6111` / ppl `14,929.46`).

| Language | Samples | Mean NLL | Perplexity |
| :--- | ---: | ---: | ---: |
| `en` | 6 | 9.5369 | 13,861.62 |
| `lo` | 2 | 10.2846 | 29,277.71 |
| `th` | 4 | 9.0051 | 8,144.11 |

The thresholds above are a conservative ratchet for regressions; tighten them
as SFT/data quality improves.

---

## 6. Checkpoint Provenance & Publishing

`scripts/seed_checkpoint.py` verifies the checkpoint weights, tokenizer, and
dataset package SHA-256 hashes, runs the held-out evaluation gate, and writes a
`bitos-ai.seed-checkpoint-manifest.v1` provenance manifest containing the
embedded model config, parameter count, training metadata, gate report,
canonical/global IDs (`bitos-seed-<tier>` / `bitoslabs/bitos-seed-<tier>`),
and a ready-to-run `hub publish` plan:

```bash
python3 scripts/seed_checkpoint.py manifest \
  --weights data/seed.safetensors \
  --tokenizer data/tokenizer_lao.json \
  --model-id bitos-seed-nano --tier nano --version 0.1.0 \
  --gate-min-records 12 --gate-max-loss 9.7 --gate-max-ppl 15000 \
  --output data/checkpoints/bitos-seed-nano-0.1.0.manifest.json

# Dry-run or execute Blossom/Nostr publication (publisher nsec stays in env)
BITOS_AI_NOSTR_NSEC=nsec1... python3 scripts/seed_checkpoint.py publish \
  --manifest data/checkpoints/bitos-seed-nano-0.1.0.manifest.json \
  --relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run

# Makefile equivalents
make seed-checkpoint-selftest
make seed-checkpoint RELEASE=1 \
  CHECKPOINT_ARGS="--gate-min-records 12 --gate-max-loss 9.7 --gate-max-ppl 15000"
make seed-checkpoint-publish CHECKPOINT_ARGS="--relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run"
```

- Add `--register` to the manifest command to also import the verified checkpoint
  into the local model store under its canonical ID.
- `publish` re-verifies the manifest's weights/tokenizer hashes and refuses to
  publish a checkpoint whose held-out gate did not pass (override only for
  non-production experiments with `--allow-failed-gate`).
- Quantized `.btq` artifacts keep the same canonical model ID; the script
  derives the `q8_0`/`q4_0`/`q4_k` label from the `.btq` header and records it
  in metadata/tags. `scripts/seed_quantize_pipeline.py` generates and gates the
  variants (see below).
- The contributor `nsec` is passed to `hub publish` only via
  `BITOS_AI_NOSTR_NSEC` / `--nsec` and is never printed or written into the
  manifest. Weights are uploaded to Blossom and referenced by SHA-256; only
  the signed kind `31995` manifest goes to Nostr relays.

### Quantized `.btq` variants

```bash
python3 scripts/seed_quantize_pipeline.py run \
  --weights data/seed.safetensors \
  --tokenizer data/tokenizer_lao.json \
  --model-id bitos-seed-nano --tier nano --version 0.1.0 \
  --methods q8_0,q4_0,q4_k --gate-min-records 12 \
  --work-dir data/seed_quantized/bitos-seed-nano
```

Each variant keeps the canonical model ID (`bitos-seed-nano`) and records its
quantization in metadata/tags, has a per-variant `manifest.json` compatible
with `scripts/seed_checkpoint.py publish`, and is evaluated with the held-out
gate. Seed Nano results (12 records / 580 reference tokens; dense baseline NLL
`9.3786`, ppl `11,832.87`):

| Variant | Bytes | Compression | Mean NLL | Perplexity |
| :--- | ---: | ---: | ---: | ---: |
| `q8_0` | 13,735,568 | 3.76× | 9.3764 | 11,806.55 |
| `q4_0` | 7,280,272 | 7.1× | 9.3935 | 12,009.53 |
| `q4_k` | 7,280,272 | 7.1× | 9.3845 | 11,902.40 |

### Dataset release archive & Hub manifest

`scripts/seed_dataset_release.py` builds a deterministic `.tar.gz` of the
canonical dataset package (22 files, fixed mtime/uid/gid), runs the data audit,
and writes a `bitos-ai.seed-dataset-release-manifest.v1` manifest with per-file
checksums and a `hub publish --kind dataset` plan for
`bitoslabs/bitos-seed-dataset@0.1.0`:

```bash
python3 scripts/seed_dataset_release.py build \
  --dataset data/bitos_seed/v0.1 --output-dir data/seed_dataset_release

# Preview the publish command; actual publish is blocked while audit warnings
# remain (currently 4: review coverage/balance/eval-domain warnings) unless
# --allow-audit-warnings is explicitly passed for a non-production experiment.
python3 scripts/seed_dataset_release.py publish \
  --manifest data/seed_dataset_release/release-manifest.json \
  --relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run

make seed-dataset-release-selftest
make seed-dataset-release
make seed-dataset-release-publish DATASET_RELEASE_ARGS="--relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run"
```

- Archive rebuilds are byte-identical; extraction verifies every member
  SHA-256 against the release manifest.
- `publish` re-verifies archive bytes/hash/contents and the dataset manifest
  hash before invoking `hub publish`; the publisher `nsec` stays in
  `BITOS_AI_NOSTR_NSEC` and is never printed or recorded.
- Dataset release publication remains pending human review (see review kit
  above); `--allow-audit-warnings` is only for non-production experiments.

---

## 7. Next Steps

1. Continue SFT (`seed` is still an early checkpoint) and add reviewed,
   licensed content for all domains; preserve source metadata (ADR-006).
2. Human review and language-quality pass on the synthetic seed examples
   (`scripts/seed_review_kit.py` export/import workflow; 177 records queued).
3. Scale domain pretraining with real corpora (`data/corpus/topics/`) before
   SFT, and gate every checkpoint with `bitos-ai eval --gate` on
   `evaluation/seed_eval.jsonl`.
4. Run `scripts/seed_checkpoint.py manifest` / `publish` and
   `scripts/seed_dataset_release.py` for published checkpoints and the dataset
   release archive over Blossom/Hub (hosted relay and Blossom publication still
   pending actual reviewed releases).
