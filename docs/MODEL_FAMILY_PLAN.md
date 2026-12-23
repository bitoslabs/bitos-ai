# BitOS Seed — Model Family Naming & Roadmap Plan

**Status:** Active plan (English). Source notes: `log/idea-model.md` and
`log/name-models.md` (Thai). Product/dataset details: `docs/BITOS_SEED.md`.

This document defines how BitOS names, versions, registers, and evolves its
open-source model family so that models from ~10M to 1B+ parameters and multiple
domains share one stable brand and naming scheme.

---

## 1. Brand Hierarchy

| Level | Name | Meaning |
| :--- | :--- | :--- |
| Company / ecosystem | **BitOS** | Umbrella brand |
| AI infrastructure / project | **BitOS Intelligence** (`bitos-ai`) | Local-first Rust AI stack |
| Open-source model family | **BitOS Seed** | Small AI. Growing Intelligence. |
| Base models | `bitos-seed-<tier>` | Foundation checkpoints by size tier |
| Chat / instruct models | `bitos-seed-instruct` | Instruction-tuned assistant |
| Domain models | `bitos-seed-<domain>` | Domain fine-tunes / adapters of Seed |

Rationale: keep one durable public family name ("BitOS Seed") while model size,
capability, and domain grow. Names describe role and capability, not a fixed
parameter count, so a tier can be retrained larger later without a rebrand.

---

## 2. Naming Rules

1. **Model IDs are lowercase kebab-case:** `bitos-seed-nano`,
   `bitos-seed-instruct`, `bitos-seed-live-commerce`.
2. **Do not put raw parameter counts in canonical IDs** (e.g. `-10m`, `-125m`).
   Parameter count is metadata (`params`) reported by the registry/model card.
   Legacy `Seed-10M`-style labels may appear in prose as approximate tier names.
3. **Version is separate from ID** using SemVer: `bitos-seed-nano` v0.1.0.
4. **Quantization does not change the model ID.** `.btq` artifacts keep the
   same ID plus quantization metadata/tags (`q8_0`, `q4_0`, `q4_k`) and a
   `.btq` file extension/suffix.
5. **SFT / LoRA adapters** use the `instruct` or domain suffix and record their
   base model in provenance; adapter files stay `.btla` with adapter IDs.
6. **Local aliases are allowed** for developer convenience (e.g. the current
   store entry `seed`), but published/Hub artifacts use the canonical ID.
7. **Domain suffixes must match the dataset taxonomy** (Section 4) so data,
   model, and evaluation names line up.

### Global Model ID Standard

Two identifiers are derived from one canonical name:

| Scope | Format | Example | Rules |
| :--- | :--- | :--- | :--- |
| Local CLI / model store | `bitos-seed-<tier>[-<variant>]` | `bitos-seed-nano` | No slash; lowercase ASCII kebab-case; matches `validate_model_id` (`[A-Za-z0-9._-]`, max 128 chars) |
| Global Hub / repo | `bitoslabs/bitos-seed-<tier>[-<variant>]` | `bitoslabs/bitos-seed-nano` | Namespaced with the `bitoslabs` owner; immutable once published |

- **Version is not part of the ID:** use `@0.1.0` in Hub references and
  SemVer metadata in the registry (`bitoslabs/bitos-seed-nano@0.1.0`).
- **Tier-qualified IDs are canonical for global use:**
  `bitos-seed-<tier>` (base), `-instruct` (chat/business),
  `-thai-lao` (THLA), and `-<domain>` (domain fine-tunes). Short shorthands
  (`bitos-seed-instruct`, `bitos-seed-garden`, local `seed`) are allowed only
  as aliases when the tier is unambiguous.
- **Never include** parameter counts (`-10m`), version, precision, or
  quantization (`-q4_k`) in the ID; keep those in metadata/tags/filenames.
- **Do not publish `latest` as an ID.** Use explicit versions + SHA-256.
- **Current model mapping:** local store alias `seed` = canonical
  `bitos-seed-nano` = global `bitoslabs/bitos-seed-nano` v0.1.0
  (`25861337…`). Register `bitos-seed-nano` locally before/with the first
  public release and keep `seed` as a compatibility alias.

---

## 3. Size Tiers

Public tiers follow `log/name-models.md` (`nano → mini → small → base`);
legacy `log/idea-model.md` labels map onto them:

| Public tier | Canonical model ID | Legacy label | Target params | CLI preset | Status |
| :--- | :--- | :--- | ---: | :--- | :--- |
| Nano | `bitos-seed-nano` | Seed-10M | ~10–15M (current: 12,913,920) | `nano` | **Active (v0.1.0)**; local store alias `seed` |
| Mini | `bitos-seed-mini` | Seed-30M | ~30M | custom dims | Planned |
| Small | `bitos-seed-small` | Seed-50M | ~50M | custom dims | Planned |
| Base | `bitos-seed-base` | Seed-125M | ~125M | `small` (114.2M built-in) | Planned |
| Instruct | `bitos-seed-instruct` | Seed-125M-Instruct | ~125M base + SFT | `small` + SFT | Planned (business assistant / chat) |
| THLA | `bitos-seed-thla` | Seed-125M-THLA | ~125M base + TH/LO corpus | custom + SFT | Planned (Thai + Lao specialization) |

**Important CLI caveat:** internal `--preset` names are legacy and do **not**
match public tier names:

| CLI preset | Params | Maps to public tier |
| :--- | ---: | :--- |
| `nano` | 12,913,920 | BitOS Seed Nano |
| `small` | 114,200,000 (approx.) | BitOS Seed Base (~125M) |
| `base` | 465,700,000 (approx.) | Larger planned tier (not in current Seed plan) |
| `large` | 1,150,000,000 (approx.) | Future large/scale tier |

Do not rename the CLI presets yet (scripts and tests depend on them); use
canonical model IDs in user-facing docs, Hub manifests, and model store
entries. Preset renaming can be a later compatibility task with aliases.

### Tier config files (`configs/bitos-seed-*.toml`)

Custom `[model]` configs define the larger tiers without touching CLI preset
names. Pass `--config <file>` and omit `--preset` so the custom dimensions and
auto-computed `ffn_dim = default_swiglu_hidden_dim(d_model, 256)` apply:

| Public tier | Config file | `d_model` | `n_layers` | `n_heads` / `n_kv_heads` | `max_seq_len` | `ffn_dim` | Parameters |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| Mini (~30M) | `configs/bitos-seed-mini.toml` | 320 | 16 | 8 / 2 | 512 | 1,024 | 30,075,200 |
| Small (~50M) | `configs/bitos-seed-small.toml` | 384 | 24 | 12 / 4 | 1024 | 1,024 | 50,055,552 |
| Base (~125M) | `configs/bitos-seed-base.toml` | 768 | 16 | 12 / 4 | 2048 | 2,048 | 125,264,640 |

All three use `vocab_size = 32000`, `rope_theta = 10000`, and
`tie_embeddings = true`; the config test verifies validation and parameter
counts against the target scales.

---

## 4. Domain Models

Domain fine-tunes/adapters use the same 9-domain taxonomy as the BitOS Seed
Dataset v0.1 (`scripts/build_bitos_seed_dataset.py`):

| Domain model ID | Dataset domain | Legacy/short alias | Purpose |
| :--- | :--- | :--- | :--- |
| `bitos-seed-garden` | `garden` | — | Garden / crop operations |
| `bitos-seed-farmer` | `farmer` | — | Farm planning, costs, sales |
| `bitos-seed-livestock` | `livestock` | `farm` | Livestock and aquaculture |
| `bitos-seed-live-commerce` | `live_commerce` | `live` | Live selling / social commerce |
| `bitos-seed-marketplace` | `marketplace` | `market` | Products, pricing, stock, trade |
| `bitos-seed-pharmacy` | `pharmacy` | — | Pharmacy inventory/store operations only (not clinical advice) |
| `bitos-seed-business` | `business` | — | POS, ERP, CRM, accounting basics |
| `bitos-seed-general-instruct` | `general_instruct` | — | General instructions and identity |
| `bitos-seed-thai-lao` | `thai_lao` | `thla` | Thai–Lao–English translation/language help |
| `bitos-seed-life` | planned | — | General life assistant (needs dataset first) |

All current domain data is synthetic starter data marked
`needs_human_review`; domain models must not be published as production
knowledge without reviewed, licensed data and held-out evaluation.

---

## 5. Artifact & Repository Layout

Weights are **not** committed to git (ADR-006). Local runtime uses the model
store under `$BITOS_AI_HOME` (macOS default: `~/Library/Application Support/bitos-ai`):

```text
$BITOS_AI_HOME/
├── config.toml                       # local config (can set default_model)
├── models/
│   ├── registry.json                 # registry v2 metadata
│   └── <id>/
│       └── <id>.safetensors          # or .btq
├── tokenizers/
│   └── <id>.json
└── adapters/
    └── <adapter-id>.btla
```

Repository layout (public source, no weights):

```text
bitos-ai/
├── crates/                           # Rust workspace
├── configs/                          # device/training presets
├── datasets/                         # raw datasets (gitignored except READMEs/metadata)
├── data/                             # generated shards/checkpoints/models (gitignored)
├── docs/                             # English official docs (this plan, model card)
├── scripts/                          # corpus/dataset builders and helpers
├── models/README.md                  # model registry/naming guidance (no weights)
└── log/                              # local raw notes (not part of public docs)
```

Optional publish mirror (outside git): `models/<id>/<version>/` in the Hub
manifest, using Blossom URLs for weights and SHA-256 for verification. The
original `log/name-models.md` sketch (`models/seed/nano/...`) is a conceptual
tier tree; it is **not** a checked-in weights directory.

---

## 6. Metadata & Provenance (ADR-006)

Every model registered/distributed must carry:

- Model ID, display name, version (SemVer), architecture, dimensions, params
- Weights SHA-256 and size; tokenizer path and SHA-256
- License (code is Apache-2.0; weights/datasets declared separately)
- Dataset version/hash and training stage/config summary (LR, steps, seed)
- Provenance string and tags (`bitos-seed`, tier, language, domain, `sft`)

Register with `bitos-ai model import`; verify with `bitos-ai model verify`.
Publish with `hub publish` (Nostr kind `31995` manifest + Blossom blob, never
weights inside relay events — ADR-004).

---

## 7. Phased Roadmap

### Phase 0 — Seed Nano foundation (done)
- [x] BitOS Seed Dataset v0.1.0 package (`data/bitos_seed/v0.1/`, 165 SFT
      records / 9 domains, 12 held-out eval, 8,925-token pretrain shard)
- [x] Nano checkpoint (12,913,920 params) trained and registered as `seed`
      v0.1.0; base archive `data/archive/seed-nano-base.safetensors`; focused
      identity SFT pass removed legacy `LaoNano (lao-nano-1)` output
- [x] Model card + dataset card in `docs/BITOS_SEED.md`

### Phase 1 — Data + Nano quality
- [/] Continue SFT / data quality work until eval/perplexity is usable
      (canonical system prompt + canonical domain metadata normalized; 24 eval
      Q/A lines excluded from pretrain; `scripts/seed_data_audit.py` audit PASS
      with 0 errors / 4 review warnings; seed baseline improved to NLL 9.3786 /
      ppl 11,832.87; `scripts/seed_sft_experiment.py` sweep found
      `lora_20_lr1e-4` candidate at NLL 9.3104 / ppl 11,052.74 saved under
      `data/seed_experiments/best.safetensors`; more reviewed SFT data still
      needed and candidate promotion pending)
- [/] Human review + native-speaker pass on synthetic seed data
      (`scripts/seed_review_kit.py` + `make seed-review-*` export/import workflow
      ready; 177-record review queue exported under `data/seed_review/` with
      near-duplicate flags; native-speaker decisions pending)
- [ ] Add reviewed, licensed datasets (esp. `business`, `general_instruct`,
      `thai_lao`) with provenance metadata
- [x] Establish evaluation gate on held-out `evaluation/seed_eval.jsonl`
      (`bitos-ai eval --gate`; `seed` baseline mean NLL 9.3786 / ppl 11,832.87,
      12 samples / 580 assistant reference tokens after canonical prompt/eval
      leakage cleanup)

### Phase 2 — Size scaling (Mini / Small / Base)
- [x] Define custom configs (no CLI preset rename required) for ~30M, ~50M, ~125M
      (`configs/bitos-seed-mini.toml` 30,075,200; `configs/bitos-seed-small.toml`
      50,055,552; `configs/bitos-seed-base.toml` 125,264,640)
- [/] Train tokenizer/data pipeline for larger tiers; benchmark CPU/Metal/edge
      (`scripts/seed_tier_pipeline.py` + `make tier-pipeline`/`tier-bench` wired
      and self-tested; Mini 30M CPU smoke checkpoint + `bench --json` verified;
      full tier training and Metal/edge hardware runs pending)
- [ ] Publish checkpoints as `bitos-seed-mini`, `bitos-seed-small`, `bitos-seed-base`
      (`scripts/seed_checkpoint.py` provenance/gate/Hub-publish pipeline ready;
      full tier training and publication pending)

### Phase 3 — Instruct & domain fine-tunes
- [/] `bitos-seed-instruct` chat/business assistant from Base
      (`scripts/seed_instruct_pipeline.py` + `make seed-instruct*` runs base +
      identity SFT stages, held-out gate, checkpoint manifest/register/publish
      plan; self-tested and smoke-verified from archived Nano base; real Base
      training and publication pending)
- [/] Domain LoRA/fine-tunes (`garden`, `farmer`, `livestock`,
      `live-commerce`, `marketplace`, `pharmacy`, `business`, `general-instruct`,
      `thai-lao`); merge/eval adapters
      (`scripts/seed_domain_pipeline.py` + `make seed-domain*` train per-domain
      `.btla` adapters, merge Linear/TIES/DARE, gate merged checkpoints, and
      verify/prepare LoRA Swarm publish; smoke/self-tests run; reviewed domain
      training and publication pending)
- [x] Quantized `.btq` variants with unchanged model IDs
      (`scripts/seed_quantize_pipeline.py` + `make seed-quantize*` quantizes
      `q8_0`/`q4_0`/`q4_k`, gates each variant, and emits provenance/publish
      manifests; verified on `seed` Nano: q8_0 3.76× NLL 9.3764 / ppl 11,806.55,
      q4_0/q4_k 7.1× NLL 9.3935/9.3845 / ppl 12,009.53/11,902.40; no weights
      committed to git per ADR-006)

### Phase 4 — Ecosystem & publication
- [/] Hub/Blossom manifests, checksums, licenses, provenance for every artifact
      (`scripts/seed_checkpoint.py` verifies weights/tokenizer/dataset hashes +
      held-out gate, writes `bitos-ai.seed-checkpoint-manifest.v1` with
      canonical/global IDs and a Hub publish plan, and refuses failed gates;
      `scripts/seed_dataset_release.py` + `make seed-dataset-release*` builds a
      deterministic dataset `.tar.gz` + release manifest and blocks unreviewed
      audit-warning releases unless overridden; actual Blossom/Nostr
      publication pending reviewed releases)
- [/] `bitos-seed-thla` Thai+Lao specialization
      (`scripts/seed_thla_pipeline.py` + `make seed-thla*` curates Thai/Lao SFT
      (112 records) and held-out (6 records) splits, runs SFT + held-out gate,
      and writes a manifest/publish plan; self-tested and smoke-verified from
      archived Nano base; reviewed TH/LO corpus, real Base training, and
      publication pending)
- [ ] Optional `bitos-seed-life` general assistant once data exists

---

## 8. Open Decisions

1. Keep local alias `seed` indefinitely or add canonical alias
   `bitos-seed-nano` in the local store at the next checkpoint? (Recommended:
   add `bitos-seed-nano` before public publication; keep `seed` as compatibility
   alias.)
2. Confirm parameter targets for Mini/Small/Base instead of the approximate
   ~30M/~50M/~125M placeholders.
3. Decide whether internal CLI presets (`nano/small/base/large`) are ever
   renamed or remain internal-only.
4. Decide model-weight license for published BitOS Seed checkpoints
   (current local `seed` registration uses Apache-2.0; dataset is CC0-1.0).
