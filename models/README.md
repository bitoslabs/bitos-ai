# Models Directory

Large model weights (`*.safetensors`, `*.gguf`, `*.bin`) are gitignored and must not be committed to the repository.

Per **ADR-006**, every distributed model must include metadata specifying:
- Model name, architecture, and version
- SHA-256 integrity hash (for Blossom / HTTP verification)
- License (separate from the Apache-2.0 source code license)
- Training/fine-tuning provenance

## BitOS Seed models

Naming rules and roadmap: [`docs/MODEL_FAMILY_PLAN.md`](../docs/MODEL_FAMILY_PLAN.md).
Model card/dataset card: [`docs/BITOS_SEED.md`](../docs/BITOS_SEED.md).

- Canonical base IDs: `bitos-seed-nano`, `bitos-seed-mini`, `bitos-seed-small`,
  `bitos-seed-base`; instruct: `bitos-seed-instruct`; domains:
  `bitos-seed-<domain>` (e.g. `bitos-seed-garden`, `bitos-seed-pharmacy`).
- Versions use SemVer; parameter counts and quantization live in registry
  metadata/tags, not in canonical IDs.
- Global Hub/repo IDs use the owner namespace: `bitoslabs/bitos-seed-nano`
  (`@0.1.0` for version); local CLI/store IDs drop the namespace:
  `bitos-seed-nano`. The short local alias `seed` is compatibility-only.
- **BitOS Seed Nano** (`seed`, v0.1.0) — 12.9M-parameter Nano Transformer,
  local weights at `data/seed.safetensors`, SHA-256 `25861337…`, base archived at
  `data/archive/seed-nano-base.safetensors` (identity SFT pass applied).
  Model/dataset card: [`docs/BITOS_SEED.md`](../docs/BITOS_SEED.md).

## BitOS Local

- **BitOS Local** (`local`, v0.1.0) — 12.9M-parameter local identity/facts model
  trained from `seed` on the `base_train` + `owner` corpus; weights at
  `data/local.safetensors`, SHA-256 `f5310d13…`. Model card:
  [`docs/BITOS_LOCAL.md`](../docs/BITOS_LOCAL.md).
