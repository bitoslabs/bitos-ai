# BitOS Local — Model Card

**BitOS Local** is a small local-first model that answers as **BitOS Local**
(model ID `local`) and is trained on the local identity/facts corpus
(`base_train.txt`, `owner.txt`, and `owner_chat.jsonl`).

## Model Card — v0.1.0 (id `local`)

| Field | Value |
| :--- | :--- |
| **Model name** | BitOS Local |
| **Model ID** | `local` (registered in local model store) |
| **Version** | `0.1.0` |
| **Architecture** | Decoder-only Transformer (RoPE, GQA, SwiGLU, RMSNorm, Nano preset) |
| **Dimensions** | `d_model=256`, `n_layers=6`, `n_heads=8`, `n_kv_heads=4`, `ffn_dim=768`, `max_seq_len=512`, `tie_embeddings=true` |
| **Vocabulary** | 32,000 (byte-level BPE, `data/tokenizer_lao.json`) |
| **Parameters** | 12,913,920 |
| **Precision** | F32 |
| **Weights file** | `data/local.safetensors` (51,662,243 bytes) |
| **Weights SHA-256** | `f5310d130d1fa27a1d144c24a10d4020fe1a3be2ebbf2de47baaeae270559a4a` |
| **Tokenizer SHA-256** | `cc3d55bf751dc8a139716a982132f678d9609565827aa4f4b0a3f84d64e428b7` |
| **Base checkpoint** | `data/seed.safetensors` (BitOS Seed v0.1.0, SHA-256 `25861337…`) |
| **Training data** | `data/bitos_local/v0.1/train/sft_train.jsonl` (30 deduplicated records) |
| **Training stage** | SFT from `seed`: 300 steps (LR `5e-4` → `5e-5`, warmup 20, loss `2.5085 → 0.0092`) + 150-step refinement on 30 deduplicated records (LR `2e-4` → `2e-5`, warmup 10, loss `0.0416 → 0.0929`) |
| **Weights license** | Apache-2.0 (see `docs/adr/ADR.md` ADR-006) |
| **Dataset license** | Apache-2.0 / repository-generated; synthetic starter data marked `needs_human_review` |
| **Provenance** | BitOS Local dataset (`data/corpus/base_train.txt` + `owner.txt` + `owner_chat.jsonl`); SFT from `data/seed.safetensors`; built by BitOS Intelligence |

## Dataset — `data/bitos_local/v0.1/`

Built from:
- `data/corpus/base_train.txt` — base BitOS Intelligence facts
- `data/corpus/owner.txt` — owner/builder facts (Janjao / Chanthavong Nounta, Rust, Raspberry Pi, mmap shards)
- `data/corpus/owner_chat.jsonl` — 21 owner/identity Q&A records adapted from BitOS Seed to BitOS Local
- 9 additional explicit identity records (Lao, Thai, English)

Prepared artifacts:
- `data/corpus/local_chat.jsonl` — combined 30-record local SFT JSONL
- `data/corpus/local_train.txt` — combined local corpus text
- `data/bitos_local/v0.1/train/sft_train.jsonl` — 30 records (SHA-256 `b6ae466de4b6bd60…`)
- `data/bitos_local/v0.1/train/pretrain.txt` — 50 lines, 8,404 bytes (SHA-256 `d31234348ef0e8b7…`)
- `data/bitos_local/v0.1/manifest.json` — sources, counts, hashes
- `data/shards/bitos_local_v0.1/train.bin` — 1,446 tokens, 5,924 bytes
  (content SHA-256 `3d8efd1101df299dbf7055bf6c802e372d2664558ba54e121ffb83d0c16952e5`)

## Train / Use

```bash
# Build data package (see scripts/build... or regenerate local_chat.jsonl)
./target/release/bitos-ai data prepare \
  --input data/bitos_local/v0.1/train/pretrain.txt \
  --output data/shards/bitos_local_v0.1 \
  --tokenizer data/tokenizer_lao.json --lang en,th,lo --dedup off

# Train from the BitOS Seed checkpoint
./target/release/bitos-ai --config configs/mac-m1.toml train \
  --stage sft --preset nano \
  --resume data/seed.safetensors \
  --data data/bitos_local/v0.1/train/sft_train.jsonl \
  --tokenizer data/tokenizer_lao.json \
  --max-steps 300 --lr 5e-4 --min-lr 5e-5 --warmup-steps 20 \
  --eval-every-steps 0 \
  --output data/local.safetensors

# Register and test
./target/release/bitos-ai model import data/local.safetensors \
  --id local --version 0.1.0 --architecture transformer-decoder \
  --license Apache-2.0 --tokenizer data/tokenizer_lao.json --force \
  --provenance "BitOS Local dataset (data/corpus/base_train.txt + owner.txt + owner_chat.jsonl, Apache-2.0 generated); SFT from data/seed.safetensors; built by BitOS Intelligence" \
  --tag bitos-local --tag local --tag lo --tag th --tag en --tag sft

./target/release/bitos-ai model verify local
./target/release/bitos-ai chat --mode local --model local --max-tokens 64
```

## Limitations

- This is a tiny identity/facts specialist trained on ~30 records; it is
  **overfit** to identity and BitOS/owner facts and is not a general assistant.
- Responses are grounded in `base_train.txt`/`owner.txt`; do not treat them as
  authoritative technical, legal, or medical advice.
- Keep `evaluation` smoke tests focused on identity/facts; for general Lao/Thai
  knowledge use the BitOS Seed models and reviewed datasets.
