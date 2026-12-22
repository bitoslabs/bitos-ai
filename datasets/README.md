# Datasets Directory

Raw datasets and pre-tokenized binary shards (`*.bin`, `*.parquet`, `*.jsonl`) are gitignored and must not be committed to the repository.

Per **ADR-006**, every dataset must record:
- Source provenance and collection date
- License and usage restrictions
- Filtering/deduplication pipeline version and SHA-256 shard hashes

## Lao Corpus

Local Lao training data is downloaded into `datasets/lao/` (gitignored) and
normalized into `data/corpus/` by `scripts/build_lao_corpus.py`.

### Download sources

```bash
mkdir -p datasets/lao/fineweb2 datasets/lao/mot datasets/lao/hvulao datasets/lao/yunshan

# 1. Lao Wikipedia plaintext (CC-BY-SA-4.0)
curl -sL -o datasets/lao/lowiki_01_of_01.txt.gz \
  https://huggingface.co/datasets/ffatty/plaintext-wikipedia-full-lao/resolve/main/data/lowiki_01_of_01.txt.gz

# 2. Thai-Lao parallel corpus, Lao columns only (CC0-1.0)
curl -sL -o datasets/lao/vientiane-thaiembassy.csv \
  https://raw.githubusercontent.com/PyThaiNLP/Thai-Lao-Parallel-Corpus/master/vientiane-thaiembassy.csv
curl -sL -o datasets/lao/vientiane-thaiembassy-sent.csv \
  https://raw.githubusercontent.com/PyThaiNLP/Thai-Lao-Parallel-Corpus/master/vientiane-thaiembassy-sent.csv

# 3. FineWeb-2 Lao web text (ODC-By-1.0; Common Crawl terms also apply)
curl -sL -o datasets/lao/fineweb2/lao_Laoo_train.parquet \
  https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/main/data/lao_Laoo/train/000_00000.parquet

# 4. Multilingual Open Text (MOT) Lao VOA news, release v1.11 (CC-BY-4.0)
curl -sL -o datasets/lao/mot/lao_lao_voanews.tgz \
  https://github.com/bltlab/mot/releases/download/v1.11/lao_lao_voanews.tgz
mkdir -p datasets/lao/mot/extracted
tar -xzf datasets/lao/mot/lao_lao_voanews.tgz -C datasets/lao/mot/extracted

# 5. HVULao_NLP raw training sentences (CC-BY-4.0, DOI 10.17632/5zwym7kwn8.2)
curl -sL -o datasets/lao/hvulao/10korinsentecces.txt \
  https://raw.githubusercontent.com/HaHVU/HVULao_NLP/main/Datatrain10k/10korinsentecces.txt
curl -sL -o datasets/lao/hvulao/testorgin1000.txt \
  https://raw.githubusercontent.com/HaHVU/HVULao_NLP/main/Datatest1k/testorgin1000.txt

# 6. Yunshan Cup 2020 Lao POS corpus (license unspecified; cite paper)
for f in train.txt dev.txt test.txt; do
  curl -sL -o "datasets/lao/yunshan/$f" \
    "https://raw.githubusercontent.com/GKLMIP/Yunshan-Cup-2020/main/$f"
done
```

### Build normalized corpora

Parquet extraction needs `pyarrow` (`pip install pyarrow`).

```bash
python3 scripts/build_lao_corpus.py
```

Outputs under `data/corpus/` (all gitignored):

| File | Contents |
| :--- | :--- |
| `train.txt` | ~205 MB curated combination of all smaller sources (63,703 docs) |
| `lao_full.txt` | `train.txt` + `lao_fineweb2.txt` (423,326 docs, ~2.4 GB) |
| `lao_fineweb2.txt` | 359,623 FineWeb-2 Lao web documents |
| `lao_mot.txt` | 39,501 MOT Lao VOA news articles |
| `lao_wiki.txt` | 6,143 Lao Wikipedia articles |
| `lao_parallel.txt` | 357 Lao sentences from the Thai-Lao parallel corpus |
| `lao_hvulao.txt` | 9,743 HVULao_NLP training sentences |
| `lao_yunshan.txt` | 7,918 Yunshan Cup train+dev sentences reconstructed from POS tags |
| `lao_chat.txt` | 31 starter assistant samples flattened from `lao_chat.jsonl` |
| `lao_domains.txt` | 56 topic chat samples flattened from `lao_domains.jsonl` |

`data/corpus/lao_provenance.json` records source URLs, licenses, counts, held-out
splits, and SHA-256 hashes; `datasets/lao/sha256sums.txt` lists raw source hashes.

### Domain chat data

`scripts/build_lao_domain_chat.py` generates `data/corpus/lao_domains.jsonl` in
standard chat `messages` format, with 56 Lao Q&A samples (8 each) across:

`garden`, `farmer`, `farm`, `frame`, `live`, `market`, `pharmacy`

Each row also carries a `topic` field. The samples include English–Lao vocabulary
mappings and practical Q&A. `scripts/build_lao_corpus.py` flattens the JSONL into
`data/corpus/lao_domains.txt` for pretraining corpora.

```bash
python3 scripts/build_lao_domain_chat.py
python3 scripts/build_lao_corpus.py

# Focused domain shard
./target/release/bitos-ai data prepare \
  --input data/corpus/lao_domains.txt \
  --output data/shards/lao_domains_32k.bin \
  --tokenizer data/tokenizer_lao.json \
  --lang en,th,lo,mixed \
  --dedup off
```

### Prepare tokenized shards

```bash
# Curated corpus with MinHash dedup
./target/debug/bitos-ai data prepare \
  --input data/corpus/train.txt \
  --output data/shards/lao_train_full_32k.bin \
  --tokenizer data/tokenizer_lao.json \
  --lang en,th,lo \
  --dedup minhash

# Large-scale full corpus (FineWeb-2 is already deduplicated upstream; use off or expect a long run)
./target/debug/bitos-ai data prepare \
  --input data/corpus/lao_full.txt \
  --output data/shards/lao_full_32k.bin \
  --tokenizer data/tokenizer_lao.json \
  --lang en,th,lo \
  --dedup off
```

### Topic full-text corpora

`scripts/filter_lao_topics.py` scans `lao_wiki.txt`, `lao_mot.txt`, and
`lao_fineweb2.txt` and writes real full-text documents per topic under
`data/corpus/topics/`:

| File | Documents | Size |
| :--- | ---: | ---: |
| `garden.txt` | 34,384 | 350 MB |
| `farmer.txt` | 21,934 | 223 MB |
| `frame.txt` | 2,876 | 46 MB |
| `live.txt` | 22,864 | 332 MB |
| `market.txt` | 48,080 | 500 MB |
| `pharmacy.txt` | 4,465 | 63 MB |

Counts can overlap across topics because one document may mention multiple
keywords. `data/corpus/topics/manifest.json` records per-source counts,
keywords, sizes, and SHA-256 hashes. These are real downloaded full-text
documents, separate from the generated Q&A in `lao_domains.jsonl`.

```bash
python3 scripts/filter_lao_topics.py

# Build a tokenized shard for one topic, e.g. garden
./target/release/bitos-ai data prepare \
  --input data/corpus/topics/garden.txt \
  --output data/shards/lao_garden_32k.bin \
  --tokenizer data/tokenizer_lao.json \
  --lang en,th,lo,mixed \
  --dedup off
```

### Included sources and licenses

- `ffatty/plaintext-wikipedia-full-lao` — Lao Wikipedia plaintext (CC-BY-SA-4.0;
  requires attribution/share-alike).
- `PyThaiNLP/Thai-Lao-Parallel-Corpus` — Lao-only sentences (CC0-1.0; Thai
  columns omitted for pure Lao pretraining).
- `HuggingFaceFW/fineweb-2` `lao_Laoo` — filtered Common Crawl Lao web text
  (ODC-By-1.0; subject to Common Crawl Terms of Use).
- `bltlab/mot` release v1.11 `lao_lao_voanews` — Lao VOA news articles
  (CC-BY-4.0). Only `content_type == "article"` docs are used; audio, video,
  and photo metadata are excluded.
- `HaHVU/HVULao_NLP` — word-segmented Lao corpus (CC-BY-4.0; DOI
  `10.17632/5zwym7kwn8.2`). Raw training sentences are included; the 1,000
  sentence test split is held out in `datasets/lao/hvulao/testorgin1000.txt`.
- `GKLMIP/Yunshan-Cup-2020` — Lao POS-tagged competition corpus (repository has
  no explicit license; cite the Yunshan Cup 2020 paper and verify before
  redistribution). POS tags are stripped to raw sentences; train+dev are
  included and the 3,000-sentence test split is held out in
  `datasets/lao/yunshan/test.txt`.
- `data/corpus/lao_chat.jsonl` — starter `messages`-format Lao assistant
  examples, flattened into pretraining text by the script.

### Not mixed into pretraining

- `BAAI/LaoBench` and FLORES-200 (`lao_Laoo`) are evaluation benchmarks.
- `AIDC-LAOS/aidc-llm-laos-12b` is model weights / LoRA adapter, not raw text.
- `SiangLao/lao-asr-thesis-dataset` and Laos speech collections are audio/ASR.
- `FoVNull/SeqLabeling` duplicates the Yunshan Cup Lao corpus (4,558/4,613
  train overlap) and is skipped.
- OSCAR / raw Common Crawl are superseded here by the filtered FineWeb-2
  `lao_Laoo` shard.
