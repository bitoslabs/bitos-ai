#!/usr/bin/env python3
"""Build clean Lao training corpora from downloaded open datasets.

Inputs (all under datasets/lao/, gitignored):
  - lowiki_01_of_01.txt.gz                  ffatty/plaintext-wikipedia-full-lao (CC-BY-SA-4.0)
  - vientiane-thaiembassy*.csv              PyThaiNLP/Thai-Lao-Parallel-Corpus (CC0-1.0)
  - fineweb2/lao_Laoo_train.parquet         HuggingFaceFW/fineweb-2 (ODC-By-1.0)
  - mot/lao_lao_voanews.tgz                 bltlab/mot v1.11 (CC-BY-4.0)
  - hvulao/10korinsentecces.txt             HaHVU/HVULao_NLP (CC-BY-4.0)
  - yunshan/{train,dev,test}.txt            GKLMIP/Yunshan-Cup-2020 (license unspecified)
  - data/corpus/lao_chat.jsonl              starter instruction data (messages format)
  - data/corpus/lao_domains.jsonl           domain chat data (garden, farmer, farm, frame, live, market, pharmacy)
  - data/corpus/owner_chat.jsonl            owner/identity chat data generated from owner.txt

Outputs (data/corpus/, gitignored):
  - lao_wiki.txt       one Wikipedia article per line
  - lao_parallel.txt   Lao sentences from the Thai-Lao parallel corpus
  - lao_chat.txt       starter chat samples flattened to one line each
  - lao_domains.txt    domain chat samples flattened to one line each
  - owner_chat.txt     owner/identity chat samples flattened to one line each
  - lao_mot.txt        MOT news articles (articles only; no audio/video/photo captions)
  - lao_fineweb2.txt   FineWeb-2 Lao web documents (one document per line)
  - lao_hvulao.txt     HVULao_NLP training sentences (test 1k held out)
  - lao_yunshan.txt    Yunshan Cup 2020 train+dev sentences (test 3k held out)
  - train.txt          curated combination of all smaller sources
  - lao_full.txt       train.txt + lao_fineweb2.txt (large-scale pretraining corpus)
  - lao_provenance.json source URLs, licenses, counts, and hashes

Parquet extraction requires `pyarrow` (`pip install pyarrow`).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import unicodedata
from pathlib import Path

try:
    import pyarrow.parquet as pq
except ImportError:  # pragma: no cover - optional dependency for parquet input
    pq = None

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "data" / "corpus"
DEFAULT_DATA_DIR = ROOT / "datasets" / "lao"

WIKI_URL = "https://huggingface.co/datasets/ffatty/plaintext-wikipedia-full-lao"
WIKI_LICENSE = "CC-BY-SA-4.0"
PARALLEL_URL = "https://github.com/PyThaiNLP/Thai-Lao-Parallel-Corpus"
PARALLEL_LICENSE = "CC0-1.0"
FINEWEB_URL = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2"
FINEWEB_LICENSE = "ODC-By-1.0"
MOT_URL = "https://github.com/bltlab/mot"
MOT_RELEASE = "v1.11"
MOT_LICENSE = "CC-BY-4.0"
HVULAO_URL = "https://github.com/HaHVU/HVULao_NLP"
HVULAO_DOI = "10.17632/5zwym7kwn8.2"
HVULAO_LICENSE = "CC-BY-4.0"
YUNSHAN_URL = "https://github.com/GKLMIP/Yunshan-Cup-2020"
YUNSHAN_LICENSE = (
    "unspecified (no LICENSE file in repository; cite Yunshan Cup 2020 paper; "
    "verify before redistribution)"
)

_CONTROL_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]"
)


def normalize_line(text: str) -> str:
    """NFC-normalize, drop control/zero-width noise, and collapse whitespace to one line."""
    text = unicodedata.normalize("NFC", text)
    text = _CONTROL_RE.sub(" ", text)
    return " ".join(text.split()).strip()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_wikipedia(gz_path: Path) -> list[str]:
    """Parse title/body/blank triples into single-line documents."""
    docs = []
    with gzip.open(gz_path, "rt", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    for i in range(0, len(lines) - 2, 3):
        title = normalize_line(lines[i])
        body = normalize_line(lines[i + 1])
        if not title and not body:
            continue
        if title and body:
            docs.append(f"{title}: {body}")
        else:
            docs.append(title or body)
    return docs


def parse_parallel_csv(paths: list[Path]) -> list[str]:
    """Extract Lao-only text columns from the Thai-Lao parallel corpus CSVs."""
    docs = []
    for path in paths:
        if not path.exists():
            print(f"skip missing: {path}")
            continue
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames or []
            lao_fields = [f for f in fields if f and "lao" in f.lower()]
            for row in reader:
                for field in lao_fields:
                    text = normalize_line(row.get(field) or "")
                    if text:
                        docs.append(text)
    return docs


def parse_chat_jsonl(path: Path) -> list[str]:
    """Flatten `{"messages": [...]}` rows into single-line role: content docs."""
    docs = []
    if not path.exists():
        print(f"skip missing: {path}")
        return docs
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            messages = record.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"{path}:{line_no}: expected non-empty `messages` list")
            parts = []
            for message in messages:
                role = normalize_line(str(message.get("role", "")))
                content = normalize_line(str(message.get("content", "")))
                if content:
                    parts.append(f"{role}: {content}")
            if parts:
                docs.append(" | ".join(parts))
    return docs


def extract_fineweb2(parquet_path: Path, out_path: Path) -> int:
    """Stream `text` rows from the FineWeb-2 Lao parquet shard to one-line text."""
    if not parquet_path.exists():
        print(f"skip missing: {parquet_path}")
        return 0
    if pq is None:
        raise SystemExit(
            "pyarrow is required to read FineWeb-2 parquet files. "
            "Install it with `pip install pyarrow` and rerun."
        )
    count = 0
    parquet = pq.ParquetFile(parquet_path)
    with out_path.open("w", encoding="utf-8", buffering=1 << 20) as handle:
        for batch in parquet.iter_batches(columns=["text"], batch_size=8192):
            for raw in batch.column("text").to_pylist():
                if not raw:
                    continue
                line = normalize_line(raw)
                if line:
                    handle.write(line)
                    handle.write("\n")
                    count += 1
    return count


def extract_mot(mot_root: Path) -> list[str]:
    """Extract MOT Lao news article paragraphs (excluding audio/video/photo metadata)."""
    if not mot_root.is_dir():
        print(f"skip missing: {mot_root}")
        return []
    docs = []
    for subdir in sorted(p for p in mot_root.iterdir() if p.is_dir()):
        for path in sorted(subdir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if data.get("content_type") != "article":
                continue
            paragraphs = [
                p for p in (data.get("paragraphs") or []) if isinstance(p, str)
            ]
            line = normalize_line("\n".join(paragraphs))
            if line:
                docs.append(line)
    return docs


def parse_line_file(path: Path) -> list[str]:
    """Read a UTF-8 one-sentence-per-line raw Lao text file."""
    if not path.exists():
        print(f"skip missing: {path}")
        return []
    docs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        normalized = normalize_line(line)
        if normalized:
            docs.append(normalized)
    return docs


def parse_yunshan(paths: list[Path]) -> list[str]:
    """Reconstruct raw sentences from Yunshan POS-tagged word/TAG blocks."""
    docs = []
    for path in paths:
        if not path.exists():
            print(f"skip missing: {path}")
            continue
        words: list[str] = []

        def flush() -> None:
            if words:
                text = normalize_line("".join(words))
                if text:
                    docs.append(text)
                words.clear()

        for raw in path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                flush()
                continue
            parts = raw.rsplit(maxsplit=1)
            word = parts[0] if len(parts) == 2 else raw
            words.append(word)
        flush()
    return docs


def dedup(docs: list[str]) -> list[str]:
    seen = set()
    kept = []
    for doc in docs:
        if doc and doc not in seen:
            seen.add(doc)
            kept.append(doc)
    return kept


def write_lines(path: Path, docs: list[str]) -> None:
    path.write_text("\n".join(docs) + ("\n" if docs else ""), encoding="utf-8")


def concat_files(sources: list[Path], out_path: Path) -> None:
    """Concatenate text files with newline boundaries without loading them into memory."""
    with out_path.open("w", encoding="utf-8", buffering=1 << 20) as dst:
        for src in sources:
            if not src.exists():
                continue
            with src.open("r", encoding="utf-8") as handle:
                last = "\n"
                while True:
                    chunk = handle.read(1 << 20)
                    if not chunk:
                        break
                    dst.write(chunk)
                    last = chunk[-1]
                if last != "\n":
                    dst.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--base-corpus",
        type=Path,
        default=DEFAULT_OUT_DIR / "base_train.txt",
        help="Original hand-written corpus kept at the top of train.txt",
    )
    parser.add_argument(
        "--chat-jsonl",
        type=Path,
        default=DEFAULT_OUT_DIR / "lao_chat.jsonl",
    )
    parser.add_argument(
        "--domain-chat-jsonl",
        type=Path,
        default=DEFAULT_OUT_DIR / "lao_domains.jsonl",
    )
    parser.add_argument(
        "--owner-chat-jsonl",
        type=Path,
        default=DEFAULT_OUT_DIR / "owner_chat.jsonl",
    )
    parser.add_argument(
        "--skip-full",
        action="store_true",
        help="Do not write lao_full.txt (train.txt + lao_fineweb2.txt)",
    )
    args = parser.parse_args()

    data_dir: Path = args.data_dir
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    wiki_gz = data_dir / "lowiki_01_of_01.txt.gz"
    if not wiki_gz.exists():
        raise SystemExit(
            f"Missing {wiki_gz}. Download it first:\n"
            f"  curl -sL -o {wiki_gz} {WIKI_URL}/resolve/main/data/lowiki_01_of_01.txt.gz"
        )

    wiki_docs = dedup(parse_wikipedia(wiki_gz))
    parallel_docs = dedup(
        parse_parallel_csv(
            [
                data_dir / "vientiane-thaiembassy.csv",
                data_dir / "vientiane-thaiembassy-sent.csv",
            ]
        )
    )
    chat_docs = dedup(parse_chat_jsonl(args.chat_jsonl))
    domain_docs = dedup(parse_chat_jsonl(args.domain_chat_jsonl))
    owner_chat_docs = dedup(parse_chat_jsonl(args.owner_chat_jsonl))

    fineweb_parquet = data_dir / "fineweb2" / "lao_Laoo_train.parquet"
    mot_root = data_dir / "mot" / "extracted" / "lao_lao_voanews"
    mot_tgz = data_dir / "mot" / "lao_lao_voanews.tgz"
    hvulao_train = data_dir / "hvulao" / "10korinsentecces.txt"
    hvulao_test = data_dir / "hvulao" / "testorgin1000.txt"
    yunshan_train = data_dir / "yunshan" / "train.txt"
    yunshan_dev = data_dir / "yunshan" / "dev.txt"
    yunshan_test = data_dir / "yunshan" / "test.txt"

    write_lines(
        out_dir / "lao_wiki.txt",
        wiki_docs,
    )
    write_lines(out_dir / "lao_parallel.txt", parallel_docs)
    write_lines(out_dir / "lao_chat.txt", chat_docs)
    write_lines(out_dir / "lao_domains.txt", domain_docs)
    write_lines(out_dir / "owner_chat.txt", owner_chat_docs)

    mot_docs = dedup(extract_mot(mot_root))
    write_lines(out_dir / "lao_mot.txt", mot_docs)

    hvulao_docs = dedup(parse_line_file(hvulao_train))
    write_lines(out_dir / "lao_hvulao.txt", hvulao_docs)

    yunshan_docs = dedup(parse_yunshan([yunshan_train, yunshan_dev]))
    write_lines(out_dir / "lao_yunshan.txt", yunshan_docs)

    fineweb_count = extract_fineweb2(fineweb_parquet, out_dir / "lao_fineweb2.txt")

    if args.base_corpus.exists():
        base_docs = dedup(
            [normalize_line(line) for line in args.base_corpus.read_text(encoding="utf-8").splitlines()]
        )
    else:
        base_docs = []

    curated_sources = (
        base_docs
        + wiki_docs
        + parallel_docs
        + chat_docs
        + domain_docs
        + owner_chat_docs
        + mot_docs
        + hvulao_docs
        + yunshan_docs
    )
    combined = dedup(curated_sources)
    write_lines(out_dir / "train.txt", combined)

    full_path = out_dir / "lao_full.txt"
    if not args.skip_full and (out_dir / "lao_fineweb2.txt").exists():
        concat_files([out_dir / "train.txt", out_dir / "lao_fineweb2.txt"], full_path)

    provenance = {
        "generated_by": "scripts/build_lao_corpus.py",
        "combined_corpus": "data/corpus/train.txt",
        "full_corpus": "data/corpus/lao_full.txt" if full_path.exists() else None,
        "generated_domain_chat": {
            "file": "data/corpus/lao_domains.jsonl",
            "generator": "scripts/build_lao_domain_chat.py",
            "topics": ["garden", "farmer", "farm", "frame", "live", "market", "pharmacy"],
            "documents": len(domain_docs),
            "license": "repository-generated (Apache-2.0); no third-party text copied",
        },
        "generated_owner_chat": {
            "file": "data/corpus/owner_chat.jsonl",
            "generator": "local owner-chat generator (kept outside the public repo)",
            "source": "data/corpus/owner.txt",
            "documents": len(owner_chat_docs),
            "license": "repository-generated (Apache-2.0); no third-party text copied",
        },
        "counts": {
            "base": len(base_docs),
            "wiki": len(wiki_docs),
            "parallel": len(parallel_docs),
            "chat": len(chat_docs),
            "domain_chat": len(domain_docs),
            "owner_chat": len(owner_chat_docs),
            "mot_articles": len(mot_docs),
            "hvulao_train": len(hvulao_docs),
            "yunshan_train_dev": len(yunshan_docs),
            "fineweb2": fineweb_count,
            "train_curated": len(combined),
            "full_combined": len(combined) + fineweb_count,
        },
        "sources": [
            {
                "name": "ffatty/plaintext-wikipedia-full-lao",
                "url": WIKI_URL,
                "license": WIKI_LICENSE,
                "file": str(wiki_gz.relative_to(ROOT)),
                "sha256": sha256_file(wiki_gz),
                "documents": len(wiki_docs),
                "usage": "pretraining corpus (title + body per article)",
            },
            {
                "name": "PyThaiNLP/Thai-Lao-Parallel-Corpus",
                "url": PARALLEL_URL,
                "license": PARALLEL_LICENSE,
                "files": {
                    p.name: sha256_file(p)
                    for p in [
                        data_dir / "vientiane-thaiembassy.csv",
                        data_dir / "vientiane-thaiembassy-sent.csv",
                    ]
                    if p.exists()
                },
                "documents": len(parallel_docs),
                "usage": "Lao-only sentences for pretraining (Thai columns omitted)",
            },
            {
                "name": "HuggingFaceFW/fineweb-2 (lao_Laoo train)",
                "url": FINEWEB_URL,
                "license": FINEWEB_LICENSE,
                "file": str(fineweb_parquet.relative_to(ROOT))
                if fineweb_parquet.exists()
                else None,
                "sha256": sha256_file(fineweb_parquet)
                if fineweb_parquet.exists()
                else None,
                "documents": fineweb_count,
                "usage": "large-scale Lao web pretraining corpus from Common Crawl; "
                "subject to Common Crawl Terms of Use",
            },
            {
                "name": "bltlab/mot (lao_lao_voanews)",
                "url": MOT_URL,
                "release": MOT_RELEASE,
                "license": MOT_LICENSE,
                "file": str(mot_tgz.relative_to(ROOT)) if mot_tgz.exists() else None,
                "sha256": sha256_file(mot_tgz) if mot_tgz.exists() else None,
                "documents": len(mot_docs),
                "usage": "Lao VOA news article paragraphs; audio/video/photo metadata excluded",
            },
            {
                "name": "HaHVU/HVULao_NLP (CC BY 4.0)",
                "url": HVULAO_URL,
                "doi": HVULAO_DOI,
                "license": HVULAO_LICENSE,
                "files": {
                    p.name: sha256_file(p)
                    for p in [hvulao_train, hvulao_test]
                    if p.exists()
                },
                "documents": len(hvulao_docs),
                "usage": "raw training sentences for pretraining; 1,000-sentence test split held out",
            },
            {
                "name": "GKLMIP/Yunshan-Cup-2020",
                "url": YUNSHAN_URL,
                "license": YUNSHAN_LICENSE,
                "files": {
                    p.name: sha256_file(p)
                    for p in [yunshan_train, yunshan_dev, yunshan_test]
                    if p.exists()
                },
                "documents": len(yunshan_docs),
                "usage": "POS-tagged train+dev reconstructed to raw Lao sentences; "
                "3,000-sentence test split held out",
            },
        ],
        "held_out": [
            {
                "name": "HVULao_NLP test",
                "file": str(hvulao_test.relative_to(ROOT)) if hvulao_test.exists() else None,
                "documents": 1000,
            },
            {
                "name": "Yunshan Cup 2020 test",
                "file": str(yunshan_test.relative_to(ROOT)) if yunshan_test.exists() else None,
                "documents": 3000,
            },
        ],
        "skipped": [
            {
                "name": "BAAI/LaoBench",
                "reason": "evaluation benchmark; not mixed into pretraining",
            },
            {
                "name": "FLORES-200 (lao_Laoo)",
                "reason": "evaluation benchmark; not mixed into pretraining",
            },
            {
                "name": "AIDC-LAOS/aidc-llm-laos-12b",
                "reason": "model weights / LoRA adapter, not a released raw text dataset",
            },
            {
                "name": "SiangLao/lao-asr-thesis-dataset and Laos speech collections",
                "reason": "audio/ASR datasets; not text pretraining",
            },
            {
                "name": "FoVNull/SeqLabeling",
                "reason": "Lao POS corpus duplicates Yunshan Cup 2020 (4,558/4,613 train overlap); skipped",
            },
            {
                "name": "OSCAR / raw Common Crawl",
                "reason": "FineWeb-2 lao shard already provides filtered Common Crawl text",
            },
        ],
    }
    (out_dir / "lao_provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Wrote {out_dir / 'lao_wiki.txt'} ({len(wiki_docs)} docs)")
    print(f"Wrote {out_dir / 'lao_parallel.txt'} ({len(parallel_docs)} docs)")
    print(f"Wrote {out_dir / 'lao_chat.txt'} ({len(chat_docs)} docs)")
    print(f"Wrote {out_dir / 'lao_domains.txt'} ({len(domain_docs)} docs)")
    print(f"Wrote {out_dir / 'owner_chat.txt'} ({len(owner_chat_docs)} docs)")
    print(f"Wrote {out_dir / 'lao_mot.txt'} ({len(mot_docs)} docs)")
    print(f"Wrote {out_dir / 'lao_hvulao.txt'} ({len(hvulao_docs)} docs)")
    print(f"Wrote {out_dir / 'lao_yunshan.txt'} ({len(yunshan_docs)} docs)")
    print(f"Wrote {out_dir / 'lao_fineweb2.txt'} ({fineweb_count} docs)")
    print(f"Wrote {out_dir / 'train.txt'} ({len(combined)} docs)")
    if full_path.exists():
        print(f"Wrote {full_path} ({len(combined) + fineweb_count} docs)")

    hashes = [
        f"{sha256_file(p)}  {p.relative_to(ROOT)}"
        for p in [
            wiki_gz,
            data_dir / "vientiane-thaiembassy.csv",
            data_dir / "vientiane-thaiembassy-sent.csv",
            fineweb_parquet,
            mot_tgz,
            hvulao_train,
            hvulao_test,
            yunshan_train,
            yunshan_dev,
            yunshan_test,
            args.domain_chat_jsonl,
            args.owner_chat_jsonl,
            out_dir / "lao_domains.txt",
            out_dir / "owner_chat.txt",
            out_dir / "train.txt",
            full_path,
        ]
        if p.exists()
    ]
    (data_dir / "sha256sums.txt").write_text("\n".join(hashes) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
