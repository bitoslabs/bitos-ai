#!/usr/bin/env python3
"""Filter real Lao full-text documents by topic keywords.

Scans `data/corpus/lao_wiki.txt`, `lao_mot.txt`, and `lao_fineweb2.txt`
(one document per line) and writes one full-text corpus per topic under
`data/corpus/topics/`, plus a manifest with counts and SHA-256 hashes.
"""

from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "corpus"
OUT_DIR = CORPUS_DIR / "topics"

SOURCES = [
    ("wiki", CORPUS_DIR / "lao_wiki.txt"),
    ("mot", CORPUS_DIR / "lao_mot.txt"),
    ("fineweb2", CORPUS_DIR / "lao_fineweb2.txt"),
]

TOPICS: dict[str, list[str]] = {
    "garden": ["ສວນ", "ປູກຜັກ", "ການເຮັດສວນ", "ໄມ້ດອກ", "ໄມ້ປະດັບ"],
    "farmer": ["ກະສິກອນ", "ກະສິກຳ", "ຊາວນາ", "ໄຮ່ນາ", "ປູກເຂົ້າ", "ລ້ຽງສັດ", "ຟາມ"],
    "frame": ["ກອບຮູບ", "ກອບປ່ອງຢ້ຽມ", "ໂຄງຮ່າງ", "ກອບໂຄງ", "ກອບລົດຖີບ"],
    "live": ["ດຳລົງຊີວິດ", "ການດຳລົງຊີວິດ", "ອາໄສຢູ່", "ຖ່າຍທອດສົດ", "live streaming", "live broadcast"],
    "market": ["ຕະຫຼາດ", "ຕະຫລາດ", "ຕະຫຼາດນັດ", "ການຊື້ຂາຍ", "ລາຄາສິນຄ້າ"],
    "pharmacy": ["ຮ້ານຂາຍຢາ", "ໃບສັ່ງຢາ", "ຜົນຂ້າງຄຽງ", "ຢາປາດສະຈາກແພດ", "ການກິນຢາ", "ຂາຍຢາ", "ເພັດທະບານ"],
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    handles = {
        topic: (OUT_DIR / f"{topic}.txt").open("w", encoding="utf-8", buffering=1 << 20)
        for topic in TOPICS
    }
    counts: dict[str, collections.Counter[str]] = {
        topic: collections.Counter() for topic in TOPICS
    }
    source_counts: dict[str, int] = {}
    try:
        for source_name, path in SOURCES:
            if not path.exists():
                print(f"skip missing: {path}")
                continue
            total = 0
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    text = line.rstrip("\n")
                    if not text:
                        continue
                    total += 1
                    for topic, keywords in TOPICS.items():
                        if any(keyword in text for keyword in keywords):
                            handles[topic].write(text + "\n")
                            counts[topic][source_name] += 1
            source_counts[source_name] = total
    finally:
        for handle in handles.values():
            handle.close()

    manifest = {
        "generated_by": "scripts/filter_lao_topics.py",
        "sources": source_counts,
        "topics": {},
    }
    total_docs = 0
    for topic, keywords in TOPICS.items():
        path = OUT_DIR / f"{topic}.txt"
        by_source = dict(counts[topic])
        count = sum(by_source.values())
        total_docs += count
        manifest["topics"][topic] = {
            "file": str(path.relative_to(ROOT)),
            "keywords": keywords,
            "documents": count,
            "by_source": by_source,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        print(f"{topic:10s} {count:6d} docs  {path.stat().st_size / 1e6:7.1f} MB  {path}")

    manifest["total_match_rows"] = total_docs
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUT_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
