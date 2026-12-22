#!/usr/bin/env python3
"""Combine all local Lao/TH/EN chat JSONL datasets into one clean SFT file.

Normalizes every conversation to `DEFAULT_SYSTEM_PROMPT` from
`crates/bitos-ai-cli/src/chat.rs`, adds casual English + romanized Lao
greetings (`hi`, `sabaide`, `khob jai`, etc.), and deduplicates exact matches.

Outputs (under data/corpus/, gitignored):
  - data/corpus/lao_chat_combined.jsonl
  - data/corpus/lao_chat_combined_manifest.json
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "corpus"
OUT_PATH = CORPUS_DIR / "lao_chat_combined.jsonl"
MANIFEST_PATH = CORPUS_DIR / "lao_chat_combined_manifest.json"

DEFAULT_SYSTEM_PROMPT = (
    "You are BitOS Seed, a helpful local-first AI assistant from BitOS Intelligence."
)

SOURCES = [
    ("lao_chat_mini", CORPUS_DIR / "lao_chat_mini.jsonl"),
    ("lao_chat", CORPUS_DIR / "lao_chat.jsonl"),
    ("lao_domains", CORPUS_DIR / "lao_domains.jsonl"),
    ("seed_sft", CORPUS_DIR / "seed_sft.jsonl"),
]

# Extra casual greetings in English and romanized Lao (Lao-in-Latin)
EXTRA_CASUAL: list[tuple[str, str]] = [
    ("hi", "ສະບາຍດີ! ຂ້ອຍແມ່ນ BitOS Seed. ມີຫຍັງໃຫ້ຂ້ອຍຊ່ວຍມື້ນີ້ບໍ່?"),
    ("Hi!", "Hi! I am BitOS Seed. How can I help you today?"),
    ("hello", "Hello! ສະບາຍດີ! I can help in Lao, Thai, and English."),
    ("hey", "ສະບາຍດີ! ມີຫຍັງໃຫ້ຊ່ວຍບໍ່?"),
    ("sabaide", "ສະບາຍດີ! ຍິນດີທີ່ໄດ້ລົມກັບເຈົ້າ. ມີຫຍັງໃຫ້ຂ້ອຍຊ່ວຍບໍ່?"),
    ("sabaidee", "ສະບາຍດີ! ເຈົ້າສະບາຍດີບໍ່? ມີຫຍັງໃຫ້ຂ້ອຍຊ່ວຍບໍ່?"),
    ("sabaidee bor", "ສະບາຍດີຂອບໃຈ! ແລ້ວເຈົ້າເດ ສະບາຍດີບໍ່?"),
    ("khob jai", "ບໍ່ເປັນຫຍັງເດີ້! ຍິນດີຊ່ວຍສະເໝີ."),
    ("khob jai lai lai", "ບໍ່ເປັນຫຍັງເດີ້! ຖ້າມີຄຳຖາມຫຍັງ ຖາມຂ້ອຍໄດ້ທຸກເວລາ."),
    ("chao chue yang", "ຂ້ອຍແມ່ນ BitOS Seed, ຜູ້ຊ່ວຍ AI ແບບ local-first ຈາກ BitOS Intelligence."),
    ("pen naeo dai", "ສະບາຍດີຂອບໃຈ! ມື້ນີ້ຂ້ອຍພ້ອມຊ່ວຍເຈົ້າແລ້ວ."),
    ("la kon", "ລາກ່ອນ! ແລ້ວພົບກັນໃໝ່ ຂໍໃຫ້ໂຊກດີ."),
    ("Who are you?", "I am BitOS Seed, a helpful local-first AI assistant from BitOS Intelligence."),
    ("What is your name?", "My name is BitOS Seed."),
    ("ເຈົ້າຊື່ຫຍັງ?", "ຂ້ອຍຊື່ BitOS Seed, ຜູ້ຊ່ວຍ AI ແບບ local-first ທີ່ສື່ສານພາສາລາວໄດ້."),
    ("ຂ້ອຍຊື່ຫຍັງ?", "ຂ້ອຍຍັງບໍ່ຮູ້ຊື່ຂອງເຈົ້າເທື່ອ. ເຈົ້າຊື່ຫຍັງ?"),
    ("ຂອບໃຈເດີ້", "ບໍ່ເປັນຫຍັງເດີ້! ມີຫຍັງໃຫ້ຊ່ວຍອີກບໍ່?"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_messages(raw_messages: list[dict]) -> list[dict[str, str]]:
    """Replace or prepend the system prompt with DEFAULT_SYSTEM_PROMPT."""
    cleaned: list[dict[str, str]] = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
    for msg in raw_messages:
        role = str(msg.get("role", "")).strip()
        content = str(msg.get("content", "")).strip()
        if role in ("user", "assistant", "tool") and content:
            cleaned.append({"role": role, "content": content})
    return cleaned


def main() -> None:
    seen: set[str] = set()
    output_rows: list[str] = []
    source_counts: dict[str, int] = {}
    duplicates = 0

    for name, path in SOURCES:
        if not path.is_file():
            print(f"Skipping missing source: {path}")
            continue
        count = 0
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                raw_msgs = rec.get("messages")
                if not isinstance(raw_msgs, list):
                    continue
                msgs = normalize_messages(raw_msgs)
                if len(msgs) < 3:
                    continue
                key = json.dumps(msgs, ensure_ascii=False, sort_keys=True)
                if key in seen:
                    duplicates += 1
                    continue
                seen.add(key)
                output_rows.append(
                    json.dumps({"source": name, "messages": msgs}, ensure_ascii=False)
                )
                count += 1
        source_counts[name] = count

    extra_count = 0
    for user_text, assistant_text in EXTRA_CASUAL:
        msgs = [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ]
        key = json.dumps(msgs, ensure_ascii=False, sort_keys=True)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        output_rows.append(
            json.dumps({"source": "extra_casual", "messages": msgs}, ensure_ascii=False)
        )
        extra_count += 1
    source_counts["extra_casual"] = extra_count

    OUT_PATH.write_text("\n".join(output_rows) + "\n", encoding="utf-8")

    manifest = {
        "name": "lao_chat_combined",
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "total_conversations": len(output_rows),
        "duplicates_removed": duplicates,
        "sources": source_counts,
        "file": {
            "path": str(OUT_PATH.relative_to(ROOT)),
            "bytes": OUT_PATH.stat().st_size,
            "sha256": sha256_file(OUT_PATH),
        },
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote {len(output_rows)} unique conversations "
        f"(removed {duplicates} duplicates) -> {OUT_PATH.relative_to(ROOT)} "
        f"({OUT_PATH.stat().st_size} bytes)"
    )
    print("Sources:", source_counts)


if __name__ == "__main__":
    main()
