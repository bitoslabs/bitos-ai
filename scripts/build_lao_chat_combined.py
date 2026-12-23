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
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "corpus"
OUT_PATH = CORPUS_DIR / "lao_chat_combined.jsonl"
MANIFEST_PATH = CORPUS_DIR / "lao_chat_combined_manifest.json"

DEFAULT_SYSTEM_PROMPT = (
    "You are BitOS Seed, a helpful local-first AI assistant from BitOS Intelligence."
)

# Priority order: earlier sources win when two rows share the same normalized user prompt.
# `lao_facts_sft` is first so verified concise factual/math answers override verbose duplicates.
SOURCES = [
    ("lao_facts_sft", CORPUS_DIR / "lao_facts_sft.jsonl"),
    ("seed_sft", CORPUS_DIR / "seed_sft.jsonl"),
    ("lao_chat_mini", CORPUS_DIR / "lao_chat_mini.jsonl"),
    ("lao_domains", CORPUS_DIR / "lao_domains.jsonl"),
    ("lao_chat", CORPUS_DIR / "lao_chat.jsonl"),
]

# Known typo & identity normalizations applied to every message.
TEXT_FIXES: list[tuple[str, str]] = [
    ("ຂໍຫ້ອຍໆ ", ""),
    ("ຂໍຫ້ອຍໆ", ""),
    ("BitOS Local", "BitOS Seed"),
    ("BitOS AI", "BitOS Seed"),
    ("lao-nano-1", "BitOS Seed"),
]

# Extra casual greetings in English and romanized Lao (Lao-in-Latin)
EXTRA_CASUAL: list[tuple[str, str]] = [
    ("hi", "ສະບາຍດີ! ຂ້ອຍແມ່ນ BitOS Seed. ມີຫຍັງໃຫ້ຂ້ອຍຊ່ວຍມື້ນີ້ບໍ່?"),
    ("hey", "ສະບາຍດີ! ມີຫຍັງໃຫ້ຂ້ອຍຊ່ວຍບໍ່?"),
    ("sabaide", "ສະບາຍດີ! ຍິນດີທີ່ໄດ້ລົມກັບເຈົ້າ. ມີຫຍັງໃຫ້ຂ້ອຍຊ່ວຍບໍ່?"),
    ("sabaidee", "ສະບາຍດີ! ເຈົ້າສະບາຍດີບໍ່? ມີຫຍັງໃຫ້ຂ້ອຍຊ່ວຍບໍ່?"),
    ("sabaidee bor", "ສະບາຍດີຂອບໃຈ! ແລ້ວເຈົ້າເດ ສະບາຍດີບໍ່?"),
    ("khob jai", "ບໍ່ເປັນຫຍັງເດີ້! ຍິນດີຊ່ວຍສະເໝີ."),
    ("khob jai lai lai", "ບໍ່ເປັນຫຍັງເດີ້! ຖ້າມີຄຳຖາມຫຍັງ ຖາມຂ້ອຍໄດ້ທຸກເວລາ."),
    ("chao chue yang", "ຂ້ອຍແມ່ນ BitOS Seed, ຜູ້ຊ່ວຍ AI ແບບ local-first ຈາກ BitOS Intelligence."),
    ("pen naeo dai", "ສະບາຍດີຂອບໃຈ! ມື້ນີ້ຂ້ອຍພ້ອມຊ່ວຍເຈົ້າແລ້ວ."),
    ("la kon", "ລາກ່ອນ! ແລ້ວພົບກັນໃໝ່ ຂໍໃຫ້ໂຊກດີ."),
    ("ຂ້ອຍຊື່ຫຍັງ?", "ຂ້ອຍຍັງບໍ່ຮູ້ຊື່ຂອງເຈົ້າເທື່ອ. ເຈົ້າຊື່ຫຍັງ?"),
    ("ຂອບໃຈເດີ້", "ບໍ່ເປັນຫຍັງເດີ້! ມີຫຍັງໃຫ້ຊ່ວຍອີກບໍ່?"),
]

_PUNCT_RE = re.compile(r"[\s?!.,\"'\u201c\u201d]+")
_MULTISPACE_RE = re.compile(r"[ \t]{2,}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_text(text: str) -> tuple[str, int]:
    fixes = 0
    out = text.strip()
    for bad, good in TEXT_FIXES:
        if bad in out:
            out = out.replace(bad, good)
            fixes += 1
    out = _MULTISPACE_RE.sub(" ", out)
    return out.strip(), fixes


def prompt_key(messages: list[dict[str, str]]) -> str:
    """Normalized key from the first user turn (plus turn count so multi-turn stays distinct)."""
    first_user = _PUNCT_RE.sub("", messages[1]["content"].lower())
    return f"{len(messages)}:{first_user}"


def normalize_messages(raw_messages: list[dict]) -> tuple[list[dict[str, str]], int]:
    """Replace or prepend the system prompt with DEFAULT_SYSTEM_PROMPT and clean text."""
    total_fixes = 0
    cleaned: list[dict[str, str]] = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
    for msg in raw_messages:
        role = str(msg.get("role", "")).strip()
        raw_content = str(msg.get("content", ""))
        if role in ("user", "assistant", "tool"):
            content, fixes = clean_text(raw_content)
            total_fixes += fixes
            if content:
                cleaned.append({"role": role, "content": content})
    return cleaned, total_fixes


def main() -> None:
    seen_prompts: set[str] = set()
    output_rows: list[str] = []
    source_counts: dict[str, int] = {}
    duplicates = 0
    total_fixes = 0
    role_errors = 0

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
                msgs, fixes = normalize_messages(raw_msgs)
                total_fixes += fixes
                if len(msgs) < 3 or len(msgs) % 2 != 1:
                    role_errors += 1
                    continue
                valid_roles = all(
                    msgs[i]["role"] == ("user" if i % 2 == 1 else "assistant")
                    for i in range(1, len(msgs))
                )
                if not valid_roles:
                    role_errors += 1
                    continue
                key = prompt_key(msgs)
                if key in seen_prompts:
                    duplicates += 1
                    continue
                seen_prompts.add(key)
                output_rows.append(
                    json.dumps({"source": name, "messages": msgs}, ensure_ascii=False)
                )
                count += 1
        source_counts[name] = count

    extra_count = 0
    for user_text, assistant_text in EXTRA_CASUAL:
        msgs, fixes = normalize_messages(
            [
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": assistant_text},
            ]
        )
        total_fixes += fixes
        key = prompt_key(msgs)
        if key in seen_prompts:
            duplicates += 1
            continue
        seen_prompts.add(key)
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
        "text_fixes_applied": total_fixes,
        "role_errors_skipped": role_errors,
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
        f"(removed {duplicates} duplicates, applied {total_fixes} text fixes, "
        f"skipped {role_errors} role errors) -> {OUT_PATH.relative_to(ROOT)} "
        f"({OUT_PATH.stat().st_size} bytes)"
    )
    print("Sources:", source_counts)


if __name__ == "__main__":
    main()
