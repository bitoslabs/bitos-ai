#!/usr/bin/env python3
"""Build the canonical BitOS Seed Dataset training package from datasets/lao.

Reads the seed pack under `datasets/lao` (SFT JSONL, pretrain TXT, and held-out
evaluation JSONL), maps source domain names to the BitOS Seed taxonomy, and
writes a deterministic training package:

  <out>/sft/<domain>.jsonl          canonical per-domain SFT files
  <out>/pretrain/<domain>.txt       canonical per-domain pretrain text
  <out>/train/sft_train.jsonl       combined SFT training file (loader-ready)
  <out>/train/pretrain.txt          combined pretrain text
  <out>/evaluation/seed_eval.jsonl  held-out evaluation copy (never train on)
  <out>/manifest.json               counts, mappings, hashes, provenance

The source dataset is not modified. Every emitted SFT and evaluation record
gets the canonical system prompt (so training, chat, and held-out evaluation
share the same prefix) and canonical taxonomy domain metadata; evaluation
records are validated against the SFT IDs so they cannot leak into training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "datasets" / "lao"
DEFAULT_OUT = ROOT / "data" / "bitos_seed" / "v0.1"

# Canonical BitOS Seed taxonomy order (idea-model.md core domains first).
DOMAINS = [
    "garden",
    "farmer",
    "livestock",
    "live_commerce",
    "marketplace",
    "pharmacy",
    "business",
    "general_instruct",
    "thai_lao",
]

# Source filename stem -> canonical taxonomy domain.
SOURCE_DOMAIN_MAP = {
    "garden": "garden",
    "farmer": "farmer",
    "farm": "livestock",
    "live": "live_commerce",
    "market": "marketplace",
    "pharmacy": "pharmacy",
    "business": "business",
    "general_instruct": "general_instruct",
    "thai_lao": "thai_lao",
}

CORE_DOMAINS = DOMAINS[:6]
ADDITIONAL_DOMAINS = DOMAINS[6:]

# Proposal weights from idea-model.md (core six domains sum to 100%).
TARGET_SHARE = {
    "garden": 0.20,
    "farmer": 0.15,
    "livestock": 0.15,
    "live_commerce": 0.15,
    "marketplace": 0.15,
    "pharmacy": 0.20,
}

ALLOWED_ROLES = {"system", "user", "assistant", "tool"}

# Must match DEFAULT_SYSTEM_PROMPT in crates/bitos-ai-cli/src/chat.rs so SFT
# training and chat inference see the same prefix.
CANONICAL_SYSTEM_PROMPT = (
    "You are BitOS Seed, a helpful local-first AI assistant from BitOS Intelligence."
)


def normalize_system_prompt(record: dict[str, Any]) -> dict[str, Any]:
    messages = record.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if (
                isinstance(message, dict)
                and message.get("role") == "system"
                and isinstance(message.get("content"), str)
            ):
                message["content"] = CANONICAL_SYSTEM_PROMPT
    return record


def normalize_record_domain(
    record: dict[str, Any], canonical: str | None = None
) -> dict[str, Any]:
    metadata = record.get("metadata")
    if isinstance(metadata, dict):
        raw = metadata.get("domain")
        if canonical is not None:
            metadata["domain"] = canonical
        elif isinstance(raw, str):
            metadata["domain"] = SOURCE_DOMAIN_MAP.get(raw, raw)
    return record


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as err:
            raise SystemExit(f"{path}:{line_no}: invalid JSON: {err}") from err
        if not isinstance(record, dict):
            raise SystemExit(f"{path}:{line_no}: expected a JSON object")
        records.append(record)
    return records


def validate_record(record: dict[str, Any], where: str) -> None:
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise SystemExit(f"{where}: missing non-empty `messages` array")
    for idx, message in enumerate(messages):
        if not isinstance(message, dict):
            raise SystemExit(f"{where}: message {idx} is not an object")
        role = message.get("role")
        if role not in ALLOWED_ROLES:
            raise SystemExit(f"{where}: message {idx} has unsupported role {role!r}")
        if not isinstance(message.get("content"), str):
            raise SystemExit(f"{where}: message {idx} is missing string `content`")


def build(source: Path, out: Path) -> dict[str, Any]:
    sft_dir = source / "sft"
    pretrain_dir = source / "pretrain"
    eval_path = source / "evaluation" / "seed_eval.jsonl"
    if not sft_dir.is_dir() or not pretrain_dir.is_dir():
        raise SystemExit(f"missing seed dataset directories under {source}")

    sft_by_domain: dict[str, list[dict[str, Any]]] = {d: [] for d in DOMAINS}
    pretrain_by_domain: dict[str, list[str]] = {d: [] for d in DOMAINS}
    pretrain_eval_excluded = {d: 0 for d in DOMAINS}
    language_counts: Counter[str] = Counter()
    source_map: dict[str, str] = {}

    # Load held-out evaluation first so its question/answer lines can be
    # excluded from the pretraining corpus (prevents eval leakage).
    evaluation: list[dict[str, Any]] = []
    eval_message_texts: set[str] = set()
    if eval_path.is_file():
        for line_no, record in enumerate(load_jsonl(eval_path), 1):
            validate_record(record, f"{eval_path}:{line_no}")
            normalize_system_prompt(record)
            normalize_record_domain(record)
            evaluation.append(record)
            for message in record.get("messages", []):
                if (
                    isinstance(message, dict)
                    and message.get("role") in ("user", "assistant")
                    and isinstance(message.get("content"), str)
                    and message["content"].strip()
                ):
                    eval_message_texts.add(" ".join(message["content"].split()))

    for path in sorted(sft_dir.glob("*.jsonl")):
        canonical = SOURCE_DOMAIN_MAP.get(path.stem)
        if canonical is None:
            raise SystemExit(f"unmapped SFT source file: {path.name}")
        source_map[f"sft/{path.name}"] = f"sft/{canonical}.jsonl"
        for line_no, record in enumerate(load_jsonl(path), 1):
            where = f"{path}:{line_no}"
            validate_record(record, where)
            normalize_system_prompt(record)
            normalize_record_domain(record, canonical)
            metadata = record.get("metadata")
            if isinstance(metadata, dict):
                language = metadata.get("language")
                if isinstance(language, str) and language:
                    language_counts[language] += 1
            sft_by_domain[canonical].append(record)

    for path in sorted(pretrain_dir.glob("*.txt")):
        canonical = SOURCE_DOMAIN_MAP.get(path.stem)
        if canonical is None:
            raise SystemExit(f"unmapped pretrain source file: {path.name}")
        source_map[f"pretrain/{path.name}"] = f"pretrain/{canonical}.txt"
        lines: list[str] = []
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if " ".join(line.split()) in eval_message_texts:
                pretrain_eval_excluded[canonical] += 1
                continue
            lines.append(line)
        pretrain_by_domain[canonical].extend(lines)

    if evaluation:
        eval_ids = {str(r.get("id")) for r in evaluation if r.get("id")}
        train_ids = {
            str(r.get("id"))
            for records in sft_by_domain.values()
            for r in records
            if r.get("id")
        }
        overlap = sorted(eval_ids & train_ids)
        if overlap:
            raise SystemExit(f"evaluation IDs overlap training SFT IDs: {overlap}")

    (out / "sft").mkdir(parents=True, exist_ok=True)
    (out / "pretrain").mkdir(parents=True, exist_ok=True)
    (out / "train").mkdir(parents=True, exist_ok=True)
    (out / "evaluation").mkdir(parents=True, exist_ok=True)

    domain_manifest: dict[str, Any] = {}
    all_sft_records: list[dict[str, Any]] = []
    all_pretrain_lines: list[str] = []

    for domain in DOMAINS:
        records = sft_by_domain[domain]
        lines = pretrain_by_domain[domain]
        all_sft_records.extend(records)
        all_pretrain_lines.extend(lines)

        sft_text = "".join(
            json.dumps(r, ensure_ascii=False) + "\n" for r in records
        )
        pretrain_text = "".join(line + "\n" for line in lines)
        (out / "sft" / f"{domain}.jsonl").write_text(sft_text, encoding="utf-8")
        (out / "pretrain" / f"{domain}.txt").write_text(
            pretrain_text, encoding="utf-8"
        )
        domain_manifest[domain] = {
            "target_share": TARGET_SHARE.get(domain),
            "sft_records": len(records),
            "pretrain_lines": len(lines),
            "sft_bytes": len(sft_text.encode("utf-8")),
            "sft_sha256": sha256_bytes(sft_text.encode("utf-8")),
            "pretrain_bytes": len(pretrain_text.encode("utf-8")),
            "pretrain_sha256": sha256_bytes(pretrain_text.encode("utf-8")),
            "pretrain_eval_lines_excluded": pretrain_eval_excluded[domain],
        }

    combined_sft_text = "".join(
        json.dumps(r, ensure_ascii=False) + "\n" for r in all_sft_records
    )
    combined_pretrain_text = "".join(line + "\n" for line in all_pretrain_lines)
    (out / "train" / "sft_train.jsonl").write_text(
        combined_sft_text, encoding="utf-8"
    )
    (out / "train" / "pretrain.txt").write_text(
        combined_pretrain_text, encoding="utf-8"
    )

    if evaluation:
        eval_text = "".join(
            json.dumps(r, ensure_ascii=False) + "\n" for r in evaluation
        )
        (out / "evaluation" / "seed_eval.jsonl").write_text(
            eval_text, encoding="utf-8"
        )
    else:
        eval_text = ""

    manifest = {
        "name": "BitOS Seed Dataset",
        "version": "0.1.0",
        "package": "bitos-seed-v0.1",
        "languages": dict(sorted(language_counts.items())),
        "domains": domain_manifest,
        "core_domains": CORE_DOMAINS,
        "additional_domains": ADDITIONAL_DOMAINS,
        "source_domain_map": source_map,
        "pretrain_eval_lines_excluded": sum(pretrain_eval_excluded.values()),
        "totals": {
            "sft_records": len(all_sft_records),
            "pretrain_lines": len(all_pretrain_lines),
            "evaluation_records": len(evaluation),
        },
        "training_files": {
            "sft_train": {
                "path": "train/sft_train.jsonl",
                "records": len(all_sft_records),
                "bytes": len(combined_sft_text.encode("utf-8")),
                "sha256": sha256_bytes(combined_sft_text.encode("utf-8")),
            },
            "pretrain": {
                "path": "train/pretrain.txt",
                "lines": len(all_pretrain_lines),
                "bytes": len(combined_pretrain_text.encode("utf-8")),
                "sha256": sha256_bytes(combined_pretrain_text.encode("utf-8")),
            },
            "evaluation_holdout": {
                "path": "evaluation/seed_eval.jsonl",
                "records": len(evaluation),
                "bytes": len(eval_text.encode("utf-8")),
                "sha256": sha256_bytes(eval_text.encode("utf-8")),
                "train_on": False,
            },
        },
        "license": "CC0-1.0 (synthetic starter examples)",
        "warning": (
            "Small synthetic starter pack; needs human review; not production "
            "knowledge. Pharmacy content is inventory/store operations only, "
            "not clinical guidance."
        ),
        "generated_by": "scripts/build_bitos_seed_dataset.py",
    }
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    (out / "manifest.json").write_text(manifest_text, encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    manifest = build(args.source, args.out)
    totals = manifest["totals"]
    print(f"Wrote {args.out}")
    print(f"  SFT records:        {totals['sft_records']}")
    print(f"  Pretrain lines:     {totals['pretrain_lines']}")
    print(f"  Evaluation records: {totals['evaluation_records']}")
    for domain, info in manifest["domains"].items():
        share = info["target_share"]
        share_text = f"{share:.0%}" if share is not None else "extra"
        print(
            f"  {domain:16s} sft={info['sft_records']:3d} "
            f"pretrain={info['pretrain_lines']:3d} "
            f"target_share={share_text}"
        )


if __name__ == "__main__":
    main()
