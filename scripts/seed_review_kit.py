#!/usr/bin/env python3
"""BitOS Seed human / native-speaker review kit (MODEL_FAMILY_PLAN Phase 1).

Bridges the data audit with human review:

  export  Reads `data/bitos_seed/v0.1`, attaches audit flags, and writes an
          editable `review.csv` + `review.jsonl` queue (UTF-8 CSV for
          spreadsheets, JSONL for tools) with a README and manifest.
  import  Validates completed `decision` columns (`approve`, `needs_edit`,
          `reject`), applies optional `edited_user`/`edited_assistant` text,
          updates `metadata.review_status`/`reviewed_by`/`review_notes`, and
          writes reviewed SFT/eval split copies (rejected records excluded and
          archived separately).

The script is stdlib-only (Python 3.9 compatible), never overwrites outputs
without `--force`, and supports `--self-test`.

Examples:
  python3 scripts/seed_review_kit.py --self-test
  python3 scripts/seed_review_kit.py export \\
      --dataset data/bitos_seed/v0.1 --output-dir data/seed_review
  python3 scripts/seed_review_kit.py import \\
      --dataset data/bitos_seed/v0.1 \\
      --input data/seed_review/review.csv \\
      --output-dir data/seed_review/merged
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from seed_data_audit import (  # noqa: E402
    SOURCE_DOMAIN_ALIASES,
    audit_package,
)

EXPORT_SCHEMA = "bitos-ai.seed-review-kit.v1"
IMPORT_SCHEMA = "bitos-ai.seed-review-merge.v1"
DEFAULT_DATASET = "data/bitos_seed/v0.1"
DEFAULT_OUTPUT_DIR = "data/seed_review"
REVIEW_COLUMNS = [
    "record_id",
    "split",
    "domain",
    "language",
    "current_review_status",
    "license",
    "source_type",
    "dataset_version",
    "record_sha256",
    "flags",
    "system_prompt",
    "user",
    "assistant",
    "decision",
    "reviewer",
    "edited_user",
    "edited_assistant",
    "notes",
]
DECISION_ALIASES = {
    "approve": "approved",
    "approved": "approved",
    "reviewed": "approved",
    "ok": "approved",
    "needs_edit": "needs_edit",
    "needs-edit": "needs_edit",
    "needs edit": "needs_edit",
    "reject": "rejected",
    "rejected": "rejected",
    "remove": "rejected",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_path(root: Path, raw: str) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else root / path


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def record_sha256(record: Dict[str, Any]) -> str:
    payload = json.dumps(record, ensure_ascii=False, sort_keys=True)
    return sha256_bytes(payload.encode("utf-8"))


def parse_csv_list(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.replace(";", ",").split(",") if item.strip()]


def normalize_domain(raw: str) -> str:
    value = raw.strip().lower().replace("-", "_")
    if value.startswith("bitos-seed-"):
        value = value[len("bitos-seed-") :]
    value = value.replace("-", "_")
    return SOURCE_DOMAIN_ALIASES.get(value, value)


def load_jsonl_with_ids(
    path: Path,
) -> Tuple[List[Tuple[int, Dict[str, Any]]], Dict[str, Tuple[int, int, Dict[str, Any]]], List[str]]:
    errors: List[str] = []
    rows: List[Tuple[int, Dict[str, Any]]] = []
    by_id: Dict[str, Tuple[int, int, Dict[str, Any]]] = {}
    if not path.is_file():
        return rows, by_id, [f"missing file: {path}"]
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{path}:{line_no}: invalid JSON: {exc}")
            continue
        if not isinstance(record, dict):
            errors.append(f"{path}:{line_no}: record is not a JSON object")
            continue
        record_id = record.get("id")
        if not isinstance(record_id, str) or not record_id.strip():
            errors.append(f"{path}:{line_no}: missing string `id`")
            continue
        record_id = record_id.strip()
        if record_id in by_id:
            errors.append(f"{path}:{line_no}: duplicate record id `{record_id}`")
            continue
        index = len(rows)
        rows.append((line_no, record))
        by_id[record_id] = (line_no, index, record)
    return rows, by_id, errors


def messages_by_role(
    messages: Sequence[Dict[str, Any]], role: str
) -> List[str]:
    return [
        str(message.get("content", ""))
        for message in messages
        if isinstance(message, dict) and message.get("role") == role
    ]


def review_flags(audit_report: Dict[str, Any]) -> Dict[str, List[str]]:
    flags: Dict[str, List[str]] = defaultdict(list)

    def add(record_id: Optional[str], flag: str) -> None:
        if record_id and flag not in flags[record_id]:
            flags[record_id].append(flag)

    for finding in audit_report.get("findings", []):
        code = finding.get("code")
        ctx = finding.get("context") or {}
        if code in ("near_duplicate_training_examples", "train_eval_near_duplicate"):
            for item in ctx.get("examples", []):
                left = item.get("left_id")
                right = item.get("right_id")
                sim = item.get("similarity")
                prefix = "near_duplicate" if code == "near_duplicate_training_examples" else "train_eval_near_duplicate"
                add(left, f"{prefix}:{right}:{sim}")
                add(right, f"{prefix}:{left}:{sim}")
        elif code == "train_eval_text_overlap":
            for item in ctx.get("examples", []):
                add(item.get("eval_id"), "train_eval_text_overlap")
                add(item.get("sft_id"), "train_eval_text_overlap")
        elif code == "eval_text_in_pretrain":
            for item in ctx.get("examples", []):
                add(item.get("eval_id"), "eval_text_in_pretrain")
    return flags


def collect_export_rows(
    dataset_dir: Path,
    *,
    domains: Sequence[str],
    languages: Sequence[str],
    split_filter: str = "all",
    unreviewed_only: bool = False,
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    sft_path = dataset_dir / "train" / "sft_train.jsonl"
    eval_path = dataset_dir / "evaluation" / "seed_eval.jsonl"
    sft_rows, sft_by_id, sft_errors = load_jsonl_with_ids(sft_path)
    eval_rows, eval_by_id, eval_errors = load_jsonl_with_ids(eval_path)
    load_errors = sft_errors + eval_errors
    if load_errors:
        raise RuntimeError("; ".join(load_errors))
    overlap = sorted(set(sft_by_id) & set(eval_by_id))
    if overlap:
        raise RuntimeError(f"SFT/evaluation record ID overlap: {', '.join(overlap[:10])}")

    audit_report = audit_package(dataset_dir)
    flags = review_flags(audit_report)
    domain_set = {normalize_domain(item) for item in domains}
    language_set = set(languages)

    rows: List[Dict[str, str]] = []
    for split, entries in (("sft", sft_rows), ("eval", eval_rows)):
        if split_filter != "all" and split_filter != split:
            continue
        for _, record in entries:
            record_id = str(record["id"]).strip()
            messages = record.get("messages")
            if not isinstance(messages, list):
                messages = []
            metadata = record.get("metadata")
            if not isinstance(metadata, dict):
                metadata = {}
            domain = normalize_domain(str(metadata.get("domain", "")))
            language = str(metadata.get("language", ""))
            if domain_set and domain not in domain_set:
                continue
            if language_set and language not in language_set:
                continue
            review_status = str(metadata.get("review_status", ""))
            if unreviewed_only and review_status == "reviewed":
                continue
            rows.append(
                {
                    "record_id": record_id,
                    "split": split,
                    "domain": domain,
                    "language": language,
                    "current_review_status": review_status,
                    "license": str(metadata.get("license", "")),
                    "source_type": str(metadata.get("source_type", "")),
                    "dataset_version": str(metadata.get("dataset_version", "")),
                    "record_sha256": record_sha256(record),
                    "flags": ";".join(sorted(flags.get(record_id, []))),
                    "system_prompt": "\n".join(messages_by_role(messages, "system")),
                    "user": "\n".join(messages_by_role(messages, "user")),
                    "assistant": "\n".join(messages_by_role(messages, "assistant")),
                    "decision": "",
                    "reviewer": "",
                    "edited_user": "",
                    "edited_assistant": "",
                    "notes": "",
                }
            )
    return rows, audit_report


def write_export(
    dataset_dir: Path,
    output_dir: Path,
    rows: Sequence[Dict[str, str]],
    audit_report: Dict[str, Any],
    *,
    force: bool = False,
) -> Dict[str, Any]:
    output_dir = output_dir.resolve()
    paths = {
        "csv": output_dir / "review.csv",
        "jsonl": output_dir / "review.jsonl",
        "readme": output_dir / "README.md",
        "manifest": output_dir / "manifest.json",
    }
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing and not force:
        raise RuntimeError(
            "review kit output already exists (use --force to overwrite): "
            + ", ".join(existing)
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    with paths["csv"].open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    paths["jsonl"].write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )

    domain_counts = Counter(row["domain"] for row in rows)
    language_counts = Counter(row["language"] for row in rows)
    split_counts = Counter(row["split"] for row in rows)
    flagged = sum(1 for row in rows if row["flags"])
    readme = [
        "# BitOS Seed Human Review Kit",
        "",
        f"- **Dataset:** `{dataset_dir}`",
        f"- **Records in queue:** {len(rows)}",
        f"- **Flagged records:** {flagged}",
        f"- **Audit findings:** {audit_report['summary']['errors']} errors, "
        f"{audit_report['summary']['warnings']} warnings",
        "",
        "## How to review",
        "",
        "1. Open `review.csv` (UTF-8, spreadsheet-friendly) or edit `review.jsonl`.",
        "2. For each row set `decision` to `approve`, `needs_edit`, or `reject`.",
        "3. Optional: fill `edited_user` / `edited_assistant` for single-turn",
        "   corrections, add `reviewer` and `notes`.",
        "4. Leave `decision` empty to skip a row.",
        "5. Validate/import reviewed rows:",
        "",
        "```bash",
        "python3 scripts/seed_review_kit.py import \\",
        "  --dataset data/bitos_seed/v0.1 \\",
        "  --input data/seed_review/review.csv \\",
        "  --output-dir data/seed_review/merged",
        "```",
        "",
        "`import` writes updated `sft_train.jsonl` / `seed_eval.jsonl` copies",
        "(rejected rows excluded and archived in `rejected.jsonl`) plus a review",
        "report. It never mutates the canonical dataset package.",
        "",
        "## Queue counts",
        "",
        "| Split | Records |",
        "| :--- | ---: |",
    ]
    for split, count in sorted(split_counts.items()):
        readme.append(f"| `{split}` | {count} |")
    readme.extend(["", "| Domain | Records |", "| :--- | ---: |"])
    for domain, count in sorted(domain_counts.items()):
        readme.append(f"| `{domain}` | {count} |")
    readme.extend(["", "| Language | Records |", "| :--- | ---: |"])
    for language, count in sorted(language_counts.items()):
        readme.append(f"| `{language}` | {count} |")
    if audit_report.get("findings"):
        readme.extend(["", "## Audit flags", ""])
        for finding in audit_report["findings"]:
            readme.append(
                f"- `{finding['code']}` ({finding['severity']}): {finding['message']}"
            )
    paths["readme"].write_text("\n".join(readme) + "\n", encoding="utf-8")

    manifest = {
        "schema": EXPORT_SCHEMA,
        "generated_at": utc_now(),
        "dataset": str(dataset_dir),
        "output_dir": str(output_dir),
        "records": len(rows),
        "flagged_records": flagged,
        "counts": {
            "split": dict(sorted(split_counts.items())),
            "domain": dict(sorted(domain_counts.items())),
            "language": dict(sorted(language_counts.items())),
        },
        "audit_summary": audit_report["summary"],
        "files": {
            name: {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for name, path in paths.items()
            if name != "manifest"
        },
        "records_sha256": {
            row["record_id"]: row["record_sha256"] for row in sorted(rows, key=lambda r: r["record_id"])
        },
    }
    paths["manifest"].write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def export_review_kit(
    dataset_dir: Path,
    output_dir: Path,
    *,
    domains: Sequence[str] = (),
    languages: Sequence[str] = (),
    split_filter: str = "all",
    unreviewed_only: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    rows, audit_report = collect_export_rows(
        dataset_dir,
        domains=domains,
        languages=languages,
        split_filter=split_filter,
        unreviewed_only=unreviewed_only,
    )
    return write_export(dataset_dir, output_dir, rows, audit_report, force=force)


def normalize_decision(raw: str) -> Optional[str]:
    value = raw.strip().lower()
    if not value:
        return None
    value = " ".join(value.replace("-", " ").replace("_", " ").split())
    # Re-add underscore mapping for canonical tokens.
    normalized = {
        "needs edit": "needs_edit",
        "approve": "approved",
        "approved": "approved",
        "reviewed": "approved",
        "ok": "approved",
        "reject": "rejected",
        "rejected": "rejected",
        "remove": "rejected",
    }.get(value)
    if normalized is None:
        raise ValueError(
            f"unsupported review decision `{raw}` (expected approve | needs_edit | reject)"
        )
    return normalized


def read_review_input(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"review input not found: {path}")
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        rows: List[Dict[str, str]] = []
        for line_no, raw in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            line = raw.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_no}: review row is not an object")
            rows.append({str(k): "" if v is None else str(v) for k, v in record.items()})
        return rows
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no CSV header")
        if "record_id" not in reader.fieldnames:
            raise ValueError(f"{path} is missing required `record_id` column")
        rows = []
        for row in reader:
            if row is None:
                continue
            cleaned = {str(k): "" if v is None else str(v) for k, v in row.items()}
            if not any(value.strip() for value in cleaned.values()):
                continue
            rows.append(cleaned)
        return rows


def import_review_decisions(
    dataset_dir: Path,
    input_path: Path,
    output_dir: Path,
    *,
    force: bool = False,
) -> Dict[str, Any]:
    dataset_dir = dataset_dir.resolve()
    output_dir = output_dir.resolve()
    sft_path = dataset_dir / "train" / "sft_train.jsonl"
    eval_path = dataset_dir / "evaluation" / "seed_eval.jsonl"
    sft_rows_raw, sft_by_id, sft_errors = load_jsonl_with_ids(sft_path)
    eval_rows_raw, eval_by_id, eval_errors = load_jsonl_with_ids(eval_path)
    load_errors = sft_errors + eval_errors
    if load_errors:
        raise RuntimeError("; ".join(load_errors))
    all_ids = {**sft_by_id, **eval_by_id}
    if len(all_ids) != len(sft_by_id) + len(eval_by_id):
        raise RuntimeError("duplicate record IDs across SFT/evaluation splits")

    raw_rows = read_review_input(input_path)
    errors: List[str] = []
    seen_ids: Set[str] = set()
    decisions: List[Dict[str, Any]] = []
    skipped_blank = 0
    reviewed_at = utc_now()

    updated_sft = [copy.deepcopy(record) for _, record in sft_rows_raw]
    updated_eval = [copy.deepcopy(record) for _, record in eval_rows_raw]
    rejected_sft: Set[str] = set()
    rejected_eval: Set[str] = set()

    for row_no, row in enumerate(raw_rows, start=2):
        record_id = str(row.get("record_id", "")).strip()
        if not record_id:
            if any(
                str(row.get(key, "")).strip()
                for key in ("decision", "reviewer", "edited_user", "edited_assistant", "notes")
            ):
                errors.append(f"row {row_no}: non-empty review fields but missing record_id")
            continue
        if record_id in seen_ids:
            errors.append(f"row {row_no}: duplicate review rows for `{record_id}`")
            continue
        seen_ids.add(record_id)
        if record_id not in all_ids:
            errors.append(f"row {row_no}: unknown record_id `{record_id}`")
            continue
        current_record = all_ids[record_id][2]
        expected_sha = str(row.get("record_sha256", "")).strip()
        if expected_sha and expected_sha != record_sha256(current_record):
            errors.append(
                f"row {row_no}: stale record_sha256 for `{record_id}` "
                "(review sheet was exported from a different record revision)"
            )
            continue
        decision_raw = str(row.get("decision", ""))
        try:
            decision = normalize_decision(decision_raw)
        except ValueError as exc:
            errors.append(f"row {row_no}: {exc}")
            continue
        if decision is None:
            skipped_blank += 1
            continue
        reviewer = str(row.get("reviewer", "")).strip()
        notes = str(row.get("notes", "")).strip()
        edited_user = str(row.get("edited_user", ""))
        edited_assistant = str(row.get("edited_assistant", ""))
        edits: List[str] = []
        updated = copy.deepcopy(current_record)
        messages = updated.get("messages")
        if not isinstance(messages, list):
            errors.append(f"row {row_no}: record `{record_id}` has no messages array")
            continue
        if edited_user.strip():
            user_indices = [
                idx
                for idx, message in enumerate(messages)
                if isinstance(message, dict) and message.get("role") == "user"
            ]
            if len(user_indices) != 1:
                errors.append(
                    f"row {row_no}: edited_user requires exactly one user turn in `{record_id}`"
                )
                continue
            messages[user_indices[0]]["content"] = edited_user
            edits.append("user")
        if edited_assistant.strip():
            assistant_indices = [
                idx
                for idx, message in enumerate(messages)
                if isinstance(message, dict) and message.get("role") == "assistant"
            ]
            if len(assistant_indices) != 1:
                errors.append(
                    f"row {row_no}: edited_assistant requires exactly one assistant turn in `{record_id}`"
                )
                continue
            messages[assistant_indices[0]]["content"] = edited_assistant
            edits.append("assistant")
        metadata = updated.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
            updated["metadata"] = metadata
        previous_status = metadata.get("review_status")
        metadata["review_status"] = {
            "approved": "reviewed",
            "needs_edit": "needs_edit",
            "rejected": "rejected",
        }[decision]
        if reviewer:
            metadata["reviewed_by"] = reviewer
        if notes:
            metadata["review_notes"] = notes
        metadata["reviewed_at"] = reviewed_at
        if edits:
            metadata["review_edits"] = ",".join(edits)
        decision_record = {
            "record_id": record_id,
            "split": "sft" if record_id in sft_by_id else "eval",
            "decision": decision,
            "reviewer": reviewer,
            "notes": notes,
            "edited": edits,
            "previous_review_status": previous_status,
            "original_sha256": record_sha256(all_ids[record_id][2]),
            "updated_sha256": record_sha256(updated),
        }
        decisions.append(decision_record)
        if record_id in sft_by_id:
            _, index, _ = sft_by_id[record_id]
            if decision == "rejected":
                rejected_sft.add(record_id)
            else:
                updated_sft[index] = updated
        else:
            _, index, _ = eval_by_id[record_id]
            if decision == "rejected":
                rejected_eval.add(record_id)
            else:
                updated_eval[index] = updated

    if errors:
        raise ValueError(
            "review import validation failed:\n  - " + "\n  - ".join(errors[:25])
        )

    final_sft = [
        record
        for record in updated_sft
        if str(record.get("id")) not in rejected_sft
    ]
    final_eval = [
        record
        for record in updated_eval
        if str(record.get("id")) not in rejected_eval
    ]
    rejected_records = [
        record
        for record in (*updated_sft, *updated_eval)
        if str(record.get("id")) in (rejected_sft | rejected_eval)
    ]

    outputs = {
        "sft_train": output_dir / "sft_train.jsonl",
        "evaluation": output_dir / "seed_eval.jsonl",
        "rejected": output_dir / "rejected.jsonl",
        "decisions": output_dir / "review_decisions.jsonl",
        "report": output_dir / "review_report.json",
        "readme": output_dir / "README.md",
    }
    existing = [str(path) for path in outputs.values() if path.exists()]
    if existing and not force:
        raise RuntimeError(
            "review import outputs already exist (use --force to overwrite): "
            + ", ".join(existing)
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    def write_split(path: Path, records: Sequence[Dict[str, Any]]) -> None:
        path.write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )

    write_split(outputs["sft_train"], final_sft)
    write_split(outputs["evaluation"], final_eval)
    write_split(outputs["rejected"], rejected_records)
    write_split(outputs["decisions"], decisions)

    decision_counts = Counter(item["decision"] for item in decisions)
    reviewer_counts = Counter(
        item["reviewer"] for item in decisions if item["reviewer"]
    )
    edited_records = sum(1 for item in decisions if item["edited"])
    outputs["readme"].write_text(
        "\n".join(
            [
                "# BitOS Seed Reviewed Split Output",
                "",
                f"- **Dataset:** `{dataset_dir}`",
                f"- **Input:** `{input_path.resolve()}`",
                f"- **Decisions:** {len(decisions)} "
                f"(approved={decision_counts.get('approved', 0)}, "
                f"needs_edit={decision_counts.get('needs_edit', 0)}, "
                f"rejected={decision_counts.get('rejected', 0)})",
                f"- **Edited records:** {edited_records}",
                f"- **SFT records:** {len(final_sft)} (rejected removed: {len(rejected_sft)})",
                f"- **Eval records:** {len(final_eval)} (rejected removed: {len(rejected_eval)})",
                "",
                "Use `sft_train.jsonl` for SFT training and `seed_eval.jsonl` for",
                "held-out evaluation. `rejected.jsonl` archives removed records for",
                "audit. The canonical dataset package was not modified.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    report = {
        "schema": IMPORT_SCHEMA,
        "generated_at": reviewed_at,
        "dataset": str(dataset_dir),
        "input": str(input_path.resolve()),
        "output_dir": str(output_dir),
        "counts": {
            "review_rows": len(raw_rows),
            "decisions": len(decisions),
            "skipped_blank": skipped_blank,
            "approved": decision_counts.get("approved", 0),
            "needs_edit": decision_counts.get("needs_edit", 0),
            "rejected": decision_counts.get("rejected", 0),
            "edited_records": edited_records,
            "reviewers": dict(sorted(reviewer_counts.items())),
        },
        "splits": {
            "sft_before": len(updated_sft),
            "sft_after": len(final_sft),
            "eval_before": len(updated_eval),
            "eval_after": len(final_eval),
            "rejected_sft": len(rejected_sft),
            "rejected_eval": len(rejected_eval),
        },
        "rejected_ids": sorted(rejected_sft | rejected_eval),
        "needs_edit_ids": sorted(
            item["record_id"] for item in decisions if item["decision"] == "needs_edit"
        ),
        "files": {
            name: {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for name, path in outputs.items()
            if name != "report"
        },
    }
    outputs["report"].write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def run_export(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    dataset_dir = resolve_path(root, args.dataset)
    output_dir = resolve_path(root, args.output_dir)
    manifest = export_review_kit(
        dataset_dir,
        output_dir,
        domains=parse_csv_list(args.domains),
        languages=parse_csv_list(args.languages),
        split_filter=args.split,
        unreviewed_only=args.unreviewed_only,
        force=args.force,
    )
    if args.json:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    else:
        print(f"Wrote review kit: {output_dir}")
        print(f"  records: {manifest['records']} (flagged: {manifest['flagged_records']})")
        print(f"  review sheet: {output_dir / 'review.csv'}")
        print(f"  manifest: {output_dir / 'manifest.json'}")
    return 0


def run_import(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    dataset_dir = resolve_path(root, args.dataset)
    input_path = resolve_path(root, args.input)
    output_dir = resolve_path(root, args.output_dir)
    report = import_review_decisions(
        dataset_dir, input_path, output_dir, force=args.force
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        counts = report["counts"]
        splits = report["splits"]
        print(f"Wrote reviewed splits: {output_dir}")
        print(
            f"  decisions: {counts['decisions']} "
            f"(approved={counts['approved']}, needs_edit={counts['needs_edit']}, "
            f"rejected={counts['rejected']}, edited={counts['edited_records']})"
        )
        print(
            f"  sft: {splits['sft_after']} records (rejected {splits['rejected_sft']}); "
            f"eval: {splits['eval_after']} (rejected {splits['rejected_eval']})"
        )
        print(f"  report: {output_dir / 'review_report.json'}")
    return 0


def self_test() -> int:
    assert normalize_decision("approve") == "approved"
    assert normalize_decision("Reviewed") == "approved"
    assert normalize_decision("needs-edit") == "needs_edit"
    assert normalize_decision("reject") == "rejected"
    assert normalize_decision("") is None
    try:
        normalize_decision("maybe")
    except ValueError:
        pass
    else:
        raise AssertionError("expected invalid decision to be rejected")
    assert parse_csv_list("garden,farmer") == ["garden", "farmer"]
    assert normalize_domain("live") == "live_commerce"
    assert normalize_domain("farm") == "livestock"

    with tempfile.TemporaryDirectory(prefix="bitos-review-selftest-") as tmp:
        root = Path(tmp)
        dataset = root / "dataset"
        (dataset / "train").mkdir(parents=True)
        (dataset / "evaluation").mkdir(parents=True)
        (dataset / "sft").mkdir(parents=True)
        (dataset / "pretrain").mkdir(parents=True)
        records = []
        for idx in range(1, 3):
            records.append(
                {
                    "id": f"sft-{idx}",
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are BitOS Seed, a helpful local-first AI assistant from BitOS Intelligence.",
                        },
                        {"role": "user", "content": f"Question {idx}?"},
                        {"role": "assistant", "content": f"Answer {idx}."},
                    ],
                    "metadata": {
                        "domain": "garden",
                        "language": "en",
                        "source_type": "synthetic_seed",
                        "license": "CC0-1.0",
                        "dataset_version": "0.1.0",
                        "review_status": "needs_human_review",
                    },
                }
            )
        eval_record = {
            "id": "eval-1",
            "messages": [
                {
                    "role": "system",
                    "content": "You are BitOS Seed, a helpful local-first AI assistant from BitOS Intelligence.",
                },
                {"role": "user", "content": "Eval question?"},
                {"role": "assistant", "content": "Eval answer."},
            ],
            "metadata": {
                "domain": "garden",
                "language": "en",
                "source_type": "synthetic_seed",
                "license": "CC0-1.0",
                "dataset_version": "0.1.0",
                "review_status": "needs_human_review",
            },
        }
        sft_text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        eval_text = json.dumps(eval_record, ensure_ascii=False) + "\n"
        (dataset / "train" / "sft_train.jsonl").write_text(sft_text, encoding="utf-8")
        (dataset / "evaluation" / "seed_eval.jsonl").write_text(eval_text, encoding="utf-8")
        (dataset / "sft" / "garden.jsonl").write_text(sft_text, encoding="utf-8")
        (dataset / "pretrain" / "garden.txt").write_text("hello\n", encoding="utf-8")
        (dataset / "train" / "pretrain.txt").write_text("hello\n", encoding="utf-8")
        manifest = {
            "name": "Synthetic",
            "version": "0.1.0",
            "license": "CC0-1.0",
            "languages": {"en": 2},
            "core_domains": ["garden"],
            "additional_domains": [],
            "domains": {
                "garden": {
                    "target_share": None,
                    "sft_records": 2,
                    "pretrain_lines": 1,
                    "sft_bytes": len(sft_text.encode("utf-8")),
                    "sft_sha256": sha256_bytes(sft_text.encode("utf-8")),
                    "pretrain_bytes": 6,
                    "pretrain_sha256": sha256_bytes(b"hello\n"),
                }
            },
            "totals": {"sft_records": 2, "pretrain_lines": 1, "evaluation_records": 1},
            "training_files": {
                "sft_train": {
                    "path": "train/sft_train.jsonl",
                    "records": 2,
                    "bytes": len(sft_text.encode("utf-8")),
                    "sha256": sha256_bytes(sft_text.encode("utf-8")),
                },
                "pretrain": {
                    "path": "train/pretrain.txt",
                    "lines": 1,
                    "bytes": 6,
                    "sha256": sha256_bytes(b"hello\n"),
                },
                "evaluation_holdout": {
                    "path": "evaluation/seed_eval.jsonl",
                    "records": 1,
                    "bytes": len(eval_text.encode("utf-8")),
                    "sha256": sha256_bytes(eval_text.encode("utf-8")),
                    "train_on": False,
                },
            },
        }
        (dataset / "manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
        out = root / "review"
        exported = export_review_kit(dataset, out)
        assert exported["records"] == 3
        assert (out / "review.csv").is_file() and (out / "review.jsonl").is_file()
        try:
            export_review_kit(dataset, out)
        except RuntimeError:
            pass
        else:
            raise AssertionError("expected existing review kit to require --force")

        review_csv = out / "review.csv"
        rows = read_review_input(review_csv)
        assert len(rows) == 3
        rows[0].update(
            {
                "decision": "approve",
                "reviewer": "tester",
                "edited_assistant": "Improved answer 1.",
                "notes": "ok",
            }
        )
        rows[1].update({"decision": "reject", "reviewer": "tester"})
        rows[2].update({"decision": "approve", "reviewer": "tester"})
        completed = root / "completed.csv"
        with completed.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=REVIEW_COLUMNS)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        merged = root / "merged"
        report = import_review_decisions(dataset, completed, merged)
        assert report["counts"]["approved"] == 2
        assert report["counts"]["rejected"] == 1
        assert report["counts"]["edited_records"] == 1
        assert report["splits"]["sft_after"] == 1
        assert report["splits"]["rejected_sft"] == 1
        out_records = [
            json.loads(line)
            for line in (merged / "sft_train.jsonl").read_text().splitlines()
            if line.strip()
        ]
        assert len(out_records) == 1
        assert out_records[0]["metadata"]["review_status"] == "reviewed"
        assert out_records[0]["metadata"]["reviewed_by"] == "tester"
        assert out_records[0]["messages"][2]["content"] == "Improved answer 1."
        rejected = (merged / "rejected.jsonl").read_text().strip().splitlines()
        assert len(rejected) == 1
        assert json.loads(rejected[0])["id"] == "sft-2"

        # Unknown record ID must fail cleanly.
        bad = root / "bad.csv"
        bad.write_text(
            "record_id,decision\nunknown-id,approve\n", encoding="utf-8"
        )
        try:
            import_review_decisions(dataset, bad, root / "bad-out")
        except ValueError:
            pass
        else:
            raise AssertionError("expected unknown record ID to be rejected")

    print("seed_review_kit self-test OK")
    return 0


def add_root(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path, default=ROOT)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    export = subparsers.add_parser("export", help="Export review.csv/review.jsonl queue")
    export.add_argument("--dataset", default=DEFAULT_DATASET)
    export.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    export.add_argument("--domains", default=None)
    export.add_argument("--languages", default=None)
    export.add_argument("--split", choices=("all", "sft", "eval"), default="all")
    export.add_argument("--unreviewed-only", action="store_true")
    export.add_argument("--force", action="store_true")
    export.add_argument("--json", action="store_true")
    add_root(export)
    export.set_defaults(func=run_export)

    imp = subparsers.add_parser(
        "import", help="Validate review decisions and write reviewed split copies"
    )
    imp.add_argument("--dataset", default=DEFAULT_DATASET)
    imp.add_argument("--input", required=True)
    imp.add_argument("--output-dir", default="data/seed_review/merged")
    imp.add_argument("--force", action="store_true")
    imp.add_argument("--json", action="store_true")
    add_root(imp)
    imp.set_defaults(func=run_import)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if "--self-test" in raw_args:
        return self_test()
    parser = build_parser()
    args = parser.parse_args(raw_args)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
