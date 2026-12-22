#!/usr/bin/env python3
"""BitOS Seed dataset quality, provenance, and split-hygiene audit (Phase 1).

Validates the canonical BitOS Seed dataset package:
  - JSONL schema, roles, canonical system prompt, required metadata fields
  - manifest counts/bytes/SHA-256 for training, evaluation, and domain files
  - train/eval ID, exact-text, and near-duplicate leakage
  - duplicate records/prompts/pretrain lines and message length bounds
  - core-domain target-share balance, language coverage, and eval domain gaps
  - review/license status

The script is stdlib-only (Python 3.9 compatible), emits JSON/Markdown reports,
and supports `--self-test` and `--fail-on-warnings` for CI gates.

Examples:
  python3 scripts/seed_data_audit.py --self-test
  python3 scripts/seed_data_audit.py --dataset data/bitos_seed/v0.1
  python3 scripts/seed_data_audit.py --dataset data/bitos_seed/v0.1 \\
      --output /tmp/seed-audit.json --markdown /tmp/seed-audit.md --fail-on-warnings
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "bitos-ai.seed-data-audit.v1"
DEFAULT_DATASET = "data/bitos_seed/v0.1"

DOMAINS = (
    "garden",
    "farmer",
    "livestock",
    "live_commerce",
    "marketplace",
    "pharmacy",
    "business",
    "general_instruct",
    "thai_lao",
)
CORE_DOMAINS = DOMAINS[:6]
SOURCE_DOMAIN_ALIASES = {
    "farm": "livestock",
    "live": "live_commerce",
    "market": "marketplace",
}
CANONICAL_SYSTEM_PROMPT = (
    "You are BitOS Seed, a helpful local-first AI assistant from BitOS Intelligence."
)
ALLOWED_ROLES = {"system", "user", "assistant", "tool"}
REQUIRED_METADATA = (
    "domain",
    "language",
    "source_type",
    "license",
    "dataset_version",
    "review_status",
)
EXPECTED_LANGUAGES = ("en", "th", "lo")


def utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_path(root: Path, raw: str) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else root / path


class Audit:
    def __init__(self) -> None:
        self.findings: List[Dict[str, Any]] = []
        self.counts = {"error": 0, "warning": 0, "info": 0}

    def add(
        self, severity: str, code: str, message: str, **context: Any
    ) -> None:
        self.findings.append(
            {
                "severity": severity,
                "code": code,
                "message": message,
                "context": context,
            }
        )
        self.counts[severity] += 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(text: str) -> str:
    chars = [ch.lower() if ch.isalnum() else " " for ch in text]
    return " ".join("".join(chars).split())


def char_shingles(text: str, size: int = 5) -> Set[str]:
    norm = normalize_text(text)
    if not norm:
        return set()
    if len(norm) < size:
        return {norm}
    return {norm[i : i + size] for i in range(len(norm) - size + 1)}


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def prompt_text(messages: Sequence[Dict[str, Any]]) -> str:
    return "\n".join(
        str(message.get("content", ""))
        for message in messages
        if message.get("role") == "user"
    )


def response_text(messages: Sequence[Dict[str, Any]]) -> str:
    return "\n".join(
        str(message.get("content", ""))
        for message in messages
        if message.get("role") == "assistant"
    )


def load_jsonl(
    path: Path, audit: Audit, label: str
) -> List[Tuple[int, Dict[str, Any]]]:
    if not path.is_file():
        audit.add(
            "error",
            "missing_file",
            f"required {label} file is missing",
            path=str(path),
        )
        return []
    records: List[Tuple[int, Dict[str, Any]]] = []
    for line_no, raw in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            audit.add(
                "error",
                "invalid_json",
                f"invalid JSON at {path}:{line_no}: {exc}",
                path=str(path),
                line=line_no,
            )
            continue
        if not isinstance(record, dict):
            audit.add(
                "error",
                "invalid_record",
                f"record at {path}:{line_no} is not a JSON object",
                path=str(path),
                line=line_no,
            )
            continue
        records.append((line_no, record))
    return records


def verify_manifest_file(
    audit: Audit,
    dataset_dir: Path,
    role: str,
    entry: Dict[str, Any],
    *,
    expect_records: Optional[int] = None,
    expect_lines: Optional[int] = None,
    actual_file: Optional[Path] = None,
) -> None:
    raw_path = entry.get("path")
    if not isinstance(raw_path, str) or not raw_path:
        audit.add(
            "error",
            "manifest_invalid_training_file",
            f"manifest training_files.{role} has no path",
        )
        return
    path = actual_file if actual_file is not None else dataset_dir / raw_path
    try:
        path.resolve().relative_to(dataset_dir.resolve())
    except ValueError:
        audit.add(
            "error",
            "manifest_path_escape",
            f"manifest training_files.{role} path escapes dataset dir",
            path=raw_path,
        )
        return
    if not path.is_file():
        audit.add(
            "error",
            "manifest_missing_file",
            f"manifest training_files.{role} file is missing",
            path=str(path),
        )
        return
    actual_bytes = path.stat().st_size
    actual_sha = sha256_file(path)
    if entry.get("bytes") is not None and int(entry["bytes"]) != actual_bytes:
        audit.add(
            "error",
            "manifest_size_mismatch",
            f"manifest training_files.{role} bytes mismatch",
            path=str(path),
            manifest=int(entry["bytes"]),
            actual=actual_bytes,
        )
    if entry.get("sha256") is not None and entry["sha256"] != actual_sha:
        audit.add(
            "error",
            "manifest_hash_mismatch",
            f"manifest training_files.{role} SHA-256 mismatch",
            path=str(path),
            manifest=entry["sha256"],
            actual=actual_sha,
        )
    if expect_records is not None and entry.get("records") is not None:
        if int(entry["records"]) != expect_records:
            audit.add(
                "error",
                "manifest_record_count_mismatch",
                f"manifest training_files.{role} records mismatch",
                manifest=int(entry["records"]),
                actual=expect_records,
            )
    if expect_lines is not None and entry.get("lines") is not None:
        if int(entry["lines"]) != expect_lines:
            audit.add(
                "error",
                "manifest_line_count_mismatch",
                f"manifest training_files.{role} lines mismatch",
                manifest=int(entry["lines"]),
                actual=expect_lines,
            )


def verify_domain_file_entry(
    audit: Audit,
    dataset_dir: Path,
    domain: str,
    info: Dict[str, Any],
    prefix: str,
    path: Path,
    *,
    count_key: str,
    expected_count: int,
) -> None:
    if not path.is_file():
        audit.add(
            "error",
            "domain_file_missing",
            f"canonical {prefix} file for domain `{domain}` is missing",
            path=str(path),
        )
        return
    if info.get(f"{prefix}_records" if prefix == "sft" else f"{prefix}_lines") is not None:
        declared = int(info[f"{prefix}_records" if prefix == "sft" else f"{prefix}_lines"])
        if declared != expected_count:
            audit.add(
                "error",
                "domain_count_mismatch",
                f"manifest domain `{domain}` {prefix} count mismatch",
                manifest=declared,
                actual=expected_count,
            )
    if info.get(f"{prefix}_bytes") is not None:
        actual_bytes = path.stat().st_size
        if int(info[f"{prefix}_bytes"]) != actual_bytes:
            audit.add(
                "error",
                "domain_size_mismatch",
                f"manifest domain `{domain}` {prefix} bytes mismatch",
                manifest=int(info[f"{prefix}_bytes"]),
                actual=actual_bytes,
            )
    if info.get(f"{prefix}_sha256") is not None:
        actual_sha = sha256_file(path)
        if info[f"{prefix}_sha256"] != actual_sha:
            audit.add(
                "error",
                "domain_hash_mismatch",
                f"manifest domain `{domain}` {prefix} SHA-256 mismatch",
                manifest=info[f"{prefix}_sha256"],
                actual=actual_sha,
            )
    _ = count_key


def validate_records(
    records: Sequence[Tuple[int, Dict[str, Any]]],
    split: str,
    audit: Audit,
    *,
    expected_domain: Optional[str] = None,
    max_message_chars: int = 8000,
) -> Dict[str, Any]:
    stats: Dict[str, Any] = {
        "ids": [],
        "domains": Counter(),
        "languages": Counter(),
        "review_status": Counter(),
        "licenses": Counter(),
        "user_prompts": [],
        "pairs": [],
        "messages": [],
    }
    for line_no, record in records:
        where = f"{split}:{line_no}"
        record_id = record.get("id")
        if not isinstance(record_id, str) or not record_id.strip():
            audit.add(
                "error",
                "missing_record_id",
                f"record at {where} has no non-empty string `id`",
            )
            resolved_id = f"<missing-{where}>"
        else:
            resolved_id = record_id.strip()
            stats["ids"].append((resolved_id, where))
        messages = record.get("messages")
        if not isinstance(messages, list) or not messages:
            audit.add(
                "error",
                "missing_messages",
                f"record `{resolved_id}` at {where} has no non-empty messages array",
            )
            continue
        roles: List[str] = []
        for idx, message in enumerate(messages):
            if not isinstance(message, dict):
                audit.add(
                    "error",
                    "invalid_message",
                    f"record `{resolved_id}` message {idx} is not an object",
                )
                continue
            role = message.get("role")
            content = message.get("content")
            if role not in ALLOWED_ROLES:
                audit.add(
                    "error",
                    "invalid_role",
                    f"record `{resolved_id}` message {idx} has unsupported role {role!r}",
                )
            else:
                roles.append(str(role))
            if not isinstance(content, str):
                audit.add(
                    "error",
                    "invalid_content",
                    f"record `{resolved_id}` message {idx} is not a string",
                )
                continue
            if not content.strip():
                audit.add(
                    "error",
                    "empty_message_content",
                    f"record `{resolved_id}` message {idx} is empty",
                )
            if len(content) > max_message_chars:
                audit.add(
                    "warning",
                    "long_message_content",
                    f"record `{resolved_id}` message {idx} is {len(content)} chars",
                    limit=max_message_chars,
                )
            if role == "system" and content != CANONICAL_SYSTEM_PROMPT:
                audit.add(
                    "error",
                    "canonical_system_prompt_mismatch",
                    f"record `{resolved_id}` at {where} has non-canonical system prompt",
                    actual=content[:120],
                    expected=CANONICAL_SYSTEM_PROMPT,
                )
        if "assistant" not in roles:
            audit.add(
                "error",
                "missing_assistant_turn",
                f"record `{resolved_id}` at {where} has no assistant turn",
            )
        if "user" not in roles:
            audit.add(
                "warning",
                "missing_user_turn",
                f"record `{resolved_id}` at {where} has no user turn",
            )
        if roles and roles[0] == "assistant":
            audit.add(
                "warning",
                "assistant_first_role",
                f"record `{resolved_id}` at {where} starts with assistant role",
            )
        if roles and "system" not in roles:
            audit.add(
                "warning",
                "missing_system_prompt",
                f"record `{resolved_id}` at {where} has no system message",
            )

        metadata = record.get("metadata")
        if not isinstance(metadata, dict):
            audit.add(
                "error",
                "missing_metadata",
                f"record `{resolved_id}` at {where} has no metadata object",
            )
            metadata = {}
        for key in REQUIRED_METADATA:
            value = metadata.get(key)
            if not isinstance(value, str) or not value.strip():
                audit.add(
                    "error",
                    "missing_metadata_field",
                    f"record `{resolved_id}` at {where} is missing metadata.{key}",
                    field=key,
                )
        raw_domain = metadata.get("domain")
        canonical_domain: Optional[str] = None
        if isinstance(raw_domain, str) and raw_domain:
            canonical_domain = SOURCE_DOMAIN_ALIASES.get(raw_domain, raw_domain)
            if canonical_domain not in DOMAINS:
                audit.add(
                    "warning",
                    "unknown_domain",
                    f"record `{resolved_id}` has unknown domain `{raw_domain}`",
                )
            elif raw_domain != canonical_domain:
                audit.add(
                    "warning",
                    "legacy_domain_metadata",
                    f"record `{resolved_id}` uses legacy domain `{raw_domain}` "
                    f"(canonical `{canonical_domain}`)",
                    domain=raw_domain,
                    canonical=canonical_domain,
                )
            stats["domains"][canonical_domain] += 1
        if expected_domain is not None and canonical_domain is not None:
            if canonical_domain != expected_domain:
                audit.add(
                    "warning",
                    "domain_file_mismatch",
                    f"record `{resolved_id}` in `{expected_domain}` file has domain "
                    f"`{canonical_domain}`",
                )
        language = metadata.get("language")
        if isinstance(language, str) and language:
            stats["languages"][language] += 1
            if language not in EXPECTED_LANGUAGES:
                audit.add(
                    "warning",
                    "unexpected_language",
                    f"record `{resolved_id}` has unexpected language `{language}`",
                )
        review = metadata.get("review_status")
        if isinstance(review, str) and review:
            stats["review_status"][review] += 1
        license_id = metadata.get("license")
        if isinstance(license_id, str) and license_id:
            stats["licenses"][license_id] += 1

        messages_clean = [
            message
            for message in messages
            if isinstance(message, dict) and isinstance(message.get("content"), str)
        ]
        prompt = normalize_text(prompt_text(messages_clean))
        response = normalize_text(response_text(messages_clean))
        if prompt or response:
            stats["user_prompts"].append((resolved_id, prompt))
            stats["pairs"].append((resolved_id, prompt, response))
    return stats


def audit_package(
    dataset_dir: Path,
    *,
    similarity_threshold: float = 0.85,
    balance_tolerance: float = 0.05,
    max_message_chars: int = 8000,
) -> Dict[str, Any]:
    audit = Audit()
    dataset_dir = dataset_dir.resolve()
    if not dataset_dir.is_dir():
        audit.add(
            "error",
            "missing_dataset_dir",
            f"dataset directory not found: {dataset_dir}",
        )
        return finish_report(
            dataset_dir, audit, {}, None, similarity_threshold, balance_tolerance
        )
    manifest_path = dataset_dir / "manifest.json"
    manifest: Dict[str, Any] = {}
    if not manifest_path.is_file():
        audit.add(
            "error",
            "missing_manifest",
            f"manifest.json not found in {dataset_dir}",
        )
    else:
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("not a JSON object")
            manifest = loaded
        except (json.JSONDecodeError, ValueError) as exc:
            audit.add(
                "error",
                "invalid_manifest",
                f"invalid manifest.json: {exc}",
            )

    domain_manifest = manifest.get("domains")
    if not isinstance(domain_manifest, dict):
        audit.add(
            "error",
            "manifest_missing_domains",
            "manifest.json has no `domains` object",
        )
        domain_manifest = {}
    training_files = manifest.get("training_files")
    if not isinstance(training_files, dict):
        audit.add(
            "error",
            "manifest_missing_training_files",
            "manifest.json has no `training_files` object",
        )
        training_files = {}
    totals = manifest.get("totals")
    if not isinstance(totals, dict):
        audit.add(
            "error",
            "manifest_missing_totals",
            "manifest.json has no `totals` object",
        )
        totals = {}
    for key in ("name", "version", "license"):
        value = manifest.get(key)
        if not isinstance(value, str) or not value.strip():
            audit.add(
                "error",
                "manifest_missing_field",
                f"manifest.json is missing `{key}`",
                field=key,
            )

    sft_combined_path = dataset_dir / "train" / "sft_train.jsonl"
    eval_path = dataset_dir / "evaluation" / "seed_eval.jsonl"
    pretrain_path = dataset_dir / "train" / "pretrain.txt"
    sft_records = load_jsonl(sft_combined_path, audit, "sft_train")
    eval_records = load_jsonl(eval_path, audit, "evaluation_holdout")

    pretrain_lines: List[str] = []
    if not pretrain_path.is_file():
        audit.add(
            "error",
            "missing_file",
            "train/pretrain.txt is missing",
            path=str(pretrain_path),
        )
    else:
        raw_lines = pretrain_path.read_text(encoding="utf-8").splitlines()
        blank_count = sum(1 for line in raw_lines if not line.strip())
        if blank_count:
            audit.add(
                "warning",
                "blank_pretrain_lines",
                f"train/pretrain.txt contains {blank_count} blank line(s)",
                count=blank_count,
            )
        pretrain_lines = [line.strip() for line in raw_lines if line.strip()]

    sft_stats = validate_records(
        sft_records,
        "sft",
        audit,
        max_message_chars=max_message_chars,
    )
    eval_stats = validate_records(
        eval_records,
        "eval",
        audit,
        max_message_chars=max_message_chars,
    )

    # Duplicate / overlapping IDs.
    for label, stats in (("sft", sft_stats), ("eval", eval_stats)):
        id_counts = Counter(record_id for record_id, _ in stats["ids"])
        duplicates = sorted(
            record_id for record_id, count in id_counts.items() if count > 1
        )
        if duplicates:
            audit.add(
                "error",
                "duplicate_record_id",
                f"{len(duplicates)} duplicate record ID(s) in {label}",
                ids=duplicates[:20],
            )
    sft_ids = {record_id for record_id, _ in sft_stats["ids"]}
    eval_ids = {record_id for record_id, _ in eval_stats["ids"]}
    overlap = sorted(sft_ids & eval_ids)
    if overlap:
        audit.add(
            "error",
            "train_eval_id_overlap",
            f"{len(overlap)} record ID(s) appear in both SFT and evaluation splits",
            ids=overlap[:20],
        )

    # Manifest alignment.
    verify_manifest_file(
        audit,
        dataset_dir,
        "sft_train",
        training_files.get("sft_train", {}),
        expect_records=len(sft_records),
    )
    verify_manifest_file(
        audit,
        dataset_dir,
        "pretrain",
        training_files.get("pretrain", {}),
        expect_lines=len(pretrain_lines),
    )
    eval_manifest = training_files.get("evaluation_holdout", {})
    verify_manifest_file(
        audit,
        dataset_dir,
        "evaluation_holdout",
        eval_manifest,
        expect_records=len(eval_records),
    )
    if eval_manifest.get("train_on") is True:
        audit.add(
            "error",
            "eval_train_on_true",
            "manifest training_files.evaluation_holdout.train_on must be false",
        )
    expected_totals = {
        "sft_records": len(sft_records),
        "pretrain_lines": len(pretrain_lines),
        "evaluation_records": len(eval_records),
    }
    for key, actual in expected_totals.items():
        if totals.get(key) is not None and int(totals[key]) != actual:
            audit.add(
                "error",
                "manifest_total_mismatch",
                f"manifest totals.{key} mismatch",
                manifest=int(totals[key]),
                actual=actual,
            )
    manifest_languages = manifest.get("languages")
    if isinstance(manifest_languages, dict):
        declared = {str(k): int(v) for k, v in manifest_languages.items()}
        actual_languages = dict(sft_stats["languages"])
        if declared != actual_languages:
            audit.add(
                "error",
                "manifest_language_counts_mismatch",
                "manifest languages counts differ from SFT language counts",
                manifest=declared,
                actual=actual_languages,
            )

    # Per-domain canonical files and hashes.
    split_domain_ids: Dict[str, Set[str]] = {}
    for domain in DOMAINS:
        info = domain_manifest.get(domain)
        if not isinstance(info, dict):
            audit.add(
                "warning",
                "missing_domain_manifest",
                f"manifest domains is missing canonical domain `{domain}`",
            )
            continue
        sft_domain_path = dataset_dir / "sft" / f"{domain}.jsonl"
        domain_records = load_jsonl(sft_domain_path, audit, f"sft/{domain}")
        verify_domain_file_entry(
            audit,
            dataset_dir,
            domain,
            info,
            "sft",
            sft_domain_path,
            count_key="sft_records",
            expected_count=len(domain_records),
        )
        if info.get("sft_records") is not None and int(info["sft_records"]) != len(
            domain_records
        ):
            audit.add(
                "error",
                "domain_count_mismatch",
                f"manifest domain `{domain}` sft_records mismatch",
                manifest=int(info["sft_records"]),
                actual=len(domain_records),
            )
        validate_records(
            domain_records,
            f"sft/{domain}",
            audit,
            expected_domain=domain,
            max_message_chars=max_message_chars,
        )
        split_domain_ids[domain] = {
            str(record.get("id"))
            for _, record in domain_records
            if isinstance(record.get("id"), str)
        }

        pretrain_domain_path = dataset_dir / "pretrain" / f"{domain}.txt"
        domain_lines = 0
        if not pretrain_domain_path.is_file():
            audit.add(
                "error",
                "domain_file_missing",
                f"canonical pretrain file for domain `{domain}` is missing",
                path=str(pretrain_domain_path),
            )
        else:
            domain_lines = sum(
                1
                for line in pretrain_domain_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
            if info.get("pretrain_lines") is not None and int(
                info["pretrain_lines"]
            ) != domain_lines:
                audit.add(
                    "error",
                    "domain_count_mismatch",
                    f"manifest domain `{domain}` pretrain_lines mismatch",
                    manifest=int(info["pretrain_lines"]),
                    actual=domain_lines,
                )
            if info.get("pretrain_bytes") is not None:
                actual_bytes = pretrain_domain_path.stat().st_size
                if int(info["pretrain_bytes"]) != actual_bytes:
                    audit.add(
                        "error",
                        "domain_size_mismatch",
                        f"manifest domain `{domain}` pretrain bytes mismatch",
                        manifest=int(info["pretrain_bytes"]),
                        actual=actual_bytes,
                    )
            if info.get("pretrain_sha256") is not None:
                actual_sha = sha256_file(pretrain_domain_path)
                if info["pretrain_sha256"] != actual_sha:
                    audit.add(
                        "error",
                        "domain_hash_mismatch",
                        f"manifest domain `{domain}` pretrain SHA-256 mismatch",
                        manifest=info["pretrain_sha256"],
                        actual=actual_sha,
                    )

    all_domain_ids = set().union(*split_domain_ids.values()) if split_domain_ids else set()
    if sft_ids and all_domain_ids and sft_ids != all_domain_ids:
        audit.add(
            "error",
            "domain_split_mismatch",
            "per-domain SFT files and train/sft_train.jsonl contain different IDs",
            missing_in_domains=len(sft_ids - all_domain_ids),
            missing_in_combined=len(all_domain_ids - sft_ids),
        )

    # Balance / coverage / review warnings.
    if not manifest.get("core_domains") and isinstance(manifest.get("domains"), dict):
        audit.add(
            "warning",
            "manifest_missing_core_domains",
            "manifest.json has no core_domains list",
        )
    core_domains = manifest.get("core_domains") or list(CORE_DOMAINS)
    core_counts = {
        domain: int(sft_stats["domains"].get(domain, 0))
        for domain in core_domains
        if domain in DOMAINS
    }
    core_total = sum(core_counts.values())
    if core_total > 0:
        for domain, count in core_counts.items():
            info = domain_manifest.get(domain)
            target = info.get("target_share") if isinstance(info, dict) else None
            if target is None:
                continue
            actual_share = count / core_total
            if abs(actual_share - float(target)) > balance_tolerance:
                audit.add(
                    "warning",
                    "core_domain_balance_deviation",
                    f"domain `{domain}` SFT share {actual_share:.1%} deviates from "
                    f"target {float(target):.0%} by more than {balance_tolerance:.0%}",
                    domain=domain,
                    actual=round(actual_share, 4),
                    target=float(target),
                )
    for language in EXPECTED_LANGUAGES:
        if sft_stats["languages"].get(language, 0) == 0:
            audit.add(
                "warning",
                "missing_language",
                f"SFT split has no `{language}` records",
            )
        if eval_stats["languages"].get(language, 0) == 0:
            audit.add(
                "warning",
                "missing_eval_language",
                f"evaluation split has no `{language}` records",
            )
    eval_domains = {domain for domain in eval_stats["domains"] if domain in DOMAINS}
    missing_eval_domains = [domain for domain in DOMAINS if domain not in eval_domains]
    if missing_eval_domains:
        audit.add(
            "warning",
            "eval_domain_coverage",
            "evaluation split has no records for: "
            + ", ".join(missing_eval_domains),
            missing=missing_eval_domains,
        )
    pending_review = sum(
        count
        for status, count in sft_stats["review_status"].items()
        if status != "reviewed"
    ) + sum(
        count
        for status, count in eval_stats["review_status"].items()
        if status != "reviewed"
    )
    if pending_review:
        audit.add(
            "warning",
            "human_review_pending",
            f"{pending_review} record(s) still need human/native-speaker review",
            count=pending_review,
        )

    # Pretrain hygiene.
    normalized_pretrain = [normalize_text(line) for line in pretrain_lines]
    pretrain_dupes = {
        line: count
        for line, count in Counter(normalized_pretrain).items()
        if line and count > 1
    }
    if pretrain_dupes:
        audit.add(
            "warning",
            "duplicate_pretrain_lines",
            f"{len(pretrain_dupes)} duplicate normalized pretrain line(s)",
            count=len(pretrain_dupes),
            examples=[line[:120] for line in list(pretrain_dupes)[:5]],
        )
    pretrain_line_set = {line for line in normalized_pretrain if line}

    # Duplicate / near-duplicate SFT examples and train/eval leakage.
    pair_counts = Counter(
        (prompt, response)
        for _, prompt, response in sft_stats["pairs"]
        if prompt or response
    )
    duplicate_pairs = {
        pair: count for pair, count in pair_counts.items() if count > 1
    }
    if duplicate_pairs:
        audit.add(
            "warning",
            "duplicate_training_examples",
            f"{len(duplicate_pairs)} duplicate SFT prompt/response pair(s)",
            count=len(duplicate_pairs),
        )

    def near_duplicate_scan(
        left: Sequence[Tuple[str, str, str]],
        right: Sequence[Tuple[str, str, str]],
        *,
        cross_split: bool,
    ) -> List[Dict[str, Any]]:
        if similarity_threshold >= 1.0:
            return []
        matches: List[Dict[str, Any]] = []
        right_prepared = [
            (record_id, prompt, char_shingles(prompt), char_shingles(response))
            for record_id, prompt, response in right
        ]
        for left_id, left_prompt, left_response in left:
            left_prompt_shingles = char_shingles(left_prompt)
            left_response_shingles = char_shingles(left_response)
            if not left_prompt_shingles and not left_response_shingles:
                continue
            for right_id, right_prompt, right_prompt_shingles, right_resp_shingles in right_prepared:
                if cross_split and left_prompt and left_prompt == right_prompt:
                    continue
                if not cross_split and left_id >= right_id:
                    continue
                score = max(
                    jaccard(left_prompt_shingles, right_prompt_shingles),
                    jaccard(left_response_shingles, right_resp_shingles),
                )
                if score >= similarity_threshold:
                    matches.append(
                        {
                            "left_id": left_id,
                            "right_id": right_id,
                            "similarity": round(score, 4),
                            "prompt_similarity": round(
                                jaccard(left_prompt_shingles, right_prompt_shingles), 4
                            ),
                            "response_similarity": round(
                                jaccard(left_response_shingles, right_resp_shingles), 4
                            ),
                        }
                    )
                    if len(matches) >= 20:
                        return matches
        return matches

    within_matches = near_duplicate_scan(
        sft_stats["pairs"], sft_stats["pairs"], cross_split=False
    )
    if within_matches:
        audit.add(
            "warning",
            "near_duplicate_training_examples",
            f"{len(within_matches)} near-duplicate SFT example pair(s) at "
            f"threshold {similarity_threshold}",
            count=len(within_matches),
            examples=within_matches[:5],
        )

    sft_prompt_map = {prompt: record_id for record_id, prompt in sft_stats["user_prompts"]}
    sft_pair_set = {
        (prompt, response) for _, prompt, response in sft_stats["pairs"]
    }
    exact_leaks: List[Dict[str, str]] = []
    for record_id, prompt, response in eval_stats["pairs"]:
        if prompt and prompt in sft_prompt_map:
            exact_leaks.append(
                {
                    "eval_id": record_id,
                    "sft_id": sft_prompt_map[prompt],
                    "kind": "prompt",
                }
            )
        elif (prompt, response) in sft_pair_set:
            exact_leaks.append(
                {
                    "eval_id": record_id,
                    "sft_id": "<pair>",
                    "kind": "prompt_response",
                }
            )
    if exact_leaks:
        audit.add(
            "error",
            "train_eval_text_overlap",
            f"{len(exact_leaks)} evaluation example(s) exactly overlap SFT text",
            examples=exact_leaks[:10],
        )

    cross_matches = near_duplicate_scan(
        eval_stats["pairs"], sft_stats["pairs"], cross_split=True
    )
    if cross_matches:
        audit.add(
            "error",
            "train_eval_near_duplicate",
            f"{len(cross_matches)} evaluation example(s) are near-duplicates of "
            f"SFT examples at threshold {similarity_threshold}",
            count=len(cross_matches),
            examples=cross_matches[:5],
        )

    # Exact evaluation message text appearing as a pretrain line is leakage.
    pretrain_overlap: List[Dict[str, str]] = []
    for record_id, record in eval_records:
        messages = record.get("messages")
        if not isinstance(messages, list):
            continue
        for message in messages:
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if not isinstance(content, str) or len(content.strip()) < 20:
                continue
            normalized = normalize_text(content)
            if normalized in pretrain_line_set:
                pretrain_overlap.append(
                    {"eval_id": str(record.get("id", record_id)), "role": str(message.get("role"))}
                )
    if pretrain_overlap:
        audit.add(
            "error",
            "eval_text_in_pretrain",
            f"{len(pretrain_overlap)} evaluation message(s) appear as pretrain lines",
            examples=pretrain_overlap[:10],
        )

    summary_data = {
        "manifest": {
            "name": manifest.get("name"),
            "version": manifest.get("version"),
            "license": manifest.get("license"),
            "warning": manifest.get("warning"),
        },
        "sft_records": len(sft_records),
        "evaluation_records": len(eval_records),
        "pretrain_lines": len(pretrain_lines),
        "domains": dict(sorted(sft_stats["domains"].items())),
        "evaluation_domains": dict(sorted(eval_stats["domains"].items())),
        "languages": dict(sorted(sft_stats["languages"].items())),
        "evaluation_languages": dict(sorted(eval_stats["languages"].items())),
        "review_status": dict(sorted(sft_stats["review_status"].items())),
        "licenses": dict(sorted(sft_stats["licenses"].items())),
        "core_domain_shares": {
            domain: round(
                core_counts.get(domain, 0) / core_total, 4
            )
            for domain in core_domains
            if domain in DOMAINS and core_total
        },
    }
    return finish_report(
        dataset_dir,
        audit,
        summary_data,
        None,
        similarity_threshold,
        balance_tolerance,
    )


def finish_report(
    dataset_dir: Path,
    audit: Audit,
    summary_data: Dict[str, Any],
    error: Optional[str],
    similarity_threshold: float,
    balance_tolerance: float,
    *,
    fail_on_warnings: bool = False,
) -> Dict[str, Any]:
    ok = audit.counts["error"] == 0 and (
        not fail_on_warnings or audit.counts["warning"] == 0
    )
    summary = {
        "ok": ok,
        "errors": audit.counts["error"],
        "warnings": audit.counts["warning"],
        "infos": audit.counts["info"],
        "similarity_threshold": similarity_threshold,
        "balance_tolerance": balance_tolerance,
        **summary_data,
    }
    if error:
        summary["error"] = error
    return {
        "schema": SCHEMA,
        "generated_at": utc_now(),
        "dataset": str(dataset_dir),
        "summary": summary,
        "findings": audit.findings,
    }


def render_markdown(report: Dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# BitOS Seed Data Quality Audit",
        "",
        f"- **Dataset:** `{report['dataset']}`",
        f"- **Status:** {'PASS' if summary['ok'] else 'FAIL'} "
        f"(errors={summary['errors']}, warnings={summary['warnings']})",
        f"- **SFT records:** {summary.get('sft_records', 0)}",
        f"- **Evaluation records:** {summary.get('evaluation_records', 0)}",
        f"- **Pretrain lines:** {summary.get('pretrain_lines', 0)}",
        f"- **Generated:** {report['generated_at']}",
    ]
    domains = summary.get("domains") or {}
    if domains:
        lines.extend(
            [
                "",
                "## Domains",
                "",
                "| Domain | SFT records | Eval records |",
                "| :--- | ---: | ---: |",
            ]
        )
        eval_domains = summary.get("evaluation_domains") or {}
        for domain, count in domains.items():
            lines.append(f"| `{domain}` | {count} | {eval_domains.get(domain, 0)} |")
    findings = report.get("findings") or []
    lines.extend(["", "## Findings", ""])
    if not findings:
        lines.append("No findings.")
    else:
        lines.extend(
            [
                "| Severity | Code | Message |",
                "| :--- | :--- | :--- |",
            ]
        )
        for finding in findings:
            message = str(finding["message"]).replace("|", "\\|")
            lines.append(
                f"| {finding['severity']} | `{finding['code']}` | {message} |"
            )
    return "\n".join(lines) + "\n"


def run_audit(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    dataset_dir = resolve_path(root, args.dataset)
    report = audit_package(
        dataset_dir,
        similarity_threshold=args.similarity_threshold,
        balance_tolerance=args.balance_tolerance,
        max_message_chars=args.max_message_chars,
    )
    summary = report["summary"]
    if args.fail_on_warnings:
        summary["ok"] = summary["errors"] == 0 and summary["warnings"] == 0
    if args.output:
        output_path = resolve_path(root, args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    if args.markdown:
        markdown_path = resolve_path(root, args.markdown)
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(render_markdown(report), encoding="utf-8")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"BitOS Seed data audit: {dataset_dir}")
        print(
            f"  SFT={summary.get('sft_records', 0)} "
            f"eval={summary.get('evaluation_records', 0)} "
            f"pretrain_lines={summary.get('pretrain_lines', 0)}"
        )
        print(
            f"  findings: errors={summary['errors']} warnings={summary['warnings']}"
        )
        for finding in report["findings"]:
            print(
                f"  [{finding['severity'].upper()}] {finding['code']}: "
                f"{finding['message']}"
            )
        print(f"  status: {'PASS' if summary['ok'] else 'FAIL'}")
    return 0 if summary["ok"] and not (args.fail_on_warnings and summary["warnings"]) else 1


def self_test() -> int:
    assert normalize_text("Hello,  World!") == "hello world"
    assert jaccard(char_shingles("hello world"), char_shingles("hello world")) == 1.0
    assert jaccard(char_shingles("hello world"), char_shingles("abc")) == 0.0
    assert SOURCE_DOMAIN_ALIASES["farm"] == "livestock"

    with tempfile.TemporaryDirectory(prefix="bitos-seed-audit-selftest-") as tmp:
        dataset = Path(tmp)
        (dataset / "sft").mkdir(parents=True)
        (dataset / "pretrain").mkdir(parents=True)
        (dataset / "train").mkdir(parents=True)
        (dataset / "evaluation").mkdir(parents=True)

        record = {
            "id": "synthetic-sft-1",
            "messages": [
                {"role": "system", "content": CANONICAL_SYSTEM_PROMPT},
                {"role": "user", "content": "How should I water garden vegetables?"},
                {"role": "assistant", "content": "Water deeply in the morning and check soil moisture."},
            ],
            "metadata": {
                "domain": "garden",
                "language": "en",
                "source_type": "synthetic_seed",
                "license": "CC0-1.0",
                "dataset_version": "0.1.0",
                "review_status": "reviewed",
            },
        }
        eval_record = {
            "id": "synthetic-eval-1",
            "messages": [
                {"role": "system", "content": CANONICAL_SYSTEM_PROMPT},
                {"role": "user", "content": "Which tools help prune tomato vines?"},
                {"role": "assistant", "content": "Use clean sharp shears and remove suckers carefully."},
            ],
            "metadata": {
                "domain": "garden",
                "language": "en",
                "source_type": "synthetic_seed",
                "license": "CC0-1.0",
                "dataset_version": "0.1.0",
                "review_status": "reviewed",
            },
        }
        sft_text = json.dumps(record, ensure_ascii=False) + "\n"
        eval_text = json.dumps(eval_record, ensure_ascii=False) + "\n"
        pretrain_text = "Water deeply in the morning and check soil moisture.\n"
        (dataset / "sft" / "garden.jsonl").write_text(sft_text, encoding="utf-8")
        (dataset / "train" / "sft_train.jsonl").write_text(sft_text, encoding="utf-8")
        (dataset / "train" / "pretrain.txt").write_text(pretrain_text, encoding="utf-8")
        (dataset / "pretrain" / "garden.txt").write_text(pretrain_text, encoding="utf-8")
        (dataset / "evaluation" / "seed_eval.jsonl").write_text(
            eval_text, encoding="utf-8"
        )
        manifest = {
            "name": "Synthetic Seed Dataset",
            "version": "0.1.0",
            "license": "CC0-1.0",
            "languages": {"en": 1},
            "core_domains": ["garden"],
            "additional_domains": [],
            "domains": {
                "garden": {
                    "target_share": None,
                    "sft_records": 1,
                    "pretrain_lines": 1,
                    "sft_bytes": len(sft_text.encode("utf-8")),
                    "sft_sha256": hashlib.sha256(sft_text.encode("utf-8")).hexdigest(),
                    "pretrain_bytes": len(pretrain_text.encode("utf-8")),
                    "pretrain_sha256": hashlib.sha256(
                        pretrain_text.encode("utf-8")
                    ).hexdigest(),
                }
            },
            "totals": {
                "sft_records": 1,
                "pretrain_lines": 1,
                "evaluation_records": 1,
            },
            "training_files": {
                "sft_train": {
                    "path": "train/sft_train.jsonl",
                    "records": 1,
                    "bytes": len(sft_text.encode("utf-8")),
                    "sha256": hashlib.sha256(sft_text.encode("utf-8")).hexdigest(),
                },
                "pretrain": {
                    "path": "train/pretrain.txt",
                    "lines": 1,
                    "bytes": len(pretrain_text.encode("utf-8")),
                    "sha256": hashlib.sha256(pretrain_text.encode("utf-8")).hexdigest(),
                },
                "evaluation_holdout": {
                    "path": "evaluation/seed_eval.jsonl",
                    "records": 1,
                    "bytes": len(eval_text.encode("utf-8")),
                    "sha256": hashlib.sha256(eval_text.encode("utf-8")).hexdigest(),
                    "train_on": False,
                },
            },
        }
        (dataset / "manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )

        clean = audit_package(dataset)
        assert clean["summary"]["errors"] == 0, clean["findings"]
        assert "BitOS Seed Data Quality Audit" in render_markdown(clean)

        # System prompt mismatch must be an error.
        bad_prompt = dict(record)
        bad_prompt["messages"] = [
            {"role": "system", "content": "wrong prompt"},
            record["messages"][1],
            record["messages"][2],
        ]
        bad_text = json.dumps(bad_prompt, ensure_ascii=False) + "\n"
        (dataset / "train" / "sft_train.jsonl").write_text(bad_text, encoding="utf-8")
        bad = audit_package(dataset)
        codes = {finding["code"] for finding in bad["findings"]}
        assert "canonical_system_prompt_mismatch" in codes
        assert "manifest_hash_mismatch" in codes

        # Tampered manifest hash and eval leak detection.
        (dataset / "train" / "sft_train.jsonl").write_text(sft_text, encoding="utf-8")
        leaked_eval = {
            **eval_record,
            "id": "synthetic-eval-leak",
            "messages": [
                {"role": "system", "content": CANONICAL_SYSTEM_PROMPT},
                record["messages"][1],
                record["messages"][2],
            ],
        }
        leak_text = json.dumps(leaked_eval, ensure_ascii=False) + "\n"
        (dataset / "evaluation" / "seed_eval.jsonl").write_text(
            leak_text, encoding="utf-8"
        )
        leak = audit_package(dataset)
        leak_codes = {finding["code"] for finding in leak["findings"]}
        assert "train_eval_text_overlap" in leak_codes
        assert "manifest_hash_mismatch" in leak_codes

    print("seed_data_audit self-test OK")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--output", default=None, help="Write JSON report path")
    parser.add_argument("--markdown", default=None, help="Write Markdown report path")
    parser.add_argument("--json", action="store_true", help="Print JSON report")
    parser.add_argument("--fail-on-warnings", action="store_true")
    parser.add_argument("--similarity-threshold", type=float, default=0.85)
    parser.add_argument("--balance-tolerance", type=float, default=0.05)
    parser.add_argument("--max-message-chars", type=int, default=8000)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if "--self-test" in raw_args:
        return self_test()
    parser = build_parser()
    args = parser.parse_args(raw_args)
    if not (0.0 < args.similarity_threshold <= 1.0):
        print("error: --similarity-threshold must be in (0, 1]", file=sys.stderr)
        return 1
    if args.balance_tolerance < 0.0:
        print("error: --balance-tolerance must be >= 0", file=sys.stderr)
        return 1
    try:
        return run_audit(args)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
