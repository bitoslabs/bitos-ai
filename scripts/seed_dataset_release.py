#!/usr/bin/env python3
"""BitOS Seed dataset release archive + Hub/Blossom provenance manifest (Phase 4).

Builds a deterministic `.tar.gz` archive of the canonical BitOS Seed dataset
package, records every packaged file's SHA-256 together with the audit status,
and emits a `bitos-ai.seed-dataset-release-manifest.v1` manifest with a
ready-to-run `hub publish --kind dataset` plan.

`publish` verifies the archive hash and contents against the release manifest,
blocks unreviewed/audit-warning datasets unless explicitly allowed, and invokes
`hub publish` (publisher `nsec` stays in the environment and is never printed).

The script is stdlib-only (Python 3.9 compatible) and supports `--dry-run` and
`--self-test`.

Examples:
  python3 scripts/seed_dataset_release.py --self-test
  python3 scripts/seed_dataset_release.py build \\
      --dataset data/bitos_seed/v0.1 --output-dir data/seed_dataset_release
  python3 scripts/seed_dataset_release.py publish \\
      --manifest data/seed_dataset_release/release-manifest.json \\
      --relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import platform
import re
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from seed_checkpoint import (  # noqa: E402
    binary_path,
    file_record,
    format_command,
    resolve_path,
    utc_now,
)
from seed_data_audit import audit_package  # noqa: E402

RELEASE_SCHEMA = "bitos-ai.seed-dataset-release-manifest.v1"
PUBLISH_SCHEMA = "bitos-ai.seed-dataset-release-publish.v1"
DEFAULT_DATASET = "data/bitos_seed/v0.1"
DEFAULT_OUTPUT_DIR = "data/seed_dataset_release"
DEFAULT_ID = "bitoslabs/bitos-seed-dataset"
DEFAULT_LICENSE = "CC0-1.0"
NSEC_ENV = "BITOS_AI_NOSTR_NSEC"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sanitize_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", raw.strip())
    cleaned = cleaned.lstrip(".")
    if not cleaned:
        raise ValueError(f"invalid identifier `{raw}`")
    return cleaned[:180]


def parse_csv(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    items: List[str] = []
    for part in raw.replace(";", ",").split(","):
        item = part.strip()
        if item and item not in items:
            items.append(item)
    return items


def collect_package_files(dataset_dir: Path) -> List[Tuple[str, Path]]:
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"dataset directory not found: {dataset_dir}")
    files: List[Tuple[str, Path]] = []
    for path in sorted(dataset_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(dataset_dir).as_posix()
        if rel.startswith("../") or "/../" in rel or rel == "..":
            raise ValueError(f"unsafe relative path in dataset package: {rel}")
        files.append((rel, path))
    if not files:
        raise FileNotFoundError(f"dataset directory contains no files: {dataset_dir}")
    return files


def build_deterministic_archive(
    dataset_dir: Path,
    entry_prefix: str,
) -> Tuple[bytes, List[Dict[str, Any]]]:
    files = collect_package_files(dataset_dir)
    prefix = entry_prefix.strip("/")
    if not prefix or "/" in prefix or ".." in prefix:
        raise ValueError("archive entry prefix must be a single safe path component")
    tar_buffer = io.BytesIO()
    contents: List[Dict[str, Any]] = []
    with tarfile.open(
        fileobj=tar_buffer, mode="w", format=tarfile.USTAR_FORMAT
    ) as archive:
        for rel, path in files:
            data = path.read_bytes()
            info = tarfile.TarInfo(name=f"{prefix}/{rel}")
            info.size = len(data)
            info.mode = 0o644
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.type = tarfile.REGTYPE
            archive.addfile(info, io.BytesIO(data))
            contents.append(
                {
                    "path": rel,
                    "archive_path": f"{prefix}/{rel}",
                    "bytes": len(data),
                    "sha256": sha256_bytes(data),
                }
            )
    tar_bytes = tar_buffer.getvalue()
    gz_bytes = gzip.compress(tar_bytes, compresslevel=9, mtime=0)
    return gz_bytes, contents


def verify_archive_contents(
    archive_path: Path,
    *,
    entry_prefix: str,
    contents: Sequence[Dict[str, Any]],
) -> None:
    if not archive_path.is_file():
        raise FileNotFoundError(f"dataset archive not found: {archive_path}")
    raw = archive_path.read_bytes()
    try:
        decompressed = gzip.decompress(raw)
    except OSError as exc:
        raise ValueError(f"invalid gzip archive {archive_path}: {exc}") from exc
    actual: Dict[str, str] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(decompressed), mode="r:") as archive:
            for member in archive.getmembers():
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError(
                        f"archive contains unsupported member type: {member.name}"
                    )
                handle = archive.extractfile(member)
                if handle is None:
                    raise ValueError(f"cannot read archive member: {member.name}")
                actual[member.name] = sha256_bytes(handle.read())
    except tarfile.TarError as exc:
        raise ValueError(f"invalid tar archive {archive_path}: {exc}") from exc
    expected: Dict[str, str] = {}
    for entry in contents:
        rel = str(entry.get("path", ""))
        archive_path_name = str(entry.get("archive_path") or f"{entry_prefix}/{rel}")
        if archive_path_name in expected:
            raise ValueError(f"duplicate archive manifest entry: {archive_path_name}")
        expected[archive_path_name] = str(entry.get("sha256", ""))
    if set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise ValueError(
            "archive contents differ from release manifest "
            f"(missing={missing[:5]}, extra={extra[:5]})"
        )
    for name, sha in expected.items():
        if actual[name] != sha:
            raise ValueError(f"archive member SHA-256 mismatch for {name}")


def default_release_provenance(
    manifest: Dict[str, Any],
    license_id: str,
    audit: Dict[str, Any],
) -> str:
    name = manifest.get("name", "BitOS Seed Dataset")
    version = manifest.get("version", "unknown")
    package = manifest.get("package", "unknown")
    full_license = manifest.get("license", license_id)
    summary = audit.get("summary", {})
    return (
        f"{name} v{version} package `{package}`; license: {license_id} "
        f"({full_license}); generated by "
        f"{manifest.get('generated_by', 'scripts/build_bitos_seed_dataset.py')}; "
        f"data audit errors={summary.get('errors', 0)} "
        f"warnings={summary.get('warnings', 0)}; built by BitOS Intelligence"
    )


def build_publish_command(
    *,
    binary: str,
    relays: str,
    blossom: str,
    release_id: str,
    version: str,
    license_id: str,
    provenance: str,
    languages: Sequence[str],
    tags: Sequence[str],
    archive_path: Path,
    dataset_manifest_path: Path,
    hub_manifest_out: Path,
) -> List[str]:
    if archive_path.name == dataset_manifest_path.name:
        raise ValueError("archive and dataset manifest filenames must be distinct")
    return [
        binary,
        "hub",
        "publish",
        "--relays",
        relays,
        "--blossom",
        blossom,
        "--kind",
        "dataset",
        "--id",
        release_id,
        "--version",
        version,
        "--license",
        license_id,
        "--provenance",
        provenance,
        "--languages",
        ",".join(languages),
        "--tags",
        ",".join(tags),
        "--file",
        str(archive_path),
        "--file",
        str(dataset_manifest_path),
        "--manifest",
        str(hub_manifest_out),
    ]


def build_release(args: argparse.Namespace) -> Dict[str, Any]:
    root = args.root.resolve()
    dataset_dir = resolve_path(root, args.dataset)
    output_dir = resolve_path(root, args.output_dir)
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"dataset manifest not found: {manifest_path}")
    try:
        dataset_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid dataset manifest {manifest_path}: {exc}") from exc
    if not isinstance(dataset_manifest, dict):
        raise ValueError("dataset manifest must be a JSON object")
    audit = audit_package(dataset_dir)
    if audit["summary"]["errors"] > 0:
        messages = [
            f"{finding['code']}: {finding['message']}"
            for finding in audit.get("findings", [])
            if finding.get("severity") == "error"
        ]
        raise RuntimeError(
            "dataset audit failed; refusing to build release: "
            + "; ".join(messages[:5])
        )

    release_id = args.id or DEFAULT_ID
    version = (
        args.version
        or str(dataset_manifest.get("version", "")).strip()
    )
    if not version:
        raise ValueError("dataset release version is empty; pass --version")
    default_license = str(
        dataset_manifest.get("license", DEFAULT_LICENSE)
    ).strip().split()[0] if dataset_manifest.get("license") else DEFAULT_LICENSE
    license_id = args.license or default_license or DEFAULT_LICENSE
    manifest_languages = dataset_manifest.get("languages")
    if isinstance(manifest_languages, dict) and manifest_languages:
        languages = sorted(str(key) for key in manifest_languages)
    elif isinstance(manifest_languages, list) and manifest_languages:
        languages = [str(item) for item in manifest_languages]
    else:
        languages = ["en", "th", "lo"]
    if args.languages:
        languages = parse_csv(args.languages)
    if not languages:
        raise ValueError("languages must not be empty")
    tags = ["bitos-seed", "dataset", version]
    license_tag = license_id.lower()
    if license_tag not in tags:
        tags.append(license_tag)
    for language in languages:
        if language not in tags:
            tags.append(language)
    for extra in args.tag or []:
        if extra not in tags:
            tags.append(extra)
    provenance = (
        args.provenance.strip()
        if args.provenance and args.provenance.strip()
        else default_release_provenance(dataset_manifest, license_id, audit)
    )
    package_name = str(
        dataset_manifest.get("package")
        or f"{sanitize_id(release_id.split('/')[-1])}-v{version}"
    )
    entry_prefix = sanitize_id(package_name)
    archive_name = f"{sanitize_id(release_id)}-v{version}.tar.gz"
    output_dir_resolved = output_dir.resolve()
    archive_path = output_dir_resolved / archive_name
    release_manifest_path = output_dir_resolved / "release-manifest.json"
    hub_manifest_out = output_dir_resolved / f"{archive_name[:-7]}.hub.json"
    if not args.force and not args.dry_run:
        existing = [
            str(path)
            for path in (archive_path, release_manifest_path)
            if path.exists()
        ]
        if existing:
            raise RuntimeError(
                "dataset release outputs already exist (use --force to overwrite): "
                + ", ".join(existing)
            )

    archive_bytes, contents = build_deterministic_archive(dataset_dir, entry_prefix)
    archive_sha = sha256_bytes(archive_bytes)
    binary = binary_path(root, args.binary)
    publish_command = build_publish_command(
        binary=binary,
        relays=args.relays or "<RELAYS>",
        blossom=args.blossom or "<BLOSSOM>",
        release_id=release_id,
        version=version,
        license_id=license_id,
        provenance=provenance,
        languages=languages,
        tags=tags,
        archive_path=archive_path,
        dataset_manifest_path=manifest_path.resolve(),
        hub_manifest_out=hub_manifest_out,
    )
    archive_record: Dict[str, Any] = {
        "path": str(archive_path),
        "filename": archive_name,
        "format": "tar.gz",
        "entry_prefix": entry_prefix,
        "bytes": len(archive_bytes),
        "sha256": archive_sha,
        "contents": contents,
        "exists": False,
    }
    release_manifest: Dict[str, Any] = {
        "schema": RELEASE_SCHEMA,
        "generated_at": utc_now(),
        "dry_run": bool(args.dry_run),
        "id": release_id,
        "version": version,
        "kind": "dataset",
        "name": dataset_manifest.get("name"),
        "package": dataset_manifest.get("package"),
        "license": {
            "hub": license_id,
            "dataset": dataset_manifest.get("license"),
        },
        "languages": languages,
        "tags": tags,
        "provenance": provenance,
        "dataset": {
            "dir": str(dataset_dir.resolve()),
            "manifest": file_record(manifest_path.resolve(), "dataset_manifest"),
            "name": dataset_manifest.get("name"),
            "version": dataset_manifest.get("version"),
            "package": dataset_manifest.get("package"),
            "license": dataset_manifest.get("license"),
            "totals": dataset_manifest.get("totals", {}),
            "language_counts": dataset_manifest.get("languages", {}),
            "generated_by": dataset_manifest.get("generated_by"),
            "warning": dataset_manifest.get("warning"),
            "pretrain_eval_lines_excluded": dataset_manifest.get(
                "pretrain_eval_lines_excluded"
            ),
        },
        "audit": {
            "summary": audit["summary"],
            "findings": audit.get("findings", []),
        },
        "archive": archive_record,
        "distribution": {
            "hub_publish": {
                "kind": "dataset",
                "id": release_id,
                "version": version,
                "license": license_id,
                "provenance": provenance,
                "languages": languages,
                "tags": tags,
                "files": [
                    {
                        "role": "archive",
                        "filename": archive_name,
                        "path": str(archive_path),
                        "bytes": len(archive_bytes),
                        "sha256": archive_sha,
                    },
                    {
                        "role": "dataset_manifest",
                        "filename": "manifest.json",
                        "path": str(manifest_path.resolve()),
                        "bytes": manifest_path.stat().st_size,
                        "sha256": sha256_file(manifest_path),
                    },
                ],
                "command": publish_command,
                "command_text": format_command(publish_command),
                "hub_manifest_out": str(hub_manifest_out),
                "nsec_env": NSEC_ENV,
            }
        },
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
    }

    if args.dry_run:
        return release_manifest
    output_dir_resolved.mkdir(parents=True, exist_ok=True)
    temp_path = archive_path.with_name(f".{archive_path.name}.tmp")
    temp_path.write_bytes(archive_bytes)
    os.replace(temp_path, archive_path)
    archive_record["exists"] = True
    release_manifest["release_manifest_path"] = str(release_manifest_path)
    release_manifest_path.write_text(
        json.dumps(release_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return release_manifest


def run_build(args: argparse.Namespace) -> int:
    manifest = build_release(args)
    if args.dry_run or args.json:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    else:
        archive = manifest["archive"]
        print(f"Wrote dataset release: {manifest['release_manifest_path']}")
        print(f"  id: {manifest['id']}@{manifest['version']} [{manifest['kind']}]")
        print(
            f"  archive: {archive['path']} ({archive['bytes']} bytes, "
            f"sha256={archive['sha256']})"
        )
        print(
            f"  audit: errors={manifest['audit']['summary']['errors']} "
            f"warnings={manifest['audit']['summary']['warnings']}"
        )
    return 0


def publish_release_manifest(args: argparse.Namespace) -> Dict[str, Any]:
    root = args.root.resolve()
    manifest_path = resolve_path(root, args.manifest)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"release manifest not found: {manifest_path}")
    release = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(release, dict) or release.get("schema") != RELEASE_SCHEMA:
        raise ValueError("unsupported dataset release manifest schema")
    audit_summary = release.get("audit", {}).get("summary", {})
    errors = int(audit_summary.get("errors", 0))
    warnings = int(audit_summary.get("warnings", 0))
    if errors > 0:
        raise RuntimeError(
            f"refusing to publish dataset release with {errors} audit error(s)"
        )
    if warnings > 0 and not args.allow_audit_warnings and not args.dry_run:
        raise RuntimeError(
            f"refusing to publish dataset release with {warnings} audit warning(s); "
            "complete review or pass --allow-audit-warnings for non-production experiments"
        )

    archive = release.get("archive")
    if not isinstance(archive, dict) or not archive.get("path"):
        raise ValueError("release manifest has no archive record")
    archive_path = Path(str(archive["path"]))
    if not archive_path.is_file():
        raise FileNotFoundError(f"dataset archive not found: {archive_path}")
    actual_sha = sha256_file(archive_path)
    if actual_sha != archive.get("sha256"):
        raise ValueError(
            f"dataset archive SHA-256 mismatch: manifest {archive.get('sha256')} "
            f"vs actual {actual_sha}"
        )
    if int(archive.get("bytes", -1)) != archive_path.stat().st_size:
        raise ValueError("dataset archive byte size mismatch")
    verify_archive_contents(
        archive_path,
        entry_prefix=str(archive.get("entry_prefix", "")),
        contents=archive.get("contents", []),
    )
    dataset_section = release.get("dataset", {})
    dataset_manifest_record = dataset_section.get("manifest", {})
    dataset_manifest_path = Path(str(dataset_manifest_record.get("path", "")))
    if not dataset_manifest_path.is_file():
        raise FileNotFoundError(f"dataset manifest not found: {dataset_manifest_path}")
    if sha256_file(dataset_manifest_path) != dataset_manifest_record.get("sha256"):
        raise ValueError("dataset manifest SHA-256 differs from release manifest")

    distribution = release.get("distribution", {}).get("hub_publish")
    if not isinstance(distribution, dict):
        raise ValueError("release manifest has no distribution.hub_publish plan")
    relays = args.relays or os.environ.get("BITOS_AI_NOSTR_RELAYS", "")
    blossom = args.blossom or os.environ.get("BITOS_AI_BLOSSOM_SERVER", "")
    if not relays.strip():
        raise ValueError("publish requires --relays or BITOS_AI_NOSTR_RELAYS")
    if not blossom.strip():
        raise ValueError("publish requires --blossom or BITOS_AI_BLOSSOM_SERVER")
    hub_manifest_out_raw = args.hub_manifest_out or distribution.get("hub_manifest_out")
    hub_manifest_out = (
        resolve_path(root, str(hub_manifest_out_raw)) if hub_manifest_out_raw else None
    )
    if hub_manifest_out is None:
        raise ValueError("release manifest has no hub_manifest_out path")
    binary = binary_path(root, args.binary)
    command = build_publish_command(
        binary=binary,
        relays=relays,
        blossom=blossom,
        release_id=str(distribution["id"]),
        version=str(distribution["version"]),
        license_id=str(distribution["license"]),
        provenance=str(distribution["provenance"]),
        languages=list(distribution.get("languages", [])),
        tags=list(distribution.get("tags", [])),
        archive_path=archive_path,
        dataset_manifest_path=dataset_manifest_path,
        hub_manifest_out=hub_manifest_out,
    )
    nsec = args.nsec or os.environ.get(NSEC_ENV) or os.environ.get("BITOS_NOSTR_NSEC")
    env = os.environ.copy()
    if nsec:
        env[NSEC_ENV] = nsec
    result: Dict[str, Any] = {
        "schema": PUBLISH_SCHEMA,
        "generated_at": utc_now(),
        "dry_run": bool(args.dry_run),
        "manifest": str(manifest_path),
        "audit_warnings": warnings,
        "blocked_until_allow_audit_warnings": bool(
            warnings > 0 and not args.allow_audit_warnings
        ),
        "command": command,
        "command_text": format_command(command),
        "nsec_provided": bool(nsec),
        "hub_manifest_out": str(hub_manifest_out),
    }
    if args.dry_run:
        return result
    print(f"+ {format_command(command)}", file=sys.stderr, flush=True)
    import subprocess

    completed = subprocess.run(
        command, check=False, text=True, capture_output=True, env=env
    )
    result["exit_code"] = completed.returncode
    if completed.returncode != 0:
        result["error"] = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(
            f"hub publish failed with exit code {completed.returncode}: "
            f"{result['error']}"
        )
    if hub_manifest_out.is_file():
        hub_manifest = json.loads(hub_manifest_out.read_text(encoding="utf-8"))
        result["hub_manifest"] = file_record(hub_manifest_out, "hub_manifest")
        result["files"] = hub_manifest.get("files", [])
    return result


def run_publish(args: argparse.Namespace) -> int:
    result = publish_release_manifest(args)
    if args.json or args.dry_run:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"Published dataset release: {result['manifest']}")
        print(f"  hub manifest: {result['hub_manifest_out']}")
    return 0


def self_test() -> int:
    assert sanitize_id("bitoslabs/bitos-seed-dataset") == "bitoslabs_bitos-seed-dataset"
    assert parse_csv("en, th,lo") == ["en", "th", "lo"]
    assert DEFAULT_LICENSE == "CC0-1.0"

    with tempfile.TemporaryDirectory(prefix="bitos-dataset-release-selftest-") as tmp:
        root = Path(tmp)
        dataset = root / "dataset"
        (dataset / "train").mkdir(parents=True)
        (dataset / "evaluation").mkdir(parents=True)
        (dataset / "sft").mkdir(parents=True)
        (dataset / "pretrain").mkdir(parents=True)
        record = {
            "id": "synthetic-sft-1",
            "messages": [
                {
                    "role": "system",
                    "content": "You are BitOS Seed, a helpful local-first AI assistant from BitOS Intelligence.",
                },
                {"role": "user", "content": "Question one?"},
                {"role": "assistant", "content": "Answer one."},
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
        eval_record = {
            "id": "synthetic-eval-1",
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
        sft_text = json.dumps(record, ensure_ascii=False) + "\n"
        eval_text = json.dumps(eval_record, ensure_ascii=False) + "\n"
        pretrain_text = "seed line one\n"
        (dataset / "sft" / "garden.jsonl").write_text(sft_text, encoding="utf-8")
        (dataset / "train" / "sft_train.jsonl").write_text(sft_text, encoding="utf-8")
        (dataset / "evaluation" / "seed_eval.jsonl").write_text(
            eval_text, encoding="utf-8"
        )
        (dataset / "pretrain" / "garden.txt").write_text(pretrain_text, encoding="utf-8")
        (dataset / "train" / "pretrain.txt").write_text(pretrain_text, encoding="utf-8")
        manifest = {
            "name": "Synthetic Seed Dataset",
            "version": "0.1.0",
            "package": "bitos-seed-v0.1",
            "license": "CC0-1.0 (synthetic starter examples)",
            "languages": {"en": 1},
            "core_domains": ["garden"],
            "additional_domains": [],
            "pretrain_eval_lines_excluded": 0,
            "domains": {
                "garden": {
                    "target_share": None,
                    "sft_records": 1,
                    "pretrain_lines": 1,
                    "sft_bytes": len(sft_text.encode("utf-8")),
                    "sft_sha256": sha256_bytes(sft_text.encode("utf-8")),
                    "pretrain_bytes": len(pretrain_text.encode("utf-8")),
                    "pretrain_sha256": sha256_bytes(pretrain_text.encode("utf-8")),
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
                    "sha256": sha256_bytes(sft_text.encode("utf-8")),
                },
                "pretrain": {
                    "path": "train/pretrain.txt",
                    "lines": 1,
                    "bytes": len(pretrain_text.encode("utf-8")),
                    "sha256": sha256_bytes(pretrain_text.encode("utf-8")),
                },
                "evaluation_holdout": {
                    "path": "evaluation/seed_eval.jsonl",
                    "records": 1,
                    "bytes": len(eval_text.encode("utf-8")),
                    "sha256": sha256_bytes(eval_text.encode("utf-8")),
                    "train_on": False,
                },
            },
            "generated_by": "scripts/build_bitos_seed_dataset.py",
        }
        (dataset / "manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )

        def build_args(output_dir: Path, **overrides: Any) -> argparse.Namespace:
            defaults = {
                "root": root,
                "dataset": str(dataset),
                "output_dir": str(output_dir),
                "id": DEFAULT_ID,
                "version": None,
                "license": None,
                "languages": None,
                "provenance": None,
                "tag": None,
                "relays": "",
                "blossom": "",
                "binary": "/tmp/bitos-ai",
                "force": False,
                "dry_run": False,
                "json": True,
            }
            defaults.update(overrides)
            return argparse.Namespace(**defaults)

        out1 = root / "out1"
        release1 = build_release(build_args(out1))
        assert release1["archive"]["exists"] is True
        assert release1["id"] == DEFAULT_ID
        assert release1["version"] == "0.1.0"
        assert release1["license"]["hub"] == "CC0-1.0"
        assert release1["audit"]["summary"]["errors"] == 0
        archive_path = Path(release1["archive"]["path"])
        assert archive_path.is_file()
        verify_archive_contents(
            archive_path,
            entry_prefix=release1["archive"]["entry_prefix"],
            contents=release1["archive"]["contents"],
        )
        assert "--kind" in release1["distribution"]["hub_publish"]["command"]
        assert "dataset" in release1["distribution"]["hub_publish"]["command"]
        assert "nsec" not in " ".join(
            release1["distribution"]["hub_publish"]["command"]
        ).lower()

        # Deterministic rebuild gives identical archive bytes/hash.
        out2 = root / "out2"
        release2 = build_release(build_args(out2))
        assert release2["archive"]["sha256"] == release1["archive"]["sha256"]
        assert release2["archive"]["bytes"] == release1["archive"]["bytes"]
        try:
            build_release(build_args(out1))
        except RuntimeError:
            pass
        else:
            raise AssertionError("expected existing release output protection")

        publish_args = argparse.Namespace(
            root=root,
            manifest=str(out1 / "release-manifest.json"),
            relays="wss://relay.example",
            blossom="http://127.0.0.1:9095",
            binary="/tmp/bitos-ai",
            nsec=None,
            hub_manifest_out=None,
            allow_audit_warnings=False,
            dry_run=True,
            json=True,
        )
        dry = publish_release_manifest(publish_args)
        assert dry["dry_run"] is True
        assert dry["command"][dry["command"].index("--kind") + 1] == "dataset"
        assert "nsec1" not in json.dumps(dry)
        # Actual publish without warnings allowance must be blocked.
        blocked = argparse.Namespace(**{**vars(publish_args), "dry_run": False})
        if release1["audit"]["summary"]["warnings"] > 0:
            try:
                publish_release_manifest(blocked)
            except RuntimeError as exc:
                assert "audit warning" in str(exc)
            else:
                raise AssertionError("expected audit warnings to block publish")
        # Tampered archive must fail verification.
        original = archive_path.read_bytes()
        archive_path.write_bytes(original[:-1] + bytes([original[-1] ^ 0xFF]))
        try:
            publish_release_manifest(publish_args)
        except (ValueError, OSError):
            pass
        else:
            raise AssertionError("expected tampered archive to be rejected")

    print("seed_dataset_release self-test OK")
    return 0


def add_root_binary_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--binary", default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser(
        "build", help="Build deterministic dataset archive + release manifest"
    )
    build.add_argument("--dataset", default=DEFAULT_DATASET)
    build.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    build.add_argument("--id", default=DEFAULT_ID)
    build.add_argument("--version", default=None)
    build.add_argument("--license", default=None)
    build.add_argument("--languages", default=None)
    build.add_argument("--provenance", default=None)
    build.add_argument("--tag", action="append", default=None)
    build.add_argument("--relays", default="")
    build.add_argument("--blossom", default="")
    build.add_argument("--force", action="store_true")
    build.add_argument("--dry-run", action="store_true")
    build.add_argument("--json", action="store_true")
    add_root_binary_args(build)
    build.set_defaults(func=run_build)

    publish = subparsers.add_parser(
        "publish", help="Verify a dataset release manifest and publish via Blossom/Nostr"
    )
    publish.add_argument("--manifest", required=True)
    publish.add_argument("--relays", default="")
    publish.add_argument("--blossom", default="")
    publish.add_argument("--nsec", default=None, help="Prefer env; never printed")
    publish.add_argument("--hub-manifest-out", default=None)
    publish.add_argument("--allow-audit-warnings", action="store_true")
    publish.add_argument("--dry-run", action="store_true")
    publish.add_argument("--json", action="store_true")
    add_root_binary_args(publish)
    publish.set_defaults(func=run_publish)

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
