#!/usr/bin/env python3
"""BitOS Seed checkpoint provenance manifest, held-out gate, and Hub publish pipeline.

Completes the checkpoint/eval/publication workflow from `docs/BITOS_SEED.md`
and `docs/MODEL_FAMILY_PLAN.md` (Phases 2-4):

  1. Validate the weights (`.safetensors` or `.btq`), embedded model config,
     tokenizer, and BitOS Seed dataset package hashes.
  2. Run the held-out evaluation gate (`bitos-ai eval --gate --json`) and
     capture NLL/perplexity language+domain breakdowns.
  3. Optionally register the checkpoint in the local model store under its
     canonical `bitos-seed-<tier>` ID (quantization keeps the same ID and adds
     metadata/tags instead).
  4. Write a deterministic provenance manifest with checksums, license,
     training metadata, and the exact `hub publish` plan for Blossom/Nostr.
  5. `publish` verifies the recorded hashes and gate status before invoking
     `bitos-ai hub publish`; `--nsec` is passed only through the process
     environment and is never printed or written to the manifest.

The script is stdlib-only (Python 3.9 compatible) and supports `--dry-run` and
`--self-test` for offline verification.

Examples:
  python3 scripts/seed_checkpoint.py --self-test
  python3 scripts/seed_checkpoint.py manifest \\
      --weights data/seed.safetensors --tokenizer data/tokenizer_lao.json \\
      --model-id bitos-seed-nano --version 0.1.0 \\
      --gate-max-loss 9.7 --gate-max-ppl 15000 --gate-min-records 12 \\
      --output data/checkpoints/bitos-seed-nano-0.1.0.manifest.json
  python3 scripts/seed_checkpoint.py publish \\
      --manifest data/checkpoints/bitos-seed-nano-0.1.0.manifest.json \\
      --relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shlex
import struct
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from seed_tier_pipeline import (  # noqa: E402
    estimate_param_count,
    parse_model_table,
    swiglu_hidden_dim,
    validate_model_dims,
)

MANIFEST_SCHEMA = "bitos-ai.seed-checkpoint-manifest.v1"
PUBLISH_SCHEMA = "bitos-ai.seed-checkpoint-publish.v1"
FAMILY = "BitOS Seed"
MODEL_ID_PREFIX = "bitos-seed-"
HUB_NAMESPACE = "bitoslabs"

DEFAULT_TOKENIZER = "data/tokenizer_lao.json"
DEFAULT_DATASET = "data/bitos_seed/v0.1"
DEFAULT_GATE_DATASET = "data/bitos_seed/v0.1/evaluation/seed_eval.jsonl"
DEFAULT_OUTPUT_DIR = "data/checkpoints"
DEFAULT_LICENSE = "Apache-2.0"

TIER_INFO: Dict[str, Dict[str, Any]] = {
    "nano": {"config": None, "display_name": "BitOS Seed Nano"},
    "mini": {
        "config": "configs/bitos-seed-mini.toml",
        "display_name": "BitOS Seed Mini",
    },
    "small": {
        "config": "configs/bitos-seed-small.toml",
        "display_name": "BitOS Seed Small",
    },
    "base": {
        "config": "configs/bitos-seed-base.toml",
        "display_name": "BitOS Seed Base",
    },
}

BTQ_MAGIC = b"BTQ1"
BTQ_QUANTIZATION_BY_TAG = {1: "q8_0", 2: "q4_0", 3: "q4_k"}
ALLOWED_QUANTIZATION = ("none", "q8_0", "q4_0", "q4_k")
MODEL_CONFIG_KEY = "bitos.model_config"
TRAINING_METADATA_KEYS = (
    "stage",
    "preset",
    "max_steps",
    "lr",
    "min_lr",
    "batch_size",
    "grad_accum_steps",
    "warmup_steps",
    "weight_decay",
    "grad_clip",
    "eval_every_steps",
    "save_every_steps",
    "checkpoint_dir",
    "dtype",
    "seed",
    "distributed",
    "shard_index",
    "num_shards",
    "lora_rank",
    "lora_alpha",
    "lora_dropout",
    "lora_target_modules",
)
INT_METADATA_KEYS = {
    "max_steps",
    "batch_size",
    "grad_accum_steps",
    "warmup_steps",
    "eval_every_steps",
    "save_every_steps",
    "seed",
    "shard_index",
    "num_shards",
    "lora_rank",
}
FLOAT_METADATA_KEYS = {
    "lr",
    "min_lr",
    "weight_decay",
    "grad_clip",
    "lora_alpha",
    "lora_dropout",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_path(root: Path, raw: str) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else root / path


def binary_path(root: Path, raw: Optional[str]) -> str:
    if raw:
        return str(resolve_path(root, raw))
    return str(root / "target" / "release" / "bitos-ai")


def format_command(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in command)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path, role: Optional[str] = None) -> Dict[str, Any]:
    resolved = path.resolve() if path.exists() else path
    record: Dict[str, Any] = {
        "path": str(resolved),
        "filename": path.name,
        "exists": path.is_file(),
        "bytes": path.stat().st_size if path.is_file() else None,
        "sha256": sha256_file(path) if path.is_file() else None,
    }
    if role is not None:
        record["role"] = role
    return record


def normalize_quantization(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    value = raw.strip().lower()
    if value not in ALLOWED_QUANTIZATION:
        raise ValueError(
            f"invalid quantization `{raw}` (expected {' | '.join(ALLOWED_QUANTIZATION)})"
        )
    return None if value == "none" else value


def canonical_model_id(
    explicit: Optional[str], tier: Optional[str]
) -> Tuple[str, Optional[str]]:
    """Return `(canonical_model_id, resolved_tier)`."""
    if explicit is None:
        if tier is None:
            raise ValueError("provide --model-id or --tier")
        model_id = f"{MODEL_ID_PREFIX}{tier}"
    else:
        model_id = explicit.strip()
        if not model_id.startswith(MODEL_ID_PREFIX) or len(model_id) == len(
            MODEL_ID_PREFIX
        ):
            raise ValueError(
                f"--model-id must start with `{MODEL_ID_PREFIX}` (got `{model_id}`)"
            )
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", model_id):
            raise ValueError(
                f"--model-id must be lowercase kebab-case ASCII (got `{model_id}`)"
            )
        if len(model_id) > 96:
            raise ValueError("--model-id is too long (max 96 characters)")
    resolved_tier = tier
    if resolved_tier is None:
        suffix = model_id[len(MODEL_ID_PREFIX) :]
        if suffix in TIER_INFO:
            resolved_tier = suffix
    if resolved_tier is not None and resolved_tier not in TIER_INFO:
        raise ValueError(f"unknown tier `{resolved_tier}`")
    return model_id, resolved_tier


def global_model_id(model_id: str) -> str:
    return f"{HUB_NAMESPACE}/{model_id}"


def read_safetensors_metadata(path: Path) -> Dict[str, str]:
    with path.open("rb") as handle:
        raw_len = handle.read(8)
        if len(raw_len) < 8:
            raise ValueError(f"{path} is too small to be a safetensors file")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len == 0 or header_len > 256 * 1024 * 1024:
            raise ValueError(f"{path} has an invalid safetensors header length")
        header_bytes = handle.read(header_len)
        if len(header_bytes) < header_len:
            raise ValueError(f"{path} has a truncated safetensors header")
    header = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"{path} safetensors header is not a JSON object")
    meta = header.get("__metadata__", {})
    if not isinstance(meta, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in meta.items()
    ):
        raise ValueError(f"{path} safetensors metadata must map strings to strings")
    return meta


def read_btq_metadata(path: Path) -> Tuple[int, Dict[str, str]]:
    """Return `(format_tag, metadata)` from a `.btq` artifact header."""
    with path.open("rb") as handle:
        prefix = handle.read(17)
        if len(prefix) < 17:
            raise ValueError(f"{path} is too small to be a .btq artifact")
        if prefix[:4] != BTQ_MAGIC:
            raise ValueError(f"{path} has invalid .btq magic bytes")
        (version,) = struct.unpack("<I", prefix[4:8])
        format_tag = prefix[8]
        (metadata_len,) = struct.unpack("<I", prefix[13:17])
        if version == 1:
            return format_tag, {}
        if version not in (2, 3):
            raise ValueError(f"{path} has unsupported .btq version {version}")
        if metadata_len > 64 * 1024 * 1024:
            raise ValueError(f"{path} has an unreasonable .btq metadata length")
        metadata_bytes = handle.read(metadata_len)
        if len(metadata_bytes) < metadata_len:
            raise ValueError(f"{path} has truncated .btq metadata")
    metadata = json.loads(metadata_bytes.decode("utf-8"))
    if not isinstance(metadata, dict) or not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in metadata.items()
    ):
        raise ValueError(f"{path} .btq metadata must map strings to strings")
    return format_tag, metadata


def load_weights_metadata(path: Path) -> Tuple[Dict[str, str], Optional[int]]:
    """Return `(metadata, btq_format_tag)` for a safetensors or .btq artifact."""
    suffix = path.suffix.lower()
    if suffix == ".btq":
        format_tag, metadata = read_btq_metadata(path)
        return metadata, format_tag
    if suffix == ".safetensors":
        return read_safetensors_metadata(path), None
    raise ValueError(
        f"unsupported weights extension `{path.suffix}` (expected .safetensors or .btq)"
    )


def quantization_for_artifact(
    weights: Path, format_tag: Optional[int], explicit: Optional[str]
) -> Optional[str]:
    requested = normalize_quantization(explicit)
    derived: Optional[str] = None
    if format_tag is not None:
        derived = BTQ_QUANTIZATION_BY_TAG.get(format_tag)
        if derived is None:
            raise ValueError(f"{weights} has unsupported .btq format tag {format_tag}")
    if weights.suffix.lower() != ".btq" and requested is not None:
        raise ValueError("dense .safetensors weights cannot carry a quantization label")
    if derived is not None and requested is not None and requested != derived:
        raise ValueError(
            f"--quantization {requested} disagrees with .btq artifact tag ({derived})"
        )
    return requested if requested is not None else derived


def parse_embedded_model_config(
    metadata: Dict[str, str], path: Path
) -> Optional[Dict[str, Any]]:
    raw = metadata.get(MODEL_CONFIG_KEY)
    if not raw:
        return None
    try:
        config = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid embedded {MODEL_CONFIG_KEY} JSON: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"{path}: embedded {MODEL_CONFIG_KEY} must be a JSON object")
    errors = validate_model_dims(config)
    if errors:
        raise ValueError(f"{path}: embedded model config invalid: {'; '.join(errors)}")
    return config


def load_model_config(
    root: Path,
    weights: Path,
    metadata: Dict[str, str],
    config_path: Optional[str],
    tier: Optional[str],
) -> Tuple[Dict[str, Any], str]:
    embedded = parse_embedded_model_config(metadata, weights)
    explicit: Optional[Dict[str, Any]] = None
    explicit_source: Optional[str] = None
    if config_path:
        resolved = resolve_path(root, config_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"model config not found: {resolved}")
        explicit = parse_model_table(resolved.read_text(encoding="utf-8"))
        explicit_source = str(resolved)
    elif tier is not None and TIER_INFO[tier]["config"]:
        candidate = root / TIER_INFO[tier]["config"]
        if candidate.is_file():
            explicit = parse_model_table(candidate.read_text(encoding="utf-8"))
            explicit_source = str(candidate)

    if explicit is not None:
        errors = validate_model_dims(explicit)
        if errors:
            raise ValueError(f"{explicit_source}: " + "; ".join(errors))
        if embedded is not None:
            for key in ("vocab_size", "d_model", "n_layers", "n_heads", "n_kv_heads"):
                if key in embedded and int(embedded[key]) != int(explicit[key]):
                    raise ValueError(
                        f"{explicit_source}: [model].{key}={explicit[key]} disagrees "
                        f"with embedded config value {embedded[key]} in {weights}"
                    )
        return explicit, str(explicit_source)
    if embedded is not None:
        return embedded, f"weights:{MODEL_CONFIG_KEY}"
    raise ValueError(
        f"no model config found for {weights}: embed `{MODEL_CONFIG_KEY}` metadata "
        "or pass --config / --tier"
    )


def extract_training_metadata(
    metadata: Dict[str, str], base_model: Optional[str]
) -> Dict[str, Any]:
    training: Dict[str, Any] = {}
    for key in TRAINING_METADATA_KEYS:
        raw = metadata.get(key)
        if raw is None or raw.strip() == "":
            continue
        value: Any = raw
        if key in INT_METADATA_KEYS:
            try:
                value = int(raw)
            except ValueError:
                value = raw
        elif key in FLOAT_METADATA_KEYS:
            try:
                value = float(raw)
            except ValueError:
                value = raw
        training[key] = value
    if base_model:
        training["base_model"] = base_model
    return training


def verify_dataset_package(dataset_dir: Path) -> Dict[str, Any]:
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"dataset manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"{manifest_path} must contain a JSON object")
    training_files = manifest.get("training_files")
    if not isinstance(training_files, dict) or not training_files:
        raise ValueError(f"{manifest_path} has no training_files entries")

    root = dataset_dir.resolve()
    verified_files: List[Dict[str, Any]] = []
    for role, entry in sorted(training_files.items()):
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ValueError(f"{manifest_path}: invalid training_files.{role} entry")
        rel = entry["path"]
        target = (dataset_dir / rel).resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                f"{manifest_path}: training_files.{role} escapes dataset dir: {rel}"
            ) from exc
        if not target.is_file():
            raise FileNotFoundError(f"dataset file missing: {target}")
        actual_bytes = target.stat().st_size
        actual_sha = sha256_file(target)
        expected_sha = entry.get("sha256")
        if entry.get("bytes") is not None and int(entry["bytes"]) != actual_bytes:
            raise ValueError(
                f"dataset file size mismatch for {target}: "
                f"manifest {entry['bytes']} vs actual {actual_bytes}"
            )
        if expected_sha != actual_sha:
            raise ValueError(
                f"dataset file SHA-256 mismatch for {target}: "
                f"manifest {expected_sha} vs actual {actual_sha}"
            )
        record: Dict[str, Any] = {
            "role": role,
            "path": str(target),
            "relative_path": rel,
            "bytes": actual_bytes,
            "sha256": actual_sha,
            "verified": True,
        }
        if "records" in entry:
            record["records"] = int(entry["records"])
        if "lines" in entry:
            record["lines"] = int(entry["lines"])
        if "train_on" in entry:
            record["train_on"] = bool(entry["train_on"])
        verified_files.append(record)

    return {
        "name": manifest.get("name"),
        "version": manifest.get("version"),
        "package": manifest.get("package"),
        "license": manifest.get("license"),
        "warning": manifest.get("warning"),
        "totals": manifest.get("totals", {}),
        "languages": sorted((manifest.get("languages") or {}).keys()),
        "manifest": file_record(manifest_path, "dataset_manifest"),
        "files": verified_files,
        "verified": True,
    }


def validate_gate_policy(
    min_records: int, max_loss: Optional[float], max_ppl: Optional[float]
) -> None:
    if min_records <= 0:
        raise ValueError("--gate-min-records must be > 0")
    if max_loss is not None and (not math.isfinite(max_loss) or max_loss < 0.0):
        raise ValueError("--gate-max-loss must be finite and >= 0")
    if max_ppl is not None and (not math.isfinite(max_ppl) or max_ppl < 1.0):
        raise ValueError("--gate-max-ppl must be finite and >= 1")


def build_eval_command(
    binary: str,
    weights: Path,
    tokenizer: Path,
    gate_dataset: Path,
    eval_output: Path,
    suite: str,
    min_records: int,
    max_loss: Optional[float],
    max_ppl: Optional[float],
) -> List[str]:
    validate_gate_policy(min_records, max_loss, max_ppl)
    command = [
        binary,
        "eval",
        "--model",
        str(weights),
        "--tokenizer",
        str(tokenizer),
        "--suite",
        suite,
        "--gate",
        "--gate-dataset",
        str(gate_dataset),
        "--gate-min-records",
        str(min_records),
        "--output",
        str(eval_output),
        "--json",
    ]
    if max_loss is not None:
        command.extend(["--gate-max-loss", str(max_loss)])
    if max_ppl is not None:
        command.extend(["--gate-max-ppl", str(max_ppl)])
    return command


def summarize_eval_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    gate = payload.get("gate_report")
    if not isinstance(gate, dict):
        raise ValueError("evaluation report did not include `gate_report`")
    held_out = gate.get("held_out")
    if not isinstance(held_out, dict):
        raise ValueError("evaluation gate report did not include `held_out` metrics")
    suite = payload.get("suite_report")
    suite_summary: Dict[str, Any] = {}
    if isinstance(suite, dict):
        for key in ("model_id", "suite", "overall_accuracy", "perplexity"):
            if key in suite:
                suite_summary[key] = suite[key]
    return {
        "model_id": payload.get("model_id"),
        "gate": {
            "passed": bool(gate.get("passed")),
            "policy": gate.get("policy", {}),
            "violations": list(gate.get("violations") or []),
            "held_out": held_out,
        },
        "suite_summary": suite_summary,
    }


def build_import_command(
    binary: str,
    weights: Path,
    tokenizer: Path,
    model_id: str,
    version: str,
    license_id: str,
    provenance: str,
    quantization: Optional[str],
    tags: Sequence[str],
    force: bool,
) -> List[str]:
    command = [
        binary,
        "model",
        "import",
        str(weights),
        "--id",
        model_id,
        "--version",
        version,
        "--architecture",
        "transformer-decoder",
        "--license",
        license_id,
        "--provenance",
        provenance,
        "--tokenizer",
        str(tokenizer),
        "--json",
    ]
    if quantization is not None:
        command.extend(["--quantization", quantization])
    for tag in tags:
        command.extend(["--tag", tag])
    if force:
        command.append("--force")
    return command


def build_hub_publish_command(
    binary: str,
    relays: str,
    blossom: str,
    publish_info: Dict[str, Any],
    files: Sequence[Tuple[str, str]],
    hub_manifest_out: Optional[Path],
) -> List[str]:
    if not relays.strip() or not blossom.strip():
        raise ValueError("publish requires --relays and --blossom")
    command = [
        binary,
        "hub",
        "publish",
        "--relays",
        relays,
        "--blossom",
        blossom,
        "--kind",
        "model",
        "--id",
        str(publish_info["id"]),
        "--version",
        str(publish_info["version"]),
        "--license",
        str(publish_info["license"]),
        "--provenance",
        str(publish_info["provenance"]),
        "--languages",
        ",".join(str(item) for item in publish_info.get("languages", [])),
        "--tags",
        ",".join(str(item) for item in publish_info.get("tags", [])),
    ]
    seen: set[str] = set()
    for _role, path in files:
        name = Path(path).name
        if name in seen:
            raise ValueError(f"duplicate publish filename `{name}`")
        seen.add(name)
        command.extend(["--file", str(path)])
    if hub_manifest_out is not None:
        command.extend(["--manifest", str(hub_manifest_out)])
    return command


def ensure_publish_allowed(
    manifest: Dict[str, Any], allow_failed_gate: bool
) -> None:
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError("unsupported checkpoint manifest schema")
    if allow_failed_gate:
        return
    evaluation = manifest.get("evaluation")
    gate = evaluation.get("gate") if isinstance(evaluation, dict) else None
    if not isinstance(gate, dict) or gate.get("passed") is not True:
        raise ValueError(
            "refusing to publish a checkpoint without a passing held-out evaluation "
            "gate (use --allow-failed-gate only for non-production experiments)"
        )


def default_tags(
    tier: Optional[str],
    training: Dict[str, Any],
    quantization: Optional[str],
    languages: Sequence[str],
) -> List[str]:
    tags: List[str] = ["bitos-seed"]
    if tier:
        tags.append(tier)
    stage = training.get("stage")
    if isinstance(stage, str) and stage.strip():
        tags.append(stage.strip().lower())
    if quantization:
        tags.append(quantization)
    for language in languages:
        if language not in tags:
            tags.append(language)
    return tags


def default_provenance(
    model_id: str,
    version: str,
    dataset: Optional[Dict[str, Any]],
    training: Dict[str, Any],
    base_model: Optional[str],
) -> str:
    parts: List[str] = []
    if dataset and dataset.get("name") and dataset.get("version"):
        parts.append(
            f"{dataset['name']} v{dataset['version']}, license: "
            f"{dataset.get('license', 'unspecified')}"
        )
    elif dataset:
        parts.append("Dataset provenance verified")
    stage = training.get("stage", "checkpoint")
    if base_model:
        parts.append(f"{stage} from {base_model}")
    else:
        parts.append(f"{stage} training")
    parts.append(f"BitOS Seed checkpoint {model_id} v{version}")
    parts.append("built by BitOS Intelligence")
    return "; ".join(parts)


def assemble_manifest(
    *,
    root: Path,
    model_id: str,
    tier: Optional[str],
    display_name: str,
    version: str,
    license_id: str,
    dataset_license: Optional[str],
    provenance: str,
    tags: Sequence[str],
    languages: Sequence[str],
    quantization: Optional[str],
    weights_record: Dict[str, Any],
    tokenizer_record: Dict[str, Any],
    model_config: Dict[str, Any],
    config_source: str,
    parameter_count: int,
    training: Dict[str, Any],
    dataset: Optional[Dict[str, Any]],
    evaluation: Optional[Dict[str, Any]],
    publish_command: List[str],
    hub_manifest_out: Optional[Path],
    register_command: Optional[List[str]],
    registration: Optional[Dict[str, Any]],
    manifest_path: Path,
    dry_run: bool,
) -> Dict[str, Any]:
    hub_files = [
        {
            "role": "weights",
            "filename": weights_record["filename"],
            "path": weights_record["path"],
            "bytes": weights_record["bytes"],
            "sha256": weights_record["sha256"],
        },
        {
            "role": "tokenizer",
            "filename": tokenizer_record["filename"],
            "path": tokenizer_record["path"],
            "bytes": tokenizer_record["bytes"],
            "sha256": tokenizer_record["sha256"],
        },
    ]
    return {
        "schema": MANIFEST_SCHEMA,
        "generated_at": utc_now(),
        "dry_run": dry_run,
        "family": FAMILY,
        "model_id": model_id,
        "global_id": global_model_id(model_id),
        "display_name": display_name,
        "tier": tier,
        "version": version,
        "architecture": "transformer-decoder",
        "license": {
            "weights": license_id,
            "dataset": dataset_license,
            "code": "Apache-2.0",
        },
        "provenance": provenance,
        "tags": list(tags),
        "languages": list(languages),
        "quantization": quantization,
        "model_config": model_config,
        "ffn_dim_auto": swiglu_hidden_dim(int(model_config["d_model"])),
        "parameter_count": parameter_count,
        "config_source": config_source,
        "artifacts": {
            "weights": weights_record,
            "tokenizer": tokenizer_record,
        },
        "dataset": dataset,
        "training": training,
        "evaluation": evaluation,
        "registration": {
            "command": register_command,
            "result": registration,
        },
        "distribution": {
            "hub_publish": {
                "kind": "model",
                "id": global_model_id(model_id),
                "model_id": model_id,
                "version": version,
                "license": license_id,
                "provenance": provenance,
                "languages": list(languages),
                "tags": list(tags),
                "files": hub_files,
                "manifest": str(manifest_path),
                "hub_manifest_out": str(hub_manifest_out) if hub_manifest_out else None,
                "command": publish_command,
                "nsec_env": "BITOS_AI_NOSTR_NSEC",
            }
        },
        "manifest_path": str(manifest_path),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "root": str(root),
        },
    }


def run_command(
    command: Sequence[str],
    *,
    env: Optional[Dict[str, str]] = None,
    capture: bool = False,
) -> subprocess.CompletedProcess:
    print(f"+ {format_command(command)}", file=sys.stderr, flush=True)
    return subprocess.run(
        list(command),
        check=False,
        text=True,
        capture_output=capture,
        env=env,
    )


def run_held_out_gate(
    command: Sequence[str], eval_output: Path
) -> Tuple[Dict[str, Any], subprocess.CompletedProcess]:
    result = run_command(command, capture=True)
    if not eval_output.is_file():
        detail = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(
            f"evaluation command failed with exit code {result.returncode} "
            f"and wrote no report: {detail}"
        )
    payload = json.loads(eval_output.read_text(encoding="utf-8"))
    summary = summarize_eval_payload(payload)
    return summary, result


def run_manifest(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    dry_run = args.dry_run
    binary = binary_path(root, args.binary)
    weights = resolve_path(root, args.weights)
    tokenizer = resolve_path(root, args.tokenizer)
    model_id, tier = canonical_model_id(args.model_id, args.tier)
    if args.version.strip() == "":
        raise ValueError("--version must not be empty")
    if args.license.strip() == "":
        raise ValueError("--license must not be empty")
    if not weights.is_file():
        raise FileNotFoundError(f"weights not found: {weights}")
    if not tokenizer.is_file():
        raise FileNotFoundError(f"tokenizer not found: {tokenizer}")

    weights_metadata, format_tag = load_weights_metadata(weights)
    quantization = quantization_for_artifact(weights, format_tag, args.quantization)
    model_config, config_source = load_model_config(
        root, weights, weights_metadata, args.config, tier
    )
    parameter_count = estimate_param_count(model_config)
    training = extract_training_metadata(weights_metadata, args.base_model)

    dataset: Optional[Dict[str, Any]] = None
    dataset_license: Optional[str] = None
    if not args.skip_dataset:
        dataset_dir = resolve_path(root, args.dataset)
        dataset = verify_dataset_package(dataset_dir)
        dataset_license = dataset.get("license")
    languages = (
        [item.strip() for item in args.languages.split(",") if item.strip()]
        if args.languages
        else (list(dataset["languages"]) if dataset and dataset["languages"] else ["en", "th", "lo"])
    )
    if not languages:
        raise ValueError("languages must not be empty")

    tags = default_tags(tier, training, quantization, languages)
    for extra in args.tag or []:
        if extra not in tags:
            tags.append(extra)
    provenance = (
        args.provenance.strip()
        if args.provenance and args.provenance.strip()
        else default_provenance(model_id, args.version, dataset, training, args.base_model)
    )
    display_name = (
        args.display_name
        or (TIER_INFO[tier]["display_name"] if tier and tier in TIER_INFO else None)
        or model_id
    )

    output = (
        resolve_path(root, args.output)
        if args.output
        else root / DEFAULT_OUTPUT_DIR / f"{model_id}-{args.version}.manifest.json"
    )
    eval_output = (
        resolve_path(root, args.eval_output)
        if args.eval_output
        else output.parent / f"eval-{model_id}-{args.version}.json"
    )
    gate_dataset = (
        resolve_path(root, args.gate_dataset)
        if args.gate_dataset
        else resolve_path(root, DEFAULT_GATE_DATASET)
    )
    hub_manifest_out = (
        resolve_path(root, args.hub_manifest_out)
        if args.hub_manifest_out
        else output.parent / f"{model_id}-{args.version}.hub.json"
    )

    weights_record = file_record(weights, "weights")
    tokenizer_record = file_record(tokenizer, "tokenizer")

    eval_command: Optional[List[str]] = None
    evaluation: Optional[Dict[str, Any]] = None
    gate_passed: Optional[bool] = None
    if args.skip_eval:
        evaluation = {
            "skipped": True,
            "gate": {"passed": False, "violations": ["evaluation gate skipped"]},
        }
    else:
        eval_command = build_eval_command(
            binary,
            weights,
            tokenizer,
            gate_dataset,
            eval_output,
            args.suite,
            args.gate_min_records,
            args.gate_max_loss,
            args.gate_max_ppl,
        )
        if dry_run:
            evaluation = {
                "planned": True,
                "command": eval_command,
                "command_text": format_command(eval_command),
                "gate_dataset": file_record(gate_dataset, "evaluation_dataset"),
                "gate": {"passed": False, "violations": ["dry-run: gate not executed"]},
            }
        else:
            if not gate_dataset.is_file():
                raise FileNotFoundError(f"gate dataset not found: {gate_dataset}")
            eval_output.parent.mkdir(parents=True, exist_ok=True)
            summary, result = run_held_out_gate(eval_command, eval_output)
            summary["report"] = file_record(eval_output, "evaluation_report")
            summary["gate_dataset"] = file_record(gate_dataset, "evaluation_dataset")
            summary["command"] = eval_command
            summary["command_text"] = format_command(eval_command)
            summary["exit_code"] = result.returncode
            evaluation = summary
            gate_passed = summary["gate"]["passed"]
            if result.returncode != 0:
                evaluation["failed_exit"] = True

    register_command: Optional[List[str]] = None
    registration: Optional[Dict[str, Any]] = None
    if args.register:
        register_command = build_import_command(
            binary,
            weights,
            tokenizer,
            model_id,
            args.version,
            args.license,
            provenance,
            quantization,
            tags,
            args.force,
        )
        if not dry_run:
            result = run_command(register_command, capture=True)
            if result.returncode != 0:
                raise RuntimeError(
                    f"model import failed with exit code {result.returncode}: "
                    f"{(result.stderr or result.stdout or '').strip()}"
                )
            try:
                registration = json.loads(result.stdout)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"model import returned invalid JSON: {result.stdout.strip()}"
                ) from exc

    publish_info = {
        "id": global_model_id(model_id),
        "version": args.version,
        "license": args.license,
        "provenance": provenance,
        "languages": languages,
        "tags": tags,
    }
    publish_files: List[Tuple[str, str]] = [
        ("weights", weights_record["path"]),
        ("tokenizer", tokenizer_record["path"]),
        ("manifest", str(output)),
    ]
    publish_command = build_hub_publish_command(
        binary,
        args.relays or "<RELAYS>",
        args.blossom or "<BLOSSOM>",
        publish_info,
        publish_files,
        hub_manifest_out,
    )

    manifest = assemble_manifest(
        root=root,
        model_id=model_id,
        tier=tier,
        display_name=display_name,
        version=args.version,
        license_id=args.license,
        dataset_license=dataset_license,
        provenance=provenance,
        tags=tags,
        languages=languages,
        quantization=quantization,
        weights_record=weights_record,
        tokenizer_record=tokenizer_record,
        model_config=model_config,
        config_source=config_source,
        parameter_count=parameter_count,
        training=training,
        dataset=dataset,
        evaluation=evaluation,
        publish_command=publish_command,
        hub_manifest_out=hub_manifest_out,
        register_command=register_command,
        registration=registration,
        manifest_path=output,
        dry_run=dry_run,
    )

    if dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.json:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    else:
        gate = (evaluation or {}).get("gate", {}) if evaluation else {}
        held_out = gate.get("held_out", {}) if isinstance(gate, dict) else {}
        print(f"Wrote checkpoint manifest: {output}")
        print(f"  model: {model_id} v{args.version} ({global_model_id(model_id)})")
        print(f"  params: {parameter_count:,}")
        print(f"  weights sha256: {weights_record['sha256']}")
        print(f"  tokenizer sha256: {tokenizer_record['sha256']}")
        if held_out:
            print(
                "  held-out gate: "
                f"{'passed' if gate.get('passed') else 'FAILED'} "
                f"(nll={held_out.get('mean_nll'):.4f}, "
                f"ppl={held_out.get('perplexity'):.2f}, "
                f"samples={held_out.get('total_samples')})"
            )
        elif evaluation and evaluation.get("skipped"):
            print("  held-out gate: skipped")
        print(f"  eval report: {eval_output}")
    if gate_passed is False and not args.allow_gate_failure:
        print(
            "error: held-out evaluation gate failed; manifest written for audit "
            "but publish will be refused",
            file=sys.stderr,
        )
        return 1
    return 0


def load_manifest(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint manifest not found: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return manifest


def verify_manifest_consistency(manifest: Dict[str, Any]) -> None:
    distribution = manifest.get("distribution")
    hub_publish = distribution.get("hub_publish") if isinstance(distribution, dict) else None
    if not isinstance(hub_publish, dict):
        raise ValueError("checkpoint manifest has no distribution.hub_publish plan")
    if hub_publish.get("id") != manifest.get("global_id"):
        raise ValueError("checkpoint manifest hub publish id disagrees with global_id")
    if hub_publish.get("version") != manifest.get("version"):
        raise ValueError("checkpoint manifest hub publish version disagrees with version")
    license_info = manifest.get("license")
    if isinstance(license_info, dict) and hub_publish.get("license") != license_info.get(
        "weights"
    ):
        raise ValueError(
            "checkpoint manifest hub publish license disagrees with weights license"
        )
    if not str(hub_publish.get("provenance", "")).strip():
        raise ValueError("checkpoint manifest hub publish provenance is empty")


def verify_manifest_artifact_records(manifest: Dict[str, Any]) -> None:
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("checkpoint manifest has no artifacts table")
    for role in ("weights", "tokenizer"):
        record = artifacts.get(role)
        if not isinstance(record, dict) or not record.get("path"):
            raise ValueError(f"checkpoint manifest missing {role} artifact record")
        path = Path(str(record["path"]))
        if not path.is_file():
            raise FileNotFoundError(f"{role} artifact missing: {path}")
        actual_sha = sha256_file(path)
        if actual_sha != record.get("sha256"):
            raise ValueError(
                f"{role} artifact SHA-256 mismatch for {path}: "
                f"manifest {record.get('sha256')} vs actual {actual_sha}"
            )
        if record.get("bytes") is not None and int(record["bytes"]) != path.stat().st_size:
            raise ValueError(f"{role} artifact size mismatch for {path}")


def run_publish(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    manifest_path = resolve_path(root, args.manifest)
    manifest = load_manifest(manifest_path)
    ensure_publish_allowed(manifest, args.allow_failed_gate)
    verify_manifest_consistency(manifest)
    verify_manifest_artifact_records(manifest)
    distribution = manifest.get("distribution", {}).get("hub_publish")
    if not isinstance(distribution, dict):
        raise ValueError("checkpoint manifest has no distribution.hub_publish plan")

    binary = binary_path(root, args.binary)
    relays = args.relays or os.environ.get("BITOS_AI_NOSTR_RELAYS", "")
    blossom = args.blossom or os.environ.get("BITOS_AI_BLOSSOM_SERVER", "")
    if not relays.strip():
        raise ValueError("publish requires --relays or BITOS_AI_NOSTR_RELAYS")
    if not blossom.strip():
        raise ValueError("publish requires --blossom or BITOS_AI_BLOSSOM_SERVER")

    artifacts = manifest["artifacts"]
    files: List[Tuple[str, str]] = [
        ("weights", str(artifacts["weights"]["path"])),
        ("tokenizer", str(artifacts["tokenizer"]["path"])),
        ("manifest", str(manifest_path)),
    ]
    hub_manifest_out_raw = args.hub_manifest_out or distribution.get("hub_manifest_out")
    hub_manifest_out = (
        resolve_path(root, str(hub_manifest_out_raw)) if hub_manifest_out_raw else None
    )
    command = build_hub_publish_command(
        binary,
        relays,
        blossom,
        {
            "id": distribution["id"],
            "version": distribution["version"],
            "license": distribution["license"],
            "provenance": distribution["provenance"],
            "languages": distribution.get("languages", []),
            "tags": distribution.get("tags", []),
        },
        files,
        hub_manifest_out,
    )

    nsec = args.nsec or os.environ.get("BITOS_AI_NOSTR_NSEC") or os.environ.get(
        "BITOS_NOSTR_NSEC"
    )
    env = os.environ.copy()
    if nsec:
        env["BITOS_AI_NOSTR_NSEC"] = nsec

    result: Dict[str, Any] = {
        "schema": PUBLISH_SCHEMA,
        "generated_at": utc_now(),
        "dry_run": args.dry_run,
        "manifest": str(manifest_path),
        "command": command,
        "command_text": format_command(command),
        "nsec_provided": bool(nsec),
        "hub_manifest_out": str(hub_manifest_out) if hub_manifest_out else None,
    }
    if args.dry_run:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    print(f"+ {format_command(command)}", file=sys.stderr, flush=True)
    completed = subprocess.run(
        command, check=False, text=True, capture_output=True, env=env
    )
    result["exit_code"] = completed.returncode
    if completed.returncode != 0:
        result["error"] = (completed.stderr or completed.stdout or "").strip()
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(f"error: {result['error']}", file=sys.stderr)
        return completed.returncode
    if hub_manifest_out and hub_manifest_out.is_file():
        try:
            hub_manifest = json.loads(hub_manifest_out.read_text(encoding="utf-8"))
            result["hub_manifest"] = file_record(hub_manifest_out, "hub_manifest")
            result["files"] = hub_manifest.get("files", [])
        except json.JSONDecodeError:
            result["hub_manifest"] = file_record(hub_manifest_out, "hub_manifest")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"Published checkpoint {distribution['id']}@{distribution['version']}")
        print(f"  manifest: {manifest_path}")
        if hub_manifest_out:
            print(f"  hub manifest: {hub_manifest_out}")
    return 0


def self_test() -> int:
    assert canonical_model_id(None, "nano") == ("bitos-seed-nano", "nano")
    assert canonical_model_id("bitos-seed-instruct", None) == (
        "bitos-seed-instruct",
        None,
    )
    assert global_model_id("bitos-seed-nano") == "bitoslabs/bitos-seed-nano"
    for bad in ("seed", "bitos-seed-Nano", "bitos-seed-", "bitos-seed-10m q4"):
        try:
            canonical_model_id(bad, None)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected invalid model id to be rejected: {bad}")

    nano_cfg = {
        "vocab_size": 32000,
        "d_model": 256,
        "n_layers": 6,
        "n_heads": 8,
        "n_kv_heads": 4,
        "max_seq_len": 512,
        "tie_embeddings": True,
    }
    assert validate_model_dims(nano_cfg) == []
    assert estimate_param_count(nano_cfg) == 12_913_920
    assert swiglu_hidden_dim(256) == 768

    with tempfile.TemporaryDirectory(prefix="bitos-seed-checkpoint-selftest-") as tmp:
        tmp_dir = Path(tmp)
        # Synthetic safetensors header with embedded config + training metadata.
        header = {
            "__metadata__": {
                MODEL_CONFIG_KEY: json.dumps(nano_cfg),
                "stage": "Sft",
                "max_steps": "300",
                "lr": "0.0005",
                "warmup_steps": "20",
            }
        }
        header_bytes = json.dumps(header).encode("utf-8")
        sf_path = tmp_dir / "weights.safetensors"
        sf_path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes)
        meta, format_tag = load_weights_metadata(sf_path)
        assert format_tag is None
        assert parse_embedded_model_config(meta, sf_path) == nano_cfg
        cfg, source = load_model_config(tmp_dir, sf_path, meta, None, "nano")
        assert cfg["d_model"] == 256 and source.startswith("weights:")
        assert quantization_for_artifact(sf_path, format_tag, None) is None
        training = extract_training_metadata(meta, "base.safetensors")
        assert training["stage"] == "Sft"
        assert training["max_steps"] == 300
        assert training["lr"] == 0.0005
        assert training["base_model"] == "base.safetensors"
        tags = default_tags("nano", training, None, ["en", "lo", "th"])
        assert tags == ["bitos-seed", "nano", "sft", "en", "lo", "th"]

        # Synthetic .btq header derives quantization while the model ID is unchanged.
        btq_meta = json.dumps(
            {
                MODEL_CONFIG_KEY: json.dumps(nano_cfg),
                "stage": "Sft",
            }
        ).encode("utf-8")
        btq_path = tmp_dir / "model-q4.btq"
        btq_path.write_bytes(
            BTQ_MAGIC
            + struct.pack("<I", 3)
            + bytes([2])
            + struct.pack("<I", 1)
            + struct.pack("<I", len(btq_meta))
            + btq_meta
        )
        btq_meta_parsed, btq_tag = load_weights_metadata(btq_path)
        assert btq_tag == 2
        assert parse_embedded_model_config(btq_meta_parsed, btq_path) == nano_cfg
        assert quantization_for_artifact(btq_path, btq_tag, None) == "q4_0"
        assert "q4_0" in default_tags(None, training, "q4_0", ["en"])
        try:
            quantization_for_artifact(btq_path, btq_tag, "q8_0")
        except ValueError:
            pass
        else:
            raise AssertionError("expected quantization/tag mismatch to be rejected")
        try:
            quantization_for_artifact(sf_path, None, "q4_0")
        except ValueError:
            pass
        else:
            raise AssertionError("expected dense safetensors quantization label rejection")

        # Synthetic dataset package verification + tamper detection.
        dataset_dir = tmp_dir / "dataset"
        (dataset_dir / "train").mkdir(parents=True)
        (dataset_dir / "evaluation").mkdir(parents=True)
        pretrain = dataset_dir / "train" / "pretrain.txt"
        pretrain.write_text("seed corpus\n", encoding="utf-8")
        sft = dataset_dir / "train" / "sft_train.jsonl"
        sft.write_text("{}\n", encoding="utf-8")
        eval_file = dataset_dir / "evaluation" / "seed_eval.jsonl"
        eval_file.write_text("{}\n", encoding="utf-8")
        manifest_obj = {
            "name": "BitOS Seed Dataset",
            "version": "0.1.0",
            "package": "bitos-seed-v0.1",
            "languages": {"en": 1, "lo": 1, "th": 1},
            "license": "CC0-1.0 (synthetic starter examples)",
            "totals": {"sft_records": 1, "pretrain_lines": 1, "evaluation_records": 1},
            "training_files": {
                "pretrain": {
                    "path": "train/pretrain.txt",
                    "bytes": pretrain.stat().st_size,
                    "sha256": sha256_file(pretrain),
                    "lines": 1,
                },
                "sft_train": {
                    "path": "train/sft_train.jsonl",
                    "bytes": sft.stat().st_size,
                    "sha256": sha256_file(sft),
                    "records": 1,
                },
                "evaluation_holdout": {
                    "path": "evaluation/seed_eval.jsonl",
                    "bytes": eval_file.stat().st_size,
                    "sha256": sha256_file(eval_file),
                    "records": 1,
                    "train_on": False,
                },
            },
        }
        (dataset_dir / "manifest.json").write_text(
            json.dumps(manifest_obj), encoding="utf-8"
        )
        dataset = verify_dataset_package(dataset_dir)
        assert dataset["verified"] is True
        assert dataset["languages"] == ["en", "lo", "th"]
        assert dataset["files"][0]["verified"] is True
        pretrain.write_text("tampered\n", encoding="utf-8")
        try:
            verify_dataset_package(dataset_dir)
        except ValueError:
            pass
        else:
            raise AssertionError("expected tampered dataset file to be rejected")
        pretrain.write_text("seed corpus\n", encoding="utf-8")

        # Evaluation summary parsing + publish gate enforcement.
        eval_payload = {
            "model_id": "bitos-seed-nano",
            "suite_report": {"model_id": "bitos-seed-nano", "suite": "ppl", "overall_accuracy": 0.0},
            "gate_report": {
                "passed": True,
                "policy": {"min_samples": 1, "max_mean_nll": 9.7},
                "violations": [],
                "held_out": {
                    "dataset": "seed_eval.jsonl",
                    "total_samples": 12,
                    "evaluated_reference_tokens": 580,
                    "truncated_samples": 0,
                    "mean_nll": 9.6111,
                    "perplexity": 14929.46,
                    "samples": [],
                    "by_language": {},
                    "by_domain": {},
                },
            },
        }
        summary = summarize_eval_payload(eval_payload)
        assert summary["gate"]["passed"] is True
        assert summary["gate"]["held_out"]["mean_nll"] == 9.6111
        assert summary["suite_summary"]["suite"] == "ppl"
        eval_failed = summarize_eval_payload(
            {
                "model_id": "bitos-seed-nano",
                "gate_report": {
                    "passed": False,
                    "violations": ["too high"],
                    "held_out": {"total_samples": 12},
                },
            }
        )
        assert eval_failed["gate"]["violations"] == ["too high"]
        validate_gate_policy(12, 9.7, 15000.0)
        for bad_policy in ((0, None, None), (1, -1.0, None), (1, None, 0.5)):
            try:
                validate_gate_policy(*bad_policy)
            except ValueError:
                pass
            else:
                raise AssertionError(f"expected invalid gate policy: {bad_policy}")

        # Assemble manifest + publish plan; ensure nsec never enters command/manifest.
        tokenizer_path = tmp_dir / "tokenizer.json"
        tokenizer_path.write_text('{"vocab":{}}\n', encoding="utf-8")
        weights_record = file_record(sf_path, "weights")
        tokenizer_record = file_record(tokenizer_path, "tokenizer")
        output_path = tmp_dir / "checkpoint.manifest.json"
        hub_out = tmp_dir / "checkpoint.hub.json"
        publish_cmd = build_hub_publish_command(
            "/tmp/bitos-ai",
            "wss://relay.example",
            "http://127.0.0.1:9095",
            {
                "id": global_model_id("bitos-seed-nano"),
                "version": "0.1.0",
                "license": "Apache-2.0",
                "provenance": "test provenance",
                "languages": ["en", "lo", "th"],
                "tags": ["bitos-seed", "nano", "sft"],
            },
            [
                ("weights", str(sf_path)),
                ("tokenizer", str(tokenizer_path)),
                ("manifest", str(output_path)),
            ],
            hub_out,
        )
        assert "--nsec" not in publish_cmd
        assert "bitoslabs/bitos-seed-nano" in publish_cmd
        assert "--kind" in publish_cmd and "model" in publish_cmd
        assert publish_cmd.count("--file") == 3
        manifest = assemble_manifest(
            root=tmp_dir,
            model_id="bitos-seed-nano",
            tier="nano",
            display_name="BitOS Seed Nano",
            version="0.1.0",
            license_id="Apache-2.0",
            dataset_license=dataset["license"],
            provenance="test provenance",
            tags=tags,
            languages=["en", "lo", "th"],
            quantization=None,
            weights_record=weights_record,
            tokenizer_record=tokenizer_record,
            model_config=cfg,
            config_source=source,
            parameter_count=estimate_param_count(cfg),
            training=training,
            dataset=dataset,
            evaluation=summary,
            publish_command=publish_cmd,
            hub_manifest_out=hub_out,
            register_command=None,
            registration=None,
            manifest_path=output_path,
            dry_run=True,
        )
        assert manifest["schema"] == MANIFEST_SCHEMA
        assert manifest["model_id"] == "bitos-seed-nano"
        assert manifest["global_id"] == "bitoslabs/bitos-seed-nano"
        assert manifest["parameter_count"] == 12_913_920
        assert manifest["artifacts"]["weights"]["sha256"] == weights_record["sha256"]
        assert manifest["distribution"]["hub_publish"]["nsec_env"] == "BITOS_AI_NOSTR_NSEC"
        assert manifest["distribution"]["hub_publish"]["id"] == "bitoslabs/bitos-seed-nano"
        serialized = json.dumps(manifest, ensure_ascii=False)
        assert "nsec1" not in serialized
        assert "secret-test-nsec" not in serialized
        ensure_publish_allowed(manifest, False)
        verify_manifest_consistency(manifest)
        try:
            verify_manifest_consistency(
                {
                    **manifest,
                    "distribution": {
                        "hub_publish": {
                            **manifest["distribution"]["hub_publish"],
                            "id": "bitoslabs/wrong",
                        }
                    },
                }
            )
        except ValueError:
            pass
        else:
            raise AssertionError("expected inconsistent manifest to be rejected")
        try:
            ensure_publish_allowed(
                {**manifest, "evaluation": {**summary, "gate": {"passed": False}}}, False
            )
        except ValueError:
            pass
        else:
            raise AssertionError("expected failed gate to block publish")
        try:
            ensure_publish_allowed({**manifest, "evaluation": None}, False)
        except ValueError:
            pass
        else:
            raise AssertionError("expected missing gate to block publish")

    print("seed_checkpoint self-test OK")
    return 0


def add_root_binary_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Repository root (default: script parent repo)",
    )
    parser.add_argument(
        "--binary",
        default=None,
        help="Path to bitos-ai binary (default: <root>/target/release/bitos-ai)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    manifest = subparsers.add_parser(
        "manifest", help="Verify artifacts, run the held-out gate, and write a provenance manifest"
    )
    manifest.add_argument("--weights", required=True, help="Checkpoint .safetensors or .btq path")
    manifest.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    manifest.add_argument("--model-id", default=None, help="Canonical ID (bitos-seed-<tier>[-variant])")
    manifest.add_argument("--tier", choices=sorted(TIER_INFO), default=None)
    manifest.add_argument("--version", default="0.1.0")
    manifest.add_argument("--license", default=DEFAULT_LICENSE)
    manifest.add_argument("--display-name", default=None)
    manifest.add_argument("--provenance", default=None)
    manifest.add_argument("--base-model", default=None, help="Resumed/base checkpoint for provenance")
    manifest.add_argument("--config", default=None, help="Optional model config TOML")
    manifest.add_argument(
        "--quantization",
        default=None,
        help="Quantization label (none|q8_0|q4_0|q4_k); derived from .btq when omitted",
    )
    manifest.add_argument("--tag", action="append", default=None, help="Add a tag (repeatable)")
    manifest.add_argument("--languages", default=None, help="Comma-separated language codes")
    manifest.add_argument("--dataset", default=DEFAULT_DATASET)
    manifest.add_argument("--skip-dataset", action="store_true")
    manifest.add_argument("--gate-dataset", default=None)
    manifest.add_argument("--suite", default="ppl")
    manifest.add_argument("--gate-min-records", type=int, default=1)
    manifest.add_argument("--gate-max-loss", type=float, default=None)
    manifest.add_argument("--gate-max-ppl", type=float, default=None)
    manifest.add_argument("--skip-eval", action="store_true")
    manifest.add_argument("--allow-gate-failure", action="store_true")
    manifest.add_argument("--register", action="store_true")
    manifest.add_argument("--force", action="store_true")
    manifest.add_argument("--output", default=None)
    manifest.add_argument("--eval-output", default=None)
    manifest.add_argument("--hub-manifest-out", default=None)
    manifest.add_argument("--relays", default="")
    manifest.add_argument("--blossom", default="")
    manifest.add_argument("--dry-run", action="store_true")
    manifest.add_argument("--json", action="store_true")
    add_root_binary_args(manifest)
    manifest.set_defaults(func=run_manifest)

    publish = subparsers.add_parser(
        "publish", help="Verify a checkpoint manifest and publish it via Blossom/Nostr"
    )
    publish.add_argument("--manifest", required=True)
    publish.add_argument("--relays", default="")
    publish.add_argument("--blossom", default="")
    publish.add_argument("--nsec", default=None, help="NIP-19 nsec (prefer env; never printed)")
    publish.add_argument("--hub-manifest-out", default=None)
    publish.add_argument("--allow-failed-gate", action="store_true")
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
