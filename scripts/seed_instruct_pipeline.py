#!/usr/bin/env python3
"""BitOS Seed instruct SFT pipeline (MODEL_FAMILY_PLAN Phase 3).

Builds `bitos-seed-instruct` from a base checkpoint using the two-stage recipe:

  1. Base SFT on `train/sft_train.jsonl` (all BitOS Seed domains).
  2. Focused identity SFT on `sft/general_instruct.jsonl` (`--skip-identity` to omit).

The pipeline verifies the base checkpoint/dataset/tokenizer hashes, runs the
held-out assistant gate on the final checkpoint, and writes a provenance
manifest compatible with `scripts/seed_checkpoint.py publish`.

The script is stdlib-only (Python 3.9 compatible) and supports `--dry-run` and
`--self-test` for offline verification.

Examples:
  python3 scripts/seed_instruct_pipeline.py --self-test
  python3 scripts/seed_instruct_pipeline.py run \\
      --base-model data/checkpoints/bitos-seed-base.safetensors --tier base \\
      --model-id bitos-seed-instruct --version 0.1.0 \\
      --sft-max-steps 314 --identity-max-steps 300 \\
      --gate-min-records 12 \\
      --work-dir data/seed_instruct/bitos-seed-instruct
  python3 scripts/seed_checkpoint.py publish \\
      --manifest data/seed_instruct/bitos-seed-instruct/manifest.json \\
      --relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from seed_checkpoint import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_LICENSE,
    DEFAULT_TOKENIZER,
    HUB_NAMESPACE,
    TIER_INFO,
    assemble_manifest,
    binary_path,
    build_eval_command,
    build_hub_publish_command,
    build_import_command,
    canonical_model_id,
    default_provenance,
    extract_training_metadata,
    file_record,
    format_command,
    load_model_config,
    load_weights_metadata,
    resolve_path,
    run_held_out_gate,
    utc_now,
    validate_gate_policy,
    verify_dataset_package,
)
from seed_tier_pipeline import estimate_param_count, swiglu_hidden_dim  # noqa: E402

PIPELINE_SCHEMA = "bitos-ai.seed-instruct-pipeline.v1"
DEFAULT_MODEL_ID = "bitos-seed-instruct"
DEFAULT_WORK_ROOT = "data/seed_instruct"


def resolve_config(
    root: Path, tier: str, explicit: Optional[str]
) -> Tuple[Optional[Path], bool]:
    """Return `(config_path_or_None, pass_preset)`."""
    if explicit:
        path = resolve_path(root, explicit)
        if not path.is_file():
            raise FileNotFoundError(f"model config not found: {path}")
        return path, False
    rel = TIER_INFO[tier]["config"]
    if rel is None:
        return None, True
    path = root / rel
    if not path.is_file():
        raise FileNotFoundError(f"tier config not found: {path}")
    return path, False


def inspect_chat_file(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"SFT dataset not found: {path}")
    records = 0
    languages: List[str] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        trimmed = line.strip()
        if not trimmed:
            continue
        try:
            record = json.loads(trimmed)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        messages = record.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"{path}:{line_no}: missing messages array")
        if not any(
            isinstance(message, dict) and message.get("role") == "assistant"
            for message in messages
        ):
            raise ValueError(f"{path}:{line_no}: no assistant message")
        records += 1
        metadata = record.get("metadata")
        if isinstance(metadata, dict):
            language = metadata.get("language")
            if isinstance(language, str) and language and language not in languages:
                languages.append(language)
    if records == 0:
        raise ValueError(f"SFT dataset is empty: {path}")
    if not languages:
        languages = ["en", "th", "lo"]
    return {"records": records, "languages": sorted(languages)}


def build_sft_stage_command(
    *,
    binary: str,
    config_path: Optional[Path],
    pass_preset: bool,
    tier: str,
    resume: Path,
    data_path: Path,
    tokenizer: Path,
    output: Path,
    max_steps: int,
    lr: float,
    min_lr: float,
    warmup_steps: int,
) -> List[str]:
    command: List[str] = [binary]
    if config_path is not None:
        command.extend(["--config", str(config_path)])
    command.extend(
        [
            "train",
            "--stage",
            "sft",
            "--resume",
            str(resume),
            "--data",
            str(data_path),
            "--tokenizer",
            str(tokenizer),
            "--output",
            str(output),
            "--max-steps",
            str(max_steps),
            "--lr",
            f"{lr:g}",
            "--min-lr",
            f"{min_lr:g}",
            "--warmup-steps",
            str(warmup_steps),
            "--eval-every-steps",
            "0",
        ]
    )
    if pass_preset:
        command.extend(["--preset", tier])
    return command


def validate_stage_params(
    max_steps: int,
    lr: float,
    min_lr: Optional[float],
    warmup_steps: int,
    label: str,
) -> Tuple[float, float]:
    if max_steps <= 0:
        raise ValueError(f"--{label}-max-steps must be > 0")
    if not (lr > 0.0 and lr != float("inf")):
        raise ValueError(f"--{label}-lr must be finite and > 0")
    resolved_min = lr * 0.1 if min_lr is None else min_lr
    if not (resolved_min >= 0.0 and resolved_min <= lr):
        raise ValueError(f"--{label}-min-lr must be in [0, lr]")
    if warmup_steps < 0:
        raise ValueError(f"--{label}-warmup-steps must be >= 0")
    return lr, resolved_min


def build_instruct_tags(
    tier: Optional[str],
    training: Dict[str, Any],
    languages: Sequence[str],
    extra_tags: Sequence[str],
) -> List[str]:
    tags = ["bitos-seed", "instruct"]
    if tier and tier not in tags:
        tags.append(tier)
    stage = training.get("stage")
    if isinstance(stage, str) and stage.strip():
        stage_tag = stage.strip().lower()
        if stage_tag not in tags:
            tags.append(stage_tag)
    for language in languages:
        if language not in tags:
            tags.append(language)
    for extra in extra_tags:
        if extra not in tags:
            tags.append(extra)
    return tags


def build_instruct_provenance(
    *,
    explicit: Optional[str],
    model_id: str,
    version: str,
    dataset: Optional[Dict[str, Any]],
    base_training: Dict[str, Any],
    base_record: Dict[str, Any],
    sft_steps: int,
    identity_steps: Optional[int],
) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    base = default_provenance(
        model_id,
        version,
        dataset,
        base_training,
        str(base_record.get("filename", "base model")),
    )
    stages = f"base_sft={sft_steps}"
    if identity_steps is not None:
        stages += f",identity_sft={identity_steps}"
    return f"{base}; instruct stages: {stages}"


def run_captured(command: Sequence[str], log_path: Path) -> subprocess.CompletedProcess:
    print(f"+ {format_command(command)}", file=sys.stderr, flush=True)
    completed = subprocess.run(
        list(command), check=False, text=True, capture_output=True
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    body = completed.stdout
    if completed.stderr:
        body += ("\n--- stderr ---\n" if body else "") + completed.stderr
    log_path.write_text(body, encoding="utf-8")
    if completed.returncode != 0:
        tail = (completed.stderr or completed.stdout or "").strip()
        if len(tail) > 1200:
            tail = tail[-1200:]
        raise RuntimeError(
            f"command failed with exit code {completed.returncode}: "
            f"{format_command(command)}\n{tail}\n(log: {log_path})"
        )
    return completed


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def run_pipeline(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    dry_run = args.dry_run
    binary = binary_path(root, args.binary)
    base_model = resolve_path(root, args.base_model)
    tokenizer = resolve_path(root, args.tokenizer)
    dataset_dir = resolve_path(root, args.dataset)
    gate_dataset = (
        resolve_path(root, args.gate_dataset)
        if args.gate_dataset
        else dataset_dir / "evaluation" / "seed_eval.jsonl"
    )
    model_id, tier = canonical_model_id(args.model_id, args.tier)
    if not base_model.is_file():
        raise FileNotFoundError(f"base model not found: {base_model}")
    if base_model.suffix.lower() != ".safetensors":
        raise ValueError("--base-model must be a .safetensors checkpoint")
    if not tokenizer.is_file():
        raise FileNotFoundError(f"tokenizer not found: {tokenizer}")
    if args.version.strip() == "":
        raise ValueError("--version must not be empty")
    if args.license.strip() == "":
        raise ValueError("--license must not be empty")
    validate_gate_policy(args.gate_min_records, args.gate_max_loss, args.gate_max_ppl)

    sft_lr, sft_min_lr = validate_stage_params(
        args.sft_max_steps,
        args.sft_lr,
        args.sft_min_lr,
        args.sft_warmup_steps,
        "sft",
    )
    identity_lr = identity_min_lr = 0.0
    if not args.skip_identity:
        identity_lr, identity_min_lr = validate_stage_params(
            args.identity_max_steps,
            args.identity_lr,
            args.identity_min_lr,
            args.identity_warmup_steps,
            "identity",
        )

    config_path, pass_preset = resolve_config(root, args.tier, args.config)
    base_metadata, _ = load_weights_metadata(base_model)
    model_config, config_source = load_model_config(
        root,
        base_model,
        base_metadata,
        str(config_path) if config_path is not None else None,
        args.tier,
    )
    parameter_count = estimate_param_count(model_config)
    dataset = verify_dataset_package(dataset_dir) if not args.skip_dataset else None
    dataset_license = dataset.get("license") if dataset else None
    languages = (
        [item.strip() for item in args.languages.split(",") if item.strip()]
        if args.languages
        else (list(dataset["languages"]) if dataset and dataset["languages"] else ["en", "th", "lo"])
    )
    if not languages:
        raise ValueError("languages must not be empty")

    sft_data = (
        resolve_path(root, args.sft_data)
        if args.sft_data
        else dataset_dir / "train" / "sft_train.jsonl"
    )
    identity_data = (
        resolve_path(root, args.identity_data)
        if args.identity_data
        else dataset_dir / "sft" / "general_instruct.jsonl"
    )
    sft_info = inspect_chat_file(sft_data)
    identity_info = None if args.skip_identity else inspect_chat_file(identity_data)

    work_dir = (
        resolve_path(root, args.work_dir)
        if args.work_dir
        else root / DEFAULT_WORK_ROOT / model_id
    )
    final_path = (
        resolve_path(root, args.output)
        if args.output
        else work_dir / "instruct.safetensors"
    )
    stage1_out = final_path if args.skip_identity else work_dir / "stage1.safetensors"
    stage1_log = work_dir / "sft-stage.log"
    identity_log = work_dir / "identity-stage.log"
    eval_path = work_dir / "eval.json"
    manifest_path = work_dir / "manifest.json"
    hub_manifest_out = work_dir / "hub-manifest.json"
    report_path = (
        resolve_path(root, args.report) if args.report else work_dir / "report.json"
    )

    stage1_command = build_sft_stage_command(
        binary=binary,
        config_path=config_path,
        pass_preset=pass_preset,
        tier=args.tier,
        resume=base_model,
        data_path=sft_data,
        tokenizer=tokenizer,
        output=stage1_out,
        max_steps=args.sft_max_steps,
        lr=sft_lr,
        min_lr=sft_min_lr,
        warmup_steps=args.sft_warmup_steps,
    )
    identity_command = (
        None
        if args.skip_identity
        else build_sft_stage_command(
            binary=binary,
            config_path=config_path,
            pass_preset=pass_preset,
            tier=args.tier,
            resume=stage1_out,
            data_path=identity_data,
            tokenizer=tokenizer,
            output=final_path,
            max_steps=args.identity_max_steps,
            lr=identity_lr,
            min_lr=identity_min_lr,
            warmup_steps=args.identity_warmup_steps,
        )
    )
    eval_command = (
        None
        if args.skip_eval
        else build_eval_command(
            binary,
            final_path,
            tokenizer,
            gate_dataset,
            eval_path,
            args.suite,
            args.gate_min_records,
            args.gate_max_loss,
            args.gate_max_ppl,
        )
    )

    base_record = file_record(base_model, "base_model")
    tokenizer_record = file_record(tokenizer, "tokenizer")
    base_training = extract_training_metadata(base_metadata, str(base_record["filename"]))
    provenance = build_instruct_provenance(
        explicit=args.provenance,
        model_id=model_id,
        version=args.version,
        dataset=dataset,
        base_training=base_training,
        base_record=base_record,
        sft_steps=args.sft_max_steps,
        identity_steps=None if args.skip_identity else args.identity_max_steps,
    )
    tags = build_instruct_tags(tier, base_training, languages, args.tag or [])
    display_name = args.display_name or (
        "BitOS Seed Instruct" if model_id == DEFAULT_MODEL_ID else model_id
    )
    register_command = (
        build_import_command(
            binary,
            final_path,
            tokenizer,
            model_id,
            args.version,
            args.license,
            provenance,
            None,
            tags,
            args.force,
        )
        if args.register
        else None
    )
    publish_command = build_hub_publish_command(
        binary,
        args.relays or "<RELAYS>",
        args.blossom or "<BLOSSOM>",
        {
            "id": f"{HUB_NAMESPACE}/{model_id}",
            "version": args.version,
            "license": args.license,
            "provenance": provenance,
            "languages": languages,
            "tags": tags,
        },
        [
            ("weights", str(final_path)),
            ("tokenizer", str(tokenizer)),
            ("manifest", str(manifest_path)),
        ],
        hub_manifest_out,
    )

    stages: List[Dict[str, Any]] = [
        {
            "name": "base_sft",
            "data": {
                **file_record(sft_data, "sft_data"),
                "records": sft_info["records"],
                "languages": sft_info["languages"],
            },
            "command": stage1_command,
            "log": str(stage1_log),
            "output": str(stage1_out),
            "max_steps": args.sft_max_steps,
            "lr": sft_lr,
            "min_lr": sft_min_lr,
            "warmup_steps": args.sft_warmup_steps,
            "status": "planned",
        }
    ]
    if identity_command is not None:
        assert identity_info is not None
        stages.append(
            {
                "name": "identity_sft",
                "data": {
                    **file_record(identity_data, "identity_data"),
                    "records": identity_info["records"],
                    "languages": identity_info["languages"],
                },
                "command": identity_command,
                "log": str(identity_log),
                "output": str(final_path),
                "max_steps": args.identity_max_steps,
                "lr": identity_lr,
                "min_lr": identity_min_lr,
                "warmup_steps": args.identity_warmup_steps,
                "status": "planned",
            }
        )

    evaluation: Dict[str, Any]
    gate_failed = False
    registration: Optional[Dict[str, Any]] = None
    if dry_run:
        if args.skip_eval:
            evaluation = {
                "skipped": True,
                "gate": {"passed": False, "violations": ["evaluation gate skipped"]},
            }
        else:
            evaluation = {
                "planned": True,
                "command": eval_command,
                "command_text": format_command(eval_command),
                "gate_dataset": file_record(gate_dataset, "evaluation_dataset"),
                "gate": {"passed": False, "violations": ["dry-run: gate not executed"]},
            }
        report = {
            "schema": PIPELINE_SCHEMA,
            "generated_at": utc_now(),
            "dry_run": True,
            "host": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "python": platform.python_version(),
            },
            "binary": binary,
            "model_id": model_id,
            "global_id": f"{HUB_NAMESPACE}/{model_id}",
            "display_name": display_name,
            "tier": tier,
            "version": args.version,
            "license": args.license,
            "provenance": provenance,
            "tags": tags,
            "languages": languages,
            "base_model": base_record,
            "model_config": model_config,
            "parameter_count": parameter_count,
            "config_source": config_source,
            "tokenizer": tokenizer_record,
            "dataset": {
                "manifest": dataset["manifest"] if dataset else None,
                "name": dataset["name"] if dataset else None,
                "version": dataset["version"] if dataset else None,
                "license": dataset_license,
                "verified": bool(dataset and dataset.get("verified")),
            },
            "stages": stages,
            "commands": {
                "eval": eval_command,
                "register": register_command,
                "publish": publish_command,
            },
            "evaluation": evaluation,
            "artifacts": {
                "weights": file_record(final_path, "weights"),
                "manifest": {"path": str(manifest_path), "planned": True},
            },
            "work_dir": str(work_dir),
            "report_path": str(report_path),
            "nsec_never_recorded": True,
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    work_dir.mkdir(parents=True, exist_ok=True)
    actions: List[str] = []
    for stage in stages:
        stage_output = Path(stage["output"])
        stage_log = Path(stage["log"])
        if args.skip_train:
            if not stage_output.is_file():
                raise FileNotFoundError(
                    f"--skip-train requested but stage output missing: {stage_output}"
                )
        else:
            run_captured(stage["command"], stage_log)
            if not stage_output.is_file():
                raise RuntimeError(
                    f"stage `{stage['name']}` did not create output: {stage_output}"
                )
            actions.append(format_command(stage["command"]))
        stage["status"] = "ok"
        stage["output_record"] = file_record(stage_output, "weights")

    final_meta, _ = load_weights_metadata(final_path)
    final_config, _ = load_model_config(
        root,
        final_path,
        final_meta,
        str(config_path) if config_path is not None else None,
        args.tier,
    )
    if final_config != model_config:
        raise RuntimeError(f"{final_path}: embedded model config differs from base")
    final_training = extract_training_metadata(final_meta, str(base_record["filename"]))

    if args.skip_eval:
        evaluation = {
            "skipped": True,
            "gate": {"passed": False, "violations": ["evaluation gate skipped"]},
        }
    else:
        assert eval_command is not None
        eval_path.parent.mkdir(parents=True, exist_ok=True)
        summary, result = run_held_out_gate(eval_command, eval_path)
        summary["report"] = file_record(eval_path, "evaluation_report")
        summary["gate_dataset"] = file_record(gate_dataset, "evaluation_dataset")
        summary["command"] = eval_command
        summary["command_text"] = format_command(eval_command)
        summary["exit_code"] = result.returncode
        evaluation = summary
        if summary["gate"]["passed"] is not True:
            gate_failed = True

    if args.register:
        assert register_command is not None
        result = run_captured(register_command, work_dir / "register.log")
        try:
            registration = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"model import returned invalid JSON: {result.stdout.strip()}"
            ) from exc

    weights_record = file_record(final_path, "weights")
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
        quantization=None,
        weights_record=weights_record,
        tokenizer_record=tokenizer_record,
        model_config=model_config,
        config_source=config_source,
        parameter_count=parameter_count,
        training=final_training,
        dataset=dataset,
        evaluation=evaluation,
        publish_command=publish_command,
        hub_manifest_out=hub_manifest_out,
        register_command=register_command,
        registration=registration,
        manifest_path=manifest_path,
        dry_run=dry_run,
    )
    manifest["instruct_training"] = {
        "base_model": base_record,
        "skip_identity": args.skip_identity,
        "stages": [
            {
                "name": stage["name"],
                "data": stage["data"],
                "command": stage["command"],
                "output": stage["output_record"],
                "max_steps": stage["max_steps"],
                "lr": stage["lr"],
                "min_lr": stage["min_lr"],
                "warmup_steps": stage["warmup_steps"],
            }
            for stage in stages
        ],
    }
    write_json(manifest_path, manifest)

    report = {
        "schema": PIPELINE_SCHEMA,
        "generated_at": utc_now(),
        "dry_run": False,
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "binary": binary,
        "model_id": model_id,
        "global_id": f"{HUB_NAMESPACE}/{model_id}",
        "display_name": display_name,
        "tier": tier,
        "version": args.version,
        "license": args.license,
        "provenance": provenance,
        "tags": tags,
        "languages": languages,
        "base_model": base_record,
        "model_config": model_config,
        "parameter_count": parameter_count,
        "config_source": config_source,
        "tokenizer": tokenizer_record,
        "dataset": {
            "manifest": dataset["manifest"] if dataset else None,
            "name": dataset["name"] if dataset else None,
            "version": dataset["version"] if dataset else None,
            "license": dataset_license,
            "verified": bool(dataset and dataset.get("verified")),
        },
        "stages": stages,
        "commands": {
            "eval": eval_command,
            "register": register_command,
            "publish": publish_command,
        },
        "evaluation": evaluation,
        "artifacts": {
            "weights": weights_record,
            "manifest": file_record(manifest_path, "manifest"),
        },
        "registration": registration,
        "actions": actions,
        "work_dir": str(work_dir),
        "report_path": str(report_path),
        "summary": {
            "stages": len(stages),
            "gate_passed": isinstance(evaluation.get("gate"), dict)
            and evaluation["gate"].get("passed") is True,
            "status": "gate_failed" if gate_failed else "ok",
        },
        "nsec_never_recorded": True,
    }
    report["artifacts"]["manifest"]["schema"] = manifest["schema"]
    report["artifacts"]["manifest"]["model_id"] = manifest["model_id"]
    report["artifacts"]["manifest"]["global_id"] = manifest["global_id"]
    write_json(report_path, report)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"Wrote instruct pipeline report: {report_path}")
        print(f"  model: {model_id} v{args.version} ({HUB_NAMESPACE}/{model_id})")
        print(f"  stages: {', '.join(stage['name'] for stage in stages)}")
        print(f"  weights: {weights_record['path']} ({weights_record['bytes']} bytes)")
        print(f"  manifest: {manifest_path}")
        gate = evaluation.get("gate", {}) if isinstance(evaluation, dict) else {}
        held = gate.get("held_out", {}) if isinstance(gate, dict) else {}
        if held:
            print(
                f"  held-out gate: {'passed' if gate.get('passed') else 'failed'} "
                f"(nll={held.get('mean_nll'):.4f}, ppl={held.get('perplexity'):.2f})"
            )
        elif evaluation.get("skipped"):
            print("  held-out gate: skipped")
    if gate_failed and not args.allow_gate_failure:
        print(
            "error: instruct checkpoint failed the held-out evaluation gate",
            file=sys.stderr,
        )
        return 1
    return 0


def self_test() -> int:
    nano_cfg, nano_preset = resolve_config(ROOT, "nano", None)
    assert nano_cfg is None and nano_preset is True
    mini_cfg, mini_preset = resolve_config(ROOT, "mini", None)
    assert mini_cfg is not None and mini_cfg.name == "bitos-seed-mini.toml"
    assert mini_preset is False

    model_id, tier = canonical_model_id(DEFAULT_MODEL_ID, "base")
    assert model_id == "bitos-seed-instruct" and tier == "base"
    tags = build_instruct_tags("nano", {"stage": "Sft"}, ["en", "lo", "th"], ["extra"])
    assert tags[:2] == ["bitos-seed", "instruct"]
    assert "nano" in tags and "sft" in tags and "extra" in tags and "th" in tags

    cmd = build_sft_stage_command(
        binary="/tmp/bitos-ai",
        config_path=None,
        pass_preset=True,
        tier="nano",
        resume=Path("/tmp/base.safetensors"),
        data_path=Path("/tmp/sft.jsonl"),
        tokenizer=Path("/tmp/tokenizer.json"),
        output=Path("/tmp/stage.safetensors"),
        max_steps=5,
        lr=1e-4,
        min_lr=1e-5,
        warmup_steps=2,
    )
    assert cmd[1:3] == ["train", "--stage"] and "sft" in cmd
    assert "--resume" in cmd and "--output" in cmd and "--preset" in cmd
    assert cmd[cmd.index("--eval-every-steps") + 1] == "0"
    mini_cmd = build_sft_stage_command(
        binary="/tmp/bitos-ai",
        config_path=Path("/tmp/configs/bitos-seed-mini.toml"),
        pass_preset=False,
        tier="mini",
        resume=Path("/tmp/base.safetensors"),
        data_path=Path("/tmp/sft.jsonl"),
        tokenizer=Path("/tmp/tokenizer.json"),
        output=Path("/tmp/stage.safetensors"),
        max_steps=5,
        lr=1e-4,
        min_lr=1e-5,
        warmup_steps=2,
    )
    assert mini_cmd[1:3] == ["--config", "/tmp/configs/bitos-seed-mini.toml"]
    assert "--preset" not in mini_cmd

    lr, min_lr = validate_stage_params(10, 1e-4, None, 2, "sft")
    assert lr == 1e-4 and abs(min_lr - 1e-5) < 1e-12
    for bad in ((0, 1e-4, None, 0), (1, 0.0, None, 0), (1, 1e-4, 2e-4, 0)):
        try:
            validate_stage_params(*bad, "sft")
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected invalid stage params to be rejected: {bad}")

    import tempfile

    with tempfile.TemporaryDirectory(prefix="bitos-instruct-selftest-") as tmp:
        path = Path(tmp) / "chat.jsonl"
        path.write_text(
            json.dumps(
                {
                    "messages": [
                        {"role": "system", "content": "s"},
                        {"role": "user", "content": "u"},
                        {"role": "assistant", "content": "a"},
                    ],
                    "metadata": {"language": "lo"},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        info = inspect_chat_file(path)
        assert info["records"] == 1 and info["languages"] == ["lo"]
        bad = Path(tmp) / "bad.jsonl"
        bad.write_text('{"messages": [{"role": "user", "content": "u"}]}\n', encoding="utf-8")
        try:
            inspect_chat_file(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("expected missing assistant message to be rejected")

    print("seed_instruct_pipeline self-test OK: model_id=" + DEFAULT_MODEL_ID)
    return 0


def add_root_binary_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--binary", default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser(
        "run", help="Run base + identity SFT, gate, and write a provenance manifest"
    )
    run.add_argument("--base-model", default="data/seed.safetensors")
    run.add_argument("--tier", choices=sorted(TIER_INFO), default="nano")
    run.add_argument("--config", default=None)
    run.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    run.add_argument("--dataset", default=DEFAULT_DATASET)
    run.add_argument("--skip-dataset", action="store_true")
    run.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    run.add_argument("--version", default="0.1.0")
    run.add_argument("--license", default=DEFAULT_LICENSE)
    run.add_argument("--display-name", default=None)
    run.add_argument("--provenance", default=None)
    run.add_argument("--tag", action="append", default=None)
    run.add_argument("--languages", default=None)
    run.add_argument("--sft-data", default=None)
    run.add_argument("--identity-data", default=None)
    run.add_argument("--skip-identity", action="store_true")
    run.add_argument("--sft-max-steps", type=int, default=314)
    run.add_argument("--sft-lr", type=float, default=1e-4)
    run.add_argument("--sft-min-lr", type=float, default=None)
    run.add_argument("--sft-warmup-steps", type=int, default=20)
    run.add_argument("--identity-max-steps", type=int, default=300)
    run.add_argument("--identity-lr", type=float, default=5e-4)
    run.add_argument("--identity-min-lr", type=float, default=None)
    run.add_argument("--identity-warmup-steps", type=int, default=20)
    run.add_argument("--work-dir", default=None)
    run.add_argument("--output", default=None)
    run.add_argument("--skip-train", action="store_true")
    run.add_argument("--gate-dataset", default=None)
    run.add_argument("--suite", default="ppl")
    run.add_argument("--gate-min-records", type=int, default=1)
    run.add_argument("--gate-max-loss", type=float, default=None)
    run.add_argument("--gate-max-ppl", type=float, default=None)
    run.add_argument("--skip-eval", action="store_true")
    run.add_argument("--allow-gate-failure", action="store_true")
    run.add_argument("--register", action="store_true")
    run.add_argument("--force", action="store_true")
    run.add_argument("--relays", default="")
    run.add_argument("--blossom", default="")
    run.add_argument("--report", default=None)
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--json", action="store_true")
    add_root_binary_args(run)
    run.set_defaults(func=run_pipeline)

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
