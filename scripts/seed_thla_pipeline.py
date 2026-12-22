#!/usr/bin/env python3
"""BitOS Seed THLA (Thai + Lao) specialization pipeline (MODEL_FAMILY_PLAN Phase 4).

Curates Thai/Lao SFT and held-out evaluation splits from the canonical audited
dataset, fine-tunes `bitos-seed-thla` from a base checkpoint, runs the held-out
gate on the Thai/Lao evaluation records, and writes a provenance manifest
compatible with `scripts/seed_checkpoint.py publish`.

The script is stdlib-only (Python 3.9 compatible) and supports `--dry-run` and
`--self-test` for offline verification.

Examples:
  python3 scripts/seed_thla_pipeline.py --self-test
  python3 scripts/seed_thla_pipeline.py run \\
      --base-model data/checkpoints/bitos-seed-base.safetensors --tier base \\
      --model-id bitos-seed-thla --version 0.1.0 \\
      --languages lo,th --max-steps 314 --gate-min-records 6 \\
      --work-dir data/seed_thla/bitos-seed-thla
  python3 scripts/seed_checkpoint.py publish \\
      --manifest data/seed_thla/bitos-seed-thla/manifest.json \\
      --relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run
"""

from __future__ import annotations

import argparse
import json
import platform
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
from seed_instruct_pipeline import (  # noqa: E402
    build_sft_stage_command,
    inspect_chat_file,
    resolve_config,
    run_captured,
    write_json,
)
from seed_tier_pipeline import estimate_param_count, swiglu_hidden_dim  # noqa: E402

PIPELINE_SCHEMA = "bitos-ai.seed-thla-pipeline.v1"
DEFAULT_MODEL_ID = "bitos-seed-thla"
DEFAULT_WORK_ROOT = "data/seed_thla"
DEFAULT_LANGUAGES = ("lo", "th")


def parse_languages(raw: Optional[str]) -> List[str]:
    if raw is None or not raw.strip():
        return list(DEFAULT_LANGUAGES)
    languages: List[str] = []
    for part in raw.replace(";", ",").split(","):
        item = part.strip().lower()
        if not item:
            continue
        if item not in languages:
            languages.append(item)
    if not languages:
        raise ValueError("--languages must list at least one language code")
    return languages


def load_chat_records(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"chat JSONL not found: {path}")
    records: List[Dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{line_no}: record is not a JSON object")
        records.append(record)
    return records


def select_language_records(
    records: Sequence[Dict[str, Any]],
    languages: Sequence[str],
    *,
    split: str,
) -> List[Dict[str, Any]]:
    language_set = set(languages)
    selected: List[Dict[str, Any]] = []
    for record in records:
        metadata = record.get("metadata")
        if not isinstance(metadata, dict):
            continue
        language = str(metadata.get("language", "")).strip().lower()
        if language in language_set:
            selected.append(record)
    if not selected:
        raise ValueError(
            f"no {split} records matched languages {', '.join(languages)}"
        )
    return selected


def curate_splits(
    dataset_dir: Path,
    work_dir: Path,
    languages: Sequence[str],
    *,
    force: bool = False,
    write: bool = True,
) -> Dict[str, Any]:
    sft_source = dataset_dir / "train" / "sft_train.jsonl"
    eval_source = dataset_dir / "evaluation" / "seed_eval.jsonl"
    sft_records = select_language_records(
        load_chat_records(sft_source), languages, split="SFT"
    )
    eval_records = select_language_records(
        load_chat_records(eval_source), languages, split="evaluation"
    )
    sft_ids = {str(record.get("id")) for record in sft_records if record.get("id")}
    eval_ids = {str(record.get("id")) for record in eval_records if record.get("id")}
    overlap = sorted(sft_ids & eval_ids)
    if overlap:
        raise ValueError(
            f"filtered evaluation IDs overlap filtered SFT IDs: {', '.join(overlap)}"
        )
    if len(sft_ids) != len(sft_records) or len(eval_ids) != len(eval_records):
        raise ValueError("THLA curated records must all have unique string ids")

    data_dir = work_dir / "data"
    paths = {
        "sft": data_dir / "thla_sft.jsonl",
        "eval": data_dir / "thla_eval.jsonl",
    }
    if write:
        existing = [str(path) for path in paths.values() if path.exists()]
        if existing and not force:
            raise RuntimeError(
                "curated THLA files already exist (use --force to overwrite): "
                + ", ".join(existing)
            )
        data_dir.mkdir(parents=True, exist_ok=True)
        paths["sft"].write_text(
            "".join(
                json.dumps(record, ensure_ascii=False) + "\n" for record in sft_records
            ),
            encoding="utf-8",
        )
        paths["eval"].write_text(
            "".join(
                json.dumps(record, ensure_ascii=False) + "\n" for record in eval_records
            ),
            encoding="utf-8",
        )
        inspect_chat_file(paths["sft"])
        inspect_chat_file(paths["eval"])
    return {
        "languages": list(languages),
        "sft": {
            **file_record(paths["sft"], "curated_sft"),
            "records": len(sft_records),
        },
        "eval": {
            **file_record(paths["eval"], "curated_eval"),
            "records": len(eval_records),
        },
    }


def build_thla_tags(
    tier: Optional[str],
    training: Dict[str, Any],
    languages: Sequence[str],
    extra_tags: Sequence[str],
) -> List[str]:
    tags = ["bitos-seed", "thla", "thai-lao"]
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


def build_thla_provenance(
    *,
    explicit: Optional[str],
    model_id: str,
    version: str,
    dataset: Optional[Dict[str, Any]],
    base_training: Dict[str, Any],
    base_record: Dict[str, Any],
    languages: Sequence[str],
    sft_records: int,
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
    return (
        f"{base}; THLA Thai+Lao specialization SFT on {sft_records} curated "
        f"{'/'.join(languages)} records"
    )


def run_pipeline(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    dry_run = args.dry_run
    binary = binary_path(root, args.binary)
    base_model = resolve_path(root, args.base_model)
    tokenizer = resolve_path(root, args.tokenizer)
    dataset_dir = resolve_path(root, args.dataset)
    model_id, tier = canonical_model_id(args.model_id, args.tier)
    languages = parse_languages(args.languages)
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
    if args.max_steps <= 0:
        raise ValueError("--max-steps must be > 0")
    if not (args.lr > 0.0 and args.lr != float("inf")):
        raise ValueError("--lr must be finite and > 0")
    min_lr = args.lr * 0.1 if args.min_lr is None else args.min_lr
    if not (min_lr >= 0.0 and min_lr <= args.lr):
        raise ValueError("--min-lr must be in [0, lr]")
    if args.warmup_steps < 0:
        raise ValueError("--warmup-steps must be >= 0")
    validate_gate_policy(args.gate_min_records, args.gate_max_loss, args.gate_max_ppl)

    work_dir = (
        resolve_path(root, args.work_dir)
        if args.work_dir
        else root / DEFAULT_WORK_ROOT / model_id
    )
    final_path = (
        resolve_path(root, args.output)
        if args.output
        else work_dir / "thla.safetensors"
    )
    train_log = work_dir / "sft.log"
    eval_path = work_dir / "eval.json"
    manifest_path = work_dir / "manifest.json"
    hub_manifest_out = work_dir / "hub-manifest.json"
    report_path = (
        resolve_path(root, args.report) if args.report else work_dir / "report.json"
    )

    curated = curate_splits(
        dataset_dir,
        work_dir,
        languages,
        force=args.force or args.skip_train,
        write=not dry_run,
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
    base_record = file_record(base_model, "base_model")
    tokenizer_record = file_record(tokenizer, "tokenizer")
    base_training = extract_training_metadata(base_metadata, str(base_record["filename"]))
    provenance = build_thla_provenance(
        explicit=args.provenance,
        model_id=model_id,
        version=args.version,
        dataset=dataset,
        base_training=base_training,
        base_record=base_record,
        languages=languages,
        sft_records=int(curated["sft"]["records"]),
    )
    tags = build_thla_tags(tier, base_training, languages, args.tag or [])
    display_name = args.display_name or (
        "BitOS Seed THLA" if model_id == DEFAULT_MODEL_ID else model_id
    )

    train_command = build_sft_stage_command(
        binary=binary,
        config_path=config_path,
        pass_preset=pass_preset,
        tier=args.tier,
        resume=base_model,
        data_path=Path(curated["sft"]["path"]),
        tokenizer=tokenizer,
        output=final_path,
        max_steps=args.max_steps,
        lr=args.lr,
        min_lr=min_lr,
        warmup_steps=args.warmup_steps,
    )
    eval_command = (
        None
        if args.skip_eval
        else build_eval_command(
            binary,
            final_path,
            tokenizer,
            Path(curated["eval"]["path"]),
            eval_path,
            args.suite,
            args.gate_min_records,
            args.gate_max_loss,
            args.gate_max_ppl,
        )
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

    if dry_run:
        evaluation: Dict[str, Any] = (
            {
                "skipped": True,
                "gate": {"passed": False, "violations": ["evaluation gate skipped"]},
            }
            if args.skip_eval
            else {
                "planned": True,
                "command": eval_command,
                "command_text": format_command(eval_command),
                "gate_dataset": curated["eval"],
                "gate": {"passed": False, "violations": ["dry-run: gate not executed"]},
            }
        )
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
            "languages": languages,
            "provenance": provenance,
            "tags": tags,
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
            "curated": curated,
            "commands": {
                "train": train_command,
                "eval": eval_command,
                "register": register_command,
                "publish": publish_command,
            },
            "training": {
                "stage": "sft",
                "max_steps": args.max_steps,
                "lr": args.lr,
                "min_lr": min_lr,
                "warmup_steps": args.warmup_steps,
                "eval_every_steps": 0,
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
    if args.skip_train:
        if not final_path.is_file():
            raise FileNotFoundError(
                f"--skip-train requested but checkpoint missing: {final_path}"
            )
    else:
        run_captured(train_command, train_log)
        if not final_path.is_file():
            raise RuntimeError(f"training did not create checkpoint: {final_path}")
        actions.append(format_command(train_command))

    final_metadata, _ = load_weights_metadata(final_path)
    final_config, _ = load_model_config(
        root,
        final_path,
        final_metadata,
        str(config_path) if config_path is not None else None,
        args.tier,
    )
    if final_config != model_config:
        raise RuntimeError(f"{final_path}: embedded model config differs from base")
    final_training = extract_training_metadata(
        final_metadata, str(base_record["filename"])
    )

    evaluation: Dict[str, Any]
    gate_failed = False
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
        summary["gate_dataset"] = curated["eval"]
        summary["command"] = eval_command
        summary["command_text"] = format_command(eval_command)
        summary["exit_code"] = result.returncode
        evaluation = summary
        if summary["gate"]["passed"] is not True:
            gate_failed = True

    registration: Optional[Dict[str, Any]] = None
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
    manifest["thla_training"] = {
        "base_model": base_record,
        "languages": languages,
        "curated": curated,
        "command": train_command,
        "output": weights_record,
        "max_steps": args.max_steps,
        "lr": args.lr,
        "min_lr": min_lr,
        "warmup_steps": args.warmup_steps,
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
        "languages": languages,
        "provenance": provenance,
        "tags": tags,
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
        "curated": curated,
        "commands": {
            "train": train_command,
            "eval": eval_command,
            "register": register_command,
            "publish": publish_command,
        },
        "training": {
            "stage": "sft",
            "max_steps": args.max_steps,
            "lr": args.lr,
            "min_lr": min_lr,
            "warmup_steps": args.warmup_steps,
            "eval_every_steps": 0,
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
        print(f"Wrote THLA pipeline report: {report_path}")
        print(f"  model: {model_id} v{args.version} ({HUB_NAMESPACE}/{model_id})")
        print(
            f"  curated: sft={curated['sft']['records']} "
            f"eval={curated['eval']['records']} languages={','.join(languages)}"
        )
        print(f"  weights: {final_path} ({weights_record['bytes']} bytes)")
        print(f"  manifest: {manifest_path}")
        gate = evaluation.get("gate", {}) if isinstance(evaluation, dict) else {}
        held = gate.get("held_out", {}) if isinstance(gate, dict) else {}
        if held:
            print(
                f"  held-out gate: {'passed' if gate.get('passed') else 'failed'} "
                f"(nll={held.get('mean_nll'):.4f}, ppl={held.get('perplexity'):.2f}, "
                f"samples={held.get('total_samples')})"
            )
        elif evaluation.get("skipped"):
            print("  held-out gate: skipped")
    if gate_failed and not args.allow_gate_failure:
        print(
            "error: THLA checkpoint failed the held-out evaluation gate",
            file=sys.stderr,
        )
        return 1
    return 0


def self_test() -> int:
    assert parse_languages(None) == ["lo", "th"]
    assert parse_languages("LO,th,en") == ["lo", "th", "en"]
    for bad in ("", ",,"):
        if bad == "":
            assert parse_languages(bad) == ["lo", "th"]
            continue
        try:
            parse_languages(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected invalid languages to be rejected: {bad}")

    tags = build_thla_tags("nano", {"stage": "Sft"}, ["lo", "th"], ["extra"])
    assert tags[:3] == ["bitos-seed", "thla", "thai-lao"]
    assert "lo" in tags and "th" in tags and "extra" in tags

    import tempfile

    with tempfile.TemporaryDirectory(prefix="bitos-thla-selftest-") as tmp:
        root = Path(tmp)
        dataset = root / "dataset"
        (dataset / "train").mkdir(parents=True)
        (dataset / "evaluation").mkdir(parents=True)

        def make_record(record_id: str, language: str, domain: str) -> Dict[str, Any]:
            return {
                "id": record_id,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are BitOS Seed, a helpful local-first AI assistant from BitOS Intelligence.",
                    },
                    {"role": "user", "content": f"question {record_id}"},
                    {"role": "assistant", "content": f"answer {record_id}"},
                ],
                "metadata": {
                    "domain": domain,
                    "language": language,
                    "source_type": "synthetic_seed",
                    "license": "CC0-1.0",
                    "dataset_version": "0.1.0",
                    "review_status": "needs_human_review",
                },
            }

        sft_records = [
            make_record("sft-lo", "lo", "garden"),
            make_record("sft-th", "th", "marketplace"),
            make_record("sft-en", "en", "garden"),
        ]
        eval_records = [
            make_record("eval-lo", "lo", "garden"),
            make_record("eval-th", "th", "marketplace"),
            make_record("eval-en", "en", "garden"),
        ]
        (dataset / "train" / "sft_train.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sft_records),
            encoding="utf-8",
        )
        (dataset / "evaluation" / "seed_eval.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in eval_records),
            encoding="utf-8",
        )
        work = root / "work"
        curated = curate_splits(dataset, work, ["lo", "th"])
        assert curated["sft"]["records"] == 2
        assert curated["eval"]["records"] == 2
        assert (work / "data" / "thla_sft.jsonl").is_file()
        try:
            curate_splits(dataset, work, ["lo", "th"])
        except RuntimeError:
            pass
        else:
            raise AssertionError("expected curated split overwrite protection")

        # Overlapping evaluation/training IDs must be rejected.
        (dataset / "evaluation" / "seed_eval.jsonl").write_text(
            json.dumps(sft_records[0], ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        try:
            curate_splits(dataset, root / "work2", ["lo", "th"])
        except ValueError:
            pass
        else:
            raise AssertionError("expected filtered eval/SFT ID overlap rejection")

    print("seed_thla_pipeline self-test OK: model_id=" + DEFAULT_MODEL_ID)
    return 0


def add_root_binary_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--binary", default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser(
        "run", help="Curate TH/LO splits, SFT, gate, and write a provenance manifest"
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
    run.add_argument("--languages", default="lo,th")
    run.add_argument("--max-steps", type=int, default=314)
    run.add_argument("--lr", type=float, default=1e-4)
    run.add_argument("--min-lr", type=float, default=None)
    run.add_argument("--warmup-steps", type=int, default=20)
    run.add_argument("--work-dir", default=None)
    run.add_argument("--output", default=None)
    run.add_argument("--suite", default="ppl")
    run.add_argument("--gate-min-records", type=int, default=1)
    run.add_argument("--gate-max-loss", type=float, default=None)
    run.add_argument("--gate-max-ppl", type=float, default=None)
    run.add_argument("--skip-train", action="store_true")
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
