#!/usr/bin/env python3
"""BitOS Seed quantized `.btq` release pipeline (MODEL_FAMILY_PLAN Phase 3).

Quantizes a `.safetensors` checkpoint into one or more `.btq` variants
(`q8_0`, `q4_0`, `q4_k`), keeps the canonical model ID unchanged and records
quantization as metadata/tags, runs the held-out assistant gate on every
variant, and writes per-variant provenance manifests (compatible with
`scripts/seed_checkpoint.py publish`).

The script is stdlib-only (Python 3.9 compatible) and supports `--dry-run` and
`--self-test` for offline verification.

Examples:
  python3 scripts/seed_quantize_pipeline.py --self-test
  python3 scripts/seed_quantize_pipeline.py run \\
      --weights data/seed.safetensors --tokenizer data/tokenizer_lao.json \\
      --model-id bitos-seed-nano --tier nano --version 0.1.0 \\
      --methods q8_0,q4_0,q4_k \\
      --gate-min-records 12 --gate-max-loss 9.7 --gate-max-ppl 15000 \\
      --work-dir data/seed_quantized/bitos-seed-nano
  python3 scripts/seed_checkpoint.py publish \\
      --manifest data/seed_quantized/bitos-seed-nano/q4_0/manifest.json \\
      --relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from seed_checkpoint import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_GATE_DATASET,
    DEFAULT_LICENSE,
    DEFAULT_TOKENIZER,
    HUB_NAMESPACE,
    MODEL_ID_PREFIX,
    TIER_INFO,
    assemble_manifest,
    binary_path,
    build_eval_command,
    build_hub_publish_command,
    build_import_command,
    canonical_model_id,
    default_provenance,
    default_tags,
    extract_training_metadata,
    file_record,
    format_command,
    load_model_config,
    load_weights_metadata,
    quantization_for_artifact,
    resolve_path,
    run_held_out_gate,
    utc_now,
    validate_gate_policy,
    verify_dataset_package,
)
from seed_tier_pipeline import estimate_param_count, swiglu_hidden_dim  # noqa: E402

PIPELINE_SCHEMA = "bitos-ai.seed-quantize-pipeline.v1"
DEFAULT_WORK_ROOT = "data/seed_quantized"
QUANT_METHODS = ("q8_0", "q4_0", "q4_k")
METHOD_ALIASES: Dict[str, str] = {
    "q8_0": "q8_0",
    "q8-0": "q8_0",
    "q4_0": "q4_0",
    "q4-0": "q4_0",
    "q4_k": "q4_k",
    "q4-k": "q4_k",
    "q4k": "q4_k",
}


def normalize_method(raw: str) -> str:
    value = raw.strip().lower()
    if value in METHOD_ALIASES:
        return METHOD_ALIASES[value]
    raise ValueError(
        f"unknown quantization method `{raw}` (expected one of: {', '.join(QUANT_METHODS)})"
    )


def parse_methods(raw: Optional[str]) -> List[str]:
    if raw is None or raw.strip() == "" or raw.strip().lower() == "all":
        return list(QUANT_METHODS)
    methods: List[str] = []
    for part in raw.replace(";", ",").split(","):
        item = part.strip()
        if not item:
            continue
        method = normalize_method(item)
        if method not in methods:
            methods.append(method)
    if not methods:
        raise ValueError("no quantization methods selected")
    return methods


def build_quantize_command(
    binary: str, input_path: Path, output_path: Path, method: str
) -> List[str]:
    return [
        binary,
        "quantize",
        "--input",
        str(input_path),
        "--output",
        str(output_path),
        "--method",
        normalize_method(method),
    ]


def variant_paths(work_dir: Path, model_id: str, method: str) -> Dict[str, Path]:
    variant_dir = work_dir / normalize_method(method)
    return {
        "dir": variant_dir,
        "weights": variant_dir / f"{model_id}.btq",
        "quantize_log": variant_dir / "quantize.log",
        "eval_report": variant_dir / "eval.json",
        "manifest": variant_dir / "manifest.json",
        "hub_manifest_out": variant_dir / "hub-manifest.json",
    }


def parse_quantize_metrics(output: str) -> Dict[str, Any]:
    """Extract summary numbers from `bitos-ai quantize` stdout."""
    metrics: Dict[str, Any] = {}
    method_match = re.search(
        r"^Method:\s*(\S+)\s+\(tag=(\d+)\)", output, re.MULTILINE
    )
    if method_match:
        metrics["method_label"] = method_match.group(1)
        metrics["format_tag"] = int(method_match.group(2))
    tensors_match = re.search(
        r"^Tensors:\s*(\d+)\s+total\s+\((\d+)\s+quantized,\s*(\d+)\s+raw\)",
        output,
        re.MULTILINE,
    )
    if tensors_match:
        metrics["tensors_total"] = int(tensors_match.group(1))
        metrics["quantized_tensors"] = int(tensors_match.group(2))
        metrics["raw_tensors"] = int(tensors_match.group(3))
    original_match = re.search(r"^Original bytes:\s*(\d+)", output, re.MULTILINE)
    if original_match:
        metrics["original_bytes"] = int(original_match.group(1))
    quantized_match = re.search(r"^Quantized bytes:\s*(\d+)", output, re.MULTILINE)
    if quantized_match:
        metrics["quantized_bytes"] = int(quantized_match.group(1))
    ratio_match = re.search(r"^Compression:\s*([0-9.]+)x", output, re.MULTILINE)
    if ratio_match:
        metrics["compression_ratio"] = float(ratio_match.group(1))
    cosine_match = re.search(
        r"^Cosine similarity:\s*min=([0-9.]+),\s*mean=([0-9.]+)\s+\((\d+)\s+quantized tensors\)",
        output,
        re.MULTILINE,
    )
    if cosine_match:
        metrics["cosine_min"] = float(cosine_match.group(1))
        metrics["cosine_mean"] = float(cosine_match.group(2))
        metrics["cosine_tensors"] = int(cosine_match.group(3))
    return metrics


def run_captured(
    command: Sequence[str], log_path: Path
) -> subprocess.CompletedProcess:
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


def build_variant_manifest(
    *,
    root: Path,
    method: str,
    model_id: str,
    tier: Optional[str],
    display_name: str,
    version: str,
    license_id: str,
    provenance: str,
    tags: Sequence[str],
    languages: Sequence[str],
    weights_record: Dict[str, Any],
    tokenizer_record: Dict[str, Any],
    model_config: Dict[str, Any],
    config_source: str,
    parameter_count: int,
    training: Dict[str, Any],
    dataset: Optional[Dict[str, Any]],
    evaluation: Dict[str, Any],
    publish_command: List[str],
    manifest_path: Path,
    hub_manifest_out: Path,
    source_record: Dict[str, Any],
    quantization_metrics: Dict[str, Any],
    register_command: Optional[List[str]],
    registration: Optional[Dict[str, Any]],
    dry_run: bool,
) -> Dict[str, Any]:
    manifest = assemble_manifest(
        root=root,
        model_id=model_id,
        tier=tier,
        display_name=display_name,
        version=version,
        license_id=license_id,
        dataset_license=dataset.get("license") if dataset else None,
        provenance=provenance,
        tags=tags,
        languages=languages,
        quantization=method,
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
        manifest_path=manifest_path,
        dry_run=dry_run,
    )
    manifest["quantized_from"] = {
        "weights": source_record,
        "method": method,
        "metrics": quantization_metrics,
    }
    return manifest


def run_pipeline(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    dry_run = args.dry_run
    binary = binary_path(root, args.binary)
    source = resolve_path(root, args.weights)
    tokenizer = resolve_path(root, args.tokenizer)
    dataset_dir = resolve_path(root, args.dataset)
    gate_dataset = (
        resolve_path(root, args.gate_dataset)
        if args.gate_dataset
        else resolve_path(root, DEFAULT_GATE_DATASET)
    )
    model_id, tier = canonical_model_id(args.model_id, args.tier)
    methods = parse_methods(args.methods)
    if not source.is_file():
        raise FileNotFoundError(f"source checkpoint not found: {source}")
    if source.suffix.lower() != ".safetensors":
        raise ValueError(
            "--weights must be a dense .safetensors checkpoint (already-quantized .btq cannot be re-quantized)"
        )
    if not tokenizer.is_file():
        raise FileNotFoundError(f"tokenizer not found: {tokenizer}")
    if args.version.strip() == "":
        raise ValueError("--version must not be empty")
    if args.license.strip() == "":
        raise ValueError("--license must not be empty")
    if args.register and len(methods) != 1:
        raise ValueError(
            "--register requires exactly one method (quantized variants share the canonical model ID)"
        )
    validate_gate_policy(args.gate_min_records, args.gate_max_loss, args.gate_max_ppl)

    work_dir = (
        resolve_path(root, args.work_dir)
        if args.work_dir
        else root / DEFAULT_WORK_ROOT / model_id
    )
    source_metadata, _ = load_weights_metadata(source)
    model_config, config_source = load_model_config(
        root, source, source_metadata, args.config, tier
    )
    parameter_count = estimate_param_count(model_config)
    training = extract_training_metadata(source_metadata, args.base_model)
    dataset = verify_dataset_package(dataset_dir) if not args.skip_dataset else None
    languages = (
        [item.strip() for item in args.languages.split(",") if item.strip()]
        if args.languages
        else (list(dataset["languages"]) if dataset and dataset["languages"] else ["en", "th", "lo"])
    )
    if not languages:
        raise ValueError("languages must not be empty")
    display_name = (
        args.display_name
        or (TIER_INFO[tier]["display_name"] if tier and tier in TIER_INFO else None)
        or model_id
    )
    source_record = file_record(source, "source_weights")
    tokenizer_record = file_record(tokenizer, "tokenizer")
    dataset_license = dataset.get("license") if dataset else None
    base_provenance = (
        args.provenance.strip()
        if args.provenance and args.provenance.strip()
        else default_provenance(
            model_id, args.version, dataset, training, args.base_model
        )
    )

    variants: List[Dict[str, Any]] = []
    gate_failed = False
    for method in methods:
        paths = variant_paths(work_dir, model_id, method)
        variant_dir = paths["dir"]
        weights_path = paths["weights"]
        eval_path = paths["eval_report"]
        quantize_log = paths["quantize_log"]
        manifest_path = paths["manifest"]
        hub_manifest_out = paths["hub_manifest_out"]
        quantize_command = build_quantize_command(
            binary, source, weights_path, method
        )
        eval_command = (
            None
            if args.skip_eval
            else build_eval_command(
                binary,
                weights_path,
                tokenizer,
                gate_dataset,
                eval_path,
                args.suite,
                args.gate_min_records,
                args.gate_max_loss,
                args.gate_max_ppl,
            )
        )
        provenance = (
            f"{base_provenance}; quantized {method} from "
            f"{source_record['filename']} (sha256 {str(source_record['sha256'])[:12]})"
        )
        tags = default_tags(tier, training, method, languages)
        for extra in args.tag or []:
            if extra not in tags:
                tags.append(extra)
        publish_info = {
            "id": f"{HUB_NAMESPACE}/{model_id}",
            "version": args.version,
            "license": args.license,
            "provenance": provenance,
            "languages": languages,
            "tags": tags,
        }
        publish_command = build_hub_publish_command(
            binary,
            args.relays or "<RELAYS>",
            args.blossom or "<BLOSSOM>",
            publish_info,
            [
                ("weights", str(weights_path)),
                ("tokenizer", str(tokenizer)),
                ("manifest", str(manifest_path)),
            ],
            hub_manifest_out,
        )
        entry: Dict[str, Any] = {
            "method": method,
            "model_id": model_id,
            "global_id": f"{HUB_NAMESPACE}/{model_id}",
            "paths": {key: str(value) for key, value in paths.items()},
            "commands": {
                "quantize": quantize_command,
                "eval": eval_command,
                "publish": publish_command,
            },
            "quantization_metrics": {},
            "evaluation": None,
            "manifest": None,
            "status": "planned",
        }

        if dry_run:
            entry["artifact"] = file_record(weights_path, "weights")
            entry["manifest"] = {
                **file_record(manifest_path, "manifest"),
                "planned": True,
            }
            if args.skip_eval:
                entry["evaluation"] = {
                    "skipped": True,
                    "gate": {"passed": False, "violations": ["evaluation gate skipped"]},
                }
            else:
                entry["evaluation"] = {
                    "planned": True,
                    "command": eval_command,
                    "command_text": format_command(eval_command),
                    "gate_dataset": file_record(gate_dataset, "evaluation_dataset"),
                    "gate": {"passed": False, "violations": ["dry-run: gate not executed"]},
                }
            variants.append(entry)
            continue

        variant_dir.mkdir(parents=True, exist_ok=True)
        completed = run_captured(quantize_command, quantize_log)
        quantization_metrics = parse_quantize_metrics(completed.stdout)
        entry["quantization_metrics"] = quantization_metrics
        if not weights_path.is_file():
            raise RuntimeError(f"quantize command did not create {weights_path}")
        variant_meta, format_tag = load_weights_metadata(weights_path)
        derived = quantization_for_artifact(weights_path, format_tag, None)
        if derived != method:
            raise RuntimeError(
                f"{weights_path}: quantized artifact tag maps to `{derived}`, expected `{method}`"
            )
        variant_config, _ = load_model_config(
            root,
            weights_path,
            variant_meta,
            args.config,
            tier,
        )
        if variant_config != model_config:
            raise RuntimeError(
                f"{weights_path}: embedded model config differs from source checkpoint"
            )
        weights_record = file_record(weights_path, "weights")
        entry["artifact"] = weights_record

        evaluation: Dict[str, Any]
        gate_passed: Optional[bool] = None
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
            gate_passed = summary["gate"]["passed"] is True
            if not gate_passed:
                gate_failed = True
        entry["evaluation"] = evaluation

        register_command: Optional[List[str]] = None
        registration: Optional[Dict[str, Any]] = None
        if args.register:
            register_command = build_import_command(
                binary,
                weights_path,
                tokenizer,
                model_id,
                args.version,
                args.license,
                provenance,
                method,
                tags,
                args.force,
            )
            import_result = run_captured(
                register_command, variant_dir / "register.log"
            )
            try:
                registration = json.loads(import_result.stdout)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"model import returned invalid JSON: {import_result.stdout.strip()}"
                ) from exc

        manifest = build_variant_manifest(
            root=root,
            method=method,
            model_id=model_id,
            tier=tier,
            display_name=display_name,
            version=args.version,
            license_id=args.license,
            provenance=provenance,
            tags=tags,
            languages=languages,
            weights_record=weights_record,
            tokenizer_record=tokenizer_record,
            model_config=model_config,
            config_source=config_source,
            parameter_count=parameter_count,
            training=training,
            dataset=dataset,
            evaluation=evaluation,
            publish_command=publish_command,
            manifest_path=manifest_path,
            hub_manifest_out=hub_manifest_out,
            source_record=source_record,
            quantization_metrics=quantization_metrics,
            register_command=register_command,
            registration=registration,
            dry_run=dry_run,
        )
        write_json(manifest_path, manifest)
        entry["manifest"] = {
            **file_record(manifest_path, "manifest"),
            "schema": manifest["schema"],
            "model_id": manifest["model_id"],
            "global_id": manifest["global_id"],
            "quantization": manifest["quantization"],
            "tags": manifest["tags"],
        }
        if gate_passed is False:
            entry["status"] = "gate_failed"
        else:
            entry["status"] = "ok"
        variants.append(entry)

    summary_counts = {
        "variants": len(variants),
        "gate_passed": sum(
            1
            for entry in variants
            if isinstance(entry.get("evaluation"), dict)
            and isinstance(entry["evaluation"].get("gate"), dict)
            and entry["evaluation"]["gate"].get("passed") is True
        ),
        "gate_failed": sum(
            1
            for entry in variants
            if isinstance(entry.get("evaluation"), dict)
            and not entry["evaluation"].get("skipped")
            and not entry["evaluation"].get("planned")
            and isinstance(entry["evaluation"].get("gate"), dict)
            and entry["evaluation"]["gate"].get("passed") is False
        ),
        "gate_skipped": sum(
            1
            for entry in variants
            if isinstance(entry.get("evaluation"), dict)
            and entry["evaluation"].get("skipped") is True
        ),
    }
    report: Dict[str, Any] = {
        "schema": PIPELINE_SCHEMA,
        "generated_at": utc_now(),
        "dry_run": dry_run,
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "binary": binary,
        "model_id": model_id,
        "global_id": f"{HUB_NAMESPACE}/{model_id}",
        "tier": tier,
        "version": args.version,
        "license": args.license,
        "languages": languages,
        "source": source_record,
        "model_config": model_config,
        "config_source": config_source,
        "parameter_count": parameter_count,
        "ffn_dim": swiglu_hidden_dim(int(model_config["d_model"])),
        "tokenizer": tokenizer_record,
        "dataset": {
            "manifest": dataset["manifest"] if dataset else None,
            "name": dataset["name"] if dataset else None,
            "version": dataset["version"] if dataset else None,
            "license": dataset_license,
            "verified": bool(dataset and dataset.get("verified")),
        },
        "methods": methods,
        "variants": variants,
        "summary": summary_counts,
        "nsec_never_recorded": True,
    }
    report_path = (
        resolve_path(root, args.report)
        if args.report
        else work_dir / "report.json"
    )
    if dry_run:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    report["report_path"] = str(report_path)
    write_json(report_path, report)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"Wrote quantized variants report: {report_path}")
        for entry in variants:
            gate = (
                entry["evaluation"].get("gate", {})
                if isinstance(entry.get("evaluation"), dict)
                else {}
            )
            metrics = entry.get("quantization_metrics", {})
            held = gate.get("held_out", {}) if isinstance(gate, dict) else {}
            gate_text = "skipped" if not held else (
                f"{'passed' if gate.get('passed') else 'failed'} "
                f"nll={held.get('mean_nll'):.4f} ppl={held.get('perplexity'):.2f}"
            )
            print(
                f"  {entry['method']}: {entry['artifact']['bytes']} bytes "
                f"compression={metrics.get('compression_ratio', 'n/a')}x "
                f"gate={gate_text} manifest={entry['paths']['manifest']}"
            )
    if gate_failed and not args.allow_gate_failure:
        print(
            "error: one or more quantized variants failed the held-out gate",
            file=sys.stderr,
        )
        return 1
    return 0


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def self_test() -> int:
    assert parse_methods("all") == ["q8_0", "q4_0", "q4_k"]
    assert parse_methods("q4-0,q4k") == ["q4_0", "q4_k"]
    assert parse_methods("q8_0,q8-0") == ["q8_0"]
    for bad in ("bogus", "none", ""):
        if bad == "":
            assert parse_methods(bad) == ["q8_0", "q4_0", "q4_k"]
            continue
        try:
            parse_methods(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected invalid method to be rejected: {bad}")

    cmd = build_quantize_command(
        "/tmp/bitos-ai",
        Path("/tmp/base.safetensors"),
        Path("/tmp/model.btq"),
        "q4-0",
    )
    assert cmd[0] == "/tmp/bitos-ai" and cmd[1] == "quantize"
    assert cmd[cmd.index("--method") + 1] == "q4_0"
    assert "--nsec" not in cmd

    paths = variant_paths(Path("/tmp/work"), "bitos-seed-nano", "q4k")
    assert paths["weights"] == Path("/tmp/work/q4_k/bitos-seed-nano.btq")
    assert paths["manifest"].name == "manifest.json"

    sample_output = """Quantized /tmp/base.safetensors
Method:           Q4_K (tag=3)
Tensors:          50 total (44 quantized, 6 raw)
Original bytes:   51662208
Quantized bytes:  12345678
Compression:      4.18x
Cosine similarity: min=0.970000, mean=0.980000 (44 quantized tensors)
Output:           /tmp/model.btq
"""
    metrics = parse_quantize_metrics(sample_output)
    assert metrics["method_label"] == "Q4_K"
    assert metrics["format_tag"] == 3
    assert metrics["tensors_total"] == 50
    assert metrics["quantized_tensors"] == 44
    assert metrics["raw_tensors"] == 6
    assert metrics["original_bytes"] == 51662208
    assert metrics["quantized_bytes"] == 12345678
    assert abs(metrics["compression_ratio"] - 4.18) < 1e-9
    assert abs(metrics["cosine_min"] - 0.97) < 1e-9
    assert metrics["cosine_tensors"] == 44
    assert parse_quantize_metrics("") == {}

    # Canonical IDs never gain a quantization suffix; only tags/metadata do.
    model_id, tier = canonical_model_id("bitos-seed-nano", None)
    assert model_id == "bitos-seed-nano" and tier == "nano"
    tags = default_tags(tier, {"stage": "Sft"}, "q4_0", ["en", "lo", "th"])
    assert "q4_0" in tags and model_id not in tags
    assert model_id.startswith(MODEL_ID_PREFIX)

    print("seed_quantize_pipeline self-test OK")
    return 0


def add_root_binary_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--binary", default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser(
        "run", help="Quantize, gate, and write provenance manifests for each variant"
    )
    run.add_argument("--weights", default="data/seed.safetensors")
    run.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    run.add_argument("--model-id", default=None)
    run.add_argument("--tier", choices=sorted(TIER_INFO), default=None)
    run.add_argument("--version", default="0.1.0")
    run.add_argument("--license", default=DEFAULT_LICENSE)
    run.add_argument("--display-name", default=None)
    run.add_argument("--provenance", default=None)
    run.add_argument("--base-model", default=None)
    run.add_argument("--config", default=None)
    run.add_argument("--tag", action="append", default=None)
    run.add_argument("--languages", default=None)
    run.add_argument("--dataset", default=DEFAULT_DATASET)
    run.add_argument("--skip-dataset", action="store_true")
    run.add_argument(
        "--methods",
        default="all",
        help="Comma list of q8_0,q4_0,q4_k or `all`",
    )
    run.add_argument("--work-dir", default=None)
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
    run.add_argument("--report", "--output", dest="report", default=None)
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
