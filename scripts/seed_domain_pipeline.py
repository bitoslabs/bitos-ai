#!/usr/bin/env python3
"""BitOS Seed domain LoRA pipeline (MODEL_FAMILY_PLAN Phase 3).

Trains per-domain low-rank adapters (`.btla`) against the BitOS Seed Dataset,
merges them into dense checkpoints, evaluates every merged model with the
held-out assistant gate, optionally merges multiple adapters with Linear/TIES/
DARE, and prepares/executes LoRA Swarm Hub publish flows.

The script is stdlib-only (Python 3.9 compatible) and supports `--dry-run` and
`--self-test` so the commands and contracts can be verified offline.

Examples:
  python3 scripts/seed_domain_pipeline.py --self-test
  python3 scripts/seed_domain_pipeline.py run --domains garden,farmer \\
      --base-model data/seed.safetensors --tokenizer data/tokenizer_lao.json \\
      --max-steps 50 --work-dir data/seed_domains/nano
  python3 scripts/seed_domain_pipeline.py merge --domains garden,farmer \\
      --method ties --base-model data/seed.safetensors \\
      --work-dir data/seed_domains/nano
  python3 scripts/seed_domain_pipeline.py publish \\
      --report data/seed_domains/nano/report.json \\
      --relays wss://relay.example --blossom http://127.0.0.1:9095 --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from seed_checkpoint import (  # noqa: E402
    HUB_NAMESPACE,
    binary_path,
    build_eval_command,
    file_record,
    format_command,
    load_model_config,
    load_weights_metadata,
    resolve_path,
    run_held_out_gate,
    sha256_file,
    summarize_eval_payload,
    utc_now,
    validate_gate_policy,
    verify_dataset_package,
)
from seed_tier_pipeline import estimate_param_count, swiglu_hidden_dim  # noqa: E402

PIPELINE_SCHEMA = "bitos-ai.seed-domain-pipeline.v1"
MERGE_SCHEMA = "bitos-ai.seed-domain-merge.v1"
PUBLISH_SCHEMA = "bitos-ai.seed-domain-publish.v1"

DEFAULT_TOKENIZER = "data/tokenizer_lao.json"
DEFAULT_BASE_MODEL = "data/seed.safetensors"
DEFAULT_DATASET = "data/bitos_seed/v0.1"
DEFAULT_GATE_DATASET = "data/bitos_seed/v0.1/evaluation/seed_eval.jsonl"
DEFAULT_WORK_ROOT = "data/seed_domains"
DEFAULT_LICENSE = "Apache-2.0"
NSEC_ENV = "BITOS_AI_NOSTR_NSEC"

DOMAIN_MODEL_IDS: Dict[str, str] = {
    "garden": "bitos-seed-garden",
    "farmer": "bitos-seed-farmer",
    "livestock": "bitos-seed-livestock",
    "live_commerce": "bitos-seed-live-commerce",
    "marketplace": "bitos-seed-marketplace",
    "pharmacy": "bitos-seed-pharmacy",
    "business": "bitos-seed-business",
    "general_instruct": "bitos-seed-general-instruct",
    "thai_lao": "bitos-seed-thai-lao",
}

DOMAIN_ALIASES: Dict[str, str] = {
    "farm": "livestock",
    "live": "live_commerce",
    "market": "marketplace",
    "general_instruct": "general_instruct",
    "general-instruct": "general_instruct",
    "thai_lao": "thai_lao",
    "thai-lao": "thai_lao",
    "live_commerce": "live_commerce",
    "live-commerce": "live_commerce",
}

# Held-out seed_eval.jsonl metadata uses legacy source names for 3 domains.
EVAL_DOMAIN_GROUPS: Dict[str, str] = {
    "livestock": "farm",
    "live_commerce": "live",
    "marketplace": "market",
    "garden": "garden",
    "farmer": "farmer",
    "pharmacy": "pharmacy",
    "business": "business",
    "general_instruct": "general_instruct",
    "thai_lao": "thai_lao",
}

TIER_CONFIGS: Dict[str, Optional[str]] = {
    "nano": None,
    "mini": "configs/bitos-seed-mini.toml",
    "small": "configs/bitos-seed-small.toml",
    "base": "configs/bitos-seed-base.toml",
}

LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")


def normalize_domain(raw: str) -> str:
    value = raw.strip().lower().replace(" ", "_")
    if value.startswith("bitos-seed-"):
        value = value[len("bitos-seed-") :]
    value = value.replace("-", "_")
    if value in DOMAIN_ALIASES:
        return DOMAIN_ALIASES[value]
    if value in DOMAIN_MODEL_IDS:
        return value
    if value == "farm":
        return "livestock"
    raise ValueError(
        f"unknown domain `{raw}` (expected one of: {', '.join(DOMAIN_MODEL_IDS)})"
    )


def parse_domain_list(raw: Optional[str], *, default_all: bool = True) -> List[str]:
    if raw is None or raw.strip() in ("", "all"):
        return list(DOMAIN_MODEL_IDS) if default_all else []
    domains: List[str] = []
    for part in raw.replace(";", ",").split(","):
        item = part.strip()
        if not item:
            continue
        domain = normalize_domain(item)
        if domain not in domains:
            domains.append(domain)
    if not domains:
        raise ValueError("no domains selected")
    return domains


def domain_model_id(domain: str) -> str:
    canonical = normalize_domain(domain)
    return DOMAIN_MODEL_IDS[canonical]


def global_domain_id(domain: str) -> str:
    return f"{HUB_NAMESPACE}/{domain_model_id(domain)}"


def inspect_sft_domain(path: Path, domain: str) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"domain SFT dataset not found: {path}")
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
        raise ValueError(f"domain SFT dataset is empty: {path}")
    if not languages:
        languages = ["en", "th", "lo"]
    return {
        "records": records,
        "languages": sorted(languages),
    }


def resolve_domain_config(
    root: Path, tier: str, explicit_config: Optional[str]
) -> Tuple[Optional[Path], bool]:
    """Return `(config_path, pass_preset)` for the training CLI."""
    if explicit_config:
        path = resolve_path(root, explicit_config)
        if not path.is_file():
            raise FileNotFoundError(f"model config not found: {path}")
        return path, False
    if tier == "nano":
        return None, True
    rel = TIER_CONFIGS.get(tier)
    if rel is None:
        raise ValueError(f"unknown tier `{tier}`")
    path = root / rel
    if not path.is_file():
        raise FileNotFoundError(f"tier config not found: {path}")
    return path, False


def build_lora_train_command(
    *,
    binary: str,
    config_path: Optional[Path],
    pass_preset: bool,
    tier: str,
    base_model: Path,
    sft_data: Path,
    tokenizer: Path,
    adapter_out: Path,
    merged_out: Path,
    adapter_id: str,
    max_steps: int,
    lr: float,
    min_lr: float,
    warmup_steps: int,
    rank: int,
    alpha: float,
    dropout: float,
    target_modules: str,
) -> List[str]:
    command: List[str] = [binary]
    if config_path is not None:
        command.extend(["--config", str(config_path)])
    command.extend(
        [
            "train",
            "--stage",
            "sft",
            "--data",
            str(sft_data),
            "--tokenizer",
            str(tokenizer),
            "--resume",
            str(base_model),
            "--lora-rank",
            str(rank),
            "--lora-alpha",
            f"{alpha:g}",
            "--lora-dropout",
            f"{dropout:g}",
            "--lora-target-modules",
            target_modules,
            "--adapter-out",
            str(adapter_out),
            "--adapter-id",
            adapter_id,
            "--output",
            str(merged_out),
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


def build_lora_publish_command(
    *,
    binary: str,
    adapter_path: Path,
    version: str,
    license_id: str,
    provenance: str,
    languages: Sequence[str],
    tags: Sequence[str],
    hub_manifest_out: Path,
    relays: str,
    blossom: str,
) -> List[str]:
    return [
        binary,
        "lora",
        "publish",
        "--input",
        str(adapter_path),
        "--relays",
        relays,
        "--blossom",
        blossom,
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
        "--manifest",
        str(hub_manifest_out),
    ]


def build_lora_merge_command(
    *,
    binary: str,
    adapter_paths: Sequence[Path],
    method: str,
    output: Path,
    base_model: Path,
    weights: Optional[str],
    no_normalize: bool,
    density: float,
    dropout: float,
    seed: int,
    delta_out: Optional[Path],
) -> List[str]:
    command = [
        binary,
        "lora",
        "merge",
        "--input",
        ",".join(str(path) for path in adapter_paths),
        "--method",
        method,
        "--base-model",
        str(base_model),
        "--output",
        str(output),
        "--density",
        f"{density:g}",
        "--dropout",
        f"{dropout:g}",
        "--seed",
        str(seed),
        "--json",
    ]
    if weights:
        command.extend(["--weights", weights])
    if no_normalize:
        command.append("--no-normalize")
    if delta_out is not None:
        command.extend(["--delta-out", str(delta_out)])
    return command


def default_domain_provenance(
    domain: str,
    model_id: str,
    base_record: Dict[str, Any],
    dataset: Dict[str, Any],
    version: str,
) -> str:
    dataset_label = (
        f"{dataset.get('name', 'BitOS Seed Dataset')} v{dataset.get('version', 'unknown')}"
        if dataset
        else "BitOS Seed Dataset"
    )
    return (
        f"LoRA adapter {model_id} for {base_record.get('filename', 'base model')}; "
        f"trained on {dataset_label} domain `{domain}`; built by BitOS Intelligence"
    )


def default_domain_tags(domain: str, languages: Sequence[str]) -> List[str]:
    tags = ["bitos-seed", "lora", "domain", domain]
    for language in languages:
        if language not in tags:
            tags.append(language)
    return tags


def extract_domain_metrics(
    evaluation: Optional[Dict[str, Any]], domain: str
) -> Optional[Dict[str, Any]]:
    if not isinstance(evaluation, dict):
        return None
    gate = evaluation.get("gate")
    if not isinstance(gate, dict):
        return None
    held_out = gate.get("held_out")
    if not isinstance(held_out, dict):
        return None
    by_domain = held_out.get("by_domain")
    if not isinstance(by_domain, dict):
        return None
    group_key = EVAL_DOMAIN_GROUPS.get(domain, domain)
    for key in (group_key, domain):
        group = by_domain.get(key)
        if isinstance(group, dict):
            return {"group": key, **group}
    return None


def run_captured_command(
    command: Sequence[str],
    *,
    log_path: Path,
    env: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess:
    print(f"+ {format_command(command)}", file=sys.stderr, flush=True)
    completed = subprocess.run(
        list(command), check=False, text=True, capture_output=True, env=env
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


def resolve_common_inputs(
    args: argparse.Namespace,
    *,
    require_domains: bool = True,
) -> Dict[str, Any]:
    root = args.root.resolve()
    binary = binary_path(root, args.binary)
    base_model = resolve_path(root, args.base_model)
    tokenizer = resolve_path(root, args.tokenizer)
    dataset_dir = resolve_path(root, args.dataset)
    gate_dataset = (
        resolve_path(root, args.gate_dataset)
        if args.gate_dataset
        else dataset_dir / "evaluation" / "seed_eval.jsonl"
    )
    work_dir = (
        resolve_path(root, args.work_dir)
        if args.work_dir
        else root / DEFAULT_WORK_ROOT / args.tier
    )
    if not base_model.is_file():
        raise FileNotFoundError(f"base model not found: {base_model}")
    if base_model.suffix.lower() != ".safetensors":
        raise ValueError("--base-model must be a .safetensors checkpoint")
    if not tokenizer.is_file():
        raise FileNotFoundError(f"tokenizer not found: {tokenizer}")
    config_path, pass_preset = resolve_domain_config(root, args.tier, args.config)
    metadata, _ = load_weights_metadata(base_model)
    model_config, config_source = load_model_config(
        root,
        base_model,
        metadata,
        str(config_path) if config_path is not None else None,
        args.tier,
    )
    dataset = verify_dataset_package(dataset_dir) if not args.skip_dataset else None
    domains = parse_domain_list(getattr(args, "domains", None)) if require_domains else []
    validate_gate_policy(args.gate_min_records, args.gate_max_loss, args.gate_max_ppl)
    return {
        "root": root,
        "binary": binary,
        "base_model": base_model,
        "tokenizer": tokenizer,
        "dataset_dir": dataset_dir,
        "gate_dataset": gate_dataset,
        "work_dir": work_dir,
        "config_path": config_path,
        "pass_preset": pass_preset,
        "model_config": model_config,
        "config_source": config_source,
        "parameter_count": estimate_param_count(model_config),
        "dataset": dataset,
        "domains": domains,
    }


def build_domain_entry(
    args: argparse.Namespace,
    ctx: Dict[str, Any],
    domain: str,
) -> Dict[str, Any]:
    root: Path = ctx["root"]
    binary: str = ctx["binary"]
    base_model: Path = ctx["base_model"]
    tokenizer: Path = ctx["tokenizer"]
    dataset_dir: Path = ctx["dataset_dir"]
    gate_dataset: Path = ctx["gate_dataset"]
    work_dir: Path = ctx["work_dir"]
    dataset = ctx["dataset"]
    config_path: Optional[Path] = ctx["config_path"]

    model_id = domain_model_id(domain)
    domain_dir = work_dir / domain
    sft_path = dataset_dir / "sft" / f"{domain}.jsonl"
    sft_info = inspect_sft_domain(sft_path, domain)
    languages = list(sft_info["languages"])
    adapter_path = domain_dir / "adapter.btla"
    merged_path = domain_dir / "merged.safetensors"
    eval_path = domain_dir / "eval.json"
    train_log = domain_dir / "train.log"
    hub_manifest_out = domain_dir / "hub-manifest.json"

    rank = args.lora_rank
    alpha = args.lora_alpha if args.lora_alpha is not None else float(rank) * 2.0
    lr = args.lr
    min_lr = args.min_lr if args.min_lr is not None else lr * 0.1
    target_modules = ",".join(
        module.strip()
        for module in args.lora_target_modules.split(",")
        if module.strip()
    )
    modules = target_modules.split(",")
    if not modules or any(module not in LORA_TARGET_MODULES for module in modules):
        raise ValueError(
            "--lora-target-modules must be a comma list from q_proj,k_proj,v_proj,o_proj"
        )
    if len(set(modules)) != len(modules):
        raise ValueError("--lora-target-modules contains duplicates")
    if not (0.0 <= args.lora_dropout < 1.0):
        raise ValueError("--lora-dropout must be in [0, 1)")
    if rank <= 0:
        raise ValueError("--lora-rank must be > 0")
    if alpha <= 0.0:
        raise ValueError("--lora-alpha must be > 0")

    train_command = build_lora_train_command(
        binary=binary,
        config_path=config_path,
        pass_preset=ctx["pass_preset"],
        tier=args.tier,
        base_model=base_model,
        sft_data=sft_path,
        tokenizer=tokenizer,
        adapter_out=adapter_path,
        merged_out=merged_path,
        adapter_id=model_id,
        max_steps=args.max_steps,
        lr=lr,
        min_lr=min_lr,
        warmup_steps=args.warmup_steps,
        rank=rank,
        alpha=alpha,
        dropout=args.lora_dropout,
        target_modules=target_modules,
    )
    base_record = file_record(base_model, "base_model")
    dataset_brief = {
        "dir": str(dataset_dir),
        "verified": bool(dataset and dataset.get("verified")),
        "name": dataset.get("name") if dataset else None,
        "version": dataset.get("version") if dataset else None,
        "license": dataset.get("license") if dataset else None,
    }
    provenance = (
        args.provenance.strip()
        if args.provenance and args.provenance.strip()
        else default_domain_provenance(
            domain, model_id, base_record, dataset_brief, args.version
        )
    )
    tags = default_domain_tags(domain, languages)
    relays = args.relays or "<RELAYS>"
    blossom = args.blossom or "<BLOSSOM>"
    publish_command = build_lora_publish_command(
        binary=binary,
        adapter_path=adapter_path,
        version=args.version,
        license_id=args.license,
        provenance=provenance,
        languages=languages,
        tags=tags,
        hub_manifest_out=hub_manifest_out,
        relays=relays,
        blossom=blossom,
    )
    eval_command = (
        None
        if args.skip_eval
        else build_eval_command(
            binary,
            merged_path,
            tokenizer,
            gate_dataset,
            eval_path,
            args.suite,
            args.gate_min_records,
            args.gate_max_loss,
            args.gate_max_ppl,
        )
    )

    return {
        "domain": domain,
        "model_id": model_id,
        "global_id": f"{HUB_NAMESPACE}/{model_id}",
        "sft": {
            **file_record(sft_path, "domain_sft"),
            "records": sft_info["records"],
            "languages": languages,
        },
        "commands": {
            "train": train_command,
            "eval": eval_command,
            "publish": publish_command,
        },
        "paths": {
            "dir": str(domain_dir),
            "adapter": str(adapter_path),
            "merged": str(merged_path),
            "eval_report": str(eval_path),
            "train_log": str(train_log),
            "hub_manifest_out": str(hub_manifest_out),
        },
        "outputs": {
            "adapter": file_record(adapter_path, "lora_adapter"),
            "merged": file_record(merged_path, "merged_model"),
        },
        "training": {
            "stage": "sft",
            "max_steps": args.max_steps,
            "lr": lr,
            "min_lr": min_lr,
            "warmup_steps": args.warmup_steps,
            "lora_rank": rank,
            "lora_alpha": alpha,
            "lora_dropout": args.lora_dropout,
            "lora_target_modules": target_modules,
            "eval_every_steps": 0,
        },
        "evaluation": None,
        "domain_metrics": None,
        "publish": {
            "kind": "lora_adapter",
            "id": model_id,
            "global_id": f"{HUB_NAMESPACE}/{model_id}",
            "version": args.version,
            "license": args.license,
            "provenance": provenance,
            "languages": languages,
            "tags": tags,
            "command": publish_command,
            "command_text": format_command(publish_command),
            "hub_manifest_out": str(hub_manifest_out),
            "nsec_env": NSEC_ENV,
        },
        "status": "planned",
    }


def run_domains(args: argparse.Namespace) -> Dict[str, Any]:
    ctx = resolve_common_inputs(args, require_domains=True)
    entries: List[Dict[str, Any]] = []
    actions: List[str] = []
    gate_failed = False
    for domain in ctx["domains"]:
        entry = build_domain_entry(args, ctx, domain)
        domain_dir = Path(entry["paths"]["dir"])
        if args.dry_run:
            entries.append(entry)
            continue
        if not args.skip_train:
            domain_dir.mkdir(parents=True, exist_ok=True)
            run_captured_command(
                entry["commands"]["train"],
                log_path=Path(entry["paths"]["train_log"]),
            )
            actions.append(entry["commands"]["train"])
        else:
            adapter_path = Path(entry["paths"]["adapter"])
            merged_path = Path(entry["paths"]["merged"])
            if not adapter_path.is_file() or not merged_path.is_file():
                raise FileNotFoundError(
                    f"--skip-train requires existing adapter and merged checkpoint: "
                    f"{adapter_path} / {merged_path}"
                )
        entry["outputs"]["adapter"] = file_record(
            Path(entry["paths"]["adapter"]), "lora_adapter"
        )
        entry["outputs"]["merged"] = file_record(
            Path(entry["paths"]["merged"]), "merged_model"
        )
        if not entry["outputs"]["adapter"]["exists"] or not entry["outputs"]["merged"]["exists"]:
            raise RuntimeError(f"training did not produce expected outputs for domain `{domain}`")

        if args.skip_eval:
            entry["evaluation"] = {
                "skipped": True,
                "gate": {
                    "passed": False,
                    "violations": ["evaluation gate skipped"],
                },
            }
        else:
            eval_path = Path(entry["paths"]["eval_report"])
            eval_path.parent.mkdir(parents=True, exist_ok=True)
            summary, result = run_held_out_gate(
                entry["commands"]["eval"], eval_path
            )
            summary["report"] = file_record(eval_path, "evaluation_report")
            summary["gate_dataset"] = file_record(ctx["gate_dataset"], "evaluation_dataset")
            summary["command"] = entry["commands"]["eval"]
            summary["command_text"] = format_command(entry["commands"]["eval"])
            summary["exit_code"] = result.returncode
            entry["evaluation"] = summary
            entry["domain_metrics"] = extract_domain_metrics(summary, domain)
            if not summary["gate"]["passed"]:
                gate_failed = True
        entry["status"] = "ok"
        entries.append(entry)

    summary_counts = {
        "domains": len(entries),
        "gate_passed": sum(
            1
            for entry in entries
            if isinstance(entry.get("evaluation"), dict)
            and isinstance(entry["evaluation"].get("gate"), dict)
            and entry["evaluation"]["gate"].get("passed") is True
        ),
        "gate_failed": sum(
            1
            for entry in entries
            if isinstance(entry.get("evaluation"), dict)
            and not entry["evaluation"].get("skipped")
            and isinstance(entry["evaluation"].get("gate"), dict)
            and entry["evaluation"]["gate"].get("passed") is False
        ),
        "gate_skipped": sum(
            1
            for entry in entries
            if isinstance(entry.get("evaluation"), dict)
            and entry["evaluation"].get("skipped") is True
        ),
    }
    report = {
        "schema": PIPELINE_SCHEMA,
        "generated_at": utc_now(),
        "dry_run": args.dry_run,
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "binary": ctx["binary"],
        "tier": args.tier,
        "config": file_record(ctx["config_path"], "model_config")
        if ctx["config_path"] is not None
        else None,
        "model_config": ctx["model_config"],
        "ffn_dim_auto": swiglu_hidden_dim(int(ctx["model_config"]["d_model"])),
        "parameter_count": ctx["parameter_count"],
        "config_source": ctx["config_source"],
        "base_model": file_record(ctx["base_model"], "base_model"),
        "tokenizer": file_record(ctx["tokenizer"], "tokenizer"),
        "dataset": {
            "manifest": ctx["dataset"]["manifest"] if ctx["dataset"] else None,
            "name": ctx["dataset"]["name"] if ctx["dataset"] else None,
            "version": ctx["dataset"]["version"] if ctx["dataset"] else None,
            "license": ctx["dataset"]["license"] if ctx["dataset"] else None,
            "verified": bool(ctx["dataset"] and ctx["dataset"].get("verified")),
        },
        "gate": {
            "dataset": file_record(ctx["gate_dataset"], "evaluation_dataset"),
            "suite": args.suite,
            "min_records": args.gate_min_records,
            "max_mean_nll": args.gate_max_loss,
            "max_perplexity": args.gate_max_ppl,
        },
        "domains": entries,
        "actions": [format_command(command) for command in actions],
        "summary": summary_counts,
        "nsec_never_recorded": True,
    }
    return {
        "report": report,
        "gate_failed": gate_failed,
        "work_dir": ctx["work_dir"],
    }


def write_report(report: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def run_domains_command(args: argparse.Namespace) -> int:
    outcome = run_domains(args)
    report = outcome["report"]
    if args.dry_run:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    root = Path(args.root).resolve()
    report_path = (
        resolve_path(root, args.report)
        if args.report
        else Path(outcome["work_dir"]) / "report.json"
    )
    report["report_path"] = str(report_path)
    write_report(report, report_path)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"Wrote domain pipeline report: {report_path}")
        for entry in report["domains"]:
            gate = (
                entry["evaluation"].get("gate", {})
                if isinstance(entry.get("evaluation"), dict)
                else {}
            )
            metrics = entry.get("domain_metrics")
            metric_text = (
                f" domain_nll={metrics.get('mean_nll'):.4f}"
                f" domain_ppl={metrics.get('perplexity'):.2f}"
                if isinstance(metrics, dict)
                else ""
            )
            print(
                f"  {entry['domain']}: adapter={entry['outputs']['adapter']['bytes']} bytes "
                f"sha256={entry['outputs']['adapter']['sha256'][:12]} "
                f"merged={entry['outputs']['merged']['bytes']} bytes "
                f"gate={'passed' if gate.get('passed') else 'failed'}{metric_text}"
            )
    if outcome["gate_failed"] and not args.allow_gate_failure:
        print(
            "error: one or more domain adapters failed the held-out evaluation gate",
            file=sys.stderr,
        )
        return 1
    return 0


def run_merge_command(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    binary = binary_path(root, args.binary)
    base_model = resolve_path(root, args.base_model)
    tokenizer = resolve_path(root, args.tokenizer)
    work_dir = (
        resolve_path(root, args.work_dir)
        if args.work_dir
        else root / DEFAULT_WORK_ROOT / args.tier
    )
    gate_dataset = (
        resolve_path(root, args.gate_dataset)
        if args.gate_dataset
        else root / DEFAULT_GATE_DATASET
    )
    if not base_model.is_file():
        raise FileNotFoundError(f"base model not found: {base_model}")
    if not tokenizer.is_file():
        raise FileNotFoundError(f"tokenizer not found: {tokenizer}")
    validate_gate_policy(args.gate_min_records, args.gate_max_loss, args.gate_max_ppl)

    input_paths: List[Path] = []
    if args.inputs:
        if args.domains:
            raise ValueError("pass either --inputs or --domains, not both")
        for raw in args.inputs.split(","):
            item = raw.strip()
            if not item:
                continue
            path = resolve_path(root, item)
            if not path.is_file():
                raise FileNotFoundError(f"adapter input not found: {path}")
            input_paths.append(path)
    elif args.domains:
        for domain in parse_domain_list(args.domains):
            path = work_dir / domain / "adapter.btla"
            if not path.is_file():
                raise FileNotFoundError(f"domain adapter not found: {path}")
            input_paths.append(path)
    else:
        raise ValueError("provide --domains (from --work-dir) or --inputs")
    if len(input_paths) < 1:
        raise ValueError("at least one adapter input is required")
    if args.method not in ("linear", "ties", "dare"):
        raise ValueError(f"unsupported merge method `{args.method}`")
    if not (0.0 < args.density <= 1.0):
        raise ValueError("--density must be in (0, 1]")
    if not (0.0 <= args.dropout < 1.0):
        raise ValueError("--dropout must be in [0, 1)")
    if args.weights:
        parts = [part.strip() for part in args.weights.split(",") if part.strip()]
        if len(parts) != len(input_paths):
            raise ValueError(
                f"--weights needs {len(input_paths)} values (one per adapter), got {len(parts)}"
            )
        for part in parts:
            float(part)

    output = (
        resolve_path(root, args.output)
        if args.output
        else work_dir / "merged" / f"merged-{args.method}.safetensors"
    )
    eval_path = (
        resolve_path(root, args.eval_output)
        if args.eval_output
        else output.with_suffix(".eval.json")
    )
    delta_out = resolve_path(root, args.delta_out) if args.delta_out else None
    merge_command = build_lora_merge_command(
        binary=binary,
        adapter_paths=input_paths,
        method=args.method,
        output=output,
        base_model=base_model,
        weights=args.weights,
        no_normalize=args.no_normalize,
        density=args.density,
        dropout=args.dropout,
        seed=args.seed,
        delta_out=delta_out,
    )
    eval_command = (
        None
        if args.skip_eval
        else build_eval_command(
            binary,
            output,
            tokenizer,
            gate_dataset,
            eval_path,
            args.suite,
            args.gate_min_records,
            args.gate_max_loss,
            args.gate_max_ppl,
        )
    )
    report: Dict[str, Any] = {
        "schema": MERGE_SCHEMA,
        "generated_at": utc_now(),
        "dry_run": args.dry_run,
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "binary": binary,
        "method": args.method,
        "weights": args.weights,
        "no_normalize": args.no_normalize,
        "density": args.density,
        "dropout": args.dropout,
        "seed": args.seed,
        "base_model": file_record(base_model, "base_model"),
        "tokenizer": file_record(tokenizer, "tokenizer"),
        "inputs": [
            {**file_record(path, "lora_adapter"), "parsed_domain": path.parent.name}
            for path in input_paths
        ],
        "commands": {
            "merge": merge_command,
            "eval": eval_command,
        },
        "outputs": {
            "merged": file_record(output, "merged_model"),
            "delta": file_record(delta_out, "delta_map") if delta_out else None,
        },
        "evaluation": None,
        "status": "planned",
    }
    if args.dry_run:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    merge_log = output.parent / f"merge-{args.method}.log"
    completed = run_captured_command(merge_command, log_path=merge_log)
    try:
        report["merge_output"] = json.loads(completed.stdout)
    except json.JSONDecodeError:
        report["merge_output"] = None
    report["outputs"]["merged"] = file_record(output, "merged_model")
    if not report["outputs"]["merged"]["exists"]:
        raise RuntimeError(f"merge command did not create output: {output}")
    if delta_out is not None:
        report["outputs"]["delta"] = file_record(delta_out, "delta_map")
    if args.skip_eval:
        report["evaluation"] = {
            "skipped": True,
            "gate": {"passed": False, "violations": ["evaluation gate skipped"]},
        }
    else:
        eval_path.parent.mkdir(parents=True, exist_ok=True)
        summary, result = run_held_out_gate(eval_command, eval_path)
        summary["report"] = file_record(eval_path, "evaluation_report")
        summary["gate_dataset"] = file_record(gate_dataset, "evaluation_dataset")
        summary["command"] = eval_command
        summary["command_text"] = format_command(eval_command)
        summary["exit_code"] = result.returncode
        report["evaluation"] = summary
    report["status"] = "ok"
    report_path = (
        resolve_path(root, args.report)
        if args.report
        else output.parent / f"merge-{args.method}.report.json"
    )
    report["report_path"] = str(report_path)
    write_report(report, report_path)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"Wrote domain merge report: {report_path}")
        print(f"  merged: {output}")
        gate = (
            report["evaluation"].get("gate", {})
            if isinstance(report["evaluation"], dict)
            else {}
        )
        print(f"  gate: {'passed' if gate.get('passed') else 'failed'}")
    if (
        not args.skip_eval
        and not args.allow_gate_failure
        and report["evaluation"]["gate"].get("passed") is not True
    ):
        print("error: merged adapter failed the held-out evaluation gate", file=sys.stderr)
        return 1
    return 0


def run_publish_command(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    binary = binary_path(root, args.binary)
    report_path = resolve_path(root, args.report)
    if not report_path.is_file():
        raise FileNotFoundError(f"domain pipeline report not found: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema") != PIPELINE_SCHEMA:
        raise ValueError("unsupported domain pipeline report schema")
    relays = args.relays or os.environ.get("BITOS_AI_NOSTR_RELAYS", "")
    blossom = args.blossom or os.environ.get("BITOS_AI_BLOSSOM_SERVER", "")
    if not relays.strip():
        raise ValueError("publish requires --relays or BITOS_AI_NOSTR_RELAYS")
    if not blossom.strip():
        raise ValueError("publish requires --blossom or BITOS_AI_BLOSSOM_SERVER")
    selected = (
        set(parse_domain_list(args.domains))
        if args.domains
        else None
    )
    domains = report.get("domains")
    if not isinstance(domains, list) or not domains:
        raise ValueError("domain pipeline report contains no domains")
    nsec = args.nsec or os.environ.get(NSEC_ENV) or os.environ.get("BITOS_NOSTR_NSEC")
    env = os.environ.copy()
    if nsec:
        env[NSEC_ENV] = nsec

    results: List[Dict[str, Any]] = []
    for entry in domains:
        domain = normalize_domain(str(entry.get("domain", "")))
        if selected is not None and domain not in selected:
            continue
        publish = entry.get("publish")
        if not isinstance(publish, dict):
            raise ValueError(f"domain report entry `{domain}` has no publish plan")
        if not args.allow_failed_gate:
            evaluation = entry.get("evaluation")
            gate = evaluation.get("gate") if isinstance(evaluation, dict) else None
            if not isinstance(gate, dict) or gate.get("passed") is not True:
                raise ValueError(
                    f"refusing to publish `{domain}` without a passing held-out gate "
                    "(use --allow-failed-gate only for non-production experiments)"
                )
        adapter = entry.get("outputs", {}).get("adapter")
        if not isinstance(adapter, dict) or not adapter.get("path"):
            raise ValueError(f"domain `{domain}` report has no adapter artifact record")
        adapter_path = Path(str(adapter["path"]))
        if not adapter_path.is_file():
            raise FileNotFoundError(f"adapter artifact missing: {adapter_path}")
        actual_sha = sha256_file(adapter_path)
        if actual_sha != adapter.get("sha256"):
            raise ValueError(
                f"adapter SHA-256 mismatch for {adapter_path}: "
                f"report {adapter.get('sha256')} vs actual {actual_sha}"
            )
        hub_manifest_out = Path(
            str(publish.get("hub_manifest_out") or adapter_path.parent / "hub-manifest.json")
        )
        command = build_lora_publish_command(
            binary=binary,
            adapter_path=adapter_path,
            version=str(publish["version"]),
            license_id=str(publish["license"]),
            provenance=str(publish["provenance"]),
            languages=list(publish.get("languages", [])),
            tags=list(publish.get("tags", [])),
            hub_manifest_out=hub_manifest_out,
            relays=relays,
            blossom=blossom,
        )
        item: Dict[str, Any] = {
            "domain": domain,
            "adapter": str(adapter_path),
            "adapter_sha256": actual_sha,
            "command": command,
            "command_text": format_command(command),
            "hub_manifest_out": str(hub_manifest_out),
        }
        if args.dry_run:
            item["dry_run"] = True
            item["nsec_provided"] = bool(nsec)
            results.append(item)
            continue
        completed = run_captured_command(
            command,
            log_path=hub_manifest_out.with_suffix(".publish.log"),
            env=env,
        )
        item["exit_code"] = completed.returncode
        if hub_manifest_out.is_file():
            hub_manifest = json.loads(hub_manifest_out.read_text(encoding="utf-8"))
            item["hub_manifest"] = file_record(hub_manifest_out, "hub_manifest")
            item["published_files"] = hub_manifest.get("files", [])
        results.append(item)

    output = {
        "schema": PUBLISH_SCHEMA,
        "generated_at": utc_now(),
        "dry_run": args.dry_run,
        "report": str(report_path),
        "nsec_provided": bool(nsec),
        "results": results,
    }
    if not results:
        raise ValueError("no matching domain adapters selected for publishing")
    if args.dry_run:
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0
    if args.json:
        print(json.dumps(output, ensure_ascii=False, indent=2))
    else:
        for item in results:
            print(
                f"Published LoRA adapter {item['domain']} "
                f"sha256={item['adapter_sha256'][:12]} manifest={item['hub_manifest_out']}"
            )
    return 0


def self_test() -> int:
    assert normalize_domain("garden") == "garden"
    assert normalize_domain("live-commerce") == "live_commerce"
    assert normalize_domain("market") == "marketplace"
    assert normalize_domain("farm") == "livestock"
    assert normalize_domain("general-instruct") == "general_instruct"
    assert normalize_domain("thai-lao") == "thai_lao"
    assert domain_model_id("live_commerce") == "bitos-seed-live-commerce"
    assert global_domain_id("garden") == "bitoslabs/bitos-seed-garden"
    assert parse_domain_list("garden,farmer") == ["garden", "farmer"]
    assert parse_domain_list("all") == list(DOMAIN_MODEL_IDS)
    for bad in ("unknown", "bitos-seed"):
        try:
            normalize_domain(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected unknown domain to be rejected: {bad}")

    train_cmd = build_lora_train_command(
        binary="/tmp/bitos-ai",
        config_path=None,
        pass_preset=True,
        tier="nano",
        base_model=Path("/tmp/base.safetensors"),
        sft_data=Path("/tmp/garden.jsonl"),
        tokenizer=Path("/tmp/tokenizer.json"),
        adapter_out=Path("/tmp/garden.btla"),
        merged_out=Path("/tmp/garden-merged.safetensors"),
        adapter_id="bitos-seed-garden",
        max_steps=5,
        lr=1e-4,
        min_lr=1e-5,
        warmup_steps=2,
        rank=8,
        alpha=16.0,
        dropout=0.0,
        target_modules="q_proj,k_proj,v_proj,o_proj",
    )
    assert train_cmd[1:3] == ["train", "--stage"] and "sft" in train_cmd
    assert "--resume" in train_cmd and "--lora-rank" in train_cmd
    assert "--adapter-out" in train_cmd and "--adapter-id" in train_cmd
    assert "--preset" in train_cmd and "nano" in train_cmd
    assert "--eval-every-steps" in train_cmd and "0" in train_cmd
    tier_cmd = build_lora_train_command(
        binary="/tmp/bitos-ai",
        config_path=Path("/tmp/configs/bitos-seed-mini.toml"),
        pass_preset=False,
        tier="mini",
        base_model=Path("/tmp/base.safetensors"),
        sft_data=Path("/tmp/garden.jsonl"),
        tokenizer=Path("/tmp/tokenizer.json"),
        adapter_out=Path("/tmp/garden.btla"),
        merged_out=Path("/tmp/garden-merged.safetensors"),
        adapter_id="bitos-seed-garden",
        max_steps=5,
        lr=1e-4,
        min_lr=1e-5,
        warmup_steps=2,
        rank=8,
        alpha=16.0,
        dropout=0.0,
        target_modules="q_proj",
    )
    assert tier_cmd[1:3] == ["--config", "/tmp/configs/bitos-seed-mini.toml"]
    assert "--preset" not in tier_cmd

    publish_cmd = build_lora_publish_command(
        binary="/tmp/bitos-ai",
        adapter_path=Path("/tmp/garden.btla"),
        version="0.1.0",
        license_id="Apache-2.0",
        provenance="test provenance",
        languages=["en", "lo", "th"],
        tags=["bitos-seed", "lora", "domain", "garden"],
        hub_manifest_out=Path("/tmp/hub-garden.json"),
        relays="wss://relay.example",
        blossom="http://127.0.0.1:9095",
    )
    assert publish_cmd[1:3] == ["lora", "publish"]
    assert "--nsec" not in publish_cmd
    assert "secret-nsec" not in " ".join(publish_cmd)

    merge_cmd = build_lora_merge_command(
        binary="/tmp/bitos-ai",
        adapter_paths=[Path("/tmp/a.btla"), Path("/tmp/b.btla")],
        method="ties",
        output=Path("/tmp/merged.safetensors"),
        base_model=Path("/tmp/base.safetensors"),
        weights="0.6,0.4",
        no_normalize=True,
        density=0.2,
        dropout=0.9,
        seed=42,
        delta_out=Path("/tmp/delta.safetensors"),
    )
    assert merge_cmd[1:3] == ["lora", "merge"]
    assert "/tmp/a.btla,/tmp/b.btla" in merge_cmd
    assert "--base-model" in merge_cmd and "--delta-out" in merge_cmd

    sample_eval = {
        "gate": {
            "passed": True,
            "held_out": {
                "by_domain": {
                    "farm": {
                        "samples": 2,
                        "reference_tokens": 100,
                        "mean_nll": 9.5,
                        "perplexity": 13359.7,
                    }
                }
            },
        }
    }
    metrics = extract_domain_metrics(sample_eval, "livestock")
    assert metrics and metrics["group"] == "farm" and metrics["mean_nll"] == 9.5
    assert extract_domain_metrics(sample_eval, "garden") is None
    tags = default_domain_tags("garden", ["en", "lo", "th"])
    assert tags == ["bitos-seed", "lora", "domain", "garden", "en", "lo", "th"]

    with tempfile.TemporaryDirectory(prefix="bitos-seed-domain-selftest-") as tmp:
        tmp_dir = Path(tmp)
        sft_path = tmp_dir / "garden.jsonl"
        sft_path.write_text(
            json.dumps(
                {
                    "messages": [
                        {"role": "system", "content": "s"},
                        {"role": "user", "content": "u"},
                        {"role": "assistant", "content": "a"},
                    ],
                    "metadata": {"domain": "garden", "language": "lo"},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        info = inspect_sft_domain(sft_path, "garden")
        assert info["records"] == 1 and info["languages"] == ["lo"]
        bad_path = tmp_dir / "bad.jsonl"
        bad_path.write_text('{"messages": [{"role": "user", "content": "u"}]}\n', encoding="utf-8")
        try:
            inspect_sft_domain(bad_path, "garden")
        except ValueError:
            pass
        else:
            raise AssertionError("expected missing assistant message to be rejected")

    print("seed_domain_pipeline self-test OK: domains=" + ",".join(DOMAIN_MODEL_IDS))
    return 0


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--binary", default=None)
    parser.add_argument("--tier", choices=sorted(TIER_CONFIGS), default="nano")
    parser.add_argument("--config", default=None, help="Override model config TOML")
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--skip-dataset", action="store_true")


def add_eval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--gate-dataset", default=None)
    parser.add_argument("--suite", default="ppl")
    parser.add_argument("--gate-min-records", type=int, default=12)
    parser.add_argument("--gate-max-loss", type=float, default=None)
    parser.add_argument("--gate-max-ppl", type=float, default=None)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--allow-gate-failure", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser(
        "run", help="Train per-domain LoRA adapters, merge, gate, and plan publish"
    )
    run.add_argument("--domains", default="all", help="Comma list or `all`")
    run.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    run.add_argument("--work-dir", default=None)
    run.add_argument("--version", default="0.1.0")
    run.add_argument("--license", default=DEFAULT_LICENSE)
    run.add_argument("--provenance", default=None)
    run.add_argument("--lora-rank", type=int, default=8)
    run.add_argument("--lora-alpha", type=float, default=None)
    run.add_argument("--lora-dropout", type=float, default=0.0)
    run.add_argument("--lora-target-modules", default="q_proj,k_proj,v_proj,o_proj")
    run.add_argument("--max-steps", type=int, default=50)
    run.add_argument("--lr", type=float, default=1e-4)
    run.add_argument("--min-lr", type=float, default=None)
    run.add_argument("--warmup-steps", type=int, default=10)
    run.add_argument("--skip-train", action="store_true")
    run.add_argument("--relays", default="")
    run.add_argument("--blossom", default="")
    run.add_argument("--report", default=None)
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--json", action="store_true")
    add_eval_args(run)
    add_common_args(run)
    run.set_defaults(func=run_domains_command)

    merge = subparsers.add_parser(
        "merge", help="Merge domain adapters with Linear/TIES/DARE and evaluate"
    )
    merge.add_argument("--inputs", default=None, help="Comma-separated .btla paths")
    merge.add_argument("--domains", default=None, help="Domains from --work-dir adapters")
    merge.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    merge.add_argument("--work-dir", default=None)
    merge.add_argument("--output", default=None)
    merge.add_argument("--delta-out", default=None)
    merge.add_argument("--eval-output", default=None)
    merge.add_argument("--report", default=None)
    merge.add_argument(
        "--method", choices=("linear", "ties", "dare"), default="linear"
    )
    merge.add_argument("--weights", default=None)
    merge.add_argument("--no-normalize", action="store_true")
    merge.add_argument("--density", type=float, default=0.2)
    merge.add_argument("--dropout", type=float, default=0.9)
    merge.add_argument("--seed", type=int, default=42)
    merge.add_argument("--dry-run", action="store_true")
    merge.add_argument("--json", action="store_true")
    add_eval_args(merge)
    add_common_args(merge)
    merge.set_defaults(func=run_merge_command)

    publish = subparsers.add_parser(
        "publish", help="Publish gated domain adapters from a pipeline report"
    )
    publish.add_argument("--report", required=True)
    publish.add_argument("--relays", default="")
    publish.add_argument("--blossom", default="")
    publish.add_argument("--nsec", default=None, help="Prefer env; never printed")
    publish.add_argument("--domains", default=None)
    publish.add_argument("--allow-failed-gate", action="store_true")
    publish.add_argument("--dry-run", action="store_true")
    publish.add_argument("--json", action="store_true")
    publish.add_argument("--root", type=Path, default=ROOT)
    publish.add_argument("--binary", default=None)
    publish.set_defaults(func=run_publish_command)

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
