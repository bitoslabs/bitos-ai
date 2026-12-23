#!/usr/bin/env python3
"""BitOS Seed tier tokenizer/data pipeline + benchmark harness (MODEL_FAMILY_PLAN Phase 2).

Drives the larger tier configs (`configs/bitos-seed-{mini,small,base}.toml`)
through the full local pipeline with one reproducible command:

  1. Build/verify the canonical BitOS Seed dataset package (`data/bitos_seed/v0.1`).
  2. Reuse or train the 32K multilingual tokenizer (`--retrain-tokenizer` to rebuild).
  3. Prepare the tier's mmap token shard from `train/pretrain.txt` (or use
     `train/sft_train.jsonl` with `--stage sft`).
  4. Smoke-train / train a checkpoint with the tier config (without `--preset`).
  5. Benchmark the checkpoint across device backends (`cpu`, `metal`, ...) with
     `bitos-ai bench --json` and write a JSON provenance/telemetry report.

The script is stdlib-only (Python 3.9 compatible) and supports `--dry-run` and
`--self-test` so the plan and config math can be verified offline.

Examples:
  python3 scripts/seed_tier_pipeline.py --self-test
  python3 scripts/seed_tier_pipeline.py plan --tier mini
  python3 scripts/seed_tier_pipeline.py run --tier mini \\
      --binary target/release/bitos-ai --max-steps 20 --backends cpu
  python3 scripts/seed_tier_pipeline.py bench --tier base \\
      --model data/checkpoints/bitos-seed-base.safetensors \\
      --binary target/release/bitos-ai --backends cpu,metal
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]

TIER_INFO: Dict[str, Dict[str, Any]] = {
    "mini": {
        "config": "configs/bitos-seed-mini.toml",
        "expected_params": 30_075_200,
        "params_range": (28_000_000, 32_000_000),
    },
    "small": {
        "config": "configs/bitos-seed-small.toml",
        "expected_params": 50_055_552,
        "params_range": (48_000_000, 52_000_000),
    },
    "base": {
        "config": "configs/bitos-seed-base.toml",
        "expected_params": 125_264_640,
        "params_range": (120_000_000, 130_000_000),
    },
}

ALLOWED_BACKENDS = ("auto", "cpu", "metal", "cuda", "wgpu", "candle", "burn")
FFN_MULTIPLE_OF = 256


def parse_toml_value(raw: str) -> Any:
    value = raw.strip()
    lower = value.lower()
    if lower in ("true", "false"):
        return lower == "true"
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    try:
        if any(ch in lower for ch in (".", "e")):
            return float(value)
        return int(value)
    except ValueError:
        return value


def parse_model_table(text: str) -> Dict[str, Any]:
    """Parse the `[model]` table from a config TOML file without third-party deps."""
    section: Optional[str] = None
    model: Dict[str, Any] = {}
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue
        if section != "model" or "=" not in line:
            continue
        key, value = line.split("=", 1)
        model[key.strip()] = parse_toml_value(value)
    return model


def swiglu_hidden_dim(d_model: int, multiple_of: int = FFN_MULTIPLE_OF) -> int:
    raw = (8 * d_model) // 3
    if multiple_of <= 1:
        return raw
    return ((raw + multiple_of - 1) // multiple_of) * multiple_of


def estimate_param_count(model: Dict[str, Any]) -> int:
    """Mirror `bitos_ai_model::ModelConfig::estimated_param_count`."""
    vocab = int(model["vocab_size"])
    d_model = int(model["d_model"])
    n_layers = int(model["n_layers"])
    n_heads = int(model["n_heads"])
    n_kv_heads = int(model["n_kv_heads"])
    tie = bool(model["tie_embeddings"])
    head_dim = d_model // n_heads
    kv_dim = n_kv_heads * head_dim
    embed = vocab * d_model
    lm_head = 0 if tie else embed
    attn_per_layer = 2 * d_model * d_model + 2 * d_model * kv_dim
    ffn_per_layer = 3 * d_model * swiglu_hidden_dim(d_model)
    norms_per_layer = 2 * d_model
    return (
        embed
        + lm_head
        + n_layers * (attn_per_layer + ffn_per_layer + norms_per_layer)
        + d_model
    )


def validate_model_dims(model: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    required = [
        "vocab_size",
        "d_model",
        "n_layers",
        "n_heads",
        "n_kv_heads",
        "max_seq_len",
        "tie_embeddings",
    ]
    for key in required:
        if key not in model:
            errors.append(f"missing [model].{key}")
    if errors:
        return errors
    d_model = int(model["d_model"])
    n_heads = int(model["n_heads"])
    n_kv_heads = int(model["n_kv_heads"])
    if d_model <= 0 or n_heads <= 0 or n_kv_heads <= 0:
        errors.append("d_model/n_heads/n_kv_heads must be > 0")
        return errors
    if n_kv_heads > n_heads or n_heads % n_kv_heads != 0:
        errors.append("n_heads must be a positive multiple of n_kv_heads")
    if d_model % n_heads != 0:
        errors.append("d_model must be divisible by n_heads")
    elif (d_model // n_heads) % 2 != 0:
        errors.append("head_dim must be even for RoPE")
    if int(model["n_layers"]) <= 0 or int(model["max_seq_len"]) <= 0:
        errors.append("n_layers/max_seq_len must be > 0")
    return errors


def load_tier_config(tier: str, root: Path = ROOT) -> Tuple[Path, Dict[str, Any], int]:
    if tier not in TIER_INFO:
        raise ValueError(f"unknown tier `{tier}` (expected {', '.join(TIER_INFO)})")
    path = root / TIER_INFO[tier]["config"]
    if not path.is_file():
        raise FileNotFoundError(f"tier config not found: {path}")
    model = parse_model_table(path.read_text(encoding="utf-8"))
    errors = validate_model_dims(model)
    if errors:
        raise ValueError(f"{path}: " + "; ".join(errors))
    params = estimate_param_count(model)
    expected = int(TIER_INFO[tier]["expected_params"])
    if params != expected:
        raise ValueError(
            f"{path}: estimated {params:,} params, expected {expected:,} for `{tier}`"
        )
    low, high = TIER_INFO[tier]["params_range"]
    if not low <= params <= high:
        raise ValueError(f"{path}: params {params:,} outside target range {low:,}..{high:,}")
    return path, model, params


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_info(path: Path) -> Dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.is_file(),
        "bytes": path.stat().st_size if path.is_file() else None,
        "sha256": sha256_file(path) if path.is_file() else None,
    }


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_tokenizer_command(
    binary: str,
    corpus: Path,
    vocab_size: int,
    output: Path,
) -> List[str]:
    return [
        binary,
        "tokenizer",
        "train",
        "--input",
        str(corpus),
        "--vocab-size",
        str(vocab_size),
        "--output",
        str(output),
    ]


def build_data_prepare_command(
    binary: str,
    input_path: Path,
    output_dir: Path,
    tokenizer: Path,
    langs: str = "en,th,lo",
    dedup: str = "minhash",
) -> List[str]:
    return [
        binary,
        "data",
        "prepare",
        "--input",
        str(input_path),
        "--output",
        str(output_dir),
        "--tokenizer",
        str(tokenizer),
        "--lang",
        langs,
        "--dedup",
        dedup,
    ]


def build_train_command(
    binary: str,
    tier_config: Path,
    stage: str,
    data_path: Path,
    tokenizer: Path,
    output: Path,
    *,
    max_steps: int,
    batch_size: int,
    lr: float,
    warmup_steps: int,
    seed: Optional[int] = None,
) -> List[str]:
    command = [
        binary,
        "--config",
        str(tier_config),
        "train",
        "--stage",
        stage,
        "--data",
        str(data_path),
        "--tokenizer",
        str(tokenizer),
        "--max-steps",
        str(max_steps),
        "--batch-size",
        str(batch_size),
        "--grad-accum-steps",
        "1",
        "--lr",
        str(lr),
        "--warmup-steps",
        str(warmup_steps),
        "--eval-every-steps",
        "0",
        "--output",
        str(output),
    ]
    if seed is not None:
        command.extend(["--seed", str(seed)])
    return command


def build_bench_command(
    binary: str,
    config_path: Path,
    tokenizer: Path,
    model: Path,
    prompt_tokens: int,
    output_tokens: int,
) -> List[str]:
    return [
        binary,
        "--config",
        str(config_path),
        "bench",
        str(model),
        "--tokenizer",
        str(tokenizer),
        "--prompt-tokens",
        str(prompt_tokens),
        "--output-tokens",
        str(output_tokens),
        "--json",
    ]


def write_backend_config(tier_config: Path, backend: str, out_dir: Path) -> Path:
    if backend not in ALLOWED_BACKENDS:
        raise ValueError(
            f"unsupported backend `{backend}` (expected {', '.join(ALLOWED_BACKENDS)})"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"bench-{backend}.toml"
    base = tier_config.read_text(encoding="utf-8")
    if any(
        line.split("#", 1)[0].strip() == "[device]" for line in base.splitlines()
    ):
        raise ValueError(f"tier config {tier_config} already has [device]; cannot override")
    content = (
        base.rstrip()
        + f'\n\n[device]\nbackend = "{backend}"\ndtype = "f32"\nthreads = 0\n'
    )
    target.write_text(content, encoding="utf-8")
    return target


def format_command(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in command)


def run_command(
    command: Sequence[str],
    *,
    dry_run: bool = False,
    capture_stdout: bool = False,
    log_path: Optional[Path] = None,
) -> subprocess.CompletedProcess:
    print(f"+ {format_command(command)}", file=sys.stderr, flush=True)
    if dry_run:
        return subprocess.CompletedProcess(list(command), 0, "", "")
    if capture_stdout:
        result = subprocess.run(
            list(command), text=True, capture_output=True, check=False
        )
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(
                result.stdout + ("\n--- stderr ---\n" + result.stderr if result.stderr else ""),
                encoding="utf-8",
            )
        if result.returncode != 0:
            raise RuntimeError(
                f"command failed with exit code {result.returncode}: "
                f"{format_command(command)}\n{result.stderr.strip()}"
            )
        return result
    result = subprocess.run(list(command), check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed with exit code {result.returncode}: "
            f"{format_command(command)}"
        )
    return result


def ensure_dataset(
    root: Path,
    source: Path,
    dataset_dir: Path,
    *,
    dry_run: bool,
) -> List[str]:
    pretrain = dataset_dir / "train" / "pretrain.txt"
    if pretrain.is_file():
        return []
    if not source.is_dir():
        raise FileNotFoundError(
            f"dataset package {dataset_dir} missing and source pack {source} not found"
        )
    command = [
        sys.executable,
        str(root / "scripts" / "build_bitos_seed_dataset.py"),
        "--source",
        str(source),
        "--out",
        str(dataset_dir),
    ]
    run_command(command, dry_run=dry_run)
    return [format_command(command)]


def ensure_tokenizer(
    binary: str,
    corpus: Path,
    tokenizer: Path,
    vocab_size: int,
    *,
    retrain: bool,
    dry_run: bool,
) -> Optional[str]:
    if tokenizer.is_file() and not retrain:
        return None
    if not corpus.is_file():
        raise FileNotFoundError(f"tokenizer corpus not found: {corpus}")
    tokenizer.parent.mkdir(parents=True, exist_ok=True)
    command = build_tokenizer_command(binary, corpus, vocab_size, tokenizer)
    run_command(command, dry_run=dry_run)
    return format_command(command)


def ensure_shard(
    binary: str,
    dataset_dir: Path,
    shard_dir: Path,
    tokenizer: Path,
    *,
    dry_run: bool,
) -> Optional[str]:
    shard = shard_dir / "train.bin"
    if shard.is_file():
        return None
    pretrain = dataset_dir / "train" / "pretrain.txt"
    if not pretrain.is_file():
        raise FileNotFoundError(f"dataset pretrain text not found: {pretrain}")
    command = build_data_prepare_command(binary, pretrain, shard_dir, tokenizer)
    run_command(command, dry_run=dry_run)
    return format_command(command)


def run_bench_matrix(
    binary: str,
    tier_config: Path,
    tokenizer: Path,
    model: Path,
    backends: Sequence[str],
    prompt_tokens: int,
    output_tokens: int,
    work_dir: Path,
    *,
    dry_run: bool,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for backend in backends:
        backend_config = write_backend_config(tier_config, backend, work_dir / "configs")
        command = build_bench_command(
            binary, backend_config, tokenizer, model, prompt_tokens, output_tokens
        )
        entry: Dict[str, Any] = {
            "backend": backend,
            "config": str(backend_config),
            "command": format_command(command),
            "ok": False,
        }
        if dry_run:
            entry["ok"] = True
            entry["dry_run"] = True
            results.append(entry)
            continue
        started = time.monotonic()
        try:
            result = run_command(
                command,
                capture_stdout=True,
                log_path=work_dir / "logs" / f"bench-{backend}.log",
            )
            entry["elapsed_s"] = round(time.monotonic() - started, 3)
            payload = json.loads(result.stdout)
            entry["ok"] = True
            entry["result"] = payload
        except Exception as exc:  # noqa: BLE001 - report per-backend failures
            entry["elapsed_s"] = round(time.monotonic() - started, 3)
            entry["error"] = str(exc)
        results.append(entry)
    return results


def make_report(
    *,
    tier: str,
    tier_config: Path,
    model_cfg: Dict[str, Any],
    expected_params: int,
    binary: str,
    tokenizer: Path,
    dataset_dir: Path,
    stage: str,
    data_path: Path,
    model_path: Path,
    max_steps: int,
    batch_size: int,
    backends: Sequence[str],
    bench_results: List[Dict[str, Any]],
    actions: List[str],
    dry_run: bool,
) -> Dict[str, Any]:
    return {
        "schema": "bitos-ai.seed-tier-pipeline.v1",
        "generated_at": utc_now(),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "dry_run": dry_run,
        "tier": tier,
        "tier_config": file_info(tier_config),
        "model_config": model_cfg,
        "ffn_dim_auto": swiglu_hidden_dim(int(model_cfg["d_model"])),
        "expected_params": expected_params,
        "binary": binary,
        "stage": stage,
        "train": {
            "max_steps": max_steps,
            "batch_size": batch_size,
            "eval_every_steps": 0,
        },
        "tokenizer": file_info(tokenizer),
        "dataset": {
            "dir": str(dataset_dir),
            "pretrain": file_info(dataset_dir / "train" / "pretrain.txt"),
            "sft_train": file_info(dataset_dir / "train" / "sft_train.jsonl"),
            "evaluation": file_info(dataset_dir / "evaluation" / "seed_eval.jsonl"),
        },
        "data": file_info(data_path),
        "model": file_info(model_path),
        "backends": list(backends),
        "benchmarks": bench_results,
        "actions": actions,
    }


def resolve_path(root: Path, raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else root / path


def add_common_args(parser: argparse.ArgumentParser) -> None:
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
    parser.add_argument(
        "--tier-config",
        default=None,
        help="Override tier config path (default: configs/bitos-seed-<tier>.toml)",
    )


def binary_path(root: Path, raw: Optional[str]) -> str:
    if raw:
        path = resolve_path(root, raw)
        return str(path)
    return str(root / "target" / "release" / "bitos-ai")


def run_plan(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    tier_config, model_cfg, params = load_tier_config(args.tier, root)
    if args.tier_config:
        tier_config = resolve_path(root, args.tier_config)
        model_cfg = parse_model_table(tier_config.read_text(encoding="utf-8"))
        errors = validate_model_dims(model_cfg)
        if errors:
            raise SystemExit(f"{tier_config}: " + "; ".join(errors))
        params = estimate_param_count(model_cfg)
    tokenizer = resolve_path(root, args.tokenizer)
    dataset_dir = resolve_path(root, args.dataset)
    work_dir = resolve_path(root, args.work_dir)
    binary = binary_path(root, args.binary)
    shard_dir = work_dir / "shard"
    data_path = (
        shard_dir / "train.bin"
        if args.stage == "pretrain"
        else dataset_dir / "train" / "sft_train.jsonl"
    )
    model_path = resolve_path(root, args.model) if args.model else work_dir / "model.safetensors"
    train_command = build_train_command(
        binary,
        tier_config,
        args.stage,
        data_path,
        tokenizer,
        model_path,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
    )
    plan = {
        "schema": "bitos-ai.seed-tier-pipeline-plan.v1",
        "tier": args.tier,
        "model_config": model_cfg,
        "ffn_dim_auto": swiglu_hidden_dim(int(model_cfg["d_model"])),
        "expected_params": params,
        "tier_config": str(tier_config),
        "tokenizer": str(tokenizer),
        "dataset_dir": str(dataset_dir),
        "shard_dir": str(shard_dir),
        "data_path": str(data_path),
        "model_path": str(model_path),
        "train_command": format_command(train_command),
        "bench_backends": list(args.backends),
        "bench_commands": [
            format_command(
                build_bench_command(
                    binary,
                    work_dir / "configs" / f"bench-{backend}.toml",
                    tokenizer,
                    model_path,
                    args.bench_prompt_tokens,
                    args.bench_output_tokens,
                )
            )
            for backend in args.backends
        ],
    }
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    return 0


def run_pipeline(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    tier_config, model_cfg, params = load_tier_config(args.tier, root)
    tokenizer = resolve_path(root, args.tokenizer)
    dataset_dir = resolve_path(root, args.dataset)
    source_dir = resolve_path(root, args.source)
    corpus = resolve_path(root, args.corpus)
    work_dir = resolve_path(root, args.work_dir)
    binary = binary_path(root, args.binary)
    model_path = resolve_path(root, args.model) if args.model else work_dir / "model.safetensors"
    actions: List[str] = []

    if not args.dry_run:
        work_dir.mkdir(parents=True, exist_ok=True)

    actions.extend(ensure_dataset(root, source_dir, dataset_dir, dry_run=args.dry_run))
    tokenizer_action = ensure_tokenizer(
        binary,
        corpus,
        tokenizer,
        args.vocab_size,
        retrain=args.retrain_tokenizer,
        dry_run=args.dry_run,
    )
    if tokenizer_action:
        actions.append(tokenizer_action)

    if args.stage == "pretrain":
        shard_dir = work_dir / "shard"
        shard_action = ensure_shard(
            binary,
            dataset_dir,
            shard_dir,
            tokenizer,
            dry_run=args.dry_run,
        )
        if shard_action:
            actions.append(shard_action)
        data_path = shard_dir / "train.bin"
    else:
        data_path = dataset_dir / "train" / "sft_train.jsonl"

    if not args.skip_train:
        train_command = build_train_command(
            binary,
            tier_config,
            args.stage,
            data_path,
            tokenizer,
            model_path,
            max_steps=args.max_steps,
            batch_size=args.batch_size,
            lr=args.lr,
            warmup_steps=args.warmup_steps,
        )
        log_path = work_dir / "logs" / f"train-{args.stage}.log"
        if not args.dry_run:
            log_path.parent.mkdir(parents=True, exist_ok=True)
        action = run_command(train_command, dry_run=args.dry_run, log_path=log_path)
        actions.append(format_command(train_command))
        if not args.dry_run and getattr(action, "stdout", None):
            print(action.stdout)
    elif not args.dry_run and not model_path.is_file():
        raise SystemExit(
            f"--skip-train requested but model checkpoint not found: {model_path}"
        )

    bench_results: List[Dict[str, Any]] = []
    if not args.skip_bench:
        bench_results = run_bench_matrix(
            binary,
            tier_config,
            tokenizer,
            model_path,
            args.backends,
            args.bench_prompt_tokens,
            args.bench_output_tokens,
            work_dir,
            dry_run=args.dry_run,
        )

    report = make_report(
        tier=args.tier,
        tier_config=tier_config,
        model_cfg=model_cfg,
        expected_params=params,
        binary=binary,
        tokenizer=tokenizer,
        dataset_dir=dataset_dir,
        stage=args.stage,
        data_path=data_path,
        model_path=model_path,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        backends=args.backends,
        bench_results=bench_results,
        actions=actions,
        dry_run=args.dry_run,
    )
    report_path = (
        resolve_path(root, args.report)
        if args.report
        else work_dir / "pipeline-report.json"
    )
    if not args.dry_run:
        report_path.parent.mkdir(parents=True, exist_ok=True)
    report["report_path"] = str(report_path)
    if not args.dry_run:
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Pipeline report: {report_path}")
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    failed = [entry for entry in bench_results if not entry.get("ok")]
    if failed and not args.allow_bench_failures:
        print(
            "benchmark failures: "
            + ", ".join(str(entry.get("backend")) for entry in failed),
            file=sys.stderr,
        )
        return 1
    return 0


def run_bench_only(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    tier_config, model_cfg, params = load_tier_config(args.tier, root)
    binary = binary_path(root, args.binary)
    model_path = resolve_path(root, args.model)
    if not model_path.is_file() and not args.dry_run:
        raise SystemExit(f"model checkpoint not found: {model_path}")
    work_dir = resolve_path(root, args.work_dir)
    bench_results = run_bench_matrix(
        binary,
        tier_config,
        resolve_path(root, args.tokenizer),
        model_path,
        args.backends,
        args.bench_prompt_tokens,
        args.bench_output_tokens,
        work_dir,
        dry_run=args.dry_run,
    )
    report = {
        "schema": "bitos-ai.seed-tier-benchmark.v1",
        "generated_at": utc_now(),
        "tier": args.tier,
        "tier_config": file_info(tier_config),
        "model_config": model_cfg,
        "expected_params": params,
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "tokenizer": file_info(resolve_path(root, args.tokenizer)),
        "model": file_info(model_path),
        "benchmarks": bench_results,
    }
    output = resolve_path(root, args.output) if args.output else work_dir / "benchmark-report.json"
    if not args.dry_run:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    failed = [entry for entry in bench_results if not entry.get("ok")]
    if failed and not args.allow_bench_failures:
        return 1
    return 0


def self_test() -> int:
    for tier, info in TIER_INFO.items():
        path, model, params = load_tier_config(tier)
        assert path.name == f"bitos-seed-{tier}.toml"
        assert params == info["expected_params"]
        low, high = info["params_range"]
        assert low <= params <= high
        assert swiglu_hidden_dim(int(model["d_model"])) > 0
        assert validate_model_dims(model) == []

    sample = parse_model_table(
        '[device]\nbackend = "cpu"\n[model]\nvocab_size = 1000\n'
        'd_model = 64\nn_layers = 2\nn_heads = 4\nn_kv_heads = 2\n'
        "max_seq_len = 128\nrope_theta = 10000.0\ntie_embeddings = false\n"
    )
    assert sample["d_model"] == 64 and sample["tie_embeddings"] is False
    assert sample["rope_theta"] == 10000.0
    assert swiglu_hidden_dim(320) == 1024
    assert swiglu_hidden_dim(384) == 1024
    assert swiglu_hidden_dim(768) == 2048

    binary = "/tmp/bitos-ai"
    cfg = ROOT / "configs" / "bitos-seed-mini.toml"
    train_cmd = build_train_command(
        binary,
        cfg,
        "pretrain",
        Path("data/shards/train.bin"),
        Path("data/tokenizer_lao.json"),
        Path("data/model.safetensors"),
        max_steps=5,
        batch_size=2,
        lr=3e-4,
        warmup_steps=2,
    )
    assert "--preset" not in train_cmd
    assert "--config" in train_cmd
    assert "--eval-every-steps" in train_cmd and "0" in train_cmd
    assert "--stage" in train_cmd and "pretrain" in train_cmd
    assert build_data_prepare_command(
        binary, Path("in.txt"), Path("out"), Path("tok.json")
    )[1:3] == ["data", "prepare"]
    assert build_tokenizer_command(
        binary, Path("corpus.txt"), 32000, Path("tok.json")
    )[1:3] == ["tokenizer", "train"]
    bench_cmd = build_bench_command(
        binary, Path("cfg.toml"), Path("tok.json"), Path("model.safetensors"), 16, 8
    )
    assert bench_cmd[1:3] == ["--config", "cfg.toml"]
    assert "--tokenizer" in bench_cmd and "bench" in bench_cmd and "--json" in bench_cmd

    # Backend config override writes a valid [device] section.
    import tempfile

    with tempfile.TemporaryDirectory(prefix="bitos-tier-selftest-") as tmp:
        backend_cfg = write_backend_config(cfg, "cpu", Path(tmp))
        text = backend_cfg.read_text(encoding="utf-8")
        assert "[device]" in text and 'backend = "cpu"' in text
        assert parse_model_table(text)["d_model"] == 320
        try:
            write_backend_config(cfg, "tpu", Path(tmp))
        except ValueError:
            pass
        else:
            raise AssertionError("expected unsupported backend to be rejected")

    print(
        "seed_tier_pipeline self-test OK: "
        + ", ".join(
            f"{tier}={info['expected_params']:,}" for tier, info in TIER_INFO.items()
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan = subparsers.add_parser("plan", help="Print the resolved pipeline plan as JSON")
    plan.add_argument("--tier", choices=sorted(TIER_INFO), required=True)
    plan.add_argument("--stage", choices=("pretrain", "sft"), default="pretrain")
    plan.add_argument("--tokenizer", default="data/tokenizer_lao.json")
    plan.add_argument("--dataset", default="data/bitos_seed/v0.1")
    plan.add_argument("--work-dir", default=None)
    plan.add_argument("--model", default=None)
    plan.add_argument("--max-steps", type=int, default=20)
    plan.add_argument("--batch-size", type=int, default=1)
    plan.add_argument("--lr", type=float, default=3e-4)
    plan.add_argument("--warmup-steps", type=int, default=20)
    plan.add_argument("--backends", nargs="+", default=["cpu"])
    plan.add_argument("--bench-prompt-tokens", type=int, default=16)
    plan.add_argument("--bench-output-tokens", type=int, default=8)
    add_common_args(plan)

    def plan_with_defaults(namespace: argparse.Namespace) -> int:
        if namespace.work_dir is None:
            namespace.work_dir = f"data/seed_tiers/{namespace.tier}"
        return run_plan(namespace)

    plan.set_defaults(func=plan_with_defaults)

    run = subparsers.add_parser("run", help="Run dataset/tokenizer/shard/train/bench stages")
    run.add_argument("--tier", choices=sorted(TIER_INFO), required=True)
    run.add_argument("--stage", choices=("pretrain", "sft"), default="pretrain")
    run.add_argument("--source", default="datasets/lao")
    run.add_argument("--dataset", default="data/bitos_seed/v0.1")
    run.add_argument("--corpus", default="data/corpus/train.txt")
    run.add_argument("--tokenizer", default="data/tokenizer_lao.json")
    run.add_argument("--vocab-size", type=int, default=32000)
    run.add_argument("--retrain-tokenizer", action="store_true")
    run.add_argument("--work-dir", default=None)
    run.add_argument("--model", default=None)
    run.add_argument("--max-steps", type=int, default=20)
    run.add_argument("--batch-size", type=int, default=1)
    run.add_argument("--lr", type=float, default=3e-4)
    run.add_argument("--warmup-steps", type=int, default=20)
    run.add_argument("--backends", nargs="+", default=["cpu"])
    run.add_argument("--bench-prompt-tokens", type=int, default=16)
    run.add_argument("--bench-output-tokens", type=int, default=8)
    run.add_argument("--skip-train", action="store_true")
    run.add_argument("--skip-bench", action="store_true")
    run.add_argument("--allow-bench-failures", action="store_true")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--report", default=None)
    add_common_args(run)

    def _default_work_dir(namespace: argparse.Namespace) -> None:
        if namespace.work_dir is None:
            namespace.work_dir = f"data/seed_tiers/{namespace.tier}"

    def run_with_defaults(namespace: argparse.Namespace) -> int:
        _default_work_dir(namespace)
        return run_pipeline(namespace)

    run.set_defaults(func=run_with_defaults)

    bench = subparsers.add_parser("bench", help="Benchmark a checkpoint across backends")
    bench.add_argument("--tier", choices=sorted(TIER_INFO), required=True)
    bench.add_argument("--model", required=True)
    bench.add_argument("--tokenizer", default="data/tokenizer_lao.json")
    bench.add_argument("--work-dir", default=None)
    bench.add_argument("--output", default=None)
    bench.add_argument("--backends", nargs="+", default=["cpu"])
    bench.add_argument("--bench-prompt-tokens", type=int, default=16)
    bench.add_argument("--bench-output-tokens", type=int, default=8)
    bench.add_argument("--allow-bench-failures", action="store_true")
    bench.add_argument("--dry-run", action="store_true")
    add_common_args(bench)

    def bench_with_defaults(namespace: argparse.Namespace) -> int:
        _default_work_dir(namespace)
        namespace.output = namespace.output or (
            Path(namespace.work_dir) / "benchmark-report.json"
        )
        return run_bench_only(namespace)

    bench.set_defaults(func=bench_with_defaults)

    selftest = subparsers.add_parser("--self-test-check", help=argparse.SUPPRESS)
    selftest.set_defaults(func=lambda _args: self_test())

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if "--self-test" in raw_args:
        return self_test()
    parser = build_parser()
    args = parser.parse_args(raw_args)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
