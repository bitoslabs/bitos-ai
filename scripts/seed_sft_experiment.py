#!/usr/bin/env python3
"""BitOS Seed SFT/LoRA recipe sweep harness (Phase 1 data/model quality).

Runs deterministic candidate recipes from a base checkpoint over the cleaned
BitOS Seed SFT split, evaluates each candidate with the held-out assistant
gate, ranks by NLL/perplexity, and saves the best checkpoint.

Recipes use `name:mode:steps:lr:warmup[:rank:alpha:dropout]` where mode is
`full` or `lora`. The default sweep runs short LoRA candidates; pass `--recipe`
(repeatable) for custom grids.

The script is stdlib-only (Python 3.9 compatible) and supports `--dry-run` and
`--self-test`.

Examples:
  python3 scripts/seed_sft_experiment.py --self-test
  python3 scripts/seed_sft_experiment.py run --base-model data/seed.safetensors \\
      --work-dir data/seed_experiments --gate-min-records 12
  python3 scripts/seed_sft_experiment.py run \\
      --recipe full_10:full:10:5e-5:3 --recipe lora_40:lora:40:5e-5:8:8:16:0 \\
      --work-dir data/seed_experiments --gate-min-records 12
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from seed_checkpoint import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_TOKENIZER,
    TIER_INFO,
    binary_path,
    build_eval_command,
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
    resolve_config,
    run_captured,
    write_json,
)
from seed_tier_pipeline import estimate_param_count  # noqa: E402

SCHEMA = "bitos-ai.seed-sft-experiment.v1"
DEFAULT_WORK_ROOT = "data/seed_experiments"
DEFAULT_RECIPES = (
    "lora_20_lr5e-5:lora:20:5e-5:5:8:16:0",
    "lora_20_lr1e-4:lora:20:1e-4:5:8:16:0",
    "lora_40_lr5e-5:lora:40:5e-5:8:8:16:0",
)
LORA_TARGET_MODULES = "q_proj,k_proj,v_proj,o_proj"
RECIPE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def parse_recipe(raw: str) -> Dict[str, Any]:
    parts = [part.strip() for part in raw.split(":")]
    if len(parts) < 5:
        raise ValueError(
            f"invalid recipe `{raw}` (expected name:mode:steps:lr:warmup[:rank:alpha:dropout])"
        )
    name, mode_raw, steps_raw, lr_raw, warmup_raw = parts[:5]
    if not RECIPE_NAME_RE.match(name):
        raise ValueError(
            f"invalid recipe name `{name}` (use letters, digits, '.', '_', '-')"
        )
    mode = mode_raw.lower()
    if mode in ("full", "sft"):
        mode = "full"
    elif mode == "lora":
        mode = "lora"
    else:
        raise ValueError(f"invalid recipe mode `{mode_raw}` (expected full | lora)")
    try:
        steps = int(steps_raw)
    except ValueError as exc:
        raise ValueError(f"invalid recipe steps `{steps_raw}`") from exc
    if steps <= 0:
        raise ValueError(f"recipe `{name}` steps must be > 0")
    try:
        lr = float(lr_raw)
    except ValueError as exc:
        raise ValueError(f"invalid recipe lr `{lr_raw}`") from exc
    if not (lr > 0.0 and lr != float("inf")):
        raise ValueError(f"recipe `{name}` lr must be finite and > 0")
    try:
        warmup = int(warmup_raw)
    except ValueError as exc:
        raise ValueError(f"invalid recipe warmup `{warmup_raw}`") from exc
    if warmup < 0:
        raise ValueError(f"recipe `{name}` warmup must be >= 0")
    extra = parts[5:]
    recipe: Dict[str, Any] = {
        "name": name,
        "mode": mode,
        "steps": steps,
        "lr": lr,
        "min_lr": lr * 0.1,
        "warmup_steps": warmup,
    }
    if mode == "full":
        if extra:
            raise ValueError(f"full recipe `{name}` does not accept LoRA fields")
    else:
        if len(extra) > 3:
            raise ValueError(
                f"lora recipe `{name}` accepts at most rank:alpha:dropout"
            )
        rank_raw = extra[0] if len(extra) > 0 and extra[0] else "8"
        alpha_raw = extra[1] if len(extra) > 1 and extra[1] else None
        dropout_raw = extra[2] if len(extra) > 2 and extra[2] else "0"
        try:
            rank = int(rank_raw)
            alpha = float(alpha_raw) if alpha_raw is not None else float(rank) * 2.0
            dropout = float(dropout_raw)
        except ValueError as exc:
            raise ValueError(f"invalid LoRA fields in recipe `{name}`") from exc
        if rank <= 0:
            raise ValueError(f"recipe `{name}` lora rank must be > 0")
        if not (alpha > 0.0 and alpha != float("inf")):
            raise ValueError(f"recipe `{name}` lora alpha must be > 0")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"recipe `{name}` lora dropout must be in [0, 1)")
        recipe.update({"lora_rank": rank, "lora_alpha": alpha, "lora_dropout": dropout})
    return recipe


def build_candidate_command(
    *,
    binary: str,
    config_path: Optional[Path],
    pass_preset: bool,
    tier: str,
    base_model: Path,
    train_data: Path,
    tokenizer: Path,
    checkpoint: Path,
    adapter: Optional[Path],
    adapter_id: str,
    recipe: Dict[str, Any],
) -> List[str]:
    if recipe["mode"] == "full":
        return build_sft_stage_command(
            binary=binary,
            config_path=config_path,
            pass_preset=pass_preset,
            tier=tier,
            resume=base_model,
            data_path=train_data,
            tokenizer=tokenizer,
            output=checkpoint,
            max_steps=int(recipe["steps"]),
            lr=float(recipe["lr"]),
            min_lr=float(recipe["min_lr"]),
            warmup_steps=int(recipe["warmup_steps"]),
        )
    if adapter is None:
        raise ValueError("LoRA recipe requires an adapter output path")
    command: List[str] = [binary]
    if config_path is not None:
        command.extend(["--config", str(config_path)])
    command.extend(
        [
            "train",
            "--stage",
            "sft",
            "--resume",
            str(base_model),
            "--data",
            str(train_data),
            "--tokenizer",
            str(tokenizer),
            "--output",
            str(checkpoint),
            "--max-steps",
            str(recipe["steps"]),
            "--lr",
            f"{float(recipe['lr']):g}",
            "--min-lr",
            f"{float(recipe['min_lr']):g}",
            "--warmup-steps",
            str(recipe["warmup_steps"]),
            "--eval-every-steps",
            "0",
            "--lora-rank",
            str(recipe["lora_rank"]),
            "--lora-alpha",
            f"{float(recipe['lora_alpha']):g}",
            "--lora-dropout",
            f"{float(recipe['lora_dropout']):g}",
            "--lora-target-modules",
            LORA_TARGET_MODULES,
            "--adapter-out",
            str(adapter),
            "--adapter-id",
            adapter_id,
        ]
    )
    if pass_preset:
        command.extend(["--preset", tier])
    return command


def select_best(results: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    eligible: List[Dict[str, Any]] = []
    for entry in results:
        if entry.get("status") != "ok":
            continue
        evaluation = entry.get("evaluation")
        if not isinstance(evaluation, dict):
            continue
        gate = evaluation.get("gate")
        held_out = gate.get("held_out") if isinstance(gate, dict) else None
        if not isinstance(held_out, dict):
            continue
        if gate.get("passed") is not True:
            continue
        if not held_out.get("mean_nll"):
            continue
        eligible.append(entry)
    if not eligible:
        return None
    return min(
        eligible,
        key=lambda entry: (
            float(entry["evaluation"]["gate"]["held_out"]["mean_nll"]),
            float(entry["evaluation"]["gate"]["held_out"]["perplexity"]),
            str(entry["name"]),
        ),
    )


def run_sweep(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    dry_run = args.dry_run
    binary = binary_path(root, args.binary)
    base_model = resolve_path(root, args.base_model)
    tokenizer = resolve_path(root, args.tokenizer)
    dataset_dir = resolve_path(root, args.dataset)
    train_data = (
        resolve_path(root, args.train_data)
        if args.train_data
        else dataset_dir / "train" / "sft_train.jsonl"
    )
    gate_dataset = (
        resolve_path(root, args.gate_dataset)
        if args.gate_dataset
        else dataset_dir / "evaluation" / "seed_eval.jsonl"
    )
    work_dir = (
        resolve_path(root, args.work_dir)
        if args.work_dir
        else root / DEFAULT_WORK_ROOT
    )
    if not base_model.is_file():
        raise FileNotFoundError(f"base model not found: {base_model}")
    if base_model.suffix.lower() != ".safetensors":
        raise ValueError("--base-model must be a .safetensors checkpoint")
    if not tokenizer.is_file():
        raise FileNotFoundError(f"tokenizer not found: {tokenizer}")
    if not train_data.is_file():
        raise FileNotFoundError(f"SFT training data not found: {train_data}")
    if not gate_dataset.is_file():
        raise FileNotFoundError(f"gate dataset not found: {gate_dataset}")
    validate_gate_policy(args.gate_min_records, args.gate_max_loss, args.gate_max_ppl)
    recipes = [
        parse_recipe(raw) for raw in (args.recipe or list(DEFAULT_RECIPES))
    ]
    names = [recipe["name"] for recipe in recipes]
    if len(set(names)) != len(names):
        raise ValueError("recipe names must be unique")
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
    base_record = file_record(base_model, "base_model")
    tokenizer_record = file_record(tokenizer, "tokenizer")
    dataset = verify_dataset_package(dataset_dir) if not args.skip_dataset else None

    report_path = (
        resolve_path(root, args.report) if args.report else work_dir / "report.json"
    )
    planned_entries: List[Dict[str, Any]] = []
    for recipe in recipes:
        candidate_dir = work_dir / recipe["name"]
        checkpoint = candidate_dir / "model.safetensors"
        adapter = (
            candidate_dir / "adapter.btla" if recipe["mode"] == "lora" else None
        )
        if not dry_run:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
        if not dry_run and not args.force:
            if checkpoint.exists():
                raise RuntimeError(
                    f"candidate checkpoint already exists: {checkpoint} (use --force to overwrite)"
                )
        adapter_id = "bitos-seed-cand-" + re.sub(
            r"[^a-z0-9-]", "-", recipe["name"].lower()
        ).strip("-")
        if not adapter_id or adapter_id.endswith("-cand-"):
            adapter_id = "bitos-seed-cand"
        train_command = build_candidate_command(
            binary=binary,
            config_path=config_path,
            pass_preset=pass_preset,
            tier=args.tier,
            base_model=base_model,
            train_data=train_data,
            tokenizer=tokenizer,
            checkpoint=checkpoint,
            adapter=adapter,
            adapter_id=adapter_id,
            recipe=recipe,
        )
        eval_path = candidate_dir / "eval.json"
        eval_command = build_eval_command(
            binary,
            checkpoint,
            tokenizer,
            gate_dataset,
            eval_path,
            args.suite,
            args.gate_min_records,
            args.gate_max_loss,
            args.gate_max_ppl,
        )
        planned_entries.append(
            {
                "name": recipe["name"],
                "recipe": recipe,
                "commands": {"train": train_command, "eval": eval_command},
                "paths": {
                    "dir": str(candidate_dir),
                    "checkpoint": str(checkpoint),
                    "adapter": str(adapter) if adapter else None,
                    "train_log": str(candidate_dir / "train.log"),
                    "eval_report": str(eval_path),
                },
                "adapter_id": adapter_id,
            }
        )
    if dry_run:
        plan = {
            "schema": SCHEMA,
            "generated_at": utc_now(),
            "dry_run": True,
            "binary": binary,
            "base_model": base_record,
            "tokenizer": tokenizer_record,
            "model_config": model_config,
            "parameter_count": parameter_count,
            "config_source": config_source,
            "dataset": {
                "manifest": dataset["manifest"] if dataset else None,
                "verified": bool(dataset and dataset.get("verified")),
            },
            "work_dir": str(work_dir),
            "report_path": str(report_path),
            "candidates": planned_entries,
        }
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    work_dir.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []
    actions: List[str] = []
    for planned in planned_entries:
        recipe = planned["recipe"]
        name = planned["name"]
        paths = planned["paths"]
        entry: Dict[str, Any] = {
            "name": name,
            "recipe": recipe,
            "adapter_id": planned["adapter_id"],
            "commands": planned["commands"],
            "paths": paths,
        }
        started = time.monotonic()
        try:
            run_captured(
                planned["commands"]["train"], Path(paths["train_log"])
            )
            actions.append(format_command(planned["commands"]["train"]))
            checkpoint = Path(paths["checkpoint"])
            if not checkpoint.is_file():
                raise RuntimeError(
                    f"candidate `{name}` training did not create {checkpoint}"
                )
            final_meta, _ = load_weights_metadata(checkpoint)
            final_config, _ = load_model_config(
                root,
                checkpoint,
                final_meta,
                str(config_path) if config_path is not None else None,
                args.tier,
            )
            if final_config != model_config:
                raise RuntimeError(
                    f"candidate `{name}` embedded model config differs from base"
                )
            entry["training_metadata"] = extract_training_metadata(
                final_meta, str(base_record["filename"])
            )
            entry["artifacts"] = {
                "checkpoint": file_record(checkpoint, "checkpoint"),
                "adapter": (
                    file_record(Path(paths["adapter"]), "lora_adapter")
                    if paths["adapter"] is not None
                    else None
                ),
            }
            eval_path = Path(paths["eval_report"])
            eval_path.parent.mkdir(parents=True, exist_ok=True)
            summary, result = run_held_out_gate(
                planned["commands"]["eval"], eval_path
            )
            summary["report"] = file_record(eval_path, "evaluation_report")
            summary["gate_dataset"] = file_record(gate_dataset, "evaluation_dataset")
            summary["command"] = planned["commands"]["eval"]
            summary["command_text"] = format_command(planned["commands"]["eval"])
            summary["exit_code"] = result.returncode
            entry["evaluation"] = summary
            entry["status"] = "ok"
        except (RuntimeError, ValueError, OSError) as exc:
            entry["status"] = "failed"
            entry["error"] = str(exc)
        entry["elapsed_s"] = round(time.monotonic() - started, 3)
        entry["metrics"] = (
            {
                "mean_nll": entry["evaluation"]["gate"]["held_out"].get("mean_nll"),
                "perplexity": entry["evaluation"]["gate"]["held_out"].get("perplexity"),
                "gate_passed": entry["evaluation"]["gate"].get("passed"),
            }
            if isinstance(entry.get("evaluation"), dict)
            else None
        )
        results.append(entry)

    best = select_best(results)
    best_path: Optional[Path] = None
    best_info: Optional[Dict[str, Any]] = None
    if best is not None:
        source = Path(best["paths"]["checkpoint"])
        best_path = work_dir / "best.safetensors"
        shutil.copy2(source, best_path)
        best_info = {
            "name": best["name"],
            "recipe": best["recipe"],
            "source_checkpoint": str(source),
            "checkpoint": file_record(best_path, "best_checkpoint"),
            "metrics": best["metrics"],
        }
        if args.promote_to:
            promoted = resolve_path(root, args.promote_to)
            if not args.force and promoted.exists():
                raise RuntimeError(
                    f"promotion target already exists: {promoted} (use --force to overwrite)"
                )
            promoted.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, promoted)
            best_info["promoted_to"] = file_record(promoted, "promoted_checkpoint")

    counts = {
        "candidates": len(results),
        "completed": sum(1 for entry in results if entry.get("status") == "ok"),
        "failed": sum(1 for entry in results if entry.get("status") != "ok"),
        "gate_passed": sum(
            1
            for entry in results
            if entry.get("status") == "ok"
            and entry.get("evaluation", {}).get("gate", {}).get("passed") is True
        ),
        "gate_failed": sum(
            1
            for entry in results
            if entry.get("status") == "ok"
            and entry.get("evaluation", {}).get("gate", {}).get("passed") is not True
        ),
    }
    report = {
        "schema": SCHEMA,
        "generated_at": utc_now(),
        "dry_run": False,
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "binary": binary,
        "base_model": base_record,
        "tokenizer": tokenizer_record,
        "dataset": {
            "dir": str(dataset_dir),
            "manifest": dataset["manifest"] if dataset else None,
            "verified": bool(dataset and dataset.get("verified")),
        },
        "model_config": model_config,
        "parameter_count": parameter_count,
        "config_source": config_source,
        "tier": args.tier,
        "train_data": file_record(train_data, "sft_train"),
        "gate_dataset": file_record(gate_dataset, "evaluation_dataset"),
        "gate": {
            "suite": args.suite,
            "min_records": args.gate_min_records,
            "max_mean_nll": args.gate_max_loss,
            "max_perplexity": args.gate_max_ppl,
        },
        "results": results,
        "best": best_info,
        "summary": counts,
        "actions": actions,
        "work_dir": str(work_dir),
        "report_path": str(report_path),
    }
    if best_info:
        report["summary"]["best_name"] = best_info["name"]
        report["summary"]["best_mean_nll"] = best_info["metrics"]["mean_nll"]
        report["summary"]["best_perplexity"] = best_info["metrics"]["perplexity"]
    write_json(report_path, report)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"Wrote SFT experiment report: {report_path}")
        for entry in results:
            metrics = entry.get("metrics")
            if metrics:
                print(
                    f"  {entry['name']}: {'ok' if entry['status']=='ok' else entry['status']} "
                    f"nll={metrics['mean_nll']:.4f} ppl={metrics['perplexity']:.2f} "
                    f"gate_passed={metrics['gate_passed']} ({entry['elapsed_s']}s)"
                )
            else:
                print(f"  {entry['name']}: failed ({entry.get('error', 'unknown error')})")
        if best_info:
            print(
                f"  best: {best_info['name']} "
                f"nll={best_info['metrics']['mean_nll']:.4f} "
                f"ppl={best_info['metrics']['perplexity']:.2f} "
                f"checkpoint={best_info['checkpoint']['path']}"
            )
    if best is None and not args.allow_gate_failure:
        print(
            "error: no SFT candidate passed the held-out evaluation gate",
            file=sys.stderr,
        )
        return 1
    return 0


def self_test() -> int:
    default_recipes = [parse_recipe(raw) for raw in DEFAULT_RECIPES]
    assert [recipe["name"] for recipe in default_recipes] == [
        "lora_20_lr5e-5",
        "lora_20_lr1e-4",
        "lora_40_lr5e-5",
    ]
    assert all(recipe["mode"] == "lora" for recipe in default_recipes)
    full = parse_recipe("full_10:full:10:5e-5:3")
    assert full["mode"] == "full" and full["steps"] == 10
    assert abs(full["min_lr"] - 5e-6) < 1e-12
    lora = parse_recipe("my_lora:lora:12:1e-4:4:16:32:0.05")
    assert lora["lora_rank"] == 16 and lora["lora_alpha"] == 32.0
    assert abs(lora["lora_dropout"] - 0.05) < 1e-12
    for bad in (
        "missing_fields",
        "bad:mode:10:1e-4:1",
        "bad:full:0:1e-4:1",
        "bad:lora:10:1e-4:1:8:16:0:extra",
        "bad:lora:10:1e-4:1:0",
        "bad/name:full:10:1e-4:1",
        "same:full:10:1e-4:1:8",
    ):
        try:
            parse_recipe(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected invalid recipe to be rejected: {bad}")

    cmd = build_candidate_command(
        binary="/tmp/bitos-ai",
        config_path=None,
        pass_preset=True,
        tier="nano",
        base_model=Path("/tmp/base.safetensors"),
        train_data=Path("/tmp/sft.jsonl"),
        tokenizer=Path("/tmp/tokenizer.json"),
        checkpoint=Path("/tmp/cand.safetensors"),
        adapter=Path("/tmp/cand.btla"),
        adapter_id="bitos-seed-cand-test",
        recipe=lora,
    )
    assert cmd[1:3] == ["train", "--stage"] and "sft" in cmd
    assert "--lora-rank" in cmd and "--adapter-out" in cmd
    assert "--preset" in cmd and "nano" in cmd
    full_cmd = build_candidate_command(
        binary="/tmp/bitos-ai",
        config_path=Path("/tmp/configs/bitos-seed-mini.toml"),
        pass_preset=False,
        tier="mini",
        base_model=Path("/tmp/base.safetensors"),
        train_data=Path("/tmp/sft.jsonl"),
        tokenizer=Path("/tmp/tokenizer.json"),
        checkpoint=Path("/tmp/cand.safetensors"),
        adapter=None,
        adapter_id="unused",
        recipe=full,
    )
    assert full_cmd[1:3] == ["--config", "/tmp/configs/bitos-seed-mini.toml"]
    assert "--lora-rank" not in full_cmd and "--preset" not in full_cmd

    def result(name: str, nll: float, ppl: float, passed: bool) -> Dict[str, Any]:
        return {
            "name": name,
            "status": "ok",
            "evaluation": {
                "gate": {
                    "passed": passed,
                    "held_out": {"mean_nll": nll, "perplexity": ppl},
                }
            },
        }

    results = [
        result("a", 9.5, 13000.0, True),
        result("b", 9.3, 11000.0, True),
        result("c", 9.1, 9000.0, False),
        {"name": "d", "status": "failed"},
    ]
    best = select_best(results)
    assert best is not None and best["name"] == "b"
    assert select_best([result("c", 9.1, 9000.0, False)]) is None
    assert select_best([]) is None

    print("seed_sft_experiment self-test OK")
    return 0


def add_root_binary_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--binary", default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser(
        "run", help="Run SFT/LoRA candidate recipes and rank by held-out gate"
    )
    run.add_argument("--base-model", default="data/seed.safetensors")
    run.add_argument("--tier", choices=sorted(TIER_INFO), default="nano")
    run.add_argument("--config", default=None)
    run.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    run.add_argument("--dataset", default=DEFAULT_DATASET)
    run.add_argument("--skip-dataset", action="store_true")
    run.add_argument("--train-data", default=None)
    run.add_argument("--work-dir", default=None)
    run.add_argument("--report", default=None)
    run.add_argument(
        "--recipe",
        action="append",
        default=None,
        help="name:mode:steps:lr:warmup[:rank:alpha:dropout] (repeatable)",
    )
    run.add_argument("--gate-dataset", default=None)
    run.add_argument("--suite", default="ppl")
    run.add_argument("--gate-min-records", type=int, default=1)
    run.add_argument("--gate-max-loss", type=float, default=None)
    run.add_argument("--gate-max-ppl", type=float, default=None)
    run.add_argument("--allow-gate-failure", action="store_true")
    run.add_argument("--promote-to", default=None)
    run.add_argument("--force", action="store_true")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--json", action="store_true")
    add_root_binary_args(run)
    run.set_defaults(func=run_sweep)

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
