#!/usr/bin/env python3
"""Generate complete E2E Marketplace & Nostr Relay test fixtures (`data/e2e_fixtures/`)
and optionally seed live nodes onto `ws://192.168.2.9:8080,8081` or a running Hub API.

Covers all 4 network roles:
  1. Paid Providers     (Mac mini M1 LLM, GPU Compute Worker)
  2. Free Contributors  (Windows 11 i3, Community Lao/Thai LLM)
  3. Pool / Swarm Nodes (Mac M1 Peer, Raspberry Pi 5 Edge)
  4. IoT / ESP32 Nodes  (Free temperature/humidity sensor, Paid power meter)
Plus: Jobs (kind 5000/5050), Feedback/Results (kind 7000/6000/6050),
      Cluster Join/Signaling (kind 21059), and Split-Sats Settlement sample.

Usage:
  # Generate JSON fixture files into data/e2e_fixtures/:
  python3 scripts/seed_e2e_relay.py

  # Also publish real BIP-340 signed events to live local relays (reads .env.e2e):
  python3 scripts/seed_e2e_relay.py --publish

  # Also register all 6 WorkerProfiles into a running bitos-ai serve Hub:
  python3 scripts/seed_e2e_relay.py --register-hub http://192.168.2.8:8080
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "data" / "e2e_fixtures"


def load_env_file(path: Path) -> dict[str, str]:
    """Read key=value pairs from `.env.e2e` without printing secret values."""
    env: dict[str, str] = {}
    if not path.is_file():
        return env
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        val = val.strip().strip('"').strip("'")
        env[key.strip()] = val
    return env


def build_providers(now_ms: int) -> list[dict[str, Any]]:
    return [
        {
            "worker_id": "dev1-mac-mini",
            "models": ["seed"],
            "quantizations": ["f32", "q4_k"],
            "vram_mb": 0,
            "ram_mb": 16384,
            "compute_score": 1420.0,
            "latency_ms": 84.0,
            "price_msats_per_1k_tokens": 12000,
            "payment_rails": ["Lightning"],
            "status": "Available",
            "updated_at_ms": now_ms,
            "reliability_bps": 9960,
            "service_types": ["llm-inference", "data-relay"],
            "mode": "paid",
            "pricing": {"amount_msats": 12000, "unit": "per_1k_tokens"},
            "hardware_class": "apple-m1",
        },
        {
            "worker_id": "dev2-mac-m1",
            "models": ["seed"],
            "quantizations": ["f32", "q4_k"],
            "vram_mb": 0,
            "ram_mb": 16384,
            "compute_score": 1390.0,
            "latency_ms": 92.0,
            "price_msats_per_1k_tokens": 10000,
            "payment_rails": ["Lightning"],
            "status": "Available",
            "updated_at_ms": now_ms,
            "reliability_bps": 9910,
            "service_types": ["llm-inference", "general-compute"],
            "mode": "pool",
            "pricing": {"amount_msats": 10000, "unit": "per_1k_tokens"},
            "hardware_class": "apple-m1",
        },
        {
            "worker_id": "dev3-win-i3",
            "models": ["seed"],
            "quantizations": ["q4_k"],
            "vram_mb": 0,
            "ram_mb": 16384,
            "compute_score": 380.0,
            "latency_ms": 310.0,
            "price_msats_per_1k_tokens": 0,
            "payment_rails": ["Lightning"],
            "status": "Available",
            "updated_at_ms": now_ms,
            "reliability_bps": 9750,
            "service_types": ["general-compute", "llm-inference"],
            "mode": "free",
            "pricing": {"amount_msats": 0, "unit": "free"},
            "hardware_class": "cpu-x86",
        },
        {
            "worker_id": "rpi5-edge-04",
            "models": ["seed"],
            "quantizations": ["q4_k", "q8_0"],
            "vram_mb": 0,
            "ram_mb": 8192,
            "compute_score": 490.0,
            "latency_ms": 155.0,
            "price_msats_per_1k_tokens": 8000,
            "payment_rails": ["Lightning"],
            "status": "Available",
            "updated_at_ms": now_ms,
            "reliability_bps": 9890,
            "service_types": ["general-compute", "llm-inference"],
            "mode": "pool",
            "pricing": {"amount_msats": 8000, "unit": "per_request"},
            "hardware_class": "rpi5-8gb",
        },
        {
            "worker_id": "community-lao-01",
            "models": ["seed"],
            "quantizations": ["q4_0"],
            "vram_mb": 0,
            "ram_mb": 8192,
            "compute_score": 520.0,
            "latency_ms": 210.0,
            "price_msats_per_1k_tokens": 0,
            "payment_rails": ["Lightning"],
            "status": "Available",
            "updated_at_ms": now_ms,
            "reliability_bps": 9780,
            "service_types": ["llm-inference"],
            "mode": "free",
            "pricing": {"amount_msats": 0, "unit": "free"},
            "hardware_class": "cpu-x86",
        },
        {
            "worker_id": "esp32-lab-01",
            "models": [],
            "quantizations": [],
            "vram_mb": 0,
            "ram_mb": 64,
            "compute_score": 10.0,
            "latency_ms": 62.0,
            "price_msats_per_1k_tokens": 0,
            "payment_rails": ["Lightning"],
            "status": "Available",
            "updated_at_ms": now_ms,
            "reliability_bps": 9940,
            "service_types": ["iot-sensor"],
            "mode": "free",
            "pricing": {"amount_msats": 0, "unit": "free"},
            "hardware_class": "esp32",
        },
    ]


def build_jobs(now_s: int) -> list[dict[str, Any]]:
    return [
        {
            "job_id": "job-5050-llm-paid-01",
            "kind": 5050,
            "service": "llm-inference",
            "mode": "paid",
            "bid_msats": 15000,
            "model": "seed",
            "max_tokens": 128,
            "encrypted": True,
            "prompt": "Explain BitOS Nostr DVM architecture in Lao and Thai.",
            "created_at": now_s,
            "status": "open",
        },
        {
            "job_id": "job-5000-iot-free-01",
            "kind": 5000,
            "service": "iot-sensor",
            "mode": "free",
            "bid_msats": 0,
            "params": {"device_id": "esp32-lab-01", "metric": "temperature", "unit": "celsius"},
            "split": False,
            "created_at": now_s,
            "status": "open",
        },
        {
            "job_id": "job-5000-swarm-split-01",
            "kind": 5000,
            "service": "general-compute",
            "mode": "pool",
            "bid_msats": 50000,
            "split": True,
            "chunks": [
                {"chunk_id": "c1", "assigned_to": "dev1-mac-mini", "weight": 0.4, "reward_msats": 20000, "status": "verified"},
                {"chunk_id": "c2", "assigned_to": "dev2-mac-m1", "weight": 0.4, "reward_msats": 20000, "status": "verified"},
                {"chunk_id": "c3", "assigned_to": "rpi5-edge-04", "weight": 0.2, "reward_msats": 10000, "status": "verified"},
                {"chunk_id": "c4", "assigned_to": "dev3-win-i3", "weight": 0.0, "reward_msats": 0, "status": "verified_free_nip32"},
            ],
            "payload": "Summarize 4 multilingual documents in parallel across LAN/Nostr swarm.",
            "created_at": now_s,
            "status": "ready_to_settle",
        },
        {
            "job_id": "job-5000-community-free-01",
            "kind": 5000,
            "service": "llm-inference",
            "mode": "free",
            "bid_msats": 0,
            "split": False,
            "params": {"lang": "lo,th,en", "task": "translate"},
            "payload": "Translate: Open intelligence infrastructure for everyone.",
            "created_at": now_s,
            "status": "open",
        },
        {
            "job_id": "job-5000-join-pool-01",
            "kind": 21059,
            "service": "cluster-join",
            "mode": "pool",
            "cluster_id": "bitos-lan-e2e-pool",
            "relays": ["ws://192.168.2.9:8080", "ws://192.168.2.9:8081"],
            "ticket": "bitos-p2p://dev1-mac-mini?direct=192.168.2.8:9001",
            "created_at": now_s,
            "status": "active",
        },
        {
            "job_id": "job-5000-ocr-01",
            "kind": 5000,
            "service": "ocr",
            "mode": "paid",
            "bid_msats": 5000,
            "params": {"lang": "lo,th,en", "format": "markdown"},
            "input_blossom_sha256": "000000000000000000000000000000000000000000000000000000000000ocr1",
            "created_at": now_s,
            "status": "open",
        },
        {
            "job_id": "job-5000-embedding-01",
            "kind": 5000,
            "service": "embedding",
            "mode": "free",
            "bid_msats": 0,
            "params": {"model": "seed", "pooling": "mean", "normalize": "true"},
            "payload": "BitOS Intelligence decentralized compute marketplace.",
            "created_at": now_s,
            "status": "open",
        },
        {
            "job_id": "job-5000-transcribe-01",
            "kind": 5000,
            "service": "transcribe",
            "mode": "paid",
            "bid_msats": 10000,
            "params": {"lang": "th", "format": "srt", "unit": "per_sec"},
            "input_blossom_sha256": "00000000000000000000000000000000000000000000000000000000000aud01",
            "created_at": now_s,
            "status": "open",
        },
        {
            "job_id": "job-5000-scrape-01",
            "kind": 5000,
            "service": "scrape",
            "mode": "paid",
            "bid_msats": 3000,
            "params": {"format": "markdown", "ssrf_guard": "strict"},
            "payload": "https://example.org/docs",
            "created_at": now_s,
            "status": "open",
        },
        {
            "job_id": "job-5000-file-transform-01",
            "kind": 5000,
            "service": "file-transform",
            "mode": "pool",
            "bid_msats": 4000,
            "split": True,
            "params": {"from": "csv", "to": "jsonl", "chunk_size": "512"},
            "input_blossom_sha256": "00000000000000000000000000000000000000000000000000000000000csv01",
            "created_at": now_s,
            "status": "open",
        },
        {
            "job_id": "job-5000-image-gen-01",
            "kind": 5000,
            "service": "image-gen",
            "mode": "paid",
            "bid_msats": 25000,
            "params": {"size": "1024x1024", "format": "png", "seed": "42"},
            "payload": "Minimalist futuristic server room with glowing cyan nodes",
            "created_at": now_s,
            "status": "open",
        },
    ]


def build_nostr_templates(providers: list[dict[str, Any]], now_s: int) -> dict[str, Any]:
    cap_events = []
    for p in providers:
        cap_events.append({
            "kind": 31990,
            "created_at": now_s,
            "tags": [
                ["d", p["worker_id"]],
                ["service", p["service_types"][0]],
                ["mode", p["mode"]],
                ["price", str(p["pricing"]["amount_msats"]), p["pricing"]["unit"]],
                ["hardware", p["hardware_class"]],
                ["status", p["status"].lower()],
            ],
            "content": json.dumps(p),
        })

    return {
        "capabilities_31990": cap_events,
        "job_request_5000_swarm": {
            "kind": 5000,
            "created_at": now_s,
            "tags": [
                ["service", "general-compute"],
                ["bid", "50", "sat"],
                ["param", "task", "summarize"],
                ["param", "split", "true"],
            ],
            "content": "Summarize 4 multilingual documents across available swarm workers.",
        },
        "job_request_5050_llm_e2ee": {
            "kind": 5050,
            "created_at": now_s,
            "tags": [
                ["service", "llm-inference"],
                ["model", "seed"],
                ["bid", "15", "sat"],
                ["param", "max_tokens", "128"],
                ["encrypted", "nip44"],
            ],
            "content": "<nip44-ciphertext-placeholder>",
        },
        "job_feedback_7000_invoice": {
            "kind": 7000,
            "created_at": now_s,
            "tags": [
                ["status", "payment-required"],
                ["amount", "15000", "lnbc150n1placeholder"],
            ],
            "content": "Chunk 1/4 processing — pay BOLT11 invoice or attach Cashu token to unlock final output.",
        },
        "job_result_6000_iot": {
            "kind": 6000,
            "created_at": now_s,
            "tags": [
                ["service", "iot-sensor"],
                ["device", "esp32-lab-01"],
                ["mode", "free"],
            ],
            "content": json.dumps({
                "device_id": "esp32-lab-01",
                "metric": "temperature",
                "value": 21.5,
                "unit": "celsius",
                "ts": now_s,
            }),
        },
        "cluster_join_21059": {
            "kind": 21059,
            "created_at": now_s,
            "tags": [
                ["cluster", "bitos-lan-e2e-pool"],
                ["relay", "ws://192.168.2.9:8080"],
                ["relay", "ws://192.168.2.9:8081"],
                ["ticket", "bitos-p2p://dev1-mac-mini?direct=192.168.2.8:9001"],
            ],
            "content": json.dumps({
                "role": "coordinator",
                "mode": "pool",
                "accepted_services": ["llm-inference", "general-compute", "iot-sensor"],
            }),
        },
    }


def build_split_settlement(now_ms: int) -> dict[str, Any]:
    payouts = [
        {"worker_id": "dev1-mac-mini", "chunk_id": "c1", "amount_msats": 20000, "mode": "paid"},
        {"worker_id": "dev2-mac-m1", "chunk_id": "c2", "amount_msats": 20000, "mode": "pool"},
        {"worker_id": "rpi5-edge-04", "chunk_id": "c3", "amount_msats": 10000, "mode": "pool"},
        {"worker_id": "dev3-win-i3", "chunk_id": "c4", "amount_msats": 0, "mode": "free", "reputation_delta_bps": 15},
    ]
    total_msats = sum(p["amount_msats"] for p in payouts)
    return {
        "job_id": "job-5000-swarm-split-01",
        "escrow_total_msats": 50000,
        "settled_total_msats": total_msats,
        "remainder_msats": 50000 - total_msats,
        "rail": "Lightning",
        "settled_at_ms": now_ms,
        "payouts": payouts,
    }


def write_fixtures() -> tuple[list[Path], dict[str, Any]]:
    now_s = int(time.time())
    now_ms = int(time.time() * 1000)

    providers_dir = OUT_DIR / "providers"
    jobs_dir = OUT_DIR / "jobs"
    events_dir = OUT_DIR / "events"
    settle_dir = OUT_DIR / "settlements"
    for d in (providers_dir, jobs_dir, events_dir, settle_dir):
        d.mkdir(parents=True, exist_ok=True)

    providers = build_providers(now_ms)
    jobs = build_jobs(now_s)
    templates = build_nostr_templates(providers, now_s)
    settlement = build_split_settlement(now_ms)

    provider_files: list[Path] = []
    for p in providers:
        path = providers_dir / f"{p['worker_id']}.json"
        path.write_text(json.dumps(p, indent=2) + "\n", encoding="utf-8")
        provider_files.append(path)

    (jobs_dir / "all_jobs.json").write_text(json.dumps(jobs, indent=2) + "\n", encoding="utf-8")
    (events_dir / "nostr_templates.json").write_text(json.dumps(templates, indent=2) + "\n", encoding="utf-8")
    (settle_dir / "split_sats_sample.json").write_text(json.dumps(settlement, indent=2) + "\n", encoding="utf-8")

    summary = {
        "output_dir": str(OUT_DIR.relative_to(REPO_ROOT)),
        "providers": len(providers),
        "jobs": len(jobs),
        "nostr_templates": len(templates["capabilities_31990"]) + 5,
        "split_settlement_msats": settlement["settled_total_msats"],
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return provider_files, summary


def find_binary() -> str:
    for candidate in (REPO_ROOT / "target/release/bitos-ai", REPO_ROOT / "target/debug/bitos-ai"):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    raise FileNotFoundError("bitos-ai binary not found; run `cargo build -p bitos-ai-cli`")


def publish_to_relays(env_map: dict[str, str]) -> None:
    binary = find_binary()
    host = env_map.get("RELAY_HOST", "192.168.2.9")
    ports = env_map.get("RELAY_PORTS", "8080 8081").split()
    relays = ",".join(f"ws://{host}:{p}" for p in ports)
    max_cpu = env_map.get("MAX_CPU", "95")
    max_ram = env_map.get("MAX_RAM", "16384")

    print(f"==> Publishing live BIP-340 signed events to relays: {relays}")

    # 1) Compute worker capability heartbeat (kind 31990)
    sub_env = os.environ.copy()
    if env_map.get("DEV2_WORKER_NSEC"):
        sub_env["BITOS_AI_NOSTR_NSEC"] = env_map["DEV2_WORKER_NSEC"]
    subprocess.run(
        [
            binary, "--config", env_map.get("CONFIG", "configs/mac-m1.toml"),
            "worker", "--role", "auto", "--idle-only",
            "--max-cpu", max_cpu, "--max-ram", max_ram,
            "--relays", relays, "--max-cycles", "1",
        ],
        env=sub_env,
        check=True,
    )

    # 2) Simulated ESP32 IoT sensor bridge (kind 31990, free, iot-sensor)
    iot_env = os.environ.copy()
    if env_map.get("DEV3_IOT_NSEC"):
        iot_env["BITOS_AI_NOSTR_NSEC"] = env_map["DEV3_IOT_NSEC"]
    subprocess.run(
        [
            binary, "--config", env_map.get("CONFIG", "configs/mac-m1.toml"),
            "worker", "--role", "bridge",
            "--bridge-device-id", env_map.get("BRIDGE_DEVICE_ID", "esp32-lab-01"),
            "--bridge-metric", env_map.get("BRIDGE_METRIC", "temperature"),
            "--bridge-unit", env_map.get("BRIDGE_UNIT", "celsius"),
            "--bridge-mode", env_map.get("BRIDGE_MODE", "free"),
            "--bridge-transport", env_map.get("BRIDGE_TRANSPORT", "simulated"),
            "--relays", relays, "--max-cycles", "1",
        ],
        env=iot_env,
        check=True,
    )


def register_hub(endpoint: str, provider_files: list[Path], env_map: dict[str, str]) -> None:
    binary = find_binary()
    sub_env = os.environ.copy()
    if env_map.get("BITOS_AI_API_KEY"):
        sub_env["BITOS_AI_API_KEY"] = env_map["BITOS_AI_API_KEY"]
    print(f"==> Registering {len(provider_files)} providers at {endpoint}")
    for pf in provider_files:
        subprocess.run(
            [
                binary, "marketplace", "--endpoint", endpoint,
                "workers", "register", "--profile", str(pf), "--json",
            ],
            env=sub_env,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        print(f"  [OK] {pf.stem}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed full BitOS E2E fixtures & live relays.")
    parser.add_argument("--publish", action="store_true", help="Publish live BIP-340 events to relays from .env.e2e")
    parser.add_argument("--register-hub", metavar="URL", help="Register all 6 providers into a running Hub API")
    parser.add_argument("--env-file", default=str(REPO_ROOT / ".env.e2e"), help="Path to .env.e2e")
    args = parser.parse_args()

    provider_files, summary = write_fixtures()
    print(f"==> Generated E2E fixtures in {summary['output_dir']}:")
    print(f"    providers={summary['providers']}, jobs={summary['jobs']}, nostr_templates={summary['nostr_templates']}, split_total={summary['split_settlement_msats']} msats")

    env_map = load_env_file(Path(args.env_file))
    if args.publish:
        publish_to_relays(env_map)
    if args.register_hub:
        register_hub(args.register_hub, provider_files, env_map)
    return 0


if __name__ == "__main__":
    sys.exit(main())
