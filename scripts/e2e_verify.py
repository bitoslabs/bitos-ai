#!/usr/bin/env python3
"""BitOS multi-device / multi-process E2E verification harness (T-13.5 / T-13.6).

Executes live loopback checks against a real `bitos-ai` binary plus deterministic
Rust contract/integration suites, then writes a structured pass/fail telemetry
report (JSON) for developers and AI agents following `docs/E2E_MULTI_DEVICE.md`.

Tracks:
  1. track1_api_marketplace_blossom_chat  - serve/blossom/remote chat/marketplace/doctor/ps/SIGTERM
  2. track2_nostr_dvm_nip44               - NIP-90 DVM + NIP-44 E2EE contract tests
  3. track3_lan_quic_workers              - p2p keygen, bounded worker, signal/discover, QUIC pipeline + DiLoCo
  4. track4_lora_swarm_merge              - LoRA Swarm publish/fetch/merge contract tests
  5. remote_node (optional)               - HTTP checks against --remote-endpoint

Usage:
  python3 scripts/e2e_verify.py --binary target/release/bitos-ai \
      --report e2e-telemetry-report.json

  # Fast live-only run (skips cargo test tracks):
  python3 scripts/e2e_verify.py --binary target/release/bitos-ai --skip-cargo

  # Also probe a remote LAN hub node (Bearer key via BITOS_AI_API_KEY if needed):
  python3 scripts/e2e_verify.py --binary target/release/bitos-ai \
      --remote-endpoint http://192.168.2.8:8080
"""

from __future__ import annotations

import argparse
import datetime as dt
import http.client
import json
import os
import platform
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

REPORT_SCHEMA = "bitos-ai.e2e.telemetry.v1"
TINY_VOCAB_SIZE = 263

_ACTIVE_PROCS: list["ManagedProc"] = []


# ---------------------------------------------------------------------------
# Process management
# ---------------------------------------------------------------------------


class ManagedProc:
    """Child process wrapper with log capture and guaranteed cleanup."""

    def __init__(
        self,
        cmd: list[str],
        log_path: Path,
        *,
        env: dict[str, str] | None = None,
        cwd: Path | None = None,
    ) -> None:
        self.cmd = cmd
        self.log_path = log_path
        self.stderr_path = log_path.with_suffix(log_path.suffix + ".stderr.log")
        self._out = open(self.log_path, "wb")
        self._err = open(self.stderr_path, "wb")
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=self._out,
            stderr=self._err,
            env=env,
            cwd=cwd,
        )
        _ACTIVE_PROCS.append(self)

    @property
    def pid(self) -> int:
        return self.proc.pid

    def poll(self) -> int | None:
        return self.proc.poll()

    def running(self) -> bool:
        return self.proc.poll() is None

    def logs(self, max_chars: int = 6000) -> str:
        out = ""
        err = ""
        try:
            out = self.log_path.read_text(errors="replace")
        except OSError:
            pass
        try:
            err = self.stderr_path.read_text(errors="replace")
        except OSError:
            pass
        combined = f"stdout:\n{out}\nstderr:\n{err}"
        if len(combined) > max_chars:
            combined = combined[-max_chars:]
        return combined

    def _close_files(self) -> None:
        for handle in (self._out, self._err):
            try:
                handle.close()
            except OSError:
                pass

    def stop(self, *, graceful: bool = True, timeout: float = 15.0) -> int | None:
        """Stop the process and wait for reaping; returns its exit code."""
        try:
            if self.proc.poll() is None:
                if graceful and os.name == "posix":
                    # Popen.terminate() sends SIGTERM on POSIX (graceful drain path).
                    self.proc.terminate()
                else:
                    self.proc.kill()
                try:
                    self.proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=timeout)
            return self.proc.poll()
        finally:
            self._close_files()
            if self in _ACTIVE_PROCS:
                _ACTIVE_PROCS.remove(self)

    def force_cleanup(self) -> int | None:
        if self.proc.poll() is None:
            try:
                self.proc.kill()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        code = self.proc.poll()
        self._close_files()
        if self in _ACTIVE_PROCS:
            _ACTIVE_PROCS.remove(self)
        return code


def cleanup_active_procs() -> dict[str, Any]:
    """Kill/reap any process still tracked after a track finishes or crashes."""
    cleaned: list[int] = []
    orphans: list[int] = []
    for proc in list(_ACTIVE_PROCS):
        pid = proc.pid
        if proc.running():
            proc.force_cleanup()
            cleaned.append(pid)
        else:
            proc.force_cleanup()
        if proc.running():
            orphans.append(pid)
    _ACTIVE_PROCS.clear()
    return {"ok": not orphans, "terminated_pids": cleaned, "orphan_pids": orphans}


def cleanup_orphans_after_abort() -> list[int]:
    """Force-kill tracked children (used on unexpected failures/interrupts)."""
    orphans: list[int] = []
    for proc in list(_ACTIVE_PROCS):
        proc.force_cleanup()
        if proc.running():
            orphans.append(proc.pid)
    _ACTIVE_PROCS.clear()
    return orphans


# ---------------------------------------------------------------------------
# HTTP / socket helpers
# ---------------------------------------------------------------------------


def free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def tcp_open(port: int, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def http_request(
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> tuple[int, dict[str, str], bytes] | None:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, data
    except OSError:
        return None
    finally:
        conn.close()


def http_json(
    port: int, method: str, path: str, payload: Any | None = None
) -> tuple[int, Any]:
    body = None
    headers: dict[str, str] = {}
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["content-type"] = "application/json"
    result = http_request(port, method, path, body=body, headers=headers)
    if result is None:
        raise RuntimeError(f"HTTP {method} {path} on port {port} failed to connect")
    status, _hdr, raw = result
    try:
        parsed = json.loads(raw.decode("utf-8")) if raw else None
    except json.JSONDecodeError:
        parsed = raw.decode("utf-8", errors="replace")
    return status, parsed


def wait_tcp(proc: ManagedProc, port: int, timeout: float, label: str) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if tcp_open(port):
            return
        if proc.poll() is not None:
            raise RuntimeError(
                f"{label} exited early with code {proc.poll()}\n{proc.logs()}"
            )
        time.sleep(0.02)
    raise RuntimeError(f"{label} did not bind 127.0.0.1:{port}\n{proc.logs()}")


# ---------------------------------------------------------------------------
# CLI / cargo helpers
# ---------------------------------------------------------------------------


def isolated_env(home: Path) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("BITOS_AI_")
        and k not in {"CARGO_TARGET_DIR", "RUST_LOG"}
    }
    env["BITOS_AI_HOME"] = str(home)
    env["BITOS_AI_LAN_MDNS"] = "false"
    env["CARGO_TERM_COLOR"] = "never"
    return env


def run_cmd(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
    stdin_bytes: bytes | None = None,
    timeout: float = 120.0,
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        cmd,
        input=stdin_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=cwd,
        timeout=timeout,
        check=False,
    )


def require_success(
    result: subprocess.CompletedProcess[bytes], label: str
) -> tuple[str, str]:
    stdout = result.stdout.decode("utf-8", errors="replace")
    stderr = result.stderr.decode("utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(
            f"{label} failed (exit {result.returncode})\nstdout:\n{stdout[-2000:]}\nstderr:\n{stderr[-2000:]}"
        )
    return stdout, stderr


def run_cargo_tests(args: list[str], cwd: Path, timeout: float = 900.0) -> dict[str, Any]:
    cmd = ["cargo", "test", *args]
    result = run_cmd(cmd, cwd=cwd, timeout=timeout)
    stdout = result.stdout.decode("utf-8", errors="replace")
    stderr = result.stderr.decode("utf-8", errors="replace")
    passed = 0
    failed = 0
    for match in re.finditer(
        r"test result: (ok|FAILED)\. (\d+) passed; (\d+) failed;", stdout
    ):
        passed += int(match.group(2))
        failed += int(match.group(3))
    detail = {
        "command": " ".join(cmd),
        "passed": passed,
        "failed": failed,
    }
    if result.returncode != 0:
        tail = (stdout + "\n" + stderr)[-2500:]
        raise RuntimeError(f"{detail['command']} failed:\n{tail}")
    return detail


# ---------------------------------------------------------------------------
# Fake tiny model / config
# ---------------------------------------------------------------------------


def write_tiny_model(path: Path) -> None:
    """Write a deterministic zero-weight F32 safetensors model (byte tokenizer vocab)."""
    cfg = {
        "vocab_size": TINY_VOCAB_SIZE,
        "d_model": 32,
        "n_layers": 4,
        "n_heads": 4,
        "n_kv_heads": 2,
        "ffn_dim": 64,
        "max_seq_len": 64,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-5,
        "tie_embeddings": True,
    }
    d_model = cfg["d_model"]
    kv_dim = cfg["n_kv_heads"] * (d_model // cfg["n_heads"])
    ffn_dim = cfg["ffn_dim"]
    tensors: list[tuple[str, list[int]]] = [
        ("model.embed_tokens.weight", [cfg["vocab_size"], d_model])
    ]
    for layer in range(cfg["n_layers"]):
        prefix = f"model.layers.{layer}"
        tensors.extend(
            [
                (f"{prefix}.input_layernorm.weight", [d_model]),
                (f"{prefix}.self_attn.q_proj.weight", [d_model, d_model]),
                (f"{prefix}.self_attn.k_proj.weight", [kv_dim, d_model]),
                (f"{prefix}.self_attn.v_proj.weight", [kv_dim, d_model]),
                (f"{prefix}.self_attn.o_proj.weight", [d_model, d_model]),
                (f"{prefix}.post_attention_layernorm.weight", [d_model]),
                (f"{prefix}.mlp.gate_proj.weight", [ffn_dim, d_model]),
                (f"{prefix}.mlp.up_proj.weight", [ffn_dim, d_model]),
                (f"{prefix}.mlp.down_proj.weight", [d_model, ffn_dim]),
            ]
        )
    tensors.append(("model.norm.weight", [d_model]))

    header: dict[str, Any] = {
        "__metadata__": {
            "bitos.model_config": json.dumps(cfg, separators=(",", ":"))
        }
    }
    offset = 0
    payload = bytearray()
    for name, shape in tensors:
        count = 1
        for dim in shape:
            count *= dim
        size = count * 4
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [offset, offset + size],
        }
        payload.extend(b"\x00" * size)
        offset += size
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * ((-len(header_bytes)) % 8)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        handle.write(payload)


def write_e2e_config(dir_path: Path) -> Path:
    config = dir_path / "config.toml"
    # Deterministic offline defaults: no public relays, guard disabled for bounded loops.
    config.write_text(
        "[device]\n"
        'backend = "cpu"\n'
        "[network.nostr]\n"
        "relays = []\n"
        "[worker]\n"
        "role = \"auto\"\n"
        "lan_mdns_discovery = false\n"
        "idle_only = false\n"
        "max_cpu_percent = 100\n"
        "max_ram_mb = 65536\n"
        "max_temp_celsius = 120\n"
        "pause_on_battery = false\n",
        encoding="utf-8",
    )
    return config


# ---------------------------------------------------------------------------
# Telemetry tracker
# ---------------------------------------------------------------------------


class TrackRunner:
    def __init__(self, track_id: str, title: str, description: str) -> None:
        self.track: dict[str, Any] = {
            "id": track_id,
            "title": title,
            "description": description,
            "status": "PASS",
            "duration_ms": 0,
            "steps": [],
        }
        self._started = time.monotonic()
        self._aborted = False

    def step(
        self,
        name: str,
        fn: Callable[[], Any],
        *,
        fatal: bool = False,
    ) -> Any:
        if self._aborted:
            self.track["steps"].append(
                {
                    "name": name,
                    "status": "SKIPPED",
                    "duration_ms": 0,
                    "detail": "skipped after fatal step failure",
                }
            )
            return None
        started = time.monotonic()
        try:
            detail = fn()
            entry = {
                "name": name,
                "status": "PASS",
                "duration_ms": int((time.monotonic() - started) * 1000),
                "detail": detail,
            }
            self.track["steps"].append(entry)
            return detail
        except Exception as exc:  # noqa: BLE001 - report every failure in telemetry
            entry = {
                "name": name,
                "status": "FAIL",
                "duration_ms": int((time.monotonic() - started) * 1000),
                "detail": f"{type(exc).__name__}: {exc}",
            }
            self.track["steps"].append(entry)
            if fatal:
                self._aborted = True
            return None

    def skip_step(self, name: str, reason: str) -> None:
        self.track["steps"].append(
            {
                "name": name,
                "status": "SKIPPED",
                "duration_ms": 0,
                "detail": reason,
            }
        )

    def skip_track(self, reason: str) -> None:
        self._aborted = True
        self.track["status"] = "SKIPPED"
        self.track["skip_reason"] = reason

    def finish(self) -> dict[str, Any]:
        statuses = [step["status"] for step in self.track["steps"]]
        if self.track["status"] != "SKIPPED":
            if "FAIL" in statuses:
                self.track["status"] = "FAIL"
            elif all(status == "SKIPPED" for status in statuses) and statuses:
                self.track["status"] = "SKIPPED"
            else:
                self.track["status"] = "PASS"
        self.track["duration_ms"] = int((time.monotonic() - self._started) * 1000)
        return self.track


# ---------------------------------------------------------------------------
# Track 1 — API + Marketplace + Blossom + Remote chat + Doctor/ps + SIGTERM
# ---------------------------------------------------------------------------


def run_track1(
    binary: Path, workdir: Path, env: dict[str, str], cargo_tests: bool
) -> dict[str, Any]:
    runner = TrackRunner(
        "track1_api_marketplace_blossom_chat",
        "Track 1 — serve + blossom + remote chat + marketplace + doctor/ps + SIGTERM",
        "Live loopback multi-process verification against a real bitos-ai binary.",
    )
    home = workdir / "home-track1"
    home.mkdir(parents=True, exist_ok=True)
    config = write_e2e_config(workdir)
    model = workdir / "tiny.safetensors"
    state: dict[str, Any] = {}

    try:
        def preflight() -> dict[str, Any]:
            if not binary.is_file():
                raise RuntimeError(f"binary not found: {binary}")
            version = run_cmd([str(binary), "--version"], env=env, timeout=30)
            out, err = require_success(version, "bitos-ai --version")
            write_tiny_model(model)
            return {"version": (out or err).strip().splitlines()[0]}

        runner.step("preflight", preflight, fatal=True)

        def serve_readiness() -> dict[str, Any]:
            port = free_loopback_port()
            serve = ManagedProc(
                [
                    str(binary),
                    "--config",
                    str(config),
                    "serve",
                    "--bind",
                    f"127.0.0.1:{port}",
                    "--model",
                    str(model),
                    "--ready-delay-ms",
                    "1500",
                    "--shutdown-grace-secs",
                    "5",
                ],
                workdir / "serve.log",
                env=env,
            )
            state["serve"] = serve
            state["serve_port"] = port
            deadline = time.monotonic() + 30.0
            saw_loading = False
            loading_body = ""
            ready_body = ""
            while time.monotonic() < deadline:
                if serve.poll() is not None:
                    raise RuntimeError(
                        f"serve exited early with code {serve.poll()}\n{serve.logs()}"
                    )
                result = http_request(port, "GET", "/health/ready", timeout=5)
                if result is not None:
                    status, _headers, raw = result
                    text = raw.decode("utf-8", errors="replace")
                    if status == 503:
                        saw_loading = True
                        loading_body = text
                    elif status == 200:
                        ready_body = text
                        break
                    else:
                        raise RuntimeError(f"unexpected /health/ready {status}: {text}")
                time.sleep(0.02)
            if not saw_loading:
                raise RuntimeError(
                    "/health/ready never reported 503 loading before becoming ready"
                )
            if "loading" not in loading_body:
                raise RuntimeError(f"unexpected 503 payload: {loading_body}")
            if not ready_body:
                raise RuntimeError("serve did not become ready within 30s")
            if "ready" not in ready_body:
                raise RuntimeError(f"unexpected 200 payload: {ready_body}")
            live = http_request(port, "GET", "/health/live", timeout=5)
            if live is None or live[0] != 200:
                raise RuntimeError(f"/health/live failed: {live}")
            models = http_request(port, "GET", "/v1/models", timeout=10)
            if models is None or models[0] != 200:
                raise RuntimeError(f"/v1/models failed: {models}")
            if str(model).encode() not in models[2]:
                raise RuntimeError("/v1/models did not advertise the loaded model")
            return {
                "port": port,
                "readiness_transition": "503 loading -> 200 ready",
                "live_status": 200,
                "models_status": 200,
            }

        runner.step("serve_readiness", serve_readiness, fatal=True)

        def blossom_lifecycle() -> dict[str, Any]:
            port = free_loopback_port()
            blossom = ManagedProc(
                [
                    str(binary),
                    "--config",
                    str(config),
                    "blossom",
                    "--bind",
                    f"127.0.0.1:{port}",
                    "--data-dir",
                    str(workdir / "blossom-data"),
                ],
                workdir / "blossom.log",
                env=env,
            )
            try:
                wait_tcp(blossom, port, 15.0, "blossom")
                payload = b"bitos-ai e2e blossom payload"
                upload = http_request(
                    port,
                    "PUT",
                    "/upload",
                    body=payload,
                    headers={"content-type": "text/plain"},
                )
                if upload is None or upload[0] != 201:
                    raise RuntimeError(f"blossom upload failed: {upload}")
                descriptor = json.loads(upload[2].decode("utf-8"))
                sha = descriptor["sha256"]
                fetched = http_request(port, "GET", f"/{sha}")
                if fetched is None or fetched[0] != 200 or fetched[2] != payload:
                    raise RuntimeError("blossom GET did not return uploaded bytes")
                head = http_request(port, "HEAD", f"/{sha}")
                if head is None or head[0] != 200:
                    raise RuntimeError(f"blossom HEAD failed: {head}")
                deleted = http_request(port, "DELETE", f"/{sha}")
                if deleted is None or deleted[0] != 200:
                    raise RuntimeError(f"blossom DELETE failed: {deleted}")
                missing = http_request(port, "GET", f"/{sha}")
                if missing is None or missing[0] != 404:
                    raise RuntimeError(f"deleted blob still readable: {missing}")
                return {"sha256": sha, "size": len(payload), "lifecycle": "put/get/head/delete"}
            finally:
                blossom.stop(graceful=False, timeout=10)

        runner.step("blossom_lifecycle", blossom_lifecycle)

        def remote_chat() -> dict[str, Any]:
            serve = state.get("serve")
            port = state.get("serve_port")
            if serve is None or port is None or not serve.running():
                raise RuntimeError("serve is not running")
            started = time.monotonic()
            result = run_cmd(
                [
                    str(binary),
                    "--config",
                    str(config),
                    "chat",
                    "--mode",
                    "remote",
                    "--endpoint",
                    f"http://127.0.0.1:{port}",
                    "--model",
                    str(model),
                    "--max-tokens",
                    "8",
                ],
                env=env,
                stdin_bytes=b"Hello\n/exit\n",
                timeout=60,
            )
            stdout, _stderr = require_success(result, "remote chat")
            if f"BitOS Intelligence Chat [mode=remote, model={model}]" not in stdout:
                raise RuntimeError(f"unexpected remote chat banner: {stdout[-1000:]}")
            if "Goodbye." not in stdout:
                raise RuntimeError(f"remote chat did not exit cleanly: {stdout[-1000:]}")
            if "[error]" in stdout:
                raise RuntimeError(f"remote chat reported an error: {stdout[-1000:]}")
            return {"latency_ms": int((time.monotonic() - started) * 1000)}

        runner.step("remote_chat", remote_chat)

        def marketplace_lifecycle() -> dict[str, Any]:
            port = state.get("serve_port")
            if port is None:
                raise RuntimeError("serve is not running")
            worker = {
                "worker_id": "worker-e2e-script",
                "models": ["bitos-nano-e2e"],
                "quantizations": ["q8"],
                "vram_mb": 8192,
                "ram_mb": 16384,
                "compute_score": 80.0,
                "latency_ms": 200.0,
                "price_msats_per_1k_tokens": 100,
                "payment_rails": ["Lightning"],
                "status": "Available",
                "updated_at_ms": 1000,
                "reliability_bps": 9000,
                "service_types": ["llm-inference"],
                "mode": "paid",
                "pricing": {"amount_msats": 100, "unit": "per_1k_tokens"},
                "hardware_class": "cpu-x86",
            }
            status, registered = http_json(port, "POST", "/v1/marketplace/workers", worker)
            if status != 200 or registered.get("worker_id") != worker["worker_id"]:
                raise RuntimeError(f"register worker failed ({status}): {registered}")
            status, listed = http_json(port, "GET", "/v1/marketplace/workers")
            if status != 200 or not any(
                item["worker_id"] == worker["worker_id"]
                for item in listed.get("workers", [])
            ):
                raise RuntimeError(f"list workers failed ({status}): {listed}")
            deposit = {
                "owner_id": "requester-e2e-script",
                "rail": "Lightning",
                "amount_msats": 10000,
                "now_ms": 1000,
            }
            status, deposit_resp = http_json(
                port, "POST", "/v1/marketplace/escrow/deposit", deposit
            )
            if status != 200 or deposit_resp.get("available_msats") != 10000:
                raise RuntimeError(f"deposit failed ({status}): {deposit_resp}")
            request = {
                "job_id": "job-e2e-script",
                "requester_id": "requester-e2e-script",
                "requirements": {
                    "model": "bitos-nano-e2e",
                    "quantization": "q8",
                    "min_vram_mb": 4096,
                    "max_latency_ms": 1000,
                    "max_price_msats_per_1k_tokens": 200,
                    "min_compute_score": 20.0,
                },
                "tokens": {"input_tokens": 1000, "max_output_tokens": 1000},
                "max_budget_msats": 1000,
                "payment_rail": "Lightning",
                "max_wait_ms": 5000,
                "created_at_ms": 500,
                "now_ms": 500,
            }
            status, receipt = http_json(port, "POST", "/v1/marketplace/jobs", request)
            if status != 200:
                raise RuntimeError(f"submit job failed ({status}): {receipt}")
            assignment = receipt.get("assignment", {})
            if assignment.get("worker_id") != worker["worker_id"]:
                raise RuntimeError(f"job was not assigned to worker: {receipt}")
            status, active = http_json(port, "GET", "/v1/marketplace/jobs")
            if status != 200 or [j["job_id"] for j in active.get("active", [])] != [
                "job-e2e-script"
            ]:
                raise RuntimeError(f"active job listing mismatch: {active}")
            complete = {
                "actual_cost_msats": 120,
                "actual_latency_ms": 150.0,
                "settlement_ref": "zap-receipt-e2e-script",
                "now_ms": 1500,
            }
            status, settlement = http_json(
                port, "POST", "/v1/marketplace/jobs/job-e2e-script/complete", complete
            )
            if status != 200 or settlement.get("settled_msats") != 120:
                raise RuntimeError(f"complete job failed ({status}): {settlement}")
            status, after = http_json(port, "GET", "/v1/marketplace/jobs")
            if (
                status != 200
                or after.get("active") != []
                or len(after.get("settlements", [])) != 1
            ):
                raise RuntimeError(f"post-completion listing mismatch: {after}")
            return {
                "job_id": "job-e2e-script",
                "worker_id": worker["worker_id"],
                "settled_msats": settlement["settled_msats"],
            }

        runner.step("marketplace_job_lifecycle", marketplace_lifecycle)

        def doctor_ps_tracking() -> dict[str, Any]:
            serve = state.get("serve")
            port = state.get("serve_port")
            if serve is None or port is None or not serve.running():
                raise RuntimeError("serve is not running")
            ps = run_cmd(
                [str(binary), "--config", str(config), "ps", "--json"],
                env=env,
                timeout=30,
            )
            ps_out, _ = require_success(ps, "ps --json")
            entries = json.loads(ps_out)
            record = next((e for e in entries if e.get("pid") == serve.pid), None)
            if record is None:
                raise RuntimeError(f"ps --json missing serve pid {serve.pid}: {entries}")
            if record.get("port") != port:
                raise RuntimeError(f"ps record port mismatch: {record}")
            doctor = run_cmd(
                [str(binary), "--config", str(config), "doctor", "--json"],
                env=env,
                timeout=120,
            )
            doctor_out, _ = require_success(doctor, "doctor --json")
            doctor_json = json.loads(doctor_out)
            if doctor_json.get("ok") is not True:
                raise RuntimeError(f"doctor reported failure: {doctor_json}")
            runtime_check = next(
                (
                    check
                    for check in doctor_json.get("checks", [])
                    if check.get("name") == "runtime_state"
                ),
                None,
            )
            if (
                runtime_check is None
                or runtime_check.get("status") != "pass"
                or "1 running server process" not in runtime_check.get("message", "")
            ):
                raise RuntimeError(f"unexpected runtime_state check: {runtime_check}")
            return {
                "serve_pid": serve.pid,
                "ps_records": len(entries),
                "doctor_ok": True,
                "runtime_state": runtime_check.get("message"),
            }

        runner.step("doctor_ps_tracking", doctor_ps_tracking)

        def graceful_sigterm() -> dict[str, Any]:
            serve = state.get("serve")
            port = state.get("serve_port")
            if serve is None or port is None:
                raise RuntimeError("serve is not running")
            code = serve.stop(graceful=True, timeout=15)
            if os.name == "posix" and code != 0:
                raise RuntimeError(
                    f"serve did not drain gracefully on SIGTERM (exit {code})\n{serve.logs()}"
                )
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and tcp_open(port):
                time.sleep(0.02)
            if tcp_open(port):
                raise RuntimeError(f"serve port {port} still open after shutdown")
            ps = run_cmd(
                [str(binary), "--config", str(config), "ps", "--json"],
                env=env,
                timeout=30,
            )
            ps_out, _ = require_success(ps, "ps --json after shutdown")
            remaining = json.loads(ps_out)
            if any(entry.get("pid") == serve.pid for entry in remaining):
                raise RuntimeError(f"runtime state survived SIGTERM: {remaining}")
            state.pop("serve", None)
            return {"exit_code": code, "port_closed": True, "runtime_state_removed": True}

        runner.step("graceful_sigterm", graceful_sigterm)

        if cargo_tests:

            def multi_process_suite() -> dict[str, Any]:
                return run_cargo_tests(
                    ["-p", "bitos-ai-cli", "--test", "multi_process_e2e"],
                    cwd=REPO_ROOT,
                    timeout=600,
                )

            runner.step("multi_process_test_suite", multi_process_suite)
        else:
            runner.skip_step("multi_process_test_suite", "skipped by --skip-cargo")
    finally:
        cleanup = cleanup_active_procs()
        runner.track["cleanup"] = cleanup
    return runner.finish()


# ---------------------------------------------------------------------------
# Track 2 — Nostr DVM + NIP-44 E2EE
# ---------------------------------------------------------------------------


def run_track2(cargo_tests: bool) -> dict[str, Any]:
    runner = TrackRunner(
        "track2_nostr_dvm_nip44",
        "Track 2 — Nostr DVM (NIP-90) + NIP-44 E2EE",
        "Deterministic contract tests for encrypted NIP-90 DVM jobs (paid/free/IoT/split).",
    )
    if not cargo_tests:
        runner.skip_track("skipped by --skip-cargo")
        return runner.finish()

    runner.step(
        "dvm_protocol_tests",
        lambda: run_cargo_tests(
            ["-p", "bitos-ai-net", "dvm::tests"], cwd=REPO_ROOT, timeout=600
        ),
        fatal=True,
    )
    runner.step(
        "nip44_tests",
        lambda: run_cargo_tests(
            ["-p", "bitos-ai-net", "nip44"], cwd=REPO_ROOT, timeout=600
        ),
    )
    return runner.finish()


# ---------------------------------------------------------------------------
# Track 3 — LAN/QUIC workers + P2P signaling + pipeline + DiLoCo
# ---------------------------------------------------------------------------


def run_track3(
    binary: Path, workdir: Path, env: dict[str, str], cargo_tests: bool
) -> dict[str, Any]:
    runner = TrackRunner(
        "track3_lan_quic_workers",
        "Track 3 — LAN/QUIC workers, P2P signaling, Pipeline Parallelism & DiLoCo",
        "Live p2p keygen + bounded worker loop plus two-process QUIC contract tests.",
    )
    home = workdir / "home-track3"
    home.mkdir(parents=True, exist_ok=True)
    config = write_e2e_config(workdir)
    track_env = dict(env)
    track_env["BITOS_AI_HOME"] = str(home)

    def p2p_keygen_live() -> dict[str, Any]:
        cert_dir = workdir / "certs"
        result = run_cmd(
            [
                str(binary),
                "--config",
                str(config),
                "p2p",
                "keygen",
                "--output",
                str(cert_dir),
                "--nodes",
                "2",
                "--format",
                "pem",
                "--json",
            ],
            env=track_env,
            timeout=60,
        )
        stdout, _ = require_success(result, "p2p keygen")
        summary = json.loads(stdout)
        if summary.get("node_count") != 2:
            raise RuntimeError(f"unexpected keygen summary: {summary}")
        for node in summary.get("nodes", []):
            for key in ("cert", "key"):
                if not Path(node[key]).is_file():
                    raise RuntimeError(f"missing keygen output {node[key]}")
        if "PRIVATE KEY" in stdout:
            raise RuntimeError("p2p keygen printed private key material")
        return {
            "node_count": summary["node_count"],
            "format": "pem",
            "ca_cert": Path(summary["ca_cert"]).name,
        }

    runner.step("p2p_keygen_live", p2p_keygen_live, fatal=True)

    def worker_bounded_loop_live() -> dict[str, Any]:
        started = time.monotonic()
        result = run_cmd(
            [
                str(binary),
                "--config",
                str(config),
                "worker",
                "--role",
                "auto",
                "--max-cycles",
                "2",
                "--interval-ms",
                "0",
            ],
            env=track_env,
            timeout=90,
        )
        stdout, _stderr = require_success(result, "worker bounded loop")
        checks = {
            "banner": "BitOS Intelligence Worker" in stdout,
            "role": "  role: auto" in stdout,
            "cycles": "Worker loop finished: cycles=2," in stdout,
            "active": "Worker cycle 1: state=Active" in stdout,
        }
        missing = [name for name, ok in checks.items() if not ok]
        if missing:
            raise RuntimeError(
                f"worker output missing expected markers {missing}:\n{stdout[-2000:]}"
            )
        score = next(
            (line.strip() for line in stdout.splitlines() if "compute_score:" in line),
            "",
        )
        return {
            "latency_ms": int((time.monotonic() - started) * 1000),
            "compute_score": score,
            "cycles": 2,
        }

    runner.step("worker_bounded_loop_live", worker_bounded_loop_live)

    if cargo_tests:
        runner.step(
            "p2p_signal_discover_contract",
            lambda: run_cargo_tests(
                ["-p", "bitos-ai-cli", "--bin", "bitos-ai", "cmd_p2p"],
                cwd=REPO_ROOT,
                timeout=600,
            ),
        )
        runner.step(
            "pipeline_quic_two_process",
            lambda: run_cargo_tests(
                ["-p", "bitos-ai-cli", "--test", "pipeline_cluster"],
                cwd=REPO_ROOT,
                timeout=900,
            ),
        )
        runner.step(
            "diloco_quic_two_process",
            lambda: run_cargo_tests(
                ["-p", "bitos-ai-cli", "--test", "diloco_cluster"],
                cwd=REPO_ROOT,
                timeout=900,
            ),
        )
    else:
        for name in (
            "p2p_signal_discover_contract",
            "pipeline_quic_two_process",
            "diloco_quic_two_process",
        ):
            runner.skip_step(name, "skipped by --skip-cargo")

    runner.track["cleanup"] = cleanup_active_procs()
    return runner.finish()


# ---------------------------------------------------------------------------
# Track 4 — LoRA Swarm merge
# ---------------------------------------------------------------------------


def run_track4(cargo_tests: bool) -> dict[str, Any]:
    runner = TrackRunner(
        "track4_lora_swarm_merge",
        "Track 4 — LoRA Swarm publish/fetch/merge",
        "Deterministic LoRA adapter encode/merge + CLI swarm contract tests.",
    )
    if not cargo_tests:
        runner.skip_track("skipped by --skip-cargo")
        return runner.finish()

    runner.step(
        "lora_swarm_net_tests",
        lambda: run_cargo_tests(
            ["-p", "bitos-ai-net", "lora_swarm"], cwd=REPO_ROOT, timeout=600
        ),
        fatal=True,
    )
    runner.step(
        "lora_cli_tests",
        lambda: run_cargo_tests(
            ["-p", "bitos-ai-cli", "--bin", "bitos-ai", "cmd_lora"],
            cwd=REPO_ROOT,
            timeout=600,
        ),
    )
    return runner.finish()


# ---------------------------------------------------------------------------
# Optional remote node track
# ---------------------------------------------------------------------------


def run_remote_track(endpoint: str) -> dict[str, Any]:
    runner = TrackRunner(
        "remote_node",
        "Remote node LAN check",
        f"HTTP readiness/models/marketplace probes against {endpoint}.",
    )
    base = endpoint.rstrip("/")
    api_key = os.environ.get("BITOS_AI_API_KEY", "").strip()
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    def fetch(path: str, timeout: float = 15.0) -> tuple[int, bytes]:
        request = urllib.request.Request(f"{base}{path}", headers=headers, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()
        except OSError as exc:
            raise RuntimeError(f"GET {base}{path} failed: {exc}") from exc

    def remote_health() -> dict[str, Any]:
        status, raw = fetch("/health/ready")
        if status != 200:
            raise RuntimeError(f"/health/ready returned {status}: {raw[:300]!r}")
        status_live, _ = fetch("/health/live")
        if status_live != 200:
            raise RuntimeError(f"/health/live returned {status_live}")
        return {"ready": 200, "live": 200}

    def remote_models() -> dict[str, Any]:
        status, raw = fetch("/v1/models")
        if status != 200:
            raise RuntimeError(f"/v1/models returned {status}: {raw[:300]!r}")
        body = json.loads(raw.decode("utf-8"))
        return {"models": len(body.get("data", []))}

    def remote_marketplace() -> dict[str, Any]:
        status, raw = fetch("/v1/marketplace/workers")
        if status != 200:
            raise RuntimeError(f"/v1/marketplace/workers returned {status}: {raw[:300]!r}")
        workers = json.loads(raw.decode("utf-8")).get("workers", [])
        status, raw = fetch("/v1/marketplace/jobs")
        if status != 200:
            raise RuntimeError(f"/v1/marketplace/jobs returned {status}: {raw[:300]!r}")
        jobs = json.loads(raw.decode("utf-8"))
        return {
            "workers": len(workers),
            "active_jobs": len(jobs.get("active", [])),
            "settlements": len(jobs.get("settlements", [])),
        }

    runner.step("remote_health", remote_health, fatal=True)
    runner.step("remote_models", remote_models)
    runner.step("remote_marketplace", remote_marketplace)
    return runner.finish()


# ---------------------------------------------------------------------------
# Git / host metadata
# ---------------------------------------------------------------------------


def git_metadata() -> dict[str, Any]:
    def run(*args: str) -> str:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=REPO_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=10,
            )
            return result.stdout.decode("utf-8", errors="replace").strip()
        except (OSError, subprocess.TimeoutExpired):
            return ""

    return {
        "commit": run("rev-parse", "--short", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(run("status", "--porcelain")),
    }


REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def resolve_binary(raw: str | None) -> Path:
    if raw:
        return Path(raw).expanduser().resolve()
    for candidate in (
        REPO_ROOT / "target" / "release" / "bitos-ai",
        REPO_ROOT / "target" / "debug" / "bitos-ai",
    ):
        if candidate.is_file():
            return candidate
    raise SystemExit(
        "no bitos-ai binary found; build with `cargo build -p bitos-ai-cli` or pass --binary PATH"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="BitOS multi-device / multi-process E2E verification harness"
    )
    parser.add_argument(
        "--binary",
        help="Path to bitos-ai binary (default: target/release or target/debug)",
    )
    parser.add_argument(
        "--report",
        default="e2e-telemetry-report.json",
        help="Path for the JSON telemetry report (default: e2e-telemetry-report.json)",
    )
    parser.add_argument(
        "--skip-cargo",
        action="store_true",
        help="Run only live binary checks; skip cargo test-based tracks",
    )
    parser.add_argument(
        "--remote-endpoint",
        help="Optional remote LAN node base URL (e.g. http://192.168.2.8:8080)",
    )
    parser.add_argument(
        "--keep-workdir",
        action="store_true",
        help="Keep the temporary working directory (useful for debugging)",
    )
    parser.add_argument(
        "--remote-only",
        action="store_true",
        help="With --remote-endpoint, run only the remote node probes (skip local tracks)",
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="Print the full JSON telemetry report to stdout",
    )
    args = parser.parse_args()
    if args.remote_only and not args.remote_endpoint:
        parser.error("--remote-only requires --remote-endpoint")

    binary = resolve_binary(args.binary)
    workdir = Path(tempfile.mkdtemp(prefix="bitos-e2e-verify-"))
    report_path = Path(args.report).expanduser().resolve()
    cargo_tests = not args.skip_cargo
    started = time.monotonic()

    tracks: list[dict[str, Any]] = []
    cleanup: dict[str, Any] = {
        "ok": True,
        "terminated_pids": [],
        "orphan_pids": [],
    }
    interrupted = False
    try:
        env = isolated_env(workdir / "home-shared")
        if not args.remote_only:
            tracks.append(run_track1(binary, workdir, env, cargo_tests))
            tracks.append(run_track2(cargo_tests))
            tracks.append(run_track3(binary, workdir, env, cargo_tests))
            tracks.append(run_track4(cargo_tests))
        if args.remote_endpoint:
            tracks.append(run_remote_track(args.remote_endpoint))
    except KeyboardInterrupt:
        interrupted = True
        print("Interrupted; cleaning up child processes...", file=sys.stderr)
    finally:
        cleanup_after = cleanup_active_procs()
        if cleanup_after["terminated_pids"]:
            cleanup["terminated_pids"].extend(cleanup_after["terminated_pids"])
        if cleanup_after["orphan_pids"]:
            cleanup["orphan_pids"].extend(cleanup_after["orphan_pids"])
            cleanup["ok"] = False
        if args.keep_workdir:
            cleanup["workdir"] = str(workdir)
        else:
            shutil.rmtree(workdir, ignore_errors=True)
    if interrupted:
        cleanup_orphans_after_abort()

    pass_count = sum(1 for track in tracks if track["status"] == "PASS")
    fail_count = sum(1 for track in tracks if track["status"] == "FAIL")
    skip_count = sum(1 for track in tracks if track["status"] == "SKIPPED")
    overall = "FAIL" if fail_count > 0 or not cleanup["ok"] or interrupted else "PASS"

    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "duration_ms": int((time.monotonic() - started) * 1000),
        "host": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "git": git_metadata(),
        "binary": str(binary),
        "cargo_tests_enabled": cargo_tests and not args.remote_only,
        "tracks": tracks,
        "summary": {
            "overall": overall,
            "tracks_total": len(tracks),
            "passed": pass_count,
            "failed": fail_count,
            "skipped": skip_count,
        },
        "cleanup": cleanup,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.print_json:
        print(json.dumps(report, indent=2))
    else:
        print(f"BitOS E2E verification: {overall}")
        print(
            f"  host={report['host']['hostname']} git={report['git']['commit'] or 'unknown'}"
            f" binary={binary} duration_ms={report['duration_ms']}"
        )
        for track in tracks:
            print(f"[{track['status']}] {track['id']} ({track['duration_ms']} ms)")
            print(f"        {track['title']}")
            if track.get("skip_reason"):
                print(f"        skipped: {track['skip_reason']}")
            for step in track.get("steps", []):
                detail = step.get("detail")
                if isinstance(detail, dict):
                    detail_text = json.dumps(detail, separators=(",", ":"))
                else:
                    detail_text = str(detail)
                if len(detail_text) > 140:
                    detail_text = detail_text[:137] + "..."
                print(
                    f"    [{step['status']}] {step['name']} ({step['duration_ms']} ms) {detail_text}"
                )
        print(
            f"Tracks: {pass_count} passed, {fail_count} failed, {skip_count} skipped"
            f" | cleanup_ok={cleanup['ok']}"
        )
        print(f"Telemetry report: {report_path}")
    return 0 if overall == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
