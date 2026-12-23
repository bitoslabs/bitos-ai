#!/usr/bin/env python3
"""Reference GPU worker template for `service: image-gen` (T-16.6).

Wire contract (NIP-90 generalized DVM + Blossom BUD-01)
========================================================

Capability advertisement (`kind: 31990`, parameterized replaceable)
--------------------------------------------------------------------
* Tags:
  - `["d", "bitos-ai-node"]`, `["status", "online"]`
  - `["model", "sdxl"]`
  - `["service", "image-gen"]`
  - `["mode", "paid"]`
  - `["pricing", "25000:per_request"]`
  - `["hardware", "gpu-cuda"]`
* Content: JSON matching `bitos-ai-net`'s `NodeCapability`:
  ``{"node_pubkey": ..., "models": ["sdxl"], "vram_mb": 8192, "ram_mb": 32768,
  "price_msats_per_1k_tokens": 0, "x25519_pubkey_hex": ..., "status": "online",
  "service_types": ["image-gen"], "mode": "paid",
  "pricing": {"amount_msats": 25000, "unit": "per_request"},
  "hardware_class": "gpu-cuda"}``

Job request (`kind: 5000`)
--------------------------
* `["i", <prompt>, "text"]` carries the positive prompt as the request payload.
* `["service", "image-gen"]` and `["bid", <msats>, "msats"]` (or `"sats"`).
* Optional `param` tags (`["param", key, value]`):
  - `negative_prompt`: negative prompt text
  - `size`: `"WIDTHxHEIGHT"` (default `"1024x1024"`, each side `1..=8192`)
  - `seed`: unsigned 64-bit integer
  - `format`: `"png"` (default) or `"webp"`
  - `steps`: positive diffusion step count
* Optional `["p", <provider_pubkey>]` targets a specific worker.

Job result (`kind: 6000`)
------------------------
* Tags:
  - `["e", <request_event_id>]` and `["p", <client_pubkey>]`
  - `["service", "image-gen"]`
  - `["x", <artifact_sha256>]` (64-char lowercase hex Blossom hash)
  - `["m", <mime_type>]` (`image/png` or `image/webp`)
* Content: JSON summary
  ``{"sha256": ..., "format": "png|webp", "width": ..., "height": ...,
  "seed": ..., "prompt": ...}``
* The encoded image bytes themselves are stored out-of-band on Blossom
  (`PUT <base>/upload` with `Content-Type: image/...` and `X-SHA-256`, fetched
  via `GET <base>/<sha256>`). Callers MUST recompute SHA-256 after download and
  reject mismatches.

Signing and standalone mode
---------------------------
`nostr_common.py` provides stdlib-only BIP-340 signing and a WebSocket relay
client. `--nsec` signs emitted event templates, `--relay` publishes them, and
`--serve` runs the worker loop: advertise `kind: 31990`, poll `kind: 5000`
requests, upload the artifact to Blossom, and publish `kind: 6000` results.
Private keys are never printed or logged.

Backends
--------
`--backend sd-cpp|comfyui|flux` selects the argument convention. `--command`
overrides the executable (shell-like split with `shlex.split`), e.g.
`--command "/opt/sd.cpp/build/bin/sd"` or `--command "python3 bridge.py"`.
* `sd-cpp` (default binary `sd`): `-p`, `-n`, `-W`, `-H`, `-s`, `-o`, `--steps`.
* `comfyui` / `flux` bridges (default `comfyui-bridge` / `flux-bridge`):
  `--prompt`, `--negative-prompt`, `--width`, `--height`, `--seed`,
  `--format`, `--steps`, `--output`.
The output extension (`.png` / `.webp`) selects the artifact encoding.

Run `python3 scripts/workers/image_gen_worker.py --self-test` for an offline
stdlib-only contract check.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import http.client
import json
import os
import shlex
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import nostr_common as nostr

SERVICE_IMAGE_GEN = "image-gen"
DEFAULT_HARDWARE_CLASS = "gpu-cuda"
DEFAULT_MODELS: Tuple[str, ...] = ("sdxl",)
DEFAULT_PRICE_MSATS = 25_000
DEFAULT_PRICING_UNIT = "per_request"
DEFAULT_MODE = "paid"
DEFAULT_SIZE: Tuple[int, int] = (1024, 1024)
MAX_IMAGE_DIMENSION = 8192
DEFAULT_RAM_MB = 32_768
DEFAULT_VRAM_MB = 8_192
KIND_NODE_CAPABILITY = 31_990
KIND_DVM_GENERAL_REQUEST = 5000
KIND_DVM_GENERAL_RESULT = 6000
NODE_CAPABILITY_D_TAG = "bitos-ai-node"
DEFAULT_BACKENDS: Dict[str, str] = {
    "sd-cpp": "sd",
    "comfyui": "comfyui-bridge",
    "flux": "flux-bridge",
}
# format label -> (mime_type, file extension)
IMAGE_FORMATS: Dict[str, Tuple[str, str]] = {
    "png": ("image/png", "png"),
    "webp": ("image/webp", "webp"),
}


class WorkerError(Exception):
    """Typed worker/contract failure."""


class ImageGenParams:
    """Validated parameters for one `image-gen` job."""

    __slots__ = (
        "prompt",
        "negative_prompt",
        "width",
        "height",
        "seed",
        "format",
        "steps",
    )

    def __init__(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        width: int = DEFAULT_SIZE[0],
        height: int = DEFAULT_SIZE[1],
        seed: Optional[int] = None,
        format: str = "png",
        steps: Optional[int] = None,
    ) -> None:
        self.prompt = prompt
        self.negative_prompt = negative_prompt
        self.width = width
        self.height = height
        self.seed = seed
        self.format = format
        self.steps = steps

    def validate(self) -> None:
        if not self.prompt.strip():
            raise WorkerError("image-gen prompt must not be empty")
        if not (1 <= self.width <= MAX_IMAGE_DIMENSION) or not (
            1 <= self.height <= MAX_IMAGE_DIMENSION
        ):
            raise WorkerError(
                f"image-gen dimensions {self.width}x{self.height} out of range "
                f"(each side must be 1..={MAX_IMAGE_DIMENSION})"
            )
        if self.format not in IMAGE_FORMATS:
            raise WorkerError(
                f"unsupported image-gen format `{self.format}` (expected png | webp)"
            )
        if self.steps is not None and self.steps <= 0:
            raise WorkerError("image-gen steps must be greater than zero when provided")
        if self.seed is not None and not (0 <= self.seed <= (1 << 64) - 1):
            raise WorkerError("image-gen seed must be an unsigned 64-bit integer")

    @property
    def mime_type(self) -> str:
        return image_mime_type(self.format)

    @property
    def extension(self) -> str:
        return IMAGE_FORMATS[self.format][1]


@dataclass(frozen=True)
class ImageGenOutput:
    """Encoded image artifact returned by a backend."""

    data: bytes
    width: int
    height: int
    seed: int
    format: str

    @property
    def mime_type(self) -> str:
        return image_mime_type(self.format)


def image_mime_type(image_format: str) -> str:
    normalized = image_format.strip().lower()
    if normalized not in IMAGE_FORMATS:
        raise WorkerError(
            f"unsupported image-gen format `{image_format}` (expected png | webp)"
        )
    return IMAGE_FORMATS[normalized][0]


def parse_image_format(raw: str) -> str:
    normalized = raw.strip().lower()
    if normalized not in IMAGE_FORMATS:
        raise WorkerError(
            f"unsupported image-gen format `{raw}` (expected png | webp)"
        )
    return normalized


def parse_size(raw: str) -> Tuple[int, int]:
    text = raw.strip()
    lowered = text.lower()
    if lowered.count("x") != 1:
        raise WorkerError(
            f"invalid image-gen size `{raw}` (expected WIDTHxHEIGHT, e.g. 1024x1024)"
        )
    width_raw, height_raw = lowered.split("x", 1)
    width_raw = width_raw.strip()
    height_raw = height_raw.strip()
    if not width_raw or not height_raw:
        raise WorkerError(
            f"invalid image-gen size `{raw}` (expected WIDTHxHEIGHT, e.g. 1024x1024)"
        )
    try:
        width = int(width_raw, 10)
        height = int(height_raw, 10)
    except ValueError as exc:
        raise WorkerError(
            f"invalid image-gen size `{raw}` (expected WIDTHxHEIGHT, e.g. 1024x1024)"
        ) from exc
    return width, height


def _parse_optional_uint(params: Mapping[str, str], key: str, bits: int) -> Optional[int]:
    raw = params.get(key)
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw.strip(), 10)
    except ValueError as exc:
        raise WorkerError(f"invalid image-gen `{key}` value `{raw}`: {exc}") from exc
    if value < 0 or value > (1 << bits) - 1:
        raise WorkerError(f"invalid image-gen `{key}` value `{raw}` (out of range)")
    return value


def parse_request_params(
    prompt: str, params: Mapping[str, str]
) -> ImageGenParams:
    """Parse prompt + `param` tag map into validated [`ImageGenParams`]."""
    negative = params.get("negative_prompt")
    negative_prompt: Optional[str] = None
    if negative is not None and negative.strip():
        negative_prompt = negative.strip()

    size_raw = params.get("size")
    if size_raw is not None and size_raw.strip():
        width, height = parse_size(size_raw)
    else:
        width, height = DEFAULT_SIZE

    seed = _parse_optional_uint(params, "seed", 64)
    steps = _parse_optional_uint(params, "steps", 32)
    format_raw = params.get("format")
    image_format = (
        parse_image_format(format_raw)
        if format_raw is not None and format_raw.strip()
        else "png"
    )

    parsed = ImageGenParams(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        seed=seed,
        format=image_format,
        steps=steps,
    )
    parsed.validate()
    return parsed


def first_tag_value(event: Mapping[str, Any], name: str) -> Optional[str]:
    tags = event.get("tags", [])
    if not isinstance(tags, list):
        return None
    for tag in tags:
        if isinstance(tag, list) and len(tag) >= 2 and tag[0] == name:
            return str(tag[1])
    return None


def parse_request_event(event: Mapping[str, Any]) -> ImageGenParams:
    """Validate a `kind: 5000` request template and extract [`ImageGenParams`]."""
    if event.get("kind") != KIND_DVM_GENERAL_REQUEST:
        raise WorkerError(
            f"expected service request kind {KIND_DVM_GENERAL_REQUEST}, "
            f"got {event.get('kind')}"
        )
    service = first_tag_value(event, "service")
    if service is None or service.strip().lower() != SERVICE_IMAGE_GEN:
        raise WorkerError(
            f"service worker serves `{SERVICE_IMAGE_GEN}`, got `{service}`"
        )
    prompt = first_tag_value(event, "i")
    if prompt is None:
        raise WorkerError("NIP-90 request missing `i` input tag")

    params: Dict[str, str] = {}
    tags = event.get("tags", [])
    if isinstance(tags, list):
        for tag in tags:
            if (
                isinstance(tag, list)
                and len(tag) >= 3
                and tag[0] == "param"
                and str(tag[1]).strip()
            ):
                params[str(tag[1])] = str(tag[2])
    return parse_request_params(prompt, params)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_sha256_hex(value: str) -> str:
    trimmed = value.strip()
    if len(trimmed) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in trimmed):
        raise WorkerError(
            f"invalid SHA-256 digest `{trimmed}` (expected 64 hex characters)"
        )
    return trimmed.lower()


def verify_artifact_hash(data: bytes, expected_sha256: str) -> None:
    expected = validate_sha256_hex(expected_sha256)
    actual = sha256_hex(data)
    if not hmac.compare_digest(actual, expected):
        raise WorkerError(
            f"image-gen artifact hash mismatch: expected {expected}, got {actual}"
        )


class BlossomClient:
    """Minimal BUD-01 Blossom HTTP client (PUT/GET by SHA-256, stdlib only)."""

    def __init__(self, base_url: str, timeout: float = 30.0) -> None:
        base = base_url.strip().rstrip("/")
        if not base.startswith(("http://", "https://")):
            raise WorkerError(f"invalid Blossom base URL `{base_url}`")
        self.base_url = base
        self.timeout = timeout

    def url_for(self, sha256: str) -> str:
        return f"{self.base_url}/{sha256}"

    def put_blob(self, data: bytes, mime_type: str) -> Dict[str, Any]:
        if not data:
            raise WorkerError("refusing to upload empty blob to Blossom")
        sha = sha256_hex(data)
        request = urllib.request.Request(
            f"{self.base_url}/upload",
            data=data,
            method="PUT",
            headers={
                "Content-Type": mime_type,
                "Content-Length": str(len(data)),
                "X-SHA-256": sha,
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read()
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            raise WorkerError(f"Blossom upload failed for {sha}: {exc}") from exc

        descriptor: Optional[Dict[str, Any]] = None
        if body:
            try:
                parsed = json.loads(body.decode("utf-8"))
                if isinstance(parsed, dict):
                    descriptor = parsed
            except (UnicodeDecodeError, json.JSONDecodeError):
                descriptor = None
        if descriptor is None:
            descriptor = {
                "sha256": sha,
                "size": len(data),
                "mime_type": mime_type,
                "urls": [self.url_for(sha)],
            }
        returned_sha = str(descriptor.get("sha256", sha)).strip().lower()
        if returned_sha != sha:
            raise WorkerError(
                f"Blossom upload returned hash `{returned_sha}` for expected `{sha}`"
            )
        descriptor["sha256"] = sha
        return descriptor

    def put_verified_blob(
        self, data: bytes, mime_type: str
    ) -> Tuple[str, Dict[str, Any]]:
        sha = sha256_hex(data)
        descriptor = self.put_blob(data, mime_type)
        if str(descriptor.get("sha256", "")).strip().lower() != sha:
            raise WorkerError(
                f"Blossom descriptor hash `{descriptor.get('sha256')}` does not match `{sha}`"
            )
        return sha, descriptor

    def get_blob(self, sha256: str) -> bytes:
        expected = validate_sha256_hex(sha256)
        request = urllib.request.Request(self.url_for(expected), method="GET")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = response.read()
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            raise WorkerError(f"Blossom download failed for {expected}: {exc}") from exc
        verify_artifact_hash(data, expected)
        return data


def build_capability(
    provider_pubkey: str = "",
    x25519_pubkey: Optional[str] = None,
    hardware_class: str = DEFAULT_HARDWARE_CLASS,
    service_types: Optional[Sequence[str]] = None,
    models: Optional[Sequence[str]] = None,
    price_msats: int = DEFAULT_PRICE_MSATS,
    pricing_unit: str = DEFAULT_PRICING_UNIT,
    mode: str = DEFAULT_MODE,
    ram_mb: int = DEFAULT_RAM_MB,
    vram_mb: int = DEFAULT_VRAM_MB,
    status: str = "online",
    updated_at: int = 0,
) -> Dict[str, Any]:
    """Build the `kind: 31990` capability content (`NodeCapability` JSON)."""
    if not hardware_class.strip():
        raise WorkerError("hardware_class must not be empty")
    if pricing_unit == "free":
        price_msats = 0
    elif price_msats <= 0:
        raise WorkerError("paid service advertisement requires price_msats > 0")

    capability: Dict[str, Any] = {
        "node_pubkey": provider_pubkey,
        "models": list(models if models is not None else DEFAULT_MODELS),
        "quantizations": [],
        "vram_mb": vram_mb,
        "ram_mb": ram_mb,
        "price_msats_per_1k_tokens": 0,
        "status": status,
        "updated_at": updated_at,
        "service_types": list(service_types)
        if service_types is not None
        else [SERVICE_IMAGE_GEN],
        "mode": mode,
        "pricing": {"amount_msats": price_msats, "unit": pricing_unit},
        "hardware_class": hardware_class,
    }
    if x25519_pubkey is not None:
        capability["x25519_pubkey_hex"] = x25519_pubkey
    return capability


def build_capability_event(
    capability: Mapping[str, Any],
    provider_pubkey: str = "",
    created_at: Optional[int] = None,
) -> Dict[str, Any]:
    """Build an unsigned `kind: 31990` parameterized replaceable event template."""
    models = list(capability.get("models", []))
    service_types = list(capability.get("service_types", [SERVICE_IMAGE_GEN]))
    if not service_types:
        raise WorkerError("capability service_types must not be empty")
    mode = str(capability.get("mode", DEFAULT_MODE))
    pricing = capability.get("pricing", {})
    amount_msats = int(pricing.get("amount_msats", 0))
    pricing_unit = str(pricing.get("unit", DEFAULT_PRICING_UNIT))
    hardware_class = str(capability.get("hardware_class", "")).strip()
    if not hardware_class:
        raise WorkerError("capability hardware_class must not be empty")

    tags: List[List[str]] = [
        ["d", NODE_CAPABILITY_D_TAG],
        ["status", str(capability.get("status", "online"))],
    ]
    for model in models:
        tags.append(["model", str(model)])
    for service in service_types:
        tags.append(["service", str(service)])
    tags.append(["mode", mode])
    tags.append(["pricing", f"{amount_msats}:{pricing_unit}"])
    tags.append(["hardware", hardware_class])

    content = json.dumps(dict(capability), separators=(",", ":"))
    pubkey = provider_pubkey or str(capability.get("node_pubkey", ""))
    return {
        "kind": KIND_NODE_CAPABILITY,
        "pubkey": pubkey,
        "created_at": int(time.time()) if created_at is None else created_at,
        "tags": tags,
        "content": content,
    }


def build_result_tags(
    request_event: Mapping[str, Any], artifact_sha256: str, mime_type: str
) -> List[List[str]]:
    """Build the `kind: 6000` correlation + Blossom artifact tags."""
    sha = validate_sha256_hex(artifact_sha256)
    request_id = str(request_event.get("id", "")).strip()
    client_pubkey = str(request_event.get("pubkey", "")).strip()
    if not request_id:
        raise WorkerError("request event is missing its `id` for result correlation")
    if not client_pubkey:
        raise WorkerError("request event is missing its `pubkey` for result tagging")
    if not mime_type.strip():
        raise WorkerError("result MIME type must not be empty")
    return [
        ["e", request_id],
        ["p", client_pubkey],
        ["service", SERVICE_IMAGE_GEN],
        ["x", sha],
        ["m", mime_type],
    ]


def build_result_event_template(
    request_event: Mapping[str, Any],
    params: ImageGenParams,
    output: ImageGenOutput,
    provider_pubkey: str = "",
    created_at: Optional[int] = None,
) -> Dict[str, Any]:
    """Build an unsigned `kind: 6000` result event template with JSON summary."""
    if output.width <= 0 or output.height <= 0:
        raise WorkerError(
            f"image-gen output dimensions must be positive, got {output.width}x{output.height}"
        )
    image_format = parse_image_format(output.format)
    if not output.data:
        raise WorkerError("image-gen engine produced empty artifact bytes")
    sha = sha256_hex(output.data)
    verify_artifact_hash(output.data, sha)
    mime = image_mime_type(image_format)
    summary = {
        "sha256": sha,
        "format": image_format,
        "width": output.width,
        "height": output.height,
        "seed": output.seed,
        "prompt": params.prompt,
    }
    tags = build_result_tags(request_event, sha, mime)
    return {
        "kind": KIND_DVM_GENERAL_RESULT,
        "pubkey": provider_pubkey,
        "created_at": int(time.time()) if created_at is None else created_at,
        "tags": tags,
        "content": json.dumps(summary, separators=(",", ":")),
    }


def build_backend_command(
    backend: str,
    command: Optional[str],
    params: ImageGenParams,
    output_path: str,
) -> List[str]:
    """Build the subprocess argv for `sd-cpp`, `comfyui`, or `flux` bridge."""
    if backend not in DEFAULT_BACKENDS:
        raise WorkerError(
            f"unsupported backend `{backend}` (expected sd-cpp | comfyui | flux)"
        )
    executable = (
        shlex.split(command)
        if command is not None and command.strip()
        else [DEFAULT_BACKENDS[backend]]
    )
    if not executable:
        raise WorkerError("backend command must not be empty")
    seed = params.seed if params.seed is not None else 0

    if backend == "sd-cpp":
        args = ["-p", params.prompt]
        if params.negative_prompt:
            args.extend(["-n", params.negative_prompt])
        args.extend(
            [
                "-W",
                str(params.width),
                "-H",
                str(params.height),
                "-s",
                str(seed),
                "-o",
                output_path,
            ]
        )
        if params.steps is not None:
            args.extend(["--steps", str(params.steps)])
        return executable + args

    args = [
        "--prompt",
        params.prompt,
        "--width",
        str(params.width),
        "--height",
        str(params.height),
        "--seed",
        str(seed),
        "--format",
        params.format,
        "--output",
        output_path,
    ]
    if params.negative_prompt:
        args.extend(["--negative-prompt", params.negative_prompt])
    if params.steps is not None:
        args.extend(["--steps", str(params.steps)])
    return executable + args


def generate_image(
    params: ImageGenParams,
    backend: str = "sd-cpp",
    command: Optional[str] = None,
    timeout: float = 300.0,
) -> ImageGenOutput:
    """Run the configured GPU backend and read back encoded image bytes."""
    params.validate()
    with tempfile.TemporaryDirectory(prefix="bitos-image-gen-") as temp_dir:
        output_path = os.path.join(temp_dir, f"artifact.{params.extension}")
        argv = build_backend_command(backend, command, params, output_path)
        try:
            completed = subprocess.run(
                argv,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except FileNotFoundError as exc:
            raise WorkerError(f"backend command not found: {argv[0]!r}") from exc
        except subprocess.TimeoutExpired as exc:
            raise WorkerError(
                f"backend command timed out after {timeout}s: {argv[0]!r}"
            ) from exc
        except OSError as exc:
            raise WorkerError(f"failed to execute backend `{argv[0]!r}`: {exc}") from exc
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()[-1000:]
            raise WorkerError(
                f"backend command failed with exit code {completed.returncode}: {detail}"
            )
        if not os.path.isfile(output_path):
            raise WorkerError(f"backend did not produce output file `{output_path}`")
        data = Path(output_path).read_bytes()
        if not data:
            raise WorkerError("backend produced an empty image artifact")
        seed = params.seed if params.seed is not None else 0
        return ImageGenOutput(
            data=data,
            width=params.width,
            height=params.height,
            seed=seed,
            format=params.format,
        )


def make_sample_png() -> bytes:
    """Build a valid 1x1 RGBA PNG using only stdlib (`struct` + `zlib`)."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)
    idat = zlib.compress(b"\x00\xff\x00\x00\xff")
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", idat)
        + chunk(b"IEND", b"")
    )


def _expect_error(callable_obj: Any, label: str) -> None:
    try:
        callable_obj()
    except WorkerError:
        return
    raise AssertionError(f"expected WorkerError for {label}")


def run_self_test() -> None:
    """Offline stdlib-only verification of the full image-gen contract."""
    nostr.self_test()
    provider_pubkey = "11" * 32
    client_pubkey = "22" * 32
    worker_pubkey = "33" * 32
    x25519_pubkey = "ab" * 32

    # 1. Capability advertisement: gpu-cuda + image-gen + per_request pricing.
    capability = build_capability(
        provider_pubkey=provider_pubkey, x25519_pubkey=x25519_pubkey
    )
    assert capability["hardware_class"] == "gpu-cuda"
    assert capability["service_types"] == [SERVICE_IMAGE_GEN]
    assert capability["mode"] == "paid"
    assert capability["pricing"] == {
        "amount_msats": DEFAULT_PRICE_MSATS,
        "unit": "per_request",
    }
    assert capability["models"] == ["sdxl"]
    assert capability["ram_mb"] == DEFAULT_RAM_MB
    assert capability["vram_mb"] == DEFAULT_VRAM_MB
    assert capability["x25519_pubkey_hex"] == x25519_pubkey

    capability_event = build_capability_event(
        capability, provider_pubkey=provider_pubkey, created_at=1_700_000_000
    )
    assert capability_event["kind"] == KIND_NODE_CAPABILITY == 31_990
    assert first_tag_value(capability_event, "service") == "image-gen"
    assert first_tag_value(capability_event, "hardware") == "gpu-cuda"
    assert first_tag_value(capability_event, "pricing") == "25000:per_request"
    assert first_tag_value(capability_event, "mode") == "paid"
    assert first_tag_value(capability_event, "d") == NODE_CAPABILITY_D_TAG
    assert json.loads(capability_event["content"]) == capability

    # 2. Request parsing: prompt + negative_prompt/size/seed/format/steps params.
    request_event = {
        "id": "req-event-id-001",
        "pubkey": client_pubkey,
        "created_at": 1_700_000_001,
        "kind": KIND_DVM_GENERAL_REQUEST,
        "tags": [
            ["i", "a red fox in snow", "text"],
            ["service", SERVICE_IMAGE_GEN],
            ["bid", str(DEFAULT_PRICE_MSATS), "msats"],
            ["param", "negative_prompt", "blurry"],
            ["param", "size", "512x768"],
            ["param", "seed", "42"],
            ["param", "format", "webp"],
            ["param", "steps", "20"],
        ],
        "content": "",
    }
    parsed = parse_request_event(request_event)
    assert parsed.prompt == "a red fox in snow"
    assert parsed.negative_prompt == "blurry"
    assert (parsed.width, parsed.height) == (512, 768)
    assert parsed.seed == 42
    assert parsed.format == "webp"
    assert parsed.steps == 20
    assert parsed.mime_type == "image/webp"
    assert parsed.extension == "webp"

    defaults = parse_request_params("a quiet lake", {})
    assert (defaults.width, defaults.height) == (1024, 1024)
    assert defaults.format == "png"
    assert defaults.seed is None and defaults.steps is None
    _expect_error(lambda: parse_request_params("   ", {}), "empty prompt")
    _expect_error(
        lambda: parse_request_params("p", {"size": "0x512"}), "zero dimension"
    )
    _expect_error(
        lambda: parse_request_params("p", {"format": "jpeg"}), "bad format"
    )
    _expect_error(lambda: parse_request_params("p", {"seed": "-1"}), "negative seed")
    _expect_error(lambda: parse_request_params("p", {"steps": "0"}), "zero steps")
    _expect_error(
        lambda: parse_request_event({"kind": 5000, "tags": [["i", "x"], ["service", "ocr"]]}),
        "wrong service",
    )

    # 3. Backend command templates for sd.cpp / ComfyUI / Flux bridges.
    sd_argv = build_backend_command("sd-cpp", None, parsed, "/tmp/out.webp")
    assert sd_argv[0] == "sd" and "-p" in sd_argv and "--steps" in sd_argv
    comfy_argv = build_backend_command(
        "comfyui", "python3 bridge.py", parsed, "/tmp/out.webp"
    )
    assert comfy_argv[:2] == ["python3", "bridge.py"]
    assert "--prompt" in comfy_argv and "--format" in comfy_argv
    flux_argv = build_backend_command("flux", None, parsed, "/tmp/out.webp")
    assert flux_argv[0] == "flux-bridge" and "--seed" in flux_argv
    _expect_error(
        lambda: build_backend_command("unknown", None, parsed, "/tmp/out.webp"),
        "unknown backend",
    )

    # 4. Artifact SHA-256 computation and verification with sample PNG bytes.
    sample_png = make_sample_png()
    assert sample_png.startswith(b"\x89PNG\r\n\x1a\n")
    sample_sha = sha256_hex(sample_png)
    assert len(sample_sha) == 64
    verify_artifact_hash(sample_png, sample_sha)
    verify_artifact_hash(sample_png, sample_sha.upper())
    _expect_error(
        lambda: verify_artifact_hash(sample_png, "0" * 64), "wrong expected hash"
    )
    _expect_error(
        lambda: verify_artifact_hash(sample_png + b"x", sample_sha), "tampered bytes"
    )
    _expect_error(lambda: verify_artifact_hash(sample_png, "not-hex"), "bad digest")

    # 5. Simulate the kind: 6000 result tags + JSON summary.
    png_params = parse_request_params(
        "a red fox in snow",
        {
            "negative_prompt": "blurry",
            "size": "512x768",
            "seed": "42",
            "format": "png",
            "steps": "20",
        },
    )
    output = ImageGenOutput(
        data=sample_png, width=512, height=768, seed=42, format="png"
    )
    result_event = build_result_event_template(
        request_event,
        png_params,
        output,
        provider_pubkey=worker_pubkey,
        created_at=1_700_000_002,
    )
    assert result_event["kind"] == KIND_DVM_GENERAL_RESULT == 6000
    assert first_tag_value(result_event, "e") == request_event["id"]
    assert first_tag_value(result_event, "p") == client_pubkey
    assert first_tag_value(result_event, "service") == "image-gen"
    assert first_tag_value(result_event, "x") == sample_sha
    assert first_tag_value(result_event, "m") == "image/png"
    summary = json.loads(result_event["content"])
    assert summary == {
        "sha256": sample_sha,
        "format": "png",
        "width": 512,
        "height": 768,
        "seed": 42,
        "prompt": "a red fox in snow",
    }
    # Blossom descriptor URL contract (no network in self-test).
    client = BlossomClient("http://127.0.0.1:3000/")
    assert client.url_for(sample_sha) == f"http://127.0.0.1:3000/{sample_sha}"
    _expect_error(lambda: BlossomClient("ftp://bad"), "invalid Blossom URL")
    _expect_error(
        lambda: build_result_tags(request_event, sample_sha, ""),
        "empty result MIME type",
    )

    print(
        "self-test OK: kind 31990 advertises service_types=[image-gen] "
        "hardware_class=gpu-cuda pricing=25000:per_request mode=paid; "
        "request params parsed; sample PNG sha256 verified; "
        f"kind 6000 result tags carry e/p/service/x/m ({sample_sha[:12]}...)"
    )


def _load_request_json(path: str) -> Mapping[str, Any]:
    if path == "-":
        raw = sys.stdin.read()
    else:
        raw = Path(path).read_text(encoding="utf-8")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise WorkerError(f"invalid request JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise WorkerError("request JSON must be an event object")
    return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="BitOS GPU image-gen worker template (service: image-gen)",
    )
    parser.add_argument(
        "--backend",
        choices=sorted(DEFAULT_BACKENDS),
        default="sd-cpp",
        help="GPU backend argument convention (default: sd-cpp)",
    )
    parser.add_argument(
        "--command",
        default=None,
        help="Override backend executable, e.g. '/opt/sdcpp/bin/sd' or 'python3 bridge.py'",
    )
    parser.add_argument(
        "--blossom",
        default=os.environ.get("BITOS_BLOSSOM_URL", "http://127.0.0.1:3000"),
        help="Blossom base URL for BUD-01 PUT/GET",
    )
    parser.add_argument("--timeout", type=float, default=300.0, help="Timeout in seconds")
    parser.add_argument(
        "--provider-pubkey",
        default=os.environ.get("BITOS_PROVIDER_PUBKEY", ""),
        help="Provider Nostr pubkey for advertisement/result templates",
    )
    parser.add_argument(
        "--x25519-pubkey",
        default=None,
        help="Optional provider X25519 pubkey hex for NIP-44 E2EE advertisement",
    )
    parser.add_argument(
        "--hardware-class",
        default=DEFAULT_HARDWARE_CLASS,
        help="Advertised hardware class (default: gpu-cuda)",
    )
    parser.add_argument(
        "--request-json",
        default=None,
        help="Path to a kind: 5000 request template JSON, or '-' for stdin",
    )
    parser.add_argument("--prompt", default=None, help="Direct prompt (without --request-json)")
    parser.add_argument("--negative-prompt", default=None)
    parser.add_argument("--size", default="1024x1024")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--format", default="png")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument(
        "--print-capability",
        action="store_true",
        help="Print an unsigned kind: 31990 capability event template and exit",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline stdlib-only contract verification and exit",
    )
    nostr.add_relay_arguments(parser)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0

    if args.serve:
        try:
            key = nostr.load_key(args.nsec)
            relays = nostr.resolve_relays(args.relay)
            capability = build_capability(
                provider_pubkey=key.pubkey_hex,
                x25519_pubkey=args.x25519_pubkey,
                hardware_class=args.hardware_class,
            )
            advertisement = build_capability_event(
                capability, provider_pubkey=key.pubkey_hex
            )
            blossom = BlossomClient(args.blossom, timeout=args.timeout)

            def handle(req: Mapping[str, Any]) -> List[Dict[str, Any]]:
                params = parse_request_event(req)
                output = generate_image(
                    params,
                    backend=args.backend,
                    command=args.command,
                    timeout=args.timeout,
                )
                blossom.put_verified_blob(output.data, output.mime_type)
                return [
                    build_result_event_template(
                        req,
                        params,
                        output,
                        provider_pubkey=key.pubkey_hex,
                    )
                ]

            handled = nostr.run_relay_worker(
                key,
                relays,
                advertisement,
                {"kinds": [KIND_DVM_GENERAL_REQUEST], "#service": [SERVICE_IMAGE_GEN]},
                handle,
                max_events=args.max_events,
            )
            print(f"image-gen worker stopped after {handled} request(s)")
            return 0
        except Exception as exc:  # noqa: BLE001 - CLI boundary
            print(f"error: {exc}", file=sys.stderr)
            return 1

    publish_relays = nostr.resolve_relays(args.relay) if args.relay else []
    key = nostr.load_key(args.nsec) if (args.nsec or args.relay) else None
    provider_pubkey = key.pubkey_hex if key is not None else args.provider_pubkey

    try:
        capability = build_capability(
            provider_pubkey=provider_pubkey,
            x25519_pubkey=args.x25519_pubkey,
            hardware_class=args.hardware_class,
        )
        if args.print_capability:
            event = build_capability_event(
                capability, provider_pubkey=provider_pubkey
            )
            if key is not None:
                event = nostr.sign_event(key, event)
            if publish_relays:
                results = nostr.publish_events(publish_relays, [event])
                for url, accepted, detail in results:
                    status = "accepted" if accepted else "rejected"
                    print(f"relay {url}: {status} {detail}".strip(), file=sys.stderr)
                if not any(accepted for _, accepted, _ in results):
                    return 1
            print(json.dumps(event, separators=(",", ":")))
            return 0

        if args.request_json is None and args.prompt is None:
            parser.error(
                "provide --self-test, --print-capability, --request-json, or --prompt"
            )

        request_event: Optional[Mapping[str, Any]] = None
        if args.request_json is not None:
            request_event = _load_request_json(args.request_json)
            params = parse_request_event(request_event)
        else:
            params = parse_request_params(
                args.prompt,
                {
                    "negative_prompt": args.negative_prompt or "",
                    "size": args.size,
                    "seed": "" if args.seed is None else str(args.seed),
                    "format": args.format,
                    "steps": "" if args.steps is None else str(args.steps),
                },
            )

        output = generate_image(
            params,
            backend=args.backend,
            command=args.command,
            timeout=args.timeout,
        )
        blossom = BlossomClient(args.blossom, timeout=args.timeout)
        sha, descriptor = blossom.put_verified_blob(output.data, output.mime_type)

        if request_event is not None:
            result_event = build_result_event_template(
                request_event,
                params,
                output,
                provider_pubkey=provider_pubkey,
            )
            if key is not None:
                result_event = nostr.sign_event(key, result_event)
            if publish_relays:
                results = nostr.publish_events(publish_relays, [result_event])
                for url, accepted, detail in results:
                    status = "accepted" if accepted else "rejected"
                    print(f"relay {url}: {status} {detail}".strip(), file=sys.stderr)
                if not any(accepted for _, accepted, _ in results):
                    return 1
            print(
                json.dumps(
                    {
                        "sha256": sha,
                        "blossom": descriptor,
                        "result_event": result_event,
                    },
                    separators=(",", ":"),
                )
            )
        else:
            print(
                json.dumps(
                    {
                        "sha256": sha,
                        "format": output.format,
                        "width": output.width,
                        "height": output.height,
                        "seed": output.seed,
                        "blossom": descriptor,
                    },
                    separators=(",", ":"),
                )
            )
        return 0
    except (WorkerError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
