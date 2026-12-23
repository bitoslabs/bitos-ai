#!/usr/bin/env python3
"""Reference sidecar worker for the BitOS Intelligence `service: transcribe` contract.

This stdlib-only Python 3 template adapts `whisper.cpp` (or any compatible audio-to-text
binary) to the NIP-90 generalized service worker wire contract implemented in Rust by
`bitos-ai-net::services::transcribe` (T-16.4). Only the Python standard library is used,
so the pricing/formatting/self-test logic can be imported and tested without extra
packages. `nostr_common.py` provides stdlib-only BIP-340 signing and a WebSocket
relay client; `--nsec`/`--relay` sign and publish events, and `--serve` runs the
advertise/poll/process/publish worker loop.

Wire contract
-------------
All payloads travel through Blossom (BUD-01) content-addressed by lowercase SHA-256.
Large audio bytes and transcript artifacts are never embedded inside Nostr events.

* `kind: 31990` capability advertisement
    - `tags`: `["service", "transcribe"]`, `["mode", "paid"|"free"]`,
      `["pricing", "<amount_msats>:<per_sec|per_request|free>"]`,
      `["hardware", "cpu-x86"]` (or another hardware class).
    - `content`: JSON capability record.
* `kind: 5000` job request
    - `tags`: `["service", "transcribe"]`, `["i", "<audio_sha256>", "text"]`,
      `["x", "<audio_sha256>"]`, `["bid", "<msats>", "msats"]`, and `param` tags:
      `["param", "lang", "auto"|... ]`, `["param", "format", "srt"|"txt"|"json"]`,
      optional `["param", "unit", "per_sec"|"per_request"|"free"]`.
    - The requested `unit`, when present, must match the advertised pricing unit.
* `kind: 7000` progress feedback
    - `["status", "processing"]`, `["e", "<request_event_id>"]`,
      `["p", "<client_pubkey>"]`, empty content.
    - `["status", "partial"]`, same correlation tags, content = first transcript segment
      text (or `partial: N segments` when no segment text is available).
* `kind: 6000` final result
    - `tags`: `["e", "<request_event_id>"]`, `["p", "<client_pubkey>"]`,
      `["service", "transcribe"]`, `["x", "<artifact_sha256>"]`,
      `["m", "application/json"]`, `["amount", "<cost_msats>", "msats"]`,
      `["pricing", "<amount_msats>:<unit>"]`.
    - `content`: rendered transcript in the requested format (`srt` by default).
    - Blossom JSON artifact fields: `service`, `input_sha256`, `language`,
      `duration_ms`, `format`, `text`, `segments` (`start_ms`, `end_ms`, `text`),
      `cost_msats`, `pricing_unit`.

Pricing is exact integer math:
  - `free` -> 0 (amount must be 0)
  - `per_request` -> flat amount
  - `per_sec` -> `ceil(amount_msats * duration_ms / 1000)` (u128 in Rust)
  - `per_1k_tokens` is rejected as unsupported for transcription.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import nostr_common as nostr

SERVICE = "transcribe"
KIND_NODE_CAPABILITY = 31_990
KIND_DVM_REQUEST = 5000
NODE_CAPABILITY_D_TAG = "bitos-ai-node"
DEFAULT_AMOUNT_MSATS = 2000
DEFAULT_UNIT = "per_sec"
SUPPORTED_UNITS = ("per_sec", "per_request", "free")
SUPPORTED_FORMATS = ("srt", "txt", "json")
ARTIFACT_MIME_TYPE = "application/json"


def calculate_transcription_cost_msats(
    amount_msats: int, unit: str, duration_ms: int
) -> int:
    """Return exact transcription cost in millisatoshis for `duration_ms`."""
    if amount_msats < 0:
        raise ValueError(f"amount_msats must be >= 0, got {amount_msats}")
    if duration_ms < 0:
        raise ValueError(f"duration_ms must be >= 0, got {duration_ms}")
    if unit == "free":
        if amount_msats != 0:
            raise ValueError(
                f"free pricing unit requires amount_msats = 0, got {amount_msats}"
            )
        return 0
    if unit not in ("per_request", "per_sec"):
        if unit == "per_1k_tokens":
            raise ValueError(
                "pricing unit `per_1k_tokens` is not supported for transcribe"
            )
        raise ValueError(f"unknown pricing unit `{unit}`")
    if amount_msats == 0:
        raise ValueError(f"pricing unit `{unit}` requires amount_msats > 0")
    if unit == "per_request":
        return amount_msats
    # Exact ceil(amount_msats * duration_ms / 1000) with arbitrary-precision integers.
    return (amount_msats * duration_ms + 999) // 1000


def parse_params(params: dict[str, str] | None = None) -> dict[str, Any]:
    """Parse `kind: 5000` params into `{lang, format, unit}` with contract defaults."""
    raw = params or {}
    lang = (raw.get("lang") or "").strip() or "auto"
    fmt = (raw.get("format") or "srt").strip().lower()
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(
            f"unknown transcribe format `{fmt}` (expected srt | txt | json)"
        )
    unit_raw = raw.get("unit")
    unit = None
    if unit_raw is not None:
        unit = unit_raw.strip().lower()
        if unit == "per_1k_tokens":
            raise ValueError(
                "pricing unit `per_1k_tokens` is not supported for transcribe"
            )
        if unit not in SUPPORTED_UNITS:
            raise ValueError(f"unknown pricing unit `{unit}`")
    return {"lang": lang, "format": fmt, "unit": unit}


def validate_unit_for_pricing(requested_unit: str | None, advertised_unit: str) -> None:
    """Reject an explicit request `unit` that disagrees with advertised pricing."""
    if requested_unit is not None and requested_unit != advertised_unit:
        raise ValueError(
            f"transcribe request unit `{requested_unit}` does not match advertised "
            f"pricing unit `{advertised_unit}`"
        )


def format_srt_timestamp(ms: int) -> str:
    """Format milliseconds as SRT timestamp `HH:MM:SS,mmm`."""
    if ms < 0:
        raise ValueError(f"timestamp must be >= 0, got {ms}")
    hours, remainder = divmod(ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def to_srt(segments: list[dict[str, Any]]) -> str:
    """Render segments with 1-based numbering and `HH:MM:SS,mmm --> ...` timestamps."""
    lines: list[str] = []
    for index, segment in enumerate(segments, start=1):
        lines.append(str(index))
        lines.append(
            f"{format_srt_timestamp(int(segment['start_ms']))} --> "
            f"{format_srt_timestamp(int(segment['end_ms']))}"
        )
        lines.append(str(segment.get("text", "")).rstrip())
        lines.append("")
    return "\n".join(lines) + ("\n" if lines else "")


def render_output_text(result: dict[str, Any], fmt: str) -> str:
    """Render a `TranscribeResult` dict in `srt`, `txt`, or `json` format."""
    if fmt == "srt":
        return to_srt(result["segments"])
    if fmt == "txt":
        return str(result.get("text", ""))
    if fmt == "json":
        return json.dumps(result, ensure_ascii=False, indent=2)
    raise ValueError(f"unknown transcribe format `{fmt}`")


def build_output_document(
    input_sha256: str,
    result: dict[str, Any],
    fmt: str,
    amount_msats: int,
    unit: str,
) -> dict[str, Any]:
    """Build the Blossom JSON artifact for a completed transcription job."""
    expected = input_sha256.strip().lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError(
            f"invalid SHA-256 digest `{input_sha256}` (expected 64 hex characters)"
        )
    validate_unit_for_pricing(None, unit)
    cost_msats = calculate_transcription_cost_msats(
        amount_msats, unit, int(result["duration_ms"])
    )
    return {
        "service": SERVICE,
        "input_sha256": expected,
        "language": str(result.get("language") or "auto"),
        "duration_ms": int(result["duration_ms"]),
        "format": fmt,
        "text": render_output_text(result, fmt),
        "segments": [
            {
                "start_ms": int(segment["start_ms"]),
                "end_ms": int(segment["end_ms"]),
                "text": str(segment["text"]),
            }
            for segment in result.get("segments", [])
        ],
        "cost_msats": cost_msats,
        "pricing_unit": unit,
    }


def sha256_hex(data: bytes) -> str:
    """Lowercase hex SHA-256 digest of `data`."""
    return hashlib.sha256(data).hexdigest()


def verify_sha256(data: bytes, expected_sha256: str) -> str:
    """Verify `data` matches `expected_sha256`; return the normalized digest."""
    expected = expected_sha256.strip().lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError(
            f"invalid SHA-256 digest `{expected_sha256}` (expected 64 hex characters)"
        )
    actual = sha256_hex(data)
    if actual != expected:
        raise ValueError(
            f"Blossom blob integrity mismatch: expected {expected}, got {actual}"
        )
    return actual


def blossom_fetch(base_url: str, sha256: str, timeout: float = 30.0) -> bytes:
    """GET a Blossom blob by SHA-256 and verify its content hash before returning."""
    expected = sha256.strip().lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError(
            f"invalid SHA-256 digest `{sha256}` (expected 64 hex characters)"
        )
    url = f"{base_url.rstrip('/')}/{expected}"
    with urllib.request.urlopen(url, timeout=timeout) as response:
        data = response.read()
    verify_sha256(data, expected)
    return data


def blossom_put(
    base_url: str,
    data: bytes,
    mime_type: str = ARTIFACT_MIME_TYPE,
    timeout: float = 30.0,
) -> str:
    """PUT a content-addressed Blossom blob and return its verified SHA-256."""
    digest = sha256_hex(data)
    url = f"{base_url.rstrip('/')}/upload"
    request = urllib.request.Request(
        url,
        data=data,
        method="PUT",
        headers={"Content-Type": mime_type, "X-SHA-256": digest},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read()
        if body:
            try:
                descriptor = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                descriptor = {}
            reported = str(descriptor.get("sha256", digest)).lower()
            if reported != digest:
                raise ValueError(
                    f"Blossom store returned hash `{reported}` for expected `{digest}`"
                )
    return digest


def resolve_whisper_bin(explicit: str | None) -> str | None:
    """Resolve the whisper.cpp executable from `--whisper-bin` or PATH."""
    if explicit:
        path = Path(explicit)
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
        return None
    for candidate in ("whisper-cli", "whisper.cpp"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def _parse_whisper_timestamp(raw: str) -> int:
    """Parse whisper.cpp `HH:MM:SS,mmm` timestamps into milliseconds."""
    text = raw.strip().replace(".", ",")
    clock, _, millis_text = text.partition(",")
    parts = [int(part) for part in clock.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    hours, minutes, seconds = parts[-3:]
    millis = int(millis_text.ljust(3, "0")[:3]) if millis_text else 0
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + millis


def transcribe_with_whisper(
    whisper_bin: str,
    model_path: str,
    audio_bytes: bytes,
    params: dict[str, Any],
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Run whisper.cpp on `audio_bytes` and convert its JSON output to `TranscribeResult`."""
    with tempfile.TemporaryDirectory(prefix="bitos-transcribe-") as tmp:
        tmp_dir = Path(tmp)
        audio_path = tmp_dir / "audio.wav"
        out_prefix = tmp_dir / "transcript"
        audio_path.write_bytes(audio_bytes)
        command = [
            whisper_bin,
            "-m",
            model_path,
            "-f",
            str(audio_path),
            "-l",
            params["lang"],
            "-oj",
            "-of",
            str(out_prefix),
        ]
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"whisper.cpp failed with exit code {completed.returncode}: "
                f"{completed.stderr.strip()}"
            )
        json_path = out_prefix.with_suffix(".json")
        if not json_path.is_file():
            raise RuntimeError(f"whisper.cpp did not write `{json_path}`")
        payload = json.loads(json_path.read_text(encoding="utf-8"))

    segments: list[dict[str, Any]] = []
    for entry in payload.get("transcription", []):
        offsets = entry.get("offsets") or {}
        if "from" in offsets and "to" in offsets:
            start_ms = int(offsets["from"])
            end_ms = int(offsets["to"])
        else:
            timestamps = entry.get("timestamps") or {}
            start_ms = _parse_whisper_timestamp(str(timestamps.get("from", "0")))
            end_ms = _parse_whisper_timestamp(str(timestamps.get("to", "0")))
        if end_ms < start_ms:
            raise ValueError(
                f"invalid whisper segment: end {end_ms} ms before start {start_ms} ms"
            )
        segments.append(
            {
                "start_ms": start_ms,
                "end_ms": end_ms,
                "text": str(entry.get("text", "")).strip(),
            }
        )
    result_meta = payload.get("result") or {}
    language = str(result_meta.get("language") or params["lang"] or "auto")
    text = "\n".join(segment["text"] for segment in segments if segment["text"])
    duration_ms = max((segment["end_ms"] for segment in segments), default=0)
    return {
        "language": language,
        "duration_ms": duration_ms,
        "text": text,
        "segments": segments,
    }


def build_feedback_tags(request_id: str, client_pubkey: str, status: str) -> list[list[str]]:
    """Build `kind: 7000` progress feedback tags."""
    return [
        ["status", status],
        ["e", request_id],
        ["p", client_pubkey],
    ]


def build_result_tags(
    request_id: str,
    client_pubkey: str,
    output_sha256: str,
    cost_msats: int,
    amount_msats: int,
    unit: str,
) -> list[list[str]]:
    """Build `kind: 6000` final result tags."""
    return [
        ["e", request_id],
        ["p", client_pubkey],
        ["service", SERVICE],
        ["x", output_sha256],
        ["m", ARTIFACT_MIME_TYPE],
        ["amount", str(cost_msats), "msats"],
        ["pricing", f"{amount_msats}:{unit}"],
    ]


def _tag_value(tags: Any, name: str) -> str | None:
    for tag in tags or []:
        if len(tag) >= 2 and tag[0] == name:
            return str(tag[1])
    return None


def _param_map(tags: Any) -> dict[str, str]:
    params: dict[str, str] = {}
    for tag in tags or []:
        if len(tag) >= 3 and tag[0] == "param":
            params[str(tag[1])] = str(tag[2])
    return params


def build_advertisement_event(
    provider_pubkey: str = "",
    *,
    mode: str = "paid",
    amount_msats: int = DEFAULT_AMOUNT_MSATS,
    unit: str = DEFAULT_UNIT,
    hardware_class: str = "cpu-x86",
) -> dict[str, Any]:
    """Build an unsigned `kind: 31990` transcribe capability advertisement."""
    if mode not in ("paid", "free", "pool"):
        raise ValueError(f"unsupported service mode `{mode}`")
    if mode == "free":
        amount_msats, unit = 0, "free"
    pricing = {"amount_msats": int(amount_msats), "unit": unit}
    capability = {
        "node_pubkey": provider_pubkey,
        "models": [],
        "quantizations": [],
        "vram_mb": 0,
        "ram_mb": 4096,
        "price_msats_per_1k_tokens": 0,
        "status": "online",
        "updated_at": 0,
        "service_types": [SERVICE],
        "mode": mode,
        "pricing": pricing,
        "hardware_class": hardware_class,
    }
    tags = [
        ["d", NODE_CAPABILITY_D_TAG],
        ["status", "online"],
        ["service", SERVICE],
        ["mode", mode],
        ["pricing", f"{pricing['amount_msats']}:{pricing['unit']}"],
        ["hardware", hardware_class],
    ]
    return {
        "id": "",
        "pubkey": provider_pubkey,
        "created_at": 0,
        "kind": KIND_NODE_CAPABILITY,
        "tags": tags,
        "content": json.dumps(capability, ensure_ascii=False, separators=(",", ":")),
        "sig": "",
    }


def parse_transcribe_request(event: dict[str, Any]) -> dict[str, Any]:
    """Parse a `kind: 5000` transcribe request into request fields + params."""
    if int(event.get("kind", 0)) != KIND_DVM_REQUEST:
        raise ValueError(
            f"expected transcribe request kind {KIND_DVM_REQUEST}, got {event.get('kind')}"
        )
    tags = event.get("tags") or []
    service = (_tag_value(tags, "service") or "").strip().lower()
    if service != SERVICE:
        raise ValueError(f"service worker serves `{SERVICE}`, got `{service}`")
    params_map = _param_map(tags)
    input_sha = _tag_value(tags, "x")
    if not input_sha:
        for key in ("input_sha256", "input_blossom_sha256", "blossom_sha256", "sha256"):
            candidate = params_map.get(key)
            if candidate:
                input_sha = candidate
                break
    if not input_sha:
        raise ValueError("transcribe request missing Blossom input SHA-256 (`x` tag)")
    input_sha = input_sha.strip().lower()
    if len(input_sha) != 64 or any(c not in "0123456789abcdef" for c in input_sha):
        raise ValueError(f"invalid SHA-256 digest `{input_sha}`")
    params = parse_params(
        {
            "lang": params_map.get("lang", "auto"),
            "format": params_map.get("format", "srt"),
            "unit": params_map.get("unit"),
        }
    )
    return {
        "request_id": str(event.get("id") or _tag_value(tags, "e") or ""),
        "client_pubkey": str(event.get("pubkey") or _tag_value(tags, "p") or ""),
        "input_sha256": input_sha,
        "params": params,
    }


def _expect_value_error(fn: Any, label: str) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"expected ValueError for {label}")


def self_test() -> int:
    """Run stdlib-only contract self-tests (pricing, SRT, JSON artifact, hashes)."""
    nostr.self_test()
    advertisement = build_advertisement_event("", amount_msats=2000, unit="per_sec")
    assert advertisement["kind"] == KIND_NODE_CAPABILITY
    assert _tag_value(advertisement["tags"], "service") == SERVICE
    assert _tag_value(advertisement["tags"], "pricing") == "2000:per_sec"
    request = {
        "id": "req-1",
        "pubkey": "client-pk",
        "kind": KIND_DVM_REQUEST,
        "tags": [
            ["service", SERVICE],
            ["x", "00" * 32],
            ["param", "lang", "th"],
            ["param", "format", "srt"],
            ["param", "unit", "per_sec"],
        ],
    }
    parsed = parse_transcribe_request(request)
    assert parsed["input_sha256"] == "00" * 32
    assert parsed["params"] == {"lang": "th", "format": "srt", "unit": "per_sec"}
    # Exact duration-based pricing.
    assert calculate_transcription_cost_msats(2000, "per_sec", 12_500) == 25_000
    assert calculate_transcription_cost_msats(1, "per_sec", 1) == 1
    assert calculate_transcription_cost_msats(2000, "per_sec", 0) == 0
    assert calculate_transcription_cost_msats(500, "per_sec", 60_000) == 30_000
    assert calculate_transcription_cost_msats(5000, "per_request", 0) == 5000
    assert calculate_transcription_cost_msats(5000, "per_request", 99_999) == 5000
    assert calculate_transcription_cost_msats(0, "free", 125_000) == 0
    _expect_value_error(
        lambda: calculate_transcription_cost_msats(10, "per_1k_tokens", 1000),
        "per_1k_tokens pricing",
    )
    _expect_value_error(
        lambda: calculate_transcription_cost_msats(10, "free", 1000),
        "nonzero free pricing",
    )
    _expect_value_error(
        lambda: calculate_transcription_cost_msats(0, "per_sec", 1000),
        "zero per_sec pricing",
    )
    _expect_value_error(
        lambda: calculate_transcription_cost_msats(10, "per_sec", -1),
        "negative duration",
    )

    # Params and unit assertions.
    assert parse_params({}) == {"lang": "auto", "format": "srt", "unit": None}
    assert parse_params({"lang": "th", "format": "JSON", "unit": "per_sec"}) == {
        "lang": "th",
        "format": "json",
        "unit": "per_sec",
    }
    _expect_value_error(lambda: parse_params({"format": "vtt"}), "bad format")
    _expect_value_error(
        lambda: parse_params({"unit": "per_1k_tokens"}), "per_1k_tokens param"
    )
    validate_unit_for_pricing("per_sec", "per_sec")
    _expect_value_error(
        lambda: validate_unit_for_pricing("per_request", "per_sec"), "unit mismatch"
    )

    # SRT formatting contract.
    assert format_srt_timestamp(0) == "00:00:00,000"
    assert format_srt_timestamp(3_661_001) == "01:01:01,001"
    result = {
        "language": "th",
        "duration_ms": 12_500,
        "text": "สวัสดีครับ\nยินดีต้อนรับ",
        "segments": [
            {"start_ms": 0, "end_ms": 6_250, "text": "สวัสดีครับ"},
            {"start_ms": 6_250, "end_ms": 12_500, "text": "ยินดีต้อนรับ"},
        ],
    }
    expected_srt = (
        "1\n00:00:00,000 --> 00:00:06,250\nสวัสดีครับ\n\n"
        "2\n00:00:06,250 --> 00:00:12,500\nยินดีต้อนรับ\n\n"
    )
    assert render_output_text(result, "srt") == expected_srt
    assert render_output_text(result, "txt") == result["text"]
    parsed_json = json.loads(render_output_text(result, "json"))
    assert parsed_json == result

    # JSON artifact contract + SHA-256 integrity.
    input_digest = sha256_hex(b"fake-laothai-audio")
    document = build_output_document(
        input_digest, result, "srt", 2000, "per_sec"
    )
    assert document["service"] == SERVICE
    assert document["input_sha256"] == input_digest
    assert document["duration_ms"] == 12_500
    assert document["format"] == "srt"
    assert document["cost_msats"] == 25_000
    assert document["pricing_unit"] == "per_sec"
    assert document["text"] == expected_srt
    assert document["segments"] == result["segments"]
    encoded = json.dumps(document, ensure_ascii=False, indent=2).encode("utf-8")
    artifact_digest = sha256_hex(encoded)
    assert verify_sha256(encoded, artifact_digest) == artifact_digest
    _expect_value_error(
        lambda: verify_sha256(b"corrupt-audio", input_digest),
        "SHA-256 mismatch",
    )
    _expect_value_error(
        lambda: build_output_document("not-hex", result, "srt", 2000, "per_sec"),
        "invalid input SHA-256",
    )

    # Event tag skeletons match the documented contract.
    feedback_tags = build_feedback_tags("req-1", "client-pk", "partial")
    assert feedback_tags == [
        ["status", "partial"],
        ["e", "req-1"],
        ["p", "client-pk"],
    ]
    result_tags = build_result_tags(
        "req-1", "client-pk", artifact_digest, 25_000, 2000, "per_sec"
    )
    assert ["amount", "25000", "msats"] in result_tags
    assert ["pricing", "2000:per_sec"] in result_tags
    assert ["service", "transcribe"] in result_tags
    assert ["m", "application/json"] in result_tags
    assert ["x", artifact_digest] in result_tags

    print("transcribe_worker self-test OK")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reference Blossom+NIP-90 `transcribe` sidecar worker (whisper.cpp)."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run stdlib-only contract self-tests and exit",
    )
    parser.add_argument(
        "--blossom-url",
        default="http://localhost:3000",
        help="Blossom server base URL (default: http://localhost:3000)",
    )
    parser.add_argument("--audio-sha256", help="Blossom SHA-256 of the input audio blob")
    parser.add_argument("--lang", default="auto", help="language hint (default: auto)")
    parser.add_argument(
        "--format",
        choices=SUPPORTED_FORMATS,
        default="srt",
        help="transcript format (default: srt)",
    )
    parser.add_argument(
        "--unit",
        choices=SUPPORTED_UNITS,
        default=DEFAULT_UNIT,
        help=f"advertised pricing unit (default: {DEFAULT_UNIT})",
    )
    parser.add_argument(
        "--amount-msats",
        type=int,
        default=DEFAULT_AMOUNT_MSATS,
        help=f"advertised price in msats (default: {DEFAULT_AMOUNT_MSATS})",
    )
    parser.add_argument(
        "--whisper-bin",
        help="path to whisper.cpp binary (default: search PATH for whisper-cli/whisper.cpp)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("WHISPER_MODEL", ""),
        help="path to whisper.cpp GGML model (or WHISPER_MODEL env var)",
    )
    parser.add_argument("--request-id", default="request-event-id")
    parser.add_argument("--client-pubkey", default="")
    nostr.add_relay_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()

    whisper_bin = resolve_whisper_bin(args.whisper_bin)
    if whisper_bin is None:
        print(
            "error: whisper.cpp binary not found; pass --whisper-bin or install "
            "`whisper-cli` on PATH",
            file=sys.stderr,
        )
        return 2
    if not args.model:
        print(
            "error: whisper.cpp requires --model <path-to-ggml.bin> or WHISPER_MODEL",
            file=sys.stderr,
        )
        return 2

    if args.serve:
        try:
            key = nostr.load_key(args.nsec)
            relays = nostr.resolve_relays(args.relay)
            advertisement = build_advertisement_event(
                key.pubkey_hex,
                amount_msats=args.amount_msats,
                unit=args.unit,
            )

            def handle(req: dict[str, Any]) -> list[dict[str, Any]]:
                parsed = parse_transcribe_request(req)
                params = parsed["params"]
                validate_unit_for_pricing(params["unit"], args.unit)
                audio_bytes = blossom_fetch(args.blossom_url, parsed["input_sha256"])
                result = transcribe_with_whisper(
                    whisper_bin, args.model, audio_bytes, params
                )
                document = build_output_document(
                    parsed["input_sha256"],
                    result,
                    params["format"],
                    args.amount_msats,
                    args.unit,
                )
                artifact_bytes = json.dumps(
                    document, ensure_ascii=False, indent=2
                ).encode("utf-8")
                output_sha256 = blossom_put(
                    args.blossom_url, artifact_bytes, ARTIFACT_MIME_TYPE
                )
                segments = result["segments"]
                first_text = segments[0]["text"].strip() if segments else ""
                partial_content = first_text or f"partial: {len(segments)} segments"
                return [
                    {
                        "kind": 7000,
                        "tags": build_feedback_tags(
                            parsed["request_id"], parsed["client_pubkey"], "processing"
                        ),
                        "content": "",
                    },
                    {
                        "kind": 7000,
                        "tags": build_feedback_tags(
                            parsed["request_id"], parsed["client_pubkey"], "partial"
                        ),
                        "content": partial_content,
                    },
                    {
                        "kind": 6000,
                        "tags": build_result_tags(
                            parsed["request_id"],
                            parsed["client_pubkey"],
                            output_sha256,
                            document["cost_msats"],
                            args.amount_msats,
                            args.unit,
                        ),
                        "content": document["text"],
                    },
                ]

            handled = nostr.run_relay_worker(
                key,
                relays,
                advertisement,
                {"kinds": [5000], "#service": [SERVICE]},
                handle,
                max_events=args.max_events,
            )
            print(f"transcribe worker stopped after {handled} request(s)")
            return 0
        except Exception as exc:  # noqa: BLE001 - CLI boundary reports any failure
            print(f"error: {exc}", file=sys.stderr)
            return 1

    if not args.audio_sha256:
        parser.error("--audio-sha256 is required unless --self-test or --serve is used")

    try:
        params = parse_params(
            {
                "lang": args.lang,
                "format": args.format,
                "unit": args.unit,
            }
        )
        # `--unit` is the advertised pricing unit and also the request assertion.
        validate_unit_for_pricing(params["unit"], args.unit)
        audio_bytes = blossom_fetch(args.blossom_url, args.audio_sha256)
        result = transcribe_with_whisper(
            whisper_bin, args.model, audio_bytes, params
        )
        document = build_output_document(
            args.audio_sha256, result, params["format"], args.amount_msats, args.unit
        )
        artifact_bytes = json.dumps(
            document, ensure_ascii=False, indent=2
        ).encode("utf-8")
        output_sha256 = blossom_put(
            args.blossom_url, artifact_bytes, ARTIFACT_MIME_TYPE
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary reports any failure
        print(f"error: {exc}", file=sys.stderr)
        return 1

    segments = result["segments"]
    first_text = segments[0]["text"].strip() if segments else ""
    partial_content = first_text or f"partial: {len(segments)} segments"
    skeleton = {
        "processing": {
            "kind": 7000,
            "tags": build_feedback_tags(
                args.request_id, args.client_pubkey, "processing"
            ),
            "content": "",
        },
        "partial": {
            "kind": 7000,
            "tags": build_feedback_tags(
                args.request_id, args.client_pubkey, "partial"
            ),
            "content": partial_content,
        },
        "result": {
            "kind": 6000,
            "tags": build_result_tags(
                args.request_id,
                args.client_pubkey,
                output_sha256,
                document["cost_msats"],
                args.amount_msats,
                args.unit,
            ),
            "content": document["text"],
        },
    }
    publish_relays = nostr.resolve_relays(args.relay) if args.relay else []
    key = None
    if args.nsec or args.relay:
        key = nostr.load_key(args.nsec)
    if key is not None:
        skeleton = {
            name: nostr.sign_event(key, event)
            for name, event in skeleton.items()
        }
    if publish_relays:
        results = nostr.publish_events(publish_relays, list(skeleton.values()))
        for url, accepted, detail in results:
            status = "accepted" if accepted else "rejected"
            print(f"relay {url}: {status} {detail}".strip(), file=sys.stderr)
        if not any(accepted for _, accepted, _ in results):
            return 1
    print(json.dumps(skeleton, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
