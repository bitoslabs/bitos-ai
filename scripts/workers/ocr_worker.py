#!/usr/bin/env python3
"""BitOS pluggable `ocr` Sidecar Worker reference template (T-16.3).

This file is a lightweight, stdlib-only reference sidecar for the BitOS
Intelligence `service: ocr` wire contract. It keeps Rust edge builds free of
OCR engine dependencies: production deployments can run this template (or any
compatible process) next to a `bitos-ai` node and wrap Tesseract/PaddleOCR.

Wire contract
-------------

Advertisement (`kind: 31990`, NIP-89 / BitOS capability):
  * Tags include `d=bitos-ai-node`, `status=online`, `service=ocr`,
    `mode=paid|free|pool`, `pricing=<amount_msats>:<unit>` (default
    `5000:per_request`), and `hardware=cpu-x86` (override for edge/GPU hosts).
  * Content is the JSON capability record with `service_types: ["ocr"]`,
    `mode: "paid"`, `pricing: {"amount_msats": 5000, "unit": "per_request"}`,
    `hardware_class: "cpu-x86"`, and `status: "online"`.

Request (`kind: 5000`, generalized NIP-90):
  * `["service", "ocr"]`
  * `["x", "<input image Blossom SHA-256>"]` (or a `param` named
    `input_sha256` / `input_blossom_sha256` / `blossom_sha256` / `sha256`)
  * `["param", "lang", "lo,th,en"]` — comma-separated subset of `lo|th|en`
    (default `lo,th,en`; duplicates removed, order preserved)
  * `["param", "format", "markdown"]` — one of `markdown|json|text`
    (default `markdown`)
  * Optional `["bid", "<msats>", "msats"]` and targeted `["p", <pubkey>]`.

Result (`kind: 6000`, generalized NIP-90):
  * `["e", "<request event id>"]`, `["p", "<client pubkey>"]`,
    `["service", "ocr"]`, `["x", "<result JSON artifact SHA-256>"]`,
    `["m", "application/json"]`.
  * Content is the JSON string of the `OcrResultDocument`:
    `{service, input_sha256, lang, format, text, boxes}` where each bounding
    box is `{text, x, y, width, height, confidence}` in image pixels.
  * The same JSON bytes are uploaded to Blossom (`PUT /upload` with
    `X-SHA-256`) and fetched back by clients via `GET /<sha256>` with
    mandatory SHA-256 verification.

Blossom (BUD-01) I/O uses only `urllib`: `PUT <base>/upload` with headers
`Content-Type` and `X-SHA-256`, and `GET <base>/<sha256>` verified against the
requested digest.

Backends:
  * `stub`       – deterministic in-process placeholder for contract tests.
  * `tesseract`  – optional CLI wrapper (`tesseract`, default); install the
    binary and language packs (`lao`, `tha`, `eng`) on the sidecar host.
  * `paddleocr`  – optional lazy `import paddleocr`; install `paddleocr` and
    `paddlepaddle` only on hosts that use it. Importing this module never
    requires third-party packages.

Nostr publishing:
  `nostr_common.py` implements stdlib-only BIP-340 Schnorr signing, NIP-01
  event IDs, NIP-19 `nsec` decoding, and a WebSocket relay client. One-shot
  commands sign when `--nsec` is given and publish when `--relay` is given;
  `--serve` runs the full worker loop (advertise `kind: 31990`, poll
  `kind: 5000`, publish verified `kind: 6000` results).

Usage:
  python3 scripts/workers/ocr_worker.py --self-test
  python3 scripts/workers/ocr_worker.py --advertise --pretty
  python3 scripts/workers/ocr_worker.py --advertise --relay wss://relay \\
      --nsec "$BITOS_AI_NOSTR_NSEC"
  python3 scripts/workers/ocr_worker.py --backend stub \\
      --blossom-url http://127.0.0.1:3000 --request-file request.json --pretty
  python3 scripts/workers/ocr_worker.py --serve --relay ws://192.168.2.9:8080 \\
      --nsec "$BITOS_AI_NOSTR_NSEC" --backend tesseract
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import urllib.request
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Sequence

import nostr_common as nostr

SERVICE_OCR = "ocr"
KIND_NODE_CAPABILITY = 31_990
KIND_DVM_REQUEST = 5000
KIND_DVM_RESULT = 6000
NODE_CAPABILITY_D_TAG = "bitos-ai-node"

DEFAULT_LANGS = ("lo", "th", "en")
DEFAULT_LANG = "lo,th,en"
SUPPORTED_LANGS = frozenset(DEFAULT_LANGS)
VALID_FORMATS = frozenset(("markdown", "json", "text"))
DEFAULT_FORMAT = "markdown"
DEFAULT_PRICE_MSATS = 5000
DEFAULT_PRICING_UNIT = "per_request"
DEFAULT_HARDWARE_CLASS = "cpu-x86"
RESULT_MIME = "application/json"
INPUT_SHA256_PARAM_KEYS = (
    "input_sha256",
    "input_blossom_sha256",
    "blossom_sha256",
    "sha256",
)
TESSERACT_LANG_MAP = {"lo": "lao", "th": "tha", "en": "eng"}
PADDLE_LANG_MAP = {"lo": "en", "th": "th", "en": "en"}


def sha256_hex(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


def validate_sha256_hex(raw: str) -> str:
    """Validate a 64-character hex SHA-256 digest and return it lowercase."""
    digest = str(raw).strip().lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(
            f"invalid SHA-256 digest `{raw}` (expected 64 hex characters)"
        )
    return digest


def normalize_langs(raw: str) -> str:
    """Validate, lowercase, deduplicate (order-preserving) a language list."""
    langs: list[str] = []
    seen: set[str] = set()
    for token in str(raw).split(","):
        lang = token.strip().lower()
        if not lang:
            raise ValueError("OCR lang list contains an empty language token")
        if lang not in SUPPORTED_LANGS:
            raise ValueError(
                f"unsupported OCR language `{lang}` (supported: lo, th, en)"
            )
        if lang not in seen:
            seen.add(lang)
            langs.append(lang)
    if not langs:
        raise ValueError("OCR lang list must contain at least one language")
    return ",".join(langs)


def parse_ocr_params(params: Mapping[str, str]) -> dict[str, str]:
    """Parse/normalize OCR request params (`lang`, `format`)."""
    lang = normalize_langs(params["lang"]) if "lang" in params else DEFAULT_LANG
    raw_format = str(params.get("format", DEFAULT_FORMAT)).strip().lower()
    if raw_format not in VALID_FORMATS:
        raise ValueError(
            f"unsupported OCR format `{raw_format}` "
            "(expected markdown | json | text)"
        )
    return {"lang": lang, "format": raw_format}


def extract_param_map(tags: Sequence[Sequence[str]]) -> dict[str, str]:
    """Extract `["param", key, value]` tags into a plain mapping."""
    params: dict[str, str] = {}
    for tag in tags:
        if len(tag) >= 3 and tag[0] == "param" and str(tag[1]).strip():
            params[str(tag[1])] = str(tag[2])
    return params


def extract_input_sha256(event: Mapping[str, Any]) -> str | None:
    """Extract the Blossom input SHA-256 from `x` tag or accepted params."""
    tags = event.get("tags") or []
    for tag in tags:
        if len(tag) >= 2 and tag[0] == "x":
            return validate_sha256_hex(str(tag[1]))
    params = extract_param_map(tags)
    for key in INPUT_SHA256_PARAM_KEYS:
        if key in params:
            return validate_sha256_hex(str(params[key]))
    return None


@dataclass
class OcrBoundingBox:
    """One recognized text box in image pixel coordinates."""

    text: str
    x: int
    y: int
    width: int
    height: int
    confidence: float


@dataclass
class OcrRecognition:
    """Raw engine recognition output."""

    text: str
    boxes: list[OcrBoundingBox]


@dataclass
class OcrResultDocument:
    """JSON Blossom artifact uploaded for a successful OCR request."""

    service: str
    input_sha256: str
    lang: str
    format: str
    text: str
    boxes: list[OcrBoundingBox]


def serialize_result_document(document: OcrResultDocument | Mapping[str, Any]) -> str:
    """Serialize an OCR result document to compact UTF-8 JSON."""
    payload = asdict(document) if isinstance(document, OcrResultDocument) else dict(document)
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def build_capability_payload(
    *,
    mode: str = "paid",
    amount_msats: int = DEFAULT_PRICE_MSATS,
    pricing_unit: str = DEFAULT_PRICING_UNIT,
    hardware_class: str = DEFAULT_HARDWARE_CLASS,
    models: Sequence[str] = (),
    node_pubkey: str = "",
) -> dict[str, Any]:
    """Build the JSON capability content advertised in `kind: 31990`."""
    if mode not in ("paid", "free", "pool"):
        raise ValueError(f"unsupported service mode `{mode}`")
    if mode == "free":
        amount_msats, pricing_unit = 0, "free"
    return {
        "node_pubkey": node_pubkey,
        "models": list(models),
        "quantizations": [],
        "vram_mb": 0,
        "ram_mb": 4096,
        "price_msats_per_1k_tokens": 0,
        "status": "online",
        "updated_at": 0,
        "service_types": [SERVICE_OCR],
        "mode": mode,
        "pricing": {"amount_msats": int(amount_msats), "unit": pricing_unit},
        "hardware_class": hardware_class,
    }


def build_advertisement_event(
    provider_pubkey: str = "",
    *,
    mode: str = "paid",
    amount_msats: int = DEFAULT_PRICE_MSATS,
    pricing_unit: str = DEFAULT_PRICING_UNIT,
    hardware_class: str = DEFAULT_HARDWARE_CLASS,
    models: Sequence[str] = (),
    created_at: int = 0,
) -> dict[str, Any]:
    """Build an unsigned `kind: 31990` capability advertisement payload.

    The host node signs this event (and fills `id`/`sig`) before publishing it
    to a Nostr relay, or CLI `--nsec`/`--relay` handles signing and publishing.
    """
    capability = build_capability_payload(
        mode=mode,
        amount_msats=amount_msats,
        pricing_unit=pricing_unit,
        hardware_class=hardware_class,
        models=models,
        node_pubkey=provider_pubkey,
    )
    pricing = capability["pricing"]
    tags: list[list[str]] = [
        ["d", NODE_CAPABILITY_D_TAG],
        ["status", capability["status"]],
    ]
    tags.extend(["model", model] for model in capability["models"])
    tags.extend(["service", service] for service in capability["service_types"])
    tags.append(["mode", capability["mode"]])
    tags.append(["pricing", f"{pricing['amount_msats']}:{pricing['unit']}"])
    tags.append(["hardware", capability["hardware_class"]])
    return {
        "id": "",
        "pubkey": provider_pubkey,
        "created_at": created_at,
        "kind": KIND_NODE_CAPABILITY,
        "tags": tags,
        "content": json.dumps(capability, ensure_ascii=False, separators=(",", ":")),
        "sig": "",
    }


def build_request_event(
    client_pubkey: str,
    image_sha256: str,
    *,
    lang: str = DEFAULT_LANG,
    output_format: str = DEFAULT_FORMAT,
    bid_msats: int = DEFAULT_PRICE_MSATS,
    provider_pubkey: str = "",
    request_id: str = "",
    created_at: int = 0,
) -> dict[str, Any]:
    """Build an unsigned `kind: 5000` `service: ocr` request event payload."""
    sha = validate_sha256_hex(image_sha256)
    params = parse_ocr_params({"lang": lang, "format": output_format})
    tags: list[list[str]] = [
        ["i", "", "text"],
        ["service", SERVICE_OCR],
        ["bid", str(int(bid_msats)), "msats"],
        ["param", "lang", params["lang"]],
        ["param", "format", params["format"]],
        ["x", sha],
    ]
    if provider_pubkey:
        tags.append(["p", provider_pubkey])
    return {
        "id": request_id,
        "pubkey": client_pubkey,
        "created_at": created_at,
        "kind": KIND_DVM_REQUEST,
        "tags": tags,
        "content": "",
        "sig": "",
    }


def _tag_value(tags: Sequence[Sequence[str]], name: str) -> str | None:
    for tag in tags:
        if len(tag) >= 2 and tag[0] == name:
            return str(tag[1])
    return None


class BlossomClient:
    """Minimal stdlib BUD-01 Blossom client with SHA-256 verification."""

    def __init__(self, base_url: str, timeout: float = 30.0) -> None:
        base_url = base_url.strip().rstrip("/")
        if not base_url.startswith(("http://", "https://")):
            raise ValueError(
                f"unsupported Blossom server URL `{base_url}`: "
                "expected `http://` or `https://`"
            )
        self.base_url = base_url
        self.timeout = timeout

    def put_blob(self, data: bytes, mime_type: str) -> str:
        """Upload `data` under its SHA-256 and return the digest."""
        sha = sha256_hex(data)
        request = urllib.request.Request(
            f"{self.base_url}/upload",
            data=data,
            method="PUT",
            headers={"Content-Type": mime_type, "X-SHA-256": sha},
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            status = getattr(response, "status", response.getcode())
            if status not in (200, 201):
                raise RuntimeError(f"Blossom PUT returned status {status}")
        return sha

    def get_blob(self, expected_sha256: str) -> bytes:
        """Fetch a blob and verify its bytes match `expected_sha256`."""
        sha = validate_sha256_hex(expected_sha256)
        url = f"{self.base_url}/{sha}"
        with urllib.request.urlopen(url, timeout=self.timeout) as response:
            status = getattr(response, "status", response.getcode())
            if status != 200:
                raise RuntimeError(f"Blossom GET returned status {status}")
            body = response.read()
        actual = sha256_hex(body)
        if actual != sha:
            raise ValueError(
                f"Blossom blob integrity mismatch: expected {sha}, got {actual}"
            )
        return body


class StubOcrEngine:
    """Deterministic placeholder engine for contract tests and local demos."""

    def recognize(
        self, image_bytes: bytes, params: Mapping[str, str]
    ) -> OcrRecognition:
        if not image_bytes:
            raise ValueError("OCR engine got empty image")
        return OcrRecognition(
            text=f"recognized {len(image_bytes)} bytes with {params['lang']}",
            boxes=[
                OcrBoundingBox(
                    text="hello",
                    x=10,
                    y=20,
                    width=120,
                    height=32,
                    confidence=0.93,
                ),
                OcrBoundingBox(
                    text="lao",
                    x=10,
                    y=60,
                    width=80,
                    height=32,
                    confidence=0.88,
                ),
            ],
        )


class TesseractCliEngine:
    """Optional OCR backend shelling out to the `tesseract` CLI."""

    def __init__(
        self, executable: str = "tesseract", timeout: float = 60.0
    ) -> None:
        self.executable = executable
        self.timeout = timeout

    def recognize(
        self, image_bytes: bytes, params: Mapping[str, str]
    ) -> OcrRecognition:
        if not image_bytes:
            raise ValueError("OCR engine got empty image")
        langs = "+".join(
            TESSERACT_LANG_MAP.get(token.strip(), token.strip())
            for token in params["lang"].split(",")
            if token.strip()
        )
        if not langs:
            raise ValueError("OCR lang list must contain at least one language")

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp.write(image_bytes)
            path = tmp.name
        try:
            text_proc = subprocess.run(
                [self.executable, path, "stdout", "-l", langs],
                capture_output=True,
                timeout=self.timeout,
                check=False,
            )
            if text_proc.returncode != 0:
                stderr = text_proc.stderr.decode("utf-8", errors="replace")
                raise RuntimeError(
                    f"tesseract failed ({text_proc.returncode}): {stderr.strip()}"
                )
            tsv_proc = subprocess.run(
                [self.executable, path, "stdout", "-l", langs, "tsv"],
                capture_output=True,
                timeout=self.timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"`{self.executable}` not found; install Tesseract (and lao/tha/eng "
                "language packs) or use `--backend stub`"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("tesseract timed out") from exc
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

        text = text_proc.stdout.decode("utf-8", errors="replace").strip()
        boxes: list[OcrBoundingBox] = []
        if tsv_proc.returncode == 0:
            lines = tsv_proc.stdout.decode("utf-8", errors="replace").splitlines()
            for line in lines[1:]:
                cols = line.split("\t")
                if len(cols) < 12 or cols[0] != "5":
                    continue
                word = cols[11].strip()
                if not word:
                    continue
                try:
                    x = int(cols[6])
                    y = int(cols[7])
                    width = int(cols[8])
                    height = int(cols[9])
                    raw_conf = float(cols[10])
                except ValueError:
                    continue
                confidence = (
                    0.0
                    if raw_conf < 0
                    else max(0.0, min(raw_conf / 100.0, 1.0))
                )
                boxes.append(
                    OcrBoundingBox(
                        text=word,
                        x=max(x, 0),
                        y=max(y, 0),
                        width=max(width, 0),
                        height=max(height, 0),
                        confidence=confidence,
                    )
                )
        return OcrRecognition(text=text, boxes=boxes)


class PaddleOcrEngine:
    """Optional OCR backend using a lazy `paddleocr` import."""

    def __init__(self, timeout: float = 120.0) -> None:
        self.timeout = timeout

    def recognize(
        self, image_bytes: bytes, params: Mapping[str, str]
    ) -> OcrRecognition:
        if not image_bytes:
            raise ValueError("OCR engine got empty image")
        try:
            from paddleocr import PaddleOCR  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "PaddleOCR backend requires `pip install paddleocr paddlepaddle` "
                "(or use `--backend stub`/`--backend tesseract`)"
            ) from exc

        primary = params["lang"].split(",")[0]
        lang = PADDLE_LANG_MAP.get(primary, "en")
        engine = PaddleOCR(use_angle_cls=True, lang=lang, show_log=False)

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp.write(image_bytes)
            path = tmp.name
        try:
            raw = engine.ocr(path, cls=True)
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

        boxes: list[OcrBoundingBox] = []
        text_lines: list[str] = []
        for page in raw or []:
            for item in page or []:
                if not item or len(item) < 2:
                    continue
                polygon, payload = item[0], item[1]
                if isinstance(payload, (list, tuple)) and payload:
                    word = str(payload[0])
                    confidence = float(payload[1]) if len(payload) > 1 else 0.0
                else:
                    word = str(payload)
                    confidence = 0.0
                xs = [float(point[0]) for point in polygon]
                ys = [float(point[1]) for point in polygon]
                if not xs or not ys:
                    continue
                x = int(min(xs))
                y = int(min(ys))
                width = int(max(xs)) - x
                height = int(max(ys)) - y
                boxes.append(
                    OcrBoundingBox(
                        text=word,
                        x=max(x, 0),
                        y=max(y, 0),
                        width=max(width, 0),
                        height=max(height, 0),
                        confidence=max(0.0, min(confidence, 1.0)),
                    )
                )
                if word.strip():
                    text_lines.append(word)
        return OcrRecognition(text="\n".join(text_lines), boxes=boxes)


def create_engine(backend: str) -> Any:
    """Create an OCR backend by CLI name without importing optional deps."""
    if backend == "stub":
        return StubOcrEngine()
    if backend == "tesseract":
        return TesseractCliEngine()
    if backend == "paddleocr":
        return PaddleOcrEngine()
    raise ValueError(f"unknown OCR backend `{backend}`")


def _coerce_recognition(value: Any) -> OcrRecognition:
    if isinstance(value, OcrRecognition):
        return value
    if isinstance(value, Mapping):
        raw_boxes = value.get("boxes") or []
        boxes = [
            box if isinstance(box, OcrBoundingBox) else OcrBoundingBox(**dict(box))
            for box in raw_boxes
        ]
        return OcrRecognition(text=str(value["text"]), boxes=boxes)
    raise TypeError(f"unexpected OCR engine result type: {type(value)!r}")


def process_request(
    request_event: Mapping[str, Any],
    blossom: BlossomClient,
    engine: Any,
    provider_pubkey: str = "",
) -> dict[str, Any]:
    """Process one `kind: 5000` OCR request and return a `kind: 6000` result.

    The returned result event is unsigned (`id`/`sig` empty) so the host node
    can sign and publish it; the Blossom JSON artifact is already uploaded and
    verified by SHA-256.
    """
    kind = int(request_event.get("kind", KIND_DVM_REQUEST))
    if kind != KIND_DVM_REQUEST:
        raise ValueError(
            f"expected OCR request kind {KIND_DVM_REQUEST}, got {kind}"
        )
    tags = request_event.get("tags") or []
    service = _tag_value(tags, "service") or ""
    if service.strip().lower() != SERVICE_OCR:
        raise ValueError(
            f"service worker serves `{SERVICE_OCR}`, got `{service}`"
        )

    input_sha256 = extract_input_sha256(request_event)
    if input_sha256 is None:
        raise ValueError(
            "OCR request missing Blossom input SHA-256 (`x` tag or "
            "input_sha256 param)"
        )
    params = parse_ocr_params(extract_param_map(tags))
    image_bytes = blossom.get_blob(input_sha256)
    recognition = _coerce_recognition(engine.recognize(image_bytes, params))

    document = OcrResultDocument(
        service=SERVICE_OCR,
        input_sha256=input_sha256,
        lang=params["lang"],
        format=params["format"],
        text=recognition.text,
        boxes=recognition.boxes,
    )
    output_json = serialize_result_document(document)
    output_sha256 = blossom.put_blob(output_json.encode("utf-8"), RESULT_MIME)

    request_id = str(request_event.get("id") or _tag_value(tags, "e") or "")
    client_pubkey = str(
        request_event.get("pubkey") or _tag_value(tags, "p") or ""
    )
    result_tags: list[list[str]] = []
    if request_id:
        result_tags.append(["e", request_id])
    if client_pubkey:
        result_tags.append(["p", client_pubkey])
    result_tags.extend(
        [
            ["service", SERVICE_OCR],
            ["x", output_sha256],
            ["m", RESULT_MIME],
        ]
    )
    return {
        "id": "",
        "pubkey": provider_pubkey,
        "created_at": 0,
        "kind": KIND_DVM_RESULT,
        "tags": result_tags,
        "content": output_json,
        "sig": "",
    }


def _make_memory_blossom_handler(
    storage: dict[str, bytes], lock: threading.Lock
) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_PUT(self) -> None:
            if self.path != "/upload":
                self.send_error(404)
                return
            sha = self.headers.get("X-SHA-256")
            if not sha:
                self.send_error(400, "missing X-SHA-256")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self.send_error(400, "invalid Content-Length")
                return
            body = self.rfile.read(length)
            with lock:
                storage[sha.lower()] = body
            self.send_response(201)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            sha = self.path.lstrip("/").lower()
            with lock:
                body = storage.get(sha)
            if body is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def run_self_test() -> None:
    """Offline contract test: params, SHA-256, Blossom, 31990, 5000 -> 6000."""
    nostr.self_test()
    assert parse_ocr_params({}) == {"lang": DEFAULT_LANG, "format": "markdown"}
    assert parse_ocr_params({"lang": " TH , en,th ", "format": "JSON"}) == {
        "lang": "th,en",
        "format": "json",
    }
    for bad_lang in ("lo,fr", "lo,,th", "", "thai"):
        try:
            parse_ocr_params({"lang": bad_lang})
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected error for lang `{bad_lang}`")
    try:
        parse_ocr_params({"format": "pdf"})
    except ValueError:
        pass
    else:
        raise AssertionError("expected error for invalid format")

    sample_image = b"\x89PNG\r\n\x1a\nBITOS_OCR_SIDECAR_SAMPLE"
    image_sha = sha256_hex(sample_image)
    assert len(image_sha) == 64
    assert validate_sha256_hex(image_sha.upper()) == image_sha
    try:
        validate_sha256_hex("not-a-sha")
    except ValueError:
        pass
    else:
        raise AssertionError("expected error for invalid SHA-256")

    storage: dict[str, bytes] = {}
    lock = threading.Lock()
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), _make_memory_blossom_handler(storage, lock)
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        blossom = BlossomClient(base_url, timeout=5.0)

        stored_sha = blossom.put_blob(sample_image, "image/png")
        assert stored_sha == image_sha
        assert blossom.get_blob(stored_sha) == sample_image

        request = build_request_event(
            "client-pubkey",
            image_sha,
            lang="lo,th,en",
            output_format="markdown",
            bid_msats=DEFAULT_PRICE_MSATS,
            provider_pubkey="provider-pubkey",
            request_id="req-ocr-1",
        )
        assert request["kind"] == KIND_DVM_REQUEST
        assert extract_input_sha256(request) == image_sha
        assert parse_ocr_params(extract_param_map(request["tags"])) == {
            "lang": "lo,th,en",
            "format": "markdown",
        }

        result = process_request(
            request,
            blossom,
            StubOcrEngine(),
            provider_pubkey="provider-pubkey",
        )
        assert result["kind"] == KIND_DVM_RESULT
        result_tags = result["tags"]
        assert _tag_value(result_tags, "e") == "req-ocr-1"
        assert _tag_value(result_tags, "p") == "client-pubkey"
        assert _tag_value(result_tags, "service") == SERVICE_OCR
        assert _tag_value(result_tags, "m") == RESULT_MIME
        artifact_sha = _tag_value(result_tags, "x")
        assert artifact_sha == sha256_hex(result["content"].encode("utf-8"))

        artifact_bytes = blossom.get_blob(artifact_sha)
        assert sha256_hex(artifact_bytes) == artifact_sha
        document = json.loads(artifact_bytes.decode("utf-8"))
        assert document == json.loads(result["content"])
        assert document["service"] == SERVICE_OCR
        assert document["input_sha256"] == image_sha
        assert document["lang"] == "lo,th,en"
        assert document["format"] == "markdown"
        assert document["text"].startswith("recognized ")
        assert len(document["boxes"]) == 2
        assert set(document["boxes"][0]) == {
            "text",
            "x",
            "y",
            "width",
            "height",
            "confidence",
        }

        # Corrupting the stored blob must fail SHA-256 verification.
        with lock:
            storage[image_sha] = b"tampered"
        try:
            blossom.get_blob(image_sha)
        except ValueError as exc:
            assert "integrity mismatch" in str(exc)
        else:
            raise AssertionError("expected Blossom integrity mismatch")

        advertisement = build_advertisement_event("provider-pubkey")
        assert advertisement["kind"] == KIND_NODE_CAPABILITY
        adv_tags = advertisement["tags"]
        assert _tag_value(adv_tags, "service") == SERVICE_OCR
        assert _tag_value(adv_tags, "mode") == "paid"
        assert _tag_value(adv_tags, "pricing") == "5000:per_request"
        assert _tag_value(adv_tags, "hardware") == "cpu-x86"
        capability = json.loads(advertisement["content"])
        assert capability["service_types"] == [SERVICE_OCR]
        assert capability["mode"] == "paid"
        assert capability["pricing"] == {
            "amount_msats": DEFAULT_PRICE_MSATS,
            "unit": DEFAULT_PRICING_UNIT,
        }
        assert capability["hardware_class"] == "cpu-x86"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    print(
        "OCR worker self-test OK: params, Blossom SHA-256, kind 31990, "
        "kind 5000 -> verified kind 6000 artifact"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "BitOS `service: ocr` sidecar reference worker "
            "(kind 31990 / 5000 / 6000); stdlib-only contract + optional backends."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline contract/SHA-256 self-test and exit.",
    )
    parser.add_argument(
        "--advertise",
        action="store_true",
        help="Print an unsigned kind: 31990 capability advertisement JSON.",
    )
    parser.add_argument(
        "--blossom-url",
        default=os.environ.get("BITOS_BLOSSOM_URL", "http://127.0.0.1:3000"),
        help="Blossom base URL (default: env BITOS_BLOSSOM_URL or localhost).",
    )
    parser.add_argument(
        "--request-file",
        help="Path to a kind: 5000 request event JSON ('-' for stdin).",
    )
    parser.add_argument(
        "--backend",
        choices=("stub", "tesseract", "paddleocr"),
        default="tesseract",
        help="OCR backend (default: tesseract; use stub for contract demos).",
    )
    parser.add_argument(
        "--provider-pubkey",
        default=os.environ.get("BITOS_NOSTR_PUBKEY", ""),
        help="Provider Nostr pubkey (hex) placed in unsigned output events.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print emitted JSON.",
    )
    nostr.add_relay_arguments(parser)
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0

    indent = 2 if args.pretty else None
    if args.serve:
        try:
            key = nostr.load_key(args.nsec)
            relays = nostr.resolve_relays(args.relay)
            blossom = BlossomClient(args.blossom_url)
            engine = create_engine(args.backend)
            advertisement = build_advertisement_event(key.pubkey_hex)
            handle = lambda req: [
                process_request(
                    req,
                    blossom,
                    engine,
                    provider_pubkey=key.pubkey_hex,
                )
            ]
            handled = nostr.run_relay_worker(
                key,
                relays,
                advertisement,
                {"kinds": [KIND_DVM_REQUEST], "#service": [SERVICE_OCR]},
                handle,
                max_events=args.max_events,
            )
            print(f"OCR worker stopped after {handled} request(s)")
            return 0
        except Exception as exc:  # noqa: BLE001 - CLI boundary
            print(f"error: {exc}", file=sys.stderr)
            return 1

    publish_relays = nostr.resolve_relays(args.relay) if args.relay else []
    key = None
    if args.nsec or args.relay:
        key = nostr.load_key(args.nsec)
    provider_pubkey = key.pubkey_hex if key is not None else args.provider_pubkey

    if args.advertise:
        event = build_advertisement_event(provider_pubkey)
        if key is not None:
            event = nostr.sign_event(key, event)
        if publish_relays:
            results = nostr.publish_events(publish_relays, [event])
            for url, accepted, detail in results:
                status = "accepted" if accepted else "rejected"
                print(f"relay {url}: {status} {detail}".strip(), file=sys.stderr)
            if not any(accepted for _, accepted, _ in results):
                return 1
        print(json.dumps(event, ensure_ascii=False, indent=indent))
        return 0

    if not args.request_file:
        parser.print_help()
        return 2

    raw = (
        sys.stdin.read()
        if args.request_file == "-"
        else Path(args.request_file).read_text(encoding="utf-8")
    )
    request_event = json.loads(raw)
    blossom = BlossomClient(args.blossom_url)
    engine = create_engine(args.backend)
    result_event = process_request(
        request_event,
        blossom,
        engine,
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
    print(json.dumps(result_event, ensure_ascii=False, indent=indent))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
