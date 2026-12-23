"""Thin, stdlib-only Python SDK for BitOS Intelligence (T-11.4).

Supports:
- Local/remote ``bitos-ai-api`` HTTP + SSE chat/completions, models, health,
  and the compute marketplace endpoints (``/v1/marketplace/*``).
- BitOS-compatible Nostr NIP-90 DVM requests (kinds 5050, 7000, 6050).
- A minimal RFC 6455 WebSocket relay client for ws:// and wss:// relays.

No third-party dependencies are required; Python 3.9+.
"""

import base64
import hashlib
import json
import math
import os
import socket
import ssl
import struct
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from urllib.parse import quote, urlsplit


class SdkError(Exception):
    """Error raised by all SDK operations."""

    def __init__(self, message: str, status: Optional[int] = None):
        super().__init__(message)
        self.message = message
        self.status = status


@dataclass
class ChatMessage:
    role: str
    content: str


@dataclass
class ChatReply:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str


@dataclass
class CompletionReply:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str


@dataclass
class EmbeddingObject:
    object: str
    index: int
    embedding: List[float]


@dataclass
class EmbeddingUsage:
    prompt_tokens: int
    total_tokens: int


@dataclass
class EmbeddingResponse:
    object: str
    data: List[EmbeddingObject]
    model: str
    usage: EmbeddingUsage


@dataclass
class ServerHealth:
    status: str
    service: str
    version: str


@dataclass
class NostrEvent:
    id: str
    pubkey: str
    created_at: int
    kind: int
    tags: List[List[str]]
    content: str
    sig: str

    @classmethod
    def from_dict(cls, data: Any) -> "NostrEvent":
        if not isinstance(data, dict):
            raise SdkError("malformed Nostr event: expected JSON object")
        required = ("id", "pubkey", "created_at", "kind", "tags", "content", "sig")
        for key in required:
            if key not in data:
                raise SdkError("malformed Nostr event: missing '%s'" % key)
        event_id = data["id"]
        pubkey = data["pubkey"]
        created_at = data["created_at"]
        kind = data["kind"]
        tags = data["tags"]
        content = data["content"]
        sig = data["sig"]
        if not isinstance(event_id, str) or not isinstance(pubkey, str):
            raise SdkError("malformed Nostr event: invalid id or pubkey")
        if not isinstance(sig, str) or not isinstance(content, str):
            raise SdkError("malformed Nostr event: invalid sig or content")
        if not isinstance(created_at, int) or isinstance(created_at, bool):
            raise SdkError("malformed Nostr event: invalid created_at")
        if not isinstance(kind, int) or isinstance(kind, bool):
            raise SdkError("malformed Nostr event: invalid kind")
        if not isinstance(tags, list):
            raise SdkError("malformed Nostr event: invalid tags")
        normalized_tags: List[List[str]] = []
        for tag in tags:
            if not isinstance(tag, list) or not all(isinstance(v, str) for v in tag):
                raise SdkError("malformed Nostr event: invalid tag entry")
            normalized_tags.append(list(tag))
        return cls(
            id=event_id,
            pubkey=pubkey,
            created_at=created_at,
            kind=kind,
            tags=normalized_tags,
            content=content,
            sig=sig,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "pubkey": self.pubkey,
            "created_at": self.created_at,
            "kind": self.kind,
            "tags": [list(tag) for tag in self.tags],
            "content": self.content,
            "sig": self.sig,
        }


class NostrKeypair:
    """BitOS-compatible Nostr keypair with deterministic SHA-256 signing."""

    def __init__(self, secret: bytes):
        if not isinstance(secret, (bytes, bytearray, memoryview)):
            raise ValueError("secret must be 32 bytes")
        secret_bytes = bytes(secret)
        if len(secret_bytes) != 32:
            raise ValueError("secret must be exactly 32 bytes")
        self._secret = secret_bytes
        self._pubkey = hashlib.sha256(b"bitos-nostr-pub-v1" + secret_bytes).digest()

    @classmethod
    def from_secret(cls, secret: bytes) -> "NostrKeypair":
        return cls(secret)

    @classmethod
    def from_hex(cls, secret_hex: str) -> "NostrKeypair":
        if not isinstance(secret_hex, str):
            raise ValueError("secret hex must be a string")
        try:
            secret = bytes.fromhex(secret_hex)
        except ValueError as exc:
            raise ValueError("invalid secret hex: %s" % exc) from exc
        if len(secret) != 32:
            raise ValueError("secret hex must decode to exactly 32 bytes")
        return cls(secret)

    @classmethod
    def generate(cls) -> "NostrKeypair":
        return cls(os.urandom(32))

    @property
    def pubkey_bytes(self) -> bytes:
        return self._pubkey

    @property
    def pubkey_hex(self) -> str:
        return self._pubkey.hex()

    @property
    def secret_bytes(self) -> bytes:
        return self._secret

    def sign_event_id(self, event_id_hex: str) -> str:
        if not isinstance(event_id_hex, str):
            raise ValueError("event id must be a hex string")
        p1 = hashlib.sha256(self._secret + event_id_hex.encode("ascii")).digest()
        p2 = hashlib.sha256(p1 + self._pubkey).digest()
        return (p1 + p2).hex()

    def sign_event(
        self,
        kind: int,
        content: str = "",
        tags: Optional[List[List[str]]] = None,
        created_at: Optional[int] = None,
    ) -> NostrEvent:
        if not isinstance(content, str):
            raise ValueError("content must be a string")
        if tags is None:
            normalized_tags: List[List[str]] = []
        else:
            normalized_tags = [list(tag) for tag in tags]
        timestamp = int(time.time()) if created_at is None else int(created_at)
        pubkey = self.pubkey_hex
        canonical = json.dumps(
            [0, pubkey, timestamp, int(kind), normalized_tags, content],
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        event_id = hashlib.sha256(canonical).hexdigest()
        sig = self.sign_event_id(event_id)
        return NostrEvent(
            id=event_id,
            pubkey=pubkey,
            created_at=timestamp,
            kind=int(kind),
            tags=normalized_tags,
            content=content,
            sig=sig,
        )


class InMemoryRelay:
    """In-memory NIP-01 relay with simple filter matching for local tests."""

    def __init__(
        self,
        on_publish: Optional[Callable[[NostrEvent, "InMemoryRelay"], None]] = None,
    ):
        self.events: List[NostrEvent] = []
        self.on_publish = on_publish

    def publish(self, event: NostrEvent) -> None:
        if not isinstance(event, NostrEvent):
            raise SdkError("event must be a NostrEvent")
        self.events.append(event)
        if self.on_publish is not None:
            self.on_publish(event, self)

    def query(self, filter: Dict[str, Any]) -> List[NostrEvent]:
        if not isinstance(filter, dict):
            raise SdkError("filter must be a dict")
        matched: List[NostrEvent] = []
        kinds = filter.get("kinds") if "kinds" in filter else None
        authors = filter.get("authors") if "authors" in filter else None
        e_tags = filter.get("#e") if "#e" in filter else None
        p_tags = filter.get("#p") if "#p" in filter else None
        since = filter.get("since") if "since" in filter else None
        limit = filter.get("limit") if "limit" in filter else None

        for event in self.events:
            if kinds is not None and event.kind not in kinds:
                continue
            if authors is not None and event.pubkey not in authors:
                continue
            if since is not None and event.created_at < since:
                continue
            if e_tags is not None:
                if not any(
                    len(tag) >= 2 and tag[0] == "e" and tag[1] in e_tags
                    for tag in event.tags
                ):
                    continue
            if p_tags is not None:
                if not any(
                    len(tag) >= 2 and tag[0] == "p" and tag[1] in p_tags
                    for tag in event.tags
                ):
                    continue
            matched.append(event)

        if limit is not None:
            if limit <= 0:
                return []
            matched = matched[:limit]
        return matched


# ---------------------------------------------------------------------------
# HTTP / SSE API client
# ---------------------------------------------------------------------------


def _normalize_messages(messages: Any) -> List[ChatMessage]:
    if isinstance(messages, str):
        if not messages.strip():
            raise SdkError("messages must not be empty")
        return [ChatMessage(role="user", content=messages)]
    if isinstance(messages, ChatMessage):
        items: List[Any] = [messages]
    elif isinstance(messages, (list, tuple)):
        items = list(messages)
    else:
        raise SdkError("messages must be a string or a list of messages")
    if not items:
        raise SdkError("messages must not be empty")
    normalized: List[ChatMessage] = []
    for item in items:
        if isinstance(item, ChatMessage):
            role = item.role
            content = item.content
        elif isinstance(item, dict):
            if "role" not in item or "content" not in item:
                raise SdkError("message must include 'role' and 'content'")
            role = item["role"]
            content = item["content"]
        else:
            raise SdkError("invalid message item: expected ChatMessage or dict")
        if not isinstance(role, str) or not isinstance(content, str):
            raise SdkError("message role and content must be strings")
        if not role.strip():
            raise SdkError("message role must not be empty")
        if not content.strip():
            raise SdkError("message content must not be empty")
        normalized.append(ChatMessage(role=role, content=content))
    return normalized


def _message_dicts(messages: List[ChatMessage]) -> List[Dict[str, str]]:
    return [{"role": message.role, "content": message.content} for message in messages]


def _require_str(data: Dict[str, Any], key: str, context: str) -> str:
    value = data.get(key)
    if not isinstance(value, str):
        raise SdkError("malformed %s: missing or invalid '%s'" % (context, key))
    return value


def _require_int(data: Dict[str, Any], key: str, context: str) -> int:
    value = data.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise SdkError("malformed %s: missing or invalid '%s'" % (context, key))
    return value


def _parse_usage(data: Dict[str, Any], context: str) -> Tuple[int, int]:
    usage = data.get("usage")
    if not isinstance(usage, dict):
        raise SdkError("malformed %s: missing usage" % context)
    return (
        _require_int(usage, "prompt_tokens", context + " usage"),
        _require_int(usage, "completion_tokens", context + " usage"),
    )


def _parse_finish_reason(choice: Dict[str, Any], context: str) -> str:
    finish_reason = choice.get("finish_reason")
    if not isinstance(finish_reason, str):
        raise SdkError("malformed %s: missing or invalid finish_reason" % context)
    return finish_reason


def _parse_choices(data: Any, context: str) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise SdkError("malformed %s: expected JSON object" % context)
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise SdkError("malformed %s: missing choices" % context)
    choice = choices[0]
    if not isinstance(choice, dict):
        raise SdkError("malformed %s: invalid choice" % context)
    return choice


def _parse_chat_reply(data: Any) -> ChatReply:
    if not isinstance(data, dict):
        raise SdkError("malformed chat response: expected JSON object")
    model = _require_str(data, "model", "chat response")
    choice = _parse_choices(data, "chat response")
    message = choice.get("message")
    if not isinstance(message, dict):
        raise SdkError("malformed chat response: missing message")
    text = message.get("content")
    if not isinstance(text, str):
        raise SdkError("malformed chat response: missing message content")
    finish_reason = _parse_finish_reason(choice, "chat response")
    prompt_tokens, completion_tokens = _parse_usage(data, "chat response")
    return ChatReply(
        text=text,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        finish_reason=finish_reason,
    )


def _parse_completion_reply(data: Any) -> CompletionReply:
    if not isinstance(data, dict):
        raise SdkError("malformed completion response: expected JSON object")
    model = _require_str(data, "model", "completion response")
    choice = _parse_choices(data, "completion response")
    text = choice.get("text")
    if not isinstance(text, str):
        raise SdkError("malformed completion response: missing text")
    finish_reason = _parse_finish_reason(choice, "completion response")
    prompt_tokens, completion_tokens = _parse_usage(data, "completion response")
    return CompletionReply(
        text=text,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        finish_reason=finish_reason,
    )


def _parse_embeddings_response(data: Any) -> EmbeddingResponse:
    if not isinstance(data, dict):
        raise SdkError("malformed embeddings response: expected JSON object")
    object_type = _require_str(data, "object", "embeddings response")
    model = _require_str(data, "model", "embeddings response")
    raw_items = data.get("data")
    if not isinstance(raw_items, list):
        raise SdkError("malformed embeddings response: missing data")
    items: List[EmbeddingObject] = []
    for entry in raw_items:
        if not isinstance(entry, dict):
            raise SdkError("malformed embeddings response: invalid data entry")
        item_object = _require_str(entry, "object", "embedding object")
        index = _require_int(entry, "index", "embedding object")
        raw_embedding = entry.get("embedding")
        if not isinstance(raw_embedding, list):
            raise SdkError("malformed embeddings response: missing embedding")
        embedding: List[float] = []
        for value in raw_embedding:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise SdkError(
                    "malformed embeddings response: invalid embedding value"
                )
            number = float(value)
            if not math.isfinite(number):
                raise SdkError(
                    "malformed embeddings response: invalid embedding value"
                )
            embedding.append(number)
        items.append(
            EmbeddingObject(
                object=item_object,
                index=index,
                embedding=embedding,
            )
        )
    raw_usage = data.get("usage")
    if raw_usage is None:
        usage = EmbeddingUsage(prompt_tokens=0, total_tokens=0)
    else:
        if not isinstance(raw_usage, dict):
            raise SdkError("malformed embeddings response: invalid usage")
        usage = EmbeddingUsage(
            prompt_tokens=_require_int(
                raw_usage, "prompt_tokens", "embeddings usage"
            ),
            total_tokens=_require_int(
                raw_usage, "total_tokens", "embeddings usage"
            ),
        )
    return EmbeddingResponse(
        object=object_type,
        data=items,
        model=model,
        usage=usage,
    )


def _decode_json(raw: Any, context: str) -> Any:
    if isinstance(raw, (bytes, bytearray)):
        try:
            text = bytes(raw).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SdkError("invalid UTF-8 in %s: %s" % (context, exc)) from exc
    elif isinstance(raw, str):
        text = raw
    else:
        raise SdkError("invalid %s: expected bytes or string" % context)
    try:
        return json.loads(text)
    except ValueError as exc:
        raise SdkError("invalid JSON in %s: %s" % (context, exc)) from exc


def _http_error_to_sdk(exc: urllib.error.HTTPError) -> SdkError:
    status = getattr(exc, "code", None)
    if not isinstance(status, int):
        status = None
    raw: Any = b""
    try:
        raw = exc.read()
    except Exception:
        raw = b""
    try:
        exc.close()
    except Exception:
        pass
    message = ""
    if raw:
        if isinstance(raw, (bytes, bytearray)):
            body_text = bytes(raw).decode("utf-8", errors="replace")
        else:
            body_text = str(raw)
        body_text = body_text.strip()
        if body_text:
            decoded: Any = None
            try:
                decoded = json.loads(body_text)
            except ValueError:
                decoded = None
            if isinstance(decoded, dict):
                error = decoded.get("error")
                if isinstance(error, dict):
                    candidate = error.get("message")
                    if isinstance(candidate, str) and candidate:
                        message = candidate
                elif isinstance(error, str) and error:
                    message = error
                if not message:
                    candidate = decoded.get("message")
                    if isinstance(candidate, str) and candidate:
                        message = candidate
            if not message:
                message = body_text
    if not message:
        message = "HTTP request failed with status %s" % (
            status if status is not None else "unknown"
        )
    return SdkError(message, status=status)


def _marketplace_id(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SdkError("%s must be a non-empty string" % label)
    return quote(value, safe="")


def _marketplace_payload(value: Any, label: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise SdkError("%s must be a JSON object" % label)
    return dict(value)


class BitosClient:
    """OpenAI-compatible thin client for a BitOS Intelligence HTTP server."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ):
        if not isinstance(base_url, str) or not base_url:
            raise SdkError("invalid base_url: expected http:// URL")
        try:
            parsed = urlsplit(base_url)
        except ValueError as exc:
            raise SdkError("invalid base_url: %s" % exc) from exc
        if parsed.scheme.lower() != "http":
            raise SdkError("invalid base_url: only http:// URLs are supported")
        if not parsed.hostname:
            raise SdkError("invalid base_url: missing host")
        base_path = parsed.path.rstrip("/")
        self.base_url = "%s://%s%s" % (parsed.scheme, parsed.netloc, base_path)
        self.api_key = api_key
        self.model = model

    def _headers(self, accept: str, has_body: bool) -> Dict[str, str]:
        headers: Dict[str, str] = {"Accept": accept}
        if has_body:
            headers["Content-Type"] = "application/json"
        if self.api_key is not None:
            headers["Authorization"] = "Bearer %s" % self.api_key
        return headers

    def _open(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        accept: str = "application/json",
    ) -> Any:
        data: Optional[bytes] = None
        if payload is not None:
            try:
                data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            except (TypeError, ValueError) as exc:
                raise SdkError("failed to encode request body: %s" % exc) from exc
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers=self._headers(accept, payload is not None),
            method=method,
        )
        try:
            return urllib.request.urlopen(request)
        except urllib.error.HTTPError as exc:
            raise _http_error_to_sdk(exc) from None
        except (urllib.error.URLError, OSError) as exc:
            raise SdkError("transport error: %s" % exc) from exc

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> Any:
        try:
            with self._open(method, path, payload=payload) as response:
                raw = response.read()
        except SdkError:
            raise
        except (urllib.error.URLError, OSError) as exc:
            raise SdkError("transport error: %s" % exc) from exc
        return _decode_json(raw, "response")

    def _apply_generation_options(
        self,
        payload: Dict[str, Any],
        max_tokens: int,
        temperature: Optional[float],
        top_p: Optional[float],
        seed: Optional[int],
        stop: Optional[List[str]],
        model: Optional[str],
        top_k: Optional[int] = None,
        min_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
    ) -> None:
        payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature
        if top_p is not None:
            payload["top_p"] = top_p
        if top_k is not None:
            payload["top_k"] = top_k
        if min_p is not None:
            payload["min_p"] = min_p
        if repetition_penalty is not None:
            payload["repetition_penalty"] = repetition_penalty
        if frequency_penalty is not None:
            payload["frequency_penalty"] = frequency_penalty
        if presence_penalty is not None:
            payload["presence_penalty"] = presence_penalty
        if seed is not None:
            payload["seed"] = seed
        if stop is not None:
            if isinstance(stop, str):
                if stop:
                    payload["stop"] = [stop]
            elif len(stop) > 0:
                payload["stop"] = list(stop)
        effective_model = model if model else self.model
        if effective_model:
            payload["model"] = effective_model

    def health(self) -> ServerHealth:
        data = self._request_json("GET", "/health")
        if not isinstance(data, dict):
            raise SdkError("malformed health response: expected JSON object")
        return ServerHealth(
            status=_require_str(data, "status", "health response"),
            service=_require_str(data, "service", "health response"),
            version=_require_str(data, "version", "health response"),
        )

    def models(self) -> List[str]:
        data = self._request_json("GET", "/v1/models")
        if not isinstance(data, dict):
            raise SdkError("malformed models response: expected JSON object")
        entries = data.get("data")
        if not isinstance(entries, list):
            raise SdkError("malformed models response: missing data")
        models: List[str] = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise SdkError("malformed models response: invalid model entry")
            model_id = entry.get("id")
            if not isinstance(model_id, str):
                raise SdkError("malformed models response: missing model id")
            models.append(model_id)
        return models

    def _marketplace_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        data = self._request_json(method, path, payload)
        if not isinstance(data, dict):
            raise SdkError("malformed marketplace response: expected JSON object")
        return data

    def marketplace_workers(self) -> List[Dict[str, Any]]:
        data = self._marketplace_json("GET", "/v1/marketplace/workers")
        workers = data.get("workers")
        if not isinstance(workers, list):
            raise SdkError("malformed marketplace workers response: missing workers")
        result: List[Dict[str, Any]] = []
        for worker in workers:
            if not isinstance(worker, dict):
                raise SdkError("malformed marketplace workers response: invalid worker")
            result.append(worker)
        return result

    def marketplace_register_worker(self, profile: Dict[str, Any]) -> Dict[str, Any]:
        body = _marketplace_payload(profile, "worker profile")
        return self._marketplace_json("POST", "/v1/marketplace/workers", body)

    def marketplace_deregister_worker(self, worker_id: str) -> Dict[str, Any]:
        encoded = _marketplace_id(worker_id, "worker_id")
        return self._marketplace_json(
            "DELETE", "/v1/marketplace/workers/%s" % encoded
        )

    def marketplace_jobs(self) -> Dict[str, Any]:
        data = self._marketplace_json("GET", "/v1/marketplace/jobs")
        active = data.get("active")
        settlements = data.get("settlements")
        if not isinstance(active, list) or not isinstance(settlements, list):
            raise SdkError(
                "malformed marketplace jobs response: missing active or settlements"
            )
        return data

    def marketplace_submit_job(
        self,
        request: Dict[str, Any],
        now_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        body = _marketplace_payload(request, "job request")
        if now_ms is not None:
            body["now_ms"] = now_ms
        return self._marketplace_json("POST", "/v1/marketplace/jobs", body)

    def marketplace_complete_job(
        self,
        job_id: str,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        encoded = _marketplace_id(job_id, "job_id")
        body = _marketplace_payload(payload, "complete payload")
        return self._marketplace_json(
            "POST", "/v1/marketplace/jobs/%s/complete" % encoded, body
        )

    def marketplace_fail_job(
        self,
        job_id: str,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        encoded = _marketplace_id(job_id, "job_id")
        body = _marketplace_payload(payload, "fail payload")
        return self._marketplace_json(
            "POST", "/v1/marketplace/jobs/%s/fail" % encoded, body
        )

    def marketplace_cancel_job(
        self,
        job_id: str,
        now_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        encoded = _marketplace_id(job_id, "job_id")
        body: Dict[str, Any] = {}
        if now_ms is not None:
            body["now_ms"] = now_ms
        return self._marketplace_json(
            "POST", "/v1/marketplace/jobs/%s/cancel" % encoded, body
        )

    def marketplace_deposit(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        body = _marketplace_payload(payload, "deposit payload")
        return self._marketplace_json(
            "POST", "/v1/marketplace/escrow/deposit", body
        )

    def marketplace_tick(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        body = _marketplace_payload(payload, "tick payload")
        return self._marketplace_json("POST", "/v1/marketplace/tick", body)

    def chat(
        self,
        messages: Any,
        *,
        max_tokens: int = 256,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        seed: Optional[int] = None,
        stop: Optional[List[str]] = None,
        model: Optional[str] = None,
        top_k: Optional[int] = None,
        min_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
    ) -> ChatReply:
        normalized = _normalize_messages(messages)
        payload: Dict[str, Any] = {"messages": _message_dicts(normalized), "stream": False}
        self._apply_generation_options(
            payload,
            max_tokens,
            temperature,
            top_p,
            seed,
            stop,
            model,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
        )
        data = self._request_json("POST", "/v1/chat/completions", payload)
        return _parse_chat_reply(data)

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 256,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        seed: Optional[int] = None,
        stop: Optional[List[str]] = None,
        model: Optional[str] = None,
        top_k: Optional[int] = None,
        min_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
    ) -> CompletionReply:
        if not isinstance(prompt, str) or not prompt.strip():
            raise SdkError("prompt must be a non-empty string")
        payload: Dict[str, Any] = {"prompt": prompt, "stream": False}
        self._apply_generation_options(
            payload,
            max_tokens,
            temperature,
            top_p,
            seed,
            stop,
            model,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
        )
        data = self._request_json("POST", "/v1/completions", payload)
        return _parse_completion_reply(data)

    def embeddings(
        self,
        input: Union[str, List[str]],
        *,
        model: Optional[str] = None,
        pooling: Optional[str] = None,
        normalize: Optional[bool] = None,
    ) -> EmbeddingResponse:
        if isinstance(input, str):
            if input == "":
                raise SdkError("input at index 0 must not be empty")
            normalized_input: Any = input
        elif isinstance(input, (list, tuple)):
            texts = list(input)
            if not texts:
                raise SdkError("input must not be empty")
            for index, text in enumerate(texts):
                if not isinstance(text, str):
                    raise SdkError(
                        "invalid embedding input at index %d" % index
                    )
                if text == "":
                    raise SdkError(
                        "input at index %d must not be empty" % index
                    )
            normalized_input = texts
        else:
            raise SdkError("input must be a string or a list of strings")
        payload: Dict[str, Any] = {"input": normalized_input}
        effective_model = model if model is not None else self.model
        if effective_model is not None:
            payload["model"] = effective_model
        if pooling is not None:
            payload["pooling"] = pooling
        if normalize is not None:
            payload["normalize"] = normalize
        data = self._request_json("POST", "/v1/embeddings", payload)
        return _parse_embeddings_response(data)

    def stream_chat(
        self,
        messages: Any,
        *,
        max_tokens: int = 256,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        seed: Optional[int] = None,
        stop: Optional[List[str]] = None,
        model: Optional[str] = None,
        on_chunk: Optional[Callable[[str], None]] = None,
        top_k: Optional[int] = None,
        min_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
    ) -> ChatReply:
        normalized = _normalize_messages(messages)
        payload: Dict[str, Any] = {"messages": _message_dicts(normalized), "stream": True}
        self._apply_generation_options(
            payload,
            max_tokens,
            temperature,
            top_p,
            seed,
            stop,
            model,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
        )
        parts: List[str] = []
        captured_model: Optional[str] = None
        captured_finish: Optional[str] = None
        response = self._open(
            "POST",
            "/v1/chat/completions",
            payload=payload,
            accept="text/event-stream",
        )
        try:
            for raw_line in response:
                try:
                    if isinstance(raw_line, (bytes, bytearray)):
                        line = bytes(raw_line).decode("utf-8")
                    else:
                        line = str(raw_line)
                except UnicodeDecodeError as exc:
                    raise SdkError("invalid UTF-8 in stream: %s" % exc) from exc
                line = line.rstrip("\r\n")
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data:
                    continue
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except ValueError as exc:
                    raise SdkError("invalid JSON in stream: %s" % exc) from exc
                if not isinstance(chunk, dict):
                    raise SdkError("malformed stream chunk: expected JSON object")
                chunk_model = chunk.get("model")
                if isinstance(chunk_model, str) and chunk_model:
                    captured_model = chunk_model
                choices = chunk.get("choices")
                if not isinstance(choices, list):
                    raise SdkError("malformed stream chunk: missing choices")
                if not choices:
                    continue
                choice = choices[0]
                if not isinstance(choice, dict):
                    raise SdkError("malformed stream chunk: invalid choice")
                delta = choice.get("delta")
                if delta is not None:
                    if not isinstance(delta, dict):
                        raise SdkError("malformed stream chunk: invalid delta")
                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        parts.append(content)
                        if on_chunk is not None:
                            on_chunk(content)
                finish_reason = choice.get("finish_reason")
                if finish_reason is not None:
                    if not isinstance(finish_reason, str):
                        raise SdkError("malformed stream chunk: invalid finish_reason")
                    captured_finish = finish_reason
        except SdkError:
            raise
        except (urllib.error.URLError, OSError) as exc:
            raise SdkError("transport error: %s" % exc) from exc
        finally:
            try:
                response.close()
            except Exception:
                pass
        effective_model = captured_model or (model or self.model) or "default"
        return ChatReply(
            text="".join(parts),
            model=effective_model,
            prompt_tokens=0,
            completion_tokens=0,
            finish_reason=captured_finish or "stop",
        )


# ---------------------------------------------------------------------------
# Minimal RFC 6455 WebSocket relay transport
# ---------------------------------------------------------------------------

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _ws_accept_key(key: str) -> str:
    """Compute the Sec-WebSocket-Accept header value for a client key."""
    digest = hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def _ws_encode_frame(
    payload: bytes,
    opcode: int = 0x1,
    masked: bool = True,
    mask: Optional[bytes] = None,
    fin: bool = True,
) -> bytes:
    """Encode a single WebSocket frame (masked by default for client frames)."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("payload must be bytes-like")
    payload_bytes = bytes(payload)
    first = (0x80 if fin else 0x00) | (int(opcode) & 0x0F)
    mask_bit = 0x80 if masked else 0x00
    length = len(payload_bytes)
    if length < 126:
        header = bytes([first, mask_bit | length])
    elif length <= 0xFFFF:
        header = struct.pack("!BBH", first, mask_bit | 126, length)
    else:
        header = struct.pack("!BBQ", first, mask_bit | 127, length)
    if not masked:
        return header + payload_bytes
    if mask is None:
        mask = os.urandom(4)
    if not isinstance(mask, (bytes, bytearray, memoryview)) or len(mask) != 4:
        raise ValueError("mask must be 4 bytes")
    mask_bytes = bytes(mask)
    masked_payload = bytes(
        byte ^ mask_bytes[index % 4] for index, byte in enumerate(payload_bytes)
    )
    return header + mask_bytes + masked_payload


def _ws_decode_frame(
    buffer: bytes,
) -> Optional[Tuple[bool, int, bytes, int]]:
    """Decode one WebSocket frame from ``buffer``.

    Returns ``(fin, opcode, payload, consumed)`` or ``None`` when more bytes
    are needed.
    """
    if not isinstance(buffer, (bytes, bytearray, memoryview)):
        raise TypeError("buffer must be bytes-like")
    data = bytes(buffer)
    if len(data) < 2:
        return None
    first = data[0]
    second = data[1]
    fin = bool(first & 0x80)
    opcode = first & 0x0F
    masked = bool(second & 0x80)
    length = second & 0x7F
    offset = 2
    if length == 126:
        if len(data) < offset + 2:
            return None
        length = struct.unpack("!H", data[offset : offset + 2])[0]
        offset += 2
    elif length == 127:
        if len(data) < offset + 8:
            return None
        length = struct.unpack("!Q", data[offset : offset + 8])[0]
        offset += 8
    mask_bytes: Optional[bytes] = None
    if masked:
        if len(data) < offset + 4:
            return None
        mask_bytes = data[offset : offset + 4]
        offset += 4
    if len(data) < offset + length:
        return None
    payload = data[offset : offset + length]
    if masked and mask_bytes is not None:
        payload = bytes(
            byte ^ mask_bytes[index % 4] for index, byte in enumerate(payload)
        )
    return fin, opcode, payload, offset + length


class WebSocketRelay:
    """Pure-stdlib RFC 6455 client implementing the relay publish/query surface."""

    def __init__(self, relay_url: str, timeout: float = 10.0):
        if not isinstance(relay_url, str) or not relay_url:
            raise SdkError("invalid relay URL: expected ws:// or wss:// URL")
        try:
            parsed = urlsplit(relay_url)
        except ValueError as exc:
            raise SdkError("invalid relay URL: %s" % exc) from exc
        scheme = parsed.scheme.lower()
        if scheme not in ("ws", "wss"):
            raise SdkError("invalid relay URL: scheme must be ws:// or wss://")
        host = parsed.hostname
        if not host:
            raise SdkError("invalid relay URL: missing host")
        try:
            parsed_port = parsed.port
        except ValueError as exc:
            raise SdkError("invalid relay URL: %s" % exc) from exc
        self.url = relay_url
        self.scheme = scheme
        self.host = host
        self.default_port = 443 if scheme == "wss" else 80
        self.port = parsed_port if parsed_port is not None else self.default_port
        path = parsed.path or "/"
        if parsed.query:
            path = path + "?" + parsed.query
        self.path = path
        self.timeout = timeout
        self._sock: Optional[socket.socket] = None
        self._buffer = b""
        self._closed = False
        self._connect()

    def _connect(self) -> None:
        raw: Optional[socket.socket] = None
        try:
            raw = socket.create_connection((self.host, self.port), timeout=self.timeout)
            if self.scheme == "wss":
                context = ssl.create_default_context()
                raw = context.wrap_socket(raw, server_hostname=self.host)
            raw.settimeout(self.timeout)
            self._sock = raw
            self._handshake()
        except SdkError:
            self._close_socket()
            self._closed = True
            raise
        except (OSError, ssl.SSLError) as exc:
            self._close_socket()
            self._closed = True
            raise SdkError("websocket connection error: %s" % exc) from exc

    def _host_header(self) -> str:
        host = self.host
        if ":" in host and not host.startswith("["):
            host = "[%s]" % host
        if self.port != self.default_port:
            return "%s:%d" % (host, self.port)
        return host

    def _handshake(self) -> None:
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        request = (
            "GET %s HTTP/1.1\r\n"
            "Host: %s\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            "Sec-WebSocket-Key: %s\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        ) % (self.path, self._host_header(), key)
        self._send_raw(request.encode("ascii"))
        data = self._buffer
        while b"\r\n\r\n" not in data:
            if self._sock is None:
                raise SdkError("websocket handshake failed: connection closed")
            try:
                chunk = self._sock.recv(4096)
            except socket.timeout as exc:
                raise SdkError("websocket handshake timeout: %s" % exc) from exc
            except OSError as exc:
                raise SdkError("websocket transport error: %s" % exc) from exc
            if not chunk:
                raise SdkError("websocket handshake failed: connection closed")
            data += chunk
        header_bytes, rest = data.split(b"\r\n\r\n", 1)
        self._buffer = rest
        header_text = header_bytes.decode("iso-8859-1")
        lines = header_text.split("\r\n")
        status_parts = lines[0].split(" ", 2)
        if len(status_parts) < 2 or status_parts[1] != "101":
            raise SdkError(
                "websocket handshake failed: unexpected status '%s'" % lines[0]
            )
        headers: Dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                name, value = line.split(":", 1)
                headers[name.strip().lower()] = value.strip()
        expected_accept = _ws_accept_key(key)
        if headers.get("sec-websocket-accept") != expected_accept:
            raise SdkError(
                "websocket handshake failed: invalid Sec-WebSocket-Accept"
            )
        if headers.get("upgrade", "").lower() != "websocket":
            raise SdkError("websocket handshake failed: missing Upgrade header")

    def _send_raw(self, data: bytes) -> None:
        if self._sock is None or self._closed:
            raise SdkError("websocket is closed")
        try:
            self._sock.sendall(data)
        except socket.timeout as exc:
            raise SdkError("websocket timeout: %s" % exc) from exc
        except OSError as exc:
            raise SdkError("websocket transport error: %s" % exc) from exc

    def _recv_exact(self, count: int) -> bytes:
        while len(self._buffer) < count:
            if self._sock is None or self._closed:
                raise SdkError("websocket is closed")
            try:
                chunk = self._sock.recv(max(4096, count - len(self._buffer)))
            except socket.timeout as exc:
                raise SdkError("websocket timeout: %s" % exc) from exc
            except OSError as exc:
                raise SdkError("websocket transport error: %s" % exc) from exc
            if not chunk:
                self._close_socket()
                self._closed = True
                raise SdkError("websocket connection closed")
            self._buffer += chunk
        out = self._buffer[:count]
        self._buffer = self._buffer[count:]
        return out

    def _recv_frame(self) -> Tuple[bool, int, bytes]:
        header = self._recv_exact(2)
        first, second = header[0], header[1]
        fin = bool(first & 0x80)
        opcode = first & 0x0F
        masked = bool(second & 0x80)
        length = second & 0x7F
        if length == 126:
            length = struct.unpack("!H", self._recv_exact(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self._recv_exact(8))[0]
        mask_bytes = self._recv_exact(4) if masked else None
        payload = self._recv_exact(length) if length else b""
        if mask_bytes is not None:
            payload = bytes(
                byte ^ mask_bytes[index % 4] for index, byte in enumerate(payload)
            )
        return fin, opcode, payload

    def _send_frame(self, payload: bytes, opcode: int = 0x1) -> None:
        frame = _ws_encode_frame(payload, opcode=opcode, masked=True)
        self._send_raw(frame)

    def _recv_text(self) -> str:
        fragments: List[bytes] = []
        active = False
        while True:
            fin, opcode, payload = self._recv_frame()
            if opcode == 0x9:  # ping -> pong
                self._send_frame(payload, opcode=0xA)
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode == 0x8:  # close
                self._close_socket()
                self._closed = True
                raise SdkError("websocket closed by relay")
            if opcode == 0x1:  # text
                if active:
                    raise SdkError(
                        "websocket protocol error: new text frame during fragmented message"
                    )
                if fin:
                    try:
                        return payload.decode("utf-8")
                    except UnicodeDecodeError as exc:
                        raise SdkError("invalid UTF-8 websocket message") from exc
                fragments = [payload]
                active = True
                continue
            if opcode == 0x0:  # continuation
                if not active:
                    raise SdkError(
                        "websocket protocol error: unexpected continuation frame"
                    )
                fragments.append(payload)
                if fin:
                    try:
                        return b"".join(fragments).decode("utf-8")
                    except UnicodeDecodeError as exc:
                        raise SdkError("invalid UTF-8 websocket message") from exc
                continue
            if opcode == 0x2:
                raise SdkError("websocket protocol error: unexpected binary frame")
            raise SdkError(
                "websocket protocol error: unexpected opcode %d" % opcode
            )

    def _send_json(self, obj: Any) -> None:
        try:
            payload = json.dumps(
                obj, separators=(",", ":"), ensure_ascii=False
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise SdkError("failed to encode websocket message: %s" % exc) from exc
        self._send_frame(payload, opcode=0x1)

    def publish(self, event: NostrEvent) -> None:
        if isinstance(event, NostrEvent):
            event_dict = event.to_dict()
        elif isinstance(event, dict):
            event_dict = event
        else:
            raise SdkError("event must be a NostrEvent")
        self._send_json(["EVENT", event_dict])

    def query(self, filter: Dict[str, Any]) -> List[NostrEvent]:
        if not isinstance(filter, dict):
            raise SdkError("filter must be a dict")
        sub_id = "bitos-" + os.urandom(8).hex()
        self._send_json(["REQ", sub_id, filter])
        events: List[NostrEvent] = []
        while True:
            text = self._recv_text()
            try:
                message = json.loads(text)
            except ValueError as exc:
                raise SdkError("invalid JSON from relay: %s" % exc) from exc
            if not isinstance(message, list) or not message:
                raise SdkError("malformed relay message: expected JSON array")
            message_type = message[0]
            if not isinstance(message_type, str):
                raise SdkError("malformed relay message: invalid message type")
            if message_type == "EVENT":
                if len(message) < 3:
                    raise SdkError("malformed EVENT message from relay")
                if message[1] != sub_id:
                    continue
                events.append(NostrEvent.from_dict(message[2]))
            elif message_type == "EOSE":
                if len(message) >= 2 and message[1] != sub_id:
                    continue
                break
            elif message_type == "CLOSE":
                if len(message) >= 2 and message[1] != sub_id:
                    continue
                break
            elif message_type in ("NOTICE", "OK"):
                continue
            else:
                continue
        return events

    def _close_socket(self) -> None:
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def close(self) -> None:
        if self._sock is not None and not self._closed:
            try:
                self._send_frame(b"", opcode=0x8)
            except Exception:
                pass
        self._close_socket()
        self._closed = True

    def __enter__(self) -> "WebSocketRelay":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# WebSocket chat client (`/ws/chat`)
# ---------------------------------------------------------------------------

_WS_REQUEST_COUNTER = 0
_WS_REQUEST_COUNTER_LOCK = threading.Lock()


def _next_ws_request_id() -> str:
    global _WS_REQUEST_COUNTER
    with _WS_REQUEST_COUNTER_LOCK:
        _WS_REQUEST_COUNTER += 1
        sequence = _WS_REQUEST_COUNTER
    return "sdk-ws-%d-%d" % (int(time.time() * 1000), sequence)


def _validate_ws_port(raw: str) -> None:
    if not raw or not all("0" <= ch <= "9" for ch in raw):
        raise SdkError("invalid port in WebSocket URL")
    port = int(raw)
    if port == 0:
        raise SdkError("port in WebSocket URL must be non-zero")
    if port > 65535:
        raise SdkError("invalid port in WebSocket URL")


def _validate_ws_authority(authority: str) -> None:
    if not authority:
        raise SdkError("WebSocket URL is missing a host")
    if "@" in authority:
        raise SdkError("WebSocket URL must not contain userinfo ('@')")
    if authority.startswith("["):
        after_open = authority[1:]
        close = after_open.find("]")
        if close == -1:
            raise SdkError("unterminated IPv6 host in WebSocket URL")
        host = after_open[:close]
        if not host:
            raise SdkError("WebSocket URL is missing a host")
        tail = after_open[close + 1:]
        if tail:
            if not tail.startswith(":"):
                raise SdkError("invalid IPv6 authority in WebSocket URL")
            _validate_ws_port(tail[1:])
        return
    if "[" in authority or "]" in authority:
        raise SdkError("invalid host in WebSocket URL")
    if authority.count(":") > 1:
        raise SdkError("IPv6 hosts in WebSocket URLs must be bracketed")
    if ":" in authority:
        host, port = authority.rsplit(":", 1)
        if not host:
            raise SdkError("WebSocket URL is missing a host")
        _validate_ws_port(port)


def _normalize_ws_chat_url(raw: Any) -> Tuple[str, str, str, int, str]:
    """Validate and normalize a `/ws/chat` endpoint or HTTP(S) base URL.

    Returns ``(normalized_url, scheme, host, port, path)`` where ``scheme`` is
    ``"ws"`` or ``"wss"``, ``host`` is unbracketed, and ``path`` is the request
    target sent in the HTTP upgrade.
    """
    if not isinstance(raw, str):
        raise SdkError("invalid WebSocket URL: expected string")
    trimmed = raw.strip()
    if not trimmed:
        raise SdkError("WebSocket URL must not be empty")
    for ch in trimmed:
        code = ord(ch)
        if ch.isspace() or code < 0x20 or code == 0x7F:
            raise SdkError(
                "WebSocket URL contains whitespace or control characters"
            )
    lower = trimmed.lower()
    if lower.startswith("wss://"):
        scheme, prefix_len = "wss", 6
    elif lower.startswith("ws://"):
        scheme, prefix_len = "ws", 5
    elif lower.startswith("https://"):
        scheme, prefix_len = "wss", 8
    elif lower.startswith("http://"):
        scheme, prefix_len = "ws", 7
    else:
        raise SdkError(
            "WebSocket URL must start with ws://, wss://, http://, or https://"
        )
    rest = trimmed[prefix_len:]
    if "?" in rest or "#" in rest:
        raise SdkError(
            "WebSocket URL must not contain a query string or fragment"
        )
    for ch in rest:
        if ord(ch) < 0x21 or ord(ch) > 0x7E:
            raise SdkError("invalid WebSocket URL: non-ASCII character")
    slash = rest.find("/")
    if slash == -1:
        authority, path = rest, ""
    else:
        authority, path = rest[:slash], rest[slash:]
    _validate_ws_authority(authority)
    normalized_path = "/ws/chat" if path in ("", "/") else path
    normalized = "%s://%s%s" % (scheme, authority, normalized_path)
    try:
        parsed = urlsplit(normalized)
        host = parsed.hostname
        parsed_port = parsed.port
    except ValueError as exc:
        raise SdkError("invalid WebSocket URL: %s" % exc) from exc
    if not host:
        raise SdkError("WebSocket URL is missing a host")
    default_port = 443 if scheme == "wss" else 80
    port = parsed_port if parsed_port is not None else default_port
    if port < 1 or port > 65535:
        raise SdkError("invalid port in WebSocket URL")
    return normalized, scheme, host, port, normalized_path


def _ws_host_header(host: str, port: int, default_port: int) -> str:
    header_host = host
    if ":" in host and not host.startswith("["):
        header_host = "[%s]" % host
    if port != default_port:
        return "%s:%d" % (header_host, port)
    return header_host


def _validate_ws_api_key(api_key: Any) -> Optional[str]:
    if api_key is None:
        return None
    if not isinstance(api_key, str):
        raise SdkError("API key must be a string")
    if not api_key:
        return None
    for ch in api_key:
        code = ord(ch)
        if code < 0x20 or code == 0x7F:
            raise SdkError("API key must not contain control characters")
        if code > 0x7E:
            raise SdkError(
                "API key contains characters not allowed in an HTTP header"
            )
    return api_key


def _ws_request_id_matches(frame: Dict[str, Any], request_id: str) -> bool:
    if "request_id" not in frame or frame.get("request_id") is None:
        return True
    value = frame.get("request_id")
    if not isinstance(value, str):
        raise SdkError(
            "malformed websocket server frame: invalid request_id"
        )
    return value == request_id


def _build_ws_chat_payload(
    request_id: str,
    messages: List[ChatMessage],
    max_tokens: int,
    temperature: Optional[float],
    top_p: Optional[float],
    top_k: Optional[int],
    min_p: Optional[float],
    repetition_penalty: Optional[float],
    frequency_penalty: Optional[float],
    presence_penalty: Optional[float],
    seed: Optional[int],
    stop: Any,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "type": "chat",
        "request_id": request_id,
        "messages": _message_dicts(messages),
        "max_tokens": max_tokens,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if top_p is not None:
        payload["top_p"] = top_p
    if top_k is not None:
        payload["top_k"] = top_k
    if min_p is not None:
        payload["min_p"] = min_p
    if repetition_penalty is not None:
        payload["repetition_penalty"] = repetition_penalty
    if frequency_penalty is not None:
        payload["frequency_penalty"] = frequency_penalty
    if presence_penalty is not None:
        payload["presence_penalty"] = presence_penalty
    if seed is not None:
        payload["seed"] = seed
    if stop is not None:
        if isinstance(stop, str):
            if stop:
                payload["stop"] = [stop]
        elif isinstance(stop, (list, tuple)):
            if len(stop) > 0:
                payload["stop"] = list(stop)
        else:
            raise SdkError("stop must be a string or a list of strings")
    return payload


class _WsChatSession:
    """Per-request RFC 6455 connection used by ``WsChatClient``."""

    def __init__(
        self,
        scheme: str,
        host: str,
        port: int,
        path: str,
        host_header: str,
        api_key: Optional[str],
        timeout: float,
    ) -> None:
        self.scheme = scheme
        self.host = host
        self.port = port
        self.path = path
        self.host_header = host_header
        self.api_key = api_key
        self.timeout = timeout
        self.sock: Optional[socket.socket] = None
        self.buffer = b""
        self.connected = False
        self.closed = False

    def connect(self) -> None:
        effective_timeout: Optional[float] = None
        if self.timeout is not None and self.timeout > 0:
            effective_timeout = float(self.timeout)
        try:
            raw = socket.create_connection(
                (self.host, self.port), timeout=effective_timeout
            )
            self.sock = raw
            if self.scheme == "wss":
                context = ssl.create_default_context()
                raw = context.wrap_socket(raw, server_hostname=self.host)
                self.sock = raw
            raw.settimeout(effective_timeout)
            self._handshake()
            self.connected = True
        except SdkError:
            self._close_socket()
            raise
        except (OSError, ssl.SSLError) as exc:
            self._close_socket()
            raise SdkError("websocket connection error: %s" % exc) from exc

    def _handshake(self) -> None:
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        lines = [
            "GET %s HTTP/1.1" % self.path,
            "Host: %s" % self.host_header,
            "Upgrade: websocket",
            "Connection: Upgrade",
            "Sec-WebSocket-Key: %s" % key,
            "Sec-WebSocket-Version: 13",
        ]
        if self.api_key:
            lines.append("Authorization: Bearer %s" % self.api_key)
        request = ("\r\n".join(lines) + "\r\n\r\n").encode("ascii")
        self._send_raw(request)

        while b"\r\n\r\n" not in self.buffer:
            if len(self.buffer) > 65536:
                raise SdkError(
                    "websocket handshake failed: response headers too large"
                )
            try:
                chunk = self._recv_some(4096)
            except SdkError as exc:
                raise SdkError(
                    "websocket handshake failed: %s" % exc.message
                ) from exc
            if not chunk:
                raise SdkError(
                    "websocket handshake failed: connection closed"
                )
            self.buffer += chunk
        header_end = self.buffer.find(b"\r\n\r\n")
        header_text = self.buffer[:header_end].decode("iso-8859-1")
        self.buffer = self.buffer[header_end + 4:]
        lines = header_text.split("\r\n")
        status_line = lines[0].strip()
        status_parts = status_line.split()
        status_code: Optional[int] = None
        if len(status_parts) >= 2:
            try:
                status_code = int(status_parts[1])
            except ValueError:
                status_code = None
        if len(status_parts) < 2 or status_parts[1] != "101":
            snippet = self._handshake_error_snippet(lines)
            message = "websocket handshake failed: %s" % (
                status_line or "unexpected status"
            )
            if snippet:
                message += ": " + snippet
            raise SdkError(message, status=status_code)

        headers: Dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                name, value = line.split(":", 1)
                headers[name.strip().lower()] = value.strip()
        expected_accept = _ws_accept_key(key)
        if headers.get("sec-websocket-accept") != expected_accept:
            raise SdkError(
                "websocket handshake failed: invalid Sec-WebSocket-Accept"
            )
        if headers.get("upgrade", "").lower() != "websocket":
            raise SdkError("websocket handshake failed: missing Upgrade header")

    def _handshake_error_snippet(self, header_lines: List[str]) -> str:
        content_length: Optional[int] = None
        for line in header_lines[1:]:
            if ":" in line:
                name, value = line.split(":", 1)
                if name.strip().lower() == "content-length":
                    try:
                        content_length = int(value.strip())
                    except ValueError:
                        content_length = None
        limit = 512
        if content_length is not None:
            want = min(content_length, limit)
            while len(self.buffer) < want and self.sock is not None:
                try:
                    chunk = self.sock.recv(want - len(self.buffer))
                except (socket.timeout, OSError):
                    break
                if not chunk:
                    break
                self.buffer += chunk
            body_bytes = self.buffer[:want]
        else:
            body_bytes = self.buffer[:limit]
            if not body_bytes and self.sock is not None:
                try:
                    old_timeout = self.sock.gettimeout()
                    self.sock.settimeout(0.1)
                    chunk = self.sock.recv(limit)
                    self.sock.settimeout(old_timeout)
                except (socket.timeout, OSError):
                    chunk = b""
                body_bytes = chunk[:limit]
        text = body_bytes.decode("utf-8", errors="replace").strip()
        text = " ".join(text.split())
        if len(text) > 200:
            text = text[:200] + "..."
        return text

    def _recv_some(self, size: int) -> bytes:
        if self.sock is None:
            raise SdkError("websocket connection closed")
        try:
            return self.sock.recv(size)
        except socket.timeout as exc:
            raise SdkError("websocket timeout: %s" % exc) from exc
        except OSError as exc:
            raise SdkError("websocket transport error: %s" % exc) from exc

    def _send_raw(self, data: bytes) -> None:
        if self.sock is None:
            raise SdkError("websocket connection closed")
        try:
            self.sock.sendall(data)
        except socket.timeout as exc:
            raise SdkError("websocket timeout: %s" % exc) from exc
        except OSError as exc:
            raise SdkError("websocket transport error: %s" % exc) from exc

    def _send_frame(self, payload: bytes, opcode: int = 0x1) -> None:
        frame = _ws_encode_frame(payload, opcode=opcode, masked=True)
        self._send_raw(frame)

    def send_json(self, obj: Any) -> None:
        try:
            payload = json.dumps(
                obj, separators=(",", ":"), ensure_ascii=False
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise SdkError(
                "failed to encode websocket message: %s" % exc
            ) from exc
        self._send_frame(payload, opcode=0x1)

    def _recv_frame(self) -> Tuple[bool, int, bytes]:
        while True:
            decoded = _ws_decode_frame(self.buffer)
            if decoded is not None:
                fin, opcode, payload, consumed = decoded
                self.buffer = self.buffer[consumed:]
                return fin, opcode, payload
            chunk = self._recv_some(4096)
            if not chunk:
                self._close_socket()
                raise SdkError("websocket connection closed")
            self.buffer += chunk

    def recv_text(self) -> str:
        fragments: Optional[List[bytes]] = None
        while True:
            fin, opcode, payload = self._recv_frame()
            if opcode == 0x9:  # ping -> masked pong with same payload
                self._send_frame(payload, opcode=0xA)
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode == 0x8:  # close
                self._close_socket()
                raise SdkError("websocket connection closed")
            if opcode == 0x1:  # text
                if fragments is not None:
                    raise SdkError(
                        "websocket protocol error: new text frame during "
                        "fragmented message"
                    )
                if fin:
                    return self._decode_utf8(payload)
                fragments = [payload]
                continue
            if opcode == 0x0:  # continuation
                if fragments is None:
                    raise SdkError(
                        "websocket protocol error: unexpected continuation frame"
                    )
                fragments.append(payload)
                if fin:
                    return self._decode_utf8(b"".join(fragments))
                continue
            if opcode == 0x2:
                raise SdkError(
                    "websocket protocol error: unexpected binary frame"
                )
            raise SdkError(
                "websocket protocol error: unexpected opcode %d" % opcode
            )

    @staticmethod
    def _decode_utf8(payload: bytes) -> str:
        try:
            return payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SdkError("invalid UTF-8 websocket message") from exc

    def close(self) -> None:
        if self.sock is not None:
            if self.connected and not self.closed:
                try:
                    self._send_frame(b"", opcode=0x8)
                except Exception:
                    pass
            self._close_socket()
        self.closed = True

    def _close_socket(self) -> None:
        sock = self.sock
        self.sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass


class WsChatClient:
    """WebSocket chat client for ``bitos-ai-api`` ``GET /ws/chat``.

    Each ``chat_stream`` call opens a fresh connection, sends one ``chat``
    frame, forwards ``delta`` content to ``on_chunk``, and resolves on
    ``done``. The client is reusable and holds no per-call socket state.
    """

    def __init__(
        self,
        url: str,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 60.0,
    ) -> None:
        self.url = url
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def chat_stream(
        self,
        messages: Any,
        *,
        max_tokens: int = 256,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        min_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        seed: Optional[int] = None,
        stop: Optional[Union[str, List[str]]] = None,
        model: Optional[str] = None,
        on_chunk: Optional[Callable[[str], None]] = None,
    ) -> ChatReply:
        normalized_messages = _normalize_messages(messages)
        api_key = _validate_ws_api_key(self.api_key)
        (
            _normalized_url,
            scheme,
            host,
            port,
            path,
        ) = _normalize_ws_chat_url(self.url)
        effective_model = (model if model else self.model) or "default"
        default_port = 443 if scheme == "wss" else 80
        host_header = _ws_host_header(host, port, default_port)
        request_id = _next_ws_request_id()
        payload = _build_ws_chat_payload(
            request_id,
            normalized_messages,
            max_tokens,
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            seed,
            stop,
        )
        session = _WsChatSession(
            scheme, host, port, path, host_header, api_key, self.timeout
        )
        try:
            session.connect()
            session.send_json(payload)
            parts: List[str] = []
            while True:
                raw = session.recv_text()
                frame = _decode_json(raw, "websocket frame")
                if not isinstance(frame, dict):
                    raise SdkError(
                        "malformed websocket server frame: expected JSON object"
                    )
                frame_type = frame.get("type")
                if not isinstance(frame_type, str):
                    raise SdkError(
                        "malformed websocket server frame: missing type"
                    )
                if frame_type == "delta":
                    if not _ws_request_id_matches(frame, request_id):
                        continue
                    content = frame.get("content")
                    if not isinstance(content, str):
                        raise SdkError(
                            "malformed delta frame: missing or invalid content"
                        )
                    if content:
                        parts.append(content)
                        if on_chunk is not None:
                            try:
                                on_chunk(content)
                            except BaseException:
                                try:
                                    session.send_json(
                                        {
                                            "type": "abort",
                                            "request_id": request_id,
                                        }
                                    )
                                except Exception:
                                    pass
                                session.close()
                                raise
                elif frame_type == "done":
                    if not _ws_request_id_matches(frame, request_id):
                        continue
                    finish_reason = frame.get("finish_reason")
                    if not isinstance(finish_reason, str) or not finish_reason:
                        finish_reason = "stop"
                    return ChatReply(
                        text="".join(parts),
                        model=effective_model,
                        prompt_tokens=0,
                        completion_tokens=0,
                        finish_reason=finish_reason,
                    )
                elif frame_type == "aborted":
                    if not _ws_request_id_matches(frame, request_id):
                        continue
                    raise SdkError("generation aborted")
                elif frame_type == "error":
                    if not _ws_request_id_matches(frame, request_id):
                        continue
                    message = frame.get("message")
                    if not isinstance(message, str) or not message:
                        message = "unknown server error"
                    raise SdkError("WebSocket server error: %s" % message)
                elif frame_type == "pong":
                    continue
                else:
                    raise SdkError(
                        "malformed websocket server frame: unknown type '%s'"
                        % frame_type
                    )
        finally:
            session.close()

    def chat(self, messages: Any, **kwargs: Any) -> ChatReply:
        """Convenience wrapper calling ``chat_stream`` without ``on_chunk``."""
        return self.chat_stream(messages, **kwargs)


# ---------------------------------------------------------------------------
# Nostr NIP-90 DVM client
# ---------------------------------------------------------------------------


def render_prompt(messages: List[ChatMessage]) -> str:
    """Render messages using the BitOS ChatTemplate text format."""
    normalized = _normalize_messages(messages)
    parts = ["<|bos|>"]
    for message in normalized:
        parts.append("<|%s|>\n%s<|eos|>" % (message.role, message.content))
    parts.append("<|assistant|>\n")
    return "".join(parts)


class NostrDvmClient:
    """Thin NIP-90 DVM client publishing kind 5050 and polling 7000/6050."""

    def __init__(
        self,
        relay: Any,
        keys: NostrKeypair,
        model: Optional[str] = None,
        target_provider: Optional[str] = None,
        max_polls: int = 500,
        poll_delay_ms: int = 10,
    ):
        self.relay = relay
        self.keys = keys
        self.model = model
        self.target_provider = target_provider
        self.max_polls = max_polls
        self.poll_delay_ms = poll_delay_ms

    def _submit_and_collect(
        self,
        prompt: str,
        max_tokens: int,
        effective_model: Optional[str],
        on_partial: Optional[Callable[[str], None]] = None,
    ) -> str:
        tags: List[List[str]] = [["i", prompt, "text"]]
        if effective_model:
            tags.append(["param", "model", effective_model])
        tags.append(["param", "max_tokens", str(max_tokens)])
        if self.target_provider:
            tags.append(["p", self.target_provider])
        request = self.keys.sign_event(
            5050, content="", tags=tags
        )
        self.relay.publish(request)

        streamed: List[str] = []
        seen = set()
        result_found = False
        result_text = ""
        attempts = max(1, int(self.max_polls))
        for _ in range(attempts):
            events = self.relay.query(
                {
                    "kinds": [7000, 6050],
                    "#e": [request.id],
                    "#p": [self.keys.pubkey_hex],
                }
            )
            for event in events:
                if event.id in seen:
                    continue
                seen.add(event.id)
                if event.kind == 7000:
                    if event.content:
                        streamed.append(event.content)
                        if on_partial is not None:
                            on_partial(event.content)
                elif event.kind == 6050:
                    result_found = True
                    result_text = event.content
                    break
            if result_found:
                return result_text or "".join(streamed)
            if self.poll_delay_ms > 0:
                time.sleep(self.poll_delay_ms / 1000.0)

        if streamed:
            return "".join(streamed)
        raise SdkError("Nostr DVM request timeout for event %s" % request.id)

    def chat(
        self,
        messages: Any,
        *,
        max_tokens: int = 256,
        model: Optional[str] = None,
        on_chunk: Optional[Callable[[str], None]] = None,
    ) -> ChatReply:
        prompt = render_prompt(_normalize_messages(messages))
        effective_model = model if model else self.model
        text = self._submit_and_collect(
            prompt, max_tokens, effective_model, on_partial=on_chunk
        )
        return ChatReply(
            text=text,
            model=effective_model or "default",
            prompt_tokens=0,
            completion_tokens=0,
            finish_reason="stop",
        )

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 256,
        model: Optional[str] = None,
    ) -> CompletionReply:
        if not isinstance(prompt, str) or not prompt.strip():
            raise SdkError("prompt must be a non-empty string")
        effective_model = model if model else self.model
        text = self._submit_and_collect(prompt, max_tokens, effective_model)
        return CompletionReply(
            text=text,
            model=effective_model or "default",
            prompt_tokens=0,
            completion_tokens=0,
            finish_reason="stop",
        )

    def stream_chat(
        self,
        messages: Any,
        *,
        max_tokens: int = 256,
        model: Optional[str] = None,
        on_chunk: Optional[Callable[[str], None]] = None,
    ) -> ChatReply:
        reply = self.chat(messages, max_tokens=max_tokens, model=model)
        if on_chunk is not None and reply.text:
            on_chunk(reply.text)
        return reply
