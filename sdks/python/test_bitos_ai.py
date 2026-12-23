"""Unit tests for the stdlib-only BitOS Python SDK (T-11.4)."""

import json
import socket
import struct
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

from bitos_ai import (
    BitosClient,
    ChatMessage,
    ChatReply,
    CompletionReply,
    EmbeddingObject,
    EmbeddingResponse,
    EmbeddingUsage,
    InMemoryRelay,
    NostrDvmClient,
    NostrEvent,
    NostrKeypair,
    SdkError,
    ServerHealth,
    WebSocketRelay,
    WsChatClient,
    _normalize_ws_chat_url,
    _ws_accept_key,
    _ws_decode_frame,
    _ws_encode_frame,
    render_prompt,
)


def _send_json(handler: BaseHTTPRequestHandler, status: int, payload: Any) -> None:
    data = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def _send_raw(
    handler: BaseHTTPRequestHandler,
    status: int,
    content_type: str,
    data: bytes,
) -> None:
    handler.send_response(status)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


class _MockApiServer:
    """Local ThreadingHTTPServer with configurable routes and request capture."""

    def __init__(self) -> None:
        outer = self
        self.records: List[Dict[str, Any]] = []
        self.routes: Dict[str, Any] = {}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _handle(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b""
                body: Any = None
                if raw:
                    try:
                        body = json.loads(raw.decode("utf-8"))
                    except Exception:
                        body = raw.decode("utf-8", errors="replace")
                record = {
                    "method": self.command,
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body,
                    "raw_body": raw,
                }
                outer.records.append(record)
                route = outer.routes.get(self.path)
                if route is None:
                    route = outer.routes.get(self.path.split("?", 1)[0])
                if route is None:
                    _send_json(self, 404, {"error": {"message": "not found"}})
                    return
                route(self, body)

            do_GET = _handle
            do_POST = _handle
            do_DELETE = _handle

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.records = self.records  # type: ignore[attr-defined]
        self.httpd.routes = self.routes  # type: ignore[attr-defined]
        # Route lookups in Handler use outer.records/outer.routes, so only the
        # monkey-patched attributes are for introspection.
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.httpd.server_address[:2]
        self.base_url = "http://%s:%d" % (host, port)

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


class HttpClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = _MockApiServer()
        self.client = BitosClient(
            base_url=self.server.base_url,
            api_key="test-key",
            model="default-model",
        )

    def tearDown(self) -> None:
        self.server.close()

    def test_health_models_base_path_and_headers(self) -> None:
        self.server.routes["/api/health"] = lambda h, b: _send_json(
            h,
            200,
            {"status": "ok", "service": "bitos-ai", "version": "0.1.0"},
        )
        self.server.routes["/api/v1/models"] = lambda h, b: _send_json(
            h,
            200,
            {
                "object": "list",
                "data": [
                    {"id": "bitos-nano-test", "object": "model"},
                    {"id": "bitos-dvm-nano", "object": "model"},
                ],
            },
        )
        client = BitosClient(
            base_url=self.server.base_url + "/api/",
            api_key="secret",
        )
        health = client.health()
        self.assertIsInstance(health, ServerHealth)
        self.assertEqual(
            health,
            ServerHealth(status="ok", service="bitos-ai", version="0.1.0"),
        )
        models = client.models()
        self.assertEqual(models, ["bitos-nano-test", "bitos-dvm-nano"])
        self.assertEqual(len(self.server.records), 2)
        health_record = self.server.records[0]
        self.assertEqual(health_record["method"], "GET")
        self.assertEqual(health_record["path"], "/api/health")
        self.assertEqual(
            health_record["headers"].get("authorization"), "Bearer secret"
        )
        self.assertEqual(
            health_record["headers"].get("accept"), "application/json"
        )
        models_record = self.server.records[1]
        self.assertEqual(models_record["method"], "GET")
        self.assertEqual(models_record["path"], "/api/v1/models")
        self.assertEqual(models_record["headers"].get("authorization"), "Bearer secret")

    def test_chat_non_stream_body_and_parse(self) -> None:
        self.server.routes["/v1/chat/completions"] = lambda h, b: _send_json(
            h,
            200,
            {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "bitos-nano",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello!"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 3,
                    "total_tokens": 8,
                },
            },
        )
        reply = self.client.chat(
            "Hi",
            max_tokens=32,
            temperature=0.5,
            top_p=0.9,
            top_k=50,
            min_p=0.05,
            repetition_penalty=1.1,
            frequency_penalty=0.2,
            presence_penalty=0.3,
            seed=7,
            stop=["END"],
        )
        self.assertIsInstance(reply, ChatReply)
        self.assertEqual(reply.text, "Hello!")
        self.assertEqual(reply.model, "bitos-nano")
        self.assertEqual(reply.prompt_tokens, 5)
        self.assertEqual(reply.completion_tokens, 3)
        self.assertEqual(reply.finish_reason, "stop")

        record = self.server.records[-1]
        self.assertEqual(record["method"], "POST")
        self.assertEqual(record["path"], "/v1/chat/completions")
        self.assertEqual(record["headers"].get("authorization"), "Bearer test-key")
        self.assertEqual(record["headers"].get("accept"), "application/json")
        self.assertEqual(record["headers"].get("content-type"), "application/json")
        body = record["body"]
        self.assertEqual(body["messages"], [{"role": "user", "content": "Hi"}])
        self.assertEqual(body["max_tokens"], 32)
        self.assertIs(body["stream"], False)
        self.assertEqual(body["temperature"], 0.5)
        self.assertEqual(body["top_p"], 0.9)
        self.assertEqual(body["top_k"], 50)
        self.assertEqual(body["min_p"], 0.05)
        self.assertEqual(body["repetition_penalty"], 1.1)
        self.assertEqual(body["frequency_penalty"], 0.2)
        self.assertEqual(body["presence_penalty"], 0.3)
        self.assertEqual(body["seed"], 7)
        self.assertEqual(body["stop"], ["END"])
        self.assertEqual(body["model"], "default-model")

        # Structured messages and model override; optional sampling fields omitted.
        self.client.chat(
            [
                ChatMessage(role="system", content="Be brief"),
                {"role": "user", "content": "Hello"},
            ],
            model="override-model",
        )
        body2 = self.server.records[-1]["body"]
        self.assertEqual(
            body2["messages"],
            [
                {"role": "system", "content": "Be brief"},
                {"role": "user", "content": "Hello"},
            ],
        )
        self.assertEqual(body2["model"], "override-model")
        self.assertEqual(body2["max_tokens"], 256)
        self.assertIs(body2["stream"], False)
        for key in (
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "frequency_penalty",
            "presence_penalty",
            "seed",
            "stop",
        ):
            self.assertNotIn(key, body2)

    def test_extended_sampling_options_omitted_when_none(self) -> None:
        self.server.routes["/v1/chat/completions"] = lambda h, b: _send_json(
            h,
            200,
            {
                "model": "m",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )
        self.server.routes["/v1/completions"] = lambda h, b: _send_json(
            h,
            200,
            {
                "model": "m",
                "choices": [
                    {"text": "ok", "index": 0, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )
        new_keys = (
            "top_k",
            "min_p",
            "repetition_penalty",
            "frequency_penalty",
            "presence_penalty",
        )
        self.client.chat("Hi")
        for key in new_keys:
            self.assertNotIn(key, self.server.records[-1]["body"])
        self.client.complete("Hi")
        for key in new_keys:
            self.assertNotIn(key, self.server.records[-1]["body"])

        self.client.chat(
            "Hi",
            top_k=None,
            min_p=None,
            repetition_penalty=None,
            frequency_penalty=None,
            presence_penalty=None,
        )
        for key in new_keys:
            self.assertNotIn(key, self.server.records[-1]["body"])

    def test_complete_non_stream(self) -> None:
        self.server.routes["/v1/completions"] = lambda h, b: _send_json(
            h,
            200,
            {
                "id": "cmpl-1",
                "object": "text_completion",
                "created": 1700000000,
                "model": "bitos-comp",
                "choices": [
                    {
                        "text": "Done",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
                "usage": {
                    "prompt_tokens": 2,
                    "completion_tokens": 1,
                    "total_tokens": 3,
                },
            },
        )
        reply = self.client.complete(
            "World",
            max_tokens=64,
            top_k=40,
            min_p=0.1,
            repetition_penalty=1.05,
            frequency_penalty=0.25,
            presence_penalty=0.35,
            model="comp-model",
        )
        self.assertIsInstance(reply, CompletionReply)
        self.assertEqual(reply.text, "Done")
        self.assertEqual(reply.model, "bitos-comp")
        self.assertEqual(reply.prompt_tokens, 2)
        self.assertEqual(reply.completion_tokens, 1)
        self.assertEqual(reply.finish_reason, "length")
        record = self.server.records[-1]
        self.assertEqual(record["path"], "/v1/completions")
        self.assertEqual(record["headers"].get("authorization"), "Bearer test-key")
        body = record["body"]
        self.assertEqual(body["prompt"], "World")
        self.assertEqual(body["max_tokens"], 64)
        self.assertIs(body["stream"], False)
        self.assertEqual(body["top_k"], 40)
        self.assertEqual(body["min_p"], 0.1)
        self.assertEqual(body["repetition_penalty"], 1.05)
        self.assertEqual(body["frequency_penalty"], 0.25)
        self.assertEqual(body["presence_penalty"], 0.35)
        self.assertEqual(body["model"], "comp-model")
        for key in ("temperature", "top_p", "seed", "stop"):
            self.assertNotIn(key, body)

    def test_embeddings_single_batch_and_optional_params(self) -> None:
        def embeddings_route(h: BaseHTTPRequestHandler, body: Any) -> None:
            inputs = body["input"]
            if isinstance(inputs, str):
                inputs = [inputs]
            _send_json(
                h,
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "object": "embedding",
                            "index": index,
                            "embedding": [float(index + 1), -0.5],
                        }
                        for index in range(len(inputs))
                    ],
                    "model": body.get("model", "bitos-embed"),
                    "usage": {
                        "prompt_tokens": len(inputs),
                        "total_tokens": len(inputs),
                    },
                },
            )

        self.server.routes["/v1/embeddings"] = embeddings_route

        reply = self.client.embeddings(
            "hello",
            model="embed-model",
            pooling="mean",
            normalize=False,
        )
        self.assertIsInstance(reply, EmbeddingResponse)
        self.assertEqual(reply.object, "list")
        self.assertEqual(reply.model, "embed-model")
        self.assertEqual(
            reply.data,
            [
                EmbeddingObject(
                    object="embedding",
                    index=0,
                    embedding=[1.0, -0.5],
                )
            ],
        )
        self.assertEqual(
            reply.usage, EmbeddingUsage(prompt_tokens=1, total_tokens=1)
        )
        record = self.server.records[-1]
        self.assertEqual(record["method"], "POST")
        self.assertEqual(record["path"], "/v1/embeddings")
        self.assertEqual(
            record["headers"].get("authorization"), "Bearer test-key"
        )
        self.assertEqual(
            record["headers"].get("content-type"), "application/json"
        )
        self.assertEqual(
            record["headers"].get("accept"), "application/json"
        )
        self.assertEqual(
            record["body"],
            {
                "input": "hello",
                "model": "embed-model",
                "pooling": "mean",
                "normalize": False,
            },
        )

        batch = self.client.embeddings(["first", "second"])
        self.assertEqual([item.index for item in batch.data], [0, 1])
        self.assertEqual(
            batch.data[1].embedding,
            [2.0, -0.5],
        )
        record = self.server.records[-1]
        self.assertEqual(
            record["body"],
            {"input": ["first", "second"], "model": "default-model"},
        )
        self.assertNotIn("pooling", record["body"])
        self.assertNotIn("normalize", record["body"])

        model_less = BitosClient(self.server.base_url)
        model_less.embeddings(["third"])
        record = self.server.records[-1]
        self.assertEqual(record["body"], {"input": ["third"]})
        self.assertNotIn("pooling", record["body"])
        self.assertNotIn("normalize", record["body"])

        # Missing usage defaults to zero counts.
        self.server.routes["/v1/embeddings"] = lambda h, b: _send_json(
            h,
            200,
            {
                "object": "list",
                "data": [
                    {"object": "embedding", "index": 0, "embedding": [0.0]}
                ],
                "model": "m",
            },
        )
        reply_without_usage = model_less.embeddings("hello")
        self.assertEqual(
            reply_without_usage.usage,
            EmbeddingUsage(prompt_tokens=0, total_tokens=0),
        )

    def test_embeddings_http_errors_validation_and_malformed(self) -> None:
        self.server.routes["/v1/embeddings"] = lambda h, b: _send_json(
            h,
            400,
            {
                "error": {
                    "message": "input at index 0 must not be empty",
                    "type": "invalid_request_error",
                }
            },
        )
        with self.assertRaises(SdkError) as ctx:
            self.client.embeddings("hello")
        self.assertEqual(ctx.exception.status, 400)
        self.assertIn("input at index 0 must not be empty", ctx.exception.message)
        self.assertEqual(self.server.records[-1]["path"], "/v1/embeddings")

        before = len(self.server.records)
        for bad_input in ("", [], ["ok", ""], [123], 123):
            with self.assertRaises(SdkError):
                self.client.embeddings(bad_input)  # type: ignore[arg-type]
        self.assertEqual(len(self.server.records), before)

        self.server.routes["/v1/embeddings"] = lambda h, b: _send_json(
            h,
            200,
            {
                "object": "list",
                "data": [
                    {"object": "embedding", "index": 0, "embedding": ["bad"]}
                ],
                "model": "m",
            },
        )
        with self.assertRaises(SdkError):
            self.client.embeddings("hello")

        self.server.routes["/v1/embeddings"] = lambda h, b: _send_raw(
            h, 200, "application/json", b"not valid json"
        )
        with self.assertRaises(SdkError):
            self.client.embeddings("hello")

    def test_http_errors_and_input_validation(self) -> None:
        self.server.routes["/v1/chat/completions"] = lambda h, b: _send_json(
            h, 401, {"error": {"message": "invalid api key", "type": "auth"}}
        )
        with self.assertRaises(SdkError) as ctx:
            self.client.chat("Hi")
        exc = ctx.exception
        self.assertEqual(exc.status, 401)
        self.assertEqual(exc.message, "invalid api key")
        self.assertIn("invalid api key", str(exc))

        recorded_after_error = len(self.server.records)
        for bad_url in (
            "https://127.0.0.1:8080",
            "",
            "not-a-url",
            "http://",
            "ftp://127.0.0.1",
        ):
            with self.assertRaises(SdkError) as url_ctx:
                BitosClient(base_url=bad_url)
            message = str(url_ctx.exception).lower()
            self.assertTrue(
                "http" in message or "invalid" in message,
                "unexpected error message for %r: %s" % (bad_url, message),
            )

        with self.assertRaises(SdkError):
            self.client.chat([])
        with self.assertRaises(SdkError):
            self.client.chat("")
        with self.assertRaises(SdkError):
            self.client.chat([{"role": "user"}])
        with self.assertRaises(SdkError):
            self.client.chat([{"role": "", "content": "x"}])
        with self.assertRaises(SdkError):
            self.client.chat([{"role": "user", "content": ""}])
        with self.assertRaises(SdkError):
            self.client.complete("")
        with self.assertRaises(SdkError):
            self.client.complete("   ")
        self.assertEqual(len(self.server.records), recorded_after_error)

    def test_malformed_json_and_shape_raise_sdk_error(self) -> None:
        self.server.routes["/v1/chat/completions"] = lambda h, b: _send_raw(
            h, 200, "application/json", b"not valid json"
        )
        with self.assertRaises(SdkError):
            self.client.chat("Hi")

        self.server.routes["/v1/chat/completions"] = lambda h, b: _send_json(
            h, 200, {"model": "x", "choices": []}
        )
        with self.assertRaises(SdkError):
            self.client.chat("Hi")

        self.server.routes["/v1/chat/completions"] = lambda h, b: _send_json(
            h, 200, {"model": "x", "choices": [{"message": {"content": "a"}}]}
        )
        with self.assertRaises(SdkError):
            self.client.chat("Hi")

    def test_stream_chat_sse(self) -> None:
        def stream_handler(
            handler: BaseHTTPRequestHandler, body: Any
        ) -> None:
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Cache-Control", "no-cache")
            handler.end_headers()
            lines = [
                ": keepalive\n\n",
                "event: message\n",
                'data: {"model":"bitos-stream","choices":[{"index":0,'
                '"delta":{"role":"assistant"},"finish_reason":null}]}\n\n',
                'data: {"choices":[{"index":0,"delta":{"content":"Hi "},'
                '"finish_reason":null}]}\n\n',
                'data: {"choices":[{"index":0,"delta":{"content":"there"},'
                '"finish_reason":null}]}\n\n',
                'data: {"choices":[{"index":0,"delta":{},'
                '"finish_reason":"length"}]}\n\n',
                "data: [DONE]\n\n",
            ]
            for line in lines:
                handler.wfile.write(line.encode("utf-8"))
                handler.wfile.flush()

        self.server.routes["/v1/chat/completions"] = stream_handler
        chunks: List[str] = []
        reply = self.client.stream_chat(
            "Hello",
            max_tokens=16,
            temperature=0.2,
            top_k=30,
            min_p=0.08,
            repetition_penalty=1.2,
            frequency_penalty=0.1,
            presence_penalty=0.15,
            on_chunk=chunks.append,
        )
        self.assertIsInstance(reply, ChatReply)
        self.assertEqual(reply.text, "Hi there")
        self.assertEqual(reply.model, "bitos-stream")
        self.assertEqual(reply.prompt_tokens, 0)
        self.assertEqual(reply.completion_tokens, 0)
        self.assertEqual(reply.finish_reason, "length")
        self.assertEqual(chunks, ["Hi ", "there"])

        record = self.server.records[-1]
        self.assertEqual(record["method"], "POST")
        self.assertEqual(record["path"], "/v1/chat/completions")
        self.assertEqual(
            record["headers"].get("accept"), "text/event-stream"
        )
        self.assertEqual(
            record["headers"].get("content-type"), "application/json"
        )
        body = record["body"]
        self.assertIs(body["stream"], True)
        self.assertEqual(body["messages"], [{"role": "user", "content": "Hello"}])
        self.assertEqual(body["max_tokens"], 16)
        self.assertEqual(body["temperature"], 0.2)
        self.assertEqual(body["top_k"], 30)
        self.assertEqual(body["min_p"], 0.08)
        self.assertEqual(body["repetition_penalty"], 1.2)
        self.assertEqual(body["frequency_penalty"], 0.1)
        self.assertEqual(body["presence_penalty"], 0.15)
        self.assertEqual(body["model"], "default-model")

        # Extended sampling fields are omitted from streaming bodies when None.
        self.client.stream_chat("Hello again")
        body2 = self.server.records[-1]["body"]
        self.assertIs(body2["stream"], True)
        for key in (
            "top_k",
            "min_p",
            "repetition_penalty",
            "frequency_penalty",
            "presence_penalty",
        ):
            self.assertNotIn(key, body2)

    def test_marketplace_lifecycle_refunds_tick_and_path_encoding(self) -> None:
        profile: Dict[str, Any] = {
            "worker_id": "worker-1",
            "models": ["bitos-nano-test"],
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
        }
        assignment: Dict[str, Any] = {
            "job_id": "job-1",
            "worker_id": "worker-1",
            "quoted_cost_msats": 200,
            "payment_rail": "Lightning",
            "estimated_latency_ms": 200.0,
            "composite_score": 0.8,
            "alternatives": [],
        }
        held_escrow: Dict[str, Any] = {
            "job_id": "job-1",
            "requester_id": "requester",
            "worker_id": "worker-1",
            "rail": "Lightning",
            "locked_msats": 200,
            "settled_msats": 0,
            "state": "Held",
            "created_at_ms": 1000,
            "updated_at_ms": 1000,
            "settlement_ref": None,
        }
        settlement: Dict[str, Any] = {
            "job_id": "job-1",
            "requester_id": "requester",
            "worker_id": "worker-1",
            "rail": "Lightning",
            "settled_msats": 200,
            "proof_reference": "zap-receipt-1",
            "settled_at_ms": 1500,
        }
        refunded_escrow = dict(
            held_escrow,
            job_id="job-fail",
            state="Refunded",
            settlement_ref="refund:worker timeout",
        )
        jobs_calls = {"count": 0}

        def workers_route(h: BaseHTTPRequestHandler, body: Any) -> None:
            if h.command == "GET":
                _send_json(h, 200, {"workers": [profile]})
            else:
                _send_json(h, 200, body)

        def deregister_route(h: BaseHTTPRequestHandler, body: Any) -> None:
            removed = dict(profile, worker_id="a/b c")
            _send_json(h, 200, removed)

        def jobs_route(h: BaseHTTPRequestHandler, body: Any) -> None:
            if h.command == "POST":
                _send_json(h, 200, {"assignment": assignment, "escrow": held_escrow})
                return
            jobs_calls["count"] += 1
            if jobs_calls["count"] == 1:
                _send_json(h, 200, {"active": [assignment], "settlements": []})
            else:
                _send_json(h, 200, {"active": [], "settlements": [settlement]})

        def deposit_route(h: BaseHTTPRequestHandler, body: Any) -> None:
            _send_json(h, 200, {"owner_id": body["owner_id"], "available_msats": 10000})

        def tick_route(h: BaseHTTPRequestHandler, body: Any) -> None:
            _send_json(
                h,
                200,
                {"offline_workers": ["worker-1"], "refunded_escrows": [refunded_escrow]},
            )

        self.server.routes["/v1/marketplace/workers"] = workers_route
        self.server.routes["/v1/marketplace/workers/a%2Fb%20c"] = deregister_route
        self.server.routes["/v1/marketplace/jobs"] = jobs_route
        self.server.routes["/v1/marketplace/jobs/job-1/complete"] = (
            lambda h, b: _send_json(h, 200, settlement)
        )
        self.server.routes["/v1/marketplace/jobs/job-fail/fail"] = (
            lambda h, b: _send_json(h, 200, dict(refunded_escrow, job_id="job-fail"))
        )
        self.server.routes["/v1/marketplace/jobs/job-cancel/cancel"] = (
            lambda h, b: _send_json(
                h, 200, dict(refunded_escrow, job_id="job-cancel", settlement_ref="refund:cancelled")
            )
        )
        self.server.routes["/v1/marketplace/escrow/deposit"] = deposit_route
        self.server.routes["/v1/marketplace/tick"] = tick_route

        registered = self.client.marketplace_register_worker(profile)
        self.assertEqual(registered, profile)
        record = self.server.records[-1]
        self.assertEqual(record["method"], "POST")
        self.assertEqual(record["path"], "/v1/marketplace/workers")
        self.assertEqual(record["headers"].get("authorization"), "Bearer test-key")
        self.assertEqual(record["headers"].get("content-type"), "application/json")
        self.assertEqual(record["body"], profile)

        workers = self.client.marketplace_workers()
        self.assertEqual(workers, [profile])
        record = self.server.records[-1]
        self.assertEqual(record["method"], "GET")
        self.assertEqual(record["path"], "/v1/marketplace/workers")
        self.assertEqual(record["headers"].get("authorization"), "Bearer test-key")

        deposit_payload = {
            "owner_id": "requester",
            "rail": "Lightning",
            "amount_msats": 10000,
            "now_ms": 900,
        }
        deposit = self.client.marketplace_deposit(deposit_payload)
        self.assertEqual(deposit, {"owner_id": "requester", "available_msats": 10000})
        record = self.server.records[-1]
        self.assertEqual(record["path"], "/v1/marketplace/escrow/deposit")
        self.assertEqual(record["body"], deposit_payload)

        job_request: Dict[str, Any] = {
            "job_id": "job-1",
            "requester_id": "requester",
            "requirements": {
                "model": "bitos-nano-test",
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
        }
        receipt = self.client.marketplace_submit_job(job_request, now_ms=1000)
        self.assertEqual(receipt, {"assignment": assignment, "escrow": held_escrow})
        record = self.server.records[-1]
        self.assertEqual(record["method"], "POST")
        self.assertEqual(record["path"], "/v1/marketplace/jobs")
        expected_body = dict(job_request, now_ms=1000)
        self.assertEqual(record["body"], expected_body)
        self.assertNotIn("request", record["body"])
        self.assertEqual(record["body"]["requirements"]["min_vram_mb"], 4096)
        # The caller's request dict must not be mutated.
        self.assertNotIn("now_ms", job_request)

        self.client.marketplace_submit_job(job_request)
        record = self.server.records[-1]
        self.assertNotIn("now_ms", record["body"])

        jobs = self.client.marketplace_jobs()
        self.assertEqual(jobs, {"active": [assignment], "settlements": []})
        record = self.server.records[-1]
        self.assertEqual(record["method"], "GET")
        self.assertEqual(record["path"], "/v1/marketplace/jobs")

        complete_payload = {
            "actual_cost_msats": 200,
            "actual_latency_ms": 150.0,
            "settlement_ref": "zap-receipt-1",
            "now_ms": 1500,
        }
        completed = self.client.marketplace_complete_job("job-1", complete_payload)
        self.assertEqual(completed, settlement)
        record = self.server.records[-1]
        self.assertEqual(record["method"], "POST")
        self.assertEqual(record["path"], "/v1/marketplace/jobs/job-1/complete")
        self.assertEqual(record["body"], complete_payload)

        jobs = self.client.marketplace_jobs()
        self.assertEqual(jobs, {"active": [], "settlements": [settlement]})

        fail_payload = {
            "reason": "worker timeout",
            "actual_latency_ms": 300.0,
            "now_ms": 100,
        }
        failed = self.client.marketplace_fail_job("job-fail", fail_payload)
        self.assertEqual(failed["state"], "Refunded")
        record = self.server.records[-1]
        self.assertEqual(record["path"], "/v1/marketplace/jobs/job-fail/fail")
        self.assertEqual(record["body"], fail_payload)

        cancelled = self.client.marketplace_cancel_job("job-cancel")
        self.assertEqual(cancelled["state"], "Refunded")
        record = self.server.records[-1]
        self.assertEqual(record["path"], "/v1/marketplace/jobs/job-cancel/cancel")
        self.assertEqual(record["body"], {})
        self.assertEqual(record["headers"].get("content-type"), "application/json")

        self.client.marketplace_cancel_job("job-cancel", now_ms=300)
        record = self.server.records[-1]
        self.assertEqual(record["body"], {"now_ms": 300})

        tick = self.client.marketplace_tick(
            {
                "heartbeat_timeout_ms": 1000,
                "escrow_timeout_ms": 2000,
                "now_ms": 5000,
            }
        )
        self.assertEqual(
            tick,
            {"offline_workers": ["worker-1"], "refunded_escrows": [refunded_escrow]},
        )
        record = self.server.records[-1]
        self.assertEqual(record["path"], "/v1/marketplace/tick")
        self.assertEqual(
            record["body"],
            {
                "heartbeat_timeout_ms": 1000,
                "escrow_timeout_ms": 2000,
                "now_ms": 5000,
            },
        )

        removed = self.client.marketplace_deregister_worker("a/b c")
        self.assertEqual(removed["worker_id"], "a/b c")
        record = self.server.records[-1]
        self.assertEqual(record["method"], "DELETE")
        self.assertEqual(record["path"], "/v1/marketplace/workers/a%2Fb%20c")
        self.assertEqual(record["headers"].get("authorization"), "Bearer test-key")

        for recorded in self.server.records:
            self.assertEqual(recorded["headers"].get("authorization"), "Bearer test-key")

    def test_marketplace_rejects_empty_ids_and_maps_api_errors(self) -> None:
        before = len(self.server.records)
        with self.assertRaises(SdkError):
            self.client.marketplace_deregister_worker("")
        with self.assertRaises(SdkError):
            self.client.marketplace_deregister_worker("   ")
        with self.assertRaises(SdkError):
            self.client.marketplace_complete_job("", {"actual_cost_msats": 1})
        with self.assertRaises(SdkError):
            self.client.marketplace_fail_job(" ", {"reason": "nope"})
        with self.assertRaises(SdkError):
            self.client.marketplace_cancel_job("")
        with self.assertRaises(SdkError):
            self.client.marketplace_register_worker([])  # type: ignore[arg-type]
        self.assertEqual(len(self.server.records), before)

        self.server.routes["/v1/marketplace/workers/missing"] = lambda h, b: _send_json(
            h, 404, {"error": {"message": "worker `missing` is not registered"}}
        )
        with self.assertRaises(SdkError) as ctx:
            self.client.marketplace_deregister_worker("missing")
        self.assertEqual(ctx.exception.status, 404)
        self.assertEqual(
            ctx.exception.message, "worker `missing` is not registered"
        )
        self.assertEqual(len(self.server.records), before + 1)
        record = self.server.records[-1]
        self.assertEqual(record["method"], "DELETE")
        self.assertEqual(record["path"], "/v1/marketplace/workers/missing")


class NostrTests(unittest.TestCase):
    def test_keypair_fixture_and_signing(self) -> None:
        secret = bytes([1]) * 32
        keys = NostrKeypair(secret)
        self.assertEqual(
            keys.pubkey_hex,
            "166e91b853a0b81403d7b17427b7e57d13da6fe70e1389726e7e3336295ebc95",
        )
        self.assertEqual(keys.pubkey_bytes.hex(), keys.pubkey_hex)
        self.assertEqual(keys.secret_bytes, secret)

        event = keys.sign_event(
            1,
            content="hello",
            tags=[["t", "bitos"]],
            created_at=1700000000,
        )
        self.assertEqual(
            event.id,
            "301e588e7af82cf2f6b9e4b86bdf39bf66d71f730217c796469794e2b195b369",
        )
        self.assertEqual(
            event.sig,
            "fcc8273df42bec872606ddf9f7d36fc93184f375a1a8712806d3aaf0cc9ac835"
            "7757ed8723be0889111f50727af37a6fb3fe9643128818db2b93493e5ea94255",
        )
        self.assertEqual(event.pubkey, keys.pubkey_hex)
        self.assertEqual(event.created_at, 1700000000)
        self.assertEqual(event.kind, 1)
        self.assertEqual(event.tags, [["t", "bitos"]])
        self.assertEqual(event.content, "hello")
        self.assertEqual(keys.sign_event_id(event.id), event.sig)
        self.assertEqual(
            event,
            keys.sign_event(
                1,
                content="hello",
                tags=[["t", "bitos"]],
                created_at=1700000000,
            ),
        )
        self.assertEqual(NostrEvent.from_dict(event.to_dict()), event)
        with self.assertRaises(SdkError):
            NostrEvent.from_dict({"id": "only-id"})

        self.assertEqual(NostrKeypair.from_secret(secret).pubkey_hex, keys.pubkey_hex)
        self.assertEqual(
            NostrKeypair.from_hex(secret.hex()).pubkey_hex, keys.pubkey_hex
        )
        generated = NostrKeypair.generate()
        self.assertEqual(len(generated.secret_bytes), 32)
        self.assertEqual(len(generated.pubkey_bytes), 32)
        self.assertEqual(len(generated.pubkey_hex), 64)

        before = int(time.time())
        default_event = keys.sign_event(5050, content="")
        after = int(time.time())
        self.assertGreaterEqual(default_event.created_at, before)
        self.assertLessEqual(default_event.created_at, after)
        self.assertEqual(default_event.tags, [])
        self.assertEqual(default_event.content, "")

        with self.assertRaises(ValueError):
            NostrKeypair(b"\x01" * 31)
        with self.assertRaises(ValueError):
            NostrKeypair(b"\x01" * 33)
        with self.assertRaises(ValueError):
            NostrKeypair.from_hex("not-hex")
        with self.assertRaises(ValueError):
            NostrKeypair.from_hex("00" * 31)

    def test_in_memory_relay_filters_and_callback(self) -> None:
        keys = NostrKeypair(bytes([3]) * 32)
        relay = InMemoryRelay()
        e1 = keys.sign_event(
            1,
            content="a",
            tags=[["e", "req1"], ["p", "alice"]],
            created_at=100,
        )
        e2 = keys.sign_event(
            2,
            content="b",
            tags=[["e", "req2"], ["p", "bob"]],
            created_at=200,
        )
        e3 = keys.sign_event(1, content="c", tags=[], created_at=300)
        for event in (e1, e2, e3):
            relay.publish(event)
        self.assertEqual(relay.events, [e1, e2, e3])
        self.assertEqual(relay.query({"kinds": [1]}), [e1, e3])
        self.assertEqual(relay.query({"authors": [keys.pubkey_hex]}), [e1, e2, e3])
        self.assertEqual(relay.query({"authors": ["someone-else"]}), [])
        self.assertEqual(relay.query({"#e": ["req1"]}), [e1])
        self.assertEqual(relay.query({"#p": ["bob"]}), [e2])
        self.assertEqual(relay.query({"since": 200}), [e2, e3])
        self.assertEqual(relay.query({"kinds": [1], "limit": 1}), [e1])
        self.assertEqual(
            relay.query({"kinds": [1], "#e": ["req1"], "since": 100}), [e1]
        )
        self.assertEqual(relay.query({}), [e1, e2, e3])
        self.assertEqual(relay.query({"limit": 0}), [])
        self.assertEqual(relay.query({"#p": ["nobody"]}), [])

        callback_calls: List[Any] = []

        def on_publish(event: NostrEvent, r: InMemoryRelay) -> None:
            callback_calls.append((event, len(r.events)))

        relay_with_callback = InMemoryRelay(on_publish=on_publish)
        relay_with_callback.publish(e1)
        self.assertEqual(callback_calls, [(e1, 1)])
        self.assertEqual(relay_with_callback.events, [e1])

    def test_nostr_dvm_chat_complete_stream_roundtrip(self) -> None:
        provider_keys = NostrKeypair(bytes([2]) * 32)
        client_keys = NostrKeypair(bytes([3]) * 32)
        observed: List[NostrEvent] = []

        def provider_callback(event: NostrEvent, relay: InMemoryRelay) -> None:
            if event.kind != 5050:
                return
            if event.pubkey != client_keys.pubkey_hex:
                return
            observed.append(event)
            partial = provider_keys.sign_event(
                7000,
                content="nostr sdk reply",
                tags=[
                    ["status", "partial"],
                    ["e", event.id],
                    ["p", event.pubkey],
                ],
            )
            relay.publish(partial)
            result = provider_keys.sign_event(
                6050,
                content="nostr sdk reply",
                tags=[["e", event.id], ["p", event.pubkey]],
            )
            relay.publish(result)

        relay = InMemoryRelay(on_publish=provider_callback)
        client = NostrDvmClient(
            relay,
            client_keys,
            model="bitos-dvm-nano",
            target_provider=provider_keys.pubkey_hex,
            max_polls=20,
            poll_delay_ms=0,
        )

        reply = client.chat("Hello")
        self.assertIsInstance(reply, ChatReply)
        self.assertEqual(reply.text, "nostr sdk reply")
        self.assertEqual(reply.model, "bitos-dvm-nano")
        self.assertEqual(reply.prompt_tokens, 0)
        self.assertEqual(reply.completion_tokens, 0)
        self.assertEqual(reply.finish_reason, "stop")
        self.assertEqual(len(observed), 1)
        request = observed[-1]
        self.assertEqual(request.kind, 5050)
        self.assertEqual(request.content, "")
        self.assertEqual(request.pubkey, client_keys.pubkey_hex)
        self.assertEqual(
            request.tags,
            [
                ["i", "<|bos|><|user|>\nHello<|eos|><|assistant|>\n", "text"],
                ["param", "model", "bitos-dvm-nano"],
                ["param", "max_tokens", "256"],
                ["p", provider_keys.pubkey_hex],
            ],
        )
        self.assertEqual(request.sig, client_keys.sign_event_id(request.id))

        completion = client.complete("Hi", max_tokens=12)
        self.assertIsInstance(completion, CompletionReply)
        self.assertEqual(completion.text, "nostr sdk reply")
        self.assertEqual(completion.model, "bitos-dvm-nano")
        self.assertEqual(completion.prompt_tokens, 0)
        self.assertEqual(completion.completion_tokens, 0)
        self.assertEqual(completion.finish_reason, "stop")
        request2 = observed[-1]
        self.assertEqual(
            request2.tags,
            [
                ["i", "Hi", "text"],
                ["param", "model", "bitos-dvm-nano"],
                ["param", "max_tokens", "12"],
                ["p", provider_keys.pubkey_hex],
            ],
        )

        chunks: List[str] = []
        stream_reply = client.stream_chat(
            "Hello stream",
            model="override-model",
            on_chunk=chunks.append,
        )
        self.assertIsInstance(stream_reply, ChatReply)
        self.assertEqual(stream_reply.text, "nostr sdk reply")
        self.assertEqual(stream_reply.model, "override-model")
        self.assertEqual(stream_reply.finish_reason, "stop")
        self.assertEqual(stream_reply.prompt_tokens, 0)
        self.assertEqual(stream_reply.completion_tokens, 0)
        self.assertEqual(chunks, ["nostr sdk reply"])
        request3 = observed[-1]
        self.assertEqual(
            request3.tags[0],
            [
                "i",
                "<|bos|><|user|>\nHello stream<|eos|><|assistant|>\n",
                "text",
            ],
        )
        self.assertEqual(request3.tags[1], ["param", "model", "override-model"])
        self.assertEqual(request3.tags[2], ["param", "max_tokens", "256"])

    def test_nostr_dvm_accumulates_partial_feedback(self) -> None:
        provider_keys = NostrKeypair(bytes([5]) * 32)
        client_keys = NostrKeypair(bytes([6]) * 32)

        def provider_callback(event: NostrEvent, relay: InMemoryRelay) -> None:
            if event.kind != 5050:
                return
            for content in ("part1", "part2", ""):
                relay.publish(
                    provider_keys.sign_event(
                        7000,
                        content=content,
                        tags=[
                            ["status", "partial" if content else "processing"],
                            ["e", event.id],
                            ["p", event.pubkey],
                        ],
                    )
                )

        relay = InMemoryRelay(on_publish=provider_callback)
        client = NostrDvmClient(
            relay,
            client_keys,
            model="partial-model",
            max_polls=1,
            poll_delay_ms=0,
        )
        chunks: List[str] = []
        reply = client.chat("Hello", on_chunk=chunks.append)
        self.assertEqual(reply.text, "part1part2")
        self.assertEqual(reply.model, "partial-model")
        self.assertEqual(chunks, ["part1", "part2"])

    def test_nostr_dvm_timeout_and_validation(self) -> None:
        keys = NostrKeypair(bytes([7]) * 32)
        relay = InMemoryRelay()
        client = NostrDvmClient(
            relay,
            keys,
            max_polls=2,
            poll_delay_ms=0,
        )
        with self.assertRaises(SdkError) as ctx:
            client.chat("Hello")
        self.assertEqual(len(relay.events), 1)
        request_id = relay.events[0].id
        message = str(ctx.exception)
        self.assertIn("timeout", message.lower())
        self.assertIn(request_id, message)
        self.assertIsNone(ctx.exception.status)

        with self.assertRaises(SdkError):
            client.chat([])
        with self.assertRaises(SdkError):
            client.chat("")
        with self.assertRaises(SdkError):
            client.chat([{"role": "user"}])
        with self.assertRaises(SdkError):
            client.complete("")
        with self.assertRaises(SdkError):
            client.complete("   ")
        self.assertEqual(len(relay.events), 1)


class WebSocketHelperTests(unittest.TestCase):
    def test_accept_key_rfc_example(self) -> None:
        self.assertEqual(
            _ws_accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=",
        )

    def test_encode_decode_masked_and_unmasked_frames(self) -> None:
        frame = _ws_encode_frame(
            b"Hello", opcode=1, mask=b"\x37\xfa\x21\x3d"
        )
        self.assertEqual(frame, bytes.fromhex("818537fa213d7f9f4d5158"))
        decoded = _ws_decode_frame(frame)
        self.assertIsNotNone(decoded)
        assert decoded is not None
        fin, opcode, payload, consumed = decoded
        self.assertTrue(fin)
        self.assertEqual(opcode, 1)
        self.assertEqual(payload, b"Hello")
        self.assertEqual(consumed, len(frame))

        unmasked = _ws_encode_frame(b"Hi", opcode=1, masked=False)
        self.assertEqual(unmasked, b"\x81\x02Hi")
        decoded_unmasked = _ws_decode_frame(unmasked)
        assert decoded_unmasked is not None
        self.assertEqual(decoded_unmasked[:3], (True, 1, b"Hi"))

        fragmented = _ws_encode_frame(
            b"part", opcode=1, masked=False, fin=False
        )
        decoded_fragmented = _ws_decode_frame(fragmented)
        assert decoded_fragmented is not None
        self.assertEqual(decoded_fragmented[:3], (False, 1, b"part"))

        payload_200 = bytes(i % 256 for i in range(200))
        frame_200 = _ws_encode_frame(payload_200, mask=b"\x01\x02\x03\x04")
        self.assertEqual(frame_200[1], 0x80 | 126)
        decoded_200 = _ws_decode_frame(frame_200 + b"extra")
        assert decoded_200 is not None
        self.assertTrue(decoded_200[0])
        self.assertEqual(decoded_200[1], 1)
        self.assertEqual(decoded_200[2], payload_200)
        self.assertEqual(decoded_200[3], len(frame_200))

        payload_large = b"z" * 70000
        frame_large = _ws_encode_frame(
            payload_large, mask=b"\xaa\xbb\xcc\xdd"
        )
        self.assertEqual(frame_large[1], 0x80 | 127)
        decoded_large = _ws_decode_frame(frame_large)
        assert decoded_large is not None
        self.assertTrue(decoded_large[0])
        self.assertEqual(decoded_large[1], 1)
        self.assertEqual(decoded_large[2], payload_large)
        self.assertEqual(decoded_large[3], len(frame_large))

        self.assertIsNone(_ws_decode_frame(b"\x81"))
        self.assertIsNone(_ws_decode_frame(unmasked[:3]))
        self.assertIsNone(_ws_decode_frame(frame[:6]))

    def test_masked_server_frame_decodes_to_original(self) -> None:
        # _ws_decode_frame supports mask bit set from either side.
        frame = _ws_encode_frame(
            b"server-masked", opcode=1, mask=b"\x10\x20\x30\x40"
        )
        decoded = _ws_decode_frame(frame)
        assert decoded is not None
        self.assertEqual(decoded[2], b"server-masked")

    def test_invalid_relay_urls_raise_before_network(self) -> None:
        for bad_url in (
            "",
            "not a url",
            "http://example.com",
            "https://example.com",
            "ws://",
            "wss://",
        ):
            with self.assertRaises(SdkError):
                WebSocketRelay(bad_url)


class _MockWsConn:
    """Minimal server-side RFC 6455 connection for mock chat tests."""

    def __init__(self, sock: socket.socket, initial: bytes = b"") -> None:
        self.sock = sock
        self.buffer = initial

    def _recv_exact(self, count: int) -> bytes:
        while len(self.buffer) < count:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise EOFError("mock websocket peer closed")
            self.buffer += chunk
        data = self.buffer[:count]
        self.buffer = self.buffer[count:]
        return data

    def recv_frame(self) -> Any:
        first, second = self._recv_exact(2)
        fin = bool(first & 0x80)
        opcode = first & 0x0F
        masked = bool(second & 0x80)
        length = second & 0x7F
        if length == 126:
            length = struct.unpack("!H", self._recv_exact(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self._recv_exact(8))[0]
        mask = self._recv_exact(4) if masked else None
        payload = self._recv_exact(length) if length else b""
        if mask is not None:
            payload = bytes(
                byte ^ mask[index % 4] for index, byte in enumerate(payload)
            )
        return fin, opcode, payload

    def recv_json(self) -> Any:
        fragments: List[bytes] = []
        active = False
        while True:
            fin, opcode, payload = self.recv_frame()
            if opcode == 0x9:
                self.send_frame(payload, opcode=0xA)
                continue
            if opcode == 0xA:
                continue
            if opcode == 0x8:
                return None
            if opcode == 0x1:
                if fin:
                    return json.loads(payload.decode("utf-8"))
                fragments = [payload]
                active = True
                continue
            if opcode == 0x0 and active:
                fragments.append(payload)
                if fin:
                    return json.loads(b"".join(fragments).decode("utf-8"))
                continue
            raise AssertionError("unexpected opcode %d" % opcode)

    def send_frame(
        self,
        payload: bytes,
        opcode: int = 0x1,
        fin: bool = True,
    ) -> None:
        self.sock.sendall(
            _ws_encode_frame(payload, opcode=opcode, masked=False, fin=fin)
        )

    def send_json(self, obj: Any) -> None:
        self.send_frame(json.dumps(obj).encode("utf-8"), opcode=0x1)


class _MockWsChatServer:
    """Plain-socket mock `/ws/chat` server capturing handshake and frames."""

    def __init__(
        self,
        on_connect: Any = None,
        http_response: Optional[bytes] = None,
    ) -> None:
        self.on_connect = on_connect
        self.http_response = http_response
        self.requests: List[Dict[str, Any]] = []
        self.errors: List[BaseException] = []
        self._stop = threading.Event()
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)
        listener.settimeout(0.1)
        self._listener = listener
        self.port = listener.getsockname()[1]
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    @property
    def http_url(self) -> str:
        return "http://127.0.0.1:%d" % self.port

    @property
    def ws_url(self) -> str:
        return "ws://127.0.0.1:%d/ws/chat" % self.port

    def close(self) -> None:
        self._stop.set()
        try:
            self._listener.close()
        except OSError:
            pass
        self.thread.join(timeout=5)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                conn.settimeout(2.0)
                self._handle(conn)
            except BaseException as exc:
                self.errors.append(exc)
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    def _handle(self, conn: socket.socket) -> None:
        data = b""
        while b"\r\n\r\n" not in data:
            chunk = conn.recv(4096)
            if not chunk:
                raise EOFError("handshake closed")
            data += chunk
            if len(data) > 65536:
                raise AssertionError("handshake too large")
        marker = data.index(b"\r\n\r\n")
        head = data[:marker].decode("iso-8859-1")
        rest = data[marker + 4:]
        lines = head.split("\r\n")
        request_parts = lines[0].split(" ")
        if len(request_parts) < 2:
            raise AssertionError("bad request line: %r" % lines[0])
        path = request_parts[1]
        headers: Dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                name, value = line.split(":", 1)
                headers[name.strip().lower()] = value.strip()
        record: Dict[str, Any] = {
            "path": path,
            "headers": headers,
            "key": headers.get("sec-websocket-key"),
        }
        self.requests.append(record)
        if self.http_response is not None:
            conn.sendall(self.http_response)
            return
        key = record["key"]
        if not key:
            raise AssertionError("missing Sec-WebSocket-Key")
        accept = _ws_accept_key(key)
        response = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            "Sec-WebSocket-Accept: %s\r\n"
            "\r\n" % accept
        ).encode("ascii")
        conn.sendall(response)
        ws = _MockWsConn(conn, rest)
        if self.on_connect is not None:
            self.on_connect(ws, record)


class WsChatClientTests(unittest.TestCase):
    def test_url_normalization_and_validation(self) -> None:
        cases = [
            (
                "http://127.0.0.1:8080",
                "ws://127.0.0.1:8080/ws/chat",
                "ws",
                "127.0.0.1",
                8080,
                "/ws/chat",
            ),
            (
                "https://example.com/",
                "wss://example.com/ws/chat",
                "wss",
                "example.com",
                443,
                "/ws/chat",
            ),
            (
                " ws://127.0.0.1:8080/custom ",
                "ws://127.0.0.1:8080/custom",
                "ws",
                "127.0.0.1",
                8080,
                "/custom",
            ),
            (
                "wss://example.com/ws/chat",
                "wss://example.com/ws/chat",
                "wss",
                "example.com",
                443,
                "/ws/chat",
            ),
            (
                "HTTP://127.0.0.1:8080",
                "ws://127.0.0.1:8080/ws/chat",
                "ws",
                "127.0.0.1",
                8080,
                "/ws/chat",
            ),
            (
                "http://127.0.0.1:8080/base",
                "ws://127.0.0.1:8080/base",
                "ws",
                "127.0.0.1",
                8080,
                "/base",
            ),
            (
                "ws://[::1]:9000",
                "ws://[::1]:9000/ws/chat",
                "ws",
                "::1",
                9000,
                "/ws/chat",
            ),
        ]
        for raw, normalized, scheme, host, port, path in cases:
            got = _normalize_ws_chat_url(raw)
            self.assertEqual(
                got, (normalized, scheme, host, port, path)
            )

        for bad_url in (
            "",
            "   ",
            "ftp://127.0.0.1:1",
            "ws://",
            "wss://",
            "ws:///path",
            "wss:///path",
            "ws://:8080",
            "ws://127.0.0.1:0",
            "ws://127.0.0.1:abc",
            "ws://127.0.0.1:99999",
            "ws://127.0.0.1:80/path?x=1",
            "ws://127.0.0.1:80/path#frag",
            "ws://user:pass@127.0.0.1:80",
            "ws://127.0.0.1:80/a b",
            "ws://127.0.0.1:80/\r\nX: y",
            "ws://::1:80",
            "ws://[::1",
            "ws://127.0.0.1/caf\u00e9",
        ):
            with self.assertRaises(SdkError) as ctx:
                _normalize_ws_chat_url(bad_url)
            self.assertTrue(str(ctx.exception))

        with self.assertRaises(SdkError):
            WsChatClient("ws://127.0.0.1:0/ws/chat").chat("hi")

    def test_chat_stream_auth_sampling_ping_and_reply(self) -> None:
        captured: Dict[str, Any] = {}
        pongs: List[bytes] = []

        def on_connect(ws: _MockWsConn, record: Dict[str, Any]) -> None:
            request = ws.recv_json()
            captured["request"] = request
            captured["path"] = record["path"]
            captured["authorization"] = record["headers"].get("authorization")
            ws.send_json(
                {
                    "type": "delta",
                    "request_id": "someone-else",
                    "content": "ignore",
                }
            )
            ws.send_frame(b"keepalive", opcode=0x9)
            _fin, opcode, payload = ws.recv_frame()
            self.assertEqual(opcode, 0xA)
            pongs.append(payload)
            ws.send_frame(b"server-pong", opcode=0xA)
            request_id = request["request_id"]
            for delta in ("Hel", "lo"):
                ws.send_json(
                    {
                        "type": "delta",
                        "request_id": request_id,
                        "content": delta,
                    }
                )
            ws.send_json(
                {
                    "type": "done",
                    "request_id": request_id,
                    "finish_reason": "length",
                }
            )

        server = _MockWsChatServer(on_connect=on_connect)
        chunks: List[str] = []
        try:
            client = WsChatClient(
                server.http_url,
                api_key="sk-test-secret",
                model="sdk-model",
            )
            reply = client.chat_stream(
                [
                    ChatMessage("system", "be brief"),
                    {"role": "user", "content": "hi"},
                ],
                max_tokens=11,
                temperature=0.3,
                top_p=0.8,
                top_k=17,
                min_p=0.12,
                repetition_penalty=1.25,
                frequency_penalty=0.2,
                presence_penalty=0.35,
                seed=77,
                stop="END",
                on_chunk=chunks.append,
            )
        finally:
            server.close()

        self.assertEqual(server.errors, [])
        self.assertIsInstance(reply, ChatReply)
        self.assertEqual(reply.text, "Hello")
        self.assertEqual(reply.model, "sdk-model")
        self.assertEqual(reply.prompt_tokens, 0)
        self.assertEqual(reply.completion_tokens, 0)
        self.assertEqual(reply.finish_reason, "length")
        self.assertEqual(chunks, ["Hel", "lo"])
        self.assertEqual(pongs, [b"keepalive"])
        self.assertEqual(captured["path"], "/ws/chat")
        self.assertEqual(captured["authorization"], "Bearer sk-test-secret")
        body = captured["request"]
        self.assertEqual(body["type"], "chat")
        self.assertTrue(body["request_id"].startswith("sdk-ws-"))
        self.assertEqual(
            body["messages"],
            [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hi"},
            ],
        )
        self.assertEqual(body["max_tokens"], 11)
        self.assertEqual(body["temperature"], 0.3)
        self.assertEqual(body["top_p"], 0.8)
        self.assertEqual(body["top_k"], 17)
        self.assertEqual(body["min_p"], 0.12)
        self.assertEqual(body["repetition_penalty"], 1.25)
        self.assertEqual(body["frequency_penalty"], 0.2)
        self.assertEqual(body["presence_penalty"], 0.35)
        self.assertEqual(body["seed"], 77)
        self.assertEqual(body["stop"], ["END"])
        self.assertNotIn("model", body)

    def test_chat_defaults_path_preservation_and_stop_normalization(self) -> None:
        requests_seen: List[Dict[str, Any]] = []

        def on_connect(ws: _MockWsConn, record: Dict[str, Any]) -> None:
            request = ws.recv_json()
            requests_seen.append(request)
            ws.send_json(
                {
                    "type": "done",
                    "request_id": request["request_id"],
                    "finish_reason": "length",
                }
            )

        server = _MockWsChatServer(on_connect=on_connect)
        try:
            default_client = WsChatClient(server.http_url)
            reply = default_client.chat("hi", stop=[])
            custom = WsChatClient(
                "ws://127.0.0.1:%d/custom" % server.port,
                model="configured",
            )
            reply2 = custom.chat(
                [ChatMessage("user", "hey")],
                max_tokens=7,
                model="override",
                stop=["A", "B"],
            )
        finally:
            server.close()

        self.assertEqual(server.errors, [])
        self.assertEqual(reply.text, "")
        self.assertEqual(reply.model, "default")
        self.assertEqual(reply.finish_reason, "length")
        self.assertEqual(reply.prompt_tokens, 0)
        self.assertEqual(reply.completion_tokens, 0)
        self.assertEqual(reply2.model, "override")
        self.assertEqual(
            [record["path"] for record in server.requests],
            ["/ws/chat", "/custom"],
        )
        self.assertNotIn("authorization", server.requests[0]["headers"])
        first = requests_seen[0]
        self.assertEqual(first["type"], "chat")
        self.assertEqual(first["max_tokens"], 256)
        self.assertEqual(
            first["messages"], [{"role": "user", "content": "hi"}]
        )
        for key in (
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "frequency_penalty",
            "presence_penalty",
            "seed",
            "stop",
            "model",
        ):
            self.assertNotIn(key, first)
        second = requests_seen[1]
        self.assertEqual(second["max_tokens"], 7)
        self.assertEqual(second["stop"], ["A", "B"])

    def test_server_errors_aborted_malformed_and_closed(self) -> None:
        def error_with_id(ws: _MockWsConn, _record: Dict[str, Any]) -> None:
            request = ws.recv_json()
            ws.send_json(
                {
                    "type": "error",
                    "request_id": request["request_id"],
                    "message": "bad request: invalid sampling",
                }
            )

        server = _MockWsChatServer(on_connect=error_with_id)
        try:
            with self.assertRaises(SdkError) as ctx:
                WsChatClient(server.ws_url).chat("hi")
        finally:
            server.close()
        self.assertIn("bad request: invalid sampling", str(ctx.exception))

        def error_without_id(ws: _MockWsConn, _record: Dict[str, Any]) -> None:
            ws.recv_json()
            ws.send_json({"type": "error", "message": "no id error"})

        server = _MockWsChatServer(on_connect=error_without_id)
        try:
            with self.assertRaises(SdkError) as ctx:
                WsChatClient(server.ws_url).chat("hi")
        finally:
            server.close()
        self.assertIn("no id error", str(ctx.exception))

        def mismatched_error(ws: _MockWsConn, _record: Dict[str, Any]) -> None:
            request = ws.recv_json()
            ws.send_json(
                {
                    "type": "error",
                    "request_id": "other",
                    "message": "ignore me",
                }
            )
            ws.send_json(
                {
                    "type": "delta",
                    "request_id": "other",
                    "content": "bad",
                }
            )
            ws.send_json(
                {
                    "type": "delta",
                    "request_id": request["request_id"],
                    "content": "ok",
                }
            )
            ws.send_json(
                {
                    "type": "done",
                    "request_id": request["request_id"],
                }
            )

        server = _MockWsChatServer(on_connect=mismatched_error)
        try:
            reply = WsChatClient(server.ws_url).chat("hi")
        finally:
            server.close()
        self.assertEqual(reply.text, "ok")
        self.assertEqual(reply.finish_reason, "stop")

        def aborted(ws: _MockWsConn, _record: Dict[str, Any]) -> None:
            request = ws.recv_json()
            ws.send_json(
                {
                    "type": "aborted",
                    "request_id": request["request_id"],
                }
            )

        server = _MockWsChatServer(on_connect=aborted)
        try:
            with self.assertRaises(SdkError) as ctx:
                WsChatClient(server.ws_url).chat("hi")
        finally:
            server.close()
        self.assertIn("generation aborted", str(ctx.exception))

        def malformed(ws: _MockWsConn, _record: Dict[str, Any]) -> None:
            ws.recv_json()
            ws.send_frame(b"not-json", opcode=0x1)

        server = _MockWsChatServer(on_connect=malformed)
        try:
            with self.assertRaises(SdkError) as ctx:
                WsChatClient(server.ws_url).chat("hi")
        finally:
            server.close()
        self.assertIn("invalid JSON", str(ctx.exception))

        def closed(ws: _MockWsConn, _record: Dict[str, Any]) -> None:
            ws.recv_json()
            ws.send_frame(b"", opcode=0x8)

        server = _MockWsChatServer(on_connect=closed)
        try:
            with self.assertRaises(SdkError) as ctx:
                WsChatClient(server.ws_url).chat("hi")
        finally:
            server.close()
        self.assertIn("websocket connection closed", str(ctx.exception))

        def drop_tcp(ws: _MockWsConn, _record: Dict[str, Any]) -> None:
            ws.recv_json()

        server = _MockWsChatServer(on_connect=drop_tcp)
        try:
            with self.assertRaises(SdkError) as ctx:
                WsChatClient(server.ws_url).chat("hi")
        finally:
            server.close()
        self.assertIn("websocket connection closed", str(ctx.exception))

    def test_fragmented_text_frame_and_ping_during_fragment(self) -> None:
        pongs: List[Any] = []

        def on_connect(ws: _MockWsConn, _record: Dict[str, Any]) -> None:
            request = ws.recv_json()
            request_id = request["request_id"]
            payload = json.dumps(
                {
                    "type": "delta",
                    "request_id": request_id,
                    "content": "frag",
                }
            ).encode("utf-8")
            midpoint = len(payload) // 2
            ws.send_frame(payload[:midpoint], opcode=0x1, fin=False)
            ws.send_frame(b"mid-ping", opcode=0x9)
            _fin, opcode, pong_payload = ws.recv_frame()
            pongs.append((opcode, pong_payload))
            ws.send_frame(payload[midpoint:], opcode=0x0, fin=True)
            ws.send_json(
                {
                    "type": "done",
                    "request_id": request_id,
                    "finish_reason": "stop",
                }
            )

        server = _MockWsChatServer(on_connect=on_connect)
        try:
            reply = WsChatClient(server.ws_url).chat("hi")
        finally:
            server.close()
        self.assertEqual(server.errors, [])
        self.assertEqual(reply.text, "frag")
        self.assertEqual(pongs, [(0xA, b"mid-ping")])

    def test_callback_exception_sends_abort_and_propagates(self) -> None:
        captured: Dict[str, Any] = {}

        def on_connect(ws: _MockWsConn, _record: Dict[str, Any]) -> None:
            request = ws.recv_json()
            captured["request_id"] = request["request_id"]
            ws.send_json(
                {
                    "type": "delta",
                    "request_id": request["request_id"],
                    "content": "first",
                }
            )
            frames: List[Dict[str, Any]] = []
            while True:
                try:
                    frame = ws.recv_json()
                except (EOFError, OSError, socket.timeout):
                    break
                if frame is None:
                    break
                frames.append(frame)
                if frame.get("type") == "abort":
                    break
            captured["frames"] = frames

        def reject(chunk: str) -> None:
            raise ValueError("callback rejected: %s" % chunk)

        server = _MockWsChatServer(on_connect=on_connect)
        try:
            with self.assertRaises(ValueError) as ctx:
                WsChatClient(server.ws_url).chat_stream(
                    "hi", on_chunk=reject
                )
        finally:
            server.close()
        self.assertIn("callback rejected: first", str(ctx.exception))
        self.assertEqual(server.errors, [])
        frames = captured.get("frames", [])
        self.assertTrue(
            any(
                frame.get("type") == "abort"
                and frame.get("request_id") == captured.get("request_id")
                for frame in frames
            ),
            "expected abort frame, got %r" % (frames,),
        )

    def test_handshake_error_connection_refused_and_input_validation(
        self,
    ) -> None:
        secret = "sk-super-secret-key"
        body = b'{"error":{"message":"invalid api key"}}'
        response = (
            b"HTTP/1.1 401 Unauthorized\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: "
            + str(len(body)).encode("ascii")
            + b"\r\n"
            b"Connection: close\r\n\r\n"
            + body
        )
        server = _MockWsChatServer(http_response=response)
        try:
            with self.assertRaises(SdkError) as ctx:
                WsChatClient(server.http_url, api_key=secret).chat("hi")
        finally:
            server.close()
        err = ctx.exception
        self.assertEqual(err.status, 401)
        self.assertIn("401", str(err))
        self.assertIn("invalid api key", str(err))
        self.assertNotIn(secret, str(err))
        self.assertEqual(server.requests[0]["path"], "/ws/chat")
        self.assertEqual(
            server.requests[0]["headers"].get("authorization"),
            "Bearer %s" % secret,
        )

        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        free_port = listener.getsockname()[1]
        listener.close()
        with self.assertRaises(SdkError) as refused_ctx:
            WsChatClient(
                "ws://127.0.0.1:%d/ws/chat" % free_port, timeout=1.0
            ).chat("hi")
        self.assertIn("connect", str(refused_ctx.exception).lower())

        bad_key = "bad\nsecret-key"
        with self.assertRaises(SdkError) as key_ctx:
            WsChatClient(
                "ws://127.0.0.1:%d/ws/chat" % free_port,
                api_key=bad_key,
            ).chat("hi")
        self.assertNotIn(bad_key, str(key_ctx.exception))
        self.assertNotIn("secret-key", str(key_ctx.exception))

        with self.assertRaises(SdkError):
            WsChatClient("ws://127.0.0.1:%d/ws/chat" % free_port).chat([])
        with self.assertRaises(SdkError):
            WsChatClient("ws://127.0.0.1:%d/ws/chat" % free_port).chat("")

    def test_read_timeout_maps_to_sdk_error(self) -> None:
        def hang(ws: _MockWsConn, _record: Dict[str, Any]) -> None:
            ws.recv_json()
            time.sleep(0.4)

        server = _MockWsChatServer(on_connect=hang)
        try:
            with self.assertRaises(SdkError) as ctx:
                WsChatClient(server.ws_url, timeout=0.1).chat("hi")
        finally:
            server.close()
        self.assertIn("timed out", str(ctx.exception).lower())


class RenderPromptTests(unittest.TestCase):
    def test_render_prompt_format(self) -> None:
        self.assertEqual(
            render_prompt([ChatMessage("user", "Hello")]),
            "<|bos|><|user|>\nHello<|eos|><|assistant|>\n",
        )
        self.assertEqual(
            render_prompt(
                [
                    ChatMessage("system", "Be nice"),
                    ChatMessage("user", "Hi"),
                ]
            ),
            "<|bos|><|system|>\nBe nice<|eos|><|user|>\nHi<|eos|><|assistant|>\n",
        )
        with self.assertRaises(SdkError):
            render_prompt([])


if __name__ == "__main__":
    unittest.main()
