"""Unit tests for the stdlib-only BitOS Python SDK (T-11.4)."""

import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

from bitos_ai import (
    BitosClient,
    ChatMessage,
    ChatReply,
    CompletionReply,
    InMemoryRelay,
    NostrDvmClient,
    NostrEvent,
    NostrKeypair,
    SdkError,
    ServerHealth,
    WebSocketRelay,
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
