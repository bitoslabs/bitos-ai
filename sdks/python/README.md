# BitOS Intelligence Python SDK (T-11.4)

Thin, stdlib-only Python 3.9+ client for:

- `bitos-ai-api` HTTP/SSE inference and compute marketplace (`BitosClient`)
- Nostr NIP-90 DVM inference (`NostrDvmClient`)
- Minimal RFC 6455 relay transport (`WebSocketRelay`) and `InMemoryRelay`

No third-party packages are required.

## Installation / import

Copy `bitos_ai.py` next to your script, or add this directory to `PYTHONPATH`.

## HTTP chat and completion

```python
from bitos_ai import BitosClient

client = BitosClient("http://127.0.0.1:8080", api_key="optional-key")
reply = client.chat("Say hello in one sentence", max_tokens=64)
print(reply.text, reply.finish_reason)
completion = client.complete("Once upon a time", max_tokens=32)
print(completion.text)
```

Messages may also be a list of `ChatMessage` or `{"role": ..., "content": ...}` dicts.

`chat`, `complete`, and `stream_chat` accept these keyword-only sampling options (mapped to the API's snake_case JSON fields and omitted from the request body when `None`):

- `max_tokens` (default `256`)
- `temperature`, `top_p`, `seed`, `stop`
- `top_k` (`0` disables top-k filtering server-side)
- `min_p` (range `[0, 1)`)
- `repetition_penalty` (must be `> 0`)
- `frequency_penalty`, `presence_penalty`
- `model`

```python
from bitos_ai import BitosClient, ChatMessage

client = BitosClient(model="bitos-nano")
reply = client.chat(
    [ChatMessage("system", "Be concise"), ChatMessage("user", "Hello")],
    temperature=0.2,
    top_k=40,
    min_p=0.05,
    repetition_penalty=1.1,
    frequency_penalty=0.2,
    presence_penalty=0.3,
    seed=42,
)
```

## Streaming

```python
from bitos_ai import BitosClient

client = BitosClient("http://127.0.0.1:8080")
reply = client.stream_chat(
    "Write a haiku",
    on_chunk=lambda chunk: print(chunk, end="", flush=True),
)
print("\nfinish:", reply.finish_reason)
```

## WebSocket chat (`/ws/chat`)

```python
from bitos_ai import WsChatClient

client = WsChatClient("http://127.0.0.1:8080", api_key="optional-key")
reply = client.chat_stream(
    "Write a haiku",
    max_tokens=128,
    temperature=0.7,
    top_k=40,
    min_p=0.05,
    on_chunk=lambda chunk: print(chunk, end="", flush=True),
)
print("\nfinish:", reply.finish_reason)
```

`WsChatClient(url, api_key=None, model=None, timeout=60.0)` accepts a
`ws://`/`wss://` endpoint, or an `http://`/`https://` base URL converted to
`ws`/`wss` with `/ws/chat` appended when the path is empty or `/`. Explicit
paths are preserved. Query strings, fragments, userinfo, and whitespace or
control characters are rejected with `SdkError`.

`chat_stream` accepts the same keyword-only sampling options as
`BitosClient.chat` (defaults `max_tokens=256`; optional fields omitted when
`None`), plus `stop` (string or list of strings) and `on_chunk`. Each call opens
a fresh WebSocket connection; `api_key` is sent as `Authorization: Bearer ...`
on upgrade and is never included in error messages. `chat(messages, **kwargs)`
is a convenience wrapper around `chat_stream`. Server `delta` frames are
forwarded to `on_chunk`, and the reply resolves on `done` with zero token
counts and `finish_reason` from the server. Callback exceptions send a
best-effort `abort` frame, close the socket, and propagate.

## Models and health

```python
from bitos_ai import BitosClient

client = BitosClient("http://127.0.0.1:8080")
print(client.health())
print(client.models())
```

## Compute marketplace

```python
from bitos_ai import BitosClient

client = BitosClient("http://127.0.0.1:8080", api_key="optional-key")

client.marketplace_register_worker(
    {
        "worker_id": "worker-1",
        "models": ["bitos-nano"],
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
)
print(client.marketplace_workers())

client.marketplace_deposit(
    {"owner_id": "requester", "rail": "Lightning", "amount_msats": 10000}
)
receipt = client.marketplace_submit_job(
    {
        "job_id": "job-1",
        "requester_id": "requester",
        "requirements": {
            "model": "bitos-nano",
            "quantization": "q8",
            "min_vram_mb": 4096,
        },
        "tokens": {"input_tokens": 1000, "max_output_tokens": 1000},
        "max_budget_msats": 1000,
        "payment_rail": "Lightning",
        "created_at_ms": 500,
    },
    now_ms=1000,  # optional
)
print(receipt["assignment"], receipt["escrow"])

client.marketplace_complete_job(
    "job-1",
    {
        "actual_cost_msats": 200,
        "actual_latency_ms": 150.0,
        "settlement_ref": "zap-receipt-1",
    },
)
print(client.marketplace_jobs())
client.marketplace_deregister_worker("worker-1")
```

The other helpers are `marketplace_fail_job`, `marketplace_cancel_job`, and
`marketplace_tick`. Request and response values are plain Python dicts matching
the API's snake_case JSON fields, and `now_ms` is omitted when `None`. Worker
and job path ids are percent-encoded with `urllib.parse.quote(..., safe="")`,
and empty ids raise `SdkError` before any request is sent. API errors surface
as `SdkError` with `.status` set.

## Nostr NIP-90 DVM

```python
from bitos_ai import NostrDvmClient, NostrKeypair, WebSocketRelay

relay = WebSocketRelay("wss://relay.example")
client = NostrDvmClient(
    relay,
    NostrKeypair.generate(),
    model="bitos-dvm-nano",
    target_provider="<provider-pubkey-hex>",
)
reply = client.chat("Hello over Nostr", max_tokens=128)
print(reply.text)
relay.close()
```

For deterministic local tests, use `InMemoryRelay(on_publish=provider_callback)`.

```python
from bitos_ai import InMemoryRelay, NostrDvmClient, NostrKeypair

provider = NostrKeypair.generate()
def on_publish(event, relay):
    if event.kind == 5050:
        relay.publish(provider.sign_event(6050, "reply", [["e", event.id], ["p", event.pubkey]]))
relay = InMemoryRelay(on_publish=on_publish)
client = NostrDvmClient(relay, NostrKeypair.generate(), model="bitos-dvm-nano", max_polls=10)
print(client.chat("Hello").text)
```

## Tests

```bash
cd sdks/python
python3 -m unittest discover -s . -p 'test_*.py' -v
```
