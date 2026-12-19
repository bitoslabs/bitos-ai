# BitOS Intelligence Python SDK (T-11.4)

Thin, stdlib-only Python 3.9+ client for:

- `bitos-ai-api` HTTP/SSE inference (`BitosClient`)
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

```python
from bitos_ai import BitosClient, ChatMessage

client = BitosClient(model="bitos-nano")
reply = client.chat(
    [ChatMessage("system", "Be concise"), ChatMessage("user", "Hello")],
    temperature=0.2,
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

## Models and health

```python
from bitos_ai import BitosClient

client = BitosClient("http://127.0.0.1:8080")
print(client.health())
print(client.models())
```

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
