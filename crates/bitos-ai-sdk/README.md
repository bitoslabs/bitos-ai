# BitOS Intelligence SDK (`bitos-ai-sdk`) — T-11.4

Ergonomic Rust SDK for invoking **local**, **HTTP server (`bitos-ai-api`)**, and
**Nostr NIP-90 DVM** AI inference in a few lines of code.

## Local inference

```rust
use bitos_ai_sdk::Client;

fn main() -> bitos_ai_sdk::SdkResult<()> {
    let mut client = Client::local_demo()?;
    let reply = client.chat("Hello BitOS", 64)?;
    println!("{}", reply.text);
    Ok(())
}
```

Use your own model/tokenizer with `Client::local(model, tokenizer)` or
`Client::local_named("my-model", model, tokenizer)`.

## HTTP server (`bitos-ai serve`)

```rust
use bitos_ai_sdk::Client;

fn main() -> bitos_ai_sdk::SdkResult<()> {
    let mut client = Client::server_with_key("http://127.0.0.1:8080", "secret-key");
    let reply = client.chat("Hello from an external app", 128)?;
    println!("{}", reply.text);
    Ok(())
}
```

Streaming SSE:

```rust
let reply = client.stream_chat(
    &[bitos_ai_sdk::ChatMessage::user("Stream me")],
    &bitos_ai_sdk::SamplingConfig { max_new_tokens: 128, ..Default::default() },
    &mut |delta| { print!("{delta}"); Ok(()) },
)?;
```

## Nostr NIP-90 DVM

```rust
use bitos_ai_sdk::{Client, InMemoryRelayBus, NostrKeypair, RelayPool};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let keys = NostrKeypair::generate_seeded(7);
    let pool = RelayPool::new(vec!["wss://relay.bitos.local".into()], InMemoryRelayBus::new())?;
    let mut client = Client::nostr(pool, keys, "bitos-dvm-nano", None);
    let reply = client.chat("Hello Nostr", 64)?;
    println!("{}", reply.text);
    Ok(())
}
```

## Methods

- `Client::chat(prompt, max_tokens)` — ergonomic single-turn chat.
- `Client::chat_messages(messages, &SamplingConfig)` — multi-turn chat.
- `Client::complete(prompt, &SamplingConfig)` — raw completion.
- `Client::stream_chat(messages, &SamplingConfig, on_chunk)` — streaming chat.
- `Client::models()` — list backend models.
- `Client::model_id()` — active model identifier.

Thin JavaScript/TypeScript and Python clients live in `sdks/typescript/` and
`sdks/python/` for HTTP server and Nostr NIP-90 access.
