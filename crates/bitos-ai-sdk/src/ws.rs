//! Blocking WebSocket chat client for the `bitos-ai-api` `/ws/chat` endpoint.
//!
//! Uses `tungstenite`'s blocking client with optional `rustls` TLS for `ws://`
//! and `wss://` endpoints. Each request opens one WebSocket connection, sends
//! one tagged `chat` frame, forwards server `delta` frames to a callback, and
//! returns the final [`ChatReply`] when the server emits `done`.
//!
//! # Example
//! ```no_run
//! # use bitos_ai_sdk::{ChatMessage, SamplingConfig, WsChatClient};
//! let client = WsChatClient::new("http://127.0.0.1:8080")
//!     .with_api_key("secret-key")
//!     .with_model("bitos-nano-local");
//! let reply = client.chat_stream(
//!     &[ChatMessage::user("Hello over WebSocket")],
//!     &SamplingConfig::default(),
//!     &mut |delta| {
//!         print!("{delta}");
//!         Ok(())
//!     },
//! )?;
//! println!("\n{}", reply.text);
//! # Ok::<(), bitos_ai_sdk::SdkError>(())
//! ```

use std::net::TcpStream;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use serde_json::{Map, Value, json};
use tungstenite::client::IntoClientRequest;
use tungstenite::http::header::AUTHORIZATION;
use tungstenite::http::{HeaderValue, Uri};
use tungstenite::stream::MaybeTlsStream;
use tungstenite::{Message, WebSocket, connect};

use crate::error::{SdkError, SdkResult};
use crate::types::{ChatMessage, ChatReply, ChatRole, SamplingConfig};

/// Default per-socket read/write timeout in milliseconds.
const DEFAULT_READ_TIMEOUT_MS: u64 = 60_000;
/// Model label reported when the caller did not configure one.
const DEFAULT_MODEL: &str = "default";

/// Monotonic counter used to generate unique request IDs.
static NEXT_REQUEST_ID: AtomicU64 = AtomicU64::new(1);

/// Blocking WebSocket chat client for `bitos-ai-api` `GET /ws/chat`.
#[derive(Debug, Clone)]
pub struct WsChatClient {
    url: String,
    api_key: Option<String>,
    model: Option<String>,
    read_timeout_ms: u64,
}

impl WsChatClient {
    /// Create a client for a WebSocket endpoint or an HTTP(S) API base URL.
    ///
    /// Accepted URL forms:
    /// - `ws://host[:port]/ws/chat` or `wss://host[:port]/ws/chat` (path is preserved)
    /// - `http://host[:port]` and `https://host[:port]` (normalized to `ws://` / `wss://`,
    ///   with `/ws/chat` appended when the path is empty or `/`)
    ///
    /// Leading and trailing whitespace is trimmed. The URL is validated when a
    /// request is made.
    #[must_use]
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into().trim().to_owned(),
            api_key: None,
            model: None,
            read_timeout_ms: DEFAULT_READ_TIMEOUT_MS,
        }
    }

    /// Attach a Bearer API key sent as `Authorization: Bearer <key>` on upgrade.
    #[must_use]
    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Set the model label reported in [`ChatReply::model`].
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Set the per-socket read/write timeout in milliseconds (`0` disables timeouts).
    #[must_use]
    pub const fn with_read_timeout_ms(mut self, ms: u64) -> Self {
        self.read_timeout_ms = ms;
        self
    }

    /// Send a chat request over WebSocket, invoking `on_delta` for each text
    /// delta, and return the final reply once the server emits `done`.
    ///
    /// # Errors
    /// Returns [`SdkError::InvalidInput`] for invalid URLs, empty messages, or
    /// invalid API keys, [`SdkError::WebSocket`] for connection, read, or write
    /// failures, and [`SdkError::Protocol`] for malformed or error frames.
    pub fn chat_stream(
        &self,
        messages: &[ChatMessage],
        config: &SamplingConfig,
        on_delta: &mut dyn FnMut(&str) -> SdkResult<()>,
    ) -> SdkResult<ChatReply> {
        if messages.is_empty() {
            return Err(SdkError::InvalidInput(
                "messages must not be empty".to_owned(),
            ));
        }
        let url = normalize_ws_url(&self.url)?;
        let uri: Uri = url
            .parse()
            .map_err(|_| SdkError::InvalidInput(format!("invalid WebSocket URL: {url}")))?;
        let request_id = next_request_id();
        let request_json = build_chat_request(&request_id, messages, config)?;

        let mut request = uri
            .into_client_request()
            .map_err(|err| SdkError::InvalidInput(format!("invalid WebSocket URL: {err}")))?;
        if let Some(key) = self.api_key.as_deref().filter(|key| !key.is_empty()) {
            if key
                .bytes()
                .any(|byte| byte == b'\r' || byte == b'\n' || byte == 0)
            {
                return Err(SdkError::InvalidInput(
                    "API key must not contain control characters".to_owned(),
                ));
            }
            let value = HeaderValue::from_str(&format!("Bearer {key}")).map_err(|_| {
                SdkError::InvalidInput(
                    "API key contains characters not allowed in an HTTP header".to_owned(),
                )
            })?;
            request.headers_mut().insert(AUTHORIZATION, value);
        }

        let (mut socket, _response) = connect(request).map_err(|err| {
            SdkError::WebSocket(format!("failed to connect to WebSocket endpoint: {err}"))
        })?;
        configure_timeouts(&mut socket, self.read_timeout_ms);

        socket
            .send(Message::text(request_json))
            .map_err(|err| SdkError::WebSocket(format!("failed to send chat request: {err}")))?;

        read_chat_response(
            &mut socket,
            &request_id,
            self.model.as_deref(),
            self.read_timeout_ms,
            on_delta,
        )
    }

    /// Execute a one-shot chat request with default sampling and `max_tokens`.
    pub fn chat_messages(
        &self,
        messages: &[ChatMessage],
        max_tokens: usize,
    ) -> SdkResult<ChatReply> {
        let config = SamplingConfig {
            max_new_tokens: max_tokens,
            ..SamplingConfig::default()
        };
        self.chat_stream(messages, &config, &mut |_| Ok(()))
    }
}

/// Server-to-client frame emitted by `/ws/chat`.
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ServerFrame {
    Delta {
        request_id: String,
        content: String,
    },
    Done {
        request_id: String,
        finish_reason: String,
    },
    Aborted,
    Error {
        message: String,
    },
    Pong,
}

/// Read server frames until `done`, forwarding deltas to `on_delta`.
fn read_chat_response(
    socket: &mut WebSocket<MaybeTlsStream<TcpStream>>,
    request_id: &str,
    model: Option<&str>,
    timeout_ms: u64,
    on_delta: &mut dyn FnMut(&str) -> SdkResult<()>,
) -> SdkResult<ChatReply> {
    let mut text = String::new();
    loop {
        let message = socket
            .read()
            .map_err(|err| map_read_error(&err, timeout_ms))?;
        match message {
            Message::Text(frame) => {
                let server_frame: ServerFrame =
                    serde_json::from_str(frame.as_str()).map_err(|err| {
                        SdkError::Protocol(format!("invalid WebSocket server frame: {err}"))
                    })?;
                match server_frame {
                    ServerFrame::Delta {
                        request_id: id,
                        content,
                    } if id == request_id => {
                        if !content.is_empty() {
                            if let Err(err) = on_delta(&content) {
                                close_quietly(socket);
                                return Err(err);
                            }
                            text.push_str(&content);
                        }
                    }
                    ServerFrame::Done {
                        request_id: id,
                        finish_reason,
                    } if id == request_id => {
                        close_quietly(socket);
                        return Ok(build_reply(text, model, finish_reason));
                    }
                    ServerFrame::Aborted => {
                        close_quietly(socket);
                        return Err(SdkError::Protocol("generation aborted".to_owned()));
                    }
                    ServerFrame::Error { message } => {
                        close_quietly(socket);
                        return Err(SdkError::Protocol(format!(
                            "WebSocket server error: {message}"
                        )));
                    }
                    ServerFrame::Pong | ServerFrame::Delta { .. } | ServerFrame::Done { .. } => {}
                }
            }
            Message::Ping(_) => {
                socket.flush().map_err(|err| {
                    SdkError::WebSocket(format!("failed to flush WebSocket: {err}"))
                })?;
            }
            Message::Close(_) => {
                return Err(SdkError::WebSocket(
                    "server closed WebSocket connection before chat completed".to_owned(),
                ));
            }
            Message::Pong(_) | Message::Binary(_) | Message::Frame(_) => {}
        }
    }
}

/// Build the JSON `chat` frame sent to `/ws/chat`.
fn build_chat_request(
    request_id: &str,
    messages: &[ChatMessage],
    config: &SamplingConfig,
) -> SdkResult<String> {
    let message_values: Vec<Value> = messages
        .iter()
        .map(|message| {
            json!({
                "role": role_str(message.role),
                "content": message.content,
            })
        })
        .collect();
    let mut payload = Map::new();
    payload.insert("type".to_owned(), Value::String("chat".to_owned()));
    payload.insert(
        "request_id".to_owned(),
        Value::String(request_id.to_owned()),
    );
    payload.insert("messages".to_owned(), Value::Array(message_values));
    payload.insert("temperature".to_owned(), json!(config.temperature));
    payload.insert("top_p".to_owned(), json!(config.top_p));
    payload.insert("max_tokens".to_owned(), json!(config.max_new_tokens));
    payload.insert("top_k".to_owned(), json!(config.top_k));
    payload.insert("min_p".to_owned(), json!(config.min_p));
    payload.insert(
        "repetition_penalty".to_owned(),
        json!(config.repetition_penalty),
    );
    payload.insert(
        "frequency_penalty".to_owned(),
        json!(config.frequency_penalty),
    );
    payload.insert(
        "presence_penalty".to_owned(),
        json!(config.presence_penalty),
    );
    payload.insert("seed".to_owned(), json!(config.seed));
    if !config.stop_sequences.is_empty() {
        payload.insert("stop".to_owned(), json!(config.stop_sequences));
    }
    Ok(serde_json::to_string(&Value::Object(payload))?)
}

/// Map a [`ChatRole`] to its wire name.
const fn role_str(role: ChatRole) -> &'static str {
    match role {
        ChatRole::System => "system",
        ChatRole::User => "user",
        ChatRole::Assistant => "assistant",
        ChatRole::Tool => "tool",
    }
}

/// Build the final reply with the configured or default model label.
fn build_reply(text: String, model: Option<&str>, finish_reason: String) -> ChatReply {
    let model = model
        .filter(|model| !model.is_empty())
        .unwrap_or(DEFAULT_MODEL)
        .to_owned();
    ChatReply {
        text,
        model,
        prompt_tokens: 0,
        completion_tokens: 0,
        finish_reason,
    }
}

/// Generate a unique request ID without external randomness.
fn next_request_id() -> String {
    let sequence = NEXT_REQUEST_ID.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    format!("sdk-ws-{nanos}-{sequence}")
}

/// Normalize an HTTP(S) base or WebSocket endpoint into a validated `ws://`/`wss://` URL.
fn normalize_ws_url(raw: &str) -> SdkResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SdkError::InvalidInput(
            "WebSocket URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(SdkError::InvalidInput(
            "WebSocket URL contains whitespace or control characters".to_owned(),
        ));
    }
    let lower = trimmed.to_ascii_lowercase();
    let (scheme, prefix_len) = if lower.starts_with("wss://") {
        ("wss", "wss://".len())
    } else if lower.starts_with("ws://") {
        ("ws", "ws://".len())
    } else if lower.starts_with("https://") {
        ("wss", "https://".len())
    } else if lower.starts_with("http://") {
        ("ws", "http://".len())
    } else {
        return Err(SdkError::InvalidInput(
            "WebSocket URL must start with ws://, wss://, http://, or https://".to_owned(),
        ));
    };

    let rest = &trimmed[prefix_len..];
    if rest.contains('?') || rest.contains('#') {
        return Err(SdkError::InvalidInput(
            "WebSocket URL must not contain a query string or fragment".to_owned(),
        ));
    }
    let (authority, path) = match rest.find('/') {
        Some(index) => (&rest[..index], &rest[index..]),
        None => (rest, ""),
    };
    validate_authority(authority)?;
    let path = if path.is_empty() || path == "/" {
        "/ws/chat"
    } else {
        path
    };
    let normalized = format!("{scheme}://{authority}{path}");
    let uri: Uri = normalized
        .parse()
        .map_err(|_| SdkError::InvalidInput(format!("invalid WebSocket URL: {trimmed}")))?;
    if uri.host().is_none_or(str::is_empty) {
        return Err(SdkError::InvalidInput(
            "WebSocket URL is missing a host".to_owned(),
        ));
    }
    Ok(normalized)
}

/// Validate a URL authority (`host[:port]` or bracketed IPv6).
fn validate_authority(authority: &str) -> SdkResult<()> {
    if authority.is_empty() {
        return Err(SdkError::InvalidInput(
            "WebSocket URL is missing a host".to_owned(),
        ));
    }
    if authority.contains('@') {
        return Err(SdkError::InvalidInput(
            "WebSocket URL must not contain userinfo ('@')".to_owned(),
        ));
    }
    if let Some(after_open) = authority.strip_prefix('[') {
        let close = after_open.find(']').ok_or_else(|| {
            SdkError::InvalidInput("unterminated IPv6 host in WebSocket URL".to_owned())
        })?;
        let host = &after_open[..close];
        if host.is_empty() {
            return Err(SdkError::InvalidInput(
                "WebSocket URL is missing a host".to_owned(),
            ));
        }
        let tail = &after_open[close + 1..];
        if !tail.is_empty() {
            let port = tail.strip_prefix(':').ok_or_else(|| {
                SdkError::InvalidInput("invalid IPv6 authority in WebSocket URL".to_owned())
            })?;
            validate_port(port)?;
        }
        return Ok(());
    }
    if authority.contains('[') || authority.contains(']') {
        return Err(SdkError::InvalidInput(
            "invalid host in WebSocket URL".to_owned(),
        ));
    }
    if let Some((host, port)) = authority.rsplit_once(':') {
        if host.is_empty() {
            return Err(SdkError::InvalidInput(
                "WebSocket URL is missing a host".to_owned(),
            ));
        }
        if host.contains(':') {
            return Err(SdkError::InvalidInput(
                "IPv6 hosts in WebSocket URLs must be bracketed".to_owned(),
            ));
        }
        validate_port(port)?;
    }
    Ok(())
}

/// Validate an explicit URL port.
fn validate_port(raw: &str) -> SdkResult<()> {
    if raw.is_empty() || !raw.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(SdkError::InvalidInput(
            "invalid port in WebSocket URL".to_owned(),
        ));
    }
    let port: u16 = raw
        .parse()
        .map_err(|_| SdkError::InvalidInput("invalid port in WebSocket URL".to_owned()))?;
    if port == 0 {
        return Err(SdkError::InvalidInput(
            "port in WebSocket URL must be non-zero".to_owned(),
        ));
    }
    Ok(())
}

/// Apply read/write timeouts to the underlying socket when available.
fn configure_timeouts(socket: &mut WebSocket<MaybeTlsStream<TcpStream>>, timeout_ms: u64) {
    let timeout = (timeout_ms > 0).then(|| Duration::from_millis(timeout_ms));
    match socket.get_mut() {
        MaybeTlsStream::Plain(stream) => {
            let _ = stream.set_read_timeout(timeout);
            let _ = stream.set_write_timeout(timeout);
        }
        MaybeTlsStream::Rustls(stream) => {
            let _ = stream.sock.set_read_timeout(timeout);
            let _ = stream.sock.set_write_timeout(timeout);
        }
        _ => {}
    }
}

/// Map a WebSocket read error into an [`SdkError::WebSocket`].
fn map_read_error(error: &tungstenite::Error, timeout_ms: u64) -> SdkError {
    match error {
        tungstenite::Error::Io(io_err)
            if matches!(
                io_err.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
            ) =>
        {
            SdkError::WebSocket(format!(
                "timed out reading WebSocket frame after {timeout_ms} ms"
            ))
        }
        _ => SdkError::WebSocket(format!("WebSocket read failed: {error}")),
    }
}

/// Best-effort close handshake helper for terminal paths.
fn close_quietly(socket: &mut WebSocket<MaybeTlsStream<TcpStream>>) {
    let _ = socket.close(None);
    let _ = socket.flush();
}

#[cfg(test)]
mod tests {
    use std::io::ErrorKind;
    use std::net::TcpListener;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    use serde_json::Value;

    use super::*;

    #[derive(Debug, Default)]
    struct CapturedRequest {
        path: String,
        authorization: Option<String>,
        body: Option<Value>,
    }

    enum ReplyScript {
        DeltasThenDone {
            deltas: Vec<&'static str>,
            finish_reason: &'static str,
        },
        Error {
            message: &'static str,
        },
        Aborted,
        CloseAfterRequest,
        InvalidJson,
        Hang,
    }

    struct MockWsServer {
        port: u16,
        stop: Arc<AtomicBool>,
        captured: Arc<Mutex<CapturedRequest>>,
        handle: Option<JoinHandle<()>>,
    }

    impl MockWsServer {
        fn start(script: ReplyScript) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let port = listener.local_addr().unwrap().port();
            let stop = Arc::new(AtomicBool::new(false));
            let thread_stop = Arc::clone(&stop);
            let captured = Arc::new(Mutex::new(CapturedRequest::default()));
            let thread_captured = Arc::clone(&captured);

            let handle = thread::spawn(move || {
                let stream = loop {
                    if thread_stop.load(Ordering::Relaxed) {
                        return;
                    }
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            break stream;
                        }
                        Err(err) if err.kind() == ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => return,
                    }
                };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));

                let callback_captured = Arc::clone(&thread_captured);
                let callback = move |request: &tungstenite::handshake::server::Request,
                                     response: tungstenite::handshake::server::Response|
                      -> Result<
                    tungstenite::handshake::server::Response,
                    tungstenite::handshake::server::ErrorResponse,
                > {
                    let mut guard = callback_captured.lock().unwrap();
                    guard.path = request.uri().path().to_owned();
                    guard.authorization = request
                        .headers()
                        .get("authorization")
                        .and_then(|value| value.to_str().ok())
                        .map(str::to_owned);
                    Ok(response)
                };
                let Ok(mut ws) = tungstenite::accept_hdr(stream, callback) else {
                    return;
                };

                let Ok(Message::Text(chat_text)) = ws.read() else {
                    return;
                };
                let Ok(chat_json) = serde_json::from_str::<Value>(chat_text.as_str()) else {
                    return;
                };
                let request_id = chat_json
                    .get("request_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                thread_captured.lock().unwrap().body = Some(chat_json);

                run_reply_script(&mut ws, script, &request_id);
            });
            Self {
                port,
                stop,
                captured,
                handle: Some(handle),
            }
        }

        fn ws_url(&self) -> String {
            format!("ws://127.0.0.1:{}/ws/chat", self.port)
        }

        fn http_url(&self) -> String {
            format!("http://127.0.0.1:{}", self.port)
        }

        fn join(&mut self) {
            if let Some(handle) = self.handle.take() {
                handle.join().unwrap();
            }
        }
    }

    impl Drop for MockWsServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    fn run_reply_script(
        ws: &mut tungstenite::WebSocket<TcpStream>,
        script: ReplyScript,
        request_id: &str,
    ) {
        match script {
            ReplyScript::DeltasThenDone {
                deltas,
                finish_reason,
            } => {
                for delta in deltas {
                    let frame = json!({
                        "type": "delta",
                        "request_id": request_id,
                        "content": delta,
                    })
                    .to_string();
                    let _ = ws.send(Message::text(frame));
                }
                let done = json!({
                    "type": "done",
                    "request_id": request_id,
                    "finish_reason": finish_reason,
                })
                .to_string();
                let _ = ws.send(Message::text(done));
                let _ = ws.flush();
                let _ = ws.read();
            }
            ReplyScript::Error { message } => {
                let frame = json!({
                    "type": "error",
                    "request_id": request_id,
                    "message": message,
                })
                .to_string();
                let _ = ws.send(Message::text(frame));
                let _ = ws.flush();
                let _ = ws.read();
            }
            ReplyScript::Aborted => {
                let frame = json!({
                    "type": "aborted",
                    "request_id": request_id,
                })
                .to_string();
                let _ = ws.send(Message::text(frame));
                let _ = ws.flush();
                let _ = ws.read();
            }
            ReplyScript::CloseAfterRequest => {
                let _ = ws.close(None);
                let _ = ws.flush();
            }
            ReplyScript::InvalidJson => {
                let _ = ws.send(Message::text("not-json"));
                let _ = ws.flush();
                let _ = ws.read();
            }
            ReplyScript::Hang => {
                thread::sleep(Duration::from_millis(300));
            }
        }
    }

    fn test_config() -> SamplingConfig {
        SamplingConfig {
            temperature: 0.3,
            top_k: 17,
            top_p: 0.8,
            min_p: 0.12,
            repetition_penalty: 1.25,
            frequency_penalty: 0.2,
            presence_penalty: 0.35,
            max_new_tokens: 11,
            seed: 77,
            stop_sequences: vec!["END".to_owned()],
        }
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
    }

    #[test]
    fn role_str_maps_all_roles() {
        assert_eq!(role_str(ChatRole::System), "system");
        assert_eq!(role_str(ChatRole::User), "user");
        assert_eq!(role_str(ChatRole::Assistant), "assistant");
        assert_eq!(role_str(ChatRole::Tool), "tool");
    }

    #[test]
    fn normalize_ws_url_accepts_endpoints_and_http_bases() {
        assert_eq!(
            normalize_ws_url("http://127.0.0.1:8080").unwrap(),
            "ws://127.0.0.1:8080/ws/chat"
        );
        assert_eq!(
            normalize_ws_url("https://example.com/").unwrap(),
            "wss://example.com/ws/chat"
        );
        assert_eq!(
            normalize_ws_url(" ws://127.0.0.1:8080/custom ").unwrap(),
            "ws://127.0.0.1:8080/custom"
        );
        assert_eq!(
            normalize_ws_url("wss://example.com/ws/chat").unwrap(),
            "wss://example.com/ws/chat"
        );
        assert_eq!(
            normalize_ws_url("HTTP://127.0.0.1:8080").unwrap(),
            "ws://127.0.0.1:8080/ws/chat"
        );
        assert_eq!(
            normalize_ws_url("http://127.0.0.1:8080/base").unwrap(),
            "ws://127.0.0.1:8080/base"
        );
        assert_eq!(
            normalize_ws_url("ws://[::1]:9000").unwrap(),
            "ws://[::1]:9000/ws/chat"
        );
    }

    #[test]
    fn invalid_urls_are_rejected_before_connect() {
        let config = SamplingConfig::default();
        let messages = [ChatMessage::user("hi")];
        for url in [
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
        ] {
            let client = WsChatClient::new(url);
            let err = client
                .chat_stream(&messages, &config, &mut |_| Ok(()))
                .unwrap_err();
            assert!(
                matches!(err, SdkError::InvalidInput(_)),
                "URL {url:?} produced unexpected error: {err:?}"
            );
        }
    }

    #[test]
    fn empty_messages_and_bad_api_key_are_rejected() {
        let config = SamplingConfig::default();
        let client = WsChatClient::new("ws://127.0.0.1:1/ws/chat");
        let err = client
            .chat_stream(&[], &config, &mut |_| Ok(()))
            .unwrap_err();
        assert!(matches!(err, SdkError::InvalidInput(_)));

        let secret = "bad\nsecret-key";
        let client = WsChatClient::new("ws://127.0.0.1:1/ws/chat").with_api_key(secret);
        let err = client
            .chat_stream(&[ChatMessage::user("hi")], &config, &mut |_| Ok(()))
            .unwrap_err();
        assert!(matches!(err, SdkError::InvalidInput(_)));
        assert!(!err.to_string().contains(secret));
        assert!(!err.to_string().contains("secret-key"));
    }

    #[test]
    fn chat_stream_streams_deltas_and_sends_extended_sampling_fields() {
        let mut server = MockWsServer::start(ReplyScript::DeltasThenDone {
            deltas: vec!["Hel", "lo"],
            finish_reason: "stop",
        });
        let client = WsChatClient::new(server.http_url())
            .with_api_key("test-key")
            .with_model("sdk-model")
            .with_read_timeout_ms(5_000);
        let messages = [
            ChatMessage::system("be brief"),
            ChatMessage::user("hi"),
            ChatMessage::assistant("hello"),
            ChatMessage::tool("result"),
        ];
        let config = test_config();
        let mut chunks = Vec::new();
        let reply = client
            .chat_stream(&messages, &config, &mut |delta| {
                chunks.push(delta.to_owned());
                Ok(())
            })
            .unwrap();

        assert_eq!(chunks, vec!["Hel".to_owned(), "lo".to_owned()]);
        assert_eq!(reply.text, "Hello");
        assert_eq!(reply.model, "sdk-model");
        assert_eq!(reply.prompt_tokens, 0);
        assert_eq!(reply.completion_tokens, 0);
        assert_eq!(reply.finish_reason, "stop");

        server.join();
        let captured = server.captured.lock().unwrap();
        assert_eq!(captured.path, "/ws/chat");
        assert_eq!(captured.authorization.as_deref(), Some("Bearer test-key"));
        let body = captured.body.as_ref().expect("chat request captured");
        assert_eq!(body["type"], "chat");
        let request_id = body["request_id"].as_str().expect("request_id string");
        assert!(request_id.starts_with("sdk-ws-"));
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][0]["content"], "be brief");
        assert_eq!(body["messages"][1]["role"], "user");
        assert_eq!(body["messages"][1]["content"], "hi");
        assert_eq!(body["messages"][2]["role"], "assistant");
        assert_eq!(body["messages"][2]["content"], "hello");
        assert_eq!(body["messages"][3]["role"], "tool");
        assert_eq!(body["messages"][3]["content"], "result");
        assert_close(body["temperature"].as_f64().unwrap(), 0.3);
        assert_close(body["top_p"].as_f64().unwrap(), 0.8);
        assert_eq!(body["max_tokens"], 11);
        assert_eq!(body["top_k"], 17);
        assert_close(body["min_p"].as_f64().unwrap(), 0.12);
        assert_close(body["repetition_penalty"].as_f64().unwrap(), 1.25);
        assert_close(body["frequency_penalty"].as_f64().unwrap(), 0.2);
        assert_close(body["presence_penalty"].as_f64().unwrap(), 0.35);
        assert_eq!(body["seed"], 77);
        assert_eq!(body["stop"][0], "END");
    }

    #[test]
    fn chat_messages_uses_defaults_and_preserves_ws_endpoint_path() {
        let mut server = MockWsServer::start(ReplyScript::DeltasThenDone {
            deltas: vec!["Hi"],
            finish_reason: "length",
        });
        let client = WsChatClient::new(server.ws_url());
        let reply = client
            .chat_messages(&[ChatMessage::user("hey")], 5)
            .unwrap();
        assert_eq!(reply.text, "Hi");
        assert_eq!(reply.model, "default");
        assert_eq!(reply.finish_reason, "length");

        server.join();
        let captured = server.captured.lock().unwrap();
        assert_eq!(captured.path, "/ws/chat");
        assert!(captured.authorization.is_none());
        let body = captured.body.as_ref().expect("chat request captured");
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][0]["content"], "hey");
        assert_eq!(body["max_tokens"], 5);
        let defaults = SamplingConfig::default();
        assert_close(
            body["temperature"].as_f64().unwrap(),
            f64::from(defaults.temperature),
        );
        assert_eq!(body["top_k"], defaults.top_k);
        assert_close(body["top_p"].as_f64().unwrap(), f64::from(defaults.top_p));
        assert_close(body["min_p"].as_f64().unwrap(), f64::from(defaults.min_p));
        assert_close(
            body["repetition_penalty"].as_f64().unwrap(),
            f64::from(defaults.repetition_penalty),
        );
        assert_close(body["frequency_penalty"].as_f64().unwrap(), 0.0);
        assert_close(body["presence_penalty"].as_f64().unwrap(), 0.0);
        assert_eq!(body["seed"], defaults.seed);
        assert!(body.get("stop").is_none());
    }

    #[test]
    fn server_error_and_aborted_frames_return_errors() {
        let mut server = MockWsServer::start(ReplyScript::Error {
            message: "bad request: invalid sampling",
        });
        let client = WsChatClient::new(server.ws_url());
        let err = client
            .chat_stream(
                &[ChatMessage::user("hi")],
                &SamplingConfig::default(),
                &mut |_| Ok(()),
            )
            .unwrap_err();
        assert!(matches!(err, SdkError::Protocol(_)));
        assert!(
            err.to_string().contains("bad request: invalid sampling"),
            "unexpected error: {err}"
        );
        server.join();

        let mut server = MockWsServer::start(ReplyScript::Aborted);
        let client = WsChatClient::new(server.ws_url());
        let err = client
            .chat_stream(
                &[ChatMessage::user("hi")],
                &SamplingConfig::default(),
                &mut |_| Ok(()),
            )
            .unwrap_err();
        assert!(matches!(err, SdkError::Protocol(_)));
        assert!(
            err.to_string().contains("generation aborted"),
            "unexpected error: {err}"
        );
        server.join();
    }

    #[test]
    fn closed_or_malformed_server_frames_return_errors() {
        let mut server = MockWsServer::start(ReplyScript::CloseAfterRequest);
        let client = WsChatClient::new(server.ws_url());
        let err = client
            .chat_stream(
                &[ChatMessage::user("hi")],
                &SamplingConfig::default(),
                &mut |_| Ok(()),
            )
            .unwrap_err();
        assert!(matches!(err, SdkError::WebSocket(_)));
        assert!(
            err.to_string().contains("closed"),
            "unexpected error: {err}"
        );
        server.join();

        let mut server = MockWsServer::start(ReplyScript::InvalidJson);
        let client = WsChatClient::new(server.ws_url());
        let err = client
            .chat_stream(
                &[ChatMessage::user("hi")],
                &SamplingConfig::default(),
                &mut |_| Ok(()),
            )
            .unwrap_err();
        assert!(matches!(err, SdkError::Protocol(_)));
        server.join();
    }

    #[test]
    fn callback_error_is_returned_and_connection_closes() {
        let mut server = MockWsServer::start(ReplyScript::DeltasThenDone {
            deltas: vec!["first", "second"],
            finish_reason: "stop",
        });
        let client = WsChatClient::new(server.ws_url());
        let err = client
            .chat_stream(
                &[ChatMessage::user("hi")],
                &SamplingConfig::default(),
                &mut |_| Err(SdkError::InvalidInput("callback rejected delta".to_owned())),
            )
            .unwrap_err();
        assert!(matches!(err, SdkError::InvalidInput(_)));
        assert!(
            err.to_string().contains("callback rejected delta"),
            "unexpected error: {err}"
        );
        server.join();
    }

    #[test]
    fn connection_refused_and_read_timeout_return_websocket_errors() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let client =
            WsChatClient::new(format!("ws://127.0.0.1:{port}/ws/chat")).with_read_timeout_ms(500);
        let err = client
            .chat_stream(
                &[ChatMessage::user("hi")],
                &SamplingConfig::default(),
                &mut |_| Ok(()),
            )
            .unwrap_err();
        assert!(matches!(err, SdkError::WebSocket(_)));
        assert!(
            err.to_string().contains("connect"),
            "unexpected error: {err}"
        );

        let mut server = MockWsServer::start(ReplyScript::Hang);
        let client = WsChatClient::new(server.ws_url()).with_read_timeout_ms(100);
        let err = client
            .chat_stream(
                &[ChatMessage::user("hi")],
                &SamplingConfig::default(),
                &mut |_| Ok(()),
            )
            .unwrap_err();
        assert!(matches!(err, SdkError::WebSocket(_)));
        assert!(
            err.to_string().contains("timed out"),
            "unexpected error: {err}"
        );
        server.join();
    }
}
