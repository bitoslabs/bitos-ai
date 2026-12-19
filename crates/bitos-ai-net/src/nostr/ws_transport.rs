//! Blocking WebSocket (`ws://` / `wss://`) NIP-01 relay transport for live relays.
//!
//! Publishes signed NIP-01 events (`EVENT` -> `OK`) and runs bounded subscriptions
//! (`REQ` -> `EVENT`* -> `EOSE` -> `CLOSE`) against one or more relays using
//! `tungstenite`'s blocking client.

use std::collections::HashSet;
use std::io;
use std::net::TcpStream;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use tungstenite::stream::MaybeTlsStream;
use tungstenite::{Message, WebSocket, connect};

use crate::error::{NetError, NetResult};
use crate::nostr::event::{NostrEvent, NostrFilter};
use crate::nostr::relay_pool::RelayTransport;

/// Default per-relay read/write timeout in milliseconds.
const DEFAULT_READ_TIMEOUT_MS: u64 = 5_000;

/// Monotonic counter used to generate unique NIP-01 subscription IDs.
static NEXT_SUBSCRIPTION_ID: AtomicU64 = AtomicU64::new(1);

/// Result of a single relay query attempt.
struct QueryAttempt {
    connected: bool,
    events: Vec<NostrEvent>,
    errors: Vec<String>,
}

/// Blocking WebSocket (`ws://` / `wss://`) NIP-01 relay transport for live relays.
#[derive(Debug, Clone)]
pub struct WebSocketRelayTransport {
    relay_urls: Vec<String>,
    read_timeout_ms: u64,
}

impl WebSocketRelayTransport {
    /// Validate and create transport for one or more relay URLs.
    ///
    /// Rejects an empty list, URLs not starting with `ws://` or `wss://`, missing/empty
    /// hosts, and URLs containing whitespace or control characters. Default read timeout
    /// is 5000 ms.
    pub fn new(relay_urls: Vec<String>) -> NetResult<Self> {
        if relay_urls.is_empty() {
            return Err(NetError::Nostr("at least one relay URL is required".into()));
        }
        for url in &relay_urls {
            validate_relay_url(url)?;
        }
        Ok(Self {
            relay_urls,
            read_timeout_ms: DEFAULT_READ_TIMEOUT_MS,
        })
    }

    /// Borrow the configured relay URLs.
    #[must_use]
    pub fn relay_urls(&self) -> &[String] {
        &self.relay_urls
    }

    /// Current read/write timeout in milliseconds (`0` means no timeout).
    #[must_use]
    pub const fn read_timeout_ms(&self) -> u64 {
        self.read_timeout_ms
    }

    /// Set the per-relay read/write timeout in milliseconds (`0` disables timeouts).
    #[must_use]
    pub const fn with_read_timeout_ms(mut self, read_timeout_ms: u64) -> Self {
        self.read_timeout_ms = read_timeout_ms;
        self
    }

    /// Publish `frame` to a single relay and wait for its `OK` response.
    fn publish_to_relay(&self, url: &str, frame: &str, event_id: &str) -> Result<(), String> {
        let (mut ws, _response) =
            connect(url).map_err(|err| format!("relay `{url}` connect failed: {err}"))?;
        configure_timeouts(&mut ws, self.read_timeout_ms);
        ws.send(Message::text(frame))
            .map_err(|err| format!("relay `{url}` publish send failed: {err}"))?;

        loop {
            match ws.read() {
                Ok(Message::Text(text)) => {
                    if let Some((accepted, message)) = parse_ok_response(text.as_str(), event_id) {
                        if accepted {
                            return Ok(());
                        }
                        let detail = if message.is_empty() {
                            "rejected the event".to_owned()
                        } else {
                            format!("rejected the event: {message}")
                        };
                        return Err(format!("relay `{url}` {detail}"));
                    }
                }
                Ok(Message::Ping(payload)) => {
                    let _ = ws.send(Message::Pong(payload));
                }
                Ok(Message::Close(_)) => return Ok(()),
                Ok(Message::Pong(_) | Message::Binary(_) | Message::Frame(_)) => {}
                Err(err) => {
                    return if is_soft_close(&err) {
                        // Timeout, EOF, or close after a successful send: relay may omit OK.
                        Ok(())
                    } else {
                        Err(format!("relay `{url}` publish read failed: {err}"))
                    };
                }
            }
        }
    }

    /// Send a `REQ` subscription to a single relay and collect events until `EOSE`.
    fn query_relay(
        &self,
        url: &str,
        sub_id: &str,
        frame: &str,
        filter: &NostrFilter,
    ) -> QueryAttempt {
        let (mut ws, _response) = match connect(url) {
            Ok(connected) => connected,
            Err(err) => {
                return QueryAttempt {
                    connected: false,
                    events: Vec::new(),
                    errors: vec![format!("relay `{url}` connect failed: {err}")],
                };
            }
        };
        configure_timeouts(&mut ws, self.read_timeout_ms);
        if let Err(err) = ws.send(Message::text(frame)) {
            return QueryAttempt {
                connected: false,
                events: Vec::new(),
                errors: vec![format!("relay `{url}` query send failed: {err}")],
            };
        }

        let mut attempt = QueryAttempt {
            connected: true,
            events: Vec::new(),
            errors: Vec::new(),
        };
        loop {
            match ws.read() {
                Ok(Message::Text(text)) => match parse_relay_text(text.as_str(), sub_id, filter) {
                    TextOutcome::Event(event) => attempt.events.push(event),
                    TextOutcome::Eose => break,
                    TextOutcome::Malformed(err) => {
                        attempt
                            .errors
                            .push(format!("relay `{url}` sent malformed event: {err}"));
                        break;
                    }
                    TextOutcome::Ignore => {}
                },
                Ok(Message::Ping(payload)) => {
                    let _ = ws.send(Message::Pong(payload));
                }
                Ok(Message::Close(_)) => break,
                Ok(Message::Pong(_) | Message::Binary(_) | Message::Frame(_)) => {}
                Err(err) => {
                    let reason = if is_read_timeout(&err) {
                        format!(
                            "relay `{url}` query timed out after {} ms: {err}",
                            self.read_timeout_ms
                        )
                    } else {
                        format!("relay `{url}` query read failed: {err}")
                    };
                    attempt.errors.push(reason);
                    break;
                }
            }
        }

        let _ = ws.send(Message::text(
            serde_json::json!(["CLOSE", sub_id]).to_string(),
        ));
        let _ = ws.close(None);
        attempt
    }
}

impl RelayTransport for WebSocketRelayTransport {
    fn publish(&self, event: NostrEvent) -> NetResult<()> {
        if !event.verify_id()? {
            return Err(NetError::Nostr(format!(
                "refusing to publish event with invalid ID: {}",
                event.id
            )));
        }

        let frame = serde_json::json!(["EVENT", event]).to_string();
        let mut accepted_count = 0usize;
        let mut errors = Vec::new();

        for url in &self.relay_urls {
            match self.publish_to_relay(url, &frame, &event.id) {
                Ok(()) => accepted_count += 1,
                Err(err) => errors.push(err),
            }
        }

        if accepted_count == 0 {
            let detail = if errors.is_empty() {
                "no relay accepted the event".to_owned()
            } else {
                errors.join("; ")
            };
            return Err(NetError::Nostr(format!(
                "failed to publish event {} to any relay: {detail}",
                event.id
            )));
        }
        Ok(())
    }

    fn query(&self, filter: &NostrFilter) -> NetResult<Vec<NostrEvent>> {
        let sub_id = next_subscription_id();
        let frame = serde_json::json!(["REQ", sub_id, filter]).to_string();

        let mut per_relay_events: Vec<Vec<NostrEvent>> = Vec::new();
        let mut errors: Vec<String> = Vec::new();
        let mut successful_relays = 0usize;

        for url in &self.relay_urls {
            let attempt = self.query_relay(url, &sub_id, &frame, filter);
            if attempt.connected {
                successful_relays += 1;
            }
            errors.extend(attempt.errors);
            if !attempt.events.is_empty() {
                per_relay_events.push(attempt.events);
            }
        }

        if successful_relays == 0 {
            let detail = if errors.is_empty() {
                "no relay reachable".to_owned()
            } else {
                errors.join("; ")
            };
            return Err(NetError::Nostr(format!(
                "failed to query any relay: {detail}"
            )));
        }

        let mut seen = HashSet::new();
        let mut events = Vec::new();
        for relay_events in per_relay_events {
            for event in relay_events {
                if seen.insert(event.id.clone()) {
                    events.push(event);
                }
            }
        }
        if let Some(limit) = filter.limit {
            events.truncate(limit);
        }
        Ok(events)
    }
}

/// Outcome of parsing one relay text frame during a subscription.
enum TextOutcome {
    Event(NostrEvent),
    Eose,
    Malformed(String),
    Ignore,
}

/// Validate scheme, host presence, and absence of whitespace/control characters.
fn validate_relay_url(url: &str) -> NetResult<()> {
    if url.is_empty() {
        return Err(NetError::Nostr("relay URL must not be empty".into()));
    }
    if url.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(NetError::Nostr(format!(
            "relay URL `{url}` contains whitespace or control characters"
        )));
    }
    let rest = url
        .strip_prefix("ws://")
        .or_else(|| url.strip_prefix("wss://"))
        .ok_or_else(|| {
            NetError::Nostr(format!(
                "relay URL `{url}` must start with `ws://` or `wss://`"
            ))
        })?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    let host_port = authority
        .rsplit_once('@')
        .map_or(authority, |(_, host_port)| host_port);
    let host = if let Some(after_bracket) = host_port.strip_prefix('[') {
        after_bracket.split_once(']').map_or("", |(host, _)| host)
    } else {
        host_port.split(':').next().unwrap_or_default()
    };
    if host.is_empty() {
        return Err(NetError::Nostr(format!(
            "relay URL `{url}` is missing a host"
        )));
    }
    Ok(())
}

/// Apply read/write timeouts to the underlying TCP stream when available.
fn configure_timeouts(ws: &mut WebSocket<MaybeTlsStream<TcpStream>>, timeout_ms: u64) {
    let timeout = (timeout_ms > 0).then(|| Duration::from_millis(timeout_ms));
    match ws.get_mut() {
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

/// Returns `true` when the error is a read timeout.
fn is_read_timeout(error: &tungstenite::Error) -> bool {
    match error {
        tungstenite::Error::Io(io_err) => matches!(
            io_err.kind(),
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
        ),
        _ => false,
    }
}

/// Returns `true` when a read error after a successful send should be treated as accepted.
fn is_soft_close(error: &tungstenite::Error) -> bool {
    match error {
        tungstenite::Error::ConnectionClosed => true,
        tungstenite::Error::Io(io_err) => matches!(
            io_err.kind(),
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::UnexpectedEof
        ),
        _ => false,
    }
}

/// Parse a NIP-01 `["OK", event_id, accepted, message]` frame for `event_id`.
fn parse_ok_response(text: &str, event_id: &str) -> Option<(bool, String)> {
    let value = serde_json::from_str::<serde_json::Value>(text).ok()?;
    let array = value.as_array()?;
    if array.first()?.as_str()? != "OK" || array.get(1)?.as_str()? != event_id {
        return None;
    }
    let accepted = array.get(2)?.as_bool()?;
    let message = array
        .get(3)
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_owned();
    Some((accepted, message))
}

/// Parse one subscription frame: `["EVENT", sub_id, event]` or `["EOSE", sub_id]`.
fn parse_relay_text(text: &str, sub_id: &str, filter: &NostrFilter) -> TextOutcome {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(text) else {
        return TextOutcome::Ignore;
    };
    let Some(array) = value.as_array() else {
        return TextOutcome::Ignore;
    };
    match array.first().and_then(serde_json::Value::as_str) {
        Some("EVENT") => {
            let Some(event_value) = array.get(2).cloned() else {
                return TextOutcome::Ignore;
            };
            match serde_json::from_value::<NostrEvent>(event_value) {
                Ok(event) => {
                    if filter.matches(&event) {
                        TextOutcome::Event(event)
                    } else {
                        TextOutcome::Ignore
                    }
                }
                Err(err) => TextOutcome::Malformed(err.to_string()),
            }
        }
        Some("EOSE") => {
            if array.get(1).and_then(serde_json::Value::as_str) == Some(sub_id) {
                TextOutcome::Eose
            } else {
                TextOutcome::Ignore
            }
        }
        _ => TextOutcome::Ignore,
    }
}

/// Generate a unique, short (<= 64 chars) NIP-01 subscription ID.
fn next_subscription_id() -> String {
    let sequence = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
    format!("bitos-{}-{}", std::process::id(), sequence)
}

#[cfg(test)]
mod tests {
    use std::io;
    use std::net::{SocketAddr, TcpListener};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    use super::*;
    use crate::nostr::keys::NostrKeypair;

    #[derive(Clone, Copy, Default)]
    struct MockMode {
        reject: bool,
        omit_ok: bool,
        send_notice: bool,
    }

    struct MockWsRelay {
        addr: SocketAddr,
        events: Arc<Mutex<Vec<NostrEvent>>>,
        stop: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    }

    impl MockWsRelay {
        fn start() -> Self {
            Self::with_mode(MockMode::default())
        }

        fn with_mode(mode: MockMode) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let addr = listener.local_addr().unwrap();
            let events = Arc::new(Mutex::new(Vec::new()));
            let stop = Arc::new(AtomicBool::new(false));
            let thread_events = Arc::clone(&events);
            let thread_stop = Arc::clone(&stop);

            let handle = thread::spawn(move || {
                while !thread_stop.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let Ok(mut ws) = tungstenite::accept(stream) else {
                                continue;
                            };
                            while !thread_stop.load(Ordering::Relaxed) {
                                match ws.read() {
                                    Ok(Message::Text(text)) => handle_client_text(
                                        &mut ws,
                                        text.as_str(),
                                        &thread_events,
                                        mode,
                                    ),
                                    Ok(Message::Close(_)) | Err(_) => break,
                                    Ok(_) => {}
                                }
                            }
                        }
                        Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            });

            Self {
                addr,
                events,
                stop,
                handle: Some(handle),
            }
        }

        fn url(&self) -> String {
            format!("ws://{}", self.addr)
        }

        fn events(&self) -> Vec<NostrEvent> {
            self.events.lock().unwrap().clone()
        }

        fn stop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    impl Drop for MockWsRelay {
        fn drop(&mut self) {
            self.stop();
        }
    }

    fn handle_client_text(
        ws: &mut WebSocket<TcpStream>,
        text: &str,
        events: &Arc<Mutex<Vec<NostrEvent>>>,
        mode: MockMode,
    ) {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(text) else {
            return;
        };
        let Some(array) = value.as_array() else {
            return;
        };
        match array.first().and_then(serde_json::Value::as_str) {
            Some("EVENT") => {
                let Some(event_value) = array.get(1).cloned() else {
                    return;
                };
                let Ok(event) = serde_json::from_value::<NostrEvent>(event_value) else {
                    return;
                };
                let event_id = event.id.clone();
                events.lock().unwrap().push(event);
                if mode.omit_ok {
                    return;
                }
                let response = if mode.reject {
                    serde_json::json!(["OK", event_id, false, "blocked: policy"]).to_string()
                } else {
                    serde_json::json!(["OK", event_id, true, ""]).to_string()
                };
                let _ = ws.send(Message::text(response));
            }
            Some("REQ") => {
                let Some(sub_id) = array.get(1).and_then(serde_json::Value::as_str) else {
                    return;
                };
                let Some(filter_value) = array.get(2).cloned() else {
                    return;
                };
                let Ok(filter) = serde_json::from_value::<NostrFilter>(filter_value) else {
                    return;
                };
                if mode.send_notice {
                    let notice = serde_json::json!(["NOTICE", "mock relay notice"]).to_string();
                    let _ = ws.send(Message::text(notice));
                }
                let matched: Vec<NostrEvent> = events
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|event| filter.matches(event))
                    .cloned()
                    .collect();
                for event in matched {
                    let frame = serde_json::json!(["EVENT", sub_id, event]).to_string();
                    let _ = ws.send(Message::text(frame));
                }
                let eose = serde_json::json!(["EOSE", sub_id]).to_string();
                let _ = ws.send(Message::text(eose));
            }
            _ => {}
        }
    }

    #[test]
    fn new_validates_relay_urls_and_timeout_builder() {
        assert!(WebSocketRelayTransport::new(Vec::new()).is_err());

        for bad in [
            "http://127.0.0.1:1234",
            "https://relay.example.com",
            "ws://",
            "wss://",
            "ws:///path",
            "wss:///path",
            "ws://:8080",
            "ws://127.0.0.1:1234 ",
            " ws://127.0.0.1:1234",
            "ws://relay.example.com/\n",
            "ws://relay\0.example.com",
            "",
        ] {
            assert!(
                WebSocketRelayTransport::new(vec![bad.to_owned()]).is_err(),
                "expected `{bad}` to be rejected"
            );
        }

        let transport = WebSocketRelayTransport::new(vec![
            "ws://127.0.0.1:1234".to_owned(),
            "wss://relay.example.com".to_owned(),
        ])
        .unwrap();
        assert_eq!(
            transport.relay_urls(),
            &[
                "ws://127.0.0.1:1234".to_owned(),
                "wss://relay.example.com".to_owned()
            ]
        );
        assert_eq!(transport.read_timeout_ms(), 5_000);

        let updated = transport.with_read_timeout_ms(1_500);
        assert_eq!(updated.read_timeout_ms(), 1_500);
        assert_eq!(updated.relay_urls().len(), 2);
    }

    #[test]
    fn publish_and_query_roundtrip_with_filters() {
        let mut relay = MockWsRelay::start();
        let transport = WebSocketRelayTransport::new(vec![relay.url()])
            .unwrap()
            .with_read_timeout_ms(1_000);

        let keys = NostrKeypair::generate_seeded(42);
        let note = NostrEvent::new_signed(&keys, 1, Vec::new(), "hello note").unwrap();
        let article = NostrEvent::new_signed(&keys, 30_023, Vec::new(), "long article").unwrap();
        let tagged = NostrEvent::new_signed(
            &keys,
            1,
            vec![vec!["e".to_owned(), "referenced-event-id".to_owned()]],
            "tagged note",
        )
        .unwrap();

        transport.publish(note.clone()).unwrap();
        transport.publish(article.clone()).unwrap();
        transport.publish(tagged.clone()).unwrap();
        assert_eq!(relay.events().len(), 3);

        let kind1 = transport
            .query(&NostrFilter {
                kinds: Some(vec![1]),
                ..NostrFilter::default()
            })
            .unwrap();
        assert_eq!(kind1.len(), 2);
        assert!(kind1.iter().all(|event| event.kind == 1));
        assert!(kind1.iter().any(|event| event.id == note.id));
        assert!(kind1.iter().any(|event| event.id == tagged.id));

        let tagged_only = transport
            .query(&NostrFilter {
                e_tags: Some(vec!["referenced-event-id".to_owned()]),
                ..NostrFilter::default()
            })
            .unwrap();
        assert_eq!(tagged_only.len(), 1);
        assert_eq!(tagged_only[0].id, tagged.id);

        let limited = transport
            .query(&NostrFilter {
                limit: Some(1),
                ..NostrFilter::default()
            })
            .unwrap();
        assert_eq!(limited.len(), 1);

        // Publishing the same event again must not produce duplicate query results.
        transport.publish(note.clone()).unwrap();
        assert_eq!(relay.events().len(), 4);
        let deduped = transport.query(&NostrFilter::default()).unwrap();
        assert_eq!(deduped.len(), 3);
        assert_eq!(
            deduped.iter().filter(|event| event.id == note.id).count(),
            1
        );

        relay.stop();
    }

    #[test]
    fn publish_handles_rejection_and_some_relay_failure() {
        let mut live = MockWsRelay::start();
        let dead_url = "ws://127.0.0.1:1".to_owned();
        let transport = WebSocketRelayTransport::new(vec![live.url(), dead_url.clone()])
            .unwrap()
            .with_read_timeout_ms(1_000);

        let keys = NostrKeypair::generate_seeded(77);
        let event = NostrEvent::new_signed(&keys, 1, Vec::new(), "resilient post").unwrap();
        transport.publish(event.clone()).unwrap();
        assert_eq!(live.events().len(), 1);
        assert_eq!(live.events()[0].id, event.id);

        let fetched = transport.query(&NostrFilter::default()).unwrap();
        assert_eq!(fetched.len(), 1);
        assert_eq!(fetched[0].id, event.id);

        let dead_transport = WebSocketRelayTransport::new(vec![dead_url])
            .unwrap()
            .with_read_timeout_ms(300);
        assert!(dead_transport.publish(event.clone()).is_err());
        assert!(dead_transport.query(&NostrFilter::default()).is_err());

        let mut rejecting = MockWsRelay::with_mode(MockMode {
            reject: true,
            omit_ok: false,
            send_notice: false,
        });
        let rejecting_transport = WebSocketRelayTransport::new(vec![rejecting.url()])
            .unwrap()
            .with_read_timeout_ms(1_000);
        let err = rejecting_transport
            .publish(event.clone())
            .unwrap_err()
            .to_string();
        assert!(err.contains("failed to publish"), "unexpected error: {err}");
        assert!(err.contains("blocked"), "unexpected error: {err}");

        let mut invalid = event;
        invalid.id = "0".repeat(64);
        let err = transport.publish(invalid).unwrap_err().to_string();
        assert!(err.contains("invalid ID"), "unexpected error: {err}");

        rejecting.stop();
        live.stop();
    }

    #[test]
    fn ignores_notice_and_handles_missing_ok() {
        let mut notice_relay = MockWsRelay::with_mode(MockMode {
            reject: false,
            omit_ok: false,
            send_notice: true,
        });
        let transport = WebSocketRelayTransport::new(vec![notice_relay.url()])
            .unwrap()
            .with_read_timeout_ms(1_000);

        let keys = NostrKeypair::generate_seeded(99);
        let event = NostrEvent::new_signed(&keys, 1, Vec::new(), "notice test").unwrap();
        transport.publish(event.clone()).unwrap();
        let result = transport.query(&NostrFilter::default()).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].id, event.id);

        let mut silent_relay = MockWsRelay::with_mode(MockMode {
            reject: false,
            omit_ok: true,
            send_notice: false,
        });
        let silent_transport = WebSocketRelayTransport::new(vec![silent_relay.url()])
            .unwrap()
            .with_read_timeout_ms(150);
        let silent_event = NostrEvent::new_signed(&keys, 1, Vec::new(), "no ok frame").unwrap();
        silent_transport.publish(silent_event.clone()).unwrap();
        let stored = silent_relay.events();
        assert_eq!(stored.len(), 1);
        assert_eq!(stored[0].id, silent_event.id);

        notice_relay.stop();
        silent_relay.stop();
    }
}
