//! Multi-relay NIP-01 pool with event deduplication and exponential-backoff reconnect (T-09.1).

use std::collections::{HashSet, VecDeque};
use std::sync::{Arc, Mutex};

use crate::error::{NetError, NetResult};
use crate::nostr::event::{NostrEvent, NostrFilter};

/// Bounded FIFO event-ID deduplicator preventing duplicate processing across multiple relays.
#[derive(Debug, Clone)]
pub struct EventDeduplicator {
    capacity: usize,
    order: VecDeque<String>,
    seen: HashSet<String>,
}

impl EventDeduplicator {
    /// Create a deduplicator tracking up to `capacity` recent event IDs.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            order: VecDeque::with_capacity(cap),
            seen: HashSet::with_capacity(cap),
        }
    }

    /// Record `event_id`. Returns `true` if this event is NEW, `false` if already seen.
    pub fn insert_if_new(&mut self, event_id: &str) -> bool {
        if self.seen.contains(event_id) {
            return false;
        }
        if self.order.len() >= self.capacity
            && let Some(oldest) = self.order.pop_front()
        {
            self.seen.remove(&oldest);
        }
        let owned = event_id.to_owned();
        self.seen.insert(owned.clone());
        self.order.push_back(owned);
        true
    }
}

/// Exponential backoff reconnection policy for resilient relay connections.
#[derive(Debug, Clone, Copy)]
pub struct ReconnectPolicy {
    pub initial_delay_ms: u64,
    pub max_delay_ms: u64,
}

impl Default for ReconnectPolicy {
    fn default() -> Self {
        Self {
            initial_delay_ms: 500,
            max_delay_ms: 30_000,
        }
    }
}

impl ReconnectPolicy {
    /// Construct a reconnect policy with explicit initial/maximum backoff delays.
    #[must_use]
    pub const fn new(initial_delay_ms: u64, max_delay_ms: u64) -> Self {
        Self {
            initial_delay_ms,
            max_delay_ms,
        }
    }

    /// Validate that the initial delay is non-zero and does not exceed the maximum.
    pub fn validate(&self) -> NetResult<()> {
        if self.initial_delay_ms == 0 {
            return Err(NetError::Nostr(
                "reconnect initial delay must be > 0 ms".into(),
            ));
        }
        if self.max_delay_ms < self.initial_delay_ms {
            return Err(NetError::Nostr(
                "reconnect max delay must be >= initial delay".into(),
            ));
        }
        Ok(())
    }

    /// Compute the backoff delay (in ms) for `attempt` (`0, 1, 2, ...`).
    #[must_use]
    pub fn delay_ms(&self, attempt: u32) -> u64 {
        let shift = attempt.min(16);
        let mult = 1u64.checked_shl(shift).unwrap_or(u64::MAX);
        self.initial_delay_ms
            .saturating_mul(mult)
            .min(self.max_delay_ms)
    }
}

/// Connection state of a single relay inside [`RelayPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelayStatus {
    Connected,
    Disconnected,
    Backoff { attempt: u32 },
}

/// Per-relay connection health snapshot exposed by transports that track connection state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelayHealth {
    /// Relay URL.
    pub url: String,
    /// Current connection/backoff status.
    pub status: RelayStatus,
    /// Number of consecutive connection failures (0 when healthy).
    pub consecutive_failures: u32,
    /// Most recent connection error message, if any.
    pub last_error: Option<String>,
}

impl RelayHealth {
    /// Create a healthy `Connected` snapshot for `url`.
    #[must_use]
    pub fn connected(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            status: RelayStatus::Connected,
            consecutive_failures: 0,
            last_error: None,
        }
    }

    /// Returns `true` when the relay is currently connected.
    #[must_use]
    pub const fn is_connected(&self) -> bool {
        matches!(self.status, RelayStatus::Connected)
    }

    /// Returns `true` when the relay is waiting out an exponential backoff window.
    #[must_use]
    pub const fn is_backoff(&self) -> bool {
        matches!(self.status, RelayStatus::Backoff { .. })
    }
}

/// Port trait for a Nostr relay transport (Hexagonal Architecture).
///
/// Implemented by [`InMemoryRelayBus`] for deterministic offline/local tests and
/// extensible to WebSocket (`wss://`) transports.
pub trait RelayTransport: Send + Sync {
    /// Publish a signed NIP-01 event to connected relays.
    fn publish(&self, event: NostrEvent) -> NetResult<()>;

    /// Query events matching `filter`.
    fn query(&self, filter: &NostrFilter) -> NetResult<Vec<NostrEvent>>;

    /// Optional per-relay health snapshot; empty when the transport does not track health.
    fn relay_health(&self) -> Vec<RelayHealth> {
        Vec::new()
    }
}

/// Thread-safe in-memory multi-relay bus for offline unit & two-node DVM integration tests.
#[derive(Debug, Default, Clone)]
pub struct InMemoryRelayBus {
    events: Arc<Mutex<Vec<NostrEvent>>>,
}

impl InMemoryRelayBus {
    /// Create a new empty [`InMemoryRelayBus`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl RelayTransport for InMemoryRelayBus {
    fn publish(&self, event: NostrEvent) -> NetResult<()> {
        let mut guard = self
            .events
            .lock()
            .map_err(|_| NetError::Nostr("relay bus lock poisoned".into()))?;
        guard.push(event);
        Ok(())
    }

    fn query(&self, filter: &NostrFilter) -> NetResult<Vec<NostrEvent>> {
        let guard = self
            .events
            .lock()
            .map_err(|_| NetError::Nostr("relay bus lock poisoned".into()))?;
        let mut matched: Vec<NostrEvent> = guard
            .iter()
            .filter(|ev| filter.matches(ev))
            .cloned()
            .collect();
        if let Some(limit) = filter.limit {
            matched.truncate(limit);
        }
        Ok(matched)
    }
}

/// Resilient multi-relay NIP-01 pool with automatic event deduplication and backoff state.
pub struct RelayPool<T: RelayTransport> {
    relays: Vec<(String, RelayStatus)>,
    transport: T,
    dedup: Mutex<EventDeduplicator>,
    reconnect: ReconnectPolicy,
}

impl<T: RelayTransport> RelayPool<T> {
    /// Create a new [`RelayPool`] over `relay_urls` backed by `transport`.
    pub fn new(relay_urls: Vec<String>, transport: T) -> NetResult<Self> {
        if relay_urls.is_empty() {
            return Err(NetError::Nostr(
                "RelayPool requires at least one relay URL".into(),
            ));
        }
        let relays = relay_urls
            .into_iter()
            .map(|url| (url, RelayStatus::Connected))
            .collect();
        Ok(Self {
            relays,
            transport,
            dedup: Mutex::new(EventDeduplicator::new(4096)),
            reconnect: ReconnectPolicy::default(),
        })
    }

    /// Borrow configured relay URLs and statuses.
    #[must_use]
    pub fn relays(&self) -> &[(String, RelayStatus)] {
        &self.relays
    }

    /// Mark a relay as failed and compute its next exponential reconnect delay (ms).
    pub fn record_disconnect(&mut self, relay_url: &str) -> Option<u64> {
        for (url, status) in &mut self.relays {
            if url == relay_url {
                let next_attempt = match *status {
                    RelayStatus::Backoff { attempt } => attempt.saturating_add(1),
                    RelayStatus::Connected | RelayStatus::Disconnected => 0,
                };
                *status = RelayStatus::Backoff {
                    attempt: next_attempt,
                };
                return Some(self.reconnect.delay_ms(next_attempt));
            }
        }
        None
    }

    /// Mark a relay as reconnected.
    pub fn mark_connected(&mut self, relay_url: &str) {
        for (url, status) in &mut self.relays {
            if url == relay_url {
                *status = RelayStatus::Connected;
            }
        }
    }

    /// Snapshot per-relay health.
    ///
    /// Transports with automatic reconnection (such as `WebSocketRelayTransport`) report their
    /// own live per-relay state; transports without tracking fall back to the pool's manual
    /// [`Self::record_disconnect`]/[`Self::mark_connected`] status table.
    #[must_use]
    pub fn relay_health(&self) -> Vec<RelayHealth> {
        let tracked = self.transport.relay_health();
        if !tracked.is_empty() {
            return tracked;
        }
        self.relays
            .iter()
            .map(|(url, status)| RelayHealth {
                url: url.clone(),
                status: *status,
                consecutive_failures: match status {
                    RelayStatus::Backoff { attempt } => *attempt,
                    RelayStatus::Connected | RelayStatus::Disconnected => 0,
                },
                last_error: None,
            })
            .collect()
    }

    /// Count relays currently reported as connected.
    #[must_use]
    pub fn connected_relay_count(&self) -> usize {
        self.relay_health()
            .iter()
            .filter(|health| health.is_connected())
            .count()
    }

    /// Broadcast a signed NIP-01 event across the pool (verifying ID and signature first).
    pub fn publish(&self, event: NostrEvent) -> NetResult<()> {
        if !event.verify()? {
            return Err(NetError::Nostr(
                "refusing to publish event with invalid ID or signature".into(),
            ));
        }
        self.transport.publish(event)
    }

    /// Fetch matching events across relays, returning only deduplicated new events.
    pub fn poll_unique(&self, filter: &NostrFilter) -> NetResult<Vec<NostrEvent>> {
        let events = self.transport.query(filter)?;
        let mut guard = self
            .dedup
            .lock()
            .map_err(|_| NetError::Nostr("deduplicator lock poisoned".into()))?;
        let mut unique = Vec::new();
        for ev in events {
            if ev.verify().unwrap_or(false) && guard.insert_if_new(&ev.id) {
                unique.push(ev);
            }
        }
        Ok(unique)
    }
}
