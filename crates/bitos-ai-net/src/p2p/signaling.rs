//! Nostr-based P2P ticket signaling (`kind: 21059`) for NAT traversal and peer discovery.
//!
//! Peers advertise their [`P2pTicket`] as a signed ephemeral Nostr event. Tickets can
//! either be broadcast (no `target_node`) or directed to a specific peer via a `p` tag.
//! This module only handles control-plane signaling; binary frames travel over the
//! QUIC/TCP data plane ([`crate::p2p::quic_transport`] / [`crate::p2p::transport`]).
#![cfg(feature = "nostr")]

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::error::{NetError, NetResult};
use crate::nostr::event::{NostrEvent, NostrFilter};
use crate::nostr::keys::NostrKeypair;
use crate::nostr::relay_pool::{RelayPool, RelayTransport};
use crate::p2p::transport::{KIND_P2P_SIGNAL, P2pTicket};

/// Maximum number of signaling events requested from relays per poll.
const POLL_LIMIT: usize = 500;

/// JSON content schema carried in a `kind: 21059` P2P signaling event.
#[derive(Debug, Serialize, Deserialize)]
struct P2pSignalContent {
    node_id: String,
    ticket: String,
    #[serde(default)]
    target_node: Option<String>,
}

/// A parsed Nostr P2P signaling announcement advertising a peer's connection ticket.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct P2pSignal {
    /// Advertised node id (`ticket.node_id`).
    pub node_id: String,
    /// Connection ticket carried in the event.
    pub ticket: P2pTicket,
    /// Optional target node id for directed signaling (`p` tag).
    pub target_node: Option<String>,
    /// Event author's hex pubkey.
    pub publisher_pubkey: String,
    /// Event creation timestamp (unix seconds).
    pub created_at: u64,
    /// Source event id.
    pub event_id: String,
}

fn validate_ticket(ticket: &P2pTicket) -> NetResult<()> {
    if ticket.node_id.trim().is_empty() {
        return Err(NetError::P2p("P2P ticket missing node_id".into()));
    }
    if let Some(addr) = &ticket.direct_addr
        && addr.trim().is_empty()
    {
        return Err(NetError::P2p(format!(
            "P2P ticket for node `{}` has an empty direct address",
            ticket.node_id
        )));
    }
    if let Some(relay) = &ticket.relay_url
        && relay.trim().is_empty()
    {
        return Err(NetError::P2p(format!(
            "P2P ticket for node `{}` has an empty relay URL",
            ticket.node_id
        )));
    }
    if ticket.direct_addr.is_none() && ticket.relay_url.is_none() {
        return Err(NetError::P2p(format!(
            "P2P ticket for node `{}` has neither direct_addr nor relay_url",
            ticket.node_id
        )));
    }
    Ok(())
}

fn validate_target_node(target_node: Option<&str>) -> NetResult<()> {
    if let Some(target) = target_node
        && target.trim().is_empty()
    {
        return Err(NetError::P2p(
            "P2P signal target_node must not be empty".into(),
        ));
    }
    Ok(())
}

/// Build and sign a `kind: 21059` P2P signaling event for `ticket`.
///
/// Tags: `["node", node_id]`, `["ticket", encoded]`, optional `["p", target_node]`
/// when directed, and optional `["addr", direct_addr]` / `["relay", relay_url]`
/// indexer hints when present on the ticket. Content is the JSON
/// `{"node_id", "ticket", "target_node"}` object.
pub fn build_p2p_signal_event(
    keys: &NostrKeypair,
    ticket: &P2pTicket,
    target_node: Option<&str>,
) -> NetResult<NostrEvent> {
    validate_ticket(ticket)?;
    validate_target_node(target_node)?;

    let encoded = ticket.encode();
    let content = serde_json::to_string(&P2pSignalContent {
        node_id: ticket.node_id.clone(),
        ticket: encoded.clone(),
        target_node: target_node.map(str::to_owned),
    })
    .map_err(|err| NetError::P2p(format!("failed to serialize P2P signal content: {err}")))?;

    let mut tags = vec![
        vec!["node".to_owned(), ticket.node_id.clone()],
        vec!["ticket".to_owned(), encoded],
    ];
    if let Some(target) = target_node {
        tags.push(vec!["p".to_owned(), target.to_owned()]);
    }
    if let Some(addr) = &ticket.direct_addr {
        tags.push(vec!["addr".to_owned(), addr.clone()]);
    }
    if let Some(relay) = &ticket.relay_url {
        tags.push(vec!["relay".to_owned(), relay.clone()]);
    }

    NostrEvent::new_signed(keys, KIND_P2P_SIGNAL, tags, content)
}

fn validate_core_tags(event: &NostrEvent, content: &P2pSignalContent) -> NetResult<()> {
    let node_tag = event
        .first_tag_value("node")
        .ok_or_else(|| NetError::P2p("P2P signal event missing node tag".into()))?;
    if node_tag.trim().is_empty() {
        return Err(NetError::P2p(
            "P2P signal node tag must not be empty".into(),
        ));
    }
    if node_tag != content.node_id {
        return Err(NetError::P2p(format!(
            "P2P signal node tag `{node_tag}` does not match content node_id `{}`",
            content.node_id
        )));
    }
    if let Some(d_tag) = event.first_tag_value("d") {
        if d_tag.trim().is_empty() {
            return Err(NetError::P2p("P2P signal d tag must not be empty".into()));
        }
        if d_tag != content.node_id {
            return Err(NetError::P2p(format!(
                "P2P signal d tag `{d_tag}` does not match content node_id `{}`",
                content.node_id
            )));
        }
    }

    let ticket_tag = event
        .first_tag_value("ticket")
        .ok_or_else(|| NetError::P2p("P2P signal event missing ticket tag".into()))?;
    if ticket_tag.trim().is_empty() {
        return Err(NetError::P2p(
            "P2P signal ticket tag must not be empty".into(),
        ));
    }
    if ticket_tag != content.ticket {
        return Err(NetError::P2p(
            "P2P signal ticket tag does not match content ticket".into(),
        ));
    }
    Ok(())
}

fn validate_endpoint_tags(event: &NostrEvent, ticket: &P2pTicket) -> NetResult<()> {
    if let Some(addr_tag) = event.first_tag_value("addr") {
        if addr_tag.trim().is_empty() {
            return Err(NetError::P2p(
                "P2P signal addr tag must not be empty".into(),
            ));
        }
        if ticket.direct_addr.as_deref() != Some(addr_tag) {
            return Err(NetError::P2p(
                "P2P signal addr tag does not match ticket direct_addr".into(),
            ));
        }
    }
    if let Some(relay_tag) = event.first_tag_value("relay") {
        if relay_tag.trim().is_empty() {
            return Err(NetError::P2p(
                "P2P signal relay tag must not be empty".into(),
            ));
        }
        if ticket.relay_url.as_deref() != Some(relay_tag) {
            return Err(NetError::P2p(
                "P2P signal relay tag does not match ticket relay_url".into(),
            ));
        }
    }
    Ok(())
}

fn resolve_target_node(
    event: &NostrEvent,
    content_target: Option<String>,
) -> NetResult<Option<String>> {
    if let Some(target) = &content_target
        && target.trim().is_empty()
    {
        return Err(NetError::P2p(
            "P2P signal target_node must not be empty".into(),
        ));
    }
    let p_tag = event.first_tag_value("p");
    if let Some(p) = p_tag
        && p.trim().is_empty()
    {
        return Err(NetError::P2p("P2P signal p tag must not be empty".into()));
    }
    match (content_target, p_tag) {
        (Some(content_target), Some(p)) => {
            if content_target != p {
                return Err(NetError::P2p(format!(
                    "P2P signal p tag `{p}` does not match content target_node `{content_target}`"
                )));
            }
            Ok(Some(content_target))
        }
        (Some(_), None) => Err(NetError::P2p(
            "P2P signal directed event missing p tag".into(),
        )),
        (None, Some(p)) => Err(NetError::P2p(format!(
            "P2P signal p tag `{p}` present without content target_node"
        ))),
        (None, None) => Ok(None),
    }
}

/// Parse and validate a `kind: 21059` P2P signaling event.
///
/// Requires the core `node`/`ticket` tags to be present and consistent with the JSON
/// content, validates the decoded ticket (non-empty node id plus at least one of
/// `direct_addr` / `relay_url`), and checks that directed `p` tags match the content.
pub fn parse_p2p_signal_event(event: &NostrEvent) -> NetResult<P2pSignal> {
    if event.kind != KIND_P2P_SIGNAL {
        return Err(NetError::P2p(format!(
            "expected P2P signal event kind {KIND_P2P_SIGNAL}, got {}",
            event.kind
        )));
    }
    if !event.verify()? {
        return Err(NetError::P2p(
            "P2P signal event has invalid ID or signature".into(),
        ));
    }

    let content: P2pSignalContent = serde_json::from_str(&event.content)
        .map_err(|err| NetError::P2p(format!("invalid P2P signal content JSON: {err}")))?;
    if content.node_id.trim().is_empty() {
        return Err(NetError::P2p("P2P signal content missing node_id".into()));
    }
    if content.ticket.trim().is_empty() {
        return Err(NetError::P2p("P2P signal content missing ticket".into()));
    }
    validate_core_tags(event, &content)?;

    let ticket = P2pTicket::decode(&content.ticket)?;
    if ticket.node_id != content.node_id {
        return Err(NetError::P2p(format!(
            "P2P signal content node_id `{}` does not match ticket node_id `{}`",
            content.node_id, ticket.node_id
        )));
    }
    validate_ticket(&ticket)?;
    validate_endpoint_tags(event, &ticket)?;
    let target_node = resolve_target_node(event, content.target_node)?;

    Ok(P2pSignal {
        node_id: ticket.node_id.clone(),
        ticket,
        target_node,
        publisher_pubkey: event.pubkey.clone(),
        created_at: event.created_at,
        event_id: event.id.clone(),
    })
}

/// Publish a signed P2P ticket announcement to relays (optionally directed to `target_node`).
pub fn publish_p2p_signal<R: RelayTransport>(
    pool: &RelayPool<R>,
    keys: &NostrKeypair,
    ticket: &P2pTicket,
    target_node: Option<&str>,
) -> NetResult<NostrEvent> {
    let event = build_p2p_signal_event(keys, ticket, target_node)?;
    pool.publish(event.clone())?;
    Ok(event)
}

/// Poll P2P signaling events, keeping the newest ticket per `node_id` and returning
/// results sorted by `node_id`.
///
/// When `target_node` is `Some`, broadcasts (`target_node == None`) and signals directed
/// to that node are included; signals directed to other nodes are excluded. The relay
/// filter fetches all `kind: 21059` events because a NIP-01 `#p` filter would drop
/// broadcasts. Malformed events are skipped rather than failing the poll.
pub fn poll_p2p_signals<R: RelayTransport>(
    pool: &RelayPool<R>,
    target_node: Option<&str>,
) -> NetResult<Vec<P2pSignal>> {
    validate_target_node(target_node)?;

    let filter = NostrFilter {
        kinds: Some(vec![KIND_P2P_SIGNAL]),
        limit: Some(POLL_LIMIT),
        ..NostrFilter::default()
    };
    let events = pool.poll_unique(&filter)?;

    let mut latest: HashMap<String, P2pSignal> = HashMap::new();
    for event in &events {
        let Ok(signal) = parse_p2p_signal_event(event) else {
            continue;
        };
        if let Some(target) = target_node {
            match signal.target_node.as_deref() {
                None => {}
                Some(addressed) if addressed == target => {}
                Some(_) => continue,
            }
        }
        let is_newer = latest.get(&signal.node_id).is_none_or(|prev| {
            signal.created_at > prev.created_at
                || (signal.created_at == prev.created_at
                    && signal.event_id.as_str() > prev.event_id.as_str())
        });
        if is_newer {
            latest.insert(signal.node_id.clone(), signal);
        }
    }

    let mut signals: Vec<P2pSignal> = latest.into_values().collect();
    signals.sort_by(|a, b| a.node_id.cmp(&b.node_id));
    Ok(signals)
}

#[cfg(all(test, feature = "nostr"))]
mod tests {
    use super::*;
    use crate::nostr::relay_pool::InMemoryRelayBus;

    fn test_pool(bus: &InMemoryRelayBus) -> RelayPool<InMemoryRelayBus> {
        RelayPool::new(vec!["wss://relay.bitos.local".to_owned()], bus.clone()).unwrap()
    }

    fn ticket(node_id: &str, direct: Option<&str>, relay: Option<&str>) -> P2pTicket {
        P2pTicket {
            node_id: node_id.to_owned(),
            direct_addr: direct.map(str::to_owned),
            relay_url: relay.map(str::to_owned),
        }
    }

    /// Re-sign an event with an explicit `created_at` timestamp for deterministic tests.
    fn rebuild_at(event: NostrEvent, keys: &NostrKeypair, created_at: u64) -> NostrEvent {
        let id = NostrEvent::compute_id(
            &event.pubkey,
            created_at,
            event.kind,
            &event.tags,
            &event.content,
        )
        .unwrap();
        let sig = keys.sign_event_id(&id);
        NostrEvent {
            id,
            created_at,
            sig,
            ..event
        }
    }

    #[test]
    fn build_parse_roundtrip_preserves_fields() {
        let keys = NostrKeypair::generate_seeded(11);
        let ticket = ticket(
            "node-alpha",
            Some("127.0.0.1:9001"),
            Some("wss://relay.bitos.local"),
        );
        let event = build_p2p_signal_event(&keys, &ticket, Some("node-beta")).unwrap();

        assert_eq!(event.kind, KIND_P2P_SIGNAL);
        assert!(event.verify_id().unwrap());
        assert_eq!(event.sig.len(), 128);
        assert_eq!(event.first_tag_value("node"), Some("node-alpha"));
        assert_eq!(
            event.first_tag_value("ticket"),
            Some(ticket.encode().as_str())
        );
        assert_eq!(event.first_tag_value("p"), Some("node-beta"));
        assert_eq!(event.first_tag_value("addr"), Some("127.0.0.1:9001"));
        assert_eq!(
            event.first_tag_value("relay"),
            Some("wss://relay.bitos.local")
        );

        let parsed = parse_p2p_signal_event(&event).unwrap();
        assert_eq!(parsed.node_id, "node-alpha");
        assert_eq!(parsed.ticket, ticket);
        assert_eq!(parsed.target_node.as_deref(), Some("node-beta"));
        assert_eq!(parsed.publisher_pubkey, keys.pubkey_hex());
        assert_eq!(parsed.created_at, event.created_at);
        assert_eq!(parsed.event_id, event.id);
    }

    #[test]
    fn build_parse_roundtrip_supports_relay_only_and_broadcast_tickets() {
        let keys = NostrKeypair::generate_seeded(12);
        let ticket = ticket("node-relay", None, Some("wss://relay.bitos.local"));
        let event = build_p2p_signal_event(&keys, &ticket, None).unwrap();

        assert_eq!(event.first_tag_value("p"), None);
        assert_eq!(event.first_tag_value("addr"), None);
        assert_eq!(
            event.first_tag_value("relay"),
            Some("wss://relay.bitos.local")
        );

        let parsed = parse_p2p_signal_event(&event).unwrap();
        assert_eq!(parsed.node_id, "node-relay");
        assert_eq!(parsed.ticket, ticket);
        assert_eq!(parsed.target_node, None);
        assert_eq!(parsed.publisher_pubkey, keys.pubkey_hex());
        assert_eq!(parsed.event_id, event.id);
    }

    #[test]
    fn publish_then_poll_returns_parsed_signal() {
        let bus = InMemoryRelayBus::new();
        let publisher = test_pool(&bus);
        let poller = test_pool(&bus);
        let keys = NostrKeypair::generate_seeded(21);
        let ticket = ticket("node-pub", Some("10.0.0.5:9001"), None);

        let sent_event = publish_p2p_signal(&publisher, &keys, &ticket, None).unwrap();
        let signals = poll_p2p_signals(&poller, None).unwrap();

        assert_eq!(signals.len(), 1);
        assert_eq!(signals[0].node_id, "node-pub");
        assert_eq!(signals[0].ticket, ticket);
        assert_eq!(signals[0].target_node, None);
        assert_eq!(signals[0].event_id, sent_event.id);
        assert_eq!(signals[0].publisher_pubkey, keys.pubkey_hex());
    }

    #[test]
    fn poll_keeps_newest_ticket_per_node_and_sorts_by_node_id() {
        let bus = InMemoryRelayBus::new();
        let publisher = test_pool(&bus);
        let poller = test_pool(&bus);
        let keys = NostrKeypair::generate_seeded(31);

        let old_ticket = ticket("node-alpha", Some("127.0.0.1:9001"), None);
        let new_ticket = ticket("node-alpha", Some("127.0.0.1:9002"), None);
        let beta_ticket = ticket("node-beta", Some("127.0.0.1:9100"), None);

        let old_event = rebuild_at(
            build_p2p_signal_event(&keys, &old_ticket, None).unwrap(),
            &keys,
            100,
        );
        let new_event = rebuild_at(
            build_p2p_signal_event(&keys, &new_ticket, None).unwrap(),
            &keys,
            200,
        );
        let beta_event = rebuild_at(
            build_p2p_signal_event(&keys, &beta_ticket, None).unwrap(),
            &keys,
            150,
        );
        publisher.publish(old_event).unwrap();
        publisher.publish(new_event.clone()).unwrap();
        publisher.publish(beta_event).unwrap();

        let signals = poll_p2p_signals(&poller, None).unwrap();
        assert_eq!(signals.len(), 2);
        assert_eq!(signals[0].node_id, "node-alpha");
        assert_eq!(signals[0].ticket, new_ticket);
        assert_eq!(signals[0].created_at, 200);
        assert_eq!(signals[0].event_id, new_event.id);
        assert_eq!(signals[1].node_id, "node-beta");
        assert_eq!(signals[1].ticket, beta_ticket);
    }

    #[test]
    fn poll_tie_breaks_equal_timestamps_by_event_id() {
        let bus = InMemoryRelayBus::new();
        let publisher = test_pool(&bus);
        let poller = test_pool(&bus);
        let keys = NostrKeypair::generate_seeded(32);

        let first_ticket = ticket("node-tie", Some("127.0.0.1:9001"), None);
        let second_ticket = ticket("node-tie", Some("127.0.0.1:9002"), None);
        let first = rebuild_at(
            build_p2p_signal_event(&keys, &first_ticket, None).unwrap(),
            &keys,
            500,
        );
        let second = rebuild_at(
            build_p2p_signal_event(&keys, &second_ticket, None).unwrap(),
            &keys,
            500,
        );
        assert_ne!(first.id, second.id);

        let expected_id = first.id.clone().max(second.id.clone());
        let expected_ticket = if first.id == expected_id {
            first_ticket
        } else {
            second_ticket
        };
        publisher.publish(first).unwrap();
        publisher.publish(second).unwrap();

        let signals = poll_p2p_signals(&poller, None).unwrap();
        assert_eq!(signals.len(), 1);
        assert_eq!(signals[0].event_id, expected_id);
        assert_eq!(signals[0].ticket, expected_ticket);
    }

    #[test]
    fn directed_poll_includes_broadcasts_and_addressed_signals_only() {
        let bus = InMemoryRelayBus::new();
        let publisher = test_pool(&bus);
        let keys_a = NostrKeypair::generate_seeded(41);
        let keys_b = NostrKeypair::generate_seeded(42);
        let keys_c = NostrKeypair::generate_seeded(43);

        let ticket_a = ticket("node-a", Some("127.0.0.1:9001"), None);
        let ticket_b = ticket("node-b", Some("127.0.0.1:9002"), None);
        let ticket_c = ticket("node-c", Some("127.0.0.1:9003"), None);
        publish_p2p_signal(&publisher, &keys_a, &ticket_a, Some("node-b")).unwrap();
        publish_p2p_signal(&publisher, &keys_b, &ticket_b, Some("node-c")).unwrap();
        publish_p2p_signal(&publisher, &keys_c, &ticket_c, None).unwrap();

        let directed_pool = test_pool(&bus);
        let directed = poll_p2p_signals(&directed_pool, Some("node-b")).unwrap();
        assert_eq!(directed.len(), 2);
        assert_eq!(directed[0].node_id, "node-a");
        assert_eq!(directed[0].target_node.as_deref(), Some("node-b"));
        assert_eq!(directed[1].node_id, "node-c");
        assert_eq!(directed[1].target_node, None);

        let all_pool = test_pool(&bus);
        let all = poll_p2p_signals(&all_pool, None).unwrap();
        assert_eq!(all.len(), 3);
        assert_eq!(
            all.iter().map(|s| s.node_id.as_str()).collect::<Vec<_>>(),
            vec!["node-a", "node-b", "node-c"]
        );

        let unknown_pool = test_pool(&bus);
        let unknown = poll_p2p_signals(&unknown_pool, Some("node-z")).unwrap();
        assert_eq!(unknown.len(), 1);
        assert_eq!(unknown[0].node_id, "node-c");
    }

    #[test]
    fn build_rejects_invalid_tickets_and_blank_targets() {
        let keys = NostrKeypair::generate_seeded(51);

        let no_endpoint = ticket("node-x", None, None);
        let err = build_p2p_signal_event(&keys, &no_endpoint, None).unwrap_err();
        assert!(
            err.to_string()
                .contains("neither direct_addr nor relay_url")
        );

        let blank_node = ticket("   ", Some("127.0.0.1:9001"), None);
        assert!(build_p2p_signal_event(&keys, &blank_node, None).is_err());

        let empty_addr = ticket("node-x", Some("  "), None);
        assert!(build_p2p_signal_event(&keys, &empty_addr, None).is_err());

        let empty_relay = ticket("node-x", None, Some(""));
        assert!(build_p2p_signal_event(&keys, &empty_relay, None).is_err());

        let valid = ticket("node-x", Some("127.0.0.1:9001"), None);
        assert!(build_p2p_signal_event(&keys, &valid, Some("  ")).is_err());
    }

    #[test]
    fn parse_rejects_wrong_kind_and_invalid_ticket_content() {
        let keys = NostrKeypair::generate_seeded(61);

        // Wrong kind.
        let wrong_kind = NostrEvent::new_signed(&keys, 1, vec![], "{}").unwrap();
        let err = parse_p2p_signal_event(&wrong_kind).unwrap_err();
        assert!(err.to_string().contains("expected P2P signal event kind"));

        // Missing tags with non-JSON content.
        let missing_tags =
            NostrEvent::new_signed(&keys, KIND_P2P_SIGNAL, vec![], "not-json").unwrap();
        assert!(parse_p2p_signal_event(&missing_tags).is_err());

        // Invalid JSON content.
        let bad_json = NostrEvent::new_signed(
            &keys,
            KIND_P2P_SIGNAL,
            vec![
                vec!["node".to_owned(), "node-x".to_owned()],
                vec!["ticket".to_owned(), "garbage".to_owned()],
            ],
            "not-json",
        )
        .unwrap();
        assert!(parse_p2p_signal_event(&bad_json).is_err());

        // Bad ticket scheme in content + tags.
        let bad_ticket = NostrEvent::new_signed(
            &keys,
            KIND_P2P_SIGNAL,
            vec![
                vec!["node".to_owned(), "node-x".to_owned()],
                vec!["ticket".to_owned(), "garbage".to_owned()],
            ],
            serde_json::json!({
                "node_id": "node-x",
                "ticket": "garbage",
                "target_node": null
            })
            .to_string(),
        )
        .unwrap();
        let err = parse_p2p_signal_event(&bad_ticket).unwrap_err();
        assert!(err.to_string().contains("invalid P2P ticket scheme"));

        // Ticket with neither direct address nor relay URL.
        let encoded_empty = "bitos-p2p://node-x?direct=&relay=";
        let empty_ticket = NostrEvent::new_signed(
            &keys,
            KIND_P2P_SIGNAL,
            vec![
                vec!["node".to_owned(), "node-x".to_owned()],
                vec!["ticket".to_owned(), encoded_empty.to_owned()],
            ],
            serde_json::json!({
                "node_id": "node-x",
                "ticket": encoded_empty,
                "target_node": null
            })
            .to_string(),
        )
        .unwrap();
        let err = parse_p2p_signal_event(&empty_ticket).unwrap_err();
        assert!(
            err.to_string()
                .contains("neither direct_addr nor relay_url")
        );
    }

    #[test]
    fn parse_rejects_inconsistent_tags_and_blank_targets() {
        let keys = NostrKeypair::generate_seeded(62);
        // Blank target_node content.
        let valid_ticket = ticket("node-x", Some("127.0.0.1:9001"), None);
        let valid_event = build_p2p_signal_event(&keys, &valid_ticket, None).unwrap();
        let blank_target_content = NostrEvent::new_signed(
            &keys,
            KIND_P2P_SIGNAL,
            valid_event.tags.clone(),
            serde_json::json!({
                "node_id": "node-x",
                "ticket": valid_ticket.encode(),
                "target_node": "   "
            })
            .to_string(),
        )
        .unwrap();
        let err = parse_p2p_signal_event(&blank_target_content).unwrap_err();
        assert!(err.to_string().contains("target_node must not be empty"));

        // Mismatched node tag vs content.
        let mismatched_node = NostrEvent::new_signed(
            &keys,
            KIND_P2P_SIGNAL,
            vec![
                vec!["node".to_owned(), "node-other".to_owned()],
                vec!["ticket".to_owned(), valid_ticket.encode()],
            ],
            serde_json::json!({
                "node_id": "node-x",
                "ticket": valid_ticket.encode(),
                "target_node": null
            })
            .to_string(),
        )
        .unwrap();
        let err = parse_p2p_signal_event(&mismatched_node).unwrap_err();
        assert!(err.to_string().contains("does not match content node_id"));

        // Directed content without p tag.
        let missing_p = NostrEvent::new_signed(
            &keys,
            KIND_P2P_SIGNAL,
            valid_event.tags.clone(),
            serde_json::json!({
                "node_id": "node-x",
                "ticket": valid_ticket.encode(),
                "target_node": "node-y"
            })
            .to_string(),
        )
        .unwrap();
        assert!(parse_p2p_signal_event(&missing_p).is_err());

        // p tag mismatching content target_node.
        let directed = build_p2p_signal_event(&keys, &valid_ticket, Some("node-y")).unwrap();
        let mismatched_p = NostrEvent::new_signed(
            &keys,
            KIND_P2P_SIGNAL,
            vec![
                vec!["node".to_owned(), "node-x".to_owned()],
                vec!["ticket".to_owned(), valid_ticket.encode()],
                vec!["p".to_owned(), "node-z".to_owned()],
            ],
            directed.content.clone(),
        )
        .unwrap();
        let err = parse_p2p_signal_event(&mismatched_p).unwrap_err();
        assert!(
            err.to_string()
                .contains("does not match content target_node")
        );

        // Blank p tag.
        let blank_p = NostrEvent::new_signed(
            &keys,
            KIND_P2P_SIGNAL,
            vec![
                vec!["node".to_owned(), "node-x".to_owned()],
                vec!["ticket".to_owned(), valid_ticket.encode()],
                vec!["p".to_owned(), "  ".to_owned()],
            ],
            serde_json::json!({
                "node_id": "node-x",
                "ticket": valid_ticket.encode(),
                "target_node": null
            })
            .to_string(),
        )
        .unwrap();
        let err = parse_p2p_signal_event(&blank_p).unwrap_err();
        assert!(err.to_string().contains("p tag must not be empty"));
    }

    #[test]
    fn poll_skips_malformed_events_and_returns_valid_ones() {
        let bus = InMemoryRelayBus::new();
        let publisher = test_pool(&bus);
        let poller = test_pool(&bus);
        let keys = NostrKeypair::generate_seeded(71);

        let malformed = NostrEvent::new_signed(&keys, KIND_P2P_SIGNAL, vec![], "not-json").unwrap();
        publisher.publish(malformed).unwrap();

        let bad_ticket_event = NostrEvent::new_signed(
            &keys,
            KIND_P2P_SIGNAL,
            vec![
                vec!["node".to_owned(), "node-bad".to_owned()],
                vec!["ticket".to_owned(), "garbage".to_owned()],
            ],
            serde_json::json!({
                "node_id": "node-bad",
                "ticket": "garbage",
                "target_node": null
            })
            .to_string(),
        )
        .unwrap();
        publisher.publish(bad_ticket_event).unwrap();

        let valid_ticket = ticket("node-good", Some("127.0.0.1:9001"), None);
        let valid_event = publish_p2p_signal(&publisher, &keys, &valid_ticket, None).unwrap();

        let signals = poll_p2p_signals(&poller, None).unwrap();
        assert_eq!(signals.len(), 1);
        assert_eq!(signals[0].node_id, "node-good");
        assert_eq!(signals[0].event_id, valid_event.id);
    }

    #[test]
    fn poll_rejects_blank_target_node() {
        let bus = InMemoryRelayBus::new();
        let poller = test_pool(&bus);
        assert!(poll_p2p_signals(&poller, Some("  ")).is_err());
    }

    #[cfg(feature = "p2p-quic")]
    mod quic_integration {
        use super::*;
        use crate::p2p::quic_transport::{QuicP2pTransport, QuicTransportConfig};
        use crate::p2p::transport::P2pTransport;

        const CA_CERT_DER: &[u8] = include_bytes!("../../tests/fixtures/ca_cert.der");
        const SERVER_CERT_DER: &[u8] = include_bytes!("../../tests/fixtures/server_cert.der");
        const SERVER_KEY_DER: &[u8] = include_bytes!("../../tests/fixtures/server_key_pkcs8.der");

        fn test_config() -> QuicTransportConfig {
            QuicTransportConfig {
                bind_addr: "127.0.0.1:0".to_owned(),
                server_name: "localhost".to_owned(),
                cert_chain_der: vec![SERVER_CERT_DER.to_vec(), CA_CERT_DER.to_vec()],
                private_key_der: SERVER_KEY_DER.to_vec(),
                root_certs_der: vec![CA_CERT_DER.to_vec()],
                max_frame_bytes: 1024 * 1024,
                recv_timeout_ms: 10_000,
                connect_timeout_ms: 10_000,
            }
        }

        #[test]
        fn signaling_ticket_establishes_quic_frame_transfer() {
            let bus = InMemoryRelayBus::new();
            let publisher = test_pool(&bus);
            let poller = test_pool(&bus);
            let keys = NostrKeypair::generate_seeded(81);

            let quic_a = QuicP2pTransport::bind("node-a", test_config()).unwrap();
            let quic_b = QuicP2pTransport::bind("node-b", test_config()).unwrap();
            let ticket_a = quic_a.ticket().unwrap();

            publish_p2p_signal(&publisher, &keys, &ticket_a, None).unwrap();
            let signals = poll_p2p_signals(&poller, Some("node-b")).unwrap();
            assert_eq!(signals.len(), 1);
            assert_eq!(signals[0].ticket, ticket_a);

            quic_b.register_ticket(&signals[0].ticket).unwrap();
            let payload = b"signaled-quic-frame".to_vec();
            quic_b.send_frame("node-a", 9, &payload).unwrap();
            let received = quic_a.recv_frame("node-a", 9).unwrap();
            assert_eq!(received, payload);
        }
    }
}
