//! Nostr marketplace protocol encoding for worker offers, job requests, assignments,
//! and settlement announcements (T-11.2).
#![cfg(feature = "nostr")]

use std::collections::HashMap;

use crate::error::{NetError, NetResult};
use crate::marketplace::scheduler::JobAssignment;
use crate::marketplace::types::{MarketplaceJobRequest, SettlementRecord, WorkerProfile};
use crate::nostr::event::{NostrEvent, NostrFilter};
use crate::nostr::keys::NostrKeypair;
use crate::nostr::relay_pool::{RelayPool, RelayTransport};

/// Parameterized replaceable worker offer event kind (`kind: 31991`).
pub const KIND_MARKETPLACE_WORKER: u16 = 31_991;
/// Canonical `d`-tag identifier for BitOS marketplace worker offers.
pub const MARKETPLACE_WORKER_D_TAG: &str = "bitos-ai-marketplace-worker";
/// Ephemeral marketplace job request event kind (`kind: 20070`).
pub const KIND_MARKETPLACE_JOB_REQUEST: u16 = 20_070;
/// Marketplace job assignment event kind (`kind: 20071`).
pub const KIND_MARKETPLACE_JOB_ASSIGNMENT: u16 = 20_071;
/// Marketplace settlement announcement event kind (`kind: 20072`).
pub const KIND_MARKETPLACE_SETTLEMENT: u16 = 20_072;

fn serialize_json<T: serde::Serialize>(value: &T, label: &str) -> NetResult<String> {
    serde_json::to_string(value)
        .map_err(|err| NetError::Marketplace(format!("failed to serialize {label}: {err}")))
}

fn deserialize_json<T: serde::de::DeserializeOwned>(content: &str, label: &str) -> NetResult<T> {
    serde_json::from_str(content)
        .map_err(|err| NetError::Marketplace(format!("invalid {label} JSON: {err}")))
}

fn expect_kind(event: &NostrEvent, expected: u16, label: &str) -> NetResult<()> {
    if event.kind != expected {
        return Err(NetError::Marketplace(format!(
            "expected {label} event kind {expected}, got {}",
            event.kind
        )));
    }
    if !event.verify()? {
        return Err(NetError::Marketplace(format!(
            "{label} event has invalid ID or signature"
        )));
    }
    Ok(())
}

/// Validate `profile`, require `profile.worker_id == keys.pubkey_hex()`, and serialize it
/// into a signed `kind: 31991` event with `d`, `status`, `model`, `quant`, `price`,
/// `vram`, and `rail` tags.
pub fn worker_profile_to_event(
    profile: &WorkerProfile,
    keys: &NostrKeypair,
) -> NetResult<NostrEvent> {
    profile.validate()?;
    let pubkey = keys.pubkey_hex();
    if profile.worker_id != pubkey {
        return Err(NetError::Marketplace(format!(
            "worker profile worker_id `{}` does not match signer pubkey `{pubkey}`",
            profile.worker_id
        )));
    }
    let content = serialize_json(profile, "worker profile")?;

    let mut tags = vec![
        vec!["d".to_owned(), MARKETPLACE_WORKER_D_TAG.to_owned()],
        vec!["status".to_owned(), profile.status.as_str().to_owned()],
    ];
    for model in &profile.models {
        tags.push(vec!["model".to_owned(), model.clone()]);
    }
    for quant in &profile.quantizations {
        tags.push(vec!["quant".to_owned(), quant.clone()]);
    }
    tags.push(vec![
        "price".to_owned(),
        profile.price_msats_per_1k_tokens.to_string(),
    ]);
    tags.push(vec!["vram".to_owned(), profile.vram_mb.to_string()]);
    for rail in &profile.payment_rails {
        tags.push(vec!["rail".to_owned(), rail.label()]);
    }

    NostrEvent::new_signed(keys, KIND_MARKETPLACE_WORKER, tags, content)
}

/// Parse a [`WorkerProfile`] from a `kind: 31991` event, binding `worker_id` to the
/// event pubkey and `updated_at_ms` to `event.created_at * 1000`.
pub fn worker_profile_from_event(event: &NostrEvent) -> NetResult<WorkerProfile> {
    expect_kind(event, KIND_MARKETPLACE_WORKER, "marketplace worker")?;
    if event.first_tag_value("d") != Some(MARKETPLACE_WORKER_D_TAG) {
        return Err(NetError::Marketplace(format!(
            "marketplace worker event missing d tag `{MARKETPLACE_WORKER_D_TAG}`"
        )));
    }
    let mut profile: WorkerProfile = deserialize_json(&event.content, "worker profile")?;
    profile.worker_id.clone_from(&event.pubkey);
    profile.updated_at_ms = event.created_at.saturating_mul(1_000);
    profile.validate()?;
    Ok(profile)
}

/// Sign and publish a worker profile offer to the relay pool.
pub fn publish_worker_profile<R: RelayTransport>(
    pool: &RelayPool<R>,
    keys: &NostrKeypair,
    profile: &WorkerProfile,
) -> NetResult<NostrEvent> {
    let event = worker_profile_to_event(profile, keys)?;
    pool.publish(event.clone())?;
    Ok(event)
}

/// Poll unique `kind: 31991` events, keeping the latest profile per `worker_id`
/// (`>=` replaces) and returning profiles sorted by `worker_id`.
pub fn discover_worker_profiles<R: RelayTransport>(
    pool: &RelayPool<R>,
) -> NetResult<Vec<WorkerProfile>> {
    let filter = NostrFilter {
        kinds: Some(vec![KIND_MARKETPLACE_WORKER]),
        ..NostrFilter::default()
    };
    let events = pool.poll_unique(&filter)?;

    let mut latest: HashMap<String, WorkerProfile> = HashMap::new();
    for event in events {
        if event.kind != KIND_MARKETPLACE_WORKER {
            continue;
        }
        if let Ok(profile) = worker_profile_from_event(&event) {
            let replace = latest
                .get(&profile.worker_id)
                .is_none_or(|prev| profile.updated_at_ms >= prev.updated_at_ms);
            if replace {
                latest.insert(profile.worker_id.clone(), profile);
            }
        }
    }

    let mut profiles: Vec<WorkerProfile> = latest.into_values().collect();
    profiles.sort_by(|a, b| a.worker_id.cmp(&b.worker_id));
    Ok(profiles)
}

/// Validate `request`, require `request.requester_id == keys.pubkey_hex()`, and
/// serialize it into a signed `kind: 20070` event with `job`, `model`, `budget`,
/// `rail`, and `t` tags.
pub fn job_request_to_event(
    request: &MarketplaceJobRequest,
    keys: &NostrKeypair,
) -> NetResult<NostrEvent> {
    request.validate()?;
    let pubkey = keys.pubkey_hex();
    if request.requester_id != pubkey {
        return Err(NetError::Marketplace(format!(
            "job request requester_id `{}` does not match signer pubkey `{pubkey}`",
            request.requester_id
        )));
    }
    let content = serialize_json(request, "job request")?;
    let tags = vec![
        vec!["job".to_owned(), request.job_id.clone()],
        vec!["model".to_owned(), request.requirements.model.clone()],
        vec!["budget".to_owned(), request.max_budget_msats.to_string()],
        vec!["rail".to_owned(), request.payment_rail.label()],
        vec!["t".to_owned(), "bitos-ai-marketplace-job".to_owned()],
    ];
    NostrEvent::new_signed(keys, KIND_MARKETPLACE_JOB_REQUEST, tags, content)
}

/// Parse a [`MarketplaceJobRequest`] from a `kind: 20070` event, binding
/// `requester_id` to the event pubkey and `created_at_ms` to `event.created_at * 1000`.
pub fn job_request_from_event(event: &NostrEvent) -> NetResult<MarketplaceJobRequest> {
    expect_kind(
        event,
        KIND_MARKETPLACE_JOB_REQUEST,
        "marketplace job request",
    )?;
    let mut request: MarketplaceJobRequest = deserialize_json(&event.content, "job request")?;
    request.requester_id.clone_from(&event.pubkey);
    request.created_at_ms = event.created_at.saturating_mul(1_000);
    request.validate()?;
    Ok(request)
}

/// Sign and publish a job request to the relay pool.
pub fn publish_job_request<R: RelayTransport>(
    pool: &RelayPool<R>,
    keys: &NostrKeypair,
    request: &MarketplaceJobRequest,
) -> NetResult<NostrEvent> {
    let event = job_request_to_event(request, keys)?;
    pool.publish(event.clone())?;
    Ok(event)
}

/// Poll unique `kind: 20070` events, skipping malformed events, sorted by
/// `(created_at_ms, job_id)`.
pub fn poll_job_requests<R: RelayTransport>(
    pool: &RelayPool<R>,
) -> NetResult<Vec<(NostrEvent, MarketplaceJobRequest)>> {
    let filter = NostrFilter {
        kinds: Some(vec![KIND_MARKETPLACE_JOB_REQUEST]),
        ..NostrFilter::default()
    };
    let events = pool.poll_unique(&filter)?;

    let mut requests = Vec::new();
    for event in events {
        if event.kind != KIND_MARKETPLACE_JOB_REQUEST {
            continue;
        }
        if let Ok(request) = job_request_from_event(&event) {
            requests.push((event, request));
        }
    }
    requests.sort_by(|(_, left), (_, right)| {
        left.created_at_ms
            .cmp(&right.created_at_ms)
            .then_with(|| left.job_id.cmp(&right.job_id))
    });
    Ok(requests)
}

/// Build and sign a `kind: 20071` assignment event linking `assignment` to
/// `job_event_id` with `job`, `e`, `p`, `price`, and `rail` tags.
pub fn assignment_to_event(
    assignment: &JobAssignment,
    keys: &NostrKeypair,
    job_event_id: &str,
) -> NetResult<NostrEvent> {
    if assignment.job_id.trim().is_empty() {
        return Err(NetError::Marketplace(
            "assignment job_id must not be empty".into(),
        ));
    }
    if job_event_id.trim().is_empty() {
        return Err(NetError::Marketplace(
            "assignment job_event_id must not be empty".into(),
        ));
    }
    let content = serialize_json(assignment, "job assignment")?;
    let tags = vec![
        vec!["job".to_owned(), assignment.job_id.clone()],
        vec!["e".to_owned(), job_event_id.to_owned()],
        vec!["p".to_owned(), assignment.worker_id.clone()],
        vec!["price".to_owned(), assignment.quoted_cost_msats.to_string()],
        vec!["rail".to_owned(), assignment.payment_rail.label()],
    ];
    NostrEvent::new_signed(keys, KIND_MARKETPLACE_JOB_ASSIGNMENT, tags, content)
}

/// Parse a [`JobAssignment`] from a `kind: 20071` event.
pub fn assignment_from_event(event: &NostrEvent) -> NetResult<JobAssignment> {
    expect_kind(event, KIND_MARKETPLACE_JOB_ASSIGNMENT, "job assignment")?;
    deserialize_json(&event.content, "job assignment")
}

/// Sign and publish a job assignment to the relay pool.
pub fn publish_assignment<R: RelayTransport>(
    pool: &RelayPool<R>,
    keys: &NostrKeypair,
    assignment: &JobAssignment,
    job_event_id: &str,
) -> NetResult<NostrEvent> {
    let event = assignment_to_event(assignment, keys, job_event_id)?;
    pool.publish(event.clone())?;
    Ok(event)
}

/// Poll unique `kind: 20071` events, skipping malformed events, sorted by
/// `(job_id, event.created_at)`.
pub fn poll_assignments<R: RelayTransport>(
    pool: &RelayPool<R>,
) -> NetResult<Vec<(NostrEvent, JobAssignment)>> {
    let filter = NostrFilter {
        kinds: Some(vec![KIND_MARKETPLACE_JOB_ASSIGNMENT]),
        ..NostrFilter::default()
    };
    let events = pool.poll_unique(&filter)?;

    let mut assignments = Vec::new();
    for event in events {
        if event.kind != KIND_MARKETPLACE_JOB_ASSIGNMENT {
            continue;
        }
        if let Ok(assignment) = assignment_from_event(&event) {
            assignments.push((event, assignment));
        }
    }
    assignments.sort_by(|(left_event, left), (right_event, right)| {
        left.job_id
            .cmp(&right.job_id)
            .then_with(|| left_event.created_at.cmp(&right_event.created_at))
    });
    Ok(assignments)
}

fn validate_settlement(record: &SettlementRecord) -> NetResult<()> {
    for (field, value) in [
        ("job_id", record.job_id.as_str()),
        ("requester_id", record.requester_id.as_str()),
        ("worker_id", record.worker_id.as_str()),
        ("proof_reference", record.proof_reference.as_str()),
    ] {
        if value.trim().is_empty() {
            return Err(NetError::Marketplace(format!(
                "settlement `{field}` must not be empty"
            )));
        }
    }
    record.rail.validate()
}

/// Validate `record` and serialize it into a signed `kind: 20072` event with `job`,
/// `p`, `rail`, `amount`, and `proof` tags.
pub fn settlement_to_event(
    record: &SettlementRecord,
    keys: &NostrKeypair,
) -> NetResult<NostrEvent> {
    validate_settlement(record)?;
    let content = serialize_json(record, "settlement record")?;
    let tags = vec![
        vec!["job".to_owned(), record.job_id.clone()],
        vec!["p".to_owned(), record.worker_id.clone()],
        vec!["rail".to_owned(), record.rail.label()],
        vec!["amount".to_owned(), record.settled_msats.to_string()],
        vec!["proof".to_owned(), record.proof_reference.clone()],
    ];
    NostrEvent::new_signed(keys, KIND_MARKETPLACE_SETTLEMENT, tags, content)
}

/// Parse a [`SettlementRecord`] from a `kind: 20072` event.
pub fn settlement_from_event(event: &NostrEvent) -> NetResult<SettlementRecord> {
    expect_kind(event, KIND_MARKETPLACE_SETTLEMENT, "settlement record")?;
    let record: SettlementRecord = deserialize_json(&event.content, "settlement record")?;
    validate_settlement(&record)?;
    Ok(record)
}

/// Sign and publish a settlement record to the relay pool.
pub fn publish_settlement<R: RelayTransport>(
    pool: &RelayPool<R>,
    keys: &NostrKeypair,
    record: &SettlementRecord,
) -> NetResult<NostrEvent> {
    let event = settlement_to_event(record, keys)?;
    pool.publish(event.clone())?;
    Ok(event)
}

/// Poll unique `kind: 20072` events, skipping malformed events, sorted by
/// `(settled_at_ms, job_id)`.
pub fn poll_settlements<R: RelayTransport>(
    pool: &RelayPool<R>,
) -> NetResult<Vec<(NostrEvent, SettlementRecord)>> {
    let filter = NostrFilter {
        kinds: Some(vec![KIND_MARKETPLACE_SETTLEMENT]),
        ..NostrFilter::default()
    };
    let events = pool.poll_unique(&filter)?;

    let mut settlements = Vec::new();
    for event in events {
        if event.kind != KIND_MARKETPLACE_SETTLEMENT {
            continue;
        }
        if let Ok(record) = settlement_from_event(&event) {
            settlements.push((event, record));
        }
    }
    settlements.sort_by(|(_, left), (_, right)| {
        left.settled_at_ms
            .cmp(&right.settled_at_ms)
            .then_with(|| left.job_id.cmp(&right.job_id))
    });
    Ok(settlements)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::marketplace::types::{
        JobRequirements, PaymentRail, SERVICE_LLM_INFERENCE, ServiceMode, ServicePricing,
        TokenEstimate, WorkerStatus,
    };
    use crate::nostr::relay_pool::InMemoryRelayBus;

    fn test_pool() -> RelayPool<InMemoryRelayBus> {
        RelayPool::new(vec!["wss://relay.test".to_owned()], InMemoryRelayBus::new()).unwrap()
    }

    fn signed_event_at(
        keys: &NostrKeypair,
        kind: u16,
        tags: Vec<Vec<String>>,
        content: impl Into<String>,
        created_at: u64,
    ) -> NostrEvent {
        let pubkey = keys.pubkey_hex();
        let content = content.into();
        let id = NostrEvent::compute_id(&pubkey, created_at, kind, &tags, &content).unwrap();
        let sig = keys.sign_event_id(&id);
        NostrEvent {
            id,
            pubkey,
            created_at,
            kind,
            tags,
            content,
            sig,
        }
    }

    fn sample_profile(keys: &NostrKeypair) -> WorkerProfile {
        WorkerProfile {
            worker_id: keys.pubkey_hex(),
            models: vec!["llama-3".to_owned()],
            quantizations: vec!["q8".to_owned()],
            vram_mb: 8_192,
            ram_mb: 16_384,
            compute_score: 12.5,
            latency_ms: 42.0,
            price_msats_per_1k_tokens: 250,
            payment_rails: vec![
                PaymentRail::Lightning,
                PaymentRail::cashu("https://mint.example").unwrap(),
            ],
            status: WorkerStatus::Available,
            updated_at_ms: 1_000,
            reliability_bps: 9_500,
            service_types: vec![SERVICE_LLM_INFERENCE.to_owned()],
            mode: ServiceMode::Paid,
            pricing: ServicePricing::per_1k_tokens(250),
            hardware_class: "cpu-x86".to_owned(),
        }
    }

    fn sample_request(keys: &NostrKeypair) -> MarketplaceJobRequest {
        MarketplaceJobRequest {
            job_id: "job-1".to_owned(),
            requester_id: keys.pubkey_hex(),
            requirements: JobRequirements {
                model: "llama-3".to_owned(),
                quantization: Some("q8".to_owned()),
                min_vram_mb: 4_096,
                max_latency_ms: Some(500),
                max_price_msats_per_1k_tokens: Some(300),
                min_compute_score: Some(1.0),
            },
            tokens: TokenEstimate {
                input_tokens: 100,
                max_output_tokens: 100,
            },
            max_budget_msats: 10_000,
            payment_rail: PaymentRail::Lightning,
            max_wait_ms: Some(1_000),
            created_at_ms: 123,
        }
    }

    #[test]
    fn worker_profile_event_roundtrip_and_rejections() {
        let keys = NostrKeypair::generate_seeded(11);
        let profile = sample_profile(&keys);
        let event = worker_profile_to_event(&profile, &keys).unwrap();

        assert_eq!(event.kind, KIND_MARKETPLACE_WORKER);
        assert_eq!(event.first_tag_value("d"), Some(MARKETPLACE_WORKER_D_TAG));
        assert_eq!(event.first_tag_value("status"), Some("available"));
        assert_eq!(event.first_tag_value("price"), Some("250"));
        assert_eq!(event.first_tag_value("vram"), Some("8192"));
        assert!(
            event
                .tags
                .contains(&vec!["model".to_owned(), "llama-3".to_owned()])
        );
        assert!(
            event
                .tags
                .contains(&vec!["quant".to_owned(), "q8".to_owned()])
        );
        assert!(
            event
                .tags
                .contains(&vec!["rail".to_owned(), "lightning".to_owned()])
        );

        let parsed = worker_profile_from_event(&event).unwrap();
        assert_eq!(parsed.worker_id, keys.pubkey_hex());
        assert_eq!(parsed.updated_at_ms, event.created_at * 1_000);
        assert_eq!(parsed.models, profile.models);
        assert_eq!(parsed.payment_rails, profile.payment_rails);

        let mut mismatched = profile.clone();
        mismatched.worker_id = "not-the-signer".to_owned();
        assert!(worker_profile_to_event(&mismatched, &keys).is_err());

        let wrong_kind = signed_event_at(
            &keys,
            1,
            vec![vec!["d".to_owned(), MARKETPLACE_WORKER_D_TAG.to_owned()]],
            serde_json::to_string(&profile).unwrap(),
            50,
        );
        assert!(worker_profile_from_event(&wrong_kind).is_err());

        let bad_json = signed_event_at(
            &keys,
            KIND_MARKETPLACE_WORKER,
            vec![vec!["d".to_owned(), MARKETPLACE_WORKER_D_TAG.to_owned()]],
            "not-json",
            50,
        );
        assert!(worker_profile_from_event(&bad_json).is_err());

        let missing_d = signed_event_at(
            &keys,
            KIND_MARKETPLACE_WORKER,
            vec![],
            serde_json::to_string(&profile).unwrap(),
            50,
        );
        assert!(worker_profile_from_event(&missing_d).is_err());
    }

    #[test]
    fn discover_worker_profiles_keeps_latest_per_worker_sorted() {
        let pool = test_pool();
        let worker_a = NostrKeypair::generate_seeded(21);
        let worker_b = NostrKeypair::generate_seeded(22);

        let mut profile_a_old = sample_profile(&worker_a);
        profile_a_old.compute_score = 1.0;
        let mut profile_a_new = sample_profile(&worker_a);
        profile_a_new.compute_score = 2.0;
        let profile_b = sample_profile(&worker_b);

        let cases = [
            (&worker_a, &profile_a_old, 100u64),
            (&worker_a, &profile_a_new, 200),
            (&worker_b, &profile_b, 150),
        ];
        for (keys, profile, created_at) in cases {
            let event = signed_event_at(
                keys,
                KIND_MARKETPLACE_WORKER,
                vec![vec!["d".to_owned(), MARKETPLACE_WORKER_D_TAG.to_owned()]],
                serde_json::to_string(profile).unwrap(),
                created_at,
            );
            pool.publish(event).unwrap();
        }

        let discovered = discover_worker_profiles(&pool).unwrap();
        assert_eq!(discovered.len(), 2);
        let ids: Vec<&str> = discovered.iter().map(|p| p.worker_id.as_str()).collect();
        let mut expected_ids = ids.clone();
        expected_ids.sort_unstable();
        assert_eq!(ids, expected_ids);

        let latest_a = discovered
            .iter()
            .find(|p| p.worker_id == worker_a.pubkey_hex())
            .unwrap();
        assert_eq!(latest_a.compute_score, 2.0);
        assert_eq!(latest_a.updated_at_ms, 200_000);

        let latest_b = discovered
            .iter()
            .find(|p| p.worker_id == worker_b.pubkey_hex())
            .unwrap();
        assert_eq!(latest_b.updated_at_ms, 150_000);
    }

    #[test]
    fn job_request_event_roundtrip_binding_and_validation() {
        let keys = NostrKeypair::generate_seeded(31);
        let request = sample_request(&keys);
        let event = job_request_to_event(&request, &keys).unwrap();

        assert_eq!(event.kind, KIND_MARKETPLACE_JOB_REQUEST);
        assert_eq!(event.first_tag_value("job"), Some("job-1"));
        assert_eq!(event.first_tag_value("model"), Some("llama-3"));
        assert_eq!(event.first_tag_value("budget"), Some("10000"));
        assert_eq!(event.first_tag_value("rail"), Some("lightning"));
        assert_eq!(event.first_tag_value("t"), Some("bitos-ai-marketplace-job"));

        let parsed = job_request_from_event(&event).unwrap();
        assert_eq!(parsed.requester_id, keys.pubkey_hex());
        assert_eq!(parsed.created_at_ms, event.created_at * 1_000);
        assert_eq!(parsed.requirements, request.requirements);
        assert_eq!(parsed.tokens, request.tokens);

        let mut mismatched = request.clone();
        mismatched.requester_id = "other-requester".to_owned();
        assert!(job_request_to_event(&mismatched, &keys).is_err());

        let mut untrusted = sample_request(&NostrKeypair::generate_seeded(32));
        untrusted.requester_id = "untrusted".to_owned();
        untrusted.created_at_ms = 1;
        let bound_event = signed_event_at(
            &keys,
            KIND_MARKETPLACE_JOB_REQUEST,
            vec![],
            serde_json::to_string(&untrusted).unwrap(),
            777,
        );
        let bound = job_request_from_event(&bound_event).unwrap();
        assert_eq!(bound.requester_id, keys.pubkey_hex());
        assert_eq!(bound.created_at_ms, 777_000);

        let wrong_kind = signed_event_at(
            &keys,
            1,
            vec![],
            serde_json::to_string(&request).unwrap(),
            50,
        );
        assert!(job_request_from_event(&wrong_kind).is_err());
    }

    #[test]
    fn publish_and_poll_job_requests_skips_malformed_and_sorts() {
        let keys = NostrKeypair::generate_seeded(41);
        let pool = test_pool();

        let malformed =
            signed_event_at(&keys, KIND_MARKETPLACE_JOB_REQUEST, vec![], "not-json", 50);
        pool.publish(malformed).unwrap();

        let mut request_b = sample_request(&keys);
        request_b.job_id = "job-b".to_owned();
        let event_b = signed_event_at(
            &keys,
            KIND_MARKETPLACE_JOB_REQUEST,
            vec![],
            serde_json::to_string(&request_b).unwrap(),
            100,
        );
        pool.publish(event_b).unwrap();

        let mut request_a = sample_request(&keys);
        request_a.job_id = "job-a".to_owned();
        let event_a = signed_event_at(
            &keys,
            KIND_MARKETPLACE_JOB_REQUEST,
            vec![],
            serde_json::to_string(&request_a).unwrap(),
            300,
        );
        pool.publish(event_a).unwrap();

        let published = publish_job_request(&pool, &keys, &sample_request(&keys)).unwrap();
        assert_eq!(published.kind, KIND_MARKETPLACE_JOB_REQUEST);

        let polled = poll_job_requests(&pool).unwrap();
        assert_eq!(polled.len(), 3);
        assert_eq!(polled[0].1.job_id, "job-b");
        assert_eq!(polled[0].1.created_at_ms, 100_000);
        assert_eq!(polled[1].1.job_id, "job-a");
        assert_eq!(polled[1].1.created_at_ms, 300_000);
        assert_eq!(polled[2].1.job_id, "job-1");
        assert!(
            polled
                .iter()
                .all(|(ev, _)| ev.kind == KIND_MARKETPLACE_JOB_REQUEST)
        );
    }

    #[test]
    fn assignment_event_roundtrip_publish_and_poll() {
        let keys = NostrKeypair::generate_seeded(51);
        let pool = test_pool();
        let assignment = JobAssignment {
            job_id: "job-1".to_owned(),
            worker_id: NostrKeypair::generate_seeded(52).pubkey_hex(),
            quoted_cost_msats: 4_200,
            payment_rail: PaymentRail::Lightning,
            estimated_latency_ms: 123.5,
            composite_score: 0.875,
            alternatives: Vec::new(),
        };

        let event = assignment_to_event(&assignment, &keys, "job-event-id").unwrap();
        assert_eq!(event.kind, KIND_MARKETPLACE_JOB_ASSIGNMENT);
        assert_eq!(event.first_tag_value("job"), Some("job-1"));
        assert_eq!(event.first_tag_value("e"), Some("job-event-id"));
        assert_eq!(
            event.first_tag_value("p"),
            Some(assignment.worker_id.as_str())
        );
        assert_eq!(event.first_tag_value("price"), Some("4200"));
        assert_eq!(event.first_tag_value("rail"), Some("lightning"));
        assert_eq!(assignment_from_event(&event).unwrap(), assignment);

        let mut empty_job = assignment.clone();
        empty_job.job_id = "  ".to_owned();
        assert!(assignment_to_event(&empty_job, &keys, "job-event-id").is_err());
        assert!(assignment_to_event(&assignment, &keys, "").is_err());

        let wrong_kind = signed_event_at(
            &keys,
            1,
            vec![],
            serde_json::to_string(&assignment).unwrap(),
            50,
        );
        assert!(assignment_from_event(&wrong_kind).is_err());

        let published = publish_assignment(&pool, &keys, &assignment, "job-event-id").unwrap();
        assert_eq!(published.kind, KIND_MARKETPLACE_JOB_ASSIGNMENT);

        pool.publish(signed_event_at(
            &keys,
            KIND_MARKETPLACE_JOB_ASSIGNMENT,
            vec![],
            "not-json",
            60,
        ))
        .unwrap();

        let polled = poll_assignments(&pool).unwrap();
        assert_eq!(polled.len(), 1);
        assert_eq!(polled[0].1, assignment);
    }

    #[test]
    fn settlement_event_roundtrip_publish_poll_and_validation() {
        let keys = NostrKeypair::generate_seeded(61);
        let pool = test_pool();
        let record = SettlementRecord {
            job_id: "job-1".to_owned(),
            requester_id: NostrKeypair::generate_seeded(62).pubkey_hex(),
            worker_id: NostrKeypair::generate_seeded(63).pubkey_hex(),
            rail: PaymentRail::cashu("https://mint.example").unwrap(),
            settled_msats: 4_200,
            proof_reference: "nutzap-event-id".to_owned(),
            settled_at_ms: 1_000,
        };

        let event = settlement_to_event(&record, &keys).unwrap();
        assert_eq!(event.kind, KIND_MARKETPLACE_SETTLEMENT);
        assert_eq!(event.first_tag_value("job"), Some("job-1"));
        assert_eq!(event.first_tag_value("p"), Some(record.worker_id.as_str()));
        assert_eq!(
            event.first_tag_value("rail"),
            Some("cashu:https://mint.example")
        );
        assert_eq!(event.first_tag_value("amount"), Some("4200"));
        assert_eq!(event.first_tag_value("proof"), Some("nutzap-event-id"));
        assert_eq!(settlement_from_event(&event).unwrap(), record);

        let mut missing_proof = record.clone();
        missing_proof.proof_reference = String::new();
        assert!(settlement_to_event(&missing_proof, &keys).is_err());
        let bad_event = signed_event_at(
            &keys,
            KIND_MARKETPLACE_SETTLEMENT,
            vec![],
            serde_json::to_string(&missing_proof).unwrap(),
            90,
        );
        assert!(settlement_from_event(&bad_event).is_err());

        let published = publish_settlement(&pool, &keys, &record).unwrap();
        assert_eq!(published.kind, KIND_MARKETPLACE_SETTLEMENT);

        pool.publish(signed_event_at(
            &keys,
            KIND_MARKETPLACE_SETTLEMENT,
            vec![],
            "not-json",
            91,
        ))
        .unwrap();

        let polled = poll_settlements(&pool).unwrap();
        assert_eq!(polled.len(), 1);
        assert_eq!(polled[0].1, record);
    }
}
