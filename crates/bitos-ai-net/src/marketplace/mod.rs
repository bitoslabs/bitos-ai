//! Decentralized Compute Marketplace: worker registration, capability matching,
//! latency/price-aware budget scheduling, and Lightning/Cashu escrow settlement (T-11.2).

pub mod coordinator;
pub mod escrow;
pub mod iot_bridge;
pub mod protocol;
pub mod registry;
pub mod reputation;
pub mod scheduler;
pub mod settlement;
pub mod swarm;
pub mod types;

pub use coordinator::{JobReceipt, MarketplaceCoordinator};
pub use escrow::{
    EscrowLedger, SPLIT_REMAINDER_POLICY, SplitParticipant, SplitSettlement, SplitShare,
};
#[cfg(feature = "nostr")]
pub use iot_bridge::IotBridgeOutcome;
pub use iot_bridge::{
    IotBridge, IotBridgeDevice, IotBridgeResponse, IotReading, IotSensorSource, IotSettlement,
    SimulatedEsp32Sensor,
};
pub use registry::WorkerRegistry;
#[cfg(feature = "nostr")]
pub use reputation::build_reputation_label_event;
pub use reputation::{ReputationMetrics, ReputationPolicy};
pub use scheduler::{JobAssignment, MarketplaceScheduler, SchedulingWeights, WorkerQuote};
#[cfg(feature = "nostr-payments")]
pub use settlement::{
    HttpRequest, HttpResponse, LnbitsAdapter, NwcAdapter, NwcRelayTransport, PaymentHttpTransport,
};
pub use settlement::{
    MockPaymentAdapter, PaymentInvoice, PaymentReceipt, PaymentSettlementAdapter,
    PayoutInstruction, PayoutResult, RedactedCredential,
};
pub use swarm::{
    ChunkAssignment, ChunkStatus, ChunkSubmission, ChunkVerification, JobChunk, ParentJob,
    SwarmJob, SwarmProgress, SwarmStatus, swarm_checksum,
};
pub use types::{
    EscrowEntry, EscrowState, JobRequirements, MarketplaceJobRequest, PaymentRail, PricingUnit,
    SERVICE_DATA_RELAY, SERVICE_EMBEDDING, SERVICE_FILE_TRANSFORM, SERVICE_GENERAL_COMPUTE,
    SERVICE_IMAGE_GEN, SERVICE_IOT_SENSOR, SERVICE_LLM_INFERENCE, SERVICE_OCR, SERVICE_SCRAPE,
    SERVICE_TRANSCRIBE, ServiceMode, ServicePricing, SettlementRecord, TokenEstimate,
    WorkerProfile, WorkerStatus,
};

#[cfg(feature = "nostr")]
pub use protocol::{
    KIND_MARKETPLACE_JOB_ASSIGNMENT, KIND_MARKETPLACE_JOB_REQUEST, KIND_MARKETPLACE_SETTLEMENT,
    KIND_MARKETPLACE_WORKER, MARKETPLACE_WORKER_D_TAG, assignment_from_event, assignment_to_event,
    discover_worker_profiles, job_request_from_event, job_request_to_event, poll_assignments,
    poll_job_requests, poll_settlements, publish_assignment, publish_job_request,
    publish_settlement, publish_worker_profile, settlement_from_event, settlement_to_event,
    worker_profile_from_event, worker_profile_to_event,
};

#[cfg(all(test, feature = "nostr"))]
mod tests {
    use super::*;
    use crate::nostr::keys::NostrKeypair;
    use crate::nostr::relay_pool::{InMemoryRelayBus, RelayPool};

    #[test]
    #[allow(clippy::too_many_lines)]
    fn nostr_discovered_worker_routes_job_and_announces_settlement() {
        let bus = InMemoryRelayBus::new();
        let relays = vec!["wss://relay.bitos.local".to_owned()];
        let worker_keys = NostrKeypair::generate_seeded(11);
        let requester_keys = NostrKeypair::generate_seeded(22);
        let coordinator_keys = NostrKeypair::generate_seeded(33);

        let worker_profile = WorkerProfile {
            worker_id: worker_keys.pubkey_hex(),
            models: vec!["bitos-nano".to_owned()],
            quantizations: vec!["q8".to_owned()],
            vram_mb: 16_384,
            ram_mb: 32_768,
            compute_score: 50.0,
            latency_ms: 150.0,
            price_msats_per_1k_tokens: 100,
            payment_rails: vec![PaymentRail::Lightning],
            status: WorkerStatus::Available,
            updated_at_ms: 0,
            reliability_bps: 9_000,
            service_types: vec![SERVICE_LLM_INFERENCE.to_owned()],
            mode: ServiceMode::Paid,
            pricing: ServicePricing::per_1k_tokens(100),
            hardware_class: "cpu-x86".to_owned(),
        };

        let publisher_pool = RelayPool::new(relays.clone(), bus.clone()).unwrap();
        publish_worker_profile(&publisher_pool, &worker_keys, &worker_profile).unwrap();

        // A coordinator with a fresh relay pool discovers the published worker offer.
        let discovery_pool = RelayPool::new(relays, bus).unwrap();
        let discovered = discover_worker_profiles(&discovery_pool).unwrap();
        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].worker_id, worker_profile.worker_id);

        let mut coordinator = MarketplaceCoordinator::with_defaults();
        for profile in discovered {
            coordinator.register_worker(profile).unwrap();
        }
        let requester_id = requester_keys.pubkey_hex();
        let rail = PaymentRail::Lightning;
        coordinator.deposit(&requester_id, &rail, 5_000).unwrap();

        let request = MarketplaceJobRequest {
            job_id: "job-nostr-1".to_owned(),
            requester_id: requester_id.clone(),
            requirements: JobRequirements {
                model: "bitos-nano".to_owned(),
                quantization: Some("q8".to_owned()),
                min_vram_mb: 8_192,
                max_latency_ms: Some(500),
                max_price_msats_per_1k_tokens: Some(150),
                min_compute_score: Some(20.0),
            },
            tokens: TokenEstimate {
                input_tokens: 1_000,
                max_output_tokens: 1_000,
            },
            max_budget_msats: 500,
            payment_rail: rail.clone(),
            max_wait_ms: Some(5_000),
            created_at_ms: 0,
        };

        let request_event =
            publish_job_request(&publisher_pool, &requester_keys, &request).unwrap();
        let polled_requests = poll_job_requests(&publisher_pool).unwrap();
        assert_eq!(polled_requests.len(), 1);
        assert_eq!(polled_requests[0].0.id, request_event.id);
        let decoded_request = &polled_requests[0].1;
        assert_eq!(decoded_request.job_id, request.job_id);
        assert_eq!(decoded_request.requester_id, request.requester_id);
        assert_eq!(decoded_request.requirements, request.requirements);
        assert_eq!(decoded_request.tokens, request.tokens);
        assert_eq!(decoded_request.max_budget_msats, request.max_budget_msats);
        assert_eq!(decoded_request.payment_rail, request.payment_rail);
        assert_eq!(
            decoded_request.created_at_ms,
            polled_requests[0].0.created_at.saturating_mul(1_000)
        );

        let receipt = coordinator
            .submit_job(&polled_requests[0].1, 1_000)
            .unwrap();
        assert_eq!(receipt.assignment.worker_id, worker_keys.pubkey_hex());
        assert_eq!(receipt.assignment.quoted_cost_msats, 200);

        let assignment_event = publish_assignment(
            &publisher_pool,
            &coordinator_keys,
            &receipt.assignment,
            &request_event.id,
        )
        .unwrap();
        let polled_assignments = poll_assignments(&publisher_pool).unwrap();
        assert_eq!(polled_assignments.len(), 1);
        assert_eq!(polled_assignments[0].0.id, assignment_event.id);
        assert_eq!(polled_assignments[0].1, receipt.assignment);

        let settlement = coordinator
            .complete_job(
                "job-nostr-1",
                200,
                145.0,
                &format!("zap:{}", assignment_event.id),
                2_000,
            )
            .unwrap();
        let settlement_event =
            publish_settlement(&publisher_pool, &coordinator_keys, &settlement).unwrap();
        let polled_settlements = poll_settlements(&publisher_pool).unwrap();
        assert_eq!(polled_settlements.len(), 1);
        assert_eq!(polled_settlements[0].0.id, settlement_event.id);
        assert_eq!(polled_settlements[0].1, settlement);
        assert_eq!(
            coordinator
                .escrow()
                .available_msats(&worker_keys.pubkey_hex(), &rail),
            200
        );
    }
}
