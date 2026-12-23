//! Nostr control plane: NIP-01 relays, NIP-19 keys, NIP-90 DVM jobs, NIP-44 E2EE,
//! node discovery, Blossom, and Lightning/Cashu payments (EPIC-09).

#[cfg(feature = "nostr")]
pub mod agent_model;
#[cfg(feature = "nostr")]
pub mod agent_tool;
#[cfg(feature = "nostr")]
pub mod blossom;
#[cfg(feature = "nostr")]
pub mod discovery;
#[cfg(feature = "nostr")]
pub mod dvm;
#[cfg(feature = "nostr")]
pub mod event;
#[cfg(feature = "nostr")]
pub mod hub;
#[cfg(feature = "nostr")]
pub mod incentives;
#[cfg(feature = "nostr")]
pub mod keys;
#[cfg(feature = "nostr")]
pub mod nip44;
#[cfg(feature = "nostr")]
pub mod relay_pool;
#[cfg(feature = "nostr-ws")]
pub mod ws_transport;

#[cfg(feature = "nostr")]
pub use agent_model::{DEFAULT_NOSTR_AGENT_MAX_POLLS, NostrAgentModel};
#[cfg(feature = "nostr")]
pub use agent_tool::NostrTool;
#[cfg(feature = "nostr")]
pub use blossom::{
    BlobDescriptor, BlossomClient, BlossomRetryPolicy, BlossomTransport, HttpBlossomTransport,
    HttpRangeChunk, InMemoryBlossomStore, KIND_BLOSSOM_BLOB_REF, fetch_http_range, sha256_hex,
};
#[cfg(feature = "nostr")]
pub use discovery::{
    CapabilityQuery, CapabilityRegistry, KIND_NODE_CAPABILITY, NODE_CAPABILITY_D_TAG,
    NodeCapability, NodeStatus,
};
#[cfg(feature = "nostr")]
pub use dvm::{
    DvmClient, DvmFeedback, DvmKinds, DvmProvider, DvmResult, DvmTextRequest,
    KIND_DVM_JOB_FEEDBACK, KIND_DVM_TEXT_GEN_REQUEST, KIND_DVM_TEXT_GEN_RESULT,
};
#[cfg(feature = "nostr")]
pub use event::{NostrEvent, NostrFilter};
#[cfg(feature = "nostr")]
pub use hub::{
    ArtifactFile, HubArtifactKind, HubArtifactManifest, HubClient, HubQuery, KIND_HUB_MANIFEST,
    PulledArtifact,
};
#[cfg(feature = "nostr")]
pub use incentives::{
    CashuNutzap, CashuTokenProof, GateDecision, GatePolicy, KIND_CASHU_NUTZAP, KIND_NIP32_LABEL,
    KIND_ZAP_RECEIPT, KIND_ZAP_REQUEST, ProviderGate, REPUTATION_NAMESPACE, ReputationRegistry,
    ReputationSummary, ZapReceipt, leading_zero_bits, mine_nip13_event, verify_nip13_pow,
};
#[cfg(feature = "nostr")]
pub use keys::NostrKeypair;
#[cfg(feature = "nostr")]
pub use nip44::{
    NIP44_VERSION, Nip44Cipher, calc_padded_len, derive_conversation_key, validate_nip44_pubkey,
    x25519, x25519_pubkey,
};
#[cfg(feature = "nostr")]
pub use relay_pool::{
    EventDeduplicator, InMemoryRelayBus, ReconnectPolicy, RelayHealth, RelayPool, RelayStatus,
    RelayTransport,
};
#[cfg(feature = "nostr-ws")]
pub use ws_transport::WebSocketRelayTransport;

/// Configuration for the Nostr control plane.
#[derive(Debug, Clone)]
pub struct NostrConfig {
    pub relays: Vec<String>,
    pub dvm_kind_request: u16,
    pub dvm_kind_result: u16,
    pub dvm_kind_feedback: u16,
    pub require_nip44_encryption: bool,
}

#[cfg(all(test, feature = "nostr"))]
mod tests {
    use bitos_ai_infer::{GenerationEngine, SamplingConfig};
    use bitos_ai_model::{ModelConfig, TransformerLM};
    use bitos_ai_tokenizer::{ByteLevelTokenizer, Tokenizer};

    use super::*;

    #[test]
    fn nip19_npub_nsec_roundtrip_and_debug_redacts_secret() {
        let keys = NostrKeypair::generate_seeded(42);
        let npub = keys.npub().unwrap();
        let nsec = keys.nsec().unwrap();

        assert!(npub.starts_with("npub1"));
        assert!(nsec.starts_with("nsec1"));

        let restored = NostrKeypair::from_nsec(&nsec).unwrap();
        assert_eq!(restored.pubkey_hex(), keys.pubkey_hex());
        assert_eq!(NostrKeypair::decode_npub(&npub).unwrap(), keys.node_id().0);

        // Rule #13: Debug output must never leak nsec or raw secret bytes.
        let dbg = format!("{keys:?}");
        assert!(dbg.contains("[REDACTED]"));
        assert!(!dbg.contains(&nsec));
    }

    #[test]
    fn relay_pool_deduplicates_events_and_backs_off_exponentially() {
        let bus = InMemoryRelayBus::new();
        let mut pool = RelayPool::new(
            vec![
                "wss://relay.damus.io".to_owned(),
                "wss://nos.lol".to_owned(),
            ],
            bus,
        )
        .unwrap();

        let d0 = pool.record_disconnect("wss://relay.damus.io").unwrap();
        let d1 = pool.record_disconnect("wss://relay.damus.io").unwrap();
        assert_eq!(d0, 500);
        assert_eq!(d1, 1000);
        let health = pool.relay_health();
        assert_eq!(health.len(), 2);
        assert!(health[0].is_backoff(), "health={health:?}");
        assert_eq!(health[0].consecutive_failures, 1);
        assert!(health[1].is_connected(), "health={health:?}");
        assert_eq!(pool.connected_relay_count(), 1);
        pool.mark_connected("wss://relay.damus.io");
        assert_eq!(pool.relays()[0].1, RelayStatus::Connected);
        assert_eq!(pool.connected_relay_count(), 2);

        let keys = NostrKeypair::generate_seeded(7);
        let ev = NostrEvent::new_signed(&keys, 1, Vec::new(), "hello nostr").unwrap();
        pool.publish(ev.clone()).unwrap();
        pool.publish(ev).unwrap(); // duplicate delivery

        let first = pool.poll_unique(&NostrFilter::default()).unwrap();
        let second = pool.poll_unique(&NostrFilter::default()).unwrap();
        assert_eq!(first.len(), 1);
        assert_eq!(second.len(), 0);
    }

    #[test]
    fn relay_pool_surfaces_transport_relay_health() {
        struct HealthTransport;

        impl RelayTransport for HealthTransport {
            fn publish(&self, _event: NostrEvent) -> crate::error::NetResult<()> {
                Ok(())
            }

            fn query(&self, _filter: &NostrFilter) -> crate::error::NetResult<Vec<NostrEvent>> {
                Ok(Vec::new())
            }

            fn relay_health(&self) -> Vec<RelayHealth> {
                vec![RelayHealth {
                    url: "wss://tracked.example".to_owned(),
                    status: RelayStatus::Backoff { attempt: 2 },
                    consecutive_failures: 3,
                    last_error: Some("connect refused".to_owned()),
                }]
            }
        }

        let pool =
            RelayPool::new(vec!["wss://tracked.example".to_owned()], HealthTransport).unwrap();
        let health = pool.relay_health();
        assert_eq!(health.len(), 1);
        assert_eq!(health[0].consecutive_failures, 3);
        assert_eq!(health[0].last_error.as_deref(), Some("connect refused"));
        assert_eq!(pool.connected_relay_count(), 0);
    }

    #[test]
    fn two_nodes_exchange_ai_prompt_and_streaming_dvm_response() {
        let bus = InMemoryRelayBus::new();
        let relays = vec!["wss://relay.bitos.local".to_owned()];

        let client_keys = NostrKeypair::generate_seeded(101);
        let provider_keys = NostrKeypair::generate_seeded(202);
        let provider_pk = provider_keys.pubkey_hex();

        let client = DvmClient::new(
            client_keys,
            RelayPool::new(relays.clone(), bus.clone()).unwrap(),
        );
        let provider = DvmProvider::new(provider_keys, RelayPool::new(relays, bus).unwrap());

        // Real TransformerLM + ByteLevelTokenizer running on the provider node.
        let tok = ByteLevelTokenizer::new();
        let cfg = ModelConfig {
            vocab_size: tok.vocab_size(),
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 64,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        let model = TransformerLM::new(cfg, 42).unwrap();
        let engine = GenerationEngine::new(&model, &tok);

        // 1. Client submits NIP-90 kind: 5050 AI job with Lao + EN prompt.
        let req_id = client
            .submit_text_job(
                "ສະບາຍດີ BitOS",
                Some("bitos-nano"),
                Some(4),
                Some(&provider_pk),
            )
            .unwrap();

        // 2. Provider polls request, runs real inference, emits kind: 7000 feedback + kind: 6050 result.
        let pending = provider.poll_requests().unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].prompt, "ສະບາຍດີ BitOS");

        let expected_output = provider
            .process_request(&pending[0], |req| {
                let sampling = SamplingConfig::greedy(req.max_tokens.unwrap_or(4));
                let out = engine.generate(&req.prompt, &sampling)?;
                Ok(out.text)
            })
            .unwrap();

        // 3. Client receives both streaming feedback (kind: 7000) and final result (kind: 6050).
        let (feedbacks, results) = client.poll_responses(&req_id).unwrap();
        assert_eq!(feedbacks.len(), 2);
        assert_eq!(feedbacks[0].status, "processing");
        assert_eq!(feedbacks[1].status, "partial");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].request_id, req_id);
        assert_eq!(results[0].output_text, expected_output);
    }

    #[test]
    fn nip44_x25519_e2ee_matches_rfc7748_and_protects_private_ai_prompts() {
        // 1. Official RFC 7748 Section 6.1 X25519 Diffie-Hellman test vector.
        let alice_priv: [u8; 32] = [
            0x77, 0x07, 0x6d, 0x0a, 0x73, 0x18, 0xa5, 0x7d, 0x3c, 0x16, 0xc1, 0x72, 0x51, 0xb2,
            0x66, 0x45, 0xdf, 0x4c, 0x2f, 0x87, 0xeb, 0xc0, 0x99, 0x2a, 0xb1, 0x77, 0xfb, 0xa5,
            0x1d, 0xb9, 0x2c, 0x2a,
        ];
        let bob_pub: [u8; 32] = [
            0xde, 0x9e, 0xdb, 0x7d, 0x7b, 0x7d, 0xc1, 0xb4, 0xd3, 0x5b, 0x61, 0xc2, 0xec, 0xe4,
            0x35, 0x37, 0x3f, 0x83, 0x43, 0xc8, 0x5b, 0x78, 0x67, 0x4d, 0xad, 0xfc, 0x7e, 0x14,
            0x6f, 0x88, 0x2b, 0x4f,
        ];
        let expected_shared: [u8; 32] = [
            0x4a, 0x5d, 0x9d, 0x5b, 0xa4, 0xce, 0x2d, 0xe1, 0x72, 0x8e, 0x3b, 0xf4, 0x80, 0x35,
            0x0f, 0x25, 0xe0, 0x7e, 0x21, 0xc9, 0x47, 0xd1, 0x9e, 0x33, 0x76, 0xf0, 0x9b, 0x3c,
            0x1e, 0x16, 0x17, 0x42,
        ];
        assert_eq!(x25519(&alice_priv, &bob_pub), expected_shared);

        // 2. End-to-end encrypted private multilingual prompt between client & provider.
        let client = NostrKeypair::generate_seeded(11);
        let provider = NostrKeypair::generate_seeded(22);
        let eavesdropper = NostrKeypair::generate_seeded(33);

        let client_cipher = Nip44Cipher::between(&client, &x25519_pubkey(&provider));
        let provider_cipher = Nip44Cipher::between(&provider, &x25519_pubkey(&client));
        let attacker_cipher = Nip44Cipher::between(&eavesdropper, &x25519_pubkey(&client));

        let secret_prompt = "ความลับ: ສະບາຍດີ Private medical diagnosis";
        let nonce = [0x42u8; 32];
        let ciphertext = client_cipher
            .encrypt_with_nonce(secret_prompt, &nonce)
            .unwrap();

        // Relay only sees opaque Base64 ciphertext.
        assert!(!ciphertext.contains("Private"));
        assert!(!ciphertext.contains("ສະບາຍດີ"));

        // Target provider decrypts losslessly.
        assert_eq!(provider_cipher.decrypt(&ciphertext).unwrap(), secret_prompt);

        // Eavesdropper cannot decrypt (HMAC failure).
        assert!(attacker_cipher.decrypt(&ciphertext).is_err());

        // Tampered ciphertext fails HMAC verification.
        let mut tampered = ciphertext.into_bytes();
        let last_non_pad = tampered.len() - 4;
        tampered[last_non_pad] = if tampered[last_non_pad] == b'A' {
            b'B'
        } else {
            b'A'
        };
        let tampered_str = String::from_utf8(tampered).unwrap();
        assert!(provider_cipher.decrypt(&tampered_str).is_err());
    }

    #[test]
    fn capability_registry_discovers_and_ranks_active_providers() {
        let bus = InMemoryRelayBus::new();
        let relays = vec!["wss://relay.bitos.local".to_owned()];

        let pi_keys = NostrKeypair::generate_seeded(301);
        let gpu_keys = NostrKeypair::generate_seeded(302);
        let offline_keys = NostrKeypair::generate_seeded(303);

        let publisher =
            CapabilityRegistry::new(RelayPool::new(relays.clone(), bus.clone()).unwrap());
        let client = CapabilityRegistry::new(RelayPool::new(relays, bus).unwrap());

        publisher
            .publish(
                &pi_keys,
                &NodeCapability {
                    node_pubkey: pi_keys.pubkey_hex(),
                    models: vec!["bitos-nano-q4".to_owned()],
                    quantizations: vec!["Q4_0".to_owned()],
                    vram_mb: 0,
                    ram_mb: 8_192,
                    price_msats_per_1k_tokens: 10,
                    p2p_ticket: Some("quic://pi-node".to_owned()),
                    x25519_pubkey_hex: None,
                    status: NodeStatus::IdleOnly,
                    updated_at: 0,
                    service_types: vec!["llm-inference".to_owned()],
                    mode: crate::marketplace::types::ServiceMode::Paid,
                    pricing: crate::marketplace::types::ServicePricing::per_1k_tokens(10),
                    hardware_class: "cpu-x86".to_owned(),
                },
            )
            .unwrap();
        publisher
            .publish(
                &gpu_keys,
                &NodeCapability {
                    node_pubkey: gpu_keys.pubkey_hex(),
                    models: vec!["bitos-nano-q4".to_owned(), "qwen2.5-7b".to_owned()],
                    quantizations: vec!["Q8_0".to_owned(), "Q4_0".to_owned()],
                    vram_mb: 24_576,
                    ram_mb: 65_536,
                    price_msats_per_1k_tokens: 50,
                    p2p_ticket: Some("quic://gpu-node".to_owned()),
                    x25519_pubkey_hex: None,
                    status: NodeStatus::Online,
                    updated_at: 0,
                    service_types: vec!["llm-inference".to_owned()],
                    mode: crate::marketplace::types::ServiceMode::Paid,
                    pricing: crate::marketplace::types::ServicePricing::per_1k_tokens(50),
                    hardware_class: "cpu-x86".to_owned(),
                },
            )
            .unwrap();
        publisher
            .publish(
                &offline_keys,
                &NodeCapability {
                    node_pubkey: offline_keys.pubkey_hex(),
                    models: vec!["bitos-nano-q4".to_owned()],
                    quantizations: vec!["Q4_0".to_owned()],
                    vram_mb: 8_192,
                    ram_mb: 16_384,
                    price_msats_per_1k_tokens: 0,
                    p2p_ticket: None,
                    x25519_pubkey_hex: None,
                    status: NodeStatus::Offline,
                    updated_at: 0,
                    service_types: vec!["llm-inference".to_owned()],
                    mode: crate::marketplace::types::ServiceMode::Paid,
                    pricing: crate::marketplace::types::ServicePricing::per_1k_tokens(0),
                    hardware_class: "cpu-x86".to_owned(),
                },
            )
            .unwrap();

        let query = CapabilityQuery {
            model: Some("bitos-nano-q4".to_owned()),
            quantization: Some("Q4_0".to_owned()),
            max_price_msats: Some(100),
            min_vram_mb: None,
            only_available: true,
            ..CapabilityQuery::default()
        };
        let providers = client.discover(&query).unwrap();
        assert_eq!(providers.len(), 2);
        // Cheapest available provider (Pi IdleOnly @ 10 msats) ranks first.
        assert_eq!(providers[0].node_pubkey, pi_keys.pubkey_hex());
        assert_eq!(providers[1].node_pubkey, gpu_keys.pubkey_hex());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn generalized_capabilities_advertise_filter_and_parse_legacy_records() {
        use crate::marketplace::types::{
            PricingUnit, SERVICE_IOT_SENSOR, SERVICE_LLM_INFERENCE, ServiceMode, ServicePricing,
        };

        let bus = InMemoryRelayBus::new();
        let relays = vec!["wss://relay.bitos.local".to_owned()];
        let publisher =
            CapabilityRegistry::new(RelayPool::new(relays.clone(), bus.clone()).unwrap());

        let ai_keys = NostrKeypair::generate_seeded(311);
        let free_keys = NostrKeypair::generate_seeded(312);
        let iot_keys = NostrKeypair::generate_seeded(313);

        let ai = NodeCapability {
            node_pubkey: ai_keys.pubkey_hex(),
            models: vec!["bitos-nano".to_owned()],
            quantizations: vec!["q4".to_owned()],
            vram_mb: 8_192,
            ram_mb: 16_384,
            price_msats_per_1k_tokens: 25,
            p2p_ticket: None,
            x25519_pubkey_hex: None,
            status: NodeStatus::Online,
            updated_at: 0,
            service_types: vec![SERVICE_LLM_INFERENCE.to_owned()],
            mode: ServiceMode::Paid,
            pricing: ServicePricing::per_1k_tokens(25),
            hardware_class: "gpu-cuda".to_owned(),
        };
        let free = NodeCapability {
            node_pubkey: free_keys.pubkey_hex(),
            models: vec!["bitos-nano".to_owned()],
            quantizations: vec!["q4".to_owned()],
            vram_mb: 0,
            ram_mb: 8_192,
            price_msats_per_1k_tokens: 0,
            p2p_ticket: None,
            x25519_pubkey_hex: None,
            status: NodeStatus::IdleOnly,
            updated_at: 0,
            service_types: vec![
                SERVICE_LLM_INFERENCE.to_owned(),
                "general-compute".to_owned(),
            ],
            mode: ServiceMode::Free,
            pricing: ServicePricing::free(),
            hardware_class: "apple-m1".to_owned(),
        };
        let iot = NodeCapability {
            node_pubkey: iot_keys.pubkey_hex(),
            models: Vec::new(),
            quantizations: Vec::new(),
            vram_mb: 0,
            ram_mb: 320,
            price_msats_per_1k_tokens: 0,
            p2p_ticket: None,
            x25519_pubkey_hex: None,
            status: NodeStatus::Online,
            updated_at: 0,
            service_types: vec![SERVICE_IOT_SENSOR.to_owned()],
            mode: ServiceMode::Free,
            pricing: ServicePricing::free(),
            hardware_class: "esp32".to_owned(),
        };
        for (keys, cap) in [(&ai_keys, &ai), (&free_keys, &free), (&iot_keys, &iot)] {
            let ev = publisher.publish(keys, cap).unwrap();
            assert_ne!(ev, "");
        }

        let client_for =
            || CapabilityRegistry::new(RelayPool::new(relays.clone(), bus.clone()).unwrap());
        let all = client_for().discover(&CapabilityQuery::default()).unwrap();
        assert_eq!(all.len(), 3);

        let iot_only = client_for()
            .discover(&CapabilityQuery {
                service: Some(SERVICE_IOT_SENSOR.to_owned()),
                mode: Some(ServiceMode::Free),
                hardware_class: Some("esp32".to_owned()),
                ..CapabilityQuery::default()
            })
            .unwrap();
        assert_eq!(iot_only.len(), 1);
        assert_eq!(iot_only[0].hardware_class, "esp32");
        assert_eq!(iot_only[0].pricing.unit, PricingUnit::Free);

        let free_llm = client_for()
            .discover(&CapabilityQuery {
                service: Some(SERVICE_LLM_INFERENCE.to_owned()),
                mode: Some(ServiceMode::Free),
                max_price_msats: Some(0),
                ..CapabilityQuery::default()
            })
            .unwrap();
        assert_eq!(free_llm.len(), 1);
        assert_eq!(free_llm[0].node_pubkey, free_keys.pubkey_hex());

        // Legacy kind:31990 content without generalized fields remains parseable.
        let legacy_keys = NostrKeypair::generate_seeded(314);
        let legacy_json = format!(
            r#"{{"node_pubkey":"{}","models":["old-model"],"quantizations":["q8"],"vram_mb":0,"ram_mb":8192,"price_msats_per_1k_tokens":7,"status":"online","updated_at":0}}"#,
            legacy_keys.pubkey_hex()
        );
        let legacy_event =
            NostrEvent::new_signed(&legacy_keys, KIND_NODE_CAPABILITY, Vec::new(), legacy_json)
                .unwrap();
        let parsed = NodeCapability::from_event(&legacy_event).unwrap();
        assert_eq!(parsed.service_types, vec![SERVICE_LLM_INFERENCE.to_owned()]);
        assert_eq!(parsed.mode, ServiceMode::Paid);
        assert_eq!(parsed.pricing, ServicePricing::per_1k_tokens(7));
        assert_eq!(parsed.hardware_class, "cpu-x86");
    }

    #[test]
    fn blossom_downloads_by_nostr_sha256_ref_and_rejects_corruption() {
        let store = InMemoryBlossomStore::new("http://blossom.bitos.local");
        let client = BlossomClient::new(store.clone());
        let publisher_keys = NostrKeypair::generate_seeded(404);

        let fake_safetensors = b"SAFETENSORS_WEIGHTS_PAYLOAD_BITOS_V1_LAO_THAI_EN";
        let desc = client
            .upload(fake_safetensors, "application/octet-stream")
            .unwrap();
        assert_eq!(desc.sha256, sha256_hex(fake_safetensors));

        // Publish Nostr event referencing the blob strictly by SHA-256 (ADR-004).
        let ref_event = desc
            .to_nostr_ref_event(&publisher_keys, "bitos-nano-v1.safetensors")
            .unwrap();
        let parsed_desc = BlobDescriptor::from_nostr_ref_event(&ref_event).unwrap();
        assert_eq!(parsed_desc.sha256, desc.sha256);

        // Verified download succeeds and matches byte-for-byte.
        let downloaded = client.download_verified(&parsed_desc.sha256).unwrap();
        assert_eq!(downloaded, fake_safetensors);

        // Corrupt 1 byte in Blossom storage -> integrity verification must reject it.
        store.corrupt_blob_for_test(&parsed_desc.sha256);
        assert!(client.download_verified(&parsed_desc.sha256).is_err());
    }

    #[test]
    fn hub_publishes_searches_pulls_and_verifies_models_and_datasets_by_id_or_hash() {
        let relay_bus = InMemoryRelayBus::new();
        let blossom_store = InMemoryBlossomStore::new("http://blossom.bitos.local");
        let relays = vec!["wss://relay.bitos.local".to_owned()];

        let publisher_keys = NostrKeypair::generate_seeded(505);
        let publisher = HubClient::new(
            RelayPool::new(relays.clone(), relay_bus.clone()).unwrap(),
            BlossomClient::new(blossom_store.clone()),
        );

        let model_weights = b"BITOS_NANO_Q4_WEIGHTS_EN_TH_LO_V1";
        let tokenizer_json = br#"{"format":"bitos-bpe-v1","vocab":32000}"#;
        let published_model = publisher
            .publish(
                &publisher_keys,
                HubArtifactManifest {
                    id: "bitos/nano-en-th-lo".to_owned(),
                    kind: HubArtifactKind::Model,
                    version: "1.0.0".to_owned(),
                    license: "Apache-2.0".to_owned(),
                    provenance: "Trained on open EN/TH/LO web + code corpus".to_owned(),
                    languages: vec!["en".to_owned(), "th".to_owned(), "lo".to_owned()],
                    tags: vec!["q4_0".to_owned(), "edge".to_owned()],
                    files: Vec::new(),
                    publisher_pubkey: String::new(),
                    updated_at: 0,
                },
                &[
                    (
                        "model.safetensors",
                        "application/octet-stream",
                        model_weights,
                    ),
                    ("tokenizer.json", "application/json", tokenizer_json),
                ],
            )
            .unwrap();
        assert_eq!(published_model.files.len(), 2);

        let dataset_bytes = b"BITOS_SHARD_LAO_THAI_CLEAN_V1";
        let published_ds = publisher
            .publish(
                &publisher_keys,
                HubArtifactManifest {
                    id: "bitos/lao-thai-corpus".to_owned(),
                    kind: HubArtifactKind::Dataset,
                    version: "0.2.0".to_owned(),
                    license: "CC-BY-4.0".to_owned(),
                    provenance: "Curated public Lao & Thai Wikipedia + Nostr WoT".to_owned(),
                    languages: vec!["lo".to_owned(), "th".to_owned()],
                    tags: vec!["pretrain".to_owned()],
                    files: Vec::new(),
                    publisher_pubkey: String::new(),
                    updated_at: 0,
                },
                &[("train-000.bin", "application/octet-stream", dataset_bytes)],
            )
            .unwrap();

        // Search by language=lo + kind=Model.
        let reader_a = HubClient::new(
            RelayPool::new(relays.clone(), relay_bus.clone()).unwrap(),
            BlossomClient::new(blossom_store.clone()),
        );
        let found_models = reader_a
            .search(&HubQuery {
                kind: Some(HubArtifactKind::Model),
                language: Some("lo".to_owned()),
                ..HubQuery::default()
            })
            .unwrap();
        assert_eq!(found_models.len(), 1);
        assert_eq!(found_models[0].id, "bitos/nano-en-th-lo");

        // Pull model by ID and verify exact bytes.
        let reader_b = HubClient::new(
            RelayPool::new(relays.clone(), relay_bus.clone()).unwrap(),
            BlossomClient::new(blossom_store.clone()),
        );
        let pulled = reader_b.pull_verified("bitos/nano-en-th-lo").unwrap();
        assert_eq!(pulled.manifest.license, "Apache-2.0");
        assert_eq!(pulled.files.len(), 2);
        assert_eq!(pulled.files[0].1, model_weights);
        assert_eq!(pulled.files[1].1, tokenizer_json);

        // Pull dataset by SHA-256 hash.
        let reader_c = HubClient::new(
            RelayPool::new(relays.clone(), relay_bus.clone()).unwrap(),
            BlossomClient::new(blossom_store.clone()),
        );
        let ds_hash = &published_ds.files[0].sha256;
        let pulled_ds = reader_c.pull_verified(ds_hash).unwrap();
        assert_eq!(pulled_ds.manifest.id, "bitos/lao-thai-corpus");
        assert_eq!(pulled_ds.files[0].1, dataset_bytes);

        // Corrupt dataset blob -> verified pull must reject corrupted SHA-256 payload.
        blossom_store.corrupt_blob_for_test(ds_hash);
        let reader_d = HubClient::new(
            RelayPool::new(relays, relay_bus).unwrap(),
            BlossomClient::new(blossom_store),
        );
        let err = reader_d.pull_verified(ds_hash).unwrap_err();
        assert!(err.to_string().contains("SHA-256 integrity mismatch"));
    }

    #[test]
    fn incentives_gate_enforces_nip13_pow_nip57_zap_nip61_cashu_and_nip32_reputation() {
        let provider_keys = NostrKeypair::generate_seeded(601);
        let client_keys = NostrKeypair::generate_seeded(602);
        let ln_keys = NostrKeypair::generate_seeded(603);
        let provider_pk = provider_keys.pubkey_hex();

        let mut gate = ProviderGate::new(GatePolicy {
            provider_pubkey: provider_pk.clone(),
            min_pow_bits: Some(8),
            min_payment_msats: 5_000, // 5 sats
            trusted_mints: vec!["https://mint.bitos.ai".to_owned()],
        });

        // 1. Unpaid request without PoW -> Rejected.
        let unmined =
            NostrEvent::new_signed(&client_keys, 5050, Vec::new(), "free prompt").unwrap();
        if leading_zero_bits(&unmined.id) < 8 {
            assert!(matches!(
                gate.evaluate(&unmined, None).unwrap(),
                GateDecision::Rejected { .. }
            ));
        }

        // 2. NIP-13 PoW mined request (8 leading zero bits) -> AcceptedPow!
        let mined = mine_nip13_event(&client_keys, 5050, &[], "pow prompt", 8, 50_000).unwrap();
        assert!(verify_nip13_pow(&mined, 8).unwrap());
        assert!(matches!(
            gate.evaluate(&mined, None).unwrap(),
            GateDecision::AcceptedPow { bits } if bits >= 8
        ));

        // 3. NIP-57 Lightning Zap receipt (10 sats = 10,000 msats) -> AcceptedZap, replay rejected!
        let job_zap = NostrEvent::new_signed(&client_keys, 5050, Vec::new(), "zap prompt").unwrap();
        let zap_ev = ZapReceipt::create_signed(
            &ln_keys,
            &provider_pk,
            10_000,
            "lnbc100n1bitos",
            Some(&job_zap.id),
        )
        .unwrap();
        assert_eq!(
            gate.evaluate(&job_zap, Some(&zap_ev)).unwrap(),
            GateDecision::AcceptedZap { msats: 10_000 }
        );
        assert!(matches!(
            gate.evaluate(&job_zap, Some(&zap_ev)).unwrap(),
            GateDecision::Rejected { .. }
        ));

        // 4. NIP-61 Cashu Nutzap (8 sats) -> AcceptedCashu, double-spend rejected!
        let job_cashu =
            NostrEvent::new_signed(&client_keys, 5050, Vec::new(), "cashu prompt").unwrap();
        let proofs = vec![CashuTokenProof {
            id: "00ad268c4d1f5826".into(),
            amount_sats: 8,
            secret: "unique_secret_token_1".into(),
            c_hex: "02abcd".into(),
        }];
        let nutzap_ev = CashuNutzap::create_signed(
            &client_keys,
            "https://mint.bitos.ai",
            &provider_pk,
            Some(&job_cashu.id),
            &proofs,
        )
        .unwrap();
        assert_eq!(
            gate.evaluate(&job_cashu, Some(&nutzap_ev)).unwrap(),
            GateDecision::AcceptedCashu {
                sats: 8,
                mint: "https://mint.bitos.ai".into()
            }
        );
        assert!(matches!(
            gate.evaluate(&job_cashu, Some(&nutzap_ev)).unwrap(),
            GateDecision::Rejected { .. }
        ));

        // 5. NIP-32 Worker Reputation labels aggregate cleanly across raters.
        let bus = InMemoryRelayBus::new();
        let relays = vec!["wss://relay.bitos.local".to_owned()];
        let rep = ReputationRegistry::new(RelayPool::new(relays, bus).unwrap());
        rep.publish_label(&client_keys, &provider_pk, "fast", 10_000, "great speed")
            .unwrap();
        rep.publish_label(&ln_keys, &provider_pk, "reliable", 8_000, "zero errors")
            .unwrap();
        let summary = rep.aggregate_reputation().unwrap();
        let worker_rep = summary.get(&provider_pk).unwrap();
        assert_eq!(worker_rep.total_reviews, 2);
        assert_eq!(worker_rep.positive_reviews, 2);
        assert!((worker_rep.mean_score - 0.9).abs() < 1e-5);
    }
}
