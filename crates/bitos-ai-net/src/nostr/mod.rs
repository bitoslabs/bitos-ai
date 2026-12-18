//! Nostr control plane: NIP-01 relays, NIP-19 keys, NIP-90 DVM jobs, NIP-44 E2EE,
//! node discovery, Blossom, and Lightning/Cashu payments (EPIC-09).

#[cfg(feature = "nostr")]
pub mod dvm;
#[cfg(feature = "nostr")]
pub mod event;
#[cfg(feature = "nostr")]
pub mod keys;
#[cfg(feature = "nostr")]
pub mod relay_pool;

#[cfg(feature = "nostr")]
pub use dvm::{
    DvmClient, DvmFeedback, DvmProvider, DvmResult, DvmTextRequest, KIND_DVM_JOB_FEEDBACK,
    KIND_DVM_TEXT_GEN_REQUEST, KIND_DVM_TEXT_GEN_RESULT,
};
#[cfg(feature = "nostr")]
pub use event::{NostrEvent, NostrFilter};
#[cfg(feature = "nostr")]
pub use keys::NostrKeypair;
#[cfg(feature = "nostr")]
pub use relay_pool::{
    EventDeduplicator, InMemoryRelayBus, ReconnectPolicy, RelayPool, RelayStatus, RelayTransport,
};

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
        pool.mark_connected("wss://relay.damus.io");
        assert_eq!(pool.relays()[0].1, RelayStatus::Connected);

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
}
