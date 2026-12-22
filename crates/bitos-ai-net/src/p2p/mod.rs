//! P2P binary tensor data plane, Distributed Pipeline Parallelism, DiLoCo training,
//! LoRA Swarm merging, and fault-tolerant failover (T-10.3, T-10.4, T-10.5 & T-10.6).

#[cfg(feature = "p2p-quic")]
pub mod cert;
pub mod diloco;
pub mod fault_tolerance;
pub mod lora_swarm;
pub mod pipeline;
#[cfg(feature = "p2p-quic")]
pub mod quic_transport;
#[cfg(feature = "nostr")]
pub mod signaling;
pub mod tensor_wire;
pub mod transport;

#[cfg(feature = "p2p-quic")]
pub use cert::{
    ClusterCertBundle, NodeCertBundle, NodeCertSpec, generate_cluster, validate_node_spec,
};
#[cfg(feature = "p2p-quic")]
pub use quic_transport::{QuicP2pTransport, QuicTransportConfig};
#[cfg(feature = "nostr")]
pub use signaling::{
    P2pSignal, build_p2p_signal_event, parse_p2p_signal_event, poll_p2p_signals, publish_p2p_signal,
};

pub use diloco::{
    DilocoConfig, DilocoCoordinator, LocalRoundOutcome, P2pGradientSync, PseudoGradient,
    RoundOutcome, run_local_diloco_steps,
};
#[cfg(feature = "nostr")]
pub use diloco::{DilocoSyncClient, KIND_DILOCO_PSEUDO_GRAD, PseudoGradientAnnouncement};
pub use fault_tolerance::{
    ClusterCheckpointer, FailoverForward, FaultTolerantPipeline, HeartbeatConfig, HeartbeatMonitor,
    NodeFailure, NodeHealth, NodeHeartbeatStatus, RecoveredCheckpoint,
};
pub use lora_swarm::{
    DareConfig, LinearMergeConfig, LoraAdapter, LoraMergeMethod, MergedLoraDelta, TiesConfig,
    merge_dare, merge_linear, merge_lora_adapters, merge_ties,
};
#[cfg(feature = "nostr")]
pub use lora_swarm::{LoraHubMetadata, LoraSwarmClient};
pub use pipeline::{
    DistributedPipeline, PIPELINE_STAGE_STREAM_ID, PipelineStage, RemotePipeline,
    RemotePipelineModel, StageInput, serve_pipeline_stage_once,
};
pub use tensor_wire::{ActivationCodec, TensorFrame};
pub use transport::{
    DirectTcpPeer, KIND_P2P_SIGNAL, P2pConfig, P2pTicket, P2pTransport, RelayFallbackBus,
};

#[cfg(test)]
mod tests {
    use std::net::TcpListener;
    use std::thread;

    use bitos_ai_core::{DType, Device, Tensor};
    use bitos_ai_model::{ModelConfig, TransformerLM};

    use super::*;
    use crate::worker::{ClusterNode, WeightedScheduler};

    fn argmax_per_pos(logits: &[f32], seq_len: usize, vocab: usize) -> Vec<usize> {
        (0..seq_len)
            .map(|t| {
                let row = &logits[t * vocab..(t + 1) * vocab];
                row.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(0, |(idx, _)| idx)
            })
            .collect()
    }

    #[test]
    fn tensor_frame_roundtrips_f32_f16_int8_and_detects_corruption() {
        let tensor = Tensor::randn([2, 8, 16], 99, DType::F32, Device::Cpu).unwrap();
        let orig = tensor.to_vec_f32().unwrap();

        let f32_bytes = TensorFrame::encode(&tensor, ActivationCodec::F32).unwrap();
        let f16_bytes = TensorFrame::encode(&tensor, ActivationCodec::F16).unwrap();
        let i8_bytes = TensorFrame::encode(&tensor, ActivationCodec::Int8).unwrap();

        // Bandwidth compression ratios.
        assert!(f16_bytes.len() < f32_bytes.len());
        assert!(i8_bytes.len() < f16_bytes.len());

        // Lossless F32 roundtrip.
        let dec_f32 = TensorFrame::decode(&f32_bytes)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        assert_eq!(orig, dec_f32);

        // Low-error F16 & INT8 roundtrips.
        let dec_f16 = TensorFrame::decode(&f16_bytes)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let max_err_f16 = orig
            .iter()
            .zip(&dec_f16)
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(max_err_f16 < 5e-3, "max_err_f16={max_err_f16}");

        let dec_i8 = TensorFrame::decode(&i8_bytes)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let max_err_i8 = orig
            .iter()
            .zip(&dec_i8)
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(max_err_i8 < 5e-2, "max_err_i8={max_err_i8}");

        // Flip 1 byte -> checksum mismatch must reject frame.
        let mut corrupted = f16_bytes;
        corrupted[12] ^= 0x01;
        assert!(TensorFrame::decode(&corrupted).is_err());
    }

    #[test]
    fn p2p_ticket_and_direct_tcp_peer_stream_binary_tensors() {
        let ticket = P2pTicket {
            node_id: "node-pi5-alpha".to_owned(),
            direct_addr: Some("192.168.1.42:9001".to_owned()),
            relay_url: Some("wss://relay.bitos.local".to_owned()),
        };
        let encoded = ticket.encode();
        assert_eq!(P2pTicket::decode(&encoded).unwrap(), ticket);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();

        let tensor = Tensor::randn([1, 4, 8], 7, DType::F32, Device::Cpu).unwrap();
        let wire = TensorFrame::encode(&tensor, ActivationCodec::F16).unwrap();
        let expected_vals = TensorFrame::decode(&wire).unwrap().to_vec_f32().unwrap();

        let server =
            thread::spawn(move || DirectTcpPeer::recv_direct(&listener, 1024 * 1024).unwrap());
        DirectTcpPeer::send_direct(&addr, 42, &wire).unwrap();
        let (stream_id, recv_wire) = server.join().unwrap();

        assert_eq!(stream_id, 42);
        let recv_vals = TensorFrame::decode(&recv_wire)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        assert_eq!(recv_vals, expected_vals);
    }

    fn run_distributed(
        model: &TransformerLM,
        assignments: &[crate::worker::LayerAssignment],
        codec: ActivationCodec,
        stream_id: u64,
        tokens: &[usize],
    ) -> (Vec<f32>, usize) {
        let pipe = DistributedPipeline::from_assignments(
            model,
            assignments,
            RelayFallbackBus::new(),
            codec,
        )
        .unwrap();
        let logits = pipe
            .forward(stream_id, tokens, 1, tokens.len())
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let bytes = pipe.transport().total_bytes_transferred();
        (logits, bytes)
    }

    #[test]
    fn distributed_pipeline_matches_single_node_inference_across_weighted_nodes() {
        let cfg = ModelConfig {
            vocab_size: 64,
            d_model: 32,
            n_layers: 4,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        let model = TransformerLM::new(cfg.clone(), 123).unwrap();
        let tokens = [3usize, 11, 27, 45, 8];

        let single_logits = model
            .forward(&tokens, 1, tokens.len())
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
        let single_top1 = argmax_per_pos(&single_logits, tokens.len(), cfg.vocab_size);

        let nodes = vec![
            ClusterNode {
                node_id: "gpu-node".to_owned(),
                compute_score: 60.0,
                ram_mb: 32_768,
                vram_mb: 16_384,
                available: true,
            },
            ClusterNode {
                node_id: "laptop-node".to_owned(),
                compute_score: 25.0,
                ram_mb: 16_384,
                vram_mb: 0,
                available: true,
            },
            ClusterNode {
                node_id: "pi5-node".to_owned(),
                compute_score: 15.0,
                ram_mb: 8_192,
                vram_mb: 0,
                available: true,
            },
        ];
        let assignments = WeightedScheduler::assign_layers(&nodes, cfg.n_layers).unwrap();
        assert_eq!(assignments.len(), 3);

        // 1. Lossless F32 distributed pipeline matches single-node output within floating-point eps.
        let (dist_f32, bytes_f32) =
            run_distributed(&model, &assignments, ActivationCodec::F32, 1, &tokens);
        let max_diff = single_logits
            .iter()
            .zip(&dist_f32)
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(max_diff < 1e-5, "F32 distributed diff={max_diff}");
        assert_eq!(
            argmax_per_pos(&dist_f32, tokens.len(), cfg.vocab_size),
            single_top1
        );

        // 2. FP16 & INT8 compressed activations reduce P2P traffic while preserving top-1 predictions.
        let (dist_f16, bytes_f16) =
            run_distributed(&model, &assignments, ActivationCodec::F16, 2, &tokens);
        assert_eq!(
            argmax_per_pos(&dist_f16, tokens.len(), cfg.vocab_size),
            single_top1
        );
        assert!(bytes_f16 < bytes_f32);

        let (dist_i8, bytes_i8) =
            run_distributed(&model, &assignments, ActivationCodec::Int8, 3, &tokens);
        assert_eq!(
            argmax_per_pos(&dist_i8, tokens.len(), cfg.vocab_size),
            single_top1
        );
        assert!(bytes_i8 < bytes_f16);
    }
}
