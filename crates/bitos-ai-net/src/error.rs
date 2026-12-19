//! Typed error definitions for `bitos-ai-net` (T-01.2).

use bitos_ai_core::CoreError;
use bitos_ai_infer::InferError;
use bitos_ai_model::ModelError;
use bitos_ai_train::TrainError;
use thiserror::Error;

/// Result alias for networking and distributed compute operations.
pub type NetResult<T> = Result<T, NetError>;

/// Errors produced by Nostr control plane, QUIC P2P data plane, mDNS discovery, and workers.
#[derive(Debug, Error)]
pub enum NetError {
    /// Nostr relay connection, event signing, or NIP-90 DVM error.
    #[error("nostr error: {0}")]
    Nostr(String),

    /// NIP-44 encryption or decryption failed.
    #[error("encryption error: {0}")]
    Encryption(String),

    /// QUIC P2P transport or peer stream error.
    #[error("p2p transport error: {0}")]
    P2p(String),

    /// Local LAN mDNS discovery error.
    #[error("lan discovery error: {0}")]
    Discovery(String),

    /// Worker idle-guard paused or rejected execution due to host resource limits.
    #[error("worker resource limit reached: {0}")]
    ResourceLimit(String),

    /// Blossom content-addressed blob integrity or transfer error.
    #[error("blob store error: {0}")]
    BlobStore(String),

    /// DiLoCo distributed training configuration, pseudo-gradient, or round error.
    #[error("DiLoCo error: {0}")]
    Diloco(String),

    /// LoRA adapter encoding, merge, or swarm discovery error.
    #[error("LoRA swarm error: {0}")]
    LoraSwarm(String),

    /// Cluster heartbeat, pipeline failover, or checkpoint recovery error.
    #[error("cluster fault tolerance error: {0}")]
    FaultTolerance(String),

    /// Compute marketplace registration, scheduling, escrow, or protocol error.
    #[error("marketplace error: {0}")]
    Marketplace(String),

    /// Network operation timed out.
    #[error("network operation timed out after {timeout_ms} ms")]
    Timeout { timeout_ms: u64 },

    /// Underlying tensor/core error.
    #[error(transparent)]
    Core(#[from] CoreError),

    /// Underlying inference error.
    #[error(transparent)]
    Infer(#[from] InferError),

    /// Underlying model error.
    #[error(transparent)]
    Model(#[from] ModelError),

    /// Underlying training error.
    #[error(transparent)]
    Train(#[from] TrainError),
}
