//! Fault tolerance, heartbeat timeouts, pipeline failover, and checkpoint recovery (T-10.6).
//!
//! Tracks cluster node liveness with logical-time heartbeats, dynamically rebalances
//! Transformer layer assignments when a worker dies or pauses, and provides atomic
//! `.safetensors` checkpoints for automatic recovery after coordinator/worker crashes.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use bitos_ai_core::Tensor;
use bitos_ai_model::{ModelConfig, TransformerLM};

use crate::error::{NetError, NetResult};
use crate::p2p::pipeline::DistributedPipeline;
use crate::p2p::tensor_wire::ActivationCodec;
use crate::p2p::transport::P2pTransport;
use crate::worker::scheduler::{ClusterNode, LayerAssignment, WeightedScheduler};

/// Heartbeat policy for detecting suspect and failed cluster nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeartbeatConfig {
    /// Expected heartbeat emission interval in milliseconds.
    pub heartbeat_interval_ms: u64,
    /// Silence duration after which a node is declared failed.
    pub timeout_ms: u64,
}

impl Default for HeartbeatConfig {
    fn default() -> Self {
        Self {
            heartbeat_interval_ms: 1_000,
            timeout_ms: 5_000,
        }
    }
}

impl HeartbeatConfig {
    /// Validate heartbeat intervals.
    pub fn validate(&self) -> NetResult<()> {
        if self.heartbeat_interval_ms == 0 || self.timeout_ms == 0 {
            return Err(NetError::FaultTolerance(
                "heartbeat interval and timeout must be > 0".into(),
            ));
        }
        if self.timeout_ms < self.heartbeat_interval_ms {
            return Err(NetError::FaultTolerance(format!(
                "heartbeat timeout ({} ms) must be >= interval ({} ms)",
                self.timeout_ms, self.heartbeat_interval_ms
            )));
        }
        Ok(())
    }
}

/// Liveness state of a cluster node tracked by [`HeartbeatMonitor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeHealth {
    /// Heartbeats are arriving within the expected interval.
    Healthy,
    /// Heartbeats are late (silence > interval) but not yet past the failure timeout.
    Suspect,
    /// Node was silent past `timeout_ms` or explicitly failed.
    Failed,
}

/// Public liveness snapshot for a registered node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeHeartbeatStatus {
    pub node_id: String,
    pub last_seen_ms: u64,
    pub missed_heartbeats: u32,
    pub health: NodeHealth,
}

/// Event emitted when a node crosses the heartbeat failure timeout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeFailure {
    pub node_id: String,
    pub last_seen_ms: u64,
    pub detected_at_ms: u64,
    pub silent_ms: u64,
}

#[derive(Debug, Clone)]
struct NodeState {
    last_seen_ms: u64,
    missed_heartbeats: u32,
    health: NodeHealth,
}

/// Deterministic logical-time heartbeat monitor driving automatic failover decisions.
#[derive(Debug, Clone)]
pub struct HeartbeatMonitor {
    config: HeartbeatConfig,
    nodes: HashMap<String, NodeState>,
}

impl HeartbeatMonitor {
    /// Create a monitor with validated `config`.
    pub fn new(config: HeartbeatConfig) -> NetResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            nodes: HashMap::new(),
        })
    }

    /// Borrow the heartbeat configuration.
    #[must_use]
    pub const fn config(&self) -> HeartbeatConfig {
        self.config
    }

    /// Register (or reset) a node as healthy at `now_ms`.
    pub fn register(&mut self, node_id: impl Into<String>, now_ms: u64) -> NetResult<()> {
        let node_id = node_id.into();
        if node_id.trim().is_empty() {
            return Err(NetError::FaultTolerance(
                "cannot register node with empty node_id".into(),
            ));
        }
        self.nodes.insert(
            node_id,
            NodeState {
                last_seen_ms: now_ms,
                missed_heartbeats: 0,
                health: NodeHealth::Healthy,
            },
        );
        Ok(())
    }

    /// Record a heartbeat from an already-registered node at `now_ms`.
    pub fn record_heartbeat(&mut self, node_id: &str, now_ms: u64) -> NetResult<()> {
        let state = self.nodes.get_mut(node_id).ok_or_else(|| {
            NetError::FaultTolerance(format!("heartbeat for unregistered node `{node_id}`"))
        })?;
        if now_ms < state.last_seen_ms {
            return Err(NetError::FaultTolerance(format!(
                "heartbeat time went backwards for `{node_id}`: {} < {}",
                now_ms, state.last_seen_ms
            )));
        }
        state.last_seen_ms = now_ms;
        state.missed_heartbeats = 0;
        state.health = NodeHealth::Healthy;
        Ok(())
    }

    /// Explicitly mark a registered node as failed at `now_ms`.
    pub fn force_fail(&mut self, node_id: &str, now_ms: u64) -> NetResult<NodeFailure> {
        let state = self.nodes.get_mut(node_id).ok_or_else(|| {
            NetError::FaultTolerance(format!("cannot fail unknown node `{node_id}`"))
        })?;
        let silent_ms = now_ms.saturating_sub(state.last_seen_ms);
        state.health = NodeHealth::Failed;
        state.missed_heartbeats = state.missed_heartbeats.max(1);
        Ok(NodeFailure {
            node_id: node_id.to_owned(),
            last_seen_ms: state.last_seen_ms,
            detected_at_ms: now_ms,
            silent_ms,
        })
    }

    /// Advance logical time to `now_ms`, updating health states and returning newly failed nodes.
    pub fn tick(&mut self, now_ms: u64) -> Vec<NodeFailure> {
        let interval = self.config.heartbeat_interval_ms.max(1);
        let timeout = self.config.timeout_ms;
        let mut failures = Vec::new();
        for (node_id, state) in &mut self.nodes {
            if state.health == NodeHealth::Failed {
                continue;
            }
            let silent_ms = now_ms.saturating_sub(state.last_seen_ms);
            state.missed_heartbeats = u32::try_from(silent_ms / interval).unwrap_or(u32::MAX);
            if silent_ms > timeout {
                state.health = NodeHealth::Failed;
                failures.push(NodeFailure {
                    node_id: node_id.clone(),
                    last_seen_ms: state.last_seen_ms,
                    detected_at_ms: now_ms,
                    silent_ms,
                });
            } else if silent_ms > interval {
                state.health = NodeHealth::Suspect;
            } else {
                state.health = NodeHealth::Healthy;
            }
        }
        failures.sort_by(|a, b| a.node_id.cmp(&b.node_id));
        failures
    }

    /// Return the liveness snapshot for `node_id`.
    #[must_use]
    pub fn status(&self, node_id: &str) -> Option<NodeHeartbeatStatus> {
        self.nodes.get(node_id).map(|state| NodeHeartbeatStatus {
            node_id: node_id.to_owned(),
            last_seen_ms: state.last_seen_ms,
            missed_heartbeats: state.missed_heartbeats,
            health: state.health,
        })
    }

    /// Node IDs currently considered healthy (not suspect or failed).
    #[must_use]
    pub fn healthy_nodes(&self) -> Vec<String> {
        let mut nodes: Vec<String> = self
            .nodes
            .iter()
            .filter(|(_, state)| state.health == NodeHealth::Healthy)
            .map(|(id, _)| id.clone())
            .collect();
        nodes.sort();
        nodes
    }

    /// Node IDs currently marked failed.
    #[must_use]
    pub fn failed_nodes(&self) -> Vec<String> {
        let mut nodes: Vec<String> = self
            .nodes
            .iter()
            .filter(|(_, state)| state.health == NodeHealth::Failed)
            .map(|(id, _)| id.clone())
            .collect();
        nodes.sort();
        nodes
    }

    /// Returns `true` if `node_id` is registered, not failed, and has not exceeded `timeout_ms`.
    #[must_use]
    pub fn is_alive(&self, node_id: &str, now_ms: u64) -> bool {
        self.nodes.get(node_id).is_some_and(|state| {
            state.health != NodeHealth::Failed
                && now_ms.saturating_sub(state.last_seen_ms) <= self.config.timeout_ms
        })
    }
}

fn checkpoint_io_err(context: &str, err: &std::io::Error) -> NetError {
    NetError::FaultTolerance(format!("{context}: {err}"))
}

/// Result of loading a model weight snapshot from disk.
#[derive(Debug, Clone)]
pub struct RecoveredCheckpoint {
    pub round: u64,
    pub path: PathBuf,
    pub model: TransformerLM,
}

/// Atomic, pruned `.safetensors` checkpoint store for automatic cluster recovery.
#[derive(Debug, Clone)]
pub struct ClusterCheckpointer {
    dir: PathBuf,
    keep_last: usize,
}

impl ClusterCheckpointer {
    /// Create (or open) a checkpoint directory retaining the latest `keep_last` checkpoints.
    pub fn new(dir: impl Into<PathBuf>, keep_last: usize) -> NetResult<Self> {
        if keep_last == 0 {
            return Err(NetError::FaultTolerance(
                "keep_last must be > 0 for cluster checkpointing".into(),
            ));
        }
        let dir = dir.into();
        fs::create_dir_all(&dir)
            .map_err(|err| checkpoint_io_err("failed to create checkpoint directory", &err))?;
        Ok(Self { dir, keep_last })
    }

    /// Checkpoint directory path.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn checkpoint_path(dir: &Path, round: u64) -> PathBuf {
        dir.join(format!("checkpoint-{round:010}.safetensors"))
    }

    /// Atomically save `model` for `round` and prune checkpoints beyond `keep_last`.
    pub fn save(&self, round: u64, model: &TransformerLM, now_ms: u64) -> NetResult<PathBuf> {
        fs::create_dir_all(&self.dir)
            .map_err(|err| checkpoint_io_err("failed to ensure checkpoint directory", &err))?;
        let path = Self::checkpoint_path(&self.dir, round);
        let tmp = self
            .dir
            .join(format!("checkpoint-{round:010}.safetensors.tmp"));
        let mut metadata = BTreeMap::new();
        metadata.insert("round".to_owned(), round.to_string());
        metadata.insert("created_at_ms".to_owned(), now_ms.to_string());
        metadata.insert(
            "format".to_owned(),
            "bitos-cluster-checkpoint-v1".to_owned(),
        );
        model.save_safetensors(&tmp, &metadata)?;
        fs::rename(&tmp, &path).map_err(|err| {
            checkpoint_io_err(
                &format!("failed to commit checkpoint `{}`", path.display()),
                &err,
            )
        })?;
        self.prune_old()?;
        Ok(path)
    }

    /// Sorted checkpoint rounds currently stored on disk.
    pub fn list_rounds(&self) -> NetResult<Vec<u64>> {
        if !self.dir.exists() {
            return Ok(Vec::new());
        }
        let entries = fs::read_dir(&self.dir)
            .map_err(|err| checkpoint_io_err("failed to read checkpoint directory", &err))?;
        let mut rounds = Vec::new();
        for entry in entries {
            let entry =
                entry.map_err(|err| checkpoint_io_err("failed to read checkpoint entry", &err))?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if let Some(rest) = name
                .strip_prefix("checkpoint-")
                .and_then(|s| s.strip_suffix(".safetensors"))
                && let Ok(round) = rest.parse::<u64>()
            {
                rounds.push(round);
            }
        }
        rounds.sort_unstable();
        Ok(rounds)
    }

    fn prune_old(&self) -> NetResult<()> {
        let rounds = self.list_rounds()?;
        if rounds.len() <= self.keep_last {
            return Ok(());
        }
        let remove_count = rounds.len() - self.keep_last;
        for round in rounds.into_iter().take(remove_count) {
            let path = Self::checkpoint_path(&self.dir, round);
            match fs::remove_file(&path) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    return Err(checkpoint_io_err(
                        &format!("failed to prune checkpoint `{}`", path.display()),
                        &err,
                    ));
                }
            }
        }
        Ok(())
    }

    /// Highest stored checkpoint round, if any.
    pub fn latest_round(&self) -> NetResult<Option<u64>> {
        Ok(self.list_rounds()?.into_iter().next_back())
    }

    /// Load and validate the most recent checkpoint from disk.
    pub fn recover_latest(&self, config: &ModelConfig) -> NetResult<RecoveredCheckpoint> {
        let rounds = self.list_rounds()?;
        let Some(&round) = rounds.last() else {
            return Err(NetError::FaultTolerance(format!(
                "no checkpoints available in `{}`",
                self.dir.display()
            )));
        };
        let path = Self::checkpoint_path(&self.dir, round);
        let model = TransformerLM::load_safetensors(config, &path)?;
        Ok(RecoveredCheckpoint { round, path, model })
    }

    /// Load a specific checkpoint round from disk.
    pub fn recover_round(
        &self,
        config: &ModelConfig,
        round: u64,
    ) -> NetResult<RecoveredCheckpoint> {
        let path = Self::checkpoint_path(&self.dir, round);
        if !path.exists() {
            return Err(NetError::FaultTolerance(format!(
                "checkpoint round {round} not found at `{}`",
                path.display()
            )));
        }
        let model = TransformerLM::load_safetensors(config, &path)?;
        Ok(RecoveredCheckpoint { round, path, model })
    }
}

/// Outcome of a failover-capable distributed forward pass.
#[derive(Debug, Clone)]
pub struct FailoverForward {
    /// Final logits after all pipeline stages (including any successful retry).
    pub logits: Tensor,
    /// Number of pipeline attempts performed (1 = no failover needed).
    pub attempts: usize,
    /// Stream ID used by the successful attempt.
    pub stream_id_used: u64,
    /// Layer assignments used by the successful attempt.
    pub assignments: Vec<LayerAssignment>,
    /// Nodes that have been excluded from the active cluster so far.
    pub failed_nodes: Vec<String>,
}

/// Pipeline-parallel coordinator with heartbeat monitoring, dynamic rebalancing, and checkpoint recovery.
pub struct FaultTolerantPipeline<T: P2pTransport + Clone> {
    model: TransformerLM,
    nodes: Vec<ClusterNode>,
    codec: ActivationCodec,
    transport: T,
    assignments: Vec<LayerAssignment>,
    heartbeat: HeartbeatMonitor,
    failed_nodes: Vec<String>,
    max_retries: usize,
    checkpointer: Option<ClusterCheckpointer>,
}

impl<T: P2pTransport + Clone> FaultTolerantPipeline<T> {
    /// Create a fault-tolerant pipeline distributing `model` layers across `nodes`.
    pub fn new(
        model: TransformerLM,
        nodes: Vec<ClusterNode>,
        codec: ActivationCodec,
        transport: T,
        heartbeat_config: HeartbeatConfig,
        max_retries: usize,
    ) -> NetResult<Self> {
        if max_retries == 0 {
            return Err(NetError::FaultTolerance(
                "pipeline max_retries must be >= 1".into(),
            ));
        }
        if nodes.is_empty() {
            return Err(NetError::FaultTolerance(
                "fault-tolerant pipeline requires at least one cluster node".into(),
            ));
        }
        let assignments = WeightedScheduler::assign_layers(&nodes, model.layers.len())?;
        let heartbeat = HeartbeatMonitor::new(heartbeat_config)?;
        Ok(Self {
            model,
            nodes,
            codec,
            transport,
            assignments,
            heartbeat,
            failed_nodes: Vec::new(),
            max_retries,
            checkpointer: None,
        })
    }

    /// Borrow the coordinator model.
    #[must_use]
    pub const fn model(&self) -> &TransformerLM {
        &self.model
    }

    /// Borrow cluster nodes.
    #[must_use]
    pub fn nodes(&self) -> &[ClusterNode] {
        &self.nodes
    }

    /// Current active layer assignments.
    #[must_use]
    pub fn assignments(&self) -> &[LayerAssignment] {
        &self.assignments
    }

    /// Node IDs permanently excluded from this cluster.
    #[must_use]
    pub fn failed_nodes(&self) -> &[String] {
        &self.failed_nodes
    }

    /// Borrow the heartbeat monitor.
    #[must_use]
    pub const fn heartbeat(&self) -> &HeartbeatMonitor {
        &self.heartbeat
    }

    /// Attach a checkpoint store enabling [`Self::save_checkpoint`] / [`Self::recover_latest_checkpoint`].
    pub fn attach_checkpointer(&mut self, checkpointer: ClusterCheckpointer) {
        self.checkpointer = Some(checkpointer);
    }

    /// Save the current coordinator model to the attached checkpoint store.
    pub fn save_checkpoint(&self, round: u64, now_ms: u64) -> NetResult<PathBuf> {
        let checkpointer = self.checkpointer.as_ref().ok_or_else(|| {
            NetError::FaultTolerance(
                "no checkpoint store attached to fault-tolerant pipeline".into(),
            )
        })?;
        checkpointer.save(round, &self.model, now_ms)
    }

    /// Automatically restore the latest valid checkpoint into this coordinator.
    ///
    /// Returns the recovered checkpoint round.
    pub fn recover_latest_checkpoint(&mut self) -> NetResult<u64> {
        let checkpointer = self.checkpointer.as_ref().ok_or_else(|| {
            NetError::FaultTolerance(
                "no checkpoint store attached to fault-tolerant pipeline".into(),
            )
        })?;
        let config = self.model.config().clone();
        let recovered = checkpointer.recover_latest(&config)?;
        self.model = recovered.model;
        Ok(recovered.round)
    }

    /// Record a heartbeat for `node_id`, registering it on first contact.
    pub fn record_heartbeat(&mut self, node_id: &str, now_ms: u64) -> NetResult<()> {
        if self.heartbeat.status(node_id).is_none() {
            self.heartbeat.register(node_id, now_ms)?;
        }
        self.heartbeat.record_heartbeat(node_id, now_ms)
    }

    fn mark_failed_local(&mut self, node_id: &str, now_ms: u64) -> NetResult<()> {
        let Some(node) = self.nodes.iter_mut().find(|n| n.node_id == node_id) else {
            return Err(NetError::FaultTolerance(format!(
                "cannot fail unknown cluster node `{node_id}`"
            )));
        };
        node.available = false;
        if !self.failed_nodes.iter().any(|id| id == node_id) {
            self.failed_nodes.push(node_id.to_owned());
            self.failed_nodes.sort();
        }
        if self.heartbeat.status(node_id).is_none() {
            self.heartbeat.register(node_id, now_ms)?;
        }
        let _ = self.heartbeat.force_fail(node_id, now_ms)?;
        Ok(())
    }

    fn rebalance(&mut self) -> NetResult<()> {
        self.assignments = WeightedScheduler::rebalance_on_failure(
            &self.nodes,
            &self.failed_nodes,
            self.model.layers.len(),
        )?;
        if self.assignments.is_empty() {
            return Err(NetError::FaultTolerance(
                "rebalance produced no available pipeline stages".into(),
            ));
        }
        Ok(())
    }

    /// Explicitly fail `node_id` and rebalance pipeline layer assignments immediately.
    pub fn fail_node(&mut self, node_id: &str, now_ms: u64) -> NetResult<()> {
        self.mark_failed_local(node_id, now_ms)?;
        self.rebalance()
    }

    /// Evaluate heartbeat timeouts for all registered nodes and rebalance if any failed.
    pub fn check_heartbeats(&mut self, now_ms: u64) -> NetResult<Vec<NodeFailure>> {
        let failures = self.heartbeat.tick(now_ms);
        for failure in &failures {
            if self.nodes.iter().any(|n| n.node_id == failure.node_id) {
                self.mark_failed_local(&failure.node_id, now_ms)?;
            }
        }
        if !failures.is_empty() {
            self.rebalance()?;
        }
        Ok(failures)
    }

    fn infer_failed_nodes(&self, err: &NetError) -> Vec<String> {
        let error_text = err.to_string();
        let mut suspects = self.transport.unreachable_peers();
        for node in &self.nodes {
            if node.available && error_text.contains(&node.node_id) {
                suspects.push(node.node_id.clone());
            }
        }
        suspects.sort();
        suspects.dedup();
        suspects
    }

    /// Execute a pipeline forward pass, automatically failing over to surviving nodes and retrying.
    pub fn forward_with_failover(
        &mut self,
        stream_id: u64,
        tokens: &[usize],
        now_ms: u64,
    ) -> NetResult<FailoverForward> {
        if tokens.is_empty() {
            return Err(NetError::FaultTolerance(
                "pipeline forward requires at least one token".into(),
            ));
        }
        if tokens.len() > self.model.config().max_seq_len {
            return Err(NetError::FaultTolerance(format!(
                "token sequence length {} exceeds model max_seq_len {}",
                tokens.len(),
                self.model.config().max_seq_len
            )));
        }

        for node in &self.nodes {
            if node.available && self.heartbeat.status(&node.node_id).is_none() {
                self.heartbeat.register(node.node_id.clone(), now_ms)?;
            }
        }
        let _ = self.check_heartbeats(now_ms)?;

        let mut last_error: Option<NetError> = None;
        for attempt in 0..self.max_retries {
            let retry_stream =
                stream_id.wrapping_add((attempt as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let pipeline = DistributedPipeline::from_assignments(
                &self.model,
                &self.assignments,
                self.transport.clone(),
                self.codec,
            )?;
            match pipeline.forward(retry_stream, tokens, 1, tokens.len()) {
                Ok(logits) => {
                    return Ok(FailoverForward {
                        logits,
                        attempts: attempt + 1,
                        stream_id_used: retry_stream,
                        assignments: self.assignments.clone(),
                        failed_nodes: self.failed_nodes.clone(),
                    });
                }
                Err(err) => {
                    let active_ids: Vec<String> = self
                        .nodes
                        .iter()
                        .filter(|n| n.available)
                        .map(|n| n.node_id.clone())
                        .collect();
                    let suspects: Vec<String> = self
                        .infer_failed_nodes(&err)
                        .into_iter()
                        .filter(|id| active_ids.iter().any(|active| active == id))
                        .collect();
                    if suspects.is_empty() {
                        return Err(err);
                    }
                    for node_id in &suspects {
                        self.mark_failed_local(node_id, now_ms)?;
                    }
                    self.rebalance().map_err(|rebalance_err| {
                        NetError::FaultTolerance(format!(
                            "failover rebalance failed after `{err}`: {rebalance_err}"
                        ))
                    })?;
                    last_error = Some(err);
                }
            }
        }

        let detail = last_error.map_or_else(
            || "unknown pipeline error".to_owned(),
            |err| err.to_string(),
        );
        Err(NetError::FaultTolerance(format!(
            "pipeline failed after {} failover attempt(s): {detail}",
            self.max_retries
        )))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};
    use std::time::{SystemTime, UNIX_EPOCH};

    use bitos_ai_model::ModelConfig;

    use super::*;
    use crate::p2p::transport::{P2pTransport, RelayFallbackBus};

    fn tiny_config(n_layers: usize) -> ModelConfig {
        ModelConfig {
            vocab_size: 32,
            d_model: 16,
            n_layers,
            n_heads: 2,
            n_kv_heads: 1,
            ffn_dim: 32,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    fn cluster_nodes() -> Vec<ClusterNode> {
        vec![
            ClusterNode {
                node_id: "gpu-a".to_owned(),
                compute_score: 50.0,
                ram_mb: 32_768,
                vram_mb: 16_384,
                available: true,
            },
            ClusterNode {
                node_id: "laptop-b".to_owned(),
                compute_score: 30.0,
                ram_mb: 16_384,
                vram_mb: 0,
                available: true,
            },
            ClusterNode {
                node_id: "pi-c".to_owned(),
                compute_score: 20.0,
                ram_mb: 8_192,
                vram_mb: 0,
                available: true,
            },
        ]
    }

    fn argmax_tokens(logits: &[f32], seq_len: usize, vocab: usize) -> Vec<usize> {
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

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        std::env::temp_dir().join(format!("bitos-ai-net-{tag}-{}-{nanos}", std::process::id()))
    }

    /// Transport wrapper simulating a peer connection dying mid-session.
    #[derive(Clone, Default)]
    struct FlakyBus {
        inner: RelayFallbackBus,
        dead: Arc<Mutex<Vec<String>>>,
    }

    impl FlakyBus {
        fn new() -> Self {
            Self::default()
        }

        fn kill(&self, node_id: &str) {
            if let Ok(mut dead) = self.dead.lock()
                && !dead.iter().any(|id| id == node_id)
            {
                dead.push(node_id.to_owned());
            }
        }

        fn is_dead(&self, node_id: &str) -> bool {
            self.dead
                .lock()
                .is_ok_and(|dead| dead.iter().any(|id| id == node_id))
        }
    }

    impl P2pTransport for FlakyBus {
        fn send_frame(&self, peer_id: &str, stream_id: u64, frame: &[u8]) -> NetResult<()> {
            if self.is_dead(peer_id) {
                return Err(NetError::P2p(format!(
                    "peer `{peer_id}` connection reset while sending stream {stream_id}"
                )));
            }
            self.inner.send_frame(peer_id, stream_id, frame)
        }

        fn recv_frame(&self, local_id: &str, stream_id: u64) -> NetResult<Vec<u8>> {
            if self.is_dead(local_id) {
                return Err(NetError::P2p(format!(
                    "peer `{local_id}` timed out waiting for stream {stream_id}"
                )));
            }
            self.inner.recv_frame(local_id, stream_id)
        }

        fn unreachable_peers(&self) -> Vec<String> {
            match self.dead.lock() {
                Ok(dead) => dead.clone(),
                Err(_) => Vec::new(),
            }
        }
    }

    #[test]
    fn heartbeat_monitor_detects_suspect_and_failed_nodes() {
        let mut monitor = HeartbeatMonitor::new(HeartbeatConfig {
            heartbeat_interval_ms: 1_000,
            timeout_ms: 2_500,
        })
        .unwrap();
        monitor.register("gpu-a", 0).unwrap();
        monitor.register("pi-c", 0).unwrap();

        monitor.record_heartbeat("gpu-a", 1_000).unwrap();
        monitor.record_heartbeat("pi-c", 1_000).unwrap();
        assert_eq!(monitor.status("gpu-a").unwrap().health, NodeHealth::Healthy);

        // gpu keeps heartbeating; pi is silent for 1500ms -> Suspect but not Failed.
        monitor.record_heartbeat("gpu-a", 2_500).unwrap();
        assert_eq!(monitor.tick(2_500).len(), 0);
        assert_eq!(monitor.status("pi-c").unwrap().health, NodeHealth::Suspect);
        assert_eq!(monitor.status("pi-c").unwrap().missed_heartbeats, 1);
        assert!(monitor.is_alive("pi-c", 2_500));

        // At t=3600 pi is silent for 2600ms > 2500ms timeout -> Failed.
        monitor.record_heartbeat("gpu-a", 3_600).unwrap();
        let failures = monitor.tick(3_600);
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].node_id, "pi-c");
        assert_eq!(failures[0].last_seen_ms, 1_000);
        assert_eq!(failures[0].silent_ms, 2_600);
        assert_eq!(monitor.status("pi-c").unwrap().health, NodeHealth::Failed);
        assert_eq!(monitor.failed_nodes(), vec!["pi-c".to_owned()]);
        assert_eq!(monitor.healthy_nodes(), vec!["gpu-a".to_owned()]);
        assert!(!monitor.is_alive("pi-c", 3_600));
        assert_eq!(monitor.tick(3_700).len(), 0);

        // Heartbeat from a revived node clears failure state.
        monitor.record_heartbeat("pi-c", 4_000).unwrap();
        assert_eq!(monitor.status("pi-c").unwrap().health, NodeHealth::Healthy);
    }

    #[test]
    fn checkpoint_recovery_restores_latest_valid_model_weights() {
        let cfg = tiny_config(2);
        let dir = unique_temp_dir("ckpt");
        let checkpointer = ClusterCheckpointer::new(&dir, 2).unwrap();

        let tokens = [3usize, 11, 27, 29, 8];
        let model1 = TransformerLM::new(cfg.clone(), 42).unwrap();
        let model2 = TransformerLM::new(cfg.clone(), 99).unwrap();
        let model3 = TransformerLM::new(cfg.clone(), 123).unwrap();
        let expected_logits3 = model3.forward(&tokens, 1, tokens.len()).unwrap();

        let p1 = checkpointer.save(1, &model1, 100).unwrap();
        assert!(p1.exists());
        let p2 = checkpointer.save(2, &model2, 200).unwrap();
        assert!(p2.exists());
        let p3 = checkpointer.save(3, &model3, 300).unwrap();
        assert!(p3.exists());

        // keep_last=2 -> round 1 pruned, rounds 2 and 3 retained.
        assert_eq!(checkpointer.list_rounds().unwrap(), vec![2, 3]);
        assert!(!p1.exists());
        assert_eq!(checkpointer.latest_round().unwrap(), Some(3));

        let recovered = checkpointer.recover_latest(&cfg).unwrap();
        assert_eq!(recovered.round, 3);
        let got = recovered.model.forward(&tokens, 1, tokens.len()).unwrap();
        let got_vals = got.data().to_vec_f32().unwrap();
        let exp_vals = expected_logits3.data().to_vec_f32().unwrap();
        let max_diff = got_vals
            .iter()
            .zip(&exp_vals)
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(max_diff < 1e-6, "recovered logits diff={max_diff}");

        let recovered2 = checkpointer.recover_round(&cfg, 2).unwrap();
        assert_eq!(recovered2.round, 2);
        assert!(checkpointer.recover_round(&cfg, 1).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fault_tolerant_pipeline_fails_over_when_worker_dies_mid_session() {
        let cfg = tiny_config(4);
        let model = TransformerLM::new(cfg.clone(), 42).unwrap();
        let tokens = [3usize, 11, 27, 29, 8];
        let baseline = model
            .forward(&tokens, 1, tokens.len())
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
        let expected_top1 = argmax_tokens(&baseline, tokens.len(), cfg.vocab_size);

        let bus = FlakyBus::new();
        // Worker laptop-b dies mid-session before the request's pipeline completes.
        bus.kill("laptop-b");

        let mut pipeline = FaultTolerantPipeline::new(
            model,
            cluster_nodes(),
            ActivationCodec::F32,
            bus,
            HeartbeatConfig {
                heartbeat_interval_ms: 1_000,
                timeout_ms: 5_000,
            },
            3,
        )
        .unwrap();

        let outcome = pipeline.forward_with_failover(101, &tokens, 1_000).unwrap();
        assert_eq!(outcome.attempts, 2);
        assert_eq!(outcome.failed_nodes, vec!["laptop-b".to_owned()]);
        assert_eq!(pipeline.failed_nodes(), vec!["laptop-b".to_owned()]);
        assert_eq!(
            pipeline.heartbeat().status("laptop-b").unwrap().health,
            NodeHealth::Failed
        );

        // Rebalanced pipeline excludes laptop-b and still covers every layer contiguously.
        assert_eq!(outcome.assignments.len(), 2);
        assert!(outcome.assignments.iter().all(|a| a.node_id != "laptop-b"));
        assert_eq!(outcome.assignments[0].layers.start, 0);
        assert_eq!(
            outcome.assignments[0].layers.end,
            outcome.assignments[1].layers.start
        );
        assert_eq!(outcome.assignments[1].layers.end, cfg.n_layers);

        let logits = outcome.logits.to_vec_f32().unwrap();
        let max_diff = baseline
            .iter()
            .zip(&logits)
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(max_diff < 1e-4, "failover logits diff={max_diff}");
        assert_eq!(
            argmax_tokens(&logits, tokens.len(), cfg.vocab_size),
            expected_top1
        );

        // Subsequent request uses surviving nodes immediately without retry.
        let next = pipeline.forward_with_failover(202, &tokens, 2_000).unwrap();
        assert_eq!(next.attempts, 1);
        assert_eq!(next.failed_nodes, vec!["laptop-b".to_owned()]);
    }

    #[test]
    fn heartbeat_timeout_rebalances_pipeline_and_checkpoint_recovery_restores_model() {
        let cfg = tiny_config(4);
        let model = TransformerLM::new(cfg.clone(), 42).unwrap();
        let tokens = [3usize, 11, 27, 29, 8];

        let mut pipeline = FaultTolerantPipeline::new(
            model.clone(),
            cluster_nodes(),
            ActivationCodec::F32,
            RelayFallbackBus::new(),
            HeartbeatConfig {
                heartbeat_interval_ms: 1_000,
                timeout_ms: 5_000,
            },
            2,
        )
        .unwrap();

        // First request registers all nodes and succeeds with full cluster.
        let first = pipeline.forward_with_failover(1, &tokens, 0).unwrap();
        assert_eq!(first.attempts, 1);
        assert_eq!(first.assignments.len(), 3);

        // gpu-a and pi-c keep sending heartbeats; laptop-b goes silent past the timeout.
        pipeline.record_heartbeat("gpu-a", 6_000).unwrap();
        pipeline.record_heartbeat("pi-c", 6_000).unwrap();
        let second = pipeline.forward_with_failover(2, &tokens, 6_000).unwrap();
        assert_eq!(second.attempts, 1);
        assert_eq!(second.failed_nodes, vec!["laptop-b".to_owned()]);
        assert_eq!(second.assignments.len(), 2);
        assert!(second.assignments.iter().all(|a| a.node_id != "laptop-b"));

        // Automatic checkpoint save + recovery on a crashed coordinator.
        let dir = unique_temp_dir("pipeline-ckpt");
        let checkpointer = ClusterCheckpointer::new(&dir, 2).unwrap();
        pipeline.attach_checkpointer(checkpointer.clone());
        let saved_path = pipeline.save_checkpoint(7, 7_500).unwrap();
        assert!(saved_path.exists());

        let crashed_model = TransformerLM::new(cfg.clone(), 999).unwrap();
        let mut recovered_pipeline = FaultTolerantPipeline::new(
            crashed_model,
            cluster_nodes(),
            ActivationCodec::F32,
            RelayFallbackBus::new(),
            HeartbeatConfig::default(),
            2,
        )
        .unwrap();
        recovered_pipeline.attach_checkpointer(checkpointer);
        let recovered_round = recovered_pipeline.recover_latest_checkpoint().unwrap();
        assert_eq!(recovered_round, 7);

        let expected = model.forward(&tokens, 1, tokens.len()).unwrap();
        let actual = recovered_pipeline
            .model()
            .forward(&tokens, 1, tokens.len())
            .unwrap();
        let exp_vals = expected.data().to_vec_f32().unwrap();
        let act_vals = actual.data().to_vec_f32().unwrap();
        let max_diff = exp_vals
            .iter()
            .zip(&act_vals)
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(max_diff < 1e-6, "checkpoint recovery diff={max_diff}");

        let _ = fs::remove_dir_all(&dir);
    }
}
