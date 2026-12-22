//! Heterogeneous Weighted Layer Scheduler for multi-device clusters (T-10.2).
//!
//! Proportionally partitions Transformer layers across heterogeneous nodes
//! (GPU servers, laptops, Raspberry Pis) using their startup compute benchmark
//! scores, and rebalances seamlessly when a volunteer node pauses.

use std::ops::Range;

use crate::error::{NetError, NetResult};

/// Cluster participant descriptor used for weighted layer partitioning.
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterNode {
    pub node_id: String,
    pub compute_score: f64,
    pub ram_mb: u64,
    pub vram_mb: u64,
    pub available: bool,
}

/// Contiguous Transformer layer slice assigned to a specific cluster node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerAssignment {
    pub node_id: String,
    pub layers: Range<usize>,
}

/// Proportional weighted scheduler for heterogeneous inference/training clusters.
#[derive(Debug, Default, Clone, Copy)]
pub struct WeightedScheduler;

impl WeightedScheduler {
    /// Partition `0..total_layers` contiguously across available `nodes` in proportion
    /// to each node's `compute_score`.
    pub fn assign_layers(
        nodes: &[ClusterNode],
        total_layers: usize,
    ) -> NetResult<Vec<LayerAssignment>> {
        if total_layers == 0 {
            return Err(NetError::Nostr("total_layers must be > 0".into()));
        }

        let mut active: Vec<&ClusterNode> = nodes
            .iter()
            .filter(|n| n.available && n.compute_score > 0.0)
            .collect();
        if active.is_empty() {
            return Err(NetError::Nostr(
                "no available cluster nodes with positive compute_score".into(),
            ));
        }

        // Deterministic ordering: highest compute_score first, tie-break by node_id.
        active.sort_by(|a, b| {
            b.compute_score
                .total_cmp(&a.compute_score)
                .then_with(|| a.node_id.cmp(&b.node_id))
        });

        // If there are more nodes than layers, select the top `total_layers` fastest nodes.
        if active.len() > total_layers {
            active.truncate(total_layers);
        }

        let total_score: f64 = active.iter().map(|n| n.compute_score).sum();
        let n_nodes = active.len();

        // Give each active node at least 1 layer, then distribute remaining layers proportionally
        // using largest-remainder apportionment.
        let remaining = total_layers - n_nodes;
        let mut counts = vec![1usize; n_nodes];
        let mut remainders: Vec<(usize, f64)> = Vec::with_capacity(n_nodes);
        let mut assigned_extra = 0usize;

        for (i, node) in active.iter().enumerate() {
            let exact = (remaining as f64) * (node.compute_score / total_score);
            let floor = exact.floor() as usize;
            counts[i] += floor;
            assigned_extra += floor;
            remainders.push((i, exact - (floor as f64)));
        }

        remainders.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for &(idx, _) in remainders
            .iter()
            .take(remaining.saturating_sub(assigned_extra))
        {
            counts[idx] += 1;
        }

        let mut assignments = Vec::with_capacity(n_nodes);
        let mut cursor = 0usize;
        for (node, count) in active.into_iter().zip(counts) {
            let end = cursor + count;
            assignments.push(LayerAssignment {
                node_id: node.node_id.clone(),
                layers: cursor..end,
            });
            cursor = end;
        }

        debug_assert_eq!(cursor, total_layers);
        Ok(assignments)
    }

    /// Rebalance layer assignments when `paused_node_id` pauses/drains under host load.
    pub fn rebalance_on_pause(
        nodes: &[ClusterNode],
        paused_node_id: &str,
        total_layers: usize,
    ) -> NetResult<Vec<LayerAssignment>> {
        let updated: Vec<ClusterNode> = nodes
            .iter()
            .cloned()
            .map(|mut n| {
                if n.node_id == paused_node_id {
                    n.available = false;
                }
                n
            })
            .collect();
        Self::assign_layers(&updated, total_layers)
    }

    /// Rebalance layer assignments while excluding every node in `failed_node_ids`.
    pub fn rebalance_on_failure(
        nodes: &[ClusterNode],
        failed_node_ids: &[String],
        total_layers: usize,
    ) -> NetResult<Vec<LayerAssignment>> {
        let updated: Vec<ClusterNode> = nodes
            .iter()
            .cloned()
            .map(|mut n| {
                if failed_node_ids.iter().any(|id| id == &n.node_id) {
                    n.available = false;
                }
                n
            })
            .collect();
        Self::assign_layers(&updated, total_layers)
    }
}
