//! Deterministic `DataLoader` with sequence packing, Train/Val split, and distributed shard offsets (T-05.7).

use crate::error::{DataError, DataResult};
use crate::shard::MmapShard;

/// Dataset split selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DatasetSplit {
    Train,
    Val,
}

/// Configuration for [`DataLoader`].
#[derive(Debug, Clone, Copy)]
pub struct DataLoaderConfig {
    /// Context sequence length `T`.
    pub seq_len: usize,
    /// Batch size `B`.
    pub batch_size: usize,
    /// Enable deterministic Fisher-Yates window shuffling (Rule #12).
    pub shuffle: bool,
    /// Explicit RNG seed for reproducible shuffling.
    pub seed: u64,
    /// Fraction of packed windows reserved for validation (in `[0.0, 1.0)`).
    pub val_ratio: f32,
    /// Distributed worker rank (`0..world_size`).
    pub rank: usize,
    /// Total number of distributed workers (`>= 1`).
    pub world_size: usize,
}

impl Default for DataLoaderConfig {
    fn default() -> Self {
        Self {
            seq_len: 512,
            batch_size: 4,
            shuffle: true,
            seed: 42,
            val_ratio: 0.1,
            rank: 0,
            world_size: 1,
        }
    }
}

/// A single packed next-token prediction batch of shape `[B, T]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Batch {
    /// Input token IDs of length `batch_size * seq_len`.
    pub input_ids: Vec<usize>,
    /// Shifted target token IDs (`input[t + 1]`) of length `batch_size * seq_len`.
    pub target_ids: Vec<usize>,
    pub batch_size: usize,
    pub seq_len: usize,
}

/// Deterministic SplitMix64 helper for reproducible Fisher-Yates shuffling.
fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn deterministic_shuffle(items: &mut [usize], seed: u64) {
    let mut state = seed;
    for i in (1..items.len()).rev() {
        let j = (next_u64(&mut state) as usize) % (i + 1);
        items.swap(i, j);
    }
}

/// Zero-copy `mmap`-backed sequence-packing `DataLoader`.
pub struct DataLoader<'a> {
    shard: &'a MmapShard,
    seq_len: usize,
    batch_size: usize,
    /// Starting token offsets for each packed window assigned to this `(split, rank)`.
    window_starts: Vec<usize>,
    cursor: usize,
    shuffle: bool,
    seed: u64,
    epoch: u64,
}

impl<'a> DataLoader<'a> {
    /// Construct a `DataLoader` over `shard` for the requested [`DatasetSplit`].
    pub fn new(
        shard: &'a MmapShard,
        config: DataLoaderConfig,
        split: DatasetSplit,
    ) -> DataResult<Self> {
        if config.seq_len == 0 || config.batch_size == 0 || config.world_size == 0 {
            return Err(DataError::Source {
                source_name: shard.meta().provenance.clone(),
                reason: "seq_len, batch_size, and world_size must be > 0".into(),
            });
        }
        if config.rank >= config.world_size {
            return Err(DataError::Source {
                source_name: shard.meta().provenance.clone(),
                reason: format!(
                    "worker rank {} must be < world_size {}",
                    config.rank, config.world_size
                ),
            });
        }
        if !config.val_ratio.is_finite() || !(0.0..1.0).contains(&config.val_ratio) {
            return Err(DataError::Source {
                source_name: shard.meta().provenance.clone(),
                reason: format!("val_ratio must be in [0.0, 1.0), got {}", config.val_ratio),
            });
        }

        // Each packed window needs `seq_len + 1` tokens (inputs[0..T] + targets[1..T+1]).
        let stride = config.seq_len;
        if shard.len() <= config.seq_len {
            return Err(DataError::InsufficientData {
                required: config.seq_len + 1,
                available: shard.len(),
            });
        }
        let total_windows = (shard.len() - 1) / stride;
        let val_count = ((total_windows as f32) * config.val_ratio)
            .round()
            .clamp(0.0, total_windows as f32) as usize;

        // Build/shuffle all windows first so the validation split is held out randomly
        // rather than always being the final contiguous token windows.
        let mut all_starts: Vec<usize> = (0..total_windows).map(|w| w * stride).collect();
        if config.shuffle {
            deterministic_shuffle(&mut all_starts, config.seed);
        }
        let selected = match split {
            DatasetSplit::Train => &all_starts[val_count..],
            DatasetSplit::Val => &all_starts[..val_count],
        };
        let all_starts = selected.to_vec();

        // Distributed shard-offset partitioning: each rank gets a disjoint slice of windows.
        let window_starts: Vec<usize> = all_starts
            .into_iter()
            .enumerate()
            .filter_map(|(idx, start)| (idx % config.world_size == config.rank).then_some(start))
            .collect();

        Ok(Self {
            shard,
            seq_len: config.seq_len,
            batch_size: config.batch_size,
            window_starts,
            cursor: 0,
            shuffle: config.shuffle,
            seed: config.seed,
            epoch: 0,
        })
    }

    /// Number of packed sequence windows assigned to this loader.
    #[must_use]
    pub fn num_windows(&self) -> usize {
        self.window_starts.len()
    }

    /// Number of complete batches `[batch_size, seq_len]` available in one epoch.
    #[must_use]
    pub fn num_batches(&self) -> usize {
        self.window_starts.len() / self.batch_size
    }

    /// Reset iterator cursor to the beginning of the next epoch.
    ///
    /// With shuffling enabled, each epoch uses a deterministic derived seed so repeated
    /// epochs visit all assigned windows in a fresh order.
    pub fn reset(&mut self) {
        self.cursor = 0;
        self.epoch = self.epoch.wrapping_add(1);
        if self.shuffle {
            let epoch_seed = self
                .seed
                .wrapping_add(self.epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            deterministic_shuffle(&mut self.window_starts, epoch_seed);
        }
    }

    /// Yield the next packed `[B, T]` batch, or `None` when fewer than `batch_size` windows remain.
    pub fn next_batch(&mut self) -> DataResult<Option<Batch>> {
        if self.cursor + self.batch_size > self.window_starts.len() {
            return Ok(None);
        }
        let total = self.batch_size * self.seq_len;
        let mut input_ids = Vec::with_capacity(total);
        let mut target_ids = Vec::with_capacity(total);

        for i in 0..self.batch_size {
            let start = self.window_starts[self.cursor + i];
            self.shard
                .read_into_usize(start, self.seq_len, &mut input_ids)?;
            self.shard
                .read_into_usize(start + 1, self.seq_len, &mut target_ids)?;
        }
        self.cursor += self.batch_size;

        Ok(Some(Batch {
            input_ids,
            target_ids,
            batch_size: self.batch_size,
            seq_len: self.seq_len,
        }))
    }
}
