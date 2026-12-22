//! Loss functions (`CrossEntropyLoss`).

use crate::autograd::Var;
use crate::error::{CoreError, CoreResult};
use crate::storage::TensorStorage;
use crate::tensor::Tensor;

/// Cross-entropy loss over raw unnormalized logits with optional `ignore_index`.
#[derive(Debug, Clone, Copy, Default)]
pub struct CrossEntropyLoss {
    /// Optional target class index to exclude from loss averaging (e.g., padding or prompt tokens).
    pub ignore_index: Option<usize>,
}

impl CrossEntropyLoss {
    /// Create a new `CrossEntropyLoss` with no ignored target index.
    #[must_use]
    pub const fn new() -> Self {
        Self { ignore_index: None }
    }

    /// Create a `CrossEntropyLoss` ignoring any target equal to `ignore_index`.
    #[must_use]
    pub const fn with_ignore_index(ignore_index: usize) -> Self {
        Self {
            ignore_index: Some(ignore_index),
        }
    }

    /// Compute mean cross-entropy loss for `logits` of shape `[N, C]` and `targets` of length `N`.
    pub fn forward(&self, logits: &Var, targets: &[usize]) -> CoreResult<Var> {
        cross_entropy_loss(logits, targets, self.ignore_index)
    }
}

/// Functional mean cross-entropy loss over 2-D `logits` (`[N, C]`) and class `targets` (`len == N`).
pub fn cross_entropy_loss(
    logits: &Var,
    targets: &[usize],
    ignore_index: Option<usize>,
) -> CoreResult<Var> {
    if logits.data().rank() != 2 {
        return Err(CoreError::RankMismatch {
            expected: 2,
            actual: logits.data().rank(),
        });
    }
    let n = logits.dims()[0];
    let num_classes = logits.dims()[1];
    if targets.len() != n {
        return Err(CoreError::DataLengthMismatch {
            expected: n,
            actual: targets.len(),
        });
    }

    let mut valid_count = 0usize;
    for &t in targets {
        if ignore_index == Some(t) {
            continue;
        }
        if t >= num_classes {
            return Err(CoreError::IndexOutOfBounds {
                index: t,
                len: num_classes,
            });
        }
        valid_count += 1;
    }

    if valid_count == 0 {
        return Err(CoreError::InvalidShape {
            shape: logits.dims().to_vec(),
            reason: "cross_entropy_loss has zero non-ignored targets".into(),
        });
    }

    let inv_valid = -1.0 / (valid_count as f32);
    let mut mask = vec![0.0f32; n * num_classes];
    for (row, &t) in targets.iter().enumerate() {
        if ignore_index == Some(t) {
            continue;
        }
        mask[row * num_classes + t] = inv_valid;
    }

    let log_probs = logits.log_softmax(1)?;
    let mask_tensor =
        Tensor::from_storage(logits.shape().clone(), TensorStorage::from_f32_vec(mask))?;
    log_probs.mul(&Var::constant(mask_tensor))?.sum_all()
}
