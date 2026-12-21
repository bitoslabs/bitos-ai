//! Tensor `Shape` and `Strides` metadata with checked arithmetic.

use std::fmt;

use crate::error::{CoreError, CoreResult};

/// N-dimensional tensor shape.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape {
    dims: Vec<usize>,
}

impl Shape {
    /// Create a new shape from dimensions.
    #[must_use]
    pub fn new(dims: Vec<usize>) -> Self {
        Self { dims }
    }

    /// Create a 0-D scalar shape.
    #[must_use]
    pub const fn scalar() -> Self {
        Self { dims: Vec::new() }
    }

    /// Dimension sizes as a slice.
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// Number of dimensions (rank).
    #[must_use]
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// Returns `true` if the tensor is 0-D (scalar).
    #[must_use]
    pub fn is_scalar(&self) -> bool {
        self.dims.is_empty()
    }

    /// Returns the size of a specific axis, checking bounds.
    pub fn dim(&self, axis: usize) -> CoreResult<usize> {
        self.dims
            .get(axis)
            .copied()
            .ok_or(CoreError::AxisOutOfBounds {
                axis,
                rank: self.rank(),
            })
    }

    /// Total number of elements, checked against `usize` overflow.
    pub fn numel(&self) -> CoreResult<usize> {
        self.dims.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d).ok_or(CoreError::Overflow {
                context: "shape element count",
            })
        })
    }

    /// Compute row-major (C-contiguous) strides for this shape.
    pub fn contiguous_strides(&self) -> CoreResult<Strides> {
        let mut strides = vec![0usize; self.dims.len()];
        let mut stride = 1usize;
        for (i, &dim) in self.dims.iter().enumerate().rev() {
            strides[i] = stride;
            stride = stride.checked_mul(dim).ok_or(CoreError::Overflow {
                context: "contiguous strides",
            })?;
        }
        Ok(Strides::new(strides))
    }

    /// Compute the NumPy/PyTorch-compatible broadcast shape of `self` and `other`.
    pub fn broadcast_with(&self, other: &Self) -> CoreResult<Self> {
        let rank = self.rank().max(other.rank());
        let mut out = vec![0usize; rank];

        for i in 0..rank {
            let a = if i < rank - self.rank() {
                1
            } else {
                self.dims[i - (rank - self.rank())]
            };
            let b = if i < rank - other.rank() {
                1
            } else {
                other.dims[i - (rank - other.rank())]
            };

            out[i] = if a == b {
                a
            } else if a == 1 {
                b
            } else if b == 1 {
                a
            } else {
                return Err(CoreError::ShapeMismatch {
                    expected: self.dims.clone(),
                    actual: other.dims.clone(),
                });
            };
        }

        Ok(Self::new(out))
    }
}

impl From<Vec<usize>> for Shape {
    fn from(dims: Vec<usize>) -> Self {
        Self::new(dims)
    }
}

impl From<&[usize]> for Shape {
    fn from(dims: &[usize]) -> Self {
        Self::new(dims.to_vec())
    }
}

impl<const N: usize> From<[usize; N]> for Shape {
    fn from(dims: [usize; N]) -> Self {
        Self::new(dims.to_vec())
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.dims)
    }
}

/// Element strides corresponding to each axis of a [`Shape`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Strides {
    strides: Vec<usize>,
}

impl Strides {
    /// Create strides from a vector of per-axis element steps.
    #[must_use]
    pub fn new(strides: Vec<usize>) -> Self {
        Self { strides }
    }

    /// Strides as a slice.
    #[must_use]
    pub fn as_slice(&self) -> &[usize] {
        &self.strides
    }

    /// Returns `true` if these strides represent a row-major contiguous layout for `shape`.
    #[must_use]
    pub fn is_contiguous(&self, shape: &Shape) -> bool {
        if self.strides.len() != shape.rank() {
            return false;
        }
        let mut expected = 1usize;
        for (&dim, &stride) in shape.dims().iter().rev().zip(self.strides.iter().rev()) {
            // Dimensions of size 1 do not affect memory traversal order.
            if dim == 0 {
                return true;
            }
            if dim > 1 && stride != expected {
                return false;
            }
            let Some(next) = expected.checked_mul(dim) else {
                return false;
            };
            expected = next;
        }
        true
    }

    /// Compute the flat storage offset for a multi-dimensional index.
    pub fn flat_offset(&self, indices: &[usize], shape: &Shape) -> CoreResult<usize> {
        if self.strides.len() != shape.rank() {
            return Err(CoreError::RankMismatch {
                expected: shape.rank(),
                actual: self.strides.len(),
            });
        }
        if indices.len() != shape.rank() {
            return Err(CoreError::RankMismatch {
                expected: shape.rank(),
                actual: indices.len(),
            });
        }
        let mut offset = 0usize;
        for ((&idx, &dim), &stride) in indices
            .iter()
            .zip(shape.dims().iter())
            .zip(self.strides.iter())
        {
            if idx >= dim {
                return Err(CoreError::IndexOutOfBounds {
                    index: idx,
                    len: dim,
                });
            }
            let term = idx.checked_mul(stride).ok_or(CoreError::Overflow {
                context: "stride offset multiplication",
            })?;
            offset = offset.checked_add(term).ok_or(CoreError::Overflow {
                context: "stride offset addition",
            })?;
        }
        Ok(offset)
    }

    /// Compute zero-copy broadcast strides mapping `from_shape` into `target_shape`.
    ///
    /// Broadcast axes (leading prepended axes or dimensions of size 1 expanded to > 1)
    /// receive a stride of `0`.
    pub fn broadcast_to(&self, from_shape: &Shape, target_shape: &Shape) -> CoreResult<Self> {
        if self.strides.len() != from_shape.rank() {
            return Err(CoreError::RankMismatch {
                expected: from_shape.rank(),
                actual: self.strides.len(),
            });
        }
        if from_shape.rank() > target_shape.rank() {
            return Err(CoreError::ShapeMismatch {
                expected: target_shape.dims().to_vec(),
                actual: from_shape.dims().to_vec(),
            });
        }
        let pad = target_shape.rank() - from_shape.rank();
        let mut out = vec![0usize; target_shape.rank()];

        for (target_axis, &target_dim) in target_shape.dims().iter().enumerate() {
            if target_axis < pad {
                out[target_axis] = 0;
            } else {
                let src_axis = target_axis - pad;
                let src_dim = from_shape.dims()[src_axis];
                if src_dim == target_dim {
                    out[target_axis] = self.strides[src_axis];
                } else if src_dim == 1 {
                    out[target_axis] = 0;
                } else {
                    return Err(CoreError::ShapeMismatch {
                        expected: target_shape.dims().to_vec(),
                        actual: from_shape.dims().to_vec(),
                    });
                }
            }
        }

        Ok(Self::new(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contiguous_strides_and_flat_offset() {
        let shape = Shape::from([2, 3, 4]);
        let strides = shape.contiguous_strides().unwrap();
        assert_eq!(strides.as_slice(), &[12, 4, 1]);
        assert!(strides.is_contiguous(&shape));
        assert_eq!(strides.flat_offset(&[1, 2, 3], &shape).unwrap(), 23);
    }

    #[test]
    fn detects_overflow_and_bounds() {
        let overflow_shape = Shape::from([usize::MAX, 2]);
        assert!(matches!(
            overflow_shape.numel(),
            Err(CoreError::Overflow { .. })
        ));

        let shape = Shape::from([2, 3]);
        let strides = shape.contiguous_strides().unwrap();
        assert!(matches!(
            strides.flat_offset(&[2, 0], &shape),
            Err(CoreError::IndexOutOfBounds { index: 2, len: 2 })
        ));
        assert!(matches!(
            strides.flat_offset(&[0], &shape),
            Err(CoreError::RankMismatch {
                expected: 2,
                actual: 1
            })
        ));
    }
}
