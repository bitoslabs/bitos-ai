//! Differentiable [`Var`], computation graph nodes, and reverse-mode `backward()` engine.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::dtype::{
    DType, Device, bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits,
};
use crate::error::{CoreError, CoreResult};
use crate::shape::Shape;
use crate::storage::TensorStorage;
use crate::tensor::Tensor;

static NEXT_VAR_ID: AtomicU64 = AtomicU64::new(1);

/// Unique identifier for a node in the autograd computation graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VarId(u64);

impl VarId {
    fn next() -> Self {
        Self(NEXT_VAR_ID.fetch_add(1, Ordering::Relaxed))
    }
}

/// Container mapping [`VarId`] to accumulated gradient tensors produced by [`Var::backward`].
#[derive(Debug, Default)]
pub struct GradStore {
    grads: HashMap<VarId, Tensor>,
}

impl GradStore {
    /// Look up the accumulated gradient for `var`, if any.
    #[must_use]
    pub fn get(&self, var: &Var) -> Option<&Tensor> {
        self.grads.get(&var.id())
    }

    fn accumulate(&mut self, id: VarId, grad: Tensor) -> CoreResult<()> {
        if let Some(existing) = self.grads.get(&id) {
            let summed = existing.add(&grad)?;
            self.grads.insert(id, summed);
        } else {
            self.grads.insert(id, grad);
        }
        Ok(())
    }
}

/// Differentiable operation recorded on a [`Var`] node (static enum dispatch — no `Box<dyn>`).
#[derive(Debug, Clone)]
enum Op {
    Leaf,
    Add(Var, Var),
    Sub(Var, Var),
    Mul(Var, Var),
    Div(Var, Var),
    Pow(Var, Var),
    Powf {
        input: Var,
        exponent: f32,
    },
    Exp(Var),
    Log(Var),
    Sqrt(Var),
    Neg(Var),
    Sigmoid(Var),
    Tanh(Var),
    AddScalar {
        input: Var,
    },
    MulScalar {
        input: Var,
        val: f32,
    },
    Clamp {
        input: Var,
        min: f32,
        max: f32,
    },
    Reshape {
        input: Var,
    },
    Transpose {
        input: Var,
        dim0: usize,
        dim1: usize,
    },
    MatMul(Var, Var),
    SumAll(Var),
    MeanAll(Var),
    Sum {
        input: Var,
        axis: usize,
        keep_dim: bool,
    },
    Mean {
        input: Var,
        axis: usize,
        keep_dim: bool,
    },
    Softmax {
        input: Var,
        axis: usize,
    },
    LogSoftmax {
        input: Var,
        axis: usize,
    },
    EmbeddingLookup {
        weight: Var,
        indices: Vec<usize>,
    },
    Rope {
        input: Var,
        cos: Tensor,
        sin: Tensor,
    },
    RepeatInterleave {
        input: Var,
        axis: usize,
        repeats: usize,
    },
    RoundToDtype {
        input: Var,
    },
}

impl Op {
    fn parents(&self) -> SmallParents {
        match self {
            Self::Leaf => SmallParents::None,
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::Pow(a, b)
            | Self::MatMul(a, b) => SmallParents::Two(a.clone(), b.clone()),
            Self::Powf { input, .. }
            | Self::Exp(input)
            | Self::Log(input)
            | Self::Sqrt(input)
            | Self::Neg(input)
            | Self::Sigmoid(input)
            | Self::Tanh(input)
            | Self::AddScalar { input }
            | Self::MulScalar { input, .. }
            | Self::Clamp { input, .. }
            | Self::Reshape { input }
            | Self::Transpose { input, .. }
            | Self::SumAll(input)
            | Self::MeanAll(input)
            | Self::Sum { input, .. }
            | Self::Mean { input, .. }
            | Self::Softmax { input, .. }
            | Self::LogSoftmax { input, .. }
            | Self::EmbeddingLookup { weight: input, .. }
            | Self::Rope { input, .. }
            | Self::RepeatInterleave { input, .. }
            | Self::RoundToDtype { input, .. } => SmallParents::One(input.clone()),
        }
    }
}

enum SmallParents {
    None,
    One(Var),
    Two(Var, Var),
}

#[derive(Debug)]
struct VarInner {
    id: VarId,
    data: Tensor,
    requires_grad: bool,
    op: Op,
    grad: Mutex<Option<Tensor>>,
}

/// Differentiable tensor wrapper recording reverse-mode autograd history.
///
/// Cloning a `Var` is `O(1)` (`Arc` clone). When `requires_grad` is `false` on all
/// inputs, operations record `Op::Leaf` with zero graph retention overhead.
#[derive(Debug, Clone)]
pub struct Var {
    inner: Arc<VarInner>,
}

impl Var {
    /// Create a leaf variable from a [`Tensor`].
    #[must_use]
    pub fn new(data: Tensor, requires_grad: bool) -> Self {
        Self {
            inner: Arc::new(VarInner {
                id: VarId::next(),
                data,
                requires_grad,
                op: Op::Leaf,
                grad: Mutex::new(None),
            }),
        }
    }

    /// Create a parameter leaf variable with `requires_grad = true`.
    #[must_use]
    pub fn param(data: Tensor) -> Self {
        Self::new(data, true)
    }

    /// Create a constant leaf variable with `requires_grad = false`.
    #[must_use]
    pub fn constant(data: Tensor) -> Self {
        Self::new(data, false)
    }

    fn from_op(data: Tensor, requires_grad: bool, op: Op) -> Self {
        let recorded_op = if requires_grad { op } else { Op::Leaf };
        Self {
            inner: Arc::new(VarInner {
                id: VarId::next(),
                data,
                requires_grad,
                op: recorded_op,
                grad: Mutex::new(None),
            }),
        }
    }

    /// Unique graph node ID.
    #[must_use]
    pub fn id(&self) -> VarId {
        self.inner.id
    }

    /// Borrow the underlying forward [`Tensor`].
    #[must_use]
    pub fn data(&self) -> &Tensor {
        &self.inner.data
    }

    /// Tensor shape metadata.
    #[must_use]
    pub fn shape(&self) -> &Shape {
        self.inner.data.shape()
    }

    /// Tensor dimension sizes.
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        self.inner.data.dims()
    }

    /// Returns `true` if gradients are tracked for this variable.
    #[must_use]
    pub fn requires_grad(&self) -> bool {
        self.inner.requires_grad
    }

    /// Return a detached leaf copy with `requires_grad = false`.
    #[must_use]
    pub fn detach(&self) -> Self {
        Self::new(self.inner.data.clone(), false)
    }

    /// Read the gradient stored on this variable after [`Self::backward`].
    pub fn grad(&self) -> CoreResult<Option<Tensor>> {
        let guard = self
            .inner
            .grad
            .lock()
            .map_err(|_| CoreError::InvalidShape {
                shape: self.dims().to_vec(),
                reason: "autograd gradient lock poisoned".into(),
            })?;
        Ok(guard.clone())
    }

    /// Clear any gradient stored on this variable.
    pub fn zero_grad(&self) -> CoreResult<()> {
        let mut guard = self
            .inner
            .grad
            .lock()
            .map_err(|_| CoreError::InvalidShape {
                shape: self.dims().to_vec(),
                reason: "autograd gradient lock poisoned".into(),
            })?;
        *guard = None;
        Ok(())
    }

    fn set_grad(&self, grad: Tensor) -> CoreResult<()> {
        let mut guard = self
            .inner
            .grad
            .lock()
            .map_err(|_| CoreError::InvalidShape {
                shape: self.dims().to_vec(),
                reason: "autograd gradient lock poisoned".into(),
            })?;
        *guard = Some(grad);
        Ok(())
    }

    /// Run reverse-mode automatic differentiation starting from this scalar (or tensor) output.
    ///
    /// Populates leaf `.grad()` buffers and returns a [`GradStore`] containing gradients
    /// for all tracked nodes in the graph.
    pub fn backward(&self) -> CoreResult<GradStore> {
        let init_grad = Tensor::ones(
            self.inner.data.shape().clone(),
            self.inner.data.dtype(),
            self.inner.data.device(),
        )?;
        self.backward_with_grad(init_grad)
    }

    /// Run reverse-mode differentiation starting with an explicit upstream gradient `grad_output`.
    pub fn backward_with_grad(&self, grad_output: Tensor) -> CoreResult<GradStore> {
        if grad_output.shape() != self.inner.data.shape() {
            return Err(CoreError::ShapeMismatch {
                expected: self.dims().to_vec(),
                actual: grad_output.dims().to_vec(),
            });
        }

        // Build topological order via iterative post-order DFS.
        let mut topo = Vec::new();
        let mut visited = HashSet::new();
        let mut stack: Vec<(Var, bool)> = vec![(self.clone(), false)];

        while let Some((node, expanded)) = stack.pop() {
            if expanded {
                topo.push(node);
                continue;
            }
            if !visited.insert(node.id()) {
                continue;
            }
            stack.push((node.clone(), true));
            match node.inner.op.parents() {
                SmallParents::None => {}
                SmallParents::One(p) => {
                    if p.requires_grad() && !visited.contains(&p.id()) {
                        stack.push((p, false));
                    }
                }
                SmallParents::Two(p0, p1) => {
                    if p0.requires_grad() && !visited.contains(&p0.id()) {
                        stack.push((p0, false));
                    }
                    if p1.requires_grad() && !visited.contains(&p1.id()) {
                        stack.push((p1, false));
                    }
                }
            }
        }

        let mut store = GradStore::default();
        store.accumulate(self.id(), grad_output)?;

        for node in topo.into_iter().rev() {
            let Some(g) = store.get(&node).cloned() else {
                continue;
            };
            propagate_node(&node, &g, &mut store)?;
            if matches!(node.inner.op, Op::Leaf) && node.requires_grad() {
                node.set_grad(g)?;
            }
        }

        Ok(store)
    }

    // ---- Differentiable forward operations ----

    /// Differentiable element-wise addition (`self + rhs`).
    pub fn add(&self, rhs: &Self) -> CoreResult<Self> {
        let out = self.inner.data.add(&rhs.inner.data)?;
        Ok(Self::from_op(
            out,
            self.requires_grad() || rhs.requires_grad(),
            Op::Add(self.clone(), rhs.clone()),
        ))
    }

    /// Differentiable element-wise subtraction (`self - rhs`).
    pub fn sub(&self, rhs: &Self) -> CoreResult<Self> {
        let out = self.inner.data.sub(&rhs.inner.data)?;
        Ok(Self::from_op(
            out,
            self.requires_grad() || rhs.requires_grad(),
            Op::Sub(self.clone(), rhs.clone()),
        ))
    }

    /// Differentiable element-wise multiplication (`self * rhs`).
    pub fn mul(&self, rhs: &Self) -> CoreResult<Self> {
        let out = self.inner.data.mul(&rhs.inner.data)?;
        Ok(Self::from_op(
            out,
            self.requires_grad() || rhs.requires_grad(),
            Op::Mul(self.clone(), rhs.clone()),
        ))
    }

    /// Differentiable element-wise division (`self / rhs`).
    pub fn div(&self, rhs: &Self) -> CoreResult<Self> {
        let out = self.inner.data.div(&rhs.inner.data)?;
        Ok(Self::from_op(
            out,
            self.requires_grad() || rhs.requires_grad(),
            Op::Div(self.clone(), rhs.clone()),
        ))
    }

    /// Differentiable element-wise power (`self ^ rhs`).
    pub fn pow(&self, rhs: &Self) -> CoreResult<Self> {
        let out = self.inner.data.pow(&rhs.inner.data)?;
        Ok(Self::from_op(
            out,
            self.requires_grad() || rhs.requires_grad(),
            Op::Pow(self.clone(), rhs.clone()),
        ))
    }

    /// Differentiable element-wise scalar power (`self ^ exponent`).
    pub fn powf(&self, exponent: f32) -> CoreResult<Self> {
        let out = self.inner.data.powf(exponent)?;
        Ok(Self::from_op(
            out,
            self.requires_grad(),
            Op::Powf {
                input: self.clone(),
                exponent,
            },
        ))
    }

    /// Differentiable natural exponential (`e^x`).
    pub fn exp(&self) -> CoreResult<Self> {
        let out = self.inner.data.exp()?;
        Ok(Self::from_op(
            out,
            self.requires_grad(),
            Op::Exp(self.clone()),
        ))
    }

    /// Differentiable natural logarithm (`ln(x)`).
    pub fn log(&self) -> CoreResult<Self> {
        let out = self.inner.data.log()?;
        Ok(Self::from_op(
            out,
            self.requires_grad(),
            Op::Log(self.clone()),
        ))
    }

    /// Differentiable square root (`sqrt(x)`).
    pub fn sqrt(&self) -> CoreResult<Self> {
        let out = self.inner.data.sqrt()?;
        Ok(Self::from_op(
            out,
            self.requires_grad(),
            Op::Sqrt(self.clone()),
        ))
    }

    /// Differentiable negation (`-x`).
    pub fn neg(&self) -> CoreResult<Self> {
        let out = self.inner.data.neg()?;
        Ok(Self::from_op(
            out,
            self.requires_grad(),
            Op::Neg(self.clone()),
        ))
    }

    /// Differentiable logistic sigmoid (`1 / (1 + e^-x)`).
    pub fn sigmoid(&self) -> CoreResult<Self> {
        let out = self.inner.data.sigmoid()?;
        Ok(Self::from_op(
            out,
            self.requires_grad(),
            Op::Sigmoid(self.clone()),
        ))
    }

    /// Differentiable hyperbolic tangent (`tanh(x)`).
    pub fn tanh(&self) -> CoreResult<Self> {
        let out = self.inner.data.tanh()?;
        Ok(Self::from_op(
            out,
            self.requires_grad(),
            Op::Tanh(self.clone()),
        ))
    }

    /// Differentiable embedding table row lookup (`weight[indices]`).
    ///
    /// `weight` must have shape `[vocab_size, embed_dim]`. Output has shape `[...index_shape, embed_dim]`.
    pub fn embedding_lookup(
        weight: &Self,
        indices: &[usize],
        index_shape: impl Into<Shape>,
    ) -> CoreResult<Self> {
        if weight.data().rank() != 2 {
            return Err(CoreError::RankMismatch {
                expected: 2,
                actual: weight.data().rank(),
            });
        }
        let index_shape = index_shape.into();
        let expected_indices = index_shape.numel()?;
        if indices.len() != expected_indices {
            return Err(CoreError::DataLengthMismatch {
                expected: expected_indices,
                actual: indices.len(),
            });
        }
        let vocab_size = weight.dims()[0];
        let embed_dim = weight.dims()[1];
        let w_c = weight.data().contiguous()?;
        let w_data = w_c.as_f32_slice()?;

        let mut out_data = Vec::with_capacity(indices.len() * embed_dim);
        for &idx in indices {
            if idx >= vocab_size {
                return Err(CoreError::IndexOutOfBounds {
                    index: idx,
                    len: vocab_size,
                });
            }
            let row = &w_data[idx * embed_dim..(idx + 1) * embed_dim];
            out_data.extend_from_slice(row);
        }

        let mut out_dims = index_shape.dims().to_vec();
        out_dims.push(embed_dim);
        let out =
            Tensor::from_storage(Shape::new(out_dims), TensorStorage::from_f32_vec(out_data))?;
        Ok(Self::from_op(
            out,
            weight.requires_grad(),
            Op::EmbeddingLookup {
                weight: weight.clone(),
                indices: indices.to_vec(),
            },
        ))
    }

    /// Differentiable half-split Rotary Positional Embedding (RoPE) rotation.
    ///
    /// Expects `self` of shape `[B, H, T, D]` (even `D`) and `cos`/`sin` of shape `[T, D / 2]`.
    pub fn apply_rope(&self, cos: &Tensor, sin: &Tensor) -> CoreResult<Self> {
        let out = apply_rope_raw(self.data(), cos, sin, false)?;
        Ok(Self::from_op(
            out,
            self.requires_grad(),
            Op::Rope {
                input: self.clone(),
                cos: cos.clone(),
                sin: sin.clone(),
            },
        ))
    }

    /// Differentiably repeat each slice along `axis` `repeats` times (used for GQA KV-head expansion).
    pub fn repeat_interleave(&self, axis: usize, repeats: usize) -> CoreResult<Self> {
        if repeats == 0 {
            return Err(CoreError::InvalidShape {
                shape: self.dims().to_vec(),
                reason: "repeat_interleave requires repeats >= 1".into(),
            });
        }
        if axis >= self.data().rank() {
            return Err(CoreError::AxisOutOfBounds {
                axis,
                rank: self.data().rank(),
            });
        }
        if repeats == 1 {
            return Ok(self.clone());
        }
        let out = repeat_interleave_raw(self.data(), axis, repeats)?;
        Ok(Self::from_op(
            out,
            self.requires_grad(),
            Op::RepeatInterleave {
                input: self.clone(),
                axis,
                repeats,
            },
        ))
    }

    /// Differentiable scalar addition (`x + val`).
    pub fn add_scalar(&self, val: f32) -> CoreResult<Self> {
        let out = self.inner.data.add_scalar(val)?;
        Ok(Self::from_op(
            out,
            self.requires_grad(),
            Op::AddScalar {
                input: self.clone(),
            },
        ))
    }

    /// Differentiable scalar multiplication (`x * val`).
    pub fn mul_scalar(&self, val: f32) -> CoreResult<Self> {
        let out = self.inner.data.mul_scalar(val)?;
        Ok(Self::from_op(
            out,
            self.requires_grad(),
            Op::MulScalar {
                input: self.clone(),
                val,
            },
        ))
    }

    /// Differentiable clamp (`x.clamp(min, max)`).
    pub fn clamp(&self, min: f32, max: f32) -> CoreResult<Self> {
        let out = self.inner.data.clamp(min, max)?;
        Ok(Self::from_op(
            out,
            self.requires_grad(),
            Op::Clamp {
                input: self.clone(),
                min,
                max,
            },
        ))
    }

    /// Round values to the nearest representable `F16`/`BF16` value while keeping `F32`
    /// storage and a straight-through gradient, emulating reduced-precision compute.
    ///
    /// `DType::F32` is an identity (returns `self` without adding a graph node).
    pub fn round_to_dtype(&self, dtype: DType) -> CoreResult<Self> {
        match dtype {
            DType::F32 => return Ok(self.clone()),
            DType::F16 | DType::BF16 => {}
            DType::I8 => {
                return Err(CoreError::UnsupportedDType {
                    op: "round_to_dtype",
                    dtype: DType::I8,
                });
            }
        }
        let values = self.inner.data.to_vec_f32()?;
        let rounded: Vec<f32> = if dtype == DType::F16 {
            values
                .into_iter()
                .map(|v| f16_bits_to_f32(f32_to_f16_bits(v)))
                .collect()
        } else {
            values
                .into_iter()
                .map(|v| bf16_bits_to_f32(f32_to_bf16_bits(v)))
                .collect()
        };
        let out = Tensor::from_storage(
            self.inner.data.shape().clone(),
            TensorStorage::from_f32_vec(rounded),
        )?;
        Ok(Self::from_op(
            out,
            self.requires_grad(),
            Op::RoundToDtype {
                input: self.clone(),
            },
        ))
    }

    /// Differentiable reshape.
    pub fn reshape(&self, new_shape: impl Into<Shape>) -> CoreResult<Self> {
        let out = self.inner.data.reshape(new_shape)?;
        Ok(Self::from_op(
            out,
            self.requires_grad(),
            Op::Reshape {
                input: self.clone(),
            },
        ))
    }

    /// Differentiable transpose swapping `dim0` and `dim1`.
    pub fn transpose(&self, dim0: usize, dim1: usize) -> CoreResult<Self> {
        let out = self.inner.data.transpose(dim0, dim1)?;
        Ok(Self::from_op(
            out,
            self.requires_grad(),
            Op::Transpose {
                input: self.clone(),
                dim0,
                dim1,
            },
        ))
    }

    /// Differentiable matrix multiplication (`self @ rhs`) supporting 2-D and batched N-D tensors.
    pub fn matmul(&self, rhs: &Self) -> CoreResult<Self> {
        let out = self.inner.data.matmul(&rhs.inner.data)?;
        Ok(Self::from_op(
            out,
            self.requires_grad() || rhs.requires_grad(),
            Op::MatMul(self.clone(), rhs.clone()),
        ))
    }

    /// Differentiable sum of all elements returning a 0-D scalar `Var`.
    pub fn sum_all(&self) -> CoreResult<Self> {
        let val = self.inner.data.sum_all()?;
        let out = Tensor::from_storage(Shape::scalar(), TensorStorage::from_f32_vec(vec![val]))?;
        Ok(Self::from_op(
            out,
            self.requires_grad(),
            Op::SumAll(self.clone()),
        ))
    }

    /// Differentiable mean of all elements returning a 0-D scalar `Var`.
    pub fn mean_all(&self) -> CoreResult<Self> {
        let val = self.inner.data.mean_all()?;
        let out = Tensor::from_storage(Shape::scalar(), TensorStorage::from_f32_vec(vec![val]))?;
        Ok(Self::from_op(
            out,
            self.requires_grad(),
            Op::MeanAll(self.clone()),
        ))
    }

    /// Differentiable sum along `axis`.
    pub fn sum(&self, axis: usize, keep_dim: bool) -> CoreResult<Self> {
        let out = self.inner.data.sum(axis, keep_dim)?;
        Ok(Self::from_op(
            out,
            self.requires_grad(),
            Op::Sum {
                input: self.clone(),
                axis,
                keep_dim,
            },
        ))
    }

    /// Differentiable mean along `axis`.
    pub fn mean(&self, axis: usize, keep_dim: bool) -> CoreResult<Self> {
        let out = self.inner.data.mean(axis, keep_dim)?;
        Ok(Self::from_op(
            out,
            self.requires_grad(),
            Op::Mean {
                input: self.clone(),
                axis,
                keep_dim,
            },
        ))
    }

    /// Differentiable numerically stable softmax along `axis`.
    pub fn softmax(&self, axis: usize) -> CoreResult<Self> {
        let out = self.inner.data.softmax(axis)?;
        Ok(Self::from_op(
            out,
            self.requires_grad(),
            Op::Softmax {
                input: self.clone(),
                axis,
            },
        ))
    }

    /// Differentiable numerically stable log-softmax along `axis`.
    pub fn log_softmax(&self, axis: usize) -> CoreResult<Self> {
        let out = self.inner.data.log_softmax(axis)?;
        Ok(Self::from_op(
            out,
            self.requires_grad(),
            Op::LogSoftmax {
                input: self.clone(),
                axis,
            },
        ))
    }
}

/// Reduce a broadcasted gradient back to `target_shape` by summing over broadcast axes.
fn reduce_grad_to_shape(grad: &Tensor, target_shape: &Shape) -> CoreResult<Tensor> {
    if grad.shape() == target_shape {
        return Ok(grad.clone());
    }

    let mut current = grad.clone();
    // Sum out leading dimensions that were prepended during broadcasting.
    while current.rank() > target_shape.rank() {
        current = current.sum(0, false)?;
    }

    // Sum out axes where target_shape has size 1 and current has size > 1.
    for axis in 0..target_shape.rank() {
        if target_shape.dims()[axis] == 1 && current.dims()[axis] > 1 {
            current = current.sum(axis, true)?;
        }
    }

    if current.shape() != target_shape {
        current = current.reshape(target_shape.clone())?;
    }
    Ok(current)
}

/// Broadcast a reduced gradient `g` back to `target_shape` along `axis`.
fn expand_reduced_grad(
    g: &Tensor,
    target_shape: &Shape,
    axis: usize,
    keep_dim: bool,
) -> CoreResult<Tensor> {
    let aligned = if keep_dim {
        g.clone()
    } else {
        let mut dims = g.dims().to_vec();
        dims.insert(axis, 1);
        g.reshape(dims)?
    };
    let zeros = Tensor::zeros(target_shape.clone(), DType::F32, Device::Cpu)?;
    zeros.add(&aligned)
}

#[allow(clippy::too_many_lines)]
fn propagate_node(node: &Var, g: &Tensor, store: &mut GradStore) -> CoreResult<()> {
    match &node.inner.op {
        Op::Leaf => Ok(()),
        Op::Add(a, b) => {
            if a.requires_grad() {
                store.accumulate(a.id(), reduce_grad_to_shape(g, a.shape())?)?;
            }
            if b.requires_grad() {
                store.accumulate(b.id(), reduce_grad_to_shape(g, b.shape())?)?;
            }
            Ok(())
        }
        Op::Sub(a, b) => {
            if a.requires_grad() {
                store.accumulate(a.id(), reduce_grad_to_shape(g, a.shape())?)?;
            }
            if b.requires_grad() {
                store.accumulate(b.id(), reduce_grad_to_shape(&g.neg()?, b.shape())?)?;
            }
            Ok(())
        }
        Op::Mul(a, b) => {
            if a.requires_grad() {
                let da = g.mul(b.data())?;
                store.accumulate(a.id(), reduce_grad_to_shape(&da, a.shape())?)?;
            }
            if b.requires_grad() {
                let db = g.mul(a.data())?;
                store.accumulate(b.id(), reduce_grad_to_shape(&db, b.shape())?)?;
            }
            Ok(())
        }
        Op::Div(a, b) => {
            if a.requires_grad() {
                let da = g.div(b.data())?;
                store.accumulate(a.id(), reduce_grad_to_shape(&da, a.shape())?)?;
            }
            if b.requires_grad() {
                let b_sq = b.data().mul(b.data())?;
                let db = g.neg()?.mul(a.data())?.div(&b_sq)?;
                store.accumulate(b.id(), reduce_grad_to_shape(&db, b.shape())?)?;
            }
            Ok(())
        }
        Op::Pow(a, b) => {
            if a.requires_grad() {
                let b_minus_1 = b.data().add_scalar(-1.0)?;
                let da = g.mul(b.data())?.mul(&a.data().pow(&b_minus_1)?)?;
                store.accumulate(a.id(), reduce_grad_to_shape(&da, a.shape())?)?;
            }
            if b.requires_grad() {
                let db = g.mul(node.data())?.mul(&a.data().log()?)?;
                store.accumulate(b.id(), reduce_grad_to_shape(&db, b.shape())?)?;
            }
            Ok(())
        }
        Op::Powf { input, exponent } => {
            if input.requires_grad() {
                let d = g
                    .mul_scalar(*exponent)?
                    .mul(&input.data().powf(exponent - 1.0)?)?;
                store.accumulate(input.id(), d)?;
            }
            Ok(())
        }
        Op::Exp(input) => {
            if input.requires_grad() {
                store.accumulate(input.id(), g.mul(node.data())?)?;
            }
            Ok(())
        }
        Op::Log(input) => {
            if input.requires_grad() {
                store.accumulate(input.id(), g.div(input.data())?)?;
            }
            Ok(())
        }
        Op::Sqrt(input) => {
            if input.requires_grad() {
                let denom = node.data().mul_scalar(2.0)?;
                store.accumulate(input.id(), g.div(&denom)?)?;
            }
            Ok(())
        }
        Op::Neg(input) => {
            if input.requires_grad() {
                store.accumulate(input.id(), g.neg()?)?;
            }
            Ok(())
        }
        Op::Sigmoid(input) => {
            if input.requires_grad() {
                // d/dx sigmoid(x) = y * (1 - y)
                let y = node.data();
                let one_minus_y = y.neg()?.add_scalar(1.0)?;
                let dx = g.mul(y)?.mul(&one_minus_y)?;
                store.accumulate(input.id(), dx)?;
            }
            Ok(())
        }
        Op::Tanh(input) => {
            if input.requires_grad() {
                // d/dx tanh(x) = 1 - y^2
                let y = node.data();
                let one_minus_y2 = y.mul(y)?.neg()?.add_scalar(1.0)?;
                let dx = g.mul(&one_minus_y2)?;
                store.accumulate(input.id(), dx)?;
            }
            Ok(())
        }
        Op::AddScalar { input } => {
            if input.requires_grad() {
                store.accumulate(input.id(), g.clone())?;
            }
            Ok(())
        }
        Op::MulScalar { input, val } => {
            if input.requires_grad() {
                store.accumulate(input.id(), g.mul_scalar(*val)?)?;
            }
            Ok(())
        }
        Op::RoundToDtype { input } => {
            if input.requires_grad() {
                // Straight-through estimator: gradients bypass the rounding cast.
                store.accumulate(input.id(), g.clone())?;
            }
            Ok(())
        }
        Op::Clamp { input, min, max } => {
            if input.requires_grad() {
                let x = input.data().contiguous()?;
                let g_c = g.contiguous()?;
                let out: Vec<f32> = x
                    .as_f32_slice()?
                    .iter()
                    .zip(g_c.as_f32_slice()?.iter())
                    .map(|(&xv, &gv)| if xv >= *min && xv <= *max { gv } else { 0.0 })
                    .collect();
                let masked =
                    Tensor::from_storage(input.shape().clone(), TensorStorage::from_f32_vec(out))?;
                store.accumulate(input.id(), masked)?;
            }
            Ok(())
        }
        Op::Reshape { input } => {
            if input.requires_grad() {
                store.accumulate(input.id(), g.reshape(input.shape().clone())?)?;
            }
            Ok(())
        }
        Op::Transpose { input, dim0, dim1 } => {
            if input.requires_grad() {
                store.accumulate(input.id(), g.transpose(*dim0, *dim1)?.contiguous()?)?;
            }
            Ok(())
        }
        Op::MatMul(a, b) => {
            if a.requires_grad() {
                let b_rank = b.data().rank();
                let bt = b.data().transpose(b_rank - 2, b_rank - 1)?;
                let da = g.matmul(&bt)?;
                store.accumulate(a.id(), reduce_grad_to_shape(&da, a.shape())?)?;
            }
            if b.requires_grad() {
                let a_rank = a.data().rank();
                let at = a.data().transpose(a_rank - 2, a_rank - 1)?;
                let db = at.matmul(g)?;
                store.accumulate(b.id(), reduce_grad_to_shape(&db, b.shape())?)?;
            }
            Ok(())
        }
        Op::SumAll(input) => {
            if input.requires_grad() {
                let scale = g.sum_all()?;
                let filled = Tensor::ones(input.shape().clone(), DType::F32, Device::Cpu)?
                    .mul_scalar(scale)?;
                store.accumulate(input.id(), filled)?;
            }
            Ok(())
        }
        Op::MeanAll(input) => {
            if input.requires_grad() {
                let n = input.shape().numel()? as f32;
                let scale = g.sum_all()? / n;
                let filled = Tensor::ones(input.shape().clone(), DType::F32, Device::Cpu)?
                    .mul_scalar(scale)?;
                store.accumulate(input.id(), filled)?;
            }
            Ok(())
        }
        Op::Sum {
            input,
            axis,
            keep_dim,
        } => {
            if input.requires_grad() {
                let expanded = expand_reduced_grad(g, input.shape(), *axis, *keep_dim)?;
                store.accumulate(input.id(), expanded)?;
            }
            Ok(())
        }
        Op::Mean {
            input,
            axis,
            keep_dim,
        } => {
            if input.requires_grad() {
                let denom = input.shape().dim(*axis)? as f32;
                let expanded = expand_reduced_grad(
                    &g.mul_scalar(1.0 / denom)?,
                    input.shape(),
                    *axis,
                    *keep_dim,
                )?;
                store.accumulate(input.id(), expanded)?;
            }
            Ok(())
        }
        Op::Softmax { input, axis } => {
            if input.requires_grad() {
                // dL/dx = y * (g - sum(g * y, axis, keep_dim=true))
                let y = node.data();
                let dot = g.mul(y)?.sum(*axis, true)?;
                let dx = y.mul(&g.sub(&dot)?)?;
                store.accumulate(input.id(), dx)?;
            }
            Ok(())
        }
        Op::LogSoftmax { input, axis } => {
            if input.requires_grad() {
                // dL/dx = g - exp(y) * sum(g, axis, keep_dim=true)
                let probs = node.data().exp()?;
                let sum_g = g.sum(*axis, true)?;
                let dx = g.sub(&probs.mul(&sum_g)?)?;
                store.accumulate(input.id(), dx)?;
            }
            Ok(())
        }
        Op::EmbeddingLookup { weight, indices } => {
            if weight.requires_grad() {
                let vocab_size = weight.dims()[0];
                let embed_dim = weight.dims()[1];
                let g_c = g.contiguous()?;
                let g_data = g_c.as_f32_slice()?;
                let mut dw = vec![0.0f32; vocab_size * embed_dim];
                for (pos, &idx) in indices.iter().enumerate() {
                    let g_row = &g_data[pos * embed_dim..(pos + 1) * embed_dim];
                    let w_row = &mut dw[idx * embed_dim..(idx + 1) * embed_dim];
                    for (acc, &gv) in w_row.iter_mut().zip(g_row.iter()) {
                        *acc += gv;
                    }
                }
                let grad_tensor =
                    Tensor::from_storage(weight.shape().clone(), TensorStorage::from_f32_vec(dw))?;
                store.accumulate(weight.id(), grad_tensor)?;
            }
            Ok(())
        }
        Op::Rope { input, cos, sin } => {
            if input.requires_grad() {
                let dx = apply_rope_raw(g, cos, sin, true)?;
                store.accumulate(input.id(), dx)?;
            }
            Ok(())
        }
        Op::RepeatInterleave {
            input,
            axis,
            repeats,
        } => {
            if input.requires_grad() {
                let dx = repeat_interleave_backward_raw(g, input.shape(), *axis, *repeats)?;
                store.accumulate(input.id(), dx)?;
            }
            Ok(())
        }
    }
}

fn repeat_interleave_raw(x: &Tensor, axis: usize, repeats: usize) -> CoreResult<Tensor> {
    let dims = x.dims();
    let outer: usize = dims[..axis].iter().product();
    let axis_len = dims[axis];
    let inner: usize = dims[axis + 1..].iter().product();

    let x_c = x.contiguous()?;
    let src = x_c.as_f32_slice()?;

    let mut out_dims = dims.to_vec();
    out_dims[axis] = axis_len.checked_mul(repeats).ok_or(CoreError::Overflow {
        context: "repeat_interleave output axis length",
    })?;
    let mut out = Vec::with_capacity(src.len() * repeats);

    for o in 0..outer {
        for k in 0..axis_len {
            let start = (o * axis_len + k) * inner;
            let slice = &src[start..start + inner];
            for _ in 0..repeats {
                out.extend_from_slice(slice);
            }
        }
    }

    Tensor::from_storage(Shape::new(out_dims), TensorStorage::from_f32_vec(out))
}

fn repeat_interleave_backward_raw(
    g: &Tensor,
    input_shape: &Shape,
    axis: usize,
    repeats: usize,
) -> CoreResult<Tensor> {
    let dims = input_shape.dims();
    let outer: usize = dims[..axis].iter().product();
    let axis_len = dims[axis];
    let inner: usize = dims[axis + 1..].iter().product();

    let g_c = g.contiguous()?;
    let src = g_c.as_f32_slice()?;
    let mut out = vec![0.0f32; input_shape.numel()?];

    for o in 0..outer {
        for k in 0..axis_len {
            let out_start = (o * axis_len + k) * inner;
            let dst = &mut out[out_start..out_start + inner];
            for r in 0..repeats {
                let g_start = ((o * axis_len + k) * repeats + r) * inner;
                let g_slice = &src[g_start..g_start + inner];
                for (acc, &gv) in dst.iter_mut().zip(g_slice.iter()) {
                    *acc += gv;
                }
            }
        }
    }

    Tensor::from_storage(input_shape.clone(), TensorStorage::from_f32_vec(out))
}

/// Apply forward (`inverse = false`) or inverse (`inverse = true`, transpose rotation)
/// half-split RoPE to a 4-D tensor `[B, H, T, D]` with `cos`/`sin` of shape `[T, D/2]`.
fn apply_rope_raw(x: &Tensor, cos: &Tensor, sin: &Tensor, inverse: bool) -> CoreResult<Tensor> {
    if x.rank() != 4 {
        return Err(CoreError::RankMismatch {
            expected: 4,
            actual: x.rank(),
        });
    }
    let dims = x.dims();
    let (batch, heads, seq_len, head_dim) = (dims[0], dims[1], dims[2], dims[3]);
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(CoreError::InvalidShape {
            shape: dims.to_vec(),
            reason: format!("RoPE requires positive even head_dim, got {head_dim}"),
        });
    }
    let half = head_dim / 2;
    let expected_cache = [seq_len, half];
    if cos.dims() != expected_cache {
        return Err(CoreError::ShapeMismatch {
            expected: expected_cache.to_vec(),
            actual: cos.dims().to_vec(),
        });
    }
    if sin.dims() != expected_cache {
        return Err(CoreError::ShapeMismatch {
            expected: expected_cache.to_vec(),
            actual: sin.dims().to_vec(),
        });
    }

    let x_c = x.contiguous()?;
    let cos_c = cos.contiguous()?;
    let sin_c = sin.contiguous()?;
    let x_data = x_c.as_f32_slice()?;
    let cos_data = cos_c.as_f32_slice()?;
    let sin_data = sin_c.as_f32_slice()?;

    let mut out = vec![0.0f32; x_data.len()];
    let bh = batch * heads;

    for bh_idx in 0..bh {
        for t in 0..seq_len {
            let base = (bh_idx * seq_len + t) * head_dim;
            let trig_base = t * half;
            for d in 0..half {
                let x1 = x_data[base + d];
                let x2 = x_data[base + half + d];
                let c = cos_data[trig_base + d];
                let s = sin_data[trig_base + d];
                if inverse {
                    out[base + d] = x1 * c + x2 * s;
                    out[base + half + d] = x2 * c - x1 * s;
                } else {
                    out[base + d] = x1 * c - x2 * s;
                    out[base + half + d] = x2 * c + x1 * s;
                }
            }
        }
    }

    Tensor::from_storage(x.shape().clone(), TensorStorage::from_f32_vec(out))
}
