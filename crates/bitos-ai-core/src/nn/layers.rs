//! Core neural network layers (`Linear`, `Embedding`, `Dropout`).

use crate::autograd::Var;
use crate::dtype::{DType, Device};
use crate::error::{CoreError, CoreResult};
use crate::rng::SeededRng;
use crate::shape::Shape;
use crate::storage::TensorStorage;
use crate::tensor::Tensor;

/// Affine linear transformation `y = x @ W^T + b`.
#[derive(Debug, Clone)]
pub struct Linear {
    /// Weight matrix of shape `[out_features, in_features]`.
    pub weight: Var,
    /// Optional bias vector of shape `[out_features]`.
    pub bias: Option<Var>,
}

impl Linear {
    /// Create a new `Linear` layer with deterministic `1 / sqrt(in_features)` normal init.
    pub fn new(
        in_features: usize,
        out_features: usize,
        with_bias: bool,
        seed: u64,
    ) -> CoreResult<Self> {
        if in_features == 0 || out_features == 0 {
            return Err(CoreError::InvalidShape {
                shape: vec![out_features, in_features],
                reason: "Linear dimensions must be > 0".into(),
            });
        }
        let std = (1.0 / (in_features as f32)).sqrt();
        let weight = Var::param(Tensor::randn_with(
            [out_features, in_features],
            0.0,
            std,
            seed,
            DType::F32,
            Device::Cpu,
        )?);
        let bias = if with_bias {
            Some(Var::param(Tensor::zeros(
                [out_features],
                DType::F32,
                Device::Cpu,
            )?))
        } else {
            None
        };
        Ok(Self { weight, bias })
    }

    /// Apply `x @ weight^T (+ bias)` supporting 2-D `[B, in]` or N-D `[..., in]` inputs.
    pub fn forward(&self, x: &Var) -> CoreResult<Var> {
        let wt = self.weight.transpose(0, 1)?;
        let out = x.matmul(&wt)?;
        match &self.bias {
            Some(b) => out.add(b),
            None => Ok(out),
        }
    }

    /// Borrow learnable parameters.
    #[must_use]
    pub fn parameters(&self) -> Vec<&Var> {
        let mut params = vec![&self.weight];
        if let Some(b) = &self.bias {
            params.push(b);
        }
        params
    }

    /// Mutably borrow learnable parameters for optimizer updates.
    pub fn parameters_mut(&mut self) -> Vec<&mut Var> {
        let mut params = vec![&mut self.weight];
        if let Some(b) = &mut self.bias {
            params.push(b);
        }
        params
    }
}

/// Token / discrete-index embedding lookup table of shape `[vocab_size, embed_dim]`.
#[derive(Debug, Clone)]
pub struct Embedding {
    /// Embedding matrix of shape `[vocab_size, embed_dim]`.
    pub weight: Var,
}

impl Embedding {
    /// Create a new `Embedding` table with deterministic normal initialization (`std = 0.02`).
    pub fn new(vocab_size: usize, embed_dim: usize, seed: u64) -> CoreResult<Self> {
        if vocab_size == 0 || embed_dim == 0 {
            return Err(CoreError::InvalidShape {
                shape: vec![vocab_size, embed_dim],
                reason: "Embedding dimensions must be > 0".into(),
            });
        }
        let weight = Var::param(Tensor::randn_with(
            [vocab_size, embed_dim],
            0.0,
            0.02,
            seed,
            DType::F32,
            Device::Cpu,
        )?);
        Ok(Self { weight })
    }

    /// Gather embeddings for `indices` shaped as `index_shape`, returning `[...index_shape, embed_dim]`.
    pub fn forward(&self, indices: &[usize], index_shape: impl Into<Shape>) -> CoreResult<Var> {
        Var::embedding_lookup(&self.weight, indices, index_shape)
    }

    /// Borrow learnable parameters.
    #[must_use]
    pub fn parameters(&self) -> Vec<&Var> {
        vec![&self.weight]
    }

    /// Mutably borrow learnable parameters for optimizer updates.
    pub fn parameters_mut(&mut self) -> Vec<&mut Var> {
        vec![&mut self.weight]
    }
}

/// Inverted Dropout regularization layer with explicit deterministic seed (Rule #12).
#[derive(Debug, Clone, Copy)]
pub struct Dropout {
    prob: f32,
}

impl Dropout {
    /// Create a new `Dropout` layer with drop probability `prob` in `[0.0, 1.0)`.
    pub fn new(prob: f32) -> CoreResult<Self> {
        if !prob.is_finite() || !(0.0..1.0).contains(&prob) {
            return Err(CoreError::InvalidShape {
                shape: Vec::new(),
                reason: format!("Dropout probability must be in [0.0, 1.0), got {prob}"),
            });
        }
        Ok(Self { prob })
    }

    /// Configured drop probability.
    #[must_use]
    pub const fn prob(self) -> f32 {
        self.prob
    }

    /// Apply inverted dropout during training; identity during evaluation (`training = false`).
    pub fn forward(&self, x: &Var, training: bool, seed: u64) -> CoreResult<Var> {
        if !training || self.prob == 0.0 {
            return Ok(x.clone());
        }
        let len = x.shape().numel()?;
        let scale = 1.0 / (1.0 - self.prob);
        let threshold = f64::from(self.prob);
        let mut rng = SeededRng::new(seed);
        let mut mask = Vec::with_capacity(len);
        for _ in 0..len {
            let u = rng.next_open_closed_f64();
            mask.push(if u > threshold { scale } else { 0.0 });
        }
        let mask_tensor =
            Tensor::from_storage(x.shape().clone(), TensorStorage::from_f32_vec(mask))?;
        x.mul(&Var::constant(mask_tensor))
    }
}
