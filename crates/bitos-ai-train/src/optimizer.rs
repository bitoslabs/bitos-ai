//! AdamW optimizer, global gradient norm clipping, and bit-exact state checkpointing (T-06.1).

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use bitos_ai_core::{Tensor, TensorStorage, Var};

use crate::error::{TrainError, TrainResult};

const CHECKPOINT_MAGIC: &[u8; 4] = b"BTAW";
const CHECKPOINT_VERSION: u32 = 1;

/// Hyperparameters for the decoupled [`AdamW`] optimizer.
#[derive(Debug, Clone, Copy)]
pub struct AdamWConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    /// Optional global L2 gradient norm clipping threshold (e.g., `Some(1.0)`).
    pub grad_clip: Option<f32>,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 3e-4,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.1,
            grad_clip: Some(1.0),
        }
    }
}

impl AdamWConfig {
    /// Validate optimizer hyperparameters.
    pub fn validate(&self) -> TrainResult<()> {
        if !self.lr.is_finite() || self.lr <= 0.0 {
            return Err(TrainError::InvalidConfig(format!(
                "AdamW lr must be finite and > 0, got {}",
                self.lr
            )));
        }
        if !self.beta1.is_finite() || !(0.0..1.0).contains(&self.beta1) {
            return Err(TrainError::InvalidConfig(format!(
                "AdamW beta1 must be in [0, 1), got {}",
                self.beta1
            )));
        }
        if !self.beta2.is_finite() || !(0.0..1.0).contains(&self.beta2) {
            return Err(TrainError::InvalidConfig(format!(
                "AdamW beta2 must be in [0, 1), got {}",
                self.beta2
            )));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(TrainError::InvalidConfig(format!(
                "AdamW eps must be > 0, got {}",
                self.eps
            )));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(TrainError::InvalidConfig(format!(
                "AdamW weight_decay must be >= 0, got {}",
                self.weight_decay
            )));
        }
        if let Some(clip) = self.grad_clip
            && (!clip.is_finite() || clip <= 0.0)
        {
            return Err(TrainError::InvalidConfig(format!(
                "AdamW grad_clip must be finite and > 0, got {clip}"
            )));
        }
        Ok(())
    }
}

/// Serializable optimizer state for bit-exact checkpoint resume.
#[derive(Debug, Clone, PartialEq)]
pub struct AdamWState {
    /// Number of completed optimizer steps.
    pub step: u64,
    /// First-moment estimates (`m`) per parameter tensor.
    pub m: Vec<Vec<f32>>,
    /// Second-moment estimates (`v`) per parameter tensor.
    pub v: Vec<Vec<f32>>,
}

impl AdamWState {
    /// Save optimizer state to a compact little-endian binary checkpoint file.
    pub fn save_to_file(&self, path: &Path) -> TrainResult<()> {
        if self.m.len() != self.v.len() {
            return Err(TrainError::Checkpoint {
                path: path.display().to_string(),
                reason: format!(
                    "AdamW state m/v parameter count mismatch: {} vs {}",
                    self.m.len(),
                    self.v.len()
                ),
            });
        }
        for (i, (m_vec, v_vec)) in self.m.iter().zip(self.v.iter()).enumerate() {
            if m_vec.len() != v_vec.len() {
                return Err(TrainError::Checkpoint {
                    path: path.display().to_string(),
                    reason: format!(
                        "AdamW state m/v length mismatch at param {i}: {} vs {}",
                        m_vec.len(),
                        v_vec.len()
                    ),
                });
            }
        }
        let file_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("adamw-state.bin");
        let tmp = path.with_file_name(format!(".{file_name}.tmp.{}", std::process::id()));
        let file = File::create(&tmp).map_err(|err| TrainError::Checkpoint {
            path: path.display().to_string(),
            reason: err.to_string(),
        })?;
        let mut w = BufWriter::new(file);

        let write_err = |err: std::io::Error| TrainError::Checkpoint {
            path: path.display().to_string(),
            reason: err.to_string(),
        };

        w.write_all(CHECKPOINT_MAGIC).map_err(write_err)?;
        w.write_all(&CHECKPOINT_VERSION.to_le_bytes())
            .map_err(write_err)?;
        w.write_all(&self.step.to_le_bytes()).map_err(write_err)?;
        let count = self.m.len() as u64;
        w.write_all(&count.to_le_bytes()).map_err(write_err)?;

        for (m_vec, v_vec) in self.m.iter().zip(self.v.iter()) {
            let len = m_vec.len() as u64;
            w.write_all(&len.to_le_bytes()).map_err(write_err)?;
            for &val in m_vec {
                w.write_all(&val.to_le_bytes()).map_err(write_err)?;
            }
            for &val in v_vec {
                w.write_all(&val.to_le_bytes()).map_err(write_err)?;
            }
        }

        w.flush().map_err(write_err)?;
        drop(w);
        if let Err(err) = std::fs::rename(&tmp, path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(TrainError::Checkpoint {
                path: path.display().to_string(),
                reason: err.to_string(),
            });
        }
        Ok(())
    }

    /// Load optimizer state from a binary checkpoint file created by [`Self::save_to_file`].
    pub fn load_from_file(path: &Path) -> TrainResult<Self> {
        let file = File::open(path).map_err(|err| TrainError::Checkpoint {
            path: path.display().to_string(),
            reason: err.to_string(),
        })?;
        let file_len = file
            .metadata()
            .map_err(|err| TrainError::Checkpoint {
                path: path.display().to_string(),
                reason: err.to_string(),
            })?
            .len();
        let mut consumed_bytes = 24u64;
        let mut r = BufReader::new(file);

        let read_err = |err: std::io::Error| TrainError::Checkpoint {
            path: path.display().to_string(),
            reason: err.to_string(),
        };

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).map_err(read_err)?;
        if &magic != CHECKPOINT_MAGIC {
            return Err(TrainError::Checkpoint {
                path: path.display().to_string(),
                reason: "invalid AdamW checkpoint magic header".into(),
            });
        }

        let mut u32_buf = [0u8; 4];
        r.read_exact(&mut u32_buf).map_err(read_err)?;
        let version = u32::from_le_bytes(u32_buf);
        if version != CHECKPOINT_VERSION {
            return Err(TrainError::Checkpoint {
                path: path.display().to_string(),
                reason: format!("unsupported checkpoint version {version}"),
            });
        }

        let mut u64_buf = [0u8; 8];
        r.read_exact(&mut u64_buf).map_err(read_err)?;
        let step = u64::from_le_bytes(u64_buf);

        r.read_exact(&mut u64_buf).map_err(read_err)?;
        let count_raw = u64::from_le_bytes(u64_buf);
        let count = usize::try_from(count_raw).map_err(|_| TrainError::Checkpoint {
            path: path.display().to_string(),
            reason: "AdamW checkpoint parameter count exceeds usize".into(),
        })?;
        let checkpoint_err = |reason: String| TrainError::Checkpoint {
            path: path.display().to_string(),
            reason,
        };
        if count_raw
            .checked_mul(8)
            .is_none_or(|needed| needed > file_len.saturating_sub(consumed_bytes))
        {
            return Err(checkpoint_err(
                "AdamW checkpoint parameter count exceeds file size".into(),
            ));
        }

        let mut m = Vec::with_capacity(count);
        let mut v = Vec::with_capacity(count);
        let mut f32_buf = [0u8; 4];

        for param_idx in 0..count {
            r.read_exact(&mut u64_buf).map_err(read_err)?;
            consumed_bytes += 8;
            let len_raw = u64::from_le_bytes(u64_buf);
            let len = usize::try_from(len_raw)
                .map_err(|_| checkpoint_err("AdamW checkpoint length exceeds usize".into()))?;
            let values_bytes = len_raw.checked_mul(8).ok_or_else(|| {
                checkpoint_err(format!(
                    "AdamW checkpoint param {param_idx} length overflow"
                ))
            })?;
            if values_bytes > file_len.saturating_sub(consumed_bytes) {
                return Err(checkpoint_err(format!(
                    "AdamW checkpoint param {param_idx} length {len_raw} exceeds file size"
                )));
            }
            let mut m_vec = Vec::with_capacity(len);
            let mut v_vec = Vec::with_capacity(len);
            for _ in 0..len {
                r.read_exact(&mut f32_buf).map_err(read_err)?;
                m_vec.push(f32::from_le_bytes(f32_buf));
            }
            for _ in 0..len {
                r.read_exact(&mut f32_buf).map_err(read_err)?;
                v_vec.push(f32::from_le_bytes(f32_buf));
            }
            consumed_bytes += values_bytes;
            m.push(m_vec);
            v.push(v_vec);
        }
        if consumed_bytes != file_len {
            return Err(checkpoint_err(format!(
                "AdamW checkpoint has {} trailing byte(s)",
                file_len - consumed_bytes
            )));
        }

        Ok(Self { step, m, v })
    }
}

/// Compute global L2 norm across all gradient vectors and scale in-place if it exceeds `max_norm`.
///
/// Returns the pre-clip global L2 norm.
pub fn clip_global_grad_norm(grads: &mut [Vec<f32>], max_norm: f32) -> f32 {
    let total_sq: f64 = grads
        .iter()
        .flat_map(|g| g.iter())
        .map(|&x| {
            let xf = f64::from(x);
            xf * xf
        })
        .sum();
    let total_norm = total_sq.sqrt() as f32;

    if total_norm > max_norm && total_norm > 0.0 {
        let scale = max_norm / total_norm;
        for g in grads {
            for val in g {
                *val *= scale;
            }
        }
    }

    total_norm
}

/// Decoupled AdamW optimizer with global gradient norm clipping and checkpointable state.
#[derive(Debug, Clone)]
pub struct AdamW {
    config: AdamWConfig,
    state: AdamWState,
}

impl AdamW {
    /// Initialize `AdamW` moment buffers for a list of parameter element counts.
    pub fn new(config: AdamWConfig, param_numels: &[usize]) -> TrainResult<Self> {
        config.validate()?;
        let m = param_numels.iter().map(|&n| vec![0.0f32; n]).collect();
        let v = param_numels.iter().map(|&n| vec![0.0f32; n]).collect();
        Ok(Self {
            config,
            state: AdamWState { step: 0, m, v },
        })
    }

    /// Borrow the current optimizer state (for checkpointing).
    #[must_use]
    pub const fn state(&self) -> &AdamWState {
        &self.state
    }

    /// Restore a previously saved [`AdamWState`], validating exact parameter count and sizes.
    pub fn load_state(&mut self, state: AdamWState) -> TrainResult<()> {
        if state.m.len() != self.state.m.len() || state.v.len() != self.state.v.len() {
            return Err(TrainError::InvalidConfig(format!(
                "AdamW state parameter count mismatch: expected {}, got {}",
                self.state.m.len(),
                state.m.len()
            )));
        }
        for (i, ((expected, got_m), got_v)) in self
            .state
            .m
            .iter()
            .zip(state.m.iter())
            .zip(state.v.iter())
            .enumerate()
        {
            if expected.len() != got_m.len() || expected.len() != got_v.len() {
                return Err(TrainError::InvalidConfig(format!(
                    "AdamW state size mismatch at param {i}: expected {}, got m={} v={}",
                    expected.len(),
                    got_m.len(),
                    got_v.len()
                )));
            }
        }
        self.state = state;
        Ok(())
    }

    /// Perform one AdamW update step using `self.config.lr`. Returns the pre-clip global grad norm.
    pub fn step(&mut self, params: &mut [&mut Var], grads: &[Tensor]) -> TrainResult<f32> {
        self.step_with_lr(params, grads, self.config.lr)
    }

    /// Perform one AdamW update step using an explicit scheduled learning rate `lr`.
    ///
    /// Returns the pre-clip global L2 gradient norm.
    #[allow(clippy::too_many_lines)]
    pub fn step_with_lr(
        &mut self,
        params: &mut [&mut Var],
        grads: &[Tensor],
        lr: f32,
    ) -> TrainResult<f32> {
        if !lr.is_finite() || lr <= 0.0 {
            return Err(TrainError::InvalidConfig(format!(
                "AdamW lr must be finite and > 0, got {lr}"
            )));
        }
        if params.len() != grads.len()
            || params.len() != self.state.m.len()
            || self.state.m.len() != self.state.v.len()
        {
            return Err(TrainError::InvalidConfig(format!(
                "AdamW step mismatch: params={}, grads={}, state_m={}, state_v={}",
                params.len(),
                grads.len(),
                self.state.m.len(),
                self.state.v.len()
            )));
        }

        let mut grad_vecs: Vec<Vec<f32>> = Vec::with_capacity(grads.len());
        let mut param_snapshots: Vec<(bitos_ai_core::Shape, Vec<f32>)> =
            Vec::with_capacity(params.len());
        for (i, (param, g)) in params.iter().zip(grads.iter()).enumerate() {
            if self.state.m[i].len() != self.state.v[i].len() {
                return Err(TrainError::InvalidConfig(format!(
                    "AdamW state m/v length mismatch at param {i}: {} vs {}",
                    self.state.m[i].len(),
                    self.state.v[i].len()
                )));
            }
            let param_numel = param.data().numel();
            if param_numel != self.state.m[i].len() {
                return Err(TrainError::InvalidConfig(format!(
                    "param {i} numel mismatch: expected {}, got {param_numel}",
                    self.state.m[i].len()
                )));
            }
            let v = g.to_vec_f32()?;
            if v.len() != self.state.m[i].len() {
                return Err(TrainError::InvalidConfig(format!(
                    "grad {i} length mismatch: expected {}, got {}",
                    self.state.m[i].len(),
                    v.len()
                )));
            }
            if v.iter().any(|x| !x.is_finite()) {
                return Err(TrainError::NumericalInstability {
                    step: self.state.step as usize,
                    detail: format!("non-finite gradient in parameter {i}"),
                });
            }
            grad_vecs.push(v);
            let shape = param.shape().clone();
            let data = param.data().to_vec_f32()?;
            if data.len() != self.state.m[i].len() {
                return Err(TrainError::InvalidConfig(format!(
                    "param {i} data length mismatch: expected {}, got {}",
                    self.state.m[i].len(),
                    data.len()
                )));
            }
            param_snapshots.push((shape, data));
        }

        let grad_norm = if let Some(max_norm) = self.config.grad_clip {
            clip_global_grad_norm(&mut grad_vecs, max_norm)
        } else {
            let sq: f64 = grad_vecs
                .iter()
                .flat_map(|g| g.iter())
                .map(|&x| f64::from(x) * f64::from(x))
                .sum();
            sq.sqrt() as f32
        };

        self.state.step += 1;
        let step_i32 = i32::try_from(self.state.step).unwrap_or(i32::MAX);
        let b1 = f64::from(self.config.beta1);
        let b2 = f64::from(self.config.beta2);
        let lr_f = f64::from(lr);
        let wd_f = f64::from(self.config.weight_decay);
        let eps_f = f64::from(self.config.eps);

        let bias_corr1 = 1.0 - b1.powi(step_i32);
        let bias_corr2 = 1.0 - b2.powi(step_i32);
        let AdamWState { m, v, .. } = &mut self.state;

        for ((param, (shape, mut p_data)), (g_data, (m_data, v_data))) in params
            .iter_mut()
            .zip(param_snapshots)
            .zip(grad_vecs.iter().zip(m.iter_mut().zip(v.iter_mut())))
        {
            // Standard AdamW practice: apply decoupled weight decay to 2-D+ weight matrices,
            // skipping 1-D LayerNorm/RMSNorm scales and biases.
            let apply_wd = shape.rank() >= 2 && wd_f > 0.0;
            for idx in 0..p_data.len() {
                let grad_val = f64::from(g_data[idx]);
                let m_next = b1 * f64::from(m_data[idx]) + (1.0 - b1) * grad_val;
                let v_next = b2 * f64::from(v_data[idx]) + (1.0 - b2) * grad_val * grad_val;
                m_data[idx] = m_next as f32;
                v_data[idx] = v_next as f32;

                let m_hat = m_next / bias_corr1;
                let v_hat = v_next / bias_corr2;

                let mut weight_val = f64::from(p_data[idx]);
                if apply_wd {
                    weight_val *= 1.0 - lr_f * wd_f;
                }
                weight_val -= lr_f * m_hat / (v_hat.sqrt() + eps_f);
                p_data[idx] = weight_val as f32;
            }

            let updated = Tensor::from_storage(shape, TensorStorage::from_f32_vec(p_data))?;
            **param = Var::param(updated);
        }

        Ok(grad_norm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adamw_checkpoint_save_and_resume_is_bit_identical() {
        let init_w = Tensor::from_slice(&[0.5, -0.3, 0.8, -0.2], [2, 2]).unwrap();
        let target = Var::constant(Tensor::from_slice(&[1.0, -1.0, 0.5, 0.25], [2, 2]).unwrap());
        let cfg = AdamWConfig {
            lr: 0.05,
            grad_clip: Some(1.0),
            ..AdamWConfig::default()
        };

        // Run A: 10 uninterrupted steps.
        let mut w_a = Var::param(init_w.clone());
        let mut opt_a = AdamW::new(cfg, &[4]).unwrap();
        for _ in 0..10 {
            let diff = w_a.sub(&target).unwrap();
            let loss = diff.mul(&diff).unwrap().mean_all().unwrap();
            let store = loss.backward().unwrap();
            let g = store.get(&w_a).unwrap().clone();
            opt_a.step(&mut [&mut w_a], &[g]).unwrap();
        }

        // Run B: 5 steps -> save state to disk -> reload fresh AdamW -> 5 more steps.
        let mut w_b = Var::param(init_w);
        let mut opt_b = AdamW::new(cfg, &[4]).unwrap();
        for _ in 0..5 {
            let diff = w_b.sub(&target).unwrap();
            let loss = diff.mul(&diff).unwrap().mean_all().unwrap();
            let store = loss.backward().unwrap();
            let g = store.get(&w_b).unwrap().clone();
            opt_b.step(&mut [&mut w_b], &[g]).unwrap();
        }

        let ckpt_path = std::env::temp_dir().join("bitos_ai_adamw_resume_test.bin");
        opt_b.state().save_to_file(&ckpt_path).unwrap();
        let loaded_state = AdamWState::load_from_file(&ckpt_path).unwrap();
        let _ = std::fs::remove_file(&ckpt_path);

        let mut opt_b_resumed = AdamW::new(cfg, &[4]).unwrap();
        opt_b_resumed.load_state(loaded_state).unwrap();
        for _ in 0..5 {
            let diff = w_b.sub(&target).unwrap();
            let loss = diff.mul(&diff).unwrap().mean_all().unwrap();
            let store = loss.backward().unwrap();
            let g = store.get(&w_b).unwrap().clone();
            opt_b_resumed.step(&mut [&mut w_b], &[g]).unwrap();
        }

        assert_eq!(
            w_a.data().as_f32_slice().unwrap(),
            w_b.data().as_f32_slice().unwrap()
        );
        assert_eq!(opt_a.state(), opt_b_resumed.state());
    }
}
