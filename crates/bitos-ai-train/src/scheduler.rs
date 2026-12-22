//! Learning rate schedulers: Linear Warmup + Cosine Decay / Constant / Step (T-06.2).

use std::f64::consts::PI;

use crate::error::{TrainError, TrainResult};

/// Post-warmup learning rate decay schedule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LrSchedule {
    /// Hold `base_lr` constant after warmup.
    Constant,
    /// Cosine annealing from `base_lr` down to `min_lr` over `warmup_steps..max_steps`.
    CosineDecay { min_lr: f32 },
    /// Multiplicative step decay (`base_lr * gamma^(k)`) every `step_size` steps after warmup.
    StepDecay { step_size: usize, gamma: f32 },
}

/// Deterministic, stateless step-indexed learning rate scheduler (resumes identically at any step).
#[derive(Debug, Clone, Copy)]
pub struct LrScheduler {
    base_lr: f32,
    warmup_steps: usize,
    max_steps: usize,
    schedule: LrSchedule,
}

impl LrScheduler {
    /// Construct and validate an [`LrScheduler`].
    pub fn new(
        base_lr: f32,
        warmup_steps: usize,
        max_steps: usize,
        schedule: LrSchedule,
    ) -> TrainResult<Self> {
        if !base_lr.is_finite() || base_lr <= 0.0 {
            return Err(TrainError::InvalidConfig(format!(
                "base_lr must be finite and > 0.0, got {base_lr}"
            )));
        }
        if max_steps == 0 {
            return Err(TrainError::InvalidConfig(
                "max_steps must be greater than 0".into(),
            ));
        }
        if warmup_steps > max_steps {
            return Err(TrainError::InvalidConfig(format!(
                "warmup_steps ({warmup_steps}) must not exceed max_steps ({max_steps})"
            )));
        }
        match schedule {
            LrSchedule::Constant => {}
            LrSchedule::CosineDecay { min_lr } => {
                if !min_lr.is_finite() || min_lr < 0.0 || min_lr > base_lr {
                    return Err(TrainError::InvalidConfig(format!(
                        "min_lr ({min_lr}) must be finite and in [0.0, base_lr ({base_lr})]"
                    )));
                }
            }
            LrSchedule::StepDecay { step_size, gamma } => {
                if step_size == 0 || !gamma.is_finite() || gamma <= 0.0 || gamma > 1.0 {
                    return Err(TrainError::InvalidConfig(format!(
                        "StepDecay requires step_size > 0 and gamma in (0, 1], got step_size={step_size}, gamma={gamma}"
                    )));
                }
            }
        }
        Ok(Self {
            base_lr,
            warmup_steps,
            max_steps,
            schedule,
        })
    }

    /// Compute the exact learning rate for 0-based optimizer `step`.
    #[must_use]
    pub fn lr_at(&self, step: usize) -> f32 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            let ratio = ((step + 1) as f64) / (self.warmup_steps as f64);
            return (f64::from(self.base_lr) * ratio) as f32;
        }

        match self.schedule {
            LrSchedule::Constant => self.base_lr,
            LrSchedule::CosineDecay { min_lr } => {
                if step >= self.max_steps {
                    return min_lr;
                }
                let decay_steps = self.max_steps.saturating_sub(self.warmup_steps).max(1);
                let progress =
                    ((step - self.warmup_steps) as f64 / (decay_steps as f64)).clamp(0.0, 1.0);
                let cosine = f64::midpoint(1.0, (PI * progress).cos());
                let min_f = f64::from(min_lr);
                let base_f = f64::from(self.base_lr);
                (min_f + (base_f - min_f) * cosine) as f32
            }
            LrSchedule::StepDecay { step_size, gamma } => {
                let elapsed = step.saturating_sub(self.warmup_steps);
                let periods = i32::try_from(elapsed / step_size).unwrap_or(i32::MAX);
                (f64::from(self.base_lr) * f64::from(gamma).powi(periods)) as f32
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_schedule_with_linear_warmup_matches_analytical_curve() {
        let sched =
            LrScheduler::new(1e-3, 10, 110, LrSchedule::CosineDecay { min_lr: 1e-4 }).unwrap();

        // Warmup ramps linearly from 1e-4 at step 0 to 1e-3 at step 9.
        assert!((sched.lr_at(0) - 1e-4).abs() < 1e-7);
        assert!((sched.lr_at(4) - 5e-4).abs() < 1e-7);
        assert!((sched.lr_at(9) - 1e-3).abs() < 1e-7);

        // Start of cosine decay (step 10) == base_lr.
        assert!((sched.lr_at(10) - 1e-3).abs() < 1e-7);
        // Midpoint of cosine decay (step 60) == (base_lr + min_lr) / 2 = 5.5e-4.
        assert!((sched.lr_at(60) - 5.5e-4).abs() < 1e-6);
        // End of cosine decay (step >= 110) == min_lr.
        assert!((sched.lr_at(110) - 1e-4).abs() < 1e-7);
        assert!((sched.lr_at(200) - 1e-4).abs() < 1e-7);
    }

    #[test]
    fn constant_and_step_decay_schedules_work() {
        let c = LrScheduler::new(1e-3, 0, 50, LrSchedule::Constant).unwrap();
        assert!((c.lr_at(0) - 1e-3).abs() < 1e-7);
        assert!((c.lr_at(49) - 1e-3).abs() < 1e-7);

        let s = LrScheduler::new(
            1e-2,
            2,
            20,
            LrSchedule::StepDecay {
                step_size: 5,
                gamma: 0.5,
            },
        )
        .unwrap();
        assert!((s.lr_at(2) - 1e-2).abs() < 1e-7);
        assert!((s.lr_at(7) - 5e-3).abs() < 1e-7);
        assert!((s.lr_at(12) - 2.5e-3).abs() < 1e-7);
    }
}
