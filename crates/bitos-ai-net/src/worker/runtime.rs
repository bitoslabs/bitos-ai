//! Volunteer worker lifecycle runtime (T-10.2).
//!
//! Wraps [`IdleComputeGuard`] with job admission, graceful drain, resume, and
//! cumulative lifecycle statistics accounting for volunteer worker hosts.

use crate::error::{NetError, NetResult};

use super::idle_guard::{
    GuardEvaluation, HostTelemetry, IdleComputeGuard, WorkerGuardConfig, WorkerState,
};

/// Cumulative lifecycle statistics for a volunteer worker runtime.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WorkerRuntimeStats {
    pub jobs_accepted: u64,
    pub jobs_completed: u64,
    pub jobs_failed: u64,
    pub jobs_rejected: u64,
    /// Number of Active -> (Draining|Paused) transitions.
    pub pauses: u64,
    /// Number of (Draining|Paused) -> Active transitions.
    pub resumes: u64,
}

/// Volunteer worker lifecycle runtime wrapping the host idle-compute guard with
/// job admission, drain, resume, and statistics accounting.
#[derive(Debug, Clone)]
pub struct WorkerRuntime {
    guard: IdleComputeGuard,
    config: WorkerGuardConfig,
    stats: WorkerRuntimeStats,
}

impl WorkerRuntime {
    /// Create a runtime with a validated [`WorkerGuardConfig`].
    ///
    /// Thresholds must satisfy `max_cpu_percent <= 100`, `max_ram_mb > 0`, and
    /// `max_temp_celsius <= 120`. `max_vram_mb == 0` is allowed (GPU-less hosts);
    /// `min_user_idle_secs` accepts any value.
    ///
    /// # Errors
    ///
    /// Returns [`NetError::ResourceLimit`] when a threshold is out of range.
    pub fn new(config: WorkerGuardConfig) -> NetResult<Self> {
        if config.max_cpu_percent > 100 {
            return Err(NetError::ResourceLimit(format!(
                "max_cpu_percent must be <= 100, got {}",
                config.max_cpu_percent
            )));
        }
        if config.max_ram_mb == 0 {
            return Err(NetError::ResourceLimit("max_ram_mb must be > 0".to_owned()));
        }
        if config.max_temp_celsius > 120 {
            return Err(NetError::ResourceLimit(format!(
                "max_temp_celsius must be <= 120, got {}",
                config.max_temp_celsius
            )));
        }

        let guard = IdleComputeGuard::new(config.clone());
        Ok(Self {
            guard,
            config,
            stats: WorkerRuntimeStats::default(),
        })
    }

    /// Borrow the guard policy.
    #[must_use]
    pub const fn config(&self) -> &WorkerGuardConfig {
        &self.config
    }

    /// Evaluate telemetry, update lifecycle state, and account pause/resume transitions.
    pub fn evaluate(&mut self, telemetry: &HostTelemetry) -> GuardEvaluation {
        let previous_state = self.guard.state();
        let evaluation = self.guard.evaluate(telemetry);
        let new_state = evaluation.state;

        if previous_state != WorkerState::Active && new_state == WorkerState::Active {
            self.stats.resumes = self.stats.resumes.saturating_add(1);
        }
        if previous_state == WorkerState::Active && new_state != WorkerState::Active {
            self.stats.pauses = self.stats.pauses.saturating_add(1);
        }

        evaluation
    }

    /// Current lifecycle state.
    #[must_use]
    pub const fn state(&self) -> WorkerState {
        self.guard.state()
    }

    /// Whether the worker currently accepts new jobs (state == Active).
    #[must_use]
    pub const fn accept_new_jobs(&self) -> bool {
        matches!(self.guard.state(), WorkerState::Active)
    }

    /// Number of currently in-flight jobs.
    #[must_use]
    pub const fn in_flight_jobs(&self) -> usize {
        self.guard.in_flight_jobs()
    }

    /// Borrow cumulative statistics.
    #[must_use]
    pub const fn stats(&self) -> WorkerRuntimeStats {
        self.stats
    }

    /// Admit a new job.
    ///
    /// # Errors
    ///
    /// If the worker is not [`WorkerState::Active`], increments `jobs_rejected`
    /// and returns [`NetError::ResourceLimit`].
    pub fn try_start_job(&mut self) -> NetResult<()> {
        let state = self.guard.state();
        if state != WorkerState::Active {
            self.stats.jobs_rejected = self.stats.jobs_rejected.saturating_add(1);
            return Err(NetError::ResourceLimit(format!(
                "worker is {state:?} and cannot accept new jobs"
            )));
        }
        self.guard
            .try_begin_job()
            .map_err(|err| NetError::ResourceLimit(err.to_string()))?;
        self.stats.jobs_accepted = self.stats.jobs_accepted.saturating_add(1);
        Ok(())
    }

    /// Complete an in-flight job. Decrements the in-flight count and increments
    /// `jobs_completed` or `jobs_failed`; triggers the `Draining -> Paused`
    /// transition through [`IdleComputeGuard`] when the in-flight count hits zero.
    pub fn finish_job(&mut self, success: bool) {
        let had_job = self.guard.in_flight_jobs() > 0;
        self.guard.finish_job();
        if had_job {
            if success {
                self.stats.jobs_completed = self.stats.jobs_completed.saturating_add(1);
            } else {
                self.stats.jobs_failed = self.stats.jobs_failed.saturating_add(1);
            }
        }
    }

    /// Convenience: evaluate `telemetry`, try to admit a job, run `job`, then finish it.
    ///
    /// If admission is rejected, `job` is not called and the [`NetError::ResourceLimit`]
    /// error is returned.
    ///
    /// # Errors
    ///
    /// Propagates admission rejection or any error returned by `job`.
    pub fn run_job<T, F>(&mut self, telemetry: &HostTelemetry, job: F) -> NetResult<T>
    where
        F: FnOnce() -> NetResult<T>,
    {
        self.evaluate(telemetry);
        self.try_start_job()?;
        let result = job();
        self.finish_job(result.is_ok());
        result
    }
}

#[cfg(all(test, feature = "idle-guard"))]
mod tests {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;
    use crate::error::NetError;
    use crate::worker::idle_guard::{PauseReason, WorkerState};

    fn valid_config() -> WorkerGuardConfig {
        WorkerGuardConfig {
            idle_only: false,
            max_cpu_percent: 70,
            max_ram_mb: 4_096,
            max_vram_mb: 4_096,
            max_temp_celsius: 75,
            pause_on_battery: true,
            min_user_idle_secs: 60,
        }
    }

    fn healthy_telemetry() -> HostTelemetry {
        HostTelemetry {
            cpu_percent: 25,
            used_ram_mb: 1_024,
            used_vram_mb: 512,
            temp_celsius: 52,
            on_battery: false,
            user_idle_secs: 180,
        }
    }

    fn overloaded_telemetry() -> HostTelemetry {
        HostTelemetry {
            cpu_percent: 95,
            used_ram_mb: 1_024,
            used_vram_mb: 512,
            temp_celsius: 90,
            on_battery: true,
            user_idle_secs: 5,
        }
    }

    #[test]
    fn new_rejects_invalid_thresholds() {
        let mut cfg = valid_config();
        cfg.max_cpu_percent = 101;
        assert!(matches!(
            WorkerRuntime::new(cfg),
            Err(NetError::ResourceLimit(_))
        ));

        let mut cfg = valid_config();
        cfg.max_ram_mb = 0;
        assert!(matches!(
            WorkerRuntime::new(cfg),
            Err(NetError::ResourceLimit(_))
        ));

        let mut cfg = valid_config();
        cfg.max_temp_celsius = 121;
        assert!(matches!(
            WorkerRuntime::new(cfg),
            Err(NetError::ResourceLimit(_))
        ));
    }

    #[test]
    fn new_accepts_valid_boundaries() {
        let mut cfg = valid_config();
        cfg.max_cpu_percent = 100;
        cfg.max_temp_celsius = 120;
        cfg.max_vram_mb = 0;
        cfg.min_user_idle_secs = u64::MAX;
        let runtime = WorkerRuntime::new(cfg.clone()).unwrap();
        assert_eq!(runtime.config(), &cfg);
        assert_eq!(runtime.state(), WorkerState::Active);
        assert!(runtime.accept_new_jobs());
        assert_eq!(runtime.in_flight_jobs(), 0);
        assert_eq!(runtime.stats(), WorkerRuntimeStats::default());
    }

    #[test]
    fn healthy_lifecycle_accounts_jobs_and_transitions() {
        let mut runtime = WorkerRuntime::new(valid_config()).unwrap();

        let eval = runtime.evaluate(&healthy_telemetry());
        assert_eq!(eval.state, WorkerState::Active);
        assert!(eval.accept_new_jobs);
        assert_eq!(runtime.stats().resumes, 0);
        assert_eq!(runtime.stats().pauses, 0);

        runtime.try_start_job().unwrap();
        assert_eq!(runtime.in_flight_jobs(), 1);
        assert_eq!(runtime.stats().jobs_accepted, 1);
        runtime.finish_job(true);
        assert_eq!(runtime.in_flight_jobs(), 0);
        assert_eq!(runtime.stats().jobs_completed, 1);

        runtime.try_start_job().unwrap();
        runtime.finish_job(false);
        assert_eq!(runtime.stats().jobs_accepted, 2);
        assert_eq!(runtime.stats().jobs_failed, 1);
        assert_eq!(runtime.stats().jobs_completed, 1);

        let ran = runtime
            .run_job(&healthy_telemetry(), || Ok::<u32, NetError>(42))
            .unwrap();
        assert_eq!(ran, 42);
        assert_eq!(runtime.stats().jobs_accepted, 3);
        assert_eq!(runtime.stats().jobs_completed, 2);
        assert_eq!(runtime.in_flight_jobs(), 0);

        // Overloaded with no jobs -> Paused; pause counted once.
        let eval_paused = runtime.evaluate(&overloaded_telemetry());
        assert_eq!(eval_paused.state, WorkerState::Paused);
        assert_eq!(runtime.stats().pauses, 1);

        // Repeated evaluation while paused does not add pauses.
        runtime.evaluate(&overloaded_telemetry());
        assert_eq!(runtime.stats().pauses, 1);

        // Admission rejected while paused.
        assert!(matches!(
            runtime.try_start_job(),
            Err(NetError::ResourceLimit(_))
        ));
        assert_eq!(runtime.stats().jobs_rejected, 1);
        assert_eq!(runtime.in_flight_jobs(), 0);

        // Healthy again -> resumes counted once.
        let eval_resumed = runtime.evaluate(&healthy_telemetry());
        assert_eq!(eval_resumed.state, WorkerState::Active);
        assert_eq!(runtime.stats().resumes, 1);
    }

    #[test]
    fn drain_semantics_rejects_new_jobs_until_in_flight_finishes() {
        let mut runtime = WorkerRuntime::new(valid_config()).unwrap();

        runtime.try_start_job().unwrap();
        assert_eq!(runtime.in_flight_jobs(), 1);

        let eval_drain = runtime.evaluate(&overloaded_telemetry());
        assert_eq!(eval_drain.state, WorkerState::Draining);
        assert!(!eval_drain.accept_new_jobs);
        assert!(!runtime.accept_new_jobs());
        assert_eq!(runtime.stats().pauses, 1);

        assert!(matches!(
            runtime.try_start_job(),
            Err(NetError::ResourceLimit(_))
        ));
        assert_eq!(runtime.stats().jobs_rejected, 1);
        assert_eq!(runtime.in_flight_jobs(), 1);

        let called = AtomicBool::new(false);
        let rejected = runtime.run_job(&overloaded_telemetry(), || {
            called.store(true, Ordering::SeqCst);
            Ok::<(), NetError>(())
        });
        assert!(matches!(rejected, Err(NetError::ResourceLimit(_))));
        assert!(!called.load(Ordering::SeqCst));
        // State remains Draining: still one job in flight.
        assert_eq!(runtime.state(), WorkerState::Draining);
        assert_eq!(runtime.stats().pauses, 1);

        runtime.finish_job(true);
        assert_eq!(runtime.state(), WorkerState::Paused);
        assert_eq!(runtime.in_flight_jobs(), 0);
        assert_eq!(runtime.stats().jobs_completed, 1);
        // Draining -> Paused is not counted as a new pause.
        assert_eq!(runtime.stats().pauses, 1);

        let eval_resumed = runtime.evaluate(&healthy_telemetry());
        assert_eq!(eval_resumed.state, WorkerState::Active);
        assert_eq!(runtime.stats().resumes, 1);
    }

    #[test]
    fn run_job_rejects_without_calling_job_and_propagates_job_error() {
        let mut runtime = WorkerRuntime::new(valid_config()).unwrap();

        let called = Cell::new(false);
        let result = runtime.run_job(&overloaded_telemetry(), || {
            called.set(true);
            Ok::<(), NetError>(())
        });
        assert!(matches!(result, Err(NetError::ResourceLimit(_))));
        assert!(!called.get());
        assert_eq!(runtime.stats().jobs_rejected, 1);
        assert_eq!(runtime.stats().jobs_accepted, 0);
        assert_eq!(runtime.in_flight_jobs(), 0);

        let failed = runtime.run_job(&healthy_telemetry(), || {
            Err::<(), NetError>(NetError::P2p("job failed".to_owned()))
        });
        assert!(matches!(failed, Err(NetError::P2p(_))));
        assert_eq!(runtime.stats().jobs_accepted, 1);
        assert_eq!(runtime.stats().jobs_failed, 1);
        assert_eq!(runtime.in_flight_jobs(), 0);
    }

    #[test]
    fn config_thresholds_are_reflected() {
        // idle_only: low user idle time pauses the worker.
        let mut idle_cfg = valid_config();
        idle_cfg.idle_only = true;
        idle_cfg.min_user_idle_secs = 60;
        let mut runtime = WorkerRuntime::new(idle_cfg).unwrap();
        let active_user = HostTelemetry {
            user_idle_secs: 10,
            ..healthy_telemetry()
        };
        let eval = runtime.evaluate(&active_user);
        assert_eq!(eval.state, WorkerState::Paused);
        assert!(eval.reasons.contains(&PauseReason::HostUserActive));

        // pause_on_battery: false ignores battery state.
        let mut battery_cfg = valid_config();
        battery_cfg.pause_on_battery = false;
        let mut runtime = WorkerRuntime::new(battery_cfg).unwrap();
        let on_battery = HostTelemetry {
            on_battery: true,
            ..healthy_telemetry()
        };
        let eval = runtime.evaluate(&on_battery);
        assert_eq!(eval.state, WorkerState::Active);
        assert_eq!(eval.reasons, Vec::<PauseReason>::new());

        // max_temp threshold: over limit pauses, equal does not.
        let mut temp_cfg = valid_config();
        temp_cfg.max_temp_celsius = 60;
        let mut runtime = WorkerRuntime::new(temp_cfg).unwrap();
        let hot = HostTelemetry {
            temp_celsius: 61,
            ..healthy_telemetry()
        };
        let eval = runtime.evaluate(&hot);
        assert_eq!(eval.state, WorkerState::Paused);
        assert_eq!(eval.reasons, vec![PauseReason::ThermalOverLimit]);

        let at_limit = HostTelemetry {
            temp_celsius: 60,
            ..healthy_telemetry()
        };
        let eval = runtime.evaluate(&at_limit);
        assert_eq!(eval.state, WorkerState::Active);
        assert_eq!(runtime.stats().pauses, 1);
        assert_eq!(runtime.stats().resumes, 1);
    }
}
