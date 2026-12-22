//! Volunteer Idle-Compute Resource Guard & Startup Micro-Benchmark (T-10.2).
//!
//! Protects volunteer host machines (Raspberry Pi, laptops, desktops) by enforcing
//! CPU, RAM, VRAM, thermal, battery, and user-idle thresholds with graceful job drain.

use std::time::Instant;

use bitos_ai_core::{DType, Device, Tensor};

use crate::error::{NetError, NetResult};

/// Policy thresholds for volunteer idle-compute workers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerGuardConfig {
    pub idle_only: bool,
    pub max_cpu_percent: u8,
    pub max_ram_mb: u64,
    pub max_vram_mb: u64,
    pub max_temp_celsius: u8,
    pub pause_on_battery: bool,
    pub min_user_idle_secs: u64,
}

impl Default for WorkerGuardConfig {
    fn default() -> Self {
        Self {
            idle_only: false,
            max_cpu_percent: 70,
            max_ram_mb: 4_096,
            max_vram_mb: 4_096,
            max_temp_celsius: 75,
            pause_on_battery: true,
            min_user_idle_secs: 60,
        }
    }
}

/// Point-in-time host hardware telemetry snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostTelemetry {
    pub cpu_percent: u8,
    pub used_ram_mb: u64,
    pub used_vram_mb: u64,
    pub temp_celsius: u8,
    pub on_battery: bool,
    pub user_idle_secs: u64,
}

/// Specific host resource limit that caused the worker to pause/drain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PauseReason {
    CpuOverLimit,
    RamOverLimit,
    VramOverLimit,
    ThermalOverLimit,
    OnBattery,
    HostUserActive,
}

/// Lifecycle state of a volunteer idle-compute worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerState {
    /// Accepting new inference/training tasks.
    Active,
    /// Host limit tripped while jobs are in flight: rejecting new work while draining active jobs.
    Draining,
    /// All in-flight jobs finished; worker is safely paused until host pressure subsides.
    Paused,
}

/// Result of evaluating host telemetry against [`WorkerGuardConfig`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardEvaluation {
    pub state: WorkerState,
    pub accept_new_jobs: bool,
    pub reasons: Vec<PauseReason>,
}

/// Stateful host resource guard enforcing graceful pause/drain for volunteer workers.
#[derive(Debug, Clone)]
pub struct IdleComputeGuard {
    config: WorkerGuardConfig,
    state: WorkerState,
    in_flight_jobs: usize,
}

impl IdleComputeGuard {
    /// Create a new [`IdleComputeGuard`] with `config`.
    #[must_use]
    pub const fn new(config: WorkerGuardConfig) -> Self {
        Self {
            config,
            state: WorkerState::Active,
            in_flight_jobs: 0,
        }
    }

    /// Current worker lifecycle state.
    #[must_use]
    pub const fn state(&self) -> WorkerState {
        self.state
    }

    /// Number of currently executing jobs on this worker.
    #[must_use]
    pub const fn in_flight_jobs(&self) -> usize {
        self.in_flight_jobs
    }

    /// Record that a new job was accepted (fails if worker is draining or paused).
    pub fn try_begin_job(&mut self) -> NetResult<()> {
        if self.state != WorkerState::Active {
            return Err(NetError::Nostr(format!(
                "worker cannot accept job in state {:?}",
                self.state
            )));
        }
        self.in_flight_jobs += 1;
        Ok(())
    }

    /// Record completion of an in-flight job; transitions `Draining -> Paused` when count hits 0.
    pub fn finish_job(&mut self) {
        self.in_flight_jobs = self.in_flight_jobs.saturating_sub(1);
        if self.state == WorkerState::Draining && self.in_flight_jobs == 0 {
            self.state = WorkerState::Paused;
        }
    }

    /// Evaluate `telemetry` and update worker state with graceful drain semantics.
    pub fn evaluate(&mut self, telemetry: &HostTelemetry) -> GuardEvaluation {
        let mut reasons = Vec::new();

        if telemetry.cpu_percent > self.config.max_cpu_percent {
            reasons.push(PauseReason::CpuOverLimit);
        }
        if telemetry.used_ram_mb > self.config.max_ram_mb {
            reasons.push(PauseReason::RamOverLimit);
        }
        if telemetry.used_vram_mb > self.config.max_vram_mb {
            reasons.push(PauseReason::VramOverLimit);
        }
        if telemetry.temp_celsius > self.config.max_temp_celsius {
            reasons.push(PauseReason::ThermalOverLimit);
        }
        if self.config.pause_on_battery && telemetry.on_battery {
            reasons.push(PauseReason::OnBattery);
        }
        if self.config.idle_only && telemetry.user_idle_secs < self.config.min_user_idle_secs {
            reasons.push(PauseReason::HostUserActive);
        }

        if reasons.is_empty() {
            self.state = WorkerState::Active;
        } else if self.in_flight_jobs > 0 {
            self.state = WorkerState::Draining;
        } else {
            self.state = WorkerState::Paused;
        }

        GuardEvaluation {
            state: self.state,
            accept_new_jobs: self.state == WorkerState::Active,
            reasons,
        }
    }
}

/// Startup compute micro-benchmark result advertised to the cluster scheduler.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComputeBenchmark {
    pub matrix_dim: usize,
    pub iterations: usize,
    pub elapsed_ms: f64,
    pub gflops: f64,
    /// Normalized positive compute weight used by [`crate::worker::WeightedScheduler`].
    pub compute_score: f64,
}

/// Run a fast deterministic FP32 GEMM micro-benchmark at worker startup to measure node throughput.
pub fn run_startup_compute_benchmark(
    matrix_dim: usize,
    iterations: usize,
) -> NetResult<ComputeBenchmark> {
    if matrix_dim == 0 || iterations == 0 {
        return Err(NetError::Nostr(
            "benchmark matrix_dim and iterations must be > 0".into(),
        ));
    }

    let a = Tensor::randn([matrix_dim, matrix_dim], 11, DType::F32, Device::Cpu)?;
    let b = Tensor::randn([matrix_dim, matrix_dim], 22, DType::F32, Device::Cpu)?;

    let start = Instant::now();
    for _ in 0..iterations {
        let _c = a.matmul(&b)?;
    }
    let elapsed_secs = start.elapsed().as_secs_f64().max(1e-6);
    let flops = 2.0 * (matrix_dim as f64).powi(3) * (iterations as f64);
    let gflops = (flops / elapsed_secs) / 1e9;
    let compute_score = (gflops * 10.0).max(0.1);

    Ok(ComputeBenchmark {
        matrix_dim,
        iterations,
        elapsed_ms: elapsed_secs * 1_000.0,
        gflops,
        compute_score,
    })
}
