//! Server readiness state shared between the load phase and the HTTP probes.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

/// Lifecycle readiness state reported by `/health` and `/health/ready`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Readiness {
    /// Model/runtime is still loading; probes return `503 loading`.
    Loading,
    /// Server is ready to accept inference traffic.
    Ready,
    /// Runtime failed to initialize or has no usable model.
    Unavailable,
}

impl Readiness {
    fn as_u8(self) -> u8 {
        match self {
            Self::Loading => 0,
            Self::Ready => 1,
            Self::Unavailable => 2,
        }
    }

    fn from_u8(value: u8) -> Self {
        match value {
            1 => Self::Ready,
            2 => Self::Unavailable,
            _ => Self::Loading,
        }
    }

    /// Lowercase status label used in probe JSON bodies.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Loading => "loading",
            Self::Ready => "ready",
            Self::Unavailable => "unavailable",
        }
    }
}

/// Cloneable handle used by the serve/load phase to publish readiness state.
#[derive(Debug, Clone)]
pub struct ReadinessHandle {
    inner: Arc<AtomicU8>,
}

impl ReadinessHandle {
    /// Create a handle initialized to `initial`.
    #[must_use]
    pub fn new(initial: Readiness) -> Self {
        Self {
            inner: Arc::new(AtomicU8::new(initial.as_u8())),
        }
    }

    /// Publish a new readiness state.
    pub fn set(&self, state: Readiness) {
        self.inner.store(state.as_u8(), Ordering::Release);
    }

    /// Current readiness state.
    #[must_use]
    pub fn get(&self) -> Readiness {
        Readiness::from_u8(self.inner.load(Ordering::Acquire))
    }

    /// Mark the server ready.
    pub fn mark_ready(&self) {
        self.set(Readiness::Ready);
    }

    /// Mark the server unavailable.
    pub fn mark_unavailable(&self) {
        self.set(Readiness::Unavailable);
    }
}

impl Default for ReadinessHandle {
    fn default() -> Self {
        Self::new(Readiness::Ready)
    }
}
