//! Deterministic seeded PRNG for reproducible tensor initialization and sampling (Rule #12).
//!
//! Uses SplitMix64 for fast, statistically sound, cross-platform deterministic streams
//! with zero external crate dependencies in `bitos-ai-core`.

use std::f64::consts::TAU;

/// Deterministic 64-bit pseudo-random number generator (SplitMix64).
#[derive(Debug, Clone)]
pub struct SeededRng {
    state: u64,
    cached_normal: Option<f64>,
}

impl SeededRng {
    /// Create a new generator from an explicit 64-bit seed.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: seed,
            cached_normal: None,
        }
    }

    /// Generate the next deterministic `u64`.
    #[must_use]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Generate a uniform `f64` in `(0.0, 1.0]`.
    #[must_use]
    pub fn next_open_closed_f64(&mut self) -> f64 {
        // Use upper 53 bits for full IEEE 754 f64 mantissa precision, strictly > 0.
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 1.0) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Generate a standard normal `f32` sample from `N(0, 1)` via Box-Muller transform.
    #[must_use]
    pub fn next_normal_f32(&mut self) -> f32 {
        if let Some(z1) = self.cached_normal.take() {
            return z1 as f32;
        }
        let u1 = self.next_open_closed_f64();
        let u2 = self.next_open_closed_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        let z0 = r * theta.cos();
        let z1 = r * theta.sin();
        self.cached_normal = Some(z1);
        z0 as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_produces_identical_sequence() {
        let mut a = SeededRng::new(42);
        let mut b = SeededRng::new(42);
        for _ in 0..64 {
            assert_eq!(a.next_normal_f32().to_bits(), b.next_normal_f32().to_bits());
        }
    }

    #[test]
    fn normal_samples_have_reasonable_mean_and_variance() {
        let mut rng = SeededRng::new(12345);
        let n = 10_000usize;
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        for _ in 0..n {
            let x = f64::from(rng.next_normal_f32());
            assert!(x.is_finite());
            sum += x;
            sum_sq += x * x;
        }
        let mean = sum / (n as f64);
        let var = sum_sq / (n as f64) - mean * mean;
        assert!(mean.abs() < 0.05, "mean was {mean}");
        assert!((var - 1.0).abs() < 0.08, "var was {var}");
    }
}
