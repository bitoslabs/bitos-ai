//! Compile-time build metadata exposed by `--version`, `info`, and diagnostics.

/// Crate version from `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// Source commit (short hash) or `unknown`.
pub const COMMIT: &str = env!("BITOS_BUILD_COMMIT");
/// Commit date (YYYY-MM-DD) or `unknown`.
pub const BUILD_DATE: &str = env!("BITOS_BUILD_DATE");
/// Rust target triple.
pub const TARGET: &str = env!("BITOS_BUILD_TARGET");
/// Cargo profile (`debug`/`release`).
pub const PROFILE: &str = env!("BITOS_BUILD_PROFILE");
/// Comma-separated active Cargo features.
pub const FEATURES: &str = env!("BITOS_BUILD_FEATURES");

/// Single-line version with build provenance for `--version` / `-V`.
pub const LONG_VERSION: &str = concat!(
    env!("CARGO_PKG_VERSION"),
    " (commit ",
    env!("BITOS_BUILD_COMMIT"),
    ", ",
    env!("BITOS_BUILD_TARGET"),
    ", ",
    env!("BITOS_BUILD_PROFILE"),
    ", built ",
    env!("BITOS_BUILD_DATE"),
    ", features: ",
    env!("BITOS_BUILD_FEATURES"),
    ")"
);
