//! Local model store for BitOS Intelligence (EPIC-12 / T-12.1).
//!
//! Owns the `$BITOS_AI_HOME` layout, registry v2 persistence with file locking,
//! model import/list/get/verify/remove, and model-argument resolution. Both the
//! CLI and the API server use this crate as the single source of truth.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod download;
pub mod error;
pub mod gc;
pub mod lock;
pub mod paths;
pub mod runtime;
pub mod store;

pub use download::{DownloadOutcome, DownloadSession, RangeChunk, download_verified};
pub use error::{StoreError, StoreResult};
pub use gc::{DiskUsage, GcReport, gc_store};
pub use lock::{RegistryLock, clear_stale_lock, lock_is_stale};
pub use paths::{
    HOME_ENV, StorePaths, default_home, restrict_dir_permissions, restrict_file_permissions,
};
pub use runtime::{
    RuntimeRecord, RuntimeStateEntry, cleanup_stale_runtime_states, cleanup_stale_temp_files,
    find_stale_temp_files, process_alive, read_runtime_states, remove_runtime_state,
    write_runtime_state,
};
pub use store::{
    ImportRequest, ResolvedModel, Store, VerifyOutcome, read_prefix, validate_model_id,
};
