//! `bitos-ai doctor` and `bitos-ai ps` operations (EPIC-12 / T-12.4).

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use bitos_ai_backend::Backend;
use bitos_ai_store::{
    Store, StorePaths, cleanup_stale_runtime_states, cleanup_stale_temp_files, clear_stale_lock,
    find_stale_temp_files, lock_is_stale, read_runtime_states, restrict_dir_permissions,
    restrict_file_permissions,
};
use serde::Serialize;
use serde_json::json;

use crate::cli::{DoctorArgs, PsArgs};

#[derive(Debug, Serialize)]
struct Check {
    name: &'static str,
    status: &'static str,
    message: String,
    fixable: bool,
    fixed: bool,
}

impl Check {
    fn pass(name: &'static str, message: impl Into<String>) -> Self {
        Self {
            name,
            status: "pass",
            message: message.into(),
            fixable: false,
            fixed: false,
        }
    }

    fn warn(name: &'static str, message: impl Into<String>, fixable: bool) -> Self {
        Self {
            name,
            status: "warn",
            message: message.into(),
            fixable,
            fixed: false,
        }
    }

    fn fail(name: &'static str, message: impl Into<String>) -> Self {
        Self {
            name,
            status: "fail",
            message: message.into(),
            fixable: false,
            fixed: false,
        }
    }
}

fn format_bytes(bytes: u64) -> String {
    let value = bytes as f64;
    if value >= 1_073_741_824.0 {
        format!("{:.2} GiB", value / 1_073_741_824.0)
    } else if value >= 1_048_576.0 {
        format!("{:.1} MiB", value / 1_048_576.0)
    } else if value >= 1024.0 {
        format!("{:.1} KiB", value / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(unix)]
fn file_mode(path: &Path) -> Option<u32> {
    use std::os::unix::fs::PermissionsExt;
    fs::metadata(path)
        .ok()
        .filter(std::fs::Metadata::is_file)
        .map(|meta| meta.permissions().mode() & 0o777)
}

#[cfg(unix)]
fn dir_mode(path: &Path) -> Option<u32> {
    use std::os::unix::fs::PermissionsExt;
    fs::metadata(path)
        .ok()
        .filter(std::fs::Metadata::is_dir)
        .map(|meta| meta.permissions().mode() & 0o777)
}

#[cfg(unix)]
#[allow(unsafe_code)]
pub(crate) fn free_disk_bytes(path: &Path) -> Option<u64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let mut probe = path.to_path_buf();
    while !probe.exists() {
        let Some(parent) = probe.parent().map(Path::to_path_buf) else {
            probe = PathBuf::from(".");
            break;
        };
        if parent == probe {
            probe = PathBuf::from(".");
            break;
        }
        probe = parent;
    }
    let c_path = CString::new(probe.as_os_str().as_bytes()).ok()?;
    // SAFETY: `statvfs` writes into the zeroed `statvfs` struct and reads a valid
    // NUL-terminated path; failure is checked via the return code before reading fields.
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: pointer arguments are valid and live for the duration of the call.
    let rc = unsafe { libc::statvfs(c_path.as_ptr(), &raw mut stat) };
    if rc != 0 {
        return None;
    }
    let available = u64::from(stat.f_bavail);
    Some(available.saturating_mul(stat.f_frsize))
}

#[cfg(not(unix))]
pub(crate) fn free_disk_bytes(_path: &Path) -> Option<u64> {
    None
}

fn check_config(config_path: &Path) -> Check {
    if !config_path.is_file() {
        let cfg = crate::config::AppConfig::default();
        return match cfg.validate() {
            Ok(()) => Check::pass(
                "config",
                format!(
                    "built-in defaults valid ({} not found)",
                    config_path.display()
                ),
            ),
            Err(err) => Check::fail("config", format!("built-in defaults invalid: {err}")),
        };
    }
    match crate::config::load(config_path) {
        Ok(cfg) => Check::pass(
            "config",
            format!("{} valid ({})", config_path.display(), cfg.summary()),
        ),
        Err(err) => Check::fail("config", format!("{}: {err}", config_path.display())),
    }
}

fn check_backend() -> Check {
    let available = bitos_ai_backend::available_backends();
    if available.is_empty() {
        return Check::fail("backend", "no compute backend compiled in");
    }
    let backend = bitos_ai_backend::CpuBackend::new();
    match backend.synchronize() {
        Ok(()) => Check::pass(
            "backend",
            format!(
                "active={} ({:?}); available={:?}",
                backend.name(),
                backend.device(),
                available
            ),
        ),
        Err(err) => Check::fail("backend", format!("backend self-test failed: {err}")),
    }
}

#[allow(clippy::too_many_lines)]
fn check_store_permissions(paths: &StorePaths, fix: bool, fixed: &mut Vec<String>) -> Vec<Check> {
    let mut checks = Vec::new();
    let dirs = [
        ("store_home", paths.home().to_path_buf()),
        ("models_dir", paths.models_dir()),
        ("tokenizers_dir", paths.tokenizers_dir()),
        ("adapters_dir", paths.adapters_dir()),
        ("cache_dir", paths.cache_dir()),
        ("runtime_dir", paths.runtime_dir()),
        ("logs_dir", paths.logs_dir()),
    ];
    let mut missing = Vec::new();
    let mut loose = Vec::new();
    let mut created_or_chmodded = false;
    for (name, dir) in &dirs {
        if !dir.exists() {
            if fix {
                if let Err(err) = fs::create_dir_all(dir) {
                    checks.push(Check::fail(
                        "store_permissions",
                        format!("{name}: create failed: {err}"),
                    ));
                    continue;
                }
                restrict_dir_permissions(dir);
                fixed.push(format!("created {}", dir.display()));
                created_or_chmodded = true;
            } else {
                missing.push((*name, dir.clone()));
            }
            continue;
        }
        #[cfg(unix)]
        if let Some(mode) = dir_mode(dir)
            && mode & 0o077 != 0
        {
            if fix {
                restrict_dir_permissions(dir);
                fixed.push(format!("chmod 700 {}", dir.display()));
                created_or_chmodded = true;
            } else {
                loose.push(format!("{name} ({mode:o})"));
            }
        }
        #[cfg(not(unix))]
        let _ = name;
    }

    if !missing.is_empty() {
        let list = missing
            .iter()
            .map(|(name, dir)| format!("{name}={}", dir.display()))
            .collect::<Vec<_>>()
            .join(", ");
        checks.push(Check::warn(
            "store_permissions",
            format!("missing store directories: {list} (run `bitos-ai doctor --fix`)"),
            true,
        ));
    }
    if !loose.is_empty() {
        checks.push(Check::warn(
            "store_permissions",
            format!(
                "directories readable by group/others: {} (run `bitos-ai doctor --fix`)",
                loose.join(", ")
            ),
            true,
        ));
    }
    if missing.is_empty() && loose.is_empty() && dirs.iter().all(|(_, dir)| dir.is_dir()) {
        let suffix = if created_or_chmodded && fix {
            " (fixed)"
        } else {
            ""
        };
        checks.push(Check::pass(
            "store_permissions",
            format!(
                "all store directories present with owner-only permissions ({}){suffix}",
                paths.home().display()
            ),
        ));
    }

    for (label, file) in [
        ("registry", paths.registry_file()),
        ("config", paths.config_file()),
    ] {
        if !file.is_file() {
            continue;
        }
        #[cfg(unix)]
        if let Some(mode) = file_mode(&file)
            && mode & 0o077 != 0
        {
            if fix {
                restrict_file_permissions(&file);
                fixed.push(format!("chmod 600 {}", file.display()));
            } else {
                checks.push(Check::warn(
                    "store_file_permissions",
                    format!("{label} file is group/other accessible ({mode:o}): {} (run `bitos-ai doctor --fix`)", file.display()),
                    true,
                ));
            }
        }
    }

    checks
}

fn check_disk_space(paths: &StorePaths) -> Check {
    match free_disk_bytes(paths.home()) {
        Some(free) => {
            let message = format!(
                "{} free under {}",
                format_bytes(free),
                paths.home().display()
            );
            if free < 100 * 1024 * 1024 {
                Check::fail("disk_space", message)
            } else if free < 1024 * 1024 * 1024 {
                Check::warn("disk_space", message, false)
            } else {
                Check::pass("disk_space", message)
            }
        }
        None => Check::warn("disk_space", "unable to determine free disk space", false),
    }
}

fn check_models(paths: &StorePaths) -> Vec<Check> {
    let mut checks = Vec::new();
    if !paths.registry_file().is_file() {
        checks.push(Check::pass("model_registry", "no model registry yet"));
        return checks;
    }
    let store = Store::new(paths.clone());
    let registry = match store.load_registry() {
        Ok(registry) => registry,
        Err(err) => {
            checks.push(Check::fail(
                "model_registry",
                format!(
                    "registry {} invalid: {err}",
                    paths.registry_file().display()
                ),
            ));
            return checks;
        }
    };
    let entries = registry.list();
    if entries.is_empty() {
        checks.push(Check::pass("model_registry", "registry valid (0 models)"));
        return checks;
    }
    checks.push(Check::pass(
        "model_registry",
        format!("registry valid ({} model(s))", entries.len()),
    ));
    let mut failed = Vec::new();
    let total = entries.len();
    for entry in &entries {
        match store.verify_model(&entry.id) {
            Ok(outcome) if outcome.ok => {}
            Ok(outcome) => failed.push(format!("{} (sha256 mismatch)", outcome.id)),
            Err(err) => failed.push(format!("{} ({err})", entry.id)),
        }
    }
    if failed.is_empty() {
        checks.push(Check::pass(
            "model_integrity",
            format!("{total} model file(s) verified (SHA-256)"),
        ));
    } else {
        checks.push(Check::fail(
            "model_integrity",
            format!("checksum verification failed: {}", failed.join(", ")),
        ));
    }
    checks
}

fn check_port(bind: &str) -> Check {
    match std::net::TcpListener::bind(bind) {
        Ok(listener) => {
            drop(listener);
            Check::pass("server_port", format!("{bind} is available"))
        }
        Err(err) if err.kind() == std::io::ErrorKind::AddrInUse => Check::warn(
            "server_port",
            format!("{bind} is already in use (a server may be running)"),
            false,
        ),
        Err(err) => Check::warn(
            "server_port",
            format!("{bind} could not be bound: {err}"),
            false,
        ),
    }
}

fn check_tls() -> Check {
    let certs = std::env::var_os("BITOS_AI_TLS_CERT");
    let key = std::env::var_os("BITOS_AI_TLS_KEY");
    if certs.is_none() && key.is_none() {
        return Check::pass("tls", "TLS not configured (plain HTTP)");
    }
    let mut problems = Vec::new();
    if let Some(certs) = certs {
        let raw = certs.to_string_lossy();
        for cert in raw
            .split(',')
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            if let Err(err) = fs::File::open(cert) {
                problems.push(format!("certificate {cert} unreadable: {err}"));
            }
        }
    } else {
        problems.push("BITOS_AI_TLS_CERT is not set".to_owned());
    }
    if let Some(key) = key {
        let path = PathBuf::from(key);
        if let Err(err) = fs::File::open(&path) {
            problems.push(format!("key {} unreadable: {err}", path.display()));
        }
    } else {
        problems.push("BITOS_AI_TLS_KEY is not set".to_owned());
    }
    if problems.is_empty() {
        Check::pass("tls", "TLS certificate and key files are readable")
    } else {
        Check::fail("tls", problems.join("; "))
    }
}

fn check_lock_stale(paths: &StorePaths, fix: bool, fixed: &mut Vec<String>) -> Check {
    let lock = paths.registry_lock_file();
    if !lock.exists() {
        return Check::pass("registry_lock", "no registry lock present");
    }
    if lock_is_stale(&lock) {
        if fix {
            match clear_stale_lock(&lock) {
                Ok(true) => {
                    fixed.push(format!("removed stale lock {}", lock.display()));
                    return Check::pass("registry_lock", "removed stale registry lock");
                }
                Ok(false) => return Check::pass("registry_lock", "no stale registry lock present"),
                Err(err) => {
                    return Check::fail(
                        "registry_lock",
                        format!("failed to remove stale lock: {err}"),
                    );
                }
            }
        }
        Check::warn(
            "registry_lock",
            format!(
                "stale registry lock at {} (run `bitos-ai doctor --fix`)",
                lock.display()
            ),
            true,
        )
    } else {
        Check::warn(
            "registry_lock",
            format!("registry lock held by a live process: {}", lock.display()),
            false,
        )
    }
}

fn check_runtime_states(paths: &StorePaths, fix: bool, fixed: &mut Vec<String>) -> Check {
    let states = match read_runtime_states(paths) {
        Ok(states) => states,
        Err(err) => {
            return Check::fail(
                "runtime_state",
                format!("failed to read runtime state: {err}"),
            );
        }
    };
    let dead: Vec<_> = states.iter().filter(|entry| !entry.alive).collect();
    let alive = states.len() - dead.len();
    if dead.is_empty() {
        return Check::pass(
            "runtime_state",
            format!("{alive} running server process(es)"),
        );
    }
    if fix {
        match cleanup_stale_runtime_states(paths) {
            Ok(removed) => {
                for path in &removed {
                    fixed.push(format!("removed stale runtime state {}", path.display()));
                }
                Check::pass(
                    "runtime_state",
                    format!(
                        "removed {} stale runtime state file(s); {alive} running",
                        removed.len()
                    ),
                )
            }
            Err(err) => Check::fail(
                "runtime_state",
                format!("failed to clean runtime state: {err}"),
            ),
        }
    } else {
        Check::warn(
            "runtime_state",
            format!(
                "{} stale runtime state file(s) from dead pids (run `bitos-ai doctor --fix`)",
                dead.len()
            ),
            true,
        )
    }
}

fn check_temp_files(paths: &StorePaths, fix: bool, fixed: &mut Vec<String>) -> Check {
    let stale = match find_stale_temp_files(paths) {
        Ok(files) => files,
        Err(err) => return Check::fail("temp_files", format!("failed to scan temp files: {err}")),
    };
    if stale.is_empty() {
        return Check::pass("temp_files", "no stale temporary files");
    }
    if fix {
        match cleanup_stale_temp_files(paths) {
            Ok(removed) => {
                for path in &removed {
                    fixed.push(format!("removed temp file {}", path.display()));
                }
                Check::pass(
                    "temp_files",
                    format!("removed {} stale temporary file(s)", removed.len()),
                )
            }
            Err(err) => Check::fail("temp_files", format!("failed to clean temp files: {err}")),
        }
    } else {
        Check::warn(
            "temp_files",
            format!(
                "{} stale `.part`/`.tmp` file(s) found (run `bitos-ai doctor --fix`)",
                stale.len()
            ),
            true,
        )
    }
}

fn load_config_for_checks(config_path: &Path) -> Option<crate::config::AppConfig> {
    if config_path.is_file() {
        crate::config::load(config_path).ok()
    } else {
        Some(crate::config::AppConfig::default())
    }
}

/// Run `bitos-ai doctor`.
pub fn run_doctor(args: &DoctorArgs, config_path: &Path) -> Result<()> {
    let paths = StorePaths::resolve();
    let mut fixed = Vec::new();
    let mut checks = Vec::new();

    let cfg_for_checks = load_config_for_checks(config_path);
    if args.fix && !paths.home().exists() {
        paths
            .ensure_layout()
            .context("failed to create store layout")?;
        fixed.push(format!("created store home {}", paths.home().display()));
    }

    checks.push(check_config(config_path));
    checks.push(check_backend());
    checks.extend(check_store_permissions(&paths, args.fix, &mut fixed));
    checks.push(check_disk_space(&paths));
    checks.extend(check_models(&paths));
    let bind = cfg_for_checks.as_ref().map_or_else(
        || "127.0.0.1:8080".to_owned(),
        |cfg| cfg.network.server.http_bind.clone(),
    );
    checks.push(check_port(&bind));
    checks.push(check_tls());
    checks.push(check_lock_stale(&paths, args.fix, &mut fixed));
    checks.push(check_runtime_states(&paths, args.fix, &mut fixed));
    checks.push(check_temp_files(&paths, args.fix, &mut fixed));

    let ok = checks.iter().all(|check| check.status != "fail");
    if let Some(bundle_path) = &args.bundle {
        let bundle_path = if bundle_path.as_os_str().is_empty() {
            PathBuf::from("bitos-ai-support-bundle.tar.gz")
        } else {
            bundle_path.clone()
        };
        let store = Store::resolve();
        let models = store.list_models().map_or_else(
            |_| Vec::new(),
            |entries| crate::support_bundle::model_summary(&entries),
        );
        let config_value = cfg_for_checks
            .as_ref()
            .and_then(crate::support_bundle::redacted_config_value);
        crate::support_bundle::write_support_bundle(&crate::support_bundle::BundleInput {
            output_path: &bundle_path,
            config_path,
            store_home: paths.home(),
            checks: serde_json::to_value(&checks)?,
            fixed: &fixed,
            config: config_value,
            environment: crate::support_bundle::current_environment(),
            models,
        })
        .with_context(|| format!("failed to write support bundle {}", bundle_path.display()))?;
        if args.json {
            eprintln!("Wrote redacted support bundle to {}", bundle_path.display());
        } else {
            println!("Support bundle:   {}", bundle_path.display());
        }
    }
    if args.json {
        let value = json!({
            "ok": ok,
            "config_path": config_path,
            "store_home": paths.home(),
            "checks": checks,
            "fixed": fixed,
        });
        println!("{}", serde_json::to_string_pretty(&value)?);
    } else {
        for check in &checks {
            let label = match check.status {
                "pass" => "PASS",
                "warn" => "WARN",
                _ => "FAIL",
            };
            println!("[{label}] {:<20} {}", check.name, check.message);
        }
        if !fixed.is_empty() {
            println!("Fixed:");
            for item in &fixed {
                println!("  - {item}");
            }
        }
        println!(
            "Summary: {}",
            if ok {
                "ok"
            } else {
                "failed (see FAIL checks above)"
            }
        );
    }
    if !ok {
        bail!("doctor found failing checks");
    }
    Ok(())
}

/// Run `bitos-ai ps`, dropping stale runtime entries for dead pids.
pub fn run_ps(args: &PsArgs) -> Result<()> {
    let paths = StorePaths::resolve();
    let _ = cleanup_stale_runtime_states(&paths)
        .context("failed to clean stale runtime state files")?;
    let entries = read_runtime_states(&paths).context("failed to read runtime state")?;
    let alive: Vec<_> = entries.into_iter().filter(|entry| entry.alive).collect();
    if args.json {
        let values: Vec<_> = alive.iter().map(|entry| &entry.record).collect();
        println!("{}", serde_json::to_string_pretty(&values)?);
        return Ok(());
    }
    if alive.is_empty() {
        println!("No running BitOS Intelligence servers found.");
        return Ok(());
    }
    println!(
        "{:<8} {:<22} {:<8} {:<8} MODEL",
        "PID", "BIND", "PORT", "AGE_S"
    );
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs());
    for entry in &alive {
        let record = &entry.record;
        let age = now.saturating_sub(record.started_at);
        println!(
            "{:<8} {:<22} {:<8} {:<8} {}",
            record.pid, record.bind, record.port, age, record.model
        );
    }
    Ok(())
}
