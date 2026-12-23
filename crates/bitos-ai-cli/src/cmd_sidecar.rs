//! `bitos-ai worker sidecar <ocr|transcribe|scrape|image-gen>` wrapper (T-17.4).
//!
//! Resolves and validates the Python sidecar command without ever placing the
//! provider secret in argv or logs: the secret is read from an environment
//! variable named by `--nsec-env` and forwarded to the child only through
//! `BITOS_AI_NOSTR_NSEC`.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};

use crate::cli::{SidecarArgs, SidecarWorkerArg};

/// Environment variable consumed by the Python sidecar workers (`nostr_common.py`).
const CANONICAL_NSEC_ENV: &str = "BITOS_AI_NOSTR_NSEC";

/// Resolved, validated launch plan for a sidecar worker (contains no secret).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidecarPlan {
    /// Sidecar worker selected by the user.
    pub worker: SidecarWorkerArg,
    /// Python-compatible interpreter program.
    pub program: String,
    /// Absolute or relative path to the resolved `*_worker.py` script.
    pub script: PathBuf,
    /// Arguments passed to the script (never includes a secret key).
    pub script_args: Vec<String>,
    /// Environment variable name from which the secret is read.
    pub nsec_env: String,
    /// Optional Blossom base URL.
    pub blossom: Option<String>,
}

impl SidecarPlan {
    /// Render a human-readable plan for `--dry-run` output (never includes secrets).
    #[must_use]
    pub fn render(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "Sidecar: {}", self.worker.as_str());
        let _ = writeln!(out, "Script: {}", self.script.display());
        let _ = writeln!(
            out,
            "Secret env: {} (forwarded as {CANONICAL_NSEC_ENV}, never argv)",
            self.nsec_env
        );
        if let Some(blossom) = &self.blossom {
            let _ = writeln!(out, "Blossom: {blossom}");
        }
        let _ = writeln!(out, "Args: {}", self.script_args.join(" "));
        let _ = writeln!(
            out,
            "Command: {} {} {}",
            self.program,
            self.script.display(),
            self.script_args.join(" ")
        );
        out
    }
}

/// Validate the `--nsec-env` variable name and return it trimmed.
pub fn validate_env_name(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("--nsec-env must name an environment variable (for example BITOS_AI_NOSTR_NSEC)");
    }
    let mut chars = trimmed.chars();
    let Some(first) = chars.next() else {
        bail!("--nsec-env must name an environment variable");
    };
    let valid_first = first == '_' || first.is_ascii_alphabetic();
    let valid_rest = chars.all(|c| c == '_' || c.is_ascii_alphanumeric());
    if !valid_first || !valid_rest {
        bail!(
            "invalid --nsec-env `{trimmed}`: expected an environment variable name matching [A-Za-z_][A-Za-z0-9_]*"
        );
    }
    Ok(trimmed.to_owned())
}

/// Resolve and validate the `--relay`/`--relays` list.
fn normalize_relays(raws: &[String]) -> Result<Vec<String>> {
    let mut relays: Vec<String> = Vec::new();
    for raw in raws {
        for item in raw.split(',') {
            let url = item.trim();
            if url.is_empty() {
                continue;
            }
            if url.chars().any(|c| c.is_whitespace() || c.is_control()) {
                bail!("invalid --relay URL: contains whitespace or control characters");
            }
            let lower = url.to_ascii_lowercase();
            if !(lower.starts_with("ws://") || lower.starts_with("wss://")) {
                bail!("invalid --relay `{url}`: expected ws:// or wss://");
            }
            if !relays.iter().any(|existing| existing == url) {
                relays.push(url.to_owned());
            }
        }
    }
    if relays.is_empty() {
        bail!(
            "at least one Nostr relay is required (pass --relay/--relays or configure [network.nostr].relays)"
        );
    }
    Ok(relays)
}

/// Validate the optional Blossom base URL.
fn validate_blossom(raw: Option<&str>) -> Result<Option<String>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("--blossom must not be empty");
    }
    if trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
        bail!("invalid --blossom URL: contains whitespace or control characters");
    }
    let lower = trimmed.to_ascii_lowercase();
    if !(lower.starts_with("http://") || lower.starts_with("https://")) {
        bail!("invalid --blossom `{trimmed}`: expected http:// or https://");
    }
    Ok(Some(trimmed.trim_end_matches('/').to_owned()))
}

/// Normalize scrape `--allow-host` entries (host or `*.domain`).
fn normalize_allow_hosts(raws: &[String]) -> Result<Vec<String>> {
    let mut hosts: Vec<String> = Vec::new();
    for raw in raws {
        for item in raw.split(',') {
            let host = item.trim();
            if host.is_empty() {
                continue;
            }
            if host
                .chars()
                .any(|c| c.is_whitespace() || c.is_control() || c == '/')
            {
                bail!("invalid --allow-host `{host}`: expected a host or `*.domain`");
            }
            if !hosts.iter().any(|existing| existing == host) {
                hosts.push(host.to_owned());
            }
        }
    }
    Ok(hosts)
}

/// Resolve the sidecar script path, searching the current directory's ancestors
/// and the workspace root when the default relative `scripts/workers` path is used.
fn resolve_script_path(workers_dir: &Path, script_file: &str) -> PathBuf {
    let direct = workers_dir.join(script_file);
    if direct.is_file() {
        return direct;
    }
    if workers_dir.is_absolute() {
        return direct;
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut cursor: Option<&Path> = Some(cwd.as_path());
        for _ in 0..6 {
            let Some(dir) = cursor else {
                break;
            };
            let candidate = dir.join(workers_dir).join(script_file);
            if candidate.is_file() {
                return candidate;
            }
            cursor = dir.parent();
        }
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let candidate = manifest_dir
        .join("../..")
        .join(workers_dir)
        .join(script_file);
    if candidate.is_file() {
        return candidate;
    }
    direct
}

/// Build and validate the sidecar launch plan (does not read the secret).
pub fn build_sidecar_plan(args: &SidecarArgs) -> Result<SidecarPlan> {
    let program = args.python.trim();
    if program.is_empty() {
        bail!("--python must not be empty");
    }
    let nsec_env = validate_env_name(&args.nsec_env)?;
    let relays = normalize_relays(&args.relays)?;
    let blossom = validate_blossom(args.blossom.as_deref())?;
    let allow_hosts = normalize_allow_hosts(&args.allow_host)?;
    if !allow_hosts.is_empty() && args.worker != SidecarWorkerArg::Scrape {
        bail!("`--allow-host` is only supported by the `scrape` sidecar");
    }
    if args.max_events == Some(0) {
        bail!("--max-events must be greater than 0");
    }

    let mut script_args: Vec<String> = vec!["--serve".to_owned()];
    for relay in &relays {
        script_args.push("--relay".to_owned());
        script_args.push(relay.clone());
    }
    if let Some(blossom) = &blossom {
        match args.worker {
            SidecarWorkerArg::Ocr | SidecarWorkerArg::Transcribe => {
                script_args.push("--blossom-url".to_owned());
                script_args.push(blossom.clone());
            }
            SidecarWorkerArg::ImageGen => {
                script_args.push("--blossom".to_owned());
                script_args.push(blossom.clone());
            }
            // scrape_worker.py has no Blossom option; artifacts are inline.
            SidecarWorkerArg::Scrape => {}
        }
    }
    for host in &allow_hosts {
        script_args.push("--allow-host".to_owned());
        script_args.push(host.clone());
    }
    if let Some(max_events) = args.max_events {
        script_args.push("--max-events".to_owned());
        script_args.push(max_events.to_string());
    }

    let script = resolve_script_path(&args.workers_dir, args.worker.script_file());
    Ok(SidecarPlan {
        worker: args.worker,
        program: program.to_owned(),
        script,
        script_args,
        nsec_env,
        blossom,
    })
}

/// Read the provider secret from the named environment variable without logging it.
fn resolve_secret_from<F>(env_name: &str, lookup: F) -> Result<String>
where
    F: FnOnce(&str) -> Option<String>,
{
    let Some(raw) = lookup(env_name) else {
        bail!(
            "provider secret key required: environment variable `{env_name}` is not set (never passed in argv)"
        );
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("provider secret key required: environment variable `{env_name}` is empty");
    }
    Ok(trimmed.to_owned())
}

fn execute_plan(plan: &SidecarPlan, secret: &str) -> Result<()> {
    if !plan.script.is_file() {
        bail!(
            "sidecar script for `{}` not found: {}",
            plan.worker.as_str(),
            plan.script.display()
        );
    }
    let mut command = Command::new(&plan.program);
    command.arg(&plan.script).args(&plan.script_args);
    // Forward the secret only through the child environment, never argv.
    command.env(CANONICAL_NSEC_ENV, secret);
    if plan.nsec_env != CANONICAL_NSEC_ENV {
        command.env_remove(&plan.nsec_env);
    }
    if let Some(blossom) = &plan.blossom {
        command.env("BITOS_BLOSSOM_URL", blossom);
    }
    let status = command.status().with_context(|| {
        format!(
            "failed to launch `{}` sidecar with `{}`",
            plan.worker.as_str(),
            plan.program
        )
    })?;
    if !status.success() {
        let detail = status.code().map_or_else(
            || "terminated by signal".to_owned(),
            |code| code.to_string(),
        );
        bail!(
            "`{}` sidecar exited with status {detail}",
            plan.worker.as_str()
        );
    }
    Ok(())
}

/// Entry point for `bitos-ai worker sidecar <name>`.
pub fn run_sidecar(args: &SidecarArgs) -> Result<()> {
    let plan = build_sidecar_plan(args)?;
    if args.dry_run {
        print!("{}", plan.render());
        return Ok(());
    }
    let secret = resolve_secret_from(&plan.nsec_env, |name| std::env::var(name).ok())?;
    execute_plan(&plan, &secret)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args_for(worker: SidecarWorkerArg) -> SidecarArgs {
        SidecarArgs {
            worker,
            python: "python3".to_owned(),
            workers_dir: PathBuf::from("scripts/workers"),
            relays: vec!["ws://127.0.0.1:8080".to_owned()],
            nsec_env: "BITOS_AI_NOSTR_NSEC".to_owned(),
            blossom: Some("http://127.0.0.1:3000".to_owned()),
            allow_host: Vec::new(),
            max_events: None,
            dry_run: true,
        }
    }

    #[test]
    fn plan_maps_sidecars_to_scripts_and_safe_args() {
        let ocr = build_sidecar_plan(&args_for(SidecarWorkerArg::Ocr)).unwrap();
        assert!(ocr.script.ends_with("ocr_worker.py"));
        assert_eq!(
            ocr.script_args,
            vec![
                "--serve",
                "--relay",
                "ws://127.0.0.1:8080",
                "--blossom-url",
                "http://127.0.0.1:3000"
            ]
        );
        assert!(ocr.render().contains("Secret env: BITOS_AI_NOSTR_NSEC"));
        assert!(!ocr.render().contains("nsec1"));

        let transcribe = build_sidecar_plan(&args_for(SidecarWorkerArg::Transcribe)).unwrap();
        assert!(transcribe.script.ends_with("transcribe_worker.py"));
        assert!(transcribe.script_args.contains(&"--blossom-url".to_owned()));

        let image = build_sidecar_plan(&args_for(SidecarWorkerArg::ImageGen)).unwrap();
        assert!(image.script.ends_with("image_gen_worker.py"));
        assert!(image.script_args.contains(&"--blossom".to_owned()));
        assert!(!image.script_args.contains(&"--blossom-url".to_owned()));

        let mut scrape_args = args_for(SidecarWorkerArg::Scrape);
        scrape_args.allow_host = vec!["example.org,*.example.net".to_owned()];
        scrape_args.blossom = None;
        let scrape = build_sidecar_plan(&scrape_args).unwrap();
        assert!(scrape.script.ends_with("scrape_worker.py"));
        assert!(!scrape.script_args.contains(&"--blossom-url".to_owned()));
        assert_eq!(
            scrape
                .script_args
                .iter()
                .filter(|arg| *arg == "--allow-host")
                .count(),
            2
        );
        assert!(scrape.script_args.contains(&"example.org".to_owned()));
        assert!(scrape.script_args.contains(&"*.example.net".to_owned()));
    }

    #[test]
    fn validates_sidecar_flags_and_redacts_secret_material() {
        let mut bad_host = args_for(SidecarWorkerArg::Ocr);
        bad_host.allow_host = vec!["example.org".to_owned()];
        let err = build_sidecar_plan(&bad_host).unwrap_err();
        assert!(err.to_string().contains("--allow-host"), "{err:#}");
        assert!(err.to_string().contains("scrape"), "{err:#}");

        let mut bad_env = args_for(SidecarWorkerArg::Ocr);
        bad_env.nsec_env = "INVALID ENV=1".to_owned();
        assert!(build_sidecar_plan(&bad_env).is_err());

        let mut bad_relay = args_for(SidecarWorkerArg::Ocr);
        bad_relay.relays = vec!["http://not-a-relay.example".to_owned()];
        assert!(build_sidecar_plan(&bad_relay).is_err());

        let mut empty_relays = args_for(SidecarWorkerArg::Ocr);
        empty_relays.relays = vec![" , ".to_owned()];
        assert!(build_sidecar_plan(&empty_relays).is_err());

        let mut bad_blossom = args_for(SidecarWorkerArg::Ocr);
        bad_blossom.blossom = Some("ftp://blossom.example".to_owned());
        assert!(build_sidecar_plan(&bad_blossom).is_err());

        let mut zero_events = args_for(SidecarWorkerArg::Ocr);
        zero_events.max_events = Some(0);
        assert!(build_sidecar_plan(&zero_events).is_err());

        let sentinel = "nsec1testsecretvaluethatmustnotleak";
        let missing = resolve_secret_from("BITOS_AI_TEST_UNSET_NSEC", |_| None).unwrap_err();
        let rendered = format!("{missing:#}");
        assert!(rendered.contains("BITOS_AI_TEST_UNSET_NSEC"), "{rendered}");
        assert!(!rendered.contains(sentinel), "{rendered}");

        let found = resolve_secret_from("TEST_NSEC", |name| {
            (name == "TEST_NSEC").then(|| format!(" {sentinel} "))
        })
        .unwrap();
        assert_eq!(found, sentinel);

        let mut plan = build_sidecar_plan(&args_for(SidecarWorkerArg::Ocr)).unwrap();
        plan.script = PathBuf::from("/nonexistent/bitos-sidecar-script.py");
        let err = execute_plan(&plan, sentinel).unwrap_err();
        let rendered = format!("{err:#}");
        assert!(rendered.contains("sidecar script"), "{rendered}");
        assert!(!rendered.contains(sentinel), "{rendered}");
        assert!(!plan.render().contains(sentinel));
    }
}
