//! `bitos-ai model ...` local store commands (EPIC-12 / T-12.2).

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use bitos_ai_model::{ModelManifestEntry, compute_file_sha256};
use bitos_ai_net::nostr::HubArtifactKind;
use bitos_ai_store::{ImportRequest, Store, StoreError};
use serde_json::json;

use crate::cli::{
    ModelAction, ModelDefaultArgs, ModelGcArgs, ModelImportArgs, ModelListArgs, ModelPathArgs,
    ModelPullArgs, ModelRemoveArgs, ModelShowArgs, ModelSortArg, ModelVerifyArgs,
};

const ALLOWED_QUANTIZATION: &[&str] = &["none", "q8_0", "q4_0", "q4_k"];

struct PullFile {
    name: String,
    url: String,
    sha256: String,
    size: Option<u64>,
}

struct PullPlan {
    id: String,
    files: Vec<PullFile>,
    tokenizer: Option<PullFile>,
    weights_name: String,
    version: String,
    license: String,
    provenance: String,
    tags: Vec<String>,
    source: String,
}

/// Dispatch a `bitos-ai model` subcommand.
pub fn run_model_action(action: &ModelAction, cli_config: &Path) -> Result<()> {
    match action {
        ModelAction::List(args) => run_list(args),
        ModelAction::Show(args) => run_show(args),
        ModelAction::Import(args) => run_import(args),
        ModelAction::Remove(args) => run_remove(args),
        ModelAction::Verify(args) => run_verify(args),
        ModelAction::Default(args) => run_default(args, cli_config),
        ModelAction::Path(args) => run_path(args),
        ModelAction::Pull(args) => run_pull(args),
        ModelAction::Gc(args) => run_gc(args),
    }
}

pub(crate) fn format_size(bytes: Option<u64>) -> String {
    let Some(bytes) = bytes else {
        return "-".to_owned();
    };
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

fn format_timestamp(ts: Option<u64>) -> String {
    ts.map_or_else(|| "-".to_owned(), |value| value.to_string())
}

fn sort_model_rows(rows: &mut [crate::chat::ModelRow], sort: ModelSortArg) {
    match sort {
        ModelSortArg::Name | ModelSortArg::Modified => rows.sort_by(|a, b| a.id.cmp(&b.id)),
        ModelSortArg::Size => {
            rows.sort_by(|a, b| {
                b.size_bytes
                    .unwrap_or(0)
                    .cmp(&a.size_bytes.unwrap_or(0))
                    .then_with(|| a.id.cmp(&b.id))
            });
        }
    }
}

fn run_list_external(args: &ModelListArgs) -> Option<Result<()>> {
    if let Some(dir) = &args.dir {
        return Some((|| {
            let mut rows = if dir.is_dir() {
                crate::chat::list_folder_models(dir)?
            } else if dir.is_file() {
                vec![crate::chat::ModelRow::from_file(dir)?]
            } else {
                bail!("model directory or file does not exist: {}", dir.display());
            };
            sort_model_rows(&mut rows, args.sort);
            if args.json {
                println!("{}", serde_json::to_string_pretty(&rows)?);
                return Ok(());
            }
            if rows.is_empty() {
                println!(
                    "No model files (.safetensors, .btq) found in {}",
                    dir.display()
                );
                return Ok(());
            }
            println!("Models in {}:", dir.display());
            crate::chat::write_model_table(&mut std::io::stdout().lock(), &rows, None)?;
            Ok(())
        })());
    }
    if let Some(service) = &args.service {
        return Some((|| {
            let api_key = std::env::var("BITOS_AI_API_KEY").ok();
            let mut rows = crate::chat::fetch_remote_models(service, api_key.as_deref(), &[])?;
            sort_model_rows(&mut rows, args.sort);
            if args.json {
                println!("{}", serde_json::to_string_pretty(&rows)?);
                return Ok(());
            }
            if rows.is_empty() {
                println!("Remote service {service} returned no models");
                return Ok(());
            }
            println!("Models from {service}:");
            crate::chat::write_model_table(&mut std::io::stdout().lock(), &rows, None)?;
            Ok(())
        })());
    }
    None
}

fn run_list(args: &ModelListArgs) -> Result<()> {
    if let Some(result) = run_list_external(args) {
        return result;
    }
    let store = Store::resolve();
    let mut models = store
        .list_models()
        .context("failed to list installed models")?;
    match args.sort {
        ModelSortArg::Name => models.sort_by(|a, b| a.id.cmp(&b.id)),
        ModelSortArg::Size => {
            models.sort_by(|a, b| {
                b.size_bytes
                    .unwrap_or(0)
                    .cmp(&a.size_bytes.unwrap_or(0))
                    .then_with(|| a.id.cmp(&b.id))
            });
        }
        ModelSortArg::Modified => {
            models.sort_by(|a, b| {
                b.updated_at
                    .or(b.created_at)
                    .unwrap_or(0)
                    .cmp(&a.updated_at.or(a.created_at).unwrap_or(0))
                    .then_with(|| a.id.cmp(&b.id))
            });
        }
    }
    if args.json {
        println!("{}", serde_json::to_string_pretty(&models)?);
        return Ok(());
    }
    if models.is_empty() {
        println!(
            "No models installed in {}",
            store.paths().models_dir().display()
        );
        println!("Import one with: bitos-ai model import <path> --id <id>");
        return Ok(());
    }
    println!(
        "{:<24} {:<10} {:<12} {:<12} {:<12} SOURCE",
        "ID", "VERSION", "FORMAT", "SIZE", "SHA256"
    );
    for entry in &models {
        println!(
            "{:<24} {:<10} {:<12} {:<12} {:<12} {}",
            entry.id,
            entry.version,
            if entry.format.is_empty() {
                "-"
            } else {
                &entry.format
            },
            format_size(entry.size_bytes),
            entry.short_sha256(),
            if entry.source.is_empty() {
                "-"
            } else {
                &entry.source
            }
        );
    }
    Ok(())
}

fn run_show(args: &ModelShowArgs) -> Result<()> {
    let store = Store::resolve();
    if let Some(entry) = store
        .get_model(&args.model)
        .context("failed to read model registry")?
    {
        if args.json {
            println!("{}", serde_json::to_string_pretty(&entry)?);
            return Ok(());
        }
        print_entry(&entry, store.paths().home(), args.verbose);
        return Ok(());
    }
    let path = Path::new(&args.model);
    if path.is_file() {
        let sha256 = compute_file_sha256(path).context("failed to hash model file")?;
        let size = fs::metadata(path).ok().map(|meta| meta.len());
        let format = path
            .extension()
            .and_then(|ext| ext.to_str())
            .map_or_else(|| "unknown".to_owned(), str::to_ascii_lowercase);
        if args.json {
            let value = json!({
                "id": null,
                "path": path,
                "format": format,
                "size_bytes": size,
                "sha256": sha256,
                "source": "file",
            });
            println!("{}", serde_json::to_string_pretty(&value)?);
        } else {
            println!("ID:          (unregistered file)");
            println!("Path:        {}", path.display());
            println!("Format:      {format}");
            println!("Size:        {}", format_size(size));
            println!("SHA256:      {sha256}");
        }
        return Ok(());
    }
    bail!(
        "model `{}` not found (run `bitos-ai model list` to see installed models)",
        args.model
    )
}

fn print_entry(entry: &ModelManifestEntry, home: &Path, verbose: bool) {
    println!("ID:           {}", entry.id);
    println!("Version:      {}", entry.version);
    println!("Architecture: {}", entry.architecture);
    println!(
        "Format:       {}",
        if entry.format.is_empty() {
            "-"
        } else {
            &entry.format
        }
    );
    println!(
        "Quantization: {}",
        entry.quantization.as_deref().unwrap_or("none")
    );
    println!(
        "Params:       {}",
        entry
            .params
            .map_or_else(|| "-".to_owned(), |v| v.to_string())
    );
    println!("Size:         {}", format_size(entry.size_bytes));
    println!("SHA256:       {}", entry.sha256);
    println!(
        "Path:         {}",
        entry.resolved_weights_path(home).display()
    );
    println!("License:      {}", entry.license);
    println!("Provenance:   {}", entry.provenance);
    println!("Source:       {}", entry.source);
    if verbose {
        println!(
            "Tokenizer:    {}",
            entry
                .resolved_tokenizer_path(home)
                .map_or_else(|| "-".to_owned(), |p| p.display().to_string())
        );
        println!(
            "Tokenizer SHA:{}",
            entry.tokenizer_sha256.as_deref().unwrap_or("-")
        );
        println!("Created:      {}", format_timestamp(entry.created_at));
        println!("Updated:      {}", format_timestamp(entry.updated_at));
        println!("Verified:     {}", format_timestamp(entry.verified_at));
        if entry.tags.is_empty() {
            println!("Tags:         -");
        } else {
            println!("Tags:         {}", entry.tags.join(","));
        }
        println!(
            "Dims:         d_model={:?} n_layers={:?} n_heads={:?} n_kv_heads={:?} max_seq_len={:?} vocab_size={:?}",
            entry.d_model,
            entry.n_layers,
            entry.n_heads,
            entry.n_kv_heads,
            entry.max_seq_len,
            entry.vocab_size
        );
    }
}

fn run_import(args: &ModelImportArgs) -> Result<()> {
    if !args.path.is_file() {
        bail!(
            "source weights file does not exist: {}",
            args.path.display()
        );
    }
    if let Some(quant) = &args.quantization {
        let normalized = quant.to_ascii_lowercase();
        if !ALLOWED_QUANTIZATION.contains(&normalized.as_str()) {
            bail!("invalid --quantization `{quant}` (expected none | q8_0 | q4_0 | q4_k)");
        }
    }
    let id = match &args.id {
        Some(id) => id.clone(),
        None => args
            .path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .map(str::to_owned)
            .context("source file has no valid file stem; pass --id <id>")?,
    };
    bitos_ai_store::validate_model_id(&id)?;
    let store = Store::resolve();
    let entry = store
        .import_file(
            &args.path,
            ImportRequest {
                id,
                version: args.version.clone(),
                architecture: args.architecture.clone(),
                license: args.license.clone(),
                provenance: args.provenance.clone(),
                tokenizer_path: args.tokenizer.clone(),
                quantization: args.quantization.as_ref().map(|q| q.to_ascii_lowercase()),
                format: args.format.clone(),
                source: None,
                tags: args.tags.clone(),
                overwrite: args.force,
            },
        )
        .context("failed to import model into local store")?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&entry)?);
    } else {
        println!(
            "Imported model `{}` ({}, {}) into {}",
            entry.id,
            if entry.format.is_empty() {
                "unknown"
            } else {
                &entry.format
            },
            format_size(entry.size_bytes),
            store.paths().models_dir().display()
        );
    }
    Ok(())
}

fn run_remove(args: &ModelRemoveArgs) -> Result<()> {
    if !args.yes {
        bail!("refusing to remove models without --yes");
    }
    let store = Store::resolve();
    let mut removed = Vec::with_capacity(args.ids.len());
    for id in &args.ids {
        let entry = store
            .remove_model(id, args.delete_files)
            .with_context(|| format!("failed to remove model `{id}`"))?;
        removed.push(entry);
    }
    if args.json {
        println!("{}", serde_json::to_string_pretty(&removed)?);
    } else {
        for entry in &removed {
            println!(
                "Removed model `{}`{}",
                entry.id,
                if args.delete_files {
                    " (files deleted)"
                } else {
                    " (metadata only; pass --delete-files to delete files)"
                }
            );
        }
    }
    Ok(())
}

fn run_verify(args: &ModelVerifyArgs) -> Result<()> {
    if args.all && !args.ids.is_empty() {
        bail!("pass either model ids or --all, not both");
    }
    if !args.all && args.ids.is_empty() {
        bail!("pass model ids to verify or --all");
    }
    let store = Store::resolve();
    let outcomes = if args.all {
        store.verify_all().context("failed to verify models")?
    } else {
        args.ids
            .iter()
            .map(|id| {
                store
                    .verify_model(id)
                    .with_context(|| format!("failed to verify model `{id}`"))
            })
            .collect::<Result<Vec<_>>>()?
    };
    if args.json {
        let values: Vec<_> = outcomes
            .iter()
            .map(|o| {
                json!({
                    "id": o.id,
                    "path": o.path,
                    "expected": o.expected,
                    "actual": o.actual,
                    "ok": o.ok,
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&values)?);
    } else {
        for outcome in &outcomes {
            println!(
                "{} {:<24} {}",
                if outcome.ok { "PASS" } else { "FAIL" },
                outcome.id,
                outcome.path.display()
            );
        }
    }
    let failed: Vec<_> = outcomes
        .iter()
        .filter(|o| !o.ok)
        .map(|o| o.id.clone())
        .collect();
    if !failed.is_empty() {
        bail!("checksum verification failed for: {}", failed.join(", "));
    }
    Ok(())
}

fn read_default_model(config_path: &Path) -> Result<String> {
    let loaded = crate::config::load_optional(config_path, false)
        .with_context(|| format!("failed to load config {}", config_path.display()))?;
    Ok(loaded.map_or_else(String::new, |cfg| cfg.model.default_model))
}

fn write_default_model(config_path: &Path, value: &str) -> Result<()> {
    let existing = if config_path.try_exists()? {
        fs::read_to_string(config_path)
            .with_context(|| format!("failed to read config {}", config_path.display()))?
    } else {
        String::new()
    };
    let mut doc = if existing.trim().is_empty() {
        toml_edit::DocumentMut::new()
    } else {
        existing
            .parse::<toml_edit::DocumentMut>()
            .with_context(|| format!("config {} is not valid TOML", config_path.display()))?
    };
    let root = doc.as_table_mut();
    if !root.contains_key("model") {
        root.insert("model", toml_edit::Item::Table(toml_edit::Table::new()));
    }
    let table = root
        .get_mut("model")
        .and_then(toml_edit::Item::as_table_mut)
        .context("config `[model]` entry is not a table")?;
    table.insert("default_model", toml_edit::value(value));

    if let Some(parent) = config_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let file_name = config_path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("config.toml");
    let tmp = config_path.with_file_name(format!(".{file_name}.tmp.{}", std::process::id()));
    let rendered = doc.to_string();
    let write_result = (|| -> std::io::Result<()> {
        use std::io::Write as _;

        let mut file = fs::File::create(&tmp)?;
        file.write_all(rendered.as_bytes())?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_result {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
    }
    if let Err(err) = fs::rename(&tmp, config_path) {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    Ok(())
}

fn run_default(args: &ModelDefaultArgs, cli_config: &Path) -> Result<()> {
    let config_path = crate::config::effective_config_path(cli_config);
    let store = Store::resolve();
    if args.clear {
        write_default_model(&config_path, "")?;
        if args.json {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "default_model": null,
                    "config": config_path,
                }))?
            );
        } else {
            println!("Cleared default model in {}", config_path.display());
        }
        return Ok(());
    }
    if let Some(id) = &args.model {
        let entry = store
            .get_model(id)
            .context("failed to read model registry")?
            .with_context(|| {
                format!("model `{id}` is not registered (run `bitos-ai model list`)")
            })?;
        write_default_model(&config_path, &entry.id)?;
        if args.json {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "default_model": entry.id,
                    "config": config_path,
                }))?
            );
        } else {
            println!(
                "Default model set to `{}` in {}",
                entry.id,
                config_path.display()
            );
        }
        return Ok(());
    }
    let current = read_default_model(&config_path)?;
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "default_model": if current.is_empty() { None } else { Some(current.clone()) },
                "config": config_path,
            }))?
        );
    } else if current.is_empty() {
        println!("No default model set (config: {})", config_path.display());
    } else {
        println!(
            "Default model: {current} (config: {})",
            config_path.display()
        );
    }
    Ok(())
}

fn run_path(args: &ModelPathArgs) -> Result<()> {
    let store = Store::resolve();
    let resolved = store
        .resolve_model_arg(&args.model)
        .with_context(|| format!("failed to resolve model `{}`", args.model))?;
    if args.json {
        let value = json!({
            "id": resolved.entry.as_ref().map(|entry| entry.id.clone()),
            "weights_path": resolved.weights_path,
            "tokenizer_path": resolved.tokenizer_path,
        });
        println!("{}", serde_json::to_string_pretty(&value)?);
    } else {
        println!("{}", resolved.weights_path.display());
    }
    Ok(())
}

fn validate_sha256_arg(value: &str) -> Result<()> {
    let trimmed = value.trim();
    if trimmed.len() != 64 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("--sha256 must be a 64-character hex SHA-256 digest");
    }
    Ok(())
}

fn url_file_name(url: &str) -> Option<String> {
    let without_fragment = url.split('#').next().unwrap_or(url);
    let without_query = without_fragment
        .split('?')
        .next()
        .unwrap_or(without_fragment);
    let segment = without_query.rsplit('/').next().unwrap_or("");
    if segment.is_empty() {
        None
    } else {
        Some(segment.to_owned())
    }
}

fn plan_url_pull(args: &ModelPullArgs, target: &str) -> Result<PullPlan> {
    let sha256 = args
        .sha256
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("model pull from a URL requires --sha256 <64-hex>"))?;
    validate_sha256_arg(sha256)?;
    let name = args
        .file
        .clone()
        .or_else(|| url_file_name(target))
        .unwrap_or_else(|| format!("{}.bin", &sha256[..12]));
    crate::download::validate_safe_file_name(&name)?;
    let fallback_stem = Path::new(&name)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("model");
    let id = args
        .id
        .clone()
        .unwrap_or_else(|| crate::download::sanitize_model_id(fallback_stem));
    bitos_ai_store::validate_model_id(&id)?;
    Ok(PullPlan {
        id,
        files: vec![PullFile {
            name: name.clone(),
            url: target.to_owned(),
            sha256: sha256.to_owned(),
            size: args.size,
        }],
        tokenizer: None,
        weights_name: name,
        version: "0.1.0".to_owned(),
        license: args
            .license
            .clone()
            .unwrap_or_else(|| "unspecified".to_owned()),
        provenance: args.provenance.clone().unwrap_or_else(|| target.to_owned()),
        tags: Vec::new(),
        source: "url".to_owned(),
    })
}

fn plan_blossom_pull(args: &ModelPullArgs, target: &str) -> Result<PullPlan> {
    validate_sha256_arg(target)?;
    if let Some(expected) = args.sha256.as_deref()
        && !expected.eq_ignore_ascii_case(target)
    {
        bail!("--sha256 does not match the Blossom target hash `{target}`");
    }
    let blossom = args.blossom.trim().trim_end_matches('/');
    if blossom.is_empty() {
        bail!("a Blossom server URL is required");
    }
    let url = format!("{blossom}/{target}");
    let name = args
        .file
        .clone()
        .unwrap_or_else(|| format!("{}.bin", &target[..12]));
    crate::download::validate_safe_file_name(&name)?;
    let fallback_stem = Path::new(&name)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("model");
    let id = args
        .id
        .clone()
        .unwrap_or_else(|| crate::download::sanitize_model_id(fallback_stem));
    bitos_ai_store::validate_model_id(&id)?;
    Ok(PullPlan {
        id,
        files: vec![PullFile {
            name: name.clone(),
            url: url.clone(),
            sha256: target.to_owned(),
            size: args.size,
        }],
        tokenizer: None,
        weights_name: name,
        version: "0.1.0".to_owned(),
        license: args
            .license
            .clone()
            .unwrap_or_else(|| "unspecified".to_owned()),
        provenance: args.provenance.clone().unwrap_or(url),
        tags: Vec::new(),
        source: "blossom".to_owned(),
    })
}

fn plan_hub_pull(args: &ModelPullArgs, target: &str) -> Result<PullPlan> {
    let client = crate::cmd_hub::connect_hub(&args.relays, &args.blossom)?;
    let manifest = crate::cmd_hub::find_hub_manifest(&client, target)?;
    if manifest.kind != HubArtifactKind::Model {
        bail!(
            "Hub artifact `{}` is a {}; use `hub pull` or `lora pull`",
            manifest.id,
            manifest.kind.as_str()
        );
    }
    let weights = crate::download::primary_weights_file(&manifest)
        .ok_or_else(|| anyhow::anyhow!("Hub manifest `{}` has no files", manifest.id))?;
    if let Some(expected) = args.sha256.as_deref()
        && !expected.eq_ignore_ascii_case(&weights.sha256)
    {
        bail!(
            "--sha256 does not match Hub weights file `{}` ({})",
            weights.filename,
            weights.sha256
        );
    }
    let id = args
        .id
        .clone()
        .unwrap_or_else(|| crate::download::sanitize_model_id(&manifest.id));
    bitos_ai_store::validate_model_id(&id)?;
    let weights_name = args
        .file
        .clone()
        .unwrap_or_else(|| weights.filename.clone());
    crate::download::validate_safe_file_name(&weights_name)?;
    let tokenizer =
        crate::download::tokenizer_file(&manifest).filter(|file| file.filename != weights.filename);

    let mut seen = std::collections::HashSet::new();
    let mut files = Vec::new();
    for file in &manifest.files {
        if tokenizer.is_some_and(|tok| tok.filename == file.filename) {
            continue;
        }
        let name = if file.filename == weights.filename {
            weights_name.clone()
        } else {
            file.filename.clone()
        };
        crate::download::validate_safe_file_name(&name)?;
        if !seen.insert(name.clone()) {
            bail!("duplicate destination file name `{name}` after applying --file");
        }
        files.push(PullFile {
            name,
            url: crate::download::artifact_file_url(file, &args.blossom)?,
            sha256: file.sha256.clone(),
            size: Some(file.size_bytes),
        });
    }
    let tokenizer_plan = tokenizer
        .map(|file| -> Result<PullFile> {
            let ext = Path::new(&file.filename)
                .extension()
                .and_then(|ext| ext.to_str())
                .map_or_else(|| "json".to_owned(), str::to_ascii_lowercase);
            Ok(PullFile {
                name: ext,
                url: crate::download::artifact_file_url(file, &args.blossom)?,
                sha256: file.sha256.clone(),
                size: Some(file.size_bytes),
            })
        })
        .transpose()?;
    Ok(PullPlan {
        id,
        files,
        tokenizer: tokenizer_plan,
        weights_name,
        version: manifest.version.clone(),
        license: args
            .license
            .clone()
            .unwrap_or_else(|| manifest.license.clone()),
        provenance: args
            .provenance
            .clone()
            .unwrap_or_else(|| manifest.provenance.clone()),
        tags: manifest.tags.clone(),
        source: "hub".to_owned(),
    })
}

fn is_integrity_failure(err: &anyhow::Error) -> bool {
    err.downcast_ref::<StoreError>().is_some_and(|store_err| {
        matches!(
            store_err,
            StoreError::ChecksumMismatch { .. } | StoreError::SizeMismatch { .. }
        )
    })
}

fn download_pull_files(store: &Store, plan: &PullPlan) -> Result<(PathBuf, Option<PathBuf>, u64)> {
    let model_dir = store.paths().models_dir().join(&plan.id);
    let model_dir_existed = model_dir.exists();
    let mut resumed_bytes = 0u64;
    for file in &plan.files {
        let dest = model_dir.join(&file.name);
        match crate::download::download_resumable(&dest, &file.url, &file.sha256, file.size) {
            Ok(outcome) => {
                if outcome.resumed_from > 0
                    && file.size.is_none_or(|size| outcome.resumed_from < size)
                {
                    resumed_bytes = resumed_bytes.saturating_add(outcome.resumed_from);
                }
            }
            Err(err) => {
                if !model_dir_existed && is_integrity_failure(&err) {
                    let _ = fs::remove_dir_all(&model_dir);
                }
                return Err(err);
            }
        }
    }

    let tokenizer_path = if let Some(tokenizer) = &plan.tokenizer {
        let dest = store
            .paths()
            .tokenizers_dir()
            .join(format!("{}.{}", plan.id, tokenizer.name));
        match crate::download::download_resumable(
            &dest,
            &tokenizer.url,
            &tokenizer.sha256,
            tokenizer.size,
        ) {
            Ok(_) => Some(dest),
            Err(err) => {
                if !model_dir_existed && is_integrity_failure(&err) {
                    let _ = fs::remove_dir_all(&model_dir);
                }
                return Err(err);
            }
        }
    } else {
        None
    };
    Ok((model_dir, tokenizer_path, resumed_bytes))
}

fn run_pull(args: &ModelPullArgs) -> Result<()> {
    let target = args.target.trim();
    if target.is_empty() {
        bail!("pull target must not be empty");
    }
    let store = Store::resolve();
    store.paths().ensure_layout()?;

    let plan = if target.starts_with("http://") || target.starts_with("https://") {
        plan_url_pull(args, target)?
    } else if !args.relays.trim().is_empty() {
        plan_hub_pull(args, target)?
    } else if !args.blossom.trim().is_empty() {
        plan_blossom_pull(args, target)?
    } else {
        bail!(
            "model pull requires --relays <relays> (Hub), --blossom <url> with --sha256 (Blossom), or an http(s) URL"
        );
    };

    if store.get_model(&plan.id)?.is_some() && !args.force {
        bail!(
            "model `{}` already exists (pass --force to overwrite)",
            plan.id
        );
    }
    let (model_dir, tokenizer_path, resumed_bytes) = download_pull_files(&store, &plan)?;

    let weights_path = model_dir.join(&plan.weights_name);
    let entry = store
        .import_file(
            &weights_path,
            ImportRequest {
                id: plan.id.clone(),
                version: Some(plan.version.clone()),
                architecture: None,
                license: Some(plan.license.clone()),
                provenance: Some(plan.provenance.clone()),
                tokenizer_path,
                quantization: None,
                format: None,
                source: Some(plan.source.clone()),
                tags: plan.tags.clone(),
                overwrite: args.force,
            },
        )
        .context("failed to register pulled model in local store")?;

    if args.json {
        println!("{}", serde_json::to_string_pretty(&entry)?);
    } else {
        println!(
            "Pulled model `{}` ({}) into {}",
            entry.id,
            format_size(entry.size_bytes),
            model_dir.display()
        );
        println!("  sha256: {}", entry.sha256);
        println!("  source: {}", entry.source);
        if resumed_bytes > 0 {
            println!("  resumed: {resumed_bytes} bytes reused from .part files");
        }
    }
    Ok(())
}

fn run_gc(args: &ModelGcArgs) -> Result<()> {
    let store = Store::resolve();
    let report = store
        .gc(args.dry_run, args.include_partials)
        .context("failed to run store garbage collection")?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    println!("Store disk usage:");
    println!(
        "  models:     {}",
        format_size(Some(report.usage.models_bytes))
    );
    println!(
        "  tokenizers: {}",
        format_size(Some(report.usage.tokenizers_bytes))
    );
    println!(
        "  adapters:   {}",
        format_size(Some(report.usage.adapters_bytes))
    );
    println!(
        "  cache:      {}",
        format_size(Some(report.usage.cache_bytes))
    );
    println!(
        "  logs:       {}",
        format_size(Some(report.usage.logs_bytes))
    );
    println!(
        "  total:      {}",
        format_size(Some(report.usage.total_bytes))
    );
    if report.unreferenced.is_empty() {
        println!("Unreferenced files: none");
    } else if report.dry_run {
        println!(
            "Unreferenced files (dry run, {}):",
            report.unreferenced.len()
        );
        for path in &report.unreferenced {
            println!("  {}", path.display());
        }
    } else {
        println!(
            "Removed {} unreferenced file(s), reclaimed {}:",
            report.removed.len(),
            format_size(Some(report.reclaimed_bytes))
        );
        for path in &report.removed {
            println!("  {}", path.display());
        }
    }
    Ok(())
}
