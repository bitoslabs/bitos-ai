//! `bitos-ai config ...` commands (EPIC-12 / T-12.3).

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::json;

use crate::cli::{
    ConfigAction, ConfigInitArgs, ConfigPathArgs, ConfigShowArgs, ConfigValidateArgs,
};

const DEFAULT_CONFIG_TEMPLATE: &str = include_str!("../../../configs/default.toml");

/// Dispatch a `bitos-ai config` subcommand.
pub fn run_config_action(action: &ConfigAction, cli_config: &Path) -> Result<()> {
    match action {
        ConfigAction::Show(args) => run_show(args, cli_config),
        ConfigAction::Validate(args) => run_validate(args, cli_config),
        ConfigAction::Init(args) => run_init(args, cli_config),
        ConfigAction::Path(args) => run_path(args, cli_config),
    }
}

fn load_effective(cli_config: &Path) -> Result<(crate::config::AppConfig, bool)> {
    if cli_config.is_file() {
        let cfg = crate::config::load(cli_config)?;
        Ok((cfg, true))
    } else {
        let cfg = crate::config::AppConfig::default();
        cfg.validate()
            .context("built-in default config failed validation")?;
        Ok((cfg, false))
    }
}

fn run_show(args: &ConfigShowArgs, cli_config: &Path) -> Result<()> {
    let (cfg, loaded) = load_effective(cli_config)?;
    if args.json {
        let value = json!({
            "path": cli_config,
            "exists": loaded,
            "loaded": loaded,
            "config": cfg,
        });
        println!("{}", serde_json::to_string_pretty(&value)?);
        return Ok(());
    }
    println!(
        "# effective config: {} ({})",
        cli_config.display(),
        if loaded {
            "loaded"
        } else {
            "built-in defaults"
        }
    );
    let rendered = toml::to_string_pretty(&cfg).context("failed to render config as TOML")?;
    print!("{rendered}");
    Ok(())
}

fn run_validate(args: &ConfigValidateArgs, cli_config: &Path) -> Result<()> {
    let (cfg, loaded) = load_effective(cli_config)?;
    if args.json {
        let value = json!({
            "valid": true,
            "path": cli_config,
            "source": if loaded { "file" } else { "built-in-defaults" },
            "summary": cfg.summary(),
        });
        println!("{}", serde_json::to_string_pretty(&value)?);
    } else if loaded {
        println!("Configuration valid: {}", cli_config.display());
    } else {
        println!(
            "Configuration valid (built-in defaults; {} not found)",
            cli_config.display()
        );
    }
    Ok(())
}

fn atomic_write(path: &Path, contents: &str) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("config.toml");
    let tmp = path.with_file_name(format!(".{file_name}.tmp.{}", std::process::id()));
    let write_result = (|| -> std::io::Result<()> {
        use std::io::Write as _;

        let mut file = fs::File::create(&tmp)?;
        file.write_all(contents.as_bytes())?;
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
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    Ok(())
}

fn run_init(args: &ConfigInitArgs, cli_config: &Path) -> Result<()> {
    let target = args
        .output
        .clone()
        .unwrap_or_else(|| crate::config::effective_config_path(cli_config));
    if target.exists() && !args.force {
        bail!(
            "config file already exists: {} (pass --force to overwrite)",
            target.display()
        );
    }
    // Validate the template before writing so an invalid bundled default cannot be installed.
    crate::config::from_toml_str(DEFAULT_CONFIG_TEMPLATE)
        .context("bundled default config template is invalid")?;
    atomic_write(&target, DEFAULT_CONFIG_TEMPLATE)?;
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "path": target,
                "written": true,
            }))?
        );
    } else {
        println!("Wrote default configuration to {}", target.display());
    }
    Ok(())
}

fn run_path(args: &ConfigPathArgs, cli_config: &Path) -> Result<()> {
    let exists = cli_config.is_file();
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "path": cli_config,
                "exists": exists,
                "source": if exists { "file" } else { "built-in-defaults" },
            }))?
        );
    } else {
        println!("{}", cli_config.display());
    }
    Ok(())
}
