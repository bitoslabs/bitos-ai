//! End-to-end CLI tests for `info --json` and `config` commands (EPIC-12 / T-12.3).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "bitos-ai-system-cli-{name}-{}-{nanos}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(home: &PathBuf, extra: &[&str]) -> (bool, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_bitos-ai"))
        .env("BITOS_AI_HOME", home)
        .args(extra)
        .output()
        .expect("run bitos-ai");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

#[test]
fn info_json_reports_complete_features_and_store() {
    let dir = temp_dir("info");
    let home = dir.join("home");
    let config = dir.join("config.toml");
    fs::write(&config, "[device]\nbackend = \"cpu\"\n").unwrap();

    let (ok, stdout, stderr) = run(
        &home,
        &["--config", config.to_str().unwrap(), "info", "--json"],
    );
    assert!(ok, "info --json failed: {stderr}");
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(value["name"], "bitos-ai");
    let features: Vec<&str> = value["features"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    for expected in [
        "cpu",
        "q8",
        "q4",
        "http",
        "ws",
        "nostr",
        "lan-mdns",
        "idle-guard",
    ] {
        assert!(
            features.contains(&expected),
            "missing feature {expected}: {features:?}"
        );
    }
    assert_eq!(value["config"]["loaded"], true);
    assert!(value["store"]["models_dir"].as_str().is_some());
    assert_eq!(value["store"]["model_count"], 0);
    assert!(value["model_presets"]["nano"].as_u64().unwrap() > 0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn config_show_validate_init_and_path() {
    let dir = temp_dir("config");
    let home = dir.join("home");
    let config = dir.join("config.toml");

    let (ok, stdout, stderr) = run(
        &home,
        &[
            "--config",
            config.to_str().unwrap(),
            "config",
            "init",
            "--json",
        ],
    );
    assert!(ok, "config init failed: {stderr}");
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(value["written"], true);
    assert!(config.is_file());
    let contents = fs::read_to_string(&config).unwrap();
    assert!(contents.contains("[model]"));
    assert!(contents.contains("default_model"));

    // Re-init without --force fails.
    let (ok, _, _) = run(
        &home,
        &["--config", config.to_str().unwrap(), "config", "init"],
    );
    assert!(!ok);
    // With --force succeeds.
    let (ok, _, stderr) = run(
        &home,
        &[
            "--config",
            config.to_str().unwrap(),
            "config",
            "init",
            "--force",
        ],
    );
    assert!(ok, "{stderr}");

    let (ok, stdout, stderr) = run(
        &home,
        &[
            "--config",
            config.to_str().unwrap(),
            "config",
            "show",
            "--json",
        ],
    );
    assert!(ok, "config show failed: {stderr}");
    let show: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(show["loaded"], true);
    assert_eq!(show["config"]["device"]["backend"], "auto");
    assert_eq!(show["config"]["model"]["default_model"], "");

    let (ok, stdout, stderr) = run(
        &home,
        &[
            "--config",
            config.to_str().unwrap(),
            "config",
            "validate",
            "--json",
        ],
    );
    assert!(ok, "config validate failed: {stderr}");
    let valid: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(valid["valid"], true);
    assert_eq!(valid["source"], "file");

    let (ok, stdout, stderr) = run(
        &home,
        &[
            "--config",
            config.to_str().unwrap(),
            "config",
            "path",
            "--json",
        ],
    );
    assert!(ok, "config path failed: {stderr}");
    let path_json: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(path_json["exists"], true);

    // Init default target goes to $BITOS_AI_HOME/config.toml when --config is the
    // implicit default path.
    let (ok, stdout, stderr) = run(&home, &["config", "init", "--json"]);
    assert!(ok, "default config init failed: {stderr}");
    let default_init: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(
        PathBuf::from(default_init["path"].as_str().unwrap()),
        home.join("config.toml")
    );
    assert!(home.join("config.toml").is_file());

    // Effective config auto-loads from $BITOS_AI_HOME/config.toml.
    let (ok, stdout, stderr) = run(&home, &["config", "show", "--json"]);
    assert!(ok, "auto home config show failed: {stderr}");
    let auto: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(auto["loaded"], true);
    assert_eq!(
        PathBuf::from(auto["path"].as_str().unwrap()),
        home.join("config.toml")
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn config_validate_rejects_invalid_explicit_config() {
    let dir = temp_dir("invalid");
    let home = dir.join("home");
    let config = dir.join("bad.toml");
    fs::write(&config, "[device]\nbackend = \"quantum\"\n").unwrap();
    let (ok, _, stderr) = run(
        &home,
        &["--config", config.to_str().unwrap(), "config", "validate"],
    );
    assert!(!ok);
    assert!(stderr.contains("failed to load config"), "{stderr}");
    let _ = fs::remove_dir_all(&dir);
}
