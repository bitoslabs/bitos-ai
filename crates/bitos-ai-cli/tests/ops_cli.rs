//! End-to-end CLI tests for `doctor`, `ps`, and `bench` (EPIC-12 / T-12.4).

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "bitos-ai-ops-cli-{name}-{}-{nanos}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(home: &PathBuf, config: &PathBuf, args: &[&str]) -> (bool, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_bitos-ai"))
        .env("BITOS_AI_HOME", home)
        .arg("--config")
        .arg(config)
        .args(args)
        .output()
        .expect("run bitos-ai");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

#[test]
fn doctor_reports_checks_and_fixes_safe_issues() {
    let dir = temp_dir("doctor");
    let home = dir.join("home");
    let config = dir.join("config.toml");
    fs::write(&config, "[device]\nbackend = \"cpu\"\n").unwrap();

    let (ok, stdout, stderr) = run(&home, &config, &["doctor", "--json"]);
    assert!(ok, "doctor should pass with warnings: {stderr}");
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(value["ok"], true);
    let checks = value["checks"].as_array().unwrap();
    let config_check = checks.iter().find(|c| c["name"] == "config").unwrap();
    assert_eq!(config_check["status"], "pass");
    let perms = checks
        .iter()
        .find(|c| c["name"] == "store_permissions")
        .unwrap();
    assert_eq!(perms["status"], "warn");
    assert_eq!(perms["fixable"], true);

    // Create stale lock, stale runtime state, and a `.part` temp file.
    fs::create_dir_all(home.join("models")).unwrap();
    fs::create_dir_all(home.join("cache/runtime")).unwrap();
    fs::write(home.join("models/.registry.lock"), "999999999").unwrap();
    fs::write(
        home.join("cache/runtime/999999999.json"),
        r#"{"pid":999999999,"bind":"127.0.0.1:8080","port":8080,"model":"old","started_at":1}"#,
    )
    .unwrap();
    fs::write(home.join("models/tiny.safetensors.part.42"), b"partial").unwrap();

    let (ok, stdout, stderr) = run(&home, &config, &["doctor", "--json", "--fix"]);
    assert!(ok, "doctor --fix failed: {stderr}");
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(value["ok"], true);
    let fixed = value["fixed"].as_array().unwrap();
    let fixed_text = serde_json::to_string(fixed).unwrap();
    assert!(fixed_text.contains("stale lock") || fixed_text.contains("registry.lock"));
    assert!(fixed_text.contains("999999999.json"));
    assert!(fixed_text.contains("part.42"));
    assert!(!home.join("models/.registry.lock").exists());
    assert!(!home.join("cache/runtime/999999999.json").exists());
    assert!(!home.join("models/tiny.safetensors.part.42").exists());
    assert!(home.join("logs").is_dir());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(home.join("models"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o700);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn doctor_fails_on_tampered_model_and_reports_status() {
    let dir = temp_dir("tamper");
    let home = dir.join("home");
    let config = dir.join("config.toml");
    fs::write(&config, "[device]\nbackend = \"cpu\"\n").unwrap();
    let weights = dir.join("tiny.safetensors");
    fs::write(&weights, b"original-weights").unwrap();

    let (ok, _, stderr) = run(
        &home,
        &config,
        &["model", "import", weights.to_str().unwrap(), "--id", "tiny"],
    );
    assert!(ok, "import failed: {stderr}");
    let stored = home.join("models/tiny/tiny.safetensors");
    assert!(stored.is_file());
    fs::write(&stored, b"tampered").unwrap();

    let (ok, stdout, stderr) = run(&home, &config, &["doctor", "--json"]);
    assert!(!ok, "doctor must fail on tampered model");
    assert!(stderr.contains("doctor found failing checks"), "{stderr}");
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(value["ok"], false);
    let checks = value["checks"].as_array().unwrap();
    let integrity = checks
        .iter()
        .find(|c| c["name"] == "model_integrity")
        .unwrap();
    assert_eq!(integrity["status"], "fail");
    assert!(integrity["message"].as_str().unwrap().contains("tiny"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ps_lists_live_servers_and_drops_stale_state() {
    let dir = temp_dir("ps");
    let home = dir.join("home");
    let config = dir.join("config.toml");
    fs::write(&config, "[device]\nbackend = \"cpu\"\n").unwrap();
    let runtime = home.join("cache/runtime");
    fs::create_dir_all(&runtime).unwrap();
    let pid = std::process::id();
    fs::write(
        runtime.join(format!("{pid}.json")),
        format!(
            r#"{{"pid":{pid},"bind":"127.0.0.1:8080","port":8080,"model":"nano","started_at":100}}"#
        ),
    )
    .unwrap();
    let stale_path = runtime.join("999999999.json");
    fs::write(
        &stale_path,
        r#"{"pid":999999999,"bind":"127.0.0.1:8081","port":8081,"model":"old","started_at":100}"#,
    )
    .unwrap();

    let (ok, stdout, stderr) = run(&home, &config, &["ps", "--json"]);
    assert!(ok, "ps failed: {stderr}");
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    let entries = value.as_array().unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0]["pid"], pid);
    assert_eq!(entries[0]["model"], "nano");
    assert!(!stale_path.exists(), "stale runtime state must be dropped");

    let (ok, stdout, _) = run(&home, &config, &["ps"]);
    assert!(ok);
    assert!(stdout.contains("127.0.0.1:8080"), "{stdout}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn demo_fallback_can_be_gated_by_config() {
    let dir = temp_dir("demo-gate");
    let home = dir.join("home");
    let config = dir.join("config.toml");
    fs::write(
        &config,
        "[device]\nbackend = \"cpu\"\n[model]\nallow_demo = false\n",
    )
    .unwrap();

    let (ok, _, stderr) = run(&home, &config, &["serve", "--bind", "127.0.0.1:0"]);
    assert!(!ok, "serve must refuse demo fallback when disabled");
    assert!(
        stderr.contains("demo fallback is disabled"),
        "unexpected stderr: {stderr}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bench_measures_tiny_generated_model() {
    use bitos_ai_model::{ModelConfig, TransformerLM};

    let dir = temp_dir("bench");
    let home = dir.join("home");
    let config = dir.join("config.toml");
    fs::write(&config, "[device]\nbackend = \"cpu\"\n").unwrap();
    let model_path = dir.join("tiny.safetensors");
    let model_config = ModelConfig {
        vocab_size: 263,
        d_model: 16,
        n_layers: 1,
        n_heads: 4,
        n_kv_heads: 2,
        ffn_dim: 32,
        max_seq_len: 64,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-5,
        tie_embeddings: true,
    };
    let model = TransformerLM::new(model_config, 7).unwrap();
    model
        .save_safetensors(&model_path, &BTreeMap::new())
        .unwrap();

    let (ok, stdout, stderr) = run(
        &home,
        &config,
        &[
            "bench",
            model_path.to_str().unwrap(),
            "--prompt-tokens",
            "4",
            "--output-tokens",
            "2",
            "--json",
        ],
    );
    assert!(ok, "bench failed: {stderr}");
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert!(value["prompt_tokens"].as_u64().unwrap() >= 4);
    assert!(value["output_tokens"].as_u64().unwrap() >= 1);
    assert!(value["ttft_ms"].as_f64().unwrap() >= 0.0);
    assert!(value["total_ms"].as_f64().unwrap() >= 0.0);
    assert!(value["tokens_per_sec"].as_f64().unwrap() >= 0.0);
    assert!(value["rss_bytes"].as_u64().is_some(), "{value}");

    let _ = fs::remove_dir_all(&dir);
}
