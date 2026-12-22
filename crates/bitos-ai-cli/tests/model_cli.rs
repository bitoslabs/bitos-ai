//! End-to-end CLI tests for `bitos-ai model ...` commands (EPIC-12 / T-12.2).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "bitos-ai-model-cli-{name}-{}-{nanos}",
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
fn model_import_list_show_verify_default_path_remove() {
    let dir = temp_dir("roundtrip");
    let home = dir.join("home");
    let config = dir.join("config.toml");
    fs::write(
        &config,
        "[device]\nbackend = \"cpu\"\n[model]\npreset = \"nano\"\n",
    )
    .unwrap();

    let weights = dir.join("tiny.safetensors");
    fs::write(&weights, b"not-really-safetensors-but-hashable").unwrap();
    let tokenizer = dir.join("tokenizer.json");
    fs::write(&tokenizer, br#"{"format":"bitos-bpe-v1"}"#).unwrap();

    let (ok, stdout, stderr) = run(
        &home,
        &config,
        &[
            "model",
            "import",
            weights.to_str().unwrap(),
            "--id",
            "tiny",
            "--license",
            "Apache-2.0",
            "--tokenizer",
            tokenizer.to_str().unwrap(),
            "--json",
        ],
    );
    assert!(ok, "import failed: {stderr}");
    let imported: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(imported["id"], "tiny");
    assert_eq!(imported["format"], "safetensors");

    let (ok, stdout, stderr) = run(&home, &config, &["model", "list", "--json"]);
    assert!(ok, "list failed: {stderr}");
    let list: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(list.as_array().unwrap().len(), 1);
    assert_eq!(list[0]["id"], "tiny");

    let (ok, stdout, stderr) = run(&home, &config, &["model", "show", "tiny", "--json"]);
    assert!(ok, "show failed: {stderr}");
    let shown: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(shown["id"], "tiny");
    assert!(shown["tokenizer_path"].as_str().is_some());

    let (ok, stdout, stderr) = run(&home, &config, &["model", "verify", "--all", "--json"]);
    assert!(ok, "verify failed: {stderr}");
    let verified: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(verified[0]["ok"], true);

    let (ok, stdout, stderr) = run(&home, &config, &["model", "default", "tiny", "--json"]);
    assert!(ok, "default set failed: {stderr}");
    let set: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(set["default_model"], "tiny");
    assert!(
        fs::read_to_string(&config)
            .unwrap()
            .contains("default_model = \"tiny\"")
    );

    let (ok, stdout, stderr) = run(&home, &config, &["model", "default", "--json"]);
    assert!(ok, "default get failed: {stderr}");
    let got: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(got["default_model"], "tiny");

    let (ok, stdout, stderr) = run(&home, &config, &["model", "path", "tiny", "--json"]);
    assert!(ok, "path failed: {stderr}");
    let resolved: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert!(
        resolved["weights_path"]
            .as_str()
            .unwrap()
            .ends_with("models/tiny/tiny.safetensors")
    );

    let (ok, _, stderr) = run(&home, &config, &["model", "remove", "tiny"]);
    assert!(!ok, "remove without --yes must fail");
    assert!(stderr.contains("--yes"), "{stderr}");

    let (ok, _, stderr) = run(
        &home,
        &config,
        &[
            "model",
            "remove",
            "tiny",
            "--delete-files",
            "--yes",
            "--json",
        ],
    );
    assert!(ok, "remove failed: {stderr}");
    let (ok, stdout, _) = run(&home, &config, &["model", "list", "--json"]);
    assert!(ok);
    assert_eq!(stdout.trim(), "[]");

    let (ok, _, _) = run(&home, &config, &["model", "default", "--clear", "--json"]);
    assert!(ok);
    assert!(
        fs::read_to_string(&config)
            .unwrap()
            .contains("default_model = \"\"")
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn model_import_rejects_unsafe_ids_and_unknown_models() {
    let dir = temp_dir("rejects");
    let home = dir.join("home");
    let config = dir.join("config.toml");
    fs::write(&config, "[device]\nbackend = \"cpu\"\n").unwrap();
    let weights = dir.join("w.safetensors");
    fs::write(&weights, b"weights").unwrap();

    let (ok, _, stderr) = run(
        &home,
        &config,
        &[
            "model",
            "import",
            weights.to_str().unwrap(),
            "--id",
            "../evil",
        ],
    );
    assert!(!ok);
    assert!(stderr.contains("invalid model id"), "{stderr}");

    let (ok, _, stderr) = run(&home, &config, &["model", "show", "missing"]);
    assert!(!ok);
    assert!(stderr.contains("not found"), "{stderr}");

    let (ok, _, stderr) = run(&home, &config, &["model", "default", "missing"]);
    assert!(!ok);
    assert!(stderr.contains("not registered"), "{stderr}");

    let _ = fs::remove_dir_all(&dir);
}
