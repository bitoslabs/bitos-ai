//! End-to-end CLI wiring tests for `bitos-ai embed` and `worker sidecar` (T-17.4).

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "bitos-ai-epic17-cli-{label}-{}-{nanos}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(home: &PathBuf, args: &[&str]) -> (bool, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_bitos-ai"))
        .env("BITOS_AI_HOME", home)
        .env_remove("BITOS_AI_ENDPOINT")
        .env_remove("BITOS_AI_API_KEY")
        .env_remove("BITOS_AI_NOSTR_RELAYS")
        .env_remove("BITOS_AI_MODEL")
        .env_remove("BITOS_AI_TOKENIZER")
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
fn embed_local_json_and_stdin_wiring() {
    let dir = temp_dir("embed");
    let home = dir.join("home");

    let (ok, stdout, stderr) = run(&home, &["embed", "--input", "hello", "--json"]);
    assert!(ok, "embed --json failed: {stderr}");
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(value["object"], "list");
    let data = value["data"].as_array().unwrap();
    assert_eq!(data.len(), 1);
    assert_eq!(data[0]["object"], "embedding");
    assert_eq!(data[0]["index"], 0);
    let embedding = data[0]["embedding"].as_array().unwrap();
    assert_ne!(embedding.len(), 0);
    assert!(value["usage"]["prompt_tokens"].as_u64().unwrap() > 0);

    let file = dir.join("doc.txt");
    fs::write(&file, "hello from file").unwrap();
    let (ok, stdout, stderr) = run(
        &home,
        &[
            "embed",
            "--input-file",
            file.to_str().unwrap(),
            "--pooling",
            "last_token",
            "--no-normalize",
            "--json",
        ],
    );
    assert!(ok, "embed --input-file failed: {stderr}");
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(value["data"].as_array().unwrap().len(), 1);

    let mut child = Command::new(env!("CARGO_BIN_EXE_bitos-ai"))
        .env("BITOS_AI_HOME", &home)
        .env_remove("BITOS_AI_ENDPOINT")
        .args(["embed", "--json"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn bitos-ai embed");
    child
        .stdin
        .take()
        .expect("stdin pipe")
        .write_all(b"hello from stdin\n")
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "embed stdin failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let value: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("valid embed JSON from stdin");
    assert_eq!(value["data"].as_array().unwrap().len(), 1);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn embed_rejects_invalid_pooling_and_empty_input() {
    let dir = temp_dir("embed-invalid");
    let home = dir.join("home");

    let (ok, _, stderr) = run(&home, &["embed", "--input", "hello", "--pooling", "max"]);
    assert!(!ok);
    assert!(stderr.contains("--pooling"), "{stderr}");

    let (ok, _, stderr) = run(&home, &["embed", "--input", ""]);
    assert!(!ok);
    assert!(stderr.contains("must not be empty"), "{stderr}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn worker_sidecar_dry_run_redacts_secret_and_validates_flags() {
    let dir = temp_dir("sidecar");
    let home = dir.join("home");
    let secret = "nsec1integrationtestsecretmustnotleak";
    let env_name = "BITOS_AI_EPIC17_TEST_NSEC";

    let output = Command::new(env!("CARGO_BIN_EXE_bitos-ai"))
        .env("BITOS_AI_HOME", &home)
        .env(env_name, secret)
        .env_remove("BITOS_AI_ENDPOINT")
        .args([
            "worker",
            "sidecar",
            "ocr",
            "--relay",
            "ws://127.0.0.1:8080",
            "--nsec-env",
            env_name,
            "--blossom",
            "http://127.0.0.1:3000",
            "--dry-run",
        ])
        .output()
        .expect("run bitos-ai");
    assert!(
        output.status.success(),
        "sidecar dry-run failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stdout.contains("ocr_worker.py"), "{stdout}");
    assert!(stdout.contains("--relay"), "{stdout}");
    assert!(stdout.contains("--blossom-url"), "{stdout}");
    assert!(stdout.contains("Secret env:"), "{stdout}");
    assert!(
        !stdout.contains(secret),
        "secret leaked to stdout: {stdout}"
    );
    assert!(
        !stderr.contains(secret),
        "secret leaked to stderr: {stderr}"
    );

    let (ok, _, stderr) = run(&home, &["worker", "sidecar", "pdf"]);
    assert!(!ok);
    assert!(stderr.contains("invalid value"), "{stderr}");

    let (ok, _, stderr) = run(
        &home,
        &[
            "worker",
            "sidecar",
            "ocr",
            "--relay",
            "ws://127.0.0.1:8080",
            "--allow-host",
            "example.org",
            "--dry-run",
        ],
    );
    assert!(!ok);
    assert!(stderr.contains("--allow-host"), "{stderr}");

    let (ok, _, stderr) = run(&home, &["worker", "--service", "not-a-service"]);
    assert!(!ok);
    assert!(stderr.contains("unknown service type"), "{stderr}");

    // Missing secret env names only the variable, never a value.
    let output = Command::new(env!("CARGO_BIN_EXE_bitos-ai"))
        .env("BITOS_AI_HOME", &home)
        .env_remove(env_name)
        .args([
            "worker",
            "sidecar",
            "ocr",
            "--relay",
            "ws://127.0.0.1:8080",
            "--nsec-env",
            env_name,
        ])
        .output()
        .expect("run bitos-ai");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains(env_name), "{stderr}");
    assert!(!stderr.contains(secret), "{stderr}");

    let _ = fs::remove_dir_all(&dir);
}
