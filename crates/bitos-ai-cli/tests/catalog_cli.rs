//! End-to-end CLI test for the store-backed API model catalog (EPIC-12 / T-12.6).

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bitos_ai_model::{ModelConfig, TransformerLM};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "bitos-ai-catalog-cli-{name}-{}-{nanos}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(home: &Path, config: &Path, args: &[&str]) -> (bool, String, String) {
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

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local addr").port()
}

fn decode_chunked(mut body: &[u8]) -> Vec<u8> {
    let mut decoded = Vec::new();
    while let Some(pos) = body.windows(2).position(|window| window == b"\r\n") {
        let size_line = std::str::from_utf8(&body[..pos]).ok().unwrap_or("");
        let size = usize::from_str_radix(size_line.split(';').next().unwrap_or("").trim(), 16)
            .unwrap_or(0);
        if size == 0 {
            break;
        }
        let after = &body[pos + 2..];
        if after.len() < size {
            decoded.extend_from_slice(after);
            break;
        }
        decoded.extend_from_slice(&after[..size]);
        body = after[size..]
            .strip_prefix(b"\r\n")
            .unwrap_or(&after[size..]);
    }
    decoded
}

fn http_request(port: u16, request: &str) -> Option<(u16, String)> {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).ok()?;
    stream.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    stream.write_all(request.as_bytes()).ok()?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).ok()?;
    let header_end = raw.windows(4).position(|window| window == b"\r\n\r\n")? + 4;
    let headers = String::from_utf8_lossy(&raw[..header_end]);
    let status = headers
        .lines()
        .next()?
        .split_whitespace()
        .nth(1)?
        .parse::<u16>()
        .ok()?;
    let raw_body = &raw[header_end..];
    let body = if headers
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        decode_chunked(raw_body)
    } else {
        raw_body.to_vec()
    };
    Some((status, String::from_utf8_lossy(&body).into_owned()))
}

fn get(port: u16, path: &str) -> Option<(u16, String)> {
    http_request(
        port,
        &format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"),
    )
}

fn post_json(port: u16, path: &str, body: &str) -> Option<(u16, String)> {
    http_request(
        port,
        &format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        ),
    )
}

fn wait_ready(child: &mut Child, port: u16) -> bool {
    let deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < deadline {
        if let Ok(Some(status)) = child.try_wait() {
            panic!("server exited early with status {status}");
        }
        if let Some((200, _)) = get(port, "/health/ready") {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    false
}

#[test]
fn serve_model_id_uses_store_and_exposes_catalog() {
    let dir = temp_dir("serve");
    let home = dir.join("home");
    let config = dir.join("config.toml");
    fs::write(&config, "[device]\nbackend = \"cpu\"\n").unwrap();

    let cfg = ModelConfig {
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
    let source = dir.join("tiny.safetensors");
    let model = TransformerLM::new(cfg.clone(), 7).unwrap();
    let mut metadata = BTreeMap::new();
    cfg.insert_safetensors_metadata(&mut metadata).unwrap();
    model.save_safetensors(&source, &metadata).unwrap();

    let (ok, _, stderr) = run(
        &home,
        &config,
        &[
            "model",
            "import",
            source.to_str().unwrap(),
            "--id",
            "tiny",
            "--quantization",
            "q8_0",
            "--json",
        ],
    );
    assert!(ok, "import failed: {stderr}");

    let port = free_port();
    let bind = format!("127.0.0.1:{port}");
    let mut child = Command::new(env!("CARGO_BIN_EXE_bitos-ai"))
        .env("BITOS_AI_HOME", &home)
        .arg("--config")
        .arg(&config)
        .args(["serve", "--bind", &bind, "--model", "tiny"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn serve");

    let ready = wait_ready(&mut child, port);
    if !ready {
        let _ = child.kill();
        let _ = child.wait();
        let _ = fs::remove_dir_all(&dir);
        panic!("serve did not become ready on {bind}");
    }

    let (status, body) = get(port, "/v1/models").expect("GET /v1/models");
    assert_eq!(status, 200, "{body}");
    let models: serde_json::Value = serde_json::from_str(&body).unwrap();
    let data = models["data"].as_array().unwrap();
    assert_eq!(data.len(), 1, "{models}");
    assert_eq!(data[0]["id"], "tiny");
    assert_eq!(data[0]["context_length"], 64);
    assert_eq!(data[0]["quantization"], "q8_0");
    assert!(data[0]["size_bytes"].as_u64().unwrap() > 0);

    let (status, body) = get(port, "/v1/models/tiny").expect("GET /v1/models/tiny");
    assert_eq!(status, 200, "{body}");
    let one: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(one["id"], "tiny");

    let (status, body) = get(port, "/v1/models/missing").expect("GET /v1/models/missing");
    assert_eq!(status, 404, "{body}");
    let err: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(err["error"]["code"], "model_not_found");
    assert_eq!(err["error"]["type"], "invalid_request_error");

    let (status, body) = post_json(
        port,
        "/v1/chat/completions",
        r#"{"model":"tiny","messages":[{"role":"user","content":"Hi"}],"max_tokens":2,"temperature":0.0}"#,
    )
    .expect("POST chat completion");
    assert_eq!(status, 200, "{body}");
    let chat: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(chat["model"], "tiny");

    let (status, body) = post_json(
        port,
        "/v1/chat/completions",
        r#"{"model":"missing","messages":[{"role":"user","content":"Hi"}],"max_tokens":2}"#,
    )
    .expect("POST unknown model");
    assert_eq!(status, 404, "{body}");
    let err: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(err["error"]["code"], "model_not_found");

    let _ = child.kill();
    let _ = child.wait();
    let _ = fs::remove_dir_all(&dir);
}
