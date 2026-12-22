//! End-to-end CLI tests for Prometheus metrics and structured JSON logging
//! (EPIC-12 / T-12.7).

use std::fmt::Write as _;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "bitos-ai-observability-cli-{name}-{}-{nanos}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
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

fn get(port: u16, path: &str, headers: &[(&str, &str)]) -> Option<(u16, String)> {
    let mut request = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n");
    for (name, value) in headers {
        let _ = write!(request, "{name}: {value}\r\n");
    }
    request.push_str("Connection: close\r\n\r\n");
    http_request(port, &request)
}

fn post_json(port: u16, path: &str, body: &str, headers: &[(&str, &str)]) -> Option<(u16, String)> {
    let mut request = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
        body.len()
    );
    for (name, value) in headers {
        let _ = write!(request, "{name}: {value}\r\n");
    }
    request.push_str("Connection: close\r\n\r\n");
    request.push_str(body);
    http_request(port, &request)
}

fn wait_ready(child: &mut Child, port: u16) -> bool {
    let deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < deadline {
        if let Ok(Some(status)) = child.try_wait() {
            panic!("server exited early with status {status}");
        }
        if let Some((200, _)) = get(port, "/health/ready", &[]) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    false
}

#[test]
#[allow(clippy::too_many_lines)]
fn metrics_endpoint_and_json_logs_with_request_ids_and_no_secrets() {
    let dir = temp_dir("serve");
    let home = dir.join("home");
    let config = dir.join("config.toml");
    fs::write(&config, "[device]\nbackend = \"cpu\"\n").unwrap();

    let log_file = dir.join("server.jsonl");
    // Pre-existing content must be preserved (append mode).
    fs::write(&log_file, "{\"preexisting\":true}\n").unwrap();

    let api_key = "super-secret-api-key-123";
    let wrong_secret = "wrong-bearer-secret-456";
    let fake_nsec = "nsec1fake-secret-value-should-never-appear-in-logs";
    let port = free_port();
    let bind = format!("127.0.0.1:{port}");

    let mut child = Command::new(env!("CARGO_BIN_EXE_bitos-ai"))
        .env("BITOS_AI_HOME", &home)
        .env("BITOS_AI_LOG", "info")
        .env("BITOS_AI_LOG_FORMAT", "json")
        .env("BITOS_AI_LOG_FILE", &log_file)
        .env("BITOS_AI_NOSTR_NSEC", fake_nsec)
        .arg("--config")
        .arg(&config)
        .args([
            "serve",
            "--bind",
            &bind,
            "--api-key",
            api_key,
            "--enable-metrics",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn serve");

    if !wait_ready(&mut child, port) {
        let _ = child.kill();
        let _ = child.wait();
        let _ = fs::remove_dir_all(&dir);
        panic!("serve did not become ready on {bind}");
    }

    // Authorized request with explicit request id.
    let (status, body) = post_json(
        port,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":2,"temperature":0.0}"#,
        &[
            ("Authorization", &format!("Bearer {api_key}")),
            ("X-Request-Id", "trace-json-123"),
        ],
    )
    .expect("POST chat completion");
    assert_eq!(status, 200, "{body}");

    // Unauthorized request with explicit request id (warn-level access log).
    let (status, _) = get(
        port,
        "/v1/models",
        &[
            ("Authorization", &format!("Bearer {wrong_secret}")),
            ("X-Request-Id", "deny-json-456"),
        ],
    )
    .expect("GET /v1/models unauthorized");
    assert_eq!(status, 401);

    // /metrics is gated by auth when auth is enabled.
    let (status, _) = get(port, "/metrics", &[]).expect("GET /metrics unauth");
    assert_eq!(status, 401);

    let (status, metrics_text) = get(
        port,
        "/metrics",
        &[("Authorization", &format!("Bearer {api_key}"))],
    )
    .expect("GET /metrics");
    assert_eq!(status, 200, "{metrics_text}");
    assert!(
        metrics_text.contains("bitos_requests_total{endpoint=\"/v1/chat/completions\""),
        "{metrics_text}"
    );
    assert!(
        metrics_text.contains("bitos_tokens_total{model=\"bitos-nano-demo\",type=\"completion\"}"),
        "{metrics_text}"
    );
    assert!(
        metrics_text.contains("bitos_request_duration_seconds_bucket"),
        "{metrics_text}"
    );
    assert!(
        metrics_text.contains("bitos_active_requests 0"),
        "{metrics_text}"
    );
    assert!(
        metrics_text.contains("bitos_loaded_models 1"),
        "{metrics_text}"
    );
    assert!(
        metrics_text.contains("bitos_queue_depth 0"),
        "{metrics_text}"
    );

    let _ = child.kill();
    let _ = child.wait();

    let raw_logs = fs::read_to_string(&log_file).expect("read log file");
    let lines: Vec<&str> = raw_logs.lines().filter(|line| !line.is_empty()).collect();
    assert!(lines.len() > 3, "expected multiple log records: {raw_logs}");
    assert_eq!(lines[0], "{\"preexisting\":true}");

    let mut saw_success_request = false;
    let mut saw_denied_request = false;
    for line in &lines[1..] {
        let value: serde_json::Value = serde_json::from_str(line)
            .unwrap_or_else(|err| panic!("invalid JSON log line: {err}: {line}"));
        let fields = value.get("fields").unwrap_or(&value);
        match fields.get("request_id").and_then(serde_json::Value::as_str) {
            Some("trace-json-123") => {
                assert_eq!(
                    fields.get("status").and_then(serde_json::Value::as_u64),
                    Some(200)
                );
                saw_success_request = true;
            }
            Some("deny-json-456") => {
                assert_eq!(
                    fields.get("status").and_then(serde_json::Value::as_u64),
                    Some(401)
                );
                saw_denied_request = true;
            }
            _ => {}
        }
    }
    assert!(saw_success_request, "missing success log line: {raw_logs}");
    assert!(saw_denied_request, "missing denied log line: {raw_logs}");

    for secret in [
        api_key,
        wrong_secret,
        fake_nsec,
        "PRIVATE KEY",
        "BEGIN PRIVATE",
    ] {
        assert!(
            !raw_logs.contains(secret),
            "secret material `{secret}` leaked into logs:\n{raw_logs}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
