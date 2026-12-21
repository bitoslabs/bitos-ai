//! T-13.3: real two-process pipeline-parallel inference over QUIC matches single-node greedy tokens.

#![cfg(feature = "p2p-quic")]

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bitos_ai_model::{ModelConfig, TransformerLM};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "bitos-ai-pipeline-cluster-{name}-{}-{nanos}",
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

struct ChildGuard(Option<Child>);

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self(Some(child))
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn write_tiny_model(path: &Path) -> ModelConfig {
    let config = ModelConfig {
        vocab_size: 263,
        d_model: 32,
        n_layers: 4,
        n_heads: 4,
        n_kv_heads: 2,
        ffn_dim: 64,
        max_seq_len: 64,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-5,
        tie_embeddings: true,
    };
    let model = TransformerLM::new(config.clone(), 17).unwrap();
    let mut metadata = BTreeMap::new();
    config.insert_safetensors_metadata(&mut metadata).unwrap();
    model.save_safetensors(path, &metadata).unwrap();
    config
}

fn wait_ready(port: u16, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Some((200, _)) = http_get(port, "/health/ready") {
            return true;
        }
        thread::sleep(Duration::from_millis(50));
    }
    false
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
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .ok()?;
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

fn http_get(port: u16, path: &str) -> Option<(u16, String)> {
    http_request(
        port,
        &format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"),
    )
}

fn http_post(port: u16, path: &str, body: &str) -> Option<(u16, String)> {
    http_request(
        port,
        &format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        ),
    )
}

fn base_command(home: &Path, config: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_bitos-ai"));
    cmd.env("BITOS_AI_HOME", home)
        .env("BITOS_AI_LAN_MDNS", "false")
        .arg("--config")
        .arg(config);
    cmd
}

#[test]
#[allow(clippy::too_many_lines)]
fn two_processes_split_nano_layers_over_quic_and_match_single_node_greedy_output() {
    let dir = temp_dir("run");
    let home = dir.join("home");
    let config = dir.join("config.toml");
    fs::write(&config, "[device]\nbackend = \"cpu\"\n").unwrap();
    let model_path = dir.join("tiny.safetensors");
    write_tiny_model(&model_path);

    let cert_dir = dir.join("certs");
    let keygen = base_command(&home, &config)
        .args([
            "p2p",
            "keygen",
            "--output",
            cert_dir.to_str().unwrap(),
            "--nodes",
            "2",
            "--format",
            "pem",
        ])
        .output()
        .expect("run p2p keygen");
    assert!(
        keygen.status.success(),
        "p2p keygen failed: {}",
        String::from_utf8_lossy(&keygen.stderr)
    );
    let worker_cert = cert_dir.join("node_1_cert.pem");
    let worker_key = cert_dir.join("node_1_key.pem");
    let serve_cert = cert_dir.join("node_2_cert.pem");
    let serve_key = cert_dir.join("node_2_key.pem");
    let ca_cert = cert_dir.join("ca_cert.pem");

    // Start the remote stage worker process (layers 2..4 of the 4-layer model).
    let mut worker = base_command(&home, &config)
        .args([
            "worker",
            "--role",
            "inference",
            "--layers",
            "2..4",
            "--model",
            model_path.to_str().unwrap(),
            "--interval-ms",
            "5",
            "--p2p-quic",
            "--p2p-bind",
            "127.0.0.1:0",
            "--p2p-cert",
            worker_cert.to_str().unwrap(),
            "--p2p-key",
            worker_key.to_str().unwrap(),
            "--p2p-ca",
            ca_cert.to_str().unwrap(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn worker");
    let stdout = worker.stdout.take().expect("worker stdout");
    let (line_tx, line_rx) = mpsc::channel();
    thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line in reader.lines().map_while(Result::ok) {
            if line_tx.send(line).is_err() {
                break;
            }
        }
    });
    let _worker_guard = ChildGuard::new(worker);

    let deadline = Instant::now() + Duration::from_secs(30);
    let mut ticket = None;
    let mut ready = false;
    while Instant::now() < deadline && !ready {
        match line_rx.recv_timeout(Duration::from_millis(200)) {
            Ok(line) => {
                if let Some(rest) = line.strip_prefix("  p2p_quic: enabled (ticket: ") {
                    ticket = rest.strip_suffix(')').map(str::to_owned);
                }
                if line.starts_with("Pipeline stage ready:") {
                    ready = true;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    let ticket = ticket.expect("worker advertised a QUIC ticket");
    assert!(ready, "worker pipeline stage did not become ready");
    assert!(ticket.contains("layers=2-4"), "unexpected ticket: {ticket}");

    // Start the coordinator serve process with the remote pipeline stage and an independent
    // single-node serve process for the greedy-output oracle.
    let cluster_port = free_port();
    let single_port = free_port();
    let cluster_bind = format!("127.0.0.1:{cluster_port}");
    let single_bind = format!("127.0.0.1:{single_port}");

    let cluster_child = base_command(&home, &config)
        .args([
            "serve",
            "--bind",
            &cluster_bind,
            "--model",
            model_path.to_str().unwrap(),
            "--cluster-peers",
            &ticket,
            "--p2p-bind",
            "127.0.0.1:0",
            "--p2p-cert",
            serve_cert.to_str().unwrap(),
            "--p2p-key",
            serve_key.to_str().unwrap(),
            "--p2p-ca",
            ca_cert.to_str().unwrap(),
            "--shutdown-grace-secs",
            "0",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn cluster serve");
    let _cluster_guard = ChildGuard::new(cluster_child);

    let single_child = base_command(&home, &config)
        .args([
            "serve",
            "--bind",
            &single_bind,
            "--model",
            model_path.to_str().unwrap(),
            "--shutdown-grace-secs",
            "0",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn single-node serve");
    let _single_guard = ChildGuard::new(single_child);

    assert!(
        wait_ready(cluster_port, Duration::from_secs(30)),
        "cluster serve not ready"
    );
    assert!(
        wait_ready(single_port, Duration::from_secs(30)),
        "single serve not ready"
    );

    let request = format!(
        r#"{{"model":"{}","prompt":"BitOS pipeline test","max_tokens":12,"temperature":0.0}}"#,
        model_path.display()
    );
    let (cluster_status, cluster_body) =
        http_post(cluster_port, "/v1/completions", &request).expect("cluster completion response");
    let (single_status, single_body) =
        http_post(single_port, "/v1/completions", &request).expect("single completion response");
    assert_eq!(cluster_status, 200, "cluster response: {cluster_body}");
    assert_eq!(single_status, 200, "single response: {single_body}");
    let cluster_json: serde_json::Value = serde_json::from_str(&cluster_body).unwrap();
    let single_json: serde_json::Value = serde_json::from_str(&single_body).unwrap();
    assert_eq!(
        cluster_json["choices"][0]["text"], single_json["choices"][0]["text"],
        "cluster output {cluster_json} differs from single-node output {single_json}"
    );
    assert_eq!(cluster_json["usage"], single_json["usage"]);

    let _ = fs::remove_dir_all(&dir);
}
