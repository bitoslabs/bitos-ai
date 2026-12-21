//! T-13.5: automated multi-process E2E integration tests spawning real `bitos-ai` children.
//!
//! Covers:
//! 1. `serve` + `blossom` + remote `chat` + `marketplace` job lifecycle.
//! 2. `worker` + `p2p keygen/signal/discover` + `doctor`/`ps` verification.
//! 3. Graceful `SIGTERM` drain and `/health/ready` `503 -> 200` readiness transitions.
//!
//! Every child process is wrapped in a `ChildGuard` that kills/reaps on drop so panics
//! cannot leak orphan processes, and all network traffic stays on ephemeral loopback ports.

#![cfg(all(
    feature = "http",
    feature = "nostr",
    feature = "p2p-quic",
    feature = "idle-guard"
))]

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bitos_ai_model::{ModelConfig, TransformerLM};
use bitos_ai_net::nostr::NostrEvent;
use tungstenite::Message;

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "bitos-ai-multi-e2e-{name}-{}-{nanos}",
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

fn write_config(dir: &Path) -> PathBuf {
    let config = dir.join("config.toml");
    // Keep the worker offline/deterministic: no default public relays, and the idle-guard
    // disabled so the bounded loop completes in Active state regardless of host load.
    fs::write(
        &config,
        "[device]\nbackend = \"cpu\"\n[network.nostr]\nrelays = []\n[worker]\nidle_only = false\npause_on_battery = false\nlan_mdns_discovery = false\n",
    )
    .unwrap();
    config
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

/// Build a deterministic CLI command isolated from the host environment.
fn base_command(home: &Path, config: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_bitos-ai"));
    cmd.env("BITOS_AI_HOME", home)
        .env("BITOS_AI_LAN_MDNS", "false");
    for key in [
        "BITOS_AI_API_KEY",
        "BITOS_AI_ADMIN_KEY",
        "BITOS_AI_NOSTR_NSEC",
        "BITOS_AI_ENDPOINT",
        "BITOS_AI_MODEL",
        "BITOS_AI_TOKENIZER",
        "BITOS_AI_MODE",
        "BITOS_AI_NOSTR_RELAYS",
        "BITOS_AI_CORS_ALLOW_ORIGINS",
        "BITOS_AI_HTTP_BIND",
        "BITOS_AI_READY_DELAY_MS",
        "BITOS_AI_SHUTDOWN_GRACE_SECS",
        "BITOS_AI_NIP98_AUTH",
        "BITOS_AI_TLS_CERT",
        "BITOS_AI_TLS_KEY",
        "BITOS_AI_WORKER_ROLE",
        "BITOS_AI_WORKER_MAX_CYCLES",
        "BITOS_AI_BRIDGE_MODE",
        "BITOS_AI_BRIDGE_TRANSPORT",
        "BITOS_AI_BRIDGE_ENDPOINT",
    ] {
        cmd.env_remove(key);
    }
    cmd.arg("--config").arg(config);
    cmd
}

/// Result of a bounded subprocess invocation.
struct CmdResult {
    status: ExitStatus,
    stdout: String,
    stderr: String,
}

impl CmdResult {
    fn success(&self) -> bool {
        self.status.success()
    }
}

/// Run a command with an optional stdin payload and a hard timeout.
///
/// Reader threads drain stdout/stderr concurrently so large output cannot deadlock the pipe.
fn run_command(mut cmd: Command, stdin_bytes: Option<&[u8]>, timeout: Duration) -> CmdResult {
    cmd.stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(if stdin_bytes.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        });
    let mut child = cmd.spawn().expect("spawn bitos-ai child process");
    if let Some(bytes) = stdin_bytes
        && let Some(mut stdin) = child.stdin.take()
    {
        let _ = stdin.write_all(bytes);
        let _ = stdin.flush();
    }
    let stdout_handle = child.stdout.take().map(|mut pipe| {
        thread::spawn(move || {
            let mut raw = Vec::new();
            let _ = pipe.read_to_end(&mut raw);
            String::from_utf8_lossy(&raw).into_owned()
        })
    });
    let stderr_handle = child.stderr.take().map(|mut pipe| {
        thread::spawn(move || {
            let mut raw = Vec::new();
            let _ = pipe.read_to_end(&mut raw);
            String::from_utf8_lossy(&raw).into_owned()
        })
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll child status") {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("child process timed out after {timeout:?}");
        }
        thread::sleep(Duration::from_millis(10));
    };
    let stdout = stdout_handle
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    let stderr = stderr_handle
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    CmdResult {
        status,
        stdout,
        stderr,
    }
}

fn run_cli(home: &Path, config: &Path, args: &[&str], timeout: Duration) -> CmdResult {
    let mut cmd = base_command(home, config);
    cmd.args(args);
    run_command(cmd, None, timeout)
}

fn assert_success(result: &CmdResult, label: &str) {
    assert!(
        result.success(),
        "{label} failed (status {:?})\nstdout:\n{}\nstderr:\n{}",
        result.status,
        result.stdout,
        result.stderr
    );
}

/// Owns a long-running child process, writing its output to log files and reaping it on drop.
struct ChildGuard {
    child: Option<Child>,
    log_path: PathBuf,
}

impl ChildGuard {
    fn spawn(mut cmd: Command, log_path: &Path) -> Self {
        let stderr_path = log_path.with_extension("stderr.log");
        let stdout = File::create(log_path).expect("create child stdout log");
        let stderr = File::create(&stderr_path).expect("create child stderr log");
        cmd.stdin(Stdio::null())
            .stdout(Stdio::from(stdout))
            .stderr(Stdio::from(stderr));
        let child = cmd.spawn().expect("spawn long-running bitos-ai child");
        Self {
            child: Some(child),
            log_path: log_path.to_path_buf(),
        }
    }

    fn pid(&self) -> u32 {
        self.child.as_ref().expect("child alive").id()
    }

    fn logs(&self) -> String {
        let stdout = fs::read_to_string(&self.log_path).unwrap_or_default();
        let stderr =
            fs::read_to_string(self.log_path.with_extension("stderr.log")).unwrap_or_default();
        format!("stdout:\n{stdout}\nstderr:\n{stderr}")
    }

    fn try_exit(&mut self) -> Option<ExitStatus> {
        self.child
            .as_mut()
            .and_then(|child| child.try_wait().expect("poll child"))
    }

    /// Assert the child is still running (used while polling readiness).
    fn assert_running(&mut self, label: &str) {
        if let Some(status) = self.try_exit() {
            panic!("{label} exited early with {status:?}\n{}", self.logs());
        }
    }

    fn wait_exit(&mut self, timeout: Duration) -> ExitStatus {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(status) = self.try_exit() {
                self.child = None;
                return status;
            }
            if Instant::now() >= deadline {
                let _ = self.kill_and_wait();
                panic!("child did not exit within {timeout:?}\n{}", self.logs());
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    /// Send `SIGTERM` (graceful shutdown path) and wait for reaping.
    #[allow(unsafe_code)]
    fn terminate_gracefully(&mut self, timeout: Duration) -> ExitStatus {
        #[cfg(unix)]
        {
            let pid = self.pid();
            // SAFETY: `kill(pid, SIGTERM)` targets our own direct child process and
            // performs no pointer dereference.
            let rc = unsafe { libc::kill(pid as libc::pid_t, libc::SIGTERM) };
            assert_eq!(rc, 0, "failed to send SIGTERM to child pid {pid}");
        }
        #[cfg(not(unix))]
        {
            if let Some(child) = self.child.as_mut() {
                let _ = child.kill();
            }
        }
        self.wait_exit(timeout)
    }

    fn kill_and_wait(&mut self) -> Option<ExitStatus> {
        let mut child = self.child.take()?;
        let _ = child.kill();
        child.wait().ok()
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

struct HttpResponse {
    status: u16,
    headers: String,
    body: Vec<u8>,
}

impl HttpResponse {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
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

fn http_request(port: u16, request: &[u8]) -> Option<HttpResponse> {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).ok()?;
    stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .ok()?;
    stream
        .set_write_timeout(Some(Duration::from_secs(10)))
        .ok()?;
    stream.write_all(request).ok()?;
    stream.flush().ok()?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).ok()?;
    let header_end = raw.windows(4).position(|window| window == b"\r\n\r\n")? + 4;
    let headers = String::from_utf8_lossy(&raw[..header_end]).into_owned();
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
    Some(HttpResponse {
        status,
        headers,
        body,
    })
}

fn http_get(port: u16, path: &str) -> Option<HttpResponse> {
    http_request(
        port,
        format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").as_bytes(),
    )
}

fn http_delete(port: u16, path: &str) -> Option<HttpResponse> {
    http_request(
        port,
        format!("DELETE {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .as_bytes(),
    )
}

fn http_head(port: u16, path: &str) -> Option<HttpResponse> {
    http_request(
        port,
        format!("HEAD {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").as_bytes(),
    )
}

fn http_post_json(port: u16, path: &str, body: &str) -> Option<HttpResponse> {
    http_request(
        port,
        format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .as_bytes(),
    )
}

fn http_put(port: u16, path: &str, content_type: &str, body: &[u8]) -> Option<HttpResponse> {
    let mut request = format!(
        "PUT {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )
    .into_bytes();
    request.extend_from_slice(body);
    http_request(port, &request)
}

fn wait_ready(guard: &mut ChildGuard, port: u16, timeout: Duration) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Some(response) = http_get(port, "/health/ready")
            && response.status == 200
        {
            return Ok(());
        }
        guard.assert_running("serve");
        thread::sleep(Duration::from_millis(25));
    }
    Err(format!(
        "serve on port {port} did not become ready\n{}",
        guard.logs()
    ))
}

fn wait_tcp(guard: &mut ChildGuard, port: u16, timeout: Duration, label: &str) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return;
        }
        guard.assert_running(label);
        thread::sleep(Duration::from_millis(25));
    }
    panic!("{label} did not bind port {port}\n{}", guard.logs());
}

fn spawn_serve(
    home: &Path,
    config: &Path,
    log_path: &Path,
    model: &Path,
    ready_delay_ms: u64,
    shutdown_grace_secs: u64,
) -> (ChildGuard, u16) {
    let port = free_port();
    let bind = format!("127.0.0.1:{port}");
    let mut cmd = base_command(home, config);
    cmd.args([
        "serve",
        "--bind",
        &bind,
        "--model",
        model.to_str().unwrap(),
        "--ready-delay-ms",
        &ready_delay_ms.to_string(),
        "--shutdown-grace-secs",
        &shutdown_grace_secs.to_string(),
    ]);
    (ChildGuard::spawn(cmd, log_path), port)
}

/// Minimal in-process NIP-01 WebSocket relay for offline `p2p signal`/`discover` tests.
struct MockWsRelay {
    addr: SocketAddr,
    events: Arc<Mutex<Vec<NostrEvent>>>,
    stop: Arc<AtomicBool>,
    accept_handle: Option<JoinHandle<()>>,
    conn_handles: Arc<Mutex<Vec<JoinHandle<()>>>>,
}

impl MockWsRelay {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let events = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let conn_handles: Arc<Mutex<Vec<JoinHandle<()>>>> = Arc::new(Mutex::new(Vec::new()));

        let store = Arc::clone(&events);
        let stop_flag = Arc::clone(&stop);
        let handles = Arc::clone(&conn_handles);
        let accept_handle = thread::spawn(move || {
            while !stop_flag.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((stream, _peer)) => {
                        let _ = stream.set_nonblocking(false);
                        let store = Arc::clone(&store);
                        let stop = Arc::clone(&stop_flag);
                        let handle =
                            thread::spawn(move || handle_ws_connection(stream, &store, &stop));
                        if let Ok(mut conns) = handles.lock() {
                            conns.push(handle);
                        }
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            addr,
            events,
            stop,
            accept_handle: Some(accept_handle),
            conn_handles,
        }
    }

    fn url(&self) -> String {
        format!("ws://{}", self.addr)
    }

    fn event_count(&self) -> usize {
        self.events.lock().map_or(0, |store| store.len())
    }
}

impl Drop for MockWsRelay {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.accept_handle.take() {
            let _ = handle.join();
        }
        if let Ok(mut handles) = self.conn_handles.lock() {
            for handle in handles.drain(..) {
                let _ = handle.join();
            }
        }
    }
}

fn handle_ws_connection(
    stream: TcpStream,
    events: &Arc<Mutex<Vec<NostrEvent>>>,
    stop: &Arc<AtomicBool>,
) {
    let Ok(mut ws) = tungstenite::accept(stream) else {
        return;
    };
    let _ = ws
        .get_mut()
        .set_read_timeout(Some(Duration::from_millis(100)));
    let _ = ws.get_mut().set_write_timeout(Some(Duration::from_secs(1)));

    while !stop.load(Ordering::SeqCst) {
        match ws.read() {
            Ok(Message::Text(text)) => handle_client_frame(text.as_str(), &mut ws, events),
            Ok(Message::Close(_)) => {
                let _ = ws.close(None);
                let _ = ws.flush();
                break;
            }
            Ok(Message::Ping(_) | Message::Pong(_) | Message::Binary(_) | Message::Frame(_)) => {}
            Err(tungstenite::Error::Io(err))
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) => {}
            Err(_) => break,
        }
    }
}

fn handle_client_frame(
    text: &str,
    ws: &mut tungstenite::WebSocket<TcpStream>,
    events: &Arc<Mutex<Vec<NostrEvent>>>,
) {
    let Ok(frame) = serde_json::from_str::<serde_json::Value>(text) else {
        return;
    };
    let Some(items) = frame.as_array() else {
        return;
    };
    match items.first().and_then(serde_json::Value::as_str) {
        Some("EVENT") => {
            let Some(event_value) = items.get(1) else {
                return;
            };
            let Ok(event) = serde_json::from_value::<NostrEvent>(event_value.clone()) else {
                return;
            };
            let event_id = event.id.clone();
            if let Ok(mut store) = events.lock() {
                store.push(event);
            }
            let ok_frame = serde_json::json!(["OK", event_id, true, ""]);
            let _ = ws.send(Message::Text(ok_frame.to_string().into()));
        }
        Some("REQ") => {
            let sub_id = items
                .get(1)
                .and_then(serde_json::Value::as_str)
                .unwrap_or("sub")
                .to_owned();
            let filter = items
                .get(2)
                .and_then(|value| {
                    serde_json::from_value::<bitos_ai_net::nostr::NostrFilter>(value.clone()).ok()
                })
                .unwrap_or_default();
            let matched = {
                match events.lock() {
                    Ok(store) => {
                        let mut list: Vec<NostrEvent> = store
                            .iter()
                            .filter(|event| filter.matches(event))
                            .cloned()
                            .collect();
                        if let Some(limit) = filter.limit {
                            list.truncate(limit);
                        }
                        list
                    }
                    Err(_) => Vec::new(),
                }
            };
            for event in matched {
                let frame_value = serde_json::json!(["EVENT", sub_id, event]);
                if ws
                    .send(Message::Text(frame_value.to_string().into()))
                    .is_err()
                {
                    return;
                }
            }
            let eose = serde_json::json!(["EOSE", sub_id]);
            let _ = ws.send(Message::Text(eose.to_string().into()));
        }
        Some(_) | None => {}
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn serve_blossom_remote_chat_and_marketplace_job_lifecycle() {
    let dir = temp_dir("http");
    let home = dir.join("home");
    let config = write_config(&dir);
    let model = dir.join("tiny.safetensors");
    write_tiny_model(&model);
    let model_label = model.display().to_string();

    let (mut serve, serve_port) = spawn_serve(&home, &config, &dir.join("serve.log"), &model, 0, 5);
    wait_ready(&mut serve, serve_port, Duration::from_secs(30)).expect("serve ready");

    // `/health/ready` and `/v1/models` respond with the loaded model.
    let ready = http_get(serve_port, "/health/ready").expect("health/ready");
    assert_eq!(ready.status, 200);
    let models = http_get(serve_port, "/v1/models").expect("models");
    assert_eq!(models.status, 200, "models body: {}", models.text());
    assert!(
        models.text().contains(&model_label),
        "models response missing model: {}",
        models.text()
    );

    // --- Blossom content-addressed blob server ---
    let blossom_port = free_port();
    let blossom_data = dir.join("blossom-data");
    let mut blossom_cmd = base_command(&home, &config);
    blossom_cmd.args([
        "blossom",
        "--bind",
        &format!("127.0.0.1:{blossom_port}"),
        "--data-dir",
        blossom_data.to_str().unwrap(),
    ]);
    let mut blossom = ChildGuard::spawn(blossom_cmd, &dir.join("blossom.log"));
    wait_tcp(
        &mut blossom,
        blossom_port,
        Duration::from_secs(15),
        "blossom",
    );

    let payload = b"bitos-ai blossom multi-process e2e payload";
    let upload =
        http_put(blossom_port, "/upload", "text/plain", payload).expect("blossom upload response");
    assert_eq!(upload.status, 201, "upload body: {}", upload.text());
    let upload_json: serde_json::Value = serde_json::from_str(&upload.text()).expect("upload JSON");
    let sha = upload_json["sha256"].as_str().expect("sha256").to_owned();
    assert_eq!(sha.len(), 64);
    assert_eq!(upload_json["size"], serde_json::json!(payload.len()));

    let fetched = http_get(blossom_port, &format!("/{sha}")).expect("blossom get");
    assert_eq!(fetched.status, 200);
    assert_eq!(fetched.body, payload);
    let head = http_head(blossom_port, &format!("/{sha}")).expect("blossom head");
    assert_eq!(head.status, 200);
    let deleted = http_delete(blossom_port, &format!("/{sha}")).expect("blossom delete");
    assert_eq!(deleted.status, 200, "delete body: {}", deleted.text());
    let missing = http_get(blossom_port, &format!("/{sha}")).expect("blossom missing get");
    assert_eq!(missing.status, 404);
    assert!(
        fetched
            .headers
            .to_ascii_lowercase()
            .contains("content-type"),
        "blossom GET missing content-type header: {}",
        fetched.headers
    );

    // --- Remote chat REPL against the spawned serve process ---
    let mut chat_cmd = base_command(&home, &config);
    chat_cmd.args([
        "chat",
        "--mode",
        "remote",
        "--endpoint",
        &format!("http://127.0.0.1:{serve_port}"),
        "--model",
        &model_label,
        "--max-tokens",
        "8",
    ]);
    let chat = run_command(chat_cmd, Some(b"Hello\n/exit\n"), Duration::from_secs(60));
    assert_success(&chat, "remote chat");
    assert!(
        chat.stdout.contains(&format!(
            "BitOS Intelligence Chat [mode=remote, model={model_label}]"
        )),
        "unexpected chat banner: {}",
        chat.stdout
    );
    assert!(
        chat.stdout.contains("Goodbye."),
        "chat did not exit cleanly: {}",
        chat.stdout
    );
    assert!(
        !chat.stdout.contains("[error]"),
        "remote chat reported an error: {}",
        chat.stdout
    );

    // --- Marketplace worker registration + job lifecycle over HTTP ---
    let worker = serde_json::json!({
        "worker_id": "worker-e2e-http",
        "models": ["bitos-nano-e2e"],
        "quantizations": ["q8"],
        "vram_mb": 8192,
        "ram_mb": 16384,
        "compute_score": 80.0,
        "latency_ms": 200.0,
        "price_msats_per_1k_tokens": 100,
        "payment_rails": ["Lightning"],
        "status": "Available",
        "updated_at_ms": 1000,
        "reliability_bps": 9000,
        "service_types": ["llm-inference"],
        "mode": "paid",
        "pricing": {"amount_msats": 100, "unit": "per_1k_tokens"},
        "hardware_class": "cpu-x86"
    });
    let registered = http_post_json(serve_port, "/v1/marketplace/workers", &worker.to_string())
        .expect("register worker");
    assert_eq!(
        registered.status,
        200,
        "register body: {}",
        registered.text()
    );
    let registered_json: serde_json::Value = serde_json::from_str(&registered.text()).unwrap();
    assert_eq!(registered_json["worker_id"], "worker-e2e-http");

    let deposit = http_post_json(
        serve_port,
        "/v1/marketplace/escrow/deposit",
        &serde_json::json!({
            "owner_id": "requester-e2e",
            "rail": "Lightning",
            "amount_msats": 10000,
            "now_ms": 1000
        })
        .to_string(),
    )
    .expect("deposit");
    assert_eq!(deposit.status, 200, "deposit body: {}", deposit.text());
    let deposit_json: serde_json::Value = serde_json::from_str(&deposit.text()).unwrap();
    assert_eq!(deposit_json["available_msats"], 10000);

    let submit = http_post_json(
        serve_port,
        "/v1/marketplace/jobs",
        &serde_json::json!({
            "job_id": "job-e2e-http",
            "requester_id": "requester-e2e",
            "requirements": {
                "model": "bitos-nano-e2e",
                "quantization": "q8",
                "min_vram_mb": 4096,
                "max_latency_ms": 1000,
                "max_price_msats_per_1k_tokens": 200,
                "min_compute_score": 20.0
            },
            "tokens": {"input_tokens": 1000, "max_output_tokens": 1000},
            "max_budget_msats": 1000,
            "payment_rail": "Lightning",
            "max_wait_ms": 5000,
            "created_at_ms": 500,
            "now_ms": 500
        })
        .to_string(),
    )
    .expect("submit job");
    assert_eq!(submit.status, 200, "submit body: {}", submit.text());
    let receipt: serde_json::Value = serde_json::from_str(&submit.text()).unwrap();
    assert_eq!(receipt["assignment"]["job_id"], "job-e2e-http");
    assert_eq!(
        receipt["assignment"]["worker_id"], "worker-e2e-http",
        "receipt: {receipt}"
    );
    assert_eq!(receipt["escrow"]["state"], "Held");

    let active = http_get(serve_port, "/v1/marketplace/jobs").expect("list jobs");
    assert_eq!(active.status, 200);
    let active_json: serde_json::Value = serde_json::from_str(&active.text()).unwrap();
    let active_ids: Vec<&str> = active_json["active"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|entry| entry["job_id"].as_str())
        .collect();
    assert_eq!(active_ids, vec!["job-e2e-http"]);

    let complete = http_post_json(
        serve_port,
        "/v1/marketplace/jobs/job-e2e-http/complete",
        &serde_json::json!({
            "actual_cost_msats": 120,
            "actual_latency_ms": 150.0,
            "settlement_ref": "zap-receipt-e2e",
            "now_ms": 1500
        })
        .to_string(),
    )
    .expect("complete job");
    assert_eq!(complete.status, 200, "complete body: {}", complete.text());
    let settlement: serde_json::Value = serde_json::from_str(&complete.text()).unwrap();
    assert_eq!(settlement["job_id"], "job-e2e-http");
    assert_eq!(settlement["worker_id"], "worker-e2e-http");
    assert_eq!(settlement["settled_msats"], 120);

    let after = http_get(serve_port, "/v1/marketplace/jobs").expect("list jobs after");
    assert_eq!(after.status, 200);
    let after_json: serde_json::Value = serde_json::from_str(&after.text()).unwrap();
    assert!(
        after_json["active"].as_array().unwrap().is_empty(),
        "active jobs after completion: {}",
        after.text()
    );
    assert_eq!(after_json["settlements"].as_array().unwrap().len(), 1);

    // Clean shutdown of both long-running services.
    let serve_status = serve.terminate_gracefully(Duration::from_secs(15));
    #[cfg(unix)]
    assert!(
        serve_status.success(),
        "serve exited with {serve_status:?}\n{}",
        serve.logs()
    );
    #[cfg(not(unix))]
    let _ = serve_status;
    let _ = blossom.kill_and_wait();

    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[allow(clippy::too_many_lines)]
fn worker_p2p_keygen_signal_and_doctor_ps_verification() {
    let dir = temp_dir("ops");
    let home = dir.join("home");
    let config = write_config(&dir);
    let model = dir.join("tiny.safetensors");
    write_tiny_model(&model);

    // --- p2p keygen ---
    let cert_dir = dir.join("certs");
    let keygen = run_cli(
        &home,
        &config,
        &[
            "p2p",
            "keygen",
            "--output",
            cert_dir.to_str().unwrap(),
            "--nodes",
            "1",
            "--format",
            "pem",
            "--json",
        ],
        Duration::from_secs(30),
    );
    assert_success(&keygen, "p2p keygen");
    let keygen_json: serde_json::Value = serde_json::from_str(&keygen.stdout).expect("keygen JSON");
    assert_eq!(keygen_json["node_count"], 1);
    let node_cert = keygen_json["nodes"][0]["cert"].as_str().unwrap();
    let node_key = keygen_json["nodes"][0]["key"].as_str().unwrap();
    assert!(Path::new(node_cert).is_file(), "missing {node_cert}");
    assert!(Path::new(node_key).is_file(), "missing {node_key}");
    assert!(Path::new(keygen_json["ca_cert"].as_str().unwrap()).is_file());

    // --- p2p signal / discover against an in-process mock Nostr relay ---
    let relay = MockWsRelay::start();
    let relay_url = relay.url();
    let signal = run_cli(
        &home,
        &config,
        &[
            "p2p",
            "signal",
            "--relays",
            &relay_url,
            "--node-id",
            "node-alpha",
            "--direct-addr",
            "127.0.0.1:9001",
            "--json",
        ],
        Duration::from_secs(30),
    );
    assert_success(&signal, "p2p signal");
    let signal_json: serde_json::Value = serde_json::from_str(&signal.stdout).expect("signal JSON");
    assert_eq!(signal_json["node_id"], "node-alpha");
    assert_eq!(signal_json["direct_addr"], "127.0.0.1:9001");
    let event_id = signal_json["event_id"].as_str().unwrap().to_owned();
    assert_eq!(event_id.len(), 64);
    assert_eq!(
        relay.event_count(),
        1,
        "signal event was not stored by relay"
    );
    let publisher = signal_json["publisher_pubkey"].as_str().unwrap();
    assert_eq!(publisher.len(), 64);
    assert!(
        !signal.stdout.contains("nsec1"),
        "signal output leaked a private key: {}",
        signal.stdout
    );

    let discover = run_cli(
        &home,
        &config,
        &["p2p", "discover", "--relays", &relay_url, "--json"],
        Duration::from_secs(30),
    );
    assert_success(&discover, "p2p discover");
    let discover_json: serde_json::Value =
        serde_json::from_str(&discover.stdout).expect("discover JSON");
    let discovered = discover_json.as_array().expect("discover array");
    assert_eq!(discovered.len(), 1, "discover: {discover_json}");
    assert_eq!(discovered[0]["node_id"], "node-alpha");
    assert_eq!(discovered[0]["direct_addr"], "127.0.0.1:9001");
    assert_eq!(discovered[0]["event_id"], event_id);

    // --- worker bounded loop (offline: LAN mDNS disabled, no relays) ---
    let worker = run_cli(
        &home,
        &config,
        &[
            "worker",
            "--role",
            "auto",
            "--max-cpu",
            "100",
            "--max-ram",
            "65536",
            "--max-temp",
            "120",
            "--interval-ms",
            "0",
            "--max-cycles",
            "2",
        ],
        Duration::from_secs(60),
    );
    assert_success(&worker, "worker");
    assert!(
        worker.stdout.contains("BitOS Intelligence Worker"),
        "unexpected worker banner: {}",
        worker.stdout
    );
    assert!(worker.stdout.contains("  role: auto"), "{}", worker.stdout);
    assert!(
        worker.stdout.contains("Worker loop finished: cycles=2,"),
        "worker did not complete bounded cycles: {}",
        worker.stdout
    );
    assert!(
        worker.stdout.contains("Worker cycle 1: state=Active"),
        "worker did not evaluate active state: {}",
        worker.stdout
    );

    // --- serve process registered for doctor/ps verification ---
    let (mut serve, serve_port) = spawn_serve(&home, &config, &dir.join("serve.log"), &model, 0, 5);
    wait_ready(&mut serve, serve_port, Duration::from_secs(30)).expect("serve ready");
    let serve_pid = serve.pid();

    let ps_running = run_cli(&home, &config, &["ps", "--json"], Duration::from_secs(30));
    assert_success(&ps_running, "ps --json");
    let ps_json: serde_json::Value = serde_json::from_str(&ps_running.stdout).expect("ps JSON");
    let running: Vec<&serde_json::Value> = ps_json.as_array().unwrap().iter().collect();
    assert!(
        running.iter().any(|entry| entry["pid"] == serve_pid),
        "ps --json missing serve pid {serve_pid}: {ps_json}"
    );
    let record = running
        .iter()
        .find(|entry| entry["pid"] == serve_pid)
        .unwrap();
    assert_eq!(record["port"], serve_port);
    assert_eq!(record["bind"], format!("127.0.0.1:{serve_port}"));

    let doctor_running = run_cli(
        &home,
        &config,
        &["doctor", "--json"],
        Duration::from_secs(60),
    );
    assert_success(&doctor_running, "doctor --json (serve running)");
    let doctor_json: serde_json::Value =
        serde_json::from_str(&doctor_running.stdout).expect("doctor JSON");
    assert_eq!(doctor_json["ok"], true, "doctor: {doctor_json}");
    let checks = doctor_json["checks"].as_array().expect("checks array");
    let runtime_check = checks
        .iter()
        .find(|check| check["name"] == "runtime_state")
        .expect("runtime_state check");
    assert_eq!(runtime_check["status"], "pass", "{runtime_check}");
    assert!(
        runtime_check["message"]
            .as_str()
            .unwrap()
            .contains("1 running server process"),
        "unexpected runtime_state message: {runtime_check}"
    );

    // Graceful SIGTERM removes the runtime state file and process from `ps`.
    let status = serve.terminate_gracefully(Duration::from_secs(15));
    #[cfg(unix)]
    assert!(
        status.success(),
        "serve exited with {status:?}\n{}",
        serve.logs()
    );
    #[cfg(not(unix))]
    let _ = status;

    let ps_stopped = run_cli(&home, &config, &["ps", "--json"], Duration::from_secs(30));
    assert_success(&ps_stopped, "ps --json after shutdown");
    let ps_json: serde_json::Value =
        serde_json::from_str(&ps_stopped.stdout).expect("ps JSON after shutdown");
    let remaining = ps_json.as_array().unwrap();
    assert!(
        !remaining.iter().any(|entry| entry["pid"] == serve_pid),
        "stopped serve pid still listed: {ps_json}"
    );

    let doctor_stopped = run_cli(
        &home,
        &config,
        &["doctor", "--json"],
        Duration::from_secs(60),
    );
    assert_success(&doctor_stopped, "doctor --json after shutdown");
    let doctor_stopped_json: serde_json::Value =
        serde_json::from_str(&doctor_stopped.stdout).expect("doctor JSON after shutdown");
    assert_eq!(doctor_stopped_json["ok"], true);
    let runtime_check = doctor_stopped_json["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|check| check["name"] == "runtime_state")
        .expect("runtime_state check");
    assert!(
        runtime_check["message"]
            .as_str()
            .unwrap()
            .contains("0 running server process"),
        "unexpected runtime_state message after shutdown: {runtime_check}"
    );

    drop(relay);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn graceful_sigterm_drain_and_readiness_transitions() {
    let dir = temp_dir("graceful");
    let home = dir.join("home");
    let config = write_config(&dir);
    let model = dir.join("tiny.safetensors");
    write_tiny_model(&model);

    // Give the server a deterministic warm-up window so readiness starts as `loading` (503)
    // and flips to `ready` (200) once the delay elapses.
    let (mut serve, port) = spawn_serve(&home, &config, &dir.join("serve.log"), &model, 2_000, 5);

    // Wait for the port to accept connections; the first response must still be 503 loading.
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut saw_loading = false;
    let mut loading_body = String::new();
    let mut ready_response = None;
    while Instant::now() < deadline {
        serve.assert_running("serve");
        if let Some(response) = http_get(port, "/health/ready") {
            if response.status == 503 {
                saw_loading = true;
                loading_body = response.text();
            } else if response.status == 200 {
                ready_response = Some(response);
                break;
            } else {
                panic!("unexpected /health/ready status {}", response.status);
            }
        }
        thread::sleep(Duration::from_millis(20));
    }
    assert!(
        saw_loading,
        "/health/ready never reported 503 loading before becoming ready\n{}",
        serve.logs()
    );
    assert!(
        loading_body.contains("loading"),
        "unexpected 503 payload: {loading_body}"
    );
    let ready = ready_response.expect("serve never reported /health/ready 200");
    assert!(
        ready.text().contains("ready"),
        "unexpected 200 payload: {}",
        ready.text()
    );
    let live = http_get(port, "/health/live").expect("health/live");
    assert_eq!(live.status, 200);
    let health = http_get(port, "/health").expect("health");
    assert_eq!(health.status, 200);

    // A normal request succeeds before SIGTERM.
    let completion = http_post_json(
        port,
        "/v1/completions",
        &serde_json::json!({
            "model": model.display().to_string(),
            "prompt": "signal",
            "max_tokens": 4,
            "temperature": 0.0
        })
        .to_string(),
    )
    .expect("completion before SIGTERM");
    assert_eq!(
        completion.status,
        200,
        "completion body: {}",
        completion.text()
    );

    let serve_pid = serve.pid();
    let status = serve.terminate_gracefully(Duration::from_secs(15));
    #[cfg(unix)]
    assert!(
        status.success(),
        "serve did not drain gracefully on SIGTERM: {status:?}\n{}",
        serve.logs()
    );
    #[cfg(not(unix))]
    let _ = status;

    // After exit the listener is closed and no runtime state remains.
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline && TcpStream::connect(("127.0.0.1", port)).is_ok() {
        thread::sleep(Duration::from_millis(20));
    }
    assert!(
        TcpStream::connect(("127.0.0.1", port)).is_err(),
        "serve port {port} still accepting connections after SIGTERM"
    );
    let ps = run_cli(&home, &config, &["ps", "--json"], Duration::from_secs(30));
    assert_success(&ps, "ps --json");
    let ps_json: serde_json::Value = serde_json::from_str(&ps.stdout).unwrap();
    assert!(
        !ps_json
            .as_array()
            .unwrap()
            .iter()
            .any(|entry| entry["pid"] == serve_pid),
        "runtime state for {serve_pid} survived graceful shutdown: {ps_json}"
    );

    let _ = fs::remove_dir_all(&dir);
}
