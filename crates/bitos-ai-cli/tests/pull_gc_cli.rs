//! End-to-end CLI tests for resumable `model pull`, `model verify --all`, and GC
//! (EPIC-12 / T-12.8).

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bitos_ai_net::nostr::sha256_hex;

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "bitos-ai-pull-gc-{name}-{}-{nanos}",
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

fn write_config(dir: &Path) -> PathBuf {
    let config = dir.join("config.toml");
    fs::write(
        &config,
        "[device]\nbackend = \"cpu\"\n[model]\npreset = \"nano\"\n",
    )
    .unwrap();
    config
}

type RequestLog = Arc<Mutex<Vec<(String, Option<String>)>>>;

struct TestServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    requests: RequestLog,
}

impl TestServer {
    fn start<F>(handler: F) -> Self
    where
        F: Fn(usize, &str, Option<&str>) -> Vec<u8> + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind test server");
        listener
            .set_nonblocking(true)
            .expect("nonblocking listener");
        let addr = listener.local_addr().expect("local addr");
        let stop = Arc::new(AtomicBool::new(false));
        let requests = Arc::new(Mutex::new(Vec::new()));
        let handler = Arc::new(handler);
        let thread_stop = Arc::clone(&stop);
        let thread_requests = Arc::clone(&requests);
        let handle = std::thread::spawn(move || {
            let mut index = 0usize;
            while !thread_stop.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                        handle_connection(stream, index, handler.as_ref(), &thread_requests);
                        index += 1;
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            addr,
            stop,
            handle: Some(handle),
            requests,
        }
    }

    fn url(&self, path: &str) -> String {
        format!("http://{}{path}", self.addr)
    }

    fn requests(&self) -> Vec<(String, Option<String>)> {
        self.requests.lock().unwrap().clone()
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn handle_connection<F>(mut stream: TcpStream, index: usize, handler: &F, requests: &RequestLog)
where
    F: Fn(usize, &str, Option<&str>) -> Vec<u8>,
{
    let Ok(clone) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(clone);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
        return;
    }
    let path = request_line
        .split_whitespace()
        .nth(1)
        .unwrap_or("")
        .to_owned();
    let mut range = None;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((name, value)) = line.split_once(':')
            && name.trim().eq_ignore_ascii_case("range")
        {
            range = Some(value.trim().to_owned());
        }
    }
    if let Ok(mut log) = requests.lock() {
        log.push((path.clone(), range.clone()));
    }
    let response = handler(index, &path, range.as_deref());
    let _ = stream.write_all(&response);
    let _ = stream.flush();
    let _ = stream.shutdown(Shutdown::Both);
}

fn parse_offset(range: Option<&str>) -> u64 {
    range
        .and_then(|value| value.strip_prefix("bytes="))
        .and_then(|value| value.split('-').next())
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(0)
}

fn render_response(status: &str, headers: &[(&str, String)], body: &[u8]) -> Vec<u8> {
    use std::fmt::Write as _;
    let mut head = format!("HTTP/1.1 {status}\r\n");
    for (name, value) in headers {
        let _ = write!(head, "{name}: {value}\r\n");
    }
    head.push_str("Connection: close\r\n\r\n");
    let mut bytes = head.into_bytes();
    bytes.extend_from_slice(body);
    bytes
}

#[test]
fn model_pull_resumes_interrupted_range_download_and_verifies() {
    let dir = temp_dir("resume");
    let home = dir.join("home");
    let config = write_config(&dir);
    let payload: Vec<u8> = (0..2048u32).map(|i| (i % 251) as u8).collect();
    let expected_sha = sha256_hex(&payload);
    let server_payload = Arc::new(payload.clone());
    let cut = payload.len() / 2;
    let server = TestServer::start(move |index, _path, range| {
        let total = server_payload.len();
        let offset = usize::try_from(parse_offset(range)).unwrap_or(total);
        if offset >= total {
            return render_response("416 Range Not Satisfiable", &[], b"");
        }
        let body = &server_payload[offset..];
        if index == 0 && offset == 0 {
            // Simulate an interrupted transfer: advertise the full length but cut the body.
            let mut head =
                format!("HTTP/1.1 200 OK\r\nContent-Length: {total}\r\nConnection: close\r\n\r\n")
                    .into_bytes();
            head.extend_from_slice(&body[..cut]);
            return head;
        }
        let headers = vec![
            ("Content-Length", body.len().to_string()),
            (
                "Content-Range",
                format!("bytes {offset}-{}/{total}", total - 1),
            ),
        ];
        render_response("206 Partial Content", &headers, body)
    });

    let url = server.url("/weights.safetensors");
    let (ok, stdout, stderr) = run(
        &home,
        &config,
        &[
            "model",
            "pull",
            &url,
            "--sha256",
            &expected_sha,
            "--id",
            "resume-model",
            "--json",
        ],
    );
    assert!(ok, "pull failed: {stderr}");
    let entry: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(entry["id"], "resume-model");
    assert_eq!(entry["sha256"], expected_sha);
    assert_eq!(entry["source"], "url");

    let requests = server.requests();
    assert_eq!(requests.len(), 2, "requests: {requests:?}");
    assert_eq!(requests[0].1, None);
    let expected_range = format!("bytes={cut}-");
    assert_eq!(requests[1].1.as_deref(), Some(expected_range.as_str()));
    assert_eq!(requests[0].0, "/weights.safetensors");

    let weights = home.join("models/resume-model/weights.safetensors");
    assert_eq!(fs::read(&weights).unwrap(), payload);
    assert!(
        !home
            .join("models/resume-model/.weights.safetensors.part")
            .exists()
    );

    let (ok, stdout, stderr) = run(&home, &config, &["model", "verify", "--all", "--json"]);
    assert!(ok, "verify failed: {stderr}");
    let verified: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(verified[0]["ok"], true);

    let (ok, stdout, stderr) = run(&home, &config, &["model", "list", "--json"]);
    assert!(ok, "list failed: {stderr}");
    let list: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(list.as_array().unwrap().len(), 1);
    assert_eq!(list[0]["id"], "resume-model");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn model_pull_corrupted_blob_fails_closed() {
    let dir = temp_dir("corrupt");
    let home = dir.join("home");
    let config = write_config(&dir);
    let expected_sha = sha256_hex(b"expected-payload");
    let server = TestServer::start(move |_index, _path, _range| {
        render_response(
            "200 OK",
            &[("Content-Length", "15".to_owned())],
            b"corrupt-payload",
        )
    });

    let url = server.url("/weights.safetensors");
    let (ok, _stdout, stderr) = run(
        &home,
        &config,
        &[
            "model",
            "pull",
            &url,
            "--sha256",
            &expected_sha,
            "--id",
            "bad-model",
        ],
    );
    assert!(!ok, "corrupted download must fail");
    assert!(stderr.contains("integrity mismatch"), "{stderr}");
    assert!(!home.join("models/bad-model").exists());
    assert_eq!(server.requests().len(), 1);

    let (ok, stdout, _stderr) = run(&home, &config, &["model", "list", "--json"]);
    assert!(ok);
    assert_eq!(stdout.trim(), "[]");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn model_gc_reports_usage_and_removes_only_unreferenced_files() {
    let dir = temp_dir("gc");
    let home = dir.join("home");
    let config = write_config(&dir);

    let weights = dir.join("tiny.safetensors");
    fs::write(&weights, b"tiny-weights-payload").unwrap();
    let (ok, _stdout, stderr) = run(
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
        ],
    );
    assert!(ok, "import failed: {stderr}");

    let stray = home.join("models/stray.bin");
    let stray_tok = home.join("tokenizers/stray.json");
    fs::write(&stray, b"garbage").unwrap();
    fs::write(&stray_tok, b"{}").unwrap();

    let (ok, stdout, stderr) = run(&home, &config, &["model", "gc", "--dry-run", "--json"]);
    assert!(ok, "gc dry-run failed: {stderr}");
    let report: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(report["dry_run"], true);
    assert!(report["usage"]["total_bytes"].as_u64().unwrap() > 0);
    let unreferenced: Vec<String> = report["unreferenced"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_str().unwrap().to_owned())
        .collect();
    assert!(unreferenced.iter().any(|path| path.ends_with("stray.bin")));
    assert!(unreferenced.iter().any(|path| path.ends_with("stray.json")));
    assert_eq!(report["removed"].as_array().unwrap().len(), 0);
    assert!(stray.is_file());
    assert!(stray_tok.is_file());

    let (ok, stdout, stderr) = run(&home, &config, &["model", "gc", "--json"]);
    assert!(ok, "gc failed: {stderr}");
    let report: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    let removed: Vec<String> = report["removed"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_str().unwrap().to_owned())
        .collect();
    assert!(removed.iter().any(|path| path.ends_with("stray.bin")));
    assert!(removed.iter().any(|path| path.ends_with("stray.json")));
    assert!(report["reclaimed_bytes"].as_u64().unwrap() >= 7);
    assert!(!stray.exists());
    assert!(!stray_tok.exists());
    assert!(home.join("models/registry.json").is_file());
    assert!(
        home.join("models/tiny/tiny.safetensors").is_file(),
        "referenced weights must survive GC"
    );

    let (ok, stdout, stderr) = run(&home, &config, &["model", "list", "--json"]);
    assert!(ok, "list failed: {stderr}");
    let list: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(list.as_array().unwrap().len(), 1);
    assert_eq!(list[0]["id"], "tiny");

    let (ok, stdout, stderr) = run(&home, &config, &["model", "verify", "--all"]);
    assert!(ok, "verify failed: {stderr}");
    assert!(stdout.contains("PASS"), "{stdout}");

    let (ok, stdout, stderr) = run(&home, &config, &["model", "gc"]);
    assert!(ok, "gc text failed: {stderr}");
    assert!(stdout.contains("Store disk usage"), "{stdout}");

    let _ = fs::remove_dir_all(&dir);
}
