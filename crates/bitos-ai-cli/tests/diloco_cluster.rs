//! T-13.4: real two-process DiLoCo training over QUIC on disjoint shards converges with
//! deterministic checkpoints, and `worker --role trainer` shares the same exchange path.

#![cfg(feature = "p2p-quic")]

use std::fs::{self, File};
use std::net::UdpSocket;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "bitos-ai-diloco-cluster-{name}-{}-{nanos}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn spawn_with_log(mut cmd: Command, path: &Path) -> Child {
    let stdout = File::create(path).expect("create stdout log");
    let stderr = File::create(path.with_extension("err")).expect("create stderr log");
    cmd.stdout(Stdio::from(stdout))
        .stderr(Stdio::from(stderr))
        .spawn()
        .expect("spawn bitos-ai child process")
}

fn wait_pair(first: &mut Child, second: &mut Child, timeout: Duration) -> (ExitStatus, ExitStatus) {
    let deadline = Instant::now() + timeout;
    loop {
        let a = first.try_wait().expect("poll first child");
        let b = second.try_wait().expect("poll second child");
        if let (Some(a), Some(b)) = (a, b) {
            return (a, b);
        }
        if Instant::now() >= deadline {
            let _ = first.kill();
            let _ = second.kill();
            let _ = first.wait();
            let _ = second.wait();
            panic!("timed out waiting for distributed training processes");
        }
        thread::sleep(Duration::from_millis(50));
    }
}

fn allocate_udp_ports() -> (u16, u16) {
    let first = UdpSocket::bind("127.0.0.1:0").expect("bind first ephemeral UDP port");
    let second = UdpSocket::bind("127.0.0.1:0").expect("bind second ephemeral UDP port");
    let a = first.local_addr().expect("addr").port();
    let b = second.local_addr().expect("addr").port();
    drop(first);
    drop(second);
    (a, b)
}

fn base_command(home: &Path, config: &Path, cwd: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_bitos-ai"));
    cmd.env("BITOS_AI_HOME", home)
        .env("BITOS_AI_LAN_MDNS", "false")
        .current_dir(cwd)
        .arg("--config")
        .arg(config);
    cmd
}

fn setup(name: &str) -> (PathBuf, PathBuf, PathBuf, PathBuf) {
    let dir = temp_dir(name);
    let home = dir.join("home");
    let config = dir.join("config.toml");
    fs::write(&config, "[device]\nbackend = \"cpu\"\n").unwrap();
    let cert_dir = dir.join("certs");
    let keygen = base_command(&home, &config, &dir)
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
    (dir, home, config, cert_dir)
}

fn read_logs(base: &Path) -> (String, String) {
    let stdout = fs::read_to_string(base).unwrap_or_default();
    let stderr = fs::read_to_string(base.with_extension("err")).unwrap_or_default();
    (stdout, stderr)
}

fn parse_metric(output: &str, marker: &str) -> Option<f32> {
    let start = output.find(marker)? + marker.len();
    let rest = &output[start..];
    let end = rest.find([',', ' ', '\n']).unwrap_or(rest.len());
    rest[..end].parse::<f32>().ok()
}

#[test]
#[allow(clippy::too_many_lines)]
fn two_processes_train_nano_on_disjoint_shards_and_save_identical_checkpoints() {
    let (dir, home, config, cert_dir) = setup("train");
    let (port_a, port_b) = allocate_udp_ports();
    let ticket_a = format!("bitos-p2p://trainer-a?direct=127.0.0.1:{port_a}&relay=");
    let ticket_b = format!("bitos-p2p://trainer-b?direct=127.0.0.1:{port_b}&relay=");
    let out_a = dir.join("trainer-a.safetensors");
    let out_b = dir.join("trainer-b.safetensors");

    let common =
        |node: &str, port: u16, cert: &str, key: &str, shard: &str, peer: &str, out: &Path| {
            let mut cmd = base_command(&home, &config, &dir);
            cmd.args([
                "train",
                "--stage",
                "pretrain",
                "--preset",
                "nano",
                "--distributed",
                "diloco",
                "--node-id",
                node,
                "--peers",
                peer,
                "--sync-every",
                "2",
                "--max-steps",
                "4",
                "--diloco-codec",
                "f32",
                "--shard-index",
                shard,
                "--num-shards",
                "2",
                "--p2p-bind",
                &format!("127.0.0.1:{port}"),
                "--p2p-cert",
                cert_dir.join(cert).to_str().unwrap(),
                "--p2p-key",
                cert_dir.join(key).to_str().unwrap(),
                "--p2p-ca",
                cert_dir.join("ca_cert.pem").to_str().unwrap(),
                "--batch-size",
                "1",
                "--grad-accum-steps",
                "1",
                "--output",
                out.to_str().unwrap(),
            ]);
            cmd
        };
    let log_a = dir.join("trainer-a.log");
    let log_b = dir.join("trainer-b.log");
    let cmd_a = common(
        "trainer-a",
        port_a,
        "node_1_cert.pem",
        "node_1_key.pem",
        "0",
        &ticket_b,
        &out_a,
    );
    let cmd_b = common(
        "trainer-b",
        port_b,
        "node_2_cert.pem",
        "node_2_key.pem",
        "1",
        &ticket_a,
        &out_b,
    );

    let mut child_a = spawn_with_log(cmd_a, &log_a);
    let mut child_b = spawn_with_log(cmd_b, &log_b);
    let (status_a, status_b) = wait_pair(&mut child_a, &mut child_b, Duration::from_secs(180));
    let (stdout_a, stderr_a) = read_logs(&log_a);
    let (stdout_b, stderr_b) = read_logs(&log_b);
    assert!(
        status_a.success(),
        "trainer-a failed:\n{stdout_a}\n{stderr_a}"
    );
    assert!(
        status_b.success(),
        "trainer-b failed:\n{stdout_b}\n{stderr_b}"
    );

    for (label, stdout, local_id, peer, shard) in [
        ("a", &stdout_a, "trainer-a", "trainer-b", "0/2"),
        ("b", &stdout_b, "trainer-b", "trainer-a", "1/2"),
    ] {
        assert!(
            stdout.contains(&format!(
                "DiLoCo distributed: node_id={local_id}, peers=[\"{peer}\"], shard={shard}"
            )),
            "missing distributed banner for {label}: {stdout}"
        );
        assert!(
            stdout.contains("DiLoCo round 0:") && stdout.contains("workers=2"),
            "missing round 0 aggregation for {label}: {stdout}"
        );
        assert!(
            stdout.contains("DiLoCo round 1:") && stdout.contains("workers=2"),
            "missing round 1 aggregation for {label}: {stdout}"
        );
        assert!(
            stdout.contains("DiLoCo distributed complete: rounds=2, local_steps_per_round=2"),
            "missing completion summary for {label}: {stdout}"
        );
    }
    let first_loss = parse_metric(&stdout_a, "first_loss=").expect("first_loss metric");
    let last_loss = parse_metric(&stdout_a, "last_loss=").expect("last_loss metric");
    assert!(
        last_loss.is_finite() && first_loss.is_finite() && last_loss < first_loss,
        "expected converging loss: first={first_loss}, last={last_loss}\n{stdout_a}"
    );
    let bytes_a = fs::read(&out_a).expect("read trainer-a checkpoint");
    let bytes_b = fs::read(&out_b).expect("read trainer-b checkpoint");
    assert!(!bytes_a.is_empty(), "checkpoint must not be empty");
    assert_eq!(
        bytes_a, bytes_b,
        "both workers must converge to the same deterministic global checkpoint"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn two_worker_trainer_role_processes_exchange_pseudo_gradients() {
    let (dir, home, config, cert_dir) = setup("worker");
    let (port_a, port_b) = allocate_udp_ports();
    let ticket_a = format!("bitos-p2p://trainer-a?direct=127.0.0.1:{port_a}&relay=");
    let ticket_b = format!("bitos-p2p://trainer-b?direct=127.0.0.1:{port_b}&relay=");
    let out_a = dir.join("worker-a.safetensors");
    let out_b = dir.join("worker-b.safetensors");

    let worker_cmd =
        |node: &str, port: u16, cert: &str, key: &str, shard: &str, peer: &str, out: &Path| {
            let mut cmd = base_command(&home, &config, &dir);
            cmd.args([
                "worker",
                "--role",
                "trainer",
                "--node-id",
                node,
                "--peers",
                peer,
                "--sync-every",
                "2",
                "--train-rounds",
                "1",
                "--shard-index",
                shard,
                "--num-shards",
                "2",
                "--p2p-quic",
                "--p2p-bind",
                &format!("127.0.0.1:{port}"),
                "--p2p-cert",
                cert_dir.join(cert).to_str().unwrap(),
                "--p2p-key",
                cert_dir.join(key).to_str().unwrap(),
                "--p2p-ca",
                cert_dir.join("ca_cert.pem").to_str().unwrap(),
                "--train-output",
                out.to_str().unwrap(),
            ]);
            cmd
        };
    let log_a = dir.join("worker-a.log");
    let log_b = dir.join("worker-b.log");
    let cmd_a = worker_cmd(
        "trainer-a",
        port_a,
        "node_1_cert.pem",
        "node_1_key.pem",
        "0",
        &ticket_b,
        &out_a,
    );
    let cmd_b = worker_cmd(
        "trainer-b",
        port_b,
        "node_2_cert.pem",
        "node_2_key.pem",
        "1",
        &ticket_a,
        &out_b,
    );

    let mut child_a = spawn_with_log(cmd_a, &log_a);
    let mut child_b = spawn_with_log(cmd_b, &log_b);
    let (status_a, status_b) = wait_pair(&mut child_a, &mut child_b, Duration::from_secs(180));
    let (stdout_a, stderr_a) = read_logs(&log_a);
    let (stdout_b, stderr_b) = read_logs(&log_b);
    assert!(
        status_a.success(),
        "worker-a failed:\n{stdout_a}\n{stderr_a}"
    );
    assert!(
        status_b.success(),
        "worker-b failed:\n{stdout_b}\n{stderr_b}"
    );
    for (label, stdout, shard) in [("a", &stdout_a, "0/2"), ("b", &stdout_b, "1/2")] {
        assert!(
            stdout.contains("Trainer worker DiLoCo:") && stdout.contains(shard),
            "missing trainer banner for {label}: {stdout}"
        );
        assert!(
            stdout.contains("workers=2") && stdout.contains("Trainer worker DiLoCo complete:"),
            "missing aggregation summary for {label}: {stdout}"
        );
    }
    assert!(out_a.exists(), "worker-a checkpoint missing");
    assert!(out_b.exists(), "worker-b checkpoint missing");

    let _ = fs::remove_dir_all(&dir);
}
