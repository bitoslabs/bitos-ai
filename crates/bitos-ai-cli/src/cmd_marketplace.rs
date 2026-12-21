//! `bitos-ai marketplace` HTTP client commands (T-11.2, T-11.4).
//!
//! Thin CLI adapter over the Rust SDK's `ServerClient::marketplace_*` methods.
//! Request composition, validation, and scheduling stay in `bitos-ai-api`; this
//! module only parses flags/files, forwards requests, and formats summaries.

use std::io::{self, Write};
use std::path::Path;

use anyhow::{Context, Result, bail};
use std::collections::BTreeMap;

use bitos_ai_sdk::{
    EscrowEntry, EscrowState, JobAssignment, MarketplaceDeposit, MarketplaceJobReceipt,
    MarketplaceJobRequest, MarketplaceJobs, MarketplaceTick, PaymentRail, ServerClient,
    SettlementRecord, SplitParticipant, SplitSettlement, WorkerProfile,
};
use serde::de::DeserializeOwned;

use crate::cli::{
    MarketplaceAction, MarketplaceArgs, MarketplaceCancelArgs, MarketplaceCompleteArgs,
    MarketplaceDepositArgs, MarketplaceFailArgs, MarketplaceJobsAction, MarketplaceSplitSettleArgs,
    MarketplaceTickArgs, MarketplaceWorkersAction,
};

/// Build a marketplace HTTP client, trimming the endpoint and optional API key.
fn build_client(endpoint: &str, api_key: Option<&str>) -> Result<ServerClient> {
    let endpoint = endpoint.trim();
    if endpoint.is_empty() {
        bail!("--endpoint must not be empty");
    }
    let mut client = ServerClient::new(endpoint);
    if let Some(key) = api_key.map(str::trim).filter(|key| !key.is_empty()) {
        client = client.with_api_key(key);
    }
    Ok(client)
}

/// Parse `--rail` values: case-insensitive `lightning` or `cashu:<mint_url>`.
fn parse_payment_rail(raw: &str) -> Result<PaymentRail> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("lightning") {
        return Ok(PaymentRail::Lightning);
    }
    if let Some(mint_url) = trimmed.strip_prefix("cashu:") {
        let mint_url = mint_url.trim();
        if !mint_url.is_empty() {
            return PaymentRail::cashu(mint_url)
                .map_err(|err| anyhow::anyhow!("invalid --rail `{raw}`: {err}"));
        }
    }
    bail!("invalid --rail `{raw}`: expected `lightning` or `cashu:<mint_url>`")
}

/// Read and deserialize a typed JSON request file, reporting the path on failure.
fn load_json_file<T: DeserializeOwned>(label: &str, path: &Path) -> Result<T> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read {label} file {}", path.display()))?;
    serde_json::from_str(&text)
        .with_context(|| format!("invalid {label} JSON in {}", path.display()))
}

fn write_pretty_json<W: Write, T: serde::Serialize>(out: &mut W, value: &T) -> Result<()> {
    let json = serde_json::to_string_pretty(value)
        .context("failed to serialize marketplace response as JSON")?;
    writeln!(out, "{json}")?;
    Ok(())
}

const fn escrow_state_label(state: EscrowState) -> &'static str {
    match state {
        EscrowState::Held => "held",
        EscrowState::Released => "released",
        EscrowState::Refunded => "refunded",
    }
}

fn write_workers<W: Write>(out: &mut W, workers: &[WorkerProfile]) -> Result<()> {
    writeln!(out, "{} worker(s)", workers.len())?;
    for worker in workers {
        writeln!(
            out,
            "{} status={} models={} price_msats_per_1k={}",
            worker.worker_id,
            worker.status.as_str(),
            worker.models.join(","),
            worker.price_msats_per_1k_tokens
        )?;
    }
    Ok(())
}

fn write_assignment<W: Write>(out: &mut W, assignment: &JobAssignment) -> Result<()> {
    writeln!(
        out,
        "{} -> {} cost={} msats rail={}",
        assignment.job_id,
        assignment.worker_id,
        assignment.quoted_cost_msats,
        assignment.payment_rail
    )?;
    Ok(())
}

fn write_settlement<W: Write>(out: &mut W, settlement: &SettlementRecord) -> Result<()> {
    writeln!(
        out,
        "{} -> {} settled_msats={} proof_reference={} rail={}",
        settlement.job_id,
        settlement.worker_id,
        settlement.settled_msats,
        settlement.proof_reference,
        settlement.rail
    )?;
    Ok(())
}

fn write_jobs<W: Write>(out: &mut W, jobs: &MarketplaceJobs) -> Result<()> {
    writeln!(out, "Active jobs: {}", jobs.active.len())?;
    for assignment in &jobs.active {
        write_assignment(out, assignment)?;
    }
    writeln!(out, "Settlements: {}", jobs.settlements.len())?;
    for settlement in &jobs.settlements {
        write_settlement(out, settlement)?;
    }
    Ok(())
}

fn write_receipt<W: Write>(out: &mut W, receipt: &MarketplaceJobReceipt) -> Result<()> {
    let assignment = &receipt.assignment;
    let escrow = &receipt.escrow;
    writeln!(
        out,
        "Submitted job {} -> worker {}",
        assignment.job_id, assignment.worker_id
    )?;
    writeln!(out, "  quoted_cost_msats: {}", assignment.quoted_cost_msats)?;
    writeln!(out, "  payment_rail: {}", assignment.payment_rail)?;
    writeln!(
        out,
        "  escrow: state={} locked_msats={}",
        escrow_state_label(escrow.state),
        escrow.locked_msats
    )?;
    Ok(())
}

fn write_completed<W: Write>(out: &mut W, settlement: &SettlementRecord) -> Result<()> {
    writeln!(
        out,
        "Completed job {}: settled {} msats -> worker {} (proof {})",
        settlement.job_id,
        settlement.settled_msats,
        settlement.worker_id,
        settlement.proof_reference
    )?;
    Ok(())
}

fn write_escrow_outcome<W: Write>(out: &mut W, action: &str, entry: &EscrowEntry) -> Result<()> {
    let refunded = entry.locked_msats.saturating_sub(entry.settled_msats);
    writeln!(
        out,
        "Job {} {action}: escrow state={} locked={} msats settled={} msats refunded={} msats",
        entry.job_id,
        escrow_state_label(entry.state),
        entry.locked_msats,
        entry.settled_msats,
        refunded
    )?;
    if let Some(settlement_ref) = &entry.settlement_ref {
        writeln!(out, "  settlement_ref: {settlement_ref}")?;
    }
    Ok(())
}

fn write_deposit<W: Write>(out: &mut W, deposit: &MarketplaceDeposit) -> Result<()> {
    writeln!(
        out,
        "Deposited for {}: available {} msats",
        deposit.owner_id, deposit.available_msats
    )?;
    Ok(())
}

fn write_tick<W: Write>(out: &mut W, tick: &MarketplaceTick) -> Result<()> {
    writeln!(out, "Offline workers: {}", tick.offline_workers.len())?;
    for worker_id in &tick.offline_workers {
        writeln!(out, "  {worker_id}")?;
    }
    writeln!(out, "Refunded escrows: {}", tick.refunded_escrows.len())?;
    for escrow in &tick.refunded_escrows {
        writeln!(out, "  {}", escrow.job_id)?;
    }
    Ok(())
}

fn run_workers<W: Write>(
    client: &mut ServerClient,
    action: &MarketplaceWorkersAction,
    json: bool,
    out: &mut W,
) -> Result<()> {
    match action {
        MarketplaceWorkersAction::List => {
            let workers = client
                .marketplace_workers()
                .context("failed to list marketplace workers")?;
            if json {
                write_pretty_json(out, &workers)
            } else {
                write_workers(out, &workers)
            }
        }
        MarketplaceWorkersAction::Register { profile } => {
            let profile: WorkerProfile = load_json_file("worker profile", profile)?;
            let registered = client
                .marketplace_register_worker(&profile)
                .context("failed to register marketplace worker")?;
            if json {
                write_pretty_json(out, &registered)
            } else {
                writeln!(out, "Registered worker {}", registered.worker_id)?;
                Ok(())
            }
        }
        MarketplaceWorkersAction::Deregister { worker_id } => {
            let removed = client
                .marketplace_deregister_worker(worker_id)
                .context("failed to deregister marketplace worker")?;
            if json {
                write_pretty_json(out, &removed)
            } else {
                writeln!(out, "Deregistered worker {}", removed.worker_id)?;
                Ok(())
            }
        }
    }
}

fn run_jobs<W: Write>(
    client: &mut ServerClient,
    action: &MarketplaceJobsAction,
    json: bool,
    out: &mut W,
) -> Result<()> {
    match action {
        MarketplaceJobsAction::List => {
            let jobs = client
                .marketplace_jobs()
                .context("failed to list marketplace jobs")?;
            if json {
                write_pretty_json(out, &jobs)
            } else {
                write_jobs(out, &jobs)
            }
        }
        MarketplaceJobsAction::Submit { request, now_ms } => {
            let request: MarketplaceJobRequest = load_json_file("job request", request)?;
            let receipt = client
                .marketplace_submit_job(&request, *now_ms)
                .context("failed to submit marketplace job")?;
            if json {
                write_pretty_json(out, &receipt)
            } else {
                write_receipt(out, &receipt)
            }
        }
        MarketplaceJobsAction::Complete(complete) => run_complete(client, complete, json, out),
        MarketplaceJobsAction::Fail(fail) => run_fail(client, fail, json, out),
        MarketplaceJobsAction::Cancel(cancel) => run_cancel(client, cancel, json, out),
    }
}

fn run_complete<W: Write>(
    client: &mut ServerClient,
    args: &MarketplaceCompleteArgs,
    json: bool,
    out: &mut W,
) -> Result<()> {
    let settlement = client
        .marketplace_complete_job(
            &args.job_id,
            args.cost_msats,
            args.latency_ms,
            &args.settlement_ref,
            args.now_ms,
        )
        .context("failed to complete marketplace job")?;
    if json {
        write_pretty_json(out, &settlement)
    } else {
        write_completed(out, &settlement)
    }
}

fn run_fail<W: Write>(
    client: &mut ServerClient,
    args: &MarketplaceFailArgs,
    json: bool,
    out: &mut W,
) -> Result<()> {
    let entry = client
        .marketplace_fail_job(&args.job_id, &args.reason, args.latency_ms, args.now_ms)
        .context("failed to fail marketplace job")?;
    if json {
        write_pretty_json(out, &entry)
    } else {
        write_escrow_outcome(out, "failed", &entry)
    }
}

fn run_cancel<W: Write>(
    client: &mut ServerClient,
    args: &MarketplaceCancelArgs,
    json: bool,
    out: &mut W,
) -> Result<()> {
    let entry = client
        .marketplace_cancel_job(&args.job_id, args.now_ms)
        .context("failed to cancel marketplace job")?;
    if json {
        write_pretty_json(out, &entry)
    } else {
        write_escrow_outcome(out, "canceled", &entry)
    }
}

fn write_split_settlement<W: Write>(out: &mut W, settlement: &SplitSettlement) -> Result<()> {
    writeln!(
        out,
        "Split-settled job {}: locked={} msats distributed={} msats refunded={} msats tips={} msats",
        settlement.job_id,
        settlement.locked_msats,
        settlement.distributed_msats,
        settlement.refunded_msats,
        settlement.zap_tips_msats
    )?;
    for share in &settlement.shares {
        let tag = if share.free_contribution {
            " (free)"
        } else {
            ""
        };
        writeln!(
            out,
            "  {}: payout={} msats weight={} tip={} msats{tag}",
            share.worker_id, share.payout_msats, share.weight, share.zap_tip_msats
        )?;
    }
    Ok(())
}

fn run_split_settle<W: Write>(
    client: &mut ServerClient,
    args: &MarketplaceSplitSettleArgs,
    json: bool,
    out: &mut W,
) -> Result<()> {
    let participants: Vec<SplitParticipant> =
        load_json_file("split participants", &args.participants)?;
    let zap_tips: BTreeMap<String, u64> = match &args.zap_tips {
        Some(path) => load_json_file("zap tips", path)?,
        None => BTreeMap::new(),
    };
    let settlement = client
        .marketplace_split_settle(
            &args.job_id,
            args.cost_msats,
            &participants,
            &zap_tips,
            &args.settlement_ref,
            args.now_ms,
        )
        .context("failed to split-settle marketplace job")?;
    if json {
        write_pretty_json(out, &settlement)
    } else {
        write_split_settlement(out, &settlement)
    }
}

fn run_deposit<W: Write>(
    client: &mut ServerClient,
    args: &MarketplaceDepositArgs,
    json: bool,
    out: &mut W,
) -> Result<()> {
    let rail = parse_payment_rail(&args.rail)?;
    let deposit = client
        .marketplace_deposit(&args.owner_id, &rail, args.amount_msats, args.now_ms)
        .context("failed to deposit marketplace escrow")?;
    if json {
        write_pretty_json(out, &deposit)
    } else {
        write_deposit(out, &deposit)
    }
}

fn run_tick<W: Write>(
    client: &mut ServerClient,
    args: &MarketplaceTickArgs,
    json: bool,
    out: &mut W,
) -> Result<()> {
    let tick = client
        .marketplace_tick(args.heartbeat_timeout, args.escrow_timeout, args.now)
        .context("failed to tick marketplace coordinator")?;
    if json {
        write_pretty_json(out, &tick)
    } else {
        write_tick(out, &tick)
    }
}

/// Execute a `bitos-ai marketplace` subcommand and write results to `out`.
pub fn run_marketplace_with_writer<W: Write>(args: &MarketplaceArgs, out: &mut W) -> Result<()> {
    let mut client = build_client(&args.endpoint, args.api_key.as_deref())?;
    match &args.action {
        MarketplaceAction::Workers { action } => run_workers(&mut client, action, args.json, out),
        MarketplaceAction::Jobs { action } => run_jobs(&mut client, action, args.json, out),
        MarketplaceAction::SplitSettle(split) => {
            run_split_settle(&mut client, split, args.json, out)
        }
        MarketplaceAction::Deposit(deposit) => run_deposit(&mut client, deposit, args.json, out),
        MarketplaceAction::Tick(tick) => run_tick(&mut client, tick, args.json, out),
    }
}

/// Execute a `bitos-ai marketplace` subcommand against the HTTP API.
pub fn run_marketplace(args: &MarketplaceArgs) -> Result<()> {
    let stdout = io::stdout();
    let mut out = stdout.lock();
    run_marketplace_with_writer(args, &mut out)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use serde::Deserialize;
    use serde_json::{Value, json};

    use bitos_ai_sdk::{SERVICE_LLM_INFERENCE, ServiceMode, ServicePricing};

    use super::*;

    #[derive(Debug, Clone)]
    struct CapturedRequest {
        method: String,
        path: String,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    }

    impl CapturedRequest {
        fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(key, _)| key.eq_ignore_ascii_case(name))
                .map(|(_, value)| value.as_str())
        }

        fn json_body(&self) -> Value {
            serde_json::from_slice(&self.body).unwrap()
        }
    }

    struct TestResponse {
        status: u16,
        body: String,
    }

    impl TestResponse {
        fn json(status: u16, body: impl Into<String>) -> Self {
            Self {
                status,
                body: body.into(),
            }
        }

        fn json_value<T: serde::Serialize>(status: u16, value: &T) -> Self {
            Self::json(status, serde_json::to_string(value).unwrap())
        }

        fn error(status: u16, message: &str) -> Self {
            Self::json(
                status,
                json!({"error": {"message": message, "type": "test_error"}}).to_string(),
            )
        }
    }

    type MockHandler = dyn Fn(&CapturedRequest) -> TestResponse + Send + Sync;

    struct MockServer {
        port: u16,
        shutdown: Arc<AtomicBool>,
        captured: Arc<Mutex<Vec<CapturedRequest>>>,
        accept_handle: Option<thread::JoinHandle<()>>,
        connection_handles: Arc<Mutex<Vec<thread::JoinHandle<()>>>>,
    }

    impl MockServer {
        fn start<F>(handler: F) -> Self
        where
            F: Fn(&CapturedRequest) -> TestResponse + Send + Sync + 'static,
        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let port = listener.local_addr().unwrap().port();
            let shutdown = Arc::new(AtomicBool::new(false));
            let captured = Arc::new(Mutex::new(Vec::new()));
            let connection_handles = Arc::new(Mutex::new(Vec::new()));
            let handler: Arc<MockHandler> = Arc::new(handler);
            let loop_shutdown = Arc::clone(&shutdown);
            let loop_captured = Arc::clone(&captured);
            let loop_handles = Arc::clone(&connection_handles);
            let accept_handle = thread::spawn(move || {
                while !loop_shutdown.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let handler = Arc::clone(&handler);
                            let captured = Arc::clone(&loop_captured);
                            let handle = thread::spawn(move || {
                                handle_mock_connection(stream, handler.as_ref(), &captured);
                            });
                            if let Ok(mut handles) = loop_handles.lock() {
                                handles.push(handle);
                            }
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            });
            Self {
                port,
                shutdown,
                captured,
                accept_handle: Some(accept_handle),
                connection_handles,
            }
        }

        fn base_url(&self) -> String {
            format!("http://127.0.0.1:{}", self.port)
        }

        fn requests(&self) -> Vec<CapturedRequest> {
            self.captured.lock().unwrap().clone()
        }
    }

    impl Drop for MockServer {
        fn drop(&mut self) {
            self.shutdown.store(true, Ordering::SeqCst);
            if let Some(handle) = self.accept_handle.take() {
                let _ = handle.join();
            }
            let handles = match self.connection_handles.lock() {
                Ok(mut guard) => std::mem::take(&mut *guard),
                Err(_) => Vec::new(),
            };
            for handle in handles {
                let _ = handle.join();
            }
        }
    }

    fn handle_mock_connection(
        mut stream: TcpStream,
        handler: &MockHandler,
        captured: &Mutex<Vec<CapturedRequest>>,
    ) {
        // Accepted sockets may inherit nonblocking mode from the listener on some platforms.
        let _ = stream.set_nonblocking(false);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
        let mut buf = Vec::new();
        let mut tmp = [0_u8; 2048];
        let header_end = loop {
            match stream.read(&mut tmp) {
                Ok(0) | Err(_) => return,
                Ok(count) => {
                    buf.extend_from_slice(&tmp[..count]);
                    if let Some(pos) = buf.windows(4).position(|window| window == b"\r\n\r\n") {
                        break pos + 4;
                    }
                }
            }
        };
        let head_text = String::from_utf8_lossy(&buf[..header_end - 4]).into_owned();
        let mut lines = head_text.split("\r\n");
        let request_line = lines.next().unwrap_or_default();
        let mut parts = request_line.split_whitespace();
        let method = parts.next().unwrap_or_default().to_owned();
        let path = parts.next().unwrap_or_default().to_owned();
        let mut headers = Vec::new();
        let mut content_length = 0_usize;
        for line in lines {
            if line.is_empty() {
                continue;
            }
            if let Some((name, value)) = line.split_once(':') {
                let name = name.trim().to_owned();
                let value = value.trim().to_owned();
                if name.eq_ignore_ascii_case("content-length") {
                    content_length = value.parse().unwrap_or(0);
                }
                headers.push((name, value));
            }
        }
        while buf.len() < header_end + content_length {
            match stream.read(&mut tmp) {
                Ok(0) | Err(_) => break,
                Ok(count) => buf.extend_from_slice(&tmp[..count]),
            }
        }
        let end = (header_end + content_length).min(buf.len());
        let body = buf[header_end..end].to_vec();
        let request = CapturedRequest {
            method,
            path,
            headers,
            body,
        };
        let response = handler(&request);
        if let Ok(mut list) = captured.lock() {
            list.push(request);
        }
        let payload = response.body.as_bytes();
        let head = format!(
            "HTTP/1.1 {} Status\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            response.status,
            payload.len()
        );
        let mut out = head.into_bytes();
        out.extend_from_slice(payload);
        let _ = stream.write_all(&out);
        let _ = stream.flush();
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "bitos-ai-marketplace-{label}-{}-{nanos}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }

        fn write(&self, name: &str, contents: &str) -> PathBuf {
            let path = self.0.join(name);
            std::fs::write(&path, contents).unwrap();
            path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[derive(Deserialize)]
    struct SubmitPayload {
        #[serde(flatten)]
        request: MarketplaceJobRequest,
        #[serde(default)]
        now_ms: Option<u64>,
    }

    #[derive(Deserialize)]
    struct CompletePayload {
        actual_cost_msats: u64,
        actual_latency_ms: f64,
        settlement_ref: String,
        #[serde(default)]
        now_ms: Option<u64>,
    }

    #[derive(Deserialize)]
    struct FailPayload {
        reason: String,
        #[serde(default)]
        actual_latency_ms: Option<f64>,
        #[serde(default)]
        now_ms: Option<u64>,
    }

    #[derive(Deserialize)]
    struct CancelPayload {
        #[serde(default)]
        now_ms: Option<u64>,
    }

    #[derive(Deserialize)]
    struct DepositPayload {
        owner_id: String,
        rail: PaymentRail,
        amount_msats: u64,
        #[serde(default)]
        now_ms: Option<u64>,
    }

    #[derive(serde::Serialize)]
    struct WorkersPayload {
        workers: Vec<WorkerProfile>,
    }

    #[derive(serde::Serialize)]
    struct DepositReply {
        owner_id: String,
        available_msats: u64,
    }

    #[derive(serde::Serialize)]
    struct ReceiptReply {
        assignment: JobAssignment,
        escrow: EscrowEntry,
    }

    #[derive(Default)]
    struct MockMarketplace {
        workers: BTreeMap<String, WorkerProfile>,
        balances: BTreeMap<String, u64>,
        active: BTreeMap<String, JobAssignment>,
        escrows: BTreeMap<String, EscrowEntry>,
        settlements: Vec<SettlementRecord>,
    }

    impl MockMarketplace {
        fn handle(&mut self, request: &CapturedRequest) -> TestResponse {
            match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/v1/marketplace/workers") => {
                    let workers: Vec<WorkerProfile> = self.workers.values().cloned().collect();
                    TestResponse::json_value(200, &WorkersPayload { workers })
                }
                ("POST", "/v1/marketplace/workers") => {
                    let Ok(profile) = serde_json::from_slice::<WorkerProfile>(&request.body) else {
                        return TestResponse::error(400, "bad request: malformed worker profile");
                    };
                    self.workers
                        .insert(profile.worker_id.clone(), profile.clone());
                    TestResponse::json_value(200, &profile)
                }
                ("DELETE", path) if path.starts_with("/v1/marketplace/workers/") => {
                    let Some(worker_id) = path.strip_prefix("/v1/marketplace/workers/") else {
                        return TestResponse::error(404, "not found");
                    };
                    self.workers.remove(worker_id).map_or_else(
                        || {
                            TestResponse::error(
                                404,
                                &format!("not found: worker `{worker_id}` is not registered"),
                            )
                        },
                        |profile| TestResponse::json_value(200, &profile),
                    )
                }
                ("GET", "/v1/marketplace/jobs") => TestResponse::json_value(
                    200,
                    &MarketplaceJobs {
                        active: self.active.values().cloned().collect(),
                        settlements: self.settlements.clone(),
                    },
                ),
                ("POST", "/v1/marketplace/jobs") => self.submit(request),
                ("POST", "/v1/marketplace/escrow/deposit") => self.deposit(request),
                ("POST", path) if path.starts_with("/v1/marketplace/jobs/") => {
                    self.handle_job_action(path, request)
                }
                _ => TestResponse::error(404, "not found"),
            }
        }

        fn deposit(&mut self, request: &CapturedRequest) -> TestResponse {
            let Ok(payload) = serde_json::from_slice::<DepositPayload>(&request.body) else {
                return TestResponse::error(400, "bad request: malformed deposit");
            };
            let _ = payload.now_ms;
            if payload.owner_id.trim().is_empty() {
                return TestResponse::error(400, "bad request: owner_id must not be empty");
            }
            if payload.amount_msats == 0 {
                return TestResponse::error(400, "bad request: amount_msats must be > 0");
            }
            let key = format!("{}|{}", payload.owner_id, payload.rail.label());
            let available = self.balances.entry(key).or_insert(0);
            *available = available.saturating_add(payload.amount_msats);
            TestResponse::json_value(
                200,
                &DepositReply {
                    owner_id: payload.owner_id,
                    available_msats: *available,
                },
            )
        }

        fn submit(&mut self, request: &CapturedRequest) -> TestResponse {
            let Ok(payload) = serde_json::from_slice::<SubmitPayload>(&request.body) else {
                return TestResponse::error(400, "bad request: malformed job submission");
            };
            let job = &payload.request;
            if self.active.contains_key(&job.job_id) {
                return TestResponse::error(400, "bad request: duplicate active job");
            }
            let Some(worker) = self
                .workers
                .values()
                .find(|worker| {
                    worker.is_available()
                        && worker
                            .models
                            .iter()
                            .any(|model| model == &job.requirements.model)
                })
                .cloned()
            else {
                return TestResponse::error(400, "bad request: no matching worker");
            };
            let quoted_cost_msats = worker.estimate_cost_msats(job.tokens);
            if quoted_cost_msats > job.max_budget_msats {
                return TestResponse::error(400, "bad request: budget too low");
            }
            let key = format!("{}|{}", job.requester_id, job.payment_rail.label());
            let available = self.balances.get(&key).copied().unwrap_or(0);
            if available < quoted_cost_msats {
                return TestResponse::error(400, "bad request: insufficient escrow balance");
            }
            self.balances.insert(key, available - quoted_cost_msats);
            let now = payload.now_ms.unwrap_or(0);
            let assignment = JobAssignment {
                job_id: job.job_id.clone(),
                worker_id: worker.worker_id.clone(),
                quoted_cost_msats,
                payment_rail: job.payment_rail.clone(),
                estimated_latency_ms: worker.latency_ms,
                composite_score: 0.5,
                alternatives: Vec::new(),
            };
            let escrow = EscrowEntry {
                job_id: job.job_id.clone(),
                requester_id: job.requester_id.clone(),
                worker_id: worker.worker_id,
                rail: job.payment_rail.clone(),
                locked_msats: quoted_cost_msats,
                settled_msats: 0,
                state: EscrowState::Held,
                created_at_ms: now,
                updated_at_ms: now,
                settlement_ref: None,
            };
            self.active.insert(job.job_id.clone(), assignment.clone());
            self.escrows.insert(job.job_id.clone(), escrow.clone());
            TestResponse::json_value(200, &ReceiptReply { assignment, escrow })
        }

        fn handle_job_action(&mut self, path: &str, request: &CapturedRequest) -> TestResponse {
            let Some(rest) = path.strip_prefix("/v1/marketplace/jobs/") else {
                return TestResponse::error(404, "not found");
            };
            if let Some(job_id) = rest.strip_suffix("/complete") {
                self.complete(job_id, request)
            } else if let Some(job_id) = rest.strip_suffix("/fail") {
                self.fail(job_id, request)
            } else if let Some(job_id) = rest.strip_suffix("/cancel") {
                self.cancel(job_id, request)
            } else {
                TestResponse::error(404, "not found")
            }
        }

        fn complete(&mut self, job_id: &str, request: &CapturedRequest) -> TestResponse {
            let Some(assignment) = self.active.remove(job_id) else {
                return TestResponse::error(
                    404,
                    &format!("not found: job `{job_id}` is not active"),
                );
            };
            let Ok(payload) = serde_json::from_slice::<CompletePayload>(&request.body) else {
                return TestResponse::error(400, "bad request: malformed completion");
            };
            let _ = payload.actual_latency_ms;
            let Some(mut escrow) = self.escrows.get(job_id).cloned() else {
                return TestResponse::error(
                    404,
                    &format!("not found: job `{job_id}` has no escrow"),
                );
            };
            let now = payload.now_ms.unwrap_or(0);
            let proof_reference = payload.settlement_ref.trim().to_owned();
            escrow.state = EscrowState::Released;
            escrow.settled_msats = payload.actual_cost_msats;
            escrow.updated_at_ms = now;
            escrow.settlement_ref = Some(proof_reference.clone());
            self.escrows.insert(job_id.to_owned(), escrow.clone());
            let settlement = SettlementRecord {
                job_id: assignment.job_id,
                requester_id: escrow.requester_id,
                worker_id: assignment.worker_id,
                rail: escrow.rail,
                settled_msats: payload.actual_cost_msats,
                proof_reference,
                settled_at_ms: now,
            };
            self.settlements.push(settlement.clone());
            TestResponse::json_value(200, &settlement)
        }

        fn fail(&mut self, job_id: &str, request: &CapturedRequest) -> TestResponse {
            if !self.active.contains_key(job_id) {
                return TestResponse::error(
                    404,
                    &format!("not found: job `{job_id}` is not active"),
                );
            }
            let Ok(payload) = serde_json::from_slice::<FailPayload>(&request.body) else {
                return TestResponse::error(400, "bad request: malformed failure");
            };
            let _ = payload.actual_latency_ms;
            let Some(mut escrow) = self.escrows.get(job_id).cloned() else {
                return TestResponse::error(
                    404,
                    &format!("not found: job `{job_id}` has no escrow"),
                );
            };
            self.active.remove(job_id);
            let now = payload.now_ms.unwrap_or(0);
            escrow.state = EscrowState::Refunded;
            escrow.settled_msats = 0;
            escrow.updated_at_ms = now;
            escrow.settlement_ref = Some(format!("refund:{}", payload.reason.trim()));
            self.escrows.insert(job_id.to_owned(), escrow.clone());
            TestResponse::json_value(200, &escrow)
        }

        fn cancel(&mut self, job_id: &str, request: &CapturedRequest) -> TestResponse {
            if !self.active.contains_key(job_id) {
                return TestResponse::error(
                    404,
                    &format!("not found: job `{job_id}` is not active"),
                );
            }
            let Ok(payload) = serde_json::from_slice::<CancelPayload>(&request.body) else {
                return TestResponse::error(400, "bad request: malformed cancellation");
            };
            let Some(mut escrow) = self.escrows.get(job_id).cloned() else {
                return TestResponse::error(
                    404,
                    &format!("not found: job `{job_id}` has no escrow"),
                );
            };
            self.active.remove(job_id);
            let now = payload.now_ms.unwrap_or(0);
            escrow.state = EscrowState::Refunded;
            escrow.settled_msats = 0;
            escrow.updated_at_ms = now;
            escrow.settlement_ref = Some("refund:cancelled".to_owned());
            self.escrows.insert(job_id.to_owned(), escrow.clone());
            TestResponse::json_value(200, &escrow)
        }
    }

    fn start_marketplace_server() -> (MockServer, Arc<Mutex<MockMarketplace>>) {
        let state = Arc::new(Mutex::new(MockMarketplace::default()));
        let server_state = Arc::clone(&state);
        let server = MockServer::start(move |request| server_state.lock().unwrap().handle(request));
        (server, state)
    }

    fn worker_profile() -> WorkerProfile {
        WorkerProfile {
            worker_id: "worker-1".to_owned(),
            models: vec!["bitos-nano-test".to_owned()],
            quantizations: vec!["q8".to_owned()],
            vram_mb: 8_192,
            ram_mb: 16_384,
            compute_score: 80.0,
            latency_ms: 200.0,
            price_msats_per_1k_tokens: 100,
            payment_rails: vec![PaymentRail::Lightning],
            status: bitos_ai_sdk::WorkerStatus::Available,
            updated_at_ms: 1_000,
            reliability_bps: 9_000,
            service_types: vec![SERVICE_LLM_INFERENCE.to_owned()],
            mode: ServiceMode::Paid,
            pricing: ServicePricing::per_1k_tokens(100),
            hardware_class: "cpu-x86".to_owned(),
        }
    }

    fn job_request(job_id: &str) -> MarketplaceJobRequest {
        MarketplaceJobRequest {
            job_id: job_id.to_owned(),
            requester_id: "requester".to_owned(),
            requirements: bitos_ai_sdk::JobRequirements {
                model: "bitos-nano-test".to_owned(),
                quantization: Some("q8".to_owned()),
                min_vram_mb: 4_096,
                max_latency_ms: Some(1_000),
                max_price_msats_per_1k_tokens: Some(200),
                min_compute_score: Some(20.0),
            },
            tokens: bitos_ai_sdk::TokenEstimate {
                input_tokens: 1_000,
                max_output_tokens: 1_000,
            },
            max_budget_msats: 1_000,
            payment_rail: PaymentRail::Lightning,
            max_wait_ms: Some(5_000),
            created_at_ms: 500,
        }
    }

    fn escrow_entry(job_id: &str) -> EscrowEntry {
        EscrowEntry {
            job_id: job_id.to_owned(),
            requester_id: "requester".to_owned(),
            worker_id: "worker-1".to_owned(),
            rail: PaymentRail::Lightning,
            locked_msats: 200,
            settled_msats: 0,
            state: EscrowState::Refunded,
            created_at_ms: 0,
            updated_at_ms: 5_000,
            settlement_ref: Some("refund:timeout".to_owned()),
        }
    }

    fn marketplace_args(
        endpoint: &str,
        api_key: Option<&str>,
        json: bool,
        action: MarketplaceAction,
    ) -> MarketplaceArgs {
        MarketplaceArgs {
            endpoint: endpoint.to_owned(),
            api_key: api_key.map(str::to_owned),
            json,
            action,
        }
    }

    fn cli_args(endpoint: &str, action: MarketplaceAction) -> MarketplaceArgs {
        marketplace_args(endpoint, Some("test-api-key"), false, action)
    }

    fn run_ok(args: &MarketplaceArgs) -> String {
        let mut out = Vec::new();
        run_marketplace_with_writer(args, &mut out).unwrap();
        String::from_utf8(out).unwrap()
    }

    fn run_err(args: &MarketplaceArgs) -> String {
        let mut out = Vec::new();
        let err = run_marketplace_with_writer(args, &mut out).unwrap_err();
        assert!(out.is_empty(), "error paths must not write output");
        format!("{err:#}")
    }

    fn deposit_action(now_ms: Option<u64>) -> MarketplaceAction {
        MarketplaceAction::Deposit(MarketplaceDepositArgs {
            owner_id: "requester".to_owned(),
            rail: "lightning".to_owned(),
            amount_msats: 10_000,
            now_ms,
        })
    }

    fn submit_action(request: &Path, now_ms: Option<u64>) -> MarketplaceAction {
        MarketplaceAction::Jobs {
            action: MarketplaceJobsAction::Submit {
                request: request.to_path_buf(),
                now_ms,
            },
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn marketplace_cli_full_lifecycle_sends_expected_requests() {
        let dir = TempDir::new("flow");
        let profile_path = dir.write(
            "worker.json",
            &serde_json::to_string(&worker_profile()).unwrap(),
        );
        let request_path = dir.write(
            "job.json",
            &serde_json::to_string(&job_request("job-1")).unwrap(),
        );
        let (server, _state) = start_marketplace_server();
        let endpoint = server.base_url();
        let mut outputs = String::new();

        let deposit_out = run_ok(&cli_args(&endpoint, deposit_action(Some(900))));
        assert!(deposit_out.contains("requester"), "{deposit_out}");
        assert!(deposit_out.contains("10000"), "{deposit_out}");
        outputs.push_str(&deposit_out);

        let register_out = run_ok(&cli_args(
            &endpoint,
            MarketplaceAction::Workers {
                action: MarketplaceWorkersAction::Register {
                    profile: profile_path,
                },
            },
        ));
        assert_eq!(register_out.trim(), "Registered worker worker-1");
        outputs.push_str(&register_out);

        let list_out = run_ok(&cli_args(
            &endpoint,
            MarketplaceAction::Workers {
                action: MarketplaceWorkersAction::List,
            },
        ));
        assert!(list_out.contains("1 worker(s)"), "{list_out}");
        assert!(
            list_out.contains(
                "worker-1 status=available models=bitos-nano-test price_msats_per_1k=100"
            ),
            "{list_out}"
        );
        outputs.push_str(&list_out);

        let submit_out = run_ok(&cli_args(
            &endpoint,
            submit_action(&request_path, Some(1_000)),
        ));
        assert!(submit_out.contains("job-1"), "{submit_out}");
        assert!(submit_out.contains("worker-1"), "{submit_out}");
        assert!(
            submit_out.contains("quoted_cost_msats: 200"),
            "{submit_out}"
        );
        assert!(
            submit_out.contains("payment_rail: lightning"),
            "{submit_out}"
        );
        assert!(
            submit_out.contains("escrow: state=held locked_msats=200"),
            "{submit_out}"
        );
        outputs.push_str(&submit_out);

        let jobs_out = run_ok(&cli_args(
            &endpoint,
            MarketplaceAction::Jobs {
                action: MarketplaceJobsAction::List,
            },
        ));
        assert!(jobs_out.contains("Active jobs: 1"), "{jobs_out}");
        assert!(
            jobs_out.contains("job-1 -> worker-1 cost=200 msats rail=lightning"),
            "{jobs_out}"
        );
        assert!(jobs_out.contains("Settlements: 0"), "{jobs_out}");
        outputs.push_str(&jobs_out);

        let complete_out = run_ok(&cli_args(
            &endpoint,
            MarketplaceAction::Jobs {
                action: MarketplaceJobsAction::Complete(MarketplaceCompleteArgs {
                    job_id: "job-1".to_owned(),
                    cost_msats: 200,
                    latency_ms: 150.0,
                    settlement_ref: "zap-receipt-1".to_owned(),
                    now_ms: Some(1_500),
                }),
            },
        ));
        assert_eq!(
            complete_out.trim(),
            "Completed job job-1: settled 200 msats -> worker worker-1 (proof zap-receipt-1)"
        );
        outputs.push_str(&complete_out);

        let settled_out = run_ok(&cli_args(
            &endpoint,
            MarketplaceAction::Jobs {
                action: MarketplaceJobsAction::List,
            },
        ));
        assert!(settled_out.contains("Active jobs: 0"), "{settled_out}");
        assert!(settled_out.contains("Settlements: 1"), "{settled_out}");
        assert!(
            settled_out.contains(
                "job-1 -> worker-1 settled_msats=200 proof_reference=zap-receipt-1 rail=lightning"
            ),
            "{settled_out}"
        );
        outputs.push_str(&settled_out);

        let deregister_out = run_ok(&cli_args(
            &endpoint,
            MarketplaceAction::Workers {
                action: MarketplaceWorkersAction::Deregister {
                    worker_id: "worker-1".to_owned(),
                },
            },
        ));
        assert_eq!(deregister_out.trim(), "Deregistered worker worker-1");
        outputs.push_str(&deregister_out);

        assert!(
            !outputs.contains("test-api-key"),
            "API key must never be printed"
        );

        let requests = server.requests();
        assert_eq!(requests.len(), 8);
        for request in &requests {
            assert_eq!(request.header("authorization"), Some("Bearer test-api-key"));
            assert_eq!(request.header("accept"), Some("application/json"));
        }

        assert_eq!(requests[0].method, "POST");
        assert_eq!(requests[0].path, "/v1/marketplace/escrow/deposit");
        let body = requests[0].json_body();
        assert_eq!(body["owner_id"], "requester");
        assert_eq!(body["rail"], "Lightning");
        assert_eq!(body["amount_msats"], 10_000);
        assert_eq!(body["now_ms"], 900);

        assert_eq!(requests[1].method, "POST");
        assert_eq!(requests[1].path, "/v1/marketplace/workers");
        let body = requests[1].json_body();
        assert_eq!(body["worker_id"], "worker-1");
        assert_eq!(body["models"], json!(["bitos-nano-test"]));
        assert_eq!(body["payment_rails"], json!(["Lightning"]));
        assert_eq!(body["status"], "Available");

        assert_eq!(requests[2].method, "GET");
        assert_eq!(requests[2].path, "/v1/marketplace/workers");
        assert_eq!(requests[2].body, Vec::<u8>::new());

        assert_eq!(requests[3].method, "POST");
        assert_eq!(requests[3].path, "/v1/marketplace/jobs");
        let body = requests[3].json_body();
        assert!(body.get("request").is_none());
        assert_eq!(body["job_id"], "job-1");
        assert_eq!(body["requester_id"], "requester");
        assert_eq!(body["requirements"]["model"], "bitos-nano-test");
        assert_eq!(body["tokens"]["input_tokens"], 1_000);
        assert_eq!(body["tokens"]["max_output_tokens"], 1_000);
        assert_eq!(body["max_budget_msats"], 1_000);
        assert_eq!(body["payment_rail"], "Lightning");
        assert_eq!(body["created_at_ms"], 500);
        assert_eq!(body["now_ms"], 1_000);

        assert_eq!(requests[4].method, "GET");
        assert_eq!(requests[4].path, "/v1/marketplace/jobs");

        assert_eq!(requests[5].method, "POST");
        assert_eq!(requests[5].path, "/v1/marketplace/jobs/job-1/complete");
        let body = requests[5].json_body();
        assert_eq!(body["actual_cost_msats"], 200);
        assert_eq!(body["actual_latency_ms"], 150.0);
        assert_eq!(body["settlement_ref"], "zap-receipt-1");
        assert_eq!(body["now_ms"], 1_500);

        assert_eq!(requests[6].method, "GET");
        assert_eq!(requests[6].path, "/v1/marketplace/jobs");

        assert_eq!(requests[7].method, "DELETE");
        assert_eq!(requests[7].path, "/v1/marketplace/workers/worker-1");
        assert_eq!(requests[7].body, Vec::<u8>::new());
    }

    fn seed_worker_and_deposit(endpoint: &str, dir: &TempDir) {
        let profile_path = dir.write(
            "worker.json",
            &serde_json::to_string(&worker_profile()).unwrap(),
        );
        run_ok(&cli_args(
            endpoint,
            MarketplaceAction::Workers {
                action: MarketplaceWorkersAction::Register {
                    profile: profile_path,
                },
            },
        ));
        run_ok(&cli_args(endpoint, deposit_action(Some(0))));
    }

    fn submit_job(endpoint: &str, dir: &TempDir, job_id: &str, now_ms: u64) {
        let path = dir.write(
            &format!("{job_id}.json"),
            &serde_json::to_string(&job_request(job_id)).unwrap(),
        );
        run_ok(&cli_args(endpoint, submit_action(&path, Some(now_ms))));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn marketplace_cli_fail_and_cancel_flows() {
        let dir = TempDir::new("failcancel");
        let (server, _state) = start_marketplace_server();
        let endpoint = server.base_url();
        seed_worker_and_deposit(&endpoint, &dir);

        submit_job(&endpoint, &dir, "job-fail", 0);
        submit_job(&endpoint, &dir, "job-fail-2", 200);
        submit_job(&endpoint, &dir, "job-cancel", 400);
        submit_job(&endpoint, &dir, "job-cancel-2", 500);

        let fail_out = run_ok(&cli_args(
            &endpoint,
            MarketplaceAction::Jobs {
                action: MarketplaceJobsAction::Fail(MarketplaceFailArgs {
                    job_id: "job-fail".to_owned(),
                    reason: "worker timeout".to_owned(),
                    latency_ms: Some(300.0),
                    now_ms: Some(100),
                }),
            },
        ));
        assert!(fail_out.contains("Job job-fail failed:"), "{fail_out}");
        assert!(fail_out.contains("escrow state=refunded"), "{fail_out}");
        assert!(fail_out.contains("locked=200 msats"), "{fail_out}");
        assert!(fail_out.contains("settled=0 msats"), "{fail_out}");
        assert!(fail_out.contains("refunded=200 msats"), "{fail_out}");
        assert!(
            fail_out.contains("settlement_ref: refund:worker timeout"),
            "{fail_out}"
        );

        let fail_plain_out = run_ok(&cli_args(
            &endpoint,
            MarketplaceAction::Jobs {
                action: MarketplaceJobsAction::Fail(MarketplaceFailArgs {
                    job_id: "job-fail-2".to_owned(),
                    reason: "worker crashed".to_owned(),
                    latency_ms: None,
                    now_ms: None,
                }),
            },
        ));
        assert!(
            fail_plain_out.contains("Job job-fail-2 failed:"),
            "{fail_plain_out}"
        );
        assert!(
            fail_plain_out.contains("settlement_ref: refund:worker crashed"),
            "{fail_plain_out}"
        );

        let cancel_out = run_ok(&cli_args(
            &endpoint,
            MarketplaceAction::Jobs {
                action: MarketplaceJobsAction::Cancel(MarketplaceCancelArgs {
                    job_id: "job-cancel".to_owned(),
                    now_ms: None,
                }),
            },
        ));
        assert!(
            cancel_out.contains("Job job-cancel canceled:"),
            "{cancel_out}"
        );
        assert!(cancel_out.contains("escrow state=refunded"), "{cancel_out}");
        assert!(
            cancel_out.contains("settlement_ref: refund:cancelled"),
            "{cancel_out}"
        );

        let cancel_now_out = run_ok(&cli_args(
            &endpoint,
            MarketplaceAction::Jobs {
                action: MarketplaceJobsAction::Cancel(MarketplaceCancelArgs {
                    job_id: "job-cancel-2".to_owned(),
                    now_ms: Some(600),
                }),
            },
        ));
        assert!(
            cancel_now_out.contains("Job job-cancel-2 canceled:"),
            "{cancel_now_out}"
        );

        let requests = server.requests();
        let fail_request = requests
            .iter()
            .find(|request| request.path == "/v1/marketplace/jobs/job-fail/fail")
            .unwrap();
        assert_eq!(fail_request.method, "POST");
        let body = fail_request.json_body();
        assert_eq!(body["reason"], "worker timeout");
        assert_eq!(body["actual_latency_ms"], 300.0);
        assert_eq!(body["now_ms"], 100);

        let fail_plain_request = requests
            .iter()
            .find(|request| request.path == "/v1/marketplace/jobs/job-fail-2/fail")
            .unwrap();
        let body = fail_plain_request.json_body();
        assert_eq!(body["reason"], "worker crashed");
        assert!(body.get("actual_latency_ms").is_none());
        assert!(body.get("now_ms").is_none());

        let cancel_request = requests
            .iter()
            .find(|request| request.path == "/v1/marketplace/jobs/job-cancel/cancel")
            .unwrap();
        assert_eq!(cancel_request.method, "POST");
        assert_eq!(cancel_request.body, b"{}");

        let cancel_now_request = requests
            .iter()
            .find(|request| request.path == "/v1/marketplace/jobs/job-cancel-2/cancel")
            .unwrap();
        assert_eq!(cancel_now_request.json_body(), json!({"now_ms": 600}));
    }

    #[test]
    fn marketplace_cli_tick_prints_offline_workers_and_refunded_escrows() {
        let tick = MarketplaceTick {
            offline_workers: vec!["worker-1".to_owned(), "worker-2".to_owned()],
            refunded_escrows: vec![escrow_entry("job-7")],
        };
        let body = serde_json::to_string(&tick).unwrap();
        let server = MockServer::start(move |_| TestResponse::json(200, body.clone()));
        let endpoint = server.base_url();

        let out = run_ok(&marketplace_args(
            &endpoint,
            None,
            false,
            MarketplaceAction::Tick(MarketplaceTickArgs {
                heartbeat_timeout: 1_000,
                escrow_timeout: 2_000,
                now: Some(5_000),
            }),
        ));
        assert!(out.contains("Offline workers: 2"), "{out}");
        assert!(out.contains("  worker-1"), "{out}");
        assert!(out.contains("  worker-2"), "{out}");
        assert!(out.contains("Refunded escrows: 1"), "{out}");
        assert!(out.contains("  job-7"), "{out}");

        run_ok(&marketplace_args(
            &endpoint,
            None,
            false,
            MarketplaceAction::Tick(MarketplaceTickArgs {
                heartbeat_timeout: 1_000,
                escrow_timeout: 2_000,
                now: None,
            }),
        ));

        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].method, "POST");
        assert_eq!(requests[0].path, "/v1/marketplace/tick");
        assert_eq!(
            requests[0].json_body(),
            json!({
                "heartbeat_timeout_ms": 1_000,
                "escrow_timeout_ms": 2_000,
                "now_ms": 5_000,
            })
        );
        assert_eq!(requests[0].header("authorization"), None);
        assert_eq!(
            requests[1].json_body(),
            json!({
                "heartbeat_timeout_ms": 1_000,
                "escrow_timeout_ms": 2_000,
            })
        );
    }

    #[test]
    fn marketplace_cli_json_mode_prints_pretty_json() {
        let response = serde_json::to_string(&WorkersPayload {
            workers: vec![worker_profile()],
        })
        .unwrap();
        let server = MockServer::start(move |_| TestResponse::json(200, response.clone()));
        let endpoint = format!("  {}  ", server.base_url());

        let out = run_ok(&marketplace_args(
            &endpoint,
            None,
            true,
            MarketplaceAction::Workers {
                action: MarketplaceWorkersAction::List,
            },
        ));
        assert!(out.contains("\n  "), "expected pretty-printed JSON: {out}");
        assert!(!out.contains("worker(s)"), "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value[0]["worker_id"], "worker-1");
        assert_eq!(value[0]["status"], "Available");
        assert_eq!(value[0]["models"], json!(["bitos-nano-test"]));
        assert_eq!(server.requests()[0].path, "/v1/marketplace/workers");
    }

    #[test]
    fn payment_rail_parsing_accepts_lightning_and_cashu_and_rejects_others() {
        assert_eq!(
            parse_payment_rail("lightning").unwrap(),
            PaymentRail::Lightning
        );
        assert_eq!(
            parse_payment_rail(" LIGHTNING ").unwrap(),
            PaymentRail::Lightning
        );
        assert_eq!(
            parse_payment_rail("cashu:https://mint.example").unwrap(),
            PaymentRail::Cashu {
                mint_url: "https://mint.example".to_owned()
            }
        );
        assert_eq!(
            parse_payment_rail("cashu:  https://mint.example  ").unwrap(),
            PaymentRail::Cashu {
                mint_url: "https://mint.example".to_owned()
            }
        );
        for invalid in [
            "",
            "onchain",
            "cashu:",
            "cashu:   ",
            "CASHU:https://mint.example",
        ] {
            let err = parse_payment_rail(invalid).unwrap_err();
            let message = format!("{err:#}");
            assert!(
                message.contains("lightning") && message.contains("cashu:<mint_url>"),
                "invalid rail `{invalid}` message: {message}"
            );
        }

        let args = marketplace_args(
            "http://127.0.0.1:1",
            None,
            false,
            MarketplaceAction::Deposit(MarketplaceDepositArgs {
                owner_id: "requester".to_owned(),
                rail: "onchain".to_owned(),
                amount_msats: 10,
                now_ms: None,
            }),
        );
        let err = run_err(&args);
        assert!(err.contains("invalid --rail `onchain`"), "{err}");
    }

    #[test]
    fn marketplace_cli_reports_missing_and_invalid_json_files_with_path() {
        let dir = TempDir::new("badjson");
        let missing_profile = dir.path().join("missing-profile.json");
        let err = run_err(&marketplace_args(
            "http://127.0.0.1:1",
            None,
            false,
            MarketplaceAction::Workers {
                action: MarketplaceWorkersAction::Register {
                    profile: missing_profile.clone(),
                },
            },
        ));
        assert!(
            err.contains(&missing_profile.display().to_string()),
            "{err}"
        );
        assert!(err.contains("failed to read worker profile file"), "{err}");

        let invalid_profile = dir.write("profile.json", "{not json");
        let err = run_err(&marketplace_args(
            "http://127.0.0.1:1",
            None,
            false,
            MarketplaceAction::Workers {
                action: MarketplaceWorkersAction::Register {
                    profile: invalid_profile.clone(),
                },
            },
        ));
        assert!(
            err.contains(&invalid_profile.display().to_string()),
            "{err}"
        );
        assert!(err.contains("invalid worker profile JSON"), "{err}");

        let missing_request = dir.path().join("missing-job.json");
        let err = run_err(&marketplace_args(
            "http://127.0.0.1:1",
            None,
            false,
            MarketplaceAction::Jobs {
                action: MarketplaceJobsAction::Submit {
                    request: missing_request.clone(),
                    now_ms: None,
                },
            },
        ));
        assert!(
            err.contains(&missing_request.display().to_string()),
            "{err}"
        );
        assert!(err.contains("failed to read job request file"), "{err}");

        let invalid_request = dir.write("job.json", "[]");
        let err = run_err(&marketplace_args(
            "http://127.0.0.1:1",
            None,
            false,
            MarketplaceAction::Jobs {
                action: MarketplaceJobsAction::Submit {
                    request: invalid_request.clone(),
                    now_ms: None,
                },
            },
        ));
        assert!(
            err.contains(&invalid_request.display().to_string()),
            "{err}"
        );
        assert!(err.contains("invalid job request JSON"), "{err}");
    }

    #[test]
    fn marketplace_cli_validates_endpoint_and_omits_blank_api_key() {
        for endpoint in ["", "   "] {
            let err = run_err(&marketplace_args(
                endpoint,
                None,
                false,
                MarketplaceAction::Workers {
                    action: MarketplaceWorkersAction::List,
                },
            ));
            assert!(err.contains("--endpoint must not be empty"), "{err}");
        }

        let response = serde_json::to_string(&WorkersPayload {
            workers: Vec::new(),
        })
        .unwrap();
        let server = MockServer::start(move |_| TestResponse::json(200, response.clone()));
        let endpoint = server.base_url();

        let blank_out = run_ok(&marketplace_args(
            &endpoint,
            Some("   "),
            false,
            MarketplaceAction::Workers {
                action: MarketplaceWorkersAction::List,
            },
        ));
        assert_eq!(blank_out.trim(), "0 worker(s)");

        let key_out = run_ok(&marketplace_args(
            &endpoint,
            Some(" secret "),
            false,
            MarketplaceAction::Workers {
                action: MarketplaceWorkersAction::List,
            },
        ));
        assert_eq!(key_out.trim(), "0 worker(s)");
        assert!(!key_out.contains("secret"), "API key must not be printed");

        let none_out = run_ok(&marketplace_args(
            &endpoint,
            None,
            false,
            MarketplaceAction::Workers {
                action: MarketplaceWorkersAction::List,
            },
        ));
        assert_eq!(none_out.trim(), "0 worker(s)");

        let requests = server.requests();
        assert_eq!(requests.len(), 3);
        assert_eq!(requests[0].header("authorization"), None);
        assert_eq!(requests[1].header("authorization"), Some("Bearer secret"));
        assert_eq!(requests[2].header("authorization"), None);
    }

    #[test]
    fn marketplace_cli_propagates_api_errors_without_leaking_api_key() {
        let server = MockServer::start(|_| {
            TestResponse::error(404, "not found: worker `missing` is not registered")
        });
        let err = run_err(&marketplace_args(
            &server.base_url(),
            Some("super-secret-key"),
            false,
            MarketplaceAction::Workers {
                action: MarketplaceWorkersAction::Deregister {
                    worker_id: "missing".to_owned(),
                },
            },
        ));
        assert!(
            err.contains("failed to deregister marketplace worker"),
            "{err}"
        );
        assert!(err.contains("is not registered"), "{err}");
        assert!(!err.contains("super-secret-key"), "{err}");
        let requests = server.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(
            requests[0].header("authorization"),
            Some("Bearer super-secret-key")
        );
    }
}
