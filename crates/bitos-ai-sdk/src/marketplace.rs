//! Typed Marketplace HTTP client methods and DTOs for [`ServerClient`] (T-11.2, T-11.4).
//!
//! Wraps the `/v1/marketplace/*` routes exposed by `bitos-ai-api` using typed DTOs
//! and the shared marketplace domain types from `bitos-ai-net`.

use std::collections::BTreeMap;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{SdkError, SdkResult};
use crate::http::ServerClient;

pub use bitos_ai_net::marketplace::{
    EscrowEntry, EscrowState, JobAssignment, JobRequirements, MarketplaceJobRequest, PaymentRail,
    PricingUnit, SERVICE_DATA_RELAY, SERVICE_EMBEDDING, SERVICE_FILE_TRANSFORM,
    SERVICE_GENERAL_COMPUTE, SERVICE_IMAGE_GEN, SERVICE_IOT_SENSOR, SERVICE_LLM_INFERENCE,
    SERVICE_OCR, SERVICE_SCRAPE, SERVICE_TRANSCRIBE, ServiceMode, ServicePricing, SettlementRecord,
    SplitParticipant, SplitSettlement, SplitShare, TokenEstimate, WorkerProfile, WorkerStatus,
};

/// Response for `GET /v1/marketplace/jobs`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarketplaceJobs {
    /// Active job assignments awaiting completion, failure, or cancellation.
    pub active: Vec<JobAssignment>,
    /// Completed job settlement records.
    pub settlements: Vec<SettlementRecord>,
}

/// Response for `POST /v1/marketplace/jobs`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarketplaceJobReceipt {
    /// Selected worker assignment for the job.
    pub assignment: JobAssignment,
    /// Escrow ledger entry holding the job budget.
    pub escrow: EscrowEntry,
}

/// Response for `POST /v1/marketplace/escrow/deposit`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarketplaceDeposit {
    /// Requester whose escrow balance was credited.
    pub owner_id: String,
    /// Total available escrow balance in millisatoshis after the deposit.
    pub available_msats: u64,
}

/// Response for `POST /v1/marketplace/tick`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarketplaceTick {
    /// Workers marked offline during this tick.
    pub offline_workers: Vec<String>,
    /// Escrow entries refunded because they exceeded the escrow timeout.
    pub refunded_escrows: Vec<EscrowEntry>,
}

/// Response wrapper for `GET /v1/marketplace/workers`.
#[derive(Debug, Deserialize)]
struct WorkersResponse {
    workers: Vec<WorkerProfile>,
}

/// Request body for `POST /v1/marketplace/jobs/{job_id}/complete`.
#[derive(Debug, Serialize)]
struct CompleteJobRequest<'a> {
    actual_cost_msats: u64,
    actual_latency_ms: f64,
    settlement_ref: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    now_ms: Option<u64>,
}

/// Request body for `POST /v1/marketplace/jobs/{job_id}/fail`.
#[derive(Debug, Serialize)]
struct FailJobRequest<'a> {
    reason: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    actual_latency_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    now_ms: Option<u64>,
}

/// Request body for `POST /v1/marketplace/jobs/{job_id}/cancel`.
#[derive(Debug, Serialize)]
struct CancelJobRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    now_ms: Option<u64>,
}

/// Request body for `POST /v1/marketplace/escrow/deposit`.
#[derive(Debug, Serialize)]
struct DepositRequest<'a> {
    owner_id: &'a str,
    rail: &'a PaymentRail,
    amount_msats: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    now_ms: Option<u64>,
}

/// Request body for `POST /v1/marketplace/tick`.
#[derive(Debug, Serialize)]
struct TickRequest {
    #[serde(rename = "heartbeat_timeout_ms")]
    heartbeat_timeout: u64,
    #[serde(rename = "escrow_timeout_ms")]
    escrow_timeout: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    now_ms: Option<u64>,
}

/// Percent-encode one URL path segment, rejecting empty and dot-only segments.
///
/// Bytes outside the RFC 3986 unreserved set (`ALPHA`, `DIGIT`, `-`, `.`, `_`, `~`) are
/// encoded as uppercase `%XX` escapes so identifiers cannot escape their route segment.
pub(crate) fn encode_path_segment(segment: &str) -> SdkResult<String> {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    if segment.trim().is_empty() {
        return Err(SdkError::InvalidInput(
            "path segment identifier must not be empty".to_owned(),
        ));
    }
    if segment == "." || segment == ".." {
        return Err(SdkError::InvalidInput(
            "path segment identifier must not be '.' or '..'".to_owned(),
        ));
    }
    let mut encoded = String::with_capacity(segment.len());
    for byte in segment.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            encoded.push(char::from(byte));
        } else {
            encoded.push('%');
            encoded.push(char::from(HEX[usize::from(byte >> 4)]));
            encoded.push(char::from(HEX[usize::from(byte & 0x0F)]));
        }
    }
    Ok(encoded)
}

impl ServerClient {
    /// Send a request and deserialize the JSON response body.
    fn send_marketplace_json<T: DeserializeOwned>(
        &self,
        method: &str,
        path: &str,
        body: Option<&[u8]>,
    ) -> SdkResult<T> {
        let raw = self.send_request(method, path, body, "application/json")?;
        Ok(serde_json::from_slice(&raw)?)
    }

    /// List all registered marketplace workers (`GET /v1/marketplace/workers`).
    pub fn marketplace_workers(&mut self) -> SdkResult<Vec<WorkerProfile>> {
        let response: WorkersResponse =
            self.send_marketplace_json("GET", "/v1/marketplace/workers", None)?;
        Ok(response.workers)
    }

    /// Register or update a worker profile (`POST /v1/marketplace/workers`).
    pub fn marketplace_register_worker(
        &mut self,
        profile: &WorkerProfile,
    ) -> SdkResult<WorkerProfile> {
        let body = serde_json::to_vec(profile)?;
        self.send_marketplace_json("POST", "/v1/marketplace/workers", Some(&body))
    }

    /// Deregister a worker profile (`DELETE /v1/marketplace/workers/{worker_id}`).
    pub fn marketplace_deregister_worker(&mut self, worker_id: &str) -> SdkResult<WorkerProfile> {
        let path = format!(
            "/v1/marketplace/workers/{}",
            encode_path_segment(worker_id)?
        );
        self.send_marketplace_json("DELETE", &path, None)
    }

    /// List active job assignments and completed settlements (`GET /v1/marketplace/jobs`).
    pub fn marketplace_jobs(&mut self) -> SdkResult<MarketplaceJobs> {
        self.send_marketplace_json("GET", "/v1/marketplace/jobs", None)
    }

    /// Submit a job for scheduling and escrow locking (`POST /v1/marketplace/jobs`).
    ///
    /// The request fields are flattened at the top level with optional `now_ms`.
    pub fn marketplace_submit_job(
        &mut self,
        request: &MarketplaceJobRequest,
        now_ms: Option<u64>,
    ) -> SdkResult<MarketplaceJobReceipt> {
        let Value::Object(mut payload) = serde_json::to_value(request)? else {
            return Err(SdkError::Protocol(
                "marketplace job request did not serialize to a JSON object".to_owned(),
            ));
        };
        if let Some(now_ms) = now_ms {
            payload.insert("now_ms".to_owned(), Value::from(now_ms));
        }
        let body = serde_json::to_vec(&Value::Object(payload))?;
        self.send_marketplace_json("POST", "/v1/marketplace/jobs", Some(&body))
    }

    /// Complete an active job (`POST /v1/marketplace/jobs/{job_id}/complete`).
    pub fn marketplace_complete_job(
        &mut self,
        job_id: &str,
        actual_cost_msats: u64,
        actual_latency_ms: f64,
        settlement_ref: &str,
        now_ms: Option<u64>,
    ) -> SdkResult<SettlementRecord> {
        let path = format!(
            "/v1/marketplace/jobs/{}/complete",
            encode_path_segment(job_id)?
        );
        let body = serde_json::to_vec(&CompleteJobRequest {
            actual_cost_msats,
            actual_latency_ms,
            settlement_ref,
            now_ms,
        })?;
        self.send_marketplace_json("POST", &path, Some(&body))
    }

    /// Fail an active job and refund its escrow (`POST /v1/marketplace/jobs/{job_id}/fail`).
    pub fn marketplace_fail_job(
        &mut self,
        job_id: &str,
        reason: &str,
        actual_latency_ms: Option<f64>,
        now_ms: Option<u64>,
    ) -> SdkResult<EscrowEntry> {
        let path = format!("/v1/marketplace/jobs/{}/fail", encode_path_segment(job_id)?);
        let body = serde_json::to_vec(&FailJobRequest {
            reason,
            actual_latency_ms,
            now_ms,
        })?;
        self.send_marketplace_json("POST", &path, Some(&body))
    }

    /// Cancel an active job and refund its escrow (`POST /v1/marketplace/jobs/{job_id}/cancel`).
    pub fn marketplace_cancel_job(
        &mut self,
        job_id: &str,
        now_ms: Option<u64>,
    ) -> SdkResult<EscrowEntry> {
        let path = format!(
            "/v1/marketplace/jobs/{}/cancel",
            encode_path_segment(job_id)?
        );
        let body = serde_json::to_vec(&CancelJobRequest { now_ms })?;
        self.send_marketplace_json("POST", &path, Some(&body))
    }

    /// Settle an active escrow across multiple recipients
    /// (`POST /v1/marketplace/jobs/{job_id}/split-settle`).
    pub fn marketplace_split_settle(
        &mut self,
        job_id: &str,
        actual_cost_msats: u64,
        participants: &[SplitParticipant],
        zap_tips: &BTreeMap<String, u64>,
        settlement_ref: &str,
        now_ms: Option<u64>,
    ) -> SdkResult<SplitSettlement> {
        let path = format!(
            "/v1/marketplace/jobs/{}/split-settle",
            encode_path_segment(job_id)?
        );
        let body = serde_json::to_vec(&serde_json::json!({
            "actual_cost_msats": actual_cost_msats,
            "participants": participants,
            "zap_tips": zap_tips,
            "settlement_ref": settlement_ref,
            "now_ms": now_ms,
        }))?;
        self.send_marketplace_json("POST", &path, Some(&body))
    }

    /// Credit a requester's escrow balance (`POST /v1/marketplace/escrow/deposit`).
    pub fn marketplace_deposit(
        &mut self,
        owner_id: &str,
        rail: &PaymentRail,
        amount_msats: u64,
        now_ms: Option<u64>,
    ) -> SdkResult<MarketplaceDeposit> {
        let body = serde_json::to_vec(&DepositRequest {
            owner_id,
            rail,
            amount_msats,
            now_ms,
        })?;
        self.send_marketplace_json("POST", "/v1/marketplace/escrow/deposit", Some(&body))
    }

    /// Advance marketplace logical time (`POST /v1/marketplace/tick`).
    pub fn marketplace_tick(
        &mut self,
        heartbeat_timeout_ms: u64,
        escrow_timeout_ms: u64,
        now_ms: Option<u64>,
    ) -> SdkResult<MarketplaceTick> {
        let body = serde_json::to_vec(&TickRequest {
            heartbeat_timeout: heartbeat_timeout_ms,
            escrow_timeout: escrow_timeout_ms,
            now_ms,
        })?;
        self.send_marketplace_json("POST", "/v1/marketplace/tick", Some(&body))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::{ErrorKind, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::Duration;

    use serde::Deserialize;
    use serde_json::json;

    use super::*;

    const TEST_MODEL: &str = "bitos-nano-test";

    /// Captured HTTP request recorded by [`MockServer`].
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

    /// Canned JSON response produced by a [`MockServer`] handler.
    struct TestResponse {
        status: u16,
        body: String,
        content_type: &'static str,
    }

    impl TestResponse {
        fn json(status: u16, body: String) -> Self {
            Self {
                status,
                body,
                content_type: "application/json",
            }
        }

        fn json_value<T: Serialize>(status: u16, value: &T) -> Self {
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

    /// Multi-connection local HTTP server for marketplace client tests.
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
                        Err(err) if err.kind() == ErrorKind::WouldBlock => {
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

    /// Handle one accepted connection: read one request, record it, and reply once.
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
            "HTTP/1.1 {} Status\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            response.status,
            response.content_type,
            payload.len()
        );
        let mut out = head.into_bytes();
        out.extend_from_slice(payload);
        let _ = stream.write_all(&out);
        let _ = stream.flush();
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

    #[derive(Serialize)]
    struct WorkersPayload {
        workers: Vec<WorkerProfile>,
    }

    #[derive(Serialize)]
    struct DepositReply {
        owner_id: String,
        available_msats: u64,
    }

    #[derive(Serialize)]
    struct ReceiptReply {
        assignment: JobAssignment,
        escrow: EscrowEntry,
    }

    /// Minimal in-memory marketplace API double used by lifecycle tests.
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
                ("POST", "/v1/marketplace/workers") => self.register(request),
                ("GET", "/v1/marketplace/jobs") => {
                    let active: Vec<JobAssignment> = self.active.values().cloned().collect();
                    let settlements = self.settlements.clone();
                    TestResponse::json_value(
                        200,
                        &MarketplaceJobs {
                            active,
                            settlements,
                        },
                    )
                }
                ("POST", "/v1/marketplace/escrow/deposit") => self.deposit(request),
                ("POST", "/v1/marketplace/jobs") => self.submit(request),
                ("POST", path) if path.starts_with("/v1/marketplace/jobs/") => {
                    self.handle_job_action(path, request)
                }
                ("DELETE", path) if path.starts_with("/v1/marketplace/workers/") => {
                    self.deregister(path)
                }
                _ => TestResponse::error(404, "not found"),
            }
        }

        fn register(&mut self, request: &CapturedRequest) -> TestResponse {
            let Ok(profile) = serde_json::from_slice::<WorkerProfile>(&request.body) else {
                return TestResponse::error(400, "bad request: malformed worker profile");
            };
            self.workers
                .insert(profile.worker_id.clone(), profile.clone());
            TestResponse::json_value(200, &profile)
        }

        fn deregister(&mut self, path: &str) -> TestResponse {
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
            if job.job_id.trim().is_empty() {
                return TestResponse::error(400, "bad request: job_id must not be empty");
            }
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
            if !self.active.contains_key(job_id) {
                return TestResponse::error(
                    404,
                    &format!("not found: job `{job_id}` is not active"),
                );
            }
            let Ok(payload) = serde_json::from_slice::<CompletePayload>(&request.body) else {
                return TestResponse::error(400, "bad request: malformed completion");
            };
            if payload.settlement_ref.trim().is_empty() {
                return TestResponse::error(400, "bad request: settlement_ref must not be empty");
            }
            if !payload.actual_latency_ms.is_finite() || payload.actual_latency_ms < 0.0 {
                return TestResponse::error(400, "bad request: invalid actual_latency_ms");
            }
            let Some(assignment) = self.active.remove(job_id) else {
                return TestResponse::error(
                    404,
                    &format!("not found: job `{job_id}` is not active"),
                );
            };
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
            if payload.reason.trim().is_empty() {
                return TestResponse::error(400, "bad request: reason must not be empty");
            }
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

    fn worker_profile(worker_id: &str, updated_at_ms: u64) -> WorkerProfile {
        WorkerProfile {
            worker_id: worker_id.to_owned(),
            models: vec![TEST_MODEL.to_owned()],
            quantizations: vec!["q8".to_owned()],
            vram_mb: 8_192,
            ram_mb: 16_384,
            compute_score: 80.0,
            latency_ms: 200.0,
            price_msats_per_1k_tokens: 100,
            payment_rails: vec![PaymentRail::Lightning],
            status: WorkerStatus::Available,
            updated_at_ms,
            reliability_bps: 9_000,
            service_types: vec![SERVICE_LLM_INFERENCE.to_owned()],
            mode: ServiceMode::Paid,
            pricing: ServicePricing::per_1k_tokens(100),
            hardware_class: "cpu-x86".to_owned(),
        }
    }

    fn job_request(job_id: &str, max_budget_msats: u64) -> MarketplaceJobRequest {
        MarketplaceJobRequest {
            job_id: job_id.to_owned(),
            requester_id: "requester".to_owned(),
            requirements: JobRequirements {
                model: TEST_MODEL.to_owned(),
                quantization: Some("q8".to_owned()),
                min_vram_mb: 4_096,
                max_latency_ms: Some(1_000),
                max_price_msats_per_1k_tokens: Some(200),
                min_compute_score: Some(20.0),
            },
            tokens: TokenEstimate {
                input_tokens: 1_000,
                max_output_tokens: 1_000,
            },
            max_budget_msats,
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

    fn start_marketplace_server() -> (MockServer, Arc<Mutex<MockMarketplace>>) {
        let state = Arc::new(Mutex::new(MockMarketplace::default()));
        let server_state = Arc::clone(&state);
        let server = MockServer::start(move |request| server_state.lock().unwrap().handle(request));
        (server, state)
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn marketplace_full_lifecycle_round_trip() {
        let (server, _state) = start_marketplace_server();
        let mut client = ServerClient::new(server.base_url()).with_api_key("marketplace-key");
        let profile = worker_profile("worker-1", 1_000);

        assert_eq!(
            client.marketplace_register_worker(&profile).unwrap(),
            profile
        );
        let workers = client.marketplace_workers().unwrap();
        assert_eq!(workers, vec![profile.clone()]);

        let deposit = client
            .marketplace_deposit("requester", &PaymentRail::Lightning, 10_000, Some(900))
            .unwrap();
        assert_eq!(
            deposit,
            MarketplaceDeposit {
                owner_id: "requester".to_owned(),
                available_msats: 10_000,
            }
        );

        let request = job_request("job-1", 1_000);
        let receipt = client
            .marketplace_submit_job(&request, Some(1_000))
            .unwrap();
        assert_eq!(receipt.assignment.job_id, "job-1");
        assert_eq!(receipt.assignment.worker_id, "worker-1");
        assert_eq!(receipt.assignment.quoted_cost_msats, 200);
        assert_eq!(receipt.assignment.payment_rail, PaymentRail::Lightning);
        assert_eq!(receipt.escrow.job_id, "job-1");
        assert_eq!(receipt.escrow.state, EscrowState::Held);
        assert_eq!(receipt.escrow.locked_msats, 200);

        let jobs = client.marketplace_jobs().unwrap();
        assert_eq!(jobs.active, vec![receipt.assignment.clone()]);
        assert_eq!(jobs.settlements, Vec::<SettlementRecord>::new());

        let settlement = client
            .marketplace_complete_job("job-1", 200, 150.0, "zap-receipt-1", Some(1_500))
            .unwrap();
        assert_eq!(settlement.job_id, "job-1");
        assert_eq!(settlement.requester_id, "requester");
        assert_eq!(settlement.worker_id, "worker-1");
        assert_eq!(settlement.settled_msats, 200);
        assert_eq!(settlement.proof_reference, "zap-receipt-1");
        assert_eq!(settlement.settled_at_ms, 1_500);

        let jobs = client.marketplace_jobs().unwrap();
        assert_eq!(jobs.active, Vec::<JobAssignment>::new());
        assert_eq!(jobs.settlements, vec![settlement]);

        let removed = client.marketplace_deregister_worker("worker-1").unwrap();
        assert_eq!(removed, profile);

        let requests = server.requests();
        assert_eq!(requests.len(), 8);
        for request in &requests {
            assert_eq!(
                request.header("authorization"),
                Some("Bearer marketplace-key")
            );
            assert_eq!(request.header("accept"), Some("application/json"));
        }

        // 0: register worker
        assert_eq!(requests[0].method, "POST");
        assert_eq!(requests[0].path, "/v1/marketplace/workers");
        assert_eq!(requests[0].header("content-type"), Some("application/json"));
        let body = requests[0].json_body();
        assert_eq!(body["worker_id"], "worker-1");
        assert_eq!(body["models"], json!([TEST_MODEL]));
        assert_eq!(body["payment_rails"], json!(["Lightning"]));
        assert_eq!(body["status"], "Available");
        assert_eq!(body["updated_at_ms"], 1_000);

        // 1: list workers
        assert_eq!(requests[1].method, "GET");
        assert_eq!(requests[1].path, "/v1/marketplace/workers");
        assert_eq!(requests[1].body, Vec::<u8>::new());

        // 2: deposit
        assert_eq!(requests[2].method, "POST");
        assert_eq!(requests[2].path, "/v1/marketplace/escrow/deposit");
        let body = requests[2].json_body();
        assert_eq!(body["owner_id"], "requester");
        assert_eq!(body["rail"], "Lightning");
        assert_eq!(body["amount_msats"], 10_000);
        assert_eq!(body["now_ms"], 900);

        // 3: submit job with flattened fields and explicit now_ms
        assert_eq!(requests[3].method, "POST");
        assert_eq!(requests[3].path, "/v1/marketplace/jobs");
        let body = requests[3].json_body();
        assert!(body.get("request").is_none());
        assert_eq!(body["job_id"], "job-1");
        assert_eq!(body["requester_id"], "requester");
        assert_eq!(body["requirements"]["model"], TEST_MODEL);
        assert_eq!(body["requirements"]["quantization"], "q8");
        assert_eq!(body["tokens"]["input_tokens"], 1_000);
        assert_eq!(body["tokens"]["max_output_tokens"], 1_000);
        assert_eq!(body["max_budget_msats"], 1_000);
        assert_eq!(body["payment_rail"], "Lightning");
        assert_eq!(body["max_wait_ms"], 5_000);
        assert_eq!(body["created_at_ms"], 500);
        assert_eq!(body["now_ms"], 1_000);

        // 4: list jobs (active)
        assert_eq!(requests[4].method, "GET");
        assert_eq!(requests[4].path, "/v1/marketplace/jobs");

        // 5: complete job
        assert_eq!(requests[5].method, "POST");
        assert_eq!(requests[5].path, "/v1/marketplace/jobs/job-1/complete");
        let body = requests[5].json_body();
        assert_eq!(body["actual_cost_msats"], 200);
        assert_eq!(body["actual_latency_ms"], 150.0);
        assert_eq!(body["settlement_ref"], "zap-receipt-1");
        assert_eq!(body["now_ms"], 1_500);

        // 6: list jobs (settlement)
        assert_eq!(requests[6].method, "GET");
        assert_eq!(requests[6].path, "/v1/marketplace/jobs");

        // 7: deregister worker
        assert_eq!(requests[7].method, "DELETE");
        assert_eq!(requests[7].path, "/v1/marketplace/workers/worker-1");
        assert_eq!(requests[7].body, Vec::<u8>::new());
    }

    #[test]
    fn marketplace_submit_job_omits_now_ms_when_none() {
        let escrow = escrow_entry("job-1");
        let receipt = MarketplaceJobReceipt {
            assignment: JobAssignment {
                job_id: "job-1".to_owned(),
                worker_id: "worker-1".to_owned(),
                quoted_cost_msats: 200,
                payment_rail: PaymentRail::Lightning,
                estimated_latency_ms: 200.0,
                composite_score: 0.5,
                alternatives: Vec::new(),
            },
            escrow,
        };
        let response_body = serde_json::to_string(&receipt).unwrap();
        let server = MockServer::start(move |_| TestResponse::json(200, response_body.clone()));
        let mut client = ServerClient::new(server.base_url());

        let request = job_request("job-1", 1_000);
        assert_eq!(
            client.marketplace_submit_job(&request, None).unwrap(),
            receipt
        );

        let requests = server.requests();
        assert_eq!(requests.len(), 1);
        let body = requests[0].json_body();
        assert!(body.get("now_ms").is_none());
        assert!(body.get("request").is_none());
        assert_eq!(body["job_id"], "job-1");
        assert_eq!(body["payment_rail"], "Lightning");
    }

    #[test]
    fn marketplace_fail_and_cancel_requests_and_responses() {
        let (server, _state) = start_marketplace_server();
        let mut client = ServerClient::new(server.base_url());
        assert_eq!(
            client
                .marketplace_register_worker(&worker_profile("worker-1", 0))
                .unwrap()
                .worker_id,
            "worker-1"
        );
        client
            .marketplace_deposit("requester", &PaymentRail::Lightning, 10_000, Some(0))
            .unwrap();

        client
            .marketplace_submit_job(&job_request("job-fail", 1_000), Some(0))
            .unwrap();
        let failed = client
            .marketplace_fail_job("job-fail", "worker timeout", Some(300.0), Some(100))
            .unwrap();
        assert_eq!(failed.job_id, "job-fail");
        assert_eq!(failed.state, EscrowState::Refunded);
        assert_eq!(failed.settled_msats, 0);
        assert_eq!(failed.locked_msats, 200);
        assert_eq!(
            failed.settlement_ref.as_deref(),
            Some("refund:worker timeout")
        );

        client
            .marketplace_submit_job(&job_request("job-fail-2", 1_000), Some(200))
            .unwrap();
        let failed_plain = client
            .marketplace_fail_job("job-fail-2", "worker crashed", None, Some(300))
            .unwrap();
        assert_eq!(failed_plain.job_id, "job-fail-2");
        assert_eq!(
            failed_plain.settlement_ref.as_deref(),
            Some("refund:worker crashed")
        );

        client
            .marketplace_submit_job(&job_request("job-cancel", 1_000), Some(400))
            .unwrap();
        let cancelled = client.marketplace_cancel_job("job-cancel", None).unwrap();
        assert_eq!(cancelled.job_id, "job-cancel");
        assert_eq!(cancelled.state, EscrowState::Refunded);
        assert_eq!(
            cancelled.settlement_ref.as_deref(),
            Some("refund:cancelled")
        );

        client
            .marketplace_submit_job(&job_request("job-cancel-2", 1_000), Some(500))
            .unwrap();
        let cancelled_now = client
            .marketplace_cancel_job("job-cancel-2", Some(600))
            .unwrap();
        assert_eq!(cancelled_now.job_id, "job-cancel-2");
        assert_eq!(
            cancelled_now.settlement_ref.as_deref(),
            Some("refund:cancelled")
        );

        let requests = server.requests();
        let fail_request = requests
            .iter()
            .find(|request| request.path == "/v1/marketplace/jobs/job-fail/fail")
            .unwrap();
        assert_eq!(fail_request.method, "POST");
        assert_eq!(
            fail_request.header("content-type"),
            Some("application/json")
        );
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
        assert_eq!(body["now_ms"], 300);

        let cancel_request = requests
            .iter()
            .find(|request| request.path == "/v1/marketplace/jobs/job-cancel/cancel")
            .unwrap();
        assert_eq!(cancel_request.method, "POST");
        assert_eq!(
            cancel_request.header("content-type"),
            Some("application/json")
        );
        assert_eq!(cancel_request.body.as_slice(), b"{}");

        let cancel_now_request = requests
            .iter()
            .find(|request| request.path == "/v1/marketplace/jobs/job-cancel-2/cancel")
            .unwrap();
        assert_eq!(cancel_now_request.json_body(), json!({"now_ms": 600}));
    }

    #[test]
    fn marketplace_tick_maps_request_and_response() {
        let tick = MarketplaceTick {
            offline_workers: vec!["worker-1".to_owned()],
            refunded_escrows: vec![escrow_entry("job-tick")],
        };
        let response_body = serde_json::to_string(&tick).unwrap();
        let server = MockServer::start(move |_| TestResponse::json(200, response_body.clone()));
        let mut client = ServerClient::new(server.base_url());

        let outcome = client.marketplace_tick(1_000, 2_000, Some(5_000)).unwrap();
        assert_eq!(outcome, tick);
        let outcome_without_now = client.marketplace_tick(1_000, 2_000, None).unwrap();
        assert_eq!(outcome_without_now, tick);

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
        assert_eq!(
            requests[1].json_body(),
            json!({
                "heartbeat_timeout_ms": 1_000,
                "escrow_timeout_ms": 2_000,
            })
        );
    }

    #[test]
    fn marketplace_http_errors_propagate_without_leaking_api_key() {
        let server = MockServer::start(|_| {
            TestResponse::error(
                400,
                "bad request: worker `bad` must advertise at least one non-empty model",
            )
        });
        let mut client = ServerClient::new(server.base_url()).with_api_key("super-secret-key");
        let err = client
            .marketplace_register_worker(&worker_profile("bad", 0))
            .unwrap_err();
        match err {
            SdkError::HttpStatus { status, message } => {
                assert_eq!(status, 400);
                assert!(
                    message.contains("must advertise at least one non-empty model"),
                    "message was: {message}"
                );
                assert!(!message.contains("super-secret-key"));
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert_eq!(server.requests().len(), 1);
        drop(server);

        let server = MockServer::start(|_| {
            TestResponse::error(404, "not found: worker `missing` is not registered")
        });
        let mut client = ServerClient::new(server.base_url());
        let err = client.marketplace_deregister_worker("missing").unwrap_err();
        match err {
            SdkError::HttpStatus { status, message } => {
                assert_eq!(status, 404);
                assert!(
                    message.contains("is not registered"),
                    "message was: {message}"
                );
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert_eq!(server.requests().len(), 1);
        drop(server);

        let server =
            MockServer::start(|_| TestResponse::error(401, "unauthorized: missing bearer API key"));
        let mut client = ServerClient::new(server.base_url()).with_api_key("another-secret-key");
        let err = client.marketplace_workers().unwrap_err();
        match err {
            SdkError::HttpStatus { status, message } => {
                assert_eq!(status, 401);
                assert!(message.contains("unauthorized"), "message was: {message}");
                assert!(!message.contains("another-secret-key"));
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert_eq!(server.requests().len(), 1);
    }

    #[test]
    fn marketplace_rejects_empty_and_dot_only_ids_before_network() {
        let mut client = ServerClient::new("http://127.0.0.1:1");
        for id in ["", "   ", ".", ".."] {
            assert!(matches!(
                client.marketplace_deregister_worker(id).unwrap_err(),
                SdkError::InvalidInput(_)
            ));
            assert!(matches!(
                client
                    .marketplace_complete_job(id, 200, 10.0, "ref", None)
                    .unwrap_err(),
                SdkError::InvalidInput(_)
            ));
            assert!(matches!(
                client
                    .marketplace_fail_job(id, "reason", None, None)
                    .unwrap_err(),
                SdkError::InvalidInput(_)
            ));
            assert!(matches!(
                client.marketplace_cancel_job(id, None).unwrap_err(),
                SdkError::InvalidInput(_)
            ));
        }
    }

    #[test]
    fn marketplace_encodes_path_segments_for_ids_with_reserved_characters() {
        let profile = worker_profile("worker/with space?x", 0);
        let profile_body = serde_json::to_string(&profile).unwrap();
        let escrow_body = serde_json::to_string(&escrow_entry("job-id")).unwrap();
        let server = MockServer::start(move |request| {
            if request.path.contains("/workers/") {
                TestResponse::json(200, profile_body.clone())
            } else {
                TestResponse::json(200, escrow_body.clone())
            }
        });
        let mut client = ServerClient::new(server.base_url());

        let removed = client
            .marketplace_deregister_worker("worker/with space?x")
            .unwrap();
        assert_eq!(removed.worker_id, "worker/with space?x");
        let entry = client
            .marketplace_cancel_job("../job id", Some(10))
            .unwrap();
        assert_eq!(entry.state, EscrowState::Refunded);

        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].method, "DELETE");
        assert_eq!(
            requests[0].path,
            "/v1/marketplace/workers/worker%2Fwith%20space%3Fx"
        );
        assert_eq!(requests[1].method, "POST");
        assert_eq!(
            requests[1].path,
            "/v1/marketplace/jobs/..%2Fjob%20id/cancel"
        );
        assert_eq!(requests[1].json_body(), json!({"now_ms": 10}));
    }

    #[test]
    fn encode_path_segment_escapes_reserved_and_non_ascii_bytes() {
        assert_eq!(
            encode_path_segment("worker-1_ok.profile~x").unwrap(),
            "worker-1_ok.profile~x"
        );
        assert_eq!(
            encode_path_segment("a b/c?d#e%f").unwrap(),
            "a%20b%2Fc%3Fd%23e%25f"
        );
        assert_eq!(encode_path_segment("é").unwrap(), "%C3%A9");
        assert_eq!(encode_path_segment("../job").unwrap(), "..%2Fjob");
        assert!(matches!(
            encode_path_segment("").unwrap_err(),
            SdkError::InvalidInput(_)
        ));
        assert!(matches!(
            encode_path_segment("   ").unwrap_err(),
            SdkError::InvalidInput(_)
        ));
        assert!(matches!(
            encode_path_segment(".").unwrap_err(),
            SdkError::InvalidInput(_)
        ));
        assert!(matches!(
            encode_path_segment("..").unwrap_err(),
            SdkError::InvalidInput(_)
        ));
    }
}
