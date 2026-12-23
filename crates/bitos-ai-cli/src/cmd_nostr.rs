//! `bitos-ai data nostr-sync` and `bitos-ai nostr dvm` command implementations.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use bitos_ai_data::{
    NostrCorpusCollector, NostrNoteRecord, ShardWriter, WebOfTrustGraph, WotConfig,
};
use bitos_ai_infer::{GenerationEngine, SamplingConfig};
use bitos_ai_net::nostr::{
    DvmKinds, DvmProvider, DvmTextRequest, GateDecision, GatePolicy, KIND_CASHU_NUTZAP,
    KIND_DVM_JOB_FEEDBACK, KIND_DVM_TEXT_GEN_REQUEST, KIND_DVM_TEXT_GEN_RESULT, KIND_ZAP_RECEIPT,
    NostrEvent, NostrFilter, NostrKeypair, ProviderGate, ReconnectPolicy, RelayPool,
    RelayTransport, WebSocketRelayTransport,
};
use bitos_ai_tokenizer::{ByteLevelTokenizer, SpecialTokenLookup, SpecialTokens};

/// Parse a comma-separated relay URL list, trimming whitespace and dropping empty entries.
fn parse_relays(relays: &str) -> Result<Vec<String>> {
    let urls: Vec<String> = relays
        .split(',')
        .map(str::trim)
        .filter(|url| !url.is_empty())
        .map(ToOwned::to_owned)
        .collect();
    if urls.is_empty() {
        bail!("at least one Nostr relay URL is required (comma-separated)");
    }
    Ok(urls)
}

const DEFAULT_RECONNECT_INITIAL_MS: u64 = 500;
const DEFAULT_RECONNECT_MAX_MS: u64 = 30_000;

/// Resolve and validate the relay reconnect backoff policy from CLI/config values.
fn resolve_reconnect_policy(initial: Option<u64>, max: Option<u64>) -> Result<ReconnectPolicy> {
    let initial_ms = initial.unwrap_or(DEFAULT_RECONNECT_INITIAL_MS);
    let max_ms = max.unwrap_or(DEFAULT_RECONNECT_MAX_MS);
    let policy = ReconnectPolicy::new(initial_ms, max_ms);
    policy.validate().with_context(|| {
        format!(
            "invalid reconnect policy (--reconnect-initial-ms={initial_ms}, --reconnect-max-ms={max_ms}; defaults {DEFAULT_RECONNECT_INITIAL_MS}/{DEFAULT_RECONNECT_MAX_MS} ms)"
        )
    })?;
    Ok(policy)
}

/// Resolve `--output` into a shard file path, creating missing parent directories.
fn resolve_shard_path(output: &Path) -> Result<PathBuf> {
    let is_bin = output
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("bin"));
    let shard_path = if is_bin {
        output.to_path_buf()
    } else {
        fs::create_dir_all(output)
            .with_context(|| format!("failed to create output directory {}", output.display()))?;
        output.join("shard.bin")
    };
    if let Some(parent) = shard_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create output directory {}", parent.display()))?;
    }
    Ok(shard_path)
}

/// Fetch public Nostr notes/articles, apply optional Web of Trust filtering, and write a shard.
pub fn run_nostr_sync(relays: &str, wot_seed: Option<&str>, output: &Path) -> Result<()> {
    let relay_urls = parse_relays(relays)?;
    let transport = WebSocketRelayTransport::new(relay_urls.clone())
        .context("failed to initialize Nostr WebSocket relay transport")?;
    let pool =
        RelayPool::new(relay_urls, transport).context("failed to initialize Nostr relay pool")?;

    let filter = NostrFilter {
        kinds: Some(vec![1, 3, 30023, 9735]),
        limit: Some(500),
        ..NostrFilter::default()
    };
    let events = pool
        .poll_unique(&filter)
        .context("failed to query Nostr events from relays")?;
    if events.is_empty() {
        bail!("no Nostr events were returned by the configured relays");
    }

    let mut notes = Vec::with_capacity(events.len());
    for event in &events {
        let raw = serde_json::to_string(event).context("failed to serialize Nostr event")?;
        if let Some(note) = NostrNoteRecord::from_relay_json("bitos-cli", &raw)
            .with_context(|| format!("failed to parse Nostr event {}", event.id))?
        {
            notes.push(note);
        }
    }

    let mut collector = if let Some(seed) = wot_seed.map(str::trim).filter(|s| !s.is_empty()) {
        let mut graph = WebOfTrustGraph::new([seed.to_owned()]);
        for note in &notes {
            graph.ingest_contact_list(note);
            graph.ingest_zap_receipt(note);
        }
        let wot_cfg = WotConfig::default();
        graph.recompute(&wot_cfg);
        NostrCorpusCollector::new("bitos-cli").with_wot(graph, wot_cfg)
    } else {
        NostrCorpusCollector::new("bitos-cli")
    };

    let mut kept: Vec<String> = Vec::new();
    for note in &notes {
        if let Some(record) = collector.ingest_note(note) {
            kept.push(record.text);
        }
    }

    let stats = collector.stats();
    if kept.is_empty() {
        bail!(
            "no Nostr notes were kept after filtering (events={}, kept={}, filtered_by_kind={}, filtered_by_wot={}, filtered_empty={})",
            stats.total_events,
            stats.kept_notes,
            stats.filtered_by_kind,
            stats.filtered_by_wot,
            stats.filtered_empty
        );
    }

    let shard_path = resolve_shard_path(output)?;
    let tokenizer = ByteLevelTokenizer::new();
    let eos_id = tokenizer.lookup_special_token(SpecialTokens::EOS);
    let provenance = format!(
        "source=nostr;relays={};wot={};license=unknown",
        relays,
        wot_seed.unwrap_or("none")
    );
    let meta = ShardWriter::write_from_docs(
        &shard_path,
        &provenance,
        &tokenizer,
        kept.iter().map(String::as_str),
        eos_id,
    )
    .with_context(|| format!("failed to write shard {}", shard_path.display()))?;

    println!("Relays: {relays}");
    println!("Events fetched: {}", events.len());
    println!("Notes kept: {}", kept.len());
    println!(
        "Filtered: kind={}, wot={}, empty={}",
        stats.filtered_by_kind, stats.filtered_by_wot, stats.filtered_empty
    );
    println!("Shard: {}", shard_path.display());
    println!("Tokens: {}", meta.token_count);
    println!("SHA-256: {}", meta.sha256_hex);
    Ok(())
}

fn resolve_dvm_kinds(
    kind_request: Option<u16>,
    kind_result: Option<u16>,
    kind_feedback: Option<u16>,
) -> Result<DvmKinds> {
    let request = kind_request.unwrap_or(KIND_DVM_TEXT_GEN_REQUEST);
    let result = kind_result.unwrap_or(KIND_DVM_TEXT_GEN_RESULT);
    let feedback = kind_feedback.unwrap_or(KIND_DVM_JOB_FEEDBACK);
    DvmKinds::new(request, result, feedback)
        .map_err(|err| anyhow::anyhow!("invalid DVM event kinds: {err}"))
}

fn parse_nsec_secret(raw: &str) -> Result<NostrKeypair> {
    NostrKeypair::from_nsec(raw).map_err(|_| {
        anyhow::anyhow!(
            "failed to parse provider Nostr key: expected a valid NIP-19 nsec1... secret key"
        )
    })
}

fn resolve_provider_keys(nsec: Option<&str>) -> Result<NostrKeypair> {
    if let Some(raw) = nsec.map(str::trim).filter(|s| !s.is_empty()) {
        return parse_nsec_secret(raw);
    }
    if let Some(raw) = std::env::var("BITOS_AI_NOSTR_NSEC")
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
    {
        return parse_nsec_secret(&raw);
    }
    Ok(NostrKeypair::generate_seeded(77))
}

fn build_provider_gate(
    pow_bits: u8,
    price_msats: u64,
    provider_pubkey: &str,
) -> Option<ProviderGate> {
    if pow_bits == 0 && price_msats == 0 {
        return None;
    }
    Some(ProviderGate::new(GatePolicy {
        provider_pubkey: provider_pubkey.to_owned(),
        min_pow_bits: (pow_bits > 0).then_some(u32::from(pow_bits)),
        min_payment_msats: price_msats,
        trusted_mints: Vec::new(),
    }))
}

fn evaluate_request_gate(
    gate: &mut ProviderGate,
    transport: &WebSocketRelayTransport,
    event: &NostrEvent,
    request_id: &str,
    provider_pubkey: &str,
) -> Result<GateDecision> {
    let payment_filter = NostrFilter {
        kinds: Some(vec![KIND_ZAP_RECEIPT, KIND_CASHU_NUTZAP]),
        e_tags: Some(vec![request_id.to_owned()]),
        p_tags: Some(vec![provider_pubkey.to_owned()]),
        limit: Some(1),
        ..NostrFilter::default()
    };
    let payment_events = transport.query(&payment_filter).unwrap_or_default();
    gate.evaluate(event, payment_events.first())
        .with_context(|| format!("failed to evaluate provider gate for DVM request {request_id}"))
}

fn reached_job_limit(handled: usize, max_jobs: Option<usize>) -> bool {
    max_jobs.is_some_and(|limit| handled >= limit)
}

fn wait_before_next_poll(poll_interval_ms: u64, continuous: bool) {
    let wait_ms = if poll_interval_ms > 0 {
        poll_interval_ms
    } else if continuous {
        250
    } else {
        0
    };
    if wait_ms > 0 {
        std::thread::sleep(Duration::from_millis(wait_ms));
    } else {
        std::thread::yield_now();
    }
}

/// Run a NIP-90 Nostr DVM AI provider node backed by the local demo model.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn run_nostr_dvm(
    relays: &str,
    nsec: Option<&str>,
    kind_request: Option<u16>,
    kind_result: Option<u16>,
    kind_feedback: Option<u16>,
    model: Option<&Path>,
    tokenizer: Option<&Path>,
    require_nip44: bool,
    pow_bits: u8,
    price_msats: u64,
    max_jobs: Option<usize>,
    poll_interval_ms: u64,
    reconnect_initial_ms: Option<u64>,
    reconnect_max_ms: Option<u64>,
) -> Result<()> {
    let reconnect_policy = resolve_reconnect_policy(reconnect_initial_ms, reconnect_max_ms)?;
    let kinds = resolve_dvm_kinds(kind_request, kind_result, kind_feedback)?;
    let relay_urls = parse_relays(relays)?;
    let provider_keys = resolve_provider_keys(nsec)?;
    let npub = provider_keys
        .npub()
        .context("failed to encode provider npub")?;
    let pubkey_hex = provider_keys.pubkey_hex();
    let model_label = model.map_or_else(
        || "bitos-nano-dvm".to_owned(),
        |path| path.display().to_string(),
    );

    println!("Nostr DVM provider starting");
    println!("  npub: {npub}");
    println!("  pubkey: {pubkey_hex}");
    println!("  relays: {}", relay_urls.join(","));
    println!(
        "  kinds: request={}, result={}, feedback={}",
        kinds.request, kinds.result, kinds.feedback
    );
    println!("  model: {model_label}");
    println!("  require_nip44: {require_nip44}");
    println!("  pow_bits: {pow_bits}");
    println!("  price_msats: {price_msats}");
    println!(
        "  max_jobs: {}",
        max_jobs.map_or_else(|| "unlimited".to_owned(), |limit| limit.to_string())
    );
    println!("  poll_interval_ms: {poll_interval_ms}");
    println!(
        "  reconnect_ms: initial={}, max={}",
        reconnect_policy.initial_delay_ms, reconnect_policy.max_delay_ms
    );

    let transport = WebSocketRelayTransport::new(relay_urls.clone())
        .context("failed to initialize Nostr WebSocket relay transport")?
        .with_reconnect_policy(reconnect_policy);
    let pool = RelayPool::new(relay_urls, transport.clone())
        .context("failed to initialize Nostr relay pool")?;
    let provider = DvmProvider::new(provider_keys.clone(), pool)
        .with_kinds(kinds)
        .with_require_nip44(require_nip44);

    let loaded = crate::model_io::load_local_model(model, tokenizer, "bitos-nano-dvm")?;
    let inference = loaded.inference_model();
    let engine = GenerationEngine::new(inference.as_ref(), &loaded.tokenizer);
    let mut gate = build_provider_gate(pow_bits, price_msats, &pubkey_hex);

    let mut handled = 0usize;
    let mut seen: HashSet<String> = HashSet::new();
    loop {
        if reached_job_limit(handled, max_jobs) {
            return Ok(());
        }

        let request_filter = NostrFilter {
            kinds: Some(vec![kinds.request]),
            ..NostrFilter::default()
        };
        let request_events = match transport.query(&request_filter) {
            Ok(events) => events,
            Err(err) if max_jobs.is_some() => {
                return Err(anyhow::Error::new(err)
                    .context("failed to query Nostr DVM request events from relay transport"));
            }
            Err(err) => {
                println!("Relay query error: {err}");
                wait_before_next_poll(poll_interval_ms, true);
                continue;
            }
        };

        for event in request_events {
            if !seen.insert(event.id.clone()) {
                continue;
            }
            let request = match DvmTextRequest::from_event_with_kind(&event, kinds.request) {
                Ok(request) => request,
                Err(err) => {
                    println!("Skipping invalid DVM request {}: {err}", event.id);
                    continue;
                }
            };

            if require_nip44 && !request.encrypted {
                println!(
                    "Rejected DVM request {}: provider requires NIP-44 encrypted requests",
                    request.event_id
                );
                handled += 1;
                if reached_job_limit(handled, max_jobs) {
                    return Ok(());
                }
                continue;
            }

            if let Some(gate) = gate.as_mut() {
                let decision = evaluate_request_gate(
                    gate,
                    &transport,
                    &event,
                    &request.event_id,
                    &pubkey_hex,
                )?;
                if let GateDecision::Rejected { reason } = decision {
                    println!("Rejected DVM request {}: {reason}", request.event_id);
                    handled += 1;
                    if reached_job_limit(handled, max_jobs) {
                        return Ok(());
                    }
                    continue;
                }
            }

            let output = provider
                .process_request(&request, |req| {
                    let max_tokens = req.max_tokens.unwrap_or(64).clamp(1, 256);
                    let sampling = SamplingConfig {
                        temperature: 0.0,
                        max_new_tokens: max_tokens,
                        ..SamplingConfig::default()
                    };
                    let generated = engine.generate(&req.prompt, &sampling)?;
                    Ok(generated.text)
                })
                .with_context(|| format!("failed to process DVM request {}", request.event_id))?;

            let requested_model = request.model.as_deref().unwrap_or(&model_label);
            println!(
                "Processed DVM request {} (client={}, model={}, output_chars={})",
                request.event_id,
                request.client_pubkey,
                requested_model,
                output.chars().count()
            );
            handled += 1;
            if reached_job_limit(handled, max_jobs) {
                return Ok(());
            }
        }

        wait_before_next_poll(poll_interval_ms, max_jobs.is_none());
    }
}

#[cfg(test)]
mod tests {
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::JoinHandle;
    use std::time::{SystemTime, UNIX_EPOCH};

    use bitos_ai_data::MmapShard;
    use bitos_ai_model::{ModelConfig, TransformerLM};
    use bitos_ai_net::nostr::keys::to_hex;
    use bitos_ai_net::nostr::{
        KIND_DVM_JOB_FEEDBACK, KIND_DVM_TEXT_GEN_RESULT, Nip44Cipher, leading_zero_bits,
        x25519_pubkey,
    };
    use bitos_ai_tokenizer::{BpeTokenizer, Tokenizer};
    use tungstenite::Message;

    use super::*;

    struct MockWsRelay {
        addr: SocketAddr,
        events: Arc<Mutex<Vec<NostrEvent>>>,
        stop: Arc<AtomicBool>,
        accept_handle: Option<JoinHandle<()>>,
        conn_handles: Arc<Mutex<Vec<JoinHandle<()>>>>,
    }

    impl MockWsRelay {
        fn start(initial: Vec<NostrEvent>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let addr = listener.local_addr().unwrap();
            let events = Arc::new(Mutex::new(initial));
            let stop = Arc::new(AtomicBool::new(false));
            let conn_handles: Arc<Mutex<Vec<JoinHandle<()>>>> = Arc::new(Mutex::new(Vec::new()));

            let store = Arc::clone(&events);
            let stop_flag = Arc::clone(&stop);
            let handles = Arc::clone(&conn_handles);
            let accept_handle = std::thread::spawn(move || {
                while !stop_flag.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((stream, _peer)) => {
                            let _ = stream.set_nonblocking(false);
                            let store = Arc::clone(&store);
                            let stop = Arc::clone(&stop_flag);
                            let handle = std::thread::spawn(move || {
                                handle_ws_connection(stream, &store, &stop);
                            });
                            if let Ok(mut conns) = handles.lock() {
                                conns.push(handle);
                            }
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
                events,
                stop,
                accept_handle: Some(accept_handle),
                conn_handles,
            }
        }

        fn url(&self) -> String {
            format!("ws://{}", self.addr)
        }

        fn events(&self) -> Vec<NostrEvent> {
            self.events.lock().unwrap().clone()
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
                Ok(Message::Text(text)) => {
                    handle_client_frame(text.as_str(), &mut ws, events);
                }
                Ok(Message::Close(_)) => {
                    let _ = ws.close(None);
                    let _ = ws.flush();
                    break;
                }
                Ok(
                    Message::Ping(_) | Message::Pong(_) | Message::Binary(_) | Message::Frame(_),
                ) => {}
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
                    .and_then(|value| serde_json::from_value::<NostrFilter>(value.clone()).ok())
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

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "bitos-cli-nostr-{}-{}-{}",
            label,
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn signed_event(
        keys: &NostrKeypair,
        kind: u16,
        tags: Vec<Vec<String>>,
        content: &str,
    ) -> NostrEvent {
        NostrEvent::new_signed(keys, kind, tags, content).unwrap()
    }

    #[test]
    fn nostr_sync_fetches_notes_filters_wot_and_writes_shard() {
        let dir = temp_dir("sync");
        let seed_keys = NostrKeypair::generate_seeded(101);
        let followed_keys = NostrKeypair::generate_seeded(102);
        let stranger_keys = NostrKeypair::generate_seeded(103);
        let seed_pubkey = seed_keys.pubkey_hex();
        let followed_pubkey = followed_keys.pubkey_hex();

        let seed_note = signed_event(
            &seed_keys,
            1,
            Vec::new(),
            "seed author text about local-first Rust AI",
        );
        let contact_list = signed_event(&seed_keys, 3, vec![vec!["p".into(), followed_pubkey]], "");
        let followed_note = signed_event(
            &followed_keys,
            1,
            Vec::new(),
            "followed author text about Nostr relays",
        );
        let stranger_note = signed_event(
            &stranger_keys,
            1,
            Vec::new(),
            "stranger spam content that should be filtered by web of trust",
        );

        let relay = MockWsRelay::start(vec![seed_note, contact_list, followed_note, stranger_note]);
        let url = relay.url();

        let out_no_wot = dir.join("no-wot");
        run_nostr_sync(&url, None, &out_no_wot).unwrap();
        let no_wot_path = out_no_wot.join("shard.bin");
        assert!(no_wot_path.exists());
        let no_wot_shard = MmapShard::open(&no_wot_path, true).unwrap();
        assert!(no_wot_shard.meta().token_count > 0);
        assert!(
            no_wot_shard
                .meta()
                .provenance
                .contains("source=nostr;relays=")
        );
        assert!(no_wot_shard.meta().provenance.contains("wot=none;"));
        assert!(no_wot_shard.meta().provenance.contains("license=unknown"));

        let out_wot = dir.join("wot");
        run_nostr_sync(&url, Some(seed_pubkey.as_str()), &out_wot).unwrap();
        let wot_path = out_wot.join("shard.bin");
        assert!(wot_path.exists());
        let wot_shard = MmapShard::open(&wot_path, true).unwrap();
        assert!(wot_shard.meta().token_count > 0);
        assert!(wot_shard.meta().token_count < no_wot_shard.meta().token_count);
        assert!(
            wot_shard
                .meta()
                .provenance
                .contains(&format!("wot={seed_pubkey};"))
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn nostr_sync_errors_on_invalid_relays_and_empty_relay() {
        let dir = temp_dir("sync-errors");
        let out = dir.join("out");
        assert!(run_nostr_sync("  ,  ", None, &out).is_err());
        assert!(run_nostr_sync("not-a-relay-url", None, &out).is_err());

        let relay = MockWsRelay::start(Vec::new());
        let err = run_nostr_sync(&relay.url(), None, &out).unwrap_err();
        assert!(err.to_string().contains("no Nostr events"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn nostr_dvm_processes_request_and_publishes_result() {
        let provider_keys = NostrKeypair::generate_seeded(701);
        let client_keys = NostrKeypair::generate_seeded(702);
        let provider_nsec = provider_keys.nsec().unwrap();
        let provider_pubkey = provider_keys.pubkey_hex();
        let client_pubkey = client_keys.pubkey_hex();

        let request = DvmTextRequest::build_event(
            &client_keys,
            "Hello DVM",
            Some("bitos-nano"),
            Some(4),
            Some(&provider_pubkey),
        )
        .unwrap();
        let request_id = request.id.clone();

        let relay = MockWsRelay::start(vec![request]);
        run_nostr_dvm(
            &relay.url(),
            Some(&provider_nsec),
            None,
            None,
            None,
            None,
            None,
            false,
            0,
            0,
            Some(1),
            0,
            None,
            None,
        )
        .unwrap();

        let events = relay.events();
        let feedbacks: Vec<&NostrEvent> = events
            .iter()
            .filter(|event| event.kind == KIND_DVM_JOB_FEEDBACK)
            .collect();
        assert_ne!(feedbacks.len(), 0);
        assert!(
            feedbacks
                .iter()
                .all(|event| event.first_tag_value("e") == Some(request_id.as_str()))
        );

        let results: Vec<&NostrEvent> = events
            .iter()
            .filter(|event| event.kind == KIND_DVM_TEXT_GEN_RESULT)
            .collect();
        assert_eq!(results.len(), 1);
        let result = results[0];
        assert_eq!(result.first_tag_value("e"), Some(request_id.as_str()));
        assert_eq!(result.first_tag_value("p"), Some(client_pubkey.as_str()));
        assert_ne!(result.content, "");
        assert!(result.verify_id().unwrap());
    }

    fn build_request_without_pow(
        client_keys: &NostrKeypair,
        prompt: &str,
        provider_pubkey: &str,
    ) -> NostrEvent {
        for variant in 0u32.. {
            let mut tags = vec![
                vec!["i".into(), prompt.into(), "text".into()],
                vec!["p".into(), provider_pubkey.into()],
                vec!["param".into(), "max_tokens".into(), "4".into()],
            ];
            if variant > 0 {
                tags.push(vec!["t".into(), format!("variant-{variant}")]);
            }
            let event =
                NostrEvent::new_signed(client_keys, KIND_DVM_TEXT_GEN_REQUEST, tags, "").unwrap();
            if leading_zero_bits(&event.id) == 0 {
                return event;
            }
        }
        unreachable!("at least one variant must have zero leading zero bits")
    }

    #[test]
    fn nostr_dvm_gate_rejects_unpaid_unmined_request_and_terminates() {
        let provider_keys = NostrKeypair::generate_seeded(801);
        let client_keys = NostrKeypair::generate_seeded(802);
        let provider_nsec = provider_keys.nsec().unwrap();
        let provider_pubkey = provider_keys.pubkey_hex();

        let request = build_request_without_pow(&client_keys, "Hello DVM", &provider_pubkey);
        let request_id = request.id.clone();

        let relay = MockWsRelay::start(vec![request]);
        run_nostr_dvm(
            &relay.url(),
            Some(&provider_nsec),
            None,
            None,
            None,
            None,
            None,
            false,
            1,
            0,
            Some(1),
            0,
            None,
            None,
        )
        .unwrap();

        let events = relay.events();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].id, request_id);
        assert!(
            events
                .iter()
                .all(|event| event.kind != KIND_DVM_TEXT_GEN_RESULT)
        );
    }

    #[test]
    fn nostr_dvm_require_nip44_rejects_plaintext_request_and_terminates() {
        let provider_keys = NostrKeypair::generate_seeded(811);
        let client_keys = NostrKeypair::generate_seeded(812);
        let provider_nsec = provider_keys.nsec().unwrap();
        let provider_pubkey = provider_keys.pubkey_hex();

        let request = DvmTextRequest::build_event(
            &client_keys,
            "plaintext prompt",
            Some("bitos-nano"),
            Some(4),
            Some(&provider_pubkey),
        )
        .unwrap();
        let request_id = request.id.clone();

        let relay = MockWsRelay::start(vec![request]);
        run_nostr_dvm(
            &relay.url(),
            Some(&provider_nsec),
            None,
            None,
            None,
            None,
            None,
            true,
            0,
            0,
            Some(1),
            0,
            None,
            None,
        )
        .unwrap();

        let events = relay.events();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].id, request_id);
        assert_eq!(events[0].kind, KIND_DVM_TEXT_GEN_REQUEST);
        assert!(
            events
                .iter()
                .all(|event| event.kind != KIND_DVM_JOB_FEEDBACK
                    && event.kind != KIND_DVM_TEXT_GEN_RESULT)
        );
    }

    #[test]
    fn nostr_dvm_processes_encrypted_request_and_publishes_ciphertext() {
        let provider_keys = NostrKeypair::generate_seeded(821);
        let client_keys = NostrKeypair::generate_seeded(822);
        let provider_nsec = provider_keys.nsec().unwrap();
        let provider_x25519_bytes = x25519_pubkey(&provider_keys);
        let provider_x25519_hex = to_hex(&provider_x25519_bytes);

        let request = DvmTextRequest::build_encrypted_event(
            &client_keys,
            &provider_x25519_hex,
            "SECRET PROMPT",
            Some("bitos-nano"),
            Some(4),
            Some(&provider_keys.pubkey_hex()),
        )
        .unwrap();

        let relay = MockWsRelay::start(vec![request]);
        run_nostr_dvm(
            &relay.url(),
            Some(&provider_nsec),
            None,
            None,
            None,
            None,
            None,
            true,
            0,
            0,
            Some(1),
            0,
            None,
            None,
        )
        .unwrap();

        let events = relay.events();
        let request_event = events
            .iter()
            .find(|event| event.kind == KIND_DVM_TEXT_GEN_REQUEST)
            .unwrap();
        assert!(!request_event.content.contains("SECRET PROMPT"));
        assert!(
            request_event
                .tags
                .iter()
                .flatten()
                .all(|value| !value.contains("SECRET PROMPT"))
        );

        let cipher = Nip44Cipher::between(&client_keys, &provider_x25519_bytes);
        let feedbacks: Vec<&NostrEvent> = events
            .iter()
            .filter(|event| event.kind == KIND_DVM_JOB_FEEDBACK)
            .collect();
        assert_ne!(feedbacks.len(), 0);
        for feedback in &feedbacks {
            assert!(!feedback.content.contains("SECRET PROMPT"));
            if !feedback.content.is_empty() {
                assert!(cipher.decrypt(&feedback.content).is_ok());
            }
        }

        let results: Vec<&NostrEvent> = events
            .iter()
            .filter(|event| event.kind == KIND_DVM_TEXT_GEN_RESULT)
            .collect();
        assert_eq!(results.len(), 1);
        let result = results[0];
        assert_eq!(result.first_tag_value("encrypted"), Some("nip44"));
        assert_eq!(
            result.first_tag_value("x25519"),
            Some(provider_x25519_hex.as_str())
        );
        assert_ne!(result.content, "");
        assert!(!result.content.contains("SECRET PROMPT"));
        let decrypted = cipher
            .decrypt(&result.content)
            .expect("encrypted DVM result must decrypt for the client");
        assert_ne!(decrypted, "");
    }

    #[test]
    fn nostr_dvm_errors_on_invalid_nsec_without_leaking_secret_and_invalid_relays() {
        let raw_nsec = "nsec1invalid";
        let err = run_nostr_dvm(
            "ws://127.0.0.1:1",
            Some(raw_nsec),
            None,
            None,
            None,
            None,
            None,
            false,
            0,
            0,
            Some(1),
            0,
            None,
            None,
        )
        .unwrap_err();
        let rendered = format!("{err:#}");
        assert!(!rendered.contains(raw_nsec));

        assert!(
            run_nostr_dvm(
                " , ",
                None,
                None,
                None,
                None,
                None,
                None,
                false,
                0,
                0,
                Some(1),
                0,
                None,
                None,
            )
            .unwrap_err()
            .to_string()
            .contains("relay")
        );
    }

    #[test]
    fn nostr_dvm_rejects_invalid_kinds_without_touching_network_or_leaking_secret() {
        let raw_nsec = "nsec1invalid";
        let cases = [
            (Some(0), Some(6100), Some(7100), "nonzero"),
            (Some(5100), Some(0), Some(7100), "nonzero"),
            (Some(5100), Some(6100), Some(0), "nonzero"),
            (Some(5100), Some(5100), Some(7100), "distinct"),
            (Some(5100), Some(6100), Some(5100), "distinct"),
            (Some(5100), Some(6100), Some(6100), "distinct"),
            // Mixing an override with default kinds must also reject duplicates.
            (Some(6050), None, None, "distinct"),
        ];
        for (request, result, feedback, needle) in cases {
            let err = run_nostr_dvm(
                " , ",
                Some(raw_nsec),
                request,
                result,
                feedback,
                None,
                None,
                false,
                0,
                0,
                Some(1),
                0,
                None,
                None,
            )
            .unwrap_err();
            let rendered = format!("{err:#}");
            assert!(
                rendered.contains("DVM event kinds"),
                "kinds={request:?}/{result:?}/{feedback:?}: {rendered}"
            );
            assert!(
                rendered.contains(needle),
                "kinds={request:?}/{result:?}/{feedback:?}: {rendered}"
            );
            assert!(!rendered.contains(raw_nsec));
            assert!(!rendered.to_lowercase().contains("relay"));
        }
    }

    #[test]
    fn nostr_dvm_uses_custom_kinds_end_to_end() {
        const CUSTOM_REQUEST: u16 = 5100;
        const CUSTOM_RESULT: u16 = 6100;
        const CUSTOM_FEEDBACK: u16 = 7100;

        let provider_keys = NostrKeypair::generate_seeded(831);
        let client_keys = NostrKeypair::generate_seeded(832);
        let provider_nsec = provider_keys.nsec().unwrap();
        let provider_pubkey = provider_keys.pubkey_hex();
        let client_pubkey = client_keys.pubkey_hex();

        let request = DvmTextRequest::build_event_with_kind(
            &client_keys,
            "Hello custom DVM",
            Some("bitos-nano"),
            Some(4),
            Some(&provider_pubkey),
            CUSTOM_REQUEST,
        )
        .unwrap();
        let request_id = request.id.clone();

        let relay = MockWsRelay::start(vec![request]);
        run_nostr_dvm(
            &relay.url(),
            Some(&provider_nsec),
            Some(CUSTOM_REQUEST),
            Some(CUSTOM_RESULT),
            Some(CUSTOM_FEEDBACK),
            None,
            None,
            false,
            0,
            0,
            Some(1),
            0,
            None,
            None,
        )
        .unwrap();

        let events = relay.events();
        assert_eq!(
            events
                .iter()
                .filter(|event| event.kind == CUSTOM_REQUEST)
                .count(),
            1
        );

        let feedbacks: Vec<&NostrEvent> = events
            .iter()
            .filter(|event| event.kind == CUSTOM_FEEDBACK)
            .collect();
        assert!(feedbacks.len() >= 2);
        assert!(
            feedbacks
                .iter()
                .all(|event| event.first_tag_value("e") == Some(request_id.as_str()))
        );

        let results: Vec<&NostrEvent> = events
            .iter()
            .filter(|event| event.kind == CUSTOM_RESULT)
            .collect();
        assert_eq!(results.len(), 1);
        let result = results[0];
        assert_eq!(result.first_tag_value("e"), Some(request_id.as_str()));
        assert_eq!(result.first_tag_value("p"), Some(client_pubkey.as_str()));
        assert_ne!(result.content, "");
        assert!(result.verify_id().unwrap());
        let partial = feedbacks
            .iter()
            .find(|event| event.first_tag_value("status") == Some("partial"))
            .expect("custom feedback must include a partial status update");
        assert_eq!(partial.content, result.content);

        assert!(
            events.iter().all(|event| {
                event.kind != KIND_DVM_JOB_FEEDBACK && event.kind != KIND_DVM_TEXT_GEN_RESULT
            }),
            "custom kinds must not emit default DVM feedback/result kinds"
        );
    }

    #[test]
    fn reconnect_policy_resolves_defaults_and_custom_values() {
        let default = resolve_reconnect_policy(None, None).unwrap();
        assert_eq!(default.initial_delay_ms, 500);
        assert_eq!(default.max_delay_ms, 30_000);

        let initial_only = resolve_reconnect_policy(Some(250), None).unwrap();
        assert_eq!(initial_only.initial_delay_ms, 250);
        assert_eq!(initial_only.max_delay_ms, 30_000);

        let custom = resolve_reconnect_policy(Some(10), Some(40)).unwrap();
        assert_eq!(custom.initial_delay_ms, 10);
        assert_eq!(custom.max_delay_ms, 40);
    }

    #[test]
    fn reconnect_policy_rejects_invalid_values() {
        let err = resolve_reconnect_policy(Some(0), None).unwrap_err();
        let rendered = format!("{err:#}");
        assert!(rendered.contains("reconnect initial delay must be > 0"));
        assert!(rendered.contains("--reconnect-initial-ms=0"));
        assert!(rendered.contains("--reconnect-max-ms=30000"));

        let err = resolve_reconnect_policy(Some(100), Some(50)).unwrap_err();
        let rendered = format!("{err:#}");
        assert!(rendered.contains("reconnect max delay must be >= initial delay"));
        assert!(rendered.contains("--reconnect-initial-ms=100"));
        assert!(rendered.contains("--reconnect-max-ms=50"));
    }

    #[test]
    fn nostr_dvm_rejects_invalid_reconnect_values_before_network_or_secret_handling() {
        let raw_nsec = "nsec1invalidsecretvalue";
        let err = run_nostr_dvm(
            " , ",
            Some(raw_nsec),
            None,
            None,
            None,
            None,
            None,
            false,
            0,
            0,
            Some(1),
            0,
            Some(0),
            None,
        )
        .unwrap_err();
        let rendered = format!("{err:#}");
        assert!(rendered.contains("--reconnect-initial-ms=0"));
        assert!(rendered.contains("--reconnect-max-ms=30000"));
        assert!(!rendered.contains(raw_nsec));
        assert!(!rendered.to_lowercase().contains("relay"));

        let err = run_nostr_dvm(
            "ws://127.0.0.1:1",
            Some(raw_nsec),
            None,
            None,
            None,
            None,
            None,
            false,
            0,
            0,
            Some(1),
            0,
            Some(100),
            Some(50),
        )
        .unwrap_err();
        let rendered = format!("{err:#}");
        assert!(rendered.contains("--reconnect-initial-ms=100"));
        assert!(rendered.contains("--reconnect-max-ms=50"));
        assert!(!rendered.contains(raw_nsec));
    }

    #[test]
    fn nostr_dvm_accepts_explicit_tokenizer_path() {
        let dir = temp_dir("dvm-tokenizer");
        let config = ModelConfig {
            vocab_size: 256,
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 32,
            rope_theta: 50_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        let model = TransformerLM::new(config.clone(), 7).unwrap();
        let model_path = dir.join("model.safetensors");
        let mut metadata = std::collections::BTreeMap::new();
        config.insert_safetensors_metadata(&mut metadata).unwrap();
        model.save_safetensors(&model_path, &metadata).unwrap();

        let bpe = BpeTokenizer::from_merges(Vec::new(), Vec::new()).unwrap();
        assert_eq!(bpe.vocab_size(), config.vocab_size);
        let tokenizer_path = dir.join("custom-tokenizer.json");
        bpe.save_json(&tokenizer_path).unwrap();

        let provider_keys = NostrKeypair::generate_seeded(841);
        let provider_secret = provider_keys.nsec().unwrap();

        // Without the explicit tokenizer, the loader has no matching tokenizer
        // file and rejects the 256-vocab model.
        let err = run_nostr_dvm(
            "ws://127.0.0.1:1",
            Some(&provider_secret),
            None,
            None,
            None,
            Some(&model_path),
            None,
            false,
            0,
            0,
            Some(0),
            0,
            None,
            None,
        )
        .unwrap_err();
        let rendered = format!("{err:#}");
        assert!(
            rendered.contains("vocab_size"),
            "unexpected error: {rendered}"
        );

        // Passing the explicit tokenizer path loads the matching model and exits
        // immediately because `max_jobs = Some(0)`.
        run_nostr_dvm(
            "ws://127.0.0.1:1",
            Some(&provider_secret),
            None,
            None,
            None,
            Some(&model_path),
            Some(&tokenizer_path),
            false,
            0,
            0,
            Some(0),
            0,
            None,
            None,
        )
        .unwrap();

        let _ = fs::remove_dir_all(&dir);
    }
}
