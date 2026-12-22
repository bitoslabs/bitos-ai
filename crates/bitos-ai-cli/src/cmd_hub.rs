//! `bitos-ai hub publish|search|pull|verify` command implementations (T-11.1).
//!
//! Exposes the decentralized Model & Dataset Hub client end-to-end: artifact
//! files are uploaded to a Blossom blob server, indexed by a signed kind `31995`
//! Nostr manifest event, and pulled/verified back by ID, `id@version`, or SHA-256.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::fs;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail};
use bitos_ai_net::nostr::{
    BlossomClient, HttpBlossomTransport, HubArtifactKind, HubArtifactManifest, HubClient, HubQuery,
    NostrKeypair, PulledArtifact, RelayPool, WebSocketRelayTransport,
};
use bitos_ai_store::{ImportRequest, Store};

use crate::cli::{HubKindArg, HubPublishArgs, HubPullArgs, HubSearchArgs, HubVerifyArgs};
use crate::download::{
    artifact_file_url, download_resumable, primary_weights_file, sanitize_model_id, tokenizer_file,
};

pub(crate) type LiveHubClient = HubClient<WebSocketRelayTransport, HttpBlossomTransport>;

/// Relay-only operations (search) never touch Blossom; an inert placeholder endpoint
/// satisfies the generic [`HubClient`] type without opening any network connection.
const SEARCH_PLACEHOLDER_BLOSSOM: &str = "http://127.0.0.1:1";

struct PreparedFile {
    name: String,
    mime: &'static str,
    bytes: Vec<u8>,
}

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

/// Trim and validate a Blossom server URL.
fn parse_blossom(blossom: &str) -> Result<String> {
    let trimmed = blossom.trim();
    if trimmed.is_empty() {
        bail!("a Blossom server URL is required");
    }
    Ok(trimmed.to_owned())
}

/// Parse a comma-separated list, trimming whitespace and dropping empty entries.
fn parse_csv_list(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

fn parse_nsec_secret(raw: &str) -> Result<NostrKeypair> {
    NostrKeypair::from_nsec(raw).map_err(|_| {
        anyhow::anyhow!(
            "failed to parse publisher Nostr key: expected a valid NIP-19 nsec1... secret key"
        )
    })
}

fn resolve_publisher_keys(nsec: Option<&str>) -> Result<NostrKeypair> {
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

const fn hub_kind_from_arg(kind: HubKindArg) -> HubArtifactKind {
    match kind {
        HubKindArg::Model => HubArtifactKind::Model,
        HubKindArg::LoraAdapter => HubArtifactKind::LoraAdapter,
        HubKindArg::Dataset => HubArtifactKind::Dataset,
        HubKindArg::Tokenizer => HubArtifactKind::Tokenizer,
    }
}

fn infer_mime_type(path: &Path) -> &'static str {
    let Some(ext) = path.extension().and_then(OsStr::to_str) else {
        return "application/octet-stream";
    };
    if ext.eq_ignore_ascii_case("json") {
        "application/json"
    } else if ext.eq_ignore_ascii_case("txt") {
        "text/plain"
    } else if ext.eq_ignore_ascii_case("md") {
        "text/markdown"
    } else if ext.eq_ignore_ascii_case("parquet") {
        "application/vnd.apache.parquet"
    } else {
        "application/octet-stream"
    }
}

fn require_non_empty(field: &str, value: &str) -> Result<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        bail!("--{field} must not be empty");
    }
    Ok(trimmed.to_owned())
}

fn prepare_publish_files(paths: &[PathBuf]) -> Result<Vec<PreparedFile>> {
    if paths.is_empty() {
        bail!("at least one --file path is required");
    }
    let mut seen = HashSet::new();
    let mut prepared = Vec::with_capacity(paths.len());
    for path in paths {
        let Some(name) = path.file_name().and_then(OsStr::to_str) else {
            bail!("file path {} must have a UTF-8 file name", path.display());
        };
        if name.is_empty() || name == "." || name == ".." {
            bail!("file path {} has an invalid file name", path.display());
        }
        let owned_name = name.to_owned();
        if !seen.insert(owned_name.clone()) {
            bail!("duplicate file name `{name}`: each --file must have a unique file name");
        }
        let bytes =
            fs::read(path).with_context(|| format!("failed to read file {}", path.display()))?;
        prepared.push(PreparedFile {
            name: owned_name,
            mime: infer_mime_type(path),
            bytes,
        });
    }
    Ok(prepared)
}

pub(crate) fn connect_hub(relays: &str, blossom: &str) -> Result<LiveHubClient> {
    let relay_urls = parse_relays(relays)?;
    let blossom_url = parse_blossom(blossom)?;
    let transport = WebSocketRelayTransport::new(relay_urls.clone())
        .context("failed to initialize Nostr WebSocket relay transport")?;
    let pool =
        RelayPool::new(relay_urls, transport).context("failed to initialize Nostr relay pool")?;
    let blossom_transport = HttpBlossomTransport::new(blossom_url)
        .context("failed to initialize Blossom HTTP transport")?;
    Ok(HubClient::new(pool, BlossomClient::new(blossom_transport)))
}

fn connect_search_hub(relays: &str) -> Result<LiveHubClient> {
    connect_hub(relays, SEARCH_PLACEHOLDER_BLOSSOM)
}

fn publish_artifact(args: &HubPublishArgs) -> Result<HubArtifactManifest> {
    let id = require_non_empty("id", &args.id)?;
    let version = require_non_empty("version", &args.version)?;
    let license = require_non_empty("license", &args.license)?;
    let provenance = require_non_empty("provenance", &args.provenance)?;
    let prepared = prepare_publish_files(&args.files)?;
    let keys = resolve_publisher_keys(args.nsec.as_deref())?;

    let manifest = HubArtifactManifest {
        id,
        kind: hub_kind_from_arg(args.kind),
        version,
        license,
        provenance,
        languages: parse_csv_list(&args.languages),
        tags: parse_csv_list(&args.tags),
        files: Vec::new(),
        publisher_pubkey: String::new(),
        updated_at: 0,
    };

    let client = connect_hub(&args.relays, &args.blossom)?;
    let payloads: Vec<(&str, &str, &[u8])> = prepared
        .iter()
        .map(|file| (file.name.as_str(), file.mime, file.bytes.as_slice()))
        .collect();
    let published = client
        .publish(&keys, manifest, &payloads)
        .context("failed to publish Hub artifact")?;
    published
        .validate()
        .context("published Hub manifest failed validation")?;
    Ok(published)
}

fn write_json_pretty<T: serde::Serialize>(path: &Path, value: &T) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(value)
        .with_context(|| format!("failed to serialize JSON for {}", path.display()))?;
    fs::write(path, format!("{json}\n"))
        .with_context(|| format!("failed to write {}", path.display()))?;
    Ok(())
}

fn print_manifest_files(manifest: &HubArtifactManifest) {
    for file in &manifest.files {
        println!(
            "  - {} sha256={} size={} bytes",
            file.filename, file.sha256, file.size_bytes
        );
    }
}

/// Publish artifact files to Blossom and advertise the manifest on Nostr relays.
pub fn run_hub_publish(args: &HubPublishArgs) -> Result<()> {
    let published = publish_artifact(args)?;
    if let Some(path) = &args.manifest {
        write_json_pretty(path, &published)?;
    }
    println!(
        "Published Hub artifact: {}@{} [{}]",
        published.id,
        published.version,
        published.kind.as_str()
    );
    println!("  publisher: {}", published.publisher_pubkey);
    println!("  license: {}", published.license);
    println!("  files: {}", published.files.len());
    print_manifest_files(&published);
    if let Some(path) = &args.manifest {
        println!("  manifest: {}", path.display());
    }
    Ok(())
}

fn non_empty_option(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(ToOwned::to_owned)
}

fn build_hub_query(args: &HubSearchArgs) -> HubQuery {
    HubQuery {
        kind: args.kind.map(hub_kind_from_arg),
        id_contains: non_empty_option(args.id.as_deref()),
        language: non_empty_option(args.language.as_deref()),
        license: non_empty_option(args.license.as_deref()),
        sha256: non_empty_option(args.sha256.as_deref()),
        tag: non_empty_option(args.tag.as_deref()),
    }
}

fn search_artifacts(args: &HubSearchArgs) -> Result<Vec<HubArtifactManifest>> {
    let client = connect_search_hub(&args.relays)?;
    let query = build_hub_query(args);
    client
        .search(&query)
        .context("failed to search Hub artifacts from relays")
}

/// Search Hub manifests on Nostr relays and print results as JSON or a summary table.
pub fn run_hub_search(args: &HubSearchArgs) -> Result<()> {
    let results = search_artifacts(args)?;
    if args.json {
        let json = serde_json::to_string_pretty(&results)
            .context("failed to serialize Hub search results")?;
        println!("{json}");
        return Ok(());
    }
    println!("{} artifact(s)", results.len());
    for manifest in &results {
        println!(
            "{}@{} [{}] license={} files={}",
            manifest.id,
            manifest.version,
            manifest.kind.as_str(),
            manifest.license,
            manifest.files.len()
        );
    }
    Ok(())
}

/// Validate that a manifest-supplied filename is exactly one safe path component.
fn validate_safe_file_name(name: &str) -> Result<()> {
    let unsafe_name = name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
        || Path::new(name).is_absolute();
    if unsafe_name {
        bail!("unsafe filename in Hub manifest: refusing to write artifact files");
    }
    let mut components = Path::new(name).components();
    let single_normal = matches!(
        components.next(),
        Some(Component::Normal(part)) if part == OsStr::new(name)
    ) && components.next().is_none();
    if !single_normal {
        bail!("unsafe filename in Hub manifest: refusing to write artifact files");
    }
    Ok(())
}

/// Validate all manifest filenames (safety + uniqueness) and file byte sizes before writing.
fn validate_pulled_artifact(pulled: &PulledArtifact) -> Result<()> {
    if pulled.files.len() != pulled.manifest.files.len() {
        bail!("downloaded file count does not match Hub manifest");
    }
    for (idx, (name, _)) in pulled.files.iter().enumerate() {
        let entry = &pulled.manifest.files[idx];
        if entry.filename != *name {
            bail!("downloaded file order does not match Hub manifest");
        }
        validate_safe_file_name(name)?;
    }
    let mut seen = HashSet::new();
    for (name, _) in &pulled.files {
        if !seen.insert(name.as_str()) {
            bail!("duplicate filename in Hub manifest: refusing to write artifact files");
        }
    }
    for (idx, (name, bytes)) in pulled.files.iter().enumerate() {
        let entry = &pulled.manifest.files[idx];
        let actual = bytes.len() as u64;
        if actual != entry.size_bytes {
            bail!(
                "size mismatch for Hub artifact file `{name}`: expected {} bytes, got {actual}",
                entry.size_bytes
            );
        }
    }
    Ok(())
}

fn pull_verified_artifact(relays: &str, blossom: &str, id_or_hash: &str) -> Result<PulledArtifact> {
    let client = connect_hub(relays, blossom)?;
    let pulled = client
        .pull_verified(id_or_hash)
        .with_context(|| format!("failed to pull and verify Hub artifact `{id_or_hash}`"))?;
    validate_pulled_artifact(&pulled)?;
    Ok(pulled)
}

/// Locate a Hub manifest by id, `id@version`, or any file SHA-256.
pub(crate) fn find_hub_manifest(
    client: &LiveHubClient,
    target: &str,
) -> Result<HubArtifactManifest> {
    let manifests = client
        .search(&HubQuery::default())
        .context("failed to query Hub manifests from relays")?;
    manifests
        .into_iter()
        .find(|manifest| {
            manifest.id == target
                || format!("{}@{}", manifest.id, manifest.version) == target
                || manifest.files.iter().any(|file| file.sha256 == target)
        })
        .ok_or_else(|| anyhow::anyhow!("Hub artifact `{target}` not found on relays"))
}

fn validate_manifest_files(manifest: &HubArtifactManifest) -> Result<()> {
    let mut seen = HashSet::new();
    for file in &manifest.files {
        validate_safe_file_name(&file.filename)?;
        if !seen.insert(file.filename.as_str()) {
            bail!("duplicate filename in Hub manifest: refusing to write artifact files");
        }
    }
    Ok(())
}

/// Pull and SHA-256-verify all artifact files, writing them into `--output` or `--install`.
pub fn run_hub_pull(args: &HubPullArgs) -> Result<()> {
    let store = Store::resolve();
    run_hub_pull_with_store(args, &store)
}

fn is_integrity_failure(err: &anyhow::Error) -> bool {
    err.downcast_ref::<bitos_ai_store::StoreError>()
        .is_some_and(|store_err| {
            matches!(
                store_err,
                bitos_ai_store::StoreError::ChecksumMismatch { .. }
                    | bitos_ai_store::StoreError::SizeMismatch { .. }
            )
        })
}

fn resolve_pull_destination(
    args: &HubPullArgs,
    store: &Store,
    manifest: &HubArtifactManifest,
) -> Result<(PathBuf, Option<String>)> {
    if args.install {
        store
            .paths()
            .ensure_layout()
            .context("failed to initialize local store")?;
        let id = sanitize_model_id(&manifest.id);
        match manifest.kind {
            HubArtifactKind::Model => Ok((store.paths().models_dir().join(&id), Some(id))),
            HubArtifactKind::LoraAdapter => Ok((store.paths().adapters_dir().join(&id), None)),
            other => bail!(
                "--install supports model and lora_adapter artifacts, got `{}`",
                other.as_str()
            ),
        }
    } else {
        Ok((
            args.output
                .clone()
                .ok_or_else(|| anyhow::anyhow!("missing --output"))?,
            None,
        ))
    }
}

fn download_manifest_files(
    manifest: &HubArtifactManifest,
    blossom: &str,
    dest_dir: &Path,
    dest_existed: bool,
) -> Result<u64> {
    let mut resumed_bytes = 0u64;
    for file in &manifest.files {
        let url = artifact_file_url(file, blossom)?;
        let dest = dest_dir.join(&file.filename);
        let outcome = match download_resumable(&dest, &url, &file.sha256, Some(file.size_bytes)) {
            Ok(outcome) => outcome,
            Err(err) => {
                if !dest_existed && is_integrity_failure(&err) {
                    let _ = fs::remove_dir_all(dest_dir);
                }
                return Err(err);
            }
        };
        if outcome.resumed_from > 0 && outcome.resumed_from < file.size_bytes {
            resumed_bytes = resumed_bytes.saturating_add(outcome.resumed_from);
        }
    }
    Ok(resumed_bytes)
}

fn run_hub_pull_with_store(args: &HubPullArgs, store: &Store) -> Result<()> {
    let target = args.id_or_hash.trim();
    if target.is_empty() {
        bail!("--id-or-hash must not be empty");
    }
    if args.install && args.output.is_some() {
        bail!("pass either --output or --install, not both");
    }
    if !args.install && args.output.is_none() {
        bail!("--output <DIR> or --install is required");
    }

    let client = connect_hub(&args.relays, &args.blossom)?;
    let manifest = find_hub_manifest(&client, target)?;
    validate_manifest_files(&manifest)?;
    let (dest_dir, install_id) = resolve_pull_destination(args, store, &manifest)?;
    let resumed_bytes =
        download_manifest_files(&manifest, &args.blossom, &dest_dir, dest_dir.exists())?;

    let mut installed = None;
    if let Some(id) = install_id
        && let Some(weights) = primary_weights_file(&manifest)
    {
        let weights_path = dest_dir.join(&weights.filename);
        let tokenizer_path = tokenizer_file(&manifest).map(|file| dest_dir.join(&file.filename));
        let entry = store
            .import_file(
                &weights_path,
                ImportRequest {
                    id,
                    version: Some(manifest.version.clone()),
                    architecture: None,
                    license: Some(manifest.license.clone()),
                    provenance: Some(manifest.provenance.clone()),
                    tokenizer_path,
                    quantization: None,
                    format: None,
                    source: Some("hub".to_owned()),
                    tags: manifest.tags.clone(),
                    overwrite: true,
                },
            )
            .context("failed to register pulled model in local store")?;
        installed = Some(entry);
    }

    if let Some(path) = &args.manifest {
        write_json_pretty(path, &manifest)?;
    }
    println!(
        "Pulled Hub artifact: {}@{} [{}]",
        manifest.id,
        manifest.version,
        manifest.kind.as_str()
    );
    println!("  publisher: {}", manifest.publisher_pubkey);
    println!("  license: {}", manifest.license);
    println!("  files: {}", manifest.files.len());
    print_manifest_files(&manifest);
    println!("  output: {}", dest_dir.display());
    if resumed_bytes > 0 {
        println!("  resumed: {resumed_bytes} bytes reused from .part files");
    }
    if let Some(entry) = &installed {
        println!("  installed: {} -> {}", entry.id, entry.sha256);
    }
    if let Some(path) = &args.manifest {
        println!("  manifest: {}", path.display());
    }
    Ok(())
}

/// Verify a Hub artifact's file SHA-256 hashes without writing any artifact files.
pub fn run_hub_verify(args: &HubVerifyArgs) -> Result<()> {
    let pulled = pull_verified_artifact(&args.relays, &args.blossom, &args.id_or_hash)?;
    if let Some(path) = &args.manifest {
        write_json_pretty(path, &pulled.manifest)?;
    }
    println!(
        "Verified Hub artifact: {}@{} [{}]",
        pulled.manifest.id,
        pulled.manifest.version,
        pulled.manifest.kind.as_str()
    );
    println!("  publisher: {}", pulled.manifest.publisher_pubkey);
    println!("  license: {}", pulled.manifest.license);
    println!("  files: {}", pulled.files.len());
    for (idx, (name, bytes)) in pulled.files.iter().enumerate() {
        let entry = &pulled.manifest.files[idx];
        println!(
            "  - {name} sha256={} size={} bytes",
            entry.sha256,
            bytes.len()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::JoinHandle;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use bitos_ai_net::nostr::{
        ArtifactFile, KIND_HUB_MANIFEST, NostrEvent, NostrFilter, sha256_hex,
    };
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

    struct MockBlossomServer {
        addr: SocketAddr,
        blobs: Arc<Mutex<HashMap<String, Vec<u8>>>>,
        stop: Arc<AtomicBool>,
        accept_handle: Option<JoinHandle<()>>,
        conn_handles: Arc<Mutex<Vec<JoinHandle<()>>>>,
    }

    impl MockBlossomServer {
        fn start() -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let addr = listener.local_addr().unwrap();
            let blobs = Arc::new(Mutex::new(HashMap::new()));
            let stop = Arc::new(AtomicBool::new(false));
            let conn_handles: Arc<Mutex<Vec<JoinHandle<()>>>> = Arc::new(Mutex::new(Vec::new()));

            let store = Arc::clone(&blobs);
            let stop_flag = Arc::clone(&stop);
            let handles = Arc::clone(&conn_handles);
            let accept_handle = std::thread::spawn(move || {
                while !stop_flag.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((stream, _peer)) => {
                            let _ = stream.set_nonblocking(false);
                            let store = Arc::clone(&store);
                            let handle = std::thread::spawn(move || {
                                handle_blossom_connection(stream, &store);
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
                blobs,
                stop,
                accept_handle: Some(accept_handle),
                conn_handles,
            }
        }

        fn url(&self) -> String {
            format!("http://{}", self.addr)
        }

        fn blobs(&self) -> HashMap<String, Vec<u8>> {
            self.blobs.lock().unwrap().clone()
        }

        fn seed_blob(&self, bytes: &[u8]) -> String {
            let sha = sha256_hex(bytes);
            self.blobs
                .lock()
                .unwrap()
                .insert(sha.clone(), bytes.to_vec());
            sha
        }

        fn corrupt_blob(&self, sha: &str) {
            if let Some(bytes) = self.blobs.lock().unwrap().get_mut(sha)
                && let Some(first) = bytes.first_mut()
            {
                *first ^= 0xFF;
            }
        }
    }

    impl Drop for MockBlossomServer {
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

    fn handle_blossom_connection(stream: TcpStream, blobs: &Arc<Mutex<HashMap<String, Vec<u8>>>>) {
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
        let mut reader = BufReader::new(stream);
        let mut request_line = String::new();
        if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
            return;
        }
        let mut parts = request_line.split_whitespace();
        let method = parts.next().unwrap_or("").to_owned();
        let path = parts.next().unwrap_or("").to_owned();

        let mut content_length = 0usize;
        let mut sha_header: Option<String> = None;
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).unwrap_or(0);
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((name, value)) = line.split_once(':') {
                let value = value.trim();
                if name.trim().eq_ignore_ascii_case("content-length") {
                    content_length = value.parse().unwrap_or(0);
                } else if name.trim().eq_ignore_ascii_case("x-sha-256") {
                    sha_header = Some(value.to_owned());
                }
            }
        }

        let (status, response_body) = if method == "PUT" && path == "/upload" {
            let mut body = vec![0u8; content_length];
            if reader.read_exact(&mut body).is_err() {
                return;
            }
            if let Some(sha) = sha_header {
                if let Ok(mut store) = blobs.lock() {
                    store.insert(sha, body);
                }
                ("HTTP/1.1 200 OK", Vec::new())
            } else {
                ("HTTP/1.1 400 Bad Request", Vec::new())
            }
        } else if method == "GET" && path.len() > 1 {
            let stored = {
                let Ok(store) = blobs.lock() else {
                    return;
                };
                store.get(path.trim_start_matches('/')).cloned()
            };
            match stored {
                Some(bytes) => ("HTTP/1.1 200 OK", bytes),
                None => ("HTTP/1.1 404 Not Found", Vec::new()),
            }
        } else {
            ("HTTP/1.1 404 Not Found", Vec::new())
        };

        let head = format!(
            "{status}\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            response_body.len()
        );
        let stream = reader.get_mut();
        let _ = stream.write_all(head.as_bytes());
        let _ = stream.write_all(&response_body);
        let _ = stream.flush();
    }

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "bitos-cli-hub-{}-{}-{}",
            label,
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn search_with(
        relays: &str,
        configure: impl FnOnce(&mut HubSearchArgs),
    ) -> Vec<HubArtifactManifest> {
        let mut args = HubSearchArgs {
            relays: relays.to_owned(),
            kind: None,
            id: None,
            language: None,
            license: None,
            sha256: None,
            tag: None,
            json: false,
        };
        configure(&mut args);
        search_artifacts(&args).unwrap()
    }

    fn assert_search_behavior(relay_url: &str, model_sha: &str) {
        assert_eq!(search_with(relay_url, |_| {}).len(), 1);
        assert_eq!(
            search_with(relay_url, |a| a.kind = Some(HubKindArg::Model)).len(),
            1
        );
        assert_eq!(
            search_with(relay_url, |a| a.kind = Some(HubKindArg::Dataset)).len(),
            0
        );
        assert_eq!(
            search_with(relay_url, |a| a.language = Some("th".to_owned())).len(),
            1
        );
        assert_eq!(
            search_with(relay_url, |a| a.language = Some("lo".to_owned())).len(),
            0
        );
        assert_eq!(
            search_with(relay_url, |a| a.tag = Some("edge".to_owned())).len(),
            1
        );
        assert_eq!(
            search_with(relay_url, |a| a.license = Some("apache-2.0".to_owned())).len(),
            1
        );
        assert_eq!(
            search_with(relay_url, |a| a.id = Some("nano".to_owned())).len(),
            1
        );
        assert_eq!(
            search_with(relay_url, |a| a.sha256 = Some(model_sha.to_owned())).len(),
            1
        );
        assert_eq!(
            search_with(relay_url, |a| a.sha256 = Some("0".repeat(64))).len(),
            0
        );

        let mut args = HubSearchArgs {
            relays: relay_url.to_owned(),
            kind: None,
            id: None,
            language: None,
            license: None,
            sha256: None,
            tag: None,
            json: true,
        };
        run_hub_search(&args).unwrap();
        args.json = false;
        args.kind = Some(HubKindArg::Model);
        run_hub_search(&args).unwrap();
    }

    fn assert_pull_and_verify(
        dir: &Path,
        relay_url: &str,
        blossom: &MockBlossomServer,
        published: &HubArtifactManifest,
        model_bytes: &[u8],
        config_bytes: &[u8],
    ) {
        let model_entry = published
            .files
            .iter()
            .find(|f| f.filename == "model.safetensors")
            .unwrap();

        let pull_dir = dir.join("pulled");
        let pulled_manifest_path = dir.join("pulled-manifest.json");
        run_hub_pull(&HubPullArgs {
            relays: relay_url.to_owned(),
            blossom: blossom.url(),
            id_or_hash: "bitos/nano-e2e@1.0.0".to_owned(),
            output: Some(pull_dir.clone()),
            install: false,
            manifest: Some(pulled_manifest_path.clone()),
        })
        .unwrap();
        assert_eq!(
            fs::read(pull_dir.join("model.safetensors")).unwrap(),
            model_bytes
        );
        assert_eq!(
            fs::read(pull_dir.join("config.json")).unwrap(),
            config_bytes
        );
        let pulled: HubArtifactManifest =
            serde_json::from_str(&fs::read_to_string(&pulled_manifest_path).unwrap()).unwrap();
        assert_eq!(pulled.id, "bitos/nano-e2e");
        assert_eq!(pulled.files.len(), 2);

        let pull_by_id_dir = dir.join("pulled-by-id");
        run_hub_pull(&HubPullArgs {
            relays: relay_url.to_owned(),
            blossom: blossom.url(),
            id_or_hash: "bitos/nano-e2e".to_owned(),
            output: Some(pull_by_id_dir.clone()),
            install: false,
            manifest: None,
        })
        .unwrap();
        assert_eq!(
            fs::read(pull_by_id_dir.join("model.safetensors")).unwrap(),
            model_bytes
        );

        let verify_manifest_path = dir.join("verified-manifest.json");
        run_hub_verify(&HubVerifyArgs {
            relays: relay_url.to_owned(),
            blossom: blossom.url(),
            id_or_hash: model_entry.sha256.clone(),
            manifest: Some(verify_manifest_path.clone()),
        })
        .unwrap();
        let verified: HubArtifactManifest =
            serde_json::from_str(&fs::read_to_string(&verify_manifest_path).unwrap()).unwrap();
        assert_eq!(verified.id, "bitos/nano-e2e");
    }

    fn assert_integrity_rejection(
        dir: &Path,
        relay_url: &str,
        blossom: &MockBlossomServer,
        config_sha: &str,
    ) {
        let tampered_dir = dir.join("tampered");
        let pull_err = run_hub_pull(&HubPullArgs {
            relays: relay_url.to_owned(),
            blossom: blossom.url(),
            id_or_hash: "bitos/nano-e2e".to_owned(),
            output: Some(tampered_dir.clone()),
            install: false,
            manifest: None,
        })
        .unwrap_err();
        let rendered = format!("{pull_err:#}");
        assert!(
            rendered.contains("integrity mismatch"),
            "unexpected error: {rendered}"
        );
        assert!(!tampered_dir.exists());

        let verify_err = run_hub_verify(&HubVerifyArgs {
            relays: relay_url.to_owned(),
            blossom: blossom.url(),
            id_or_hash: config_sha.to_owned(),
            manifest: None,
        })
        .unwrap_err();
        assert!(
            format!("{verify_err:#}").contains("integrity mismatch"),
            "unexpected error: {verify_err:#}"
        );
    }

    #[test]
    fn hub_publish_search_pull_verify_e2e() {
        let dir = temp_dir("e2e");
        let relay = MockWsRelay::start(Vec::new());
        let blossom = MockBlossomServer::start();

        let model_bytes = b"BITOS_TEST_SAFETENSORS_WEIGHTS_EN_TH_LO".to_vec();
        let config_bytes = br#"{"format":"bitos-bpe-v1","vocab":32000}"#.to_vec();
        let model_path = dir.join("model.safetensors");
        let config_path = dir.join("config.json");
        fs::write(&model_path, &model_bytes).unwrap();
        fs::write(&config_path, &config_bytes).unwrap();

        let keys = NostrKeypair::generate_seeded(901);
        let nsec = keys.nsec().unwrap();
        let published_manifest_path = dir.join("published-manifest.json");
        run_hub_publish(&HubPublishArgs {
            relays: relay.url(),
            blossom: blossom.url(),
            nsec: Some(nsec),
            kind: HubKindArg::Model,
            id: "bitos/nano-e2e".to_owned(),
            version: "1.0.0".to_owned(),
            license: "Apache-2.0".to_owned(),
            provenance: "unit test corpus".to_owned(),
            languages: "en,th".to_owned(),
            tags: "q4_0,edge".to_owned(),
            files: vec![model_path, config_path],
            manifest: Some(published_manifest_path.clone()),
        })
        .unwrap();

        let published_json = fs::read_to_string(&published_manifest_path).unwrap();
        let published: HubArtifactManifest = serde_json::from_str(&published_json).unwrap();
        assert_eq!(published.id, "bitos/nano-e2e");
        assert_eq!(published.version, "1.0.0");
        assert_eq!(published.publisher_pubkey, keys.pubkey_hex());
        assert_eq!(published.files.len(), 2);
        for file in &published.files {
            assert_eq!(file.sha256.len(), 64);
            assert!(file.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
        }
        let model_entry = published
            .files
            .iter()
            .find(|f| f.filename == "model.safetensors")
            .unwrap();
        let config_entry = published
            .files
            .iter()
            .find(|f| f.filename == "config.json")
            .unwrap();
        assert_eq!(model_entry.sha256, sha256_hex(&model_bytes));
        assert_eq!(model_entry.size_bytes, model_bytes.len() as u64);
        assert_eq!(model_entry.mime_type, "application/octet-stream");
        assert_eq!(config_entry.mime_type, "application/json");

        let events = relay.events();
        let hub_events: Vec<&NostrEvent> = events
            .iter()
            .filter(|event| event.kind == KIND_HUB_MANIFEST)
            .collect();
        assert_eq!(hub_events.len(), 1);
        assert!(hub_events[0].verify_id().unwrap());
        let event_manifest = HubArtifactManifest::from_event(hub_events[0]).unwrap();
        assert_eq!(event_manifest.id, published.id);
        assert_eq!(event_manifest.files.len(), 2);

        let stored = blossom.blobs();
        assert_eq!(
            stored.get(&model_entry.sha256).map(Vec::as_slice),
            Some(model_bytes.as_slice())
        );
        assert_eq!(
            stored.get(&config_entry.sha256).map(Vec::as_slice),
            Some(config_bytes.as_slice())
        );

        let relay_url = relay.url();
        assert_search_behavior(&relay_url, &model_entry.sha256);
        assert_pull_and_verify(
            &dir,
            &relay_url,
            &blossom,
            &published,
            &model_bytes,
            &config_bytes,
        );

        let home = dir.join("install-home");
        assert_hub_install(&home, &relay_url, &blossom, model_entry);

        blossom.corrupt_blob(&config_entry.sha256);
        assert_integrity_rejection(&dir, &relay_url, &blossom, &config_entry.sha256);

        let _ = fs::remove_dir_all(&dir);
    }

    fn assert_hub_install(
        home: &Path,
        relay_url: &str,
        blossom: &MockBlossomServer,
        model_entry: &ArtifactFile,
    ) {
        let store = Store::from_home(home);
        run_hub_pull_with_store(
            &HubPullArgs {
                relays: relay_url.to_owned(),
                blossom: blossom.url(),
                id_or_hash: "bitos/nano-e2e".to_owned(),
                output: None,
                install: true,
                manifest: None,
            },
            &store,
        )
        .unwrap();
        let installed = store
            .get_model("bitos_nano-e2e")
            .unwrap()
            .expect("installed model");
        assert_eq!(installed.sha256, model_entry.sha256);
        assert_eq!(installed.source, "hub");
        assert_eq!(installed.license, "Apache-2.0");
        assert_eq!(installed.version, "1.0.0");
        assert_eq!(installed.tags, vec!["q4_0", "edge"]);
        assert!(store.verify_model("bitos_nano-e2e").unwrap().ok);
        let model_dir = store.paths().models_dir().join("bitos_nano-e2e");
        assert!(model_dir.join("config.json").is_file());
        assert_eq!(store.gc(false, false).unwrap().unreferenced.len(), 0);
    }

    #[test]
    fn safe_file_name_validation_rejects_unsafe_names() {
        assert!(validate_safe_file_name("model.safetensors").is_ok());
        assert!(validate_safe_file_name("config.json").is_ok());
        for bad in [
            "",
            ".",
            "..",
            "../escape.safetensors",
            "a/b",
            "a\\b",
            "/abs",
            "bad\0name",
        ] {
            let err = validate_safe_file_name(bad).unwrap_err();
            assert!(
                err.to_string().contains("unsafe filename"),
                "input {bad:?}: {err}"
            );
        }
    }

    #[test]
    fn hub_rejects_unsafe_and_duplicate_manifest_filenames() {
        let dir = temp_dir("unsafe");
        let blossom = MockBlossomServer::start();
        let evil_bytes = b"EVIL_PAYLOAD_FOR_TRAVERSAL_TEST";
        let evil_sha = blossom.seed_blob(evil_bytes);
        let keys = NostrKeypair::generate_seeded(902);
        let manifest = HubArtifactManifest {
            id: "evil/escape".to_owned(),
            kind: HubArtifactKind::Model,
            version: "1.0.0".to_owned(),
            license: "MIT".to_owned(),
            provenance: "adversarial test".to_owned(),
            languages: Vec::new(),
            tags: Vec::new(),
            files: vec![ArtifactFile {
                filename: "../escape.safetensors".to_owned(),
                sha256: evil_sha,
                size_bytes: evil_bytes.len() as u64,
                mime_type: "application/octet-stream".to_owned(),
                mirrors: Vec::new(),
            }],
            publisher_pubkey: String::new(),
            updated_at: 0,
        };
        let event = manifest.to_signed_event(&keys).unwrap();
        let relay = MockWsRelay::start(vec![event]);

        let output_dir = dir.join("out").join("inner");
        let err = run_hub_pull(&HubPullArgs {
            relays: relay.url(),
            blossom: blossom.url(),
            id_or_hash: "evil/escape".to_owned(),
            output: Some(output_dir.clone()),
            install: false,
            manifest: None,
        })
        .unwrap_err();
        let rendered = format!("{err:#}");
        assert!(
            rendered.contains("unsafe filename"),
            "unexpected error: {rendered}"
        );
        assert!(!output_dir.exists());
        assert!(!dir.join("out").join("escape.safetensors").exists());
        assert!(!dir.join("escape.safetensors").exists());

        let verify_err = run_hub_verify(&HubVerifyArgs {
            relays: relay.url(),
            blossom: blossom.url(),
            id_or_hash: "evil/escape".to_owned(),
            manifest: None,
        })
        .unwrap_err();
        assert!(format!("{verify_err:#}").contains("unsafe filename"));

        let dup_manifest = HubArtifactManifest {
            id: "evil/dup".to_owned(),
            files: vec![
                ArtifactFile {
                    filename: "same.bin".to_owned(),
                    sha256: blossom.seed_blob(b"a"),
                    size_bytes: 1,
                    mime_type: "application/octet-stream".to_owned(),
                    mirrors: Vec::new(),
                },
                ArtifactFile {
                    filename: "same.bin".to_owned(),
                    sha256: blossom.seed_blob(b"b"),
                    size_bytes: 1,
                    mime_type: "application/octet-stream".to_owned(),
                    mirrors: Vec::new(),
                },
            ],
            ..manifest.clone()
        };
        let dup_event = dup_manifest.to_signed_event(&keys).unwrap();
        let dup_relay = MockWsRelay::start(vec![dup_event]);
        let dup_output = dir.join("dup-out");
        let dup_err = run_hub_pull(&HubPullArgs {
            relays: dup_relay.url(),
            blossom: blossom.url(),
            id_or_hash: "evil/dup".to_owned(),
            output: Some(dup_output.clone()),
            install: false,
            manifest: None,
        })
        .unwrap_err();
        assert!(format!("{dup_err:#}").contains("duplicate filename"));
        assert!(!dup_output.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    fn assert_publish_error(args: &HubPublishArgs, needle: &str) {
        let err = run_hub_publish(args).unwrap_err();
        let rendered = format!("{err:#}");
        assert!(
            rendered.contains(needle),
            "expected `{needle}` in `{rendered}`"
        );
    }

    #[test]
    fn parses_relays_blossom_and_csv_lists() {
        assert!(parse_relays(" , ").is_err());
        assert_eq!(
            parse_relays(" ws://a , , ws://b ").unwrap(),
            vec!["ws://a", "ws://b"]
        );
        assert!(parse_blossom("   ").is_err());
        assert_eq!(
            parse_blossom(" http://127.0.0.1:9 ").unwrap(),
            "http://127.0.0.1:9"
        );
        assert_eq!(parse_csv_list(" en, th ,, lo "), vec!["en", "th", "lo"]);
        assert_eq!(parse_csv_list(" , "), Vec::<String>::new());
    }

    #[test]
    fn hub_rejects_unknown_target_and_invalid_publish_inputs_without_network() {
        let dir = temp_dir("errors");
        let relay = MockWsRelay::start(Vec::new());
        let blossom = MockBlossomServer::start();

        let err = run_hub_pull(&HubPullArgs {
            relays: relay.url(),
            blossom: blossom.url(),
            id_or_hash: "missing/artifact".to_owned(),
            output: Some(dir.join("unknown-out")),
            install: false,
            manifest: None,
        })
        .unwrap_err();
        assert!(format!("{err:#}").contains("not found"));

        let verify_err = run_hub_verify(&HubVerifyArgs {
            relays: relay.url(),
            blossom: blossom.url(),
            id_or_hash: "missing/artifact".to_owned(),
            manifest: None,
        })
        .unwrap_err();
        assert!(format!("{verify_err:#}").contains("not found"));

        let file = dir.join("model.safetensors");
        fs::write(&file, b"weights").unwrap();
        let keys = NostrKeypair::generate_seeded(903);
        let nsec = keys.nsec().unwrap();
        let base_publish = || HubPublishArgs {
            relays: "ws://127.0.0.1:1".to_owned(),
            blossom: "http://127.0.0.1:1".to_owned(),
            nsec: Some(nsec.clone()),
            kind: HubKindArg::Model,
            id: "bitos/test".to_owned(),
            version: "1.0.0".to_owned(),
            license: "MIT".to_owned(),
            provenance: "test".to_owned(),
            languages: String::new(),
            tags: String::new(),
            files: vec![file.clone()],
            manifest: None,
        };

        let mut blank_id = base_publish();
        blank_id.id = "   ".to_owned();
        assert_publish_error(&blank_id, "--id");

        let mut blank_license = base_publish();
        blank_license.license = String::new();
        assert_publish_error(&blank_license, "--license");

        let mut blank_version = base_publish();
        blank_version.version = " ".to_owned();
        assert_publish_error(&blank_version, "--version");

        let mut blank_provenance = base_publish();
        blank_provenance.provenance = String::new();
        assert_publish_error(&blank_provenance, "--provenance");

        let mut missing_file = base_publish();
        missing_file.files = vec![dir.join("does-not-exist.safetensors")];
        assert_publish_error(&missing_file, "does-not-exist.safetensors");

        let other_dir = dir.join("other");
        fs::create_dir_all(&other_dir).unwrap();
        let dup_file = other_dir.join("model.safetensors");
        fs::write(&dup_file, b"other weights").unwrap();
        let mut duplicate = base_publish();
        duplicate.files = vec![file.clone(), dup_file];
        assert_publish_error(&duplicate, "duplicate file name");

        let raw_nsec = "nsec1invalid";
        let mut bad_key = base_publish();
        bad_key.nsec = Some(raw_nsec.to_owned());
        let key_err = run_hub_publish(&bad_key).unwrap_err();
        let rendered = format!("{key_err:#}");
        assert!(rendered.contains("failed to parse publisher Nostr key"));
        assert!(!rendered.contains(raw_nsec));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn hub_rejects_empty_relays_and_blossom_without_network_or_writes() {
        let dir = temp_dir("empty-network");

        let search_err = run_hub_search(&HubSearchArgs {
            relays: " , ".to_owned(),
            kind: None,
            id: None,
            language: None,
            license: None,
            sha256: None,
            tag: None,
            json: false,
        })
        .unwrap_err();
        assert!(
            format!("{search_err:#}").contains("at least one Nostr relay URL"),
            "{search_err:#}"
        );

        let pull_out = dir.join("pull-out");
        let pull_err = run_hub_pull(&HubPullArgs {
            relays: "   ".to_owned(),
            blossom: "http://127.0.0.1:1".to_owned(),
            id_or_hash: "bitos/test".to_owned(),
            output: Some(pull_out.clone()),
            install: false,
            manifest: None,
        })
        .unwrap_err();
        assert!(
            format!("{pull_err:#}").contains("at least one Nostr relay URL"),
            "{pull_err:#}"
        );
        assert!(!pull_out.exists());

        let verify_err = run_hub_verify(&HubVerifyArgs {
            relays: "ws://127.0.0.1:1".to_owned(),
            blossom: "   ".to_owned(),
            id_or_hash: "bitos/test".to_owned(),
            manifest: None,
        })
        .unwrap_err();
        assert!(
            format!("{verify_err:#}").contains("a Blossom server URL is required"),
            "{verify_err:#}"
        );

        let blossom_out = dir.join("blossom-out");
        let blossom_pull_err = run_hub_pull(&HubPullArgs {
            relays: "ws://127.0.0.1:1".to_owned(),
            blossom: "  ".to_owned(),
            id_or_hash: "bitos/test".to_owned(),
            output: Some(blossom_out.clone()),
            install: false,
            manifest: None,
        })
        .unwrap_err();
        assert!(
            format!("{blossom_pull_err:#}").contains("a Blossom server URL is required"),
            "{blossom_pull_err:#}"
        );
        assert!(!blossom_out.exists());

        let file = dir.join("weights.safetensors");
        fs::write(&file, b"weights").unwrap();
        let keys = NostrKeypair::generate_seeded(904);
        let manifest_path = dir.join("manifest.json");
        assert_publish_error(
            &HubPublishArgs {
                relays: "  ".to_owned(),
                blossom: "http://127.0.0.1:1".to_owned(),
                nsec: Some(keys.nsec().unwrap()),
                kind: HubKindArg::Model,
                id: "bitos/test".to_owned(),
                version: "1.0.0".to_owned(),
                license: "MIT".to_owned(),
                provenance: "test".to_owned(),
                languages: String::new(),
                tags: String::new(),
                files: vec![file],
                manifest: Some(manifest_path.clone()),
            },
            "at least one Nostr relay URL",
        );
        assert!(!manifest_path.exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
