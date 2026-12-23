//! `bitos-ai worker` — volunteer idle-compute worker runtime loop (T-10.1 / T-10.2).
//!
//! Runs the guard-driven worker control loop: startup compute micro-benchmark,
//! LAN mDNS peer announcements (optional), Nostr capability heartbeats (optional),
//! and bounded or continuous guard pause/resume evaluation.

use anyhow::Result;

use crate::cli::{WorkerAction, WorkerArgs};

/// Run the volunteer worker runtime loop (requires the `idle-guard` Cargo feature),
/// or dispatch the optional sidecar subcommand.
pub fn run_worker(args: &WorkerArgs) -> Result<()> {
    if let Some(WorkerAction::Sidecar(sidecar)) = &args.action {
        return crate::cmd_sidecar::run_sidecar(sidecar);
    }
    #[cfg(feature = "idle-guard")]
    {
        worker_impl::run_worker_runtime(args)
    }
    #[cfg(not(feature = "idle-guard"))]
    {
        let _ = args;
        anyhow::bail!(
            "`bitos-ai worker` runtime requires the `idle-guard` Cargo feature (rebuild with `--features idle-guard`); `bitos-ai worker sidecar` is available without it"
        )
    }
}

#[cfg(feature = "idle-guard")]
mod worker_impl {
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use anyhow::{Context, Result, bail};
    #[cfg(feature = "nostr")]
    use bitos_ai_net::nostr::NodeCapability;
    use bitos_ai_net::nostr::{NodeStatus, NostrKeypair, ReconnectPolicy};
    use bitos_ai_net::worker::{
        HostTelemetry, WorkerGuardConfig, WorkerRuntime, WorkerRuntimeStats, WorkerState,
        run_startup_compute_benchmark,
    };

    use crate::cli::WorkerArgs;

    use std::ops::Range;

    #[cfg(feature = "p2p-quic")]
    use bitos_ai_net::p2p::{
        ActivationCodec, P2pTicket, PipelineStage, QuicP2pTransport, QuicTransportConfig,
        serve_pipeline_stage_once,
    };

    #[cfg(feature = "p2p-quic")]
    use crate::pem_io;

    #[cfg(feature = "lan-mdns")]
    use std::net::UdpSocket;

    #[cfg(feature = "lan-mdns")]
    use bitos_ai_net::worker::{
        LanDiscovery, LanDiscoveryTransport, LanPeerAnnouncement, UdpLanTransport,
    };

    #[cfg(feature = "nostr")]
    use bitos_ai_net::nostr::{
        CapabilityRegistry, RelayPool, WebSocketRelayTransport, keys::to_hex, x25519_pubkey,
    };

    const VALID_ROLES: [&str; 6] = [
        "auto",
        "inference",
        "trainer",
        "draft",
        "coordinator",
        "bridge",
    ];
    const DEFAULT_CPU_PERCENT: u8 = 10;
    const DEFAULT_USED_RAM_MB: u64 = 512;
    const DEFAULT_USED_VRAM_MB: u64 = 0;
    const DEFAULT_TEMP_C: u8 = 45;
    const DEFAULT_ON_BATTERY: bool = false;
    const DEFAULT_USER_IDLE_SECS: u64 = 120;
    const MIN_USER_IDLE_SECS: u64 = 60;
    #[cfg(feature = "lan-mdns")]
    const WORKER_LAN_PORT: u16 = 9_001;
    #[cfg(feature = "p2p-quic")]
    const DEFAULT_P2P_BIND_ADDR: &str = "0.0.0.0:9001";
    #[cfg(feature = "p2p-quic")]
    const DEFAULT_P2P_MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;
    #[cfg(feature = "p2p-quic")]
    const DEFAULT_P2P_RECV_TIMEOUT_MS: u64 = 15_000;
    #[cfg(feature = "p2p-quic")]
    const DEFAULT_P2P_CONNECT_TIMEOUT_MS: u64 = 10_000;

    /// Validate and normalize the worker role label.
    fn resolve_role(raw: &str) -> Result<String> {
        let role = raw.trim().to_ascii_lowercase();
        if VALID_ROLES.contains(&role.as_str()) {
            Ok(role)
        } else {
            bail!(
                "invalid worker role `{raw}`; valid roles: {}",
                VALID_ROLES.join(", ")
            )
        }
    }

    /// Parse worker layer count: `auto` or a positive integer.
    fn parse_layers(raw: &str) -> Result<Option<usize>> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("auto") {
            return Ok(None);
        }
        if trimmed.contains("..") {
            // Range syntax is valid for pipeline stages; report the total count of layers.
            let range = parse_layer_range(raw)?;
            return Ok(range.map(|range| range.end - range.start));
        }
        match trimmed.parse::<usize>() {
            Ok(layers) if layers > 0 => Ok(Some(layers)),
            _ => bail!(
                "invalid worker layers `{raw}`; expected `auto`, a positive integer, or `start..end`"
            ),
        }
    }

    /// Parse a pipeline layer assignment: `auto`, a count `N` (`0..N`), or `start..end`.
    fn parse_layer_range(raw: &str) -> Result<Option<Range<usize>>> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("auto") {
            return Ok(None);
        }
        if let Some((start, end)) = trimmed.split_once("..") {
            let parse_part = |part: &str, label: &str| -> Result<usize> {
                part.trim().parse::<usize>().map_err(|_| {
                    anyhow::anyhow!(
                        "invalid worker layers `{raw}`; expected `auto`, a positive integer, or `start..end` with numeric {label}"
                    )
                })
            };
            let start = parse_part(start, "start")?;
            let end = parse_part(end, "end")?;
            if start >= end {
                bail!("invalid worker layers `{raw}`: start must be less than end");
            }
            return Ok(Some(start..end));
        }
        match trimmed.parse::<usize>() {
            Ok(layers) if layers > 0 => Ok(Some(0..layers)),
            _ => bail!(
                "invalid worker layers `{raw}`; expected `auto`, a positive integer, or `start..end`"
            ),
        }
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

    /// Parse an optional comma-separated relay URL list.
    fn parse_optional_relays(raw: Option<&str>) -> Result<Option<Vec<String>>> {
        let Some(raw) = raw else {
            return Ok(None);
        };
        let urls: Vec<String> = raw
            .split(',')
            .map(str::trim)
            .filter(|url| !url.is_empty())
            .map(ToOwned::to_owned)
            .collect();
        if urls.is_empty() {
            bail!("at least one Nostr relay URL is required when `--relays` is provided");
        }
        Ok(Some(urls))
    }

    /// Validate CLI guard bounds and construct the runtime guard configuration.
    fn build_guard_config(args: &WorkerArgs) -> Result<WorkerGuardConfig> {
        if args.max_ram == 0 {
            bail!("invalid --max-ram: must be greater than 0 MB");
        }
        if args.max_cpu > 100 {
            bail!("invalid --max-cpu: must be <= 100 percent");
        }
        if args.max_temp > 120 {
            bail!("invalid --max-temp: must be <= 120 Celsius");
        }
        if args.max_cycles == Some(0) {
            bail!("invalid --max-cycles: must be greater than 0 when provided");
        }
        Ok(WorkerGuardConfig {
            idle_only: args.idle_only,
            max_cpu_percent: args.max_cpu,
            max_ram_mb: args.max_ram,
            max_vram_mb: 4_096,
            max_temp_celsius: args.max_temp,
            pause_on_battery: args.pause_on_battery,
            min_user_idle_secs: MIN_USER_IDLE_SECS,
        })
    }

    /// Reject P2P flags when the QUIC listener is disabled.
    fn ensure_p2p_flags_consistent(args: &WorkerArgs) -> Result<()> {
        if args.p2p_quic {
            return Ok(());
        }
        let has_p2p_flags = args.p2p_bind.is_some()
            || !args.p2p_cert.is_empty()
            || args.p2p_key.is_some()
            || !args.p2p_ca.is_empty()
            || !args.p2p_bootstrap.is_empty()
            || args.p2p_server_name.trim() != "localhost";
        if has_p2p_flags {
            bail!(
                "`--p2p-cert`/`--p2p-key`/`--p2p-ca`/`--p2p-bootstrap` (or `--p2p-bind`/`--p2p-server-name`) require `--p2p-quic`"
            );
        }
        Ok(())
    }

    /// Load one or more certificates from DER or PEM file(s) without logging their contents.
    #[cfg(feature = "p2p-quic")]
    fn load_cert_files(flag: &str, paths: &[std::path::PathBuf]) -> Result<Vec<Vec<u8>>> {
        let mut certs = Vec::new();
        for path in paths {
            let loaded = pem_io::load_certs(path)
                .with_context(|| format!("failed to load {flag} file {}", path.display()))?;
            certs.extend(loaded);
        }
        Ok(certs)
    }

    /// Load a PKCS#8 private key as DER from a DER or PEM file without logging its contents.
    #[cfg(feature = "p2p-quic")]
    fn load_key_file(flag: &str, path: &std::path::Path) -> Result<Vec<u8>> {
        pem_io::load_pkcs8_key(path)
            .with_context(|| format!("failed to load {flag} file {}", path.display()))
    }

    /// Bind the optional QUIC P2P transport and return it with its advertised ticket.
    #[cfg(feature = "p2p-quic")]
    fn build_p2p_transport(
        args: &WorkerArgs,
        local_id: &str,
    ) -> Result<Option<(QuicP2pTransport, String)>> {
        ensure_p2p_flags_consistent(args)?;
        if !args.p2p_quic {
            return Ok(None);
        }
        if args.p2p_cert.is_empty() {
            bail!("`--p2p-quic` requires at least one DER or PEM certificate via `--p2p-cert`");
        }
        let Some(key_path) = args.p2p_key.as_ref() else {
            bail!("`--p2p-quic` requires a PKCS#8 private key (DER or PEM) via `--p2p-key`");
        };
        let bind_addr = match args.p2p_bind.as_deref() {
            Some(raw) => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    bail!("invalid --p2p-bind: bind address must not be empty");
                }
                trimmed.to_owned()
            }
            None => DEFAULT_P2P_BIND_ADDR.to_owned(),
        };
        let server_name = args.p2p_server_name.trim();
        if server_name.is_empty() {
            bail!("invalid --p2p-server-name: TLS server name must not be empty");
        }
        let cert_chain_der = load_cert_files("--p2p-cert", &args.p2p_cert)?;
        let private_key_der = load_key_file("--p2p-key", key_path)?;
        let root_certs_der = load_cert_files("--p2p-ca", &args.p2p_ca)?;

        let mut bootstrap_tickets = Vec::with_capacity(args.p2p_bootstrap.len());
        for raw in &args.p2p_bootstrap {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                bail!("invalid --p2p-bootstrap: peer ticket must not be empty");
            }
            let ticket = P2pTicket::decode(trimmed).with_context(|| {
                format!(
                    "invalid --p2p-bootstrap ticket `{trimmed}`: expected `bitos-p2p://<node_id>?direct=<addr>`"
                )
            })?;
            bootstrap_tickets.push(ticket);
        }

        let config = QuicTransportConfig {
            bind_addr,
            server_name: server_name.to_owned(),
            cert_chain_der,
            private_key_der,
            root_certs_der,
            max_frame_bytes: DEFAULT_P2P_MAX_FRAME_BYTES,
            recv_timeout_ms: DEFAULT_P2P_RECV_TIMEOUT_MS,
            connect_timeout_ms: DEFAULT_P2P_CONNECT_TIMEOUT_MS,
        };
        let transport = QuicP2pTransport::bind(local_id, config)
            .with_context(|| format!("failed to bind QUIC P2P listener for node `{local_id}`"))?;
        for ticket in &bootstrap_tickets {
            transport.register_ticket(ticket).with_context(|| {
                format!(
                    "failed to register bootstrap peer ticket for `{}`",
                    ticket.node_id
                )
            })?;
        }
        let ticket = transport
            .ticket()
            .context("failed to build P2P ticket for bound QUIC transport")?;
        Ok(Some((transport, ticket.encode())))
    }

    /// Bind the optional QUIC P2P transport (stubbed when `p2p-quic` is not compiled in).
    #[cfg(not(feature = "p2p-quic"))]
    fn build_p2p_transport(args: &WorkerArgs, _local_id: &str) -> Result<Option<()>> {
        ensure_p2p_flags_consistent(args)?;
        if args.p2p_quic {
            bail!("`--p2p-quic` requires rebuilding `bitos-ai` with `--features p2p-quic`");
        }
        Ok(None)
    }

    fn parse_nsec_secret(raw: &str) -> Result<NostrKeypair> {
        NostrKeypair::from_nsec(raw).map_err(|_| {
            anyhow::anyhow!(
                "failed to parse worker Nostr key: expected a valid NIP-19 nsec1... secret key"
            )
        })
    }

    /// Resolve worker keys from `BITOS_AI_NOSTR_NSEC` or a deterministic local seed.
    fn resolve_worker_keys() -> Result<NostrKeypair> {
        if let Some(raw) = std::env::var("BITOS_AI_NOSTR_NSEC")
            .ok()
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
        {
            return parse_nsec_secret(&raw);
        }
        Ok(NostrKeypair::generate_seeded(77))
    }

    fn unix_now() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_secs())
    }

    fn parse_bool_env(raw: &str) -> Option<bool> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" => Some(true),
            "0" | "false" | "no" => Some(false),
            _ => None,
        }
    }

    /// Build host telemetry from an arbitrary env-like lookup (tolerant parse, defaults on error).
    fn telemetry_from_getter<F>(get: F) -> HostTelemetry
    where
        F: Fn(&str) -> Option<String>,
    {
        let get_parsed = |key: &str, default: u64| -> u64 {
            get(key)
                .and_then(|raw| raw.trim().parse::<u64>().ok())
                .unwrap_or(default)
        };
        HostTelemetry {
            cpu_percent: u8::try_from(get_parsed(
                "BITOS_AI_WORKER_CPU_PERCENT",
                u64::from(DEFAULT_CPU_PERCENT),
            ))
            .unwrap_or(DEFAULT_CPU_PERCENT),
            used_ram_mb: get_parsed("BITOS_AI_WORKER_USED_RAM_MB", DEFAULT_USED_RAM_MB),
            used_vram_mb: get_parsed("BITOS_AI_WORKER_USED_VRAM_MB", DEFAULT_USED_VRAM_MB),
            temp_celsius: u8::try_from(get_parsed(
                "BITOS_AI_WORKER_TEMP_C",
                u64::from(DEFAULT_TEMP_C),
            ))
            .unwrap_or(DEFAULT_TEMP_C),
            on_battery: get("BITOS_AI_WORKER_ON_BATTERY")
                .as_deref()
                .and_then(parse_bool_env)
                .unwrap_or(DEFAULT_ON_BATTERY),
            user_idle_secs: get_parsed("BITOS_AI_WORKER_USER_IDLE_SECS", DEFAULT_USER_IDLE_SECS),
        }
    }

    /// Overlay explicit `BITOS_AI_WORKER_*` environment overrides on top of live telemetry.
    ///
    /// Invalid values are ignored so live measurements are preserved rather than replaced by defaults.
    fn apply_env_overrides<F>(telemetry: &mut HostTelemetry, get: F)
    where
        F: Fn(&str) -> Option<String>,
    {
        let parsed_u64 =
            |key: &str| -> Option<u64> { get(key).and_then(|raw| raw.trim().parse::<u64>().ok()) };
        if let Some(cpu) =
            parsed_u64("BITOS_AI_WORKER_CPU_PERCENT").and_then(|value| u8::try_from(value).ok())
        {
            telemetry.cpu_percent = cpu.min(100);
        }
        if let Some(ram) = parsed_u64("BITOS_AI_WORKER_USED_RAM_MB") {
            telemetry.used_ram_mb = ram;
        }
        if let Some(vram) = parsed_u64("BITOS_AI_WORKER_USED_VRAM_MB") {
            telemetry.used_vram_mb = vram;
        }
        if let Some(temp) =
            parsed_u64("BITOS_AI_WORKER_TEMP_C").and_then(|value| u8::try_from(value).ok())
        {
            telemetry.temp_celsius = temp.min(120);
        }
        if let Some(on_battery) = get("BITOS_AI_WORKER_ON_BATTERY")
            .as_deref()
            .and_then(parse_bool_env)
        {
            telemetry.on_battery = on_battery;
        }
        if let Some(idle) = parsed_u64("BITOS_AI_WORKER_USER_IDLE_SECS") {
            telemetry.user_idle_secs = idle;
        }
    }

    /// Live host CPU/RAM sampler backed by OS counters (`sysinfo`), with env overrides for
    /// fields that are less portable (VRAM, temperature, battery, user idle time).
    struct LiveHostSampler {
        system: sysinfo::System,
        cpu_warmed: bool,
    }

    impl LiveHostSampler {
        fn new() -> Self {
            Self {
                system: sysinfo::System::new(),
                cpu_warmed: false,
            }
        }

        fn sample(&mut self) -> HostTelemetry {
            self.system.refresh_memory();
            self.system.refresh_cpu_usage();
            // The first CPU refresh only establishes a baseline; wait the minimum sampling
            // interval so the reported percentage reflects real host load.
            if !self.cpu_warmed {
                std::thread::sleep(sysinfo::MINIMUM_CPU_UPDATE_INTERVAL);
                self.system.refresh_cpu_usage();
                self.cpu_warmed = true;
            }

            let mut telemetry = telemetry_from_getter(|_| None);
            let cpu = self.system.global_cpu_usage();
            telemetry.cpu_percent = if cpu.is_finite() {
                cpu.clamp(0.0, 100.0).round() as u8
            } else {
                0
            };
            telemetry.used_ram_mb = self.system.used_memory() / (1024 * 1024);
            apply_env_overrides(&mut telemetry, |key| std::env::var(key).ok());
            telemetry
        }
    }

    /// Map runtime lifecycle state to the advertised Nostr capability status.
    fn node_status_for_state(state: WorkerState, idle_only: bool) -> NodeStatus {
        match state {
            WorkerState::Active => {
                if idle_only {
                    NodeStatus::IdleOnly
                } else {
                    NodeStatus::Online
                }
            }
            WorkerState::Draining => NodeStatus::Busy,
            WorkerState::Paused => NodeStatus::Offline,
        }
    }

    /// Narrow sink for publishing worker capability heartbeats (Nostr or test recorder).
    trait WorkerCapabilitySink {
        fn update(&mut self, status: NodeStatus) -> Result<String>;
    }

    #[cfg(feature = "nostr")]
    struct NostrCapabilitySink {
        keys: NostrKeypair,
        registry: CapabilityRegistry<WebSocketRelayTransport>,
        template: NodeCapability,
    }

    #[cfg(feature = "nostr")]
    impl NostrCapabilitySink {
        fn new(
            relays: Vec<String>,
            keys: NostrKeypair,
            template: NodeCapability,
            reconnect_policy: ReconnectPolicy,
        ) -> Result<Self> {
            let transport = WebSocketRelayTransport::new(relays.clone())
                .context("failed to initialize Nostr WebSocket relay transport")?
                .with_reconnect_policy(reconnect_policy);
            let pool = RelayPool::new(relays, transport)
                .context("failed to initialize Nostr relay pool")?;
            Ok(Self {
                keys,
                registry: CapabilityRegistry::new(pool),
                template,
            })
        }
    }

    #[cfg(feature = "nostr")]
    impl WorkerCapabilitySink for NostrCapabilitySink {
        fn update(&mut self, status: NodeStatus) -> Result<String> {
            let mut capability = self.template.clone();
            capability.status = status;
            capability.updated_at = unix_now();
            self.registry
                .publish(&self.keys, &capability)
                .context("failed to publish Nostr capability heartbeat")
        }
    }

    #[cfg(not(feature = "nostr"))]
    struct NoopCapabilitySink;

    #[cfg(not(feature = "nostr"))]
    impl WorkerCapabilitySink for NoopCapabilitySink {
        fn update(&mut self, _status: NodeStatus) -> Result<String> {
            Ok("noop".to_owned())
        }
    }

    #[cfg(feature = "nostr")]
    fn build_capability_template(
        keys: &NostrKeypair,
        args: &WorkerArgs,
        p2p_ticket: Option<String>,
    ) -> NodeCapability {
        let mut service_types: Vec<String> = Vec::new();
        for raw in &args.services {
            let service = raw.trim().to_ascii_lowercase().replace('_', "-");
            if !service.is_empty() && !service_types.contains(&service) {
                service_types.push(service);
            }
        }
        if service_types.is_empty() {
            service_types.push(bitos_ai_net::marketplace::SERVICE_LLM_INFERENCE.to_owned());
        }
        NodeCapability {
            node_pubkey: keys.pubkey_hex(),
            models: vec!["bitos-nano".to_owned()],
            quantizations: vec!["f32".to_owned(), "q8".to_owned(), "q4".to_owned()],
            vram_mb: 0,
            ram_mb: args.max_ram,
            price_msats_per_1k_tokens: 0,
            p2p_ticket,
            x25519_pubkey_hex: Some(to_hex(&x25519_pubkey(keys))),
            status: NodeStatus::Offline,
            updated_at: 0,
            service_types,
            mode: bitos_ai_net::marketplace::ServiceMode::Free,
            pricing: bitos_ai_net::marketplace::ServicePricing::free(),
            hardware_class: if cfg!(target_os = "macos") && cfg!(target_arch = "aarch64") {
                "apple-m1".to_owned()
            } else if cfg!(target_arch = "aarch64") {
                "rpi5-8gb".to_owned()
            } else {
                "cpu-x86".to_owned()
            },
        }
    }

    /// Minimal peer view surfaced by the LAN discovery abstraction.
    #[derive(Debug, Clone, PartialEq)]
    struct LanPeerSummary {
        node_id: String,
        role: String,
        compute_score: f64,
    }

    /// Feature-independent LAN operations used by the testable worker loop.
    trait WorkerLan {
        fn announce(&mut self, role: &str, compute_score: f64, now_unix: u64) -> Result<()>;
        fn poll(&mut self, now_unix: u64) -> Result<Vec<LanPeerSummary>>;
    }

    #[cfg(feature = "lan-mdns")]
    fn compute_lan_ttl_secs(interval_ms: u64) -> u64 {
        (interval_ms / 1_000).saturating_mul(3).max(30)
    }

    #[cfg(feature = "lan-mdns")]
    fn detect_local_ipv4() -> String {
        UdpSocket::bind("0.0.0.0:0")
            .ok()
            .and_then(|socket| {
                socket.connect("8.8.8.8:80").ok()?;
                socket.local_addr().ok().map(|addr| addr.ip().to_string())
            })
            .unwrap_or_else(|| "127.0.0.1".to_owned())
    }

    #[cfg(feature = "lan-mdns")]
    struct DiscoveryLanOps<L: LanDiscoveryTransport> {
        discovery: LanDiscovery<L>,
        node_id: String,
        host: String,
        port: u16,
        ram_mb: u64,
        vram_mb: u64,
        ttl_secs: u64,
    }

    #[cfg(feature = "lan-mdns")]
    impl<L: LanDiscoveryTransport> DiscoveryLanOps<L> {
        fn new(
            node_id: String,
            discovery: LanDiscovery<L>,
            ram_mb: u64,
            vram_mb: u64,
            ttl_secs: u64,
        ) -> Self {
            let host = detect_local_ipv4();
            Self {
                discovery,
                node_id,
                host,
                port: WORKER_LAN_PORT,
                ram_mb,
                vram_mb,
                ttl_secs,
            }
        }
    }

    #[cfg(feature = "lan-mdns")]
    impl<L: LanDiscoveryTransport> WorkerLan for DiscoveryLanOps<L> {
        fn announce(&mut self, role: &str, compute_score: f64, now_unix: u64) -> Result<()> {
            let announcement = LanPeerAnnouncement {
                node_id: self.node_id.clone(),
                host: self.host.clone(),
                port: self.port,
                role: role.to_owned(),
                compute_score,
                ram_mb: self.ram_mb,
                vram_mb: self.vram_mb,
                ttl_secs: self.ttl_secs,
                announced_at: now_unix,
            };
            self.discovery
                .announce(&announcement)
                .context("failed to broadcast LAN mDNS beacon")
        }

        fn poll(&mut self, now_unix: u64) -> Result<Vec<LanPeerSummary>> {
            let peers = self
                .discovery
                .poll_peers(now_unix)
                .context("failed to poll LAN mDNS peers")?;
            Ok(peers
                .into_iter()
                .map(|peer| LanPeerSummary {
                    node_id: peer.node_id,
                    role: peer.role,
                    compute_score: peer.compute_score,
                })
                .collect())
        }
    }

    /// Summary of a bounded worker loop run.
    #[derive(Debug)]
    struct LoopSummary {
        cycles: usize,
        #[cfg_attr(not(test), allow(dead_code))]
        states: Vec<WorkerState>,
        transitions: usize,
        final_state: WorkerState,
        stats: WorkerRuntimeStats,
        peers_seen: usize,
    }

    fn sleep_before_next_cycle(interval_ms: u64, continuous: bool) {
        if interval_ms > 0 {
            std::thread::sleep(Duration::from_millis(interval_ms));
        } else if continuous {
            std::thread::sleep(Duration::from_millis(10));
        } else {
            std::thread::yield_now();
        }
    }

    /// Drive the worker runtime loop with injectable telemetry, LAN operations, and capability sink.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn run_worker_loop<F, S>(
        args: &WorkerArgs,
        runtime: &mut WorkerRuntime,
        mut telemetry: F,
        mut lan: Option<&mut dyn WorkerLan>,
        mut capability_sink: Option<&mut S>,
        role: &str,
        compute_score: f64,
    ) -> LoopSummary
    where
        F: FnMut(usize) -> HostTelemetry,
        S: WorkerCapabilitySink,
    {
        let idle_only = runtime.config().idle_only;
        let mut cycles = 0usize;
        let mut state_history = Vec::new();
        let mut transitions = 0usize;
        let mut last_state = runtime.state();
        let mut last_capability_status: Option<NodeStatus> = None;
        let mut peers_seen = 0usize;

        loop {
            if args.max_cycles.is_some_and(|limit| cycles >= limit) {
                break;
            }

            let now_unix = unix_now();
            let sample = telemetry(cycles);
            let evaluation = runtime.evaluate(&sample);
            let state = runtime.state();
            if state != last_state {
                transitions += 1;
                last_state = state;
            }
            state_history.push(state);

            println!(
                "Worker cycle {}: state={:?} accept_jobs={} in_flight={} cpu={}% ram={}MB temp={}C reasons={:?}",
                cycles,
                evaluation.state,
                evaluation.accept_new_jobs,
                runtime.in_flight_jobs(),
                sample.cpu_percent,
                sample.used_ram_mb,
                sample.temp_celsius,
                evaluation.reasons
            );

            let capability_status = node_status_for_state(state, idle_only);
            if last_capability_status != Some(capability_status) {
                if let Some(sink) = capability_sink.as_mut() {
                    match sink.update(capability_status) {
                        Ok(event_id) => println!(
                            "Nostr capability heartbeat: status={} event_id={event_id}",
                            capability_status.as_str()
                        ),
                        Err(err) => {
                            println!("Warning: Nostr capability heartbeat failed: {err}");
                        }
                    }
                }
                last_capability_status = Some(capability_status);
            }

            if let Some(lan_ops) = lan.as_deref_mut() {
                if state == WorkerState::Active
                    && let Err(err) = lan_ops.announce(role, compute_score, now_unix)
                {
                    println!("Warning: LAN mDNS announce failed: {err}");
                }
                match lan_ops.poll(now_unix) {
                    Ok(peers) => {
                        peers_seen = peers_seen.max(peers.len());
                        if !peers.is_empty() {
                            let summary: Vec<String> = peers
                                .iter()
                                .map(|peer| {
                                    format!(
                                        "{} (role={}, score={:.2})",
                                        peer.node_id, peer.role, peer.compute_score
                                    )
                                })
                                .collect();
                            println!(
                                "LAN peers discovered: {} [{}]",
                                peers.len(),
                                summary.join(", ")
                            );
                        }
                    }
                    Err(err) => println!("Warning: LAN mDNS poll failed: {err}"),
                }
            }

            cycles += 1;
            let continuous = args.max_cycles.is_none();
            if args.max_cycles.is_some_and(|limit| cycles >= limit) {
                break;
            }
            sleep_before_next_cycle(args.interval_ms, continuous);
        }

        let final_state = runtime.state();
        LoopSummary {
            cycles,
            states: state_history,
            transitions,
            final_state,
            stats: runtime.stats(),
            peers_seen,
        }
    }

    fn print_loop_summary(summary: &LoopSummary) {
        println!(
            "Worker loop finished: cycles={}, transitions={}, final_state={:?}, jobs_accepted={}, jobs_completed={}, jobs_failed={}, jobs_rejected={}, pauses={}, resumes={}, peers_seen={}",
            summary.cycles,
            summary.transitions,
            summary.final_state,
            summary.stats.jobs_accepted,
            summary.stats.jobs_completed,
            summary.stats.jobs_failed,
            summary.stats.jobs_rejected,
            summary.stats.pauses,
            summary.stats.resumes,
            summary.peers_seen
        );
    }

    /// Serve remote pipeline stage RPCs over the bound QUIC transport until cancelled or
    /// `max_cycles` successful requests have been served.
    #[cfg(feature = "p2p-quic")]
    fn serve_pipeline_loop(
        transport: &QuicP2pTransport,
        local_id: &str,
        stage: &PipelineStage,
        max_requests: Option<usize>,
    ) {
        let mut served = 0usize;
        loop {
            if max_requests.is_some_and(|limit| served >= limit) {
                break;
            }
            match serve_pipeline_stage_once(transport, local_id, stage, ActivationCodec::F32) {
                Ok(()) => {
                    served += 1;
                    println!(
                        "Pipeline stage request served: layers={}..{} count={served}",
                        stage.layer_range.start, stage.layer_range.end
                    );
                }
                Err(err) => {
                    tracing::debug!(error = %err, "pipeline stage request failed; continuing");
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
        }
    }

    /// Validate an IoT bridge transport label and endpoint requirement.
    fn validate_bridge_transport(transport: &str, endpoint: Option<&str>) -> Result<String> {
        let normalized = transport.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "simulated" => Ok(normalized),
            "serial" | "mqtt" | "http" => {
                if endpoint.is_none_or(|value| value.trim().is_empty()) {
                    bail!(
                        "IoT bridge transport `{normalized}` requires --bridge-endpoint (device path / broker URL / HTTP URL)"
                    );
                }
                Ok(normalized)
            }
            other => bail!(
                "invalid --bridge-transport `{other}`; expected simulated | serial | mqtt | http"
            ),
        }
    }

    /// Resolve the bridge device descriptor from CLI flags.
    fn bridge_device_from_args(
        args: &WorkerArgs,
    ) -> Result<bitos_ai_net::marketplace::IotBridgeDevice> {
        let mode = bitos_ai_net::marketplace::ServiceMode::parse(&args.bridge_mode)
            .map_err(anyhow::Error::from)
            .with_context(|| format!("invalid --bridge-mode `{}`", args.bridge_mode))?;
        let device = bitos_ai_net::marketplace::IotBridgeDevice::esp32_simulated(
            args.bridge_device_id.trim(),
            args.bridge_metric.trim(),
            args.bridge_unit.trim(),
            mode,
            args.bridge_price_msats,
        );
        device
            .validate()
            .map_err(anyhow::Error::from)
            .context("invalid IoT bridge device configuration")?;
        Ok(device)
    }

    /// Lightweight IoT gateway bridge mode (`--role bridge`).
    ///
    /// Advertises a `kind: 31990` `service: iot-sensor` capability when relays are
    /// configured, and runs a deterministic simulated ESP32 sensor read for
    /// self-test/demo cycles.
    #[cfg(feature = "nostr")]
    fn run_iot_bridge_mode(
        args: &WorkerArgs,
        keys: &NostrKeypair,
        relays: Option<&[String]>,
        reconnect_policy: &ReconnectPolicy,
    ) -> Result<()> {
        use bitos_ai_net::marketplace::{IotBridge, MockPaymentAdapter, SimulatedEsp32Sensor};

        let transport =
            validate_bridge_transport(&args.bridge_transport, args.bridge_endpoint.as_deref())?;
        let device = bridge_device_from_args(args)?;
        let mut bridge = IotBridge::new(
            Box::new(SimulatedEsp32Sensor::new(
                device.device_id.clone(),
                device.metric.clone(),
                device.unit.clone(),
            )),
            MockPaymentAdapter::new(42),
        );
        bridge
            .register_device(device.clone())
            .map_err(anyhow::Error::from)
            .context("failed to register IoT bridge device")?;
        let profile = bridge
            .worker_profile(&device.device_id, &keys.pubkey_hex())
            .map_err(anyhow::Error::from)
            .context("failed to build IoT bridge worker profile")?;
        println!("BitOS Intelligence IoT Bridge");
        println!("  role: bridge");
        println!("  device_id: {}", device.device_id);
        println!("  service: {}", device.service);
        println!("  hardware_class: {}", device.hardware_class);
        println!("  mode: {}", device.mode.as_str());
        println!(
            "  pricing: {} msats ({})",
            device.pricing.amount_msats,
            device.pricing.unit.as_str()
        );
        println!("  metric: {} ({})", device.metric, device.unit);
        println!("  transport: {transport}");
        println!(
            "  endpoint: {}",
            args.bridge_endpoint.as_deref().unwrap_or("simulated")
        );
        println!("  node_pubkey: {}", keys.pubkey_hex());
        let profile_json = serde_json::to_string(&profile)
            .context("failed to serialize IoT bridge worker profile")?;
        println!("  worker_profile: {profile_json}");

        if let Some(relay_urls) = relays {
            let ws = WebSocketRelayTransport::new(relay_urls.to_vec())
                .context("failed to initialize Nostr WebSocket relay transport")?
                .with_reconnect_policy(*reconnect_policy);
            let pool = RelayPool::new(relay_urls.to_vec(), ws)
                .context("failed to initialize Nostr relay pool")?;
            let advertisement = bridge
                .advertise_event(keys, &device.device_id)
                .context("failed to build IoT bridge capability advertisement")?;
            pool.publish(advertisement.clone())
                .context("failed to publish IoT bridge capability advertisement")?;
            println!(
                "  advertised: kind={} event_id={} service={}",
                advertisement.kind, advertisement.id, device.service
            );
        }

        if args.max_cycles == Some(1) {
            let response = bridge
                .handle_request(
                    Some(&device.device_id),
                    Some(&device.metric),
                    "bridge-selftest",
                    args.bridge_price_msats,
                )
                .map_err(anyhow::Error::from)
                .context("IoT bridge self-test sensor read failed")?;
            println!("  selftest: {}", response.output_text);
            if let Some(invoice) = response.invoice {
                println!("  selftest_invoice: {}", invoice.invoice);
            }
        }
        Ok(())
    }

    /// Non-Nostr fallback bridge mode (still validates flags and performs a simulated read).
    #[cfg(not(feature = "nostr"))]
    fn run_iot_bridge_mode(
        args: &WorkerArgs,
        keys: &NostrKeypair,
        _relays: Option<&[String]>,
        _reconnect_policy: &ReconnectPolicy,
    ) -> Result<()> {
        use bitos_ai_net::marketplace::{IotBridge, MockPaymentAdapter, SimulatedEsp32Sensor};
        let transport =
            validate_bridge_transport(&args.bridge_transport, args.bridge_endpoint.as_deref())?;
        let device = bridge_device_from_args(args)?;
        let mut bridge = IotBridge::new(
            Box::new(SimulatedEsp32Sensor::new(
                device.device_id.clone(),
                device.metric.clone(),
                device.unit.clone(),
            )),
            MockPaymentAdapter::new(42),
        );
        bridge
            .register_device(device.clone())
            .map_err(anyhow::Error::from)?;
        println!("BitOS Intelligence IoT Bridge");
        println!("  role: bridge");
        println!("  device_id: {}", device.device_id);
        println!("  service: {}", device.service);
        println!("  mode: {}", device.mode.as_str());
        println!("  transport: {transport}");
        println!("  node_pubkey: {}", keys.pubkey_hex());
        if args.max_cycles == Some(1) {
            let response = bridge
                .handle_request(
                    Some(&device.device_id),
                    Some(&device.metric),
                    "bridge-selftest",
                    args.bridge_price_msats,
                )
                .map_err(anyhow::Error::from)?;
            println!("  selftest: {}", response.output_text);
        }
        Ok(())
    }

    /// Run the volunteer worker runtime loop.
    #[allow(clippy::too_many_lines)]
    pub fn run_worker_runtime(args: &WorkerArgs) -> Result<()> {
        let services = crate::cli::validate_service_types(&args.services)
            .map_err(|err| anyhow::anyhow!("invalid --service list: {err}"))?;
        let reconnect_policy =
            resolve_reconnect_policy(args.reconnect_initial_ms, args.reconnect_max_ms)?;
        let role = resolve_role(&args.role)?;
        let layers = parse_layers(&args.layers)?;
        let guard_cfg = build_guard_config(args)?;
        let relays = parse_optional_relays(args.relays.as_deref())?;
        tracing::debug!(?services, "validated worker capability services");
        let keys = resolve_worker_keys()?;
        let node_id = match args.node_id.as_deref().map(str::trim) {
            Some("") => bail!("--node-id must not be empty"),
            Some(value) => value.to_owned(),
            None => keys.pubkey_hex(),
        };
        let npub = keys.npub().context("failed to encode worker npub")?;

        if role == "bridge" {
            return run_iot_bridge_mode(args, &keys, relays.as_deref(), &reconnect_policy);
        }

        // Keep the QUIC transport binding alive for the full worker loop so the
        // endpoint continues accepting and serving P2P streams until shutdown.
        #[cfg(feature = "p2p-quic")]
        let p2p_binding = build_p2p_transport(args, &node_id)?;
        #[cfg(feature = "p2p-quic")]
        let layer_range = if role == "inference" {
            parse_layer_range(&args.layers)?
        } else {
            None
        };
        #[cfg(feature = "p2p-quic")]
        let p2p_ticket = p2p_binding
            .as_ref()
            .map(|(_, ticket)| crate::cluster::ticket_with_layers(ticket, layer_range.as_ref()));

        #[cfg(not(feature = "p2p-quic"))]
        let _p2p_binding = build_p2p_transport(args, &node_id)?;
        #[cfg(not(feature = "p2p-quic"))]
        let p2p_ticket: Option<String> = None;

        let bench = run_startup_compute_benchmark(32, 3)
            .context("startup compute micro-benchmark failed")?;
        let mut runtime =
            WorkerRuntime::new(guard_cfg.clone()).context("failed to initialize worker runtime")?;

        let layers_label = layers.map_or_else(|| "auto".to_owned(), |count| count.to_string());
        println!("BitOS Intelligence Worker");
        println!("  role: {role}");
        println!("  layers: {layers_label}");
        println!("  node_pubkey: {node_id}");
        println!("  npub: {npub}");
        println!(
            "  compute_score: {:.2} (gflops={:.3})",
            bench.compute_score, bench.gflops
        );
        println!(
            "  guard: idle_only={}, max_cpu={}%, max_ram={}MB, max_vram={}MB, max_temp={}C, pause_on_battery={}, min_user_idle_secs={}s",
            guard_cfg.idle_only,
            guard_cfg.max_cpu_percent,
            guard_cfg.max_ram_mb,
            guard_cfg.max_vram_mb,
            guard_cfg.max_temp_celsius,
            guard_cfg.pause_on_battery,
            guard_cfg.min_user_idle_secs
        );
        println!("  lan_mdns: {}", args.lan_mdns);
        println!(
            "  relays: {}",
            relays
                .as_ref()
                .map_or_else(|| "none".to_owned(), |urls| urls.join(","))
        );
        println!("  interval_ms: {}", args.interval_ms);
        println!(
            "  reconnect_ms: initial={}, max={}",
            reconnect_policy.initial_delay_ms, reconnect_policy.max_delay_ms
        );
        println!(
            "  max_cycles: {}",
            args.max_cycles
                .map_or_else(|| "continuous".to_owned(), |limit| limit.to_string())
        );
        match p2p_ticket.as_deref() {
            Some(ticket) => println!("  p2p_quic: enabled (ticket: {ticket})"),
            None => println!("  p2p_quic: disabled"),
        }

        #[cfg(feature = "p2p-quic")]
        if let Some(range) = layer_range.clone() {
            let Some((transport, _ticket)) = p2p_binding.as_ref() else {
                bail!(
                    "`worker --role inference --layers {}..{}` requires `--p2p-quic` with `--p2p-cert`/`--p2p-key`",
                    range.start,
                    range.end
                );
            };
            let loaded = crate::model_io::load_local_model(
                args.model.as_deref(),
                args.tokenizer.as_deref(),
                "bitos-nano-worker",
            )
            .context("failed to load model for pipeline inference stage")?;
            let dense = loaded
                .dequantize_f32()
                .context("failed to load dense weights for pipeline stage")?;
            let total_layers = dense.config().n_layers;
            let is_first = range.start == 0;
            let is_last = range.end == total_layers;
            let stage = PipelineStage::from_model(
                node_id.clone(),
                &dense,
                range.clone(),
                is_first,
                is_last,
            )
            .map_err(anyhow::Error::from)
            .with_context(|| {
                format!(
                    "failed to build pipeline stage for layers {}..{} of {total_layers}",
                    range.start, range.end
                )
            })?;
            println!(
                "Pipeline stage ready: layers={}..{} demo_model={} node={}",
                range.start, range.end, loaded.model_name, node_id
            );
            serve_pipeline_loop(transport, &node_id, &stage, args.max_cycles);
            return Ok(());
        }

        #[cfg(feature = "p2p-quic")]
        if role == "trainer" && !args.peers.is_empty() {
            let Some((transport, _ticket)) = p2p_binding.as_ref() else {
                bail!(
                    "`worker --role trainer` with `--peers` requires `--p2p-quic` with `--p2p-cert`/`--p2p-key`"
                );
            };
            for raw in &args.peers {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let ticket = P2pTicket::decode(trimmed).with_context(|| {
                    format!(
                        "invalid --peers ticket `{trimmed}`: expected `bitos-p2p://<node_id>?direct=<addr>&relay=`"
                    )
                })?;
                if ticket.node_id != node_id {
                    transport
                        .register_ticket(&ticket)
                        .with_context(|| format!("failed to register peer `{}`", ticket.node_id))?;
                }
            }
            crate::cmd_train::run_worker_trainer(args, transport, &node_id)?;
            return Ok(());
        }

        #[cfg(feature = "nostr")]
        let mut capability_sink: Option<NostrCapabilitySink> = None;
        #[cfg(feature = "nostr")]
        if let Some(relay_urls) = relays.clone() {
            let template = build_capability_template(&keys, args, p2p_ticket.clone());
            let sink =
                NostrCapabilitySink::new(relay_urls, keys.clone(), template, reconnect_policy)?;
            capability_sink = Some(sink);
        }
        #[cfg(not(feature = "nostr"))]
        let mut capability_sink: Option<NoopCapabilitySink> = Some(NoopCapabilitySink);
        #[cfg(not(feature = "nostr"))]
        if relays.is_some() {
            bail!("`--relays` requires the `nostr` Cargo feature");
        }

        let mut host_sampler = LiveHostSampler::new();

        #[cfg(feature = "lan-mdns")]
        if args.lan_mdns {
            match UdpLanTransport::bind_multicast() {
                Ok(transport) => {
                    let ttl_secs = compute_lan_ttl_secs(args.interval_ms);
                    let discovery = LanDiscovery::new(node_id.clone(), transport);
                    let mut lan_ops = DiscoveryLanOps::new(
                        node_id.clone(),
                        discovery,
                        args.max_ram,
                        guard_cfg.max_vram_mb,
                        ttl_secs,
                    );
                    let summary = run_worker_loop(
                        args,
                        &mut runtime,
                        |_cycle| host_sampler.sample(),
                        Some(&mut lan_ops),
                        capability_sink.as_mut(),
                        &role,
                        bench.compute_score,
                    );
                    print_loop_summary(&summary);
                    return Ok(());
                }
                Err(err) => {
                    println!(
                        "Warning: LAN mDNS unavailable ({err}); continuing without LAN discovery"
                    );
                }
            }
        }

        let summary = run_worker_loop(
            args,
            &mut runtime,
            |_cycle| host_sampler.sample(),
            None,
            capability_sink.as_mut(),
            &role,
            bench.compute_score,
        );
        print_loop_summary(&summary);
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn base_args() -> WorkerArgs {
            WorkerArgs {
                action: None,
                role: "inference".to_owned(),
                services: vec!["llm-inference".to_owned()],
                layers: "auto".to_owned(),
                model: None,
                tokenizer: None,
                node_id: None,
                train_data: None,
                peers: Vec::new(),
                sync_every: None,
                shard_index: 0,
                num_shards: 1,
                train_rounds: 1,
                train_output: None,
                cluster_npub: None,
                lan_mdns: true,
                idle_only: true,
                max_cpu: 70,
                max_ram: 4_096,
                max_temp: 75,
                pause_on_battery: true,
                relays: None,
                interval_ms: 0,
                max_cycles: Some(4),
                p2p_quic: false,
                p2p_bind: None,
                p2p_cert: Vec::new(),
                p2p_key: None,
                p2p_ca: Vec::new(),
                p2p_server_name: "localhost".to_owned(),
                p2p_bootstrap: Vec::new(),
                reconnect_initial_ms: None,
                reconnect_max_ms: None,
                bridge_device_id: "esp32-01".to_owned(),
                bridge_metric: "temperature".to_owned(),
                bridge_unit: "celsius".to_owned(),
                bridge_mode: "free".to_owned(),
                bridge_price_msats: 0,
                bridge_transport: "simulated".to_owned(),
                bridge_endpoint: None,
            }
        }

        fn healthy_telemetry() -> HostTelemetry {
            HostTelemetry {
                cpu_percent: 10,
                used_ram_mb: 512,
                used_vram_mb: 0,
                temp_celsius: 45,
                on_battery: false,
                user_idle_secs: 120,
            }
        }

        fn overloaded_telemetry() -> HostTelemetry {
            HostTelemetry {
                cpu_percent: 95,
                used_ram_mb: 512,
                used_vram_mb: 0,
                temp_celsius: 45,
                on_battery: false,
                user_idle_secs: 120,
            }
        }

        struct RecordingSink {
            statuses: Vec<NodeStatus>,
        }

        impl RecordingSink {
            fn new() -> Self {
                Self {
                    statuses: Vec::new(),
                }
            }
        }

        impl WorkerCapabilitySink for RecordingSink {
            fn update(&mut self, status: NodeStatus) -> Result<String> {
                self.statuses.push(status);
                Ok(format!("event-{}", self.statuses.len()))
            }
        }

        #[test]
        fn parses_roles_layers_relays_and_validates_guard_bounds() {
            assert_eq!(resolve_role(" AUTO ").unwrap(), "auto");
            assert_eq!(resolve_role("Inference").unwrap(), "inference");
            let role_err = resolve_role("miner").unwrap_err();
            assert!(role_err.to_string().contains("valid roles"));

            assert_eq!(parse_layers("auto").unwrap(), None);
            assert_eq!(parse_layers(" 4 ").unwrap(), Some(4));
            assert_eq!(parse_layer_range(" 4 ").unwrap(), Some(0..4));
            assert_eq!(parse_layer_range("2..4").unwrap(), Some(2..4));
            assert!(parse_layer_range("4..2").is_err());
            assert!(parse_layer_range("a..4").is_err());
            assert!(parse_layers("0").is_err());
            assert!(parse_layers("-1").is_err());
            assert!(parse_layers("many").is_err());

            assert_eq!(parse_optional_relays(None).unwrap(), None);
            assert_eq!(
                parse_optional_relays(Some(" ws://a.example , , ws://b.example ")).unwrap(),
                Some(vec![
                    "ws://a.example".to_owned(),
                    "ws://b.example".to_owned()
                ])
            );
            assert!(parse_optional_relays(Some(" , ")).is_err());

            assert!(build_guard_config(&base_args()).is_ok());

            let mut invalid_ram = base_args();
            invalid_ram.max_ram = 0;
            assert!(build_guard_config(&invalid_ram).is_err());

            let mut invalid_cpu = base_args();
            invalid_cpu.max_cpu = 101;
            assert!(build_guard_config(&invalid_cpu).is_err());

            let mut invalid_temp = base_args();
            invalid_temp.max_temp = 121;
            assert!(build_guard_config(&invalid_temp).is_err());

            let mut zero_cycles = base_args();
            zero_cycles.max_cycles = Some(0);
            assert!(build_guard_config(&zero_cycles).is_err());
        }

        #[test]
        fn maps_state_to_capability_status_and_parses_telemetry_defaults() {
            assert_eq!(
                node_status_for_state(WorkerState::Active, false),
                NodeStatus::Online
            );
            assert_eq!(
                node_status_for_state(WorkerState::Active, true),
                NodeStatus::IdleOnly
            );
            assert_eq!(
                node_status_for_state(WorkerState::Draining, false),
                NodeStatus::Busy
            );
            assert_eq!(
                node_status_for_state(WorkerState::Paused, false),
                NodeStatus::Offline
            );

            let defaults = telemetry_from_getter(|_| None);
            assert_eq!(defaults, healthy_telemetry());

            let overridden = telemetry_from_getter(|key| match key {
                "BITOS_AI_WORKER_CPU_PERCENT" => Some("25".to_owned()),
                "BITOS_AI_WORKER_USED_RAM_MB" => Some("1024".to_owned()),
                "BITOS_AI_WORKER_USED_VRAM_MB" => Some("256".to_owned()),
                "BITOS_AI_WORKER_TEMP_C" => Some("55".to_owned()),
                "BITOS_AI_WORKER_ON_BATTERY" => Some("YeS".to_owned()),
                "BITOS_AI_WORKER_USER_IDLE_SECS" => Some("300".to_owned()),
                _ => None,
            });
            assert_eq!(
                overridden,
                HostTelemetry {
                    cpu_percent: 25,
                    used_ram_mb: 1_024,
                    used_vram_mb: 256,
                    temp_celsius: 55,
                    on_battery: true,
                    user_idle_secs: 300,
                }
            );

            // Invalid values fall back to defaults without panicking.
            let invalid = telemetry_from_getter(|key| match key {
                "BITOS_AI_WORKER_CPU_PERCENT" => Some("hot".to_owned()),
                "BITOS_AI_WORKER_USED_RAM_MB" => Some("-5".to_owned()),
                "BITOS_AI_WORKER_ON_BATTERY" => Some("maybe".to_owned()),
                "BITOS_AI_WORKER_USER_IDLE_SECS" => Some("soon".to_owned()),
                _ => None,
            });
            assert_eq!(invalid, healthy_telemetry());
        }

        #[test]
        fn live_sampler_reads_cpu_and_ram_and_env_overrides_take_precedence() {
            let mut sampler = LiveHostSampler::new();
            let first = sampler.sample();
            assert!(first.cpu_percent <= 100);
            assert!(first.used_ram_mb > 0);
            let second = sampler.sample();
            assert!(second.cpu_percent <= 100);
            assert!(second.used_ram_mb > 0);

            let mut overridden = healthy_telemetry();
            apply_env_overrides(&mut overridden, |key| match key {
                "BITOS_AI_WORKER_CPU_PERCENT" => Some("77".to_owned()),
                "BITOS_AI_WORKER_USED_RAM_MB" => Some("4096".to_owned()),
                "BITOS_AI_WORKER_ON_BATTERY" => Some("true".to_owned()),
                "BITOS_AI_WORKER_USER_IDLE_SECS" => Some("10".to_owned()),
                _ => None,
            });
            assert_eq!(overridden.cpu_percent, 77);
            assert_eq!(overridden.used_ram_mb, 4_096);
            assert!(overridden.on_battery);
            assert_eq!(overridden.user_idle_secs, 10);

            // Invalid overrides must not clobber live measurements with defaults.
            let mut live = healthy_telemetry();
            live.cpu_percent = 33;
            live.used_ram_mb = 1_234;
            apply_env_overrides(&mut live, |key| match key {
                "BITOS_AI_WORKER_CPU_PERCENT" => Some("hot".to_owned()),
                "BITOS_AI_WORKER_USED_RAM_MB" => Some("-5".to_owned()),
                "BITOS_AI_WORKER_ON_BATTERY" => Some("maybe".to_owned()),
                _ => None,
            });
            assert_eq!(live.cpu_percent, 33);
            assert_eq!(live.used_ram_mb, 1_234);
            assert!(!live.on_battery);
        }

        #[test]
        fn worker_loop_pauses_resumes_and_emits_capability_heartbeats() {
            let args = base_args();
            let guard_cfg = build_guard_config(&args).unwrap();
            let mut runtime = WorkerRuntime::new(guard_cfg).unwrap();
            let mut sink = RecordingSink::new();
            let script = [
                healthy_telemetry(),
                overloaded_telemetry(),
                overloaded_telemetry(),
                healthy_telemetry(),
            ];

            let summary = run_worker_loop(
                &args,
                &mut runtime,
                |cycle| script[cycle % script.len()],
                None,
                Some(&mut sink),
                "inference",
                12.5,
            );

            assert_eq!(summary.cycles, 4);
            assert_eq!(
                summary.states,
                vec![
                    WorkerState::Active,
                    WorkerState::Paused,
                    WorkerState::Paused,
                    WorkerState::Active
                ]
            );
            assert_eq!(summary.transitions, 2);
            assert_eq!(summary.final_state, WorkerState::Active);
            assert_eq!(summary.stats.pauses, 1);
            assert_eq!(summary.stats.resumes, 1);
            assert_eq!(summary.peers_seen, 0);

            assert_eq!(
                sink.statuses,
                vec![
                    NodeStatus::IdleOnly,
                    NodeStatus::Offline,
                    NodeStatus::IdleOnly
                ]
            );
        }

        #[cfg(feature = "lan-mdns")]
        #[test]
        fn worker_loop_announces_and_discovers_lan_peers() {
            use bitos_ai_net::worker::InMemoryLanBus;

            let args = base_args();
            let guard_cfg = build_guard_config(&args).unwrap();
            let mut runtime = WorkerRuntime::new(guard_cfg.clone()).unwrap();

            let bus = InMemoryLanBus::new();
            let now = unix_now();
            let peer = LanPeerAnnouncement {
                node_id: "pi5-peer".to_owned(),
                host: "192.168.1.42".to_owned(),
                port: WORKER_LAN_PORT,
                role: "worker".to_owned(),
                compute_score: 7.5,
                ram_mb: 8_192,
                vram_mb: 0,
                ttl_secs: 60,
                announced_at: now,
            };
            bus.send_beacon(&peer.encode_wire()).unwrap();

            let discovery = LanDiscovery::new("local-worker", bus.clone());
            let mut lan_ops = DiscoveryLanOps::new(
                "local-worker".to_owned(),
                discovery,
                args.max_ram,
                guard_cfg.max_vram_mb,
                compute_lan_ttl_secs(args.interval_ms),
            );

            let script = [
                healthy_telemetry(),
                overloaded_telemetry(),
                healthy_telemetry(),
                healthy_telemetry(),
            ];
            let summary = run_worker_loop(
                &args,
                &mut runtime,
                |cycle| script[cycle % script.len()],
                Some(&mut lan_ops),
                None::<&mut RecordingSink>,
                "inference",
                3.25,
            );

            assert_eq!(summary.cycles, 4);
            assert_eq!(summary.peers_seen, 1);
            // Peer beacon + at least one local announcement broadcast on the LAN bus.
            let packets = bus.recv_beacons().unwrap();
            assert!(packets.len() >= 2);
            let own = packets
                .iter()
                .filter_map(|raw| LanPeerAnnouncement::decode_wire(raw).ok())
                .filter(|announcement| announcement.node_id == "local-worker")
                .collect::<Vec<_>>();
            assert_ne!(own.len(), 0);
            assert_eq!(own[0].role, "inference");
            assert_eq!(own[0].ram_mb, args.max_ram);
            assert_eq!(own[0].vram_mb, guard_cfg.max_vram_mb);
        }

        #[test]
        fn nsec_parse_error_never_contains_raw_secret() {
            let raw_nsec = "nsec1definitely-not-a-valid-secret";
            let err = parse_nsec_secret(raw_nsec).unwrap_err();
            let rendered = format!("{err:#}");
            assert!(!rendered.contains(raw_nsec));
            assert!(rendered.contains("nsec1"));
        }

        #[cfg(feature = "nostr")]
        #[test]
        fn capability_template_advertises_worker_identity_and_quantizations() {
            let keys = NostrKeypair::generate_seeded(77);
            let args = base_args();
            let template = build_capability_template(&keys, &args, None);

            assert_eq!(template.node_pubkey, keys.pubkey_hex());
            assert_eq!(template.models, vec!["bitos-nano".to_owned()]);
            assert_eq!(
                template.quantizations,
                vec!["f32".to_owned(), "q8".to_owned(), "q4".to_owned()]
            );
            assert_eq!(template.vram_mb, 0);
            assert_eq!(template.ram_mb, args.max_ram);
            assert_eq!(template.price_msats_per_1k_tokens, 0);
            assert_eq!(template.p2p_ticket, None);
            assert_eq!(template.service_types, vec!["llm-inference".to_owned()]);
            assert!(template.x25519_pubkey_hex.is_some());
        }

        #[cfg(feature = "nostr")]
        #[test]
        fn capability_template_advertises_configured_services() {
            let keys = NostrKeypair::generate_seeded(77);
            let mut args = base_args();
            args.services = vec![
                " LLM-Inference ".to_owned(),
                "embedding".to_owned(),
                "embedding".to_owned(),
                String::new(),
            ];
            let template = build_capability_template(&keys, &args, None);
            assert_eq!(
                template.service_types,
                vec!["llm-inference".to_owned(), "embedding".to_owned()]
            );
            let capability =
                NodeCapability::from_event(&template.to_signed_event(&keys).unwrap()).unwrap();
            assert_eq!(
                capability.service_types,
                vec!["llm-inference".to_owned(), "embedding".to_owned()]
            );
        }

        #[cfg(feature = "nostr")]
        #[test]
        fn capability_template_advertises_p2p_ticket_when_provided() {
            let keys = NostrKeypair::generate_seeded(77);
            let args = base_args();
            let ticket = "bitos-p2p://node-a?direct=127.0.0.1:9001".to_owned();
            let template = build_capability_template(&keys, &args, Some(ticket.clone()));
            assert_eq!(template.p2p_ticket.as_deref(), Some(ticket.as_str()));
        }

        #[test]
        fn p2p_flags_require_p2p_quic() {
            fn assert_rejected(name: &str, mutate: impl FnOnce(&mut WorkerArgs)) {
                let mut args = base_args();
                mutate(&mut args);
                let Err(err) = build_p2p_transport(&args, "node-a") else {
                    panic!("expected `{name}` to be rejected without --p2p-quic");
                };
                let message = format!("{err:#}");
                assert!(message.contains("--p2p-quic"), "{name}: {message}");
            }

            assert_rejected("p2p_bind", |args| {
                args.p2p_bind = Some("127.0.0.1:0".to_owned());
            });
            assert_rejected("p2p_cert", |args| {
                args.p2p_cert = vec![std::path::PathBuf::from("cert.der")];
            });
            assert_rejected("p2p_key", |args| {
                args.p2p_key = Some(std::path::PathBuf::from("key.der"));
            });
            assert_rejected("p2p_ca", |args| {
                args.p2p_ca = vec![std::path::PathBuf::from("ca.der")];
            });
            assert_rejected("p2p_bootstrap", |args| {
                args.p2p_bootstrap = vec!["bitos-p2p://peer?direct=127.0.0.1:9001".to_owned()];
            });
            assert_rejected("p2p_server_name", |args| {
                args.p2p_server_name = "node.example".to_owned();
            });

            let binding = build_p2p_transport(&base_args(), "node-a").unwrap();
            assert!(binding.is_none());
        }

        #[cfg(not(feature = "p2p-quic"))]
        #[test]
        fn p2p_quic_requires_cargo_feature_when_not_compiled_in() {
            let mut args = base_args();
            args.p2p_quic = true;
            let Err(err) = build_p2p_transport(&args, "node-a") else {
                panic!("expected missing `p2p-quic` feature error");
            };
            assert!(
                err.to_string().contains("p2p-quic"),
                "unexpected error: {err:#}"
            );
        }

        #[cfg(feature = "p2p-quic")]
        mod p2p_quic_tests {
            use std::path::PathBuf;
            use std::time::{SystemTime, UNIX_EPOCH};

            use bitos_ai_net::p2p::P2pTransport;

            use super::*;

            const CA_CERT_PATH: &str =
                concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/ca_cert.der");
            const SERVER_CERT_PATH: &str = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/server_cert.der"
            );
            const SERVER_KEY_PATH: &str = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/server_key_pkcs8.der"
            );
            const CA_CERT_PEM_PATH: &str =
                concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/ca_cert.pem");
            const SERVER_CERT_PEM_PATH: &str = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/server_cert.pem"
            );
            const SERVER_CHAIN_PEM_PATH: &str = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/server_chain.pem"
            );
            const SERVER_KEY_PEM_PATH: &str = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/server_key_pkcs8.pem"
            );
            const SERVER_KEY_PKCS1_PEM_PATH: &str = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/server_key_pkcs1.pem"
            );

            fn p2p_args() -> WorkerArgs {
                let mut args = base_args();
                args.p2p_quic = true;
                args.p2p_bind = Some("127.0.0.1:0".to_owned());
                args.p2p_cert = vec![PathBuf::from(SERVER_CERT_PATH)];
                args.p2p_key = Some(PathBuf::from(SERVER_KEY_PATH));
                args.p2p_ca = vec![PathBuf::from(CA_CERT_PATH)];
                args
            }

            #[test]
            fn build_p2p_transport_binds_and_encodes_ticket() {
                let args = p2p_args();
                let Some((transport, ticket)) =
                    build_p2p_transport(&args, "worker-node-a").unwrap()
                else {
                    panic!("expected QUIC transport binding");
                };
                assert_eq!(transport.local_id(), "worker-node-a");
                let local_addr = transport.local_addr().unwrap();
                assert_ne!(local_addr.port(), 0);

                let decoded = P2pTicket::decode(&ticket).unwrap();
                assert_eq!(decoded.node_id, "worker-node-a");
                assert_eq!(
                    decoded.direct_addr.as_deref(),
                    Some(local_addr.to_string().as_str())
                );
                assert_eq!(transport.ticket().unwrap().encode(), ticket);
            }

            #[test]
            fn build_p2p_transport_accepts_pem_cert_key_and_ca() {
                let mut args = p2p_args();
                args.p2p_cert = vec![PathBuf::from(SERVER_CERT_PEM_PATH)];
                args.p2p_key = Some(PathBuf::from(SERVER_KEY_PEM_PATH));
                args.p2p_ca = vec![PathBuf::from(CA_CERT_PEM_PATH)];
                let Some((transport, ticket)) =
                    build_p2p_transport(&args, "worker-node-pem").unwrap()
                else {
                    panic!("expected PEM QUIC transport binding");
                };
                assert_eq!(transport.local_id(), "worker-node-pem");
                let decoded = P2pTicket::decode(&ticket).unwrap();
                assert_eq!(decoded.node_id, "worker-node-pem");
                assert_eq!(
                    decoded.direct_addr.as_deref(),
                    Some(transport.local_addr().unwrap().to_string().as_str())
                );
            }

            #[test]
            fn build_p2p_transport_accepts_multi_cert_pem_bundle() {
                let mut args = p2p_args();
                args.p2p_cert = vec![PathBuf::from(SERVER_CHAIN_PEM_PATH)];
                args.p2p_key = Some(PathBuf::from(SERVER_KEY_PEM_PATH));
                args.p2p_ca = vec![PathBuf::from(CA_CERT_PEM_PATH)];
                let Some((transport, ticket)) =
                    build_p2p_transport(&args, "worker-node-bundle").unwrap()
                else {
                    panic!("expected PEM bundle QUIC transport binding");
                };
                assert_eq!(transport.local_id(), "worker-node-bundle");
                let decoded = P2pTicket::decode(&ticket).unwrap();
                assert_eq!(decoded.node_id, "worker-node-bundle");
                assert!(decoded.direct_addr.is_some());
            }

            #[test]
            fn build_p2p_transport_rejects_unsupported_key_and_malformed_pem() {
                let mut pkcs1 = p2p_args();
                pkcs1.p2p_key = Some(PathBuf::from(SERVER_KEY_PKCS1_PEM_PATH));
                let Err(err) = build_p2p_transport(&pkcs1, "node-a") else {
                    panic!("expected unsupported key format error");
                };
                let message = format!("{err:#}");
                assert!(
                    message.contains("openssl pkcs8 -topk8 -nocrypt"),
                    "{message}"
                );
                let key_pem = std::fs::read_to_string(SERVER_KEY_PKCS1_PEM_PATH).unwrap();
                let key_body = key_pem
                    .lines()
                    .find(|line| !line.starts_with("-----") && !line.trim().is_empty())
                    .and_then(|line| line.get(..24))
                    .unwrap();
                assert!(!message.contains(key_body), "error leaked key material");

                let nanos = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos();
                let malformed_path = std::env::temp_dir().join(format!(
                    "bitos-ai-malformed-cert-{}-{nanos}.pem",
                    std::process::id()
                ));
                std::fs::write(
                    &malformed_path,
                    b"-----BEGIN CERTIFICATE-----\nnot-base64!!!\n-----END CERTIFICATE-----\n",
                )
                .unwrap();
                let mut malformed = p2p_args();
                malformed.p2p_cert = vec![malformed_path.clone()];
                let Err(err) = build_p2p_transport(&malformed, "node-a") else {
                    panic!("expected malformed PEM certificate error");
                };
                let message = format!("{err:#}");
                assert!(message.contains("PEM"), "{message}");
                assert!(
                    message.contains(&malformed_path.display().to_string()),
                    "{message}"
                );
                assert!(!message.contains("not-base64"), "{message}");
                let _ = std::fs::remove_file(&malformed_path);
            }

            #[test]
            fn build_p2p_transport_rejects_missing_and_invalid_inputs() {
                let mut missing_cert = p2p_args();
                missing_cert.p2p_cert.clear();
                let Err(err) = build_p2p_transport(&missing_cert, "node-a") else {
                    panic!("expected missing cert error");
                };
                assert!(err.to_string().contains("--p2p-cert"), "{err:#}");

                let mut missing_key = p2p_args();
                missing_key.p2p_key = None;
                let Err(err) = build_p2p_transport(&missing_key, "node-a") else {
                    panic!("expected missing key error");
                };
                assert!(err.to_string().contains("--p2p-key"), "{err:#}");

                let mut missing_file = p2p_args();
                missing_file.p2p_cert = vec![PathBuf::from("/nonexistent/bitos-cert.der")];
                let Err(err) = build_p2p_transport(&missing_file, "node-a") else {
                    panic!("expected nonexistent file error");
                };
                let message = format!("{err:#}");
                assert!(message.contains("/nonexistent/bitos-cert.der"), "{message}");

                let nanos = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos();
                let empty_path = std::env::temp_dir().join(format!(
                    "bitos-ai-empty-der-{}-{nanos}.der",
                    std::process::id()
                ));
                std::fs::write(&empty_path, []).unwrap();
                let mut empty_cert = p2p_args();
                empty_cert.p2p_cert = vec![empty_path.clone()];
                let Err(err) = build_p2p_transport(&empty_cert, "node-a") else {
                    panic!("expected empty cert file error");
                };
                let message = format!("{err:#}");
                assert!(message.contains("empty"), "{message}");
                let _ = std::fs::remove_file(&empty_path);

                let mut invalid_ticket = p2p_args();
                invalid_ticket.p2p_bootstrap = vec!["not-a-valid-ticket".to_owned()];
                let Err(err) = build_p2p_transport(&invalid_ticket, "node-a") else {
                    panic!("expected invalid bootstrap ticket error");
                };
                let message = format!("{err:#}");
                assert!(message.contains("--p2p-bootstrap"), "{message}");

                let mut empty_ticket = p2p_args();
                empty_ticket.p2p_bootstrap = vec!["  ".to_owned()];
                let Err(err) = build_p2p_transport(&empty_ticket, "node-a") else {
                    panic!("expected empty bootstrap ticket error");
                };
                assert!(err.to_string().contains("--p2p-bootstrap"), "{err:#}");

                let mut empty_bind = p2p_args();
                empty_bind.p2p_bind = Some("  ".to_owned());
                let Err(err) = build_p2p_transport(&empty_bind, "node-a") else {
                    panic!("expected empty bind address error");
                };
                assert!(err.to_string().contains("--p2p-bind"), "{err:#}");

                let mut empty_server_name = p2p_args();
                empty_server_name.p2p_server_name = " ".to_owned();
                let Err(err) = build_p2p_transport(&empty_server_name, "node-a") else {
                    panic!("expected empty server name error");
                };
                assert!(err.to_string().contains("--p2p-server-name"), "{err:#}");
            }

            #[test]
            fn build_p2p_transport_registers_bootstrap_peers_for_frames() {
                let Some((peer_transport, peer_ticket)) =
                    build_p2p_transport(&p2p_args(), "node-b").unwrap()
                else {
                    panic!("expected peer QUIC transport binding");
                };

                let mut args = p2p_args();
                args.p2p_bootstrap = vec![peer_ticket];
                let Some((transport, _ticket)) = build_p2p_transport(&args, "node-a").unwrap()
                else {
                    panic!("expected local QUIC transport binding");
                };

                transport.send_frame("node-b", 7, b"hi").unwrap();
                let received = peer_transport.recv_frame("node-b", 7).unwrap();
                assert_eq!(received, b"hi");
            }

            #[test]
            fn run_worker_with_p2p_quic_completes_bounded_cycles() {
                let mut args = p2p_args();
                args.lan_mdns = false;
                args.interval_ms = 0;
                args.max_cycles = Some(1);
                run_worker_runtime(&args).unwrap();
            }
        }

        #[test]
        fn run_worker_rejects_invalid_args_before_startup() {
            let mut bad_role = base_args();
            bad_role.role = "nope".to_owned();
            assert!(run_worker_runtime(&bad_role).is_err());

            let mut zero_cycles = base_args();
            zero_cycles.max_cycles = Some(0);
            assert!(run_worker_runtime(&zero_cycles).is_err());

            let mut bad_relays = base_args();
            bad_relays.relays = Some(" , ".to_owned());
            assert!(run_worker_runtime(&bad_relays).is_err());

            let mut bad_layers = base_args();
            bad_layers.layers = "0".to_owned();
            assert!(run_worker_runtime(&bad_layers).is_err());

            let mut bad_services = base_args();
            bad_services.services = vec!["bogus-service".to_owned()];
            let err = run_worker_runtime(&bad_services).unwrap_err();
            assert!(err.to_string().contains("unknown service type"), "{err:#}");

            let mut bad_initial = base_args();
            bad_initial.reconnect_initial_ms = Some(0);
            let err = run_worker_runtime(&bad_initial).unwrap_err();
            let rendered = format!("{err:#}");
            assert!(rendered.contains("--reconnect-initial-ms=0"));

            let mut bad_order = base_args();
            bad_order.reconnect_initial_ms = Some(100);
            bad_order.reconnect_max_ms = Some(50);
            let err = run_worker_runtime(&bad_order).unwrap_err();
            let rendered = format!("{err:#}");
            assert!(rendered.contains("--reconnect-initial-ms=100"));
            assert!(rendered.contains("--reconnect-max-ms=50"));
        }

        #[test]
        fn reconnect_policy_resolves_defaults_and_validates() {
            let default = resolve_reconnect_policy(None, None).unwrap();
            assert_eq!(default.initial_delay_ms, 500);
            assert_eq!(default.max_delay_ms, 30_000);

            let initial_only = resolve_reconnect_policy(Some(250), None).unwrap();
            assert_eq!(initial_only.initial_delay_ms, 250);
            assert_eq!(initial_only.max_delay_ms, 30_000);

            let custom = resolve_reconnect_policy(Some(10), Some(40)).unwrap();
            assert_eq!(custom.initial_delay_ms, 10);
            assert_eq!(custom.max_delay_ms, 40);

            let err = resolve_reconnect_policy(Some(0), None).unwrap_err();
            let rendered = format!("{err:#}");
            assert!(rendered.contains("reconnect initial delay must be > 0"));
            assert!(rendered.contains("--reconnect-initial-ms=0"));

            let err = resolve_reconnect_policy(Some(100), Some(50)).unwrap_err();
            let rendered = format!("{err:#}");
            assert!(rendered.contains("reconnect max delay must be >= initial delay"));
            assert!(rendered.contains("--reconnect-initial-ms=100"));
            assert!(rendered.contains("--reconnect-max-ms=50"));
        }

        #[test]
        fn bridge_role_is_valid_and_builds_iot_device() {
            assert_eq!(resolve_role("bridge").unwrap(), "bridge");
            let mut args = base_args();
            args.role = "bridge".to_owned();
            args.bridge_mode = "paid".to_owned();
            args.bridge_price_msats = 45;
            args.bridge_transport = "http".to_owned();
            assert!(validate_bridge_transport("http", None).is_err());
            args.bridge_endpoint = Some("http://127.0.0.1:8081/sensor".to_owned());
            assert_eq!(
                validate_bridge_transport(&args.bridge_transport, args.bridge_endpoint.as_deref())
                    .unwrap(),
                "http"
            );
            let device = bridge_device_from_args(&args).unwrap();
            assert_eq!(device.service, "iot-sensor");
            assert_eq!(device.hardware_class, "esp32");
            assert_eq!(device.pricing.amount_msats, 45);
            assert_eq!(device.mode.as_str(), "paid");
        }
    }
}
