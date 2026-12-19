//! `bitos-ai worker` — volunteer idle-compute worker runtime loop (T-10.1 / T-10.2).
//!
//! Runs the guard-driven worker control loop: startup compute micro-benchmark,
//! LAN mDNS peer announcements (optional), Nostr capability heartbeats (optional),
//! and bounded or continuous guard pause/resume evaluation.

#[cfg(not(feature = "idle-guard"))]
use anyhow::Result;

#[cfg(not(feature = "idle-guard"))]
use crate::cli::WorkerArgs;

#[cfg(not(feature = "idle-guard"))]
/// Run the volunteer worker runtime loop (requires the `idle-guard` Cargo feature).
pub fn run_worker(args: &WorkerArgs) -> Result<()> {
    let _ = args;
    anyhow::bail!(
        "`bitos-ai worker` requires the `idle-guard` Cargo feature (rebuild with `--features idle-guard`)"
    )
}

#[cfg(feature = "idle-guard")]
pub use worker_impl::run_worker;

#[cfg(feature = "idle-guard")]
mod worker_impl {
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use anyhow::{Context, Result, bail};
    #[cfg(feature = "nostr")]
    use bitos_ai_net::nostr::NodeCapability;
    use bitos_ai_net::nostr::{NodeStatus, NostrKeypair};
    use bitos_ai_net::worker::{
        HostTelemetry, WorkerGuardConfig, WorkerRuntime, WorkerRuntimeStats, WorkerState,
        run_startup_compute_benchmark,
    };

    use crate::cli::WorkerArgs;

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

    const VALID_ROLES: [&str; 5] = ["auto", "inference", "trainer", "draft", "coordinator"];
    const DEFAULT_CPU_PERCENT: u8 = 10;
    const DEFAULT_USED_RAM_MB: u64 = 512;
    const DEFAULT_USED_VRAM_MB: u64 = 0;
    const DEFAULT_TEMP_C: u8 = 45;
    const DEFAULT_ON_BATTERY: bool = false;
    const DEFAULT_USER_IDLE_SECS: u64 = 120;
    const MIN_USER_IDLE_SECS: u64 = 60;
    #[cfg(feature = "lan-mdns")]
    const WORKER_LAN_PORT: u16 = 9_001;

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
        match trimmed.parse::<usize>() {
            Ok(layers) if layers > 0 => Ok(Some(layers)),
            _ => bail!("invalid worker layers `{raw}`; expected `auto` or a positive integer"),
        }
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

    /// Read host telemetry from `BITOS_AI_WORKER_*` environment overrides (falling back to defaults).
    fn read_host_telemetry_from_env() -> HostTelemetry {
        telemetry_from_getter(|key| std::env::var(key).ok())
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
        fn new(relays: Vec<String>, keys: NostrKeypair, template: NodeCapability) -> Result<Self> {
            let transport = WebSocketRelayTransport::new(relays.clone())
                .context("failed to initialize Nostr WebSocket relay transport")?;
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
    fn build_capability_template(keys: &NostrKeypair, args: &WorkerArgs) -> NodeCapability {
        NodeCapability {
            node_pubkey: keys.pubkey_hex(),
            models: vec!["bitos-nano".to_owned()],
            quantizations: vec!["f32".to_owned(), "q8".to_owned(), "q4".to_owned()],
            vram_mb: 0,
            ram_mb: args.max_ram,
            price_msats_per_1k_tokens: 0,
            p2p_ticket: None,
            x25519_pubkey_hex: Some(to_hex(&x25519_pubkey(keys))),
            status: NodeStatus::Offline,
            updated_at: 0,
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

    /// Run the volunteer worker runtime loop.
    #[allow(clippy::too_many_lines)]
    pub fn run_worker(args: &WorkerArgs) -> Result<()> {
        let role = resolve_role(&args.role)?;
        let layers = parse_layers(&args.layers)?;
        let guard_cfg = build_guard_config(args)?;
        let relays = parse_optional_relays(args.relays.as_deref())?;
        let keys = resolve_worker_keys()?;
        let node_id = keys.pubkey_hex();
        let npub = keys.npub().context("failed to encode worker npub")?;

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
            "  max_cycles: {}",
            args.max_cycles
                .map_or_else(|| "continuous".to_owned(), |limit| limit.to_string())
        );

        #[cfg(feature = "nostr")]
        let mut capability_sink: Option<NostrCapabilitySink> = None;
        #[cfg(feature = "nostr")]
        if let Some(relay_urls) = relays.clone() {
            let template = build_capability_template(&keys, args);
            let sink = NostrCapabilitySink::new(relay_urls, keys.clone(), template)?;
            capability_sink = Some(sink);
        }
        #[cfg(not(feature = "nostr"))]
        let mut capability_sink: Option<NoopCapabilitySink> = Some(NoopCapabilitySink);
        #[cfg(not(feature = "nostr"))]
        if relays.is_some() {
            bail!("`--relays` requires the `nostr` Cargo feature");
        }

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
                        |_cycle| read_host_telemetry_from_env(),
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
            |_cycle| read_host_telemetry_from_env(),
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
                role: "inference".to_owned(),
                layers: "auto".to_owned(),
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
            let template = build_capability_template(&keys, &args);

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
            assert!(template.x25519_pubkey_hex.is_some());
        }

        #[test]
        fn run_worker_rejects_invalid_args_before_startup() {
            let mut bad_role = base_args();
            bad_role.role = "nope".to_owned();
            assert!(run_worker(&bad_role).is_err());

            let mut zero_cycles = base_args();
            zero_cycles.max_cycles = Some(0);
            assert!(run_worker(&zero_cycles).is_err());

            let mut bad_relays = base_args();
            bad_relays.relays = Some(" , ".to_owned());
            assert!(run_worker(&bad_relays).is_err());

            let mut bad_layers = base_args();
            bad_layers.layers = "0".to_owned();
            assert!(run_worker(&bad_layers).is_err());
        }
    }
}
