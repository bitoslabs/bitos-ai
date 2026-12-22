//! Edge worker runtime: LAN mDNS discovery, Volunteer Idle-Compute Guard, and
//! Heterogeneous Weighted Scheduler (T-10.1 & T-10.2).

#[cfg(feature = "idle-guard")]
pub mod idle_guard;
#[cfg(feature = "lan-mdns")]
pub mod mdns;
#[cfg(feature = "idle-guard")]
pub mod runtime;
pub mod scheduler;

#[cfg(feature = "idle-guard")]
pub use idle_guard::{
    ComputeBenchmark, GuardEvaluation, HostTelemetry, IdleComputeGuard, PauseReason,
    WorkerGuardConfig, WorkerState, run_startup_compute_benchmark,
};
#[cfg(feature = "lan-mdns")]
pub use mdns::{
    BITOS_MDNS_SERVICE, InMemoryLanBus, LanDiscovery, LanDiscoveryTransport, LanPeerAnnouncement,
    MDNS_MULTICAST_ADDR, MDNS_PORT, UdpLanTransport,
};
#[cfg(feature = "idle-guard")]
pub use runtime::{WorkerRuntime, WorkerRuntimeStats};
pub use scheduler::{ClusterNode, LayerAssignment, WeightedScheduler};

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "lan-mdns")]
    #[test]
    fn lan_mdns_discovers_peers_and_evicts_expired_ttl() {
        let bus = InMemoryLanBus::new();
        let mut pi_node = LanDiscovery::new("pi5-edge", bus.clone());
        let mut laptop_node = LanDiscovery::new("macbook-m3", bus);

        let pi_beacon = LanPeerAnnouncement {
            node_id: "pi5-edge".to_owned(),
            host: "192.168.1.42".to_owned(),
            port: 9001,
            role: "worker".to_owned(),
            compute_score: 5.5,
            ram_mb: 8_192,
            vram_mb: 0,
            ttl_secs: 30,
            announced_at: 1_000,
        };
        let laptop_beacon = LanPeerAnnouncement {
            node_id: "macbook-m3".to_owned(),
            host: "192.168.1.10".to_owned(),
            port: 9001,
            role: "coordinator".to_owned(),
            compute_score: 42.0,
            ram_mb: 24_576,
            vram_mb: 16_384,
            ttl_secs: 60,
            announced_at: 1_005,
        };

        pi_node.announce(&pi_beacon).unwrap();
        laptop_node.announce(&laptop_beacon).unwrap();

        // Each node discovers the other and ignores its own announcement.
        let pi_sees = pi_node.poll_peers(1_010).unwrap();
        assert_eq!(pi_sees.len(), 1);
        assert_eq!(pi_sees[0].node_id, "macbook-m3");

        let laptop_sees = laptop_node.poll_peers(1_010).unwrap();
        assert_eq!(laptop_sees.len(), 1);
        assert_eq!(laptop_sees[0].node_id, "pi5-edge");

        // After Pi's 30s TTL expires (t=1050), laptop evicts it.
        let after_ttl = laptop_node.poll_peers(1_050).unwrap();
        assert_eq!(after_ttl.len(), 0);
    }

    #[cfg(feature = "idle-guard")]
    #[test]
    fn idle_guard_gracefully_drains_on_host_load_and_resumes_when_clear() {
        let cfg = WorkerGuardConfig {
            idle_only: true,
            max_cpu_percent: 70,
            max_ram_mb: 4_096,
            max_vram_mb: 4_096,
            max_temp_celsius: 75,
            pause_on_battery: true,
            min_user_idle_secs: 60,
        };
        let mut guard = IdleComputeGuard::new(cfg);

        let healthy = HostTelemetry {
            cpu_percent: 25,
            used_ram_mb: 1_024,
            used_vram_mb: 512,
            temp_celsius: 52,
            on_battery: false,
            user_idle_secs: 180,
        };
        let eval = guard.evaluate(&healthy);
        assert_eq!(eval.state, WorkerState::Active);
        assert!(eval.accept_new_jobs);

        // Worker starts processing a request.
        guard.try_begin_job().unwrap();
        assert_eq!(guard.in_flight_jobs(), 1);

        // User returns + laptop unplugged + temperature spikes -> Draining (no dropped work!).
        let overloaded = HostTelemetry {
            cpu_percent: 85,
            used_ram_mb: 1_024,
            used_vram_mb: 512,
            temp_celsius: 82,
            on_battery: true,
            user_idle_secs: 5,
        };
        let eval_drain = guard.evaluate(&overloaded);
        assert_eq!(eval_drain.state, WorkerState::Draining);
        assert!(!eval_drain.accept_new_jobs);
        assert!(eval_drain.reasons.contains(&PauseReason::CpuOverLimit));
        assert!(eval_drain.reasons.contains(&PauseReason::ThermalOverLimit));
        assert!(eval_drain.reasons.contains(&PauseReason::OnBattery));
        assert!(eval_drain.reasons.contains(&PauseReason::HostUserActive));

        // New jobs are rejected while draining.
        assert!(guard.try_begin_job().is_err());

        // In-flight job finishes -> transitions cleanly to Paused.
        guard.finish_job();
        assert_eq!(guard.state(), WorkerState::Paused);

        // Once host returns to healthy idle state -> resumes Active.
        let eval_resume = guard.evaluate(&healthy);
        assert_eq!(eval_resume.state, WorkerState::Active);
        assert!(eval_resume.accept_new_jobs);
    }

    #[cfg(feature = "idle-guard")]
    #[test]
    fn startup_benchmark_and_weighted_scheduler_partition_and_rebalance_layers() {
        let bench = run_startup_compute_benchmark(32, 3).unwrap();
        assert!(bench.gflops > 0.0);
        assert!(bench.compute_score >= 0.1);

        let nodes = vec![
            ClusterNode {
                node_id: "gpu-server".to_owned(),
                compute_score: 80.0,
                ram_mb: 65_536,
                vram_mb: 24_576,
                available: true,
            },
            ClusterNode {
                node_id: "laptop-volunteer".to_owned(),
                compute_score: 15.0,
                ram_mb: 16_384,
                vram_mb: 8_192,
                available: true,
            },
            ClusterNode {
                node_id: "pi5-edge".to_owned(),
                compute_score: 5.0,
                ram_mb: 8_192,
                vram_mb: 0,
                available: true,
            },
        ];

        let plan = WeightedScheduler::assign_layers(&nodes, 24).unwrap();
        assert_eq!(plan.len(), 3);
        assert_eq!(plan[0].node_id, "gpu-server");
        assert_eq!(plan[1].node_id, "laptop-volunteer");
        assert_eq!(plan[2].node_id, "pi5-edge");

        // Contiguous full coverage 0..24 with proportional allocation.
        assert_eq!(plan[0].layers.start, 0);
        assert_eq!(plan[0].layers.end, plan[1].layers.start);
        assert_eq!(plan[1].layers.end, plan[2].layers.start);
        assert_eq!(plan[2].layers.end, 24);
        assert!(plan[0].layers.len() > plan[1].layers.len());
        assert!(plan[1].layers.len() >= plan[2].layers.len());

        // Laptop volunteer pauses -> layers hand off cleanly to GPU + Pi without gaps.
        let rebalanced =
            WeightedScheduler::rebalance_on_pause(&nodes, "laptop-volunteer", 24).unwrap();
        assert_eq!(rebalanced.len(), 2);
        assert_eq!(rebalanced[0].layers.start, 0);
        assert_eq!(rebalanced[0].layers.end, rebalanced[1].layers.start);
        assert_eq!(rebalanced[1].layers.end, 24);
    }
}
