//! Volunteer idle-compute worker guard (CPU/RAM/temp/battery limits) and LAN mDNS discovery.

#[derive(Debug, Clone)]
pub struct WorkerGuardConfig {
    pub idle_only: bool,
    pub max_cpu_percent: u8,
    pub max_ram_mb: u64,
    pub max_temp_celsius: u8,
    pub pause_on_battery: bool,
}
