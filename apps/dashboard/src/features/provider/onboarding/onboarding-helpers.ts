import { isValidRelayUrl } from "$lib/utils";

export type DeviceId = "macos" | "linux" | "windows" | "rpi5" | "esp32";
export type ProviderRole = "paid" | "free" | "pool";
export type PriceUnit = "per-1k-tokens" | "per-chunk" | "per-query";

export interface DeviceDef {
  id: DeviceId;
  label: string;
  tagline: string;
  description: string;
  configFile: string;
  defaultModel: string;
  quantization: string;
  threads: number;
  maxCpu: number;
  maxRamMb: number;
  maxTempC: number;
  pauseOnBattery: boolean;
  supportsDvm: boolean;
  platform: "linux" | "macos" | "windows" | "embedded";
}

export interface RoleDef {
  id: ProviderRole;
  label: string;
  tagline: string;
  description: string;
}

export interface WizardInput {
  device: DeviceDef;
  role: ProviderRole;
  priceSats: number;
  unit: PriceUnit;
  deviceName: string;
  lanRelayUrl: string | null;
  relays: string[];
  model: string;
}

export interface GeneratedOutput {
  cliCommand: string;
  envSnippet: string;
  configToml: string;
  configPath: string;
  systemdUnit: string | null;
  systemdFilename: string | null;
  systemdInstallSteps: string[];
  platformNote: string;
  summary: Array<{ label: string; value: string }>;
  modeLabel: string;
}

export const DEFAULT_RELAYS = [
  "wss://relay.bitos.space",
  "wss://nostr-01.yakihonne.com",
  "wss://relay.damus.io",
  "wss://nos.lol",
];

export const DEVICES: DeviceDef[] = [
  {
    id: "macos",
    label: "macOS",
    tagline: "Apple Silicon / Intel",
    description: "Mac mini, MacBook or iMac. CPU backend with unified memory.",
    configFile: "configs/mac-m1.toml",
    defaultModel: "bitos-seed-nano",
    quantization: "q8_0",
    threads: 0,
    maxCpu: 50,
    maxRamMb: 4096,
    maxTempC: 70,
    pauseOnBattery: true,
    supportsDvm: true,
    platform: "macos",
  },
  {
    id: "linux",
    label: "Linux",
    tagline: "x86_64 / ARM64 host",
    description: "Desktop, server, or VM running Linux with systemd.",
    configFile: "configs/default.toml",
    defaultModel: "bitos-seed-nano",
    quantization: "q8_0",
    threads: 0,
    maxCpu: 50,
    maxRamMb: 2048,
    maxTempC: 70,
    pauseOnBattery: false,
    supportsDvm: true,
    platform: "linux",
  },
  {
    id: "windows",
    label: "Windows",
    tagline: "x86_64 desktop / laptop",
    description: "Windows workstation or laptop; run via Terminal or Task Scheduler.",
    configFile: "configs/windows-i3.toml",
    defaultModel: "bitos-seed-nano",
    quantization: "q8_0",
    threads: 4,
    maxCpu: 50,
    maxRamMb: 2048,
    maxTempC: 70,
    pauseOnBattery: true,
    supportsDvm: true,
    platform: "windows",
  },
  {
    id: "rpi5",
    label: "Raspberry Pi 5",
    tagline: "ARM64 edge node · 8 GB",
    description: "Low-power edge gateway with 4 Cortex-A76 cores and a Q4 model.",
    configFile: "configs/rpi5-edge.toml",
    defaultModel: "bitos-seed-nano-q4",
    quantization: "q4_k",
    threads: 4,
    maxCpu: 50,
    maxRamMb: 1536,
    maxTempC: 70,
    pauseOnBattery: false,
    supportsDvm: true,
    platform: "linux",
  },
  {
    id: "esp32",
    label: "ESP32 Bridge",
    tagline: "IoT sensor bridge",
    description: "Host-side bridge relaying ESP32 serial / MQTT sensors onto the marketplace.",
    configFile: "configs/esp32-bridge.toml",
    defaultModel: "",
    quantization: "none",
    threads: 1,
    maxCpu: 50,
    maxRamMb: 256,
    maxTempC: 70,
    pauseOnBattery: false,
    supportsDvm: false,
    platform: "embedded",
  },
];

export const ROLES: RoleDef[] = [
  {
    id: "paid",
    label: "Paid provider",
    tagline: "NIP-90 DVM · set price & unit",
    description: "Advertise inference on Nostr relays and earn sats per request.",
  },
  {
    id: "free",
    label: "Free contributor",
    tagline: "0 sats · NIP-32 reputation",
    description: "Donate idle compute to the community and build reputation.",
  },
  {
    id: "pool",
    label: "Pool swarm worker",
    tagline: "Cluster · split-sats payouts",
    description: "Join a LAN or Internet cluster with layer splits and split-sats payouts.",
  },
];

export const PRICE_UNITS: Array<{ id: PriceUnit; label: string; hint: string }> = [
  { id: "per-1k-tokens", label: "per 1K tokens", hint: "Price per 1,000 generated tokens" },
  { id: "per-chunk", label: "per chunk", hint: "Price per Swarm chunk" },
  { id: "per-query", label: "per query", hint: "Flat price per request" },
];

export function deviceDef(id: DeviceId): DeviceDef {
  return DEVICES.find((device) => device.id === id) ?? DEVICES[0];
}

export function roleLabel(role: ProviderRole): string {
  return ROLES.find((item) => item.id === role)?.label ?? role;
}

export function unitLabel(unit: PriceUnit): string {
  if (unit === "per-1k-tokens") return "per 1K tokens";
  if (unit === "per-chunk") return "per chunk";
  return "per query";
}

export function validatePriceInput(raw: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed) return "Enter a price in sats (use 0 for free).";
  if (!/^\d+$/.test(trimmed)) return "Price must be a whole number of sats.";
  const value = Number(trimmed);
  if (!Number.isSafeInteger(value) || value > 10_000_000) {
    return "Price must be between 0 and 10,000,000 sats.";
  }
  return null;
}

export function composeLanRelayUrl(
  rawUrl: string,
  rawPort: string,
): { url: string | null; error: string | null } {
  const trimmedUrl = rawUrl.trim();
  const trimmedPort = rawPort.trim();
  if (!trimmedUrl && !trimmedPort) return { url: null, error: null };
  if (!trimmedUrl) {
    return {
      url: null,
      error: "Enter a LAN relay URL (e.g. ws://192.168.2.8) to use the port field.",
    };
  }
  if (!isValidRelayUrl(trimmedUrl)) {
    return { url: null, error: "LAN relay URL must use ws://, wss://, http://, or https://." };
  }
  if (trimmedPort) {
    const port = Number(trimmedPort);
    if (!Number.isInteger(port) || port < 1 || port > 65_535) {
      return { url: null, error: "Port must be an integer between 1 and 65535." };
    }
    try {
      const parsed = new URL(trimmedUrl);
      parsed.port = String(port);
      return { url: parsed.toString().replace(/\/$/, ""), error: null };
    } catch {
      return { url: null, error: "LAN relay URL could not be parsed." };
    }
  }
  return { url: trimmedUrl, error: null };
}

function sanitizeComment(value: string): string {
  return value.replace(/[\r\n\t]+/g, " ").trim();
}

function tomlString(value: string): string {
  return `"${value
    .replace(/\\/g, "\\\\")
    .replace(/"/g, '\\"')
    .replace(/[\r\n]+/g, " ")}"`;
}

function buildConfigToml(input: WizardInput, relays: string[], useDvm: boolean): string {
  const device = input.device;
  const priceMode =
    input.role === "paid"
      ? `${input.priceSats} sats ${unitLabel(input.unit)} (billed as ${Math.round(input.priceSats * 1000)} msats via --price-msats)`
      : input.role === "free"
        ? "free contributor · 0 sats"
        : "pool swarm worker · split-sats payout";
  const relayLines = relays.map((relay) => `  ${tomlString(relay)},`).join("\n");
  const model = (input.model || device.defaultModel).trim();
  const lines: string[] = [];
  lines.push("# BitOS Intelligence — generated provider configuration");
  lines.push(
    `# Device: ${device.label} · Role: ${roleLabel(input.role)} · Transport: ${useDvm ? "nostr dvm" : "worker"}`,
  );
  lines.push(`# Price / unit: ${sanitizeComment(priceMode)}`);
  if (input.deviceName.trim()) {
    lines.push(`# Device name: ${sanitizeComment(input.deviceName.trim())}`);
  }
  lines.push(`# Save as: ${device.configFile}`);
  lines.push("# Secrets are never stored here — export BITOS_AI_NOSTR_NSEC on the host.");
  lines.push("");
  lines.push("[device]");
  lines.push('backend = "cpu"');
  lines.push(`threads = ${device.threads}`);
  lines.push('dtype = "f32"');
  lines.push("");
  lines.push("[model]");
  lines.push('preset = "nano"');
  lines.push(`default_model = ${tomlString(model)}`);
  lines.push("allow_demo = true");
  lines.push("");
  lines.push("[inference]");
  lines.push(`quantization = ${tomlString(device.quantization)}`);
  lines.push("temperature = 0.7");
  lines.push("max_new_tokens = 256");
  lines.push("");
  lines.push("[network.nostr]");
  lines.push("enabled = true");
  lines.push("relays = [");
  lines.push(relayLines);
  lines.push("]");
  lines.push('nsec_env = "BITOS_AI_NOSTR_NSEC"');
  lines.push("dvm_kind_request = 5050");
  lines.push("dvm_kind_result = 6050");
  lines.push("dvm_kind_feedback = 7000");
  lines.push(`require_nip44_encryption = ${useDvm ? "true" : "false"}`);
  lines.push("min_pow_bits = 0");
  lines.push("reconnect_initial_ms = 500");
  lines.push("reconnect_max_ms = 30000");
  lines.push("");
  lines.push("[worker]");
  lines.push('role = "auto"');
  lines.push("lan_mdns_discovery = true");
  lines.push("idle_only = true");
  lines.push(`max_cpu_percent = ${device.maxCpu}`);
  lines.push(`max_ram_mb = ${device.maxRamMb}`);
  lines.push(`max_temp_celsius = ${device.maxTempC}`);
  lines.push(`pause_on_battery = ${device.pauseOnBattery ? "true" : "false"}`);
  lines.push("");
  return lines.join("\n");
}

function buildSystemdUnit(input: WizardInput, cliCommand: string): string {
  const device = input.device;
  const hostConfig = `/etc/bitos-ai/bitos-${device.id}.toml`;
  const execCommand = cliCommand
    .replace(`--config ${device.configFile}`, `--config ${hostConfig}`)
    .replace(/^bitos-ai\b/, "/usr/local/bin/bitos-ai");
  const name = input.deviceName.trim();
  const description =
    `BitOS Intelligence Worker (${device.label}${name ? ` · ${sanitizeComment(name)}` : ""})`.replace(
      /%/g,
      "%%",
    );
  return `[Unit]
Description=${description}
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=bitos
Group=bitos
WorkingDirectory=/opt/bitos-ai
EnvironmentFile=-/etc/bitos-ai/worker.env
ExecStart=${execCommand}
Restart=on-failure
RestartSec=5
NoNewPrivileges=true
PrivateTmp=true

[Install]
WantedBy=multi-user.target`;
}

function platformNote(device: DeviceDef): string {
  if (device.platform === "linux") {
    return "Save the config and env file to /etc/bitos-ai, then enable the systemd unit below. For QUIC P2P or pipeline clusters add the documented --p2p-* flags and generated certificates.";
  }
  if (device.platform === "macos") {
    return "macOS uses launchd instead of systemd. Run the command in Terminal, or wrap it in a LaunchAgent plist at ~/Library/LaunchAgents/com.bitos.worker.plist with KeepAlive enabled. Reference the secret from a 0600 env file — never inline BITOS_AI_NOSTR_NSEC in the plist.";
  }
  if (device.platform === "windows") {
    return "Windows has no systemd. Run the command from PowerShell or register it with Task Scheduler at startup. Store BITOS_AI_NOSTR_NSEC as a user environment variable or host secret, never in the task arguments.";
  }
  return "The ESP32 bridge runs on a Linux or Raspberry Pi host that relays serial / MQTT sensor data onto Nostr. Run the command directly on that host or deploy it with a systemd unit there.";
}

export function generateOnboarding(input: WizardInput): GeneratedOutput {
  const device = input.device;
  const useDvm = device.supportsDvm && input.role !== "pool";
  const relays = input.relays.length > 0 ? [...new Set(input.relays)] : [...DEFAULT_RELAYS];
  const relayCsv = relays.join(",");
  const model = (input.model || device.defaultModel).trim();
  const priceSats = Math.max(0, Math.round(input.priceSats));
  let cliCommand: string;

  if (useDvm) {
    const priceMsats = input.role === "free" ? 0 : priceSats * 1000;
    cliCommand = [
      `bitos-ai --config ${device.configFile} nostr dvm`,
      `--relays ${relayCsv}`,
      `--model ${model || "<model-id>"}`,
      `--price-msats ${priceMsats}`,
      "--require-nip44",
    ].join(" ");
  } else {
    const parts = [
      `bitos-ai --config ${device.configFile} worker`,
      "--role auto",
      "--layers auto",
      `--relays ${relayCsv}`,
      "--lan-mdns",
      "--idle-only",
      `--max-cpu ${device.maxCpu}`,
      `--max-ram ${device.maxRamMb}`,
      `--max-temp ${device.maxTempC}`,
    ];
    if (device.pauseOnBattery) parts.push("--pause-on-battery");
    cliCommand = parts.join(" ");
  }

  const envSnippet = `# /etc/bitos-ai/worker.env — chmod 600, owned by root
# Placeholder only. Never commit this file or paste a real key into the dashboard.
# Prefer a NIP-46 signer/extension or dedicated host secret where available.
BITOS_AI_NOSTR_NSEC="<your-nostr-secret>"`;

  const configToml = buildConfigToml(input, relays, useDvm);
  const includesSystemd = device.platform === "linux";
  const systemdUnit = includesSystemd ? buildSystemdUnit(input, cliCommand) : null;
  const systemdInstallSteps = includesSystemd
    ? [
        "sudo install -d /etc/bitos-ai /opt/bitos-ai",
        `sudo cp ${device.configFile} /etc/bitos-ai/bitos-${device.id}.toml && sudo cp worker.env /etc/bitos-ai/worker.env && sudo chmod 600 /etc/bitos-ai/worker.env`,
        "sudo systemctl daemon-reload && sudo systemctl enable --now bitos-worker",
      ]
    : [];

  const roleText = roleLabel(input.role);
  const modeLabel =
    input.role === "paid"
      ? "Paid provider"
      : input.role === "free"
        ? "Free contributor"
        : "Pool swarm worker";
  const priceLine =
    input.role === "paid"
      ? `${priceSats.toLocaleString()} sats ${unitLabel(input.unit)}`
      : input.role === "free"
        ? "0 sats · free contributor"
        : "Swarm split-sats payout";

  const summary: Array<{ label: string; value: string }> = [
    { label: "Device", value: `${device.label} · ${device.configFile}` },
    { label: "Role & mode", value: roleText },
    { label: "Pricing / unit", value: priceLine },
    { label: "Device name", value: input.deviceName.trim() || "default" },
    { label: "LAN relay", value: input.lanRelayUrl ?? "none · public relays only" },
    { label: "Model", value: model || "none (IoT bridge)" },
    {
      label: "Nostr relays",
      value: `${relays.length} configured${input.lanRelayUrl ? " + LAN" : ""}`,
    },
  ];

  return {
    cliCommand,
    envSnippet,
    configToml,
    configPath: device.configFile,
    systemdUnit,
    systemdFilename: includesSystemd ? "bitos-worker.service" : null,
    systemdInstallSteps,
    platformNote: platformNote(device),
    summary,
    modeLabel,
  };
}
