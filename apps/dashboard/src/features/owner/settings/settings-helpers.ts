import type {
  AccentMode,
  AdminStatus,
  DensityMode,
  IdentityMode,
  MotionMode,
  RadiusMode,
  ThemeMode,
  WidthMode,
} from "$lib/types";
import { formatBytes } from "$lib/utils";

export type CheckTone = "ok" | "warn" | "err" | "muted";

export interface SecurityCheck {
  label: string;
  value: string;
  tone: CheckTone;
}

export const THEME_OPTIONS: Array<{ id: ThemeMode; label: string; hint: string }> = [
  { id: "dark", label: "Dark", hint: "Obsidian console" },
  { id: "light", label: "Light", hint: "Ceramic console" },
  { id: "system", label: "System", hint: "Follow OS preference" },
];

export const RADIUS_OPTIONS: Array<{ id: RadiusMode; label: string; hint: string }> = [
  { id: "soft", label: "Soft", hint: "Rounded cards" },
  { id: "balanced", label: "Balanced", hint: "Default geometry" },
  { id: "sharp", label: "Sharp", hint: "Compact corners" },
];

export const DENSITY_OPTIONS: Array<{ id: DensityMode; label: string; hint: string }> = [
  { id: "comfortable", label: "Comfortable", hint: "Roomy spacing" },
  { id: "compact", label: "Compact", hint: "Dense rows" },
];

export const WIDTH_OPTIONS: Array<{ id: WidthMode; label: string; hint: string }> = [
  { id: "standard", label: "Standard", hint: "Readable centered canvas" },
  { id: "wide", label: "Wide", hint: "Edge-to-edge dashboards" },
];

export const MOTION_OPTIONS: Array<{ id: MotionMode; label: string; hint: string }> = [
  { id: "full", label: "Full", hint: "Standard transitions" },
  { id: "reduced", label: "Reduced", hint: "Minimal animation" },
];

export function endpointKeyStatus(
  apiKeys: Record<string, string>,
  endpointId: string,
): { label: string; hasKey: boolean } {
  const hasKey = Boolean(apiKeys[endpointId]);
  return { label: hasKey ? "Key in session" : "No key", hasKey };
}

export function maskEndpointUrl(raw: string): string {
  try {
    const url = new URL(raw);
    return `${url.protocol}//${url.host}${url.pathname.replace(/\/$/, "")}`;
  } catch {
    return raw;
  }
}

function asString(value: unknown): string | null {
  return typeof value === "string" && value.trim() ? value.trim() : null;
}

function formatAuthMode(raw: string): string {
  const lower = raw.toLowerCase();
  if (lower === "none" || lower === "open" || lower === "disabled") return "No auth";
  if (lower.includes("nip98")) return "NIP-98 HTTP auth";
  if (lower.includes("api_key") || lower.includes("bearer") || lower.includes("key")) {
    return "Bearer API key";
  }
  return raw;
}

function authIsOpen(raw: string): boolean {
  const lower = raw.toLowerCase();
  return lower === "none" || lower === "open" || lower === "disabled";
}

function readinessTone(readiness: string): CheckTone {
  const value = readiness.toLowerCase();
  if (value.includes("unavail") || value.includes("fail") || value.includes("error")) return "err";
  if (value.includes("load") || value.includes("start") || value.includes("pending")) return "warn";
  if (value.includes("ready") || value === "ok" || value === "healthy") return "ok";
  return "muted";
}

const LIMIT_LABELS: Record<string, string> = {
  rate_limit_rpm: "Rate limit",
  max_concurrent_requests: "Max concurrent",
  max_queue: "Max queue",
  queue_timeout_secs: "Queue timeout",
  request_timeout_secs: "Request timeout",
  max_body_bytes: "Max body",
  keep_alive_secs: "Keep-alive",
  max_loaded_models: "Max loaded models",
};

function humanizeKey(key: string): string {
  const spaced = key.replace(/_/g, " ").trim();
  return spaced.charAt(0).toUpperCase() + spaced.slice(1);
}

function formatLimitValue(key: string, value: string | number | boolean): string {
  if (key.includes("bytes") && typeof value === "number") return formatBytes(value);
  if (key.endsWith("_ms")) return `${value} ms`;
  if (key.includes("secs") || key.includes("timeout")) return `${value}s`;
  if (key === "rate_limit_rpm") return `${value} req/min`;
  return String(value);
}

function collectLimitEntries(status: AdminStatus): Array<{ label: string; value: string }> {
  const out: Array<{ label: string; value: string }> = [];
  const seen = new Set<string>();
  const pushFrom = (source: unknown): void => {
    if (!source || typeof source !== "object") return;
    for (const [key, value] of Object.entries(source as Record<string, unknown>)) {
      if (seen.has(key) || out.length >= 6) continue;
      if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") {
        seen.add(key);
        out.push({
          label: LIMIT_LABELS[key] ?? humanizeKey(key),
          value: formatLimitValue(key, value),
        });
      }
    }
  };
  pushFrom(status.queue);
  pushFrom(status.limits);
  const top = status as Record<string, unknown>;
  for (const key of Object.keys(LIMIT_LABELS)) {
    if (seen.has(key) || out.length >= 6) continue;
    const value = top[key];
    if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") {
      seen.add(key);
      out.push({ label: LIMIT_LABELS[key], value: formatLimitValue(key, value) });
    }
  }
  return out;
}

export function summarizeAdminSecurity(status: AdminStatus): SecurityCheck[] {
  const checks: SecurityCheck[] = [];
  const readiness = asString(status.readiness) ?? asString(status.status);
  if (readiness) {
    checks.push({ label: "Readiness", value: readiness, tone: readinessTone(readiness) });
  }

  const authRaw =
    asString(status.auth_mode) ?? asString(status.authMode) ?? asString(status.auth) ?? null;
  if (authRaw) {
    checks.push({
      label: "Auth mode",
      value: formatAuthMode(authRaw),
      tone: authIsOpen(authRaw) ? "warn" : "ok",
    });
  } else {
    checks.push({ label: "Auth mode", value: "Not reported by node", tone: "muted" });
  }

  const cors = status.cors;
  if (Array.isArray(cors)) {
    const origins = cors.map((origin) => String(origin)).filter(Boolean);
    const value =
      origins.length === 0
        ? "Disabled (empty allowlist)"
        : origins.includes("*")
          ? "* (any origin)"
          : origins.join(", ");
    checks.push({
      label: "CORS",
      value,
      tone: origins.length === 0 || origins.includes("*") ? "warn" : "ok",
    });
  } else if (typeof cors === "string") {
    const trimmed = cors.trim();
    const value = trimmed || "Disabled";
    const risky =
      trimmed === "*" ||
      trimmed.toLowerCase() === "disabled" ||
      trimmed.toLowerCase() === "none" ||
      trimmed.length === 0;
    checks.push({ label: "CORS", value, tone: risky ? "warn" : "ok" });
  } else {
    checks.push({ label: "CORS", value: "Not reported by node", tone: "muted" });
  }

  const limitEntries = collectLimitEntries(status);
  if (limitEntries.length > 0) {
    checks.push({
      label: "Rate limits",
      value: limitEntries.map((entry) => `${entry.label}: ${entry.value}`).join(" · "),
      tone: "ok",
    });
  } else {
    checks.push({ label: "Rate limits", value: "Not reported by node", tone: "muted" });
  }
  return checks;
}

export interface DiagnosticsInput {
  appVersion: string;
  generatedAt: string;
  activeEndpointId: string;
  endpoints: Array<{
    id: string;
    label: string;
    baseUrl: string;
    scope: string | null;
    active: boolean;
    apiKeyInSession: boolean;
  }>;
  identity: {
    mode: IdentityMode;
    npub: string | null;
    nip07Available: boolean;
    role: string;
    canManageNode: boolean;
    canPay: boolean;
    canSign: boolean;
  };
  nodeHealth: string;
  nodeVersion: string | null;
  appearance: {
    theme: ThemeMode;
    resolvedTheme: "dark" | "light";
    accent?: AccentMode;
    width?: WidthMode;
    motion?: MotionMode;
    radius: RadiusMode;
    density: DensityMode;
  };
  relays: {
    connectedCount: number;
    enabledCount: number;
    configs: Array<{ url: string; enabled: boolean; read: boolean; write: boolean }>;
    statuses: Array<{
      url: string;
      state: string;
      rttMs: number | null;
      eventsPerMin: number;
      hasError: boolean;
    }>;
  };
  jobs: {
    eventsStatus: string;
    openTasksCount: number;
    demoMode: boolean;
  };
  nodes: {
    count: number;
    demoMode: boolean;
    lastSyncAt: string | null;
  };
}

/**
 * Builds a whitelisted, redacted diagnostics payload. API key values, nsec keys,
 * NWC URIs and other secrets are never read or serialized — only presence booleans.
 */
export function buildDiagnostics(input: DiagnosticsInput) {
  return {
    schema: "bitos.dashboard.diagnostics/v1",
    generatedAt: input.generatedAt,
    appVersion: input.appVersion,
    redaction: {
      apiKeys: "excluded (boolean presence only)",
      nsec: "excluded",
      nwcUri: "excluded",
      note: "Secrets are never serialized; endpoint URLs have credentials, query and hash stripped.",
    },
    activeEndpointId: input.activeEndpointId,
    endpoints: input.endpoints.map((endpoint) => ({
      id: endpoint.id,
      label: endpoint.label,
      baseUrl: maskEndpointUrl(endpoint.baseUrl),
      scope: endpoint.scope,
      active: endpoint.active,
      apiKeyInSession: endpoint.apiKeyInSession,
    })),
    identity: {
      mode: input.identity.mode,
      npub: input.identity.npub,
      nip07Available: input.identity.nip07Available,
      role: input.identity.role,
      canManageNode: input.identity.canManageNode,
      canPay: input.identity.canPay,
      canSign: input.identity.canSign,
    },
    node: {
      health: input.nodeHealth,
      version: input.nodeVersion,
    },
    appearance: input.appearance,
    relays: {
      connectedCount: input.relays.connectedCount,
      enabledCount: input.relays.enabledCount,
      configs: input.relays.configs.map((relay) => ({
        url: maskEndpointUrl(relay.url),
        enabled: relay.enabled,
        read: relay.read,
        write: relay.write,
      })),
      statuses: input.relays.statuses.map((status) => ({
        url: maskEndpointUrl(status.url),
        state: status.state,
        rttMs: status.rttMs,
        eventsPerMin: status.eventsPerMin,
        hasError: status.hasError,
      })),
    },
    jobs: input.jobs,
    nodes: input.nodes,
  };
}

export function diagnosticsJson(input: DiagnosticsInput): string {
  return JSON.stringify(buildDiagnostics(input), null, 2);
}
