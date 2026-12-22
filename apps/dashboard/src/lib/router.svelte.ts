export interface RouteDef {
  path: string;
  label: string;
  group: "Public" | "Provider" | "Owner" | "Monitor" | "Wallet";
  description: string;
  icon: string;
}

export const ROUTES: RouteDef[] = [
  {
    path: "/marketplace",
    label: "Marketplace",
    group: "Public",
    description: "Discover live nodes, services, pricing and hardware.",
    icon: "store",
  },
  {
    path: "/chat",
    label: "AI Chat",
    group: "Public",
    description: "Chat with local nodes or Nostr NIP-90 DVMs with E2EE.",
    icon: "message-square",
  },
  {
    path: "/tasks",
    label: "Tasks & Swarm",
    group: "Public",
    description: "Submit jobs and track Swarm chunks and receipts.",
    icon: "list-checks",
  },
  {
    path: "/hub",
    label: "Model Hub",
    group: "Public",
    description: "Browse models, datasets and LoRA adapters by provenance.",
    icon: "package",
  },
  {
    path: "/fleet",
    label: "Fleet Monitor",
    group: "Provider",
    description: "Monitor owned devices, thermal state and idle-guard.",
    icon: "server",
  },
  {
    path: "/claimable",
    label: "Claimable Tasks",
    group: "Provider",
    description: "Open task board and Swarm chunks matching your capabilities.",
    icon: "inbox",
  },
  {
    path: "/onboarding",
    label: "Onboarding",
    group: "Provider",
    description: "Generate CLI, config and systemd snippets to join the network.",
    icon: "rocket",
  },
  {
    path: "/earnings",
    label: "Earnings & Reputation",
    group: "Provider",
    description: "Provider sats earned, pending escrow, split payouts and NIP-32 reputation.",
    icon: "award",
  },
  {
    path: "/models",
    label: "Models & Runtime",
    group: "Owner",
    description: "Load, unload, reload models and attach LoRA adapters.",
    icon: "cpu",
  },
  {
    path: "/settings",
    label: "Settings",
    group: "Owner",
    description: "Endpoints, identity, appearance, security and diagnostics.",
    icon: "settings",
  },
  {
    path: "/monitor/metrics",
    label: "Metrics",
    group: "Monitor",
    description: "Health probes and Prometheus time-series charts.",
    icon: "activity",
  },
  {
    path: "/relays",
    label: "Join Relay",
    group: "Monitor",
    description: "Manage relays, latency, WoT filter and cluster invites.",
    icon: "radio",
  },
  {
    path: "/wallet",
    label: "Wallet · Split-Sats",
    group: "Wallet",
    description: "NWC balance, escrow locks, split payouts and zap tips.",
    icon: "wallet",
  },
];

const GROUP_ORDER: RouteDef["group"][] = ["Public", "Provider", "Owner", "Monitor", "Wallet"];

export function routeGroups(): Array<{ label: RouteDef["group"]; routes: RouteDef[] }> {
  return GROUP_ORDER.map((label) => ({ label, routes: ROUTES.filter((r) => r.group === label) }));
}

function normalizePath(raw: string): string {
  const path = raw.split("?")[0] || "/";
  if (path === "/" || path === "") return "/marketplace";
  return path.startsWith("/") ? path : `/${path}`;
}

function readInitialPath(): string {
  if (typeof window === "undefined") return "/marketplace";
  const hash = window.location.hash;
  if (hash.startsWith("#/")) return normalizePath(hash.slice(1));
  return normalizePath(window.location.pathname);
}

function resolveRoute(path: string): RouteDef {
  const exact = ROUTES.find((r) => r.path === path);
  if (exact) return exact;
  // Support nested sub-routes (e.g. /settings/appearance) by longest prefix match.
  const prefixed = ROUTES.filter((r) => path.startsWith(`${r.path}/`)).sort(
    (a, b) => b.path.length - a.path.length,
  );
  return prefixed[0] ?? ROUTES[0];
}

class Router {
  path = $state<string>(readInitialPath());
  current = $derived<RouteDef>(resolveRoute(this.path));

  constructor() {
    if (typeof window !== "undefined") {
      window.addEventListener("popstate", () => {
        this.path = normalizePath(window.location.pathname);
      });
      window.addEventListener("hashchange", () => {
        if (window.location.hash.startsWith("#/"))
          this.path = normalizePath(window.location.hash.slice(1));
      });
    }
  }

  navigate(to: string): void {
    const path = normalizePath(to);
    if (path === this.path) return;
    this.path = path;
    if (typeof window !== "undefined") {
      try {
        window.history.pushState({}, "", path);
      } catch {
        window.location.hash = `#${path}`;
      }
      window.scrollTo({ top: 0, behavior: "instant" as ScrollBehavior });
    }
  }

  isActive(path: string): boolean {
    return this.path === path;
  }
}

export const router = new Router();
