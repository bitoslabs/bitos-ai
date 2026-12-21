import type { EndpointConfig, NodeListing } from "$lib/types";
import { formatBps } from "$lib/utils";

export const CHAT_TARGET_STORAGE_KEY = "bitos.chat.target";

export interface ChatTarget {
  id: string;
  type: "local" | "node" | "dvm";
  label: string;
  detail: string;
  service?: string;
  model?: string;
  nodeId?: string;
  node?: NodeListing;
  e2ee: boolean;
}

export interface StoredChatTarget {
  type: "node" | "local";
  id: string;
  name: string;
  e2ee?: boolean;
}

export function readStoredChatTarget(): StoredChatTarget | null {
  if (typeof sessionStorage === "undefined") return null;
  try {
    const raw = sessionStorage.getItem(CHAT_TARGET_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<StoredChatTarget>;
    if (!parsed || (parsed.type !== "node" && parsed.type !== "local")) return null;
    if (typeof parsed.id !== "string" || typeof parsed.name !== "string") return null;
    return { type: parsed.type, id: parsed.id, name: parsed.name, e2ee: parsed.e2ee === true };
  } catch {
    return null;
  }
}

export function clearStoredChatTarget(): void {
  if (typeof sessionStorage === "undefined") return;
  try {
    sessionStorage.removeItem(CHAT_TARGET_STORAGE_KEY);
  } catch {
    // storage may be unavailable in private mode
  }
}

export function buildChatTargets(nodesList: NodeListing[], endpoint: EndpointConfig): ChatTarget[] {
  const local: ChatTarget = {
    id: "local",
    type: "local",
    label: "Local endpoint",
    detail: `${endpoint.label} · ${endpoint.baseUrl}`,
    e2ee: false,
  };
  const sortedNodes = [...nodesList].sort((a, b) => {
    const aRank = a.service === "llm-inference" ? 0 : 1;
    const bRank = b.service === "llm-inference" ? 0 : 1;
    return aRank - bRank;
  });
  const nodeTargets: ChatTarget[] = sortedNodes.map((node) => ({
    id: `node:${node.id}`,
    type: "node",
    label: node.name,
    detail: `${node.service} · ${node.mode} · ${formatBps(node.reliabilityBps)}`,
    service: node.service,
    model: node.models[0],
    nodeId: node.id,
    node,
    e2ee: false,
  }));
  const dvm: ChatTarget = {
    id: "dvm",
    type: "dvm",
    label: "Nostr NIP-90 DVM",
    detail: "kind 5050 → 7000 → 6050 · NIP-44 E2EE",
    service: "llm-inference",
    e2ee: true,
  };
  return [local, ...nodeTargets, dvm];
}

export function targetFromStored(stored: StoredChatTarget, existing?: NodeListing): ChatTarget {
  if (stored.type === "local") {
    return {
      id: "local",
      type: "local",
      label: stored.name || "Local endpoint",
      detail: "stored chat target",
      e2ee: false,
    };
  }
  return {
    id: `node:${stored.id}`,
    type: "node",
    label: existing?.name ?? stored.name,
    detail: existing
      ? `${existing.service} · ${existing.mode} · ${formatBps(existing.reliabilityBps)}`
      : "stored marketplace node",
    service: existing?.service,
    model: existing?.models[0],
    nodeId: stored.id,
    node: existing,
    e2ee: stored.e2ee === true,
  };
}

export function effectiveModel(target: ChatTarget | undefined, override: string): string {
  const trimmed = override.trim();
  if (trimmed) return trimmed;
  if (target?.model) return target.model;
  if (target?.type === "dvm") return "dvm-default";
  return "default";
}

export function estimateCostSats(target: ChatTarget | undefined, tokens: number): number {
  if (!target || target.type !== "node" || !target.node) return 0;
  const node = target.node;
  if (node.mode !== "paid" || node.priceSats <= 0) return 0;
  if (node.unit.includes("token")) {
    return Math.round((Math.max(1, tokens) / 1000) * node.priceSats * 1000) / 1000;
  }
  return node.priceSats;
}

export function networkErrorHint(message: string, status?: number): string {
  if (status === 401 || status === 403) {
    return "Authentication was rejected. Add or refresh the endpoint API key in Owner → Settings.";
  }
  if (status === 404) {
    return "The endpoint does not expose /v1/chat/completions. Verify the base URL in Settings or start bitos-ai serve.";
  }
  if (status === 0 || /failed to fetch|network|load failed/i.test(message)) {
    return "No endpoint is reachable at the active URL. Start `bitos-ai serve` or update the endpoint in Settings/Auth.";
  }
  return "Check the active endpoint URL and API key in Settings, or switch to another target.";
}

/**
 * Deterministic local streaming used for the NIP-90 DVM target when no live
 * DVM responder is connected. Splits by code point so emoji and Thai/Lao
 * combining sequences stream as complete chunks (no dropped bytes).
 */
export function simulateDvmStream(
  input: string,
  signal: AbortSignal,
  onToken: (token: string) => void,
): Promise<void> {
  const prompt = input.trim().slice(0, 160);
  const response = [
    "**NIP-90 DVM preview** — routed over `kind: 5050 → 7000 → 6050`.",
    "",
    `> ${prompt}`,
    "",
    "The requester publishes a `kind: 5050` job, the worker streams `kind: 7000` feedback while generating, and the final answer arrives as a `kind: 6050` result. Private prompts are NIP-44 encrypted before leaving the browser.",
    "",
    "- Transport: Nostr relays (ciphertext only)",
    "- Encryption: NIP-44 v2 (X25519 + ChaCha20)",
    "- Thai: สวัสดีครับ ระบบประมวลผลแบบท้องถิ่นพร้อมให้บริการ",
    "- Lao: ສະບາຍດີ ລະບົບປະມວນຜົນທ້ອງຖິ່ນພ້ອມໃຫ້ບໍລິການ",
    "- Emoji: 🚀 🔐 ✨",
    "",
    "_Simulated DVM stream (no live responder connected). Connect a local endpoint for live model tokens._",
  ].join("\n");

  const codePoints = Array.from(response);
  return new Promise<void>((resolve) => {
    let index = 0;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const cleanup = () => {
      if (timer) clearTimeout(timer);
      timer = null;
      signal.removeEventListener("abort", onAbort);
    };
    const finish = () => {
      cleanup();
      resolve();
    };
    const onAbort = () => {
      finish();
    };

    if (signal.aborted) {
      resolve();
      return;
    }
    signal.addEventListener("abort", onAbort, { once: true });

    const tick = () => {
      if (signal.aborted) {
        finish();
        return;
      }
      const piece = codePoints.slice(index, index + 2).join("");
      index += 2;
      if (piece) onToken(piece);
      if (index >= codePoints.length) {
        finish();
        return;
      }
      timer = setTimeout(tick, 18);
    };
    timer = setTimeout(tick, 140);
  });
}
