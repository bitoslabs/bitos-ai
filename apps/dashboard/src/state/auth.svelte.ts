import type { EndpointConfig, IdentityMode } from "$lib/types";
import {
  hexToNpub,
  isValidApiBaseUrl,
  isValidHexPubkey,
  isValidNpub,
  npubToHex,
  shortKey,
} from "$lib/utils";
import { BitosApiClient } from "$services/api-client";
import { getNip07 } from "$services/nostr-client";

const ENDPOINTS_KEY = "bitos.endpoints";
const API_KEYS_SESSION_KEY = "bitos.session.apiKeys";

export interface IdentityPermissions {
  role: "public" | "provider" | "owner";
  canManageNode: boolean;
  canPay: boolean;
  canSign: boolean;
}

function loadEndpoints(): EndpointConfig[] {
  const fallback: EndpointConfig[] = [
    { id: "local", label: "Local Node", baseUrl: "http://127.0.0.1:8080", scope: "owner" },
  ];
  if (typeof localStorage === "undefined") return fallback;
  try {
    const raw = localStorage.getItem(ENDPOINTS_KEY);
    if (!raw) return fallback;
    const parsed = JSON.parse(raw) as EndpointConfig[];
    if (!Array.isArray(parsed) || parsed.length === 0) return fallback;
    // API keys are never read from localStorage.
    return parsed.map((e) => ({ id: e.id, label: e.label, baseUrl: e.baseUrl, scope: e.scope }));
  } catch {
    return fallback;
  }
}

function loadSessionKeys(): Record<string, string> {
  if (typeof sessionStorage === "undefined") return {};
  try {
    const raw = sessionStorage.getItem(API_KEYS_SESSION_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Record<string, string>;
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

function saveSessionKeys(keys: Record<string, string>): void {
  if (typeof sessionStorage === "undefined") return;
  try {
    sessionStorage.setItem(API_KEYS_SESSION_KEY, JSON.stringify(keys));
  } catch {
    // ignore storage errors
  }
}

class AuthStore {
  mode = $state<IdentityMode>("none");
  npub = $state<string | null>(null);
  pubkeyHex = $state<string | null>(null);
  nip07Available = $state(false);
  authError = $state<string | null>(null);
  connecting = $state(false);
  endpoints = $state<EndpointConfig[]>(loadEndpoints());
  activeEndpointId = $state<string>(loadEndpoints()[0]?.id ?? "local");
  /** API keys are held in memory + sessionStorage only. */
  apiKeys = $state<Record<string, string>>(loadSessionKeys());
  nodeHealth = $state<"unknown" | "online" | "offline">("unknown");
  nodeVersion = $state<string | null>(null);

  get activeEndpoint(): EndpointConfig {
    return this.endpoints.find((e) => e.id === this.activeEndpointId) ?? this.endpoints[0];
  }

  get apiKey(): string | null {
    return this.apiKeys[this.activeEndpoint?.id ?? ""] ?? null;
  }

  get api(): BitosApiClient {
    return new BitosApiClient(this.activeEndpoint?.baseUrl ?? "http://127.0.0.1:8080", this.apiKey);
  }

  get configured(): boolean {
    return Boolean(this.activeEndpoint?.baseUrl);
  }

  get identityLabel(): string {
    if (this.mode === "nip07") return shortKey(this.npub, 8);
    if (this.mode === "watch") return `Watch · ${shortKey(this.npub, 6)}`;
    return "Watch / Disconnected";
  }

  get permissions(): IdentityPermissions {
    const hasOwnerKey = Boolean(this.apiKey);
    if (this.mode === "nip07" && hasOwnerKey) {
      return { role: "owner", canManageNode: true, canPay: true, canSign: true };
    }
    if (hasOwnerKey) {
      return {
        role: "provider",
        canManageNode: true,
        canPay: true,
        canSign: this.mode === "nip07",
      };
    }
    if (this.mode === "watch") {
      return { role: "public", canManageNode: false, canPay: false, canSign: false };
    }
    return { role: "public", canManageNode: false, canPay: false, canSign: false };
  }

  constructor() {
    if (typeof window !== "undefined") {
      this.detectNip07();
    }
  }

  detectNip07(): boolean {
    const available = Boolean(getNip07());
    this.nip07Available = available;
    return available;
  }

  async connectNip07(): Promise<boolean> {
    this.authError = null;
    this.connecting = true;
    try {
      const signer = getNip07();
      if (!signer) {
        this.nip07Available = false;
        this.authError = "No NIP-07 extension detected (install Alby, nos2x, or Amber).";
        return false;
      }
      const pubkey = await signer.getPublicKey();
      if (!isValidHexPubkey(pubkey)) {
        this.authError = "NIP-07 signer returned an invalid public key.";
        return false;
      }
      this.pubkeyHex = pubkey.toLowerCase();
      this.npub = hexToNpub(pubkey);
      this.mode = "nip07";
      return true;
    } catch (error) {
      this.authError = error instanceof Error ? error.message : "NIP-07 connection failed";
      return false;
    } finally {
      this.connecting = false;
    }
  }

  connectWatch(rawNpubOrHex: string): boolean {
    this.authError = null;
    const value = rawNpubOrHex.trim();
    if (!value) {
      this.authError = "Enter an npub (or hex public key).";
      return false;
    }
    if (isValidNpub(value)) {
      const hex = npubToHex(value);
      if (!hex) {
        this.authError = "npub checksum or encoding is invalid.";
        return false;
      }
      this.pubkeyHex = hex;
      this.npub = value.toLowerCase();
      this.mode = "watch";
      return true;
    }
    if (isValidHexPubkey(value)) {
      this.pubkeyHex = value.toLowerCase();
      this.npub = hexToNpub(value);
      this.mode = "watch";
      return true;
    }
    this.authError = "Expected an npub1… or 64-character hex public key. Never paste an nsec here.";
    return false;
  }

  disconnectIdentity(): void {
    this.mode = "none";
    this.npub = null;
    this.pubkeyHex = null;
    this.authError = null;
  }

  setActiveEndpoint(id: string): void {
    if (this.endpoints.some((e) => e.id === id)) {
      this.activeEndpointId = id;
      void this.checkHealth();
    }
  }

  saveEndpoint(endpoint: EndpointConfig): boolean {
    const baseUrl = endpoint.baseUrl.trim().replace(/\/+$/, "");
    if (!isValidApiBaseUrl(baseUrl)) {
      this.authError = "Expected an http:// or https:// base URL.";
      return false;
    }
    const existingIndex = this.endpoints.findIndex((e) => e.id === endpoint.id);
    const next: EndpointConfig = {
      id: endpoint.id,
      label: endpoint.label.trim() || baseUrl.replace(/^https?:\/\//, ""),
      baseUrl,
      scope: endpoint.scope ?? "owner",
    };
    this.endpoints =
      existingIndex >= 0
        ? this.endpoints.map((e, i) => (i === existingIndex ? next : e))
        : [...this.endpoints, next];
    this.persistEndpoints();
    if (endpoint.apiKey !== undefined) this.setApiKey(endpoint.id, endpoint.apiKey);
    return true;
  }

  removeEndpoint(id: string): void {
    if (this.endpoints.length <= 1) return;
    this.endpoints = this.endpoints.filter((e) => e.id !== id);
    const nextKeys = { ...this.apiKeys };
    delete nextKeys[id];
    this.apiKeys = nextKeys;
    saveSessionKeys(nextKeys);
    if (this.activeEndpointId === id) this.activeEndpointId = this.endpoints[0].id;
    this.persistEndpoints();
  }

  setApiKey(endpointId: string, key: string): void {
    const trimmed = key.trim();
    if (trimmed) {
      const next = { ...this.apiKeys, [endpointId]: trimmed };
      this.apiKeys = next;
      saveSessionKeys(next);
    } else {
      this.clearApiKey(endpointId);
    }
  }

  clearApiKey(endpointId: string): void {
    const next = { ...this.apiKeys };
    delete next[endpointId];
    this.apiKeys = next;
    saveSessionKeys(next);
  }

  persistEndpoints(): void {
    if (typeof localStorage === "undefined") return;
    try {
      const sanitized = this.endpoints.map((e) => ({
        id: e.id,
        label: e.label,
        baseUrl: e.baseUrl,
        scope: e.scope,
      }));
      localStorage.setItem(ENDPOINTS_KEY, JSON.stringify(sanitized));
    } catch {
      // ignore storage errors
    }
  }

  async checkHealth(): Promise<void> {
    try {
      const health = await this.api.health();
      this.nodeHealth = "online";
      this.nodeVersion = health.version ?? null;
    } catch {
      this.nodeHealth = "offline";
      this.nodeVersion = null;
    }
  }
}

export const auth = new AuthStore();
