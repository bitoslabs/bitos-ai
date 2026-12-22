import type { EndpointConfig, IdentityMode, NostrEventLike } from "$lib/types";
import {
  hexToNpub,
  isValidApiBaseUrl,
  isValidHexPubkey,
  isValidNpub,
  npubToHex,
  shortKey,
} from "$lib/utils";
import { BitosApiClient } from "$services/api-client";
import {
  type ActiveNostrSigner,
  type BunkerConnectOptions,
  type Nip46SessionData,
  type QrConnectOptions,
  type UnsignedNostrEvent,
  connectBunkerSigner,
  connectQrSigner,
  createSecretKeySigner,
  decodeNsecKey,
  decryptNostrBackup,
  restoreBunkerSession,
} from "$services/nostr-auth";
import { getNip07 } from "$services/nostr-client";
import {
  type NostrProfile,
  type NostrProfileDraft,
  fetchNostrProfile,
  publishNostrProfile,
  safeHttpUrl,
} from "$services/nostr-profile";

const ENDPOINTS_KEY = "bitos.endpoints";
const ACTIVE_ENDPOINT_KEY = "bitos.activeEndpointId";
const API_KEYS_SESSION_KEY = "bitos.session.apiKeys";
const IDENTITY_KEY = "bitos.identity";
const NIP46_SESSION_KEY = "bitos.session.nip46";

interface PersistedIdentity {
  mode: "nip07" | "watch" | "remote";
  npub: string;
  pubkeyHex: string;
}

function loadNip46Session(): Nip46SessionData | null {
  if (typeof sessionStorage === "undefined") return null;
  try {
    const raw = sessionStorage.getItem(NIP46_SESSION_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<Nip46SessionData>;
    if (
      typeof parsed.clientSecretHex !== "string" ||
      typeof parsed.remotePubkey !== "string" ||
      !Array.isArray(parsed.relays) ||
      parsed.relays.length === 0 ||
      typeof parsed.pubkey !== "string" ||
      !isValidHexPubkey(parsed.pubkey) ||
      typeof parsed.npub !== "string" ||
      !isValidNpub(parsed.npub)
    ) {
      return null;
    }
    return parsed as Nip46SessionData;
  } catch {
    return null;
  }
}

function saveNip46Session(session: Nip46SessionData | null): void {
  if (typeof sessionStorage === "undefined") return;
  try {
    if (!session) {
      sessionStorage.removeItem(NIP46_SESSION_KEY);
    } else {
      sessionStorage.setItem(NIP46_SESSION_KEY, JSON.stringify(session));
    }
  } catch {
    // ignore storage errors
  }
}

function loadIdentity(): PersistedIdentity | null {
  if (typeof localStorage === "undefined") return null;
  try {
    const raw = localStorage.getItem(IDENTITY_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<PersistedIdentity>;
    if (
      (parsed.mode !== "nip07" && parsed.mode !== "watch" && parsed.mode !== "remote") ||
      typeof parsed.pubkeyHex !== "string" ||
      !isValidHexPubkey(parsed.pubkeyHex) ||
      typeof parsed.npub !== "string" ||
      !isValidNpub(parsed.npub)
    ) {
      return null;
    }
    return {
      mode: parsed.mode,
      npub: parsed.npub.toLowerCase(),
      pubkeyHex: parsed.pubkeyHex.toLowerCase(),
    };
  } catch {
    return null;
  }
}

function saveIdentity(identity: PersistedIdentity | null): void {
  if (typeof localStorage === "undefined") return;
  try {
    if (!identity) {
      localStorage.removeItem(IDENTITY_KEY);
    } else {
      localStorage.setItem(
        IDENTITY_KEY,
        JSON.stringify({
          mode: identity.mode,
          npub: identity.npub,
          pubkeyHex: identity.pubkeyHex,
        }),
      );
    }
  } catch {
    // ignore storage errors
  }
}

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

function loadActiveEndpointId(endpoints: EndpointConfig[]): string {
  const fallback = endpoints[0]?.id ?? "local";
  if (typeof localStorage === "undefined") return fallback;
  try {
    const saved = localStorage.getItem(ACTIVE_ENDPOINT_KEY);
    if (saved && endpoints.some((e) => e.id === saved)) return saved;
  } catch {
    // ignore storage errors
  }
  return fallback;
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

function isSigningMode(mode: IdentityMode): boolean {
  return mode === "nip07" || mode === "remote" || mode === "nsec";
}

class AuthStore {
  mode = $state<IdentityMode>("none");
  npub = $state<string | null>(null);
  pubkeyHex = $state<string | null>(null);
  nip07Available = $state(false);
  authError = $state<string | null>(null);
  connecting = $state(false);
  endpoints = $state<EndpointConfig[]>(loadEndpoints());
  activeEndpointId = $state<string>(loadActiveEndpointId(this.endpoints));
  /** API keys are held in memory + sessionStorage only. */
  apiKeys = $state<Record<string, string>>(loadSessionKeys());
  nodeHealth = $state<"unknown" | "online" | "offline">("unknown");
  nodeVersion = $state<string | null>(null);
  profile = $state<NostrProfile | null>(null);
  profileLoading = $state(false);
  profileSaving = $state(false);
  profileError = $state<string | null>(null);
  /** Active in-memory signer (NIP-46 bunker or local nsec). Never persisted. */
  private activeSigner: ActiveNostrSigner | null = null;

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

  get signerLabel(): string {
    switch (this.mode) {
      case "nip07":
        return "NIP-07 extension";
      case "remote":
        return "Remote signer (NIP-46)";
      case "nsec":
        return "Local key (in-memory)";
      case "watch":
        return "Watch-only";
      default:
        return "No identity";
    }
  }

  get identityLabel(): string {
    if (this.mode === "nip07") return shortKey(this.npub, 8);
    if (this.mode === "remote") return `Remote · ${shortKey(this.npub, 6)}`;
    if (this.mode === "nsec") return `Key · ${shortKey(this.npub, 6)}`;
    if (this.mode === "watch") return `Watch · ${shortKey(this.npub, 6)}`;
    return "Watch / Disconnected";
  }

  get displayName(): string {
    return this.profile?.displayName || this.profile?.name || this.identityLabel;
  }

  get avatarUrl(): string | null {
    return safeHttpUrl(this.profile?.picture);
  }

  get canNip44(): boolean {
    if (this.mode === "nip07") {
      const signer = getNip07();
      return Boolean(signer?.nip44?.encrypt && signer?.nip44?.decrypt);
    }
    if (this.mode === "remote" || this.mode === "nsec") {
      return Boolean(this.activeSigner?.nip44Encrypt && this.activeSigner?.nip44Decrypt);
    }
    return false;
  }

  get permissions(): IdentityPermissions {
    const hasOwnerKey = Boolean(this.apiKey);
    const canSign = isSigningMode(this.mode);
    if (canSign && hasOwnerKey) {
      return { role: "owner", canManageNode: true, canPay: true, canSign: true };
    }
    if (hasOwnerKey) {
      return {
        role: "provider",
        canManageNode: true,
        canPay: true,
        canSign,
      };
    }
    if (canSign) {
      return { role: "public", canManageNode: false, canPay: false, canSign: true };
    }
    return { role: "public", canManageNode: false, canPay: false, canSign: false };
  }

  constructor() {
    if (typeof window !== "undefined") {
      this.detectNip07();
      const nip46Session = loadNip46Session();
      if (nip46Session) {
        this.mode = "remote";
        this.npub = nip46Session.npub;
        this.pubkeyHex = nip46Session.pubkey;
        void this.refreshProfile();
        void restoreBunkerSession(nip46Session)
          .then((restored) => {
            if (this.mode === "remote" && this.pubkeyHex === restored.pubkey) {
              this.replaceSigner(restored.signer);
            } else {
              void restored.signer.close?.();
            }
          })
          .catch(() => {
            // Keep public identity visible; user can re-pair if the bunker revoked access.
          });
      } else {
        const saved = loadIdentity();
        if (saved) {
          this.mode = saved.mode === "remote" ? "watch" : saved.mode;
          this.npub = saved.npub;
          this.pubkeyHex = saved.pubkeyHex;
          void this.refreshProfile();
        }
      }
    }
  }

  detectNip07(): boolean {
    const available = Boolean(getNip07());
    this.nip07Available = available;
    return available;
  }

  private replaceSigner(next: ActiveNostrSigner | null): void {
    const previous = this.activeSigner;
    this.activeSigner = next;
    if (previous) {
      void previous.close?.();
    }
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
      this.replaceSigner(null);
      this.pubkeyHex = pubkey.toLowerCase();
      this.npub = hexToNpub(pubkey);
      this.mode = "nip07";
      if (this.npub) {
        saveNip46Session(null);
        saveIdentity({ mode: "nip07", npub: this.npub, pubkeyHex: this.pubkeyHex });
      }
      void this.refreshProfile();
      return true;
    } catch (error) {
      this.authError = error instanceof Error ? error.message : "NIP-07 connection failed";
      return false;
    } finally {
      this.connecting = false;
    }
  }

  /** Sign in with a raw `nsec1…` key held strictly in memory (never written to storage). */
  connectNsec(rawNsec: string): boolean {
    this.authError = null;
    try {
      const identity = decodeNsecKey(rawNsec);
      const signer = createSecretKeySigner(identity.secretKey);
      identity.secretKey.fill(0);
      this.replaceSigner(signer);
      this.pubkeyHex = identity.pubkey.toLowerCase();
      this.npub = identity.npub;
      this.mode = "nsec";
      saveNip46Session(null);
      saveIdentity(null);
      void this.refreshProfile();
      return true;
    } catch (error) {
      this.authError = error instanceof Error ? error.message : "Invalid nsec private key.";
      return false;
    }
  }

  /** Decrypt a NIP-49 `ncryptsec1…` backup and sign in with the key in memory only. */
  connectNcryptsec(rawBackup: string, password: string): boolean {
    this.authError = null;
    try {
      const identity = decryptNostrBackup(rawBackup, password);
      const signer = createSecretKeySigner(identity.secretKey);
      identity.secretKey.fill(0);
      this.replaceSigner(signer);
      this.pubkeyHex = identity.pubkey.toLowerCase();
      this.npub = identity.npub;
      this.mode = "nsec";
      saveNip46Session(null);
      saveIdentity(null);
      void this.refreshProfile();
      return true;
    } catch (error) {
      this.authError =
        error instanceof Error ? error.message : "Failed to decrypt ncryptsec backup.";
      return false;
    }
  }

  /** Connect to a NIP-46 remote signer via `bunker://` URI or NIP-05 identifier. */
  async connectRemoteBunker(
    input: string,
    options: Omit<BunkerConnectOptions, "relays"> & { relays?: string[] } = {},
  ): Promise<boolean> {
    this.authError = null;
    this.connecting = true;
    try {
      const connected = await connectBunkerSigner(input, options);
      this.replaceSigner(connected.signer);
      this.pubkeyHex = connected.pubkey;
      this.npub = connected.npub;
      this.mode = "remote";
      saveNip46Session(connected.session);
      saveIdentity({ mode: "remote", npub: connected.npub, pubkeyHex: connected.pubkey });
      void this.refreshProfile();
      return true;
    } catch (error) {
      this.authError = error instanceof Error ? error.message : "Remote signer connection failed.";
      return false;
    } finally {
      this.connecting = false;
    }
  }

  /** Connect to a NIP-46 mobile/remote signer via client-initiated QR code (`nostrconnect://`). */
  async connectRemoteQr(options: QrConnectOptions): Promise<boolean> {
    this.authError = null;
    this.connecting = true;
    try {
      const connected = await connectQrSigner(options);
      this.replaceSigner(connected.signer);
      this.pubkeyHex = connected.pubkey;
      this.npub = connected.npub;
      this.mode = "remote";
      saveNip46Session(connected.session);
      saveIdentity({ mode: "remote", npub: connected.npub, pubkeyHex: connected.pubkey });
      void this.refreshProfile();
      return true;
    } catch (error) {
      if (!options.signal?.aborted) {
        this.authError = error instanceof Error ? error.message : "QR remote signer login failed.";
      }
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
      this.replaceSigner(null);
      this.pubkeyHex = hex;
      this.npub = value.toLowerCase();
      this.mode = "watch";
      saveNip46Session(null);
      saveIdentity({ mode: "watch", npub: this.npub, pubkeyHex: this.pubkeyHex });
      void this.refreshProfile();
      return true;
    }
    if (isValidHexPubkey(value)) {
      this.replaceSigner(null);
      this.pubkeyHex = value.toLowerCase();
      this.npub = hexToNpub(value);
      this.mode = "watch";
      if (this.npub) {
        saveIdentity({ mode: "watch", npub: this.npub, pubkeyHex: this.pubkeyHex });
      }
      void this.refreshProfile();
      return true;
    }
    this.authError = "Expected an npub1… or 64-character hex public key. Never paste an nsec here.";
    return false;
  }

  async signEvent(event: UnsignedNostrEvent): Promise<NostrEventLike> {
    if (this.mode === "nip07") {
      const signer = getNip07();
      if (!signer) throw new Error("NIP-07 signer not available");
      return signer.signEvent(event);
    }
    if (this.activeSigner && (this.mode === "remote" || this.mode === "nsec")) {
      return this.activeSigner.signEvent(event);
    }
    throw new Error("No signing identity connected. Sign in with Extension, Remote, or Local Key.");
  }

  async nip44Encrypt(peerPubkey: string, plaintext: string): Promise<string> {
    if (this.mode === "nip07") {
      const signer = getNip07();
      if (!signer?.nip44?.encrypt) {
        throw new Error(
          "This NIP-07 signer cannot encrypt with NIP-44 (nip44.encrypt unavailable).",
        );
      }
      return signer.nip44.encrypt(peerPubkey, plaintext);
    }
    if (this.activeSigner?.nip44Encrypt && (this.mode === "remote" || this.mode === "nsec")) {
      return this.activeSigner.nip44Encrypt(peerPubkey, plaintext);
    }
    throw new Error("Active signer does not support NIP-44 encryption.");
  }

  async nip44Decrypt(peerPubkey: string, ciphertext: string): Promise<string> {
    if (this.mode === "nip07") {
      const signer = getNip07();
      if (!signer?.nip44?.decrypt) {
        throw new Error(
          "This NIP-07 signer cannot decrypt NIP-44 payloads (nip44.decrypt unavailable).",
        );
      }
      return signer.nip44.decrypt(peerPubkey, ciphertext);
    }
    if (this.activeSigner?.nip44Decrypt && (this.mode === "remote" || this.mode === "nsec")) {
      return this.activeSigner.nip44Decrypt(peerPubkey, ciphertext);
    }
    throw new Error("Active signer does not support NIP-44 decryption.");
  }

  async refreshProfile(relays?: readonly string[]): Promise<NostrProfile | null> {
    const pubkey = this.pubkeyHex;
    if (!pubkey) {
      this.profile = null;
      this.profileError = null;
      return null;
    }
    this.profileLoading = true;
    this.profileError = null;
    try {
      const fetched = await fetchNostrProfile(pubkey, { relays });
      // Ignore stale results if identity changed while fetching.
      if (this.pubkeyHex === pubkey) {
        this.profile = fetched;
      }
      return fetched;
    } catch (error) {
      if (this.pubkeyHex === pubkey) {
        this.profileError = error instanceof Error ? error.message : "Profile lookup failed.";
      }
      return null;
    } finally {
      if (this.pubkeyHex === pubkey) {
        this.profileLoading = false;
      }
    }
  }

  async updateProfile(draft: NostrProfileDraft, relays: readonly string[]): Promise<boolean> {
    if (!this.permissions.canSign) {
      this.profileError =
        "Connect a signing identity (Extension, Remote/QR, or Local Key) to edit your profile.";
      return false;
    }
    this.profileSaving = true;
    this.profileError = null;
    try {
      const published = await publishNostrProfile({
        draft,
        existingRaw: this.profile?.raw,
        relays,
        signEvent: (event) => this.signEvent(event),
      });
      this.profile = published;
      return true;
    } catch (error) {
      this.profileError =
        error instanceof Error ? error.message : "Failed to publish profile update.";
      return false;
    } finally {
      this.profileSaving = false;
    }
  }

  disconnectIdentity(): void {
    this.replaceSigner(null);
    this.mode = "none";
    this.npub = null;
    this.pubkeyHex = null;
    this.profile = null;
    this.profileLoading = false;
    this.profileSaving = false;
    this.profileError = null;
    this.authError = null;
    saveNip46Session(null);
    saveIdentity(null);
  }

  setActiveEndpoint(id: string): void {
    if (this.endpoints.some((e) => e.id === id)) {
      this.activeEndpointId = id;
      this.persistActiveEndpointId();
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
    if (this.activeEndpointId === id) {
      this.activeEndpointId = this.endpoints[0].id;
      this.persistActiveEndpointId();
    }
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

  persistActiveEndpointId(): void {
    if (typeof localStorage === "undefined") return;
    try {
      localStorage.setItem(ACTIVE_ENDPOINT_KEY, this.activeEndpointId);
    } catch {
      // ignore storage errors
    }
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
      localStorage.setItem(ACTIVE_ENDPOINT_KEY, this.activeEndpointId);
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
