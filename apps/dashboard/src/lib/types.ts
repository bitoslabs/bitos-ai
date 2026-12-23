export type ThemeMode = "dark" | "light" | "system";
export type AccentMode = "violet" | "gold" | "cyan" | "emerald" | "amber" | "garden";
export type WidthMode = "standard" | "wide";
export type MotionMode = "full" | "reduced";
export type RadiusMode = "soft" | "balanced" | "sharp";
export type DensityMode = "comfortable" | "compact";

export interface EndpointConfig {
  id: string;
  label: string;
  baseUrl: string;
  /** Stored in sessionStorage only, never localStorage. */
  apiKey?: string;
  scope?: "public" | "provider" | "owner";
}

export type IdentityMode = "nip07" | "remote" | "nsec" | "watch" | "none";

export interface RelayConfig {
  url: string;
  enabled: boolean;
  read: boolean;
  write: boolean;
}

export interface RelayStatus {
  url: string;
  state: "connecting" | "connected" | "disconnected" | "error";
  rttMs: number | null;
  eventsPerMin: number;
  lastError: string | null;
  lastConnectedAt: number | null;
  history: number[];
}

export type ServiceType =
  | "llm-inference"
  | "image-gen"
  | "iot-sensor"
  | "data-relay"
  | "general-compute"
  | "embedding"
  | "file-transform"
  | "ocr"
  | "transcribe"
  | "scrape"
  | string;

export type NodeMode = "paid" | "free" | "pool" | "unknown";

export type HardwareKind = "gpu" | "apple-m1" | "rpi5" | "esp32" | "cpu-x86" | "unknown" | string;

export interface NodeListing {
  id: string;
  npub: string;
  name: string;
  service: ServiceType;
  mode: NodeMode;
  hardware: HardwareKind;
  models: string[];
  quantizations: string[];
  priceSats: number;
  unit: string;
  latencyMs: number | null;
  reliabilityBps: number;
  status: "online" | "busy" | "idle_only" | "paused" | "offline" | "quarantined";
  region?: string;
  /** Advertised capacity when the source reports it (worker profile / kind:31990 content). */
  ramMb?: number | null;
  vramMb?: number | null;
  /** Advertised NIP-44 peer key (hex) when the announcement carries one. */
  x25519Pubkey?: string | null;
  source: "api" | "nostr" | "merged";
  eventId?: string;
  updatedAt: number;
  raw?: unknown;
}

export type PaymentRail = "Lightning" | { Cashu: { mint_url: string } };

export type WorkerStatus = "Available" | "Busy" | "Paused" | "Offline" | "Quarantined";

export interface ServicePricing {
  amount_msats: number;
  unit: string;
}

export interface WorkerProfile {
  worker_id: string;
  models: string[];
  quantizations: string[];
  vram_mb: number;
  ram_mb: number;
  compute_score: number;
  latency_ms: number;
  price_msats_per_1k_tokens: number;
  payment_rails: PaymentRail[];
  status: WorkerStatus;
  updated_at_ms: number;
  reliability_bps: number;
  service_types?: string[];
  mode?: "paid" | "free" | "pool";
  pricing?: ServicePricing;
  hardware_class?: string;
  x25519_pubkey_hex?: string;
}

export interface JobRequirements {
  model: string;
  quantization?: string | null;
  min_vram_mb: number;
  max_latency_ms?: number | null;
  max_price_msats_per_1k_tokens?: number | null;
  min_compute_score?: number | null;
}

export interface JobAssignment {
  job_id: string;
  worker_id: string;
  quoted_cost_msats: number;
  payment_rail: PaymentRail;
  estimated_latency_ms: number;
  composite_score: number;
  alternatives?: unknown[];
}

export interface EscrowEntry {
  job_id: string;
  requester_id: string;
  worker_id: string;
  rail: PaymentRail;
  locked_msats: number;
  settled_msats: number;
  state: "Held" | "Released" | "Refunded";
  created_at_ms: number;
  updated_at_ms: number;
  settlement_ref: string | null;
}

export interface SettlementRecord {
  job_id: string;
  requester_id: string;
  worker_id: string;
  rail: PaymentRail;
  settled_msats: number;
  proof_reference: string;
  settled_at_ms: number;
  splits?: SplitPayout[];
}

export interface SplitPayout {
  worker_id: string;
  chunk_id?: string;
  msats: number;
  reputation_bps?: number;
  verified?: boolean;
  free_contribution?: boolean;
  zap_tip_msats?: number;
  weight?: number;
}

export interface SplitShare {
  worker_id: string;
  weight: number;
  free_contribution: boolean;
  payout_msats: number;
  zap_tip_msats: number;
}

export interface SplitSettlement {
  job_id: string;
  rail: PaymentRail;
  locked_msats: number;
  distributed_msats: number;
  refunded_msats: number;
  zap_tips_msats: number;
  shares: SplitShare[];
  remainder_policy: string;
  settlement_ref: string | null;
  created_at_ms: number;
}

export interface PaymentsLedgerSummary {
  escrow_count: number;
  held_escrow_count: number;
  released_escrow_count: number;
  refunded_escrow_count: number;
  total_locked_msats: number;
  total_settled_msats: number;
  total_held_msats: number;
  total_refunded_msats: number;
  settlement_count: number;
  split_settlement_count: number;
  split_distributed_msats: number;
  split_refunded_msats: number;
  split_zap_tips_msats: number;
}

export interface PaymentsLedger {
  escrow_entries?: EscrowEntry[];
  settlements?: SettlementRecord[];
  split_settlements?: SplitSettlement[];
  summary?: PaymentsLedgerSummary;
  /** Legacy aliases accepted for backward compatibility. */
  escrows?: EscrowEntry[];
  splits?: SplitPayout[];
}

export interface MarketplaceJobs {
  active: JobAssignment[];
  settlements: SettlementRecord[];
}

export interface NodeHardwareSummary {
  cpu_arch: string;
  cpu_model: string;
  cores: number;
  ram_mb: number;
  /** Optional live host load/usage fields when the node reports them. */
  cpu_percent?: number | null;
  used_ram_mb?: number | null;
  vram_used_mb?: number | null;
  temp_celsius?: number | null;
}

export interface NodeLoadedModel {
  id: string;
  adapter: string | null;
  idle_secs: number;
  age_secs: number;
}

export interface NodeModelsStatus {
  default_model: string;
  loaded_count: number;
  max_loaded_models: number;
  keep_alive_secs: number | null;
  loaded: NodeLoadedModel[];
}

export interface NodeLruState {
  policy: string;
  enabled: boolean;
  max_loaded_models: number;
  keep_alive_secs: number | null;
}

export interface NodeWorkerGuardConfig {
  idle_only: boolean;
  max_cpu_percent: number;
  max_ram_mb: number;
  max_vram_mb: number;
  max_temp_celsius: number;
  pause_on_battery: boolean;
  min_user_idle_secs: number;
}

export interface NodeWorkerIdleGuard {
  available: boolean;
  state: "inactive" | "active" | "draining" | "paused" | string;
  accept_new_jobs: boolean;
  in_flight_jobs: number;
  stats: Record<string, number>;
  config: NodeWorkerGuardConfig | null;
}

export interface NodeRelayItem {
  url: string;
  status: "connected" | "disconnected" | "backoff" | string;
  attempt: number;
  consecutive_failures: number;
  last_error: string | null;
}

export interface NodeRelaysStatus {
  total: number;
  connected: number;
  items: NodeRelayItem[];
}

export interface NodeStatusResponse {
  status: string;
  service: string;
  version: string;
  readiness: string;
  hardware: NodeHardwareSummary;
  models: NodeModelsStatus;
  lru: NodeLruState;
  worker: NodeWorkerIdleGuard;
  relays: NodeRelaysStatus;
  npub: string | null;
  [key: string]: unknown;
}

export interface AdminStatus {
  readiness?: string;
  auth_mode?: string;
  cors?: string[] | string;
  limits?: Record<string, unknown>;
  queue?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface AdminModelInfo {
  id?: string;
  name?: string;
  loaded?: boolean;
  state?: string;
  vram_mb?: number;
  default?: boolean;
  [key: string]: unknown;
}

export interface ModelInfo {
  id: string;
  object?: string;
  owned_by?: string;
  [key: string]: unknown;
}

export interface ChatAttachment {
  id: string;
  name: string;
  type: string;
  size: number;
  kind: "image" | "text";
  /** Data URL for images, truncated content for text files. */
  dataUrl?: string;
  text?: string;
}

export interface ChatSource {
  title: string;
  url: string;
  snippet: string;
  source: "wikipedia" | "duckduckgo" | string;
}

export interface ChatMessage {
  id?: string;
  role: "system" | "user" | "assistant" | "tool";
  content: string;
  createdAt?: number;
  attachments?: ChatAttachment[];
  meta?: {
    model?: string;
    latencyMs?: number;
    costSats?: number;
    tokens?: number;
    e2ee?: boolean;
    error?: boolean;
    sources?: ChatSource[];
    webSearch?: boolean;
  };
}

export interface ChatThread {
  id: string;
  title: string;
  messages: ChatMessage[];
  targetId: string;
  modelOverride: string;
  systemPrompt: string;
  pinned?: boolean;
  ephemeral?: boolean;
  createdAt: number;
  updatedAt: number;
}

export interface ChatOptions {
  model?: string;
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  seed?: number;
  stop?: string[];
}

export interface NostrEventLike {
  id: string;
  pubkey: string;
  created_at: number;
  kind: number;
  tags: string[][];
  content: string;
  sig: string;
}

/** Verified artifact reference parsed from a `kind:6000` result event. */
export interface JobArtifact {
  /** Lowercase hex Blossom SHA-256 digest (`x` tag). */
  sha256: string;
  /** Advertised MIME type (`m` tag), e.g. `application/json` or `image/png`. */
  mimeType: string;
  /** Optional absolute/path Blossom URL if the result carried one. */
  url: string | null;
}

export interface JobRecord {
  id: string;
  /** Signed NIP-90 event id when the request was published to Nostr relays. */
  nostrEventId?: string;
  service: ServiceType;
  requester: string;
  worker: string | null;
  bidSats: number;
  status:
    | "submitted"
    | "claimed"
    | "running"
    | "verifying"
    | "verified"
    | "settled"
    | "failed"
    | "refunded"
    | "cancelled";
  split: boolean;
  payloadBytes: number;
  createdAt: number;
  updatedAt: number;
  progress: number;
  chunksTotal: number;
  chunksVerified: number;
  prompt?: string;
  output?: string;
  error?: string;
  receiptRef?: string;
  steps: Array<{ label: string; at: number; detail?: string }>;
  e2ee?: boolean;
  /** Targeted provider secp256k1 pubkey (hex) for E2EE/targeted requests. */
  providerPubkey?: string | null;
  /** Normalized wire `param` tags (service-specific settings). */
  params?: Record<string, string>;
  /** Blossom input blob SHA-256 attached as the `x` tag. */
  inputSha256?: string | null;
  /** Verified output artifact reference parsed from `kind:6000`. */
  artifact?: JobArtifact | null;
  /** Flat alias for the result output SHA-256. */
  outputSha256?: string | null;
  /** Flat alias for the result output MIME type. */
  outputMime?: string | null;
}

export interface HubItem {
  id: string;
  type: "model" | "dataset" | "lora";
  name: string;
  description: string;
  license: string;
  sha256: string;
  sizeBytes: number;
  tags: string[];
  mirrors: string[];
  author: string;
  updatedAt: number;
}

export interface ToastMessage {
  id: string;
  title: string;
  description?: string;
  tone: "info" | "success" | "warning" | "error";
  dedupeKey?: string;
}

export interface DiskBlob {
  id: string;
  name: string;
  bytes: number;
  createdAt: number;
}

export interface MarketplaceEvent {
  type: string;
  payload: Record<string, unknown>;
  at: number;
}
