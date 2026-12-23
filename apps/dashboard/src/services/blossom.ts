/**
 * Narrow BUD-01 Blossom client (upload + verified download).
 *
 * All blobs are content-addressed by lowercase hex SHA-256. Hashes are computed
 * client-side with WebCrypto (`crypto.subtle`) and any server hash mismatch
 * fails closed — untrusted bytes are never returned to preview/download code.
 */

export const DEFAULT_BLOSSOM_SERVER = "http://127.0.0.1:9095";
const BLOSSOM_SERVER_STORAGE_KEY = "bitos.blossomServer";

export type BlossomErrorCode =
  | "invalid-server"
  | "invalid-url"
  | "crypto-unavailable"
  | "network"
  | "upload-failed"
  | "fetch-failed"
  | "invalid-response"
  | "hash-mismatch";

export class BlossomError extends Error {
  code: BlossomErrorCode;
  status?: number;

  constructor(code: BlossomErrorCode, message: string, status?: number) {
    super(message);
    this.name = "BlossomError";
    this.code = code;
    this.status = status;
  }
}

export class BlossomHashMismatchError extends BlossomError {
  expected: string;
  actual: string;

  constructor(expected: string, actual: string, context = "Blossom blob") {
    super(
      "hash-mismatch",
      `${context} hash mismatch (integrity check failed): expected ${expected}, got ${actual || "missing"}`,
    );
    this.name = "BlossomHashMismatchError";
    this.expected = expected;
    this.actual = actual;
  }
}

/** Validate an http(s) Blossom server base URL and strip trailing slashes. */
export function normalizeBlossomServer(raw: string | null | undefined): string | null {
  const value = (raw ?? "").trim();
  if (!value) return null;
  try {
    const url = new URL(value);
    if (url.protocol !== "http:" && url.protocol !== "https:") return null;
    if (url.username || url.password) return null;
    return `${url.origin}${url.pathname.replace(/\/+$/, "")}`;
  } catch {
    return null;
  }
}

export function loadBlossomServer(): string {
  if (typeof localStorage === "undefined") return DEFAULT_BLOSSOM_SERVER;
  try {
    const saved = localStorage.getItem(BLOSSOM_SERVER_STORAGE_KEY);
    const normalized = normalizeBlossomServer(saved);
    if (normalized) return normalized;
  } catch {
    // storage may be unavailable in private mode
  }
  return DEFAULT_BLOSSOM_SERVER;
}

export function saveBlossomServer(raw: string): string | null {
  const normalized = normalizeBlossomServer(raw);
  if (!normalized) return null;
  if (typeof localStorage !== "undefined") {
    try {
      localStorage.setItem(BLOSSOM_SERVER_STORAGE_KEY, normalized);
    } catch {
      // ignore storage errors
    }
  }
  return normalized;
}

export function isSha256Hex(value: unknown): value is string {
  return typeof value === "string" && /^[0-9a-f]{64}$/i.test(value.trim());
}

export function normalizeSha256Hex(raw: string | null | undefined): string | null {
  const value = (raw ?? "").trim().toLowerCase();
  const withoutPrefix = value.startsWith("sha256:") ? value.slice(7) : value;
  return /^[0-9a-f]{64}$/.test(withoutPrefix) ? withoutPrefix : null;
}

function bytesToHex(bytes: Uint8Array): string {
  let out = "";
  for (const byte of bytes) out += byte.toString(16).padStart(2, "0");
  return out;
}

function toUint8Array(data: ArrayBuffer | ArrayBufferView | Uint8Array): Uint8Array {
  if (data instanceof Uint8Array) return data;
  if (ArrayBuffer.isView(data)) {
    return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  }
  return new Uint8Array(data);
}

async function readBlobBytes(blob: Blob): Promise<Uint8Array> {
  if (typeof blob.arrayBuffer === "function") {
    return new Uint8Array(await blob.arrayBuffer());
  }
  if (typeof FileReader !== "undefined") {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        if (reader.result instanceof ArrayBuffer) resolve(new Uint8Array(reader.result));
        else reject(new BlossomError("invalid-response", "Could not read blob bytes."));
      };
      reader.onerror = () =>
        reject(new BlossomError("invalid-response", "Could not read blob bytes."));
      reader.readAsArrayBuffer(blob);
    });
  }
  if (typeof Response !== "undefined") {
    return new Uint8Array(await new Response(blob).arrayBuffer());
  }
  throw new BlossomError(
    "invalid-response",
    "Blob byte reading is unavailable in this environment.",
  );
}

function getSubtle(subtle?: SubtleCrypto): SubtleCrypto {
  const resolved = subtle ?? globalThis.crypto?.subtle;
  if (!resolved) {
    throw new BlossomError(
      "crypto-unavailable",
      "WebCrypto crypto.subtle is unavailable; cannot verify blob SHA-256.",
    );
  }
  return resolved;
}

/** Compute lowercase hex SHA-256 using WebCrypto (`crypto.subtle`). */
export async function sha256Hex(
  data: Blob | ArrayBuffer | ArrayBufferView | Uint8Array | string,
  subtle?: SubtleCrypto,
): Promise<string> {
  let bytes: Uint8Array;
  if (typeof data === "string") {
    bytes = new TextEncoder().encode(data);
  } else if (typeof Blob !== "undefined" && data instanceof Blob) {
    bytes = await readBlobBytes(data);
  } else {
    bytes = toUint8Array(data as ArrayBuffer | ArrayBufferView);
  }
  const digest = await getSubtle(subtle).digest("SHA-256", bytes as unknown as BufferSource);
  return bytesToHex(new Uint8Array(digest));
}

export interface BlossomUploadOptions {
  serverUrl?: string | null;
  blob: Blob;
  mimeType?: string;
  filename?: string;
  fetchFn?: typeof fetch;
  subtle?: SubtleCrypto;
  signal?: AbortSignal;
  /** Optional pre-computed hash; must match the client-computed digest. */
  sha256?: string;
}

export interface BlossomUploadResult {
  /** Verified lowercase hex SHA-256 of the uploaded bytes. */
  sha256: string;
  /** Absolute http(s) blob URL (or path resolved against the server). */
  url: string;
  relativeUrl: string;
  mimeType: string;
  /** Alias for callers mirroring `BlossomUploadResult.mime`. */
  mime: string;
  size: number;
  uploaded: number | null;
  serverUrl: string;
}

export interface BlossomClientOptions {
  fetchFn?: typeof fetch;
  subtle?: SubtleCrypto;
}

function getFetch(fetchFn?: typeof fetch): typeof fetch {
  if (fetchFn) return fetchFn;
  if (typeof globalThis.fetch !== "function") {
    throw new BlossomError("network", "Fetch is unavailable in this environment.");
  }
  return globalThis.fetch.bind(globalThis);
}

function resolveServer(serverUrl?: string | null): string {
  const normalized = normalizeBlossomServer(serverUrl ?? loadBlossomServer());
  if (!normalized) {
    throw new BlossomError(
      "invalid-server",
      "Blossom server URL must be a valid http(s) origin (e.g. http://127.0.0.1:9095).",
    );
  }
  return normalized;
}

function resolveUploadedUrl(rawUrl: string | undefined, serverUrl: string, sha: string): string {
  const candidate = (rawUrl ?? "").trim();
  if (!candidate) return `${serverUrl}/${sha}`;
  if (/^https?:\/\//i.test(candidate)) {
    try {
      return new URL(candidate).toString();
    } catch {
      return `${serverUrl}/${sha}`;
    }
  }
  if (candidate.startsWith("/") && !candidate.startsWith("//")) {
    return `${serverUrl}${candidate}`;
  }
  return `${serverUrl}/${sha}`;
}

/**
 * Upload `blob` via `PUT <server>/upload`, verify the server's returned SHA-256
 * against the client-side digest, and fail closed on any mismatch or error.
 */
export async function uploadBlobToBlossom(
  options: BlossomUploadOptions,
): Promise<BlossomUploadResult> {
  const fetchFn = getFetch(options.fetchFn);
  const serverUrl = resolveServer(options.serverUrl);
  const clientSha = await sha256Hex(options.blob, options.subtle);
  if (options.sha256 !== undefined) {
    const declared = normalizeSha256Hex(options.sha256);
    if (!declared || declared !== clientSha) {
      throw new BlossomHashMismatchError(
        declared ?? options.sha256.toLowerCase(),
        clientSha,
        "Upload",
      );
    }
  }
  const mimeType = (options.mimeType || options.blob.type || "application/octet-stream").trim();
  let response: Response;
  try {
    response = await fetchFn(`${serverUrl}/upload`, {
      method: "PUT",
      headers: {
        "Content-Type": mimeType,
        "X-SHA-256": clientSha,
      },
      body: options.blob,
      signal: options.signal,
    });
  } catch (error) {
    if (options.signal?.aborted) throw error;
    throw new BlossomError(
      "network",
      `Blossom upload failed: ${error instanceof Error ? error.message : "network error"}`,
    );
  }

  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`.trim();
    try {
      const text = await response.text();
      if (text.trim()) {
        const parsed = JSON.parse(text) as Record<string, unknown>;
        const message = parsed.message ?? parsed.error;
        if (typeof message === "string" && message.trim()) detail = message.trim();
      }
    } catch {
      // body may be empty or non-JSON
    }
    throw new BlossomError("upload-failed", `Blossom upload rejected: ${detail}`, response.status);
  }

  let descriptor: Record<string, unknown>;
  try {
    const parsed = await response.json();
    descriptor = parsed && typeof parsed === "object" ? (parsed as Record<string, unknown>) : {};
  } catch {
    throw new BlossomError("invalid-response", "Blossom upload returned invalid JSON.");
  }

  const serverShaRaw =
    typeof descriptor.sha256 === "string" ? descriptor.sha256.trim().toLowerCase() : "";
  if (!isSha256Hex(serverShaRaw) || serverShaRaw !== clientSha) {
    throw new BlossomHashMismatchError(clientSha, serverShaRaw, "Blossom upload");
  }

  const descriptorUrl = typeof descriptor.url === "string" ? descriptor.url : undefined;
  const url = resolveUploadedUrl(descriptorUrl, serverUrl, clientSha);
  const relativeUrl =
    descriptorUrl?.startsWith("/") && !descriptorUrl.startsWith("//")
      ? descriptorUrl
      : `/${clientSha}`;
  const descriptorType =
    typeof descriptor.type === "string" && descriptor.type.trim()
      ? descriptor.type.trim()
      : typeof descriptor.mime_type === "string" && descriptor.mime_type.trim()
        ? descriptor.mime_type.trim()
        : mimeType;
  const descriptorSize = Number(descriptor.size);
  const size =
    Number.isFinite(descriptorSize) && descriptorSize >= 0 ? descriptorSize : options.blob.size;
  const uploadedValue = Number(descriptor.uploaded);
  return {
    sha256: clientSha,
    url,
    relativeUrl,
    mimeType: descriptorType,
    mime: descriptorType,
    size,
    uploaded: Number.isFinite(uploadedValue) && uploadedValue > 0 ? uploadedValue : null,
    serverUrl,
  };
}

export async function uploadFileToBlossom(
  file: Blob,
  serverUrl?: string | null,
  deps: Omit<BlossomUploadOptions, "blob" | "serverUrl"> = {},
): Promise<BlossomUploadResult> {
  return uploadBlobToBlossom({ ...deps, blob: file, serverUrl });
}

/** Convenience aliases for callers that use short upload helper names. */
export const uploadBlob = uploadBlobToBlossom;
export const uploadFile = uploadFileToBlossom;

export interface VerifyBytesResult {
  ok: boolean;
  sha256: string;
  expected: string;
}

/** Pure hash verification usable in tests/components (never mutates bytes). */
export async function verifyBytesHash(
  bytes: Uint8Array | ArrayBuffer | Blob,
  expectedSha256: string,
  subtle?: SubtleCrypto,
): Promise<VerifyBytesResult> {
  const expected = normalizeSha256Hex(expectedSha256);
  if (!expected)
    return { ok: false, sha256: "", expected: (expectedSha256 ?? "").trim().toLowerCase() };
  const actual =
    typeof Blob !== "undefined" && bytes instanceof Blob
      ? await sha256Hex(bytes, subtle)
      : await sha256Hex(bytes, subtle);
  return { ok: actual === expected, sha256: actual, expected };
}

/** Throw [`BlossomHashMismatchError`] unless `bytes` hash to `expectedSha256`. */
export async function assertBytesHash(
  bytes: Uint8Array | ArrayBuffer | Blob,
  expectedSha256: string,
  subtle?: SubtleCrypto,
  context = "Blossom blob",
): Promise<string> {
  const expected = normalizeSha256Hex(expectedSha256);
  if (!expected) {
    throw new BlossomError(
      "invalid-response",
      `Invalid expected SHA-256 digest \`${expectedSha256}\`.`,
    );
  }
  const actual = await sha256Hex(bytes, subtle);
  if (actual !== expected) throw new BlossomHashMismatchError(expected, actual, context);
  return actual;
}

export interface FetchVerifiedBlobOptions {
  sha256: string;
  url?: string | null;
  serverUrl?: string | null;
  fetchFn?: typeof fetch;
  subtle?: SubtleCrypto;
  signal?: AbortSignal;
}

export interface VerifiedBlob {
  bytes: Uint8Array;
  blob: Blob;
  sha256: string;
  mimeType: string;
  url: string;
}

function resolveBlobUrl(
  sha256: string,
  url: string | null | undefined,
  serverUrl: string | null | undefined,
): string {
  const raw = (url ?? "").trim();
  if (/^https?:\/\//i.test(raw)) {
    try {
      return new URL(raw).toString();
    } catch {
      // fall through to server resolution
    }
  }
  const server = resolveServer(serverUrl);
  if (raw.startsWith("/") && !raw.startsWith("//")) return `${server}${raw}`;
  return `${server}/${sha256}`;
}

/**
 * Download a blob and verify its SHA-256 before returning bytes.
 * Throws [`BlossomHashMismatchError`] when downloaded bytes don't match `sha256`.
 */
export async function fetchVerifiedBlob(options: FetchVerifiedBlobOptions): Promise<VerifiedBlob> {
  const expected = normalizeSha256Hex(options.sha256);
  if (!expected) {
    throw new BlossomError(
      "invalid-response",
      `Invalid expected SHA-256 digest \`${options.sha256}\`.`,
    );
  }
  const fetchFn = getFetch(options.fetchFn);
  const url = resolveBlobUrl(expected, options.url, options.serverUrl);
  let response: Response;
  try {
    response = await fetchFn(url, { method: "GET", signal: options.signal });
  } catch (error) {
    if (options.signal?.aborted) throw error;
    throw new BlossomError(
      "network",
      `Blossom fetch failed: ${error instanceof Error ? error.message : "network error"}`,
    );
  }
  if (!response.ok) {
    throw new BlossomError(
      "fetch-failed",
      `Blossom fetch rejected: ${response.status} ${response.statusText}`.trim(),
      response.status,
    );
  }
  const bytes = new Uint8Array(await response.arrayBuffer());
  const actual = await sha256Hex(bytes, options.subtle);
  if (actual !== expected) throw new BlossomHashMismatchError(expected, actual, "Blossom fetch");
  const headerMime = response.headers?.get?.("content-type")?.split(";")[0]?.trim() ?? "";
  const mimeType = headerMime || "application/octet-stream";
  const blob = new Blob([bytes as unknown as BlobPart], { type: mimeType });
  return { bytes, blob, sha256: expected, mimeType, url };
}

export const fetchBlobVerified = fetchVerifiedBlob;
export const verifyBlobHash = verifyBytesHash;

/** Small class wrapper around the upload/fetch helpers for dependency injection. */
export class BlossomClient {
  readonly baseUrl: string;
  private readonly fetchFn?: typeof fetch;
  private readonly subtle?: SubtleCrypto;

  constructor(serverUrl = loadBlossomServer(), options: BlossomClientOptions = {}) {
    this.baseUrl = serverUrl;
    this.fetchFn = options.fetchFn;
    this.subtle = options.subtle;
  }

  async upload(
    blob: Blob,
    options: Omit<BlossomUploadOptions, "blob" | "serverUrl" | "fetchFn" | "subtle"> = {},
  ): Promise<BlossomUploadResult> {
    return uploadBlobToBlossom({
      ...options,
      blob,
      serverUrl: this.baseUrl,
      fetchFn: this.fetchFn,
      subtle: this.subtle,
    });
  }

  async uploadFile(
    file: Blob,
    options: Omit<BlossomUploadOptions, "blob" | "serverUrl" | "fetchFn" | "subtle"> = {},
  ): Promise<BlossomUploadResult> {
    return this.upload(file, options);
  }

  async fetchVerified(
    sha256: string,
    options: { url?: string | null; signal?: AbortSignal } = {},
  ): Promise<VerifiedBlob> {
    return fetchVerifiedBlob({
      ...options,
      sha256,
      serverUrl: this.baseUrl,
      fetchFn: this.fetchFn,
      subtle: this.subtle,
    });
  }

  async fetchBlob(
    sha256: string,
    options: { url?: string | null; signal?: AbortSignal } = {},
  ): Promise<VerifiedBlob> {
    return this.fetchVerified(sha256, options);
  }
}
