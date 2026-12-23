import type { ServiceType } from "$lib/types";

export type ServiceParamInput = string | number | boolean | null | undefined;
export type ServiceParamMap = Record<string, ServiceParamInput>;
export type ServiceParamErrors = Record<string, string>;

export interface ServiceParamSpec {
  key: string;
  label: string;
  kind: "text" | "select" | "toggle" | "number" | "textarea";
  options?: Array<{ value: string; label: string }>;
  placeholder?: string;
  help?: string;
  optional?: boolean;
  min?: number;
  max?: number;
}

/**
 * Parameter keys accepted by the Rust EPIC-16 service contracts
 * (`crates/bitos-ai-net/src/services/*.rs`).
 */
export const SERVICE_PARAM_KEYS: Record<string, readonly string[]> = {
  ocr: ["lang", "format"],
  transcribe: ["lang", "format", "unit"],
  scrape: ["format", "ssrf_guard"],
  "file-transform": ["from", "to", "chunk_size", "clean"],
  embedding: ["model", "pooling", "normalize"],
  "image-gen": ["negative_prompt", "size", "seed", "format", "steps"],
};

export const BLOB_INPUT_SERVICES: readonly string[] = [
  "ocr",
  "transcribe",
  "file-transform",
  "image-gen",
];

const OCR_SUPPORTED_LANGS = ["lo", "th", "en"] as const;
const OCR_FORMATS = ["markdown", "json", "text"] as const;
const TRANSCRIBE_FORMATS = ["srt", "txt", "json"] as const;
const TRANSCRIBE_UNITS = ["per_sec", "per_request"] as const;
const SCRAPE_FORMATS = ["markdown", "json"] as const;
const EMBEDDING_POOLING = ["mean", "last_token"] as const;
const IMAGE_GEN_FORMATS = ["png", "webp"] as const;

/** Form field specifications per service (matching `scripts/workers/README.md`). */
export const SERVICE_PARAM_SPECS: Record<string, ServiceParamSpec[]> = {
  ocr: [
    {
      key: "lang",
      label: "Languages",
      kind: "text",
      placeholder: "lo,th,en",
      help: "Comma-separated subset of lo, th, en.",
    },
    {
      key: "format",
      label: "Output format",
      kind: "select",
      options: OCR_FORMATS.map((value) => ({ value, label: value })),
    },
  ],
  transcribe: [
    {
      key: "lang",
      label: "Language hint",
      kind: "text",
      placeholder: "auto",
      help: "Spoken language code or auto.",
    },
    {
      key: "format",
      label: "Format",
      kind: "select",
      options: TRANSCRIBE_FORMATS.map((value) => ({ value, label: value })),
    },
    {
      key: "unit",
      label: "Pricing unit",
      kind: "select",
      optional: true,
      options: TRANSCRIBE_UNITS.map((value) => ({ value, label: value })),
      help: "Optional assertion matching the worker's advertised pricing unit.",
    },
  ],
  scrape: [
    {
      key: "format",
      label: "Output format",
      kind: "select",
      options: SCRAPE_FORMATS.map((value) => ({ value, label: value })),
    },
    {
      key: "ssrf_guard",
      label: "Strict SSRF guard",
      kind: "toggle",
      help: "Workers reject requests that attempt to disable SSRF protection.",
    },
  ],
  "file-transform": [
    {
      key: "from",
      label: "From format",
      kind: "text",
      placeholder: "txt",
      help: "Input format label (txt, md, json, jsonl, csv, parquet).",
    },
    {
      key: "to",
      label: "To format",
      kind: "text",
      placeholder: "jsonl",
      help: "Output format label.",
    },
    {
      key: "chunk_size",
      label: "Chunk size",
      kind: "number",
      placeholder: "512",
      min: 1,
      optional: true,
      help: "Maximum Unicode scalar values per output chunk.",
    },
    {
      key: "clean",
      label: "Clean input",
      kind: "toggle",
      help: "Strip HTML and normalize whitespace before chunking.",
    },
  ],
  embedding: [
    {
      key: "model",
      label: "Model",
      kind: "text",
      placeholder: "Model identifier (optional)",
      optional: true,
    },
    {
      key: "pooling",
      label: "Pooling",
      kind: "select",
      options: [
        { value: "mean", label: "mean" },
        { value: "last_token", label: "last_token" },
      ],
    },
    {
      key: "normalize",
      label: "L2 normalize vectors",
      kind: "toggle",
    },
  ],
  "image-gen": [
    {
      key: "negative_prompt",
      label: "Negative prompt",
      kind: "textarea",
      placeholder: "blurry, low quality…",
      optional: true,
    },
    {
      key: "size",
      label: "Size (WxH)",
      kind: "text",
      placeholder: "1024x1024",
      help: "Width x height in pixels (1..8192 per side).",
    },
    {
      key: "seed",
      label: "Seed",
      kind: "number",
      placeholder: "Random",
      min: 0,
      optional: true,
    },
    {
      key: "format",
      label: "Image format",
      kind: "select",
      options: IMAGE_GEN_FORMATS.map((value) => ({ value, label: value })),
    },
    {
      key: "steps",
      label: "Steps",
      kind: "number",
      placeholder: "Optional",
      min: 1,
      optional: true,
    },
  ],
};

export function serviceParamSpecs(service: string): ServiceParamSpec[] {
  return SERVICE_PARAM_SPECS[service] ?? [];
}

export function serviceAcceptsBlobInput(service: string): boolean {
  return BLOB_INPUT_SERVICES.includes(service);
}

export function inputAcceptForService(service: string): string {
  if (service === "ocr" || service === "image-gen") return "image/*";
  if (service === "transcribe") return "audio/*";
  if (service === "file-transform") {
    return ".txt,.md,.json,.jsonl,.csv,.parquet,text/plain,text/markdown,application/json";
  }
  return "";
}

export function emptyServiceParams(service: string): Record<string, string> {
  const out: Record<string, string> = {};
  for (const spec of serviceParamSpecs(service)) out[spec.key] = "";
  return out;
}

/** Sensible defaults that mirror each Rust worker's documented defaults. */
export function defaultServiceParams(service: string): Record<string, string> {
  switch (service) {
    case "ocr":
      return { lang: "lo,th,en", format: "markdown" };
    case "transcribe":
      return { lang: "auto", format: "srt", unit: "per_sec" };
    case "scrape":
      return { format: "markdown", ssrf_guard: "true" };
    case "file-transform":
      return { from: "txt", to: "jsonl", chunk_size: "512", clean: "true" };
    case "embedding":
      return { model: "", pooling: "mean", normalize: "true" };
    case "image-gen":
      return {
        negative_prompt: "",
        size: "1024x1024",
        seed: "",
        format: "png",
        steps: "",
      };
    default:
      return emptyServiceParams(service);
  }
}

function rawString(value: ServiceParamInput): string {
  if (value === null || value === undefined) return "";
  if (typeof value === "boolean") return value ? "true" : "false";
  return String(value).trim();
}

function parseBoolString(raw: string): string | null {
  const value = raw.trim().toLowerCase();
  if (
    value === "true" ||
    value === "1" ||
    value === "yes" ||
    value === "on" ||
    value === "strict"
  ) {
    return "true";
  }
  if (value === "false" || value === "0" || value === "no" || value === "off") return "false";
  return null;
}

function normalizePositiveInt(raw: string, min = 1, max = Number.MAX_SAFE_INTEGER): string | null {
  if (!/^\d+$/.test(raw)) return null;
  const parsed = Number(raw);
  if (!Number.isSafeInteger(parsed) || parsed < min || parsed > max) return null;
  return String(parsed);
}

function normalizeNonNegativeInt(raw: string): string | null {
  if (!/^\d+$/.test(raw)) return null;
  const parsed = Number(raw);
  if (!Number.isSafeInteger(parsed) || parsed < 0) return null;
  return String(parsed);
}

function normalizeOcrLangs(raw: string): string | null {
  const seen = new Set<string>();
  const langs: string[] = [];
  for (const token of raw.split(",")) {
    const lang = token.trim().toLowerCase();
    if (!lang) return null;
    if (!(OCR_SUPPORTED_LANGS as readonly string[]).includes(lang)) return null;
    if (!seen.has(lang)) {
      seen.add(lang);
      langs.push(lang);
    }
  }
  return langs.length > 0 ? langs.join(",") : null;
}

function normalizeSize(raw: string): string | null {
  const match = raw
    .trim()
    .toLowerCase()
    .match(/^(\d+)\s*[x×]\s*(\d+)$/);
  if (!match) return null;
  const width = Number(match[1]);
  const height = Number(match[2]);
  if (!Number.isInteger(width) || !Number.isInteger(height)) return null;
  if (width < 1 || width > 8192 || height < 1 || height > 8192) return null;
  return `${width}x${height}`;
}

function normalizeValue(service: string, key: string, raw: string): string | null {
  switch (`${service}:${key}`) {
    case "ocr:lang":
      return normalizeOcrLangs(raw);
    case "ocr:format": {
      const value = raw.toLowerCase();
      return value === "md"
        ? "markdown"
        : (OCR_FORMATS as readonly string[]).includes(value)
          ? value
          : null;
    }
    case "transcribe:lang":
      return raw.toLowerCase();
    case "transcribe:format": {
      const value = raw.toLowerCase();
      return (TRANSCRIBE_FORMATS as readonly string[]).includes(value) ? value : null;
    }
    case "transcribe:unit": {
      const value = raw.toLowerCase();
      if (value === "per-second" || value === "persec") return "per_sec";
      if (value === "per-request" || value === "perrequest") return "per_request";
      return (TRANSCRIBE_UNITS as readonly string[]).includes(value) ? value : null;
    }
    case "scrape:format": {
      const value = raw.toLowerCase();
      return value === "md"
        ? "markdown"
        : (SCRAPE_FORMATS as readonly string[]).includes(value)
          ? value
          : null;
    }
    case "scrape:ssrf_guard":
      return parseBoolString(raw);
    case "file-transform:from":
    case "file-transform:to":
      return raw.toLowerCase();
    case "file-transform:chunk_size":
      return normalizePositiveInt(raw);
    case "file-transform:clean":
      return parseBoolString(raw);
    case "embedding:model":
      return raw;
    case "embedding:pooling": {
      const value = raw.toLowerCase();
      if (value === "last" || value === "last-token") return "last_token";
      return (EMBEDDING_POOLING as readonly string[]).includes(value) ? value : null;
    }
    case "embedding:normalize":
      return parseBoolString(raw);
    case "image-gen:negative_prompt":
      return raw;
    case "image-gen:size":
      return normalizeSize(raw);
    case "image-gen:seed":
      return normalizeNonNegativeInt(raw);
    case "image-gen:format": {
      const value = raw.toLowerCase();
      return (IMAGE_GEN_FORMATS as readonly string[]).includes(value) ? value : null;
    }
    case "image-gen:steps":
      return normalizePositiveInt(raw, 1, 4_294_967_295);
    default:
      return raw;
  }
}

/**
 * Normalize service params into exact wire `param` tag values.
 * Empty/optional values and unsupported keys are omitted.
 */
export function normalizeServiceParams(
  service: ServiceType,
  params: ServiceParamMap | null | undefined,
): Record<string, string> {
  if (!params) return {};
  const allowed = SERVICE_PARAM_KEYS[service];
  const keys = allowed
    ? [...allowed].filter((key) => Object.prototype.hasOwnProperty.call(params, key))
    : Object.keys(params);
  const result: Record<string, string> = {};
  for (const key of keys) {
    if (!key || !key.trim()) continue;
    const raw = rawString(params[key]);
    if (!raw) continue;
    const normalized = normalizeValue(service, key, raw);
    if (normalized !== null && normalized !== "") result[key] = normalized;
  }
  return result;
}

/** Return `true`/`false` for an optional `split` request param (file-transform). */
export function requestedSplitFromParams(
  service: ServiceType,
  params: ServiceParamMap | null | undefined,
): boolean | null {
  if (!params || service !== "file-transform") return null;
  const raw = rawString(params.split);
  if (!raw) return null;
  const parsed = parseBoolString(raw);
  return parsed === null ? null : parsed === "true";
}

/** Validate raw form values and return field-specific error messages. */
export function validateServiceParams(
  service: ServiceType,
  params: ServiceParamMap | null | undefined,
): ServiceParamErrors {
  const errors: ServiceParamErrors = {};
  if (!params) return errors;
  for (const spec of serviceParamSpecs(service)) {
    const raw = rawString(params[spec.key]);
    if (!raw) continue;
    const normalized = normalizeValue(service, spec.key, raw);
    if (normalized === null) {
      errors[spec.key] = `Invalid ${spec.label.toLowerCase()} value.`;
    }
  }
  return errors;
}

/** Emit deterministic NIP-90 `["param", key, value]` tags from a normalized map. */
export function buildParamTags(params: Record<string, string> | null | undefined): string[][] {
  if (!params) return [];
  return Object.keys(params)
    .sort()
    .filter((key) => key.trim() !== "" && params[key] !== undefined && params[key] !== "")
    .map((key) => ["param", key, params[key]]);
}

export function parameterSummary(service: ServiceType, params: Record<string, string>): string[] {
  return buildParamTags(params)
    .filter(([, key]) => SERVICE_PARAM_KEYS[service]?.includes(key) || !SERVICE_PARAM_KEYS[service])
    .map(([, key, value]) => `${key}=${value}`);
}

export function isValidServiceParamValue(
  service: ServiceType,
  key: string,
  value: string,
): boolean {
  const raw = rawString(value);
  if (!raw) return true;
  return normalizeValue(service, key, raw) !== null;
}
