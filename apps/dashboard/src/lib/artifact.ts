import type { JobArtifact } from "$lib/types";

export type ArtifactRenderKind = "markdown" | "json" | "srt" | "text" | "image";

export function normalizeArtifactMime(mimeType: string | null | undefined): string {
  return (mimeType ?? "").split(";")[0]?.trim().toLowerCase() ?? "";
}

const SAFE_IMAGE_MIMES = ["image/png", "image/webp", "image/jpeg", "image/jpg", "image/gif"];

/** Decide safe rendering mode from MIME type + service hint. */
export function artifactRenderKind(
  mimeType: string | null | undefined,
  service?: string | null,
): ArtifactRenderKind {
  const mime = normalizeArtifactMime(mimeType);
  if (SAFE_IMAGE_MIMES.includes(mime)) return "image";
  if (mime.startsWith("image/")) return "text";
  if (mime.includes("markdown")) return "markdown";
  if (mime.includes("json")) return "json";
  if (mime.includes("srt") || mime.includes("subrip")) return "srt";
  if (service === "scrape" && (mime === "text/plain" || mime === "")) return "markdown";
  if (service === "transcribe" && (mime === "text/plain" || mime === "")) return "srt";
  if (mime.startsWith("text/")) return "text";
  if (service === "scrape") return "markdown";
  if (service === "transcribe") return "srt";
  return "text";
}

export function artifactExtension(
  kind: ArtifactRenderKind,
  mimeType: string | null | undefined,
): string {
  const mime = normalizeArtifactMime(mimeType);
  if (kind === "markdown") return "md";
  if (kind === "json") return "json";
  if (kind === "srt") return "srt";
  if (kind === "image") {
    if (mime.includes("webp")) return "webp";
    if (mime.includes("jpeg") || mime.includes("jpg")) return "jpg";
    if (mime.includes("gif")) return "gif";
    return "png";
  }
  return "txt";
}

/** Pretty-print JSON when valid; fall back to the raw sanitized text. */
export function formatArtifactText(text: string, kind: ArtifactRenderKind): string {
  if (kind !== "json") return text;
  try {
    return JSON.stringify(JSON.parse(text), null, 2);
  } catch {
    return text;
  }
}

/** Resolve a Blossom URL for an artifact, preferring an explicit http(s) url. */
export function resolveArtifactFetchUrl(
  artifact: Pick<JobArtifact, "sha256" | "url">,
  serverUrl: string,
): string | null {
  const raw = (artifact.url ?? "").trim();
  if (/^https?:\/\//i.test(raw)) {
    try {
      const url = new URL(raw);
      return url.protocol === "http:" || url.protocol === "https:" ? url.toString() : null;
    } catch {
      return null;
    }
  }
  const server = serverUrl.trim().replace(/\/+$/, "");
  if (!/^https?:\/\//i.test(server)) return null;
  if (raw.startsWith("/") && !raw.startsWith("//")) return `${server}${raw}`;
  return `${server}/${artifact.sha256}`;
}

export function artifactFilename(
  artifact: Pick<JobArtifact, "sha256" | "mimeType">,
  service?: string | null,
  prefix?: string,
): string {
  const kind = artifactRenderKind(artifact.mimeType, service);
  const ext = artifactExtension(kind, artifact.mimeType);
  const base = (prefix?.trim() || artifact.sha256.slice(0, 12)).replace(/[^a-zA-Z0-9._-]+/g, "-");
  return `${base}.${ext}`;
}
