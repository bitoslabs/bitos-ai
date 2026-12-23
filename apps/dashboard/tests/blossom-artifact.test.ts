import ArtifactPreview from "$features/public/tasks/ArtifactPreview.svelte";
import BlossomUploadField from "$features/public/tasks/BlossomUploadField.svelte";
import ServiceParamsFields from "$features/public/tasks/ServiceParamsFields.svelte";
import {
  artifactFilename,
  artifactRenderKind,
  formatArtifactText,
  resolveArtifactFetchUrl,
} from "$lib/artifact";
import type { JobArtifact, NostrEventLike } from "$lib/types";
import { renderMarkdown } from "$lib/utils";
import {
  BlossomClient,
  BlossomError,
  BlossomHashMismatchError,
  fetchVerifiedBlob,
  normalizeBlossomServer,
  normalizeSha256Hex,
  sha256Hex,
  uploadBlobToBlossom,
  verifyBytesHash,
} from "$services/blossom";
import { parseResultEvent } from "$services/nostr-client";
import { flushSync, mount, unmount } from "svelte";
import { afterEach, describe, expect, it, vi } from "vitest";

const HELLO_SHA = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";
const HELLO_BYTES = new TextEncoder().encode("hello");
const SERVER = "https://blossom.example";

let target: HTMLDivElement | null = null;
let mounted: ReturnType<typeof mount> | null = null;

function setup(): HTMLDivElement {
  target = document.createElement("div");
  document.body.appendChild(target);
  return target;
}

afterEach(() => {
  if (mounted) {
    unmount(mounted);
    mounted = null;
  }
  target?.remove();
  target = null;
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  localStorage.clear();
});

function jsonResponse(body: unknown, init: { ok?: boolean; status?: number; type?: string } = {}) {
  const ok = init.ok ?? true;
  const status = init.status ?? (ok ? 200 : 400);
  return {
    ok,
    status,
    statusText: ok ? "OK" : "Error",
    headers: {
      get: (name: string) =>
        name.toLowerCase() === "content-type" ? (init.type ?? "application/json") : null,
    },
    async json() {
      return body;
    },
    async text() {
      return JSON.stringify(body);
    },
    async arrayBuffer() {
      return HELLO_BYTES.buffer.slice(0);
    },
  } as unknown as Response;
}

function sha256BytesResponse(bytes: Uint8Array, type = "text/plain") {
  return {
    ok: true,
    status: 200,
    statusText: "OK",
    headers: {
      get: (name: string) => (name.toLowerCase() === "content-type" ? type : null),
    },
    async arrayBuffer() {
      return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
    },
    async text() {
      return new TextDecoder().decode(bytes);
    },
  } as unknown as Response;
}

describe("Blossom client hashing and upload", () => {
  it("normalizes Blossom server URLs and SHA-256 digests", () => {
    expect(normalizeBlossomServer(" http://127.0.0.1:9095/ ")).toBe("http://127.0.0.1:9095");
    expect(normalizeBlossomServer("https://blossom.example/base/")).toBe(
      "https://blossom.example/base",
    );
    expect(normalizeBlossomServer("ftp://blossom.example")).toBeNull();
    expect(normalizeBlossomServer("http://user:pass@blossom.example")).toBeNull();
    expect(normalizeSha256Hex(`sha256:${HELLO_SHA.toUpperCase()}`)).toBe(HELLO_SHA);
    expect(normalizeSha256Hex("not-a-hash")).toBeNull();
  });

  it("computes lowercase SHA-256 with crypto.subtle", async () => {
    expect(await sha256Hex("hello")).toBe(HELLO_SHA);
    expect(await sha256Hex(HELLO_BYTES)).toBe(HELLO_SHA);
    expect(await sha256Hex(new Blob(["hello"], { type: "text/plain" }))).toBe(HELLO_SHA);
  });

  it("uploads via PUT /upload and verifies the returned server hash", async () => {
    const fetchFn = vi.fn(async () =>
      jsonResponse({
        url: `/${HELLO_SHA}`,
        sha256: HELLO_SHA,
        size: 5,
        uploaded: 1_700_000_000,
        type: "text/plain",
      }),
    );
    const result = await uploadBlobToBlossom({
      blob: new Blob(["hello"], { type: "text/plain" }),
      serverUrl: `${SERVER}/`,
      fetchFn: fetchFn as unknown as typeof fetch,
    });
    expect(result).toEqual({
      sha256: HELLO_SHA,
      url: `${SERVER}/${HELLO_SHA}`,
      relativeUrl: `/${HELLO_SHA}`,
      mimeType: "text/plain",
      mime: "text/plain",
      size: 5,
      uploaded: 1_700_000_000,
      serverUrl: SERVER,
    });
    expect(fetchFn).toHaveBeenCalledTimes(1);
    const [url, init] = fetchFn.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe(`${SERVER}/upload`);
    expect(init.method).toBe("PUT");
    expect((init.headers as Record<string, string>)["X-SHA-256"]).toBe(HELLO_SHA);
    expect((init.headers as Record<string, string>)["Content-Type"]).toBe("text/plain");
  });

  it("fails closed when the server returns a mismatched hash", async () => {
    const fetchFn = vi.fn(async () =>
      jsonResponse({
        url: `/${"b".repeat(64)}`,
        sha256: "b".repeat(64),
        size: 5,
        uploaded: 1,
        type: "text/plain",
      }),
    );
    await expect(
      uploadBlobToBlossom({
        blob: new Blob(["hello"], { type: "text/plain" }),
        serverUrl: SERVER,
        fetchFn: fetchFn as unknown as typeof fetch,
      }),
    ).rejects.toBeInstanceOf(BlossomHashMismatchError);
  });

  it("rejects HTTP upload failures and invalid responses", async () => {
    const failing = vi.fn(async () =>
      jsonResponse({ message: "quota full" }, { ok: false, status: 413 }),
    );
    await expect(
      uploadBlobToBlossom({
        blob: new Blob(["hello"]),
        serverUrl: SERVER,
        fetchFn: failing as unknown as typeof fetch,
      }),
    ).rejects.toMatchObject({ code: "upload-failed", status: 413 });

    const invalid = vi.fn(async () => jsonResponse({}, { type: "text/plain" }));
    await expect(
      uploadBlobToBlossom({
        blob: new Blob(["hello"]),
        serverUrl: SERVER,
        fetchFn: invalid as unknown as typeof fetch,
      }),
    ).rejects.toBeInstanceOf(BlossomHashMismatchError);
  });

  it("fetches verified blobs and rejects corrupted downloads", async () => {
    const goodFetch = vi.fn(async () => sha256BytesResponse(HELLO_BYTES));
    const verified = await fetchVerifiedBlob({
      sha256: HELLO_SHA,
      serverUrl: SERVER,
      fetchFn: goodFetch as unknown as typeof fetch,
    });
    expect(verified.sha256).toBe(HELLO_SHA);
    expect(new TextDecoder().decode(verified.bytes)).toBe("hello");
    expect(goodFetch).toHaveBeenCalledWith(`${SERVER}/${HELLO_SHA}`, expect.any(Object));

    const badBytes = new TextEncoder().encode("tampered");
    const badFetch = vi.fn(async () => sha256BytesResponse(badBytes));
    await expect(
      fetchVerifiedBlob({
        sha256: HELLO_SHA,
        serverUrl: SERVER,
        fetchFn: badFetch as unknown as typeof fetch,
      }),
    ).rejects.toBeInstanceOf(BlossomHashMismatchError);

    const missing = vi.fn(async () => jsonResponse({}, { ok: false, status: 404 }));
    await expect(
      fetchVerifiedBlob({
        sha256: HELLO_SHA,
        serverUrl: SERVER,
        fetchFn: missing as unknown as typeof fetch,
      }),
    ).rejects.toMatchObject({ code: "fetch-failed", status: 404 });
  });

  it("supports BlossomClient injection and pure verifyBytesHash", async () => {
    const fetchFn = vi.fn(async () => sha256BytesResponse(HELLO_BYTES));
    const client = new BlossomClient(SERVER, { fetchFn: fetchFn as unknown as typeof fetch });
    const blob = await client.fetchVerified(HELLO_SHA);
    expect(blob.mimeType).toBe("text/plain");
    const check = await verifyBytesHash(HELLO_BYTES, HELLO_SHA);
    expect(check).toEqual({ ok: true, sha256: HELLO_SHA, expected: HELLO_SHA });
    const mismatch = await verifyBytesHash(new TextEncoder().encode("no"), HELLO_SHA);
    expect(mismatch.ok).toBe(false);
    await expect(
      uploadBlobToBlossom({
        blob: new Blob(["hello"]),
        serverUrl: "ftp://bad.example",
        fetchFn: fetchFn as unknown as typeof fetch,
      }),
    ).rejects.toBeInstanceOf(BlossomError);
  });
});

function resultEvent(tags: string[][], content = "artifact summary"): NostrEventLike {
  const hasCorrelation = tags.some((tag) => tag[0] === "e");
  return {
    id: "e".repeat(64),
    pubkey: "b".repeat(64),
    created_at: 1_700_000_000,
    kind: 6000,
    tags: [...(hasCorrelation ? [] : [["e", "job-1"]]), ["service", "ocr"], ...tags],
    content,
    sig: "c".repeat(128),
  };
}

describe("kind:6000 artifact parsing", () => {
  it("parses x, m and optional Blossom URL tags", () => {
    const parsed = parseResultEvent(
      resultEvent([
        ["x", HELLO_SHA.toUpperCase()],
        ["m", "application/json"],
        ["url", `${SERVER}/${HELLO_SHA}`],
      ]),
    );
    expect(parsed?.artifact).toEqual({
      sha256: HELLO_SHA,
      mimeType: "application/json",
      url: `${SERVER}/${HELLO_SHA}`,
    });
    expect(parsed?.outputSha256).toBe(HELLO_SHA);
    expect(parsed?.mimeType).toBe("application/json");
  });

  it("parses content-provided mime/url and rejects unsafe URLs or invalid hashes", () => {
    const parsed = parseResultEvent(
      resultEvent(
        [],
        JSON.stringify({
          sha256: HELLO_SHA,
          mime_type: "image/png",
          url: "https://blossom.example/blob",
        }),
      ),
    );
    expect(parsed?.artifact).toEqual({
      sha256: HELLO_SHA,
      mimeType: "image/png",
      url: "https://blossom.example/blob",
    });

    const unsafe = parseResultEvent(
      resultEvent([
        ["x", HELLO_SHA],
        ["m", "text/html"],
        ["url", "javascript:alert(1)"],
      ]),
    );
    expect(unsafe?.artifact?.url).toBeNull();

    const invalidHash = parseResultEvent(
      resultEvent([
        ["x", "not-a-sha"],
        ["m", "text/plain"],
      ]),
    );
    expect(invalidHash?.artifact).toBeNull();
  });
});

describe("JobsStore result artifact propagation", () => {
  it("stores parsed artifact references on the job", async () => {
    (window as unknown as Record<string, unknown>).nostr = {
      getPublicKey: vi.fn(async () => "b".repeat(64)),
      signEvent: vi.fn(async (template: Record<string, unknown>) => ({
        ...template,
        id: "f".repeat(64),
        pubkey: "b".repeat(64),
        sig: "c".repeat(128),
      })),
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new Error("offline");
      }),
    );
    vi.resetModules();
    const { auth } = await import("$state/auth.svelte");
    const { jobs } = await import("$state/jobs.svelte");
    await auth.connectNip07();
    const subscriber: { handler: ((event: NostrEventLike) => void) | null } = {
      handler: null,
    };
    const fakeClient = {
      publish: vi.fn(async () => {}),
      subscribe: vi.fn(
        (_filters: unknown, options: { onEvent: (event: NostrEventLike) => void }) => {
          subscriber.handler = options.onEvent;
          return () => {};
        },
      ),
      close: vi.fn(),
    };
    jobs.subscribeNostr(fakeClient as never, ["wss://relay.example"]);
    const job = await jobs.submitJob({
      service: "ocr",
      prompt: "",
      bidSats: 0,
      split: false,
      inputSha256: HELLO_SHA,
    });
    expect(subscriber.handler).not.toBeNull();
    subscriber.handler?.(
      resultEvent(
        [
          ["e", job.nostrEventId ?? job.id],
          ["x", HELLO_SHA],
          ["m", "application/json"],
          ["url", `${SERVER}/${HELLO_SHA}`],
        ],
        '{"text":"recognized"}',
      ),
    );
    const updated = jobs.jobs.find((item) => item.id === job.id);
    expect(updated).toMatchObject({
      artifact: {
        sha256: HELLO_SHA,
        mimeType: "application/json",
        url: `${SERVER}/${HELLO_SHA}`,
      },
      outputSha256: HELLO_SHA,
      outputMime: "application/json",
    });
  });
});

describe("artifact preview helpers", () => {
  it("chooses render kinds, sanitizes text and resolves URLs", () => {
    expect(artifactRenderKind("text/markdown")).toBe("markdown");
    expect(artifactRenderKind("application/json")).toBe("json");
    expect(artifactRenderKind("application/x-subrip")).toBe("srt");
    expect(artifactRenderKind("image/png")).toBe("image");
    expect(artifactRenderKind("image/webp")).toBe("image");
    expect(artifactRenderKind("image/svg+xml")).toBe("text");
    expect(artifactRenderKind("text/plain", "transcribe")).toBe("srt");
    expect(formatArtifactText('{"b":1,"a":2}', "json")).toBe('{\n  "b": 1,\n  "a": 2\n}');
    expect(resolveArtifactFetchUrl({ sha256: HELLO_SHA, url: null }, `${SERVER}/`)).toBe(
      `${SERVER}/${HELLO_SHA}`,
    );
    expect(resolveArtifactFetchUrl({ sha256: HELLO_SHA, url: "/blob" }, SERVER)).toBe(
      `${SERVER}/blob`,
    );
    expect(
      resolveArtifactFetchUrl(
        { sha256: HELLO_SHA, url: `https://cdn.example/${HELLO_SHA}` },
        SERVER,
      ),
    ).toBe(`https://cdn.example/${HELLO_SHA}`);
    expect(
      artifactFilename({ sha256: HELLO_SHA, mimeType: "image/webp" }, "image-gen", "job-1"),
    ).toBe("job-1.webp");
  });

  it("escapes untrusted markdown artifact content", () => {
    const html = renderMarkdown('<script>alert(1)</script>\n<img src=x onerror="alert(2)">');
    expect(html).not.toMatch(/<script/i);
    expect(html).not.toMatch(/<img/i);
    expect(html).toContain("&lt;script&gt;");
  });
});

describe("ArtifactPreview verified rendering and fail-closed behavior", () => {
  it("blocks preview and download on hash mismatch with a visible warning", async () => {
    const host = setup();
    const artifact: JobArtifact = {
      sha256: HELLO_SHA,
      mimeType: "text/markdown",
      url: null,
    };
    const fetchFn = vi.fn(async () => sha256BytesResponse(new TextEncoder().encode("tampered")));
    mounted = mount(ArtifactPreview, {
      target: host,
      props: {
        artifact,
        service: "scrape",
        serverUrl: SERVER,
        fetchFn: fetchFn as unknown as typeof fetch,
      },
    });
    await vi.waitFor(() => {
      expect(host.textContent).toContain("Artifact integrity check failed");
    });
    expect(host.querySelector('[role="alert"]')).not.toBeNull();
    expect(host.textContent).toContain("preview and download blocked");
    expect(host.querySelector("a[download]")).toBeNull();
    expect(host.querySelector("button")).not.toBeNull();
    // Tampered content must never be rendered.
    expect(host.textContent).not.toContain("tampered");
  });

  it("renders verified markdown safely without executing injected HTML", async () => {
    const host = setup();
    const payload = new TextEncoder().encode(
      '# Title\n<script>window.__xss=1</script><img src=x onerror="alert(1)">',
    );
    const expectedSha = await sha256Hex(payload);
    const fetchFn = vi.fn(async () => sha256BytesResponse(payload, "text/markdown"));
    mounted = mount(ArtifactPreview, {
      target: host,
      props: {
        artifact: { sha256: expectedSha, mimeType: "text/markdown", url: null },
        service: "scrape",
        serverUrl: SERVER,
        fetchFn: fetchFn as unknown as typeof fetch,
      },
    });
    await vi.waitFor(() => {
      expect(host.textContent).toContain("SHA-256 verified");
    });
    flushSync();
    expect(host.querySelector("script")).toBeNull();
    expect(host.querySelector("img")).toBeNull();
    expect(host.textContent).toContain("Title");
    expect(host.textContent).toContain("<script>");
    expect(host.textContent).toContain("Download artifact");
    expect((window as unknown as { __xss?: number }).__xss).toBeUndefined();
  });

  it("renders verified JSON as escaped code and shows verified source warning state", async () => {
    const host = setup();
    const payload = new TextEncoder().encode('{"text":"<script>alert(1)</script>"}');
    const expectedSha = await sha256Hex(payload);
    const fetchFn = vi.fn(async () => sha256BytesResponse(payload, "application/json"));
    mounted = mount(ArtifactPreview, {
      target: host,
      props: {
        artifact: { sha256: expectedSha, mimeType: "application/json", url: null },
        service: "ocr",
        serverUrl: SERVER,
        fetchFn: fetchFn as unknown as typeof fetch,
      },
    });
    await vi.waitFor(() => {
      expect(host.textContent).toContain("SHA-256 verified");
    });
    flushSync();
    expect(host.querySelector("script")).toBeNull();
    expect(host.querySelector("pre")).not.toBeNull();
    expect(host.textContent).toContain("<script>alert(1)</script>");
  });

  it("renders verified PNG/WebP artifacts only as image previews", async () => {
    const host = setup();
    const png = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3, 4]);
    const expectedSha = await sha256Hex(png);
    const fetchFn = vi.fn(async () => sha256BytesResponse(png, "image/png"));
    mounted = mount(ArtifactPreview, {
      target: host,
      props: {
        artifact: { sha256: expectedSha, mimeType: "image/png", url: null },
        service: "image-gen",
        serverUrl: SERVER,
        fetchFn: fetchFn as unknown as typeof fetch,
      },
    });
    await vi.waitFor(() => {
      expect(host.textContent).toContain("SHA-256 verified");
    });
    flushSync();
    const img = host.querySelector("img");
    expect(img).not.toBeNull();
    const src = img?.getAttribute("src") ?? "";
    expect(src.startsWith("blob:") || src.startsWith("data:image/png;base64,")).toBe(true);
    expect(host.textContent).toContain("Download artifact");
  });

  it("does not render image/svg+xml artifacts as images", async () => {
    const host = setup();
    const svg = new TextEncoder().encode("<svg onload=alert(1)></svg>");
    const expectedSha = await sha256Hex(svg);
    const fetchFn = vi.fn(async () => sha256BytesResponse(svg, "image/svg+xml"));
    mounted = mount(ArtifactPreview, {
      target: host,
      props: {
        artifact: { sha256: expectedSha, mimeType: "image/svg+xml", url: null },
        service: "scrape",
        serverUrl: SERVER,
        fetchFn: fetchFn as unknown as typeof fetch,
      },
    });
    await vi.waitFor(() => {
      expect(host.textContent).toContain("SHA-256 verified");
    });
    flushSync();
    expect(host.querySelector("img")).toBeNull();
    expect(host.querySelector("pre")).not.toBeNull();
    expect(host.textContent).toContain("<svg onload=alert(1)></svg>");
  });
});

describe("Service-specific composer controls", () => {
  it("shows file upload only for blob-input services and keeps manual hash", async () => {
    const host = setup();
    mounted = mount(BlossomUploadField, {
      target: host,
      props: { service: "ocr", hash: "", serverUrl: SERVER },
    });
    flushSync();
    expect(host.querySelector('input[type="file"]')).not.toBeNull();
    expect(host.querySelector('input[aria-label="Blossom input SHA-256"]')).not.toBeNull();
    unmount(mounted);
    mounted = mount(BlossomUploadField, {
      target: host,
      props: { service: "llm-inference", hash: "", serverUrl: SERVER },
    });
    flushSync();
    expect(host.querySelector('input[type="file"]')).toBeNull();
    expect(host.querySelector('input[aria-label="Blossom input SHA-256"]')).not.toBeNull();
  });

  it("renders typed parameter controls for all six services", async () => {
    for (const service of [
      "ocr",
      "transcribe",
      "scrape",
      "file-transform",
      "embedding",
      "image-gen",
    ]) {
      const host = setup();
      mounted = mount(ServiceParamsFields, {
        target: host,
        props: { service, value: {} },
      });
      flushSync();
      expect(host.querySelectorAll("input, select, textarea").length).toBeGreaterThan(0);
      unmount(mounted);
      mounted = null;
      target?.remove();
      target = null;
    }
  });
});
