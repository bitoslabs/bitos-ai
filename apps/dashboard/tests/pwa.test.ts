import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const PUBLIC_DIR = join(ROOT, "public");

function pngDimensions(path: string): { width: number; height: number; signature: string } {
  const bytes = readFileSync(path);
  return {
    signature: bytes.subarray(0, 8).toString("hex"),
    width: bytes.readUInt32BE(16),
    height: bytes.readUInt32BE(20),
  };
}

describe("PWA manifest and icons", () => {
  const manifestPath = join(PUBLIC_DIR, "manifest.webmanifest");
  const manifest = JSON.parse(readFileSync(manifestPath, "utf8")) as {
    name: string;
    short_name: string;
    display: string;
    background_color: string;
    theme_color: string;
    start_url: string;
    icons: Array<{ src: string; sizes: string; type: string; purpose?: string }>;
  };

  it("declares installable standalone metadata", () => {
    expect(manifest.name).toBe("BitOS Intelligence Dashboard");
    expect(manifest.short_name).toBe("BitOS");
    expect(manifest.display).toBe("standalone");
    expect(manifest.background_color).toBe("#090b10");
    expect(manifest.theme_color).toBe("#090b10");
    expect(manifest.start_url).toBe("/");
    expect(manifest.icons.length).toBeGreaterThanOrEqual(2);
  });

  it("references existing valid PNG icons with matching dimensions", () => {
    const pngSignature = "89504e470d0a1a0a";
    for (const icon of manifest.icons) {
      expect(icon.type).toBe("image/png");
      expect(icon.src.startsWith("/")).toBe(true);
      const file = join(PUBLIC_DIR, icon.src.replace(/^\//, ""));
      expect(existsSync(file), icon.src).toBe(true);
      const dims = pngDimensions(file);
      expect(dims.signature).toBe(pngSignature);
      const [width, height] = icon.sizes.split("x").map(Number);
      expect(dims.width).toBe(width);
      expect(dims.height).toBe(height);
      expect(width).toBeGreaterThanOrEqual(192);
    }
    expect(manifest.icons.some((i) => i.sizes === "192x192")).toBe(true);
    expect(manifest.icons.some((i) => i.sizes === "512x512")).toBe(true);
    expect(manifest.icons.some((i) => i.purpose === "maskable")).toBe(true);
  });

  it("links the manifest, theme-color and icons from index.html", () => {
    const html = readFileSync(join(ROOT, "index.html"), "utf8");
    expect(html).toContain('rel="manifest" href="/manifest.webmanifest"');
    expect(html).toContain('name="theme-color" content="#090b10"');
    expect(html).toContain('href="/static/bitos-icon.svg"');
    expect(html).toContain('href="/static/icons/bitos-icon-180.png"');
    expect(html).toContain('name="description"');
  });
});

describe("offline service worker safety", () => {
  const sw = readFileSync(join(PUBLIC_DIR, "sw.js"), "utf8");

  it("uses a versioned cache and cleans old caches on activate", () => {
    expect(sw).toMatch(/const CACHE_VERSION = "bitos-dashboard-v\d+"/);
    expect(sw).toMatch(/caches\s*\.keys\(\)/);
    expect(sw).toContain("caches.delete");
    expect(sw).toContain("self.skipWaiting()");
    expect(sw).toContain("self.clients.claim()");
  });

  it("never caches API, health, metrics or authenticated requests", () => {
    for (const prefix of ["/v1/", "/health", "/metrics"]) {
      expect(sw).toContain(`"${prefix}"`);
    }
    expect(sw).toMatch(/headers\.has\(["']authorization["']\)/i);
    expect(sw).toContain("isSensitiveRequest(request, url)");
    expect(sw).toContain('request.method !== "GET"');
    expect(sw).toContain('request.mode === "navigate"');
    expect(sw).toContain('caches.match("/index.html")');
    expect(sw).not.toMatch(/cache\.addAll\([^)]*\/v1\//);
    expect(sw).not.toMatch(/cache\.addAll\([^)]*\/health/);
  });
});
