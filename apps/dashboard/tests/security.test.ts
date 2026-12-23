import { readFileSync, readdirSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { escapeHtml, renderMarkdown } from "$lib/utils";
import { describe, expect, it, vi } from "vitest";

const ROOT_DIR = process.cwd();
const SRC_DIR = join(ROOT_DIR, "src");
const PUBLIC_DIR = join(ROOT_DIR, "public");

function walk(dir: string): string[] {
  const files: string[] = [];
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    if (statSync(full).isDirectory()) files.push(...walk(full));
    else files.push(full);
  }
  return files;
}

function readSourceTree(subdirs: string[]): Array<{ path: string; content: string }> {
  const files: Array<{ path: string; content: string }> = [];
  for (const subdir of subdirs) {
    for (const file of walk(join(SRC_DIR, subdir))) {
      if (!/\.(ts|svelte)$/.test(file)) continue;
      files.push({ path: relative(SRC_DIR, file), content: readFileSync(file, "utf8") });
    }
  }
  return files;
}

const servicesAndState = readSourceTree(["services", "state"]);

describe("XSS payload escaping", () => {
  it("escapes script, img/onerror and attribute injection in renderMarkdown", () => {
    const payloads = [
      '<script>alert("xss")</script>',
      "<img src=x onerror=alert(1)>",
      "<svg/onload=alert(1)>",
      '"><iframe src="javascript:alert(1)"></iframe>',
      "- <script>alert(1)</script>",
    ];
    for (const payload of payloads) {
      const html = renderMarkdown(payload);
      expect(html).not.toMatch(/<script/i);
      expect(html).not.toMatch(/<img/i);
      expect(html).not.toMatch(/<svg/i);
      expect(html).not.toMatch(/<iframe/i);
      expect(html).not.toMatch(/<[a-z][^>]*\son\w+\s*=/i);
    }
  });

  it("refuses javascript: links but keeps safe https links", () => {
    const dangerous = renderMarkdown(
      "[a](javascript:alert(1)) [b](JAVASCRIPT:alert(2)) [c](data:text/html,x)",
    );
    expect(dangerous).not.toMatch(/<a\b/i);
    expect(dangerous).not.toMatch(/href\s*=\s*["']javascript:/i);
    const safe = renderMarkdown("[docs](https://bitos.example/docs)");
    expect(safe).toContain('href="https://bitos.example/docs"');
    expect(safe).toContain('rel="noopener noreferrer"');
  });

  it("escapes HTML entities for chat/event text", () => {
    expect(escapeHtml(`<img src=x onerror="alert('x')">`)).toBe(
      "&lt;img src=x onerror=&quot;alert(&#39;x&#39;)&quot;&gt;",
    );
    expect(renderMarkdown(`<script>alert('x')</script>`)).toContain(
      "&lt;script&gt;alert(&#39;x&#39;)&lt;/script&gt;",
    );
  });
});

describe("localStorage secret redaction", () => {
  it("contains zero secret fields after auth/ui/relay store operations", async () => {
    localStorage.clear();
    sessionStorage.clear();
    vi.resetModules();
    const [{ auth }, { ui }, { relays }] = await Promise.all([
      import("$state/auth.svelte"),
      import("$state/ui.svelte"),
      import("$state/relays.svelte"),
    ]);

    const secretApiKey = "bitos_api_KEY_should_never_persist_123";
    const secretNwc =
      "nostr+walletconnect://pubkey?secret=should_never_persist&relay=wss://relay.example";
    const secretNsec = `nsec1${"q".repeat(58)}`;

    auth.connectWatch(`npub1${"q".repeat(58)}`);
    auth.saveEndpoint({
      id: "remote",
      label: "Remote Node",
      baseUrl: "https://node.example",
      apiKey: secretApiKey,
      scope: "owner",
    });
    auth.setApiKey("remote", secretApiKey);
    auth.persistEndpoints();
    ui.setTheme("light");
    ui.setRadius("sharp");
    relays.configs = [{ url: "wss://relay.example", enabled: true, read: true, write: true }];
    relays.persist();

    const keys: string[] = [];
    const values: string[] = [];
    for (let i = 0; i < localStorage.length; i += 1) {
      const key = localStorage.key(i) ?? "";
      keys.push(key);
      values.push(localStorage.getItem(key) ?? "");
    }
    keys.sort();
    expect(keys).toEqual([
      "bitos.activeEndpointId",
      "bitos.endpoints",
      "bitos.identity",
      "bitos.relays",
      "bitos.ui",
    ]);

    const allLocal = `${keys.join("\n")}\n${values.join("\n")}`;
    expect(allLocal).not.toContain(secretApiKey);
    expect(allLocal).not.toContain(secretNwc);
    expect(allLocal).not.toContain(secretNsec);
    expect(allLocal).not.toMatch(/nsec1/i);
    expect(allLocal).not.toMatch(/nostr\+walletconnect/i);
    expect(allLocal).not.toMatch(/apiKey|api_key|Authorization|Bearer|walletconnect|nwc/i);

    const endpoints = JSON.parse(localStorage.getItem("bitos.endpoints") ?? "[]") as Array<
      Record<string, unknown>
    >;
    for (const endpoint of endpoints) {
      expect(endpoint).not.toHaveProperty("apiKey");
      expect(Object.keys(endpoint).sort()).toEqual(["baseUrl", "id", "label", "scope"]);
    }

    const sessionKeys: string[] = [];
    for (let i = 0; i < sessionStorage.length; i += 1) {
      const key = sessionStorage.key(i) ?? "";
      sessionKeys.push(key);
      const value = sessionStorage.getItem(key) ?? "";
      expect(value).not.toContain(secretNwc);
      expect(value).not.toContain(secretNsec);
      expect(value).not.toMatch(/nsec1|nostr\+walletconnect/i);
    }
    // API keys are session-scoped by design, never localStorage.
    expect(sessionKeys).toEqual(["bitos.session.apiKeys"]);
    expect(sessionStorage.getItem("bitos.session.apiKeys")).toContain(secretApiKey);
  });
});

describe("source-level secret and CSP hygiene", () => {
  it("never logs secrets from services or state stores via console.*", () => {
    const offenders: string[] = [];
    for (const { path, content } of servicesAndState) {
      if (/\bconsole\.(log|debug|info|warn|error)\s*\(/.test(content)) offenders.push(path);
    }
    expect(offenders).toEqual([]);
  });

  it("never writes apiKey/nsec/nwc/secret values to localStorage", () => {
    const forbidden = /(apiKey|api_key|nsec|nwc|secret|walletconnect|authorization|bearer)/i;
    for (const { path, content } of servicesAndState) {
      const re = /localStorage\.setItem\s*\(/g;
      let match: RegExpExecArray | null = re.exec(content);
      while (match) {
        const statement = content.slice(
          match.index,
          content.indexOf(";", match.index) + 1 || match.index + 240,
        );
        expect(
          forbidden.test(statement),
          `${path}: localStorage.setItem statement contains a secret-like field: ${statement}`,
        ).toBe(false);
        match = re.exec(content);
      }
    }
  });

  it("does not persist nsec/NWC secrets to sessionStorage either", () => {
    const forbidden = /(nsec|nwc|walletconnect|secret)/i;
    for (const { path, content } of servicesAndState) {
      const re = /sessionStorage\.setItem\s*\(/g;
      let match: RegExpExecArray | null = re.exec(content);
      while (match) {
        const statement = content.slice(
          match.index,
          content.indexOf(";", match.index) + 1 || match.index + 240,
        );
        expect(
          forbidden.test(statement),
          `${path}: sessionStorage.setItem statement contains a nsec/NWC secret: ${statement}`,
        ).toBe(false);
        match = re.exec(content);
      }
    }
  });

  it("does not use eval/new Function or document.cookie in data layer code", () => {
    const offenders: string[] = [];
    for (const { path, content } of servicesAndState) {
      if (
        /\beval\s*\(/.test(content) ||
        /new\s+Function\s*\(/.test(content) ||
        /document\.cookie/.test(content)
      ) {
        offenders.push(path);
      }
    }
    expect(offenders).toEqual([]);
    const utils = readFileSync(join(SRC_DIR, "lib", "utils.ts"), "utf8");
    expect(utils).not.toMatch(/\beval\s*\(/);
    expect(utils).not.toMatch(/new\s+Function\s*\(/);
    expect(utils).not.toMatch(/document\.cookie/);
  });

  it("only renders markdown through the sanitizing renderer", () => {
    const markdownComponent = readFileSync(join(SRC_DIR, "components", "Markdown.svelte"), "utf8");
    expect(markdownComponent).toContain("renderMarkdown(source)");
    expect(markdownComponent).toContain("{@html html}");
    const utils = readFileSync(join(SRC_DIR, "lib", "utils.ts"), "utf8");
    expect(utils).toContain("export function escapeHtml");
    expect(utils).toContain("const escaped = escapeHtml(source)");
  });

  it("ships a strict CSP in public/_headers", () => {
    const headers = readFileSync(join(PUBLIC_DIR, "_headers"), "utf8");
    const required = [
      "default-src 'self'",
      "script-src 'self'",
      "style-src 'self' 'unsafe-inline'",
      "img-src 'self' data: blob:",
      "connect-src 'self' ws: wss: http://127.0.0.1:* http://localhost:*",
      "font-src 'self' data:",
      "object-src 'none'",
      "base-uri 'self'",
      "frame-ancestors 'none'",
    ];
    for (const directive of required) expect(headers).toContain(directive);
    expect(headers).not.toContain("script-src 'self' 'unsafe-inline'");
    expect(headers).not.toContain("unsafe-eval");
    expect(headers).toContain("X-Content-Type-Options: nosniff");
    expect(headers).toContain("Referrer-Policy:");
  });
});
