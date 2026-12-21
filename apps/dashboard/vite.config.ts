import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { svelte } from "@sveltejs/vite-plugin-svelte";
import tailwindcss from "@tailwindcss/vite";
import { type Plugin, defineConfig } from "vite";

const staticDir = fileURLToPath(new URL("./static", import.meta.url));

const MIME: Record<string, string> = {
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".ico": "image/x-icon",
  ".json": "application/json",
  ".txt": "text/plain",
};

function walk(dir: string): string[] {
  if (!existsSync(dir)) return [];
  const out: string[] = [];
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    if (statSync(full).isDirectory()) out.push(...walk(full));
    else out.push(full);
  }
  return out;
}

/** Serve and copy the `/static` folder alongside the default `public/` dir. */
function staticDirPlugin(): Plugin {
  const middleware = (req: any, res: any, next: () => void) => {
    const pathname = String(req.url ?? "").split("?")[0];
    if (!pathname.startsWith("/static/")) return next();
    const rel = decodeURIComponent(pathname.slice("/static/".length));
    const full = join(staticDir, rel);
    if (!full.startsWith(staticDir) || !existsSync(full) || !statSync(full).isFile()) return next();
    const ext = full.slice(full.lastIndexOf("."));
    res.setHeader("Content-Type", MIME[ext] ?? "application/octet-stream");
    res.setHeader("Cache-Control", "public, max-age=3600");
    res.end(readFileSync(full));
  };
  return {
    name: "bitos-static-dir",
    configureServer(server) {
      server.middlewares.use(middleware);
    },
    configurePreviewServer(server) {
      server.middlewares.use(middleware);
    },
    generateBundle() {
      for (const file of walk(staticDir)) {
        const name = relative(staticDir, file).split(sep).join("/");
        this.emitFile({ type: "asset", fileName: `static/${name}`, source: readFileSync(file) });
      }
    },
  };
}

export default defineConfig({
  plugins: [tailwindcss(), svelte(), staticDirPlugin()],
  resolve: {
    alias: {
      $lib: fileURLToPath(new URL("./src/lib", import.meta.url)),
      $components: fileURLToPath(new URL("./src/components", import.meta.url)),
      $services: fileURLToPath(new URL("./src/services", import.meta.url)),
      $state: fileURLToPath(new URL("./src/state", import.meta.url)),
      $features: fileURLToPath(new URL("./src/features", import.meta.url)),
    },
  },
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    proxy: {
      "/v1": { target: "http://127.0.0.1:8080", changeOrigin: true },
      "/health": { target: "http://127.0.0.1:8080", changeOrigin: true },
      "/metrics": { target: "http://127.0.0.1:8080", changeOrigin: true },
    },
  },
  build: {
    target: "es2022",
    sourcemap: false,
    chunkSizeWarningLimit: 900,
  },
});
