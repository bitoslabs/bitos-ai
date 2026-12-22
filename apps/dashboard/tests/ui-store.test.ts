import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

async function freshUi() {
  vi.resetModules();
  const mod = await import("$state/ui.svelte");
  return mod.ui;
}

beforeEach(() => {
  localStorage.clear();
  document.head.innerHTML = "";
  document.documentElement.removeAttribute("data-theme");
  document.documentElement.removeAttribute("data-radius");
  document.documentElement.removeAttribute("data-density");
});

afterEach(() => {
  vi.useRealTimers();
});

describe("UiStore appearance persistence", () => {
  it("defaults to dark/balanced/comfortable and applies dataset attributes", async () => {
    const ui = await freshUi();
    expect(ui.theme).toBe("dark");
    expect(ui.radius).toBe("balanced");
    expect(ui.density).toBe("comfortable");
    expect(ui.sidebarCollapsed).toBe(false);
    expect(ui.resolvedTheme).toBe("dark");
    expect(document.documentElement.dataset.theme).toBe("dark");
    expect(document.documentElement.dataset.radius).toBe("balanced");
    expect(document.documentElement.dataset.density).toBe("comfortable");
  });

  it("persists theme, radius, density and sidebar state to localStorage", async () => {
    const meta = document.createElement("meta");
    meta.setAttribute("name", "theme-color");
    meta.setAttribute("content", "#090b10");
    document.head.appendChild(meta);

    const ui = await freshUi();
    ui.setTheme("light");
    expect(ui.theme).toBe("light");
    expect(ui.resolvedTheme).toBe("light");
    expect(document.documentElement.dataset.theme).toBe("light");
    expect(meta.getAttribute("content")).toBe("#f7f8fb");

    const stored = JSON.parse(localStorage.getItem("bitos.ui") ?? "{}") as Record<string, unknown>;
    expect(stored).toMatchObject({
      theme: "light",
      radius: "balanced",
      density: "comfortable",
      sidebarCollapsed: false,
    });

    ui.setRadius("sharp");
    ui.setDensity("compact");
    ui.toggleSidebar();
    expect(ui.radius).toBe("sharp");
    expect(ui.density).toBe("compact");
    expect(ui.sidebarCollapsed).toBe(true);
    expect(document.documentElement.dataset.radius).toBe("sharp");
    expect(document.documentElement.dataset.density).toBe("compact");
    const stored2 = JSON.parse(localStorage.getItem("bitos.ui") ?? "{}") as Record<string, unknown>;
    expect(stored2).toMatchObject({ radius: "sharp", density: "compact", sidebarCollapsed: true });
  });

  it("toggles theme and restores persisted preferences on reload", async () => {
    const ui = await freshUi();
    ui.toggleTheme();
    expect(ui.theme).toBe("light");
    expect(document.documentElement.dataset.theme).toBe("light");
    ui.toggleTheme();
    expect(ui.theme).toBe("dark");

    ui.setTheme("light");
    ui.setRadius("soft");
    ui.setDensity("compact");
    const reloaded = await freshUi();
    expect(reloaded.theme).toBe("light");
    expect(reloaded.radius).toBe("soft");
    expect(reloaded.density).toBe("compact");
    expect(document.documentElement.dataset.theme).toBe("light");
  });

  it("resolves system theme using prefers-color-scheme", async () => {
    const original = window.matchMedia;
    const matchMedia = vi.fn(() => ({
      matches: true,
      media: "(prefers-color-scheme: dark)",
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }));
    Object.defineProperty(window, "matchMedia", {
      value: matchMedia,
      configurable: true,
      writable: true,
    });
    try {
      const ui = await freshUi();
      ui.setTheme("system");
      expect(ui.theme).toBe("system");
      expect(ui.resolvedTheme).toBe("dark");
      expect(document.documentElement.dataset.theme).toBe("dark");

      matchMedia.mockReturnValue({
        matches: false,
        media: "(prefers-color-scheme: dark)",
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      } as never);
      expect(ui.resolvedTheme).toBe("light");
      ui.apply();
      expect(document.documentElement.dataset.theme).toBe("light");
    } finally {
      Object.defineProperty(window, "matchMedia", {
        value: original,
        configurable: true,
        writable: true,
      });
    }
  });

  it("falls back to defaults for corrupt persisted state", async () => {
    localStorage.setItem("bitos.ui", "{not-json");
    const ui = await freshUi();
    expect(ui.theme).toBe("dark");
    expect(ui.radius).toBe("balanced");
    expect(ui.density).toBe("comfortable");
  });
});

describe("UiStore navigation and toasts", () => {
  it("tracks mobile nav and command palette flags", async () => {
    const ui = await freshUi();
    ui.setMobileNav(true);
    expect(ui.mobileNavOpen).toBe(true);
    ui.setMobileNav(false);
    expect(ui.mobileNavOpen).toBe(false);
    ui.setCommandOpen(true);
    expect(ui.commandOpen).toBe(true);
    ui.setCommandOpen(false);
    expect(ui.commandOpen).toBe(false);
  });

  it("queues toasts, dedupes by key and keeps the latest four", async () => {
    vi.useFakeTimers();
    const ui = await freshUi();
    const id1 = ui.toast("One", { tone: "info", dedupeKey: "same" });
    const id2 = ui.toast("Two", { tone: "success" });
    expect(ui.toasts).toHaveLength(2);
    expect(id1).not.toBe(id2);

    const id1Again = ui.toast("One updated", {
      tone: "warning",
      dedupeKey: "same",
      description: "desc",
    });
    expect(id1Again).toBe(id1);
    expect(ui.toasts).toHaveLength(2);
    expect(ui.toasts.find((t) => t.id === id1)).toMatchObject({
      title: "One updated",
      tone: "warning",
      description: "desc",
    });

    ui.toast("Three");
    ui.toast("Four");
    ui.toast("Five");
    // The toast queue keeps only the latest four entries.
    expect(ui.toasts).toHaveLength(4);
    expect(ui.toasts.some((t) => t.title === "One updated")).toBe(false);
    expect(ui.toasts.some((t) => t.title === "Two")).toBe(true);
    expect(ui.toasts.some((t) => t.title === "Four")).toBe(true);
    expect(ui.toasts.some((t) => t.title === "Five")).toBe(true);

    ui.dismissToast(id2);
    expect(ui.toasts.some((t) => t.id === id2)).toBe(false);
  });

  it("auto-dismisses toasts after 4.2 seconds", async () => {
    vi.useFakeTimers();
    const ui = await freshUi();
    ui.toast("Temporary");
    expect(ui.toasts).toHaveLength(1);
    await vi.advanceTimersByTimeAsync(4199);
    expect(ui.toasts).toHaveLength(1);
    await vi.advanceTimersByTimeAsync(2);
    expect(ui.toasts).toHaveLength(0);
  });
});
