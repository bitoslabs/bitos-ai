import type { DensityMode, RadiusMode, ThemeMode, ToastMessage } from "$lib/types";
import { uid } from "$lib/utils";

const STORAGE_KEY = "bitos.ui";

interface PersistedUi {
  theme: ThemeMode;
  radius: RadiusMode;
  density: DensityMode;
  sidebarCollapsed: boolean;
}

function loadPersisted(): PersistedUi {
  const fallback: PersistedUi = {
    theme: "dark",
    radius: "balanced",
    density: "comfortable",
    sidebarCollapsed: false,
  };
  if (typeof localStorage === "undefined") return fallback;
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return fallback;
    const parsed = JSON.parse(raw) as Partial<PersistedUi>;
    return {
      theme:
        parsed.theme === "light" || parsed.theme === "system" || parsed.theme === "dark"
          ? parsed.theme
          : "dark",
      radius: parsed.radius === "soft" || parsed.radius === "sharp" ? parsed.radius : "balanced",
      density: parsed.density === "compact" ? "compact" : "comfortable",
      sidebarCollapsed: parsed.sidebarCollapsed === true,
    };
  } catch {
    return fallback;
  }
}

class UiStore {
  theme = $state<ThemeMode>("dark");
  radius = $state<RadiusMode>("balanced");
  density = $state<DensityMode>("comfortable");
  sidebarCollapsed = $state(false);
  mobileNavOpen = $state(false);
  commandOpen = $state(false);
  toasts = $state<ToastMessage[]>([]);

  constructor() {
    const saved = loadPersisted();
    this.theme = saved.theme;
    this.radius = saved.radius;
    this.density = saved.density;
    this.sidebarCollapsed = saved.sidebarCollapsed;
    if (typeof document !== "undefined") {
      this.apply();
      if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
        const mq = window.matchMedia("(prefers-color-scheme: dark)");
        mq.addEventListener?.("change", () => {
          if (this.theme === "system") this.apply();
        });
      }
    }
  }

  get resolvedTheme(): "dark" | "light" {
    if (this.theme === "system") {
      if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
        return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
      }
      return "dark";
    }
    return this.theme;
  }

  apply(): void {
    if (typeof document === "undefined") return;
    const root = document.documentElement;
    root.dataset.theme = this.resolvedTheme;
    root.dataset.radius = this.radius;
    root.dataset.density = this.density;
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", this.resolvedTheme === "dark" ? "#090b10" : "#f7f8fb");
  }

  persist(): void {
    if (typeof localStorage === "undefined") return;
    try {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          theme: this.theme,
          radius: this.radius,
          density: this.density,
          sidebarCollapsed: this.sidebarCollapsed,
        } satisfies PersistedUi),
      );
    } catch {
      // storage may be unavailable in private mode
    }
  }

  setTheme(theme: ThemeMode): void {
    this.theme = theme;
    this.apply();
    this.persist();
  }

  toggleTheme(): void {
    this.setTheme(this.resolvedTheme === "dark" ? "light" : "dark");
  }

  setRadius(radius: RadiusMode): void {
    this.radius = radius;
    this.apply();
    this.persist();
  }

  setDensity(density: DensityMode): void {
    this.density = density;
    this.apply();
    this.persist();
  }

  toggleSidebar(): void {
    this.sidebarCollapsed = !this.sidebarCollapsed;
    this.persist();
  }

  setMobileNav(open: boolean): void {
    this.mobileNavOpen = open;
  }

  setCommandOpen(open: boolean): void {
    this.commandOpen = open;
  }

  toast(
    title: string,
    options: { description?: string; tone?: ToastMessage["tone"]; dedupeKey?: string } = {},
  ): string {
    const tone = options.tone ?? "info";
    const dedupeKey = options.dedupeKey;
    if (dedupeKey) {
      const existing = this.toasts.find((t) => t.dedupeKey === dedupeKey);
      if (existing) {
        existing.title = title;
        existing.description = options.description;
        existing.tone = tone;
        this.toasts = [...this.toasts];
        return existing.id;
      }
    }
    const id = uid("toast");
    const message: ToastMessage = { id, title, description: options.description, tone, dedupeKey };
    this.toasts = [...this.toasts.slice(-3), message];
    if (typeof window !== "undefined") {
      window.setTimeout(() => this.dismissToast(id), 4200);
    }
    return id;
  }

  dismissToast(id: string): void {
    this.toasts = this.toasts.filter((t) => t.id !== id);
  }
}

export const ui = new UiStore();
