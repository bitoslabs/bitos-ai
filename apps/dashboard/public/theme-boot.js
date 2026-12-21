// Applies persisted theme/radius/density before first paint.
// External file (served from 'self') so the strict CSP never needs inline script allowances.
(function () {
  try {
    var raw = localStorage.getItem("bitos.ui");
    var parsed = raw ? JSON.parse(raw) : {};
    var theme = parsed.theme || "dark";
    if (theme === "system") {
      theme = window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    }
    var root = document.documentElement;
    root.dataset.theme = theme;
    root.dataset.accent = parsed.accent || "violet";
    root.dataset.width = parsed.width || "standard";
    root.dataset.motion = parsed.motion || "full";
    root.dataset.radius = parsed.radius || "balanced";
    root.dataset.density = parsed.density || "comfortable";
  } catch (_) {}
})();
