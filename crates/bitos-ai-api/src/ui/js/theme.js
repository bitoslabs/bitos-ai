(function (App) {
  "use strict";

  function initialTheme(savedTheme) {
    if (savedTheme === "light" || savedTheme === "dark") return savedTheme;
    const prefersLight =
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-color-scheme: light)").matches;
    return prefersLight ? "light" : "dark";
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
  }

  function alternateTheme(theme) {
    return theme === "dark" ? "light" : "dark";
  }

  App.theme = { initialTheme, applyTheme, alternateTheme };
})(globalThis.BitosUI = globalThis.BitosUI || {});
