(function (App) {
  "use strict";

  function $(id) {
    return document.getElementById(id);
  }

  function uid(prefix = "id") {
    return `${prefix}_${Date.now().toString(36)}${Math.random().toString(36).slice(2, 7)}`;
  }

  function formatTime(ts) {
    return new Date(ts).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  function modKey() {
    const platform =
      typeof navigator === "undefined"
        ? ""
        : `${navigator.platform || ""} ${navigator.userAgent || ""}`;
    return /mac|iphone|ipad|ipod/i.test(platform) ? "⌘" : "Ctrl+";
  }

  function formatClock() {
    return new Date().toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit"
    });
  }

  function fallbackCopy(text) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
    } catch (_) {
      /* clipboard unavailable */
    }
    ta.remove();
  }

  function copyText(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(text).catch(() => fallbackCopy(text));
    }
    fallbackCopy(text);
    return Promise.resolve();
  }

  App.utils = { $, uid, formatTime, formatClock, copyText, modKey };
})(globalThis.BitosUI = globalThis.BitosUI || {});
