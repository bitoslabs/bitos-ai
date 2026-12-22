(function (App) {
  "use strict";

  const t = van.tags;
  const items = van.state([]);
  const timers = new Map();
  const nodes = new Map();
  const host = t.div({ class: "toasts", id: "toasts", "aria-live": "polite" });

  function toastClass(item) {
    return "toast" + (item.tone ? ` ${item.tone}` : "") + (item.leaving ? " leaving" : "");
  }

  van.derive(() => {
    const activeIds = new Set(items.val.map((item) => item.id));
    for (const [id, el] of nodes.entries()) {
      if (!activeIds.has(id)) {
        el.remove();
        nodes.delete(id);
      }
    }
    for (const item of items.val) {
      let el = nodes.get(item.id);
      const cls = toastClass(item);
      if (!el) {
        el = t.div({ class: cls }, item.message);
        nodes.set(item.id, el);
        host.appendChild(el);
      } else {
        if (el.className !== cls) el.className = cls;
        if (el.textContent !== item.message) el.textContent = item.message;
      }
    }
  });

  van.add(document.body, host);

  function clearTimers(id) {
    const entry = timers.get(id);
    if (!entry) return;
    clearTimeout(entry.dismiss);
    clearTimeout(entry.remove);
    timers.delete(id);
  }

  function scheduleDismiss(id) {
    clearTimers(id);
    const dismiss = setTimeout(() => {
      items.val = items.val.map((item) =>
        item.id === id ? { ...item, leaving: true } : item
      );
      const remove = setTimeout(() => {
        items.val = items.val.filter((item) => item.id !== id);
        timers.delete(id);
      }, 240);
      timers.set(id, { dismiss: null, remove });
    }, 2400);
    timers.set(id, { dismiss, remove: null });
  }

  function showToast(message, tone, key) {
    const normalizedTone = tone || "";
    const dedupeKey = key || "";
    const existing = items.val.find((item) =>
      dedupeKey ? item.key === dedupeKey : !item.key && item.message === message
    );
    if (existing) {
      if (existing.leaving || existing.message !== message || existing.tone !== normalizedTone) {
        items.val = items.val.map((item) =>
          item.id === existing.id
            ? { ...item, message, tone: normalizedTone, leaving: false }
            : item
        );
      }
      scheduleDismiss(existing.id);
      return;
    }
    const id = `${Date.now()}_${Math.random().toString(36).slice(2)}`;
    items.val = [
      ...items.val,
      { id, key: dedupeKey, message, tone: normalizedTone, leaving: false }
    ];
    scheduleDismiss(id);
  }

  App.ui = App.ui || {};
  App.ui.showToast = showToast;
})(globalThis.BitosUI = globalThis.BitosUI || {});
